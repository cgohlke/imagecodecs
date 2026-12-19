# imagecodecs/_isal.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2026-2027, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

"""ISAL codec for the imagecodecs package."""

include '_shared.pxi'

from isal cimport *


class ISAL:
    """ISAL lossless bytes-bytes compressor producing DEFLATE, zlib, or
    gzip streams.

    ISA-L (Intel Intelligent Storage Acceleration Library) is optimized
    for speed on x86-64 and ARM64 processors and supports fewer compression
    levels than zlib.
    It also computes Adler-32, CRC-32, and CRC-32C checksums.

    Implemented using the `isa-l`_ library.

    Specified in RFC 1950, RFC 1951, and RFC 1952.

    See also :py:class:`DEFLATE`, :py:class:`GZIP`, and :py:class:`ZLIB`.

    """

    available = True

    class COMPRESSION(enum.IntEnum):
        """ISAL codec compression levels."""

        DEFAULT = 1
        NO = 0  # ISA-L has no store mode; same as SPEED
        BEST = 3  # ISAL_DEF_MAX_LEVEL
        SPEED = 0  # ISAL_DEF_MIN_LEVEL


class IsalError(RuntimeError):
    """ISAL codec exception."""

    def __init__(self, func, err):
        if isinstance(err, str):
            super().__init__(f'{func} returned {err!r}')
            return
        # inflate and deflate return codes overlap
        if 'deflate' in func:
            msg = {
                COMP_OK: 'COMP_OK',
                STATELESS_OVERFLOW: 'STATELESS_OVERFLOW',
                ISAL_INVALID_STATE: 'ISAL_INVALID_STATE',
                ISAL_INVALID_LEVEL: 'ISAL_INVALID_LEVEL',
                ISAL_INVALID_LEVEL_BUF: 'ISAL_INVALID_LEVEL_BUF',
            }.get(err, f'unknown error {err!r}')
        else:
            msg = {
                ISAL_DECOMP_OK: 'ISAL_DECOMP_OK',
                ISAL_END_INPUT: 'ISAL_END_INPUT',
                ISAL_OUT_OVERFLOW: 'ISAL_OUT_OVERFLOW',
                ISAL_NAME_OVERFLOW: 'ISAL_NAME_OVERFLOW',
                ISAL_COMMENT_OVERFLOW: 'ISAL_COMMENT_OVERFLOW',
                ISAL_EXTRA_OVERFLOW: 'ISAL_EXTRA_OVERFLOW',
                ISAL_NEED_DICT: 'ISAL_NEED_DICT',
                ISAL_INVALID_BLOCK: 'ISAL_INVALID_BLOCK',
                ISAL_INVALID_SYMBOL: 'ISAL_INVALID_SYMBOL',
                ISAL_INVALID_LOOKBACK: 'ISAL_INVALID_LOOKBACK',
                ISAL_INVALID_WRAPPER: 'ISAL_INVALID_WRAPPER',
                ISAL_UNSUPPORTED_METHOD: 'ISAL_UNSUPPORTED_METHOD',
                ISAL_INCORRECT_CHECKSUM: 'ISAL_INCORRECT_CHECKSUM',
            }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        if (
            err == STATELESS_OVERFLOW
            if 'deflate' in func
            else err == ISAL_OUT_OVERFLOW
        ):
            msg += ' (output too small)'
        super().__init__(msg)


def isal_version():
    """Return isa-l library version."""
    return (
        f'isa-l'
        f' {ISAL_MAJOR_VERSION}.{ISAL_MINOR_VERSION}.{ISAL_PATCH_VERSION}'
    )


def isal_check(const uint8_t[::1] data not None, /):
    """Return whether data is ZLIB or GZIP encoded or None if unknown."""
    cdef:
        unsigned int cmf, flg

    if data.shape[0] < 2:
        return False
    cmf = data[0]
    flg = data[1]
    if cmf == 0x1F and flg == 0x8B:
        return True
    # ZLIB header: CM=8, CINFO<=7, no preset dictionary, valid FCHECK
    if (
        (cmf & 0x0F) == 8
        and (cmf >> 4) <= 7
        and (flg & 0x20) == 0
        and ((cmf << 8) | flg) % 31 == 0
    ):
        return True
    return None


def isal_encode(
    data,
    /,
    level=None,
    *,
    bint raw=False,
    bint gzip=False,
    out=None,
):
    """Return DEFLATE, ZLIB, or GZIP encoded data.

    Parameters:
        data:
            Data to encode.
        level:
            Compression level from 0 to 3.
            Higher levels compress more but are slower.
            Defaults to ``1``.
        raw:
            Encode raw DEFLATE stream without zlib header and checksum.
            Mutually exclusive with ``gzip``.
        gzip:
            Encode GZIP stream.
            Mutually exclusive with ``raw``.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Both ``raw`` and ``gzip`` are set, or ``data`` exceeds 4 GiB.
        MemoryError:
            The level buffer could not be allocated.
        IsalError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        uint8_t *level_buf = NULL
        uint32_t level_buf_size = 0
        uint16_t gzip_flag = IGZIP_ZLIB
        isal_zstream stream
        int compresslevel = _default_value(level, 1, 0, 3)
        int ret

    if raw and gzip:
        raise ValueError('raw and gzip are mutually exclusive')
    if raw:
        gzip_flag = IGZIP_DEFLATE
    elif gzip:
        gzip_flag = IGZIP_GZIP

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = _isal_compress_bound(srcsize)
            if gzip:
                dstsize += 32
            elif not raw:
                dstsize += 6
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    if <size_t>srcsize > <size_t>UINT32_MAX:
        raise ValueError('ISA-L cannot compress more than 4 GiB at once')

    try:
        with nogil:
            if compresslevel == 1:
                level_buf_size = <uint32_t>ISAL_DEF_LVL1_DEFAULT
            elif compresslevel == 2:
                level_buf_size = <uint32_t>ISAL_DEF_LVL2_DEFAULT
            elif compresslevel == 3:
                level_buf_size = <uint32_t>ISAL_DEF_LVL3_DEFAULT

            if level_buf_size > 0:
                level_buf = <uint8_t*>malloc(level_buf_size)
                if level_buf == NULL:
                    raise MemoryError('failed to allocate ISA-L level buffer')

            isal_deflate_stateless_init(&stream)
            stream.next_in = <uint8_t*>src._data
            stream.avail_in = <uint32_t>srcsize
            stream.next_out = <uint8_t*>dst._data
            stream.avail_out = <uint32_t>min(
                <size_t>dstsize, <size_t>UINT32_MAX
            )
            stream.end_of_stream = 1
            stream.flush = NO_FLUSH
            stream.gzip_flag = gzip_flag
            stream.level = <uint32_t>compresslevel
            if level_buf_size > 0:
                stream.level_buf = level_buf
                stream.level_buf_size = level_buf_size
            ret = isal_deflate_stateless(&stream)

        if ret != COMP_OK:
            raise IsalError('isal_deflate_stateless', ret)
    finally:
        if level_buf != NULL:
            free(level_buf)

    del dst
    return _return_output(out, dstsize, <ssize_t>stream.total_out, outgiven)


def isal_decode(
    data,
    /,
    *,
    bint raw=False,
    out=None,
):
    """Return decoded DEFLATE, ZLIB, or GZIP data.

    The format is auto-detected unless ``raw=True``.
    Concatenated GZIP members and zero padding are supported.

    Parameters:
        data:
            Data to decode.
        raw:
            Data is raw DEFLATE stream without zlib header and checksum.
        out:
            Optional output buffer.
            Must not be the input buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        IsalError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        size_t srcpos = 0
        size_t dstpos = 0
        inflate_state state
        int crc_flag = ISAL_ZLIB
        int ret = ISAL_DECOMP_OK
        bint sizegiven
        bint fallback = False

    if data is out:
        raise ValueError('cannot transform in-place')

    if raw:
        # raw deflate: no wrapper, caller must know the format
        crc_flag = ISAL_DEFLATE
    elif srcsize >= 2 and src[0] == 0x1F and src[1] == 0x8B:
        crc_flag = ISAL_GZIP

    out, dstsize, outgiven, outtype = _parse_output(out)
    sizegiven = out is not None or dstsize >= 0

    if out is None:
        if dstsize < 0:
            if crc_flag != ISAL_GZIP or srcsize < 20:
                return _isal_decode(src, outtype, crc_flag)
            # use trailing 4-byte size field (little-endian, mod 2^32)
            dstsize = <ssize_t>(
                (<uint32_t>src[srcsize - 4])
                | (<uint32_t>src[srcsize - 3] << 8)
                | (<uint32_t>src[srcsize - 2] << 16)
                | (<uint32_t>src[srcsize - 1] << 24)
            )
            # DEFLATE cannot expand data by more than ~1032:1
            if dstsize <= 0 or dstsize // 1032 > srcsize:
                return _isal_decode(src, outtype, crc_flag)
        if (
            <size_t>srcsize > <size_t>UINT32_MAX
            or <size_t>dstsize > <size_t>UINT32_MAX
        ):
            return _isal_decode(src, outtype, crc_flag)
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]

    if (
        <size_t>srcsize > <size_t>UINT32_MAX
        or <size_t>dstsize > <size_t>UINT32_MAX
    ):
        raise ValueError(
            'ISA-L cannot decode more than 4 GiB to output buffer'
        )

    with nogil:
        while True:
            isal_inflate_init(&state)
            state.crc_flag = crc_flag
            state.next_in = <uint8_t*>(src._data + srcpos)
            state.avail_in = <uint32_t>(<size_t>srcsize - srcpos)
            state.next_out = <uint8_t*>(dst._data + dstpos)
            state.avail_out = <uint32_t>(<size_t>dstsize - dstpos)
            ret = isal_inflate_stateless(&state)
            if ret != ISAL_DECOMP_OK or state.block_state != ISAL_BLOCK_FINISH:
                if ret == ISAL_OUT_OVERFLOW and not sizegiven:
                    fallback = True
                break
            srcpos = <size_t>srcsize - state.avail_in
            dstpos += state.total_out
            if crc_flag != ISAL_GZIP:
                break
            # ignore zero padding after GZIP members
            while srcpos < <size_t>srcsize and src[srcpos] == 0:
                srcpos += 1
            if srcpos >= <size_t>srcsize:
                break
            if not sizegiven:
                # size field is not reliable for multi-member streams
                fallback = True
                break

    if fallback:
        del dst
        return _isal_decode(src, outtype, crc_flag)
    if ret != ISAL_DECOMP_OK:
        raise IsalError('isal_inflate_stateless', ret)
    if state.block_state != ISAL_BLOCK_FINISH:
        raise IsalError('isal_inflate_stateless', 'incomplete stream')

    del dst
    return _return_output(out, dstsize, <ssize_t>dstpos, outgiven)


# CRC #########################################################################


def isal_crc32(
    data,
    /,
    value=None,
):
    """Return CRC-32 checksum of data.

    Parameters:
        data:
            Data to checksum.
        value:
            Checksum of preceding data to continue from.
            Defaults to ``0``.

    Returns:
        CRC-32 checksum.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data)
        uint64_t srcsize = <uint64_t>src.shape[0]
        uint32_t crc = 0 if value is None else value

    with nogil:
        crc = crc32_gzip_refl(crc, <const unsigned char*>src._data, srcsize)
    return int(crc)


def isal_crc32c(
    data,
    /,
    value=None,
):
    """Return CRC32C (Castagnoli/iSCSI) checksum of data.

    Parameters:
        data:
            Data to checksum.
        value:
            Checksum of preceding data to continue from.
            Defaults to ``0``.

    Returns:
        CRC32C checksum.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data)
        unsigned char *ptr = <unsigned char*>src._data
        size_t srcsize = <size_t>src.shape[0]
        int size
        unsigned int crc = 0 if value is None else value

    with nogil:
        # crc32_iscsi does not apply the standard pre- and post-inversion
        crc = ~crc
        while srcsize > 0:
            size = <int>min(srcsize, <size_t>INT_MAX)
            crc = crc32_iscsi(ptr, size, crc)
            ptr += size
            srcsize -= size
        crc = ~crc
    return int(crc)


def isal_adler32(
    data,
    /,
    value=None,
):
    """Return Adler-32 checksum of data.

    Parameters:
        data:
            Data to checksum.
        value:
            Checksum of preceding data to continue from.
            Defaults to ``1``.

    Returns:
        Adler-32 checksum.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data)
        uint64_t srcsize = <uint64_t>src.shape[0]
        uint32_t adler = 1 if value is None else value

    with nogil:
        adler = isal_adler32_c(
            adler,
            <const unsigned char*>src._data,
            srcsize,
        )
    return int(adler)


# Streaming inflate ###########################################################


def _isal_decode(
    const uint8_t[::1] src not None,
    outtype,
    int crc_flag,
):
    """Decompress using ISA-L streaming inflate API."""
    cdef:
        output_t *output = NULL
        inflate_state state
        size_t srcsize = <size_t>src.shape[0]
        size_t incsize = _align_size_t(srcsize // 2)
        size_t size, left
        uint8_t *next_in
        uint8_t *next_out
        uint32_t avail_in, avail_out
        int ret = ISAL_DECOMP_OK

    try:
        with nogil:
            isal_inflate_init(&state)
            state.crc_flag = crc_flag
            state.next_in = <uint8_t*>src._data
            state.avail_in = 0

            if incsize > 268435456:  # 256 MB
                incsize = 268435456
            output = output_new(NULL, 3 * incsize)  # 3/2 srcsize
            if output == NULL:
                raise MemoryError('output_new failed')

            state.next_out = <uint8_t*>output.data
            state.avail_out = 0
            left = <size_t>output.size
            size = srcsize

            while True:
                if state.avail_in == 0 and size > 0:
                    # feed next input chunk
                    if size > <size_t>UINT32_MAX:
                        state.avail_in = <uint32_t>UINT32_MAX
                    else:
                        state.avail_in = <uint32_t>size
                    size -= state.avail_in

                if state.avail_out == 0:
                    if left == 0:
                        # grow output buffer
                        left = max(incsize, <size_t>output.size // 2)
                        if output.size > SIZE_MAX - left:
                            raise MemoryError('output buffer size overflow')
                        if output_resize(output, output.size + left) == 0:
                            raise MemoryError('output_resize failed')
                        state.next_out = <uint8_t*>output.data + (
                            output.size - left
                        )
                    if left > <size_t>UINT32_MAX:
                        state.avail_out = <uint32_t>UINT32_MAX
                    else:
                        state.avail_out = <uint32_t>left
                    left -= state.avail_out

                ret = isal_inflate(&state)
                if ret != ISAL_DECOMP_OK:
                    break

                if state.block_state == ISAL_BLOCK_FINISH:
                    if crc_flag != ISAL_GZIP:
                        break
                    # skip zero padding after GZIP member
                    while True:
                        if state.avail_in == 0:
                            if size == 0:
                                break
                            if size > <size_t>UINT32_MAX:
                                state.avail_in = <uint32_t>UINT32_MAX
                            else:
                                state.avail_in = <uint32_t>size
                            size -= state.avail_in
                        if state.next_in[0] != 0:
                            break
                        state.next_in += 1
                        state.avail_in -= 1
                    if state.avail_in == 0:
                        break
                    # decode next GZIP member
                    next_in = state.next_in
                    avail_in = state.avail_in
                    next_out = state.next_out
                    avail_out = state.avail_out
                    isal_inflate_reset(&state)
                    state.crc_flag = crc_flag
                    state.next_in = next_in
                    state.avail_in = avail_in
                    state.next_out = next_out
                    state.avail_out = avail_out
                    continue

                if state.avail_in == 0 and size == 0 and state.avail_out > 0:
                    raise IsalError(
                        'isal_inflate', 'truncated input or invalid header'
                    )

            if ret != ISAL_DECOMP_OK:
                raise IsalError('isal_inflate', ret)

        out = _create_output(
            outtype,
            state.next_out - <uint8_t*>output.data,
            <const char*>output.data,
        )

    finally:
        output_del(output)

    return out


cdef ssize_t _isal_compress_bound(ssize_t srcsize) noexcept nogil:
    """Return upper bound on compressed size (deflate payload only)."""
    return srcsize + (srcsize >> 12) + (srcsize >> 14) + (srcsize >> 25) + 13


# Output stream ###############################################################


ctypedef struct output_t:
    uint8_t *data
    size_t size
    size_t pos
    size_t used
    int owner


cdef output_t *output_new(uint8_t *data, size_t size) noexcept nogil:
    """Return new output."""
    cdef:
        output_t *output = <output_t*>calloc(1, sizeof(output_t))

    if output == NULL:
        return NULL
    output.size = size
    output.used = 0
    output.pos = 0
    if data == NULL:
        output.owner = 1
        output.data = <uint8_t*>malloc(size)
    else:
        output.owner = 0
        output.data = data
    if output.data == NULL:
        free(output)
        return NULL
    return output


cdef void output_del(output_t *output) noexcept nogil:
    """Free output."""
    if output != NULL:
        if output.owner != 0:
            free(output.data)
        free(output)


cdef int output_seek(output_t *output, size_t pos) noexcept nogil:
    """Seek output to position."""
    if output == NULL or pos > output.size:
        return 0
    output.pos = pos
    if pos > output.used:
        output.used = pos
    return 1


cdef int output_resize(output_t *output, size_t newsize) noexcept nogil:
    """Resize output."""
    cdef:
        uint8_t *tmp

    if output == NULL or newsize == 0 or output.used > output.size:
        return 0
    if newsize == output.size or output.owner == 0:
        return 1

    tmp = <uint8_t*>realloc(<void*>output.data, newsize)
    if tmp == NULL:
        return 0
    output.data = tmp
    output.size = newsize
    return 1
