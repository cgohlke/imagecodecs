# imagecodecs/_lzham.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2022-2027, Christoph Gohlke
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

"""LZHAM  codec for the imagecodecs package.

LZHAM stands for Lempel-Ziv Huffman Arithmetic Markov.

"""

include '_shared.pxi'

from lzham cimport *


class LZHAM:
    """LZHAM lossless bytes-bytes compressor with high compression ratio and
    fast decoding.

    LZHAM (Lempel-Ziv Huffman Arithmetic Markov) delivers LZMA-like
    compression ratios with faster decompression.

    Implemented using the `lzham_codec`_ library.

    See also :py:class:`LZMA`.

    """

    available = True

    class COMPRESSION(enum.IntEnum):
        """LZHAM codec compression levels."""

        DEFAULT = LZHAM_Z_DEFAULT_COMPRESSION
        NO = LZHAM_Z_NO_COMPRESSION
        BEST = LZHAM_Z_BEST_COMPRESSION
        SPEED = LZHAM_Z_BEST_SPEED
        UBER = LZHAM_Z_UBER_COMPRESSION

    class STRATEGY(enum.IntEnum):
        """LZHAM codec compression strategies."""

        DEFAULT = LZHAM_Z_DEFAULT_STRATEGY
        FILTERED = LZHAM_Z_FILTERED
        HUFFMAN_ONLY = LZHAM_Z_HUFFMAN_ONLY
        RLE = LZHAM_Z_RLE
        FIXED = LZHAM_Z_FIXED


class LzhamError(RuntimeError):
    """LZHAM codec exception."""

    def __init__(self, func, err, details=None):
        cdef:
            const char *error = lzham_z_error(err)

        msg = f'unknown error {err!r}' if error == NULL else error.decode()
        msg = f'{func} returned {msg!r}'
        if details:
            msg = f'{msg} ({details})'
        super().__init__(msg)


def lzham_version():
    """Return LZHAM library version."""
    return 'lzham ' + lzham_z_version().decode()


def lzham_check(const uint8_t[::1] data not None, /):
    """Return whether data is LZHAM encoded or None if unknown."""
    cdef:
        unsigned int cmf, flg

    if data.shape[0] < 7:
        return False
    cmf = data[0]
    flg = data[1]
    # zlib-style header with CM=14 (LZHAM) and valid FCHECK
    if (cmf & 0x0F) == 14 and ((cmf << 8) | flg) % 31 == 0:
        return True
    return None


def lzham_encode(
    data,
    /,
    level=None,
    *,
    out=None,
):
    """Return LZHAM encoded data.

    Parameters:
        data:
            Data to encode.
        level:
            Compression level.
            By default, the LZHAM default compression level.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        LzhamError:
            Encoding failed or the output is too small.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        lzham_z_ulong srclen, dstlen
        int ret
        int compresslevel = _default_value(
            level, LZHAM_Z_DEFAULT_COMPRESSION, -1, LZHAM_Z_UBER_COMPRESSION
        )

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            # TODO: use streaming APIs
            dstsize = _compress_bound(src.shape[0])
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]
    dstlen = <lzham_z_ulong>dst.nbytes  # validates overflow
    srclen = <lzham_z_ulong>src.nbytes  # validates overflow

    with nogil:
        ret = lzham_z_compress2(
            <unsigned char*>dst._data,
            &dstlen,
            <const unsigned char*>src._data,
            srclen,
            compresslevel,
        )
    if ret != LZHAM_Z_OK:
        raise LzhamError(
            'lzham_z_compress2',
            ret,
            'output too small' if ret == LZHAM_Z_BUF_ERROR else None,
        )

    del dst
    return _return_output(out, dstsize, dstlen, outgiven)


def lzham_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded LZHAM data.

    Parameters:
        data:
            LZHAM encoded data.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place or data is not a LZHAM stream.
        LzhamError:
            Decoding failed or the output is too small.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        lzham_z_ulong srclen, dstlen
        int ret

    if data is out:
        raise ValueError('cannot transform in-place')

    if src.shape[0] < 7:
        raise ValueError('not a LZHAM encoded stream')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None and dstsize < 0:
        return _lzham_decode(src, outtype)

    if out is None:
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]
    dstlen = <lzham_z_ulong>dst.nbytes  # validates overflow
    srclen = <lzham_z_ulong>src.nbytes  # validates overflow

    with nogil:
        ret = lzham_z_uncompress(
            <unsigned char*>dst._data,
            &dstlen,
            <const unsigned char*>src._data,
            srclen,
        )
    if ret != LZHAM_Z_OK:
        raise LzhamError(
            'lzham_z_uncompress',
            ret,
            'output too small' if ret == LZHAM_Z_BUF_ERROR else None,
        )

    del dst
    return _return_output(out, dstsize, dstlen, outgiven)


cdef _lzham_decode(const uint8_t[::1] src, outtype):
    """Decompress using streaming API."""
    cdef:
        output_t *output = NULL
        lzham_z_stream stream
        size_t srcsize = <size_t>src.shape[0]
        size_t incsize = _align_size_t(srcsize // 2)
        size_t size, left
        int ret
        bint initialized = False

    try:
        with nogil:
            stream.next_in = <unsigned char*>src._data
            stream.avail_in = 0
            stream.zalloc = NULL
            stream.zfree = NULL
            stream.opaque = NULL

            ret = lzham_z_inflateInit(&stream)
            if ret != LZHAM_Z_OK:
                raise LzhamError('lzham_z_inflateInit', ret)
            initialized = True

            if incsize > 268435456:  # 256 MB
                incsize = 268435456
            output = output_new(NULL, 3 * incsize)  # 3/2 srcsize
            if output == NULL:
                raise MemoryError('output_new failed')

            stream.next_out = <unsigned char*>output.data
            stream.avail_out = 0
            left = <size_t>output.size
            size = srcsize

            while ret == LZHAM_Z_OK or ret == LZHAM_Z_BUF_ERROR:

                if stream.avail_in == 0:
                    # decode from chunks <= UINT32_MAX
                    if ret == LZHAM_Z_BUF_ERROR:
                        break
                    if size > <size_t>UINT32_MAX:
                        stream.avail_in = <unsigned int>UINT32_MAX
                    else:
                        stream.avail_in = <unsigned int>size
                    size -= stream.avail_in

                if stream.avail_out == 0:
                    if left == 0:
                        # resize output buffer
                        left = max(incsize, <size_t>output.size // 2)
                        if output.size > SIZE_MAX - left:
                            raise MemoryError('output buffer size overflow')
                        if output_resize(output, output.size + left) == 0:
                            raise MemoryError('output_resize failed')
                        stream.next_out = <unsigned char*>output.data + (
                            output.size - left
                        )
                    # decode to chunks <= UINT32_MAX
                    if left > <size_t>UINT32_MAX:
                        stream.avail_out = <unsigned int>UINT32_MAX
                    else:
                        stream.avail_out = <unsigned int>left
                    left -= stream.avail_out

                ret = lzham_z_inflate(&stream, LZHAM_Z_NO_FLUSH)

        if ret != LZHAM_Z_STREAM_END:
            raise LzhamError(
                'lzham_z_inflate',
                ret,
                (
                    'incomplete or truncated stream'
                    if ret == LZHAM_Z_BUF_ERROR
                    else None
                ),
            )

        out = _create_output(
            outtype,
            # stream.total_out might overflow
            stream.next_out - <unsigned char*>output.data,
            <const char*>output.data,
        )

    finally:
        output_del(output)
        if initialized:
            lzham_z_inflateEnd(&stream)

    return out


cdef ssize_t _compress_bound(const ssize_t srcsize) noexcept nogil:
    # lzham_z_compressBound takes 32-bit ulong on Windows
    cdef:
        ssize_t bound = srcsize + (srcsize >> 9) + 128
        lzham_z_ulong lbound

    if <size_t>srcsize <= <size_t>ULONG_MAX:
        lbound = lzham_z_compressBound(<lzham_z_ulong>srcsize)
        if lbound >= <lzham_z_ulong>srcsize and <ssize_t>lbound > bound:
            bound = <ssize_t>lbound
    return bound


# CRC #########################################################################


def lzham_crc32(
    data,
    /,
    value=None,
):
    """Return cyclic redundancy checksum CRC-32 of data."""
    cdef:
        const uint8_t[::1] src = _readable_input(data)
        size_t srcsize = <size_t>src.shape[0]
        lzham_z_ulong crc = 0 if value is None else value

    with nogil:
        crc = lzham_z_crc32(crc, <const unsigned char*>src._data, srcsize)
    return int(crc)


def lzham_adler32(
    data,
    /,
    value=None,
):
    """Return Adler-32 checksum of data."""
    cdef:
        const uint8_t[::1] src = _readable_input(data)
        size_t srcsize = <size_t>src.shape[0]
        lzham_z_ulong adler = 1 if value is None else value

    with nogil:
        adler = lzham_z_adler32(
            adler, <const unsigned char*>src._data, srcsize
        )
    return int(adler)


# Output Stream ###############################################################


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
