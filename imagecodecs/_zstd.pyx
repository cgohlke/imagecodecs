# imagecodecs/_zstd.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2018-2027, Christoph Gohlke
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

"""ZSTD codec for the imagecodecs package."""

include '_shared.pxi'

from zstd cimport *


class ZSTD:
    """ZSTD lossless bytes-bytes compressor with a wide range of compression
    levels.

    ZSTD (Zstandard) frames can store the decoded size and an optional
    checksum. Encoding can use multiple threads.

    Implemented using the `zstd`_ library.

    Specified in RFC 8878.

    See also :py:class:`ZSTD1`, :py:class:`BROTLI`, and :py:class:`LZ4`.

    """

    available = True


class ZstdError(RuntimeError):
    """ZSTD codec exception."""

    def __init__(self, func, msg='', err=0):
        cdef:
            const char *errmsg

        if msg:
            msg = f'{func} returned {msg!r}'
        else:
            errmsg = ZSTD_getErrorName(err)
            msg = f'{func} returned {errmsg.decode()!r}'
        super().__init__(msg)


def zstd_version():
    """Return Zstandard library version."""
    return 'zstd {}.{}.{}'.format(
        ZSTD_VERSION_MAJOR, ZSTD_VERSION_MINOR, ZSTD_VERSION_RELEASE
    )


def zstd_check(const uint8_t[::1] data not None, /):
    """Return whether data is ZSTD encoded or None if unknown."""
    return _startswith(data, b'\x28\xb5\x2f\xfd')


def zstd_encode(
    data,
    /,
    level=None,
    *,
    numthreads=None,
    out=None,
):
    """Return ZSTD encoded data.

    Parameters:
        data:
            Data to encode.
        level:
            Compression level from 0 to 22.
            Defaults to ``3``.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses half the number of CPUs.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ZstdError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        size_t ret
        int compresslevel = _default_value(
            level, ZSTD_CLEVEL_DEFAULT, 0, 22  # ZSTD_CLEVEL_DEFAULT = 3
        )
        int workers = _default_threads(numthreads)
        ZSTD_CCtx *cctx = NULL

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = <ssize_t>ZSTD_compressBound(<size_t>srcsize)
            if dstsize <= 0:
                raise ZstdError('ZSTD_compressBound', f'{dstsize}')
        if dstsize < 64:
            dstsize = 64
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    if workers > 1:
        # only worth for srcsize > ~15 MB
        try:
            with nogil:
                cctx = ZSTD_createCCtx()
                if cctx == NULL:
                    raise ZstdError('ZSTD_createCCtx', 'NULL')
                ret = ZSTD_CCtx_setParameter(
                    cctx, ZSTD_c_compressionLevel, compresslevel
                )
                if ZSTD_isError(ret):
                    raise ZstdError('ZSTD_CCtx_setParameter', err=ret)
                ret = ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, workers)
                if ZSTD_isError(ret):
                    raise ZstdError('ZSTD_CCtx_setParameter', err=ret)
                ret = ZSTD_compress2(
                    cctx,
                    <void*>dst._data,
                    <size_t>dstsize,
                    <void*>src._data,
                    <size_t>srcsize,
                )
            if ZSTD_isError(ret):
                raise ZstdError('ZSTD_compress2', err=ret)
        finally:
            if cctx != NULL:
                ZSTD_freeCCtx(cctx)
    else:
        with nogil:
            ret = ZSTD_compress(
                <void*>dst._data,
                <size_t>dstsize,
                <void*>src._data,
                <size_t>srcsize,
                compresslevel,
            )
        if ZSTD_isError(ret):
            raise ZstdError('ZSTD_compress', err=ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def zstd_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded ZSTD data.

    Parameters:
        data:
            Data to decode.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        ZstdError:
            Decoding failed or frame content size is invalid.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        size_t ret
        uint64_t cntsize

    if data is out:
        raise ValueError('cannot transform in-place')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            cntsize = _zstd_content_size(<uint8_t*>src._data, <size_t>srcsize)
            if cntsize == ZSTD_CONTENTSIZE_ERROR:
                raise ZstdError(
                    'ZSTD_getFrameContentSize', 'ZSTD_CONTENTSIZE_ERROR'
                )
            if cntsize == ZSTD_CONTENTSIZE_UNKNOWN or cntsize > INT32_MAX:
                # use streaming API for unknown or suspiciously large sizes
                return _zstd_decode(data, outtype)
            dstsize = <ssize_t>cntsize
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]

    with nogil:
        ret = ZSTD_decompress(
            <void*>dst._data,
            <size_t>dstsize,
            <void*>src._data,
            <size_t>srcsize,
        )
        if ZSTD_isError(ret):
            raise ZstdError('ZSTD_decompress', err=ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def zstd_info(const uint8_t[::1] data not None, /):
    """Return information about ZSTD encoded data.

    Parameters:
        data:
            Encoded data.

    Returns:
        Decoded ``size``, or ``None`` if unknown.

    """
    cdef:
        uint64_t cntsize

    with nogil:
        cntsize = _zstd_content_size(
            <const uint8_t*>data._data, <size_t>data.shape[0]
        )
    if cntsize == ZSTD_CONTENTSIZE_ERROR:
        raise ZstdError('ZSTD_getFrameContentSize', 'ZSTD_CONTENTSIZE_ERROR')

    return {
        '_codec': 'zstd',
        'size': None if cntsize == ZSTD_CONTENTSIZE_UNKNOWN else cntsize,
    }


cdef _zstd_decode(
    const uint8_t[::1] src,
    outtype,
):
    """Decompress using streaming API."""
    cdef:
        output_t *output = NULL
        ZSTD_DCtx *dctx = NULL
        ZSTD_inBuffer zinput
        ZSTD_outBuffer zoutput
        size_t ret
        size_t srcsize = <size_t>src.shape[0]
        size_t outsize = ZSTD_DStreamOutSize()
        # increase output size by ~1/2 input size, min 128 KB
        size_t incsize = max((srcsize // outsize) * outsize // 2, outsize)

    try:
        with nogil:
            dctx = ZSTD_createDCtx()
            if dctx == NULL:
                raise ZstdError('ZSTD_createDCtx', 'NULL')

            # allocate ~3/2 input size, min 384 KB, for output
            output = output_new(NULL, incsize * 3)
            if output == NULL:
                raise MemoryError('output_new failed')

            zoutput.dst = <void*>output.data
            zoutput.size = <size_t>output.size
            zoutput.pos = output.pos

            zinput.src = <void*>src._data
            zinput.size = srcsize
            zinput.pos = 0

            while zinput.pos < zinput.size:
                if output.size - output.used < outsize:
                    ret = output_resize(output, output.used + incsize)
                    if ret == 0:
                        raise MemoryError('output_resize failed')
                    zoutput.dst = <void*>output.data
                    zoutput.size = <size_t>output.size
                    zoutput.pos = output.pos

                ret = ZSTD_decompressStream(dctx, &zoutput, &zinput)
                if ZSTD_isError(ret):
                    raise ZstdError('ZSTD_decompressStream', err=ret)

                output.pos = zoutput.pos
                output.used = zoutput.pos

        out = _create_output(outtype, output.pos, <const char*>output.data)

    finally:
        output_del(output)
        ZSTD_freeDCtx(dctx)

    return out


cdef uint64_t _zstd_content_size(
    const uint8_t *src,
    const size_t srcsize,
) noexcept nogil:
    """Return uncompressed size of all frames in buffer."""
    cdef:
        uint64_t frame_content_size
        size_t frame_compressed_size
        uint64_t dstsize = 0
        size_t offset = 0

    while offset < srcsize:
        frame_compressed_size = ZSTD_findFrameCompressedSize(
            <const void*>(src + offset), srcsize - offset
        )
        if ZSTD_isError(frame_compressed_size):
            return ZSTD_CONTENTSIZE_ERROR  # frame_compressed_size

        frame_content_size = ZSTD_getFrameContentSize(
            <const void*>(src + offset), frame_compressed_size
        )
        if (
            frame_content_size == ZSTD_CONTENTSIZE_ERROR
            or frame_content_size == ZSTD_CONTENTSIZE_UNKNOWN
        ):
            return frame_content_size

        dstsize += frame_content_size
        offset += frame_compressed_size

    return dstsize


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
