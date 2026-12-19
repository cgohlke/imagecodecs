# imagecodecs/_brunsli.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2019-2027, Christoph Gohlke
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

"""BRUNSLI codec for the imagecodecs package."""

include '_shared.pxi'

from brunsli cimport *

from . import jpeg_decode, jpeg_encode, jpeg_info


class BRUNSLI:
    """BRUNSLI array-bytes codec that losslessly recompresses JPEG images.

    BRUNSLI repacks JPEG data into a smaller representation, from which the
    original JPEG file can be reconstructed exactly.
    Arrays are encoded with JPEG first.
    Brunsli 0.1 is not compatible with the final JPEG XL specification,
    which provides its own JPEG recompression.

    Implemented using the `brunsli`_ library.

    See also :py:class:`JPEG` and :py:class:`JPEGXL`.

    """

    available = True


class BrunsliError(RuntimeError):
    """BRUNSLI codec exception."""

    def __init__(self, func, err=None):
        # the Brunsli C API only reports success or failure
        msg = f'{func} failed' if err is None else f'{func} returned {err!r}'
        super().__init__(msg)


def brunsli_version():
    """Return Brunsli library version."""
    # TODO: use version from header when available
    return 'brunsli 0.1'


def brunsli_check(const uint8_t[::1] data not None, /):
    """Return whether data is BRUNSLI encoded."""
    return _startswith(data, b'\x0a\x04\x42\xd2\xd5\x4e')


def brunsli_encode(
    data,
    /,
    level=None,
    *,
    colorspace=None,
    outcolorspace=None,
    subsampling=None,
    optimize=None,
    smoothing=None,
    predictor=None,
    out=None,
):
    """Return BRUNSLI encoded image.

    Parameters:
        data:
            Image to encode.
        level:
            Quality level of intermediate JPEG encoding.
        colorspace:
            Color space of input data.
        outcolorspace:
            Color space of intermediate JPEG.
        subsampling:
            Chroma subsampling.
        optimize:
            Optimization of Huffman tables.
        smoothing:
            Smoothing factor.
        predictor:
            Predictor.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        JpegError:
            The intermediate JPEG encoding failed.
        BrunsliError:
            Encoding failed.

    """
    jpeg = jpeg_encode(
        data,
        level=level,
        colorspace=colorspace,
        outcolorspace=outcolorspace,
        subsampling=subsampling,
        optimize=optimize,
        smoothing=smoothing,
        predictor=predictor,
    )
    return brunsli_encode_jpeg(jpeg, out=out)


def brunsli_decode(
    data,
    /,
    *,
    colorspace=None,
    outcolorspace=None,
    out=None,
):
    """Return decoded BRUNSLI image.

    Parameters:
        data:
            Data to decode.
        colorspace:
            Color space of decoded image.
        outcolorspace:
            Output color space of decoded image.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        BrunsliError:
            Decoding to JPEG failed.
        JpegError:
            The decoded JPEG cannot be decoded.

    """
    if data is out:
        raise ValueError('cannot transform in-place')
    return jpeg_decode(
        brunsli_decode_jpeg(data),
        colorspace=colorspace,
        outcolorspace=outcolorspace,
        out=out,
    )


def brunsli_info(
    data,
    /,
    *,
    colorspace=None,
    outcolorspace=None,
):
    """Return information about BRUNSLI image.

    Parameters:
        data:
            Encoded data.
        colorspace:
            Color space of decoded image.
        outcolorspace:
            Output color space of decoded image.

    Returns:
        Image properties as returned for the decoded JPEG,
        with ``_codec`` set to ``'brunsli'``.

    """
    info = jpeg_info(
        brunsli_decode_jpeg(data),
        colorspace=colorspace,
        outcolorspace=outcolorspace,
    )
    info['_codec'] = 'brunsli'
    return info


def brunsli_encode_jpeg(
    data,
    /,
    *,
    out=None,
):
    """Return BRUNSLI encoded image from JPEG stream.

    Parameters:
        data:
            JPEG encoded stream.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place, or ``out`` is too small.
        MemoryError:
            The output sink cannot be allocated.
        BrunsliError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        size_t srcsize = <size_t>src.shape[0]
        brunsli_sink_t *sink = NULL
        int ret

    if data is out:
        raise ValueError('cannot transform in-place')

    try:
        with nogil:
            sink = brunsli_sink_new(_align_size_t(srcsize // 2))
            if sink == NULL:
                raise MemoryError('brunsli_sink_new failed')
            ret = EncodeBrunsli(
                srcsize,
                <const unsigned char*>src._data,
                sink,
                brunsli_sink_write,
            )
        if ret != 1 or sink.byteswritten == 0:
            raise BrunsliError('EncodeBrunsli')
        return _brunsli_output(sink, out)
    finally:
        brunsli_sink_del(sink)


def brunsli_decode_jpeg(
    data,
    /,
    *,
    out=None,
):
    """Return JPEG stream from BRUNSLI encoded image.

    Parameters:
        data:
            Data to decode.
        out:
            Optional output buffer.

    Returns:
        Decoded JPEG stream, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place, or ``out`` is too small.
        MemoryError:
            The output sink cannot be allocated.
        BrunsliError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        size_t srcsize = <size_t>src.shape[0]
        brunsli_sink_t *sink = NULL
        int ret

    if data is out:
        raise ValueError('cannot transform in-place')

    try:
        with nogil:
            sink = brunsli_sink_new(_align_size_t(srcsize * 2))
            if sink == NULL:
                raise MemoryError('brunsli_sink_new failed')
            ret = DecodeBrunsli(
                srcsize, <const uint8_t*>src._data, sink, brunsli_sink_write
            )
        if ret != 1 or sink.byteswritten == 0:
            raise BrunsliError('DecodeBrunsli')
        return _brunsli_output(sink, out)
    finally:
        brunsli_sink_del(sink)


cdef _brunsli_output(brunsli_sink_t *sink, out):
    """Return content of Brunsli sink as new or provided output."""
    cdef:
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        size_t size = sink.byteswritten

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None and dstsize < 0:
        return _create_output(outtype, size, <const char*>sink.data)
    if out is None:
        out = _create_output(outtype, dstsize)
    dst = out
    dstsize = dst.shape[0]
    if <size_t>dstsize < size:
        raise ValueError('output too small')
    memcpy(<void*>dst._data, <const void*>sink.data, size)
    del dst
    return _return_output(out, dstsize, size, outgiven)


ctypedef struct brunsli_sink_t:
    uint8_t *data
    size_t size
    size_t offset
    size_t byteswritten


cdef brunsli_sink_t *brunsli_sink_new(size_t size) noexcept nogil:
    """Return new Brunsli sink."""
    cdef:
        brunsli_sink_t *sink = NULL

    sink = <brunsli_sink_t*>calloc(1, sizeof(brunsli_sink_t))
    if sink == NULL:
        return NULL
    sink.byteswritten = 0
    sink.size = size
    sink.offset = 0
    sink.data = <uint8_t*>malloc(size)
    if sink.data == NULL:
        free(sink)
        return NULL
    return sink


cdef void brunsli_sink_del(brunsli_sink_t *sink) noexcept nogil:
    """Free Brunsli sink."""
    if sink != NULL:
        free(sink.data)
        free(sink)


cdef size_t brunsli_sink_write(
    void *brunsli_sink_ptr, const uint8_t *src, size_t size
) noexcept nogil:
    """Brunsli callback function for writing to sink."""
    cdef:
        uint8_t *tmp
        size_t newsize
        brunsli_sink_t *sink = <brunsli_sink_t*>brunsli_sink_ptr

    if sink == NULL or size == 0:
        return 0
    if size > sink.size - sink.offset:
        # output stream too small; realloc
        if sink.offset > SIZE_MAX // 4 or size > SIZE_MAX // 4:
            return 0
        # always over-allocate to avoid repeated reallocations
        newsize = _align_size_t(sink.offset + size + (sink.offset + size) // 4)
        tmp = <uint8_t*>realloc(<void*>sink.data, newsize)
        if tmp == NULL:
            return 0
        sink.data = tmp
        sink.size = newsize
    memcpy(<void*>&(sink.data[sink.offset]), <const void*>src, size)
    sink.offset += size
    if sink.offset > sink.byteswritten:
        sink.byteswritten = sink.offset
    return size
