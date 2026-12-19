# imagecodecs/_rgbe.pyx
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

"""RGBE codec for the imagecodecs package."""

include '_shared.pxi'

from imcd cimport imcd_strsearch
from rgbe cimport *


class RGBE:
    """RGBE  array-bytes codec for Radiance HDR images.

    RGBE (Red Green Blue Exponent) stores each pixel as three 8-bit mantissas
    with a shared 8-bit exponent, so encoding floating-point data is lossy.
    Scanlines can be run-length encoded, and the header is optional.

    Implemented using the modified `rgbe.c`_ library.

    Specified in the Radiance file format documentation.

    See also :py:class:`EXR`.

    """

    available = True

    class ORIENT(enum.IntFlag):
        """Image orientation flags."""

        IDENTITY = RGBE_ORIENT_IDENTITY
        FLIP_X = RGBE_ORIENT_FLIP_X
        FLIP_Y = RGBE_ORIENT_FLIP_Y
        TRANSPOSE = RGBE_ORIENT_TRANSPOSE


class RgbeError(RuntimeError):
    """RGBE codec exception."""

    def __init__(self, func, err=None):
        msg = {
            RGBE_RETURN_SUCCESS: 'RGBE_RETURN_SUCCESS',
            RGBE_RETURN_FAILURE: 'RGBE_RETURN_FAILURE',
            RGBE_READ_ERROR: 'RGBE_READ_ERROR',
            RGBE_WRITE_ERROR: 'RGBE_WRITE_ERROR',
            RGBE_FORMAT_ERROR: 'RGBE_FORMAT_ERROR',
            RGBE_MEMORY_ERROR: 'RGBE_MEMORY_ERROR',
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def rgbe_version():
    """Return RGBE library version."""
    return 'rgbe ' + RGBE_VERSION.decode()


def rgbe_check(const uint8_t[::1] data not None, /):
    """Return whether data is RGBE encoded image with header."""
    return _rgbe_has_header(data)


def rgbe_encode(
    data,
    /,
    *,
    header=None,
    rle=None,
    out=None,
):
    """Return RGBE encoded image.

    Parameters:
        data:
            Floating point image to encode.
            The last dimension must have size 3.
        header:
            Write RGBE header.
            Defaults to ``True``.
        rle:
            Use run-length encoding.
            Defaults to ``True``.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Invalid data shape, strides, or dtype, or output is too small.
        MemoryError:
            Stream allocation failed.
        RgbeError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        numpy.ndarray arr
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        ssize_t srcsize = src.nbytes
        ssize_t size = 0
        int dorle = -1 if rle is None else (1 if rle else 0)
        int dohdr = -1 if header is None else (1 if header else 0)
        int width = 1
        int height = 1
        int ret = RGBE_RETURN_SUCCESS
        rgbe_stream_t *stream
        # rgbe_header_info info

    if not (
        srcsize <= INT32_MAX
        and src.dtype.char == 'f'
        and src.ndim > 0
        and src.shape[src.ndim - 1] == 3
    ):
        raise ValueError('invalid data shape, strides, or dtype')

    if (
        not header
        and not rle
        and isinstance(out, numpy.ndarray)
        and out.dtype.char == 'B'
        and out.nbytes == srcsize // 3
    ):
        # write to compatible numpy array
        arr = _create_array(out, out.shape, numpy.uint8)
        size = arr.nbytes
        with nogil:
            stream = rgbe_stream_new(size, arr.data)
            if stream == NULL:
                raise MemoryError('rgbe_stream_new failed')
            ret = RGBE_WritePixels(
                stream, <const float*>src.data, <int>(size // 4)
            )
            rgbe_stream_del(stream)
        if ret != RGBE_RETURN_SUCCESS:
            raise RgbeError('RGBE_WritePixels', ret)
        del arr
        return out

    if dohdr == -1:
        dohdr = 1
        dorle = 1
    elif dohdr:
        dorle = 1
    elif dorle == -1:
        dorle = 0

    if src.ndim > 1:
        width = <int>src.shape[src.ndim - 2]
        height = <int>(src.size // (3 * width))

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None:
        if dstsize < 0:
            dstsize = <ssize_t>width * height * 4
            if dorle and 8 <= width <= 0x7FFF:
                # worst case: scanline marker and count byte per 128 bytes
                dstsize += <ssize_t>height * (4 + 4 * ((width + 127) // 128))
            if dohdr:
                dstsize += 256
        elif not dorle and dstsize < <ssize_t>width * height * 4:
            raise ValueError('output too small')
        out = _create_output(outtype, dstsize)
    dst = out
    dstsize = dst.shape[0]

    stream = rgbe_stream_new(dstsize, <char*>dst._data)
    if stream == NULL:
        raise MemoryError('rgbe_stream_new failed')

    try:
        with nogil:
            if dohdr:
                ret = RGBE_WriteHeader(stream, width, height, NULL)
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_WriteHeader', ret)
            if dorle:
                ret = RGBE_WritePixels_RLE(
                    stream, <const float*>src.data, width, height
                )
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_WritePixels_RLE', ret)
            else:
                ret = RGBE_WritePixels(
                    stream, <const float*>src.data, width * height
                )
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_WritePixels', ret)
            size = stream.pos
    finally:
        rgbe_stream_del(stream)

    del dst
    return _return_output(out, dstsize, size, outgiven)


def rgbe_decode(
    data,
    /,
    *,
    header=None,
    rle=None,
    out=None,
    bint _info=False,
):
    """Return decoded RGBE image.

    Parameters:
        data:
            Data to decode.
        header:
            Data has a header.
            By default, the header is detected.
        rle:
            Data is run-length encoded.
            By default, the encoding is detected.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place, no header found, input or output
            is too large, or data does not match output size.
        MemoryError:
            Stream allocation failed.
        RgbeError:
            Decoding failed.

    Notes:
        Pixels are returned in stored scanline order.
        Use the ``'orientation'`` returned by :py:func:`rgbe_info`
        to reorient the image.

    """
    cdef:
        numpy.ndarray dst
        numpy.ndarray arr
        const uint8_t[::1] src
        ssize_t srcsize
        ssize_t size = 0
        int dorle = -1 if rle is None else (1 if rle else 0)
        int width, height
        int ret = RGBE_RETURN_SUCCESS
        rgbe_stream_t *stream
        rgbe_header_info info

    if data is out:
        raise ValueError('cannot transform in-place')

    try:
        # bytes
        src = data
    except ValueError as exc:
        try:
            arr = numpy.asarray(data, order='C')
        except Exception:
            raise exc
        if arr.ndim == 1 and arr.dtype.char == 'B':
            # non-contiguous bytes
            src = arr
        elif _info:
            raise ValueError('no rgbe header found')
        else:
            # decode uint8 array of shape (..., 4)
            # no header, no rle
            if not (
                arr.ndim > 0
                and arr.shape[arr.ndim - 1] == 4
                and arr.dtype.char == 'B'
                and arr.nbytes <= INT32_MAX
            ):
                raise ValueError('data must be a uint8 RGBE image array')
            out = _create_array(
                out, (*(<object>arr).shape[: arr.ndim - 1], 3), numpy.float32
            )
            if out.dtype != numpy.float32:
                raise ValueError(f'invalid output dtype {out.dtype}')
            size = out.size // 3
            dst = out

            stream = rgbe_stream_new(arr.nbytes, <char*>arr.data)
            if stream == NULL:
                raise MemoryError('rgbe_stream_new failed')
            with nogil:
                ret = RGBE_ReadPixels(stream, <float*>dst.data, <int>size)
                rgbe_stream_del(stream)
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_ReadPixels', ret)

            del dst
            return out

    srcsize = src.shape[0]
    if srcsize > INT32_MAX:
        raise ValueError('input too large')

    if header is None:
        header = _rgbe_has_header(src)
    if _info and not header:
        raise ValueError('no rgbe header found')

    stream = rgbe_stream_new(srcsize, <char*>src._data)
    if stream == NULL:
        raise MemoryError('rgbe_stream_new failed')

    try:
        if header:
            ret = RGBE_ReadHeader(stream, &width, &height, &info)
            if ret != RGBE_RETURN_SUCCESS:
                raise RgbeError('RGBE_ReadHeader', ret)
            if _info:
                result = {
                    '_codec': 'rgbe',
                    'shape': (int(height), int(width), 3),
                    'dtype': numpy.dtype(numpy.float32),
                    'width': width,
                    'height': height,
                    'orientation': RGBE.ORIENT(info.orientation),
                }
                if info.valid & RGBE_VALID_PROGRAMTYPE:
                    result['programtype'] = (
                        bytes(info.programtype).split(b'\x00', 1)[0].decode()
                    )
                if info.valid & RGBE_VALID_GAMMA:
                    result['gamma'] = float(info.gamma)
                if info.valid & RGBE_VALID_EXPOSURE:
                    result['exposure'] = float(info.exposure)
                return result
            if dorle == -1:
                dorle = 1
            out = _create_array(
                out, (int(height), int(width), 3), numpy.float32
            )
            dst = out
        elif isinstance(out, numpy.ndarray):
            shape = _squeeze_shape(out.shape, 3)
            if not (
                len(shape) == 3 and shape[2] == 3 and out.nbytes <= INT32_MAX
            ):
                raise ValueError(
                    f'no rgbe header found {out.shape=} {out.dtype=}'
                )
            height = <int>shape[0]
            width = <int>shape[1]
            dst = _create_array(out, shape, numpy.float32)
        else:
            raise ValueError('no rgbe header found')

        if dst.dtype != numpy.float32:
            raise ValueError(f'invalid output dtype {dst.dtype}')

        with nogil:
            size = <ssize_t>width * <ssize_t>height * 4
            if dorle == -1:
                if <ssize_t>(stream.size - stream.pos) == size:
                    dorle = 0
                else:
                    dorle = 1
            elif dorle == 0:
                if <ssize_t>(stream.size - stream.pos) != size:
                    raise ValueError('data size does not match output size')

            if dorle != 0:
                ret = RGBE_ReadPixels_RLE(
                    stream, <float*>dst.data, width, height
                )
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_ReadPixels_RLE', ret)
            else:
                ret = RGBE_ReadPixels(
                    stream,
                    <float*>dst.data,
                    width * height,
                )
                if ret != RGBE_RETURN_SUCCESS:
                    raise RgbeError('RGBE_ReadPixels', ret)

            if stream.pos < stream.size:
                raise ValueError('not all input decoded')

    finally:
        rgbe_stream_del(stream)

    del dst
    return out


def rgbe_info(
    data,
    /,
    *,
    header=None,
    rle=None,
):
    """Return information about RGBE image.

    Parameters:
        data:
            Encoded data.
        header:
            Data has a header.
            By default, the header is detected.
        rle:
            Data is run-length encoded.
            By default, the encoding is detected.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``orientation``,
        and optional ``programtype``, ``gamma``, and ``exposure``.

    """
    return rgbe_decode(data, header=header, rle=rle, _info=True)


cdef bint _rgbe_has_header(const uint8_t[::1] src) noexcept:
    """Return whether data starts with magic or contains FORMAT line."""
    return (
        _startswith(src, b'#?')
        or imcd_strsearch(
            <const char*>src._data,
            <ssize_t>min(src.shape[0], 8192),
            'FORMAT=32-bit_rle_',
            18,
        )
        >= 0
    )
