# imagecodecs/_ljpeg.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2021-2027, Christoph Gohlke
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

"""LJPEG codec for the imagecodecs package."""

include '_shared.pxi'

from lj92 cimport *


class LJPEG:
    """LJPEG array-bytes codec for lossless JPEG images, as used in DNG raw.

    LJPEG (lossless JPEG) images have one sample per pixel. Samples can be
    linearized or delinearized with lookup tables, as in DNG files.

    Implemented using modified `liblj92`_ from the mlrawviewer software.

    Specified in ITU-T T.81 and ISO/IEC 10918-1.

    See also :py:class:`JPEGSOF3` and :py:class:`JPEG`.

    """

    available = True


class LjpegError(RuntimeError):
    """LJPEG codec exception."""

    def __init__(self, func, err):
        msg = {
            LJ92_ERROR_NONE: 'LJ92_ERROR_NONE',
            LJ92_ERROR_CORRUPT: 'LJ92_ERROR_CORRUPT',
            LJ92_ERROR_NO_MEMORY: 'LJ92_ERROR_NO_MEMORY',
            LJ92_ERROR_BAD_HANDLE: 'LJ92_ERROR_BAD_HANDLE',
            LJ92_ERROR_TOO_WIDE: 'LJ92_ERROR_TOO_WIDE',
            LJ92_ERROR_ENCODER: 'LJ92_ERROR_ENCODER',
            LJ92_ERROR_UNSUPPORTED: 'LJ92_ERROR_UNSUPPORTED',
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def ljpeg_version():
    """Return liblj92 library version."""
    return 'liblj92 ' + LJ92_VERSION.decode()


def ljpeg_check(const uint8_t[::1] data not None, /):
    """Return whether data is LJPEG encoded image or None if unknown."""
    if data.shape[0] <= 10 or not _startswith(data, b'\xff\xd8'):
        return False
    return None


def ljpeg_encode(
    data,
    /,
    *,
    bitspersample=None,
    delinearize=None,
    out=None,
):
    """Return Lossless JPEG encoded image.

    Parameters:
        data:
            Image to encode.
            Must be a 2D or 3D array with one sample per pixel.
        bitspersample:
            Number of significant bits per sample.
            By default, the number of bits of the data type.
        delinearize:
            Lookup table to delinearize samples before encoding.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Invalid data shape or dtype, ``bitspersample``, or
            ``delinearize``.
            Output is too small.
        LjpegError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        numpy.ndarray table
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint16_t *delinearize_table = NULL
        ssize_t dstsize
        uint16_t *srcptr = NULL
        uint8_t *encoded = NULL
        int encoded_length = 0
        int delinearize_length = 0
        int width = 0
        int height = 0
        int bitdepth = 0
        int samples = <int>src.shape[2] if src.ndim == 3 else 1
        int ret = LJ92_ERROR_NONE

    if not (
        src.dtype in {numpy.uint8, numpy.uint16}
        and src.ndim in {2, 3}
        and samples == 1  # {1, 3, 4}  RGB does not work correctly
        and src.shape[0] <= INT32_MAX
        and src.shape[1] <= INT32_MAX
    ):
        raise ValueError('invalid data shape or dtype')

    src_dtype = src.dtype
    if src.dtype == numpy.uint8:
        src = src.astype(numpy.uint16)

    srcptr = <uint16_t*>src.data
    height = <int>src.shape[0]
    width = <int>src.shape[1]

    if bitspersample is None:
        bitdepth = src_dtype.itemsize * 8
    elif 8 <= bitspersample <= src_dtype.itemsize * 8:
        bitdepth = bitspersample
    else:
        raise ValueError(f'invalid {bitspersample=}')

    if delinearize is not None:
        table = numpy.asarray(delinearize, order='C')
        if table.ndim != 1 or table.dtype != numpy.uint16 or table.size == 0:
            raise ValueError('invalid delinearize shape or dtype')
        delinearize_table = <uint16_t*>table.data
        delinearize_length = <int>min(table.size, 65536)

    with nogil:
        ret = lj92_encode(
            srcptr,
            width,
            height,
            bitdepth,
            samples,
            width * samples,
            0,
            delinearize_table,
            delinearize_length,
            &encoded,
            &encoded_length,
        )
    if ret != LJ92_ERROR_NONE:
        if encoded != NULL:
            free(encoded)
        raise LjpegError('lj92_encode', ret)

    try:
        out, dstsize, outgiven, outtype = _parse_output(out)
        if out is None:
            if dstsize < 0:
                dstsize = <ssize_t>encoded_length
            out = _create_output(outtype, dstsize)

        dst = out
        dstsize = dst.shape[0]
        if dstsize < <ssize_t>encoded_length:
            raise ValueError(f'output too small {dstsize} < {encoded_length}')

        memcpy(<void*>dst._data, <const void*>encoded, encoded_length)
    finally:
        free(encoded)

    del dst
    return _return_output(out, dstsize, <ssize_t>encoded_length, outgiven)


def ljpeg_decode(
    data,
    /,
    *,
    linearize=None,
    out=None,
):
    """Return decoded Lossless JPEG image.

    Parameters:
        data:
            Lossless JPEG encoded image.
        linearize:
            Lookup table to linearize decoded samples.
            Must be a 1D uint16 array.
            By default, samples are not linearized.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Data is too large, or ``linearize`` has invalid shape or dtype.
            Attempt to transform in-place.
        LjpegError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        numpy.ndarray table
        const uint8_t[::1] src = data
        uint16_t *target = NULL
        uint16_t *linearize_table = NULL
        ssize_t srcsize = src.shape[0]
        int linearize_length = 0
        int width = 0
        int height = 0
        int bitdepth = 0
        int components = 0
        int ret = LJ92_ERROR_NONE
        bint uint8_output
        lj92 lj = NULL

    if data is out:
        raise ValueError('cannot transform in-place')

    if srcsize > INT32_MAX:
        raise ValueError('data too large')

    if linearize is not None:
        table = numpy.asarray(linearize, order='C')
        if table.ndim != 1 or table.dtype != numpy.uint16 or table.size == 0:
            raise ValueError('invalid linearize shape or dtype')
        linearize_table = <uint16_t*>table.data
        linearize_length = <int>min(table.size, 65536)

    with nogil:
        ret = lj92_open(
            &lj,
            <uint8_t*>src._data,
            <int>srcsize,
            &width,
            &height,
            &bitdepth,
            &components,
        )
    if ret != LJ92_ERROR_NONE:
        raise LjpegError('lj92_open', ret)

    try:
        if components > 1:
            shape = int(height), int(width), int(components)
        else:
            shape = int(height), int(width)

        uint8_output = bitdepth <= 8 and (
            linearize_table == NULL
            or table[: (<ssize_t>1) << bitdepth].max() <= 255
        )

        if not uint8_output:
            dst = _create_array(out, shape, numpy.uint16)
        else:
            dst = numpy.empty(shape, numpy.uint16)

        target = <uint16_t*>dst.data

        with nogil:
            ret = lj92_decode(
                lj,
                target,
                width * components,
                0,
                linearize_table,
                linearize_length,
            )
        if ret != LJ92_ERROR_NONE:
            raise LjpegError('lj92_decode', ret)
    finally:
        lj92_close(lj)

    if not uint8_output:
        return dst
    if out is None:
        return dst.astype(numpy.uint8)
    out = _create_array(out, shape, numpy.uint8)
    out[:] = dst
    return out
