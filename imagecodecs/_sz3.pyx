# imagecodecs/_sz3.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2024-2027, Christoph Gohlke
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

"""SZ3 codec for the imagecodecs package."""

include '_shared.pxi'

from sz3c cimport *


class SZ3:
    """SZ3 error-bounded lossy array-bytes codec for floating-point arrays.

    SZ3 predicts values from their neighbors and quantizes the prediction
    errors to meet absolute, relative, or combined error bounds.

    Implemented using the `SZ3`_ library.

    See also :py:class:`SPERR`, :py:class:`ZFP`, and :py:class:`LERC`.

    """

    available = True

    class MODE(enum.IntEnum):
        """SZ3 codec error bound modes."""

        ABS = 0
        REL = 1
        # VR_REL = 1
        ABS_AND_REL = 2
        ABS_OR_REL = 3
        # PSNR = 4
        # NORM = 5
        # PW_REL = 10
        # ABS_AND_PW_REL = 11
        # ABS_OR_PW_REL = 12
        # REL_AND_PW_REL = 13
        # REL_OR_PW_REL = 14


class Sz3Error(RuntimeError):
    """SZ3 codec exception."""


def sz3_version():
    """Return sz3 library version."""
    return 'sz3 3.4.0'


def sz3_check(const uint8_t[::1] data not None, /):
    """Return whether data is SZ3 encoded or None if unknown."""
    return _startswith(data, b'\x10\xf3\x42\xf3')


def sz3_encode(
    data,
    /,
    mode=None,
    abs=None,
    rel=None,
    *,
    out=None,
):
    """Return SZ3 encoded data.

    Parameters:
        data:
            Data to encode.
            Must be float32 or float64 with 1 to 5 dimensions.
        mode:
            Error bound mode.
            Defaults to :py:attr:`~SZ3.MODE.ABS`.
        abs:
            Absolute error bound.
            Defaults to ``0.0``.
        rel:
            Relative error bound.
            Defaults to ``0.0``.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Unsupported data dtype or ndim, or output is too small.
        Sz3Error:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        unsigned char *buffer = NULL
        size_t r1, r2, r3, r4, r5
        size_t outSize = 0
        ssize_t dstsize
        double absErrBound = 0.0 if abs is None else abs
        double relBoundRatio = 0.0 if rel is None else rel
        double pwrBoundRatio = 0.0  # if pwr is None else pwr
        int errBoundMode, dataType

    errBoundMode = _enum_value(mode, SZ3.MODE, SZ3.MODE.ABS)

    if src.dtype == numpy.float32:
        dataType = SZ_FLOAT
    elif src.dtype == numpy.float64:
        dataType = SZ_DOUBLE
    # elif src.dtype == numpy.uint8:
    #     dataType = SZ_UINT8
    # elif src.dtype == numpy.int8:
    #     dataType = SZ_INT8
    # elif src.dtype == numpy.uint16:
    #     dataType = SZ_UINT16
    # elif src.dtype == numpy.int16:
    #     dataType = SZ_INT16
    # elif src.dtype == numpy.uint32:
    #     dataType = SZ_UINT32
    # elif src.dtype == numpy.int32:
    #     dataType = SZ_INT32
    # elif src.dtype == numpy.uint64:
    #     dataType = SZ_UINT64
    # elif src.dtype == numpy.int64:
    #     dataType = SZ_INT64
    else:
        raise ValueError(f'data dtype={src.dtype} not supported')

    r1 = r2 = r3 = r4 = r5 = 0
    if src.ndim == 1:
        r1 = src.shape[0]
    elif src.ndim == 2:
        r1 = src.shape[1]
        r2 = src.shape[0]
    elif src.ndim == 3:
        r1 = src.shape[2]
        r2 = src.shape[1]
        r3 = src.shape[0]
    elif src.ndim == 4:
        r1 = src.shape[3]
        r2 = src.shape[2]
        r3 = src.shape[1]
        r4 = src.shape[0]
    elif src.ndim == 5:
        r1 = src.shape[4]
        r2 = src.shape[3]
        r3 = src.shape[2]
        r4 = src.shape[1]
        r5 = src.shape[0]
    else:
        raise ValueError(f'data ndim={src.ndim} not supported')

    with nogil:
        buffer = SZ_compress_args(
            dataType,
            <void*>src.data,
            &outSize,
            errBoundMode,
            absErrBound,
            relBoundRatio,
            pwrBoundRatio,
            r5,
            r4,
            r3,
            r2,
            r1,
        )

    if buffer == NULL:
        raise Sz3Error('SZ_compress_args returned NULL')

    try:
        out, dstsize, outgiven, outtype = _parse_output(out)
        if out is None:
            if 0 <= dstsize < <ssize_t>outSize:
                raise ValueError('output too small')
            out = _create_output(outtype, outSize)

        dst = out
        dstsize = dst.shape[0]
        if dstsize < <ssize_t>outSize:
            raise ValueError('output too small')

        memcpy(<void*>dst._data, <const void*>buffer, <size_t>outSize)
    finally:
        free_buf(buffer)

    del dst
    return _return_output(out, dstsize, outSize, outgiven)


def sz3_decode(
    data,
    /,
    shape,
    dtype,
    *,
    out=None,
):
    """Return decoded SZ3 data.

    Parameters:
        data:
            Data to decode.
        shape:
            Shape of the decoded array.
        dtype:
            Data type of the decoded array, float32 or float64.
        out:
            Optional output array.

    Returns:
        Decoded array, or ``out`` if provided.

    Raises:
        ValueError:
            Data is None, attempt to transform in-place, unsupported dtype
            or shape, or shape does not match encoded data.
        Sz3Error:
            Header or payload is invalid, or decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        numpy.ndarray dst
        void *buffer = NULL
        size_t r1, r2, r3, r4, r5
        size_t byteLength = <size_t>src.shape[0]
        size_t dstlen, pos, ndims, bitwidth
        uint64_t payloadsize
        size_t num
        ssize_t ndim
        int dataType

    if data is None:
        raise ValueError('input data is None')

    if out is not None and data is out:
        raise ValueError('cannot transform in-place')

    if dtype is None:
        raise ValueError(f'{dtype=!r} not supported')
    dtype = numpy.dtype(dtype)
    if isinstance(out, numpy.ndarray) and (
        out.dtype.newbyteorder('=') != dtype.newbyteorder('=')
    ):
        raise ValueError(f'invalid {out.dtype=}, {dtype=}')
    dstdtype = dtype
    dtype = dtype.newbyteorder('=')
    if dtype == numpy.float32:
        dataType = SZ_FLOAT
    elif dtype == numpy.float64:
        dataType = SZ_DOUBLE
    # elif dtype == numpy.uint8:
    #     dataType = SZ_UINT8
    # elif dtype == numpy.int8:
    #     dataType = SZ_INT8
    # elif dtype == numpy.uint16:
    #     dataType = SZ_UINT16
    # elif dtype == numpy.int16:
    #     dataType = SZ_INT16
    # elif dtype == numpy.uint32:
    #     dataType = SZ_UINT32
    # elif dtype == numpy.int32:
    #     dataType = SZ_INT32
    # elif dtype == numpy.uint64:
    #     dataType = SZ_UINT64
    # elif dtype == numpy.int64:
    #     dataType = SZ_INT64
    else:
        raise ValueError(f'{dtype=!r} not supported')

    if isinstance(shape, int | numpy.integer):
        shape = (int(shape),)
    else:
        shape = tuple(shape)
    ndim = len(shape)
    size = 1
    for i in shape:
        if i <= 0:
            raise ValueError(f'invalid {shape=}')
        size *= i

    # library allocates output from shape but writes the encoded count
    if byteLength < 27 or not _startswith(src, b'\x10\xf3\x42\xf3'):
        raise Sz3Error('invalid SZ3 header')
    memcpy(&payloadsize, &src[8], 8)
    if payloadsize > byteLength - 27:
        raise Sz3Error('invalid SZ3 payload size')
    pos = 16 + <size_t>payloadsize
    ndims = src[pos + 1]
    bitwidth = src[pos + 2]
    if ndims < 1 or ndims > 4 or bitwidth > 64:
        raise Sz3Error('invalid SZ3 configuration')
    pos += 3 + (ndims * bitwidth + 7) // 8
    if pos + sizeof(size_t) > byteLength:
        raise Sz3Error('invalid SZ3 configuration')
    # SZ3 serializes num as platform size_t
    memcpy(&num, &src[pos], sizeof(size_t))
    if num != size:
        raise ValueError(f'{shape=} does not match {num} encoded elements')

    r1 = r2 = r3 = r4 = r5 = 0
    if ndim == 1:
        r1 = shape[0]
    elif ndim == 2:
        r1 = shape[1]
        r2 = shape[0]
    elif ndim == 3:
        r1 = shape[2]
        r2 = shape[1]
        r3 = shape[0]
    elif ndim == 4:
        r1 = shape[3]
        r2 = shape[2]
        r3 = shape[1]
        r4 = shape[0]
    elif ndim == 5:
        r1 = shape[4]
        r2 = shape[3]
        r3 = shape[2]
        r4 = shape[1]
        r5 = shape[0]
    else:
        raise ValueError(f'{len(shape)=} not supported')

    with nogil:
        buffer = SZ_decompress(
            dataType,
            <unsigned char*>src._data,
            byteLength,
            r5,
            r4,
            r3,
            r2,
            r1,
        )

    if buffer == NULL:
        raise Sz3Error('SZ_decompress returned NULL')

    try:
        out = _create_array(out, shape, dstdtype)
        dst = out
        dstlen = <size_t>dst.nbytes
        with nogil:
            memcpy(<void*>dst.data, <const void*>buffer, dstlen)
    finally:
        free_buf(buffer)

    if not dst.dtype.isnative:
        # library writes native byte order
        dst.byteswap(inplace=True)

    return out
