# imagecodecs/_imcd.pyx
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

"""Codecs for the imagecodecs package.

- BFLOAT16 (Brain floating point)
- BITORDER
- BYTESHUFFLE
- DELTA
- DICOMRLE
- EER (Electron-Event Representation)
- FLOAT24 (24-bit floating point)
- FLOATPRED
- LZW (Lempel-Ziv-Welch)
- PACKBITS
- PACKINTS
- XOR

"""

include '_shared.pxi'

import cython

from imcd cimport *
from libc.math cimport ceil


cdef extern from 'numpy/arrayobject.h':
    int NPY_VERSION
    int NPY_FEATURE_VERSION


class IMCD:
    """IMCD codec constants."""

    available = True


class ImcdError(RuntimeError):
    """IMCD codec exception."""

    def __init__(self, func, err):
        msg = {
            None: 'NULL',
            IMCD_OK: 'IMCD_OK',
            IMCD_ERROR: 'IMCD_ERROR',
            IMCD_MEMORY_ERROR: 'IMCD_MEMORY_ERROR',
            IMCD_RUNTIME_ERROR: 'IMCD_RUNTIME_ERROR',
            IMCD_NOTIMPLEMENTED_ERROR: 'IMCD_NOTIMPLEMENTED_ERROR',
            IMCD_VALUE_ERROR: 'IMCD_VALUE_ERROR',
            IMCD_INPUT_CORRUPT: 'IMCD_INPUT_CORRUPT',
            IMCD_OUTPUT_TOO_SMALL: 'IMCD_OUTPUT_TOO_SMALL',
            IMCD_LZW_INVALID: 'IMCD_LZW_INVALID',
            IMCD_LZW_NOTIMPLEMENTED: 'IMCD_LZW_NOTIMPLEMENTED',
            IMCD_LZW_BUFFER_TOO_SMALL: 'IMCD_LZW_BUFFER_TOO_SMALL',
            IMCD_LZW_TABLE_TOO_SMALL: 'IMCD_LZW_TABLE_TOO_SMALL',
            IMCD_LZW_CORRUPT: 'IMCD_LZW_CORRUPT',
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def imcd_version():
    """Return imcd library version."""
    return f'imcd {IMCD_VERSION.decode()}'


def cython_version():
    """Return Cython version used to build extensions."""
    return f'cython {cython.__version__}'


def numpy_abi_version():
    """Return NumPy ABI version."""
    return f'numpy_abi 0x{NPY_VERSION:X}.{NPY_FEATURE_VERSION}'


def imcd_check(const uint8_t[::1] data not None, /):
    """Return whether data is encoded or None if unknown."""
    return None if data.shape[0] >= 0 else False


# Delta #######################################################################


class DELTA:
    """DELTA lossless array-array filter that differences adjacent elements.

    Floating-point values are differenced as unsigned integers of the same
    size rather than numerically, as in TIFF Predictor 2.
    Byte buffers are differenced bytewise.

    Implemented using the `imcd.c`_ library.

    Specified in TIFF 6.0.

    See also :py:class:`FLOATPRED` and :py:class:`XOR`.

    """

    available = True


DeltaError = ImcdError
delta_version = imcd_version
delta_check = imcd_check


def delta_encode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    out=None,
):
    """Return DELTA encoded data.

    Preserve byteorder.
    Integer arrays are differenced element-wise with wraparound.
    Floating-point arrays are differenced as unsigned integers of the same
    size (TIFF predictor 2 compatible).
    Byte buffers are differenced byte-wise.

    Parameters:
        data:
            Integer or floating-point array, or bytes-like object.
        axis:
            Array axis along which to difference.
            Defaults to last axis.
        dist:
            Differencing distance.
            Only 1 is supported.
        out:
            Optional output array or buffer.
            May be ``data`` for in-place operation.

    Returns:
        Differenced array of same shape and dtype as ``data``,
        or bytes for bytes-like ``data``.

    Raises:
        ValueError:
            ``data`` dtype, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not 1.
        DeltaError:
            Encoding failed.

    """
    return _delta(data, axis, dist, out, 0)


def delta_decode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    out=None,
):
    """Return decoded DELTA data.

    Preserve byteorder.
    Same as ``numpy.cumsum`` for integers.
    Integer arrays are summed element-wise with wraparound.
    Floating-point arrays are summed as unsigned integers of the same
    size (TIFF predictor 2 compatible).
    Byte buffers are summed byte-wise.

    Parameters:
        data:
            DELTA encoded integer or floating-point array,
            or bytes-like object.
        axis:
            Array axis along which to sum.
            Defaults to last axis.
        dist:
            Differencing distance.
            Only 1 is supported.
        out:
            Optional output array or buffer.
            May be ``data`` for in-place operation.

    Returns:
        Decoded array of same shape and dtype as ``data``,
        or bytes for bytes-like ``data``.

    Raises:
        ValueError:
            ``data`` dtype, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not 1.
        DeltaError:
            Decoding failed.

    """
    return _delta(data, axis, dist, out, 1)


cdef _delta(
    data,
    int axis,
    ssize_t dist,
    out,
    int decode,
):
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize
        ssize_t dstsize
        ssize_t srcstride
        ssize_t dststride
        ssize_t itemsize
        ssize_t ret = 0
        void *srcptr = NULL
        void *dstptr = NULL
        numpy.flatiter srciter
        numpy.flatiter dstiter
        bint isnative = True

    if dist != 1:
        raise NotImplementedError(f'{dist=} not implemented')  # TODO

    if isinstance(data, numpy.ndarray):
        if data.dtype.kind not in 'fiu':
            raise ValueError('not an integer or floating-point array')

        isnative = data.dtype.isnative

        # tifffile decodes predictors in-place into read-only buffers
        out = _create_array(
            out,
            data.shape,
            data.dtype,
            strides=None,
            zero=False,
            contig=False,
            writable=out is not data,
        )
        if out.shape != data.shape or out.dtype != data.dtype:
            raise ValueError('output is not compatible with data array')

        if not isnative:
            # imcd_delta requires native byteorder
            data = data.byteswap()
            data = data.view(data.dtype.newbyteorder())

        if axis < 0:
            axis = data.ndim + axis
        if axis < 0 or axis >= data.ndim:
            raise ValueError('invalid axis')

        srciter = numpy.PyArray_IterAllButAxis(data, &axis)
        dstiter = numpy.PyArray_IterAllButAxis(out, &axis)
        srcsize = data.shape[axis]
        dstsize = out.shape[axis]
        srcstride = data.strides[axis]
        dststride = out.strides[axis]
        itemsize = data.dtype.itemsize

        with nogil:
            while numpy.PyArray_ITER_NOTDONE(srciter):
                srcptr = numpy.PyArray_ITER_DATA(srciter)
                dstptr = numpy.PyArray_ITER_DATA(dstiter)
                ret = imcd_delta(
                    <void*>srcptr,
                    srcsize,
                    srcstride,
                    <void*>dstptr,
                    dstsize,
                    dststride,
                    itemsize,
                    decode,
                )
                if ret < 0:
                    break
                numpy.PyArray_ITER_NEXT(srciter)
                numpy.PyArray_ITER_NEXT(dstiter)
        if ret < 0:
            raise DeltaError('imcd_delta', ret)

        if not isnative:
            try:
                out = out.byteswap(True)
            except ValueError:  # read-only out, for example, out=data
                out = out.byteswap()

        return out

    src = _readable_input(data, out=None)  # allow in-place
    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = src.shape[0]
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]
    srcsize = src.shape[0]
    srcstride = 1
    dststride = 1
    itemsize = 1

    with nogil:
        ret = imcd_delta(
            <void*>src._data,
            srcsize,
            srcstride,
            <void*>dst._data,
            dstsize,
            dststride,
            itemsize,
            decode,
        )
    if ret < 0:
        raise DeltaError('imcd_delta', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


# XOR Delta ###################################################################


class XOR:
    """XOR lossless array-array filter that combines each element with its
    predecessor by bitwise exclusive or.

    Floating-point values are combined as unsigned integers of the same size.
    Byte buffers are encoded bytewise.

    Implemented using the `imcd.c`_ library.

    See also :py:class:`DELTA`.

    """

    available = True


XorError = ImcdError
xor_version = imcd_version
xor_check = imcd_check


def xor_encode(
    data,
    /,
    *,
    axis=-1,
    out=None,
):
    """Return XOR encoded data.

    Each element is XORed with its preceding element along ``axis``.
    Byte buffers are encoded byte-wise.

    Parameters:
        data:
            Integer or floating-point array, or bytes-like object.
        axis:
            Array axis along which to encode.
            Defaults to last axis.
        out:
            Optional output array or buffer.
            May be ``data`` for in-place operation.

    Returns:
        Encoded array of same shape and dtype as ``data``,
        or bytes for bytes-like ``data``.

    Raises:
        ValueError:
            ``data`` dtype, ``axis``, or ``out`` are invalid.
        XorError:
            Encoding failed.

    """
    return _xor(data, axis, out, 0)


def xor_decode(
    data,
    /,
    *,
    axis=-1,
    out=None,
):
    """Return decoded XOR data.

    Parameters:
        data:
            XOR encoded integer or floating-point array, or bytes-like object.
        axis:
            Array axis along which to decode.
            Defaults to last axis.
        out:
            Optional output array or buffer.
            May be ``data`` for in-place operation.

    Returns:
        Decoded array of same shape and dtype as ``data``,
        or bytes for bytes-like ``data``.

    Raises:
        ValueError:
            ``data`` dtype, ``axis``, or ``out`` are invalid.
        XorError:
            Decoding failed.

    """
    return _xor(data, axis, out, 1)


cdef _xor(
    data,
    int axis,
    out,
    int decode,
):
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize
        ssize_t dstsize
        ssize_t srcstride
        ssize_t dststride
        ssize_t itemsize
        ssize_t ret = 0
        void *srcptr = NULL
        void *dstptr = NULL
        numpy.flatiter srciter
        numpy.flatiter dstiter

    if isinstance(data, numpy.ndarray):
        if data.dtype.kind not in 'fiu':
            raise ValueError('not an integer or floating-point array')

        out = _create_array(
            out,
            data.shape,
            data.dtype,
            strides=None,
            zero=False,
            contig=False,
            writable=out is not data,
        )
        if out.shape != data.shape or out.dtype != data.dtype:
            raise ValueError('output is not compatible with data array')

        if axis < 0:
            axis = data.ndim + axis
        if axis < 0 or axis >= data.ndim:
            raise ValueError('invalid axis')

        srciter = numpy.PyArray_IterAllButAxis(data, &axis)
        dstiter = numpy.PyArray_IterAllButAxis(out, &axis)
        srcsize = data.shape[axis]
        dstsize = out.shape[axis]
        srcstride = data.strides[axis]
        dststride = out.strides[axis]

        itemsize = data.dtype.itemsize

        with nogil:
            while numpy.PyArray_ITER_NOTDONE(srciter):
                srcptr = numpy.PyArray_ITER_DATA(srciter)
                dstptr = numpy.PyArray_ITER_DATA(dstiter)
                ret = imcd_xor(
                    <void*>srcptr,
                    srcsize,
                    srcstride,
                    <void*>dstptr,
                    dstsize,
                    dststride,
                    itemsize,
                    decode,
                )
                if ret < 0:
                    break
                numpy.PyArray_ITER_NEXT(srciter)
                numpy.PyArray_ITER_NEXT(dstiter)
        if ret < 0:
            raise XorError('imcd_xor', ret)

        return out

    src = _readable_input(data, out=None)  # allow in-place
    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = src.shape[0]
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]
    srcsize = src.shape[0]
    srcstride = 1
    dststride = 1
    itemsize = 1

    with nogil:
        ret = imcd_xor(
            <void*>src._data,
            srcsize,
            srcstride,
            <void*>dst._data,
            dstsize,
            dststride,
            itemsize,
            decode,
        )
    if ret < 0:
        raise XorError('imcd_xor', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


# ByteShuffle Filter ##########################################################

# Separately pack bytes of values


class BYTESHUFFLE:
    """BYTESHUFFLE lossless array-bytes filter that groups the bytes of array
    elements by significance.

    The shuffled bytes can be differenced and ordered from most to least
    significant, which implements the TIFF floating-point predictor.
    The output is a byte sequence viewed as an array, not numbers.

    Implemented using the `imcd.c`_ library.

    See also :py:class:`FLOATPRED`, :py:class:`BITSHUFFLE`,
    and :py:class:`BLOSC`.

    """

    available = True


ByteshuffleError = ImcdError
byteshuffle_version = imcd_version
byteshuffle_check = imcd_check


def byteshuffle_encode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    delta=False,
    reorder=False,
    out=None,
):
    """Return byte-shuffled data.

    The output array should not be treated as numbers but as an encoded byte
    sequence viewed as a NumPy array with shape and dtype of the input data.

    Parameters:
        data:
            NumPy array with itemsize 2, 3, 4, or 8.
        axis:
            Array axis along which to shuffle.
            Must be the last or second to last axis.
            If second to last, the last axis contains interleaved samples.
            Defaults to last axis.
        dist:
            Differencing distance in number of samples: 1, 2, or 4.
        delta:
            Difference shuffled bytes.
        reorder:
            Order bytes from most to least significant according to
            dtype byteorder.
            Else, keep order of bytes in memory.
        out:
            Optional output array.

    Returns:
        Byte-shuffled data as array of same shape and dtype as ``data``.

    Raises:
        ValueError:
            ``data``, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not supported.
        ByteshuffleError:
            Encoding failed.

    """
    return _byteshuffle(data, axis, dist, delta, reorder, 0, out)


def byteshuffle_decode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    delta=False,
    reorder=False,
    out=None,
):
    """Return un-byte-shuffled data.

    The input array is not really an array of numbers but an encoded byte
    sequence viewed as a NumPy array of requested output shape and dtype.

    Parameters:
        data:
            Byte-shuffled data viewed as NumPy array of output shape and
            dtype with itemsize 2, 3, 4, or 8.
            Must be contiguous on dimensions >= ``axis``.
        axis:
            Array axis along which to unshuffle.
            Must be the last or second to last axis.
            If second to last, the last axis contains interleaved samples.
            Defaults to last axis.
        dist:
            Differencing distance in number of samples: 1, 2, or 4.
        delta:
            Undo differencing of shuffled bytes.
        reorder:
            Bytes are ordered from most to least significant according to
            dtype byteorder.
            Else, keep order of bytes in memory.
        out:
            Optional output array.
            Must be contiguous on dimensions >= ``axis``.

    Returns:
        Unshuffled array of same shape and dtype as ``data``.

    Raises:
        ValueError:
            ``data``, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not supported.
        ByteshuffleError:
            Decoding failed.

    """
    return _byteshuffle(data, axis, dist, delta, reorder, 1, out)


cdef _byteshuffle(
    data,
    int axis,
    ssize_t dist,
    bint delta,
    bint reorder,
    bint decode,
    out,
):
    cdef:
        void *srcptr = NULL
        void *dstptr = NULL
        numpy.flatiter srciter
        numpy.flatiter dstiter
        ssize_t srcsize
        ssize_t dstsize
        ssize_t srcstride
        ssize_t dststride
        ssize_t itemsize
        ssize_t samples
        ssize_t ret = 0
        char byteorder

    if not isinstance(data, numpy.ndarray):
        raise ValueError('not a NumPy array')

    # this needs to pass silently in tifffile
    # if data is out:
    #     raise ValueError('cannot transform in-place')
    # TODO: support in-place decoding
    if data is out:
        out = None

    out = _create_array(
        out, data.shape, data.dtype, strides=None, zero=False, contig=False
    )
    if out.shape != data.shape or out.dtype != data.dtype:
        raise ValueError('output is not compatible with data array')

    ndim = data.ndim
    if ndim < 1:
        raise ValueError('cannot transform 0-dimensional array')
    axis = axis % ndim
    if ndim - axis > 2:
        raise ValueError(f'invalid {axis=}')

    samples = data.shape[axis + 1] if ndim - axis == 2 else 1

    if dist != 1 and dist != 2 and dist != 4:
        raise NotImplementedError(f'{dist=} not implemented')

    samples *= dist

    src = data.reshape((*data.shape[:axis], -1))
    dst = out.reshape(src.shape)

    if not reorder:
        byteorder = b'>'  # use order of bytes in data
    elif src.dtype.byteorder == '=':
        byteorder = IMCD_BOC
    else:
        byteorder = <char>ord(src.dtype.byteorder)

    srciter = numpy.PyArray_IterAllButAxis(src, &axis)
    dstiter = numpy.PyArray_IterAllButAxis(dst, &axis)
    itemsize = src.dtype.itemsize
    srcsize = src.shape[axis] * itemsize
    dstsize = dst.shape[axis] * itemsize
    srcstride = src.strides[axis]
    dststride = dst.strides[axis]
    if decode and srcstride != itemsize:
        raise ValueError('data not contiguous on dimensions >= axis')
    elif decode and dststride != itemsize:
        raise ValueError('output not contiguous on dimensions >= axis')

    with nogil:
        while numpy.PyArray_ITER_NOTDONE(srciter):
            srcptr = numpy.PyArray_ITER_DATA(srciter)
            dstptr = numpy.PyArray_ITER_DATA(dstiter)
            ret = imcd_byteshuffle(
                <void*>srcptr,
                srcsize,
                srcstride,
                <void*>dstptr,
                dstsize,
                dststride,
                itemsize,
                samples,
                byteorder,
                delta,
                decode,
            )
            if ret < 0:
                break
            numpy.PyArray_ITER_NEXT(srciter)
            numpy.PyArray_ITER_NEXT(dstiter)
    if ret < 0:
        raise ByteshuffleError('imcd_byteshuffle', ret)

    return out


# Floating Point Predictor ####################################################

# TIFF Technical Note 3. April 8, 2005.


class FLOATPRED:
    """FLOATPRED lossless array-bytes filter implementing the TIFF
    floating-point predictor.

    The bytes of each row are ordered from most to least significant, grouped
    by significance, and differenced, as in TIFF Predictor 3.
    The output is a byte sequence viewed as an array, not floating-point
    numbers.

    Implemented using the `imcd.c`_ library.

    Specified in Adobe Photoshop TIFF Technical Note 3.

    See also :py:class:`DELTA` and :py:class:`BYTESHUFFLE`.

    """

    available = True


FloatpredError = ImcdError
floatpred_version = imcd_version
floatpred_check = imcd_check


def floatpred_encode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    out=None,
):
    """Return floating-point predicted array.

    The output array should not be treated as floating-point numbers but as
    an encoded byte sequence viewed as a NumPy array with shape and dtype of
    the input data.

    Parameters:
        data:
            Floating-point array with itemsize 2, 3, 4, or 8.
        axis:
            Array axis along which to predict.
            Must be the last or second to last axis.
            If second to last, the last axis contains interleaved samples.
            Defaults to last axis.
        dist:
            Differencing distance in number of samples: 1, 2, or 4.
        out:
            Optional output array.

    Returns:
        Encoded data as array of same shape and dtype as ``data``.

    Raises:
        ValueError:
            ``data``, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not supported.
        FloatpredError:
            Encoding failed.

    """
    return _byteshuffle(data, axis, dist, True, True, False, out)


def floatpred_decode(
    data,
    /,
    *,
    axis=-1,
    dist=1,
    out=None,
):
    """Return un-predicted floating-point array.

    The input array is not really an array of floating-point numbers but an
    encoded byte sequence viewed as a NumPy array of requested output shape
    and dtype.

    Parameters:
        data:
            Encoded data viewed as NumPy array of output shape and dtype
            with itemsize 2, 3, 4, or 8.
            Must be contiguous on dimensions >= ``axis``.
        axis:
            Array axis along which to unpredict.
            Must be the last or second to last axis.
            If second to last, the last axis contains interleaved samples.
            Defaults to last axis.
        dist:
            Differencing distance in number of samples: 1, 2, or 4.
        out:
            Optional output array.
            Must be contiguous on dimensions >= ``axis``.

    Returns:
        Decoded floating-point array of same shape and dtype as ``data``.

    Raises:
        ValueError:
            ``data``, ``axis``, or ``out`` are invalid.
        NotImplementedError:
            ``dist`` is not supported.
        FloatpredError:
            Decoding failed.

    """
    return _byteshuffle(data, axis, dist, True, True, True, out)


# BitOrder Reversal ###########################################################


class BITORDER:
    """BITORDER array-array filter that reverses the order of bits within each
    byte.

    The transformation is its own inverse. It converts between MSB-first and
    LSB-first bit packing, as specified by the TIFF FillOrder tag.

    Implemented using the `imcd.c`_ library.

    See also :py:class:`PACKINTS`.

    """

    available = True


BitorderError = ImcdError
bitorder_version = imcd_version
bitorder_check = imcd_check


def bitorder_encode(
    data,
    /,
    *,
    out=None,
):
    """Return data with reversed bit-order in each byte.

    Parameters:
        data:
            Data to reverse bit-order of.
        out:
            Optional output array or buffer.
            May be ``data`` for in-place operation on writable arrays
            or buffers.

    Returns:
        Array of same shape and dtype as ``data``,
        or bytes for bytes-like ``data``, with reversed bit-order in each byte.
        Returns ``data`` if operating in-place.

    Raises:
        ValueError:
            ``data`` is not writable for in-place operation,
            or ``out`` is invalid.
        BitorderError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        uint8_t *srcptr = NULL
        uint8_t *dstptr = NULL
        ssize_t srcsize = 0
        ssize_t dstsize = 0
        ssize_t srcstride = 1
        ssize_t dststride = 1
        ssize_t itemsize = 1
        ssize_t ret = 0
        numpy.flatiter srciter
        numpy.flatiter dstiter
        int axis = -1

    if isinstance(data, numpy.ndarray):
        itemsize = data.dtype.itemsize
        if data is out:
            # in-place
            if data.dtype.hasobject:
                msg = f'invalid dtype={data.dtype!r}'
                raise ValueError(msg)
            if not numpy.PyArray_ISWRITEABLE(data):
                raise ValueError('data is not writable')

            if numpy.PyArray_ISCONTIGUOUS(data):
                srcptr = <uint8_t*>numpy.PyArray_DATA(data)
                srcsize = data.size * itemsize
                srcstride = itemsize
                with nogil:
                    ret = imcd_bitorder(
                        <uint8_t*>srcptr,
                        srcsize,
                        srcstride,
                        itemsize,
                        <uint8_t*>dstptr,
                        dstsize,
                        dststride,
                    )
                    if ret < 0:
                        raise BitorderError('imcd_bitorder', ret)
                return data

            srciter = numpy.PyArray_IterAllButAxis(data, &axis)
            srcsize = data.shape[axis] * itemsize
            srcstride = data.strides[axis]
            with nogil:
                while numpy.PyArray_ITER_NOTDONE(srciter):
                    srcptr = <uint8_t*>numpy.PyArray_ITER_DATA(srciter)
                    ret = imcd_bitorder(
                        <uint8_t*>srcptr,
                        srcsize,
                        srcstride,
                        itemsize,
                        <uint8_t*>dstptr,
                        dstsize,
                        dststride,
                    )
                    if ret < 0:
                        raise BitorderError('imcd_bitorder', ret)
                    numpy.PyArray_ITER_NEXT(srciter)
            return data

        out = _create_array(
            out, data.shape, data.dtype, strides=None, zero=False, contig=False
        )
        if out.shape != data.shape or out.dtype != data.dtype:
            raise ValueError('output is not compatible with data array')

        srciter = numpy.PyArray_IterAllButAxis(data, &axis)
        dstiter = numpy.PyArray_IterAllButAxis(out, &axis)
        srcsize = data.shape[axis] * itemsize
        dstsize = out.shape[axis] * itemsize
        srcstride = data.strides[axis]
        dststride = out.strides[axis]
        with nogil:
            while numpy.PyArray_ITER_NOTDONE(srciter):
                srcptr = <uint8_t*>numpy.PyArray_ITER_DATA(srciter)
                dstptr = <uint8_t*>numpy.PyArray_ITER_DATA(dstiter)
                ret = imcd_bitorder(
                    <uint8_t*>srcptr,
                    srcsize,
                    srcstride,
                    itemsize,
                    <uint8_t*>dstptr,
                    dstsize,
                    dststride,
                )
                if ret < 0:
                    raise BitorderError('imcd_bitorder', ret)
                numpy.PyArray_ITER_NEXT(srciter)
                numpy.PyArray_ITER_NEXT(dstiter)
        return out

    # contiguous byte buffers: bytes or bytearray

    if data is out:
        # in-place
        src = _inplace_input(data)
        srcsize = src.shape[0]
        with nogil:
            ret = imcd_bitorder(
                <uint8_t*>src._data,
                srcsize,
                1,
                1,
                <uint8_t*>src._data,
                srcsize,
                1,
            )
        if ret < 0:
            raise BitorderError('imcd_bitorder', ret)
        return data

    src = _readable_input(data, out=None)  # allow in-place
    srcsize = src.shape[0]
    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = srcsize
        out = _create_output(outtype, dstsize)
    dst = out
    dstsize = dst.shape[0]

    with nogil:
        ret = imcd_bitorder(
            <uint8_t*>src._data,
            srcsize,
            1,
            1,
            <uint8_t*>dst._data,
            dstsize,
            1,
        )
    if ret < 0:
        raise BitorderError('imcd_bitorder', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


bitorder_decode = bitorder_encode


# PackBits ####################################################################


class PACKBITS:
    """PACKBITS lossless bytes-bytes compressor using byte-oriented run-length
    encoding.

    PackBits encodes runs of repeated bytes and literal sequences, as stored
    in TIFF Compression 32773.

    Implemented using the `imcd.c`_ library.

    Specified in TIFF 6.0.

    See also :py:class:`DICOMRLE` and :py:class:`LZW`.

    """

    available = True


PackbitsError = ImcdError
packbits_version = imcd_version
packbits_check = imcd_check


def packbits_encode(
    data,
    /,
    *,
    axis=None,
    out=None,
):
    """Return PACKBITS encoded data.

    Parameters:
        data:
            Data to encode.
        axis:
            Array axis along which to separately encode runs.
            Trailing dimensions are merged.
            Defaults to last axis.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place, ``axis`` is invalid,
            or data array is not contiguous along ``axis``.
        PackbitsError:
            Encoding failed.

    """
    cdef:
        numpy.flatiter srciter
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint8_t *srcptr
        const uint8_t *dstptr
        ssize_t srcsize
        ssize_t dstsize
        ssize_t ret = 0
        bint isarray = isinstance(data, numpy.ndarray)
        int axis_ = 0

    if data is out:
        raise ValueError('cannot transform in-place')

    if isarray:
        data = _array_input(
            data, None, dtype=None, contig=True, empty=False, native=False
        )
        if axis is None:
            axis = data.ndim - 1
        elif axis < 0:
            axis = data.ndim + axis
        if axis < 0 or axis >= data.ndim:
            raise ValueError('invalid axis')
        if axis < data.ndim - 1:
            # merge trailing dimensions
            data = data.reshape((*data.shape[:axis], -1))
        axis_ = axis
        if data.strides[axis_] != data.itemsize:
            raise ValueError(
                f'data array is not contiguous along axis {axis_}'
            )
    else:
        src = _readable_input(data)

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            if isarray:
                srcsize = data.shape[axis_] * data.itemsize
                if srcsize > 0:
                    dstsize = (
                        data.nbytes
                        // srcsize
                        * imcd_packbits_encode_size(srcsize)
                    )
                else:
                    dstsize = 0
            else:
                dstsize = imcd_packbits_encode_size(src.shape[0])
        out = _create_output(outtype, dstsize)

    dst = out  # must be contiguous bytes
    dstsize = dst.shape[0]

    if isarray and data.ndim > 1:
        srciter = numpy.PyArray_IterAllButAxis(data, &axis_)
        srcsize = data.shape[axis_] * data.itemsize
        dstptr = <const uint8_t*>dst._data
        with nogil:
            while numpy.PyArray_ITER_NOTDONE(srciter):
                srcptr = <uint8_t*>numpy.PyArray_ITER_DATA(srciter)
                ret = imcd_packbits_encode(
                    srcptr,
                    srcsize,
                    <uint8_t*>dstptr,
                    dstsize,
                )
                if ret == 0 and srcsize > 0:
                    ret = IMCD_OUTPUT_TOO_SMALL
                if ret < 0:
                    break
                dstptr = dstptr + ret
                dstsize -= ret
                numpy.PyArray_ITER_NEXT(srciter)
        if ret >= 0:
            ret = dstptr - <const uint8_t*>dst._data
    else:
        if isarray:
            src = _readable_input(data)
        srcsize = src.shape[0]
        with nogil:
            ret = imcd_packbits_encode(
                <const uint8_t*>src._data,
                srcsize,
                <uint8_t*>dst._data,
                dstsize,
            )
            if ret == 0 and srcsize > 0:
                ret = IMCD_OUTPUT_TOO_SMALL
    if ret < 0:
        raise PackbitsError('imcd_packbits_encode', ret)

    dstsize = dst.shape[0]
    del dst
    return _return_output(out, dstsize, ret, outgiven)


def packbits_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded PACKBITS data.

    Parameters:
        data:
            PACKBITS encoded data.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        PackbitsError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        ssize_t ret = 0

    if data is out:
        raise ValueError('cannot transform in-place')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            with nogil:
                dstsize = imcd_packbits_decode_size(
                    <const uint8_t*>src._data, srcsize
                )
            if dstsize < 0:
                raise PackbitsError('imcd_packbits_decode_size', dstsize)
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]

    with nogil:
        ret = imcd_packbits_decode(
            <const uint8_t*>src._data,
            srcsize,
            <uint8_t*>dst._data,
            dstsize,
            1,
        )
    if ret < 0:
        raise PackbitsError('imcd_packbits_decode', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def packbits_info(const uint8_t[::1] data not None, /):
    """Return information about PACKBITS encoded data.

    Parameters:
        data:
            PACKBITS encoded data.

    Returns:
        Decoded ``size``.

    """
    cdef:
        ssize_t dstsize

    with nogil:
        dstsize = imcd_packbits_decode_size(
            <const uint8_t*>data._data, data.shape[0]
        )
    if dstsize < 0:
        raise PackbitsError('imcd_packbits_decode_size', dstsize)

    return {'_codec': 'packbits', 'size': dstsize}


# DICOM RLE ###################################################################

# https://dicom.nema.org/medical/Dicom/current/output/chtml/part05/sect_8.2.2.html


class DICOMRLE:
    """DICOMRLE decode-only array-bytes codec for lossless DICOM images.

    DICOMRLE (DICOM run-length encoding) includes a 64-byte header that
    stores the offsets of up to 15 segments.
    Each segment  holds one byte of each sample, most significant byte first,
    compressed with a PackBits run-length scheme.
    Decoded samples are interleaved.

    Implemented using the `imcd.c`_ library.

    Specified in DICOM PS3.5 Annex G.

    See also :py:class:`PACKBITS`.

    """

    available = True


DicomrleError = ImcdError
dicomrle_version = imcd_version


ctypedef struct dicomrle_header:
    uint32_t segments
    uint32_t offset[15]


def dicomrle_check(const uint8_t[::1] data not None, /):
    """Return whether data is DICOMRLE encoded data or None if unknown."""
    cdef:
        ssize_t segment
        dicomrle_header header

    if data.shape[0] < 64:
        return False
    memcpy(<void*>&header, <const void*>data._data, 64)
    if header.segments == 0 or header.segments > 15 or header.offset[0] != 64:
        return False
    for segment in range(<ssize_t>header.segments):
        if (
            header.offset[segment] == 0
            or <ssize_t>header.offset[segment] >= data.shape[0]
        ):
            return False
    return True


def dicomrle_encode(
    data,
    /,
    *,
    out=None,
):
    """Return DICOMRLE encoded data (not implemented).

    Parameters:
        data:
            Data to encode.
        out:
            Optional output buffer.

    Raises:
        NotImplementedError:
            Always.

    """
    raise NotImplementedError('dicomrle_encode')


def dicomrle_decode(
    data,
    /,
    dtype,
    *,
    out=None,
    bint _info=False,
):
    """Return decoded DICOMRLE data.

    Parameters:
        data:
            DICOM RLE encoded data, including 64-byte header.
        dtype:
            Data type of decoded samples.
            The number of RLE segments must be a multiple of its itemsize.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.
        Samples are interleaved and in byte order of ``dtype``.

    Raises:
        ValueError:
            Attempt to transform in-place, or header or segments are invalid.
        DicomrleError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t itemsize, dstsize, decoded_size, size, ret, segment, offset
        bint byteswap = 0
        dicomrle_header header

    if data is out:
        raise ValueError('cannot transform in-place')

    if srcsize < 64:
        raise ValueError(f'invalid DICOM RLE size {srcsize} < 64')

    memcpy(<void*>&header, <const void*>src._data, 64)
    if header.segments == 0 or header.segments > 15 or header.offset[0] != 64:
        raise ValueError(f'invalid DICOM RLE {header.segments=}')
    for segment in range(<ssize_t>header.segments):
        if <ssize_t>header.offset[segment] >= srcsize or (
            segment > 0
            and header.offset[segment] <= header.offset[segment - 1]
        ):
            raise ValueError(f'invalid DICOM RLE offset of {segment=}')

    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    byteswap = itemsize > 1 and dtype.byteorder != '>'
    if header.segments % itemsize != 0:
        raise ValueError(f'{itemsize=} does not match {header.segments=}')

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None:
        if dstsize < 0:
            with nogil:
                dstsize = 0
                segment = 0
                while segment < <ssize_t>header.segments:
                    if <ssize_t>header.segments == segment + 1:
                        size = srcsize - <ssize_t>header.offset[segment]
                    else:
                        size = (
                            <ssize_t>header.offset[segment + 1]
                            - <ssize_t>header.offset[segment]
                        )
                    if size <= 0:
                        raise ValueError(f'invalid {size=} of {segment=}')
                    ret = imcd_packbits_decode_size(
                        &src[header.offset[segment]], size
                    )
                    if ret < 0:
                        raise DicomrleError('imcd_packbits_decode_size', ret)
                    # all decoded segments in a sample have the same size
                    dstsize += itemsize * ret
                    segment += itemsize
        if _info:
            return {
                '_codec': 'dicomrle',
                'size': dstsize,
                'dtype': dtype,
                'samples': header.segments // itemsize,
            }
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]

    with nogil:
        decoded_size = 0
        offset = 0
        segment = 0
        while segment < <ssize_t>header.segments:
            if <ssize_t>header.segments == segment + 1:
                size = srcsize - <ssize_t>header.offset[segment]
            else:
                size = (
                    <ssize_t>header.offset[segment + 1]
                    - <ssize_t>header.offset[segment]
                )
            if size <= 0:
                raise ValueError(f'invalid {segment=} {size=}')
            ret = imcd_packbits_decode(
                &src[header.offset[segment]],
                size,
                <uint8_t*>&dst[offset],
                max(0, dstsize - offset),
                itemsize,
            )
            if ret < 0:
                raise DicomrleError('imcd_packbits_decode', ret)
            decoded_size += ret
            offset += 1
            segment += 1
            if segment % itemsize == 0:
                offset = decoded_size

        if byteswap:
            imcd_swapbytes(
                <void*>dst._data, decoded_size // itemsize, itemsize
            )

    del dst
    return _return_output(out, dstsize, decoded_size, outgiven)


def dicomrle_info(
    data,
    /,
    dtype,
):
    """Return information about DICOMRLE encoded data.

    Parameters:
        data:
            DICOM RLE encoded data, including 64-byte header.
        dtype:
            Data type of decoded samples.
            The number of RLE segments must be a multiple of its itemsize.

    Returns:
        Decoded ``size``, ``dtype``, and number of ``samples``.

    """
    return dicomrle_decode(data, dtype, _info=True)


# Packed Integers #############################################################


class PACKINTS:
    """PACKINTS lossless array-bytes codec that packs integers of 1 to 32 or 64
    bits into byte streams.

    The default layout is the MSB-first bitstream of TIFF, with optional
    padding of runs to byte boundaries.
    The GenICam LSB-first layout, such as Mono12p, and the GigE Vision
    paired-pixel layout, such as Mono12Packed, are also supported.

    Implemented using the `imcd.c`_ library.

    See also :py:class:`BITORDER`.

    """

    available = True


PackintsError = ImcdError
packints_version = imcd_version
packints_check = imcd_check


def packints_encode(
    data,
    int bitspersample,
    /,
    *,
    bitorder=None,
    ssize_t runlen=0,
    out=None,
):
    """Return packed integers.

    Pack groups of integers from NumPy array into byte sequence.

    Parameters:
        data:
            Integer array to pack.
            Itemsize must fit ``bitspersample``.
            Must be little-endian uint16 if ``bitorder`` is specified.
        bitspersample:
            Number of bits per integer.
        bitorder:
            Packing scheme:

            - ``None`` (default):
              TIFF MSB-first continuous bitstream (bps 1-32 and 64).
            - ``'<'``:
              GenICam LSB-first continuous bitstream (bps 9-14).
              For example, MONO12p packed.
            - ``'>'``:
              GigE Vision MSB-first paired-pixel (bps 10 or 12).
              For example, MONO12 packed.
        runlen:
            Number of integers per run.
            Each run is padded to the next byte boundary.
            Defaults to all integers in one run.
            Not supported with ``bitorder``.
        out:
            Optional output buffer.

    Returns:
        Packed integers, or ``out`` if provided.

    Raises:
        ValueError:
            Parameters, ``data``, or ``out`` are invalid.
        PackintsError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        uint8_t *srcptr
        uint8_t *dstptr
        ssize_t srcsize
        ssize_t dstsize
        ssize_t items
        ssize_t bytesize, itemsize, rowsize, nrows, packed_size, i
        ssize_t ret = 0

    if data is out:
        raise ValueError('cannot transform in-place')

    if bitorder is not None:
        if bitorder not in ('<', '>'):
            raise ValueError(f'invalid {bitorder=!r}')
        if runlen != 0:
            raise ValueError('runlen is not supported with bitorder')

        src = _readable_input(data)
        srcsize = src.shape[0]
        items = srcsize // 2  # input is uint16 LE pairs

        if bitorder == '<':
            # GenICam LSB-first continuous bitstream
            if bitspersample < 9 or bitspersample > 14:
                raise ValueError('bitspersample out of range for lsb bitorder')
            packed_size = (items * bitspersample + 7) // 8
        else:
            # GigE Vision MSB-first paired-pixel
            if bitspersample != 10 and bitspersample != 12:
                raise ValueError(
                    'bitspersample must be 10 or 12 for msb bitorder'
                )
            if items % 2:
                raise ValueError(
                    'number of items must be even for msb bitorder'
                )
            packed_size = (items // 2) * 3

        out, dstsize, outgiven, outtype = _parse_output(out)
        if out is None:
            if dstsize < 0:
                dstsize = packed_size
            out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]

        if packed_size == 0:
            del dst
            return _return_output(out, dstsize, 0, outgiven)
        if dstsize < packed_size:
            raise ValueError('output buffer too small')

        if bitorder == '<':
            with nogil:
                ret = imcd_packints_encode_lsb(
                    <const uint8_t*>src._data,
                    srcsize,
                    <uint8_t*>dst._data,
                    items,
                    bitspersample,
                )
            if ret < 0:
                raise PackintsError('imcd_packints_encode_lsb', ret)
        else:
            with nogil:
                ret = imcd_packints_encode_msb(
                    <const uint8_t*>src._data,
                    srcsize,
                    <uint8_t*>dst._data,
                    items,
                    bitspersample,
                )
            if ret < 0:
                raise PackintsError('imcd_packints_encode_msb', ret)

        del dst
        return _return_output(out, dstsize, packed_size, outgiven)

    # TIFF MSB-first continuous bitstream (default)
    if bitspersample < 1 or (bitspersample > 32 and bitspersample != 64):
        raise ValueError(f'{bitspersample=} out of range')

    bytesize = <ssize_t>ceil(bitspersample / 8.0)
    itemsize = bytesize if bytesize < 3 else (8 if bytesize > 4 else 4)

    data = numpy.asarray(data, order='C')
    if data.dtype.itemsize != itemsize:
        raise ValueError('dtype.itemsize does not fit bitspersample')
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder('='))

    if runlen < 0:
        raise ValueError(f'invalid {runlen=}')
    if runlen == 0:
        runlen = data.size
    elif data.size % runlen:
        raise ValueError(f'{data.size=} is not a multiple of {runlen=}')

    # bytes per run, padded to the next byte boundary
    rowsize = <ssize_t>((<uint64_t>runlen * <uint64_t>bitspersample + 7) / 8)

    nrows = data.size // runlen if runlen > 0 else 0
    packed_size = nrows * rowsize

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None:
        if dstsize < 0:
            dstsize = packed_size
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    if packed_size == 0:
        del dst
        return _return_output(out, dstsize, 0, outgiven)

    if dstsize < packed_size:
        raise ValueError('output buffer too small')

    srcptr = <uint8_t*>numpy.PyArray_DATA(data)
    dstptr = <uint8_t*>dst._data
    srcsize = runlen * itemsize

    with nogil:
        for i from 0 <= i < nrows:
            ret = imcd_packints_encode(
                <const uint8_t*>srcptr,
                srcsize,
                dstptr,
                runlen,
                bitspersample,
            )
            if ret < 0:
                break
            srcptr += srcsize
            dstptr += rowsize

    if ret < 0:
        raise PackintsError('imcd_packints_encode', ret)

    del dst
    return _return_output(out, dstsize, packed_size, outgiven)


def packints_decode(
    data,
    dtype,
    int bitspersample,
    /,
    *,
    bitorder=None,
    ssize_t runlen=0,
    out=None,
    bint _info=False,
):
    """Return unpacked integers.

    Unpack groups of bits in byte sequence into NumPy array.

    Parameters:
        data:
            Packed integers.
        dtype:
            Data type of unpacked integers.
            Itemsize must fit ``bitspersample``.
            Must be uint16 if ``bitorder`` is specified.
        bitspersample:
            Number of bits per integer.
        bitorder:
            Packing scheme:

            - ``None`` (default):
              TIFF MSB-first continuous bitstream (bps 1-32 and 64).
            - ``'<'``:
              GenICam LSB-first continuous bitstream (bps 9-14).
              For example, MONO12p packed.
            - ``'>'``:
              GigE Vision MSB-first paired-pixel (bps 10 or 12).
              For example, MONO12 packed.
        runlen:
            Number of integers per run.
            Each run is padded to the next byte boundary.
            Defaults to all integers in one run.
            Not supported with ``bitorder``.
        out:
            Optional writable, contiguous output array of ``dtype``.

    Returns:
        Unpacked integers as 1D array of ``dtype``.

    Raises:
        ValueError:
            Parameters, ``data``, or ``out`` are invalid.
        PackintsError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        uint8_t *srcptr = <uint8_t*>src._data
        uint8_t *dstptr = NULL
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize = 0
        ssize_t items
        ssize_t rowsize, bytesize, itemsize, i
        ssize_t ret = 0
        uint64_t rowsize64, count64
        bint swap = False
        uint8_t *dstbase = NULL

    if data is out:
        raise ValueError('cannot transform in-place')

    if bitorder is not None:
        if bitorder not in ('<', '>'):
            raise ValueError(f'invalid {bitorder=!r}')
        if runlen != 0:
            raise ValueError('runlen is not supported with bitorder')

        dtype = numpy.dtype(dtype)
        if dtype != numpy.uint16:
            raise ValueError('dtype must be uint16 for lsb/msb bitorder')

        if bitorder == '<':
            # GenICam LSB-first continuous bitstream
            if bitspersample < 9 or bitspersample > 14:
                raise ValueError('bitspersample out of range for lsb bitorder')
            items = <ssize_t>((<uint64_t>srcsize * 8) // bitspersample)
        else:
            # GigE Vision MSB-first paired-pixel
            if bitspersample != 10 and bitspersample != 12:
                raise ValueError(
                    'bitspersample must be 10 or 12 for msb bitorder'
                )
            if srcsize % 3:
                raise ValueError(
                    'data size must be a multiple of 3 for msb bitorder'
                )
            items = (srcsize // 3) * 2

        if _info:
            return {
                '_codec': 'packints',
                'shape': (items,),
                'dtype': dtype,
                'bitspersample': bitspersample,
            }

        if out is None:
            out = numpy.empty(items, numpy.uint16)
        elif (
            not isinstance(out, numpy.ndarray)
            or out.dtype != numpy.uint16
            or out.size < items
            or not out.flags.writeable
        ):
            raise ValueError('invalid output type, size, or dtype')
        elif not numpy.PyArray_ISCONTIGUOUS(out):
            raise ValueError('output array is not contiguous')
        if items == 0:
            return out

        dstptr = <uint8_t*>numpy.PyArray_DATA(out)

        if bitorder == '<':
            with nogil:
                ret = imcd_packints_decode_lsb(
                    srcptr, srcsize, dstptr, items, bitspersample
                )
            if ret < 0:
                raise PackintsError('imcd_packints_decode_lsb', ret)
        else:
            with nogil:
                ret = imcd_packints_decode_msb(
                    srcptr, srcsize, dstptr, items, bitspersample
                )
            if ret < 0:
                raise PackintsError('imcd_packints_decode_msb', ret)

        return out

    # TIFF MSB-first continuous bitstream (default)
    if bitspersample < 1 or (bitspersample > 32 and bitspersample != 64):
        raise ValueError(f'{bitspersample=} out of range')

    bytesize = <ssize_t>ceil(bitspersample / 8.0)
    itemsize = bytesize if bytesize < 3 else (8 if bytesize > 4 else 4)

    if srcsize > <ssize_t>SSIZE_MAX / itemsize:
        raise ValueError('data size out of range')

    dtype = numpy.dtype(dtype)
    if dtype.hasobject:
        msg = f'invalid {dtype=}'
        raise ValueError(msg)
    if dtype.itemsize != itemsize:
        raise ValueError('dtype.itemsize does not fit bitspersample')

    if runlen < 0:
        raise ValueError(f'invalid {runlen=}')
    if runlen == 0:
        runlen = <ssize_t>((<uint64_t>srcsize * 8) / <uint64_t>bitspersample)

    # bytes per run, padded to the next byte boundary
    rowsize64 = (<uint64_t>runlen * <uint64_t>bitspersample + 7) // 8
    if rowsize64 > 0 and rowsize64 <= <uint64_t>srcsize:
        count64 = (<uint64_t>srcsize // rowsize64) * <uint64_t>runlen
        if count64 > <uint64_t>(SSIZE_MAX // itemsize):
            raise ValueError('data size out of range')
        rowsize = <ssize_t>rowsize64
        dstsize = <ssize_t>count64
    else:
        rowsize = 0
        dstsize = 0

    if _info:
        return {
            '_codec': 'packints',
            'shape': (dstsize,),
            'dtype': dtype,
            'bitspersample': bitspersample,
        }

    if out is None:
        out = numpy.empty(dstsize, dtype)
    elif (
        not isinstance(out, numpy.ndarray)
        or out.dtype != dtype
        or out.size < dstsize
        or not out.flags.writeable
    ):
        raise ValueError('invalid output type, size, or dtype')
    elif not numpy.PyArray_ISCONTIGUOUS(out):
        raise ValueError('output array is not contiguous')
    if dstsize == 0:
        return out

    dstptr = <uint8_t*>numpy.PyArray_DATA(out)
    dstbase = dstptr
    swap = not dtype.isnative

    with nogil:
        # work around "Converting to Python object not allowed without gil"
        # for i in range(0, dstsize, runlen):
        for i from 0 <= i < dstsize by runlen:
            ret = imcd_packints_decode(
                <const uint8_t*>srcptr,
                rowsize,
                dstptr,
                runlen,
                bitspersample,
            )
            if ret < 0:
                break
            srcptr += rowsize
            dstptr += runlen * itemsize

        if ret < 0:
            raise PackintsError('imcd_packints_decode', ret)

        if swap:
            imcd_swapbytes(<void*>dstbase, dstsize, itemsize)

    return out


def packints_info(
    data,
    dtype,
    int bitspersample,
    /,
    *,
    bitorder=None,
    ssize_t runlen=0,
):
    """Return information about packed integers.

    Parameters:
        data:
            Packed integers.
        dtype:
            Data type of unpacked integers.
            Itemsize must fit ``bitspersample``.
            Must be uint16 if ``bitorder`` is specified.
        bitspersample:
            Number of bits per integer.
        bitorder:
            Packing scheme: ``None``, ``'<'``, or ``'>'``.
        runlen:
            Number of integers per run.
            Defaults to all integers in one run.
            Each run is padded to the next byte boundary.
            Not supported with ``bitorder``.

    Returns:
        Array properties, including ``shape``, ``dtype``,
        and ``bitspersample``.

    """
    return packints_decode(
        data,
        dtype,
        bitspersample,
        bitorder=bitorder,
        runlen=runlen,
        _info=True,
    )


# 24-bit Floating Point #######################################################

# Adobe Photoshop(r) TIFF Technical Note 3. April 8, 2005

Float24Error = ImcdError
float24_version = imcd_version
float24_check = imcd_check


class FLOAT24:
    """FLOAT24 array-bytes codec that converts float32 arrays to 24-bit
    floating-point values.

    The 24-bit format has 1 sign bit, 7 exponent bits, and 16 significant
    bits, as used in TIFF files written by Adobe Photoshop.
    The conversion from float32 is lossy and reduces the range of values.
    Encoded values can be stored in either byte order.

    Implemented using the `imcd.c`_ library.

    Specified in Adobe Photoshop TIFF Technical Note 3.

    See also :py:class:`BFLOAT16`.

    """

    available = True

    class ROUND(enum.IntEnum):
        """FLOAT24 codec rounding types."""

        TONEAREST = FE_TONEAREST
        UPWARD = FE_UPWARD
        DOWNWARD = FE_DOWNWARD
        TOWARDZERO = FE_TOWARDZERO


def float24_encode(
    data,
    /,
    *,
    byteorder=None,
    rounding=None,
    out=None,
):
    """Return FLOAT24 encoded array.

    Parameters:
        data:
            float32 array in native byte order.
        byteorder:
            Byte order of encoded values.
            Defaults to native byte order.
        rounding:
            Rounding mode.
            Defaults to :py:attr:`~FLOAT24.ROUND.TONEAREST`.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            ``data``, ``byteorder``, or ``out`` are invalid.
        Float24Error:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize
        ssize_t dstsize
        ssize_t ret = 0
        char boc
        int feround = _enum_value(rounding, FLOAT24.ROUND, FE_TONEAREST)

    if data is out:
        raise ValueError('cannot transform in-place')

    data = numpy.asarray(data)
    if not data.dtype == numpy.float32:
        raise ValueError('not a numpy.float32 array with native byte order')

    srcsize = data.size

    if byteorder is None or byteorder == '=':
        boc = IMCD_BOC
    elif byteorder == '<':
        boc = b'<'
    elif byteorder == '>':
        boc = b'>'
    else:
        raise ValueError('invalid byteorder')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = srcsize * 3
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    if dstsize < srcsize * 3:
        raise ValueError('output buffer too short')

    src = _readable_input(data)  # TODO: use numpy iterator?

    with nogil:
        ret = imcd_float24_encode(
            <const uint8_t*>src._data,
            srcsize * 4,
            <uint8_t*>dst._data,
            boc == b'<',
            feround,
        )

    if ret < 0:
        raise Float24Error('imcd_float24_encode', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def float24_decode(
    data,
    /,
    *,
    byteorder=None,
    out=None,
):
    """Return decoded FLOAT24 array.

    Parameters:
        data:
            FLOAT24 encoded data.
            Size must be a multiple of 3.
        byteorder:
            Byte order of encoded values.
            Defaults to native byte order.
        out:
            Optional writable, contiguous, native float32 output array.

    Returns:
        Decoded values as 1D float32 array.

    Raises:
        ValueError:
            ``data``, ``byteorder``, or ``out`` are invalid.
        Float24Error:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t *srcptr = <const uint8_t*>src._data
        uint8_t *dstptr = NULL
        ssize_t srcsize = src.shape[0]
        ssize_t ret = 0
        char boc

    if data is out:
        raise ValueError('cannot transform in-place')

    if srcsize % 3 != 0:
        raise ValueError('data size not a multiple of 3')

    if byteorder is None or byteorder == '=':
        boc = IMCD_BOC
    elif byteorder == '<':
        boc = b'<'
    elif byteorder == '>':
        boc = b'>'
    else:
        raise ValueError('invalid byteorder')

    if out is None:
        out = numpy.empty(srcsize // 3, numpy.float32)
    elif (
        not isinstance(out, numpy.ndarray)
        or out.dtype != numpy.float32  # must be native
        or out.size < srcsize // 3
        or not out.flags.writeable
    ):
        raise ValueError('invalid output type, size, or dtype')
    elif not numpy.PyArray_ISCONTIGUOUS(out):
        raise ValueError('output array is not contiguous')
    if srcsize == 0:
        return out

    dstptr = <uint8_t*>numpy.PyArray_DATA(out)

    with nogil:
        ret = imcd_float24_decode(
            srcptr,
            srcsize,
            dstptr,
            boc == b'<',
        )

    if ret < 0:
        raise Float24Error('imcd_float24_decode', ret)
    return out


# 16-bit Brain Floating Point #################################################

# https://en.wikipedia.org/wiki/Bfloat16_floating-point_format

Bfloat16Error = ImcdError
bfloat16_version = imcd_version
bfloat16_check = imcd_check


class BFLOAT16:
    """BFLOAT16 (brain floating point) array-bytes codec that converts float32
    arrays to 16-bit floating-point values.

    The bfloat16 format keeps the 8-bit exponent of float32 and reduces the
    significand to 7 bits, so the conversion is lossy but preserves the range
    of values. Encoded values can be stored in either byte order.

    Implemented using the `imcd.c`_ library.

    See also :py:class:`FLOAT24` and :py:class:`QUANTIZE`.

    """

    available = True

    class ROUND(enum.IntEnum):
        """BFLOAT16 codec rounding types."""

        TONEAREST = FE_TONEAREST
        UPWARD = FE_UPWARD
        DOWNWARD = FE_DOWNWARD
        TOWARDZERO = FE_TOWARDZERO


def bfloat16_encode(
    data,
    /,
    *,
    byteorder=None,
    rounding=None,
    out=None,
):
    """Return BFLOAT16 encoded array.

    Parameters:
        data:
            float32 array in native byte order.
        byteorder:
            Byte order of encoded values.
            Defaults to native byte order.
        rounding:
            Rounding mode.
            Defaults to :py:attr:`~BFLOAT16.ROUND.TONEAREST`.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            ``data``, ``byteorder``, or ``out`` are invalid.
        Bfloat16Error:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize
        ssize_t dstsize
        ssize_t ret = 0
        char boc
        int feround = _enum_value(rounding, BFLOAT16.ROUND, FE_TONEAREST)

    if data is out:
        raise ValueError('cannot transform in-place')

    data = numpy.asarray(data)
    if not data.dtype == numpy.float32:
        raise ValueError('not a numpy.float32 array with native byte order')

    srcsize = data.size

    if byteorder is None or byteorder == '=':
        boc = IMCD_BOC
    elif byteorder == '<':
        boc = b'<'
    elif byteorder == '>':
        boc = b'>'
    else:
        raise ValueError('invalid byteorder')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = srcsize * 2
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    if dstsize < srcsize * 2:
        raise ValueError('output buffer too short')

    src = _readable_input(data)  # TODO: use numpy iterator?

    with nogil:
        ret = imcd_bfloat16_encode(
            <const uint8_t*>src._data,
            srcsize * 4,
            <uint8_t*>dst._data,
            boc == b'<',
            feround,
        )

    if ret < 0:
        raise Bfloat16Error('imcd_bfloat16_encode', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def bfloat16_decode(
    data,
    /,
    *,
    byteorder=None,
    out=None,
):
    """Return decoded BFLOAT16 array.

    Parameters:
        data:
            BFLOAT16 encoded data.
            Size must be a multiple of 2.
        byteorder:
            Byte order of encoded values.
            Defaults to native byte order.
        out:
            Optional writable, contiguous, native float32 output array.

    Returns:
        Decoded values as 1D float32 array.

    Raises:
        ValueError:
            ``data``, ``byteorder``, or ``out`` are invalid.
        Bfloat16Error:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t *srcptr = <const uint8_t*>src._data
        uint8_t *dstptr = NULL
        ssize_t srcsize = src.shape[0]
        ssize_t ret = 0
        char boc

    if data is out:
        raise ValueError('cannot transform in-place')

    if srcsize % 2 != 0:
        raise ValueError('data size not a multiple of 2')

    if byteorder is None or byteorder == '=':
        boc = IMCD_BOC
    elif byteorder == '<':
        boc = b'<'
    elif byteorder == '>':
        boc = b'>'
    else:
        raise ValueError('invalid byteorder')

    if out is None:
        out = numpy.empty(srcsize // 2, numpy.float32)
    elif (
        not isinstance(out, numpy.ndarray)
        or out.dtype != numpy.float32  # must be native
        or out.size < srcsize // 2
        or not out.flags.writeable
    ):
        raise ValueError('invalid output type, size, or dtype')
    elif not numpy.PyArray_ISCONTIGUOUS(out):
        raise ValueError('output array is not contiguous')
    if srcsize == 0:
        return out

    dstptr = <uint8_t*>numpy.PyArray_DATA(out)

    with nogil:
        ret = imcd_bfloat16_decode(
            srcptr,
            srcsize,
            dstptr,
            boc == b'<',
        )

    if ret < 0:
        raise Bfloat16Error('imcd_bfloat16_decode', ret)
    return out


# EER #########################################################################

# Electron-Event Representation
# EER file format documentation 3.0. Section 4. by M. Leichsenring. Mar 2023


class EER:
    """EER (Electron Event Representation) decode-only array-bytes codec for
    electron events recorded by direct electron detectors.

    An EER frame encodes the positions of individual electron events as runs of
    skipped pixels with optional sub-pixel positions. Decoding produces boolean
    event images or accumulates event counts, optionally at super-resolution.

    Implemented using the `imcd.c`_ library.

    Specified in the EER file format documentation 3.0 of Thermo Fisher
    Scientific.

    """

    available = True


EerError = ImcdError
eer_version = imcd_version


def eer_check(const uint8_t[::1] data not None, /):
    """Return whether data is EER encoded or None if unknown."""
    return None if data.shape[0] >= 0 else False


def eer_decode(
    data,
    /,
    shape,
    uint32_t skipbits,
    uint32_t horzbits,
    uint32_t vertbits,
    *,
    uint32_t superres=0,
    out=None,
):
    """Return decoded EER image.

    Parameters:
        data:
            EER encoded frame.
        shape:
            Shape (height, width) of decoded image,
            including super-resolution factors.
        skipbits:
            Number of bits encoding pixel skips (4 to 14).
        horzbits:
            Number of bits encoding horizontal sub-pixel position (1 to 4).
        vertbits:
            Number of bits encoding vertical sub-pixel position (1 to 4).
        superres:
            Number of sub-pixel bits used for super-resolution.
            Defaults to ``0`` (no super-resolution).
        out:
            Optional output array of ``shape``.
            If uint16, electron events are added to existing counts.
            Else, bool.

    Returns:
        Decoded electron events as boolean array,
        or event counts in uint16 ``out`` array.

    Raises:
        ValueError:
            Attempt to transform in-place, bit parameters are invalid,
            or ``shape`` is incompatible with super-resolution.
        EerError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        const uint8_t[::1] src = data
        ssize_t srcsize = src.shape[0]
        ssize_t ret = 0
        ssize_t height = shape[0]
        ssize_t width = shape[1]
        uint8_t *dstptr
        bint zero = out is None or isinstance(out, int | numpy.integer)

    if data is out:
        raise ValueError('cannot transform in-place')

    if not (
        3 < skipbits < 15
        and 0 < horzbits < 5
        and 0 < vertbits < 5
        and 8 < skipbits + horzbits + vertbits < 17
    ):
        raise ValueError(f'invalid {skipbits=}, {horzbits=}, or {vertbits=}')

    if superres and (
        height % (2 ** min(vertbits, superres))
        or width % (2 ** min(horzbits, superres))
    ):
        raise ValueError('shape not compatible with superresolution')

    if out is None or not (
        isinstance(out, numpy.ndarray) and out.dtype.char == 'H'
    ):
        out = _create_array(out, shape, numpy.bool_, strides=None, zero=zero)
    else:
        out = _create_array(out, shape, numpy.uint16, strides=None, zero=False)

    dst = out
    dstptr = <uint8_t*>dst.data

    if out.itemsize == 1:
        with nogil:
            ret = imcd_eer_decode(
                <const uint8_t*>src._data,
                srcsize,
                dstptr,
                height,
                width,
                skipbits,
                horzbits,
                vertbits,
                superres,
            )
        if ret < 0:
            raise EerError('imcd_eer_decode', ret)
        if out.dtype == numpy.bool_ and not zero:
            # events added to a provided bool array must stay 0 or 1
            numpy.minimum(out.view(numpy.uint8), 1, out=out.view(numpy.uint8))
    else:
        with nogil:
            ret = imcd_eer_decode_u2(
                <const uint8_t*>src._data,
                srcsize,
                <uint16_t*>dstptr,
                height,
                width,
                skipbits,
                horzbits,
                vertbits,
                superres,
            )
        if ret < 0:
            raise EerError('imcd_eer_decode_u2', ret)

    return out


def eer_encode(
    data,
    /,
    *,
    out=None,
):
    """Return EER encoded image (not implemented).

    Parameters:
        data:
            Image to encode.
        out:
            Optional output buffer.

    Raises:
        NotImplementedError:
            Always.

    """
    raise NotImplementedError('eer_encode')


# LZW #########################################################################

# Lempel-Ziv-Welch
# TIFF Revision 6, Section 13, June 3, 1992


class LZW:
    """LZW lossless bytes-bytes compressor in the TIFF variant.

    LZW (Lempel-Ziv-Welch), as stored in TIFF Compression 5, uses MSB-first
    codes of 9 to 12 bits and differs from the LZW variant in GIF.
    Decoding also supports the LSB-first codes written by early TIFF software.

    Implemented using the `imcd.c`_ library.

    Specified in TIFF 6.0.

    See also :py:class:`PACKBITS` and :py:class:`DEFLATE`.

    """

    available = True


LzwError = ImcdError
lzw_version = imcd_version


def lzw_check(const uint8_t[::1] data not None, /):
    """Return whether data is LZW encoded or None if unknown."""
    return data.shape[0] >= 2 and bool(
        imcd_lzw_check(<const uint8_t*>data._data, data.shape[0])
    )


def lzw_info(const uint8_t[::1] data not None, /):
    """Return information about LZW encoded data.

    Parameters:
        data:
            TIFF LZW encoded data.

    Returns:
        Decoded ``size``.

    """
    cdef:
        imcd_lzw_handle_t *handle = NULL
        ssize_t dstsize

    with nogil:
        handle = imcd_lzw_new()
        if handle == NULL:
            raise LzwError('imcd_lzw_new', None)
        dstsize = imcd_lzw_decode_size(
            handle, <const uint8_t*>data._data, data.shape[0]
        )
        imcd_lzw_del(handle)
        if dstsize < 0:
            raise LzwError('imcd_lzw_decode_size', dstsize)

    return {'_codec': 'lzw', 'size': dstsize}


def lzw_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded LZW data.

    Parameters:
        data:
            TIFF LZW encoded data.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        LzwError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        ssize_t ret = 0
        imcd_lzw_handle_t *handle = NULL

    if data is out:
        raise ValueError('cannot transform in-place')

    out, dstsize, outgiven, outtype = _parse_output(out)

    handle = imcd_lzw_new()
    if handle == NULL:
        raise LzwError('imcd_lzw_new', None)
    try:
        if out is None:
            if dstsize < 0:
                with nogil:
                    dstsize = imcd_lzw_decode_size(
                        handle, <const uint8_t*>src._data, srcsize
                    )
                if dstsize < 0:
                    raise LzwError('imcd_lzw_decode_size', dstsize)
            out = _create_output(outtype, dstsize)

        dst = _inplace_input(out) if outgiven else out
        dstsize = dst.shape[0]

        with nogil:
            ret = imcd_lzw_decode(
                handle,
                <const uint8_t*>src._data,
                srcsize,
                <uint8_t*>dst._data,
                dstsize,
            )
        if ret < 0:
            raise LzwError('imcd_lzw_decode', ret)
    finally:
        imcd_lzw_del(handle)

    del dst
    return _return_output(out, dstsize, ret, outgiven)


def lzw_encode(
    data,
    /,
    *,
    out=None,
):
    """Return LZW encoded data.

    Parameters:
        data:
            Data to encode.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        LzwError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        ssize_t ret = 0

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            dstsize = imcd_lzw_encode_size(srcsize)
            if dstsize < 0:
                raise LzwError(f'imcd_lzw_encode_size returned {dstsize}')
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    with nogil:
        ret = imcd_lzw_encode(
            <const uint8_t*>src._data,
            srcsize,
            <uint8_t*>dst._data,
            dstsize,
        )
    if ret < 0:
        raise LzwError('imcd_lzw_encode', ret)

    del dst
    return _return_output(out, dstsize, ret, outgiven)
