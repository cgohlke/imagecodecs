# imagecodecs/_lerc.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2020-2027, Christoph Gohlke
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

"""LERC codec for the imagecodecs package."""

include '_shared.pxi'

from lerc cimport *

from . import zlib_decode, zlib_encode, zstd_decode, zstd_encode


class LERC:
    """LERC array-bytes codec for error-bounded compression of integer and
    floating-point rasters.

    LERC (Limited Error Raster Compression) guarantees a maximum absolute
    error per pixel, or is lossless with a zero error bound.
    Blobs can store valid-pixel masks and can additionally be compressed
    with Deflate or Zstandard, as in GeoTIFF files with TIFF Compression 34887.
    Decoding also accepts legacy LERC1 blobs.

    Implemented using the `LERC`_ library.

    See also :py:class:`ZFP`, :py:class:`SZ3`, and :py:class:`SPERR`.

    """

    available = True


class LercError(RuntimeError):
    """LERC codec exception."""

    def __init__(self, func, err):
        msg = {
            Ok: 'Ok',
            Failed: 'Failed',
            WrongParam: 'WrongParam',
            BufferTooSmall: 'BufferTooSmall',
            NaN: 'NaN',
            HasNoData: 'HasNoData',
            DimensionsTooLarge: 'DimensionsTooLarge',
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def lerc_version():
    """Return LERC library version."""
    return 'lerc {}.{}.{}'.format(
        LERC_VERSION_MAJOR, LERC_VERSION_MINOR, LERC_VERSION_PATCH
    )


def lerc_check(const uint8_t[::1] data not None, /):
    """Return whether data is LERC encoded or None if unknown."""
    return _startswith(data, b'Lerc2') or _startswith(data, b'CntZImage')


def lerc_encode(
    data,
    /,
    level=None,
    *,
    masks=None,
    version=None,
    planar=None,
    compression=None,
    compressionargs=None,
    out=None,
):
    """Return LERC encoded image.

    Parameters:
        data:
            Image to encode.
        level:
            Maximum absolute error allowed in the compressed data.
            Defaults to ``0`` (lossless).
        masks:
            Boolean array of valid pixels, with the shape of the data.
            By default, all pixels are valid.
        version:
            LERC codec version to encode with.
            Defaults to ``4``.
        planar:
            Data of three dimensions is planar, with bands first.
            Defaults to ``False``, with samples as the last dimension.
        compression:
            Additional compression of the encoded blob.
            By default, no additional compression is applied.
        compressionargs:
            Keyword arguments passed to the additional compression function.
            By default, no arguments are passed.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Data dtype, shape, or masks are invalid or not supported,
            or compression is not supported.
        LercError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        numpy.ndarray msk
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        unsigned char *pValidBytes = NULL
        lerc_status ret
        unsigned int nBytesWritten
        unsigned int dataType
        int nDepth = 1
        int nCols = 1
        int nRows = 1
        int nBands = 1
        int nMasks = 0
        int iversion = 4 if version is None else version
        double maxZErr = _default_value(level, 0.0, 0.0, None)
        unsigned int blobSize
        int ndim = src.ndim
        int i

    compressout = None
    if compression is not None:
        if compression not in {'zstd', 'deflate'}:
            raise ValueError(f'{compression=!r} not supported')
        compressout = out
        out = None

    if src.dtype == numpy.uint8:
        dataType = dt_uchar
    elif src.dtype == numpy.uint16:
        dataType = dt_ushort
    elif src.dtype == numpy.int32:
        dataType = dt_int
    elif src.dtype == numpy.float32:
        dataType = dt_float
    elif src.dtype == numpy.float64:
        dataType = dt_double
    elif src.dtype == numpy.int8:
        dataType = dt_char
    elif src.dtype == numpy.int16:
        dataType = dt_short
    elif src.dtype == numpy.uint32:
        dataType = dt_uint
    else:
        raise ValueError('data type not supported by LERC')

    for i in range(ndim):
        if src.shape[i] > INT_MAX:
            raise ValueError('data shape too large for LERC')

    if ndim == 2:
        nRows = <int>src.shape[0]
        nCols = <int>src.shape[1]
    elif ndim == 3:
        if planar:
            nBands = <int>src.shape[0]
            nRows = <int>src.shape[1]
            nCols = <int>src.shape[2]
        else:
            nRows = <int>src.shape[0]
            nCols = <int>src.shape[1]
            nDepth = <int>src.shape[2]
    elif ndim == 4:
        nBands = <int>src.shape[0]
        nRows = <int>src.shape[1]
        nCols = <int>src.shape[2]
        nDepth = <int>src.shape[3]
    elif ndim == 1:
        nCols = <int>src.shape[0]
    else:
        raise ValueError('data shape not supported by LERC')

    if masks is not None:
        msk = numpy.asarray(masks, order='C')
        if msk.dtype != bool:
            raise ValueError('masks array must be of dtype bool')
        if msk.ndim == 2:
            nMasks = 1
            if msk.shape[0] != nRows or msk.shape[1] != nCols:
                raise ValueError('masks.shape does not match data')
        elif msk.ndim == 3:
            if msk.shape[0] != 1 and msk.shape[0] != nBands:
                raise ValueError('masks.shape does not match data')
            nMasks = <int>msk.shape[0]
            if msk.shape[1] != nRows or msk.shape[2] != nCols:
                raise ValueError('masks.shape does not match data')
        else:
            raise ValueError('invalid masks.shape')
        pValidBytes = <unsigned char*>msk.data

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None:
        if dstsize < 0:
            with nogil:
                ret = lerc_computeCompressedSizeForVersion(
                    <const void*>src.data,
                    iversion,
                    dataType,
                    nDepth,
                    nCols,
                    nRows,
                    nBands,
                    nMasks,
                    pValidBytes,
                    maxZErr,
                    &blobSize,
                )
            if ret != 0:
                raise LercError('lerc_computeCompressedSizeForVersion', ret)
            dstsize = <ssize_t>blobSize
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]
    blobSize = <unsigned int>min(<size_t>dstsize, <size_t>UINT32_MAX)

    with nogil:
        ret = lerc_encodeForVersion(
            <const void*>src.data,
            iversion,
            dataType,
            nDepth,
            nCols,
            nRows,
            nBands,
            nMasks,
            pValidBytes,
            maxZErr,
            <unsigned char*>dst._data,
            blobSize,
            &nBytesWritten,
        )
    if ret != 0:
        raise LercError('lerc_encodeForVersion', ret)

    del dst
    out = _return_output(out, dstsize, <ssize_t>nBytesWritten, outgiven)
    if compression is None:
        return out
    if compressionargs is None:
        compressionargs = {}
    if compression == 'zstd':
        return zstd_encode(out, out=compressout, **compressionargs)
    return zlib_encode(out, out=compressout, **compressionargs)


def lerc_decode(
    data,
    /,
    *,
    masks=None,
    out=None,
    bint _info=False,
):
    """Return decoded LERC image and optional masks.

    Parameters:
        data:
            LERC encoded image.
        masks:
            Output array for valid pixel masks.
            By default, return no masks.
        out:
            Optional output array.

    Returns:
        Decoded image.
        If masks are requested, a tuple of image and masks is returned.
        The masks are None if the blob contains no masks.

    Raises:
        TypeError:
            Data is None.
        ValueError:
            Attempt to transform in-place.
        RuntimeError:
            Blob is incomplete or has an invalid data type.
        LercError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        numpy.ndarray valid
        numpy.ndarray usesnodata
        numpy.ndarray nodatavalues
        const uint8_t[::1] src = data
        ssize_t srcsize
        unsigned int[11] infoArray
        double[3] dataRangeArray
        unsigned char *pValidBytes = NULL
        lerc_status ret
        # int version
        int nDepth
        int nCols
        int nRows
        int nBands
        int nMasks
        int nValidPixels
        unsigned int dataType
        unsigned int blobSize

    if data is None:
        raise TypeError('data must not be None')
    if data is out:
        raise ValueError('cannot transform in-place')

    compression = None
    if _startswith(src, b'Lerc2'):
        pass
    elif _startswith(src, b'CntZImage'):
        # Lerc1 decoder temporarily modifies input
        src = memoryview(data).tobytes()
    elif _startswith(src, b'\x28\xb5\x2f\xfd'):
        src = zstd_decode(data)
        compression = 'zstd'
    elif (
        _startswith(src, b'\x78\x9c')
        or _startswith(src, b'\x78\x5e')
        or _startswith(src, b'\x78\x01')
        or _startswith(src, b'\x78\xda')
    ):
        src = zlib_decode(data)
        compression = 'deflate'

    srcsize = src.shape[0]

    with nogil:
        ret = lerc_getBlobInfo(
            <const unsigned char*>src._data,
            <unsigned int>min(<size_t>srcsize, <size_t>UINT32_MAX),
            &infoArray[0],
            &dataRangeArray[0],
            11,
            3,
        )
    if ret != 0:
        raise LercError('lerc_getBlobInfo', ret)

    # version = infoArray[0]
    dataType = infoArray[1]
    nDepth = infoArray[2]
    nCols = infoArray[3]
    nRows = infoArray[4]
    nBands = infoArray[5]
    nValidPixels = infoArray[6]
    blobSize = infoArray[7]
    nMasks = infoArray[8]

    if <size_t>srcsize < <size_t>blobSize:
        raise RuntimeError('incomplete blob')

    if dataType == dt_char:
        dtype = numpy.int8
    elif dataType == dt_uchar:
        dtype = numpy.uint8
    elif dataType == dt_short:
        dtype = numpy.int16
    elif dataType == dt_ushort:
        dtype = numpy.uint16
    elif dataType == dt_int:
        dtype = numpy.int32
    elif dataType == dt_uint:
        dtype = numpy.uint32
    elif dataType == dt_float:
        dtype = numpy.float32
    elif dataType == dt_double:
        dtype = numpy.float64
    else:
        raise RuntimeError('invalid data type')

    if nBands > 1:
        if nDepth > 1:
            shape = nBands, nRows, nCols, nDepth
        else:
            shape = nBands, nRows, nCols
    elif nDepth > 1:
        shape = nRows, nCols, nDepth
    else:
        shape = nRows, nCols

    if _info:
        return {
            '_codec': 'lerc',
            'shape': shape,
            'dtype': numpy.dtype(dtype),
            'version': infoArray[0],
            'planar': nBands > 1 and nDepth == 1,
            'masks': nMasks,
            'validpixels': nValidPixels,
            'nodata': infoArray[10] != 0,
            'level': dataRangeArray[2],
            'zmin': dataRangeArray[0],
            'zmax': dataRangeArray[1],
            'compression': compression,
        }

    out = _create_array(
        out,
        shape,
        dtype,
        None,
        # nValidPixels is for the first band only
        nMasks > 0 or nValidPixels != <ssize_t>nRows * nCols,
    )
    dst = out

    usesnodata = numpy.empty(nBands, numpy.uint8)
    nodatavalues = numpy.empty(nBands, numpy.float64)

    if nMasks > 0:
        if nMasks <= 1:
            valid = _create_array(masks, (nRows, nCols), numpy.bool_)
        else:
            valid = _create_array(masks, (nMasks, nRows, nCols), numpy.bool_)
        pValidBytes = <unsigned char*>valid.data

    with nogil:
        ret = lerc_decode_4D(
            <const unsigned char*>src._data,
            blobSize,
            nMasks,
            pValidBytes,
            nDepth,
            nCols,
            nRows,
            nBands,
            dataType,
            <void*>dst.data,
            <unsigned char*>usesnodata.data,
            <double*>nodatavalues.data,
        )
    if ret != 0:
        raise LercError('lerc_decode_4D', ret)

    if masks is None or masks is False:
        return out
    elif nMasks > 0:
        return out, valid
    else:
        return out, None


def lerc_info(data, /):
    """Return information about LERC encoded data.

    Parameters:
        data:
            LERC encoded image.

    Returns:
        Blob properties, including ``shape``, ``dtype``, ``version``,
        and ``masks``.

    """
    return lerc_decode(data, _info=True)
