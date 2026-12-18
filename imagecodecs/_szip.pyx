# imagecodecs/_szip.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2023-2027, Christoph Gohlke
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

"""SZIP codec for the imagecodecs package."""

include '_shared.pxi'

from szlib cimport *


class SZIP:
    """SZIP lossless bytes-bytes compressor compatible with HDF5 Szip.

    SZIP implements the extended-Rice algorithm of the CCSDS lossless data
    compression standard. Decoding requires the parameters used for encoding,
    which can be derived from the HDF5 dataset properties.

    Implemented using the `libaec`_ library.

    Specified in CCSDS 121.0-B-3.

    See also :py:class:`AEC`.

    """

    available = True

    class OPTION_MASK(enum.IntEnum):  # IntFlag
        """SZIP codec flags."""

        ALLOW_K13 = SZ_ALLOW_K13_OPTION_MASK
        CHIP = SZ_CHIP_OPTION_MASK
        EC = SZ_EC_OPTION_MASK
        LSB = SZ_LSB_OPTION_MASK
        MSB = SZ_MSB_OPTION_MASK
        NN = SZ_NN_OPTION_MASK
        RAW = SZ_RAW_OPTION_MASK


class SzipError(RuntimeError):
    """SZIP codec exception."""

    def __init__(self, func, err):
        msg = (
            repr(err)
            if isinstance(err, str)
            else {
                SZ_OK: 'SZ_OK',
                SZ_OUTBUFF_FULL: 'SZ_OUTBUFF_FULL',
                SZ_NO_ENCODER_ERROR: 'SZ_NO_ENCODER_ERROR',
                SZ_PARAM_ERROR: 'SZ_PARAM_ERROR',
                SZ_MEM_ERROR: 'SZ_MEM_ERROR',
                AEC_STREAM_ERROR: 'AEC_STREAM_ERROR',
                AEC_DATA_ERROR: 'AEC_DATA_ERROR',
            }.get(err, f'unknown error {err!r}')
        )
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def szip_version():
    """Return libaec library version."""
    return (
        f'libaec {AEC_VERSION_MAJOR}.{AEC_VERSION_MINOR}.{AEC_VERSION_PATCH}'
    )


def szip_check(const uint8_t[::1] data not None, /):
    """Return whether data is SZIP encoded or None if unknown."""
    return None if data.shape[0] > 0 else False


def szip_encode(
    data,
    /,
    options_mask,
    pixels_per_block,
    bits_per_pixel,
    pixels_per_scanline,
    *,
    header=False,
    out=None,
):
    """Return SZIP encoded data.

    Parameters:
        data:
            Data to encode.
        options_mask:
            Option mask of encoder.
            See :py:func:`szip_params`.
        pixels_per_block:
            Number of pixels per block.
        bits_per_pixel:
            Number of bits per pixel.
        pixels_per_scanline:
            Number of pixels per scanline.
        header:
            Prefix output with 4-byte size of input.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Input is 2 GB or larger, invalid parameters,
            or output is too small.
        SzipError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        size_t dstlen
        SZ_com_t_s param
        uint8_t *pdst
        int offset = 4 if header else 0
        int ret

    if srcsize >= INT32_MAX:
        raise ValueError('src size exceeds 2 GB')

    param.options_mask = options_mask
    param.bits_per_pixel = bits_per_pixel
    param.pixels_per_block = pixels_per_block
    param.pixels_per_scanline = pixels_per_scanline

    if not 0 < param.pixels_per_block <= SZ_MAX_PIXELS_PER_BLOCK:
        raise ValueError(f'invalid pixels_per_block {param.pixels_per_block}')
    if not (0 < param.bits_per_pixel <= 32 or param.bits_per_pixel == 64):
        raise ValueError(f'invalid bits_per_pixel {param.bits_per_pixel}')
    if not 0 < param.pixels_per_scanline <= SZ_MAX_PIXELS_PER_SCANLINE:
        raise ValueError(
            f'invalid pixels_per_scanline {param.pixels_per_scanline}'
        )

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None:
        if dstsize < 0:
            dstsize = _szip_encode_size(
                srcsize,
                param.bits_per_pixel,
                param.pixels_per_block,
                param.pixels_per_scanline,
                offset,
            )
        if dstsize < offset:
            dstsize = offset
        out = _create_output(outtype, dstsize)

    dst = out
    if dst.shape[0] < offset:
        raise ValueError('output too small')
    dstsize = dst.shape[0] - offset
    dstlen = <size_t>dstsize

    with nogil:
        ret = SZ_BufftoBuffCompress(
            <void*>&dst[offset],
            &dstlen,
            <const void*>src._data,
            <size_t>srcsize,
            &param,
        )
    if ret != SZ_OK:
        raise SzipError('SZ_BufftoBuffCompress', ret)

    if header:
        pdst = <uint8_t*>dst._data
        pdst[0] = srcsize & 255
        pdst[1] = (srcsize >> 8) & 255
        pdst[2] = (srcsize >> 16) & 255
        pdst[3] = (srcsize >> 24) & 255

    del dst
    return _return_output(out, dstsize + offset, dstlen + offset, outgiven)


def szip_decode(
    data,
    /,
    options_mask,
    pixels_per_block,
    bits_per_pixel,
    pixels_per_scanline,
    *,
    header=False,
    out=None,
):
    """Return decoded SZIP data.

    Parameters:
        data:
            Data to decode.
        options_mask:
            Option mask of encoder.
            See :py:func:`szip_params`.
        pixels_per_block:
            Number of pixels per block.
        bits_per_pixel:
            Number of bits per pixel.
        pixels_per_scanline:
            Number of pixels per scanline.
        header:
            Data is prefixed with 4-byte size of decoded data.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place, invalid parameters, data size,
            or size in header.
        SzipError:
            Decoding failed or data is truncated.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        ssize_t dstsize_header = 0
        size_t dstlen
        SZ_com_t_s param
        int offset = 4 if header else 0
        int ret
        bint estimated = False

    if data is out:
        raise ValueError('cannot transform in-place')

    param.options_mask = options_mask
    param.bits_per_pixel = bits_per_pixel
    param.pixels_per_block = pixels_per_block
    param.pixels_per_scanline = pixels_per_scanline

    if not 0 < param.pixels_per_block <= SZ_MAX_PIXELS_PER_BLOCK:
        raise ValueError(f'invalid pixels_per_block {param.pixels_per_block}')
    if not (0 < param.bits_per_pixel <= 32 or param.bits_per_pixel == 64):
        raise ValueError(f'invalid bits_per_pixel {param.bits_per_pixel}')
    if not 0 < param.pixels_per_scanline <= SZ_MAX_PIXELS_PER_SCANLINE:
        raise ValueError(
            f'invalid pixels_per_scanline {param.pixels_per_scanline}'
        )

    if srcsize < offset:
        raise ValueError('invalid data size')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if header and dstsize < 0:
        dstsize = <ssize_t>(
            (<uint32_t>src[0])
            | ((<uint32_t>src[1]) << 8)
            | ((<uint32_t>src[2]) << 16)
            | ((<uint32_t>src[3]) << 24)
        )
        if dstsize < 0 or dstsize >= INT32_MAX:
            raise ValueError(f'invalid size in header {dstsize}')
        dstsize_header = dstsize

    if out is None:
        if dstsize < 0:
            dstsize = srcsize * 8  # TODO
            estimated = True
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]
    dstlen = <size_t>dstsize

    with nogil:
        ret = SZ_BufftoBuffDecompress(
            <void*>dst._data,
            &dstlen,
            <const void*>&src[offset],
            <size_t>(srcsize - offset),
            &param,
        )
    if ret != SZ_OK:
        raise SzipError('SZ_BufftoBuffDecompress', ret)

    if dstsize_header > 0:
        if dstsize < dstsize_header:
            # buffer too small but SZ_BufftoBuffDecompress passed
            raise SzipError('SZ_BufftoBuffDecompress', SZ_OUTBUFF_FULL)
        if dstlen < <size_t>dstsize_header:
            raise SzipError('SZ_BufftoBuffDecompress', 'truncated data')
        # dstlen output might be padded up to next scanline
        dstlen = <size_t>dstsize_header
    elif estimated and dstsize > 0 and dstlen >= <size_t>dstsize:
        # SZ_BufftoBuffDecompress does not report unused input
        raise SzipError(
            'SZ_BufftoBuffDecompress',
            'output may be truncated; specify out or use header',
        )

    del dst
    return _return_output(out, dstsize, <ssize_t>dstlen, outgiven)


def szip_params(
    data,
    /,
    int options_mask=4,
    int pixels_per_block=32,
):
    """Return SZIP parameters for NumPy array.

    Parameters:
        data:
            Array to be encoded.
        options_mask:
            Option mask of encoder.
        pixels_per_block:
            Number of pixels per block.
            Must be even.

    Returns:
        ``options_mask``, ``pixels_per_block``, ``bits_per_pixel``, and
        ``pixels_per_scanline`` parameters for :py:func:`szip_encode`.

    Raises:
        ValueError:
            Invalid ``pixels_per_block``.

    """
    cdef:
        ssize_t pixels_in_line
        ssize_t pixels_per_scanline
        ssize_t pixels_in_chunk = data.size
        ssize_t bits_per_pixel = data.itemsize * 8
        int ndim = data.ndim

    if not (2 <= pixels_per_block <= SZ_MAX_PIXELS_PER_BLOCK) or (
        pixels_per_block % 2
    ):
        raise ValueError(f'invalid {pixels_per_block=}')

    if ndim <= 1:
        pixels_in_line = data.size
    elif data.shape[ndim - 1] * data.itemsize in {4, 8}:
        # multiple samples per pixel will be shuffled
        pixels_in_line = data.shape[ndim - 2]
        pixels_in_chunk //= data.shape[ndim - 1]
        bits_per_pixel *= data.shape[ndim - 1]
    else:
        pixels_in_line = data.shape[ndim - 1]

    if pixels_in_line < pixels_per_block:
        if pixels_in_chunk < pixels_per_block:
            # TODO: raise error?
            pixels_per_block = <int>max(2, (pixels_in_chunk // 2) * 2)
        pixels_per_scanline = pixels_per_block
    else:
        pixels_per_scanline = pixels_in_line

    options_mask &= ~(SZ_LSB_OPTION_MASK | SZ_MSB_OPTION_MASK)
    if numpy.dtype(data.dtype).str[0] != '>':
        options_mask |= SZ_LSB_OPTION_MASK
    else:
        options_mask |= SZ_MSB_OPTION_MASK

    return {
        'options_mask': options_mask,
        'pixels_per_block': pixels_per_block,
        'bits_per_pixel': bits_per_pixel,
        'pixels_per_scanline': min(
            pixels_per_scanline, pixels_per_block * SZ_MAX_BLOCKS_PER_SCANLINE
        ),
    }


def _szip_encode_size(
    ssize_t srcsize,
    ssize_t bits_per_pixel,
    ssize_t pixels_per_block,
    ssize_t pixels_per_scanline,
    ssize_t headersize,
):
    """Return maximum SZIP encoded size."""
    # https://github.com/cgohlke/imagecodecs/issues/128
    cdef:
        ssize_t bytes_per_pixel
        ssize_t n_pixels
        ssize_t n_scanlines
        ssize_t n_blocks
        ssize_t blocks_per_scanline
        ssize_t max_bits_per_block
        ssize_t max_output_bits

    blocks_per_scanline = _ceildiv(pixels_per_scanline, pixels_per_block)
    # adjust bits_per_pixel for 32 and 64 bit cases
    if bits_per_pixel == 32 or bits_per_pixel == 64:
        real_bits_per_pixel = 8
    else:
        real_bits_per_pixel = bits_per_pixel
    # calculate bytes per pixel
    if real_bits_per_pixel <= 8:
        bytes_per_pixel = 1
        block_overhead = 3
    elif real_bits_per_pixel <= 16:
        bytes_per_pixel = 2
        block_overhead = 4
    elif real_bits_per_pixel <= 32:
        bytes_per_pixel = 4
        block_overhead = 5
    else:
        raise ValueError(f'invalid {bits_per_pixel=}')
    n_pixels = max(srcsize // bytes_per_pixel, 1)
    n_scanlines = _ceildiv(n_pixels, pixels_per_scanline)
    n_blocks = blocks_per_scanline * n_scanlines
    # overhead from https://ccsds.org/Pubs/121x0b3.pdf Table 5-1
    max_bits_per_block = (
        pixels_per_block * real_bits_per_pixel + block_overhead
    )
    max_output_bits = max_bits_per_block * n_blocks
    return _ceildiv(max_output_bits, 8) + headersize


cdef ssize_t _ceildiv(ssize_t a, ssize_t b):
    """Return ceiling of integer division."""
    if b <= 0:
        raise ValueError('division by zero')
    return (a + b - 1) // b if a > 0 else 0
