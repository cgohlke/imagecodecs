# imagecodecs/_jpegxs.pyx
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

"""JPEGXS codec for the imagecodecs package."""

include '_shared.pxi'

from libjxs cimport *


class JPEGXS:
    """JPEGXS array-bytes codec for low-latency, visually lossless images.

    JPEGXS (JPEG XS) uses a lightweight wavelet transform and entropy coding
    designed for video transport and storage at fixed bitrates.
    Profiles and levels constrain the supported sample formats and bit depths.

    Implemented using the `libjxs`_ library.

    Specified in ISO/IEC 21122.

    """

    available = True

    class PROFILE(enum.IntEnum):
        """JPEGXS profiles."""

        AUTO = XS_PROFILE_AUTO
        UNRESTRICTED = XS_PROFILE_UNRESTRICTED
        LIGHT_422_10 = XS_PROFILE_LIGHT_422_10
        LIGHT_444_12 = XS_PROFILE_LIGHT_444_12
        LIGHT_SUBLINE_422_10 = XS_PROFILE_LIGHT_SUBLINE_422_10
        MAIN_420_12 = XS_PROFILE_MAIN_420_12
        MAIN_422_10 = XS_PROFILE_MAIN_422_10
        MAIN_444_12 = XS_PROFILE_MAIN_444_12
        MAIN_4444_12 = XS_PROFILE_MAIN_4444_12
        HIGH_420_12 = XS_PROFILE_HIGH_420_12
        HIGH_444_12 = XS_PROFILE_HIGH_444_12
        HIGH_4444_12 = XS_PROFILE_HIGH_4444_12
        MLS_12 = XS_PROFILE_MLS_12
        MLS_16 = XS_PROFILE_MLS_16
        LIGHT_BAYER = XS_PROFILE_LIGHT_BAYER
        MAIN_BAYER = XS_PROFILE_MAIN_BAYER
        HIGH_BAYER = XS_PROFILE_HIGH_BAYER
        CHIGH_444_12 = XS_PROFILE_CHIGH_444_12
        TDC_444_12 = XS_PROFILE_TDC_444_12
        TDC_MLS_444_12 = XS_PROFILE_TDC_MLS_444_12

    class LEVEL(enum.IntEnum):
        """JPEGXS levels."""

        AUTO = XS_LEVEL_AUTO
        UNRESTRICTED = XS_LEVEL_UNRESTRICTED
        K1_1 = XS_LEVEL_1K_1
        K2_1 = XS_LEVEL_2K_1
        K4_1 = XS_LEVEL_4K_1
        K4_2 = XS_LEVEL_4K_2
        K4_3 = XS_LEVEL_4K_3
        K8_1 = XS_LEVEL_8K_1
        K8_2 = XS_LEVEL_8K_2
        K8_3 = XS_LEVEL_8K_3
        K10_1 = XS_LEVEL_10K_1

    class SUBLEVEL(enum.IntEnum):
        """JPEGXS sublevels."""

        AUTO = XS_SUBLEVEL_AUTO
        UNRESTRICTED = XS_SUBLEVEL_UNRESTRICTED
        FULL = XS_SUBLEVEL_FULL
        BPP_12 = XS_SUBLEVEL_12_BPP
        BPP_9 = XS_SUBLEVEL_9_BPP
        BPP_6 = XS_SUBLEVEL_6_BPP
        BPP_4 = XS_SUBLEVEL_4_BPP
        BPP_3 = XS_SUBLEVEL_3_BPP
        BPP_2 = XS_SUBLEVEL_2_BPP


class JpegxsError(RuntimeError):
    """JPEGXS codec exception."""


def jpegxs_version():
    """Return libjxs library version."""
    cdef:
        char *version = xs_get_version_str()

    return f'libjxs {version.decode()}'


def jpegxs_check(const uint8_t[::1] data not None, /):
    """Return whether data is JPEGXS encoded image or None if unknown."""
    return (
        # image
        _startswith(data, b'\x00\x00\x00\x0c\x4a\x58\x53\x20\x0d\x0a\x87\x0a')
        or _startswith(data, b'\xff\x10\xff\x50')  # codestream or video
    )


def jpegxs_encode(
    data,
    /,
    config=None,
    *,
    bitspersample=None,
    verbose=None,
    out=None,
):
    """Return JPEGXS encoded data.

    Parameters:
        data:
            Image to encode.
            Samples are stored in the last axis (contiguous).
        config:
            Encoder configuration string or bytes.
            Defaults to ``p=MLS.12``, which requires three components
            and bit depths up to 14.
        bitspersample:
            Number of bits per sample.
            Sample values must fit in ``bitspersample`` bits.
            Larger values are silently clipped by the encoder.
            By default, the bit depth is derived from the dtype of ``data``.
        verbose:
            Verbosity level of encoder.
            By default, no messages are printed.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Data shape, dtype, size, or configuration is not supported.
        JpegxsError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize = 0
        ssize_t s, i, j, npixels
        ssize_t config_str_max_len = 0
        size_t bitstream_buf_size = 0
        char *config_str = NULL
        uint8_t *src8 = NULL
        uint16_t *src16 = NULL
        xs_data_in_t *comptr = NULL
        xs_enc_context_t *ctx = NULL
        xs_image_t xs_image
        xs_config_t xs_config
        bint ret = False
        imagelayout_t layout

    _image_layout(
        IC_UINT | IC_SZ1 | IC_SZ2 | IC_GRAY | IC_RGB | IC_ALPHA | IC_BPS,
        src.ndim,
        src.shape,
        src.dtype,
        None,  # photometric
        bitspersample,
        None,  # planar
        None,  # frames
        None,  # volumetric
        None,  # extrasample
        &layout,
    )

    if src.ndim < 2:
        raise ValueError(f'{src.ndim=} < 2 not supported')
    # JPEG XS frame dimensions are 16-bit
    if layout.height > 65535 or layout.width > 65535:
        raise ValueError(
            f'image size {layout.height}x{layout.width} > 65535 not supported'
        )
    if layout.bitspersample < 8:
        raise ValueError(f'{layout.bitspersample=} < 8 not supported')

    memset(<void*>&xs_image, 0, sizeof(xs_image))
    memset(<void*>&xs_config, 0, sizeof(xs_config))

    xs_config.verbose = int(verbose) if verbose else 0

    xs_image.height = <int>layout.height
    xs_image.width = <int>layout.width
    xs_image.ncomps = <int8_t>layout.samples
    xs_image.depth = <int8_t>layout.bitspersample
    npixels = layout.height * layout.width

    if config is None:
        # MLS.12 silently corrupts lossless data deeper than 14 bits
        if xs_image.depth > 14:
            raise ValueError(
                f'{xs_image.depth=} > 14 not supported without config'
            )
        config = b'p=MLS.12'
        if xs_image.ncomps != 3:
            # TODO: define gains/priorities for other configurations
            raise ValueError(
                f'{xs_image.ncomps=} != 3 not supported without config'
            )
        if xs_image.height < 4 or xs_image.width < 4:
            # TODO: find config for smaller images
            raise ValueError(
                f'{xs_image.height=} or {xs_image.width=} < 4 '
                'not supported without config'
            )
    elif isinstance(config, str):
        config = config.encode()
    else:
        config = bytes(config)
    if xs_image.width < 32 and b'nlx' not in config and b'nly' not in config:
        # fewer decomposition levels for narrow images
        config += b';nlx=2;nly=2'
    config += b'\0'
    config_str = config
    config_str_max_len = len(config)

    try:
        with nogil:
            for s in range(xs_image.ncomps):
                xs_image.sx[s] = 1
                xs_image.sy[s] = 1

            ret = xs_allocate_image(&xs_image, 0)
            if not ret:
                raise JpegxsError('xs_allocate_image failed')

            # copy data
            # TODO: handle planar and strided data
            for s in range(xs_image.ncomps):
                comptr = xs_image.comps_array[s]
                j = 0
                if layout.itemsize == 1:
                    src8 = <uint8_t*>&src.data[s * layout.itemsize]
                    for i in range(npixels):
                        comptr[i] = <xs_data_in_t>src8[j]
                        j += xs_image.ncomps
                else:
                    src16 = <uint16_t*>&src.data[s * layout.itemsize]
                    for i in range(npixels):
                        comptr[i] = <xs_data_in_t>src16[j]
                        j += xs_image.ncomps

            ret = xs_config_parse_and_init(
                &xs_config, &xs_image, config_str, config_str_max_len
            )
            if not ret:
                raise JpegxsError('xs_config_parse_and_init failed')

            ret = xs_enc_preprocess_image(&xs_config, &xs_image)
            if not ret:
                raise JpegxsError('xs_enc_preprocess_image failed')

            ctx = xs_enc_init(&xs_config, &xs_image)
            if ctx == NULL:
                raise JpegxsError('xs_enc_init failed')

        out, dstsize, outgiven, outtype = _parse_output(out)

        if out is None:
            if dstsize < 0:
                if xs_config.bitstream_size_in_bytes == <size_t>(-1):
                    dstsize = (
                        npixels * xs_image.ncomps * ((xs_image.depth + 7) >> 3)
                        + 1024 * 1024
                    )
                else:
                    dstsize = <ssize_t>(
                        (xs_config.bitstream_size_in_bytes + 7) & (~0x7)
                    )
            out = _create_output(outtype, dstsize)

        dst = out
        dstsize = dst.shape[0]

        with nogil:
            ret = xs_enc_image(
                ctx,
                0,
                &xs_image,
                <uint8_t*>dst._data,
                <size_t>dstsize,
                &bitstream_buf_size,
            )
        if not ret:
            raise JpegxsError('xs_enc_image failed')
        # xs_enc_image succeeds and truncates if output is too small
        if bitstream_buf_size > <size_t>dstsize:
            raise ValueError(
                f'output too small {dstsize} < {bitstream_buf_size}'
            )

    finally:
        # if xs_image.comps_array[0] != NULL:
        xs_free_image(&xs_image)
        if ctx != NULL:
            xs_enc_close(ctx)

    del dst
    return _return_output(out, dstsize, bitstream_buf_size, outgiven)


def jpegxs_decode(
    data,
    /,
    *,
    verbose=None,
    out=None,
    bint _info=False,
):
    """Return decoded JPEGXS data.

    Parameters:
        data:
            JPEGXS encoded data.
        verbose:
            Verbosity level of decoder.
            By default, no messages are printed.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place,
            or subsampled components are present.
        JpegxsError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        const uint8_t[::1] src = data
        size_t srcsize = src.shape[0]
        ssize_t s, i, j, itemsize, npixels
        uint8_t *dst8 = NULL
        uint16_t *dst16 = NULL
        xs_data_in_t *comptr = NULL
        xs_dec_context_t *ctx = NULL
        xs_image_t xs_image
        xs_config_t xs_config
        bint ret = False

    if data is out:
        raise ValueError('cannot transform in-place')

    memset(<void*>&xs_image, 0, sizeof(xs_image))
    memset(<void*>&xs_config, 0, sizeof(xs_config))

    xs_config.verbose = int(verbose) if verbose else 0

    try:
        with nogil:
            if (
                not _info
                and srcsize >= 2
                and src[0] == 0xFF
                and src[1] == 0x10
            ):
                # libjxs may hang on truncated codestreams
                i = <ssize_t>srcsize
                while i > 2 and src[i - 1] == 0:
                    i -= 1
                if i < 4 or src[i - 2] != 0xFF or src[i - 1] != 0x11:
                    raise JpegxsError('codestream truncated or missing EOC')

            ret = xs_dec_probe(
                <uint8_t*>src._data, srcsize, &xs_config, &xs_image
            )
            if not ret:
                raise JpegxsError('xs_dec_probe failed')

        if xs_image.ncomps > 1:
            shape = (xs_image.height, xs_image.width, xs_image.ncomps)
        else:
            shape = (xs_image.height, xs_image.width)
        if 0 < xs_image.depth <= 8:
            dtype = numpy.uint8
        elif 8 < xs_image.depth <= 16:
            dtype = numpy.uint16
        else:
            raise ValueError(f'invalid {xs_image.depth=}')

        if _info:
            return {
                '_codec': 'jpegxs',
                'shape': shape,
                'dtype': numpy.dtype(dtype),
                'bitspersample': int(xs_image.depth),
            }

        # TODO: handle subsampled components
        for s in range(xs_image.ncomps):
            if xs_image.sx[s] != 1 or xs_image.sy[s] != 1:
                raise ValueError(
                    f'cannot handle {xs_image.sx[s]=} or {xs_image.sy[s]=}'
                )

        out = _create_array(out, shape, dtype)
        dst = out
        itemsize = out.dtype.itemsize
        npixels = <ssize_t>xs_image.height * xs_image.width

        with nogil:
            ret = xs_allocate_image(&xs_image, 0)
            if not ret:
                raise JpegxsError('xs_allocate_image failed')

            ctx = xs_dec_init(&xs_config, &xs_image)
            if ctx == NULL:
                raise JpegxsError('xs_dec_init failed')

            ret = xs_dec_bitstream(
                ctx, 0, <uint8_t*>src._data, srcsize, &xs_image
            )
            if not ret:
                raise JpegxsError('xs_dec_bitstream failed')

            ret = xs_dec_postprocess_image(&xs_config, &xs_image)
            if not ret:
                raise JpegxsError('xs_dec_postprocess_image failed')

            # copy data
            # TODO: handle planar output
            for s in range(xs_image.ncomps):
                comptr = xs_image.comps_array[s]
                j = 0
                if itemsize == 1:
                    dst8 = <uint8_t*>&dst.data[s * itemsize]
                    for i in range(npixels):
                        dst8[j] = <uint8_t>comptr[i]
                        j += xs_image.ncomps
                else:
                    dst16 = <uint16_t*>&dst.data[s * itemsize]
                    for i in range(npixels):
                        dst16[j] = <uint16_t>comptr[i]
                        j += xs_image.ncomps

    finally:
        # if xs_image.comps_array[0] != NULL:
        xs_free_image(&xs_image)
        if ctx != NULL:
            xs_dec_close(ctx)

    return out


def jpegxs_info(data, /):
    """Return information about JPEGXS image.

    Parameters:
        data:
            JPEGXS encoded data.

    Returns:
        Image properties, including ``shape``, ``dtype``,
        and ``bitspersample``.

    """
    return jpegxs_decode(data, _info=True)
