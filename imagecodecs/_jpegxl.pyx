# imagecodecs/_jpegxl.pyx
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

"""JPEGXL codec for the imagecodecs package."""

include '_shared.pxi'

from cpython.bytes cimport PyBytes_AsString, PyBytes_FromStringAndSize
from libjxl cimport *


class JPEGXL:
    """JPEGXL array-bytes codec for lossy and lossless JPEG XL images.

    JPEGXL (JPEG XL) supports high dynamic range, wide color gamut, extra
    channels, and animation.
    JPEG files can be losslessly recompressed to JPEG XL and reconstructed
    exactly.

    Implemented using the `libjxl`_ library.

    Specified in ISO/IEC 18181.

    See also :py:class:`JPEG`, :py:class:`BRUNSLI`, and :py:class:`AVIF`.

    """

    available = True

    class COLOR_SPACE(enum.IntEnum):
        """JPEGXL codec color spaces."""

        UNKNOWN = JXL_COLOR_SPACE_UNKNOWN
        RGB = JXL_COLOR_SPACE_RGB
        GRAY = JXL_COLOR_SPACE_GRAY
        XYB = JXL_COLOR_SPACE_XYB

    class CHANNEL(enum.IntEnum):
        """JPEGXL codec channel types."""

        UNKNOWN = JXL_CHANNEL_UNKNOWN
        ALPHA = JXL_CHANNEL_ALPHA
        DEPTH = JXL_CHANNEL_DEPTH
        SPOT_COLOR = JXL_CHANNEL_SPOT_COLOR
        SELECTION_MASK = JXL_CHANNEL_SELECTION_MASK
        BLACK = JXL_CHANNEL_BLACK
        CFA = JXL_CHANNEL_CFA
        THERMAL = JXL_CHANNEL_THERMAL
        OPTIONAL = JXL_CHANNEL_OPTIONAL

    class EXTRA(enum.IntEnum):
        """JPEGXL extra sample types."""

        UNSPECIFIED = IC_EXTRA_UNSPECIFIED
        ASSOCALPHA = IC_EXTRA_ASSOCALPHA
        UNASSALPHA = IC_EXTRA_UNASSALPHA

    class WHITE_POINT(enum.IntEnum):
        """JPEGXL codec white points."""

        D65 = JXL_WHITE_POINT_D65
        CUSTOM = JXL_WHITE_POINT_CUSTOM
        E = JXL_WHITE_POINT_E
        DCI = JXL_WHITE_POINT_DCI

    class PRIMARIES(enum.IntEnum):
        """JPEGXL codec color primaries."""

        SRGB = JXL_PRIMARIES_SRGB
        CUSTOM = JXL_PRIMARIES_CUSTOM
        BT2100 = JXL_PRIMARIES_2100
        P3 = JXL_PRIMARIES_P3

    class TRANSFER_FUNCTION(enum.IntEnum):
        """JPEGXL codec transfer functions."""

        BT709 = JXL_TRANSFER_FUNCTION_709
        UNKNOWN = JXL_TRANSFER_FUNCTION_UNKNOWN
        LINEAR = JXL_TRANSFER_FUNCTION_LINEAR
        SRGB = JXL_TRANSFER_FUNCTION_SRGB
        PQ = JXL_TRANSFER_FUNCTION_PQ
        DCI = JXL_TRANSFER_FUNCTION_DCI
        HLG = JXL_TRANSFER_FUNCTION_HLG
        GAMMA = JXL_TRANSFER_FUNCTION_GAMMA


class JpegxlError(RuntimeError):
    """JPEGXL codec exception."""

    def __init__(self, func, err):
        if err is None:
            msg = 'NULL'
        elif 'Decoder' in func:
            msg = {
                JXL_DEC_SUCCESS: 'JXL_DEC_SUCCESS',
                JXL_DEC_ERROR: 'JXL_DEC_ERROR',
                JXL_DEC_NEED_MORE_INPUT: 'JXL_DEC_NEED_MORE_INPUT',
                JXL_DEC_NEED_PREVIEW_OUT_BUFFER: (
                    'JXL_DEC_NEED_PREVIEW_OUT_BUFFER'
                ),
                JXL_DEC_NEED_IMAGE_OUT_BUFFER: 'JXL_DEC_NEED_IMAGE_OUT_BUFFER',
                JXL_DEC_JPEG_NEED_MORE_OUTPUT: 'JXL_DEC_JPEG_NEED_MORE_OUTPUT',
                JXL_DEC_BASIC_INFO: 'JXL_DEC_BASIC_INFO',
                JXL_DEC_COLOR_ENCODING: 'JXL_DEC_COLOR_ENCODING',
                JXL_DEC_PREVIEW_IMAGE: 'JXL_DEC_PREVIEW_IMAGE',
                JXL_DEC_FRAME: 'JXL_DEC_FRAME',
                JXL_DEC_FULL_IMAGE: 'JXL_DEC_FULL_IMAGE',
                JXL_DEC_JPEG_RECONSTRUCTION: 'JXL_DEC_JPEG_RECONSTRUCTION',
                JXL_DEC_BOX: 'JXL_DEC_BOX',
                JXL_DEC_FRAME_PROGRESSION: 'JXL_DEC_FRAME_PROGRESSION',
            }.get(err, f'unknown error {err!r}')
        elif 'Encoder' in func:
            msg = {
                JXL_ENC_SUCCESS: 'JXL_ENC_SUCCESS',
                JXL_ENC_ERR_GENERIC: 'JXL_ENC_ERR_GENERIC',
                JXL_ENC_ERR_OOM: 'JXL_ENC_ERR_OOM',
                JXL_ENC_ERR_JBRD: 'JXL_ENC_ERR_JBRD',
                JXL_ENC_ERR_BAD_INPUT: 'JXL_ENC_ERR_BAD_INPUT',
                JXL_ENC_ERR_NOT_SUPPORTED: 'JXL_ENC_ERR_NOT_SUPPORTED',
                JXL_ENC_ERR_API_USAGE: 'JXL_ENC_ERR_API_USAGE',
                # JXL_ENC_ERROR: 'JXL_ENC_ERROR',
                # JXL_ENC_NEED_MORE_OUTPUT: 'JXL_ENC_NEED_MORE_OUTPUT',
                # JXL_ENC_NOT_SUPPORTED: 'JXL_ENC_NOT_SUPPORTED',
            }.get(err, f'unknown error {err!r}')
        else:
            msg = f'error {err!r}'
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def jpegxl_version():
    """Return libjxl library version."""
    cdef:
        uint32_t ver = JxlDecoderVersion()

    return f'libjxl {ver // 1000000}.{ver % 1000000 // 1000}.{ver % 1000}'


def jpegxl_check(const uint8_t[::1] data not None, /):
    """Return whether data is JPEGXL encoded image or None if unknown."""
    cdef:
        JxlSignature sig = JxlSignatureCheck(
            <const uint8_t*>data._data, min(data.shape[0], 16)
        )

    return sig != JXL_SIG_NOT_ENOUGH_BYTES and sig != JXL_SIG_INVALID


def jpegxl_encode(
    data,
    /,
    level=None,  # -inf-100: quality; > 100: lossless
    *,
    effort=None,
    distance=None,
    extradistance=None,
    lossless=None,
    decodingspeed=None,
    photometric=None,
    hasalpha=None,
    extrasample=None,
    bitspersample=None,
    planar=None,
    frames=None,
    primaries=None,
    transfer=None,
    whitepoint=None,
    gamma=None,
    iccprofile=None,
    perceptualheuristics=None,
    usecontainer=None,
    numthreads=None,
    out=None,
):
    """Return JPEGXL encoded image.

    Float must be in nominal range [0, 1] unless ``perceptualheuristics``
    is ``False``.

    If the encoded image does not fit into a provided ``out`` buffer,
    an exception is raised.

    Parameters:
        data:
            Image to encode.
            Must be uint8, uint16, float16, or float32
            array of shape (height, width), (height, width, samples),
            (samples, height, width) if ``planar``,
            or with additional leading frames dimension.
        level:
            Quality of lossy compression in range -inf to 100.
            Values greater than 100 select lossless compression.
            Mapped to ``distance`` unless ``distance`` is specified.
            Defaults to lossless compression if ``distance`` is not specified.
        effort:
            Encoder effort in range 1 (fastest) to 10 (slowest).
            Defaults to ``5``.
        distance:
            Butteraugli distance of lossy compression in range 0.0 to 25.0.
            ``0.0`` is mathematically lossless, ``1.0`` is visually lossless.
            Defaults to ``1.0``.
        extradistance:
            Lossy compression distance of extra samples in range 0.0 to 25.0.
            Values greater than 0 require lossy compression of color samples.
            By default, extra samples are encoded losslessly.
        lossless:
            Encode losslessly.
            Defaults to ``True`` unless ``level <= 100`` or ``distance``
            is specified.
        decodingspeed:
            Decoding speed tier in range 0 (best quality) to 4 (fastest).
            Defaults to ``0``.
        photometric:
            Color space of ``data``.
            Determines the number of color samples.
            Remaining samples are extra samples.
            Defaults to :py:attr:`~JPEGXL.COLOR_SPACE.RGB` for 3 or 4
            contiguous samples, or more if the first extra sample is
            specified, else :py:attr:`~JPEGXL.COLOR_SPACE.GRAY`.
        hasalpha:
            First extra sample is alpha channel.
            Must match ``data`` shape and ``extrasample`` if specified.
        extrasample:
            Type of first extra sample.
            Further extra samples are unspecified.
            By default, a single extra sample is unassociated alpha.
        bitspersample:
            Number of significant bits per sample of integer data.
            Defaults to bit depth of data type.
        planar:
            Data is in planar configuration (samples, height, width).
        frames:
            Contiguous 3D data is stack of frames, not samples.
            By default, 3D data is a stack of frames if the last dimension
            is greater than 4 or ``photometric`` is grayscale, unless
            ``photometric`` is RGB or the first extra sample is specified.
        primaries:
            Color primaries.
            Defaults to :py:attr:`~JPEGXL.PRIMARIES.SRGB`.
        transfer:
            Transfer function.
            Defaults to :py:attr:`~JPEGXL.TRANSFER_FUNCTION.SRGB` for integer
            data, else :py:attr:`~JPEGXL.TRANSFER_FUNCTION.LINEAR`,
            or :py:attr:`~JPEGXL.TRANSFER_FUNCTION.GAMMA` if ``gamma``
            is specified.
        whitepoint:
            White point.
            Defaults to :py:attr:`~JPEGXL.WHITE_POINT.D65`.
        gamma:
            Exponent of power-law transfer function in range (0, 1].
            For example, ``1/2.2``.
            Required if ``transfer`` is ``GAMMA``.
        iccprofile:
            ICC profile to embed.
            Takes precedence over ``primaries``, ``transfer``, ``whitepoint``,
            and ``gamma``.
        perceptualheuristics:
            Use perceptual optimizations.
            Defaults to library default.
        usecontainer:
            Wrap codestream in ISOBMFF container.
            By default, a container is only used if required by libjxl.
            A container is required, even if ``False``, for more than 4 extra
            samples, and for floating-point or more than 12-bit images that
            are encoded losslessly, have extra samples, or are encoded with
            ``perceptualheuristics=False``.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses the libjxl default.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            ``data`` shape, dtype, or parameters are invalid.
        JpegxlError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(
            data, out, dtype=None, contig=True, empty=False, native=False
        )
        numpy.dtype dtype = src.dtype
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint8_t[::1] icc_
        ssize_t dstsize
        size_t srcsize = <size_t>src.nbytes
        size_t iccsize = 0
        ssize_t frame
        int colorspace = -1
        size_t avail_out = 0
        uint8_t *next_out = NULL
        output_t *output = NULL
        size_t framesize = 0
        size_t planesize = 0
        size_t colorsize = 0
        char *buffer = <char*>src.data
        char *scratch = NULL
        char *colors = NULL
        char *extras = NULL
        void *runner = NULL
        JxlEncoder *encoder = NULL
        JxlEncoderFrameSettings *frame_settings = NULL
        JxlFrameHeader frame_header
        JxlEncoderStatus status = JXL_ENC_SUCCESS
        JxlBasicInfo basic_info
        JxlPixelFormat pixel_format
        JxlColorEncoding color_encoding
        JxlExtraChannelType extra_channel_type = JXL_CHANNEL_OPTIONAL
        JxlExtraChannelInfo extra_channel_info
        JxlBitDepth bit_depth
        # JxlBlendInfo blend_info
        JXL_BOOL use_container = bool(usecontainer)
        JXL_BOOL option_lossless = lossless is None or bool(lossless)
        int option_perceptual_heuristics = (
            -1
            if perceptualheuristics is None
            else (0 if perceptualheuristics else 1)
        )
        int option_tier = _default_value(decodingspeed, 0, 0, 4)
        int option_effort = _default_value(effort, 5, 1, 10)  # 7 is too slow
        float option_distance = _default_value(distance, 1.0, 0.0, 25.0)
        float option_extra_distance = _default_value(
            extradistance, 0.0, 0.0, 25.0
        )
        size_t num_threads = _default_threads(numthreads)
        JxlPrimaries primaries_ = <JxlPrimaries><int>_enum_value(
            primaries, JPEGXL.PRIMARIES, -1
        )
        JxlTransferFunction transfer_ = <JxlTransferFunction><int>(
            _enum_value(transfer, JPEGXL.TRANSFER_FUNCTION, -1)
        )
        JxlWhitePoint whitepoint_ = <JxlWhitePoint><int>_enum_value(
            whitepoint, JPEGXL.WHITE_POINT, -1
        )
        double gamma_ = 0.0 if gamma is None else gamma
        size_t channel_index
        ssize_t i, size, samples, num_color
        int itemsize
        uint32_t bits_per_sample
        bint is_planar, is_interleaved, has_alpha
        imagelayout_t layout

    if level is not None:
        if level > 100:
            if lossless is None:
                option_lossless = JXL_TRUE
        elif distance is None:
            option_distance = JxlEncoderDistanceFromQuality(level)
            if lossless is None:
                option_lossless = JXL_FALSE
    elif distance is not None and lossless is None:
        option_lossless = JXL_FALSE

    if gamma is not None and <int>transfer_ == -1:
        transfer_ = JXL_TRANSFER_FUNCTION_GAMMA

    if iccprofile is not None:
        icc_ = iccprofile
        iccsize = <size_t>icc_.shape[0]

    if option_distance == 0.0 and option_lossless == JXL_FALSE:
        # distance=0.0 means lossless
        # JxlEncoderSetFrameDistance(0.0) internally calls
        # JxlEncoderSetFrameLossless(JXL_TRUE) which in libjxl 0.12
        # requires uses_original_profile=true be set
        option_lossless = JXL_TRUE

    if option_extra_distance > 0.0 and option_lossless:
        raise ValueError(f'{extradistance=} requires lossy compression')

    colorspace = _enum_value(photometric, JPEGXL.COLOR_SPACE, -1)
    if colorspace == JXL_COLOR_SPACE_GRAY:
        photometric = 'GRAY'
    elif colorspace in {JXL_COLOR_SPACE_RGB, JXL_COLOR_SPACE_XYB}:
        photometric = 'RGB'
    elif planar and str(planar).upper() != 'CONTIG':
        # planar RGB is not auto-detected
        photometric = 'GRAY'
    else:
        photometric = None

    extrasample = _enum_value(extrasample, JPEGXL.EXTRA, None)
    if extrasample is None and hasalpha:
        extrasample = IC_EXTRA_UNASSALPHA

    _image_layout(
        IC_UINT
        | IC_FLOAT
        | IC_SZ1
        | IC_SZ2
        | IC_SZ4
        | IC_GRAY
        | IC_RGB
        | IC_ALPHA
        | IC_EXTRA
        | IC_FRAMES
        | IC_PLANAR
        | IC_BPS
        | IC_BE,
        src.ndim,
        src.shape,
        src.dtype,
        photometric,
        bitspersample,
        planar,
        None if frames is None else bool(frames),
        None,  # volumetric
        extrasample,
        &layout,
    )

    has_alpha = layout.extratype != IC_EXTRA_UNSPECIFIED

    if hasalpha is not None and bool(hasalpha) != has_alpha:
        raise ValueError(
            f'{hasalpha=} does not match data shape or extrasample'
        )

    if frames is not None and not frames and layout.frames > 1:
        raise ValueError(f'{frames=} does not match data shape')

    if layout.width >= UINT32_MAX or layout.height >= UINT32_MAX:
        raise ValueError(
            f'image width={layout.width} or '
            f'height={layout.height} >= {UINT32_MAX}'
        )

    memset(<void*>&bit_depth, 0, sizeof(JxlBitDepth))
    if bitspersample is None or src.dtype.kind == 'f':
        bit_depth.dtype = JXL_BIT_DEPTH_FROM_PIXEL_FORMAT
        bits_per_sample = 0
    else:
        bit_depth.dtype = JXL_BIT_DEPTH_FROM_CODESTREAM
        bits_per_sample = bitspersample

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is not None:
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    elif dstsize > 0:
        out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    else:
        output = output_new(
            NULL,
            max(
                <size_t>32768,
                _align_size_t(srcsize // (4 if option_lossless else 16)),
            ),
        )
    if output == NULL:
        raise MemoryError('output_new failed')

    JxlEncoderInitBasicInfo(&basic_info)
    memset(<void*>&pixel_format, 0, sizeof(JxlPixelFormat))
    memset(<void*>&color_encoding, 0, sizeof(JxlColorEncoding))

    if layout.photometric == IC_PHOTO_GRAY:
        colorspace = JXL_COLOR_SPACE_GRAY
    elif colorspace == -1:
        colorspace = JXL_COLOR_SPACE_RGB

    basic_info.xsize = <uint32_t>layout.width
    basic_info.ysize = <uint32_t>layout.height
    if colorspace == JXL_COLOR_SPACE_GRAY:
        basic_info.num_color_channels = 1
    else:
        basic_info.num_color_channels = 3
    assert layout.samples - basic_info.num_color_channels >= 0
    basic_info.num_extra_channels = (
        <uint32_t>layout.samples - basic_info.num_color_channels
    )

    samples = layout.samples
    num_color = <ssize_t>basic_info.num_color_channels
    itemsize = layout.itemsize
    is_planar = layout.planar and samples > 1
    # libjxl accepts only a single alpha channel interleaved with color
    is_interleaved = not is_planar and (
        samples == num_color or (samples == num_color + 1 and has_alpha)
    )

    if is_interleaved:
        pixel_format.num_channels = <uint32_t>samples
    else:
        pixel_format.num_channels = basic_info.num_color_channels
    pixel_format.endianness = JXL_NATIVE_ENDIAN
    pixel_format.align = 0  # TODO: allow strides

    if dtype.byteorder == '<':
        pixel_format.endianness = JXL_LITTLE_ENDIAN
    elif dtype.byteorder == '>':
        pixel_format.endianness = JXL_BIG_ENDIAN

    if dtype.char == 'B':
        pixel_format.data_type = JXL_TYPE_UINT8
        if bits_per_sample < 1 or bits_per_sample > 8:
            bits_per_sample = 8
        basic_info.bits_per_sample = bits_per_sample
    elif dtype.char == 'H':
        pixel_format.data_type = JXL_TYPE_UINT16
        if bits_per_sample < 1 or bits_per_sample > 16:
            bits_per_sample = 16
        basic_info.bits_per_sample = bits_per_sample
    elif dtype.char == 'f':
        pixel_format.data_type = JXL_TYPE_FLOAT
        basic_info.bits_per_sample = 32
        basic_info.exponent_bits_per_sample = 8
    elif dtype.char == 'e':
        pixel_format.data_type = JXL_TYPE_FLOAT16
        basic_info.bits_per_sample = 16
        basic_info.exponent_bits_per_sample = 5
    else:
        raise ValueError(f'{dtype=!r} not supported')

    try:
        with nogil:
            if option_lossless != 0 or option_perceptual_heuristics == 1:
                # avoid lossy colorspace conversion
                basic_info.uses_original_profile = JXL_TRUE

            if has_alpha:
                basic_info.alpha_bits = basic_info.bits_per_sample
                basic_info.alpha_exponent_bits = (
                    basic_info.exponent_bits_per_sample
                )
                if layout.extratype == IC_EXTRA_ASSOCALPHA:
                    basic_info.alpha_premultiplied = JXL_TRUE
            if layout.frames > 1:
                basic_info.have_animation = JXL_TRUE
                basic_info.animation.tps_numerator = 10
                basic_info.animation.tps_denominator = 1
                basic_info.animation.num_loops = 0
                basic_info.animation.have_timecodes = JXL_FALSE

            size = layout.height * layout.width
            planesize = <size_t>(size * itemsize)
            framesize = planesize * samples
            colorsize = planesize * pixel_format.num_channels

            if not is_interleaved and not (is_planar and num_color == 1):
                # libjxl reads extra channel buffers when processing frame
                scratch = <char*>malloc(colorsize if is_planar else framesize)
                if scratch == NULL:
                    raise MemoryError('failed to allocate frame buffer')

            encoder = JxlEncoderCreate(NULL)
            if encoder == NULL:
                raise JpegxlError('JxlEncoderCreate', None)

            if num_threads == 0:
                num_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
            runner = JxlThreadParallelRunnerCreate(
                NULL, num_threads if num_threads > 1 else 0
            )
            if runner == NULL:
                raise JpegxlError('JxlThreadParallelRunnerCreate', None)
            status = JxlEncoderSetParallelRunner(
                encoder, JxlThreadParallelRunner, runner
            )
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderSetParallelRunner', status)

            status = JxlEncoderSetBasicInfo(encoder, &basic_info)
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderSetBasicInfo', status)

            if iccsize > 0:
                status = JxlEncoderSetICCProfile(
                    encoder, <const uint8_t*>icc_._data, iccsize
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetICCProfile', status)
            else:
                if (
                    <int>primaries_ != -1
                    or <int>transfer_ != -1
                    or <int>whitepoint_ != -1
                ):
                    color_encoding.color_space = <JxlColorSpace>colorspace
                    color_encoding.white_point = (
                        whitepoint_
                        if <int>whitepoint_ != -1
                        else JXL_WHITE_POINT_D65
                    )
                    color_encoding.gamma = gamma_
                    color_encoding.primaries = (
                        primaries_
                        if <int>primaries_ != -1
                        else JXL_PRIMARIES_SRGB
                    )
                    color_encoding.transfer_function = (
                        transfer_
                        if <int>transfer_ != -1
                        else (
                            JXL_TRANSFER_FUNCTION_SRGB
                            if basic_info.exponent_bits_per_sample == 0
                            else JXL_TRANSFER_FUNCTION_LINEAR
                        )
                    )
                    color_encoding.rendering_intent = (
                        JXL_RENDERING_INTENT_RELATIVE
                    )
                elif basic_info.exponent_bits_per_sample == 0:
                    JxlColorEncodingSetToSRGB(
                        &color_encoding, colorspace == JXL_COLOR_SPACE_GRAY
                    )
                else:
                    JxlColorEncodingSetToLinearSRGB(
                        &color_encoding, colorspace == JXL_COLOR_SPACE_GRAY
                    )

                status = JxlEncoderSetColorEncoding(encoder, &color_encoding)
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetColorEncoding', status)

            status = JxlEncoderUseContainer(encoder, use_container)
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderUseContainer', status)

            frame_settings = JxlEncoderFrameSettingsCreate(encoder, NULL)
            if frame_settings == NULL:
                raise JpegxlError('JxlEncoderFrameSettingsCreate', None)

            if bit_depth.dtype != JXL_BIT_DEPTH_FROM_PIXEL_FORMAT:
                status = JxlEncoderSetFrameBitDepth(frame_settings, &bit_depth)
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetFrameBitDepth', status)

            if option_lossless != 0:
                status = JxlEncoderSetFrameLossless(
                    frame_settings, option_lossless
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetFrameLossless', status)

            elif option_distance != 1.0:
                status = JxlEncoderSetFrameDistance(
                    frame_settings, option_distance
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetFrameDistance', status)

            if option_tier != 0:
                status = JxlEncoderFrameSettingsSetOption(
                    frame_settings,
                    JXL_ENC_FRAME_SETTING_DECODING_SPEED,
                    option_tier,
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError(
                        'JxlEncoderFrameSettingsSetOption '
                        'JXL_ENC_FRAME_SETTING_DECODING_SPEED',
                        status,
                    )

            if option_effort != 7:
                status = JxlEncoderFrameSettingsSetOption(
                    frame_settings,
                    JXL_ENC_FRAME_SETTING_EFFORT,
                    option_effort,
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError(
                        'JxlEncoderFrameSettingsSetOption '
                        'JXL_ENC_FRAME_SETTING_EFFORT',
                        status,
                    )

            if option_perceptual_heuristics >= 0:
                status = JxlEncoderFrameSettingsSetOption(
                    frame_settings,
                    JXL_ENC_FRAME_SETTING_DISABLE_PERCEPTUAL_HEURISTICS,
                    option_perceptual_heuristics,
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError(
                        'JxlEncoderFrameSettingsSetOption '
                        'JXL_ENC_FRAME_SETTING_DISABLE_PERCEPTUAL_HEURISTICS',
                        status,
                    )

            # alpha channel is set by JxlEncoderSetBasicInfo
            for channel_index in range(
                1 if has_alpha else 0, basic_info.num_extra_channels
            ):
                JxlEncoderInitExtraChannelInfo(
                    extra_channel_type, &extra_channel_info
                )
                extra_channel_info.bits_per_sample = basic_info.bits_per_sample
                extra_channel_info.exponent_bits_per_sample = (
                    basic_info.exponent_bits_per_sample
                )
                status = JxlEncoderSetExtraChannelInfo(
                    encoder, channel_index, &extra_channel_info
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetExtraChannelInfo', status)

            if option_extra_distance > 0.0:
                for channel_index in range(basic_info.num_extra_channels):
                    status = JxlEncoderSetExtraChannelDistance(
                        frame_settings, channel_index, option_extra_distance
                    )
                    if status != JXL_ENC_SUCCESS:
                        raise JpegxlError(
                            'JxlEncoderSetExtraChannelDistance', status
                        )

            JxlEncoderInitFrameHeader(&frame_header)
            frame_header.duration = 1

            for frame in range(layout.frames):

                status = JxlEncoderSetFrameHeader(
                    frame_settings, &frame_header
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderSetFrameHeader', status)

                colors = buffer
                extras = buffer + colorsize
                if scratch != NULL:
                    colors = scratch
                    for i in range(num_color):
                        _copy_samples(
                            buffer
                            + i * (planesize if is_planar else itemsize),
                            1 if is_planar else samples,
                            scratch + i * itemsize,
                            num_color,
                            size,
                            itemsize,
                        )
                    if not is_planar:
                        extras = scratch + colorsize
                        for i in range(samples - num_color):
                            _copy_samples(
                                buffer + (num_color + i) * itemsize,
                                samples,
                                extras + i * planesize,
                                1,
                                size,
                                itemsize,
                            )
                buffer += framesize

                status = JxlEncoderAddImageFrame(
                    frame_settings,
                    &pixel_format,
                    <const void*>colors,
                    colorsize,
                )
                if status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderAddImageFrame', status)

                if not is_interleaved:
                    for channel_index in range(basic_info.num_extra_channels):
                        status = JxlEncoderSetExtraChannelBuffer(
                            frame_settings,
                            &pixel_format,
                            <const void*>(extras + channel_index * planesize),
                            planesize,
                            <uint32_t>channel_index,
                        )
                        if status != JXL_ENC_SUCCESS:
                            raise JpegxlError(
                                'JxlEncoderSetExtraChannelBuffer', status
                            )

                if frame == layout.frames - 1:
                    JxlEncoderCloseInput(encoder)

                while True:

                    next_out = output.data + output.used
                    avail_out = output.size - output.used

                    status = JxlEncoderProcessOutput(
                        encoder, &next_out, &avail_out
                    )

                    if output_seek(output, output.size - avail_out) == 0:
                        raise RuntimeError('output_seek returned 0')

                    if status != JXL_ENC_NEED_MORE_OUTPUT or output.owner == 0:
                        break

                    if (
                        output_resize(
                            output,
                            _align_size_t(
                                min(
                                    output.size + <size_t>33554432,  # 32 MB
                                    output.size * 2,
                                )
                            ),
                        )
                        == 0
                    ):
                        raise RuntimeError('output_resize returned 0')

                if status == JXL_ENC_ERROR:
                    raise JpegxlError(
                        'JxlEncoderProcessOutput', JxlEncoderGetError(encoder)
                    )
                elif status != JXL_ENC_SUCCESS:
                    raise JpegxlError('JxlEncoderProcessOutput', status)

        if output.owner:
            out = _create_output(out, output.used, <const char*>output.data)
        else:
            out = _return_output(out, output.size, output.used, outgiven)

    finally:
        if encoder != NULL:
            JxlEncoderDestroy(encoder)
        if runner != NULL:
            JxlThreadParallelRunnerDestroy(runner)
        if output != NULL:
            output_del(output)
        free(scratch)

    return out


def jpegxl_decode(
    data,
    /,
    index=None,
    *,
    planar=None,
    hasalpha=None,
    keeporientation=None,
    primaries=None,
    transfer=None,
    whitepoint=None,
    gamma=None,
    numthreads=None,
    out=None,
    bint _info=False,
):
    """Return decoded JPEGXL image.

    Parameters:
        data:
            JPEGXL encoded image, codestream or container.
        index:
            Index of frame to decode.
            Negative indices are not supported.
            By default, all frames are decoded.
        planar:
            Return image in planar configuration (samples, height, width).
        hasalpha:
            Return image with alpha channel.
            An opaque alpha channel is appended if the image has none.
            If ``False``, alpha channels are omitted.
            By default, the channels of the image are returned.
        keeporientation:
            Ignore image orientation from codestream.
        primaries:
            Color primaries of output.
            Defaults to color primaries of image.
        transfer:
            Transfer function of output.
            Defaults to transfer function of image,
            or :py:attr:`~JPEGXL.TRANSFER_FUNCTION.GAMMA` if ``gamma``
            is specified.
        whitepoint:
            White point of output.
            Defaults to white point of image.
        gamma:
            Exponent of power-law transfer function of output.
            Required if ``transfer``
            is :py:attr:`~JPEGXL.TRANSFER_FUNCTION.GAMMA`.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses the libjxl default.
        out:
            Optional output array.

    Returns:
        Decoded image as uint8, uint16, float16,
        or float32 array.
        Shape is (height, width), (height, width, samples), or
        (samples, height, width).
        Multiple frames are stacked along a leading dimension.
        Color channels are followed by all extra channels in codestream order.
        Only XYB encoded (lossy) images can be converted to a different
        color encoding.

    Raises:
        ValueError:
            ``data`` is not a JPEGXL codestream or the color encoding of a
            non-XYB image cannot be changed.
        IndexError:
            Frame ``index`` is out of range.
        NotImplementedError:
            ``index`` is negative.
        JpegxlError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        const uint8_t[::1] src = data
        size_t srcsize = <size_t>src.shape[0]
        size_t dstsize = 0
        size_t samples = 0
        size_t num_color = 0
        size_t frames = 0
        size_t buffersize = 0
        size_t framesize = 0
        size_t planesize = 0
        size_t colorsize = 0
        size_t frameindex = 0
        size_t i
        ssize_t size = 0
        int itemsize = 0
        char *buffer = NULL
        char *scratch = NULL
        char *colors = NULL
        char *extras = NULL
        void *runner = NULL
        JxlDecoder *decoder = NULL
        JxlDecoderStatus status = JXL_DEC_SUCCESS
        JxlSignature signature
        JxlBasicInfo basic_info
        JxlPixelFormat pixel_format
        JxlBitDepth bit_depth
        JxlColorEncoding color_encoding
        JxlExtraChannelInfo extra_channel_info
        size_t num_threads = _default_threads(numthreads)
        size_t channel_index
        size_t position = 0
        size_t num_alpha = 0
        uint32_t opaque
        bint append_alpha = bool(hasalpha)  # None -> False
        bint drop_alpha = hasalpha is not None and not hasalpha
        bint keep_orientation = bool(keeporientation)  # None -> False
        bint is_planar = bool(planar)
        bint is_interleaved = False
        bint is_indexed = index is not None
        bint is_changed = False
        int events = JXL_DEC_BASIC_INFO
        int primaries_ = _enum_value(primaries, JPEGXL.PRIMARIES, -1)
        int transfer_ = _enum_value(transfer, JPEGXL.TRANSFER_FUNCTION, -1)
        int whitepoint_ = _enum_value(whitepoint, JPEGXL.WHITE_POINT, -1)
        double gamma_ = 0.0 if gamma is None else gamma
        bint set_color

    if data is out:
        raise ValueError('cannot transform in-place')

    if gamma is not None and transfer_ == -1:
        transfer_ = JXL_TRANSFER_FUNCTION_GAMMA
    set_color = primaries_ != -1 or transfer_ != -1 or whitepoint_ != -1
    if _info or set_color:
        events |= JXL_DEC_COLOR_ENCODING
    if not _info:
        events |= JXL_DEC_FULL_IMAGE

    # TODO: decode from ISOBMFF container ("box")

    signature = JxlSignatureCheck(<const uint8_t*>src._data, srcsize)
    if signature != JXL_SIG_CODESTREAM and signature != JXL_SIG_CONTAINER:
        raise ValueError('not a JPEG XL codestream')

    if index is None:
        frames = 0
        frameindex = 0
    elif index >= 0:
        frames = 1
        frameindex = index
    else:
        # TODO: implement advanced indexing
        raise NotImplementedError('advanced indexing not supported')

    try:
        with nogil:
            memset(<void*>&basic_info, 0, sizeof(JxlBasicInfo))
            memset(<void*>&pixel_format, 0, sizeof(JxlPixelFormat))
            memset(<void*>&bit_depth, 0, sizeof(JxlBitDepth))

            decoder = JxlDecoderCreate(NULL)
            if decoder == NULL:
                raise JpegxlError('JxlDecoderCreate', None)

            if num_threads == 0:
                num_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
            runner = JxlThreadParallelRunnerCreate(
                NULL, num_threads if num_threads > 1 else 0
            )
            if runner == NULL:
                raise JpegxlError('JxlThreadParallelRunnerCreate', None)
            status = JxlDecoderSetParallelRunner(
                decoder, JxlThreadParallelRunner, runner
            )
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSetParallelRunner', status)

            status = JxlDecoderSetInput(
                decoder, <const uint8_t*>src._data, srcsize
            )
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSetInput', status)
            # JxlDecoderCloseInput(decoder)

            if keep_orientation:
                status = JxlDecoderSetKeepOrientation(decoder, JXL_TRUE)
                if status != JXL_DEC_SUCCESS:
                    raise JpegxlError('JxlDecoderSetKeepOrientation', status)

            if frames == 0:
                frames = _jpegxl_framecount(decoder)
                if frames < 1:
                    raise RuntimeError('could not determine frame count')
                status = JxlDecoderSetInput(
                    decoder, <const uint8_t*>src._data, srcsize
                )
                if status != JXL_DEC_SUCCESS:
                    raise JpegxlError('JxlDecoderSetInput', status)
                # JxlDecoderCloseInput(decoder)

            if frameindex > 0:
                JxlDecoderSkipFrames(decoder, frameindex)
                frameindex = 0

            status = JxlDecoderSubscribeEvents(decoder, events)
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSubscribeEvents', status)

            while True:
                status = JxlDecoderProcessInput(decoder)
                if (
                    status == JXL_DEC_ERROR
                    or status == JXL_DEC_NEED_MORE_INPUT
                ):
                    raise JpegxlError('JxlDecoderProcessInput', status)

                if status == JXL_DEC_SUCCESS:
                    break

                if status == JXL_DEC_BASIC_INFO:
                    status = JxlDecoderGetBasicInfo(decoder, &basic_info)
                    if status != JXL_DEC_SUCCESS:
                        raise JpegxlError('JxlDecoderGetBasicInfo', status)

                    num_color = basic_info.num_color_channels
                    samples = num_color + basic_info.num_extra_channels
                    for channel_index in range(basic_info.num_extra_channels):
                        status = JxlDecoderGetExtraChannelInfo(
                            decoder, channel_index, &extra_channel_info
                        )
                        if status != JXL_DEC_SUCCESS:
                            raise JpegxlError(
                                'JxlDecoderGetExtraChannelInfo', status
                            )
                        if extra_channel_info.type == JXL_CHANNEL_ALPHA:
                            num_alpha += 1
                    append_alpha = append_alpha and num_alpha == 0
                    if append_alpha:
                        samples += 1
                    elif drop_alpha:
                        samples -= num_alpha
                    if samples == 1:
                        is_planar = False
                    # libjxl can interleave only alpha with color,
                    # and interleaves opaque alpha if the image has none
                    is_interleaved = not is_planar and (
                        samples == num_color
                        or (
                            samples == num_color + 1
                            and num_alpha == basic_info.num_extra_channels
                        )
                    )

                    with gil:

                        shape = int(basic_info.ysize), int(basic_info.xsize)
                        if is_planar:
                            shape = (int(samples), *shape)
                        elif samples > 1:
                            shape = (*shape, int(samples))
                        if frames > 1:
                            shape = (int(frames), *shape)

                        pixel_format.num_channels = <uint32_t>(
                            samples if is_interleaved else num_color
                        )
                        pixel_format.endianness = JXL_NATIVE_ENDIAN
                        pixel_format.align = 0  # TODO: allow strides

                        if basic_info.exponent_bits_per_sample > 0:

                            if basic_info.bits_per_sample == 32:
                                pixel_format.data_type = JXL_TYPE_FLOAT
                                dtype = numpy.float32
                            elif basic_info.bits_per_sample == 16:
                                pixel_format.data_type = JXL_TYPE_FLOAT16
                                dtype = numpy.float16
                            # elif basic_info.bits_per_sample == 64:
                            #     pixel_format.data_type = JXL_TYPE_FLOAT
                            #     dtype = numpy.float64
                            else:
                                raise ValueError(
                                    f'float{basic_info.bits_per_sample}'
                                    ' not supported'
                                )
                        elif basic_info.bits_per_sample <= 8:
                            # scale extra channels to bit depth of color
                            bit_depth.dtype = JXL_BIT_DEPTH_CUSTOM
                            bit_depth.bits_per_sample = (
                                basic_info.bits_per_sample
                            )
                            pixel_format.data_type = JXL_TYPE_UINT8
                            dtype = numpy.uint8
                        elif basic_info.bits_per_sample <= 16:
                            bit_depth.dtype = JXL_BIT_DEPTH_CUSTOM
                            bit_depth.bits_per_sample = (
                                basic_info.bits_per_sample
                            )
                            pixel_format.data_type = JXL_TYPE_UINT16
                            dtype = numpy.uint16
                        else:
                            dtype = numpy.float32
                            pixel_format.data_type = JXL_TYPE_FLOAT

                        if not _info:
                            out = _create_array(out, shape, dtype)
                            dst = out
                            dstsize = dst.nbytes
                            framesize = dstsize // frames
                            planesize = framesize // samples
                            colorsize = planesize * pixel_format.num_channels
                            itemsize = <int>dst.itemsize
                            size = <ssize_t>(planesize // itemsize)
                            buffer = dst.data

                    if (
                        buffer != NULL
                        and scratch == NULL
                        and not is_interleaved
                        and not (is_planar and num_color == 1)
                    ):
                        scratch = <char*>malloc(
                            colorsize if is_planar else framesize
                        )
                        if scratch == NULL:
                            raise MemoryError(
                                'failed to allocate frame buffer'
                            )

                elif status == JXL_DEC_COLOR_ENCODING:
                    if set_color:
                        status = JxlDecoderGetColorAsEncodedProfile(
                            decoder,
                            JXL_COLOR_PROFILE_TARGET_DATA,
                            &color_encoding,
                        )
                        if status != JXL_DEC_SUCCESS:
                            raise ValueError(
                                'color encoding of image cannot be changed'
                            )
                        if (
                            whitepoint_ != -1
                            and whitepoint_ != <int>color_encoding.white_point
                        ):
                            color_encoding.white_point = (
                                <JxlWhitePoint>whitepoint_
                            )
                            is_changed = True
                        if (
                            primaries_ != -1
                            and primaries_ != <int>color_encoding.primaries
                            and color_encoding.color_space
                            != JXL_COLOR_SPACE_GRAY
                        ):
                            color_encoding.primaries = <JxlPrimaries>primaries_
                            is_changed = True
                        if transfer_ != -1 and (
                            transfer_ != <int>color_encoding.transfer_function
                            or (
                                transfer_ == JXL_TRANSFER_FUNCTION_GAMMA
                                and (
                                    gamma_ - color_encoding.gamma > 1e-6
                                    or color_encoding.gamma - gamma_ > 1e-6
                                )
                            )
                        ):
                            color_encoding.transfer_function = (
                                <JxlTransferFunction>transfer_
                            )
                            color_encoding.gamma = gamma_
                            is_changed = True
                        if is_changed:
                            if basic_info.uses_original_profile:
                                raise ValueError(
                                    'color encoding of non-XYB image '
                                    'cannot be changed'
                                )
                            status = JxlDecoderSetPreferredColorProfile(
                                decoder, &color_encoding
                            )
                            if status != JXL_DEC_SUCCESS:
                                raise JpegxlError(
                                    'JxlDecoderSetPreferredColorProfile',
                                    status,
                                )

                    if _info:
                        with gil:
                            return {
                                '_codec': 'jpegxl',
                                'shape': shape,
                                'dtype': numpy.dtype(dtype),
                                'frames': int(frames),
                                'planar': None if samples == 1 else is_planar,
                                **_jpegxl_info(decoder, &basic_info),
                            }

                elif status == JXL_DEC_NEED_IMAGE_OUT_BUFFER:

                    if buffer == NULL:
                        raise RuntimeError('buffer == NULL')

                    if frameindex >= frames:
                        raise RuntimeError(f'{frameindex=} > {frames=}')

                    status = JxlDecoderImageOutBufferSize(
                        decoder, &pixel_format, &buffersize
                    )
                    if status != JXL_DEC_SUCCESS:
                        raise JpegxlError(
                            'JxlDecoderImageOutBufferSize', status
                        )
                    if buffersize != colorsize:
                        raise RuntimeError(f'{buffersize=} != {colorsize=}')

                    colors = buffer if scratch == NULL else scratch
                    extras = (buffer if is_planar else scratch) + colorsize

                    status = JxlDecoderSetImageOutBuffer(
                        decoder, &pixel_format, <void*>colors, buffersize
                    )
                    if status != JXL_DEC_SUCCESS:
                        raise JpegxlError(
                            'JxlDecoderSetImageOutBuffer', status
                        )

                    if bit_depth.dtype == JXL_BIT_DEPTH_CUSTOM:
                        # do not rescale uint images
                        status = JxlDecoderSetImageOutBitDepth(
                            decoder, &bit_depth
                        )
                        if status != JXL_DEC_SUCCESS:
                            raise JpegxlError(
                                'JxlDecoderSetImageOutBitDepth', status
                            )

                    if not is_interleaved:
                        position = 0
                        for channel_index in range(
                            basic_info.num_extra_channels
                        ):
                            if drop_alpha:
                                status = JxlDecoderGetExtraChannelInfo(
                                    decoder, channel_index, &extra_channel_info
                                )
                                if status != JXL_DEC_SUCCESS:
                                    raise JpegxlError(
                                        'JxlDecoderGetExtraChannelInfo', status
                                    )
                                if (
                                    extra_channel_info.type
                                    == JXL_CHANNEL_ALPHA
                                ):
                                    continue

                            status = JxlDecoderExtraChannelBufferSize(
                                decoder,
                                &pixel_format,
                                &buffersize,
                                <uint32_t>channel_index,
                            )
                            if status != JXL_DEC_SUCCESS:
                                raise JpegxlError(
                                    'JxlDecoderExtraChannelBufferSize', status
                                )
                            if buffersize != planesize:
                                raise RuntimeError(
                                    f'{buffersize=} != {planesize=}'
                                )

                            status = JxlDecoderSetExtraChannelBuffer(
                                decoder,
                                &pixel_format,
                                <void*>(extras + position * planesize),
                                buffersize,
                                <uint32_t>channel_index,
                            )
                            if status != JXL_DEC_SUCCESS:
                                raise JpegxlError(
                                    'JxlDecoderSetExtraChannelBuffer', status
                                )
                            position += 1

                        if append_alpha:
                            if bit_depth.dtype == JXL_BIT_DEPTH_CUSTOM:
                                opaque = (1 << bit_depth.bits_per_sample) - 1
                            elif itemsize == 2:
                                opaque = 0x3C00  # float16 1.0
                            else:
                                opaque = 0x3F800000  # float32 1.0
                            _fill_samples(
                                extras + position * planesize,
                                opaque,
                                size,
                                itemsize,
                            )

                elif status == JXL_DEC_FULL_IMAGE:
                    if scratch != NULL:
                        for i in range(num_color):
                            _copy_samples(
                                scratch + i * itemsize,
                                <ssize_t>num_color,
                                buffer
                                + i * (planesize if is_planar else itemsize),
                                1 if is_planar else <ssize_t>samples,
                                size,
                                itemsize,
                            )
                        if not is_planar:
                            for i in range(samples - num_color):
                                _copy_samples(
                                    scratch + colorsize + i * planesize,
                                    1,
                                    buffer + (num_color + i) * itemsize,
                                    <ssize_t>samples,
                                    size,
                                    itemsize,
                                )
                    buffer += framesize
                    frameindex += 1
                    if frameindex == frames:
                        break

                else:
                    raise RuntimeError(
                        f'JxlDecoderProcessInput unknown {status=}'
                    )

            if frameindex < frames:
                if is_indexed:
                    raise IndexError(f'frame index={frameindex} out of range')
                raise RuntimeError(f'decoded {frameindex} of {frames} frames')

    finally:
        if decoder != NULL:
            JxlDecoderDestroy(decoder)
        if runner != NULL:
            JxlThreadParallelRunnerDestroy(runner)
        free(scratch)

    return out


def jpegxl_info(
    data,
    /,
    *,
    planar=None,
    hasalpha=None,
    keeporientation=None,
    primaries=None,
    transfer=None,
    whitepoint=None,
    gamma=None,
):
    """Return information about JPEGXL image.

    Parameters:
        data:
            JPEGXL encoded image, codestream or container.
        planar:
            Describe image in planar configuration (samples, height, width).
        hasalpha:
            Describe shape of image with alpha channel.
            If ``False``, alpha channels are omitted.
            By default, the channels of the image are described.
        keeporientation:
            Describe image ignoring orientation from codestream.
        primaries:
            Color primaries of output.
            Defaults to color primaries of image.
        transfer:
            Transfer function of output.
            Defaults to transfer function of image,
            or :py:attr:`~JPEGXL.TRANSFER_FUNCTION.GAMMA`
            if ``gamma`` is specified.
        whitepoint:
            White point of output.
            Defaults to white point of image.
        gamma:
            Exponent of power-law transfer function of output.
            Required if ``transfer``
            is :py:attr:`~JPEGXL.TRANSFER_FUNCTION.GAMMA`.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``frames``,
        ``planar``, ``bitspersample``, ``extrachannels``, ``orientation``,
        ``animation``, ``usecontainer``, ``xyb``, ``colorspace``,
        ``primaries``, ``transfer``, ``whitepoint``, ``gamma``, and
        ``iccprofile``.
        The ``xyb`` value indicates whether the image is internally encoded
        in the XYB color space.
        The ``colorspace``, ``primaries``, ``transfer``, ``whitepoint``,
        ``gamma``, and ``iccprofile`` values describe the pixels returned
        by :py:func:`jpegxl_decode` called with the same color arguments.
        They are ``None`` if not available.

    """
    return jpegxl_decode(
        data,
        planar=planar,
        hasalpha=hasalpha,
        keeporientation=keeporientation,
        primaries=primaries,
        transfer=transfer,
        whitepoint=whitepoint,
        gamma=gamma,
        numthreads=1,
        _info=True,
    )


cdef void _copy_samples(
    const char *src,
    const ssize_t srcstride,
    char *dst,
    const ssize_t dststride,
    const ssize_t size,
    const int itemsize,
) noexcept nogil:
    """Copy samples between buffers with strides in number of samples."""
    cdef:
        ssize_t i

    if itemsize == 1:
        for i in range(size):
            dst[i * dststride] = src[i * srcstride]
    elif itemsize == 2:
        for i in range(size):
            (<uint16_t*>dst)[i * dststride] = (<const uint16_t*>src)[
                i * srcstride
            ]
    else:
        for i in range(size):
            (<uint32_t*>dst)[i * dststride] = (<const uint32_t*>src)[
                i * srcstride
            ]


cdef void _fill_samples(
    char *dst,
    const uint32_t value,
    const ssize_t size,
    const int itemsize,
) noexcept nogil:
    """Fill buffer with bit pattern of sample value."""
    cdef:
        ssize_t i

    if itemsize == 1:
        memset(<void*>dst, <int>value, <size_t>size)
    elif itemsize == 2:
        for i in range(size):
            (<uint16_t*>dst)[i] = <uint16_t>value
    else:
        for i in range(size):
            (<uint32_t*>dst)[i] = value


cdef dict _jpegxl_info(
    JxlDecoder *decoder,
    JxlBasicInfo *basic_info,
):
    """Return information from JPEGXL basic info and color encoding."""
    cdef:
        JxlExtraChannelInfo extra_channel_info
        JxlColorEncoding color_encoding
        JxlDecoderStatus status
        size_t size = 0
        bytes iccprofile = None
        size_t i

    extrachannels = []
    for i in range(basic_info.num_extra_channels):
        status = JxlDecoderGetExtraChannelInfo(decoder, i, &extra_channel_info)
        if status != JXL_DEC_SUCCESS:
            raise JpegxlError('JxlDecoderGetExtraChannelInfo', status)
        extrachannels.append(
            _enum_or_int(extra_channel_info.type, JPEGXL.CHANNEL)
        )

    colorspace = primaries = transfer = whitepoint = gamma = None
    status = JxlDecoderGetColorAsEncodedProfile(
        decoder, JXL_COLOR_PROFILE_TARGET_DATA, &color_encoding
    )
    if status == JXL_DEC_SUCCESS:
        colorspace = _enum_or_int(
            color_encoding.color_space, JPEGXL.COLOR_SPACE
        )
        if color_encoding.color_space != JXL_COLOR_SPACE_GRAY:
            primaries = _enum_or_int(
                color_encoding.primaries, JPEGXL.PRIMARIES
            )
        transfer = _enum_or_int(
            color_encoding.transfer_function, JPEGXL.TRANSFER_FUNCTION
        )
        whitepoint = _enum_or_int(
            color_encoding.white_point, JPEGXL.WHITE_POINT
        )
        if color_encoding.transfer_function == JXL_TRANSFER_FUNCTION_GAMMA:
            gamma = float(color_encoding.gamma)

    status = JxlDecoderGetICCProfileSize(
        decoder, JXL_COLOR_PROFILE_TARGET_DATA, &size
    )
    if status == JXL_DEC_SUCCESS and size > 0:
        iccprofile = PyBytes_FromStringAndSize(NULL, <Py_ssize_t>size)
        status = JxlDecoderGetColorAsICCProfile(
            decoder,
            JXL_COLOR_PROFILE_TARGET_DATA,
            <uint8_t*>PyBytes_AsString(iccprofile),
            size,
        )
        if status != JXL_DEC_SUCCESS:
            raise JpegxlError('JxlDecoderGetColorAsICCProfile', status)

    return {
        'bitspersample': int(basic_info.bits_per_sample),
        'extrachannels': tuple(extrachannels),
        'orientation': int(basic_info.orientation),
        'animation': bool(basic_info.have_animation),
        'usecontainer': bool(basic_info.have_container),
        'xyb': not basic_info.uses_original_profile,
        'colorspace': colorspace,
        'primaries': primaries,
        'transfer': transfer,
        'whitepoint': whitepoint,
        'gamma': gamma,
        'iccprofile': iccprofile,
    }


def jpegxl_encode_jpeg(
    data,
    /,
    *,
    numthreads=None,
    out=None,
):
    """Return JPEGXL encoded image from JPEG stream.

    The JPEG stream is losslessly transcoded and can be reconstructed
    with :py:func:`jpegxl_decode_jpeg`.
    The codestream is wrapped in an ISOBMFF container to store JPEG
    reconstruction data.

    Parameters:
        data:
            JPEG encoded image.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses the libjxl default.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        JpegxlError:
            Transcoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        size_t srcsize = <size_t>src.shape[0]
        size_t avail_out = 0
        uint8_t *next_out = NULL
        output_t *output = NULL
        void *runner = NULL
        JxlEncoder *encoder = NULL
        JxlEncoderFrameSettings *frame_settings = NULL
        JxlEncoderStatus status = JXL_ENC_SUCCESS
        size_t num_threads = _default_threads(numthreads)

    if data is out:
        raise ValueError('cannot transform in-place')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is not None:
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    elif dstsize > 0:
        out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    else:
        output = output_new(NULL, max(<size_t>32768, _align_size_t(srcsize)))

    try:
        with nogil:
            if output == NULL:
                raise MemoryError('output_new failed')

            encoder = JxlEncoderCreate(NULL)
            if encoder == NULL:
                raise JpegxlError('JxlEncoderCreate', None)

            frame_settings = JxlEncoderFrameSettingsCreate(encoder, NULL)
            if frame_settings == NULL:
                raise JpegxlError('JxlEncoderFrameSettingsCreate', None)

            if num_threads == 0:
                num_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
            runner = JxlThreadParallelRunnerCreate(
                NULL, num_threads if num_threads > 1 else 0
            )
            if runner == NULL:
                raise JpegxlError('JxlThreadParallelRunnerCreate', None)
            status = JxlEncoderSetParallelRunner(
                encoder, JxlThreadParallelRunner, runner
            )
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderSetParallelRunner', status)

            # JxlEncoderSetBasicInfo
            # JxlEncoderSetColorEncoding
            # JxlEncoderSetICCProfile
            # will implicitly be called with the parameters of the JPEG frame

            status = JxlEncoderStoreJPEGMetadata(encoder, JXL_TRUE)
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderStoreJPEGMetadata', status)

            status = JxlEncoderAddJPEGFrame(
                frame_settings, <const uint8_t*>src._data, srcsize
            )
            if status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderAddJPEGFrame', status)

            JxlEncoderCloseInput(encoder)

            while True:
                next_out = output.data + output.used
                avail_out = output.size - output.used

                status = JxlEncoderProcessOutput(
                    encoder, &next_out, &avail_out
                )

                if output_seek(output, output.size - avail_out) == 0:
                    raise RuntimeError('output_seek returned 0')

                if status != JXL_ENC_NEED_MORE_OUTPUT or output.owner == 0:
                    break

                if (
                    output_resize(
                        output,
                        _align_size_t(
                            min(
                                output.size + <size_t>33554432,  # 32 MB
                                output.size * 2,
                            )
                        ),
                    )
                    == 0
                ):
                    raise RuntimeError('output_resize returned 0')

            if status == JXL_ENC_ERROR:
                raise JpegxlError(
                    'JxlEncoderProcessOutput', JxlEncoderGetError(encoder)
                )
            elif status != JXL_ENC_SUCCESS:
                raise JpegxlError('JxlEncoderProcessOutput', status)

        if output.owner:
            out = _create_output(out, output.used, <const char*>output.data)
        else:
            out = _return_output(out, output.size, output.used, outgiven)

    finally:
        if encoder != NULL:
            JxlEncoderDestroy(encoder)
        if runner != NULL:
            JxlThreadParallelRunnerDestroy(runner)
        if output != NULL:
            output_del(output)

    return out


def jpegxl_decode_jpeg(
    data,
    /,
    *,
    numthreads=None,
    out=None,
):
    """Return JPEG encoded image from JPEG XL.

    Reconstruct original JPEG stream from JPEGXL image created
    with :py:func:`jpegxl_encode_jpeg`.

    Parameters:
        data:
            JPEGXL encoded image containing JPEG reconstruction data.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses the libjxl default.
        out:
            Optional output buffer.

    Returns:
        JPEG encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            ``data`` is not a JPEGXL codestream, cannot be transcoded to JPEG,
            or does not fit into ``out``.
        JpegxlError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        size_t srcsize = <size_t>src.shape[0]
        output_t *output = NULL
        void *runner = NULL
        JxlDecoder *decoder = NULL
        JxlDecoderStatus status = JXL_DEC_SUCCESS
        JxlSignature signature
        size_t num_threads = _default_threads(numthreads)

    if data is out:
        raise ValueError('cannot transform in-place')

    signature = JxlSignatureCheck(<const uint8_t*>src._data, srcsize)
    if signature != JXL_SIG_CODESTREAM and signature != JXL_SIG_CONTAINER:
        raise ValueError('not a JPEG XL codestream')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is not None:
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    elif dstsize > 0:
        out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]
        output = output_new(<uint8_t*>dst._data, dstsize)
    else:
        output = output_new(NULL, _align_size_t(srcsize * 3) // 2 + 1024)
    if output == NULL:
        raise MemoryError('output_new failed')

    try:
        with nogil:
            decoder = JxlDecoderCreate(NULL)
            if decoder == NULL:
                raise JpegxlError('JxlDecoderCreate', None)

            if num_threads == 0:
                num_threads = JxlThreadParallelRunnerDefaultNumWorkerThreads()
            runner = JxlThreadParallelRunnerCreate(
                NULL, num_threads if num_threads > 1 else 0
            )
            if runner == NULL:
                raise JpegxlError('JxlThreadParallelRunnerCreate', None)
            status = JxlDecoderSetParallelRunner(
                decoder, JxlThreadParallelRunner, runner
            )
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSetParallelRunner', status)

            status = JxlDecoderSetInput(
                decoder, <const uint8_t*>src._data, srcsize
            )
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSetInput', status)
            # JxlDecoderCloseInput(decoder)

            status = JxlDecoderSubscribeEvents(
                decoder, JXL_DEC_FULL_IMAGE | JXL_DEC_JPEG_RECONSTRUCTION
            )
            if status != JXL_DEC_SUCCESS:
                raise JpegxlError('JxlDecoderSubscribeEvents', status)

            while True:
                status = JxlDecoderProcessInput(decoder)
                if (
                    status == JXL_DEC_ERROR
                    or status == JXL_DEC_NEED_MORE_INPUT
                ):
                    raise JpegxlError('JxlDecoderProcessInput', status)

                if status == JXL_DEC_SUCCESS:
                    break

                elif status == JXL_DEC_JPEG_RECONSTRUCTION:
                    status = JxlDecoderSetJPEGBuffer(
                        decoder, output.data, output.size
                    )
                    if status != JXL_DEC_SUCCESS:
                        raise JpegxlError('JxlDecoderSetJPEGBuffer', status)

                elif status == JXL_DEC_JPEG_NEED_MORE_OUTPUT:
                    if output.owner == 0:
                        raise ValueError('cannot resize output buffer')

                    output.used = output.size - JxlDecoderReleaseJPEGBuffer(
                        decoder
                    )

                    if (
                        output_resize(
                            output, _align_size_t((output.size * 3) // 2)
                        )
                        == 0
                    ):
                        raise RuntimeError('output_resize returned 0')

                    status = JxlDecoderSetJPEGBuffer(
                        decoder,
                        output.data + output.used,
                        output.size - output.used,
                    )
                    if status != JXL_DEC_SUCCESS:
                        raise JpegxlError('JxlDecoderSetJPEGBuffer', status)

                elif status == JXL_DEC_FULL_IMAGE:
                    output.used = output.size - JxlDecoderReleaseJPEGBuffer(
                        decoder
                    )
                    break

                elif status == JXL_DEC_NEED_IMAGE_OUT_BUFFER:
                    # TODO: support grayscale or multiple frames
                    raise ValueError(
                        "can't transcode grayscale or animated JPEG XL to JPEG"
                    )

                else:
                    raise RuntimeError(
                        f'JxlDecoderProcessInput unknown {status=}'
                    )

        if output.owner:
            out = _create_output(out, output.used, <const char*>output.data)
        else:
            out = _return_output(out, output.size, output.used, outgiven)

    finally:
        if decoder != NULL:
            JxlDecoderDestroy(decoder)
        if runner != NULL:
            JxlThreadParallelRunnerDestroy(runner)
        if output != NULL:
            output_del(output)

    return out


cdef size_t _jpegxl_framecount(JxlDecoder *decoder) noexcept nogil:
    """Return number of frames."""
    cdef:
        JxlDecoderStatus status = JXL_DEC_SUCCESS
        size_t framecount = 0

    status = JxlDecoderSubscribeEvents(decoder, JXL_DEC_FRAME)
    if status != JXL_DEC_SUCCESS:
        return 0

    while True:
        status = JxlDecoderProcessInput(decoder)
        if status == JXL_DEC_ERROR or status == JXL_DEC_NEED_MORE_INPUT:
            break
        if status == JXL_DEC_SUCCESS:
            break
        if status == JXL_DEC_FRAME:
            framecount += 1
        else:
            return 0

    JxlDecoderRewind(decoder)
    return framecount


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
