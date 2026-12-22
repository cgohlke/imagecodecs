# imagecodecs/_avif.pyx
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

"""AVIF codec for the imagecodecs package."""

include '_shared.pxi'

from libavif cimport *


class AVIF:
    """AVIF array-bytes codec for lossy and lossless AV1 compressed images.

    AVIF (AV1 Image File Format) stores AV1 intra-coded frames in a HEIF
    container. The aom encoder is selected automatically for lossless and
    monochrome images.

    Implemented using the `libavif`_ library.

    Specified in the AV1 Image File Format specification of the Alliance for
    Open Media.

    See also :py:class:`HEIF`, :py:class:`JPEGXL`, and :py:class:`WEBP`.

    """

    available = True

    class PIXEL_FORMAT(enum.IntEnum):
        """AVIF codec pixel formats."""

        NONE = AVIF_PIXEL_FORMAT_NONE
        YUV444 = AVIF_PIXEL_FORMAT_YUV444
        YUV422 = AVIF_PIXEL_FORMAT_YUV422
        YUV420 = AVIF_PIXEL_FORMAT_YUV420
        YUV400 = AVIF_PIXEL_FORMAT_YUV400
        COUNT = AVIF_PIXEL_FORMAT_COUNT

    class QUALITY(enum.IntEnum):
        """AVIF codec quality."""

        DEFAULT = AVIF_QUALITY_DEFAULT  # -1
        LOSSLESS = AVIF_QUALITY_LOSSLESS  # 100
        WORST = AVIF_QUALITY_WORST  # 0
        BEST = AVIF_QUALITY_BEST  # 100

    class SPEED(enum.IntEnum):
        """AVIF codec speeds."""

        DEFAULT = AVIF_SPEED_DEFAULT
        SLOWEST = AVIF_SPEED_SLOWEST
        FASTEST = AVIF_SPEED_FASTEST

    class CHROMA_UPSAMPLING(enum.IntEnum):
        """AVIF codec chroma upsampling types."""

        AUTOMATIC = AVIF_CHROMA_UPSAMPLING_AUTOMATIC
        FASTEST = AVIF_CHROMA_UPSAMPLING_FASTEST
        BEST_QUALITY = AVIF_CHROMA_UPSAMPLING_BEST_QUALITY
        NEAREST = AVIF_CHROMA_UPSAMPLING_NEAREST
        BILINEAR = AVIF_CHROMA_UPSAMPLING_BILINEAR

    class CODEC_CHOICE(enum.IntEnum):
        """AVIF codec choices."""

        AUTO = AVIF_CODEC_CHOICE_AUTO
        AOM = AVIF_CODEC_CHOICE_AOM
        DAV1D = AVIF_CODEC_CHOICE_DAV1D
        LIBGAV1 = AVIF_CODEC_CHOICE_LIBGAV1
        RAV1E = AVIF_CODEC_CHOICE_RAV1E
        SVT = AVIF_CODEC_CHOICE_SVT
        AVM = AVIF_CODEC_CHOICE_AVM

    class COLOR_PRIMARIES(enum.IntEnum):
        """AVIF color primaries."""

        UNKNOWN = AVIF_COLOR_PRIMARIES_UNKNOWN
        BT709 = AVIF_COLOR_PRIMARIES_BT709
        SRGB = AVIF_COLOR_PRIMARIES_SRGB
        IEC61966_2_4 = AVIF_COLOR_PRIMARIES_IEC61966_2_4
        UNSPECIFIED = AVIF_COLOR_PRIMARIES_UNSPECIFIED
        BT470M = AVIF_COLOR_PRIMARIES_BT470M
        BT470BG = AVIF_COLOR_PRIMARIES_BT470BG
        BT601 = AVIF_COLOR_PRIMARIES_BT601
        SMPTE240 = AVIF_COLOR_PRIMARIES_SMPTE240
        GENERIC_FILM = AVIF_COLOR_PRIMARIES_GENERIC_FILM
        BT2020 = AVIF_COLOR_PRIMARIES_BT2020
        BT2100 = AVIF_COLOR_PRIMARIES_BT2100
        XYZ = AVIF_COLOR_PRIMARIES_XYZ
        SMPTE431 = AVIF_COLOR_PRIMARIES_SMPTE431
        SMPTE432 = AVIF_COLOR_PRIMARIES_SMPTE432
        DCI_P3 = AVIF_COLOR_PRIMARIES_DCI_P3
        EBU3213 = AVIF_COLOR_PRIMARIES_EBU3213

    class TRANSFER_CHARACTERISTICS(enum.IntEnum):
        """AVIF transfer characteristics."""

        UNKNOWN = AVIF_TRANSFER_CHARACTERISTICS_UNKNOWN
        BT709 = AVIF_TRANSFER_CHARACTERISTICS_BT709
        UNSPECIFIED = AVIF_TRANSFER_CHARACTERISTICS_UNSPECIFIED
        BT470M = AVIF_TRANSFER_CHARACTERISTICS_BT470M
        BT470BG = AVIF_TRANSFER_CHARACTERISTICS_BT470BG
        BT601 = AVIF_TRANSFER_CHARACTERISTICS_BT601
        SMPTE240 = AVIF_TRANSFER_CHARACTERISTICS_SMPTE240
        LINEAR = AVIF_TRANSFER_CHARACTERISTICS_LINEAR
        LOG100 = AVIF_TRANSFER_CHARACTERISTICS_LOG100
        LOG100_SQRT10 = AVIF_TRANSFER_CHARACTERISTICS_LOG100_SQRT10
        IEC61966 = AVIF_TRANSFER_CHARACTERISTICS_IEC61966
        BT1361 = AVIF_TRANSFER_CHARACTERISTICS_BT1361
        SRGB = AVIF_TRANSFER_CHARACTERISTICS_SRGB
        BT2020_10BIT = AVIF_TRANSFER_CHARACTERISTICS_BT2020_10BIT
        BT2020_12BIT = AVIF_TRANSFER_CHARACTERISTICS_BT2020_12BIT
        PQ = AVIF_TRANSFER_CHARACTERISTICS_PQ
        SMPTE2084 = AVIF_TRANSFER_CHARACTERISTICS_SMPTE2084
        SMPTE428 = AVIF_TRANSFER_CHARACTERISTICS_SMPTE428
        HLG = AVIF_TRANSFER_CHARACTERISTICS_HLG

    class MATRIX_COEFFICIENTS(enum.IntEnum):
        """AVIF matrix coefficients."""

        IDENTITY = AVIF_MATRIX_COEFFICIENTS_IDENTITY
        BT709 = AVIF_MATRIX_COEFFICIENTS_BT709
        UNSPECIFIED = AVIF_MATRIX_COEFFICIENTS_UNSPECIFIED
        FCC = AVIF_MATRIX_COEFFICIENTS_FCC
        BT470BG = AVIF_MATRIX_COEFFICIENTS_BT470BG
        BT601 = AVIF_MATRIX_COEFFICIENTS_BT601
        SMPTE240 = AVIF_MATRIX_COEFFICIENTS_SMPTE240
        YCGCO = AVIF_MATRIX_COEFFICIENTS_YCGCO
        BT2020_NCL = AVIF_MATRIX_COEFFICIENTS_BT2020_NCL
        BT2020_CL = AVIF_MATRIX_COEFFICIENTS_BT2020_CL
        SMPTE2085 = AVIF_MATRIX_COEFFICIENTS_SMPTE2085
        CHROMA_DERIVED_NCL = AVIF_MATRIX_COEFFICIENTS_CHROMA_DERIVED_NCL
        CHROMA_DERIVED_CL = AVIF_MATRIX_COEFFICIENTS_CHROMA_DERIVED_CL
        ICTCP = AVIF_MATRIX_COEFFICIENTS_ICTCP
        YCGCO_RE = AVIF_MATRIX_COEFFICIENTS_YCGCO_RE
        YCGCO_RO = AVIF_MATRIX_COEFFICIENTS_YCGCO_RO


class AvifError(RuntimeError):
    """AVIF codec exception."""

    def __init__(self, func, err, char *diag=NULL):
        cdef:
            char *errormessage
            int errorcode

        try:
            errorcode = int(err)
            errormessage = <char*>avifResultToString(<avifResult>errorcode)
            if errormessage == NULL:
                raise RuntimeError('avifResultToString returned NULL')
            msg = errormessage.decode()
        except Exception:
            msg = 'NULL' if err is None else f'unknown error {err!r}'
        msg = f'{func} returned {msg!r}'
        if diag != NULL and len(diag) > 0:
            msg = f'{msg} ({diag.decode()})'
        super().__init__(msg)


def avif_version():
    """Return libavif library version."""
    return 'libavif {}.{}.{}'.format(
        AVIF_VERSION_MAJOR, AVIF_VERSION_MINOR, AVIF_VERSION_PATCH
    )


def avif_check(const uint8_t[::1] data not None, /):
    """Return whether data is AVIF encoded image or None if unknown."""
    cdef:
        avifROData rodata

    rodata.data = <const uint8_t*>data._data
    rodata.size = <size_t>data.shape[0]
    return bool(avifPeekCompatibleFileType(&rodata))


def avif_encode(
    data,
    /,
    level=None,
    *,
    speed=None,
    tilelog2=None,
    bitspersample=None,
    pixelformat=None,
    codec=None,
    primaries=None,
    transfer=None,
    matrix=None,
    iccprofile=None,
    numthreads=None,
    out=None,
):
    """Return AVIF encoded image.

    Parameters:
        data:
            Image to encode.
            Grayscale, RGB, and RGBA layouts with
            8, 10, 12, or 16-bit unsigned integer samples are supported.
        level:
            Quality from 0 (lowest) to 100 (lossless).
            Negative values select the libavif default quality.
            By default, lossless encoding is used.
        speed:
            Encoder speed from 0 (slowest) to 10 (fastest).
            Defaults to ``6``.
        tilelog2:
            Log2 of the number of tile columns and rows.
            A tuple of ``(cols, rows)`` in the range 0 to 6.
        bitspersample:
            Number of bits per sample, 8, 10, 12, or 16.
            By default, the bit depth is derived from the dtype of ``data``.
        pixelformat:
            Chroma subsampling format.
            Monochrome data is always encoded as YUV400.
        codec:
            Encoder codec.
            Automatic selection uses AOM for lossless or monochrome images.
        primaries:
            Color primaries code.
        transfer:
            Transfer characteristics code.
        matrix:
            Matrix coefficients code.
            Overrides the matrix coefficients selected by the encoder.
        iccprofile:
            ICC profile to embed in the image.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses half the number of CPUs.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            The data shape, dtype, or ``bitspersample`` is invalid,
            ``tilelog2`` or ``pixelformat`` is out of range,
            or ``out`` is too small.
        AvifError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint8_t[::1] icc_
        ssize_t dstsize, size
        ssize_t itemsize = src.dtype.itemsize
        int quality = AVIF_QUALITY_LOSSLESS
        int speed_ = AVIF_SPEED_DEFAULT
        int tilerowslog2 = 0
        int tilecolslog2 = 0
        # int duration = 1
        int timescale = 1
        int keyframeinterval = 0
        int maxthreads = _default_threads(numthreads)
        uint32_t depth
        size_t rawsize
        size_t iccsize = 0
        bint monochrome = 0  # must be initialized
        bint hasalpha = 0
        # bint isfloat = 0
        avifEncoder *encoder = NULL
        avifImage *image = NULL
        avifRGBImage rgb
        avifRWData raw  # = AVIF_DATA_EMPTY
        avifPixelFormat yuvformat = AVIF_PIXEL_FORMAT_YUV444
        avifAddImageFlags flags = AVIF_ADD_IMAGE_FLAG_NONE
        avifCodecChoice codecchoice = AVIF_CODEC_CHOICE_AUTO
        avifColorPrimaries primaries_ = <avifColorPrimaries><int>_enum_value(
            primaries, AVIF.COLOR_PRIMARIES, AVIF_COLOR_PRIMARIES_UNSPECIFIED
        )
        avifTransferCharacteristics transfer_ = (
            <avifTransferCharacteristics><int>_enum_value(
                transfer,
                AVIF.TRANSFER_CHARACTERISTICS,
                AVIF_TRANSFER_CHARACTERISTICS_UNSPECIFIED,
            )
        )
        avifMatrixCoefficients matrix_ = (
            <avifMatrixCoefficients><int>_enum_value(
                matrix,
                AVIF.MATRIX_COEFFICIENTS,
                AVIF_MATRIX_COEFFICIENTS_UNSPECIFIED,
            )
        )
        avifResult res
        imagelayout_t layout

    _image_layout(
        IC_UINT
        | IC_SZ1
        | IC_SZ2
        | IC_GRAY
        | IC_RGB
        | IC_ALPHA
        | IC_FRAMES
        | IC_BPS,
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

    if not (
        layout.height > 0
        and layout.height <= INT32_MAX
        and layout.width <= INT32_MAX
    ):
        raise ValueError('invalid data shape, strides, or dtype')

    monochrome = layout.samples < 3
    hasalpha = layout.extracount > 0

    # TODO: float16 is not yet implemented in libavif
    # if src.dtype == numpy.float16:
    #     isfloat = 1
    #     depth = 16
    if bitspersample is None:
        depth = <uint32_t>layout.bitspersample
    else:
        depth = layout.bitspersample
        if depth not in {8, 10, 12, 16}:
            raise ValueError('invalid bitspersample')

    if tilelog2 is not None:
        tilecolslog2, tilerowslog2 = tilelog2
        if not (0 <= tilecolslog2 <= 6 and 0 <= tilerowslog2 <= 6):
            raise ValueError(
                f'invalid {tilelog2=}, expected (cols, rows) in range [0, 6]'
            )

    quality = _default_value(
        level,
        AVIF_QUALITY_LOSSLESS,  # 100
        AVIF_QUALITY_DEFAULT,  # -1
        AVIF_QUALITY_BEST,  # 100
    )

    # use default speed from avifenc (AVIF_SPEED_DEFAULT=-1 is too slow)
    speed_ = _default_value(speed, 6, AVIF_SPEED_DEFAULT, AVIF_SPEED_FASTEST)

    codecchoice = _enum_value(codec, AVIF.CODEC_CHOICE, AVIF_CODEC_CHOICE_AUTO)

    if pixelformat is not None:
        yuvformat = _enum_value(pixelformat, AVIF.PIXEL_FORMAT)
        if not (
            yuvformat == AVIF_PIXEL_FORMAT_YUV444
            or yuvformat == AVIF_PIXEL_FORMAT_YUV422
            or yuvformat == AVIF_PIXEL_FORMAT_YUV420
            or yuvformat == AVIF_PIXEL_FORMAT_YUV400
        ):
            raise ValueError(f'invalid {pixelformat=}')
    if monochrome:
        yuvformat = AVIF_PIXEL_FORMAT_YUV400
        # quality = AVIF_QUALITY_LOSSLESS

    if iccprofile is not None:
        icc_ = iccprofile
        iccsize = <size_t>icc_.shape[0]

    raw.data = NULL
    raw.size = 0

    try:
        with nogil:
            encoder = avifEncoderCreate()
            if encoder == NULL:
                raise AvifError('avifEncoderCreate', None)

            encoder.quality = quality
            encoder.qualityAlpha = AVIF_QUALITY_LOSSLESS
            encoder.maxThreads = maxthreads
            encoder.tileRowsLog2 = tilerowslog2
            encoder.tileColsLog2 = tilecolslog2
            encoder.speed = speed_
            encoder.keyframeInterval = keyframeinterval
            encoder.timescale = timescale
            encoder.creationTime = 1700000000
            encoder.modificationTime = 1700000000

            image = avifImageCreate(
                <uint32_t>layout.width,
                <uint32_t>layout.height,
                depth,
                yuvformat,
            )
            if image == NULL:
                raise AvifError('avifImageCreate', None, encoder.diag.error)

            if monochrome or quality == AVIF_QUALITY_LOSSLESS:
                if codecchoice == AVIF_CODEC_CHOICE_AUTO:
                    encoder.codecChoice = AVIF_CODEC_CHOICE_AOM
                else:
                    encoder.codecChoice = codecchoice
                if yuvformat == AVIF_PIXEL_FORMAT_YUV444:
                    image.matrixCoefficients = (
                        AVIF_MATRIX_COEFFICIENTS_IDENTITY
                    )
                elif not monochrome:
                    image.matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601
            else:
                encoder.codecChoice = codecchoice
                image.matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601

            image.yuvRange = AVIF_RANGE_FULL

            if primaries_ != AVIF_COLOR_PRIMARIES_UNSPECIFIED:
                image.colorPrimaries = primaries_
            if transfer_ != AVIF_TRANSFER_CHARACTERISTICS_UNSPECIFIED:
                image.transferCharacteristics = transfer_
            if matrix_ != AVIF_MATRIX_COEFFICIENTS_UNSPECIFIED:
                image.matrixCoefficients = matrix_

            if iccsize > 0:
                res = avifImageSetProfileICC(
                    image, <const uint8_t*>icc_._data, iccsize
                )
                if res != AVIF_RESULT_OK:
                    raise AvifError(
                        'avifImageSetProfileICC', res, encoder.diag.error
                    )

            avifRGBImageSetDefaults(&rgb, image)

            if monochrome:
                if hasalpha:
                    rgb.format = AVIF_RGB_FORMAT_GRAYA
                else:
                    rgb.format = AVIF_RGB_FORMAT_GRAY
            elif hasalpha:
                rgb.format = AVIF_RGB_FORMAT_RGBA
            else:
                rgb.format = AVIF_RGB_FORMAT_RGB
            rgb.depth = depth
            rgb.pixels = <uint8_t*>src.data
            rgb.rowBytes = <uint32_t>(layout.width * layout.samples * itemsize)
            # rgb.isFloat = isfloat
            # rgb.maxThreads = maxthreads
            size = layout.height * layout.width * layout.samples * itemsize

            if layout.frames == 1:
                flags = AVIF_ADD_IMAGE_FLAG_SINGLE

            for _i in range(layout.frames):

                res = avifImageRGBToYUV(image, &rgb)
                if res != AVIF_RESULT_OK:
                    raise AvifError(
                        'avifImageRGBToYUV', res, encoder.diag.error
                    )

                res = avifEncoderAddImage(encoder, image, 1, flags)
                if res != AVIF_RESULT_OK:
                    raise AvifError(
                        'avifEncoderAddImage', res, encoder.diag.error
                    )

                rgb.pixels += size

            res = avifEncoderFinish(encoder, &raw)
            if res != AVIF_RESULT_OK:
                raise AvifError('avifEncoderFinish', res, encoder.diag.error)

        out, dstsize, outgiven, outtype = _parse_output(out)
        if out is None:
            if dstsize < 0:
                dstsize = <ssize_t>raw.size
            elif <size_t>dstsize < raw.size:
                raise ValueError('output too small')
            out = _create_output(outtype, dstsize)

        dst = out
        dstsize = dst.shape[0]
        if <size_t>dstsize < raw.size:
            raise ValueError('output too small')
        memcpy(<void*>dst._data, <const void*>raw.data, raw.size)
        rawsize = raw.size

    finally:
        avifRWDataFree(&raw)
        if encoder != NULL:
            avifEncoderDestroy(encoder)
        if image != NULL:
            avifImageDestroy(image)

    del dst
    return _return_output(out, dstsize, rawsize, outgiven)


def avif_decode(
    data,
    /,
    index=None,
    *,
    codec=None,
    numthreads=None,
    out=None,
    bint _info=False,
):
    """Return decoded AVIF image.

    Parameters:
        data:
            Data to decode.
        index:
            Frame index of animations.
            Negative values count from the end.
            By default, all frames of an animation are decoded.
        codec:
            Decoder codec.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses half the number of CPUs.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.
        Uint8 or uint16 array of shape (height, width), with samples and
        frames dimensions added where applicable.

    Raises:
        ValueError:
            Attempt to transform in-place.
        IndexError:
            ``index`` is out of range.
        AvifError:
            Decoding failed.

    """
    cdef:
        numpy.ndarray dst
        const uint8_t[::1] src = data
        ssize_t srcsize = src.shape[0]
        ssize_t frameindex = -1
        ssize_t samples, size, itemsize, i, imagecount
        uint32_t width, height, depth
        bint monochrome = 0  # must be initialized
        bint hasalpha = 0
        int maxthreads = _default_threads(numthreads)
        avifDecoder *decoder = NULL
        avifImage *image = NULL
        avifRGBImage rgb
        avifCodecChoice codecchoice = _enum_value(
            codec, AVIF.CODEC_CHOICE, AVIF_CODEC_CHOICE_AUTO
        )
        avifResult res

    if data is out:
        raise ValueError('cannot transform in-place')

    try:
        with nogil:
            decoder = avifDecoderCreate()
            if decoder == NULL:
                raise AvifError('avifDecoderCreate', None)

            # required to read AVIF files created by ImageMagick
            decoder.strictFlags = AVIF_STRICT_DISABLED

            decoder.codecChoice = codecchoice
            decoder.maxThreads = maxthreads

            res = avifDecoderSetSource(decoder, AVIF_DECODER_SOURCE_AUTO)
            if res != AVIF_RESULT_OK:
                raise AvifError(
                    'avifDecoderSetSource', res, decoder.diag.error
                )

            res = avifDecoderSetIOMemory(
                decoder, <const uint8_t*>src._data, <size_t>srcsize
            )
            if res != AVIF_RESULT_OK:
                raise AvifError(
                    'avifDecoderSetIOMemory', res, decoder.diag.error
                )

            res = avifDecoderParse(decoder)
            if res != AVIF_RESULT_OK:
                raise AvifError('avifDecoderParse', res, decoder.diag.error)

            # decoder.image contains properties but no pixels after parse
            image = decoder.image
            imagecount = decoder.imageCount
            width = image.width
            height = image.height
            depth = image.depth
            hasalpha = decoder.alphaPresent != 0
            monochrome = image.yuvFormat == AVIF_PIXEL_FORMAT_YUV400
            samples = (1 if monochrome else 3) + (1 if hasalpha else 0)

        if index is None:
            frameindex = 0 if imagecount == 1 else -1
        else:
            frameindex = index
            if frameindex < 0:
                frameindex += imagecount
            if frameindex < 0 or frameindex >= imagecount:
                raise IndexError(
                    f'frame {index=} out of range [0, {imagecount})'
                )

        dtype = numpy.dtype(numpy.uint8 if depth <= 8 else numpy.uint16)
        itemsize = dtype.itemsize

        shape = int(height), int(width)
        if samples > 1:
            shape = (*shape, int(samples))
        if frameindex < 0:
            shape = (int(imagecount), *shape)

        if _info:
            return {
                '_codec': 'avif',
                'shape': shape,
                'dtype': dtype,
                'frames': int(imagecount),
                'bitspersample': int(depth),
                'pixelformat': _enum_or_int(
                    image.yuvFormat, AVIF.PIXEL_FORMAT
                ),
                'hasalpha': bool(hasalpha),
                'primaries': _enum_or_int(
                    image.colorPrimaries, AVIF.COLOR_PRIMARIES
                ),
                'transfer': _enum_or_int(
                    image.transferCharacteristics,
                    AVIF.TRANSFER_CHARACTERISTICS,
                ),
                'matrix': _enum_or_int(
                    image.matrixCoefficients, AVIF.MATRIX_COEFFICIENTS
                ),
                'iccprofile': (
                    (<const char*>image.icc.data)[: image.icc.size]
                    if image.icc.data != NULL and image.icc.size > 0
                    else None
                ),
            }

        out = _create_array(out, shape, dtype)
        dst = out

        with nogil:
            res = avifDecoderNthImage(
                decoder, <uint32_t>(frameindex if frameindex > 0 else 0)
            )
            if res != AVIF_RESULT_OK:
                raise AvifError('avifDecoderNthImage', res, decoder.diag.error)

            avifRGBImageSetDefaults(&rgb, decoder.image)
            if monochrome:
                if hasalpha:
                    rgb.format = AVIF_RGB_FORMAT_GRAYA
                else:
                    rgb.format = AVIF_RGB_FORMAT_GRAY
            elif hasalpha:
                rgb.format = AVIF_RGB_FORMAT_RGBA
            else:
                rgb.format = AVIF_RGB_FORMAT_RGB
            # output dtype is fixed by the first frame
            rgb.depth = depth
            rgb.pixels = <uint8_t*>dst.data
            rgb.rowBytes = <uint32_t>(width * samples * itemsize)
            size = <ssize_t>height * width * samples * itemsize

            for i in range(1 if frameindex >= 0 else imagecount):
                if i > 0:
                    res = avifDecoderNextImage(decoder)
                    if res != AVIF_RESULT_OK:
                        raise AvifError(
                            'avifDecoderNextImage', res, decoder.diag.error
                        )

                if (
                    decoder.image.width != width
                    or decoder.image.height != height
                ):
                    raise ValueError(
                        f'frame {i} shape differs from first frame'
                    )

                res = avifImageYUVToRGB(decoder.image, &rgb)
                if res != AVIF_RESULT_OK:
                    raise AvifError(
                        'avifImageYUVToRGB', res, decoder.diag.error
                    )

                rgb.pixels += size
    finally:
        if decoder != NULL:
            avifDecoderDestroy(decoder)

    return out


def avif_info(
    data,
    /,
    index=None,
    *,
    codec=None,
):
    """Return information about AVIF image.

    Parameters:
        data:
            Encoded data.
        index:
            Frame index of animations.
            By default, all frames of an animation are described.
            Negative values count from the end.
        codec:
            Decoder codec.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``frames``,
        ``bitspersample``, ``pixelformat``, ``hasalpha``, ``primaries``,
        ``transfer``, ``matrix``, and ``iccprofile``.

    """
    return avif_decode(
        data,
        index=index,
        codec=codec,
        _info=True,
    )
