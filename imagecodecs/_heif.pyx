# imagecodecs/_heif.pyx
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

"""HEIF codec for the imagecodecs package."""

include '_shared.pxi'

from libheif cimport *


class HEIF:
    """HEIF array-bytes codec for lossy and lossless images in HEIF containers.

    HEIF (High Efficiency Image File Format) files contain images coded
    with HEVC, AV1, JPEG, JPEG 2000, or other codecs, depending on the
    plugins available to libheif.
    Only sequences of top-level images are supported, not image sequence
    tracks or bursts.

    Implemented using the `libheif`_ library.

    Specified in ISO/IEC 23008-12.

    See also :py:class:`AVIF`.

    """

    available = True

    class COMPRESSION(enum.IntEnum):
        """HEIF codec compression types."""

        UNDEFINED = heif_compression_undefined
        HEVC = heif_compression_HEVC  # H.265
        AVC = heif_compression_AVC  # H.264
        JPEG = heif_compression_JPEG
        AV1 = heif_compression_AV1
        VVC = heif_compression_VVC
        EVC = heif_compression_EVC
        JPEG2000 = heif_compression_JPEG2000
        UNCOMPRESSED = heif_compression_uncompressed
        MASK = heif_compression_mask
        HTJ2K = heif_compression_HTJ2K

    class COLORSPACE(enum.IntEnum):
        """HEIF codec color spaces."""

        UNDEFINED = heif_colorspace_undefined
        YCBCR = heif_colorspace_YCbCr
        RGB = heif_colorspace_RGB
        MONOCHROME = heif_colorspace_monochrome
        GRAY = heif_colorspace_monochrome  # alias


class HeifError(RuntimeError):
    """HEIF codec exception."""

    def __init__(self, func, const char *message):
        msg = f'{func} returned {message.decode()!r}'
        super().__init__(msg)


def heif_version():
    """Return libheif library version."""
    return 'libheif ' + heif_get_version().decode()


def heif_check(const uint8_t[::1] data not None, /):
    """Return whether data is HEIF encoded image or None if unknown."""
    cdef:
        heif_filetype_result result

    if data.shape[0] < 12:
        return False
    result = heif_check_filetype(<const uint8_t*>data._data, 12)
    if result == heif_filetype_no:
        return False
    if result == heif_filetype_yes_unsupported:
        return False
    if result == heif_filetype_yes_supported:
        return True
    if result == heif_filetype_maybe:
        return None
    return False


def heif_encode(
    data,
    /,
    level=None,
    *,
    bitspersample=None,
    photometric=None,
    hasalpha=None,
    compression=None,
    iccprofile=None,
    numthreads=None,
    out=None,
):
    """Return HEIF encoded image.

    Parameters:
        data:
            Image array to encode.
        level:
            Quality from 0 to 100.
            Values above 100 or ``None`` select lossless encoding.
        bitspersample:
            Bits per sample of encoded image, 8, 10, or 12.
            By default, uint16 data are encoded with 10 bits.
            Sample values must fit in ``bitspersample`` bits.
        photometric:
            Photometric interpretation of data.
        hasalpha:
            Data contains an alpha channel.
            Distinguishes gray+alpha images from gray frames when
            ``photometric`` is :py:attr:`~HEIF.COLORSPACE.MONOCHROME`.
        compression:
            Compression format of HEIF image.
        iccprofile:
            ICC profile to embed in image.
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
            Shape, strides, dtype, or ``bitspersample`` are invalid.
        HeifError:
            The libheif library reports an error.

    Notes:
        Values must fit in ``bitspersample``. Larger values are not checked.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint8_t[::1] iccbuf
        size_t iccsize = 0
        ssize_t itemsize = src.dtype.itemsize
        ssize_t dstsize
        ssize_t srcindex
        ssize_t depth, rowsize
        output_t *compressed = NULL
        heif_context *context = NULL
        heif_encoder *encoder = NULL
        heif_image *image = NULL
        heif_encoding_options *options = NULL
        heif_color_profile_nclx *nclx = NULL
        heif_compression_format compression_format
        heif_colorspace colorspace
        heif_chroma chroma
        heif_writer writer
        heif_error err
        int lossless = 1 if (level is None or level > 100) else 0
        int quality = _default_value(level, 90, 0, 100)
        int nthreads = <int>_default_threads(numthreads)
        int stride, ystride, astride
        ssize_t _imageindex, _row, col
        bint monochrome, withalpha
        uint8_t *srcptr = NULL
        uint8_t *dstptr = NULL
        uint8_t *yptr = NULL
        uint8_t *aptr = NULL
        uint16_t *src2ptr = NULL
        uint16_t *y2ptr = NULL
        uint16_t *a2ptr = NULL
        imagelayout_t layout

    if photometric is not None:
        photometric = _enum_value(photometric, HEIF.COLORSPACE)
        if photometric == HEIF.COLORSPACE.MONOCHROME:
            photometric = 'GRAY'
        elif photometric == HEIF.COLORSPACE.UNDEFINED:
            photometric = None
        else:
            photometric = 'RGB'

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
        photometric,
        bitspersample,
        None,  # planar
        None,  # frames
        None,  # volumetric
        'UNASSALPHA' if hasalpha else None,
        &layout,
    )

    if hasalpha is not None and bool(hasalpha) != (layout.extracount > 0):
        raise ValueError(f'{hasalpha=} does not match data shape')

    if not (
        layout.height > 0
        and layout.height <= INT32_MAX
        and layout.width <= INT32_MAX
    ):
        raise ValueError('invalid data shape, strides, or dtype')

    compression_format = <heif_compression_format><int>_enum_value(
        compression, HEIF.COMPRESSION, HEIF.COMPRESSION.HEVC
    )

    monochrome = layout.samples < 3
    withalpha = layout.extracount > 0

    if bitspersample is None:
        depth = 8 if itemsize == 1 else 10
    else:
        depth = layout.bitspersample
        if (
            depth not in {8, 10, 12}
            or (depth == 8 and itemsize == 2)
            or (depth > 8 and itemsize == 1)
        ):
            raise ValueError('invalid bitspersample')

    if iccprofile is not None:
        iccbuf = iccprofile
        iccsize = <size_t>iccbuf.shape[0]

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is not None:
        dst = out
        dstsize = dst.shape[0]
        compressed = output_new(<uint8_t*>dst._data, dstsize)
    elif dstsize > 0:
        out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]
        compressed = output_new(<uint8_t*>dst._data, dstsize)
    else:
        compressed = output_new(
            NULL,
            max(
                <size_t>32768,
                _align_size_t(
                    <size_t>src.nbytes // (4 if lossless != 0 else 16)
                ),
            ),
        )
    if compressed == NULL:
        raise MemoryError('output_new failed')

    srcptr = <uint8_t*>src.data

    try:
        with nogil:
            rowsize = layout.width * layout.samples * itemsize

            context = heif_context_alloc()
            if context == NULL:
                raise HeifError('heif_context_alloc', b'NULL')

            err = heif_context_get_encoder_for_format(
                context, compression_format, &encoder
            )
            if err.code != 0:
                raise HeifError(
                    'heif_context_get_encoder_for_format', err.message
                )

            # heif_encoder_set_logging_level(encoder, 4)

            # threads are ignored when unsupported by encoder
            heif_encoder_set_parameter_integer(encoder, 'threads', nthreads)

            # disable color subsampling
            # TODO: encode monochrome in chroma 400?
            if not monochrome:
                err = heif_encoder_set_parameter(encoder, 'chroma', '444')
                if (
                    err.code != 0
                    and err.subcode != heif_suberror_Unsupported_parameter
                ):
                    raise HeifError('heif_encoder_set_parameter', err.message)

            if lossless != 0:
                err = heif_encoder_set_lossless(encoder, lossless)
                if err.code != 0:
                    raise HeifError('heif_encoder_set_lossless', err.message)

                if not monochrome:
                    # encode in RGB color-space
                    nclx = heif_nclx_color_profile_alloc()
                    if nclx == NULL:
                        raise HeifError(
                            'heif_nclx_color_profile_alloc', b'NULL'
                        )
                    nclx.matrix_coefficients = heif_matrix_coefficients_RGB_GBR

                    options = heif_encoding_options_alloc()
                    if options == NULL:
                        raise HeifError('heif_encoding_options_alloc', b'NULL')
                    options.output_nclx_profile = nclx

            else:
                err = heif_encoder_set_lossy_quality(encoder, quality)
                if err.code != 0:
                    raise HeifError(
                        'heif_encoder_set_lossy_quality', err.message
                    )

            if iccsize > 0:
                if options == NULL:
                    options = heif_encoding_options_alloc()
                    if options == NULL:
                        raise HeifError('heif_encoding_options_alloc', b'NULL')
                if nclx != NULL:
                    # nclx signals RGB matrix for lossless; keep with ICC
                    options.save_two_colr_boxes_when_ICC_and_nclx_available = 1

            if monochrome:
                colorspace = heif_colorspace_monochrome
                chroma = heif_chroma_planar
            elif layout.samples == 3:
                colorspace = heif_colorspace_RGB
                if depth == 8:
                    chroma = heif_chroma_interleaved_RGB
                else:
                    chroma = heif_chroma_interleaved_RRGGBB_LE
            elif depth == 8:
                colorspace = heif_colorspace_RGB
                chroma = heif_chroma_interleaved_RGBA
            else:
                colorspace = heif_colorspace_RGB
                chroma = heif_chroma_interleaved_RRGGBBAA_LE

            srcindex = 0
            for _imageindex in range(layout.frames):

                err = heif_image_create(
                    <int>layout.width,
                    <int>layout.height,
                    colorspace,
                    chroma,
                    &image,
                )
                if err.code != 0:
                    raise HeifError('heif_image_create', err.message)

                if iccsize > 0:
                    err = heif_image_set_raw_color_profile(
                        image, 'prof', <const void*>&iccbuf[0], iccsize
                    )
                    if err.code != 0:
                        raise HeifError(
                            'heif_image_set_raw_color_profile', err.message
                        )

                if monochrome:
                    err = heif_image_add_plane(
                        image,
                        heif_channel_Y,
                        <int>layout.width,
                        <int>layout.height,
                        <int>depth,
                    )
                    if err.code != 0:
                        raise HeifError('heif_image_add_plane', err.message)

                    yptr = heif_image_get_plane(
                        image, heif_channel_Y, &ystride
                    )
                    if yptr == NULL:
                        raise HeifError('heif_image_get_plane', b'NULL')

                    if withalpha:
                        err = heif_image_add_plane(
                            image,
                            heif_channel_Alpha,
                            <int>layout.width,
                            <int>layout.height,
                            <int>depth,
                        )
                        if err.code != 0:
                            raise HeifError(
                                'heif_image_add_plane', err.message
                            )

                        aptr = heif_image_get_plane(
                            image, heif_channel_Alpha, &astride
                        )
                        if aptr == NULL:
                            raise HeifError('heif_image_get_plane', b'NULL')

                        # if planar:
                        #    TODO: handle planar input

                        if itemsize == 1:
                            for _row in range(layout.height):
                                for col in range(layout.width):
                                    yptr[col] = srcptr[srcindex]
                                    srcindex += 1
                                    aptr[col] = srcptr[srcindex]
                                    srcindex += 1
                                yptr += ystride
                                aptr += astride
                        else:
                            src2ptr = <uint16_t*>srcptr
                            for _row in range(layout.height):
                                y2ptr = <uint16_t*>yptr
                                a2ptr = <uint16_t*>aptr
                                for col in range(layout.width):
                                    y2ptr[col] = src2ptr[srcindex]
                                    srcindex += 1
                                    a2ptr[col] = src2ptr[srcindex]
                                    srcindex += 1
                                yptr += ystride
                                aptr += astride

                    else:
                        if ystride < rowsize:
                            raise HeifError(
                                'heif_image_get_plane', b'stride too small'
                            )
                        for _row in range(layout.height):
                            memcpy(<void*>yptr, <const void*>srcptr, rowsize)
                            yptr += ystride
                            srcptr += rowsize

                # elif planar:
                #    TODO: handle planar input

                else:
                    # interleaved RGB(A)
                    err = heif_image_add_plane(
                        image,
                        heif_channel_interleaved,
                        <int>layout.width,
                        <int>layout.height,
                        <int>depth,
                    )
                    if err.code != 0:
                        raise HeifError('heif_image_add_plane', err.message)

                    dstptr = heif_image_get_plane(
                        image,
                        heif_channel_interleaved,
                        &stride,
                    )
                    if dstptr == NULL:
                        raise HeifError('heif_image_get_plane', b'NULL')

                    if stride < rowsize:
                        raise HeifError(
                            'heif_image_get_plane', b'stride too small'
                        )
                    for _row in range(layout.height):
                        memcpy(<void*>dstptr, <const void*>srcptr, rowsize)
                        dstptr += stride
                        srcptr += rowsize

                err = heif_context_encode_image(
                    context, image, encoder, options, NULL  # &handle
                )
                if err.code != 0:
                    raise HeifError('heif_context_encode_image', err.message)

                heif_image_release(image)
                image = NULL

            # heif_context_write_to_file(context, '_test.heic')

            writer.writer_api_version = 1
            writer.write = heif_write_callback
            err = heif_context_write(
                context,
                &writer,
                <void*>compressed,
            )
            if err.code != 0:
                raise HeifError('heif_context_write', err.message)

        if compressed.owner:
            out = _create_output(
                outtype, compressed.used, <const char*>compressed.data
            )
        else:
            out = _return_output(
                out, compressed.size, compressed.used, outgiven
            )

    finally:
        if encoder != NULL:
            heif_encoder_release(encoder)
        if image != NULL:
            heif_image_release(image)
        if context != NULL:
            heif_context_free(context)
        if nclx != NULL:
            heif_nclx_color_profile_free(nclx)
        if options != NULL:
            heif_encoding_options_free(options)
        if compressed != NULL:
            output_del(compressed)

    return out


def heif_decode(
    data,
    /,
    index=0,
    *,
    photometric=None,
    numthreads=None,
    out=None,
    bint _info=False,
):
    """Return decoded HEIF image.

    Parameters:
        data:
            HEIF encoded image to decode.
        index:
            Index of top level image to decode.
            If ``None``, all top level images are returned as one array if
            possible.
        photometric:
            Photometric interpretation of returned data.
            Monochrome images are returned as luma and optional alpha
            channels if set to :py:attr:`~HEIF.COLORSPACE.MONOCHROME`.
        numthreads:
            Number of threads to use.
            Defaults to ``1``.
            ``0`` uses half the number of CPUs.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Images cannot be combined into one array when ``index`` is None,
            or ``out`` is invalid.
        IndexError:
            ``index`` is out of range.
        HeifError:
            The libheif library reports an error.

    Notes:
        Monochrome images are returned as RGB(A) unless ``photometric``
        is :py:attr:`~HEIF.COLORSPACE.MONOCHROME`.

    """
    cdef:
        numpy.ndarray dst
        const uint8_t[::1] src = data
        ssize_t srcsize = src.shape[0]
        ssize_t imageindex = 0 if index is None else index
        ssize_t height, width, samples, imagecount, framecount
        ssize_t rowsize, _row, _col
        int stride, astride, itemsize, bps
        int nthreads = <int>_default_threads(numthreads)
        uint8_t *srcptr = NULL
        uint8_t *aptr = NULL
        uint8_t *dstptr = NULL
        uint16_t *src2ptr = NULL
        uint16_t *a2ptr = NULL
        uint16_t *dst2ptr = NULL
        heif_context *context = NULL
        heif_decoding_options *options = NULL
        heif_image_handle *handle = NULL
        heif_image *image = NULL
        heif_item_id *imageids = NULL
        heif_colorspace colorspace = heif_colorspace_RGB
        heif_chroma chroma = heif_chroma_undefined
        heif_chroma chroma_sequence = heif_chroma_undefined
        heif_error err
        bint allimages = index is None
        bint monochrome = False

    if data is out:
        raise ValueError('cannot transform in-place')

    if photometric is not None:
        monochrome = (
            _enum_value(photometric, HEIF.COLORSPACE)
            == HEIF.COLORSPACE.MONOCHROME
        )

    try:
        with nogil:
            context = heif_context_alloc()
            if context == NULL:
                raise HeifError('heif_context_alloc', b'NULL')

            heif_context_set_max_decoding_threads(context, nthreads)

            err = heif_context_read_from_memory_without_copy(
                context,
                <const void*>src._data,
                <size_t>srcsize,
                <const heif_reading_options*>NULL,
            )
            if err.code != 0:
                raise HeifError(
                    'heif_context_read_from_memory_without_copy', err.message
                )

            options = heif_decoding_options_alloc()
            if options == NULL:
                raise HeifError('heif_decoding_options_alloc', b'NULL')
            if options.version >= 8:
                options.num_codec_threads = nthreads

            imagecount = heif_context_get_number_of_top_level_images(context)
            if imagecount <= 0:
                raise HeifError(
                    'heif_context_get_number_of_top_level_images',
                    b'%i' % imagecount,
                )
            framecount = imagecount

            if imageindex < -imagecount or imageindex >= imagecount:
                raise IndexError(
                    f'frame index={imageindex} out of range '
                    f'[{-imagecount}, {imagecount})'
                )
            if imageindex < 0:
                imageindex += imagecount

            if imagecount == 1:
                err = heif_context_get_primary_image_handle(context, &handle)
                if err.code != 0:
                    raise HeifError(
                        'heif_context_get_primary_image_handle', err.message
                    )
            else:
                imageids = <heif_item_id*>calloc(
                    imagecount, sizeof(heif_item_id)
                )
                if imageids == NULL:
                    raise MemoryError('failed to allocate imageids')

                heif_context_get_list_of_top_level_image_IDs(
                    context, imageids, <int>imagecount
                )

                err = heif_context_get_image_handle(
                    context, imageids[imageindex], &handle
                )
                if err.code != 0:
                    raise HeifError(
                        'heif_context_get_image_handle', err.message
                    )

                if not allimages:
                    imagecount = 1

            imageindex = 0
            while True:

                bps = heif_image_handle_get_luma_bits_per_pixel(handle)
                if bps <= 0:
                    raise HeifError(
                        'heif_image_handle_get_luma_bits_per_pixel',
                        b'%i' % bps,
                    )

                # TODO: detect monochrome images from handle

                if monochrome:
                    err = heif_image_handle_get_preferred_decoding_colorspace(
                        handle, &colorspace, &chroma
                    )
                    if err.code != 0:
                        raise HeifError(
                            'heif_image_handle_get_preferred_decoding_'
                            'colorspace',
                            err.message,
                        )
                    if colorspace == heif_colorspace_monochrome:
                        chroma = heif_chroma_planar
                    else:
                        # libheif cannot convert color to monochrome
                        colorspace = heif_colorspace_YCbCr
                        chroma = heif_chroma_444

                if heif_image_handle_has_alpha_channel(handle):
                    if monochrome:
                        samples = 2
                    else:
                        samples = 4
                        if bps > 8:
                            chroma = heif_chroma_interleaved_RRGGBBAA_LE
                        else:
                            chroma = heif_chroma_interleaved_RGBA
                elif monochrome:
                    samples = 1
                else:
                    samples = 3
                    if bps > 8:
                        chroma = heif_chroma_interleaved_RRGGBB_LE
                    else:
                        chroma = heif_chroma_interleaved_RGB
                # TODO: decode aux images as extrasamples

                if dstptr == NULL:
                    # first image
                    width = <ssize_t>heif_image_handle_get_width(handle)
                    height = <ssize_t>heif_image_handle_get_height(handle)
                    itemsize = 2 if bps > 8 else 1
                    rowsize = width * samples * itemsize
                    chroma_sequence = chroma

                    with gil:
                        dtype = numpy.uint16 if itemsize == 2 else numpy.uint8
                        if imagecount > 1:
                            if samples > 1:
                                shape = (
                                    int(imagecount),
                                    int(height),
                                    int(width),
                                    int(samples),
                                )
                            else:
                                shape = (
                                    int(imagecount),
                                    int(height),
                                    int(width),
                                )
                        elif samples > 1:
                            shape = (int(height), int(width), int(samples))
                        else:
                            shape = (int(height), int(width))

                        if _info:
                            return {
                                '_codec': 'heif',
                                'shape': shape,
                                'dtype': numpy.dtype(dtype),
                                'frames': int(framecount),
                                'bitspersample': int(bps),
                                **_heif_info(context, handle),
                            }

                        out = _create_array(out, shape, dtype)
                        dst = out
                        dstptr = <uint8_t*>dst.data

                elif (
                    width != <ssize_t>heif_image_handle_get_width(handle)
                    or height != <ssize_t>heif_image_handle_get_height(handle)
                    or chroma_sequence != chroma
                    or itemsize != (2 if bps > 8 else 1)
                ):
                    raise ValueError('image sequence shape or dtype mismatch')

                err = heif_decode_image(
                    handle, &image, colorspace, chroma, options
                )
                if err.code != 0:
                    raise HeifError('heif_decode_image', err.message)

                if width != <ssize_t>heif_image_get_primary_width(
                    image
                ) or height != <ssize_t>heif_image_get_primary_height(image):
                    raise ValueError('decoded image shape mismatch')

                srcptr = <uint8_t*>heif_image_get_plane_readonly(
                    image,
                    heif_channel_Y if monochrome else heif_channel_interleaved,
                    &stride,
                )
                if srcptr == NULL:
                    raise HeifError('heif_image_get_plane_readonly', b'NULL')
                if stride < width * itemsize * (1 if monochrome else samples):
                    raise HeifError(
                        'heif_image_get_plane_readonly', b'stride too small'
                    )

                if monochrome and samples == 2:
                    aptr = <uint8_t*>heif_image_get_plane_readonly(
                        image, heif_channel_Alpha, &astride
                    )
                    if aptr == NULL:
                        raise HeifError(
                            'heif_image_get_plane_readonly', b'NULL'
                        )
                    if astride < width * itemsize:
                        raise HeifError(
                            'heif_image_get_plane_readonly',
                            b'stride too small',
                        )
                    if itemsize == 1:
                        for _row in range(height):
                            for _col in range(width):
                                dstptr[2 * _col] = srcptr[_col]
                                dstptr[2 * _col + 1] = aptr[_col]
                            srcptr += stride
                            aptr += astride
                            dstptr += rowsize
                    else:
                        for _row in range(height):
                            src2ptr = <uint16_t*>srcptr
                            a2ptr = <uint16_t*>aptr
                            dst2ptr = <uint16_t*>dstptr
                            for _col in range(width):
                                dst2ptr[2 * _col] = src2ptr[_col]
                                dst2ptr[2 * _col + 1] = a2ptr[_col]
                            srcptr += stride
                            aptr += astride
                            dstptr += rowsize

                else:
                    # interleaved RGB(A) or monochrome without alpha
                    for _row in range(height):
                        memcpy(<void*>dstptr, <const void*>srcptr, rowsize)
                        srcptr += stride
                        dstptr += rowsize

                heif_image_release(image)
                image = NULL
                heif_image_handle_release(handle)
                handle = NULL

                imageindex += 1
                if imageindex == imagecount:
                    break

                err = heif_context_get_image_handle(
                    context, imageids[imageindex], &handle
                )
                if err.code != 0:
                    raise HeifError(
                        'heif_context_get_image_handle', err.message
                    )

    finally:
        if imageids != NULL:
            free(imageids)
        if image != NULL:
            heif_image_release(image)
        if handle != NULL:
            heif_image_handle_release(handle)
        if context != NULL:
            heif_context_free(context)
        if options != NULL:
            heif_decoding_options_free(options)

    return out


def heif_info(
    data,
    /,
    index=0,
    *,
    photometric=None,
):
    """Return information about HEIF image.

    Parameters:
        data:
            HEIF encoded image.
        index:
            Index of top level image to describe.
            If ``None``, all top level images are described as one array
            if possible.
        photometric:
            Photometric interpretation of described data.
            Monochrome images are described as luma and optional alpha
            channels if set to :py:attr:`~HEIF.COLORSPACE.MONOCHROME`.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``frames``,
        and ``bitspersample``.

    """
    return heif_decode(
        data,
        index=index,
        photometric=photometric,
        numthreads=1,
        _info=True,
    )


cdef dict _heif_info(
    heif_context *context,
    const heif_image_handle *handle,
):
    """Return heif_info dict from image handle."""
    cdef:
        heif_colorspace colorspace
        heif_chroma chroma
        heif_color_profile_type icctype
        heif_error err
        uint32_t itemtype
        uint8_t[::1] iccbuf
        size_t iccsize

    err = heif_image_handle_get_preferred_decoding_colorspace(
        handle, &colorspace, &chroma
    )
    if err.code != 0:
        raise HeifError(
            'heif_image_handle_get_preferred_decoding_colorspace', err.message
        )

    itemtype = heif_item_get_item_type(
        context, heif_image_handle_get_item_id(handle)
    )

    iccprofile = None
    icctype = heif_image_handle_get_color_profile_type(handle)
    if (
        icctype == heif_color_profile_type_prof
        or icctype == heif_color_profile_type_rICC
    ):
        iccsize = heif_image_handle_get_raw_color_profile_size(handle)
        if iccsize > 0:
            iccprofile = bytearray(iccsize)
            iccbuf = iccprofile
            err = heif_image_handle_get_raw_color_profile(
                handle, <void*>&iccbuf[0]
            )
            if err.code != 0:
                raise HeifError(
                    'heif_image_handle_get_raw_color_profile', err.message
                )
            iccprofile = bytes(iccprofile)

    return {
        'hasalpha': bool(heif_image_handle_has_alpha_channel(handle)),
        'photometric': _enum_or_int(colorspace, HEIF.COLORSPACE),
        # derived images (grid, iden, iovl) are UNDEFINED
        # HTJ2K is reported as JPEG2000
        'compression': _HEIF_ITEM_COMPRESSION.get(
            int(itemtype).to_bytes(4, 'big'), HEIF.COMPRESSION.UNDEFINED
        ),
        'iccprofile': iccprofile,
    }


cdef heif_error heif_write_callback(
    heif_context *ctx,
    const void *data,
    size_t size,
    void *userdata,
) noexcept nogil:
    """heif_writer callback function."""
    cdef:
        output_t *output = <output_t*>userdata
        heif_error err

    if output_write(output, data, size) == 0:
        err.code = heif_error_Encoding_error
        err.message = b'Error during encoding or writing output file'
    else:
        err.code = heif_error_Ok
        err.message = b'Success'
    err.subcode = heif_suberror_Unspecified
    return err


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


cdef int output_write(
    output_t *output,
    const void *data,
    size_t size,
) noexcept nogil:
    """Write data to output."""
    cdef:
        size_t newsize

    if output == NULL:
        return 0
    if output.pos + size > output.size:
        newsize = output.pos + size
        if output_resize(output, _align_size_t(newsize + newsize // 4)) == 0:
            return 0
    memcpy(<void*>(output.data + output.pos), data, size)
    output.pos += size
    if output.pos > output.used:
        output.used = output.pos
    return 1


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

    if output == NULL or newsize == 0 or output.owner == 0:
        return 0

    if newsize == output.size:
        return 1

    tmp = <uint8_t*>realloc(<void*>output.data, newsize)
    if tmp == NULL:
        return 0
    output.data = tmp
    output.size = newsize
    return 1


_HEIF_ITEM_COMPRESSION = {
    b'hvc1': HEIF.COMPRESSION.HEVC,
    b'avc1': HEIF.COMPRESSION.AVC,
    b'jpeg': HEIF.COMPRESSION.JPEG,
    b'av01': HEIF.COMPRESSION.AV1,
    b'vvc1': HEIF.COMPRESSION.VVC,
    b'evc1': HEIF.COMPRESSION.EVC,
    b'j2k1': HEIF.COMPRESSION.JPEG2000,
    b'unci': HEIF.COMPRESSION.UNCOMPRESSED,
    b'mski': HEIF.COMPRESSION.MASK,
}
