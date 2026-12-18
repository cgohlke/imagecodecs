# imagecodecs/_jpegxr.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2016-2027, Christoph Gohlke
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

"""JPEGXR codec for the imagecodecs package."""

include '_shared.pxi'

from cpython.bytes cimport PyBytes_AsString, PyBytes_FromStringAndSize
from jxrlib cimport *


class JPEGXR:
    """JPEGXR array-bytes codec for lossy and lossless JPEG XR images.

    JPEGXR (JPEG extended range), also known as HD Photo or Windows Media
    Photo, supports integer, fixed-point, and floating-point pixel formats.

    Implemented using the `jxrlib`_ library.

    Specified in ITU-T T.832 and ISO/IEC 29199-2.

    See also :py:class:`WIC`.

    """

    available = True

    class PI(enum.IntEnum):
        """JPEGXR codec photometric interpretations."""

        W0 = PK_PI_W0
        B0 = PK_PI_B0
        RGB = PK_PI_RGB
        RGBPalette = PK_PI_RGBPalette
        TransparencyMask = PK_PI_TransparencyMask
        CMYK = PK_PI_CMYK
        YCbCr = PK_PI_YCbCr
        CIELab = PK_PI_CIELab
        NCH = PK_PI_NCH
        RGBE = PK_PI_RGBE
        DEFAULT = -1
        GRAY = PK_PI_B0  # alias

    class PF(enum.IntEnum):
        """JPEGXR pixel formats."""

        # uint8
        Format8bppGray = 1
        Format24bppRGB = 2
        Format32bppRGBA = 3
        Format32bppPRGBA = 4
        Format32bppRGBE = 5
        Format32bppCMYK = 6
        Format40bppCMYKAlpha = 7
        Format24bpp3Channels = 8
        Format32bpp4Channels = 9
        Format40bpp5Channels = 10
        Format48bpp6Channels = 11
        Format56bpp7Channels = 12
        Format64bpp8Channels = 13
        Format32bpp3ChannelsAlpha = 14
        Format40bpp4ChannelsAlpha = 15
        Format48bpp5ChannelsAlpha = 16
        Format56bpp6ChannelsAlpha = 17
        Format64bpp7ChannelsAlpha = 18
        Format72bpp8ChannelsAlpha = 19
        # uint16
        Format16bppGray = 20
        Format48bppRGB = 21
        Format64bppRGBA = 22
        Format64bppPRGBA = 23
        Format64bppCMYK = 24
        Format80bppCMYKAlpha = 25
        Format48bpp3Channels = 26
        Format64bpp4Channels = 27
        Format80bpp5Channels = 28
        Format96bpp6Channels = 29
        Format112bpp7Channels = 30
        Format128bpp8Channels = 31
        Format64bpp3ChannelsAlpha = 32
        Format80bpp4ChannelsAlpha = 33
        Format96bpp5ChannelsAlpha = 34
        Format112bpp6ChannelsAlpha = 35
        Format128bpp7ChannelsAlpha = 36
        Format144bpp8ChannelsAlpha = 37
        # float16
        Format16bppGrayHalf = 38
        Format48bppRGBHalf = 39
        Format64bppRGBAHalf = 40
        # float32
        Format32bppGrayFloat = 41
        Format96bppRGBFloat = 42
        Format128bppRGBAFloat = 43
        Format128bppPRGBAFloat = 44


class JpegxrError(RuntimeError):
    """JPEGXR codec exception."""

    def __init__(self, func, err):
        msg = {
            WMP_errFail: 'WMP_errFail',
            WMP_errNotYetImplemented: 'WMP_errNotYetImplemented',
            WMP_errAbstractMethod: 'WMP_errAbstractMethod',
            WMP_errOutOfMemory: 'WMP_errOutOfMemory',
            WMP_errFileIO: 'WMP_errFileIO',
            WMP_errBufferOverflow: 'WMP_errBufferOverflow',
            WMP_errInvalidParameter: 'WMP_errInvalidParameter',
            WMP_errInvalidArgument: 'WMP_errInvalidArgument',
            WMP_errUnsupportedFormat: 'WMP_errUnsupportedFormat',
            WMP_errIncorrectCodecVersion: 'WMP_errIncorrectCodecVersion',
            WMP_errIndexNotFound: 'WMP_errIndexNotFound',
            WMP_errOutOfSequence: 'WMP_errOutOfSequence',
            WMP_errNotInitialized: 'WMP_errNotInitialized',
            WMP_errAlphaModeCannotBeTranscoded: (
                'WMP_errAlphaModeCannotBeTranscoded'
            ),
            WMP_errIncorrectCodecSubVersion: 'WMP_errIncorrectCodecSubVersion',
            WMP_errMustBeMultipleOf16LinesUntilLastCall: (
                'WMP_errMustBeMultipleOf16LinesUntilLastCall'
            ),
            WMP_errPlanarAlphaBandedEncRequiresTempFile: (
                'WMP_errPlanarAlphaBandedEncRequiresTempFile'
            ),
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def jpegxr_version():
    """Return jxrlib library version."""
    cdef:
        uint32_t ver = WMP_SDK_VERSION

    return f'jxrlib {ver >> 8}.{ver & 255}'


def jpegxr_check(const uint8_t[::1] data not None, /):
    """Return whether data is JPEGXR encoded image or None if unknown."""
    return _startswith(data, b'\x49\x49\xbc')


def jpegxr_encode(
    data,
    /,
    level=None,
    *,
    photometric=None,
    hasalpha=None,
    resolution=None,
    iccprofile=None,
    out=None,
):
    """Return JPEGXR encoded image.

    Parameters:
        data:
            Image to encode.
            Must be bool, uint8, uint16, float16, or float32
            array of shape (height, width) or (height, width, samples).
            Boolean images must be 2-dimensional.
            Integer images support 1 to 9 samples, float images 1, 3, or 4.
        level:
            Image quality in range 0.0 to 1.0 or percent in range 1 to 100.
            Values less than or equal to 0, 1.0, or greater than or equal
            to 100 select lossless compression.
            Defaults to lossless compression.
        photometric:
            Photometric interpretation.
            Defaults to RGB(A) for 3 or 4 samples, else gray or n-channel.
        hasalpha:
            Last sample is alpha channel.
            Applies to 4 to 8 samples with non-RGB ``photometric``.
        resolution:
            Horizontal and vertical resolution in dots per inch.
            Defaults to ``(96.0, 96.0)``.
        iccprofile:
            ICC profile to embed.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            ``data`` shape, dtype, or parameters are invalid.
        JpegxrError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        numpy.dtype dtype = src.dtype
        const uint8_t[::1] dst  # must be const to write to bytes
        const uint8_t[::1] icc_
        U32 iccsize = 0
        U8 *outbuffer = NULL
        ssize_t dstsize
        ssize_t srcsize = src.nbytes
        size_t byteswritten = 0
        int pi = _enum_value(photometric, JPEGXR.PI, JPEGXR.PI.DEFAULT)
        int alpha = 1 if hasalpha else 0
        float quality = 1.0 if level is None else level
        WMPStream *stream = NULL
        PKImageEncode *encoder = NULL
        PKPixelFormatGUID pixelformat
        PKPixelInfo pixelinfo
        float rx = 96.0
        float ry = 96.0
        U32 stride
        ERR err
        imagelayout_t layout

    _image_layout(
        IC_BOOL
        | IC_UINT
        | IC_FLOAT
        | IC_SZ1
        | IC_SZ2
        | IC_SZ4
        | IC_GRAY
        | IC_RGB
        | IC_ALPHA
        | IC_EXTRA,
        src.ndim,
        src.shape,
        src.dtype,
        None,  # photometric
        None,  # bitspersample
        None,  # planar
        None,  # frames
        None,  # volumetric
        None,  # extrasample
        &layout,
    )

    if resolution:
        rx, ry = resolution

    if iccprofile is not None:
        icc_ = iccprofile
        if <size_t>icc_.shape[0] > UINT32_MAX:
            raise ValueError('iccprofile too large')
        iccsize = <U32>icc_.shape[0]

    stride = <U32>src.strides[0]

    # if width < MB_WIDTH_PIXEL or height < MB_HEIGHT_PIXEL:
    #     raise ValueError('invalid data shape')

    if dtype == numpy.bool_:
        if src.ndim != 2:
            raise ValueError('invalid data shape, strides, or dtype')
        src = numpy.packbits(src, axis=-1)
        stride = <U32>src.strides[0]
        srcsize //= 8

    out, dstsize, outgiven, outtype = _parse_output(out)
    if out is None and dstsize < 0:
        dstsize = _align_ssize_t(srcsize // 2)
        outbuffer = <U8*>malloc(dstsize)
        if outbuffer == NULL:
            raise MemoryError('failed to allocate output buffer')
    else:
        if out is None:
            out = _create_output(outtype, dstsize)
        dst = out
        dstsize = dst.shape[0]

    try:
        with nogil:
            pixelformat = jxr_encode_guid(dtype, layout.samples, pi, &alpha)
            if IsEqualGUID(&pixelformat, &GUID_PKPixelFormatDontCare):
                raise ValueError('PKPixelFormatGUID not found')
            pixelinfo.pGUIDPixFmt = &pixelformat

            err = PixelFormatLookup(&pixelinfo, LOOKUP_FORWARD)
            if err:
                raise JpegxrError('PixelFormatLookup', err)

            if outbuffer == NULL:
                err = CreateWS_Memory(&stream, <void*>dst._data, dstsize)
                if err:
                    raise JpegxrError('CreateWS_Memory', err)
                stream.Write = WriteWS_Memory
            else:
                err = CreateWS_Memory(&stream, <void*>outbuffer, dstsize)
                if err:
                    raise JpegxrError('CreateWS_Memory', err)
                stream.Write = WriteWS_Realloc
                stream.EOS = EOSWS_Realloc

            err = PKImageEncode_Create_WMP(&encoder)
            if err:
                raise JpegxrError('PKImageEncode_Create_WMP', err)

            err = encoder.Initialize(
                encoder,
                stream,
                &encoder.WMP.wmiSCP,
                sizeof(CWMIStrCodecParam),
            )
            if err:
                raise JpegxrError('PKImageEncode_Initialize', err)

            jxr_set_encoder(
                &encoder.WMP.wmiSCP,
                &pixelinfo,
                quality,
                alpha,
                pi,
            )

            err = encoder.SetPixelFormat(encoder, pixelformat)
            if err:
                raise JpegxrError('PKImageEncode_SetPixelFormat', err)

            err = encoder.SetSize(
                encoder, <I32>layout.width, <I32>layout.height
            )
            if err:
                raise JpegxrError('PKImageEncode_SetSize', err)

            err = encoder.SetResolution(encoder, rx, ry)
            if err:
                raise JpegxrError('PKImageEncode_SetResolution', err)

            if iccsize > 0:
                err = encoder.SetColorContext(
                    encoder, <const U8*>icc_._data, iccsize
                )
                if err:
                    raise JpegxrError('PKImageEncode_SetColorContext', err)

            err = encoder.WritePixels(
                encoder, <I32>layout.height, <U8*>src.data, stride
            )
            if err:
                raise JpegxrError('PKImageEncode_WritePixels', err)

            byteswritten = stream.state.buf.cbBufCount
            if outbuffer != NULL:
                outbuffer = stream.state.buf.pbBuf
            elif byteswritten > <size_t>dstsize:
                raise ValueError(f'output too small {dstsize=}')

    except Exception:
        if outbuffer != NULL:
            if stream != NULL:
                outbuffer = stream.state.buf.pbBuf
            free(outbuffer)
        raise
    finally:
        if encoder != NULL:
            PKImageEncode_Release(&encoder)
        elif stream != NULL:
            stream.Close(&stream)

    if outbuffer != NULL:
        try:
            out = _create_output(
                outtype, <ssize_t>byteswritten, <char*>outbuffer
            )
        finally:
            free(outbuffer)
        return out

    del dst
    return _return_output(out, dstsize, byteswritten, outgiven)


def jpegxr_decode(
    data,
    /,
    *,
    pixelformat=None,
    fp2int=False,
    out=None,
    bint _info=False,
):
    """Return decoded JPEGXR image.

    Parameters:
        data:
            JPEGXR encoded image.
        pixelformat:
            Output pixel format.
            By default, the format is determined from the encoded image.
        fp2int:
            Return fixed-point images as int16 or int32, else float32.
        out:
            Optional output array.

    Returns:
        Decoded image as bool, uint8, uint16, int16, int32, float16, or
        float32 array of shape (height, width) or (height, width, samples).
        BGR(A) formats are returned as RGB(A).

    Raises:
        ValueError:
            Attempt to transform in-place.
        JpegxrError:
            Pixel format is not supported or decoding failed.

    """
    cdef:
        numpy.ndarray dst
        numpy.dtype dtype
        const uint8_t[::1] src = data
        PKImageDecode *decoder = NULL
        PKFormatConverter *converter = NULL
        PKPixelFormatGUID pixelformat_
        PKPixelFormatGUID encodedformat
        PKRect rect
        I32 width
        I32 height
        U32 stride
        ERR err
        U8 alpha
        ssize_t srcsize = src.shape[0]
        ssize_t samples
        int typenum
        bint fp2int_ = fp2int
        int strip
        int pf = _enum_value(pixelformat, JPEGXR.PF, -1)

    if data is out:
        raise ValueError('cannot transform in-place')

    try:
        with nogil:
            err = PKCodecFactory_CreateDecoderFromBytes(
                <void*>src._data, srcsize, &decoder
            )
            if err:
                raise JpegxrError('PKCodecFactory_CreateDecoderFromBytes', err)

            err = PKImageDecode_GetSize(decoder, &width, &height)
            if err:
                raise JpegxrError('PKImageDecode_GetSize', err)

            err = PKImageDecode_GetPixelFormat(decoder, &pixelformat_)
            if err:
                raise JpegxrError('PKImageDecode_GetPixelFormat', err)
            encodedformat = pixelformat_

            if pf < 0:
                err = jxr_decode_guid(
                    &pixelformat_, &typenum, &samples, &alpha, fp2int_, &strip
                )
                if err:
                    raise JpegxrError('jxr_decode_guid', err)
            else:
                strip = 0
                err = jxr_pixelformat_params(
                    pf, &pixelformat_, &typenum, &samples, &alpha
                )
                if err:
                    raise JpegxrError('jxr_pixelformat_params', err)
            decoder.WMP.wmiSCP.uAlphaMode = alpha

            err = PKCodecFactory_CreateFormatConverter(&converter)
            if err:
                raise JpegxrError('PKCodecFactory_CreateFormatConverter', err)

            err = PKFormatConverter_Initialize(
                converter, decoder, NULL, pixelformat_
            )
            if err:
                raise JpegxrError('PKFormatConverter_Initialize', err)

            if _info:
                with gil:
                    return _jpegxr_info(
                        decoder,
                        &encodedformat,
                        width,
                        height,
                        typenum,
                        samples,
                        strip,
                    )

            with gil:
                shape = height, width
                if samples > 1:
                    shape += (samples,)
                dtype = numpy.PyArray_DescrNewFromType(typenum)
                out = _create_array(None if strip else out, shape, dtype)
                dst = out

            rect.X = 0
            rect.Y = 0
            rect.Width = <I32>dst.shape[1]
            rect.Height = <I32>dst.shape[0]
            stride = <U32>dst.strides[0]

            err = PKFormatConverter_Copy(
                converter, &rect, <U8*>dst.data, stride
            )
        if err:
            raise JpegxrError('PKFormatConverter_Copy', err)

    finally:
        if converter != NULL:
            PKFormatConverter_Release(&converter)
        if decoder != NULL:
            PKImageDecode_Release(&decoder)

    if strip == 1:
        out = out[..., :3].copy()
    elif strip == 2:
        # strip padding channel and reverse BGR to RGB
        out = numpy.ascontiguousarray(out[..., 2::-1]).copy()
    elif strip == 3:
        # reverse BGRA to RGBA
        out = numpy.ascontiguousarray(out[..., [2, 1, 0, 3]]).copy()
    return out


def jpegxr_info(
    data,
    /,
    *,
    pixelformat=None,
    fp2int=False,
):
    """Return information about JPEGXR image.

    Parameters:
        data:
            JPEGXR encoded image.
        pixelformat:
            Output pixel format.
            By default, the format is determined from the encoded image.
        fp2int:
            Describe fixed-point images as int16 or int32, else float32.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``pixelformat``,
        ``photometric``, ``hasalpha``, ``bitspersample``, ``resolution``,
        and ``iccprofile``.

    """
    return jpegxr_decode(
        data,
        pixelformat=pixelformat,
        fp2int=fp2int,
        _info=True,
    )


cdef dict _jpegxr_info(
    PKImageDecode *decoder,
    PKPixelFormatGUID *encodedformat,
    I32 width,
    I32 height,
    int typenum,
    ssize_t samples,
    int strip,
):
    """Return information from JPEGXR header."""
    cdef:
        PKPixelInfo pixelinfo
        PKPixelFormatGUID guid
        Float rx = 0.0
        Float ry = 0.0
        U32 iccsize = 0
        bytes iccprofile = None
        int tn
        ssize_t s
        U8 a
        ERR err

    if strip == 1 or strip == 2:
        samples = 3
    shape = (int(height), int(width))
    if samples > 1:
        shape += (int(samples),)

    pixelinfo.pGUIDPixFmt = encodedformat
    err = PixelFormatLookup(&pixelinfo, LOOKUP_FORWARD)
    if err:
        raise JpegxrError('PixelFormatLookup', err)

    err = PKImageDecode_GetResolution(decoder, &rx, &ry)
    if err:
        raise JpegxrError('PKImageDecode_GetResolution', err)

    err = decoder.GetColorContext(decoder, NULL, &iccsize)
    if err:
        raise JpegxrError('PKImageDecode_GetColorContext', err)
    if iccsize > 0:
        iccprofile = PyBytes_FromStringAndSize(NULL, <Py_ssize_t>iccsize)
        err = decoder.GetColorContext(
            decoder, <U8*>PyBytes_AsString(iccprofile), &iccsize
        )
        if err:
            raise JpegxrError('PKImageDecode_GetColorContext', err)

    pixelformat = None
    for pf in JPEGXR.PF:
        if jxr_pixelformat_params(
            pf, &guid, &tn, &s, &a
        ) == WMP_errSuccess and IsEqualGUID(&guid, encodedformat):
            pixelformat = pf
            break

    return {
        '_codec': 'jpegxr',
        'shape': shape,
        'dtype': numpy.PyArray_DescrNewFromType(typenum),
        'pixelformat': pixelformat,
        'photometric': _enum_or_int(pixelinfo.uInterpretation, JPEGXR.PI),
        'hasalpha': bool(pixelinfo.grBit & PK_pixfmtHasAlpha),
        'bitspersample': int(pixelinfo.uBitsPerSample),
        'resolution': (float(rx), float(ry)),
        'iccprofile': iccprofile,
    }


cdef ERR WriteWS_Memory(
    WMPStream *pWS,
    const void *pv,
    size_t cb,
) noexcept nogil:
    """Write to memory stream and track bytes written."""
    if pWS.state.buf.cbCur + cb < pWS.state.buf.cbCur:
        pWS.state.buf.cbBufCount = SIZE_MAX
        return WMP_errBufferOverflow
    if pWS.state.buf.cbBuf < pWS.state.buf.cbCur + cb:
        # jxrlib ignores some write errors; record overflow for caller
        if pWS.state.buf.cbCur + cb > pWS.state.buf.cbBufCount:
            pWS.state.buf.cbBufCount = pWS.state.buf.cbCur + cb
        return WMP_errBufferOverflow

    memcpy(pWS.state.buf.pbBuf + pWS.state.buf.cbCur, pv, cb)
    pWS.state.buf.cbCur += cb

    # keep track of bytes written
    if pWS.state.buf.cbCur > pWS.state.buf.cbBufCount:
        pWS.state.buf.cbBufCount = pWS.state.buf.cbCur

    return WMP_errSuccess


cdef ERR WriteWS_Realloc(
    WMPStream *pWS,
    const void *pv,
    size_t cb,
) noexcept nogil:
    """Write to memory stream and reallocate buffer on overflow.

    Only use with buffers allocated by malloc.

    """
    cdef:
        size_t newsize = pWS.state.buf.cbCur + cb
        U8 *newbuf

    if newsize < pWS.state.buf.cbCur:
        return WMP_errBufferOverflow
    if pWS.state.buf.cbBuf < newsize:
        # always over-allocate to avoid repeated reallocations
        newsize = _align_size_t(newsize + newsize // 8)
        newbuf = <U8*>realloc(<void*>pWS.state.buf.pbBuf, newsize)
        if newbuf == NULL:
            return WMP_errOutOfMemory
        pWS.state.buf.pbBuf = newbuf
        pWS.state.buf.cbBuf = newsize

    memcpy(pWS.state.buf.pbBuf + pWS.state.buf.cbCur, pv, cb)
    pWS.state.buf.cbCur += cb

    # keep track of bytes written
    if pWS.state.buf.cbCur > pWS.state.buf.cbBufCount:
        pWS.state.buf.cbBufCount = pWS.state.buf.cbCur

    return WMP_errSuccess


cdef Bool EOSWS_Realloc(
    WMPStream *pWS,
) noexcept nogil:
    """Return true to signal end of stream."""
    # return pWS.state.buf.cbBuf <= pWS.state.buf.cbCur
    return 1


cdef ERR PKCodecFactory_CreateDecoderFromBytes(
    void *bytes,
    size_t len,
    PKImageDecode **ppDecode,
) noexcept nogil:
    """Create PKImageDecode from byte string."""
    cdef:
        const PKIID *pIID = NULL
        WMPStream *stream = NULL
        PKImageDecode *decoder = NULL
        ERR err

    # get decode PKIID
    err = GetImageDecodeIID('.jxr', &pIID)
    if err:
        return err
    # create stream
    err = CreateWS_Memory(&stream, bytes, len)
    if err:
        return err
    # create decoder
    err = PKCodecFactory_CreateCodec(pIID, <void**>ppDecode)
    if err:
        return err
    # attach stream to decoder
    decoder = ppDecode[0]
    err = decoder.Initialize(decoder, stream)
    if err:
        return err
    decoder.fStreamOwner = 1
    return WMP_errSuccess


cdef ERR jxr_decode_guid(
    PKPixelFormatGUID *pixelformat,
    int *typenum,
    ssize_t *samples,
    U8 *alpha,
    bint fp2int,
    int *strip,
) noexcept nogil:
    """Return dtype, samples, alpha from GUID.

    Change pixelformat to output format in-place.
    strip:
        0=none
        1=strip last channel
        2=strip last channel and reverse BGR to RGB
        3=reverse BGRA to RGBA

    """
    alpha[0] = 0
    samples[0] = 1
    strip[0] = 0

    # bool
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormatBlackWhite):
        pixelformat[0] = GUID_PKPixelFormat8bppGray
        typenum[0] = numpy.NPY_BOOL
        return WMP_errSuccess

    # uint8
    typenum[0] = numpy.NPY_UINT8
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat8bppGray):
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat24bppRGB):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppRGB555):
        pixelformat[0] = GUID_PKPixelFormat24bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppRGB565):
        pixelformat[0] = GUID_PKPixelFormat24bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat24bppBGR):
        pixelformat[0] = GUID_PKPixelFormat24bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppRGB):
        pixelformat[0] = GUID_PKPixelFormat24bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppBGR):
        samples[0] = 4
        strip[0] = 2  # strip last channel and reverse BGR to RGB
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppBGRA):
        pixelformat[0] = GUID_PKPixelFormat32bppRGBA
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppRGBA):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppPBGRA):
        alpha[0] = 2
        samples[0] = 4
        strip[0] = 3  # reverse BGRA to RGBA
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppPRGBA):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppRGBE):
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppCMYK):
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat40bppCMYKAlpha):
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppCMYKDIRECT):
    #     # WMP_errUnsupportedFormat
    #     pixelformat[0] = GUID_PKPixelFormat32bppCMYK
    #     samples[0] = 4
    #     return WMP_errSuccess
    # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat40bppCMYKDIRECTAlpha):
    #     # WMP_errUnsupportedFormat
    #     pixelformat[0] = GUID_PKPixelFormat40bppCMYKAlpha
    #     alpha[0] = 2
    #     samples[0] = 5
    #     return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat24bpp3Channels):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bpp4Channels):
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat40bpp5Channels):
        samples[0] = 5
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bpp6Channels):
        samples[0] = 6
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat56bpp7Channels):
        samples[0] = 7
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bpp8Channels):
        samples[0] = 8
        return WMP_errSuccess

    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bpp3ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat40bpp4ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bpp5ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 6
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat56bpp6ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 7
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bpp7ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 8
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat72bpp8ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 9
        return WMP_errSuccess

    # uint16
    typenum[0] = numpy.NPY_UINT16
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppGray):
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bppRGB):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBA):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppPRGBA):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppCMYK):
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat80bppCMYKAlpha):
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppCMYKDIRECT):
    #     # WMP_errUnsupportedFormat
    #     pixelformat[0] = GUID_PKPixelFormat64bppCMYK
    #     samples[0] = 4
    #     return WMP_errSuccess
    # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat80bppCMYKDIRECTAlpha):
    #     # WMP_errUnsupportedFormat
    #     pixelformat[0] = GUID_PKPixelFormat80bppCMYKAlpha
    #     alpha[0] = 2
    #     samples[0] = 5
    #     return WMP_errSuccess

    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppRGB101010):
        pixelformat[0] = GUID_PKPixelFormat48bppRGB
        samples[0] = 3
        return WMP_errSuccess

    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bpp3Channels):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bpp4Channels):
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat80bpp5Channels):
        samples[0] = 5
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat96bpp6Channels):
        samples[0] = 6
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat112bpp7Channels):
        samples[0] = 7
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bpp8Channels):
        samples[0] = 8
        return WMP_errSuccess

    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bpp3ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat80bpp4ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat96bpp5ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 6
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat112bpp6ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 7
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bpp7ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 8
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat144bpp8ChannelsAlpha):
        alpha[0] = 2
        samples[0] = 9
        return WMP_errSuccess

    # float32
    typenum[0] = numpy.NPY_FLOAT32
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppGrayFloat):
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat96bppRGBFloat):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBFloat):
        pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
        samples[0] = 3
        # conversion to 128bppRGBAFloat gives wrong values
        # pixelformat[0] = GUID_PKPixelFormat128bppRGBAFloat
        # samples[0] = 4
        # strip[0] = 1  # strip last channel
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBAFloat):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppPRGBAFloat):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess

    # float16
    typenum[0] = numpy.NPY_FLOAT16
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppGrayHalf):
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bppRGBHalf):
        samples[0] = 3
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBHalf):
        pixelformat[0] = GUID_PKPixelFormat48bppRGBHalf
        samples[0] = 3
        # alternative pass through
        # samples[0] = 4
        # strip[0] = 1  # strip last channel
        return WMP_errSuccess
    if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBAHalf):
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess

    if fp2int:
        # fixed to int
        typenum[0] = numpy.NPY_INT16
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppGrayFixedPoint):
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bppRGBFixedPoint):
            samples[0] = 3
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBAFixedPoint):
            alpha[0] = 2
            samples[0] = 4
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBFixedPoint):
            samples[0] = 4
            strip[0] = 1  # strip last channel
            return WMP_errSuccess

        typenum[0] = numpy.NPY_INT32
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppGrayFixedPoint):
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat96bppRGBFixedPoint):
            samples[0] = 3
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBAFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat128bppRGBAFloat
            alpha[0] = 2
            samples[0] = 4
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBFixedPoint):
            samples[0] = 4
            strip[0] = 1  # strip last channel
            return WMP_errSuccess

    else:
        # fixed to float32
        typenum[0] = numpy.NPY_FLOAT32
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat16bppGrayFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat32bppGrayFloat
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat48bppRGBFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
            samples[0] = 3
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBAFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat128bppRGBAFloat
            alpha[0] = 2
            samples[0] = 4
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
            samples[0] = 3
            return WMP_errSuccess
        # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat64bppRGBFixedPoint):
        #     # float conversion unavailable; use fp2int=True to get int16
        #     typenum[0] = numpy.NPY_INT16
        #     samples[0] = 4
        #     strip[0] = 1
        #     return WMP_errSuccess

        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat32bppGrayFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat32bppGrayFloat
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat96bppRGBFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
            samples[0] = 3
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBAFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat128bppRGBAFloat
            alpha[0] = 2
            samples[0] = 4
            return WMP_errSuccess
        if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBFixedPoint):
            pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
            samples[0] = 3
            return WMP_errSuccess
        # if IsEqualGUID(pixelformat, &GUID_PKPixelFormat128bppRGBFixedPoint):
        #     # float conversion unavailable; use fp2int=True to get int32
        #     samples[0] = 4
        #     strip[0] = 1
        #     return WMP_errSuccess

    return WMP_errUnsupportedFormat


cdef ERR jxr_pixelformat_params(
    int pf,
    PKPixelFormatGUID *pixelformat,
    int *typenum,
    ssize_t *samples,
    U8 *alpha,
) noexcept nogil:
    """Map JPEGXR.PF integer key to output pixel format GUID and params."""
    alpha[0] = 0
    samples[0] = 1

    typenum[0] = numpy.NPY_UINT8
    if pf == 1:
        pixelformat[0] = GUID_PKPixelFormat8bppGray
        return WMP_errSuccess
    if pf == 2:
        pixelformat[0] = GUID_PKPixelFormat24bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if pf == 3:
        pixelformat[0] = GUID_PKPixelFormat32bppRGBA
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 4:
        pixelformat[0] = GUID_PKPixelFormat32bppPRGBA
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 5:
        pixelformat[0] = GUID_PKPixelFormat32bppRGBE
        samples[0] = 4
        return WMP_errSuccess
    if pf == 6:
        pixelformat[0] = GUID_PKPixelFormat32bppCMYK
        samples[0] = 4
        return WMP_errSuccess
    if pf == 7:
        pixelformat[0] = GUID_PKPixelFormat40bppCMYKAlpha
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if pf == 8:
        pixelformat[0] = GUID_PKPixelFormat24bpp3Channels
        samples[0] = 3
        return WMP_errSuccess
    if pf == 9:
        pixelformat[0] = GUID_PKPixelFormat32bpp4Channels
        samples[0] = 4
        return WMP_errSuccess
    if pf == 10:
        pixelformat[0] = GUID_PKPixelFormat40bpp5Channels
        samples[0] = 5
        return WMP_errSuccess
    if pf == 11:
        pixelformat[0] = GUID_PKPixelFormat48bpp6Channels
        samples[0] = 6
        return WMP_errSuccess
    if pf == 12:
        pixelformat[0] = GUID_PKPixelFormat56bpp7Channels
        samples[0] = 7
        return WMP_errSuccess
    if pf == 13:
        pixelformat[0] = GUID_PKPixelFormat64bpp8Channels
        samples[0] = 8
        return WMP_errSuccess
    if pf == 14:
        pixelformat[0] = GUID_PKPixelFormat32bpp3ChannelsAlpha
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 15:
        pixelformat[0] = GUID_PKPixelFormat40bpp4ChannelsAlpha
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if pf == 16:
        pixelformat[0] = GUID_PKPixelFormat48bpp5ChannelsAlpha
        alpha[0] = 2
        samples[0] = 6
        return WMP_errSuccess
    if pf == 17:
        pixelformat[0] = GUID_PKPixelFormat56bpp6ChannelsAlpha
        alpha[0] = 2
        samples[0] = 7
        return WMP_errSuccess
    if pf == 18:
        pixelformat[0] = GUID_PKPixelFormat64bpp7ChannelsAlpha
        alpha[0] = 2
        samples[0] = 8
        return WMP_errSuccess
    if pf == 19:
        pixelformat[0] = GUID_PKPixelFormat72bpp8ChannelsAlpha
        alpha[0] = 2
        samples[0] = 9
        return WMP_errSuccess

    typenum[0] = numpy.NPY_UINT16
    if pf == 20:
        pixelformat[0] = GUID_PKPixelFormat16bppGray
        return WMP_errSuccess
    if pf == 21:
        pixelformat[0] = GUID_PKPixelFormat48bppRGB
        samples[0] = 3
        return WMP_errSuccess
    if pf == 22:
        pixelformat[0] = GUID_PKPixelFormat64bppRGBA
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 23:
        pixelformat[0] = GUID_PKPixelFormat64bppPRGBA
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 24:
        pixelformat[0] = GUID_PKPixelFormat64bppCMYK
        samples[0] = 4
        return WMP_errSuccess
    if pf == 25:
        pixelformat[0] = GUID_PKPixelFormat80bppCMYKAlpha
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if pf == 26:
        pixelformat[0] = GUID_PKPixelFormat48bpp3Channels
        samples[0] = 3
        return WMP_errSuccess
    if pf == 27:
        pixelformat[0] = GUID_PKPixelFormat64bpp4Channels
        samples[0] = 4
        return WMP_errSuccess
    if pf == 28:
        pixelformat[0] = GUID_PKPixelFormat80bpp5Channels
        samples[0] = 5
        return WMP_errSuccess
    if pf == 29:
        pixelformat[0] = GUID_PKPixelFormat96bpp6Channels
        samples[0] = 6
        return WMP_errSuccess
    if pf == 30:
        pixelformat[0] = GUID_PKPixelFormat112bpp7Channels
        samples[0] = 7
        return WMP_errSuccess
    if pf == 31:
        pixelformat[0] = GUID_PKPixelFormat128bpp8Channels
        samples[0] = 8
        return WMP_errSuccess
    if pf == 32:
        pixelformat[0] = GUID_PKPixelFormat64bpp3ChannelsAlpha
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 33:
        pixelformat[0] = GUID_PKPixelFormat80bpp4ChannelsAlpha
        alpha[0] = 2
        samples[0] = 5
        return WMP_errSuccess
    if pf == 34:
        pixelformat[0] = GUID_PKPixelFormat96bpp5ChannelsAlpha
        alpha[0] = 2
        samples[0] = 6
        return WMP_errSuccess
    if pf == 35:
        pixelformat[0] = GUID_PKPixelFormat112bpp6ChannelsAlpha
        alpha[0] = 2
        samples[0] = 7
        return WMP_errSuccess
    if pf == 36:
        pixelformat[0] = GUID_PKPixelFormat128bpp7ChannelsAlpha
        alpha[0] = 2
        samples[0] = 8
        return WMP_errSuccess
    if pf == 37:
        pixelformat[0] = GUID_PKPixelFormat144bpp8ChannelsAlpha
        alpha[0] = 2
        samples[0] = 9
        return WMP_errSuccess

    typenum[0] = numpy.NPY_FLOAT16
    if pf == 38:
        pixelformat[0] = GUID_PKPixelFormat16bppGrayHalf
        return WMP_errSuccess
    if pf == 39:
        pixelformat[0] = GUID_PKPixelFormat48bppRGBHalf
        samples[0] = 3
        return WMP_errSuccess
    if pf == 40:
        pixelformat[0] = GUID_PKPixelFormat64bppRGBAHalf
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess

    typenum[0] = numpy.NPY_FLOAT32
    if pf == 41:
        pixelformat[0] = GUID_PKPixelFormat32bppGrayFloat
        return WMP_errSuccess
    if pf == 42:
        pixelformat[0] = GUID_PKPixelFormat96bppRGBFloat
        samples[0] = 3
        return WMP_errSuccess
    if pf == 43:
        pixelformat[0] = GUID_PKPixelFormat128bppRGBAFloat
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess
    if pf == 44:
        pixelformat[0] = GUID_PKPixelFormat128bppPRGBAFloat
        alpha[0] = 2
        samples[0] = 4
        return WMP_errSuccess

    return WMP_errUnsupportedFormat


cdef PKPixelFormatGUID jxr_encode_guid(
    numpy.dtype dtype,
    ssize_t samples,
    int photometric,
    int *alpha,
) noexcept nogil:
    """Return pixel format GUID from dtype, samples, and photometric."""
    cdef:
        int typenum = dtype.type_num

    if samples == 1:
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat8bppGray
        if typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat16bppGray
        if typenum == numpy.NPY_FLOAT32:
            return GUID_PKPixelFormat32bppGrayFloat
        if typenum == numpy.NPY_FLOAT16:
            return GUID_PKPixelFormat16bppGrayHalf
        if typenum == numpy.NPY_BOOL:
            return GUID_PKPixelFormatBlackWhite
    if samples == 3:
        if typenum == numpy.NPY_UINT8:
            if photometric < 0 or photometric == PK_PI_RGB:
                return GUID_PKPixelFormat24bppRGB
            return GUID_PKPixelFormat24bpp3Channels
        if typenum == numpy.NPY_UINT16:
            if photometric < 0 or photometric == PK_PI_RGB:
                return GUID_PKPixelFormat48bppRGB
            return GUID_PKPixelFormat48bpp3Channels
        if typenum == numpy.NPY_FLOAT32:
            return GUID_PKPixelFormat96bppRGBFloat
        if typenum == numpy.NPY_FLOAT16:
            return GUID_PKPixelFormat48bppRGBHalf
    if samples == 4:
        if typenum == numpy.NPY_UINT8:
            if photometric < 0 or photometric == PK_PI_RGB:
                alpha[0] = 1
                return GUID_PKPixelFormat32bppRGBA
            if photometric == PK_PI_CMYK:
                return GUID_PKPixelFormat32bppCMYK
            if alpha[0]:
                return GUID_PKPixelFormat32bpp3ChannelsAlpha
            return GUID_PKPixelFormat32bpp4Channels
        if typenum == numpy.NPY_UINT16:
            if photometric < 0 or photometric == PK_PI_RGB:
                alpha[0] = 1
                return GUID_PKPixelFormat64bppRGBA
            if photometric == PK_PI_CMYK:
                return GUID_PKPixelFormat64bppCMYK
            if alpha[0]:
                return GUID_PKPixelFormat64bpp3ChannelsAlpha
            return GUID_PKPixelFormat64bpp4Channels
        alpha[0] = 1
        if typenum == numpy.NPY_FLOAT32:
            return GUID_PKPixelFormat128bppRGBAFloat
        if typenum == numpy.NPY_FLOAT16:
            return GUID_PKPixelFormat64bppRGBAHalf
    if samples == 5:
        if photometric == PK_PI_CMYK:
            alpha[0] = 1
            if typenum == numpy.NPY_UINT8:
                return GUID_PKPixelFormat40bppCMYKAlpha
            if typenum == numpy.NPY_UINT16:
                return GUID_PKPixelFormat80bppCMYKAlpha
        if alpha[0]:
            if typenum == numpy.NPY_UINT8:
                return GUID_PKPixelFormat40bpp4ChannelsAlpha
            if typenum == numpy.NPY_UINT16:
                return GUID_PKPixelFormat80bpp4ChannelsAlpha
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat40bpp5Channels
        if typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat80bpp5Channels
    if samples == 6:
        if alpha[0]:
            if typenum == numpy.NPY_UINT8:
                return GUID_PKPixelFormat48bpp5ChannelsAlpha
            if typenum == numpy.NPY_UINT16:
                return GUID_PKPixelFormat96bpp5ChannelsAlpha
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat48bpp6Channels
        if typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat96bpp6Channels
    if samples == 7:
        if alpha[0]:
            if typenum == numpy.NPY_UINT8:
                return GUID_PKPixelFormat56bpp6ChannelsAlpha
            if typenum == numpy.NPY_UINT16:
                return GUID_PKPixelFormat112bpp6ChannelsAlpha
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat56bpp7Channels
        if typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat112bpp7Channels
    if samples == 8:
        if alpha[0]:
            if typenum == numpy.NPY_UINT8:
                return GUID_PKPixelFormat64bpp7ChannelsAlpha
            if typenum == numpy.NPY_UINT16:
                return GUID_PKPixelFormat128bpp7ChannelsAlpha
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat64bpp8Channels
        elif typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat128bpp8Channels
    if samples == 9:
        alpha[0] = 1
        if typenum == numpy.NPY_UINT8:
            return GUID_PKPixelFormat72bpp8ChannelsAlpha
        if typenum == numpy.NPY_UINT16:
            return GUID_PKPixelFormat144bpp8ChannelsAlpha
    return GUID_PKPixelFormatDontCare


# fmt: off
# Y, U, V, YHP, UHP, VHP
# optimized for PSNR
cdef int* DPK_QPS_420 = [
    66, 65, 70, 72, 72, 77, 59, 58, 63, 64, 63, 68, 52, 51, 57, 56, 56, 61, 48,
    48, 54, 51, 50, 55, 43, 44, 48, 46, 46, 49, 37, 37, 42, 38, 38, 43, 26, 28,
    31, 27, 28, 31, 16, 17, 22, 16, 17, 21, 10, 11, 13, 10, 10, 13, 5, 5, 6, 5,
    5, 6, 2, 2, 3, 2, 2, 2
]

cdef int* DPK_QPS_8 = [
    67, 79, 86, 72, 90, 98, 59, 74, 80, 64, 83, 89, 53, 68, 75, 57, 76, 83, 49,
    64, 71, 53, 70, 77, 45, 60, 67, 48, 67, 74, 40, 56, 62, 42, 59, 66, 33, 49,
    55, 35, 51, 58, 27, 44, 49, 28, 45, 50, 20, 36, 42, 20, 38, 44, 13, 27, 34,
    13, 28, 34, 7, 17, 21, 8, 17, 21, 2, 5, 6, 2, 5, 6
]

cdef int* DPK_QPS_16 = [
    197, 203, 210, 202, 207, 213, 174, 188, 193, 180, 189, 196, 152, 167, 173,
    156, 169, 174, 135, 152, 157, 137, 153, 158, 119, 137, 141, 119, 138, 142,
    102, 120, 125, 100, 120, 124, 82, 98, 104, 79, 98, 103, 60, 76, 81, 58, 76,
    81, 39, 52, 58, 36, 52, 58, 16, 27, 33, 14, 27, 33, 5, 8, 9, 4, 7, 8
]

cdef int* DPK_QPS_16f = [
    148, 177, 171, 165, 187, 191, 133, 155, 153, 147, 172, 181, 114, 133, 138,
    130, 157, 167, 97, 118, 120, 109, 137, 144, 76, 98, 103, 85, 115, 121, 63,
    86, 91, 62, 96, 99, 46, 68, 71, 43, 73, 75, 29, 48, 52, 27, 48, 51, 16, 30,
    35, 14, 29, 34, 8, 14, 17, 7,  13, 17, 3, 5, 7, 3, 5, 6
]

cdef int* DPK_QPS_32f = [
    194, 206, 209, 204, 211, 217, 175, 187, 196, 186, 193, 205, 157, 170, 177,
    167, 180, 190, 133, 152, 156, 144, 163, 168, 116, 138, 142, 117, 143, 148,
    98, 120, 123,  96, 123, 126, 80, 99, 102, 78, 99, 102, 65, 79, 84, 63, 79,
    84, 48, 61, 67, 45, 60, 66, 27, 41, 46, 24, 40, 45, 3, 22, 24,  2, 21, 22
]
# fmt: on


cdef U8 jxr_quantization(int *qps, double quality, ssize_t i) noexcept nogil:
    """Return quantization from DPK_QPS table."""
    cdef:
        ssize_t qi = <ssize_t>(10.0 * quality)
        double qf = 10.0 * quality - <double>qi
        int *qps0 = qps + qi * 6
        int *qps1 = qps0 + 6

    return <U8>(<double>qps0[i] * (1.0 - qf) + <double>qps1[i] * qf + 0.5)


cdef ERR jxr_set_encoder(
    CWMIStrCodecParam *wmiscp,
    PKPixelInfo *pixelinfo,
    double quality,
    int alpha,
    int pi,
) noexcept nogil:
    """Set encoder parameters from level argument and pixel format.

    Code and tables adapted from jxrlib's JxrEncApp.c.

    ImageQuality Q(BD==1) Q(BD==8)    Q(BD==16)   Q(BD==32F)  Subsample Overlap
    [0.0, 0.5)   8-IQ*5   (see table) (see table) (see table) 4:2:0     2
    [0.5, 1.0)   8-IQ*5   (see table) (see table) (see table) 4:4:4     1
    [1.0, 1.0]   1        1           1           1           4:4:4     0

    """
    cdef:
        int *qps

    # default: lossless, no tiles
    wmiscp.uiDefaultQPIndex = 1
    wmiscp.uiDefaultQPIndexAlpha = 1
    wmiscp.olOverlap = OL_ONE  # match reference encoder
    wmiscp.cfColorFormat = YUV_444
    wmiscp.sbSubband = SB_ALL
    wmiscp.bfBitstreamFormat = SPATIAL
    wmiscp.bProgressiveMode = 0
    wmiscp.cNumOfSliceMinus1H = 0
    wmiscp.cNumOfSliceMinus1V = 0
    wmiscp.uAlphaMode = 2 if alpha else 0
    # wmiscp.bdBitDepth = BD_LONG

    if pi == PK_PI_CMYK:
        wmiscp.cfColorFormat = CMYK

    if quality <= 0.0 or quality == 1.0 or quality >= 100.0:
        return WMP_errSuccess
    if quality > 1.0:
        quality /= 100.0
    if quality >= 1.0:
        return WMP_errSuccess
    if quality < 0.5:
        wmiscp.olOverlap = OL_TWO

    if quality < 0.5 and pixelinfo.uBitsPerSample <= 8 and pi != PK_PI_CMYK:
        # chroma sub-sampling
        wmiscp.cfColorFormat = YUV_420

    # bit depth
    if pixelinfo.bdBitDepth == BD_1:
        wmiscp.uiDefaultQPIndex = <U8>(8 - 5.0 * quality + 0.5)
    else:
        # remap [0.8, 0.866, 0.933, 1.0] to [0.8, 0.9, 1.0, 1.1]
        # to use 8-bit DPK QP table (0.933 == Photoshop JPEG 100)
        if (
            quality > 0.8
            and pixelinfo.bdBitDepth == BD_8
            and wmiscp.cfColorFormat != YUV_420
            and wmiscp.cfColorFormat != YUV_422
        ):
            quality = 0.8 + (quality - 0.8) * 1.5

        if wmiscp.cfColorFormat == YUV_420 or wmiscp.cfColorFormat == YUV_422:
            qps = DPK_QPS_420
        elif pixelinfo.bdBitDepth == BD_8:
            qps = DPK_QPS_8
        elif pixelinfo.bdBitDepth == BD_16:
            qps = DPK_QPS_16
        elif pixelinfo.bdBitDepth == BD_16F:
            qps = DPK_QPS_16f
        else:
            qps = DPK_QPS_32f

        wmiscp.uiDefaultQPIndex = jxr_quantization(qps, quality, 0)
        wmiscp.uiDefaultQPIndexU = jxr_quantization(qps, quality, 1)
        wmiscp.uiDefaultQPIndexV = jxr_quantization(qps, quality, 2)
        wmiscp.uiDefaultQPIndexYHP = jxr_quantization(qps, quality, 3)
        wmiscp.uiDefaultQPIndexUHP = jxr_quantization(qps, quality, 4)
        wmiscp.uiDefaultQPIndexVHP = jxr_quantization(qps, quality, 5)

    return WMP_errSuccess


cdef str _pixelformat_str(PKPixelFormatGUID *pf):
    """Return PKPixelFormatGUID as string."""
    return (
        'PKPixelFormatGUID '
        f'{(<unsigned long*> pf)[0]:#08x}, '
        f'{(<unsigned long*> pf)[1]:#08x}, '
        f'{(<unsigned long*> pf)[2]:#08x}, '
        f'{(<unsigned long*> pf)[3]:#08x}'
    )
