# imagecodecs/_mozjpeg.pyx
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

"""MOZJPEG codec for the imagecodecs package."""

include '_shared.pxi'

from cython.operator cimport dereference as deref
from libc.setjmp cimport jmp_buf, longjmp, setjmp
from mozjpeg cimport *


class MOZJPEG:
    """MOZJPEG array-bytes codec for lossy JPEG images.

    MOZJPEG (Mozilla JPEG Encoder) reduces file sizes with trellis
    quantization and progressive scan optimization. The output is compatible
    with other JPEG decoders.

    Implemented using the `mozjpeg`_ library.

    Specified in ITU-T T.81 and ISO/IEC 10918-1.

    See also :py:class:`JPEG` and :py:class:`JPEGLI`.

    """

    available = True

    class CS(enum.IntEnum):
        """MOZJPEG codec color spaces."""

        UNKNOWN = JCS_UNKNOWN
        GRAYSCALE = JCS_GRAYSCALE
        RGB = JCS_RGB
        YCbCr = JCS_YCbCr
        CMYK = JCS_CMYK
        YCCK = JCS_YCCK
        # libjpeg-turbo constants
        EXT_RGB = JCS_EXT_RGB
        EXT_RGBX = JCS_EXT_RGBX
        EXT_BGR = JCS_EXT_BGR
        EXT_BGRX = JCS_EXT_BGRX
        EXT_XBGR = JCS_EXT_XBGR
        EXT_XRGB = JCS_EXT_XRGB
        EXT_RGBA = JCS_EXT_RGBA
        EXT_BGRA = JCS_EXT_BGRA
        EXT_ABGR = JCS_EXT_ABGR
        EXT_ARGB = JCS_EXT_ARGB
        # RGB565 = JCS_RGB565


class MozjpegError(RuntimeError):
    """MOZJPEG codec exception."""


def mozjpeg_version():
    """Return mozjpeg library version."""
    ver = LIBJPEG_TURBO_VERSION_NUMBER
    return 'mozjpeg {}.{}.{}/{:.1f}'.format(
        ver // 1000000,
        ver % 1000000 // 1000,
        ver % 1000,
        JPEG_LIB_VERSION / 10.0,
    )


def mozjpeg_check(const uint8_t[::1] data not None, /):
    """Return whether data is JPEG encoded image or None if unknown."""
    return bool(data.shape[0] > 4 and data[0] == 0xFF and data[1] == 0xD8)


def mozjpeg_encode(
    data,
    /,
    level=None,
    *,
    colorspace=None,
    outcolorspace=None,
    subsampling=None,
    optimize=None,
    smoothing=None,
    notrellis=None,
    quanttable=None,
    progressive=None,
    iccprofile=None,
    out=None,
):
    """Return JPEG encoded image.

    If the encoded image does not fit into a provided ``out`` buffer, a new
    bytes object is returned and the content of ``out`` is undefined.

    Parameters:
        data:
            Image to encode.
        level:
            Quality of lossy compression in range 0 to 100.
            Defaults to ``95``.
        colorspace:
            Color space of ``data``.
            By default, derived from the data shape.
        outcolorspace:
            Color space of encoded JPEG components.
            By default, derived from the input colorspace.
        subsampling:
            Chroma subsampling.
            By default, libjpeg default is used.
        optimize:
            Optimize entropy coding.
        smoothing:
            Smoothing factor in range 0 to 100.
            Disabled by default.
        notrellis:
            Disable trellis quantization.
        quanttable:
            Quantization table index from 0 to 5.
        progressive:
            Encode as progressive JPEG.
            Defaults to ``True``.
        iccprofile:
            ICC color profile to embed in JPEG.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Invalid data shape or dtype, colorspace, subsampling,
            or iccprofile, or output is too small.
        MozjpegError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out, dtype=None, contig=False)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize, rowstride
        int quality = _default_value(level, 95, 0, 100)
        my_error_mgr err
        jpeg_compress_struct cinfo
        JSAMPROW rowpointer8
        J_COLOR_SPACE in_color_space = JCS_UNKNOWN
        J_COLOR_SPACE jpeg_color_space = JCS_UNKNOWN
        unsigned long outsize = 0
        unsigned char *outbuffer = NULL
        unsigned char *dstbuffer = NULL
        char[200] msg  # JMSG_LENGTH_MAX
        int h_samp_factor = 0
        int v_samp_factor = 0
        int smoothing_factor = _default_value(smoothing, -1, 0, 100)
        int optimize_coding = -1 if optimize is None else 1 if optimize else 0
        int quant_table = _default_value(quanttable, -1, 0, 5)
        bint no_trellis = bool(notrellis)
        bint optimize_scans = progressive is None or progressive
        const uint8_t[::1] icc_
        unsigned int iccsize = 0
        imagelayout_t layout

    _image_layout(
        IC_UINT | IC_SZ1 | IC_GRAY | IC_RGB | IC_ALPHA,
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

    if layout.height <= 0:
        raise ValueError('invalid data shape or dtype')

    if not (
        src.strides[src.ndim - 1] == src.itemsize
        and (
            src.ndim == 2
            or src.strides[src.ndim - 2] == layout.samples * src.itemsize
        )
    ):
        src = numpy.ascontiguousarray(src)

    rowstride = src.strides[0 if src.ndim == 2 else src.ndim - 3]

    if colorspace is not None:
        in_color_space = _jcs_colorspace(colorspace, True)
        if not (
            _JCS_COLORSPACE_SAMPLES[in_color_space]
            & (1 << <int>layout.samples)
        ):
            raise ValueError('invalid data shape')
    elif layout.samples == 1:
        in_color_space = JCS_GRAYSCALE
    elif layout.samples == 3:
        in_color_space = JCS_RGB
    # elif layout.samples == 4:
    #     in_color_space = JCS_EXT_RGBA
    #     in_color_space = JCS_CMYK
    else:
        # libjpeg-turbo does not currently support alpha channels.
        # JCS_UNKNOWN seems to preserve the 4th channel.
        in_color_space = JCS_UNKNOWN

    if in_color_space == JCS_GRAYSCALE:
        jpeg_color_space = JCS_GRAYSCALE
    elif outcolorspace is not None:
        jpeg_color_space = _jcs_colorspace(outcolorspace, True)
    elif in_color_space == JCS_CMYK or in_color_space == JCS_YCCK:
        jpeg_color_space = in_color_space
    elif in_color_space != JCS_UNKNOWN:
        # same as jpeg_default_colorspace
        jpeg_color_space = JCS_YCbCr
    else:
        jpeg_color_space = JCS_UNKNOWN

    if subsampling is not None:
        if not isinstance(subsampling, str):
            subsampling = tuple(subsampling)
        if subsampling in {'444', (1, 1)}:
            h_samp_factor = 1
            v_samp_factor = 1
        elif subsampling in {'422', (2, 1)}:
            h_samp_factor = 2
            v_samp_factor = 1
        elif subsampling in {'420', (2, 2)}:
            h_samp_factor = 2
            v_samp_factor = 2
        elif subsampling in {'411', (4, 1)}:
            h_samp_factor = 4
            v_samp_factor = 1
        elif subsampling in {'440', (1, 2)}:
            h_samp_factor = 1
            v_samp_factor = 2
        else:
            raise ValueError(f'invalid {subsampling=!r}')
        if jpeg_color_space != JCS_YCbCr and jpeg_color_space != JCS_YCCK:
            # only chroma components can be subsampled
            h_samp_factor = 0
            v_samp_factor = 0

    if iccprofile is not None:
        icc_ = iccprofile
        if <size_t>icc_.shape[0] > UINT32_MAX:
            raise ValueError('iccprofile too large')
        iccsize = <unsigned int>icc_.shape[0]

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None and dstsize > 0:
        out = _create_output(outtype, dstsize)

    if out is not None:
        dst = out
        dstsize = dst.shape[0]
        outsize = <unsigned long>dst.nbytes  # validates overflow
        outbuffer = <unsigned char*>dst._data
        dstbuffer = outbuffer

    with nogil:
        cinfo.err = jpeg_std_error(&err.pub)
        cinfo.dest = NULL
        err.pub.error_exit = my_error_exit
        err.pub.output_message = my_output_message

        if setjmp(err.setjmp_buffer):
            # msg = err.pub.jpeg_message_table[err.pub.msg_code]
            msg[0] = b'\x00'
            err.pub.format_message(<jpeg_common_struct*>&cinfo, &msg[0])
            if cinfo.dest != NULL:
                # set outbuffer to the buffer currently used by jpeg_mem_dest
                cinfo.dest.term_destination(&cinfo)
            jpeg_destroy_compress(&cinfo)
            if outbuffer != dstbuffer:
                free(outbuffer)
            raise MozjpegError(msg.decode())

        jpeg_create_compress(&cinfo)

        cinfo.image_height = <JDIMENSION>layout.height
        cinfo.image_width = <JDIMENSION>layout.width
        cinfo.input_components = <int>layout.samples

        if in_color_space != JCS_UNKNOWN:
            cinfo.in_color_space = in_color_space

        jpeg_set_defaults(&cinfo)
        jpeg_set_colorspace(&cinfo, jpeg_color_space)
        if not optimize_scans:
            jpeg_c_set_bool_param(&cinfo, JBOOLEAN_OPTIMIZE_SCANS, 0)
            cinfo.scan_info = NULL
            cinfo.num_scans = 0

        if quant_table >= 0:
            # must be set before jpeg_set_quality
            jpeg_c_set_int_param(&cinfo, JINT_BASE_QUANT_TBL_IDX, quant_table)

        jpeg_mem_dest(&cinfo, &outbuffer, &outsize)  # must call after defaults
        jpeg_set_quality(&cinfo, quality, 1)

        if smoothing_factor >= 0:
            cinfo.smoothing_factor = smoothing_factor
        if optimize_coding >= 0:
            cinfo.optimize_coding = <boolean>optimize_coding
        if h_samp_factor != 0:
            cinfo.comp_info[0].h_samp_factor = h_samp_factor
            cinfo.comp_info[0].v_samp_factor = v_samp_factor
            cinfo.comp_info[1].h_samp_factor = 1
            cinfo.comp_info[1].v_samp_factor = 1
            cinfo.comp_info[2].h_samp_factor = 1
            cinfo.comp_info[2].v_samp_factor = 1
            if cinfo.num_components == 4:
                cinfo.comp_info[3].h_samp_factor = 1
                cinfo.comp_info[3].v_samp_factor = 1

        if no_trellis:
            jpeg_c_set_bool_param(&cinfo, JBOOLEAN_TRELLIS_QUANT, 0)

        # TODO: add option to use or return JPEG tables

        jpeg_start_compress(&cinfo, 1)

        if iccsize > 0:
            jpeg_write_icc_profile(&cinfo, <const JOCTET*>icc_._data, iccsize)

        while cinfo.next_scanline < cinfo.image_height:
            rowpointer8 = <JSAMPROW>(
                <char*>src.data + cinfo.next_scanline * rowstride
            )
            jpeg_write_scanlines(&cinfo, &rowpointer8, 1)

        jpeg_finish_compress(&cinfo)
        jpeg_destroy_compress(&cinfo)

    if out is None or outbuffer != <unsigned char*>dst._data:
        # outbuffer was allocated in jpeg_mem_dest
        try:
            if out is not None and not outgiven:
                raise ValueError(f'output too small {dstsize} < {outsize}')
            out = _create_output(
                outtype, <ssize_t>outsize, <const char*>outbuffer
            )
        finally:
            free(outbuffer)
        return out

    del dst
    return _return_output(out, dstsize, outsize, outgiven)


ctypedef struct my_error_mgr:
    jpeg_error_mgr pub
    jmp_buf setjmp_buffer


cdef void my_error_exit(jpeg_common_struct *cinfo) noexcept nogil:
    cdef:
        my_error_mgr *error = <my_error_mgr*>deref(cinfo).err

    longjmp(deref(error).setjmp_buffer, 1)


cdef void my_output_message(jpeg_common_struct *cinfo) noexcept nogil:
    pass


cdef dict _JCS_COLORSPACE_SAMPLES = {
    # bitmask: bit N is set when N samples is valid
    JCS_UNKNOWN: 0b11110,  # 1, 2, 3, 4
    JCS_GRAYSCALE: 0b00010,  # 1
    JCS_RGB: 0b01000,  # 3
    JCS_YCbCr: 0b01000,  # 3
    JCS_CMYK: 0b10000,  # 4
    JCS_YCCK: 0b10000,  # 4
    JCS_EXT_RGB: 0b01000,  # 3
    JCS_EXT_RGBX: 0b10000,  # 4
    JCS_EXT_BGR: 0b01000,  # 3
    JCS_EXT_BGRX: 0b10000,  # 4
    JCS_EXT_XBGR: 0b10000,  # 4
    JCS_EXT_XRGB: 0b10000,  # 4
    JCS_EXT_RGBA: 0b10000,  # 4
    JCS_EXT_BGRA: 0b10000,  # 4
    JCS_EXT_ABGR: 0b10000,  # 4
    JCS_EXT_ARGB: 0b10000,  # 4
}

cdef dict _JCS_COLORSPACE_MAP = {
    None: JCS_UNKNOWN,
    'UNKNOWN': JCS_UNKNOWN,
    'GRAY': JCS_GRAYSCALE,
    'GRAYSCALE': JCS_GRAYSCALE,
    'MINISWHITE': JCS_GRAYSCALE,
    'MINISBLACK': JCS_GRAYSCALE,
    'RGB': JCS_RGB,
    'CMYK': JCS_CMYK,
    'SEPARATED': JCS_CMYK,
    'YCCK': JCS_YCCK,
    'YCBCR': JCS_YCbCr,
    'RGBA': JCS_EXT_RGBA,
    'BGR': JCS_EXT_BGR,
    'BGRA': JCS_EXT_BGRA,
    'ARGB': JCS_EXT_ARGB,
    'ABGR': JCS_EXT_ABGR,
    'RGBX': JCS_EXT_RGBX,
    'BGRX': JCS_EXT_BGRX,
    'XBGR': JCS_EXT_XBGR,
    'XRGB': JCS_EXT_XRGB,
    # 'RGB565': JCS_RGB565,
    JCS_UNKNOWN: JCS_UNKNOWN,
    JCS_GRAYSCALE: JCS_GRAYSCALE,
    JCS_RGB: JCS_RGB,
    JCS_YCbCr: JCS_YCbCr,
    JCS_CMYK: JCS_CMYK,
    JCS_YCCK: JCS_YCCK,
    JCS_EXT_RGB: JCS_EXT_RGB,
    JCS_EXT_RGBX: JCS_EXT_RGBX,
    JCS_EXT_BGR: JCS_EXT_BGR,
    JCS_EXT_BGRX: JCS_EXT_BGRX,
    JCS_EXT_XBGR: JCS_EXT_XBGR,
    JCS_EXT_XRGB: JCS_EXT_XRGB,
    JCS_EXT_RGBA: JCS_EXT_RGBA,
    JCS_EXT_BGRA: JCS_EXT_BGRA,
    JCS_EXT_ABGR: JCS_EXT_ABGR,
    JCS_EXT_ARGB: JCS_EXT_ARGB,
    # JCS_RGB565: JCS_RGB565,
}


cdef J_COLOR_SPACE _jcs_colorspace(colorspace, bint strict=False):
    """Return JCS colorspace value from user input."""
    if isinstance(colorspace, str):
        colorspace = colorspace.upper()
    if strict and colorspace not in _JCS_COLORSPACE_MAP:
        raise ValueError(f'invalid {colorspace=!r}')
    return _JCS_COLORSPACE_MAP.get(colorspace, JCS_UNKNOWN)
