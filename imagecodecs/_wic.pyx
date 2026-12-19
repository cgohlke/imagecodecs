# imagecodecs/_wic.pyx
# distutils: language = c
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True
# cython: nonecheck = False
# cython: freethreading_compatible = True

# Copyright (c) 2026-2027, Christoph Gohlke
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

"""WIC codec for the imagecodecs package."""

include '_shared.pxi'

from wic cimport *

import atexit


def _wic_factory_destroy():
    wic_factory_destroy()


cdef int32_t _wic_init_hr = wic_factory_init()
if _wic_init_hr != 0:
    import warnings

    warnings.warn(
        f'WIC factory init failed (HRESULT 0x{<uint32_t> _wic_init_hr:08X})',
        RuntimeWarning,
    )
else:
    atexit.register(_wic_factory_destroy)


class WIC:
    """WIC array-bytes codec for image formats supported by Windows.

    WIC (Windows Imaging Component) is available only on Windows.
    The supported formats depend on the installed WIC codecs and typically
    include BMP, GIF, ICO, JPEG, JPEG XR, PNG, TIFF, DDS, HEIF, and WebP
    for decoding.

    Implemented using the `wic.cpp`_ library.

    See also :py:class:`JPEGXR`.

    """

    available = _wic_init_hr == 0

    class FORMAT(enum.IntEnum):
        """WIC container format."""

        BMP = WIC_FORMAT_BMP
        PNG = WIC_FORMAT_PNG
        JPEG = WIC_FORMAT_JPEG
        TIFF = WIC_FORMAT_TIFF
        GIF = WIC_FORMAT_GIF
        WMP = WIC_FORMAT_WMP
        HEIF = WIC_FORMAT_HEIF
        WEBP = WIC_FORMAT_WEBP


class WicError(RuntimeError):
    """WIC codec exception."""


def wic_version():
    """Return WIC codec version."""
    cdef:
        const char *version = wic_version_string()

    if version == NULL:
        return 'wic n/a'
    return 'wic ' + version.decode('ascii')


def wic_check(const uint8_t[::1] data not None, /):
    """Return whether data is WIC-decodable, or None if unknown."""
    cdef:
        ssize_t srcsize = data.shape[0]
        int32_t ret

    if srcsize < 4:
        return False

    with nogil:
        ret = wic_check_impl(<const uint8_t*>data._data, <size_t>srcsize)

    if ret < 0:
        return None
    return ret > 0


def wic_encode(
    data,
    /,
    level=None,
    *,
    format=None,
    out=None,
):
    """Return WIC encoded image.

    Parameters:
        data:
            Image to encode.
            A uint8 or uint16 array with 1, 3, or 4 samples in the
            last dimension.
        level:
            Quality from 0 to 100 for formats that support it.
        format:
            Image file format to encode to.
        out:
            Optional output buffer.

    Returns:
        Encoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Data dtype, dimensions, or samples are invalid,
            quality is out of range, or output is too small.
        WicError:
            Encoding failed.

    """
    cdef:
        numpy.ndarray src = _array_input(data, out)
        const uint8_t[::1] outbuf  # must be const to write to bytes
        ssize_t outsize
        uint8_t *dst = NULL
        size_t dstsize = 0
        uint32_t width, height, components, bpc
        int32_t fmt = <int32_t>_enum_value(format, WIC.FORMAT, WIC.FORMAT.PNG)
        int32_t quality = -1
        int32_t hr

    # TODO: handle big-endian data
    if src.dtype == numpy.uint8:
        bpc = 8
    elif src.dtype == numpy.uint16:
        bpc = 16
    else:
        raise ValueError(
            f'invalid dtype={src.dtype}, expected uint8 or uint16'
        )

    if src.ndim == 2:
        height = <uint32_t>src.shape[0]
        width = <uint32_t>src.shape[1]
        components = 1
    elif src.ndim == 3:
        height = <uint32_t>src.shape[0]
        width = <uint32_t>src.shape[1]
        components = <uint32_t>src.shape[2]
    else:
        raise ValueError(f'invalid ndim={src.ndim}, expected 2 or 3')

    if components not in (1, 3, 4):
        raise ValueError(f'invalid {components=}, expected 1, 3, or 4')

    if level is not None:
        quality = <int32_t>int(level)
        if quality < 0 or quality > 100:
            raise ValueError(f'invalid {quality=}')

    try:
        with nogil:
            hr = wic_encode_impl(
                <uint8_t*>src.data,
                width,
                height,
                components,
                bpc,
                fmt,
                quality,
                &dst,
                &dstsize,
            )
        if hr != 0:
            raise WicError(
                f'wic_encode failed (HRESULT 0x{<uint32_t> hr:08X})'
            )
        out, outsize, outgiven, outtype = _parse_output(out)
        if out is None:
            if 0 <= outsize < <ssize_t>dstsize:
                raise ValueError(f'output too small {outsize} < {dstsize}')
            out = _create_output(outtype, <ssize_t>dstsize, <const char*>dst)
        else:
            outbuf = out
            outsize = outbuf.shape[0]
            if outsize < <ssize_t>dstsize:
                raise ValueError(f'output too small {outsize} < {dstsize}')
            memcpy(<void*>outbuf._data, <const void*>dst, dstsize)
            del outbuf
            out = _return_output(out, outsize, <ssize_t>dstsize, outgiven)
    finally:
        if dst != NULL:
            wic_encode_free(dst)

    return out


def wic_decode(
    data,
    /,
    index=0,
    *,
    out=None,
    bint _info=False,
):
    """Return decoded image from WIC-supported format.

    Parameters:
        data:
            Data to decode.
        index:
            Frame index of multi-frame images.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        IndexError:
            Frame index is out of range.
        WicError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        ssize_t srcsize = src.shape[0]
        wic_info_t info
        uint32_t width, height, components, bpc
        uint32_t frame_idx
        size_t dstsize
        int32_t hr
        numpy.ndarray dst

    if data is out:
        raise ValueError('cannot transform in-place')

    if not 0 <= index <= 0xFFFFFFFF:
        raise IndexError(f'frame {index=} out of range')
    frame_idx = <uint32_t>index

    with nogil:
        hr = wic_get_info(
            <const uint8_t*>src._data,
            <size_t>srcsize,
            frame_idx,
            &info,
        )

    if hr != 0:
        if 0 < info.frame_count <= frame_idx:
            raise IndexError(
                f'frame index={frame_idx} out of range '
                f'[0, {info.frame_count})'
            )
        raise WicError(f'wic_decode failed (HRESULT 0x{<uint32_t> hr:08X})')

    width = info.width
    height = info.height
    components = info.components
    bpc = info.bpc

    if bpc == 16:
        dtype = numpy.uint16
    else:
        dtype = numpy.uint8

    if components == 1:
        shape = height, width
    else:
        shape = height, width, components

    if _info:
        return {
            '_codec': 'wic',
            'shape': shape,
            'dtype': numpy.dtype(dtype),
            'frames': int(info.frame_count),
            'format': info.format.decode('ascii', errors='replace'),
            'pixelformat': info.pixelformat.decode('utf-8', errors='replace'),
            'bitspersample': int(info.bitspersample),
        }

    out = _create_array(out, shape, dtype)
    dst = out
    dstsize = <size_t>width * components * (bpc // 8) * height

    with nogil:
        hr = wic_copy_pixels(
            <const uint8_t*>src._data,
            <size_t>srcsize,
            frame_idx,
            <uint8_t*>dst.data,
            width * components * (bpc // 8),
            dstsize,
        )

    if hr != 0:
        raise WicError(f'wic_decode failed (HRESULT 0x{<uint32_t> hr:08X})')

    return out


def wic_info(
    data,
    /,
    index=0,
):
    """Return information about WIC image.

    Parameters:
        data:
            Encoded data.
        index:
            Frame index of multi-frame images.

    Returns:
        Image properties, including ``shape``, ``dtype``, ``frames``,
        ``format``, ``pixelformat``, and ``bitspersample``.

    """
    return wic_decode(data, index=index, _info=True)
