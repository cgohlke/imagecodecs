# imagecodecs/_jpegsof3.pyx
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

"""JPEGSOF3 codec for the imagecodecs package."""

include '_shared.pxi'

from jpegsof3 cimport *


class JPEGSOF3:
    """JPEGSOF3 decode-only array-bytes codec for lossless JPEG images.

    It decodes the lossless, nonhierarchical JPEG process, identified
    by the start of frame marker SOF3 (0xC3), with predictors 1 to 7
    and 2 to 16 bits per sample, as found in DICOM files.

    Implemented using modified `jpg_0xc3.cpp`_ from the dcm2niix library.

    Specified in ITU-T T.81 and ISO/IEC 10918-1.

    See also :py:class:`JPEG` and :py:class:`LJPEG`.

    """

    # http://www.w3.org/Graphics/JPEG/itu-t81.pdf

    available = True


class Jpegsof3Error(RuntimeError):
    """JPEGSOF3 codec exception."""

    def __init__(self, err):
        msg = {
            JPEGSOF3_INVALID_OUTPUT: 'output array is too small',
            JPEGSOF3_INVALID_SIGNATURE: 'JPEG signature 0xFFD8FF not found',
            JPEGSOF3_INVALID_HEADER_TAG: 'header tag must begin with 0xFF',
            JPEGSOF3_SEGMENT_GT_IMAGE: 'segment larger than image',
            JPEGSOF3_INVALID_ITU_T81: (
                'not a lossless (sequential) JPEG image (SoF must be 0xC3)'
            ),
            JPEGSOF3_INVALID_BIT_DEPTH: 'data must be 2..16 bit, 1..4 frames',
            JPEGSOF3_TABLE_CORRUPTED: 'Huffman table corrupted',
            JPEGSOF3_TABLE_SIZE_CORRUPTED: 'Huffman size array corrupted',
            JPEGSOF3_INVALID_RESTART_SEGMENTS: 'unsupported Restart Segments',
            JPEGSOF3_NO_TABLE: 'no Huffman tables',
            JPEGSOF3_INVALID_DIMENSIONS: 'image dimensions must be positive',
            JPEGSOF3_INVALID_POINT_TRANSFORM: (
                'point transform must be less than precision'
            ),
        }.get(err, f'unknown error {err!r}')
        msg = f'decode_jpegsof3 returned {msg!r}'
        super().__init__(msg)


def jpegsof3_version():
    """Return jpegsof3 library version."""
    return 'jpegsof3 ' + JPEGSOF3_VERSION.decode()


def jpegsof3_check(const uint8_t[::1] data not None, /):
    """Return whether data is JPEGSOF3 encoded image or None if unknown."""
    if (
        data.shape[0] <= 10
        or data[0] != 0xFF
        or data[1] != 0xD8
        or data[2] != 0xFF
    ):
        return False
    return None


def jpegsof3_encode(
    data,
    /,
    *,
    out=None,
):
    """Return JPEGSOF3 encoded image (not implemented).

    Parameters:
        data:
            Image to encode.
        out:
            Optional output buffer.

    Raises:
        NotImplementedError:
            Always.

    """
    raise NotImplementedError('jpegsof3_encode')


def jpegsof3_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded JPEGSOF3 image.

    Parameters:
        data:
            JPEGSOF3 encoded image.
        out:
            Optional output array.

    Returns:
        Decoded image, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        Jpegsof3Error:
            Decoding failed.

    Notes:
        The input data is copied internally because the decoder modifies the
        buffer in-place during unpadding. The caller's buffer is not modified.

        RGB images are returned as non-contiguous arrays as samples are
        decoded into separate frames first (RRGGBB).

    """
    cdef:
        numpy.ndarray src  # owned writable copy of input
        numpy.ndarray dst
        ssize_t srcsize
        ssize_t dstsize
        int dimX = 0
        int dimY = 0
        int bits = 0
        int frames = 0
        int ret = JPEGSOF3_OK

    if data is out:
        raise ValueError('cannot transform in-place')

    src = numpy.frombuffer(data, dtype=numpy.uint8).copy()
    srcsize = src.nbytes

    # read only the SOF header, returns before the unpadding step,
    # so src is unmodified and can be reused for the decode call below
    with nogil:
        ret = decode_jpegsof3(
            <unsigned char*>src.data,
            srcsize,
            NULL,
            0,
            &dimX,
            &dimY,
            &bits,
            &frames,
        )
    if ret != JPEGSOF3_OK:
        raise Jpegsof3Error(ret)
    if dimX < 1 or dimY < 1 or frames < 1 or bits < 1:
        raise Jpegsof3Error(JPEGSOF3_INVALID_DIMENSIONS)

    if frames > 1:
        shape = frames, dimY, dimX
    else:
        shape = dimY, dimX

    if bits > 8:
        dtype = numpy.uint16
    else:
        dtype = numpy.uint8

    out = _create_array(out, shape, dtype)
    dst = out
    dstsize = dst.nbytes

    with nogil:
        ret = decode_jpegsof3(
            <unsigned char*>src.data,
            srcsize,
            <unsigned char*>dst.data,
            dstsize,
            &dimX,
            &dimY,
            &bits,
            &frames,
        )
    if ret != JPEGSOF3_OK:
        raise Jpegsof3Error(ret)

    if frames > 1:
        out = numpy.moveaxis(out, 0, -1)

    return out
