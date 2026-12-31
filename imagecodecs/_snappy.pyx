# imagecodecs/_snappy.pyx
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

"""SNAPPY codec for the imagecodecs package."""

include '_shared.pxi'

from snappy cimport *


class SNAPPY:
    """SNAPPY fast lossless bytes-bytes compressor producing raw Snappy
    streams.

    SNAPPY raw streams start with the decoded size, followed by literals and
    copies. The Snappy framing format is not supported.

    Implemented using the `snappy`_ library.

    Specified in the Snappy compressed format description.

    See also :py:class:`LZ4` and :py:class:`LZF`.

    """

    available = True

    class COMPRESSION_LEVEL(enum.IntEnum):
        """SNAPPY codec compression levels."""

        DEFAULT = SNAPPY_MIN_COMPRESSION_LEVEL
        MIN = SNAPPY_MIN_COMPRESSION_LEVEL
        MAX = SNAPPY_MAX_COMPRESSION_LEVEL


class SnappyError(RuntimeError):
    """SNAPPY codec exception."""

    def __init__(self, func, err):
        msg = {
            SNAPPY_OK: 'SNAPPY_OK',
            SNAPPY_INVALID_INPUT: 'SNAPPY_INVALID_INPUT',
            SNAPPY_BUFFER_TOO_SMALL: 'SNAPPY_BUFFER_TOO_SMALL',
        }.get(err, f'unknown error {err!r}')
        msg = f'{func} returned {msg}'
        super().__init__(msg)


def snappy_version():
    """Return Snappy library version."""
    # SNAPPY_VERSION is defined in snappy-stubs-public.h C++ header only
    return 'snappy 1.3.1'


def snappy_check(const uint8_t[::1] data not None, /):
    """Return whether data is SNAPPY encoded or None if unknown."""
    cdef:
        snappy_status ret

    with nogil:
        ret = snappy_validate_compressed_buffer(
            <const char*>data._data, <size_t>data.shape[0]
        )
    return ret == SNAPPY_OK


def snappy_encode(
    data,
    /,
    level=None,
    *,
    out=None,
):
    """Return SNAPPY encoded data.

    Parameters:
        data:
            Data to encode.
        level:
            Compression level from minimum to maximum.
            Defaults to :py:attr:`~SNAPPY.COMPRESSION_LEVEL.MIN`.
        out:
            Optional output buffer.

    Returns:
        Encoded data, or ``out`` if provided.

    Raises:
        MemoryError:
            Buffer allocation failed.
        SnappyError:
            Encoding failed.

    """
    cdef:
        const uint8_t[::1] src = _readable_input(data, out)
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t srcsize = src.shape[0]
        ssize_t dstsize
        size_t output_length = snappy_max_compressed_length(<size_t>srcsize)
        int compression_level = _default_value(
            level,
            SNAPPY_MIN_COMPRESSION_LEVEL,
            SNAPPY_MIN_COMPRESSION_LEVEL,
            SNAPPY_MAX_COMPRESSION_LEVEL,
        )
        snappy_status ret = SNAPPY_OK
        char *buffer = NULL

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        # override any provided output size
        if dstsize < 0:
            dstsize = <ssize_t>output_length
        out = _create_output(outtype, dstsize)

    dst = out
    dstsize = dst.shape[0]

    with nogil:
        if <size_t>dstsize < output_length:
            # snappy_compress requires at least
            # (32+len(data)+len(data)/6) bytes
            buffer = <char*>malloc(output_length)
            if buffer == NULL:
                raise MemoryError('failed to allocate buffer')
            ret = snappy_compress_with_level(
                <const char*>src._data,
                <size_t>srcsize,
                compression_level,
                buffer,
                &output_length,
            )
            if ret == SNAPPY_OK:
                if <size_t>dstsize < output_length:
                    ret = SNAPPY_BUFFER_TOO_SMALL
                else:
                    memcpy(
                        <void*>dst._data, <const void*>buffer, output_length
                    )
            free(buffer)
        else:
            output_length = <size_t>dstsize
            ret = snappy_compress_with_level(
                <const char*>src._data,
                <size_t>srcsize,
                compression_level,
                <char*>dst._data,
                &output_length,
            )
        if ret != SNAPPY_OK:
            raise SnappyError('snappy_compress_with_level', ret)

    del dst
    return _return_output(out, dstsize, output_length, outgiven)


def snappy_decode(
    data,
    /,
    *,
    out=None,
):
    """Return decoded SNAPPY data.

    Parameters:
        data:
            Data to decode.
        out:
            Optional output buffer.

    Returns:
        Decoded data, or ``out`` if provided.

    Raises:
        ValueError:
            Attempt to transform in-place.
        SnappyError:
            Decoding failed.

    """
    cdef:
        const uint8_t[::1] src = data
        const uint8_t[::1] dst  # must be const to write to bytes
        ssize_t dstsize
        ssize_t srcsize = src.shape[0]
        size_t output_length, result
        snappy_status ret

    if data is out:
        raise ValueError('cannot transform in-place')

    out, dstsize, outgiven, outtype = _parse_output(out)

    if out is None:
        if dstsize < 0:
            with nogil:
                ret = snappy_uncompressed_length(
                    <const char*>src._data, <size_t>srcsize, &result
                )
            if ret != SNAPPY_OK:
                raise SnappyError('snappy_uncompressed_length', ret)
            dstsize = <ssize_t>result
        out = _create_output(outtype, dstsize)

    dst = _inplace_input(out) if outgiven else out
    dstsize = dst.shape[0]
    output_length = <size_t>dstsize

    with nogil:
        ret = snappy_uncompress(
            <const char*>src._data,
            <size_t>srcsize,
            <char*>dst._data,
            &output_length,
        )
    if ret != SNAPPY_OK:
        raise SnappyError('snappy_uncompress', ret)

    del dst
    return _return_output(out, dstsize, output_length, outgiven)


def snappy_info(const uint8_t[::1] data not None, /):
    """Return information about SNAPPY encoded data.

    Parameters:
        data:
            Encoded data.

    Returns:
        Decoded ``size``.

    """
    cdef:
        size_t result
        snappy_status ret

    with nogil:
        ret = snappy_uncompressed_length(
            <const char*>data._data, <size_t>data.shape[0], &result
        )
    if ret != SNAPPY_OK:
        raise SnappyError('snappy_uncompressed_length', ret)

    return {
        '_codec': 'snappy',
        'size': result,
    }
