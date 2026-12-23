# imagecodecs/numcodecs.py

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

"""Numcodecs implemented using imagecodecs."""

from __future__ import annotations

__all__ = [
    'Aec',
    'Apng',
    'Avif',
    'B2nd',
    'Bfloat16',
    'Bitorder',
    'Bitshuffle',
    'Blosc',
    'Blosc2',
    'Bmp',
    'Brotli',
    'Byteshuffle',
    'Bz2',
    'Ccittfax3',
    'Ccittfax4',
    'Ccittrle',
    'Checksum',
    'Chunked',
    'Cms',
    'Dds',
    'Deflate',
    'Delta',
    'Dicomrle',
    'Eer',
    'Exr',
    'Float24',
    'Floatpred',
    'Gif',
    'Hcomp',
    'Heif',
    'Htj2k',
    'Isal',
    'Jpeg',
    'Jpeg2k',
    'Jpegli',
    'Jpegls',
    'Jpegxl',
    'Jpegxr',
    'Jpegxs',
    'Lerc',
    'Ljpeg',
    'Lz4',
    'Lz4f',
    'Lz4h5',
    'Lzf',
    'Lzfse',
    'Lzham',
    'Lzma',
    'Lzo',
    'Lzw',
    'Meshopt',
    'Openzl',
    'Packbits',
    'Packints',
    'Pcodec',
    'Pcx',
    'Pglz',
    'Pixarlog',
    'Png',
    'Qoi',
    'Quantize',
    'Rcomp',
    'Rgbe',
    'Snappy',
    'Sperr',
    'Spng',
    'Sz3',
    'Szip',
    'Tga',
    'Tiff',
    'Ultrahdr',
    'Wavpack',
    'Webp',
    'Wic',
    'Xor',
    'Zfp',
    'Zlib',
    'Zlibng',
    'Zopfli',
    'Zstd',
    'Zstd1',
    'register_codecs',
]

import base64
import contextlib
import enum
import logging
from typing import TYPE_CHECKING

import numpy
from numcodecs.abc import Codec
from numcodecs.registry import get_codec, register_codec

import imagecodecs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Literal, Self

    from numpy.typing import ArrayLike, DTypeLike, NDArray

    from .typing import ByteOrder


class Aec(Codec):  # type: ignore[misc]
    """AEC codec for numcodecs."""

    codec_id = 'imagecodecs_aec'

    def __init__(
        self,
        *,
        bitspersample: int | None = None,
        flags: int | None = None,
        blocksize: int | None = None,
        rsi: int | None = None,
    ) -> None:
        if not imagecodecs.AEC.available:
            msg = 'imagecodecs.AEC not available'
            raise ValueError(msg)

        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.flags = None if flags is None else int(flags)
        self.blocksize = None if blocksize is None else int(blocksize)
        self.rsi = None if rsi is None else int(rsi)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.aec_encode(
            buf,
            bitspersample=self.bitspersample,
            flags=self.flags,
            blocksize=self.blocksize,
            rsi=self.rsi,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.aec_decode(
            buf,
            bitspersample=self.bitspersample,
            flags=self.flags,
            blocksize=self.blocksize,
            rsi=self.rsi,
            out=_flat(out),
        )


class Apng(Codec):  # type: ignore[misc]
    """APNG codec for numcodecs."""

    codec_id = 'imagecodecs_apng'

    def __init__(
        self,
        *,
        level: int | None = None,
        strategy: imagecodecs.APNG.STRATEGY | int | str | None = None,
        filter: imagecodecs.APNG.FILTER | int | str | None = None,
        photometric: imagecodecs.APNG.COLOR_TYPE | int | str | None = None,
        delay: int | None = None,
        primaries: imagecodecs.APNG.COLOR_PRIMARIES | int | str | None = None,
        transfer: (
            imagecodecs.APNG.TRANSFER_CHARACTERISTICS | int | str | None
        ) = None,
        matrix: imagecodecs.APNG.MATRIX_COEFFICIENTS | int | str | None = None,
        iccprofile: bytes | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.APNG.available:
            msg = 'imagecodecs.APNG not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.strategy = _enum_name(strategy, imagecodecs.APNG.STRATEGY)
        self.filter = _enum_name(filter, imagecodecs.APNG.FILTER)
        self.photometric = _enum_name(photometric, imagecodecs.APNG.COLOR_TYPE)
        self.delay = None if delay is None else int(delay)
        self.primaries = _enum_name(
            primaries, imagecodecs.APNG.COLOR_PRIMARIES
        )
        self.transfer = _enum_name(
            transfer, imagecodecs.APNG.TRANSFER_CHARACTERISTICS
        )
        self.matrix = _enum_name(matrix, imagecodecs.APNG.MATRIX_COEFFICIENTS)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.apng_encode(
            buf,
            level=self.level,
            strategy=self.strategy,
            filter=self.filter,
            photometric=self.photometric,
            delay=self.delay,
            primaries=self.primaries,
            transfer=self.transfer,
            matrix=self.matrix,
            iccprofile=self.iccprofile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.apng_decode(buf, out=out)

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Avif(Codec):  # type: ignore[misc]
    """AVIF codec for numcodecs."""

    codec_id = 'imagecodecs_avif'

    def __init__(
        self,
        *,
        level: int | None = None,
        speed: int | None = None,
        tilelog2: tuple[int, int] | None = None,
        bitspersample: int | None = None,
        pixelformat: imagecodecs.AVIF.PIXEL_FORMAT | int | str | None = None,
        codec: imagecodecs.AVIF.CODEC_CHOICE | int | str | None = None,
        codec_decode: imagecodecs.AVIF.CODEC_CHOICE | int | str | None = None,
        primaries: imagecodecs.AVIF.COLOR_PRIMARIES | int | str | None = None,
        transfer: (
            imagecodecs.AVIF.TRANSFER_CHARACTERISTICS | int | str | None
        ) = None,
        matrix: imagecodecs.AVIF.MATRIX_COEFFICIENTS | int | str | None = None,
        iccprofile: bytes | None = None,
        numthreads: int | None = None,
        index: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.AVIF.available:
            msg = 'imagecodecs.AVIF not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.speed = None if speed is None else int(speed)
        self.tilelog2 = (
            None if tilelog2 is None else (int(tilelog2[0]), int(tilelog2[1]))
        )
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.pixelformat = _enum_name(
            pixelformat, imagecodecs.AVIF.PIXEL_FORMAT
        )
        self.codec = _enum_name(codec, imagecodecs.AVIF.CODEC_CHOICE)
        self.codec_decode = _enum_name(
            codec_decode, imagecodecs.AVIF.CODEC_CHOICE
        )
        self.primaries = _enum_name(
            primaries, imagecodecs.AVIF.COLOR_PRIMARIES
        )
        self.transfer = _enum_name(
            transfer, imagecodecs.AVIF.TRANSFER_CHARACTERISTICS
        )
        self.matrix = _enum_name(matrix, imagecodecs.AVIF.MATRIX_COEFFICIENTS)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.index = None if index is None else int(index)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.avif_encode(
            buf,
            level=self.level,
            speed=self.speed,
            tilelog2=self.tilelog2,
            bitspersample=self.bitspersample,
            pixelformat=self.pixelformat,
            codec=self.codec,
            primaries=self.primaries,
            transfer=self.transfer,
            matrix=self.matrix,
            iccprofile=self.iccprofile,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.avif_decode(
            buf,
            index=self.index,
            codec=self.codec_decode,
            numthreads=self.numthreads,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class B2nd(Codec):  # type: ignore[misc]
    """B2ND codec for numcodecs."""

    codec_id = 'imagecodecs_b2nd'

    def __init__(
        self,
        *,
        level: int | None = None,
        codec: imagecodecs.B2ND.CODEC | int | str | None = None,
        codec_meta: int | None = None,
        filters: Sequence[imagecodecs.B2ND.FILTER | int | str] | None = None,
        filters_meta: Sequence[int] | None = None,
        chunkshape: tuple[int, ...] | None = None,
        blockshape: tuple[int, ...] | None = None,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.B2ND.available:
            msg = 'imagecodecs.B2ND not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.codec = _enum_name(codec, imagecodecs.B2ND.CODEC)
        self.codec_meta = None if codec_meta is None else int(codec_meta)
        self.filters = _enum_names(filters, imagecodecs.B2ND.FILTER)
        self.filters_meta = _filters_meta(filters_meta)
        self.chunkshape = (
            None if chunkshape is None else tuple(int(i) for i in chunkshape)
        )
        self.blockshape = (
            None if blockshape is None else tuple(int(i) for i in blockshape)
        )
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        return imagecodecs.b2nd_encode(
            buf,
            level=self.level,
            codec=self.codec,
            codec_meta=self.codec_meta,
            filters=self.filters,
            filters_meta=self.filters_meta,
            chunkshape=self.chunkshape,
            blockshape=self.blockshape,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.b2nd_decode(
            buf, numthreads=self.numthreads, out=out
        )


class Bfloat16(Codec):  # type: ignore[misc]
    """Bfloat16 codec for numcodecs."""

    codec_id = 'imagecodecs_bfloat16'

    def __init__(
        self,
        *,
        byteorder: ByteOrder | None = None,
        rounding: imagecodecs.BFLOAT16.ROUND | int | str | None = None,
    ) -> None:
        if not imagecodecs.BFLOAT16.available:
            msg = 'imagecodecs.BFLOAT16 not available'
            raise ValueError(msg)

        self.byteorder = byteorder
        self.rounding = _enum_name(rounding, imagecodecs.BFLOAT16.ROUND)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        return imagecodecs.bfloat16_encode(
            buf, byteorder=self.byteorder, rounding=self.rounding
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.bfloat16_decode(
            buf, byteorder=self.byteorder, out=out
        )


class Bitorder(Codec):  # type: ignore[misc]
    """Bitorder codec for numcodecs."""

    codec_id = 'imagecodecs_bitorder'

    def __init__(self) -> None:
        if not imagecodecs.BITORDER.available:
            msg = 'imagecodecs.BITORDER not available'
            raise ValueError(msg)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.bitorder_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.bitorder_decode(buf, out=_flat(out))


class Bitshuffle(Codec):  # type: ignore[misc]
    """Bitshuffle codec for numcodecs."""

    codec_id = 'imagecodecs_bitshuffle'

    def __init__(
        self,
        *,
        itemsize: int = 1,
        blocksize: int = 0,
    ) -> None:
        if not imagecodecs.BITSHUFFLE.available:
            msg = 'imagecodecs.BITSHUFFLE not available'
            raise ValueError(msg)

        self.itemsize = int(itemsize)
        self.blocksize = int(blocksize)

    def encode(self, buf: Any) -> Any:
        ret = imagecodecs.bitshuffle_encode(
            buf, itemsize=self.itemsize, blocksize=self.blocksize
        )
        if isinstance(ret, numpy.ndarray):
            return ret.tobytes()
        return ret

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.bitshuffle_decode(
            buf,
            itemsize=self.itemsize,
            blocksize=self.blocksize,
            out=_flat(out),
        )


class Blosc(Codec):  # type: ignore[misc]
    """Blosc codec for numcodecs."""

    codec_id = 'imagecodecs_blosc'

    def __init__(
        self,
        *,
        level: int | None = None,
        compressor: imagecodecs.BLOSC.COMPRESSOR | int | str | None = None,
        shuffle: imagecodecs.BLOSC.SHUFFLE | int | str | None = None,
        typesize: int | None = None,
        blocksize: int | None = None,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.BLOSC.available:
            msg = 'imagecodecs.BLOSC not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.compressor = _enum_name(compressor, imagecodecs.BLOSC.COMPRESSOR)
        self.typesize = None if typesize is None else int(typesize)
        self.blocksize = None if blocksize is None else int(blocksize)
        self.shuffle = _enum_name(shuffle, imagecodecs.BLOSC.SHUFFLE)
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        return imagecodecs.blosc_encode(
            buf,
            level=self.level,
            compressor=self.compressor,
            typesize=self.typesize,
            blocksize=self.blocksize,
            shuffle=self.shuffle,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.blosc_decode(
            buf, numthreads=self.numthreads, out=_flat(out)
        )


class Blosc2(Codec):  # type: ignore[misc]
    """Blosc2 codec for numcodecs."""

    codec_id = 'imagecodecs_blosc2'

    def __init__(
        self,
        *,
        level: int | None = None,
        codec: imagecodecs.BLOSC2.CODEC | int | str | None = None,
        filters: Sequence[imagecodecs.BLOSC2.FILTER | int | str] | None = None,
        filters_meta: Sequence[int] | None = None,
        splitmode: imagecodecs.BLOSC2.SPLIT | int | str | None = None,
        typesize: int | None = None,
        blocksize: int | None = None,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.BLOSC2.available:
            msg = 'imagecodecs.BLOSC2 not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.codec = _enum_name(codec, imagecodecs.BLOSC2.CODEC)
        self.splitmode = _enum_name(splitmode, imagecodecs.BLOSC2.SPLIT)
        self.typesize = None if typesize is None else int(typesize)
        self.blocksize = None if blocksize is None else int(blocksize)
        self.filters = _enum_names(filters, imagecodecs.BLOSC2.FILTER)
        self.filters_meta = _filters_meta(filters_meta)
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        return imagecodecs.blosc2_encode(
            buf,
            level=self.level,
            codec=self.codec,
            filters=self.filters,
            filters_meta=self.filters_meta,
            splitmode=self.splitmode,
            typesize=self.typesize,
            blocksize=self.blocksize,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.blosc2_decode(
            buf, numthreads=self.numthreads, out=_flat(out)
        )


class Bmp(Codec):  # type: ignore[misc]
    """BMP codec for numcodecs."""

    codec_id = 'imagecodecs_bmp'

    def __init__(
        self,
        *,
        ppm: int | None = None,
        asrgb: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.BMP.available:
            msg = 'imagecodecs.BMP not available'
            raise ValueError(msg)

        self.ppm = None if ppm is None else int(ppm)
        self.asrgb = None if asrgb is None else bool(asrgb)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.bmp_encode(buf, ppm=self.ppm)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.bmp_decode(buf, asrgb=self.asrgb, out=out)


class Brotli(Codec):  # type: ignore[misc]
    """Brotli codec for numcodecs."""

    codec_id = 'imagecodecs_brotli'

    def __init__(
        self,
        *,
        level: int | None = None,
        mode: imagecodecs.BROTLI.MODE | int | str | None = None,
        lgwin: int | None = None,
    ) -> None:
        if not imagecodecs.BROTLI.available:
            msg = 'imagecodecs.BROTLI not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.mode = _enum_name(mode, imagecodecs.BROTLI.MODE)
        self.lgwin = lgwin

    def encode(self, buf: Any) -> Any:
        return imagecodecs.brotli_encode(
            buf, level=self.level, mode=self.mode, lgwin=self.lgwin
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.brotli_decode(buf, out=_flat(out))


class Byteshuffle(Codec):  # type: ignore[misc]
    """Byteshuffle codec for numcodecs."""

    codec_id = 'imagecodecs_byteshuffle'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        axis: int = -1,
        dist: int = 1,
        delta: bool = False,
        reorder: bool = False,
    ) -> None:
        if not imagecodecs.BYTESHUFFLE.available:
            msg = 'imagecodecs.BYTESHUFFLE not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.axis = int(axis)
        self.dist = int(dist)
        self.delta = bool(delta)
        self.reorder = bool(reorder)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        if buf.shape != self.shape:
            msg = f'{buf.shape=} does not match {self.shape=}'
            raise ValueError(msg)
        if buf.dtype != self.dtype:
            msg = f'{buf.dtype=} does not match {self.dtype=}'
            raise ValueError(msg)
        return imagecodecs.byteshuffle_encode(
            buf,
            axis=self.axis,
            dist=self.dist,
            delta=self.delta,
            reorder=self.reorder,
        ).tobytes()

    def decode(self, buf: Any, out: Any = None) -> Any:
        buf = numpy.frombuffer(buf, dtype=self.dtype).reshape(self.shape)
        return imagecodecs.byteshuffle_decode(
            buf,
            axis=self.axis,
            dist=self.dist,
            delta=self.delta,
            reorder=self.reorder,
            out=out,
        )


class Bz2(Codec):  # type: ignore[misc]
    """BZ2 codec for numcodecs."""

    codec_id = 'imagecodecs_bz2'

    def __init__(
        self,
        *,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.BZ2.available:
            msg = 'imagecodecs.BZ2 not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.bz2_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.bz2_decode(buf, out=_flat(out))


class Ccittfax3(Codec):  # type: ignore[misc]
    """CCITT Fax3 codec for numcodecs."""

    codec_id = 'imagecodecs_ccittfax3'

    def __init__(
        self,
        *,
        height: int = 0,
        width: int = 0,
        t4options: int = 0,
    ) -> None:
        if not imagecodecs.CCITTFAX3.available:
            msg = 'imagecodecs.CCITTFAX3 not available'
            raise ValueError(msg)

        self.height = int(height)
        self.width = int(width)
        self.t4options = int(t4options)

    def encode(self, buf: Any) -> Any:
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.ccittfax3_decode(
            buf,
            height=self.height,
            width=self.width,
            t4options=self.t4options,
            out=out,
        )


class Ccittfax4(Codec):  # type: ignore[misc]
    """CCITT Fax4 codec for numcodecs."""

    codec_id = 'imagecodecs_ccittfax4'

    def __init__(
        self,
        *,
        height: int = 0,
        width: int = 0,
    ) -> None:
        if not imagecodecs.CCITTFAX4.available:
            msg = 'imagecodecs.CCITTFAX4 not available'
            raise ValueError(msg)

        self.height = int(height)
        self.width = int(width)

    def encode(self, buf: Any) -> Any:
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.ccittfax4_decode(
            buf,
            height=self.height,
            width=self.width,
            out=out,
        )


class Ccittrle(Codec):  # type: ignore[misc]
    """CCITT RLE codec for numcodecs."""

    codec_id = 'imagecodecs_ccittrle'

    def __init__(
        self,
        *,
        height: int = 0,
        width: int = 0,
    ) -> None:
        if not imagecodecs.CCITTRLE.available:
            msg = 'imagecodecs.CCITTRLE not available'
            raise ValueError(msg)

        self.height = int(height)
        self.width = int(width)

    def encode(self, buf: Any) -> Any:
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.ccittrle_decode(
            buf,
            height=self.height,
            width=self.width,
            out=out,
        )


class Checksum(Codec):  # type: ignore[misc]
    """Checksum codec for numcodecs."""

    codec_id = 'imagecodecs_checksum'

    def __init__(
        self,
        *,
        kind: Literal['crc32', 'adler32', 'fletcher32', 'lookup3', 'h5crc'],
        value: int | None = None,
        prefix: bytes | None = None,
        prepend: bool | None = None,
        byteorder: Literal['<', '>', 'little', 'big'] = '<',
    ) -> None:
        match kind:
            case 'crc32':
                if imagecodecs.ZLIBNG.available:
                    self._checksum = imagecodecs.zlibng_crc32
                elif imagecodecs.DEFLATE.available:
                    self._checksum = imagecodecs.deflate_crc32
                elif imagecodecs.ZLIB.available:
                    self._checksum = imagecodecs.zlib_crc32
                else:
                    msg = 'imagecodecs.ZLIB not available'
                    raise ValueError(msg)
                if prepend is None:
                    prepend = True
            case 'adler32':
                if imagecodecs.ZLIBNG.available:
                    self._checksum = imagecodecs.zlibng_adler32
                elif imagecodecs.DEFLATE.available:
                    self._checksum = imagecodecs.deflate_adler32
                elif imagecodecs.ZLIB.available:
                    self._checksum = imagecodecs.zlib_adler32
                else:
                    msg = 'imagecodecs.ZLIB not available'
                    raise ValueError(msg)
                if prepend is None:
                    prepend = True
            case 'fletcher32':
                if not imagecodecs.H5CHECKSUM.available:
                    msg = 'imagecodecs.H5CHECKSUM not available'
                    raise ValueError(msg)
                self._checksum = imagecodecs.h5checksum_fletcher32
                if prepend is None:
                    prepend = False
            case 'lookup3':
                if not imagecodecs.H5CHECKSUM.available:
                    msg = 'imagecodecs.H5CHECKSUM not available'
                    raise ValueError(msg)
                self._checksum = imagecodecs.h5checksum_lookup3
                if prepend is None:
                    prepend = False
            case 'h5crc':
                if not imagecodecs.H5CHECKSUM.available:
                    msg = 'imagecodecs.H5CHECKSUM not available'
                    raise ValueError(msg)
                self._checksum = imagecodecs.h5checksum_crc
                if prepend is None:
                    prepend = False
            case _:
                msg = (  # type: ignore[unreachable]
                    f'checksum {kind=!r} not supported'
                )
                raise ValueError(msg)

        self.kind = kind
        self.value = value
        self.prefix = prefix
        self.prepend = bool(prepend)
        self.byteorder: Any = {
            '<': 'little',
            '>': 'big',
            'little': 'little',
            'big': 'big',
        }[byteorder]

    def encode(self, buf: Any) -> Any:
        buf = _contiguous(buf)
        if self.prefix is None:
            checksum = self._checksum(buf, self.value)
        else:
            checksum = self._checksum(self.prefix + buf, self.value)
        out = bytearray(len(buf) + 4)
        if self.prepend:
            out[:4] = checksum.to_bytes(4, self.byteorder)
            out[4:] = buf
        else:
            out[:-4] = buf
            out[-4:] = checksum.to_bytes(4, self.byteorder)
        return out

    def decode(self, buf: Any, out: Any = None) -> Any:
        out = _contiguous(buf)
        if len(out) < 4:
            msg = f'{self.kind} checksum data too short ({len(out)} bytes)'
            raise RuntimeError(msg)
        if self.prepend:
            expect = int.from_bytes(out[:4], self.byteorder)
            out = out[4:]
        else:
            expect = int.from_bytes(out[-4:], self.byteorder)
            out = out[:-4]
        if self.prefix is None:
            checksum = self._checksum(out, self.value)
        else:
            checksum = self._checksum(self.prefix + out, self.value)
        if checksum != expect:
            msg = (
                f'{self._checksum.__name__} checksum mismatch '
                f'{checksum} != {expect}'
            )
            raise RuntimeError(msg)
        return out

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.prefix is not None:
            config['prefix'] = base64.b64encode(self.prefix).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        prefix = config.get('prefix')
        if isinstance(prefix, str):
            config['prefix'] = base64.b64decode(prefix.encode())
        return cls(**config)


class Chunked(Codec):  # type: ignore[misc]
    """CHUNKED codec for numcodecs."""

    codec_id = 'imagecodecs_chunked'

    def __init__(
        self,
        *,
        level: int | None = None,
        codec: imagecodecs.CHUNKED.CODEC | int | str | None = None,
        chunksize: int | None = None,
        itemsize: int = 1,
        hilo: bool = False,
    ) -> None:
        if not imagecodecs.CHUNKED.available:
            msg = 'imagecodecs.CHUNKED not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.codec = _enum_name(codec, imagecodecs.CHUNKED.CODEC)
        self.chunksize = None if chunksize is None else int(chunksize)
        self.itemsize = int(itemsize)
        self.hilo = bool(hilo)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.chunked_encode(
            buf,
            level=self.level,
            codec=self.codec,
            chunksize=self.chunksize,
            itemsize=self.itemsize,
            hilo=self.hilo,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.chunked_decode(
            buf, itemsize=self.itemsize, out=_flat(out)
        )


class Cms(Codec):  # type: ignore[misc]
    """CMS codec for numcodecs."""

    codec_id = 'imagecodecs_cms'

    def __init__(
        self,
        *,
        profile: bytes | str,
        outprofile: bytes | str,
        colorspace: str | None = None,
        outcolorspace: str | None = None,
        planar: bool | None = None,
        outplanar: bool | None = None,
        intent: imagecodecs.CMS.INTENT | int | str | None = None,
        flags: int | None = None,
        shape: tuple[int, ...] | None = None,
        dtype: numpy.dtype | str | None = None,
    ) -> None:
        if not imagecodecs.CMS.available:
            msg = 'imagecodecs.CMS not available'
            raise ValueError(msg)

        if isinstance(profile, str):
            profile = imagecodecs.cms_profile(profile)  # type: ignore[arg-type]
        if isinstance(outprofile, str):
            outprofile = imagecodecs.cms_profile(outprofile)  # type: ignore[arg-type]

        self.profile = profile
        self.outprofile = outprofile
        self.colorspace = colorspace
        self.outcolorspace = outcolorspace
        self.planar = None if planar is None else bool(planar)
        self.outplanar = None if outplanar is None else bool(outplanar)
        self.intent = _enum_name(intent, imagecodecs.CMS.INTENT)
        self.flags = None if flags is None else int(flags)
        self.shape = None if shape is None else tuple(shape)
        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self._outshape: tuple[int, ...] | None = None

    def _reshape(self, buf: Any) -> NDArray[Any]:
        """Reshape flat buffer to chunk array if shape/dtype are set."""
        arr: NDArray[Any] = numpy.asarray(buf)
        if self.shape is not None and self.dtype is not None:
            arr = arr.view(numpy.dtype(self.dtype)).reshape(self.shape)
        return arr

    def _transform(self, data: Any, /) -> NDArray[Any]:
        return imagecodecs.cms_transform(
            data,
            self.profile,
            self.outprofile,
            colorspace=self.colorspace,
            outcolorspace=self.outcolorspace,
            planar=self.planar,
            outplanar=self.outplanar,
            intent=self.intent,
            flags=self.flags,
        )

    def encode(self, buf: Any) -> Any:
        return numpy.ascontiguousarray(self._transform(self._reshape(buf)))

    def decode(self, buf: Any, out: Any = None) -> Any:
        planar = self.planar
        if self.shape is not None and self.dtype is not None:
            # output array restores the original shape, layout, and dtype
            dtype = numpy.dtype(self.dtype)
            if self._outshape is None:
                self._outshape = self._transform(
                    numpy.zeros(self.shape, dtype)
                ).shape
            buf = numpy.frombuffer(_contiguous(buf), dtype).reshape(
                self._outshape
            )
            out = numpy.empty(self.shape, dtype)
        else:
            buf = numpy.asarray(buf)
            out = None
            if planar is None and self.outplanar is not None:
                # cms_transform defaults outplanar to the input layout
                planar = False
        return numpy.ascontiguousarray(
            imagecodecs.cms_transform(
                buf,
                self.outprofile,
                self.profile,
                colorspace=self.outcolorspace,
                outcolorspace=self.colorspace,
                planar=self.outplanar,
                outplanar=planar,
                intent=self.intent,
                flags=self.flags,
                out=out,
            )
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config = {'id': self.codec_id}
        for key in self.__dict__:
            if not key.startswith('_'):
                value = getattr(self, key)
                if value is not None and key in {'profile', 'outprofile'}:
                    value = base64.b64encode(value).decode()
                config[key] = value
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        for key in ('profile', 'outprofile'):
            value = config.get(key)
            if value is not None and isinstance(value, str):
                config[key] = base64.b64decode(value.encode())
        return cls(**config)


class Dds(Codec):  # type: ignore[misc]
    """DDS codec for numcodecs."""

    codec_id = 'imagecodecs_dds'

    def __init__(self, *, mipmap: int = 0) -> None:
        if not imagecodecs.DDS.available:
            msg = 'imagecodecs.DDS not available'
            raise ValueError(msg)
        self.mipmap = int(mipmap)

    def encode(self, buf: Any) -> Any:
        # buf = _image(buf, self.squeeze)
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.dds_decode(buf, mipmap=self.mipmap, out=out)


class Deflate(Codec):  # type: ignore[misc]
    """Deflate codec for numcodecs."""

    codec_id = 'imagecodecs_deflate'

    def __init__(
        self,
        *,
        level: int | None = None,
        raw: bool = False,
    ) -> None:
        if not imagecodecs.DEFLATE.available:
            msg = 'imagecodecs.DEFLATE not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.raw = bool(raw)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.deflate_encode(buf, level=self.level, raw=self.raw)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.deflate_decode(buf, out=_flat(out), raw=self.raw)


class Delta(Codec):  # type: ignore[misc]
    """Delta codec for numcodecs."""

    codec_id = 'imagecodecs_delta'

    def __init__(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        axis: int = -1,
        dist: int = 1,
    ) -> None:
        if not imagecodecs.DELTA.available:
            msg = 'imagecodecs.DELTA not available'
            raise ValueError(msg)

        self.shape = None if shape is None else tuple(shape)
        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self.axis = int(axis)
        self.dist = int(dist)

    def encode(self, buf: Any) -> Any:
        if self.shape is not None or self.dtype is not None:
            buf = numpy.asarray(buf)
            if self.shape is not None and buf.shape != self.shape:
                msg = f'{buf.shape=} does not match {self.shape=}'
                raise ValueError(msg)
            if self.dtype is not None and buf.dtype != self.dtype:
                msg = f'{buf.dtype=} does not match {self.dtype=}'
                raise ValueError(msg)
        return imagecodecs.delta_encode(
            buf, axis=self.axis, dist=self.dist
        ).tobytes()

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.shape is not None or self.dtype is not None:
            buf = numpy.frombuffer(buf, dtype=self.dtype)
            if self.shape is not None:
                buf = buf.reshape(self.shape)
        return imagecodecs.delta_decode(
            buf, axis=self.axis, dist=self.dist, out=out
        )


class Dicomrle(Codec):  # type: ignore[misc]
    """DICOM RLE codec for numcodecs."""

    codec_id = 'imagecodecs_dicomrle'

    def __init__(self, *, dtype: DTypeLike) -> None:
        if not imagecodecs.DICOMRLE.available:
            msg = 'imagecodecs.DICOMRLE not available'
            raise ValueError(msg)

        self.dtype = numpy.dtype(dtype).str  # TODO: preserve endianness

    def encode(self, buf: Any) -> Any:
        # buf = _image(buf, self.squeeze)
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.dicomrle_decode(buf, self.dtype, out=out)


class Eer(Codec):  # type: ignore[misc]
    """Electron Event Representation codec for numcodecs."""

    codec_id = 'imagecodecs_eer'

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        skipbits: int,
        horzbits: int,
        vertbits: int,
        superres: int = 0,
    ) -> None:
        if not imagecodecs.EER.available:
            msg = 'imagecodecs.EER not available'
            raise ValueError(msg)

        self.shape = (int(shape[0]), int(shape[1]))
        self.skipbits = int(skipbits)
        self.horzbits = int(horzbits)
        self.vertbits = int(vertbits)
        self.superres = int(superres)

    def encode(self, buf: Any) -> Any:
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.eer_decode(
            buf,
            self.shape,
            self.skipbits,
            self.horzbits,
            self.vertbits,
            superres=self.superres,
            out=out,
        )


class Exr(Codec):  # type: ignore[misc]
    """OpenEXR codec for numcodecs."""

    codec_id = 'imagecodecs_exr'

    def __init__(
        self,
        *,
        # encode
        level: float | None = None,
        compression: imagecodecs.EXR.COMPRESSION | int | str | None = None,
        colorinteropid: str | None = None,
        planar: bool | None = None,
        frames: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
        # decode
        index: int | None = None,
    ) -> None:
        if not imagecodecs.EXR.available:
            msg = 'imagecodecs.EXR not available'
            raise ValueError(msg)

        self.level = None if level is None else float(level)
        self.compression = _enum_name(compression, imagecodecs.EXR.COMPRESSION)
        self.colorinteropid = (
            None if colorinteropid is None else str(colorinteropid)
        )
        self.planar = None if planar is None else bool(planar)
        self.frames = None if frames is None else bool(frames)
        self.index = None if index is None else int(index)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.exr_encode(
            buf,
            level=self.level,
            compression=self.compression,
            colorinteropid=self.colorinteropid,
            planar=self.planar,
            frames=self.frames,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.exr_decode(
            buf,
            index=self.index,
            planar=self.planar,
            out=out,
        )


class Float24(Codec):  # type: ignore[misc]
    """Float24 codec for numcodecs."""

    codec_id = 'imagecodecs_float24'

    def __init__(
        self,
        *,
        byteorder: ByteOrder | None = None,
        rounding: imagecodecs.FLOAT24.ROUND | int | str | None = None,
    ) -> None:
        if not imagecodecs.FLOAT24.available:
            msg = 'imagecodecs.FLOAT24 not available'
            raise ValueError(msg)

        self.byteorder = byteorder
        self.rounding = _enum_name(rounding, imagecodecs.FLOAT24.ROUND)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        return imagecodecs.float24_encode(
            buf, byteorder=self.byteorder, rounding=self.rounding
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.float24_decode(
            buf, byteorder=self.byteorder, out=out
        )


class Floatpred(Codec):  # type: ignore[misc]
    """Floating Point Predictor codec for numcodecs."""

    codec_id = 'imagecodecs_floatpred'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        axis: int = -1,
        dist: int = 1,
    ) -> None:
        if not imagecodecs.FLOATPRED.available:
            msg = 'imagecodecs.FLOATPRED not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.axis = int(axis)
        self.dist = int(dist)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        if buf.shape != self.shape:
            msg = f'{buf.shape=} does not match {self.shape=}'
            raise ValueError(msg)
        if buf.dtype != self.dtype:
            msg = f'{buf.dtype=} does not match {self.dtype=}'
            raise ValueError(msg)
        return imagecodecs.floatpred_encode(
            buf, axis=self.axis, dist=self.dist
        ).tobytes()

    def decode(self, buf: Any, out: Any = None) -> Any:
        buf = numpy.frombuffer(buf, dtype=self.dtype).reshape(self.shape)
        return imagecodecs.floatpred_decode(
            buf, axis=self.axis, dist=self.dist, out=out
        )


class Gif(Codec):  # type: ignore[misc]
    """GIF codec for numcodecs."""

    codec_id = 'imagecodecs_gif'

    def __init__(
        self,
        *,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.GIF.available:
            msg = 'imagecodecs.GIF not available'
            raise ValueError(msg)

        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.gif_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.gif_decode(buf, asrgb=False, out=out)


class Heif(Codec):  # type: ignore[misc]
    """HEIF codec for numcodecs."""

    codec_id = 'imagecodecs_heif'

    def __init__(
        self,
        *,
        level: int | None = None,
        bitspersample: int | None = None,
        photometric: imagecodecs.HEIF.COLORSPACE | int | str | None = None,
        hasalpha: bool | None = None,
        compression: imagecodecs.HEIF.COMPRESSION | int | str | None = None,
        iccprofile: bytes | None = None,
        numthreads: int | None = None,
        index: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.HEIF.available:
            msg = 'imagecodecs.HEIF not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.photometric = _enum_name(photometric, imagecodecs.HEIF.COLORSPACE)
        self.hasalpha = None if hasalpha is None else bool(hasalpha)
        self.compression = _enum_name(
            compression, imagecodecs.HEIF.COMPRESSION
        )
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.index = None if index is None else int(index)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.heif_encode(
            buf,
            level=self.level,
            bitspersample=self.bitspersample,
            photometric=self.photometric,
            hasalpha=self.hasalpha,
            compression=self.compression,
            iccprofile=self.iccprofile,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.heif_decode(
            buf,
            index=self.index,
            photometric=self.photometric,
            numthreads=self.numthreads,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Htj2k(Codec):  # type: ignore[misc]
    """HTJ2K codec for numcodecs."""

    codec_id = 'imagecodecs_htj2k'

    def __init__(
        self,
        *,
        level: float | None = None,
        rgb: bool | None = None,
        planar: bool | None = None,
        bitspersample: int | None = None,
        tile: tuple[int, int] | None = None,
        resolutions: int | None = None,
        reversible: bool | None = None,
        tlm: bool | None = None,
        tilepart: imagecodecs.HTJ2K.TILEPART | int | str | None = None,
        block_size: tuple[int, int] | None = None,
        prog_order: str | None = None,
        profile: str | None = None,
        skipres: int | None = None,
        resilient: bool = False,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.HTJ2K.available:
            msg = 'imagecodecs.HTJ2K not available'
            raise ValueError(msg)

        self.level = None if level is None else float(level)
        self.rgb = None if rgb is None else bool(rgb)
        self.planar = None if planar is None else bool(planar)
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.tile = None if tile is None else (int(tile[0]), int(tile[1]))
        self.resolutions = None if resolutions is None else int(resolutions)
        self.reversible = None if reversible is None else bool(reversible)
        self.tlm = None if tlm is None else bool(tlm)
        self.tilepart = _enum_name(tilepart, imagecodecs.HTJ2K.TILEPART)
        self.block_size = (
            None
            if block_size is None
            else (int(block_size[0]), int(block_size[1]))
        )
        self.profile = None if profile is None else str(profile)
        self.prog_order = None if prog_order is None else str(prog_order)
        self.skipres = None if skipres is None else int(skipres)
        self.resilient = bool(resilient)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.htj2k_encode(
            buf,
            level=self.level,
            rgb=self.rgb,
            planar=self.planar,
            bitspersample=self.bitspersample,
            tile=self.tile,
            resolutions=self.resolutions,
            reversible=self.reversible,
            tlm=self.tlm,
            tilepart=self.tilepart,
            block_size=self.block_size,
            prog_order=self.prog_order,
            profile=self.profile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.htj2k_decode(
            buf,
            planar=self.planar,
            skipres=self.skipres,
            resilient=self.resilient,
            out=out,
        )


class Isal(Codec):  # type: ignore[misc]
    """ISAL codec for numcodecs."""

    codec_id = 'imagecodecs_isal'

    def __init__(
        self,
        *,
        level: int | None = None,
        raw: bool = False,
        gzip: bool = False,
    ) -> None:
        if not imagecodecs.ISAL.available:
            msg = 'imagecodecs.ISAL not available'
            raise ValueError(msg)
        if raw and gzip:
            msg = 'raw and gzip are mutually exclusive'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.raw = bool(raw)
        self.gzip = bool(gzip)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.isal_encode(
            buf, level=self.level, raw=self.raw, gzip=self.gzip
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.isal_decode(buf, raw=self.raw, out=_flat(out))


class Jpeg(Codec):  # type: ignore[misc]
    """JPEG codec for numcodecs."""

    codec_id = 'imagecodecs_jpeg'

    def __init__(
        self,
        *,
        level: int | None = None,
        bitspersample: int | None = None,
        tables: bytes | None = None,
        header: bytes | None = None,
        iccprofile: bytes | None = None,
        colorspace_data: imagecodecs.JPEG.CS | int | str | None = None,
        colorspace_jpeg: imagecodecs.JPEG.CS | int | str | None = None,
        subsampling: str | tuple[int, int] | None = None,
        optimize: bool | None = None,
        smoothing: bool | None = None,
        lossless: bool | None = None,
        predictor: int | None = None,
        fancyupsampling: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEG.available:
            msg = 'imagecodecs.JPEG not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.tables = tables
        self.header = header
        self.iccprofile = iccprofile
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )  # unused
        self.colorspace_data = _enum_name(colorspace_data, imagecodecs.JPEG.CS)
        self.colorspace_jpeg = _enum_name(colorspace_jpeg, imagecodecs.JPEG.CS)
        self.subsampling = subsampling
        self.optimize = None if optimize is None else bool(optimize)
        self.smoothing = None if smoothing is None else bool(smoothing)
        self.lossless = None if lossless is None else bool(lossless)
        self.predictor = None if predictor is None else int(predictor)
        self.fancyupsampling = (
            None if fancyupsampling is None else bool(fancyupsampling)
        )
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.jpeg_encode(
            buf,
            level=self.level,
            colorspace=self.colorspace_data,
            outcolorspace=self.colorspace_jpeg,
            subsampling=self.subsampling,
            optimize=self.optimize,
            smoothing=self.smoothing,
            lossless=self.lossless,
            predictor=self.predictor,
            iccprofile=self.iccprofile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.header is not None:
            buf = b''.join((self.header, buf, b'\xff\xd9'))
        return imagecodecs.jpeg_decode(
            buf,
            tables=self.tables,
            colorspace=self.colorspace_jpeg,
            outcolorspace=self.colorspace_data,
            fancyupsampling=self.fancyupsampling,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config = {'id': self.codec_id}
        for key in self.__dict__:
            if not key.startswith('_'):
                value = getattr(self, key)
                if value is not None and key in {
                    'header',
                    'tables',
                    'iccprofile',
                }:
                    value = base64.b64encode(value).decode()
                config[key] = value
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        for key in ('header', 'tables', 'iccprofile'):
            value = config.get(key)
            if value is not None and isinstance(value, str):
                config[key] = base64.b64decode(value.encode())
        return cls(**config)


class Jpeg2k(Codec):  # type: ignore[misc]
    """JPEG 2000 codec for numcodecs."""

    codec_id = 'imagecodecs_jpeg2k'

    def __init__(
        self,
        *,
        level: int | None = None,
        ratio: float | None = None,
        codecformat: imagecodecs.JPEG2K.CODEC | int | str | None = None,
        colorspace: imagecodecs.JPEG2K.CLRSPC | int | str | None = None,
        subsampling: str | tuple[int, int] | None = None,
        extrasample: imagecodecs.JPEG2K.EXTRA | int | str | None = None,
        planar: bool | None = None,
        tile: tuple[int, int] | None = None,
        bitspersample: int | None = None,
        resolutions: int | None = None,
        reversible: bool | None = None,
        mct: bool = True,
        iccprofile: bytes | None = None,
        skipres: int | None = None,
        keepcolorspace: bool | None = None,
        applyicc: bool | None = None,
        verbose: int | None = None,
        numthreads: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEG2K.available:
            msg = 'imagecodecs.JPEG2K not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.ratio = None if ratio is None else float(ratio)
        self.codecformat = _enum_name(codecformat, imagecodecs.JPEG2K.CODEC)
        self.colorspace = _enum_name(colorspace, imagecodecs.JPEG2K.CLRSPC)
        self.subsampling = (
            subsampling
            if subsampling is None or isinstance(subsampling, str)
            else (int(subsampling[0]), int(subsampling[1]))
        )
        self.extrasample = _enum_name(extrasample, imagecodecs.JPEG2K.EXTRA)
        self.planar = None if planar is None else bool(planar)
        self.tile = None if tile is None else (int(tile[0]), int(tile[1]))
        self.reversible = None if reversible is None else bool(reversible)
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.resolutions = None if resolutions is None else int(resolutions)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.mct = bool(mct)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.skipres = None if skipres is None else int(skipres)
        self.keepcolorspace = (
            None if keepcolorspace is None else bool(keepcolorspace)
        )
        self.applyicc = None if applyicc is None else bool(applyicc)
        self.verbose = None if verbose is None else int(verbose)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.jpeg2k_encode(
            buf,
            level=self.level,
            ratio=self.ratio,
            codecformat=self.codecformat,
            colorspace=self.colorspace,
            subsampling=self.subsampling,
            extrasample=self.extrasample,
            planar=self.planar,
            tile=self.tile,
            reversible=self.reversible,
            bitspersample=self.bitspersample,
            resolutions=self.resolutions,
            mct=self.mct,
            iccprofile=self.iccprofile,
            numthreads=self.numthreads,
            verbose=self.verbose,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.jpeg2k_decode(
            buf,
            planar=self.planar,
            skipres=self.skipres,
            keepcolorspace=self.keepcolorspace,
            applyicc=self.applyicc,
            verbose=self.verbose,
            numthreads=self.numthreads,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Jpegli(Codec):  # type: ignore[misc]
    """JPEGLI codec for numcodecs."""

    codec_id = 'imagecodecs_jpegli'

    def __init__(
        self,
        *,
        level: int | None = None,
        distance: float | None = None,
        tables: bytes | None = None,
        header: bytes | None = None,
        iccprofile: bytes | None = None,
        colorspace_data: imagecodecs.JPEGLI.CS | int | str | None = None,
        colorspace_jpeg: imagecodecs.JPEGLI.CS | int | str | None = None,
        subsampling: str | tuple[int, int] | None = None,
        optimize: bool | None = None,
        smoothing: int | None = None,
        progressive: bool | int | None = None,
        adaptive: bool | None = None,
        standardtables: bool | None = None,
        fancyupsampling: bool | None = None,
        dtype: DTypeLike | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEGLI.available:
            msg = 'imagecodecs.JPEGLI not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.distance = None if distance is None else float(distance)
        self.tables = tables
        self.header = header
        self.iccprofile = iccprofile
        self.colorspace_data = _enum_name(
            colorspace_data, imagecodecs.JPEGLI.CS
        )
        self.colorspace_jpeg = _enum_name(
            colorspace_jpeg, imagecodecs.JPEGLI.CS
        )
        self.subsampling = subsampling
        self.optimize = None if optimize is None else bool(optimize)
        self.smoothing = None if smoothing is None else int(smoothing)
        self.progressive = (
            None
            if progressive is None
            else (
                progressive
                if isinstance(progressive, bool)
                else int(progressive)
            )
        )
        self.adaptive = None if adaptive is None else bool(adaptive)
        self.standardtables = (
            None if standardtables is None else bool(standardtables)
        )
        self.fancyupsampling = (
            None if fancyupsampling is None else bool(fancyupsampling)
        )
        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.jpegli_encode(
            buf,
            level=self.level,
            distance=self.distance,
            colorspace=self.colorspace_data,
            outcolorspace=self.colorspace_jpeg,
            subsampling=self.subsampling,
            optimize=self.optimize,
            smoothing=self.smoothing,
            progressive=self.progressive,
            adaptive=self.adaptive,
            standardtables=self.standardtables,
            iccprofile=self.iccprofile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.header is not None:
            buf = b''.join((self.header, buf, b'\xff\xd9'))
        return imagecodecs.jpegli_decode(
            buf,
            tables=self.tables,
            colorspace=self.colorspace_jpeg,
            outcolorspace=self.colorspace_data,
            fancyupsampling=self.fancyupsampling,
            dtype=self.dtype,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config = {'id': self.codec_id}
        for key in self.__dict__:
            if not key.startswith('_'):
                value = getattr(self, key)
                if value is not None and key in {
                    'header',
                    'tables',
                    'iccprofile',
                }:
                    value = base64.b64encode(value).decode()
                config[key] = value
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        for key in ('header', 'tables', 'iccprofile'):
            value = config.get(key)
            if value is not None and isinstance(value, str):
                config[key] = base64.b64decode(value.encode())
        return cls(**config)


class Jpegls(Codec):  # type: ignore[misc]
    """JPEG LS codec for numcodecs."""

    codec_id = 'imagecodecs_jpegls'

    def __init__(
        self,
        *,
        level: int | None = None,
        bitspersample: int | None = None,
        planar: bool | None = None,
        transformation: (
            imagecodecs.JPEGLS.COLOR_TRANSFORMATION | int | str | None
        ) = None,
        spiff: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEGLS.available:
            msg = 'imagecodecs.JPEGLS not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.planar = None if planar is None else bool(planar)
        self.transformation = _enum_name(
            transformation, imagecodecs.JPEGLS.COLOR_TRANSFORMATION
        )
        self.spiff = None if spiff is None else bool(spiff)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.jpegls_encode(
            buf,
            level=self.level,
            bitspersample=self.bitspersample,
            planar=self.planar,
            transformation=self.transformation,
            spiff=self.spiff,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.jpegls_decode(buf, planar=self.planar, out=out)


class Jpegxl(Codec):  # type: ignore[misc]
    """JPEG XL codec for numcodecs."""

    codec_id = 'imagecodecs_jpegxl'

    def __init__(
        self,
        *,
        # encode
        level: int | None = None,
        effort: int | None = None,
        distance: float | None = None,
        extradistance: float | None = None,
        lossless: bool | None = None,
        decodingspeed: int | None = None,
        photometric: imagecodecs.JPEGXL.COLOR_SPACE | int | str | None = None,
        hasalpha: bool | None = None,
        extrasample: imagecodecs.JPEGXL.EXTRA | int | str | None = None,
        bitspersample: int | None = None,
        planar: bool | None = None,
        frames: bool | None = None,
        primaries: imagecodecs.JPEGXL.PRIMARIES | int | str | None = None,
        transfer: (
            imagecodecs.JPEGXL.TRANSFER_FUNCTION | int | str | None
        ) = None,
        whitepoint: imagecodecs.JPEGXL.WHITE_POINT | int | str | None = None,
        gamma: float | None = None,
        iccprofile: bytes | None = None,
        perceptualheuristics: bool | None = None,
        usecontainer: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
        # decode
        index: int | None = None,
        keeporientation: bool | None = None,
        # both
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.JPEGXL.available:
            msg = 'imagecodecs.JPEGXL not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.effort = None if effort is None else int(effort)
        self.distance = None if distance is None else float(distance)
        self.extradistance = (
            None if extradistance is None else float(extradistance)
        )
        self.lossless = None if lossless is None else bool(lossless)
        self.decodingspeed = (
            None if decodingspeed is None else int(decodingspeed)
        )
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.photometric = _enum_name(
            photometric, imagecodecs.JPEGXL.COLOR_SPACE
        )
        self.hasalpha = None if hasalpha is None else bool(hasalpha)
        self.extrasample = _enum_name(extrasample, imagecodecs.JPEGXL.EXTRA)
        self.planar = None if planar is None else bool(planar)
        self.frames = None if frames is None else bool(frames)
        self.primaries = _enum_name(primaries, imagecodecs.JPEGXL.PRIMARIES)
        self.transfer = _enum_name(
            transfer, imagecodecs.JPEGXL.TRANSFER_FUNCTION
        )
        self.whitepoint = _enum_name(
            whitepoint, imagecodecs.JPEGXL.WHITE_POINT
        )
        self.gamma = None if gamma is None else float(gamma)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.perceptualheuristics = (
            None
            if perceptualheuristics is None
            else bool(perceptualheuristics)
        )
        self.usecontainer = (
            None if usecontainer is None else bool(usecontainer)
        )
        self.index = None if index is None else int(index)
        self.keeporientation = (
            None if keeporientation is None else bool(keeporientation)
        )
        self.numthreads = None if numthreads is None else int(numthreads)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.jpegxl_encode(
            buf,
            level=self.level,
            effort=self.effort,
            distance=self.distance,
            extradistance=self.extradistance,
            lossless=self.lossless,
            decodingspeed=self.decodingspeed,
            bitspersample=self.bitspersample,
            photometric=self.photometric,
            hasalpha=self.hasalpha,
            extrasample=self.extrasample,
            planar=self.planar,
            frames=self.frames,
            primaries=self.primaries,
            transfer=self.transfer,
            whitepoint=self.whitepoint,
            gamma=self.gamma,
            iccprofile=self.iccprofile,
            usecontainer=self.usecontainer,
            perceptualheuristics=self.perceptualheuristics,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.jpegxl_decode(
            buf,
            index=self.index,
            planar=self.planar,
            hasalpha=self.hasalpha,
            keeporientation=self.keeporientation,
            numthreads=self.numthreads,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Jpegxr(Codec):  # type: ignore[misc]
    """JPEG XR codec for numcodecs."""

    codec_id = 'imagecodecs_jpegxr'

    def __init__(
        self,
        *,
        level: float | None = None,
        photometric: imagecodecs.JPEGXR.PI | int | str | None = None,
        hasalpha: bool | None = None,
        resolution: tuple[float, float] | None = None,
        iccprofile: bytes | None = None,
        fp2int: bool = False,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEGXR.available:
            msg = 'imagecodecs.JPEGXR not available'
            raise ValueError(msg)

        self.level = None if level is None else float(level)
        self.photometric = _enum_name(photometric, imagecodecs.JPEGXR.PI)
        self.hasalpha = None if hasalpha is None else bool(hasalpha)
        self.resolution = (
            None
            if resolution is None
            else (float(resolution[0]), float(resolution[1]))
        )
        self.fp2int = bool(fp2int)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.jpegxr_encode(
            buf,
            level=self.level,
            photometric=self.photometric,
            hasalpha=self.hasalpha,
            resolution=self.resolution,
            iccprofile=self.iccprofile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.jpegxr_decode(buf, fp2int=self.fp2int, out=out)

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Jpegxs(Codec):  # type: ignore[misc]
    """JPEG XS codec for numcodecs."""

    codec_id = 'imagecodecs_jpegxs'

    def __init__(
        self,
        *,
        config: str | None = None,
        bitspersample: int | None = None,
        verbose: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.JPEGXS.available:
            msg = 'imagecodecs.JPEGXS not available'
            raise ValueError(msg)

        self.config = config
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.verbose = None if verbose is None else int(verbose)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.jpegxs_encode(
            buf,
            config=self.config,
            bitspersample=self.bitspersample,
            verbose=self.verbose,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.jpegxs_decode(buf, out=out)


class Lerc(Codec):  # type: ignore[misc]
    """LERC codec for numcodecs."""

    codec_id = 'imagecodecs_lerc'

    def __init__(
        self,
        *,
        level: float | None = None,
        # masks: ArrayLike | None = None,
        version: int | None = None,
        planar: bool | None = None,
        compression: Literal['zstd', 'deflate'] | None = None,
        compressionargs: dict[str, Any] | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.LERC.available:
            msg = 'imagecodecs.LERC not available'
            raise ValueError(msg)

        self.level = None if level is None else float(level)
        self.version = None if version is None else int(version)
        self.planar = None if planar is None else bool(planar)
        self.squeeze = squeeze
        self.compression = compression
        self.compressionargs = compressionargs
        # TODO: support mask?
        # self.mask = None

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze, planar=self.planar)
        return imagecodecs.lerc_encode(
            buf,
            level=self.level,
            version=self.version,
            planar=self.planar,
            compression=self.compression,
            compressionargs=self.compressionargs,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lerc_decode(buf, masks=False, out=out)


class Ljpeg(Codec):  # type: ignore[misc]
    """LJPEG codec for numcodecs."""

    codec_id = 'imagecodecs_ljpeg'

    def __init__(
        self,
        *,
        bitspersample: int | None = None,
        # delinearize: ArrayLike | None = None,
        # linearize: ArrayLike | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.LJPEG.available:
            msg = 'imagecodecs.LJPEG not available'
            raise ValueError(msg)

        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.ljpeg_encode(buf, bitspersample=self.bitspersample)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.ljpeg_decode(buf, out=out)


class Lz4(Codec):  # type: ignore[misc]
    """LZ4 codec for numcodecs."""

    codec_id = 'imagecodecs_lz4'

    def __init__(
        self,
        *,
        level: int | None = None,
        hc: bool = False,
        header: bool = False,
    ) -> None:
        if not imagecodecs.LZ4.available:
            msg = 'imagecodecs.LZ4 not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.hc = bool(hc)
        self.header = bool(header)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lz4_encode(
            buf, level=self.level, hc=self.hc, header=self.header
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lz4_decode(buf, header=self.header, out=_flat(out))


class Lz4f(Codec):  # type: ignore[misc]
    """LZ4F codec for numcodecs."""

    codec_id = 'imagecodecs_lz4f'

    def __init__(
        self,
        *,
        level: int | None = None,
        blocksizeid: int | None = None,
        blockchecksum: bool | None = None,
        contentchecksum: bool | None = None,
        contentsize: bool | None = None,
    ) -> None:
        if not imagecodecs.LZ4F.available:
            msg = 'imagecodecs.LZ4F not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.blocksizeid = None if blocksizeid is None else int(blocksizeid)
        self.contentchecksum = (
            None if contentchecksum is None else bool(contentchecksum)
        )
        self.blockchecksum = (
            None if blockchecksum is None else bool(blockchecksum)
        )
        self.contentsize = None if contentsize is None else bool(contentsize)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lz4f_encode(
            buf,
            level=self.level,
            blocksizeid=self.blocksizeid,
            blockchecksum=self.blockchecksum,
            contentchecksum=self.contentchecksum,
            contentsize=self.contentsize,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lz4f_decode(buf, out=_flat(out))


class Lz4h5(Codec):  # type: ignore[misc]
    """LZ4H5 codec for numcodecs."""

    codec_id = 'imagecodecs_lz4h5'

    def __init__(
        self,
        *,
        level: int | None = None,
        hc: bool = False,
        blocksize: int | None = None,
    ) -> None:
        if not imagecodecs.LZ4H5.available:
            msg = 'imagecodecs.LZ4H5 not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.hc = bool(hc)
        self.blocksize = None if blocksize is None else int(blocksize)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lz4h5_encode(
            buf, level=self.level, hc=self.hc, blocksize=self.blocksize
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lz4h5_decode(buf, out=_flat(out))


class Lzf(Codec):  # type: ignore[misc]
    """LZF codec for numcodecs."""

    codec_id = 'imagecodecs_lzf'

    def __init__(
        self,
        *,
        header: bool = True,
    ) -> None:
        if not imagecodecs.LZF.available:
            msg = 'imagecodecs.LZF not available'
            raise ValueError(msg)

        self.header = bool(header)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lzf_encode(buf, header=self.header)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzf_decode(buf, header=self.header, out=_flat(out))


class Lzfse(Codec):  # type: ignore[misc]
    """LZFSE codec for numcodecs."""

    codec_id = 'imagecodecs_lzfse'

    def __init__(self) -> None:
        if not imagecodecs.LZFSE.available:
            msg = 'imagecodecs.LZFSE not available'
            raise ValueError(msg)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lzfse_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzfse_decode(buf, out=_flat(out))


class Lzham(Codec):  # type: ignore[misc]
    """LZHAM codec for numcodecs."""

    codec_id = 'imagecodecs_lzham'

    def __init__(
        self,
        *,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.LZHAM.available:
            msg = 'imagecodecs.LZHAM not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lzham_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzham_decode(buf, out=_flat(out))


class Lzma(Codec):  # type: ignore[misc]
    """LZMA codec for numcodecs."""

    codec_id = 'imagecodecs_lzma'

    def __init__(
        self,
        *,
        level: int | None = None,
        check: imagecodecs.LZMA.CHECK | int | str | None = None,
    ) -> None:
        if not imagecodecs.LZMA.available:
            msg = 'imagecodecs.LZMA not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.check = _enum_name(check, imagecodecs.LZMA.CHECK)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lzma_encode(buf, level=self.level, check=self.check)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzma_decode(buf, out=_flat(out))


class Lzo(Codec):  # type: ignore[misc]
    """LZO codec for numcodecs."""

    codec_id = 'imagecodecs_lzo'

    def __init__(self, *, header: bool = False) -> None:
        if not imagecodecs.LZO.available:
            msg = 'imagecodecs.LZO not available'
            raise ValueError(msg)
        self.header = bool(header)

    def encode(self, buf: Any) -> Any:
        # return imagecodecs.lzo_encode(buf)
        raise NotImplementedError

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzo_decode(buf, header=self.header, out=_flat(out))


class Lzw(Codec):  # type: ignore[misc]
    """LZW codec for numcodecs."""

    codec_id = 'imagecodecs_lzw'

    def __init__(self) -> None:
        if not imagecodecs.LZW.available:
            msg = 'imagecodecs.LZW not available'
            raise ValueError(msg)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.lzw_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.lzw_decode(buf, out=_flat(out))


class Meshopt(Codec):  # type: ignore[misc]
    """Meshopt codec for numcodecs."""

    codec_id = 'imagecodecs_meshopt'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        items: int | None = None,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.MESHOPT.available:
            msg = 'imagecodecs.MESHOPT not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.items = None if items is None else int(items)
        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        if buf.shape != self.shape:
            msg = f'{buf.shape=} does not match {self.shape=}'
            raise ValueError(msg)
        if buf.dtype != self.dtype:
            msg = f'{buf.dtype=} does not match {self.dtype=}'
            raise ValueError(msg)
        return imagecodecs.meshopt_encode(
            buf, level=self.level, items=self.items
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.meshopt_decode(
            buf,
            shape=self.shape,
            dtype=self.dtype,
            items=self.items,
            out=out,
        )


class Openzl(Codec):  # type: ignore[misc]
    """OpenZL codec for numcodecs."""

    codec_id = 'imagecodecs_openzl'

    def __init__(
        self,
        *,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.OPENZL.available:
            msg = 'imagecodecs.OPENZL not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.openzl_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.openzl_decode(buf, out=_flat(out))


class Packbits(Codec):  # type: ignore[misc]
    """PackBits codec for numcodecs."""

    codec_id = 'imagecodecs_packbits'

    def __init__(self) -> None:
        if not imagecodecs.PACKBITS.available:
            msg = 'imagecodecs.PACKBITS not available'
            raise ValueError(msg)

    def encode(self, buf: Any) -> Any:
        if not isinstance(buf, bytes | bytearray):
            buf = numpy.asarray(buf)
        return imagecodecs.packbits_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.packbits_decode(buf, out=_flat(out))


class Packints(Codec):  # type: ignore[misc]
    """Packed integer codec for numcodecs."""

    codec_id = 'imagecodecs_packints'

    def __init__(
        self,
        *,
        dtype: DTypeLike,
        bitspersample: int,
        bitorder: Literal['>', '<'] | None = None,
        runlen: int = 0,
    ) -> None:
        if not imagecodecs.PACKINTS.available:
            msg = 'imagecodecs.PACKINTS not available'
            raise ValueError(msg)

        self.dtype = numpy.dtype(dtype).str
        self.bitspersample = int(bitspersample)
        self.bitorder = bitorder
        self.runlen = int(runlen)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        if buf.dtype != self.dtype:
            msg = f'{buf.dtype=} does not match {self.dtype=}'
            raise ValueError(msg)
        return imagecodecs.packints_encode(
            buf,
            self.bitspersample,
            bitorder=self.bitorder,
            runlen=self.runlen,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.packints_decode(
            buf,
            self.dtype,
            self.bitspersample,
            bitorder=self.bitorder,
            runlen=self.runlen,
            out=out,
        )


class Pcodec(Codec):  # type: ignore[misc]
    """Pcodec codec for numcodecs."""

    codec_id = 'imagecodecs_pcodec'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        level: int | None = None,
        pagesize: int | None = None,
    ) -> None:
        if not imagecodecs.PCODEC.available:
            msg = 'imagecodecs.PCODEC not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.level = None if level is None else int(level)
        self.pagesize = None if pagesize is None else int(pagesize)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.pcodec_encode(
            buf, level=self.level, pagesize=self.pagesize
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.pcodec_decode(
            buf, shape=self.shape, dtype=self.dtype, out=out
        )


class Pcx(Codec):  # type: ignore[misc]
    """PCX codec for numcodecs."""

    codec_id = 'imagecodecs_pcx'

    def __init__(
        self,
        *,
        index: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.PCX.available:
            msg = 'imagecodecs.PCX not available'
            raise ValueError(msg)

        self.index = None if index is None else int(index)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.pcx_encode(buf)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.pcx_decode(buf, index=self.index, out=out)


class Pglz(Codec):  # type: ignore[misc]
    """PGLZ codec for numcodecs."""

    codec_id = 'imagecodecs_pglz'

    def __init__(
        self,
        *,
        header: bool = True,
        strategy: str | tuple[int, int, int, int, int, int] | None = None,
        checkcomplete: bool | None = None,
    ) -> None:
        if not imagecodecs.PGLZ.available:
            msg = 'imagecodecs.PGLZ not available'
            raise ValueError(msg)

        self.header = bool(header)
        self.strategy = strategy
        self.checkcomplete = (
            None if checkcomplete is None else bool(checkcomplete)
        )

    def encode(self, buf: Any) -> Any:
        return imagecodecs.pglz_encode(
            buf, strategy=self.strategy, header=self.header
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.pglz_decode(
            buf,
            header=self.header,
            checkcomplete=self.checkcomplete,
            out=_flat(out),
        )


class Pixarlog(Codec):  # type: ignore[misc]
    """PixarLog codec for numcodecs."""

    codec_id = 'imagecodecs_pixarlog'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
        level: int | None = None,
        deflate: bool = True,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.PIXARLOG.available:
            msg = 'imagecodecs.PIXARLOG not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self.level = None if level is None else int(level)
        self.deflate = bool(deflate)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.pixarlog_encode(
            buf, level=self.level, deflate=self.deflate
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        shape = _squeeze_shape(self.shape, self.squeeze)
        return imagecodecs.pixarlog_decode(
            buf,
            shape=shape,
            dtype=self.dtype,
            deflate=self.deflate,
            out=out,
        )


class Plio(Codec):  # type: ignore[misc]
    """PLIO codec for numcodecs."""

    codec_id = 'imagecodecs_plio'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> None:
        if not imagecodecs.PLIO.available:
            msg = 'imagecodecs.PLIO not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = None if dtype is None else numpy.dtype(dtype).str

    def encode(self, buf: Any) -> Any:
        return imagecodecs.plio_encode(numpy.asarray(buf).ravel())

    def decode(self, buf: Any, out: Any = None) -> Any:
        npix = int(numpy.prod(self.shape))
        decoded = imagecodecs.plio_decode(buf, npix=npix)
        decoded = decoded.reshape(self.shape)
        if self.dtype is not None:
            decoded = decoded.astype(self.dtype)
        return decoded


class Png(Codec):  # type: ignore[misc]
    """PNG codec for numcodecs."""

    codec_id = 'imagecodecs_png'

    def __init__(
        self,
        *,
        level: int | None = None,
        strategy: imagecodecs.PNG.STRATEGY | int | str | None = None,
        filter: imagecodecs.PNG.FILTER | int | str | None = None,
        primaries: imagecodecs.PNG.COLOR_PRIMARIES | int | str | None = None,
        transfer: (
            imagecodecs.PNG.TRANSFER_CHARACTERISTICS | int | str | None
        ) = None,
        matrix: imagecodecs.PNG.MATRIX_COEFFICIENTS | int | str | None = None,
        iccprofile: bytes | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.PNG.available:
            msg = 'imagecodecs.PNG not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.strategy = _enum_name(strategy, imagecodecs.PNG.STRATEGY)
        self.filter = _enum_name(filter, imagecodecs.PNG.FILTER)
        self.primaries = _enum_name(primaries, imagecodecs.PNG.COLOR_PRIMARIES)
        self.transfer = _enum_name(
            transfer, imagecodecs.PNG.TRANSFER_CHARACTERISTICS
        )
        self.matrix = _enum_name(matrix, imagecodecs.PNG.MATRIX_COEFFICIENTS)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.png_encode(
            buf,
            level=self.level,
            strategy=self.strategy,
            filter=self.filter,
            primaries=self.primaries,
            transfer=self.transfer,
            matrix=self.matrix,
            iccprofile=self.iccprofile,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.png_decode(buf, out=out)

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Qoi(Codec):  # type: ignore[misc]
    """QOI codec for numcodecs."""

    codec_id = 'imagecodecs_qoi'

    def __init__(
        self,
        *,
        colorspace: imagecodecs.QOI.COLORSPACE | int | str | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.QOI.available:
            msg = 'imagecodecs.QOI not available'
            raise ValueError(msg)

        self.colorspace = _enum_name(colorspace, imagecodecs.QOI.COLORSPACE)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.qoi_encode(buf, colorspace=self.colorspace)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.qoi_decode(buf, out=out)


class Quantize(Codec):  # type: ignore[misc]
    """Quantize codec for numcodecs."""

    codec_id = 'imagecodecs_quantize'

    def __init__(
        self,
        *,
        mode: Literal['bitgroom', 'granularbr', 'gbr', 'bitround', 'scale'],
        nsd: int,  # number of significant digits
    ) -> None:
        if not imagecodecs.QUANTIZE.available:
            msg = 'imagecodecs.QUANTIZE not available'
            raise ValueError(msg)

        self.nsd = int(nsd)
        self.mode = mode

    def encode(self, buf: Any) -> Any:
        return imagecodecs.quantize_encode(buf, self.mode, self.nsd)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return buf
        # return imagecodecs.quantize_decode(buf, self.mode, self.nsd, out=out)


class Hcomp(Codec):  # type: ignore[misc]
    """HCOMP codec for numcodecs."""

    codec_id = 'imagecodecs_hcomp'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        level: int | None = None,
        smooth: int | None = None,
        safe32: bool | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.HCOMP.available:
            msg = 'imagecodecs.HCOMP not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.level = None if level is None else int(level)
        self.smooth = None if smooth is None else int(smooth)
        self.safe32 = None if safe32 is None else bool(safe32)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.hcomp_encode(
            buf, level=0 if self.level is None else self.level
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.hcomp_decode(
            buf,
            smooth=0 if self.smooth is None else self.smooth,
            safe32=self.safe32,
            out=out,
        )


class Rcomp(Codec):  # type: ignore[misc]
    """RCOMP codec for numcodecs."""

    codec_id = 'imagecodecs_rcomp'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike | None,
        nblock: int | None = None,
    ) -> None:
        if not imagecodecs.RCOMP.available:
            msg = 'imagecodecs.RCOMP not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.nblock = None if nblock is None else int(nblock)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.rcomp_encode(buf, nblock=self.nblock)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.rcomp_decode(
            buf,
            shape=self.shape,
            dtype=self.dtype,
            nblock=self.nblock,
            out=out,
        )


class Rgbe(Codec):  # type: ignore[misc]
    """RGBE codec for numcodecs."""

    codec_id = 'imagecodecs_rgbe'

    def __init__(
        self,
        *,
        header: bool | None = None,
        rle: bool | None = None,
        shape: tuple[int, ...] | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.RGBE.available:
            msg = 'imagecodecs.RGBE not available'
            raise ValueError(msg)

        if not header and shape is None:
            msg = 'must specify data shape if no header'
            raise ValueError(msg)
        if shape and shape[-1] != 3:
            msg = 'invalid shape'
            raise ValueError(msg)

        self.header = bool(header)
        self.rle = None if rle is None else bool(rle)
        self.shape = None if shape is None else tuple(shape)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.rgbe_encode(buf, header=self.header, rle=self.rle)

    def decode(self, buf: Any, out: Any = None) -> Any:
        if out is None and not self.header:
            out = numpy.empty(self.shape, numpy.float32)
        return imagecodecs.rgbe_decode(
            buf, header=self.header, rle=self.rle, out=out
        )


class Snappy(Codec):  # type: ignore[misc]
    """Snappy codec for numcodecs."""

    codec_id = 'imagecodecs_snappy'

    def __init__(self, *, level: int | None = None) -> None:
        if not imagecodecs.SNAPPY.available:
            msg = 'imagecodecs.SNAPPY not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.snappy_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.snappy_decode(buf, out=_flat(out))


class Sperr(Codec):  # type: ignore[misc]
    """SPERR codec for numcodecs."""

    codec_id = 'imagecodecs_sperr'

    def __init__(
        self,
        *,
        level: float,
        mode: Literal['bpp', 'psnr', 'pwe'],
        dtype: DTypeLike | None = None,
        shape: tuple[int, ...] | None = None,
        chunks: tuple[int, int, int] | None = None,
        header: bool = True,
        numthreads: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.SPERR.available:
            msg = 'imagecodecs.SPERR not available'
            raise ValueError(msg)

        if header:
            self.shape = None
            self.dtype = None
        elif shape is None or dtype is None:
            msg = 'invalid shape or dtype'
            raise ValueError(msg)
        else:
            self.shape = tuple(shape)
            self.dtype = numpy.dtype(dtype).str
        self.mode = mode
        self.level = float(level)
        self.chunks = (
            None
            if chunks is None
            else (int(chunks[0]), int(chunks[1]), int(chunks[2]))
        )
        self.header = bool(header)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        if not self.header:
            if buf.shape != self.shape:
                msg = f'{buf.shape=} does not match {self.shape=}'
                raise ValueError(msg)
            if buf.dtype != self.dtype:
                msg = f'{buf.dtype=} does not match {self.dtype=}'
                raise ValueError(msg)
        return imagecodecs.sperr_encode(
            buf,
            level=self.level,
            mode=self.mode,
            chunks=self.chunks,
            header=self.header,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.header:
            return imagecodecs.sperr_decode(buf, out=out)
        return imagecodecs.sperr_decode(
            buf,
            shape=self.shape,
            dtype=numpy.dtype(self.dtype),
            header=self.header,
            numthreads=self.numthreads,
            out=out,
        )


class Spng(Codec):  # type: ignore[misc]
    """SPNG codec for numcodecs."""

    codec_id = 'imagecodecs_spng'

    def __init__(
        self,
        *,
        level: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.SPNG.available:
            msg = 'imagecodecs.SPNG not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.spng_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.spng_decode(buf, out=out)


class Sz3(Codec):  # type: ignore[misc]
    """SZ3 codec for numcodecs."""

    codec_id = 'imagecodecs_sz3'

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        mode: Literal['abs', 'rel', 'abs_or_rel', 'abs_and_rel'] | None = None,
        abs: float | None = None,
        rel: float | None = None,
    ) -> None:
        if not imagecodecs.SZ3.available:
            msg = 'imagecodecs.SZ3 not available'
            raise ValueError(msg)

        self.shape = tuple(shape)
        self.dtype = numpy.dtype(dtype).str
        self.mode = 'abs' if mode is None else mode
        self.abs = 0.0 if abs is None else float(abs)
        self.rel = 0.0 if rel is None else float(rel)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.sz3_encode(
            buf, mode=self.mode, abs=self.abs, rel=self.rel
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.sz3_decode(
            buf, shape=self.shape, dtype=self.dtype, out=out
        )


class Szip(Codec):  # type: ignore[misc]
    """SZIP codec for numcodecs."""

    codec_id = 'imagecodecs_szip'

    def __init__(
        self,
        options_mask: int,
        pixels_per_block: int,
        bits_per_pixel: int,
        pixels_per_scanline: int,
        *,
        header: bool = True,
    ) -> None:
        if not imagecodecs.SZIP.available:
            msg = 'imagecodecs.SZIP not available'
            raise ValueError(msg)

        self.options_mask = int(options_mask)
        self.pixels_per_block = int(pixels_per_block)
        self.bits_per_pixel = int(bits_per_pixel)
        self.pixels_per_scanline = int(pixels_per_scanline)
        self.header = bool(header)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.szip_encode(
            buf,
            options_mask=self.options_mask,
            pixels_per_block=self.pixels_per_block,
            bits_per_pixel=self.bits_per_pixel,
            pixels_per_scanline=self.pixels_per_scanline,
            header=self.header,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.szip_decode(
            buf,
            options_mask=self.options_mask,
            pixels_per_block=self.pixels_per_block,
            bits_per_pixel=self.bits_per_pixel,
            pixels_per_scanline=self.pixels_per_scanline,
            header=self.header,
            out=_flat(out),
        )


class Tga(Codec):  # type: ignore[misc]
    """TGA codec for numcodecs."""

    codec_id = 'imagecodecs_tga'

    def __init__(
        self,
        *,
        rle: bool = False,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.TGA.available:
            msg = 'imagecodecs.TGA not available'
            raise ValueError(msg)

        self.rle = bool(rle)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.tga_encode(buf, rle=self.rle)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.tga_decode(buf, out=out)


class Tiff(Codec):  # type: ignore[misc]
    """TIFF codec for numcodecs."""

    codec_id = 'imagecodecs_tiff'

    def __init__(
        self,
        *,
        # decode
        index: int | None = None,
        asrgb: bool = False,
        # encode
        bigtiff: bool | None = None,
        byteorder: imagecodecs.TIFF.ENDIAN | int | str | None = None,
        subfiletype: imagecodecs.TIFF.FILETYPE | int | str | None = None,
        photometric: imagecodecs.TIFF.PHOTOMETRIC | int | str | None = None,
        planarconfig: imagecodecs.TIFF.PLANARCONFIG | int | str | None = None,
        extrasample: imagecodecs.TIFF.EXTRASAMPLE | int | str | None = None,
        tile: tuple[int, int] | None = None,
        rowsperstrip: int | None = None,
        bitspersample: int | None = None,
        compression: imagecodecs.TIFF.COMPRESSION | int | str | None = None,
        subcodec: imagecodecs.TIFF.SUBCODEC | int | str | None = None,
        level: float | None = None,
        predictor: bool | imagecodecs.TIFF.PREDICTOR | int | str | None = None,
        colormap: ArrayLike | None = None,
        iccprofile: bytes | None = None,
        description: str | None = None,
        datetime: str | None = None,
        resolution: tuple[float, float] | None = None,
        resolutionunit: imagecodecs.TIFF.RESUNIT | int | str | None = None,
        software: str | None = None,
        verbose: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.TIFF.available:
            msg = 'imagecodecs.TIFF not available'
            raise ValueError(msg)

        self.bigtiff = None if bigtiff is None else bool(bigtiff)
        self.byteorder = _enum_name(byteorder, imagecodecs.TIFF.ENDIAN)
        self.subfiletype = _enum_name(subfiletype, imagecodecs.TIFF.FILETYPE)
        self.photometric = _enum_name(
            photometric, imagecodecs.TIFF.PHOTOMETRIC
        )
        self.planarconfig = _enum_name(
            planarconfig, imagecodecs.TIFF.PLANARCONFIG
        )
        self.extrasample = _enum_name(
            extrasample, imagecodecs.TIFF.EXTRASAMPLE
        )
        self.tile = None if tile is None else (int(tile[0]), int(tile[1]))
        self.rowsperstrip = None if rowsperstrip is None else int(rowsperstrip)
        self.bitspersample = (
            None if bitspersample is None else int(bitspersample)
        )
        self.compression = _enum_name(
            compression, imagecodecs.TIFF.COMPRESSION
        )
        self.subcodec = _enum_name(subcodec, imagecodecs.TIFF.SUBCODEC)
        if level is None:
            self.level = None
        else:
            self.level = int(level) if level == int(level) else float(level)
        self.predictor = (
            predictor
            if isinstance(predictor, bool)
            else _enum_name(predictor, imagecodecs.TIFF.PREDICTOR)
        )
        self.colormap = (
            None
            if colormap is None
            else numpy.ascontiguousarray(colormap, dtype=numpy.uint16)
        )
        self.iccprofile = iccprofile
        self.resolution = (
            None
            if resolution is None
            else (float(resolution[0]), float(resolution[1]))
        )
        self.resolutionunit = _enum_name(
            resolutionunit, imagecodecs.TIFF.RESUNIT
        )
        self.description = description
        self.datetime = datetime
        self.software = software

        self.index = None if index is None else int(index)
        self.asrgb = bool(asrgb)
        self.verbose = None if verbose is None else int(verbose)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(
            buf,
            self.squeeze,
            planar=str(self.planarconfig).upper() == 'SEPARATE',
        )
        return imagecodecs.tiff_encode(
            buf,
            level=self.level,
            bigtiff=self.bigtiff,
            byteorder=self.byteorder,
            subfiletype=self.subfiletype,
            photometric=self.photometric,
            planarconfig=self.planarconfig,
            extrasample=self.extrasample,
            tile=self.tile,
            rowsperstrip=self.rowsperstrip,
            bitspersample=self.bitspersample,
            compression=self.compression,
            subcodec=self.subcodec,
            predictor=self.predictor,
            colormap=self.colormap,
            iccprofile=self.iccprofile,
            resolution=self.resolution,
            resolutionunit=self.resolutionunit,
            description=self.description,
            datetime=self.datetime,
            software=self.software,
            verbose=self.verbose,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.tiff_decode(
            buf,
            index=self.index,
            asrgb=self.asrgb,
            verbose=self.verbose,
            out=out,
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        if self.colormap is not None:
            config['colormap'] = self.colormap.tolist()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Ultrahdr(Codec):  # type: ignore[misc]
    """Ultra HDR codec for numcodecs."""

    codec_id = 'imagecodecs_ultrahdr'

    def __init__(
        self,
        *,
        # encode
        level: int | None = None,
        scale: int | None = None,
        gamut: imagecodecs.ULTRAHDR.CG | int | str | None = None,
        crange: imagecodecs.ULTRAHDR.CR | int | str | None = None,
        transfer: imagecodecs.ULTRAHDR.CT | int | str | None = None,
        nits: float | None = None,
        boostmin: float | None = None,
        boostmax: float | None = None,
        usage: imagecodecs.ULTRAHDR.USAGE | int | str | None = None,
        codec: imagecodecs.ULTRAHDR.CODEC | int | str | None = None,
        gainmap_gamma: float | None = None,
        gainmap_level: int | None = None,
        multichannel: bool | None = None,
        # decode
        dtype: DTypeLike | None = None,
        boost: float | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.ULTRAHDR.available:
            msg = 'imagecodecs.ULTRAHDR not available'
            raise ValueError(msg)

        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self.level = None if level is None else int(level)
        self.scale = None if scale is None else int(scale)
        self.gamut = _enum_name(gamut, imagecodecs.ULTRAHDR.CG)
        self.crange = _enum_name(crange, imagecodecs.ULTRAHDR.CR)
        self.transfer = _enum_name(transfer, imagecodecs.ULTRAHDR.CT)
        self.nits = None if nits is None else float(nits)
        self.boostmin = None if boostmin is None else float(boostmin)
        self.boostmax = None if boostmax is None else float(boostmax)
        self.usage = _enum_name(usage, imagecodecs.ULTRAHDR.USAGE)
        self.codec = _enum_name(codec, imagecodecs.ULTRAHDR.CODEC)
        self.gainmap_gamma = (
            None if gainmap_gamma is None else float(gainmap_gamma)
        )
        self.gainmap_level = (
            None if gainmap_level is None else int(gainmap_level)
        )
        self.multichannel = (
            None if multichannel is None else bool(multichannel)
        )
        self.boost = None if boost is None else float(boost)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        if self.dtype is not None and buf.dtype != self.dtype:
            msg = f'{buf.dtype=} != {self.dtype}'
            raise ValueError(msg)

        return imagecodecs.ultrahdr_encode(
            buf,
            scale=self.scale,
            level=self.level,
            gamut=self.gamut,
            crange=self.crange,
            transfer=self.transfer,
            nits=self.nits,
            boostmin=self.boostmin,
            boostmax=self.boostmax,
            usage=self.usage,
            codec=self.codec,
            gainmap_gamma=self.gainmap_gamma,
            gainmap_level=self.gainmap_level,
            multichannel=self.multichannel,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.ultrahdr_decode(
            buf,
            dtype=self.dtype,
            transfer=self.transfer,
            boost=self.boost,
            out=out,
        )


class Webp(Codec):  # type: ignore[misc]
    """WebP codec for numcodecs."""

    codec_id = 'imagecodecs_webp'

    def __init__(
        self,
        *,
        level: float | None = None,
        lossless: bool | None = None,
        method: int | None = None,
        index: int | None = None,
        hasalpha: bool | None = None,
        delay: int | None = None,
        iccprofile: bytes | None = None,
        numthreads: int | None = None,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.WEBP.available:
            msg = 'imagecodecs.WEBP not available'
            raise ValueError(msg)

        self.level = None if level is None else float(level)
        self.hasalpha = None if hasalpha is None else bool(hasalpha)
        self.method = None if method is None else int(method)
        self.index = None if index is None else int(index)
        self.lossless = None if lossless is None else bool(lossless)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.delay = None if delay is None else int(delay)
        self.iccprofile = None if iccprofile is None else bytes(iccprofile)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.webp_encode(
            buf,
            level=self.level,
            lossless=self.lossless,
            method=self.method,
            delay=self.delay,
            iccprofile=self.iccprofile,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.webp_decode(
            buf, index=self.index, hasalpha=self.hasalpha, out=out
        )

    def get_config(self) -> dict[str, Any]:
        """Return dictionary holding configuration parameters."""
        config: dict[str, Any] = super().get_config()
        if self.iccprofile is not None:
            config['iccprofile'] = base64.b64encode(self.iccprofile).decode()
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Instantiate codec from configuration object."""
        config = dict(config)
        iccprofile = config.get('iccprofile')
        if isinstance(iccprofile, str):
            config['iccprofile'] = base64.b64decode(iccprofile.encode())
        return cls(**config)


class Wavpack(Codec):  # type: ignore[misc]
    """WavPack codec for numcodecs."""

    codec_id = 'imagecodecs_wavpack'

    def __init__(
        self,
        *,
        level: int | None = None,
        bitrate: float | None = None,
        channels: bool = False,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.WAVPACK.available:
            msg = 'imagecodecs.WAVPACK not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.bitrate = None if bitrate is None else float(bitrate)
        self.channels = bool(channels)
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        arr = numpy.asarray(buf)
        if arr.ndim > 1:
            arr = (
                arr.reshape(-1, arr.shape[-1])
                if self.channels
                else arr.ravel()
            )
        return imagecodecs.wavpack_encode(
            arr,
            level=self.level,
            bitrate=self.bitrate,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.wavpack_decode(
            buf, numthreads=self.numthreads, out=out
        )


class Wic(Codec):  # type: ignore[misc]
    """WIC codec for numcodecs."""

    codec_id = 'imagecodecs_wic'

    def __init__(
        self,
        *,
        level: int | None = None,
        format: imagecodecs.WIC.FORMAT | int | str | None = None,
        index: int = 0,
        squeeze: Literal[False] | Sequence[int] | None = None,
    ) -> None:
        if not imagecodecs.WIC.available:
            msg = 'imagecodecs.WIC not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.format = _enum_name(format, imagecodecs.WIC.FORMAT)
        self.index = int(index)
        self.squeeze = squeeze

    def encode(self, buf: Any) -> Any:
        buf = _image(buf, self.squeeze)
        return imagecodecs.wic_encode(
            buf, level=self.level, format=self.format
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.wic_decode(buf, index=self.index, out=out)


class Xor(Codec):  # type: ignore[misc]
    """XOR codec for numcodecs."""

    codec_id = 'imagecodecs_xor'

    def __init__(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        axis: int = -1,
    ) -> None:
        if not imagecodecs.XOR.available:
            msg = 'imagecodecs.XOR not available'
            raise ValueError(msg)

        self.shape = None if shape is None else tuple(shape)
        self.dtype = None if dtype is None else numpy.dtype(dtype).str
        self.axis = int(axis)

    def encode(self, buf: Any) -> Any:
        if self.shape is not None or self.dtype is not None:
            buf = numpy.asarray(buf)
            if self.shape is not None and buf.shape != self.shape:
                msg = f'{buf.shape=} does not match {self.shape=}'
                raise ValueError(msg)
            if self.dtype is not None and buf.dtype != self.dtype:
                msg = f'{buf.dtype=} does not match {self.dtype=}'
                raise ValueError(msg)
        return imagecodecs.xor_encode(buf, axis=self.axis).tobytes()

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.shape is not None or self.dtype is not None:
            buf = numpy.frombuffer(buf, dtype=self.dtype)
            if self.shape is not None:
                buf = buf.reshape(self.shape)
        return imagecodecs.xor_decode(buf, axis=self.axis, out=_flat(out))


class Zfp(Codec):  # type: ignore[misc]
    """ZFP codec for numcodecs."""

    codec_id = 'imagecodecs_zfp'

    def __init__(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        strides: tuple[int, ...] | None = None,
        level: int | None = None,
        mode: imagecodecs.ZFP.MODE | int | str | None = None,
        execution: imagecodecs.ZFP.EXEC | int | str | None = None,
        chunksize: int | None = None,
        header: bool = True,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.ZFP.available:
            msg = 'imagecodecs.ZFP not available'
            raise ValueError(msg)

        if header:
            self.shape = None
            self.dtype = None
            self.strides = None
        elif shape is None or dtype is None:
            msg = 'invalid shape or dtype'
            raise ValueError(msg)
        else:
            self.shape = tuple(shape)
            self.dtype = numpy.dtype(dtype).str
            self.strides = None if strides is None else tuple(strides)
        self.level = None if level is None else int(level)
        self.mode = _enum_name(mode, imagecodecs.ZFP.MODE)
        self.execution = _enum_name(execution, imagecodecs.ZFP.EXEC)
        self.numthreads = None if numthreads is None else int(numthreads)
        self.chunksize = None if chunksize is None else int(chunksize)
        self.header = bool(header)

    def encode(self, buf: Any) -> Any:
        buf = numpy.asarray(buf)
        if not self.header:
            if buf.shape != self.shape:
                msg = f'{buf.shape=} does not match {self.shape=}'
                raise ValueError(msg)
            if buf.dtype != self.dtype:
                msg = f'{buf.dtype=} does not match {self.dtype=}'
                raise ValueError(msg)
        return imagecodecs.zfp_encode(
            buf,
            level=self.level,
            mode=self.mode,
            execution=self.execution,
            header=self.header,
            numthreads=self.numthreads,
            chunksize=self.chunksize,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        if self.header:
            return imagecodecs.zfp_decode(buf, out=out)
        return imagecodecs.zfp_decode(
            buf,
            shape=self.shape,
            dtype=numpy.dtype(self.dtype),
            strides=self.strides,
            numthreads=self.numthreads,
            out=out,
        )


class Zlib(Codec):  # type: ignore[misc]
    """Zlib codec for numcodecs."""

    codec_id = 'imagecodecs_zlib'

    def __init__(
        self,
        *,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.ZLIB.available:
            msg = 'imagecodecs.ZLIB not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.zlib_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.zlib_decode(buf, out=_flat(out))


class Zlibng(Codec):  # type: ignore[misc]
    """Zlibng codec for numcodecs."""

    codec_id = 'imagecodecs_zlibng'

    def __init__(
        self,
        *,
        level: int | None = None,
    ) -> None:
        if not imagecodecs.ZLIBNG.available:
            msg = 'imagecodecs.ZLIBNG not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.zlibng_encode(buf, level=self.level)

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.zlibng_decode(buf, out=_flat(out))


class Zopfli(Codec):  # type: ignore[misc]
    """Zopfli codec for numcodecs."""

    codec_id = 'imagecodecs_zopfli'

    def __init__(
        self,
        *,
        level: int | None = None,
        format: int | None = None,
        blocksplitting: bool | None = None,
        blocksplittingmax: int | None = None,
    ) -> None:
        if not imagecodecs.ZOPFLI.available:
            msg = 'imagecodecs.ZOPFLI not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.format = None if format is None else int(format)
        self.blocksplitting = (
            None if blocksplitting is None else bool(blocksplitting)
        )
        self.blocksplittingmax = (
            None if blocksplittingmax is None else int(blocksplittingmax)
        )

    def encode(self, buf: Any) -> Any:
        return imagecodecs.zopfli_encode(
            buf,
            self.level,
            format=self.format,
            blocksplitting=self.blocksplitting,
            blocksplittingmax=self.blocksplittingmax,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.zopfli_decode(buf, out=_flat(out))


class Zstd(Codec):  # type: ignore[misc]
    """ZStandard codec for numcodecs."""

    codec_id = 'imagecodecs_zstd'

    def __init__(
        self,
        *,
        level: int | None = None,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.ZSTD.available:
            msg = 'imagecodecs.ZSTD not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        return imagecodecs.zstd_encode(
            buf, level=self.level, numthreads=self.numthreads
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.zstd_decode(buf, out=_flat(out))


class Zstd1(Codec):  # type: ignore[misc]
    """ZSTD1 codec for numcodecs."""

    codec_id = 'imagecodecs_zstd1'

    def __init__(
        self,
        *,
        level: int | None = None,
        itemsize: int = 1,
        samples: int = 1,
        hilo: bool | None = None,
        numthreads: int | None = None,
    ) -> None:
        if not imagecodecs.ZSTD1.available:
            msg = 'imagecodecs.ZSTD1 not available'
            raise ValueError(msg)

        self.level = None if level is None else int(level)
        self.itemsize = int(itemsize)
        self.samples = int(samples)
        self.hilo = None if hilo is None else bool(hilo)
        self.numthreads = None if numthreads is None else int(numthreads)

    def encode(self, buf: Any) -> Any:
        hilo = (self.itemsize > 1) if self.hilo is None else self.hilo
        return imagecodecs.zstd1_encode(
            buf,
            level=self.level,
            itemsize=self.itemsize,
            hilo=hilo,
            numthreads=self.numthreads,
        )

    def decode(self, buf: Any, out: Any = None) -> Any:
        return imagecodecs.zstd1_decode(
            buf, itemsize=self.itemsize, samples=self.samples, out=_flat(out)
        )


def _flat(buf: Any, /) -> memoryview | None:
    """Return contiguous bytes view of NumPy array if possible, else None."""
    if buf is None:
        return None
    view = memoryview(buf)
    if view.readonly or not view.contiguous:
        return None
    return view.cast('B')


def _contiguous(buf: Any, /) -> memoryview:
    """Return buffer as contiguous bytes view."""
    view = memoryview(buf)
    if not view.contiguous:
        view = memoryview(numpy.ascontiguousarray(buf))
    return view.cast('B')


def _image(
    buf: Any,
    squeeze: Literal[False] | Sequence[int] | None = None,
    /,
    *,
    planar: bool | None = None,
) -> NDArray[Any]:
    """Return buffer as squeezed NumPy array with at least 2 dimensions."""
    arr: NDArray[Any] = numpy.asarray(buf)
    if squeeze is not None and not squeeze:
        return arr
    shape = _squeeze_shape(arr.shape, squeeze)
    if planar and squeeze is None and len(shape) == 2:
        shape = (1, *shape)
    return arr.reshape(shape)


def _enum_name(
    value: int | str | enum.Enum | None, enum_cls: type[enum.Enum], /
) -> str | None:
    """Normalize int, str, or enum member to canonical enum name string."""
    if value is None:
        return None
    if isinstance(value, str):
        upper = value.upper()
        return upper if upper in enum_cls.__members__ else value
    if isinstance(value, enum_cls):
        return value.name
    if isinstance(value, enum.Enum):
        return enum_cls(value.value).name
    return enum_cls(value).name


def _enum_names(
    value: Sequence[int | str | enum.Enum] | None,
    enum_cls: type[enum.Enum],
    /,
) -> list[str] | None:
    """Normalize sequence of enum values to enum name strings."""
    if value is None:
        return None
    if isinstance(value, int | str):
        msg = 'filters must be a sequence'
        raise TypeError(msg)
    names: list[str] = []
    for v in value:
        name = _enum_name(v, enum_cls)
        if name is None:
            msg = 'filters must not contain None'
            raise TypeError(msg)
        names.append(name)
    return names


def _filters_meta(value: Sequence[int] | None, /) -> list[int] | None:
    """Normalize sequence of filter meta values."""
    if value is None:
        return None
    return [int(v) for v in value]


def _squeeze_shape(
    shape: tuple[int, ...],
    squeeze: Literal[False] | Sequence[int] | None = None,
    /,
) -> tuple[int, ...]:
    """Return squeezed shape with at least 2 dimensions."""
    if squeeze is None:
        squeezed = tuple(i for i in shape if i != 1)
        if not squeezed:
            return (1, 1)
        if len(squeezed) == 1:
            # keep orientation of single row or column
            n = squeezed[0]
            return (n, 1) if len(shape) > 1 and shape[-1] == 1 else (1, n)
        return squeezed
    if not squeeze:
        return shape
    return tuple(i for i, j in zip(shape, squeeze, strict=True) if not j)


def register_codecs(
    codecs: Any = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """Register imagecodecs codecs with numcodecs.

    Codec names may include or omit the ``imagecodecs_`` prefix.
    Raise ValueError for unknown names before registering any codecs.

    """
    classes: dict[str, Any] = {}
    for name, cls in list(globals().items()):
        if not (
            isinstance(cls, type)
            and issubclass(cls, Codec)
            and name != 'Codec'
        ):
            continue
        assert hasattr(cls, 'codec_id')
        classes[cls.codec_id.removeprefix('imagecodecs_')] = cls
    if codecs is not None:
        codecs = {name.removeprefix('imagecodecs_') for name in codecs}
        unknown = codecs.difference(classes)
        if unknown:
            msg = f'unknown codec names: {sorted(unknown)!r}'
            raise ValueError(msg)
    for name, cls in classes.items():
        if codecs is not None and name not in codecs:
            continue
        try:
            with contextlib.suppress(TypeError):
                # registered, but failed
                get_codec({'id': cls.codec_id})
        except ValueError:
            # not registered yet
            pass
        else:
            if not force:
                if verbose:
                    logging.getLogger(__name__).warning(
                        'numcodec %s already registered', cls.codec_id
                    )
                continue
            if verbose:
                logging.getLogger(__name__).warning(
                    'replacing registered numcodec %s', cls.codec_id
                )
        register_codec(cls)
