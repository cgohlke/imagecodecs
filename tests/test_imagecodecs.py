# imagecodecs/tests/test_imagecodecs.py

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

"""Unittests for the imagecodecs package.

:Version: 2027.1.1

"""

from __future__ import annotations

import array
import base64
import contextlib
import faulthandler
import functools
import importlib
import io
import mmap
import os
import pathlib
import re
import struct
import sys
import sysconfig
from typing import TYPE_CHECKING

import numpy
import pytest
from numpy import array_equal  # faster than assert_array_equal
from numpy.testing import assert_allclose

try:
    import imagecodecs
    from imagecodecs import _imagecodecs
    from imagecodecs._imagecodecs import (
        bitshuffle,
        blosc,
        blosc2,
        brotli,
        bz2,
        lz4,
        lzf,
        lzfse,
        lzma,
        snappy,
        tifffile,
        zlib,
        zopfli,
        zstd,
    )
    from imagecodecs.imagecodecs import _add_codec, _extensions
except ImportError as _exc:
    pytest.exit(str(_exc))

from _helpers import (
    DATA_PATH,
    IS_32BIT,
    IS_ARM64,
    IS_CG,
    IS_CIBW,
    IS_MAC,
    RNG,
    SKIP_DATA,
    dataglob,
    datapath,
    filterwarnings,
    image_data,
    iterations,
    parallel_threads,
    parametrize,
    readfile,
    requires_codec,
    requires_data,
    skip_codec_unavailable,
    skipif,
    timeout,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from typing import Any, Literal

    from numpy.typing import DTypeLike, NDArray


@skipif(__doc__ is None, reason='__doc__ is None')
def test_version() -> None:
    """Assert imagecodecs versions match docstrings."""
    ver = ':Version: ' + imagecodecs.__version__
    assert __doc__ is not None
    assert imagecodecs.__doc__ is not None
    assert ver in __doc__
    assert ver in imagecodecs.__doc__


def test_pyi_all() -> None:
    """Assert imagecodecs.__all__ matches __init__.pyi __all__."""
    import re

    pyi_path = pathlib.Path(imagecodecs.__file__).parent / '__init__.pyi'
    text = pyi_path.read_text(encoding='utf-8')
    m = re.search(r'__all__\s*=\s*\[(.+?)\]', text, re.DOTALL)
    assert m is not None, '__all__ not found in __init__.pyi'
    pyi_all = set(re.findall(r"'([^']+)'", m.group(1)))
    runtime_all = set(imagecodecs.__all__)
    missing = sorted(runtime_all - pyi_all)
    extra = sorted(pyi_all - runtime_all)
    assert (
        not missing
    ), f'in imagecodecs.__all__ but not in __init__.pyi: {missing}'
    assert (
        not extra
    ), f'in __init__.pyi __all__ but not in imagecodecs.__all__: {extra}'


@parametrize('name', _extensions())
def test_module_exist(name: str) -> None:
    """Assert extension modules are present."""
    name = name[1:]  # remove underscore
    try:
        exists = bool(importlib.import_module('._' + name, 'imagecodecs'))
    except ImportError:
        exists = False
    if exists:
        return
    if IS_CG:
        if (
            name in {'brunsli'}  # noqa: FURB171
            or (
                IS_32BIT
                and name
                in {
                    'heif',
                    'isal',
                    'jetraw',
                    'jpegli',
                    'jpegxs',
                    'openzl',
                    'sperr',
                }
            )
            or (IS_ARM64 and name in {'jetraw', 'openzl'})
        ):
            pytest.skip(f'xfail - imagecodecs._{name} may be missing')
    elif IS_CIBW:
        if name in {
            'brunsli',  # unstable
            'heif',  # GPL
            'jetraw',  # commercial, closed source
            'jpegli',  # not available
            'jpegxs',  # patented?
            'mozjpeg',  # not available
            # 'nvjpeg',
            # 'nvjpeg2k',
            'openzl',  # not available
            'wic',
        } or (
            IS_MAC and name in {'lzham'}  # noqa: FURB171
        ):
            pytest.skip(f'xfail - imagecodecs._{name} may be missing')
    else:
        pytest.skip(f'xfail - imagecodecs._{name} may be missing')
    assert exists, f'no module named imagecodecs._{name}'


@parametrize(
    'name',
    [
        'bitshuffle',
        'blosc',
        'blosc2',
        # 'brotli',
        'lz4',
        'lzf',
        'liblzfse',
        # 'lzham',
        'lzma',
        'numcodecs',
        'snappy',
        'tifffile',
        'zopfli',
        'zstd',
        'zarr',
    ],
)
def test_dependency_exist(name: str) -> None:
    """Assert third-party Python packages are present."""
    mayfail = (
        # all must be present on developer computer
        not IS_CG
        and (
            # all my be missing outside cibuildwheel environment
            not IS_CIBW
            # some may be missing in cibuildwheel environment
            or name in {'blosc', 'blosc2', 'snappy'}
        )
    )
    try:
        importlib.import_module(name)
    except ImportError:
        if mayfail:
            pytest.skip(f'{name} may be missing')
        raise


def test_module_attributes() -> None:
    """Test __module__ attributes are set to 'imagecodecs'."""
    assert imagecodecs.NoneError.__module__ == 'imagecodecs'
    assert imagecodecs.JPEG.__module__ == 'imagecodecs'
    assert imagecodecs.LZW.__module__ == 'imagecodecs'
    assert imagecodecs.jpeg_decode.__module__ == 'imagecodecs'
    assert imagecodecs.lzw_decode.__module__ == 'imagecodecs'


def test_version_functions() -> None:
    """Test imagecodecs version functions."""
    assert imagecodecs.version().startswith('imagecodecs')
    assert 'imagecodecs' in imagecodecs.version(dict)
    assert imagecodecs.version(tuple)[1].startswith('cython')
    assert _imagecodecs.version().startswith('imagecodecs.py')
    # assert 'imagecodecs.py' in _imagecodecs.version(dict)


@iterations(1)
@parallel_threads(1)
def test_stubs() -> None:
    """Test stub attributes for non-existing extension."""
    with pytest.raises(AttributeError):
        assert imagecodecs._STUB
    _add_codec('_stub')
    assert not imagecodecs._STUB  # typing: ignore
    assert not imagecodecs._STUB.available
    assert not imagecodecs._stub_check(b'')
    assert imagecodecs._stub_version() == '_stub n/a'
    with pytest.raises(imagecodecs.DelayedImportError):
        assert imagecodecs._STUB.attr
    with pytest.raises(imagecodecs.DelayedImportError):
        imagecodecs._stub_encode(b'')
    with pytest.raises(imagecodecs.DelayedImportError):
        imagecodecs._stub_decode(b'')
    with pytest.raises(imagecodecs.DelayedImportError):
        raise imagecodecs._stubError()


def test_dir() -> None:
    """Assert __dir__ contains delay-loaded attributes."""
    d = dir(imagecodecs)
    assert 'NONE' in d
    assert 'LZW' in d


@requires_codec('jpeg2k', 'webp')
@parametrize('codec', ['none', 'str', 'ext', 'codec', 'list', 'fail'])
@parametrize(
    'filearg', ['str', 'pathlib', 'memmap', 'memobj', 'bytesio', 'bytes']
)
def test_imread_imwrite(
    filearg: str, codec: str, tmp_path: pathlib.Path
) -> None:
    """Test imread and imwrite functions."""
    imread = imagecodecs.imread
    imwrite = imagecodecs.imwrite
    data = image_data('rgba', numpy.uint8)
    memmap = False

    fh: Any
    if codec == 'ext':
        # auto detect codec from file extension or trial&error
        fh = str(tmp_path / 'test.j2k')
        if filearg == 'pathlib':
            fh = pathlib.Path(fh)
        if filearg == 'bytes':
            fh = imagecodecs.jpeg2k_encode(data)
        elif filearg == 'bytesio':
            # must specify codec
            fh = io.BytesIO()
            imwrite(fh, data, imagecodec=imagecodecs.jpeg2k_encode)
        else:
            if filearg == 'memmap':
                memmap = True
            imwrite(fh, data)
            if filearg == 'memobj':
                with open(fh, 'r+b') as f:
                    fh = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if filearg == 'bytesio':
            fh.seek(0)
        im, info = imread(fh, memmap=memmap, info=True, numthreads=1)
        assert info['_codec'] == 'jpeg2k'
        assert info['shape'] == data.shape
        assert array_equal(data, im)

        if filearg == 'bytesio':
            fh.seek(0)
        im = imread(fh, memmap=memmap, numthreads=1)
        assert im.shape == data.shape
        assert im.dtype == data.dtype
        assert array_equal(data, im)

        if filearg == 'bytesio':
            fh.seek(0)
        info = imagecodecs.iminfo(fh, memmap=memmap)
        assert isinstance(info, dict)
        assert info['_codec'] == 'jpeg2k'
        assert info['shape'] == data.shape
        if filearg == 'memobj':
            fh.close()
        return

    if filearg == 'memobj':
        pytest.skip('memobj only tested with codec=ext')
    memmap = filearg == 'memmap'

    encode: str | Callable[..., Any] | None
    decode: str | list[str] | Callable[..., Any] | None
    if codec == 'none':
        encode = None
        decode = None
    elif codec == 'str':
        encode = 'webp'
        decode = 'webp'
    elif codec == 'list':
        encode = 'webp'
        decode = ['webp']
    elif codec == 'fail':
        encode = 'fail'
        decode = 'fail'
    elif codec == 'codec':
        encode = imagecodecs.webp_encode
        decode = imagecodecs.webp_decode

    fh = str(tmp_path / 'test')
    if filearg == 'pathlib':
        fh = pathlib.Path(fh)
    elif filearg == 'bytesio':
        fh = io.BytesIO()

    if filearg == 'bytes':
        fh = imagecodecs.webp_encode(data, lossless=True)
    elif encode in {None, 'fail'}:
        with pytest.raises(ValueError):
            imwrite(fh, data, encode)
        imwrite(fh, data, imagecodecs.webp_encode, lossless=True)
    else:
        imwrite(fh, data, encode, lossless=True)

    if filearg == 'bytesio':
        fh.seek(0)

    if codec == 'fail':
        with pytest.raises(ValueError):
            im = imread(fh, decode, memmap=memmap)
        return

    im, info = imread(fh, imagecodec=decode, info=True, memmap=memmap)
    assert info['_codec'] == 'webp'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert array_equal(data, im)

    if filearg == 'bytesio':
        fh.seek(0)
    im = imread(fh, decode, memmap=memmap)
    assert isinstance(im, numpy.ndarray)
    assert array_equal(data, im)


def test_imread_imwrite_codec_kwarg() -> None:
    """Test codec keyword argument is passed to encoder and decoder."""
    received = {}

    def encode(data: Any, **kwargs: Any) -> bytes:
        del data
        received['encode'] = kwargs
        return b'\x00'

    def decode(data: Any, **kwargs: Any) -> numpy.ndarray:
        del data
        received['decode'] = kwargs
        return numpy.zeros((1, 1), numpy.uint8)

    fh = io.BytesIO()
    imagecodecs.imwrite(fh, [[0]], imagecodec=encode, codec='aom')
    assert received['encode'] == {'codec': 'aom'}
    imagecodecs.imread(fh.getvalue(), imagecodec=decode, codec='dav1d')
    assert received['decode'] == {'codec': 'dav1d'}


@parametrize(
    'header',
    [
        b'',
        b'\x97',
        b'\x78\x9c',  # zlib
        b'\xff\xd8\xff',  # JPEG
        b'\x89PNG\r\n\x1a\n',  # PNG
        b'II\x2a\x00',  # TIFF little-endian
        b'MM\x00\x2a',  # TIFF big-endian
        b'GIF89a',  # GIF
        b'BM',  # BMP
        b'\x76\x2f\x31\x01',  # OpenEXR
        b'\xff\x4f\xff\x51',  # JPEG2000
    ],
)
@parametrize('footer', [b'', b'\x00', b'\xff', b'\x00\x00'])
def test_imread_invalid_input(header: bytes, footer: bytes) -> None:
    """Test imread with invalid input."""
    # https://github.com/cgohlke/imagecodecs/issues/146
    faulthandler.disable()
    try:
        with pytest.raises(ValueError):
            imagecodecs.imread(header + footer)
    finally:
        faulthandler.enable()


@parametrize('codec', ['zlib', 'deflate', 'isal', 'lz4h5', 'zlibng', 'zopfli'])
@parametrize('data', [b'', b'\x97', b'\x78\x9c'])
def test_deflate_short_input(codec: str, data: bytes) -> None:
    """Test various codecs with short input."""
    # https://github.com/cgohlke/imagecodecs/issues/148
    skip_codec_unavailable(codec)
    decode = getattr(imagecodecs, codec + '_decode')
    with pytest.raises(RuntimeError):
        decode(data)


def test_none() -> None:
    """Test NOP codec."""
    data = b'None'
    assert imagecodecs.none_encode(data) is data
    assert imagecodecs.none_decode(data) is data
    assert imagecodecs.none_info(data) == {'_codec': 'none'}


@parametrize('level', [None, 1])
@parametrize('dtype', ['uint8', '>f4', 'complex64'])
def test_numpy_info(
    dtype: DTypeLike, level: int | None, tmp_path: pathlib.Path
) -> None:
    """Test numpy_info returns shape and dtype of NPY and NPZ data."""
    data = numpy.zeros((3, 4, 5), dtype=dtype)
    encoded = imagecodecs.numpy_encode(data, level=level)
    info = imagecodecs.numpy_info(encoded)
    assert info == {
        '_codec': 'numpy',
        'shape': data.shape,
        'dtype': data.dtype,
        'version': 1,
        'npz': level is not None,
    }

    fileobj = tmp_path / ('test.npz' if level else 'test.npy')
    with open(fileobj, 'wb') as fh:
        fh.write(encoded)
    info = imagecodecs.iminfo(fileobj)
    assert info['_codec'] == 'numpy'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype


def test_numpy_info_npz() -> None:
    """Test numpy_info selects NPZ member by index or name."""
    a = numpy.zeros((3, 4), dtype=numpy.uint16)
    b = numpy.zeros((5,), dtype=numpy.float64, order='F')
    with io.BytesIO() as fh:
        numpy.savez(fh, a=a, b=b)
        encoded = fh.getvalue()
    assert imagecodecs.numpy_info(encoded) == {
        '_codec': 'numpy',
        'shape': a.shape,
        'dtype': a.dtype,
        'version': 1,
        'npz': True,
    }
    assert imagecodecs.numpy_info(encoded, 1) == {
        '_codec': 'numpy',
        'shape': b.shape,
        'dtype': b.dtype,
        'version': 1,
        'npz': True,
    }
    assert imagecodecs.numpy_info(encoded, 'b') == {
        '_codec': 'numpy',
        'shape': b.shape,
        'dtype': b.dtype,
        'version': 1,
        'npz': True,
    }
    with pytest.raises(KeyError):
        imagecodecs.numpy_info(encoded, 'c')
    with pytest.raises(ValueError):
        imagecodecs.numpy_info(b'not a numpy array')


@requires_codec('bitorder')
def test_bitorder() -> None:
    """Test BitOrder codec with bytes."""
    decode = imagecodecs.bitorder_decode
    data: bytes | bytearray
    data = b'\x01\x00\x9a\x02'
    reverse = b'\x80\x00Y@'
    # return new string
    assert decode(data) == reverse
    assert data == b'\x01\x00\x9a\x02'
    # provide output
    out = bytearray(len(data))
    decode(data, out=out)
    assert out == reverse
    assert data == b'\x01\x00\x9a\x02'
    # inplace
    with pytest.raises((TypeError, BufferError)):
        decode(data, out=data)  # type: ignore[call-overload]
    data = bytearray(data)
    decode(data, out=data)
    assert data == reverse

    if not SKIP_DATA:
        # bytes range
        assert decode(readfile('bytes.bitorder.bin')) == readfile('bytes.bin')


@requires_codec('bitorder')
def test_bitorder_ndarray() -> None:
    """Test BitOrder codec with ndarray."""
    decode = imagecodecs.bitorder_decode
    data16 = numpy.array([1, 666], dtype=numpy.uint16)
    reverse16 = numpy.array([128, 16473], dtype=numpy.uint16)
    # return new array
    assert array_equal(decode(data16), reverse16)
    # inplace
    decode(data16, out=data16)
    assert array_equal(data16, numpy.array([128, 16473], dtype=numpy.uint16))
    # array view
    data32 = numpy.array(
        [
            [1, 666, 1431655765, 62],
            [2, 667, 2863311530, 32],
            [3, 668, 1431655765, 30],
        ],
        dtype=numpy.uint32,
    )
    reverse32 = numpy.array(
        [
            [1, 666, 1431655765, 62],
            [2, 16601, 1431655765, 32],
            [3, 16441, 2863311530, 30],
        ],
        dtype=numpy.uint32,
    )
    assert array_equal(decode(data32[1:, 1:3]), reverse32[1:, 1:3])
    # array view inplace
    decode(data32[1:, 1:3], out=data32[1:, 1:3])
    assert array_equal(data32, reverse32)

    # object array inplace
    # https://github.com/cgohlke/imagecodecs/issues/169
    dataobj = numpy.arange(8, dtype=object)
    with pytest.raises(ValueError):
        decode(dataobj, out=dataobj)
    with pytest.raises(ValueError):
        decode(dataobj)


@requires_codec('packints')
def test_packints_decode() -> None:
    """Test PackInts decoder."""
    decode = imagecodecs.packints_decode

    decoded = decode(b'', 'B', 1)
    assert len(decoded) == 0

    decoded = decode(b'a', 'B', 1)
    assert tuple(decoded) == (0, 1, 1, 0, 0, 0, 0, 1)

    decoded = decode(b'ab', 'B', 2)
    assert tuple(decoded) == (1, 2, 0, 1, 1, 2, 0, 2)

    decoded = decode(b'abcd', 'B', 3)
    assert tuple(decoded) == (3, 0, 2, 6, 1, 1, 4, 3, 3, 1)

    decoded = decode(numpy.frombuffer(b'abcd', dtype=numpy.uint8), 'B', 3)
    assert tuple(decoded) == (3, 0, 2, 6, 1, 1, 4, 3, 3, 1)

    with pytest.raises(ValueError):
        decode(b'\x01' * 16, object, 64)


@requires_codec('zlib')
def test_object_buffers() -> None:
    """Test codecs reject object arrays as input or output buffers."""
    data = numpy.arange(3, dtype=object)
    with pytest.raises(ValueError):
        imagecodecs.zlib_encode(data)
    with pytest.raises(ValueError):
        imagecodecs.zlib_decode(
            imagecodecs.zlib_encode(b'\x01' * 24),
            out=numpy.empty(3, dtype=object),
        )


@requires_codec('packints')
def test_packints_bitorder_known() -> None:
    """Test PackInts bitorder decode against ground truth."""
    encode = imagecodecs.packints_encode
    decode = imagecodecs.packints_decode

    # GigE Vision MONO12 packed
    pixels_12 = numpy.array([0xA5A, 0x5A5], dtype=numpy.uint16)
    data_12_msb = b'\xa5\x5a\x5a'
    decoded = decode(data_12_msb, numpy.uint16, 12, bitorder='>')
    assert decoded[0] == 0xA5A
    assert decoded[1] == 0x5A5
    encoded = encode(pixels_12, 12, bitorder='>')
    assert bytes(encoded) == data_12_msb

    # GigE Vision MONO10 packed
    pixels_10 = numpy.array([0x2AA, 0x155], dtype=numpy.uint16)
    data_10_msb = b'\xaa\x12\x55'
    decoded = decode(data_10_msb, numpy.uint16, 10, bitorder='>')
    assert decoded[0] == 0x2AA
    assert decoded[1] == 0x155
    encoded = encode(pixels_10, 10, bitorder='>')
    assert bytes(encoded) == data_10_msb

    # GenICam MONO12p
    data_12_lsb = b'\x5a\x5a\x5a'
    decoded = decode(data_12_lsb, numpy.uint16, 12, bitorder='<')
    assert decoded[0] == 0xA5A
    assert decoded[1] == 0x5A5
    encoded = encode(pixels_12, 12, bitorder='<')
    assert bytes(encoded) == data_12_lsb

    # GenICam MONO9p
    pixels_9 = numpy.array([0x155, 0x0AA], dtype=numpy.uint16)
    data_9_lsb = b'\x55\x55\x01'
    decoded = decode(data_9_lsb, numpy.uint16, 9, bitorder='<')
    assert decoded[0] == 0x155
    assert decoded[1] == 0x0AA
    encoded = encode(pixels_9, 9, bitorder='<')
    assert bytes(encoded) == data_9_lsb

    # TIFF MSB-first continuous bitstream
    data_none = b'\xa5\xa5\xa5'
    # bps=12, 2 pixels
    pixels_12_none = numpy.array([0xA5A, 0x5A5], dtype=numpy.uint16)
    decoded = decode(data_none, numpy.uint16, 12)
    assert decoded[0] == 0xA5A
    assert decoded[1] == 0x5A5
    encoded = encode(pixels_12_none, 12)
    assert bytes(encoded) == data_none

    # bps=4, 6 pixels
    pixels_4_none = numpy.array(
        [0xA, 0x5, 0xA, 0x5, 0xA, 0x5], dtype=numpy.uint8
    )
    decoded = decode(data_none, numpy.uint8, 4)
    assert array_equal(decoded, pixels_4_none)
    encoded = encode(pixels_4_none, 4)
    assert bytes(encoded) == data_none

    # bps=1, 24 pixels
    pixels_1_none = numpy.array(
        [1, 0, 1, 0, 0, 1, 0, 1] * 3, dtype=numpy.uint8
    )
    decoded = decode(data_none, numpy.uint8, 1)
    assert array_equal(decoded, pixels_1_none)
    encoded = encode(pixels_1_none, 1)
    assert bytes(encoded) == data_none

    # verify byte-aligned bps are big-endian like other bps
    data_be = bytes(range(1, 17))
    for bps, itemsize in ((12, 2), (16, 2), (24, 4), (32, 4), (64, 8)):
        count = 128 // bps
        size = (count * bps + 7) // 8
        packed = data_be[:size]
        bits = int.from_bytes(packed, 'big')
        expected = [
            (bits >> (size * 8 - (n + 1) * bps)) & ((1 << bps) - 1)
            for n in range(count)
        ]
        for byteorder in '<>':
            dtype = numpy.dtype(f'{byteorder}u{itemsize}')
            decoded = decode(packed, dtype, bps)
            assert decoded.dtype == dtype
            assert decoded[:count].tolist() == expected
            encoded = encode(decoded[:count], bps)
            assert bytes(encoded) == packed


PACKINTS_BPS = [1, 2, 3, 4, 7, 8, 9, 10, 12, 15, 16, 24, 31, 32, 64]


@requires_codec('packints')
@parametrize('bps', PACKINTS_BPS)
def test_packints_roundtrip(bps: int) -> None:
    """Test PackInts encode/decode roundtrip, flat array."""
    encode = imagecodecs.packints_encode
    decode = imagecodecs.packints_decode

    dtype = (
        numpy.uint8
        if bps <= 8
        else (
            numpy.uint16
            if bps <= 16
            else numpy.uint32 if bps <= 32 else numpy.uint64
        )
    )
    maxval = (
        numpy.iinfo(dtype).max
        if bps == 64
        else numpy.array((1 << bps) - 1, dtype=dtype)
    )

    # empty array
    empty = numpy.array([], dtype=dtype)
    assert len(encode(empty, bps)) == 0

    # various lengths including partial last byte
    for n in (1, 7, 8, 9, 16, 100):
        data = numpy.arange(n, dtype=dtype) & maxval
        encoded = encode(data, bps)
        assert len(encoded) == (n * bps + 7) // 8
        decoded = decode(encoded, dtype, bps, runlen=n)
        assert array_equal(decoded, data)


@requires_codec('packints')
@parametrize('bps', PACKINTS_BPS)
def test_packints_roundtrip_runlen(bps: int) -> None:
    """Test PackInts encode/decode roundtrip with explicit runlen."""
    encode = imagecodecs.packints_encode
    decode = imagecodecs.packints_decode

    dtype = (
        numpy.uint8
        if bps <= 8
        else (
            numpy.uint16
            if bps <= 16
            else numpy.uint32 if bps <= 32 else numpy.uint64
        )
    )
    maxval = (
        numpy.iinfo(dtype).max
        if bps == 64
        else numpy.array((1 << bps) - 1, dtype=dtype)
    )

    nrows = 5
    runlen = 13
    data = numpy.arange(nrows * runlen, dtype=dtype) & maxval
    rowsize = (runlen * bps + 7) // 8

    # encode 2D array
    encoded = encode(data.reshape(nrows, runlen), bps, runlen=runlen)
    assert len(encoded) == nrows * rowsize

    decoded = decode(encoded, dtype, bps, runlen=runlen)
    assert array_equal(decoded, data)

    info = imagecodecs.packints_info(encoded, dtype, bps, runlen=runlen)
    assert info['_codec'] == 'packints'
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype

    # encode flat array with explicit runlen produces identical bytes
    encoded2 = encode(data, bps, runlen=runlen)
    assert bytes(encoded2) == bytes(encoded)

    # re-decode to confirm
    decoded2 = decode(encoded2, dtype, bps, runlen=runlen)
    assert array_equal(decoded2, data)

    with pytest.raises(ValueError):
        encode(data, bps, runlen=runlen - 1)
    with pytest.raises(ValueError):
        decode(encoded, dtype, bps, runlen=-1)


@requires_codec('packints')
@parametrize('bps', [10, 12, 14])
@parametrize('bitorder', ['<', '>'])
def test_packints_roundtrip_bitorder(
    bps: int, bitorder: Literal['>', '<']
) -> None:
    """Test PackInts encode/decode roundtrip for lsb and msb bitorders."""
    encode = imagecodecs.packints_encode
    decode = imagecodecs.packints_decode

    if bitorder == '>' and bps == 14:
        pytest.skip('msb bitorder does not support bps=14')

    maxval = numpy.array((1 << bps) - 1, dtype=numpy.uint16)

    # various lengths; msb bitorder requires even number of items
    lengths = [2, 8, 100] if bitorder == '>' else [1, 8, 100]

    for n in lengths:
        data = numpy.arange(n, dtype=numpy.uint16) & maxval
        encoded = encode(data, bps, bitorder=bitorder)

        if bitorder == '<':
            # LSB continuous bitstream: ceil(n * bps / 8) bytes
            assert len(encoded) == (n * bps + 7) // 8
        else:
            # MSB paired-pixel: 3 bytes per pair
            assert len(encoded) == (n // 2) * 3

        decoded = decode(encoded, numpy.uint16, bps, bitorder=bitorder)
        assert decoded.dtype == numpy.uint16
        assert array_equal(decoded[:n], data)

        info = imagecodecs.packints_info(
            encoded, numpy.uint16, bps, bitorder=bitorder
        )
        assert info['_codec'] == 'packints'
        assert info['shape'] == decoded.shape
        assert info['dtype'] == decoded.dtype

    # errors: runlen not supported with bitorder
    with pytest.raises(ValueError, match='runlen'):
        encode(data, bps, bitorder=bitorder, runlen=8)
    with pytest.raises(ValueError, match='runlen'):
        decode(encoded, numpy.uint16, bps, bitorder=bitorder, runlen=8)

    # errors: invalid bitorder string
    with pytest.raises(ValueError, match='bitorder'):
        encode(data, bps, bitorder='x')  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='bitorder'):
        decode(encoded, numpy.uint16, bps, bitorder='x')  # type: ignore[arg-type]


PACKBITS_DATA: list[tuple[Any, bytes]] = [
    ([], b''),
    ([0] * 1, b'\x00\x00'),  # literal
    ([0] * 2, b'\xff\x00'),  # replicate
    ([0] * 3, b'\xfe\x00'),
    ([0] * 64, b'\xc1\x00'),
    ([0] * 127, b'\x82\x00'),
    ([0] * 128, b'\x81\x00'),  # max replicate
    ([0] * 129, b'\x81\x00\x00\x00'),
    ([0] * 130, b'\x81\x00\xff\x00'),
    ([0] * 128 * 3, b'\x81\x00' * 3),
    ([255] * 1, b'\x00\xff'),  # literal
    ([255] * 2, b'\xff\xff'),  # replicate
    ([0, 1], b'\x01\x00\x01'),
    ([0, 1, 2], b'\x02\x00\x01\x02'),
    ([0, 1] * 32, b'\x3f' + b'\x00\x01' * 32),
    ([0, 1] * 63 + [2], b'\x7e' + b'\x00\x01' * 63 + b'\x02'),
    ([0, 1] * 64, b'\x7f' + b'\x00\x01' * 64),  # max literal
    ([0, 1] * 64 + [2], b'\x7f' + b'\x00\x01' * 64 + b'\x00\x02'),
    ([0, 1] * 64 * 5, (b'\x7f' + b'\x00\x01' * 64) * 5),
    ([0, 1, 1], b'\x00\x00\xff\x01'),  # or b'\x02\x00\x01\x01'
    ([0] + [1] * 128, b'\x00\x00\x81\x01'),  # or b'\x01\x00\x01\x82\x01'
    ([0] + [1] * 129, b'\x00\x00\x81\x01\x00\x01'),  # b'\x01\x00\x01\x81\x01'
    ([0, 1] * 64 + [2] * 2, b'\x7f' + b'\x00\x01' * 64 + b'\xff\x02'),
    ([0, 1] * 64 + [2] * 128, b'\x7f' + b'\x00\x01' * 64 + b'\x81\x02'),
    ([0, 0, 1], b'\x02\x00\x00\x01'),  # or b'\xff\x00\x00\x01'
    ([0, 0] + [1, 2] * 64, b'\xff\x00\x7f' + b'\x01\x02' * 64),
    ([0] * 128 + [1], b'\x81\x00\x00\x01'),
    ([0] * 128 + [1, 2] * 64, b'\x81\x00\x7f' + b'\x01\x02' * 64),
    (
        # one literal run is shortest
        [0, 1, 2, 3, 3, 3, 4, 5, 6, 7, 7, 7, 8],
        b'\x0c\x00\x01\x02\x03\x03\x03\x04\x05\x06\x07\x07\x07\x08',
    ),
    (
        # use replicate runs
        [0, 1, 2, 3, 3, 3, 4, 5, 6, 7, 7, 7, 7, 8],
        b'\x02\x00\x01\x02\xfe\x03\x02\x04\x05\x06\xfd\x07\x00\x08',
    ),
    (
        # skip short replicate run
        [0, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7, 7, 8],
        b'\x07\x00\x01\x02\x03\x03\x04\x05\x06\xfd\x07\x00\x08',
        # not b'\x0c\x00\x01\x02\x03\x03\x04\x05\x06\x07\x07\x07\x07\x08'
    ),
    (
        (
            b'\xaa\xaa\xaa\x80\x00\x2a\xaa\xaa\xaa\xaa\x80\x00'
            b'\x2a\x22\xaa\xaa\xaa\xaa\xaa\xaa\xaa\xaa\xaa\xaa'
        ),
        b'\xfe\xaa\x02\x80\x00\x2a\xfd\xaa\x03\x80\x00\x2a\x22\xf7\xaa',
    ),
]


@requires_codec('packbits')
@parametrize('data', range(len(PACKBITS_DATA)))
@parametrize('codec', ['encode', 'decode'])
def test_packbits(codec: str, data: int) -> None:
    """Test PackBits codec."""
    encode = imagecodecs.packbits_encode
    decode = imagecodecs.packbits_decode
    uncompressed, compressed = PACKBITS_DATA[data]
    uncompressed = bytes(uncompressed)
    if codec == 'decode':
        assert decode(compressed) == uncompressed
        assert imagecodecs.packbits_info(compressed) == {
            '_codec': 'packbits',
            'size': len(uncompressed),
        }
    elif codec == 'encode':
        assert len(encode(uncompressed)) <= len(compressed)
        assert encode(uncompressed) == compressed


@parametrize('data', range(len(PACKBITS_DATA)))
def test_packbits_py(data: int) -> None:
    """Test pure Python PackBits decoder."""
    uncompressed, compressed = PACKBITS_DATA[data]
    uncompressed = bytes(uncompressed)
    assert _imagecodecs.packbits_decode(compressed) == uncompressed


@requires_codec('packbits')
def test_packbits_nop() -> None:
    """Test PackBits decoding empty data."""
    decode = imagecodecs.packbits_decode
    assert decode(b'\x80') == b''
    assert decode(b'\x80\x80') == b''


@requires_codec('packbits')
@parametrize('output', [None, 'array'])
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('codec', ['encode', 'decode'])
def test_packbits_array(
    codec: str, output: str | None, dtype: DTypeLike
) -> None:
    """Test PackBits codec with arrays."""
    dtype = numpy.dtype(dtype)
    encode = imagecodecs.packbits_encode
    decode = imagecodecs.packbits_decode
    uncompressed, compressed = PACKBITS_DATA[-1]
    shape = (2, 7, len(uncompressed) // dtype.itemsize)
    data = numpy.zeros(shape, dtype=dtype)
    data[..., :] = numpy.frombuffer(uncompressed, dtype=dtype)
    compressed = compressed * (shape[0] * shape[1])
    if codec == 'encode':
        if output == 'array':
            out = numpy.zeros(data.nbytes, 'uint8')
            assert array_equal(
                encode(data, out=out),  # type: ignore[arg-type]
                numpy.frombuffer(compressed, dtype=dtype).view('uint8'),
            )
        else:
            assert encode(data) == compressed
    elif output == 'array':
        out = numpy.zeros(data.nbytes, 'uint8')
        assert array_equal(
            decode(compressed, out=out), data.flatten().view('uint8')
        )
    else:
        assert decode(compressed) == data.tobytes()


@requires_codec('packbits')
def test_packbits_encode_axis() -> None:
    """Test PackBits encoder with samples."""
    data = numpy.zeros((97, 67, 3), dtype=numpy.int16)
    data[10:20, 11:21, 1] = -1
    encoded = imagecodecs.packbits_encode(data, axis=-1)  # very inefficient
    assert len(encoded) > 10000
    assert imagecodecs.packbits_decode(encoded) == data.tobytes()
    encoded = imagecodecs.packbits_encode(data, axis=-2)
    assert len(encoded) < 1200
    assert imagecodecs.packbits_decode(encoded) == data.tobytes()


@requires_codec('packbits')
def test_packbits_long_run() -> None:
    """Test PackBits encoding splits long runs into 128-byte packets."""
    data: bytes | array.array[Any]
    data = bytes(1000)
    encoded = imagecodecs.packbits_encode(data)
    assert encoded == b'\x81\x00' * 7 + b'\x99\x00'
    assert imagecodecs.packbits_decode(encoded) == data

    data = array.array('H', range(1000))
    encoded = imagecodecs.packbits_encode(data)
    assert imagecodecs.packbits_decode(encoded) == data.tobytes()


@requires_codec('packbits')
def test_packbits_padbyte() -> None:
    """Test PackBits decoding with pad byte."""
    # https://github.com/cgohlke/imagecodecs/issues/86
    encode = imagecodecs.packbits_encode
    decode = imagecodecs.packbits_decode

    data = numpy.array([[121, 121], [27, 63]], dtype=numpy.uint8)
    encoded = bytes(encode(data))
    assert encoded == b'\xffy\x01\x1b?'
    assert decode(encoded) == data.tobytes()
    assert decode(encoded + b'\x00') == data.tobytes()
    with pytest.raises(imagecodecs.PackbitsError):
        assert decode(encoded + b'\x01') == data.tobytes()

    # output too small, do not drop rows
    data = numpy.zeros((2, 256), numpy.uint8)
    with pytest.raises(imagecodecs.PackbitsError):
        encode(data, out=bytearray(4))


DICOMRLE_DATA: list[tuple[bytes, numpy.ndarray]] = [
    (
        (
            b'\x01\x00\x00\x00@\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x05\x00@\x80\xa0\xc0\xff'
        ),
        numpy.array([0, 64, 128, 160, 192, 255], dtype=numpy.uint8),
    ),
    (
        (
            b'\x03\x00\x00\x00@\x00\x00\x00G\x00\x00\x00N\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x05\x00@\x80\xa0\xc0\xff\x05\xff\xc0\x80@\x00\xff'
            b'\x05\x01@\x80\xa0\xc0\xfe'
        ),
        numpy.array(
            [
                [0, 64, 128, 160, 192, 255],
                [255, 192, 128, 64, 0, 255],
                [1, 64, 128, 160, 192, 254],
            ],
            dtype=numpy.uint8,
        ),
    ),
    (
        (
            b'\x02\x00\x00\x00@\x00\x00\x00G\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x05\x00\x00\x01\x00\xff\xff\x05\x00\x01\x00\xff\x00\xff'
        ),
        numpy.array([0, 1, 256, 255, 65280, 65535], dtype=numpy.uint16),
    ),
    (
        (
            b'\x06\x00\x00\x00@\x00\x00\x00G\x00\x00\x00N\x00\x00\x00U\x00'
            b'\x00\x00\\\x00\x00\x00c\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x05\x00\x00\x01\x00\xff\xff\x05\x00\x01\x00\xff\x00\xff\x05'
            b'\xff\x00\x01\x00\xff\x00\x05\xff\x01\x00\xff\x00\x00\x05\x00'
            b'\x00\x01\x00\xff\xff\x05\x01\x01\x00\xff\x00\xfe'
        ),
        numpy.array(
            [
                [0, 1, 256, 255, 65280, 65535],
                [65535, 1, 256, 255, 65280, 0],
                [1, 1, 256, 255, 65280, 65534],
            ],
            dtype=numpy.uint16,
        ),
    ),
    (
        (
            b'\x04\x00\x00\x00@\x00\x00\x00G\x00\x00\x00N\x00\x00\x00U\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
            b'\x00\x05\x00\x01\x00\x00\x00\xff\x05\x00\x00\x01\x00\x00\xff'
            b'\x05\x00\x00\x00\x01\x00\xff\x05\x00\x00\x00\x00\x01\xff'
        ),
        numpy.array(
            [0, 16777216, 65536, 256, 1, 4294967295], dtype=numpy.uint32
        ),
    ),
    (
        (
            b'\x0c\x00\x00\x00@\x00\x00\x00G\x00\x00\x00N\x00\x00\x00U\x00'
            b'\x00\x00\\\x00\x00\x00c\x00\x00\x00j\x00\x00\x00q\x00\x00\x00x'
            b'\x00\x00\x00\x7f\x00\x00\x00\x86\x00\x00\x00\x8d\x00\x00\x00'
            b'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x05\x00\x01'
            b'\x00\x00\x00\xff\x05\x00\x00\x01\x00\x00\xff\x05\x00\x00\x00'
            b'\x01\x00\xff\x05\x00\x00\x00\x00\x01\xff\x05\xff\x01\x00\x00'
            b'\x00\x00\x05\xff\x00\x01\x00\x00\x00\x05\xff\x00\x00\x01\x00'
            b'\x00\x05\xff\x00\x00\x00\x01\x00\x05\x00\x01\x00\x00\x00\xff'
            b'\x05\x00\x00\x01\x00\x00\xff\x05\x00\x00\x00\x01\x00\xff\x05'
            b'\x01\x00\x00\x00\x01\xfe'
        ),
        numpy.array(
            [
                [0, 16777216, 65536, 256, 1, 4294967295],
                [4294967295, 16777216, 65536, 256, 1, 0],
                [1, 16777216, 65536, 256, 1, 4294967294],
            ],
            dtype=numpy.uint32,
        ),
    ),
]


@requires_codec('dicomrle')
@parametrize('data', range(len(DICOMRLE_DATA)))
@parametrize('byteorder', ['=', '<', '>'])
@parametrize('output', [False, True])
def test_dicomrle(*, data: int, byteorder: str, output: bool) -> None:
    """Test DICOMRLE decoding."""
    encoded, result = DICOMRLE_DATA[data]
    out = result.nbytes if output else None
    dtype = byteorder + result.dtype.char
    assert imagecodecs.dicomrle_check(encoded)
    decoded = imagecodecs.dicomrle_decode(encoded, dtype, out=out)
    assert array_equal(
        numpy.frombuffer(decoded, dtype).reshape(result.shape), result
    )
    info = imagecodecs.dicomrle_info(encoded, dtype)
    assert info['_codec'] == 'dicomrle'
    assert info['size'] == result.nbytes
    assert info['dtype'] == numpy.dtype(dtype)
    assert info['samples'] == (
        struct.unpack('<I', encoded[:4])[0] // result.itemsize
    )
    if out is not None:
        with pytest.raises(imagecodecs.DicomrleError):
            imagecodecs.dicomrle_decode(encoded, dtype, out=out - 1)


@requires_codec('dicomrle')
def test_dicomrle_u4() -> None:
    """Test DICOMRLE decoding of uint32."""
    encoded, result = DICOMRLE_DATA[-1]
    decoded = imagecodecs.dicomrle_decode(encoded, '<u4')
    assert array_equal(
        numpy.frombuffer(decoded, '<u4').reshape(result.shape), result
    )


@requires_codec('dicomrle')
def test_dicomrle_raises() -> None:
    """Test DICOMRLE decoding exceptions."""
    decode = imagecodecs.dicomrle_decode
    with pytest.raises(ValueError):
        decode(b'\x00' * 63, numpy.uint8)
    with pytest.raises(ValueError):
        decode(b'\x00' * 64, numpy.uint8)
    with pytest.raises(ValueError):
        decode(DICOMRLE_DATA[0][0], 'u4')
    # segment offset outside data or not increasing
    for offset in (0x7FFFFF00, 64):
        header = struct.pack('<16I', 2, 64, offset, *([0] * 13))
        with pytest.raises(ValueError):
            decode(header + b'\x00\x01' * 4, 'u2')
    assert not imagecodecs.dicomrle_check(b'\x00' * 63)
    assert not imagecodecs.dicomrle_check(b'\x00' * 64)


@parametrize('output', ['new', 'out', 'inplace'])
@parametrize('codec', ['encode', 'decode'])
@parametrize(
    'kind',
    ['u1', 'u2', 'u4', 'u8', 'i1', 'i2', 'i4', 'i8', 'f4', 'f8', 'B', 'b'],
)
@parametrize('byteorder', ['>', '<'])
@parametrize('func', ['delta', 'xor'])
@filterwarnings('ignore:invalid value encountered')
def test_delta(
    output: str, byteorder: str, kind: str, codec: str, func: str
) -> None:
    """Test Delta codec."""
    # if byteorder == '>' and numpy.dtype(kind).itemsize == 1:
    #     pytest.skip('duplicate test')
    data: NDArray[Any] | bytes
    encode: Any
    decode: Any
    encode_py: Any
    low: Any
    high: Any
    match func:
        case 'delta':
            if not imagecodecs.DELTA.available:
                pytest.skip('Delta missing')
            encode = imagecodecs.delta_encode
            decode = imagecodecs.delta_decode
            encode_py = _imagecodecs.delta_encode
            # decode_py = _imagecodecs.delta_decode
        case 'xor':
            if not imagecodecs.XOR.available:
                pytest.skip('Xor missing')
            encode = imagecodecs.xor_encode
            decode = imagecodecs.xor_decode
            encode_py = _imagecodecs.xor_encode
            # decode_py = _imagecodecs.xor_decode

    bytetype: type[bytearray] | type[bytes] = bytearray  # noqa: PYI055
    if kind == 'b':
        bytetype = bytes
        kind = 'B'

    axis = -2  # do not change
    if kind[0] in 'iuB':
        low = numpy.iinfo(kind).min
        high = numpy.iinfo(kind).max
        data = RNG.integers(low, high, size=33 * 31 * 3, dtype=kind).reshape(
            (33, 31, 3)
        )
    else:
        # floating point
        low, high = -1e5, 1e5
        data = RNG.integers(
            low, high, size=(33, 31, 3), dtype=numpy.int32
        ).reshape((33, 31, 3))
    data = data.astype(byteorder + kind)

    data[16, 14] = [0, 0, 0]
    data[16, 15] = [low, high, low]
    data[16, 16] = [high, low, high]
    data[16, 17] = [low, high, low]
    data[16, 18] = [high, low, high]
    data[16, 19] = [0, 0, 0]

    if kind == 'B':
        # data = data.reshape(-1)
        data = data.tobytes()
        diff = encode_py(data, axis=0)
        match (output, codec):
            case ('new', 'encode'):
                encoded = encode(data, out=bytetype)
                assert encoded == diff
            case ('new', 'decode'):
                decoded = decode(diff, out=bytetype)
                assert decoded == data
            case ('out', 'encode'):
                encoded = bytetype(len(data))
                if bytetype is bytes:
                    with pytest.raises(TypeError):
                        encode(data, out=encoded)
                else:
                    encode(data, out=encoded)
                    assert encoded == diff
            case ('out', 'decode'):
                decoded = bytetype(len(data))
                if bytetype is bytes:
                    with pytest.raises(TypeError):
                        decode(diff, out=decoded)
                else:
                    decode(diff, out=decoded)
                    assert decoded == data
            case ('inplace', 'encode'):
                encoded = bytetype(data)
                if bytetype is bytes:
                    with pytest.raises(TypeError):
                        encode(encoded, out=encoded)
                else:
                    encode(encoded, out=encoded)
                    assert encoded == diff
            case ('inplace', 'decode'):
                decoded = bytetype(diff)
                if bytetype is bytes:
                    with pytest.raises(TypeError):
                        decode(decoded, out=decoded)
                else:
                    decode(decoded, out=decoded)
                    assert decoded == data
    else:
        # if func == 'xor' and kind in {'f4', 'f8'}:
        #      with pytest.raises(ValueError):
        #          encode(data, axis=axis)
        #      pytest.skip('xfail - XOR codec not implemented for float data')
        diff = encode_py(data, axis=-2)
        match (output, codec):
            case ('new', 'encode'):
                encoded = encode(data, axis=axis)
                assert array_equal(encoded, diff, equal_nan=True)
            case ('new', 'decode'):
                decoded = decode(diff, axis=axis)
                assert array_equal(decoded, data, equal_nan=True)
            case ('out', 'encode'):
                encoded = numpy.zeros_like(data)
                encode(data, axis=axis, out=encoded)
                assert array_equal(encoded, diff, equal_nan=True)
            case ('out', 'decode'):
                decoded = numpy.zeros_like(data)
                decode(diff, axis=axis, out=decoded)
                assert array_equal(decoded, data, equal_nan=True)
            case ('inplace', 'encode'):
                encoded = data.copy()
                encode(encoded, axis=axis, out=encoded)
                assert array_equal(encoded, diff, equal_nan=True)
            case ('inplace', 'decode'):
                decoded = diff.copy()
                decode(decoded, axis=axis, out=decoded)
                assert array_equal(decoded, data, equal_nan=True)


@requires_data
@requires_codec('floatpred')
@parametrize('output', ['new', 'out'])
@parametrize('codec', ['encode', 'decode'])
@parametrize('endian', ['le', 'be'])
@parametrize('planar', [False, True])
def test_floatpred(
    *, planar: bool, endian: str, output: str, codec: str
) -> None:
    """Test FloatPred codec."""
    encode = imagecodecs.floatpred_encode
    decode = imagecodecs.floatpred_decode
    data = numpy.fromfile(datapath('rgb.bin'), dtype='<f4').reshape(
        (33, 31, 3)
    )

    if not planar:
        axis = -2
        if endian == 'le':
            encoded = numpy.fromfile(
                datapath('rgb.floatpred_le.bin'), dtype='<f4'
            )
            encoded = encoded.reshape((33, 31, 3))
            if output == 'new':
                if codec == 'decode':
                    assert array_equal(decode(encoded, axis=axis), data)
                elif codec == 'encode':
                    assert array_equal(encode(data, axis=axis), encoded)
            elif output == 'out':
                out = numpy.zeros_like(data)
                if codec == 'decode':
                    decode(encoded, axis=axis, out=out)
                    assert array_equal(out, data)
                elif codec == 'encode':
                    out = numpy.zeros_like(data)
                    encode(data, axis=axis, out=out)
                    assert array_equal(out, encoded)
        elif endian == 'be':
            data = data.astype('>f4')
            encoded = numpy.fromfile(
                datapath('rgb.floatpred_be.bin'), dtype='>f4'
            )
            encoded = encoded.reshape((33, 31, 3))
            if output == 'new':
                if codec == 'decode':
                    assert array_equal(decode(encoded, axis=axis), data)
                elif codec == 'encode':
                    assert array_equal(encode(data, axis=axis), encoded)
            elif output == 'out':
                out = numpy.zeros_like(data)
                if codec == 'decode':
                    decode(encoded, axis=axis, out=out)
                    assert array_equal(out, data)
                elif codec == 'encode':
                    out = numpy.zeros_like(data)
                    encode(data, axis=axis, out=out)
                    assert array_equal(out, encoded)
    else:
        axis = -1
        data = numpy.ascontiguousarray(numpy.moveaxis(data, 2, 0))
        if endian == 'le':
            encoded = numpy.fromfile(
                datapath('rrggbb.floatpred_le.bin'), dtype='<f4'
            )
            encoded = encoded.reshape((3, 33, 31))
            if output == 'new':
                if codec == 'decode':
                    assert array_equal(decode(encoded, axis=axis), data)
                elif codec == 'encode':
                    assert array_equal(encode(data, axis=axis), encoded)
            elif output == 'out':
                out = numpy.zeros_like(data)
                if codec == 'decode':
                    decode(encoded, axis=axis, out=out)
                    assert array_equal(out, data)
                elif codec == 'encode':
                    out = numpy.zeros_like(data)
                    encode(data, axis=axis, out=out)
                    assert array_equal(out, encoded)
        elif endian == 'be':
            data = data.astype('>f4')
            encoded = numpy.fromfile(
                datapath('rrggbb.floatpred_be.bin'), dtype='>f4'
            )
            encoded = encoded.reshape((3, 33, 31))
            if output == 'new':
                if codec == 'decode':
                    assert array_equal(decode(encoded, axis=axis), data)
                elif codec == 'encode':
                    assert array_equal(encode(data, axis=axis), encoded)
            elif output == 'out':
                out = numpy.zeros_like(data)
                if codec == 'decode':
                    decode(encoded, axis=axis, out=out)
                    assert array_equal(out, data)
                elif codec == 'encode':
                    out = numpy.zeros_like(data)
                    encode(data, axis=axis, out=out)
                    assert array_equal(out, encoded)


@requires_codec('floatpred')
def test_floatpred_broadcast() -> None:
    """Test FloatPred encode with stride-0 and 0-D arrays."""
    # https://github.com/cgohlke/imagecodecs/issues/138
    # broadcast_to produces an array with stride 0; encode should not raise
    data = numpy.broadcast_to(numpy.float32(0.0), (16, 16))
    encoded = imagecodecs.floatpred_encode(data)
    decoded = imagecodecs.floatpred_decode(encoded)
    assert array_equal(decoded, numpy.zeros((16, 16), dtype=numpy.float32))
    with pytest.raises(ValueError):
        imagecodecs.floatpred_encode(numpy.array(1.0, numpy.float32))


@requires_codec('floatpred')
def test_imcd_readonly(tmp_path: pathlib.Path) -> None:
    """Test IMCD codecs do not write to read-only buffers."""
    data = numpy.arange(64, dtype=numpy.float32).reshape((8, 8))
    encoded = imagecodecs.floatpred_encode(data)
    filename = tmp_path / 'floatpred.bin'
    filename.write_bytes(encoded.tobytes())
    with (
        open(filename, 'rb') as fh,
        mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm,
    ):
        src = numpy.frombuffer(mm, dtype=numpy.float32).reshape((8, 8))
        assert not src.flags.writeable
        decoded = imagecodecs.floatpred_decode(src)
        with pytest.raises(ValueError):
            imagecodecs.delta_decode(data, out=src)
        del src
    assert array_equal(decoded, data)

    out = numpy.frombuffer(bytes(4), numpy.float32)
    with pytest.raises(ValueError):
        imagecodecs.float24_decode(b'\x3f\x00\x00', out=out)


@requires_codec('floatpred')
@parametrize('samples', [1, 3])
@parametrize('delta', [False, True])
def test_byteshuffle_float24(*, delta: bool, samples: int) -> None:
    """Test byteshuffle round-trip with itemsize=3."""
    encode = imagecodecs.byteshuffle_encode
    decode = imagecodecs.byteshuffle_decode

    # shape (17, 31, samples) of 3-byte void elements
    raw = RNG.integers(0, 256, (17, 31, samples, 3), dtype=numpy.uint8)
    data = raw.view(numpy.dtype('V3')).reshape(17, 31, samples)

    # axis=-2 places the item-axis at position 1 (31 items, samples channels)
    axis = -2
    encoded = encode(data, axis=axis, delta=delta)
    decoded = decode(encoded, axis=axis, delta=delta)
    assert decoded.tobytes() == data.tobytes()


@requires_codec('float24')
@parametrize(
    ('f3', 'f4', 'f3_expected'),
    [
        # +/-/signalling NaN
        ((0x7F, 0x80, 0x00), (0x7F, 0xC0, 0x00, 0x00), numpy.nan),
        ((0xFF, 0x80, 0x00), (0xFF, 0xC0, 0x00, 0x00), numpy.nan),
        ((0xFF, 0x80, 0x00), (0xFF, 0x80, 0x00, 0x01), numpy.nan),
        # +/- inf
        ((0x7F, 0x00, 0x00), (0x7F, 0x80, 0x00, 0x00), numpy.inf),
        ((0xFF, 0x00, 0x00), (0xFF, 0x80, 0x00, 0x00), -numpy.inf),
        # +/- zero
        ((0x00, 0x00, 0x00), (0x00, 0x00, 0x00, 0x00), 0.0),
        ((0x80, 0x00, 0x00), (0x80, 0x00, 0x00, 0x00), -0.0),
        # +/- one
        ((0x3F, 0x00, 0x00), (0x3F, 0x80, 0x00, 0x00), 1.0),
        ((0xBF, 0x00, 0x00), (0xBF, 0x80, 0x00, 0x00), -1.0),
        # pi
        ((0x40, 0x92, 0x20), (0x40, 0x49, 0x0F, 0xDB), 3.1416016),
        # pi, no rounding
        # ((0x40, 0x92, 0x1F), (0x40, 0x49, 0x0F, 0xDB), 3.141571),
        # pi * 10**-6
        ((0x2C, 0xA5, 0xA8), (0x36, 0x52, 0xD4, 0x27), 3.1415839e-06),
        # subnormal 1e-19
        ((0x00, 0x76, 0x0F), (0x1F, 0xEC, 0x1E, 0x4A), 1e-19),
        # overflow 1.85e19
        ((0x7F, 0x00, 0x00), (0x5F, 0x80, 0x5E, 0x9A), numpy.inf),
        # subnormal shift 0
        ((0x00, 0x80, 0x00), (0x20, 0x00, 0x00, 0x00), 1.0842022e-19),
        # encode normal to denormal with rounding
        ((0x00, 0x80, 0x00), (0x1F, 0xFF, 0xFF, 0xFF), 1.0842021e-19),
        # subnormal shift 1
        ((0x00, 0x40, 0x00), (0x1F, 0x80, 0x00, 0x00), 5.421011e-20),
        # minimum positive subnormal, shift 15
        ((0x00, 0x00, 0x01), (0x18, 0x80, 0x00, 0x00), 3.3087225e-24),
        # minimum positive normal
        ((0x01, 0x00, 0x00), (0x20, 0x80, 0x00, 0x00), 2.1684043e-19),
        # round minimum normal float32 to zero; 1.1754943508222875e-38
        ((0x00, 0x00, 0x00), (0x00, 0x80, 0x00, 0x00), 0.0),
        ((0x80, 0x00, 0x00), (0x80, 0x80, 0x00, 0x00), 0.0),
        # round largest denormal float32 to zero; 5.877471754111438e-39
        ((0x00, 0x00, 0x00), (0x00, 0x40, 0x00, 0x00), 0.0),
        ((0x80, 0x00, 0x00), (0x80, 0x40, 0x00, 0x00), 0.0),
    ],
)
@parametrize('byteorder', ['>', '<'])
@parametrize('mode', ['encode', 'decode'])
def test_float24(
    f3: tuple[int, int, int],
    f4: tuple[int, int, int, int],
    f3_expected: float,
    byteorder: Literal['>', '<'],
    mode: str,
) -> None:
    """Test float24 special numbers."""
    decode = imagecodecs.float24_decode
    encode = imagecodecs.float24_encode

    f3_bytes = bytes(f3)
    f4_bytes = bytes(f4)

    if byteorder == '<':
        f3_bytes = f3_bytes[::-1]

    if mode == 'decode':
        f3_decoded = decode(f3_bytes, byteorder=byteorder)[0]
        if numpy.isnan(f3_expected):
            assert numpy.isnan([f3_decoded])[0]
        elif f3_expected in {-numpy.inf, numpy.inf}:
            assert f3_decoded == f3_expected
        else:
            assert numpy.signbit(f3_decoded) == bool(f3[0] & 0x80)
            assert_allclose(f3_decoded, f3_expected, rtol=1e-5, atol=0)
    else:
        f4_array = numpy.frombuffer(f4_bytes, dtype='>f4').astype('=f4')
        f3_encoded = encode(f4_array, byteorder=byteorder)
        assert f3_encoded == f3_bytes


@requires_codec('float24')
@parametrize('byteorder', ['>', '<'])
def test_float24_roundtrip(byteorder: Literal['>', '<']) -> None:
    """Test all float24 numbers."""
    f3 = numpy.arange(2**24, dtype='>u4').view(numpy.uint8).reshape((-1, 4))
    if byteorder == '>':
        f3_bytes = f3[:, 1:].tobytes()
    else:
        f3_bytes = f3[:, :0:-1].tobytes()
    f3_decoded = imagecodecs.float24_decode(f3_bytes, byteorder=byteorder)
    f3_encoded = imagecodecs.float24_encode(f3_decoded, byteorder=byteorder)
    assert len(f3_bytes) == len(f3_encoded)
    # NaN payloads are not preserved
    nan = numpy.isnan(f3_decoded)
    src = numpy.frombuffer(f3_bytes, numpy.uint8).reshape((-1, 3))
    dst = numpy.frombuffer(f3_encoded, numpy.uint8).reshape((-1, 3))
    assert array_equal(src[~nan], dst[~nan])
    assert numpy.isnan(
        imagecodecs.float24_decode(f3_encoded, byteorder=byteorder)[nan]
    ).all()


@requires_codec('float24')
@parametrize(
    ('f4', 'rounding', 'f3'),
    [
        # mantissa carry increments exponent; 1.9999999 -> 2.0
        (0x3FFFFFFF, 'TONEAREST', b'\x40\x00\x00'),
        # mantissa carry from largest finite to INF
        (0x5F7FFFFF, 'TONEAREST', b'\x7f\x00\x00'),
        # overflow
        (0x71A00000, 'TONEAREST', b'\x7f\x00\x00'),
        (0x71A00000, 'TOWARDZERO', b'\x7e\xff\xff'),
        (0x71A00000, 'DOWNWARD', b'\x7e\xff\xff'),
        (0xF1A00000, 'UPWARD', b'\xfe\xff\xff'),
        (0xF1A00000, 'DOWNWARD', b'\xff\x00\x00'),
    ],
)
def test_float24_rounding_carry(f4: int, rounding: str, f3: bytes) -> None:
    """Test float24 rounding carries into exponent and overflows."""
    data = numpy.array([f4], dtype=numpy.uint32).view(numpy.float32)
    encoded = imagecodecs.float24_encode(
        data, byteorder='>', rounding=imagecodecs.FLOAT24.ROUND[rounding]
    )
    assert encoded == f3


@requires_codec('bfloat16')
@parametrize(
    ('value', 'encoded', 'decoded'),
    [
        (0.0, b'\x00\x00', 0.0),
        (-0.5, b'\x00\xbf', -0.5),
        (0.5, b'\x00\x3f', 0.5),
        (-1.0, b'\x80\xbf', -1.0),
        (1.0, b'\x80\x3f', 1.0),
        # (1 / 3, b'\xaa>', 0.332031250),  # truncate
        (1 / 3, b'\xab>', 0.333984375),  # round
        # (1.2, b'\x99?', 1.1953125),  # truncate
        (1.2, b'\x9a?', 1.203125),  # round
        (1.203125, b'\x9a?', 1.203125),
        (3.38e38, b'~\x7f', 3.3762391092936863e38),
        # (3.40e38, b'\x7f\x7f', 3.3895313892515355e+38),  # truncate
        (3.40e38, b'\x80\x7f', numpy.inf),  # round
        (numpy.nan, b'\xc0\x7f', numpy.nan),
        (-numpy.nan, b'\xc0\xff', -numpy.nan),
        (numpy.inf, b'\x80\x7f', numpy.inf),
        (-numpy.inf, b'\x80\xff', -numpy.inf),
    ],
)
@parametrize('byteorder', ['>', '<'])
def test_bfloat16(
    value: float, encoded: bytes, decoded: float, byteorder: Literal['>', '<']
) -> None:
    """Test bfloat16 codec."""
    if byteorder == '>':
        encoded = encoded[::-1]
    data = numpy.array([value], dtype=numpy.float32)
    assert imagecodecs.bfloat16_encode(data, byteorder=byteorder) == encoded
    assert array_equal(
        imagecodecs.bfloat16_decode(encoded, byteorder=byteorder)[0],
        decoded,
        equal_nan=True,
    )


@requires_codec('bfloat16')
@parametrize('byteorder', ['>', '<'])
def test_bfloat16_roundtrip(byteorder: Literal['>', '<']) -> None:
    """Test all bfloat16 numbers."""
    f2 = numpy.arange(2**16, dtype='>u2').view(numpy.uint8).reshape((-1, 2))
    if byteorder == '<':
        f2 = f2[:, ::-1]
    f2_bytes = f2.tobytes()
    f2_decoded = imagecodecs.bfloat16_decode(f2_bytes, byteorder=byteorder)
    f2_encoded = imagecodecs.bfloat16_encode(f2_decoded, byteorder=byteorder)
    assert len(f2_bytes) == len(f2_encoded)
    # NaN payloads are not preserved
    nan = numpy.isnan(f2_decoded)
    src = numpy.frombuffer(f2_bytes, numpy.uint8).reshape((-1, 2))
    dst = numpy.frombuffer(f2_encoded, numpy.uint8).reshape((-1, 2))
    assert array_equal(src[~nan], dst[~nan])
    assert numpy.isnan(
        imagecodecs.bfloat16_decode(f2_encoded, byteorder=byteorder)[nan]
    ).all()


@requires_codec('bfloat16')
def test_bfloat16_error() -> None:
    """Test bfloat16 error handling."""
    with pytest.raises(ValueError):
        imagecodecs.bfloat16_decode(b'\x00\x00\x00')


@requires_codec('eer')
def test_eer() -> None:
    """Test EER decoder."""
    encoded = b'\x03\x1b\xfc\xb1\x35\xfb'  # from EER specification
    assert imagecodecs.eer_check(encoded) is None

    im = imagecodecs.eer_decode(encoded, (1, 312), 7, 1, 1)
    assert im[0, 3]
    assert im[0, 17]  # 17 = 3 + 13 + 1
    assert im[0, 233]  # 233 = 3 + 13 + 127 + 88 + 2
    assert im[0, 311]  # 311 = 3 + 13 + 127 + 88 + 77 + 3

    im = imagecodecs.eer_decode(encoded, (20, 16), 7, 1, 1)
    assert im[0, 3]
    assert im[1, 1]  # 17 // 16, 17 % 16
    assert im[14, 9]  # 233 // 16, 233 % 16
    assert im[19, 7]  # 311 // 16, 311 % 16

    with pytest.raises(RuntimeError):
        # shape too small
        im = imagecodecs.eer_decode(encoded, (19, 15), 7, 1, 1)

    with pytest.raises(ValueError):
        # skipbits < 4
        imagecodecs.eer_decode(encoded, (20, 16), 3, 4, 4)

    # integer out is zeroed
    im = imagecodecs.eer_decode(encoded, (20, 16), 7, 1, 1)
    out = imagecodecs.eer_decode(encoded, (20, 16), 7, 1, 1, out=320)
    assert array_equal(out, im)

    # bool out accumulates but stays 0 or 1
    imagecodecs.eer_decode(encoded, (20, 16), 7, 1, 1, out=out)
    assert out.view(numpy.uint8).max() == 1


@requires_codec('eer')
def test_eer_superres() -> None:
    """Test EER decoder superresolution mode."""
    encoded = b'\x03\x1b\xfc\xb1\x35\xfb'  # from EER specification

    im = imagecodecs.eer_decode(encoded, (40, 32), 7, 1, 1, superres=1)
    assert im[0, 7]
    assert im[3, 3]
    assert im[29, 18]
    assert im[39, 14]

    out = numpy.ones((40, 32), numpy.uint16)
    imagecodecs.eer_decode(encoded, (40, 32), 7, 1, 1, superres=1, out=out)
    assert out[0, 7] == 2
    assert out[3, 3] == 2
    assert out[29, 18] == 2
    assert out[39, 14] == 2

    with pytest.raises(ValueError):
        # shape not compatible with superresolution
        im = imagecodecs.eer_decode(encoded, (40, 33), 7, 1, 1, superres=1)

    with pytest.raises(RuntimeError):
        # shape too small
        im = imagecodecs.eer_decode(encoded, (40, 30), 7, 1, 1, superres=1)


@requires_codec('eer')
def test_eer_last_code() -> None:
    """Test EER decoder reads code ending exactly at end of stream."""
    # https://github.com/cgohlke/imagecodecs/pull/162
    # 7-bit skip of 127 without event, then 9-bit code with skip 0:
    # one event at the last pixel, its code ending at the last bit
    encoded = b'\x7f\x00'

    im = imagecodecs.eer_decode(encoded, (1, 128), 7, 1, 1)
    assert im[0, 127]
    assert im.sum() == 1

    out = numpy.zeros((1, 128), numpy.uint16)
    imagecodecs.eer_decode(encoded, (1, 128), 7, 1, 1, out=out)
    assert out[0, 127] == 1
    assert out.sum() == 1


@requires_data
@requires_codec('eer')
@parametrize('superres', [0, 1, 2])
def test_eer_example(superres: int) -> None:
    """Test EER decoder with real image."""
    if IS_32BIT and superres == 2:
        pytest.skip('test too large for 32-bit')
    with open(datapath('eer/eer.bin'), 'rb') as fh:
        encoded = fh.read()
    size = 4096 << superres
    decoded = imagecodecs.eer_decode(
        encoded, (size, size), 7, 2, 2, superres=superres
    )
    assert tifffile is not None
    expected = tifffile.imread(datapath('eer/eer.tif'), key=superres)
    assert array_equal(decoded, expected)


@parametrize('dtype', ['u1', 'f4'])
@parametrize('kind', ['crc32', 'adler32', 'fletcher32', 'lookup3', 'h5crc'])
def test_checksum_roundtrip(kind: str, dtype: DTypeLike) -> None:
    """Test checksum functions are deterministic and detect corruption."""
    if kind in {'crc32', 'adler32'}:
        if imagecodecs.ZLIBNG.available:
            fn = (
                imagecodecs.zlibng_crc32
                if kind == 'crc32'
                else imagecodecs.zlibng_adler32
            )
        elif imagecodecs.DEFLATE.available:
            fn = (
                imagecodecs.deflate_crc32
                if kind == 'crc32'
                else imagecodecs.deflate_adler32
            )
        elif imagecodecs.ZLIB.available:
            fn = (
                imagecodecs.zlib_crc32
                if kind == 'crc32'
                else imagecodecs.zlib_adler32
            )
        else:
            pytest.skip('ZLIB missing')
    elif not imagecodecs.H5CHECKSUM.available:
        pytest.skip('H5CHECKSUM missing')
    elif kind == 'fletcher32':
        fn = imagecodecs.h5checksum_fletcher32
    elif kind == 'lookup3':
        fn = imagecodecs.h5checksum_lookup3
    else:
        fn = imagecodecs.h5checksum_crc

    data = numpy.arange(255, dtype=dtype).reshape((15, 17))[1:14, 2:15]
    buf = data.tobytes()
    checksum = fn(buf)
    assert fn(buf) == checksum  # deterministic
    corrupted = bytearray(buf)
    corrupted[10] ^= 0xFF
    assert fn(bytes(corrupted)) != checksum  # detects corruption


@requires_codec('quantize')
@parametrize('mode', ['bitgroom', 'granularbr', 'bitround', 'scale'])
@parametrize('dtype', ['f4', 'f8'])
def test_quantize_roundtrip(mode: Any, dtype: DTypeLike) -> None:
    """Test quantize roundtrips."""
    nsd = 12
    atol = 0.006
    if mode == 'bitgroom':
        nsd = (nsd - 1) // 3  # bits = math.ceil(nsd * 3.32) + 1
    if dtype == 'f4':
        nsd //= 2
        atol = 0.5
    data = numpy.linspace(-2.1, 31.4, 51, dtype=dtype).reshape((3, 17))
    encoded = imagecodecs.quantize_encode(data, mode, nsd)
    out = data.copy()
    imagecodecs.quantize_encode(data, mode, nsd, out=out)
    assert array_equal(out, encoded)
    assert_allclose(data, encoded, atol=atol)


@requires_codec('quantize')
@parametrize('nsd', [1, 4])
@parametrize('dtype', ['f4', 'f8'])
def test_quantize_bitround(dtype: DTypeLike, nsd: int) -> None:
    """Test BitRound quantize encode and that decode raises for lossy mode."""
    data = numpy.linspace(-2.1, 31.5, 51, dtype=dtype).reshape((3, 17))
    encoded = imagecodecs.quantize_encode(data, 'bitround', nsd)
    assert encoded.shape == data.shape
    assert encoded.dtype == data.dtype
    with pytest.raises(imagecodecs.QuantizeError):
        imagecodecs.quantize_decode(encoded, 'bitround', nsd)


@requires_codec('quantize')
@parametrize('nsd', [1, 4])
@parametrize('dtype', ['f4', 'f8'])
def test_quantize_scale(dtype: DTypeLike, nsd: int) -> None:
    """Test Scale quantize encode and that decode raises for lossy mode."""
    data = numpy.linspace(-2.1, 31.4, 51, dtype=dtype).reshape((3, 17))
    encoded = imagecodecs.quantize_encode(data, 'scale', nsd)
    assert encoded.shape == data.shape
    assert encoded.dtype == data.dtype
    with pytest.raises(imagecodecs.QuantizeError):
        imagecodecs.quantize_decode(encoded, 'scale', nsd)


@requires_codec('h5checksum')
def test_checksum_fletcher32() -> None:
    """Test h5checksum_fletcher32 function."""
    data = (
        b'w\x07\x00\x00\x00\x00\x00\x00\x85\xf6\xff\xff\xff\xff\xff\xff'
        b'i\x07\x00\x00\x00\x00\x00\x00\x94\xf6\xff\xff\xff\xff\xff\xff'
        b'\x88\t\x00\x00\x00\x00\x00\x00i\x03\x00\x00\x00\x00\x00\x00'
        b'\x93\xfd\xff\xff\xff\xff\xff\xff\xc3\xfc\xff\xff\xff\xff\xff\xff'
        b"'\x02\x00\x00\x00\x00\x00\x00\xba\xf7\xff\xff\xff\xff\xff\xff"
    )
    checksum = int.from_bytes(b'\xfd%\x86d', 'little')  # 1686513149
    assert array_equal(
        numpy.frombuffer(data, dtype='<i8'),
        [1911, -2427, 1897, -2412, 2440, 873, -621, -829, 551, -2118],
    )
    assert imagecodecs.h5checksum_fletcher32(data) == checksum


@requires_codec('h5checksum')
def test_checksum_lookup3() -> None:
    """Test h5checksum_lookup3 function."""
    from imagecodecs import h5checksum_lookup3 as lookup3

    data = b'Four score and seven years ago'
    assert lookup3(data) == 0x17770551
    assert lookup3(data, 0xDEADBEEF) != lookup3(data)
    assert lookup3(data, 1230) == 0x0EE25AD7

    raw = (
        b'\x00\x08\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xf7\x17\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b"\xee'\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00"
        b'\xe57\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xdcG\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xd3W\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xcag\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xc1w\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xb8\x87\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xaf\x97\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\xa6\xa7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\x9d\xb7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\x94\xc7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\x8b\xd7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'\x82\xe7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
        b'y\xf7\x00\x00\x00\x00\x00\x00\xf7\x0f\x00\x00\x00\x00\x00\x00'
    )
    prefix = b'FADB\x00\x01\xcf\x01\x00\x00\x00\x00\x00\x00'
    assert lookup3(prefix + raw) == int.from_bytes(b'n\x96\x07\x85', 'little')


@requires_codec('h5checksum')
def test_h5checksum_lookup3() -> None:
    """Test h5checksum_lookup3 function."""
    from imagecodecs import h5checksum_lookup3 as lookup3

    assert lookup3(b'', 0) == 0xDEADBEEF
    assert lookup3(b'', 0xDEADBEEF) == 0xBD5B7DDE
    assert lookup3(b'Four score and seven years ago', 0) == 0x17770551
    assert lookup3(b'Four score and seven years ago', 1) == 0xCD628161
    assert lookup3(b'jenkins', 0) == 0xC0E7DF9

    checksum_list = [0]
    for _ in range(9):
        checksum = lookup3(b'', checksum_list[-1])
        assert checksum not in checksum_list
        checksum_list.append(checksum)

    a = numpy.frombuffer(b'Four score and seven years ago', dtype=numpy.uint8)
    assert lookup3(a, 0) == 0x17770551


@requires_codec('h5checksum')
def test_h5checksum_other() -> None:
    """Test h5checksum metadata and hash_string functions."""
    from imagecodecs import h5checksum_hash_string, h5checksum_metadata

    assert h5checksum_metadata(b'', 0) == 3735928559
    assert h5checksum_hash_string(b'') == 5381
    assert h5checksum_hash_string(b'', 5381) == 5381

    data = b'Four score and seven years ago'
    assert h5checksum_metadata(data) == 393676113
    assert h5checksum_hash_string(data) == 316074956
    assert h5checksum_hash_string(memoryview(data)) == 316074956
    assert (
        h5checksum_hash_string(data[10:], h5checksum_hash_string(data[:10]))
        == 316074956
    )
    with pytest.raises(ValueError):
        h5checksum_hash_string(b'ab\x00c')


@requires_codec('h5checksum')
def test_h5checksum_edge_cases() -> None:
    """Test h5checksum empty input, running values, and value range."""
    from imagecodecs import (
        h5checksum_crc,
        h5checksum_fletcher32,
        h5checksum_lookup3,
    )

    assert h5checksum_fletcher32(b'') == 0
    assert h5checksum_crc(b'') == 0
    assert h5checksum_lookup3(b'') == 3735928559

    data = bytes(range(256)) * 3
    crc = h5checksum_crc(data)
    assert h5checksum_crc(data[100:], h5checksum_crc(data[:100])) == crc
    assert h5checksum_crc(b'abc') != 891568578  # not zlib CRC-32

    with pytest.raises(ValueError):
        h5checksum_fletcher32(data, 1)
    assert h5checksum_lookup3(data, -1) == h5checksum_lookup3(data, 2**32 - 1)


@parametrize('value', [None, 2])
@parametrize('kind', ['crc32', 'adler32'])
@parametrize('codec', ['zlib', 'zlibng', 'deflate', 'isal'])
def test_zlib_checksums(codec: str, kind: str, value: int | None) -> None:
    """Test crc32 and adler32 checksum functions."""
    skip_codec_unavailable(codec)

    args = () if value is None else (value,)
    data = b'Four score and seven years ago'
    expected = getattr(zlib, kind)(data, *args) & 0xFFFFFFFF
    checksum = getattr(imagecodecs, codec + '_' + kind)(data, *args)
    assert checksum == expected


@requires_codec('deflate')
@parametrize('length', [1, 22, 23, 30, 31, 32, 33])
def test_deflate_adler32_short(length: int) -> None:
    """Test DEFLATE codec writes correct Adler-32 for short input."""
    # MSVC 19.52 miscompiles adler32_x86_avx2_vnni for length < 32
    # https://github.com/ebiggers/libdeflate/issues/510
    data = b'\xff' * length
    assert imagecodecs.deflate_adler32(data) == zlib.adler32(data)
    encoded = imagecodecs.deflate_encode(data)
    assert zlib.decompress(encoded) == data
    assert imagecodecs.deflate_decode(encoded) == data


@requires_codec('lzo')
def test_lzo_decode() -> None:
    """Test LZO decoder."""
    decode = imagecodecs.lzo_decode

    assert imagecodecs.lzo_check(b'\x11\x00\x00') is None
    assert decode(b'\x11\x00\x00', out=0) == b''
    assert decode(b'\x11\x00\x00', out=10) == b''
    assert decode(b'\x12  \x1e\x00\x00\x11\x00\x00', out=65) == b' ' * 64
    assert (
        decode(
            b'\x02      \x0b\x10\x00\x0c               \x11\x00\x00', out=64
        )
        == b' ' * 64
    )
    assert (
        decode(b'\x15a\x01\x0ca \x1b\x0c\x00\x11\x00\x00', out=64)
        == b'a\01\fa' * 16
    )

    # with header
    assert decode(b'\xf0\x00\x00\x00\x00\x11\x00\x00', header=True) == b''
    assert (
        decode(b'\xf1\x00\x00\x00@\x12  \x1e\x00\x00\x11\x00\x00', header=True)
        == b' ' * 64
    )

    with pytest.raises(imagecodecs.LzoError):
        decode(b'\x15a\x01\x0ca \x1b\x0c\x00\x11\x00\x00', out=63)
    with pytest.raises(TypeError):
        decode(b'\x11\x00\x00')


@requires_codec('lzo')
def test_lzo_decode_header() -> None:
    """Test LZO decoding with header."""
    from imagecodecs import lzo_decode

    assert (
        lzo_decode(
            b'\xf1\x00\x00\x00@\x15a\x01\x0ca \x1b\x0c\x00\x11\x00\x00',
            header=True,
        )
        == b'a\01\fa' * 16
    )


@requires_data
@requires_codec('lzw')
def test_lzw_corrupt() -> None:
    """Test LZW decoder with corrupt stream."""
    # reported by S Richter on 2020.2.17
    filename = datapath('corrupt.lzw.bin')
    with open(filename, 'rb') as fh:
        encoded = fh.read()
    assert imagecodecs.lzw_check(encoded)
    with pytest.raises(RuntimeError):
        imagecodecs.lzw_decode(encoded, out=655360)


@requires_codec('lzw')
def test_lzw_msb() -> None:
    """Test LZW decoder with MSB."""
    # TODO: add test_lzw_lsb
    decode = imagecodecs.lzw_decode
    for encoded, decoded in [
        (
            (
                b'\x80\x1c\xcc\'\x91\x01\xa0\xc2m6\x99NB\x03\xc9\xbe\x0b'
                b'\x07\x84\xc2\xcd\xa68|"\x14 3\xc3\xa0\xd1c\x94\x02\x02\x80'
            ),
            b'say hammer yo hammer mc hammer go hammer',
        ),
        (
            (
                b'\x80\x18M\xc6A\x01\xd0\xd0e\x10\x1c\x8c\xa73\xa0\x80\xc7\x02'
                b'\x10\x19\xcd\xe2\x08\x14\x10\xe0l0\x9e`\x10\x10\x80'
            ),
            b'and the rest can go and play',
        ),
        (
            b'\x80\x18\xcc&\xe19\xd0@t7\x9dLf\x889\xa0\xd2s',
            b"can't touch this",
        ),
        (b'\x80@@', b''),
    ]:
        assert imagecodecs.lzw_check(encoded)
        assert decode(encoded) == decoded
        assert imagecodecs.lzw_info(encoded) == {
            '_codec': 'lzw',
            'size': len(decoded),
        }


@requires_data
@requires_codec('lzw', 'delta')
@parametrize('output', ['new', 'size', 'ndarray', 'bytearray'])
def test_lzw_decode(output: str) -> None:
    """Test LZW decoder of input with horizontal differencing."""
    decode = imagecodecs.lzw_decode
    delta_decode = imagecodecs.delta_decode
    encoded = readfile('bytes.lzw_horizontal.bin')
    bytesimg = numpy.frombuffer(readfile('bytes.bin'), 'uint8').reshape(
        (16, 16)
    )
    assert imagecodecs.lzw_check(encoded)
    decoded_size = bytesimg.nbytes
    decoded: Any

    if output == 'new':
        decoded = decode(encoded)
        decoded = numpy.frombuffer(decoded, 'uint8').reshape((16, 16))
        delta_decode(decoded, out=decoded, axis=-1)
        assert array_equal(bytesimg, decoded)
    elif output == 'size':
        decoded = decode(encoded, out=decoded_size)
        decoded = numpy.frombuffer(decoded, 'uint8').reshape((16, 16))
        delta_decode(decoded, out=decoded, axis=-1)
        assert array_equal(bytesimg, decoded)
        # with pytest.raises(RuntimeError):
        assert decode(encoded, out=decoded_size) == decode(encoded)
    elif output == 'ndarray':
        decoded = numpy.zeros_like(bytesimg)
        decode(encoded, out=decoded.reshape(-1))
        delta_decode(decoded, out=decoded, axis=-1)
        assert array_equal(bytesimg, decoded)
    elif output == 'bytearray':
        decoded = bytearray(decoded_size)
        decode(encoded, out=decoded)
        decoded = numpy.frombuffer(decoded, 'uint8').reshape((16, 16))
        delta_decode(decoded, out=decoded, axis=-1)
        assert array_equal(bytesimg, decoded)


@requires_data
@requires_codec('lzw')
def test_lzw_decode_image_noeoi() -> None:
    """Test LZW decoder of input without EOI 512x512u2."""
    decode = imagecodecs.lzw_decode
    filename = datapath('image_noeoi.lzw.bin')
    with open(filename, 'rb') as fh:
        encoded = fh.read()
    filename = datapath('image_noeoi.bin')
    with open(filename, 'rb') as fh:
        decoded_known = fh.read()
    assert imagecodecs.lzw_check(encoded)
    # new output
    decoded = decode(encoded)
    assert decoded == decoded_known
    # provide output
    decoded = bytearray(len(decoded))
    decode(encoded, out=decoded)
    assert decoded == decoded_known
    # truncated output
    decoded = bytearray(100)
    decode(encoded, out=decoded)
    assert decoded == decoded_known[:100]

    if tifffile is None or not imagecodecs.TIFF.available:
        return

    def data() -> Generator[Any, Any, Any]:
        yield encoded

    with io.BytesIO() as fh1:
        tifffile.imwrite(
            fh1,
            data(),
            shape=(512, 512),
            dtype=numpy.uint16,
            compression='lzw',
            predictor='horizontal',
            rowsperstrip=512,
        )
        fh1.seek(0)
        im0 = tifffile.imread(fh1)
        im1 = imagecodecs.tiff_decode(fh1.getvalue())
        assert array_equal(im0, im1)


@requires_data
@requires_codec('openzl')
def test_openzl() -> None:
    """Test openzl decode with existing input."""
    # zli compress --profile le-u16 rgb_u2.bin --output rgb_u2.zl
    with open(datapath('rgb_u2.zl'), 'rb') as fh:
        encoded = fh.read()

    assert imagecodecs.openzl_check(encoded)
    decoded = imagecodecs.openzl_decode(encoded)
    assert len(decoded) == 5952  # 32x31x3 uint16
    im = numpy.frombuffer(decoded, 'uint16').reshape((32, 31, 3))
    assert im.sum(dtype=numpy.uint64) == 6182184

    with pytest.raises(imagecodecs.OpenzlError):
        imagecodecs.openzl_decode(encoded[:-1])

    with pytest.raises(NotImplementedError):
        imagecodecs.openzl_encode(decoded)


@requires_data
@requires_codec('lz4h5')
def test_lz4h5() -> None:
    """Test lz4h5 codec with input from HDF5."""
    # https://github.com/cgohlke/imagecodecs/issues/126
    # with (
    #     h5py.File('h5ex_d_nplz4.h5', 'r') as h5,
    #     open('lz4h5.bin', 'wb') as fh,
    # ):
    #     filter_mask, chunk = ds.id.read_direct_chunk(
    #         ds.id.get_chunk_info(0).chunk_offset
    #     )
    #     fh.write(chunk)
    with open(datapath('lz4h5.bin'), 'rb') as fh:
        data = fh.read()
    assert len(data) == 4792  # why this large?

    decoded = imagecodecs.lz4h5_decode(data)
    assert len(decoded) == 2048  # 16x32 uint32
    assert decoded[:8] == b'\x00\x00\x00\x00\xff\xff\xff\xff'
    encoded = imagecodecs.lz4h5_encode(decoded)
    assert len(encoded) in {1507, 1508}
    assert decoded == imagecodecs.lz4h5_decode(encoded)

    with pytest.raises(imagecodecs.Lz4h5Error):
        imagecodecs.lz4h5_decode(data[:-1])

    # https://github.com/cgohlke/imagecodecs/issues/168
    for blocksize in (0, 0.5, -1):
        with pytest.raises(ValueError):
            imagecodecs.lz4h5_encode(
                decoded, blocksize=blocksize  # type: ignore[arg-type]
            )


@parametrize('output', ['new', 'bytearray', 'out', 'size', 'excess', 'trunc'])
@parametrize('length', [0, 2, 31 * 33 * 3])
@parametrize('func', ['encode', 'decode'])
@parametrize(
    'codec',
    [
        'bitshuffle',
        'brotli',
        'blosc',
        'blosc2',
        'bz2',
        'chunked',
        'deflate',
        'gzip',
        'isal',
        'isal_gzip',
        'lz4',
        'lz4h',
        'lz4h5',
        'lz4f',
        'lzf',
        'lzfse',
        'lzham',
        'lzma',
        'lzw',
        'snappy',
        'szip',
        'zlib',
        'zlibng',
        'zopfli',
        'zstd',
        'zstd1',
    ],
)
@filterwarnings('ignore: PY_SSIZE_T_CLEAN')
def test_compressors(codec: str, func: str, output: str, length: int) -> None:
    """Test various non-image codecs."""
    if length:
        data = RNG.integers(255, size=length, dtype=numpy.uint8).tobytes()
    else:
        data = b''

    level = None
    if not getattr(
        imagecodecs,
        {'lz4h': 'LZ4', 'isal_gzip': 'ISAL'}.get(codec, codec.upper()),
    ).available:
        pytest.skip(f'{codec} missing')
    encode: Any
    decode: Any
    match codec:
        case 'bitshuffle':
            if bitshuffle is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.bitshuffle_encode
            decode = imagecodecs.bitshuffle_decode
            check = imagecodecs.bitshuffle_check
            encoded = bitshuffle.bitshuffle(
                numpy.frombuffer(data, 'uint8')
            ).tobytes()
        case 'blosc':
            if blosc is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.blosc_encode
            decode = imagecodecs.blosc_decode
            check = imagecodecs.blosc_check
            level = 9
            encoded = blosc.compress(data, clevel=level, typesize=1)
        case 'blosc2':
            if blosc2 is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.blosc2_encode
            decode = imagecodecs.blosc2_decode
            check = imagecodecs.blosc2_check
            level = 5
            encoded = blosc2.compress2(data, clevel=level, typesize=8)
        case 'brotli':
            if brotli is None:
                pytest.skip(f'{codec} missing')
            if func == 'encode' and length == 0:
                # TODO: why?
                pytest.skip(
                    'xfail - python-brotli returns different valid results'
                )
            encode = imagecodecs.brotli_encode
            decode = imagecodecs.brotli_decode
            check = imagecodecs.brotli_check
            level = 5
            encoded = brotli.compress(data, quality=level)
        case 'bz2':
            if bz2 is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.bz2_encode
            decode = imagecodecs.bz2_decode
            check = imagecodecs.bz2_check
            level = 9
            encoded = bz2.compress(data, compresslevel=level)
        case 'chunked':
            encode = imagecodecs.chunked_encode
            decode = imagecodecs.chunked_decode
            check = imagecodecs.chunked_check
            level = 5
            if length == 0:
                pytest.skip('chunked does not support empty input')
            encoded = encode(data, level=level)
        case 'deflate':
            encode = imagecodecs.deflate_encode
            decode = imagecodecs.deflate_decode
            check = imagecodecs.deflate_check
            level = 8
            # TODO: use a 3rd party libdeflate wrapper
            # encoded = deflate.compress(data, level)
            encoded = encode(data, level)
        case 'gzip':
            encode = imagecodecs.gzip_encode
            decode = imagecodecs.gzip_decode
            check = imagecodecs.gzip_check
            level = 8
            encoded = encode(data, level)
            # encoded = gzip.compress(data, level)
        case 'isal':
            encode = imagecodecs.isal_encode
            decode = imagecodecs.isal_decode
            check = imagecodecs.isal_check
            level = 2
            encoded = encode(data, level)
        case 'isal_gzip':
            encode = functools.partial(imagecodecs.isal_encode, gzip=True)
            decode = imagecodecs.isal_decode
            check = imagecodecs.isal_check
            level = 2
            encoded = encode(data, level)
        case 'lz4':
            if lz4 is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.lz4_encode
            decode = imagecodecs.lz4_decode
            check = imagecodecs.lz4_check
            level = 1
            encoded = lz4.block.compress(data, store_size=False)
        case 'lz4f':
            if lz4 is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.lz4f_encode
            decode = imagecodecs.lz4f_decode
            check = imagecodecs.lz4f_check
            level = 0
            encoded = lz4.frame.compress(data)
        case 'lz4h':
            if lz4 is None:
                pytest.skip(f'{codec} missing')
            encode = functools.partial(imagecodecs.lz4_encode, header=True)
            decode = functools.partial(imagecodecs.lz4_decode, header=True)
            check = imagecodecs.lz4_check
            level = 1
            encoded = lz4.block.compress(data, store_size=True)
        case 'lz4h5':
            encode = imagecodecs.lz4h5_encode
            decode = imagecodecs.lz4h5_decode
            check = imagecodecs.lz4h5_check
            level = 1
            encoded = encode(data)
        case 'lzf':
            if lzf is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.lzf_encode
            decode = imagecodecs.lzf_decode
            check = imagecodecs.lzf_check
            encoded = lzf.compress(data, ((len(data) * 33) >> 5) + 1)
            if encoded is None:
                pytest.skip("xfail - lzf can't compress empty input")
        case 'lzfse':
            if lzfse is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.lzfse_encode
            decode = imagecodecs.lzfse_decode
            check = imagecodecs.lzfse_check
            encoded = lzfse.compress(data)
        case 'lzham':
            # TODO: test against pylzham?
            encode = imagecodecs.lzham_encode
            decode = imagecodecs.lzham_decode
            check = imagecodecs.lzham_check
            level = 5
            encoded = encode(data, level)
        case 'lzma':
            if lzma is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.lzma_encode
            decode = imagecodecs.lzma_decode
            check = imagecodecs.lzma_check
            level = 6
            encoded = lzma.compress(data)
        case 'lzw':
            encode = imagecodecs.lzw_encode
            decode = imagecodecs.lzw_decode
            check = imagecodecs.lzw_check
            encoded = encode(data)
        case 'snappy':
            if snappy is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.snappy_encode
            decode = imagecodecs.snappy_decode
            check = imagecodecs.snappy_check
            level = 1
            encoded = snappy.compress(data)
        case 'szip':
            szip_params: dict[str, Any] = {
                'options_mask': 141,
                'pixels_per_block': 32,
                'bits_per_pixel': 8,
                'pixels_per_scanline': 256,
                'header': True,
            }
            encode = functools.partial(imagecodecs.szip_encode, **szip_params)
            decode = functools.partial(imagecodecs.szip_decode, **szip_params)
            check = imagecodecs.szip_check
            encoded = encode(data)
        case 'zlib':
            if zlib is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.zlib_encode
            decode = imagecodecs.zlib_decode
            check = imagecodecs.zlib_check
            level = 5
            encoded = zlib.compress(data, level)
        case 'zlibng':
            if zlib is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.zlibng_encode
            decode = imagecodecs.zlibng_decode
            check = imagecodecs.zlibng_check
            level = 5
            encoded = zlib.compress(data, level)
        case 'zopfli':
            if zopfli is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.zopfli_encode
            decode = imagecodecs.zopfli_decode
            check = imagecodecs.zopfli_check
            level = 1
            c = zopfli.ZopfliCompressor(zopfli.ZOPFLI_FORMAT_ZLIB)
            encoded = c.compress(data) + c.flush()
        case 'zstd1':
            encode = imagecodecs.zstd1_encode
            decode = imagecodecs.zstd1_decode
            check = imagecodecs.zstd1_check
            level = 5
            encoded = encode(data, level=level, itemsize=1)
        case 'zstd':
            if zstd is None:
                pytest.skip(f'{codec} missing')
            encode = imagecodecs.zstd_encode
            decode = imagecodecs.zstd_decode
            check = imagecodecs.zstd_check
            level = 5
            encoded = zstd.compress(data, level)
        case _:
            raise ValueError(codec)

    assert check(encoded) in {None, True}

    if level is None:

        def encode_nolevel(
            data: Any,
            level: Any,
            encode: Callable[..., Any] = encode,
            **kwargs: Any,
        ) -> Any:
            del level
            return encode(data, **kwargs)

        encode = encode_nolevel

    match func:
        case 'encode':
            size = len(encoded)
            match output:
                case 'new':
                    assert encoded == encode(data, level)
                case 'bytearray':
                    ret = encode(data, level, out=bytearray)
                    assert encoded == ret
                case 'size':
                    if codec == 'lz4f':
                        pytest.skip(
                            'xfail - LZ4F_compressFrame cannot compress '
                            'to exact output size'
                        )
                        # encode(data, level, out=size)
                    elif codec == 'gzip':
                        ret = encode(data, level, out=size + 9)
                    elif codec == 'isal':
                        # bug in isal ?
                        ret = encode(data, level, out=max(size, 14))
                    else:
                        ret = encode(data, level, out=size)
                    assert encoded == ret[:size]
                case 'out':
                    if codec == 'lz4f':
                        pytest.skip(
                            'xfail - LZ4F_compressFrame cannot compress '
                            'to exact output size'
                        )
                        # out = bytearray(size)
                    elif codec in {'zstd', 'zstd1', 'chunked'}:
                        out = bytearray(max(size, 64))
                    # elif codec == 'blosc':
                    #     out = bytearray(max(size, 17))  # bug in blosc ?
                    elif codec == 'lzf':
                        out = bytearray(size + 1)  # bug in liblzf ?
                    elif codec == 'isal':
                        out = bytearray(max(size, 14))  # bug in isal ?
                    elif codec == 'gzip':
                        out = bytearray(size + 9)
                    else:
                        out = bytearray(size)
                    ret = encode(data, level, out=out)
                    assert encoded == out[:size]
                    assert encoded == ret
                case 'excess':
                    out = bytearray(size + 1021)
                    ret = encode(data, level, out=out)
                    if codec in {'blosc', 'blosc2'}:
                        assert data == decode(ret)
                    else:
                        assert ret == out[:size]
                        assert encoded == ret
                case 'trunc':
                    size = max(0, size - 1)
                    out = bytearray(size)
                    if size == 0 and codec == 'bitshuffle':
                        assert encode(data, level, out=out) == b''
                    else:
                        with pytest.raises(RuntimeError):
                            encode(data, level, out=out)
                case _:
                    raise ValueError(output)
        case 'decode':
            size = len(data)
            match output:
                case 'new':
                    assert data == decode(encoded)
                case 'bytearray':
                    ret = decode(encoded, out=bytearray)
                    assert data == ret
                case 'size':
                    ret = decode(encoded, out=size)
                    assert data == ret
                case 'out':
                    out = bytearray(size)
                    ret = decode(encoded, out=out)
                    assert data == out
                    assert data == ret
                case 'excess':
                    out = bytearray(size + 1021)
                    ret = decode(encoded, out=out)
                    assert data == out[:size]
                    assert data == ret
                case 'trunc':
                    size = max(0, size - 1)
                    out = bytearray(size)
                    if length == 0 or codec in {
                        'bz2',
                        'lzma',
                        'lz4f',
                        'lzfse',
                        'lzw',
                    }:
                        decode(encoded, out=out)
                        assert data[:size] == out
                    else:
                        # most codecs don't support truncated output
                        with pytest.raises(RuntimeError):
                            decode(encoded, out=out)
                case _:
                    raise ValueError(output)
        case _:
            raise ValueError(func)


@parametrize(
    'codec',
    [
        'aec',
        'bitshuffle',
        'blosc',
        'blosc2',
        'brotli',
        'bz2',
        'chunked',
        'deflate',
        'gzip',
        'isal',
        'lz4',
        'lz4f',
        'lz4h5',
        'lzf',
        'lzfse',
        'lzham',
        'lzma',
        'lzw',
        'packbits',
        'pglz',
        'snappy',
        'szip',
        'zlib',
        'zlibng',
        'zstd',
        'zstd1',
        'zopfli',
    ],
)
def test_decode_typed_output(codec: str) -> None:
    """Test byte decoders with typed contiguous output buffers."""
    skip_codec_unavailable(codec)
    encode = getattr(imagecodecs, f'{codec}_encode')
    decode = getattr(imagecodecs, f'{codec}_decode')

    data = image_data('gray', numpy.uint16).squeeze()
    src: Any = data
    kwargs: dict[str, Any] = {}
    if codec == 'aec':
        kwargs = {'bitspersample': 16}
    elif codec == 'bitshuffle':
        # bytes path; ndarray input returns ndarray
        src = data.tobytes()
        kwargs = {'itemsize': 2}
    elif codec == 'pglz':
        kwargs = {'header': True}
    elif codec == 'szip':
        kwargs = imagecodecs.szip_params(data)
    encoded = encode(src, **kwargs)

    # numpy array
    out: Any = numpy.zeros_like(data)
    decoded = decode(encoded, out=out, **kwargs)
    assert numpy.shares_memory(decoded, out)
    assert decoded.dtype == numpy.uint8
    assert decoded.shape == (data.nbytes,)
    assert array_equal(out, data)

    # larger numpy array
    out = numpy.zeros(data.size + 3, data.dtype)
    decoded = decode(encoded, out=out, **kwargs)
    assert decoded.dtype == numpy.uint8
    assert decoded.shape == (data.nbytes,)
    assert array_equal(out[: data.size], data.reshape(-1))

    # larger non-numpy typed buffer
    out = array.array('H', bytes(data.nbytes + 4))
    decoded = decode(encoded, out=out, **kwargs)
    assert len(decoded) == data.nbytes
    assert bytes(decoded) == data.tobytes()

    # read-only output
    out = numpy.zeros_like(data)
    out.flags.writeable = False
    with pytest.raises((ValueError, BufferError)):
        decode(encoded, out=out, **kwargs)

    # non-contiguous output
    out = numpy.zeros((data.size, 2), data.dtype)[:, 0]
    with pytest.raises((ValueError, TypeError)):
        decode(encoded, out=out, **kwargs)


@requires_codec('bitshuffle')
@parametrize('dtype', ['bytes', 'ndarray'])
@parametrize('itemsize', [1, 2, 4, 8])
@parametrize('blocksize', [0, 8, 64])
def test_bitshuffle_roundtrip(
    dtype: DTypeLike, itemsize: int, blocksize: int
) -> None:
    """Test Bitshuffle codec."""
    encode = imagecodecs.bitshuffle_encode
    decode = imagecodecs.bitshuffle_decode
    data: Any
    if dtype == 'bytes':
        data = RNG.integers(255, size=1024, dtype=numpy.uint8).tobytes()
    else:
        data = RNG.integers(255, size=1024, dtype=f'u{itemsize}')
        data = data.reshape((2, 4, 128))
    encoded = encode(data, itemsize=itemsize, blocksize=blocksize)
    decoded = decode(encoded, itemsize=itemsize, blocksize=blocksize)
    if dtype == 'bytes':
        assert data == decoded
    else:
        assert array_equal(data, decoded)


@parametrize('numthreads', [1, 6])
@parametrize('level', [None, 1])
@parametrize('shuffle', ['noshuffle', 'shuffle', 'bitshuffle'])
@parametrize('compressor', ['blosclz', 'lz4', 'lz4hc', 'zlib', 'zstd'])
@parametrize('version', [1, 2])
def test_blosc_roundtrip(
    version: int,
    compressor: Any,
    shuffle: Any,
    level: int | None,
    numthreads: int,
) -> None:
    """Test Blosc codecs."""
    cname, sname = compressor.upper(), shuffle.upper()
    kwargs: dict[str, Any]
    if version == 1:
        if not imagecodecs.BLOSC.available:
            pytest.skip('blosc missing')
        encode: Any = imagecodecs.blosc_encode
        decode: Any = imagecodecs.blosc_decode
        if compressor == 'zstd':
            compressor = imagecodecs.BLOSC.COMPRESSOR.ZSTD
        if shuffle == 'bitshuffle':
            shuffle = imagecodecs.BLOSC.SHUFFLE.BITSHUFFLE
        kwargs = {'compressor': compressor, 'shuffle': shuffle}
    else:
        if not imagecodecs.BLOSC2.available:
            pytest.skip('blosc2 missing')
        encode = imagecodecs.blosc2_encode
        decode = imagecodecs.blosc2_decode
        if compressor == 'zstd':
            compressor = imagecodecs.BLOSC2.CODEC.ZSTD
        if shuffle == 'bitshuffle':
            shuffle = imagecodecs.BLOSC2.FILTER.BITSHUFFLE
        kwargs = {'codec': compressor, 'filters': [shuffle]}
    data = image_data('rgb', numpy.uint16)
    encoded = encode(data, level=level, numthreads=numthreads, **kwargs)
    decoded = decode(encoded, numthreads=numthreads)
    assert data.tobytes() == decoded

    if version == 2:
        return

    BLOSC = imagecodecs.BLOSC  # noqa: N806
    info = imagecodecs.blosc_info(encoded)
    assert info['_codec'] == 'blosc'
    assert info['nbytes'] == data.nbytes
    assert info['cbytes'] == len(encoded)
    assert info['typesize'] == 2
    # LZ4HC shares the LZ4 format
    assert (
        info['compressor']
        == BLOSC.COMPRESSOR['LZ4' if cname == 'LZ4HC' else cname]
    )
    assert info['shuffle'] == BLOSC.SHUFFLE[sname]

    if cname != 'LZ4HC':
        # re-encode with blosc_info parameters
        params = {
            k: info[k]
            for k in ('compressor', 'shuffle', 'typesize', 'blocksize')
        }
        assert (
            encode(data, level=level, numthreads=numthreads, **params)
            == encoded
        )

    with pytest.raises(imagecodecs.BloscError):
        imagecodecs.blosc_info(b'')


@requires_codec('b2nd')
@parametrize('numthreads', [1, 6])
@parametrize('filters', ['noshuffle', 'shuffle', 'bitshuffle'])
@parametrize('codec', ['lz4', 'zstd'])
@parametrize('dtype', ['u1', 'u2', 'f4', 'f8'])
def test_b2nd(
    dtype: DTypeLike, codec: Any, filters: Any, numthreads: int
) -> None:
    """Test B2ND codec."""
    encode = imagecodecs.b2nd_encode
    decode = imagecodecs.b2nd_decode

    dtype = numpy.dtype(dtype)
    data = image_data('rgb', dtype)
    shape = data.shape

    if codec == 'zstd':
        codec = imagecodecs.B2ND.CODEC.ZSTD
    if filters == 'bitshuffle':
        filters = imagecodecs.B2ND.FILTER.BITSHUFFLE
    filters = [filters]

    encoded = encode(data, codec=codec, filters=filters, numthreads=numthreads)
    decoded = decode(encoded, numthreads=numthreads)
    assert decoded.shape == shape
    assert decoded.dtype == dtype
    assert array_equal(data, decoded)

    # with level, chunkshape, and out= parameter
    chunkshape = (shape[0] // 2 or 1, shape[1], shape[2])
    encoded = encode(
        data,
        level=9,
        codec=codec,
        filters=filters,
        chunkshape=chunkshape,
    )
    out = numpy.zeros(shape, dtype)
    result = decode(encoded, out=out)
    assert result is out
    assert array_equal(data, out)


@requires_codec('blosc2')
@parametrize(
    ('filters', 'filters_meta'),
    [
        (['bytedelta'], None),
        (['shuffle', 'bytedelta'], None),
        (['bitshuffle', 'delta'], [0, 0]),
        (['int_trunc'], [-4]),
    ],
)
def test_blosc2_filters(
    filters: list[str], filters_meta: list[int] | None
) -> None:
    """Test BLOSC2 codec with plugin filters and filter pipelines."""
    data = image_data('rgb', numpy.uint16)
    encoded = imagecodecs.blosc2_encode(
        data, filters=filters, filters_meta=filters_meta
    )
    decoded = numpy.frombuffer(
        imagecodecs.blosc2_decode(encoded), numpy.uint16
    ).reshape(data.shape)
    if filters == ['int_trunc']:
        data = data & numpy.uint16(0xFFF0)
    assert array_equal(data, decoded)


@requires_codec('b2nd')
@parametrize(
    ('dtype', 'kwargs'),
    [
        ('uint16', {'filters': ['shuffle', 'bytedelta']}),
        ('uint16', {'filters': ['int_trunc'], 'filters_meta': [16]}),
        ('uint16', {'filters': ['ndcell'], 'filters_meta': [4]}),
        ('float64', {'filters': ['ndmean'], 'filters_meta': [4]}),
        ('uint8', {'codec': 'ndlz', 'codec_meta': 4, 'filters': []}),
        ('float64', {'codec': 'zfp_acc', 'codec_meta': -10}),
        ('float64', {'codec': 'zfp_prec', 'codec_meta': 32}),
        ('float64', {'codec': 'zfp_rate', 'codec_meta': 32}),
    ],
)
def test_b2nd_plugins(dtype: DTypeLike, kwargs: dict[str, Any]) -> None:
    """Test B2ND codec with plugin filters and codecs."""
    data = image_data('gray', dtype).squeeze()
    if kwargs.get('codec', '').startswith('zfp'):
        kwargs['filters'] = []
    encoded = imagecodecs.b2nd_encode(data, **kwargs)
    decoded = imagecodecs.b2nd_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    if kwargs.get('filters') == ['ndmean']:
        return  # lossy
    if dtype == 'float64':
        assert_allclose(data, decoded, atol=1e-3, rtol=0)
    else:
        assert array_equal(data, decoded)


@requires_codec('blosc2')
def test_blosc2_info() -> None:
    """Test blosc2_info returns blosc2_encode parameters."""
    BLOSC2 = imagecodecs.BLOSC2  # noqa: N806
    data = image_data('rgb', numpy.uint16)
    kwargs: dict[str, Any] = {
        'codec': BLOSC2.CODEC.ZLIB,
        'filters': [BLOSC2.FILTER.SHUFFLE, BLOSC2.FILTER.BYTEDELTA],
        'filters_meta': [0, 2],
        'splitmode': BLOSC2.SPLIT.NEVER,
        'blocksize': 4096,
    }
    encoded = imagecodecs.blosc2_encode(data, **kwargs)
    info = imagecodecs.blosc2_info(encoded)
    assert info == {
        '_codec': 'blosc2',
        'nbytes': data.nbytes,
        'cbytes': len(encoded),
        'blocksize': 4096,
        'typesize': 2,
        'codec': BLOSC2.CODEC.ZLIB,
        'codec_meta': 0,
        'filters': [
            BLOSC2.FILTER.SHUFFLE,
            BLOSC2.FILTER.BYTEDELTA,
            *[BLOSC2.FILTER.NOFILTER] * 4,
        ],
        'filters_meta': [0, 2, 0, 0, 0, 0],
        'splitmode': BLOSC2.SPLIT.NEVER,
        'version': info['version'],
    }

    # re-encode with blosc2_info parameters
    params = {k: v for k, v in info.items() if k in kwargs}
    assert imagecodecs.blosc2_encode(data, **params) == encoded

    with pytest.raises(ValueError):
        imagecodecs.blosc2_info(b'')


@requires_codec('b2nd')
def test_b2nd_info() -> None:
    """Test b2nd_info returns b2nd_encode parameters and shape."""
    B2ND = imagecodecs.B2ND  # noqa: N806
    data = image_data('rgb', numpy.uint16)
    kwargs: dict[str, Any] = {
        'level': 5,
        'codec': B2ND.CODEC.LZ4,
        'filters': [B2ND.FILTER.SHUFFLE, B2ND.FILTER.BYTEDELTA],
        'filters_meta': [0, 2],
        'chunkshape': (data.shape[0] // 2, data.shape[1], data.shape[2]),
        'blockshape': (8, data.shape[1], data.shape[2]),
    }
    encoded = imagecodecs.b2nd_encode(data, **kwargs)
    info = imagecodecs.b2nd_info(encoded)
    assert info == {
        '_codec': 'b2nd',
        'shape': data.shape,
        'dtype': data.dtype,
        'level': 5,
        'codec': B2ND.CODEC.LZ4,
        'codec_meta': 0,
        'filters': [
            B2ND.FILTER.SHUFFLE,
            B2ND.FILTER.BYTEDELTA,
            *[B2ND.FILTER.NOFILTER] * 4,
        ],
        'filters_meta': [0, 2, 0, 0, 0, 0],
        'chunkshape': kwargs['chunkshape'],
        'blockshape': kwargs['blockshape'],
        'typesize': 2,
        'nchunks': 2,
        'nbytes': data.nbytes,
        'cbytes': info['cbytes'],
    }

    # re-encode with b2nd_info parameters
    params = {k: v for k, v in info.items() if k in kwargs}
    assert array_equal(
        imagecodecs.b2nd_decode(imagecodecs.b2nd_encode(data, **params)), data
    )


# test data from libaec https://gitlab.dkrz.de/k202009/libaec/tree/master/data
AEC_PATH = DATA_PATH / 'libaec/121B2TestData'

AEC_TEST_OPTIONS = [
    f.name[5:-3] for f in dataglob('libaec/121B2TestData/AllOptions/*.rz')
]

AEC_TEST_EXTENDED = [
    f.name[:-3]
    for f in dataglob('libaec/121B2TestData/ExtendedParameters/*.rz')
]


@requires_data
@requires_codec('aec')
@parametrize('dtype', ['bytes', 'numpy'])
@parametrize('name', AEC_TEST_EXTENDED)
def test_aec_extended(name: str, dtype: DTypeLike) -> None:
    """Test AEC codec with libaec ExtendedParameters."""
    if name == 'sar32bit.j16.r256' and not (
        IS_CG or os.environ.get('AEC_TEST_EXTENDED', '')
    ):
        pytest.skip('xfail - aec extension not built with ENABLE_RSI_PADDING')

    encode = imagecodecs.aec_encode
    decode = imagecodecs.aec_decode

    size = 512 * 512 * 4
    bitspersample = 32
    flags = imagecodecs.AEC.FLAG.DATA_PREPROCESS | imagecodecs.AEC.FLAG.PAD_RSI

    result = re.search(r'j(\d+)\.r(\d+)', name)
    assert result is not None
    matches = result.groups()
    blocksize = int(matches[0])
    rsi = int(matches[1])

    filename = AEC_PATH / 'ExtendedParameters' / f'{name}.rz'
    with open(filename, 'rb') as fh:
        rz = fh.read()

    filename = (
        AEC_PATH
        / 'ExtendedParameters'
        / '{}.dat'.format(name.split('.', maxsplit=1)[0])
    )
    out: int | NDArray[Any]
    if dtype == 'bytes':
        with open(filename, 'rb') as fh:
            dat: Any = fh.read()
        out = size
    else:
        dat = numpy.fromfile(filename, 'uint32').reshape((512, 512))
        out = numpy.zeros_like(dat)

    # decode
    decoded = decode(
        rz,
        bitspersample=bitspersample,
        flags=flags,
        blocksize=blocksize,
        rsi=rsi,
        out=out,
    )
    if dtype == 'bytes':
        assert decoded == dat
    else:
        assert array_equal(out, dat)

    # roundtrip
    if dtype == 'bytes':
        encoded = encode(
            dat,
            bitspersample=bitspersample,
            flags=flags,
            blocksize=blocksize,
            rsi=rsi,
        )
        # fails with AEC_DATA_ERROR if libaec wasn't built with libaec.diff
        decoded = decode(
            encoded,
            bitspersample=bitspersample,
            flags=flags,
            blocksize=blocksize,
            rsi=rsi,
            out=size,
        )
        assert decoded == dat
    else:
        encoded = encode(dat, flags=flags, blocksize=blocksize, rsi=rsi)
        # fails with AEC_DATA_ERROR if libaec wasn't built with libaec.diff
        decoded = decode(
            encoded, flags=flags, blocksize=blocksize, rsi=rsi, out=out
        )
        assert not isinstance(out, int)
        assert array_equal(out, dat)


@requires_data
@requires_codec('aec')
@parametrize('name', AEC_TEST_OPTIONS)
def test_aec_options(name: str) -> None:
    """Test AEC codec with libaec 121B2TestData."""
    encode = imagecodecs.aec_encode
    decode = imagecodecs.aec_decode

    rsi = 128
    blocksize = 16
    flags: int = imagecodecs.AEC.FLAG.DATA_PREPROCESS
    if 'restricted' in name:
        flags |= imagecodecs.AEC.FLAG.RESTRICTED
    result = re.search(r'p(\d+)n(\d+)', name)
    assert result is not None
    matches = result.groups()
    size = int(matches[0])
    bitspersample = int(matches[1])

    if bitspersample > 8:
        size *= 2
    if bitspersample > 16:
        size *= 2

    filename = str(AEC_PATH / 'AllOptions' / f'test_{name}.rz')
    with open(filename, 'rb') as fh:
        rz = fh.read()

    filename = (
        filename.replace('.rz', '.dat')
        .replace('-basic', '')
        .replace('-restricted', '')
    )
    with open(filename, 'rb') as fh:
        dat = fh.read()
    out = size

    # decode
    decoded = decode(
        rz,
        bitspersample=bitspersample,
        flags=flags,
        blocksize=blocksize,
        rsi=rsi,
        out=out,
    )
    assert decoded == dat

    # roundtrip
    encoded = encode(
        dat,
        bitspersample=bitspersample,
        flags=flags,
        blocksize=blocksize,
        rsi=rsi,
    )
    decoded = decode(
        encoded,
        bitspersample=bitspersample,
        flags=flags,
        blocksize=blocksize,
        rsi=rsi,
        out=out,
    )
    assert decoded == dat


@requires_data
@requires_codec('bcn')
@parametrize(
    ('name', 'fmt', 'shape'),
    [
        ('bc1', 1, (512, 768, 4)),
        ('bc2', 2, (256, 256, 4)),
        ('bc3', 3, (600, 800, 4)),
        ('bc4', 4, (600, 800)),
        ('bc5', 5, (600, 800, 2)),
        ('bc6hs', -6, (512, 1024, 3)),
        ('bc7', 7, (600, 800, 4)),
        ('cubemap', 1, (6, 512, 512, 4)),
        # TODO: DDS with depthmap, mipmap, texture array
    ],
)
def test_bcn(name: str, fmt: int, shape: tuple[int, ...]) -> None:
    """Test BCN and DDS codecs."""
    filename = DATA_PATH / f'bcn/{name}.dds'
    with open(filename, 'rb') as fh:
        dds = fh.read()
    data = imagecodecs.dds_decode(dds)
    assert data.shape == shape
    assert data.dtype == ('uint8' if name != 'bc6hs' else 'float16')

    info = imagecodecs.dds_info(dds)
    assert info['_codec'] == 'dds'
    assert info['shape'] == shape
    assert info['dtype'] == data.dtype

    offset = 128 if fmt in {1, 2, 3} else 148
    info = imagecodecs.bcn_info(dds[offset:], fmt, shape=shape)
    assert info['_codec'] == 'bcn'
    assert info['shape'] == shape
    assert info['dtype'] == data.dtype
    assert info['format'] == fmt

    out = imagecodecs.bcn_decode(dds[offset:], fmt, shape=shape)
    assert array_equal(data, out)
    out = numpy.zeros_like(data)
    imagecodecs.bcn_decode(dds[offset:], fmt, out=out)
    assert array_equal(data, out)


@requires_codec('szip')
def test_szip_canonical() -> None:
    """Test SZIP codec."""
    # from https://github.com/zarr-developers/numcodecs/pull/422
    decode = imagecodecs.szip_decode
    encode = imagecodecs.szip_encode
    data = (
        b'\x00\x02\x00\x00\x15UUUUUUUQUUUUUUUU\x15UUUUUUUQUUUUUUUU'
        b'\x15UUUUUUUQUUUUUUUU\x15UUUUUUUQUUUUUUUU'
    )
    param: dict[str, Any] = {
        'options_mask': 141,
        'pixels_per_block': 32,
        'bits_per_pixel': 16,
        'pixels_per_scanline': 256,
        'header': True,
    }
    decoded = decode(data, **param)
    arr = numpy.frombuffer(decoded, dtype=numpy.uint16)
    assert (arr == 1).all()
    encoded = encode(arr, **param)
    assert encoded == data

    del param['header']
    assert param == imagecodecs.szip_params(
        arr, options_mask=1 | 4 | 128, pixels_per_block=32
    )
    # positional arguments
    assert encoded == encode(
        arr, *imagecodecs.szip_params(arr, 141, 32).values(), header=True
    )


@requires_codec('szip')
def test_szip_params() -> None:
    """Test szip_params function."""
    mask = imagecodecs.SZIP.OPTION_MASK

    assert imagecodecs.szip_params(
        numpy.empty((256, 256), numpy.uint16),
        pixels_per_block=16,
        options_mask=mask.ALLOW_K13 | mask.EC | mask.RAW,
    ) == {
        'options_mask': mask.ALLOW_K13 | mask.EC | mask.LSB | mask.RAW,
        'pixels_per_block': 16,
        'bits_per_pixel': 16,
        'pixels_per_scanline': 256,
    }

    assert imagecodecs.szip_params(numpy.empty((2, 8192, 4), numpy.uint8)) == {
        'options_mask': 12,
        'pixels_per_block': 32,
        'bits_per_pixel': 32,
        'pixels_per_scanline': 4096,  # max blocks per line
    }

    assert imagecodecs.szip_params(numpy.empty((4,), numpy.float64)) == {
        'options_mask': 12,
        'pixels_per_block': 4,  # reduced from default
        'bits_per_pixel': 64,
        'pixels_per_scanline': 4,
    }


@requires_codec('szip')
def test_szip_encode_bounds() -> None:
    """Test szip_encode output bounds."""
    # https://github.com/cgohlke/imagecodecs/issues/128
    data = RNG.integers(0, 255, 4000, dtype=numpy.uint8).tobytes()
    kwargs: dict[str, Any] = {
        'options_mask': 0,
        'pixels_per_block': 32,
        'bits_per_pixel': 8,
        'pixels_per_scanline': 33,
        'header': True,
    }
    encoded = imagecodecs.szip_encode(data, **kwargs)
    assert imagecodecs.szip_decode(encoded, **kwargs) == data

    out = bytearray(len(encoded))
    imagecodecs.szip_encode(data, out=out, **kwargs)
    assert bytes(out) == encoded


@requires_codec('zstd')
def test_zstd_multiframe() -> None:
    """Test ZSTD decoder on stream with multiple frames."""
    encode = imagecodecs.zstd_encode
    data = b''.join(
        bytes(b)
        for b in (
            encode(b'Zstandard frame 1,'),
            encode(b' frame 2'),
            encode(b'.'),
        )
    )
    decoded = imagecodecs.zstd_decode(data)
    assert decoded == b'Zstandard frame 1, frame 2.'

    with pytest.raises(imagecodecs.ZstdError):
        imagecodecs.zstd_decode(data[::-1])


@requires_codec('zstd')
def test_zstd_info() -> None:
    """Test zstd_info."""
    encode = imagecodecs.zstd_encode
    data = image_data('rgb', numpy.uint16).tobytes()
    info = imagecodecs.zstd_info(encode(data))
    assert info == {'_codec': 'zstd', 'size': len(data)}

    # multiple frames
    encoded = bytes(encode(b'Zstandard frame 1,')) + bytes(encode(b' frame 2'))
    assert imagecodecs.zstd_info(encoded)['size'] == 26

    # unknown size
    if not SKIP_DATA:
        info = imagecodecs.zstd_info(readfile('zstd_stream.bin'))
        assert info['size'] is None

    with pytest.raises(imagecodecs.ZstdError):
        imagecodecs.zstd_info(b'not a zstd stream')


@requires_codec('snappy')
def test_snappy_info() -> None:
    """Test snappy_info."""
    data = image_data('rgb', numpy.uint16).tobytes()
    info = imagecodecs.snappy_info(imagecodecs.snappy_encode(data))
    assert info == {'_codec': 'snappy', 'size': len(data)}

    assert imagecodecs.snappy_info(imagecodecs.snappy_encode(b''))['size'] == 0

    with pytest.raises(imagecodecs.SnappyError):
        imagecodecs.snappy_info(b'')
    with pytest.raises(imagecodecs.SnappyError):
        imagecodecs.snappy_info(b'\xff\xff\xff\xff\xff\xff')


@requires_codec('lzma')
def test_lzma() -> None:
    """Test lzma code."""
    encode = imagecodecs.lzma_encode
    decode = imagecodecs.lzma_decode

    data = image_data('rgb', numpy.uint16).tobytes()
    assert decode(encode(data)) == data
    info = imagecodecs.lzma_info(encode(data))
    assert info == {'_codec': 'lzma', 'size': len(data)}

    assert imagecodecs.lzma_info(encode(b''))['size'] == 0

    # concatenated streams with padding
    encoded = (
        bytes(encode(b'LZMA stream 1,')) + bytes(4) + encode(b' stream 2')
    )
    assert imagecodecs.lzma_info(encoded)['size'] == 23

    with pytest.raises(ValueError):
        imagecodecs.lzma_info(b'')
    with pytest.raises(imagecodecs.LzmaError):
        imagecodecs.lzma_info(b'not a lzma stream, not a lzma stream')


@requires_codec('zstd')
@parametrize('numthreads', [None, 0, 1, 4])
@parametrize('level', [None, 3])
def test_zstd_numthreads(numthreads: int | None, level: int | None) -> None:
    """Test ZSTD encoder with numthreads."""
    data = RNG.integers(0, 256, 65536, dtype=numpy.uint8).tobytes()
    encoded = imagecodecs.zstd_encode(data, level=level, numthreads=numthreads)
    assert imagecodecs.zstd_check(encoded)
    assert imagecodecs.zstd_decode(encoded) == data


@requires_data
@requires_codec('zstd')
def test_zstd_stream() -> None:
    """Test ZSTD decoder on stream with unknown decoded size."""
    # https://github.com/fsspec/kerchunk/issues/317
    data = readfile('zstd_stream.bin')
    dtype = numpy.uint32
    decoded = imagecodecs.zstd_decode(data)
    arr = numpy.frombuffer(decoded, dtype=dtype).reshape((256, 256, 5))
    assert arr[86, 97, 4] == 1092705

    decoded = imagecodecs.zstd_decode(data + data)
    arr = numpy.frombuffer(decoded, dtype=dtype).reshape((2, 256, 256, 5))
    assert arr[1, 86, 97, 4] == 1092705

    decoded = imagecodecs.zstd_decode(data + imagecodecs.zstd_encode(b'Zstd'))
    arr = numpy.frombuffer(decoded[:-4], dtype=dtype).reshape((256, 256, 5))
    assert arr[86, 97, 4] == 1092705

    decoded = imagecodecs.zstd_decode(imagecodecs.zstd_encode(b'Zstd') + data)
    arr = numpy.frombuffer(decoded[4:], dtype=dtype).reshape((256, 256, 5))
    assert arr[86, 97, 4] == 1092705


@requires_codec('zstd1')
def test_zstd1_roundtrip() -> None:
    """Test ZSTD1 roundtrip."""
    data = RNG.integers(0, 256, 100, dtype=numpy.uint8).tobytes()

    # encode produces a minimal header_size=1 header (no shuffle)
    encoded = imagecodecs.zstd1_encode(data)
    assert encoded[0] == 1  # header_size
    decoded = imagecodecs.zstd1_decode(encoded)
    assert decoded == data

    # explicit compression level
    encoded = imagecodecs.zstd1_encode(data, level=3)
    assert imagecodecs.zstd1_decode(encoded) == data

    # numthreads
    encoded = imagecodecs.zstd1_encode(data, numthreads=4)
    assert imagecodecs.zstd1_decode(encoded) == data

    # header_size=3, chunk type 1, hilo=False (format-compatibility check)
    header = b'\x03\x01\x00'
    encoded_manual = header + imagecodecs.zstd_encode(data)
    decoded = imagecodecs.zstd1_decode(encoded_manual, itemsize=2)
    assert decoded == data

    # out=int returns exactly the decoded bytes
    decoded = imagecodecs.zstd1_decode(encoded_manual, out=len(data))
    assert decoded == data

    # plain Zstd stream (no ZSTD1 header) is accepted
    encoded = imagecodecs.zstd_encode(data)
    assert imagecodecs.zstd1_decode(encoded) == data


@requires_codec('zstd1')
def test_zstd1_hilo() -> None:
    """Test ZSTD1 roundtrip with hilo byte shuffle."""
    arr = RNG.integers(0, 65535, size=256, dtype=numpy.uint16)
    raw = arr.tobytes()  # 512 bytes, 256 elements, itemsize=2

    # encode with hilo shuffle; decoder must reconstruct original
    encoded = imagecodecs.zstd1_encode(raw, itemsize=2, hilo=True)
    assert encoded[0] == 3  # header_size=3
    assert encoded[1] == 1  # chunk type 1
    assert encoded[2] & 1  # hilo flag set
    decoded = imagecodecs.zstd1_decode(encoded, itemsize=2)
    assert decoded == raw

    # zstd1_check recognises the data
    assert imagecodecs.zstd1_check(encoded) is True

    # numthreads
    encoded = imagecodecs.zstd1_encode(
        raw, itemsize=2, hilo=True, numthreads=4
    )
    decoded = imagecodecs.zstd1_decode(encoded, itemsize=2)
    assert decoded == raw

    # format-compatibility: Zeiss header with extra pad byte (header_size=4)
    n = len(arr)
    view = arr.view(numpy.uint8)
    shuffled = bytes([view[i * 2 + j] for j in range(2) for i in range(n)])
    header = b'\x04\x01\x01\x00'  # header_size=4, type-1 chunk, unknown stop
    encoded_compat = header + imagecodecs.zstd_encode(shuffled)
    assert imagecodecs.zstd1_decode(encoded_compat, itemsize=2) == raw


@requires_codec('zstd1')
def test_zstd1_errors() -> None:
    """Test ZSTD1 error conditions."""
    # too short
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(b'')
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(b'\x01')  # srcsize < 2

    # header_size == 0
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(b'\x00\x00')

    # header_size >= len(data)
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(b'\xff' + b'\x00' * 10)

    # truncated chunk type 1 (chunk type byte present but payload absent)
    # header_size=2, chunk at byte 1 is type 1 but no payload byte follows
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(b'\x02\x01')


@requires_codec('zstd1')
def test_zstd1_bgr() -> None:
    """Test ZSTD1 decode with BGR->RGB channel swap."""
    # samples=3, itemsize=1: uint8 BGR -> RGB
    bgr = numpy.array([[[0, 128, 255], [10, 20, 30]]], dtype=numpy.uint8)
    encoded = imagecodecs.zstd1_encode(bgr.tobytes())
    decoded: NDArray[Any] = numpy.frombuffer(
        imagecodecs.zstd1_decode(encoded, samples=3), dtype=numpy.uint8
    ).reshape(bgr.shape)
    assert array_equal(decoded, bgr[..., ::-1])

    # samples=3, itemsize=2: uint16 BGR -> RGB
    bgr16 = numpy.array(
        [[[0, 1000, 65535], [100, 200, 300]]], dtype=numpy.uint16
    )
    encoded = imagecodecs.zstd1_encode(bgr16.tobytes())
    decoded = numpy.frombuffer(
        imagecodecs.zstd1_decode(encoded, itemsize=2, samples=3),
        dtype=numpy.uint16,
    ).reshape(bgr16.shape)
    assert array_equal(decoded, bgr16[..., ::-1])

    # samples=4, itemsize=1: BGRA32 -> RGBA; alpha forced to 255
    bgra = numpy.array(
        [[[0, 128, 255, 0], [10, 20, 30, 100]]], dtype=numpy.uint8
    )
    encoded = imagecodecs.zstd1_encode(bgra.tobytes())
    decoded = numpy.frombuffer(
        imagecodecs.zstd1_decode(encoded, samples=4), dtype=numpy.uint8
    ).reshape(bgra.shape)
    assert decoded[0, 0, 0] == bgra[0, 0, 2]  # R <- was B
    assert decoded[0, 0, 1] == bgra[0, 0, 1]  # G unchanged
    assert decoded[0, 0, 2] == bgra[0, 0, 0]  # B <- was R
    assert decoded[0, 0, 3] == 255  # alpha forced to 255
    assert decoded[0, 1, 3] == 255  # alpha forced to 255 regardless of input

    # invalid samples value
    with pytest.raises(ValueError):
        imagecodecs.zstd1_decode(encoded, samples=2)


@requires_codec('chunked')
def test_chunked_roundtrip() -> None:
    """Test CHUNKED roundtrip with zstd and lz4."""
    data = RNG.integers(0, 256, 1000, dtype=numpy.uint8).tobytes()

    # default (zstd, chunksize=65536, no hilo)
    encoded = imagecodecs.chunked_encode(data)
    assert imagecodecs.chunked_check(encoded) is True
    decoded = imagecodecs.chunked_decode(encoded)
    assert decoded == data

    # explicit zstd level
    encoded = imagecodecs.chunked_encode(data, level=3)
    assert imagecodecs.chunked_decode(encoded) == data

    # lz4 codec
    encoded = imagecodecs.chunked_encode(data, codec='lz4')
    assert imagecodecs.chunked_check(encoded) is True
    decoded = imagecodecs.chunked_decode(encoded)
    assert decoded == data

    # small chunksize forces multiple chunks
    encoded = imagecodecs.chunked_encode(data, chunksize=64)
    assert imagecodecs.chunked_decode(encoded) == data

    # lz4 + small chunksize
    encoded = imagecodecs.chunked_encode(data, codec=1, chunksize=64)
    assert imagecodecs.chunked_decode(encoded) == data

    # out=int
    encoded = imagecodecs.chunked_encode(data)
    decoded = imagecodecs.chunked_decode(encoded, out=len(data))
    assert decoded == data


@requires_codec('chunked')
def test_chunked_hilo() -> None:
    """Test CHUNKED roundtrip with hi/lo byte-packing preprocessing."""
    data = image_data('gray', numpy.uint16)
    raw = data.tobytes()

    # zstd + hilo
    encoded = imagecodecs.chunked_encode(data, itemsize=2, hilo=True)
    assert imagecodecs.chunked_check(encoded) is True
    decoded = imagecodecs.chunked_decode(encoded, itemsize=2)
    assert decoded == raw

    # lz4 + hilo
    encoded = imagecodecs.chunked_encode(
        data, codec='lz4', itemsize=2, hilo=True
    )
    decoded = imagecodecs.chunked_decode(encoded, itemsize=2)
    assert decoded == raw

    # hilo with itemsize=1 is a no-op (no preprocessing)
    encoded_nohilo = imagecodecs.chunked_encode(data, itemsize=1, hilo=False)
    encoded_hilo1 = imagecodecs.chunked_encode(data, itemsize=1, hilo=True)
    assert imagecodecs.chunked_decode(encoded_hilo1) == raw
    # both encodings are equivalent since hilo is suppressed for itemsize=1
    assert encoded_nohilo == encoded_hilo1

    # hilo + multiple small chunks
    encoded = imagecodecs.chunked_encode(
        data, itemsize=2, hilo=True, chunksize=128
    )
    decoded = imagecodecs.chunked_decode(encoded, itemsize=2)
    assert decoded == raw


@requires_codec('chunked')
def test_chunked_errors() -> None:
    """Test CHUNKED error conditions."""
    data = RNG.integers(0, 256, 100, dtype=numpy.uint8).tobytes()

    # empty input roundtrips
    encoded = imagecodecs.chunked_encode(b'')
    assert imagecodecs.chunked_check(encoded) is True
    assert imagecodecs.chunked_decode(encoded) == b''

    # invalid chunksize
    with pytest.raises(ValueError):
        imagecodecs.chunked_encode(data, chunksize=0)

    # missing ChunkSizes header chunk
    with pytest.raises(imagecodecs.ChunkedError):
        imagecodecs.chunked_decode(b'\x00')  # bare EndOfHeader only

    # unknown header chunk ID
    with pytest.raises(imagecodecs.ChunkedError):
        # id=99 (unknown), then payload-length=0, then EndOfHeader
        imagecodecs.chunked_decode(b'\x63\x00\x00')

    # truncated data (valid header but compressed sizes exceed buffer)
    encoded = imagecodecs.chunked_encode(data)
    with pytest.raises(imagecodecs.ChunkedError):
        imagecodecs.chunked_decode(encoded[: len(encoded) // 2])


@requires_codec('chunked')
def test_chunked_check() -> None:
    """Test chunked_check."""
    data = image_data('gray', numpy.uint8)

    encoded = imagecodecs.chunked_encode(data)
    assert imagecodecs.chunked_check(encoded) is True
    assert imagecodecs.chunked_check(b'\x00' * 8) is False
    assert imagecodecs.chunked_check(b'') is False


@requires_codec('lzf')
def test_lzf_exceptions() -> None:
    """Test LZF codec exceptions codec."""
    # https://github.com/cgohlke/imagecodecs/issues/103
    encoded = imagecodecs.lzf_encode(b'0123456789')
    with pytest.raises(imagecodecs.LzfError):
        imagecodecs.lzf_decode(encoded, out=9)
    with pytest.raises(imagecodecs.LzfError):
        imagecodecs.lzf_decode(bytes(encoded[:2]) + bytes(encoded[4:]), out=10)


@requires_codec('pglz')
def test_pglz() -> None:
    """Test PGLZ codec."""
    decode = imagecodecs.pglz_decode
    encode = imagecodecs.pglz_encode
    data = b'111111181111111111111111121111111111111111111111111'

    with pytest.raises(RuntimeError):
        # not compressible
        encode(b'')
    with pytest.raises(ValueError):
        # output must be len(data) + 4
        encode(data, out=len(data))
    with pytest.raises(RuntimeError):
        # not enough output
        decode(encode(data), checkcomplete=True, out=4)
    # default output size is exact
    assert decode(encode(data), checkcomplete=True) == data

    assert decode(b'') == b''
    assert decode(encode(data)) == data
    assert decode(encode(data, header=True), header=True) == data
    assert decode(encode(data), checkcomplete=True, out=len(data)) == data
    assert decode(encode(data), out=len(data)) == data
    assert decode(encode(data), out=len(data) + 7) == data
    assert decode(encode(data, strategy='always'), out=len(data)) == data

    data = data[:8]
    assert decode(encode(data, strategy='always'), out=len(data)) == data
    assert (
        decode(encode(data, strategy=(6, 100, 0, 100, 128, 6)), out=len(data))
        == data
    )
    with pytest.raises(RuntimeError):
        # data too short for default strategy
        encode(data)
    data = b'1234567890abcdefghijklmnopqrstuvwxyz'
    with pytest.raises(RuntimeError):
        # data not compressible
        encode(data, strategy='always')
    assert encode(data, header=True)[4:] == data
    assert decode(encode(data, header=True), header=True) == data


@requires_codec('hcomp')
@parametrize('dtype', ['i1', 'u1', 'i2', 'u2', 'i4', 'u4'])
@parametrize('level', [0, 1, 4])
def test_hcomp(dtype: DTypeLike, level: int) -> None:
    """Test HCOMP codec."""
    decode = imagecodecs.hcomp_decode
    encode = imagecodecs.hcomp_encode

    data = image_data('gray', numpy.uint8).squeeze().astype(dtype)

    encoded = encode(data, level=level)

    assert imagecodecs.hcomp_check(encoded)
    assert imagecodecs.hcomp_check(b'\x00\x00\x00') is False

    decoded = decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == numpy.int32

    if level == 0:
        assert array_equal(data, decoded)

        # encode does not modify input
        original = data.copy()
        encode(data)
        assert array_equal(data, original)

        # out parameter
        out = numpy.empty_like(data, dtype=numpy.int32)
        result = decode(encoded, out=out)
        assert result is out
        assert array_equal(data, out)

        # safe32 path: results must match 64-bit path
        if dtype in ('i1', 'u1', 'i2', 'u2'):
            decoded32 = decode(encoded, safe32=True)
            assert decoded32.dtype == numpy.int32
            assert decoded32.shape == data.shape
            assert array_equal(decoded, decoded32)

            # safe32 with pre-allocated out: written directly, no copy
            out32 = numpy.empty(data.shape, dtype=numpy.int32)
            result32 = decode(encoded, safe32=True, out=out32)
            assert result32 is out32
            assert array_equal(data, out32)
    else:
        assert_allclose(data, decoded, atol=level * 2, rtol=0)

    if level == 4 and dtype == 'i4':
        # smooth produces different output for lossy data
        decoded_smooth = decode(encoded, smooth=1)
        assert not numpy.array_equal(decoded, decoded_smooth)
        assert_allclose(data, decoded_smooth, atol=12, rtol=0)


@requires_codec('hcomp')
@parametrize(
    'shape',
    [(4, 4), (5, 7), (13, 17), (4, 128), (128, 4), (64, 64)],
)
def test_hcomp_shapes(shape: tuple[int, int]) -> None:
    """Test HCOMP codec with various shapes and values."""
    decode = imagecodecs.hcomp_decode
    encode = imagecodecs.hcomp_encode

    data = numpy.arange(shape[0] * shape[1], dtype=numpy.int32).reshape(shape)
    assert array_equal(data, decode(encode(data)))

    if shape == (4, 4):
        # special values
        for arr in (
            numpy.zeros((8, 8), dtype=numpy.int32),
            numpy.full((8, 8), 42, dtype=numpy.int32),
            numpy.arange(-32, 32, dtype=numpy.int32).reshape(8, 8),
        ):
            assert array_equal(arr, decode(encode(arr)))

        # large int32 values (int64 path handles overflow)
        data = numpy.full((8, 8), 2**30, dtype=numpy.int32)
        data[0, 0] = -(2**30)
        assert array_equal(data, decode(encode(data)))

        # uint32 decoded as int32
        data = numpy.full((8, 8), 100000, dtype=numpy.uint32)
        decoded = decode(encode(data))
        assert decoded.dtype == numpy.int32
        assert array_equal(decoded, data.astype(numpy.int32))


@requires_codec('hcomp')
def test_hcomp_errors() -> None:
    """Test HCOMP codec error handling."""
    encode = imagecodecs.hcomp_encode
    decode = imagecodecs.hcomp_decode

    # 1D array
    with pytest.raises(ValueError, match='2-dimensional'):
        encode(numpy.zeros(16, dtype=numpy.int32))

    # dimension < 4
    with pytest.raises(ValueError, match='must be >= 4'):
        encode(numpy.zeros((3, 8), dtype=numpy.int32))
    with pytest.raises(ValueError, match='must be >= 4'):
        encode(numpy.zeros((8, 3), dtype=numpy.int32))

    # float input
    with pytest.raises(ValueError, match='itemsize <= 4'):
        encode(numpy.zeros((8, 8), dtype=numpy.float32))

    # int64 input
    with pytest.raises(ValueError, match='itemsize <= 4'):
        encode(numpy.zeros((8, 8), dtype=numpy.int64))

    # truncated data
    data = numpy.zeros((8, 8), dtype=numpy.int32)
    encoded = encode(data)
    with pytest.raises(ValueError, match='too short'):
        decode(encoded[:24])

    # corrupted magic
    corrupted = bytearray(encoded)
    corrupted[0] = 0
    with pytest.raises(imagecodecs.HcompError):
        decode(bytes(corrupted))


@requires_data
@requires_codec('hcomp')
def test_hcomp_groundtruth() -> None:
    """Test HCOMP decode against tiles compressed by astropy/cfitsio."""
    # Binary tiles were produced with:
    #   astropy.io.fits.CompImageHDU(..., compression_type='HCOMPRESS_1',
    #       tile_shape=data.shape, hcomp_scale=<scale>)
    # and extracted from the BinTableHDU COMPRESSED_DATA column.
    # Input data matches image_data('gray', numpy.uint8).squeeze() cast to the
    # target dtype.
    decode = imagecodecs.hcomp_decode
    encode = imagecodecs.hcomp_encode

    # lossless int32
    data_i32 = image_data('gray', numpy.int32).squeeze()
    tile = (DATA_PATH / 'hcomp_i32_32x31_scale0.bin').read_bytes()
    assert encode(data_i32, level=0) == tile
    decoded = decode(tile)
    assert decoded.shape == data_i32.shape
    assert decoded.dtype == numpy.int32
    assert array_equal(data_i32, decoded)

    # lossy int32 (scale=4)
    tile_lossy = (DATA_PATH / 'hcomp_i32_32x31_scale4.bin').read_bytes()
    assert encode(data_i32, level=4) == tile_lossy
    decoded_lossy = decode(tile_lossy)
    assert decoded_lossy.shape == data_i32.shape
    assert decoded_lossy.dtype == numpy.int32
    assert_allclose(data_i32, decoded_lossy, atol=4, rtol=0)

    # lossless int16
    data_i16 = image_data('gray', numpy.int16).squeeze()
    tile16 = (DATA_PATH / 'hcomp_i16_32x31_scale0.bin').read_bytes()
    assert encode(data_i16, level=0) == tile16
    decoded16 = decode(tile16)
    assert decoded16.shape == data_i16.shape
    assert decoded16.dtype == numpy.int32
    assert array_equal(data_i16, decoded16)


@requires_codec('rcomp')
@parametrize('dtype', ['u1', 'u2', 'u4', 'i1', 'i2', 'i4'])
@parametrize('case', [1, 2, 3, 4])
def test_rcomp(dtype: str, case: int) -> None:
    """Test RCOMP codec."""
    decode = imagecodecs.rcomp_decode
    encode = imagecodecs.rcomp_encode

    data = image_data('rgb', numpy.uint8)
    if dtype[0] == 'i':
        data = data.astype(numpy.int16)
        data -= 128
    data = data.astype(dtype)

    encoded = encode(data)
    if case == 1:
        assert array_equal(
            data, decode(encoded, shape=data.shape, dtype=data.dtype)
        )
    elif case == 2:
        decoded = decode(encoded, shape=data.size, dtype=data.dtype)
        decoded = decoded.reshape(data.shape)
        assert array_equal(data, decoded)
    elif case == 3:
        out = numpy.zeros_like(data)
        decode(encoded, out=out)
        assert array_equal(data, out)
    elif case == 4:
        out = numpy.zeros_like(data)
        decode(encoded, shape=data.shape, dtype=data.dtype, out=out)
        assert array_equal(data, out)


@requires_data
@requires_codec('jetraw')
def test_jetraw() -> None:
    """Test Jetraw codec."""
    data = readfile('jetraw.bin')
    im = numpy.empty((2304, 2304), numpy.uint16)
    imagecodecs.jetraw_decode(data, out=im)
    assert im[1490, 1830] == 36569

    imagecodecs.jetraw_init()
    try:
        encoded = imagecodecs.jetraw_encode(im, '500202_fast_bin1x')
    except imagecodecs.JetrawError as exc:
        errmsg = str(exc)
        if 'license' in errmsg:  # or 'identifier' in errmsg:
            # encoding requires a license
            return
        raise
    decoded = numpy.empty((2304, 2304), numpy.uint16)
    imagecodecs.jetraw_decode(encoded, out=decoded)
    assert decoded[1490, 1830] == 36569


@requires_codec('pcodec')
@parametrize(
    'dtype',
    ['u1', 'u2', 'u4', 'u8', 'i1', 'i2', 'i4', 'i8', 'f4', 'f8', 'f2'],
)
def test_pcodec(dtype: DTypeLike) -> None:
    """Test pcodec codec."""
    dtype = numpy.dtype(dtype)
    data = image_data('rgb', dtype)
    shape = data.shape

    encoded = imagecodecs.pcodec_encode(data)
    decoded = imagecodecs.pcodec_decode(encoded, shape, dtype)
    assert array_equal(data, decoded)

    encoded = imagecodecs.pcodec_encode(data, level=10)
    out = numpy.empty_like(data)
    imagecodecs.pcodec_decode(encoded, out=out)
    assert array_equal(data, out)


@requires_codec('meshopt')
@parametrize('dtype', ['uint8', 'float32'])
@parametrize('shape', [None, (-1,)])
def test_meshopt(dtype: DTypeLike, shape: tuple[int] | None) -> None:
    """Test meshopt codec."""
    dtype = numpy.dtype(dtype)
    data = image_data('rgba', dtype)
    if shape is not None:
        data = data.reshape(shape)
        if dtype.itemsize != 4:
            pytest.skip('xfail - meshopt requires 4-byte items')
    shape = data.shape

    encoded = imagecodecs.meshopt_encode(data, level=0)
    decoded = imagecodecs.meshopt_decode(encoded, shape, dtype)
    assert array_equal(data, decoded)
    assert data.nbytes / len(encoded) > 1.1

    # level 3 compression
    encoded = imagecodecs.meshopt_encode(data, level=3)
    out = numpy.empty_like(data)
    imagecodecs.meshopt_decode(encoded, out=out)
    assert array_equal(data, out)
    assert data.nbytes / len(encoded) > 1.1

    # output to exact length
    encoded = imagecodecs.meshopt_encode(data, level=3, out=len(encoded))
    decoded = imagecodecs.meshopt_decode(encoded, shape, dtype)
    assert array_equal(data, decoded)


@requires_codec('meshopt')
def test_meshopt_recarray() -> None:
    """Test meshopt codec with recarray."""
    im = image_data('rgb', numpy.uint8)
    data = numpy.zeros(
        im.shape[:2],
        dtype=[('r', 'u1'), ('g', 'u1'), ('b', 'u1'), ('a', 'u1')],
    )
    data['r'] = im[..., 0]
    data['g'] = im[..., 1]
    data['b'] = im[..., 2]
    data['a'] = 255
    encoded = imagecodecs.meshopt_encode(data, level=3, items=1)
    decoded = imagecodecs.meshopt_decode(
        encoded, data.shape, data.dtype, items=1
    )
    assert array_equal(data, decoded)
    assert data.nbytes / len(encoded) > 1.1


@requires_codec('meshopt')
def test_meshopt_errors() -> None:
    """Test meshopt codec errors."""
    with pytest.raises(ValueError):
        imagecodecs.meshopt_encode(image_data('rgb', numpy.uint8))

    data = image_data('rgb', numpy.float32)
    encoded = imagecodecs.meshopt_encode(data)

    with pytest.raises(imagecodecs.MeshoptError):
        imagecodecs.meshopt_encode(data, out=len(encoded) - 1)

    with pytest.raises(TypeError):
        imagecodecs.meshopt_decode(encoded)

    with pytest.raises(imagecodecs.MeshoptError):
        imagecodecs.meshopt_decode(encoded, (10, 10), numpy.float32)

    with pytest.raises(imagecodecs.MeshoptError):
        imagecodecs.meshopt_decode(
            encoded, out=numpy.zeros((10, 10), numpy.float32)
        )


@requires_data
@requires_codec('rgbe')
def test_rgbe_info() -> None:
    """Test rgbe_info function."""
    encoded = readfile('384x256.hdr')
    info = imagecodecs.rgbe_info(encoded)
    assert info['_codec'] == 'rgbe'
    assert info['width'] == 256
    assert info['height'] == 384
    assert info['shape'] == (384, 256, 3)
    assert info['dtype'] == numpy.float32
    assert info['orientation'] == imagecodecs.RGBE.ORIENT.IDENTITY
    assert info['programtype'] == 'RADIANCE'


@requires_codec('qoi')
@parametrize('itype', ['rgb', 'rgba'])
def test_qoi_info(itype: str) -> None:
    """Test qoi_info function."""
    data = image_data(itype, numpy.uint8)
    encoded = imagecodecs.qoi_encode(data, colorspace='linear')
    info = imagecodecs.qoi_info(encoded)
    assert info['_codec'] == 'qoi'
    assert info['shape'] == data.shape
    assert info['dtype'] == numpy.uint8
    assert info['colorspace'] == imagecodecs.QOI.COLORSPACE.LINEAR
    with pytest.raises(imagecodecs.QoiError):
        imagecodecs.qoi_info(encoded[:13])
    with pytest.raises(imagecodecs.QoiError):
        imagecodecs.qoi_info(b'qoiz' + encoded[4:])


@requires_data
@requires_codec('rgbe')
def test_rgbe_decode() -> None:
    """Test RGBE decoding."""
    decode = imagecodecs.rgbe_decode
    encoded = readfile('384x256.hdr')

    out = decode(encoded)
    assert out.shape == (384, 256, 3)
    assert out.dtype == 'float32'
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    out[:] = 0.0
    decode(encoded, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    with pytest.raises(ValueError):
        decode(encoded, header=False)

    with pytest.raises(ValueError):
        decode(encoded[77:])

    out[:] = 0.0
    decode(encoded[77:], out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    out[:] = 0.0
    decode(encoded[77:], rle=True, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    with pytest.raises(ValueError):
        decode(encoded[77:], rle=False, out=out)

    with pytest.raises(imagecodecs.RgbeError):
        # RGBE_ReadPixels_RLE returned READ_ERROR
        decode(encoded, header=False, out=out)

    if SKIP_DATA:
        return

    # no header, no rle
    encoded = readfile('384x256.rgbe.bin')
    with pytest.raises(ValueError):
        # output required if no header
        decode(encoded)

    out[:] = 0.0
    decode(encoded, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)
    image = out.copy()

    out[:] = 0.0
    decode(encoded, header=False, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    out[:] = 0.0
    decode(encoded, header=False, rle=False, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    # TODO: not sure why this succeeds
    # decoding non-rle data with rle=True
    out[:] = 0.0
    decode(encoded, header=False, rle=True, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)
    assert array_equal(out, image)

    encoded_array = numpy.frombuffer(
        encoded, count=-1, dtype=numpy.uint8
    ).reshape((384, 256, 4))
    out = decode(encoded_array)
    assert out.shape == (384, 256, 3)
    assert out.dtype == 'float32'
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)

    out[:] = 0.0
    decode(encoded_array, out=out)
    assert tuple(out[227, 201]) == (133.0, 73.0, 39.0)


@requires_data
@requires_codec('rgbe')
def test_rgbe_roundtrip() -> None:
    """Test RGBE roundtrips."""
    encode = imagecodecs.rgbe_encode
    decode = imagecodecs.rgbe_decode

    data = decode(readfile('384x256.hdr'))
    assert data.shape == (384, 256, 3)
    assert data.dtype == 'float32'
    assert tuple(data[227, 201]) == (133.0, 73.0, 39.0)

    # encode to bytes
    encoded = encode(data)
    assert encoded[:10] == b'#?RADIANCE'
    assert array_equal(data, decode(encoded))
    assert array_equal(data, decode(encode(data, header=True)))
    assert array_equal(data, decode(encode(data, header=True, rle=True)))
    assert array_equal(data, decode(encode(data, out=bytearray)))

    assert array_equal(data[0, 0], numpy.squeeze(decode(encode(data[0, 0]))))

    assert array_equal(data, decode(encode(data, out=len(encoded))))
    assert array_equal(data, decode(encode(data, out=len(encoded) + 4)))
    assert array_equal(data, decode(encode(data, out=bytearray(len(encoded)))))

    with pytest.raises(imagecodecs.RgbeError):
        encode(data, out=1)

    with pytest.raises(imagecodecs.RgbeError):
        encode(data, out=len(encoded) - 1)

    # encode to bytes without header
    encoded = encode(data, header=False)
    assert encoded[:10] != b'#?RADIANCE'
    out = numpy.zeros_like(data)
    decode(encoded, out=out)
    assert array_equal(data, out)

    encoded = encode(data, header=False, rle=True)
    out = numpy.zeros_like(data)
    decode(encoded, out=out)
    assert array_equal(data, out)

    encoded = encode(data, header=False, rle=False)
    out = numpy.zeros_like(data)
    decode(encoded, out=out)
    assert array_equal(data, out)

    # encode to output
    out = numpy.zeros((384, 256, 4), numpy.uint8)
    encode(data, out=out)
    assert array_equal(decode(out), data)

    with pytest.raises(ValueError):
        encode(data, out=numpy.zeros((384, 256, 3), numpy.uint8))

    with pytest.raises(ValueError):
        encode(data, out=numpy.zeros((384, 255, 4), numpy.uint8))

    out = numpy.zeros((384 * 256 * 4), numpy.uint8)
    encode(data, out=out)
    assert array_equal(decode(out.reshape((384, 256, 4))), data)


CCITT_PATH = DATA_PATH / 'ccitt'
CCITT_TIF_FILES = (
    [
        pytest.param(fp, id=fp.relative_to(CCITT_PATH).as_posix())
        for fp in sorted(CCITT_PATH.rglob('*'))
        if fp.suffix.lower() in {'.tif', '.tiff'}
    ]
    if CCITT_PATH.is_dir()
    else []
)


@requires_codec('ccittrle')
@timeout(4)
def test_ccitt_decode() -> None:
    """Test decoding of CCITT compressed TIFF files."""
    # https://github.com/cgohlke/imagecodecs/issues/158
    # infinite loop on crafted G4 input
    with pytest.raises(imagecodecs.Ccittfax4Error):
        imagecodecs.ccittfax4_decode(
            b'\xff\xff\xff1\xbf\xff\xff\xff', width=256
        )


@requires_codec('ccittrle', 'tiff')
@skipif(tifffile is None, reason='tifffile missing')
@parametrize('tif_path', CCITT_TIF_FILES)
def test_ccitt_decode_strips(tif_path: pathlib.Path) -> None:
    """Each CCITT strip decoded individually must match tiff_decode."""
    (
        compression,
        width,
        height,
        rowsperstrip,
        t4options,
        fillorder,
        strips,
    ) = tiff_info(tif_path)

    if compression not in {2, 3, 4}:
        pytest.skip(f'{compression=} is not CCITT')

    raw_tiff = tif_path.read_bytes()
    ground_truth = imagecodecs.tiff_decode(raw_tiff).view(numpy.uint8)

    assert ground_truth.shape == (height, width)

    auto_failures: list[str] = []
    row_start = 0
    for i, raw_strip in enumerate(strips):
        strip_rows = min(rowsperstrip, height - row_start)
        expected = ground_truth[row_start : row_start + strip_rows]

        if len(raw_strip) == 0:
            assert array_equal(
                numpy.zeros((strip_rows, width), dtype=numpy.uint8), expected
            )
            row_start += strip_rows
            continue

        # apply bit reversal when FillOrder = 2 (LSB-to-MSB)
        if fillorder == 2:
            raw_strip = imagecodecs.bitorder_decode(raw_strip)  # noqa: PLW2901

        if compression == 2:
            decoded = imagecodecs.ccittrle_decode(raw_strip, strip_rows, width)
        elif compression == 3:
            decoded = imagecodecs.ccittfax3_decode(
                raw_strip, strip_rows, width, t4options=t4options
            )
        elif compression == 4:
            decoded = imagecodecs.ccittfax4_decode(
                raw_strip, strip_rows, width
            )
        else:
            pytest.fail(f'unexpected {compression=}')

        assert array_equal(decoded, expected)

        # also try width-only decode (auto-height via pre-scan)
        # may fail for corrupt or truncated streams
        try:
            if compression == 2:
                decoded_auto = imagecodecs.ccittrle_decode(
                    raw_strip, width=width
                )
            elif compression == 3:
                decoded_auto = imagecodecs.ccittfax3_decode(
                    raw_strip, width=width, t4options=t4options
                )
            elif compression == 4:
                decoded_auto = imagecodecs.ccittfax4_decode(
                    raw_strip, width=width
                )
        except Exception as exc:
            auto_failures.append(
                f'strip {i}: auto-height decode failed: {exc}'
            )
        else:
            if decoded_auto.shape != expected.shape:
                auto_failures.append(
                    f'strip {i}: auto-height shape mismatch '
                    f'{decoded_auto.shape} != {expected.shape}'
                )
            else:
                assert array_equal(decoded_auto, expected)

        row_start += strip_rows

    assert row_start == height
    if auto_failures:
        pytest.xfail(f'{auto_failures[0]} ({len(auto_failures)} strips)')


@requires_codec('ccittrle', 'tiff')
@skipif(tifffile is None, reason='tifffile missing')
@parametrize(
    'shape',
    [
        pytest.param((32, 64), id='32x64'),
        pytest.param((1, 8), id='1x8'),  # single row
        pytest.param((3, 1), id='3x1'),  # single column
        pytest.param((17, 33), id='17x33'),  # odd dimensions
    ],
)
@parametrize('compression', ['ccittrle', 'ccittfax3', 'ccittfax4'])
@parametrize(
    'pattern',
    [
        'all_white',
        'all_black',
        'h_stripes',
        'v_stripes',
        'checkerboard',
        'random',
        'center_pixel',
        'border',
    ],
)
def test_ccitt_roundtrip(
    pattern: str, compression: str, shape: tuple[int, int]
) -> None:
    """Test roundtrip of CCITT strip encoding and decoding.

    Use tiff_encode as the encoder and the matching ccitt*_decode as decoder.
    Verify that each decoded strip equals the original pattern data.
    """
    height, width = shape
    data = image_pattern(pattern, shape)

    encoded = imagecodecs.tiff_encode(
        data,
        compression=compression,
        photometric='minisblack',
        bitspersample=1,
    )

    comp, w, h, rowsperstrip, t4options, fillorder, strips = tiff_info(encoded)

    assert w == width
    assert h == height
    assert comp in {2, 3, 4}

    # bool_ viewed as uint8: False=0=white, True=1=black
    expected_u8 = data.view(numpy.uint8)

    row_start = 0
    for _, raw_strip in enumerate(strips):
        strip_rows = min(rowsperstrip, height - row_start)
        expected_strip = expected_u8[row_start : row_start + strip_rows]

        if fillorder == 2:
            raw_strip = imagecodecs.bitorder_decode(raw_strip)  # noqa: PLW2901

        if comp == 2:
            decoded = imagecodecs.ccittrle_decode(raw_strip, width=width)
        elif comp == 3:
            decoded = imagecodecs.ccittfax3_decode(
                raw_strip, width=width, t4options=t4options
            )
        elif comp == 4:
            decoded = imagecodecs.ccittfax4_decode(raw_strip, width=width)
        else:
            pytest.fail(f'unexpected compression {comp} in encoded TIFF')

        assert array_equal(decoded, expected_strip)
        row_start += strip_rows

    assert row_start == height


@requires_codec('cms')
def test_cms_profile() -> None:
    """Test cms_profile function."""
    from imagecodecs import CmsError, cms_profile, cms_profile_validate

    transferfunction: Any

    with pytest.raises(CmsError):
        cms_profile_validate(b'12345')

    profile = cms_profile(None)
    cms_profile_validate(profile)
    profile = cms_profile('null')
    cms_profile_validate(profile)
    profile = cms_profile('gray')
    cms_profile_validate(profile)
    profile = cms_profile('rgb')
    cms_profile_validate(profile)
    profile = cms_profile('srgb')
    cms_profile_validate(profile)
    profile = cms_profile('xyz')
    cms_profile_validate(profile)
    profile = cms_profile('lab2')
    cms_profile_validate(profile)
    profile = cms_profile('lab4')
    cms_profile_validate(profile)
    profile = cms_profile('adobergb')
    cms_profile_validate(profile)
    profile = cms_profile('linearrgb')
    cms_profile_validate(profile)
    for name in ('displayp3', 'rec2020', 'sgray'):
        cms_profile_validate(cms_profile(name))
    for curve in ('srgb', 'rec709', 'SRGB'):
        cms_profile_validate(
            cms_profile(
                'rgb',
                whitepoint=(0.3127, 0.3290),
                primaries=(0.64, 0.33, 0.30, 0.60, 0.15, 0.06),
                transferfunction=curve,
            )
        )
        cms_profile_validate(cms_profile('gray', transferfunction=curve))

    with pytest.raises(ValueError):
        cms_profile('rgb', transferfunction='foo')
    with pytest.raises(ValueError):
        cms_profile('srgb', transferfunction='srgb')
    with pytest.raises(ValueError):
        cms_profile('displayp3', whitepoint=(0.3127, 0.3290))
    with pytest.raises(ValueError):
        cms_profile('sgray', gamma=2.2)

    primaries = [
        2748779008 / 4294967295,
        1417339264 / 4294967295,
        1.0,
        1288490240 / 4294967295,
        2576980480 / 4294967295,
        1.0,
        644245120 / 4294967295,
        257698032 / 4294967295,
        1.0,
    ]
    whitepoint = [1343036288 / 4294967295, 1413044224 / 4294967295, 1.0]
    transferfunction = numpy.arange(1024, dtype=numpy.uint16)

    profile = cms_profile(
        'gray', whitepoint=whitepoint, transferfunction=transferfunction
    )
    cms_profile_validate(profile)

    transferfunction = transferfunction.astype(numpy.float32)
    transferfunction /= 1024
    profile = cms_profile(
        'rgb',
        whitepoint=whitepoint,
        primaries=primaries,
        transferfunction=transferfunction,
    )
    cms_profile_validate(profile)

    transferfunction = [transferfunction, transferfunction, transferfunction]
    profile = cms_profile(
        'rgb',
        whitepoint=whitepoint,
        primaries=primaries,
        transferfunction=transferfunction,
    )
    cms_profile_validate(profile)

    # xyY
    profile1 = cms_profile(
        'rgb',
        whitepoint=whitepoint,
        primaries=primaries,
        gamma=2.19921875,
    )
    cms_profile_validate(profile1)

    # xy
    profile2 = cms_profile(
        'rgb',
        whitepoint=[1343036288 / 4294967295, 1413044224 / 4294967295],
        primaries=[
            2748779008 / 4294967295,
            1417339264 / 4294967295,
            1288490240 / 4294967295,
            2576980480 / 4294967295,
            644245120 / 4294967295,
            257698032 / 4294967295,
        ],
        gamma=2.19921875,
    )
    cms_profile_validate(profile2)

    # xy rationals
    profile3 = cms_profile(
        'rgb',
        whitepoint=[1343036288, 4294967295, 1413044224, 4294967295],
        primaries=[
            2748779008,
            4294967295,
            1417339264,
            4294967295,
            1288490240,
            4294967295,
            2576980480,
            4294967295,
            644245120,
            4294967295,
            257698032,
            4294967295,
        ],
        gamma=2.19921875,
    )
    cms_profile_validate(profile3)

    assert profile1 == profile2
    assert profile1 == profile3


@requires_codec('cms')
def test_cms_info() -> None:
    """Test cms_info function."""
    from imagecodecs import cms_info, cms_profile

    keys = {
        '_codec',
        'version',
        'deviceclass',
        'colorspace',
        'channels',
        'pcs',
        'renderingintent',
        'ismatrixshaper',
        'datetime',
        'whitepoint',
        'primaries',
        'gamma',
        'description',
        'manufacturer',
        'model',
        'copyright',
    }

    for name in (
        'srgb',
        'xyz',
        'lab2',
        'lab4',
        'adobergb',
        'linearrgb',
        'displayp3',
        'rec2020',
        'sgray',
    ):
        info = cms_info(cms_profile(name))
        assert set(info) == keys, name
        # constant creation date for reproducible output
        assert info['datetime'] == '2023-11-14T22:13:20', name

    info = cms_info(cms_profile('srgb'))
    assert info['_codec'] == 'cms'
    assert info['colorspace'] == 'rgb'
    assert info['channels'] == 3
    assert info['pcs'] == 'xyz'
    assert info['deviceclass'] == 'display'
    assert info['ismatrixshaper'] is True
    assert info['version'] == round(info['version'], 1)
    assert info['primaries'] is not None
    # sRGB uses a parametric curve, not a pure power law
    assert info['gamma'] is None

    info = cms_info(cms_profile('adobergb'))
    assert info['_codec'] == 'cms'
    assert info['colorspace'] == 'rgb'
    assert info['description'] == 'Adobe RGB (compatible)'
    assert info['manufacturer'] == 'Imagecodecs'
    assert info['model'] == 'Adobe RGB (compatible)'
    assert info['copyright'] == 'Public Domain'
    assert info['whitepoint'] is not None
    assert info['whitepoint'][:2] == pytest.approx(
        (0.3127, 0.3290), abs=1e-3  # D65
    )
    assert info['primaries'] is not None
    assert info['primaries'][0][0] == pytest.approx(0.64, abs=1e-3)  # red x
    assert info['primaries'][1][1] == pytest.approx(0.71, abs=1e-3)  # green y
    assert info['gamma'] == pytest.approx(2.2, abs=1e-2)

    info = cms_info(cms_profile('linearrgb'))
    assert info['_codec'] == 'cms'
    assert info['description'] == 'Linear RGB'
    assert info['gamma'] == pytest.approx(1.0)

    for name, description, red_x, green_y in (
        ('displayp3', 'Display P3', 0.680, 0.690),
        ('rec2020', 'Rec. 2020', 0.708, 0.797),
    ):
        info = cms_info(cms_profile(name))  # type: ignore[arg-type]
        assert info['colorspace'] == 'rgb'
        assert info['description'] == description
        assert info['whitepoint'][:2] == pytest.approx(
            (0.3127, 0.3290), abs=1e-3
        )
        assert info['primaries'][0][0] == pytest.approx(red_x, abs=1e-3)
        assert info['primaries'][1][1] == pytest.approx(green_y, abs=1e-3)
        assert info['gamma'] is None

    info = cms_info(cms_profile('sgray'))
    assert info['colorspace'] == 'gray'
    assert info['description'] == 'sGray'
    assert info['primaries'] is None

    info = cms_info(cms_profile('xyz'))
    assert info['_codec'] == 'cms'
    assert info['colorspace'] == 'xyz'
    assert info['primaries'] is None
    assert info['gamma'] is None

    info = cms_info(cms_profile('lab2'))
    assert info['colorspace'] == 'lab'

    # round-trip: whitepoint and gamma survive save/reload
    whitepoint = [0.3127, 0.3290, 1.0]
    info = cms_info(cms_profile('gray', whitepoint=whitepoint, gamma=1.8))
    assert info['whitepoint'] is not None
    assert info['whitepoint'][:2] == pytest.approx((0.3127, 0.3290), abs=1e-3)
    assert info['gamma'] == pytest.approx(1.8, abs=1e-2)


@requires_codec('cms')
def test_cms_named_curves() -> None:
    """Test cms_profile with named transfer functions."""
    from imagecodecs import cms_profile, cms_transform

    srgb = cms_profile('srgb')

    # rgb with sRGB primaries and curve matches built-in sRGB
    profile = cms_profile(
        'rgb',
        whitepoint=(0.3127, 0.3290),
        primaries=(0.64, 0.33, 0.30, 0.60, 0.15, 0.06),
        transferfunction='srgb',
    )
    data = image_data('rgb', numpy.uint8)
    decoded = cms_transform(data, profile, srgb)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert_allclose(decoded, data, atol=1, rtol=0)

    # sGray to sRGB keeps neutral values
    data = numpy.arange(256, dtype=numpy.uint8).reshape(16, 16)
    decoded = cms_transform(data, cms_profile('sgray'), srgb)
    assert decoded.shape == (16, 16, 3)
    assert decoded.dtype == numpy.uint8
    for i in range(3):
        assert_allclose(decoded[..., i], data, atol=1, rtol=0)

    # Rec.709 inverse OETF of 0.5
    data = numpy.full((4, 4, 3), 0.5, dtype=numpy.float32)
    decoded = cms_transform(
        data,
        cms_profile('rec2020'),
        cms_profile('xyz'),
        intent='relative_colorimetric',
    )
    assert decoded.shape == (4, 4, 3)
    assert decoded.dtype == numpy.float32
    assert_allclose(
        decoded[..., 1], ((0.5 + 0.099) / 1.099) ** (1 / 0.45), atol=1e-3
    )


@requires_codec('cms')
def test_cms_output_shape() -> None:
    """Test _cms_output_shape function."""
    from imagecodecs._cms import _cms_format, _cms_output_shape

    for args, colorspace, planar, expected in (
        (((6, 7), 'u1', 'gray'), 'gray', 0, (6, 7)),
        (((6, 7, 2), 'u1', 'graya'), 'graya', 0, (6, 7, 2)),
        (((5, 6, 7), 'u1', 'gray'), 'gray', 0, (5, 6, 7)),
        (((6, 7, 3), 'u1', 'rgb'), 'gray', 0, (6, 7)),
        (((6, 7, 3), 'u1', 'rgb'), 'rgb', 0, (6, 7, 3)),
        (((6, 7, 3), 'u1', 'rgb'), 'rgba', 0, (6, 7, 4)),
        (((6, 7, 4), 'u1', 'rgba'), 'rgb', 0, (6, 7, 3)),
        (((6, 7, 4), 'u1', 'rgba'), 'cmyk', 0, (6, 7, 4)),
        (((6, 7), 'u1', 'gray'), 'rgb', 0, (6, 7, 3)),
        (((6, 7), 'u1', 'gray'), 'rgba', 0, (6, 7, 4)),
        # planar
        (((6, 7), 'u1', 'gray'), 'rgb', 1, (3, 6, 7)),
        (((6, 7, 2), 'u1', 'graya'), 'graya', 1, (2, 6, 7)),
        (((6, 7, 2), 'u1', 'graya'), 'rgba', 1, (4, 6, 7)),
        (((3, 6, 7), 'u1', 'rgb', 1), 'gray', 0, (6, 7)),
        (((3, 6, 7), 'u1', 'rgb', 1), 'rgb', 0, (6, 7, 3)),
        (((3, 6, 7), 'u1', 'rgb', 1), 'cmyk', 1, (4, 6, 7)),
        (((6, 7, 3), 'u1', 'rgb', 0), 'rgba', 1, (4, 6, 7)),
        (((5, 6, 7), 'u1', 'gray'), 'rgb', 1, (5, 3, 6, 7)),
        (((5, 3, 6, 7), 'u1', 'rgb', 1), 'rgba', 1, (5, 4, 6, 7)),
        (((5, 3, 6, 7), 'u1', 'rgb', 1), 'gray', 0, (5, 6, 7)),
    ):
        fmt = _cms_format(*args)
        # print(imagecodecs._cms._cms_format_decode(fmt))
        shape = _cms_output_shape(fmt, args[0], colorspace, planar)
        assert shape == expected

    fmt = _cms_format((6, 7), numpy.uint8, 'gray')
    with pytest.raises(RuntimeError):
        # output planar with samples < 2
        _cms_output_shape(fmt, (6, 7), 'gray', 1)

    fmt = _cms_format((3, 6, 7), numpy.uint8, 'rgb')
    with pytest.raises(RuntimeError):
        # input planar with ndim < 2
        _cms_output_shape(fmt, (6, 7), 'gray', 1)


@requires_codec('cms')
def test_cms_format() -> None:
    """Test _cms_format function."""
    from imagecodecs._cms import _cms_format, _cms_format_decode

    for args, (dtype, pixeltype, samples, planar, swap, swapfirst) in (
        # data types
        (((1, 1), 'u1'), ('u1', 3, 1, False, False, False)),
        (((1, 1), 'u2'), ('u2', 3, 1, False, False, False)),
        (((1, 1), '>u1'), ('u1', 3, 1, False, False, False)),
        (((1, 1), '>u2'), ('>u2', 3, 1, False, False, False)),
        # (((1, 1), '<f2'), ('f2', 3, 1, False, False, False)),
        (((1, 1), '>f4'), ('>f4', 3, 1, False, False, False)),
        (((1, 1), '<f8'), ('f8', 3, 1, False, False, False)),
        # auto detect pixeltype
        # always gray, except uint8 with 3|4 contig samples are RGB
        (((1, 1, 1), 'u1'), ('u1', 3, 1, False, False, False)),
        (((1, 1, 2), 'u1'), ('u1', 3, 1, False, False, False)),  # not GA
        (((1, 1, 3), 'u1'), ('u1', 4, 3, False, False, False)),
        (((1, 1, 4), 'u1'), ('u1', 4, 4, False, False, False)),
        (((1, 1, 5), 'u1'), ('u1', 3, 1, False, False, False)),  # not CMYKA
        (((1, 1, 6), 'u1'), ('u1', 3, 1, False, False, False)),
        (((1, 1, 3), 'u2'), ('u2', 3, 1, False, False, False)),  # not RGB
        (((1, 1, 4), 'u2'), ('u2', 3, 1, False, False, False)),  # not RGBA
        (((1, 1, 5), 'u2'), ('u2', 3, 1, False, False, False)),  # not CMYKA
        (((2, 1, 1), 'u1'), ('u1', 3, 1, False, False, False)),  # not GA
        (((3, 1, 1), 'u1'), ('u1', 3, 1, False, False, False)),  # not RGB
        (((1, 3), 'u1'), ('u1', 3, 1, False, False, False)),  # not RGB
        (((1, 1, 1, 3), 'u1'), ('u1', 3, 1, False, False, False)),  # not RGB
        # auto detect pixeltype with planar set
        (((1, 1, 3), 'u1', None, True), ('u1', 3, 1, True, False, False)),
        (((1, 1, 3), 'u1', None, False), ('u1', 4, 3, False, False, False)),
        (((1, 1, 4), 'u1', None, False), ('u1', 4, 4, False, False, False)),
        (((2, 1, 3), 'u1', None, True), ('u1', 3, 2, True, False, False)),
        (((2, 1, 3), 'u1', None, False), ('u1', 4, 3, False, False, False)),
        (((2, 1, 3), 'u2', None, False), ('u2', 4, 3, False, False, False)),
        (((2, 1, 4), 'u1', None, False), ('u1', 4, 4, False, False, False)),
        (((3, 1, 3), 'u1', None, True), ('u1', 4, 3, True, False, False)),
        (((4, 1, 3), 'u1', None, True), ('u1', 4, 4, True, False, False)),
        (((4, 1, 3), 'u2', None, True), ('u2', 4, 4, True, False, False)),
        # auto detect planar with colorspace set
        (((2, 1, 1), 'u1', 'gray'), ('u1', 3, 1, False, False, False)),
        (((2, 1, 2), 'u1', 'gray'), ('u1', 3, 1, False, False, False)),
        (((2, 1, 3), 'u1', 'gray'), ('u1', 3, 1, False, False, False)),
        (((2, 1, 2), 'u1', 'graya'), ('u1', 3, 2, False, False, False)),
        (((2, 1, 3), 'u1', 'graya'), ('u1', 3, 2, True, False, False)),
        (((3, 1, 3), 'u1', 'rgb'), ('u1', 4, 3, False, False, False)),
        (((3, 1, 4), 'u1', 'rgb'), ('u1', 4, 4, False, False, False)),
        (((3, 1, 4), 'u1', 'rgba'), ('u1', 4, 4, False, False, False)),
        (((4, 1, 3), 'u1', 'rgba'), ('u1', 4, 4, True, False, False)),
        (((3, 1, 2), 'u1', 'rgb'), ('u1', 4, 3, True, False, False)),
        (((4, 1, 3), 'u1', 'cmy'), ('u1', 5, 3, False, False, False)),
        (((4, 1, 3), 'u1', 'cmyk'), ('u1', 6, 4, True, False, False)),
        (((4, 1, 4), 'u1', 'cmyk'), ('u1', 6, 4, False, False, False)),
        (((4, 1, 5), 'u1', 'cmyk'), ('u1', 6, 5, False, False, False)),
        (((4, 1, 5), 'u1', 'cmyka'), ('u1', 6, 5, False, False, False)),
        (((5, 1, 4), 'u1', 'cmyka'), ('u1', 6, 5, True, False, False)),
        # colorspace and planar set
        (((2, 1, 1), 'u1', 'gray', False), ('u1', 3, 1, False, False, False)),
        (((2, 1, 2), 'u1', 'gray', False), ('u1', 3, 1, False, False, False)),
        (((2, 1, 3), 'u1', 'gray', False), ('u1', 3, 1, False, False, False)),
        (((2, 1, 2), 'u1', 'graya', False), ('u1', 3, 2, False, False, False)),
        (((2, 1, 3), 'u1', 'graya', True), ('u1', 3, 2, True, False, False)),
        (((3, 1, 3), 'u1', 'rgb', False), ('u1', 4, 3, False, False, False)),
        (((3, 1, 4), 'u1', 'rgb', False), ('u1', 4, 4, False, False, False)),
        (((3, 1, 4), 'u1', 'rgba', False), ('u1', 4, 4, False, False, False)),
        (((4, 1, 3), 'u1', 'rgba', True), ('u1', 4, 4, True, False, False)),
        (((4, 1, 3), 'u1', 'rgb', True), ('u1', 4, 4, True, False, False)),
        (((4, 1, 3), 'u1', 'cmy', False), ('u1', 5, 3, False, False, False)),
        (((3, 1, 3), 'u1', 'cmy', True), ('u1', 5, 3, True, False, False)),
        (((4, 1, 3), 'u1', 'cmyk', True), ('u1', 6, 4, True, False, False)),
        (((4, 1, 4), 'u1', 'cmyk', False), ('u1', 6, 4, False, False, False)),
        (((4, 1, 5), 'u1', 'cmyk', False), ('u1', 6, 5, False, False, False)),
        (((4, 1, 5), 'u1', 'cmyka', False), ('u1', 6, 5, False, False, False)),
        (((5, 1, 4), 'u1', 'cmyka', True), ('u1', 6, 5, True, False, False)),
        (((5, 1, 4), 'u1', 'cmyk', True), ('u1', 6, 5, True, False, False)),
        # swapped colorspaces
        (((3, 1, 1), 'u1', 'bgr'), ('u1', 4, 3, True, True, False)),
        (((4, 1, 1), 'u1', 'bgr'), ('u1', 4, 4, True, True, False)),
        (((4, 1, 1), 'u1', 'abgr'), ('u1', 4, 4, True, True, False)),
        (((4, 1, 1), 'u1', 'bgra'), ('u1', 4, 4, True, True, True)),
        (((4, 1, 1), 'u1', 'kymc'), ('u1', 6, 4, True, True, False)),
        (((4, 1, 1), 'u1', 'kcmy'), ('u1', 6, 4, True, False, True)),
    ):
        fmt = _cms_format(*args)
        fmt = _cms_format_decode(fmt)
        assert fmt.dtype == dtype
        assert fmt.pixeltype == pixeltype
        assert fmt.samples == samples
        assert fmt.planar == planar
        assert fmt.swap == swap
        assert fmt.swapfirst == swapfirst

    for args in (
        ((5, 1, 5), 'u1', None, False),  # cannot guess 5 noncontig samples
        ((5, 1, 5), 'u1', None, True),  # cannot guess 5 contig samples
        ((5, 1, 5), 'u1', 'rgb'),  # not rgb(a)
    ):
        with pytest.raises(ValueError):
            fmt = _cms_format(*args)
            # fmt = _cms_format_decode(fmt)


@requires_codec('cms')
def test_cms() -> None:
    """Test planar sRGB float to uint16 transform."""
    # https://github.com/mm2/Little-CMS/issues/420
    from imagecodecs import cms_profile, cms_transform

    data = image_data('rgb', numpy.float32, planar=True)
    out = cms_transform(
        data,
        cms_profile('srgb'),
        outprofile=cms_profile('srgb'),
        colorspace='rgb',
        outcolorspace='rgb',
        planar=True,
        outplanar=True,
        outdtype=numpy.uint16,
        verbose=True,
    )
    assert out.shape == data.shape
    assert out.dtype == 'u2'
    assert out[:, -1, -1].tolist() == [36947, 34042, 10460]


@requires_codec('cms')
@parametrize('outdtype', list('BHfde'))
@parametrize('dtype', list('BHfde'))
@parametrize('planar', [False, True])
@parametrize('outplanar', [False, True])
@parametrize('out', [None, True])
def test_cms_identity_transforms(
    *,
    dtype: DTypeLike,
    outdtype: DTypeLike | None,
    planar: bool,
    outplanar: bool,
    out: NDArray[Any] | bool | None,
) -> None:
    """Test CMS identity transforms."""
    from imagecodecs import cms_profile, cms_transform

    if outplanar and outdtype == 'e':
        pytest.skip('xfail - half float planar output not supported')

    shape = (3, 256, 253) if planar else (256, 253, 3)
    dtype = numpy.dtype(dtype)

    outshape: Any = (3, 256, 253) if outplanar else (256, 253, 3)
    outdtype = numpy.dtype(outdtype)
    if out:
        out = numpy.zeros(outshape, outdtype)
        outshape = None
        outdtype = None

    if dtype.kind == 'u':
        data = RNG.integers(0, 2 ** (dtype.itemsize * 8) - 1, shape, dtype)
    else:
        data = RNG.random(shape).astype(dtype)

    assert not isinstance(out, bool)

    output = cms_transform(
        data,
        profile=cms_profile('srgb'),
        outprofile=cms_profile('srgb'),
        colorspace='rgb',
        outcolorspace='rgb',
        planar=planar,
        outplanar=outplanar,
        outdtype=outdtype,
        verbose=True,
        out=out,
    )
    if out is None:
        out = output
    if shape != out.shape:
        if planar:
            out = numpy.moveaxis(out, -1, 0)
        else:
            out = numpy.moveaxis(out, 0, -1)
    if dtype == out.dtype or (dtype.kind == 'f' and out.dtype.kind == 'f'):
        if dtype.kind == 'u':
            assert array_equal(data, out)
        else:
            # float16 requires lcms2 2.17+ to pass
            assert_allclose(data, out, atol=0.001)
    else:
        # compare normalized to [0, 1]
        data_norm = (
            data / numpy.iinfo(dtype).max  # type: ignore[type-var]
            if dtype.kind == 'u'
            else data
        )
        out_norm = (
            out / numpy.iinfo(out.dtype).max if out.dtype.kind == 'u' else out
        )
        assert_allclose(data_norm, out_norm, atol=0.005, rtol=0)


@requires_codec('cms')
@parametrize('outplanar', [False, True])
@parametrize('planar', [False, True])
def test_cms_multiframe(*, planar: bool, outplanar: bool) -> None:
    """Test CMS identity transform on multi-frame (4D) arrays."""
    from imagecodecs import cms_profile, cms_transform

    data = image_data('rgb', numpy.uint8, frames=True)  # (frames, h, w, 3)
    nframes, h, w, nchannels = data.shape
    if planar:
        data = numpy.ascontiguousarray(numpy.moveaxis(data, -1, -3))
        # shape: (frames, 3, h, w)

    output = cms_transform(
        data,
        profile=cms_profile('srgb'),
        outprofile=cms_profile('srgb'),
        planar=planar,
        outplanar=outplanar,
    )

    if outplanar:
        assert output.shape == (nframes, nchannels, h, w)
    else:
        assert output.shape == (nframes, h, w, nchannels)
    assert output.dtype == data.dtype

    # verify frame-by-frame consistency with single-frame transform
    for f in range(nframes):
        frame = numpy.ascontiguousarray(data[f])
        expected = cms_transform(
            frame,
            profile=cms_profile('srgb'),
            outprofile=cms_profile('srgb'),
            planar=planar,
            outplanar=outplanar,
        )
        assert array_equal(output[f], expected)


@requires_codec('cms')
def test_cms_colorspace_inference() -> None:
    """Test that colorspace is inferred from ICC profiles."""
    from imagecodecs import cms_profile, cms_transform

    data = image_data('rgb', numpy.uint8)  # (H, W, 3)
    # no colorspace/outcolorspace passed - should be inferred from profiles
    output = cms_transform(data, cms_profile('srgb'), cms_profile('srgb'))
    assert output.shape == data.shape
    assert output.dtype == data.dtype
    assert array_equal(data, output)

    data_gray = image_data('gray', numpy.uint8).squeeze()  # (H, W)
    gray_profile = cms_profile('gray', gamma=2.2)
    output_gray = cms_transform(data_gray, gray_profile, gray_profile)
    assert output_gray.shape == data_gray.shape
    assert output_gray.dtype == data_gray.dtype


# test data from https://entropymine.com/jason/bmpsuite
BMP_PATH = DATA_PATH / 'bmpsuite'

BMP_FILES = [
    f'{folder}/{f.stem}'
    for folder in ('g', 'q')
    for f in dataglob(f'bmpsuite/{folder}/*.bmp')
]

# WIC scales 1 and 2-bit bitfields to less than full range
BMP_WIC_ATOL = {'q/rgb16-231': 64, 'q/rgba16-1924': 64, 'q/rgb16-3103': 4}

# bitfields narrower or wider than 8 bits vs. 8-bit reference images
BMP_REFERENCE = {
    'q/rgb32-111110': 'g/rgb24',
    'q/rgba32-61754': 'q/rgba32-1',
    'q/rgba32-81284': 'q/rgba32-1',
}


@requires_data
@requires_codec('bmp')
@parametrize('name', BMP_FILES)
def test_bmpsuite(name: str) -> None:
    """Test BMP codec with bmpsuite files."""
    good = name.startswith('g/')
    filename = BMP_PATH / f'{name}.bmp'
    with open(filename, 'rb') as fh:
        encoded = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

        assert imagecodecs.bmp_check(encoded)
        try:
            decoded = imagecodecs.bmp_decode(encoded)
            info = imagecodecs.bmp_info(encoded)
        except Exception:
            if good:
                raise
            pytest.skip('questionable file not supported')
        rgb = imagecodecs.bmp_decode(encoded, asrgb=True)
        try:
            wic = imagecodecs.wic_decode(encoded)
        except Exception:
            wic = None

    assert info['_codec'] == 'bmp'
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype

    if not good or 'nonsquare' in name or 'bg' in name:
        pass
    elif decoded.ndim == 2:
        assert decoded[19, 98] == 0
    else:
        assert tuple(decoded[19, 98]) == (0, 0, 0)

    assert array_equal(
        decoded,
        imagecodecs.bmp_decode(imagecodecs.bmp_encode(decoded, ppm=3780)),
    )

    if name in BMP_REFERENCE:
        expected = imagecodecs.bmp_decode(
            (BMP_PATH / f'{BMP_REFERENCE[name]}.bmp').read_bytes()
        )
        assert decoded.shape == expected.shape
        # 4-bit alpha is quantized to steps of 17
        assert_allclose(decoded, expected, atol=8, rtol=0)

    if wic is not None:
        if wic.dtype == numpy.uint16:
            wic = numpy.round(wic / 257.0).astype(numpy.uint8)
        assert wic.shape[:2] == rgb.shape[:2]
        samples = min(wic.shape[-1], rgb.shape[-1])
        assert_allclose(
            rgb[..., :samples],
            wic[..., :samples],
            atol=BMP_WIC_ATOL.get(name, 1),
            rtol=0,
        )


@requires_codec('bmp')
def test_bmp_crash() -> None:
    """Test decode malformed 1-bit BMP."""
    # https://github.com/cgohlke/imagecodecs/issues/147
    data = bytes.fromhex(
        '424d3200000000e80000360000002800000001000000ffffff7f0100180000000000'
        '32000000000000000000000000000000000000000000000000000000000000000000'
        '00000000000000000000000000000000000000000000000000000000000000000000'
        '00000000000000000000000000000000'
    )
    with pytest.raises(imagecodecs.BmpError):
        imagecodecs.bmp_decode(data)


@parametrize('optimize', [False, True])
@parametrize('smoothing', [0, 25])
@parametrize('subsampling', ['444', '422', '420', '411', '440'])
@parametrize('fancyupsampling', [False, True])
@parametrize('itype', ['rgb', 'rgba', 'gray'])
@parametrize('codec', ['jpeg8', 'jpeg12', 'jpegli', 'mozjpeg'])
def test_jpeg_encode(
    *,
    codec: str,
    itype: str,
    subsampling: str,
    fancyupsampling: bool,
    smoothing: int,
    optimize: bool,
) -> None:
    """Test various JPEG encode options."""
    # general and default options are tested in test_image_roundtrips
    atol = 24 if subsampling != '411' else 48
    encode: Any
    decode: Any
    dtype: DTypeLike
    match codec:
        case 'jpeg8':
            if not imagecodecs.JPEG.available or imagecodecs.JPEG.legacy:
                pytest.skip('jpeg missing or legacy')
            dtype = 'uint8'
            decode = imagecodecs.jpeg_decode
            encode = imagecodecs.jpeg_encode
        case 'jpeg12':
            if not imagecodecs.JPEG.available or imagecodecs.JPEG.legacy:
                pytest.skip('jpeg missing or legacy')
            # if not optimize:
            #     pytest.skip('xfail - jpeg12 fails without optimize')
            dtype = 'uint16'
            decode = imagecodecs.jpeg_decode
            encode = imagecodecs.jpeg_encode
            atol = atol * 16
        case 'jpegli':
            if not imagecodecs.JPEGLI.available:
                pytest.skip('jpegli missing')
            dtype = 'uint8'
            decode = imagecodecs.jpegli_decode
            encode = imagecodecs.jpegli_encode
        case 'mozjpeg':
            if not imagecodecs.MOZJPEG.available:
                pytest.skip('mozjpeg missing')
            dtype = 'uint8'
            decode = imagecodecs.mozjpeg_decode
            encode = imagecodecs.mozjpeg_encode
        case _:
            raise ValueError(codec)

    dtype = numpy.dtype(dtype)
    data = image_data(itype, dtype)
    data = data[:32, :16].copy()  # make divisible by subsamples

    encoded = encode(
        data,
        level=95,
        subsampling=subsampling,
        smoothing=smoothing,
        optimize=optimize,
    )
    decoded = decode(encoded, fancyupsampling=fancyupsampling)

    if itype == 'gray':
        decoded = decoded.reshape(data.shape)

    assert_allclose(data, decoded, atol=atol)


@requires_data
@requires_codec('jpeg')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_jpeg_decode(output: str) -> None:
    """Test JPEG 8-bit decoder with separate tables."""
    decode = imagecodecs.jpeg_decode
    data = readfile(DATA_PATH / 'bytes.jpeg8.bin')
    tables = readfile(DATA_PATH / 'bytes.jpeg8_tables.bin')
    bytesimg = numpy.frombuffer(readfile('bytes.bin'), 'uint8').reshape(
        (16, 16)
    )
    decoded: Any

    if output == 'new':
        decoded = decode(data, tables=tables)
    elif output == 'out':
        decoded = numpy.zeros_like(bytesimg)
        decode(data, tables=tables, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(bytesimg.nbytes)
        decoded = decode(data, tables=tables, out=decoded)
    assert array_equal(bytesimg, decoded)


@requires_data
@requires_codec('jpeg', skip='legacy')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_jpeg12_decode(output: str) -> None:
    """Test JPEG 12-bit decoder with separate tables."""
    decode = imagecodecs.jpeg_decode
    data = readfile(DATA_PATH / 'words.jpeg12.bin')
    tables = readfile(DATA_PATH / 'words.jpeg12_tables.bin')
    wordsimg = numpy.frombuffer(readfile('words.bin'), 'uint16').reshape(
        (36, 36, 3)
    )
    decoded: Any

    if output == 'new':
        decoded = decode(data, tables=tables)
    elif output == 'out':
        decoded = numpy.zeros_like(wordsimg)
        decode(data, tables=tables, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(wordsimg.nbytes)
        decoded = decode(data, tables=tables, out=decoded)

    assert (
        numpy.max(
            numpy.abs(
                wordsimg.astype(numpy.int32) - decoded.astype(numpy.int32)
            )
        )
        < 2
    )


@requires_codec('jpeg')
def test_jpeg_rgb_mode() -> None:
    """Test JPEG encoder in RGBA mode."""
    # https://github.com/cgohlke/tifffile/issues/146
    rgb = imagecodecs.JPEG.CS.RGB
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(
        data, colorspace=rgb, outcolorspace=rgb, subsampling='444', level=99
    )
    assert b'JFIF' not in encoded[:16]
    decoded = imagecodecs.jpeg_decode(
        encoded,
        colorspace=rgb,
        outcolorspace=rgb,
    )
    assert_allclose(data, decoded, atol=8)


@requires_codec('jpeg')
def test_jpeg_bitspersample() -> None:
    """Test JPEG encoder with bitspersample=8, lossless=False."""
    # https://github.com/cgohlke/imagecodecs/issues/116
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(
        data,
        colorspace='RGB',
        outcolorspace='RGB',
        subsampling='444',
        level=99,
        bitspersample=8,
        lossless=False,
    )
    assert b'JFIF' not in encoded[:16]
    decoded = imagecodecs.jpeg_decode(
        encoded,
        colorspace='RGB',
        outcolorspace='RGB',
    )
    assert_allclose(data, decoded, atol=8)


@requires_codec('jpeg')
@parametrize('scale', [2, 4, 8, (1, 2), (1, 4)])
def test_jpeg_decode_scale(scale: int | tuple[int, int]) -> None:
    """Test JPEG 8-bit decoder with DCT-domain scaling."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, level=95)
    assert imagecodecs.jpeg_check(encoded)
    decoded = imagecodecs.jpeg_decode(encoded, scale=scale)
    num, denom = (1, scale) if isinstance(scale, int) else scale
    expected_height = (data.shape[0] * num + denom - 1) // denom
    expected_width = (data.shape[1] * num + denom - 1) // denom
    assert decoded.shape == (expected_height, expected_width, data.shape[2])
    assert decoded.dtype == data.dtype


@requires_codec('cms', 'jpeg', skip='legacy')
def test_jpeg_iccprofile() -> None:
    """Test JPEG 8-bit encoder/decoder ICC profile roundtrip."""
    data = image_data('rgb', numpy.uint8)
    iccprofile = imagecodecs.cms_profile('srgb')
    encoded = imagecodecs.jpeg_encode(data, level=95, iccprofile=iccprofile)
    info = imagecodecs.jpeg_info(encoded)
    assert info['iccprofile'] == iccprofile
    assert info['colorspace'] == 'YCbCr'
    assert info['image_height'] == data.shape[0]
    assert info['image_width'] == data.shape[1]
    assert info['num_components'] == 3
    assert info['bitspersample'] == 8


@requires_codec('jpeg')
def test_jpeg_info() -> None:
    """Test jpeg_info metadata."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, level=95)
    info = imagecodecs.jpeg_info(encoded)
    assert info['shape'] == data.shape
    assert info['image_height'] == data.shape[0]
    assert info['image_width'] == data.shape[1]
    assert info['num_components'] == 3
    assert info['bitspersample'] == 8
    assert info['colorspace'] == 'YCbCr'
    assert info['dtype'] == numpy.uint8
    assert info['iccprofile'] is None
    assert info['subsampling'] == (2, 2)
    assert not info['progressive']
    assert not info['arithmetic']
    assert not info['lossless']
    assert info['predictor'] is None
    assert info['pointtransform'] is None
    assert info['restartinterval'] == 0
    # scale= shrinks 'shape' but leaves image_height/image_width unchanged
    info2 = imagecodecs.jpeg_info(encoded, scale=2)
    assert info2['image_height'] == data.shape[0]
    assert info2['image_width'] == data.shape[1]
    assert info2['shape'][0] < data.shape[0]
    assert info2['shape'][1] < data.shape[1]


@requires_codec('jpeg', skip='legacy')
@parametrize('subsampling', ['444', '422', '420', '411', '440'])
def test_jpeg_info_subsampling(subsampling: str) -> None:
    """Test jpeg_info returns subsampling used to encode."""
    expected = {
        '444': (1, 1),
        '422': (2, 1),
        '420': (2, 2),
        '411': (4, 1),
        '440': (1, 2),
    }[subsampling]
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, subsampling=subsampling)
    info = imagecodecs.jpeg_info(encoded)
    assert info['subsampling'] == expected
    assert not info['lossless']

    data = image_data('gray', numpy.uint8).squeeze()
    encoded = imagecodecs.jpeg_encode(data, subsampling=subsampling)
    assert imagecodecs.jpeg_info(encoded)['subsampling'] is None


@requires_codec('jpeg', skip='legacy')
@parametrize('predictor', [1, 4, 7])
@parametrize('dtype', ['uint8', 'uint16'])
def test_jpeg_info_lossless(predictor: int, dtype: DTypeLike) -> None:
    """Test jpeg_info returns lossless predictor."""
    data = image_data('gray', dtype).squeeze()
    encoded = imagecodecs.jpeg_encode(data, lossless=True, predictor=predictor)
    info = imagecodecs.jpeg_info(encoded)
    assert info['lossless']
    assert info['predictor'] == predictor
    assert info['pointtransform'] == 0
    assert not info['progressive']
    assert info['bitspersample'] == (8 if dtype == 'uint8' else 16)


@requires_codec('jpeg', skip='legacy')
def test_jpeg_info_transcode() -> None:
    """Test jpeg_info returns progressive, arithmetic, and restart."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data)
    transcoded = imagecodecs.jpeg_transcode(
        encoded, progressive=True, arithmetic=True, restart=1
    )
    info = imagecodecs.jpeg_info(transcoded)
    assert info['progressive']
    assert info['arithmetic']
    assert not info['lossless']
    assert info['predictor'] is None
    assert info['restartinterval'] > 0
    assert info['subsampling'] == (2, 2)


@requires_codec('jpeg', skip='legacy')
@parametrize('progressive', [None, False, True])
@parametrize('optimize', [None, False, True])
@parametrize('itype', ['rgb', 'gray'])
def test_jpeg_transcode(
    *, itype: str, optimize: bool | None, progressive: bool | None
) -> None:
    """Test JPEG 8-bit lossless transcode."""
    data = image_data(itype, numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, level=95)
    transcoded = imagecodecs.jpeg_transcode(
        encoded, optimize=optimize, progressive=progressive
    )
    assert imagecodecs.jpeg_check(transcoded)
    decoded = imagecodecs.jpeg_decode(transcoded)
    if itype == 'gray':
        decoded = decoded.reshape(data.shape)
    assert_allclose(data, decoded, atol=24, rtol=0)
    if optimize:
        assert len(transcoded) <= len(encoded)


@requires_codec('jpeg', skip='legacy')
def test_jpeg_transcode_12bit() -> None:
    """Test that jpeg_transcode works on 12-bit JPEG input."""
    data = image_data('gray', numpy.uint16)
    encoded = imagecodecs.jpeg_encode(data, level=95, bitspersample=12)
    transcoded = imagecodecs.jpeg_transcode(encoded)
    assert imagecodecs.jpeg_check(transcoded)
    decoded = imagecodecs.jpeg_decode(transcoded).reshape(data.shape)
    assert_allclose(data, decoded, atol=24 * 16, rtol=0)


@requires_codec('jpeg', skip='legacy')
def test_jpeg_transcode_options() -> None:
    """Test JPEG 8-bit transcode options."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, level=95)

    # strip all markers
    t = imagecodecs.jpeg_transcode(encoded, copy='none')
    assert imagecodecs.jpeg_check(t)
    assert_allclose(data, imagecodecs.jpeg_decode(t), atol=24, rtol=0)
    assert len(t) <= len(encoded)

    # copy='comments', 'icc', 'all' are valid
    for opt in ('comments', 'icc', 'all'):
        t = imagecodecs.jpeg_transcode(encoded, copy=opt)
        assert imagecodecs.jpeg_check(t)

    with pytest.raises(ValueError):
        imagecodecs.jpeg_transcode(encoded, copy='invalid')

    # copy='icc' copies only ICC_PROFILE APP2 markers
    icc = b'ICC_PROFILE\x00\x01\x01' + b'iccdata'
    other = b'FPXR\x00' + b'otherdata'
    app2 = b''.join(
        b'\xff\xe2' + (len(d) + 2).to_bytes(2, 'big') + d for d in (icc, other)
    )
    withapp2 = bytes(encoded[:2]) + app2 + bytes(encoded[2:])
    t = imagecodecs.jpeg_transcode(withapp2, copy='icc')
    assert imagecodecs.jpeg_check(t)
    assert icc in t
    assert other not in t
    t = imagecodecs.jpeg_transcode(withapp2, copy='all')
    assert icc in t
    assert other in t

    # add restart markers (output larger or equal)
    t = imagecodecs.jpeg_transcode(encoded, restart=1)
    assert imagecodecs.jpeg_check(t)
    assert len(t) >= len(encoded)
    assert imagecodecs.jpeg_info(t)['restartinterval'] > 0
    assert_allclose(data, imagecodecs.jpeg_decode(t), atol=24, rtol=0)

    # remove restart markers
    t_with = imagecodecs.jpeg_transcode(encoded, restart=4)
    t_without = imagecodecs.jpeg_transcode(t_with, restart=0)
    assert len(t_without) <= len(t_with)

    # convert YCbCr to grayscale
    t = imagecodecs.jpeg_transcode(encoded, grayscale=True)
    assert imagecodecs.jpeg_check(t)
    decoded = imagecodecs.jpeg_decode(t)
    assert decoded.ndim == 2  # single channel

    # arithmetic coding
    t = imagecodecs.jpeg_transcode(encoded, arithmetic=True)
    assert imagecodecs.jpeg_check(t)
    assert_allclose(data, imagecodecs.jpeg_decode(t), atol=24, rtol=0)


@requires_codec('jpeg', skip='legacy')
@parametrize('predictor', [0, -1, 8])
def test_jpeg_lossless_predictor(predictor: int) -> None:
    """Test JPEG lossless encoding rejects invalid predictor."""
    data = image_data('gray', numpy.uint8).squeeze()
    with pytest.raises(ValueError):
        imagecodecs.jpeg_encode(data, lossless=True, predictor=predictor)


@requires_codec('jpeg', skip='legacy')
def test_jpeg_transcode_progressive() -> None:
    """Test JPEG 8-bit transcode progressive/baseline conversion."""
    data = image_data('rgb', numpy.uint8)

    # encode baseline, transcode to progressive, back to baseline
    baseline = imagecodecs.jpeg_encode(data, level=95)
    progressive = imagecodecs.jpeg_transcode(baseline, progressive=True)
    back = imagecodecs.jpeg_transcode(progressive, progressive=False)

    decoded_orig = imagecodecs.jpeg_decode(baseline)
    decoded_back = imagecodecs.jpeg_decode(back)
    assert_allclose(decoded_orig, decoded_back, atol=0, rtol=0)

    # default is sequential
    assert not imagecodecs.jpeg_info(imagecodecs.jpeg_transcode(progressive))[
        'progressive'
    ]


@requires_codec('jpeg', skip='legacy')
def test_jpeg_merge() -> None:
    """Test jpeg_merge of tables, header, and data."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.jpeg_encode(data, level=50, subsampling='444')
    expected = imagecodecs.jpeg_decode(encoded)
    assert imagecodecs.jpeg_merge(encoded) == encoded

    # split into tables-only stream and abbreviated image stream
    sos = encoded.index(b'\xff\xda')
    tables = bytearray(b'\xff\xd8')
    abbreviated = bytearray(b'\xff\xd8')
    pos = 2
    while pos < sos:
        marker = encoded[pos : pos + 2]
        length = int.from_bytes(encoded[pos + 2 : pos + 4], 'big')
        segment = encoded[pos : pos + 2 + length]
        if marker in {b'\xff\xdb', b'\xff\xc4'}:
            tables += segment
        else:
            abbreviated += segment
        pos += 2 + length
    tables += b'\xff\xd9'
    abbreviated += encoded[sos:]

    with pytest.raises(imagecodecs.JpegError):
        imagecodecs.jpeg_transcode(bytes(abbreviated))

    merged = imagecodecs.jpeg_merge(bytes(abbreviated), tables=bytes(tables))
    assert array_equal(imagecodecs.jpeg_decode(merged), expected)
    transcoded = imagecodecs.jpeg_transcode(merged)
    assert array_equal(imagecodecs.jpeg_decode(transcoded), expected)

    # header and entropy-coded data
    sos = abbreviated.index(b'\xff\xda')
    end = sos + 2 + int.from_bytes(abbreviated[sos + 2 : sos + 4], 'big')
    merged = imagecodecs.jpeg_merge(
        bytes(abbreviated[end:-2]),
        tables=bytes(tables),
        header=bytes(abbreviated[:end]),
    )
    assert array_equal(imagecodecs.jpeg_decode(merged), expected)

    # Adobe marker
    merged = imagecodecs.jpeg_merge(encoded, colorspace='ycbcr')
    assert b'Adobe' in merged
    assert array_equal(imagecodecs.jpeg_decode(merged), expected)

    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(encoded, colorspace='gray')
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(encoded, header=encoded)
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(encoded[2:])

    # transcode abbreviated stream with tables and header
    transcoded = imagecodecs.jpeg_transcode(
        bytes(abbreviated), tables=bytes(tables)
    )
    assert array_equal(imagecodecs.jpeg_decode(transcoded), expected)
    transcoded = imagecodecs.jpeg_transcode(
        bytes(abbreviated[end:-2]),
        tables=bytes(tables),
        header=bytes(abbreviated[:end]),
        colorspace='ycbcr',
    )
    assert array_equal(imagecodecs.jpeg_decode(transcoded), expected)


@requires_codec('jpeg', skip='legacy')
@parametrize('subsampling', ['444', '420'])
def test_jpeg_merge_tiles(subsampling: str) -> None:
    """Test jpeg_merge joins restart intervals and strips."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.jpeg_encode(data, level=90, subsampling=subsampling)
    encoded = imagecodecs.jpeg_transcode(
        encoded, crop=(0, 0, 32, 16), restart=1
    )
    expected = imagecodecs.jpeg_decode(encoded, fancyupsampling=False)
    mcu = 8 if subsampling == '444' else 16

    # split into header and entropy-coded restart intervals as in NDPI
    sos = encoded.index(b'\xff\xda')
    end = sos + 2 + int.from_bytes(encoded[sos + 2 : sos + 4], 'big')
    pieces = re.split(rb'\xff[\xd0-\xd7]', encoded[end:-2])
    assert len(pieces) == 32 // mcu
    sof = encoded.index(b'\xff\xc0')
    header = (
        bytes(encoded[: sof + 5])
        + mcu.to_bytes(2, 'big')
        + (16).to_bytes(2, 'big')
        + bytes(encoded[sof + 9 : end])
    )

    merged = imagecodecs.jpeg_merge(
        pieces, header=header, tiles=(len(pieces), 1)
    )
    assert merged == encoded

    merged = imagecodecs.jpeg_merge(
        pieces[1:], header=header, tiles=(len(pieces) - 1, 1)
    )
    decoded = imagecodecs.jpeg_decode(merged, fancyupsampling=False)
    assert array_equal(decoded, expected[mcu:])

    merged = imagecodecs.jpeg_merge(pieces[:2], header=header, tiles=(1, 2))
    decoded = imagecodecs.jpeg_decode(merged, fancyupsampling=False)
    assert decoded.shape == (mcu, 32, 3)
    assert array_equal(decoded[:, :16], expected[:mcu])
    assert array_equal(decoded[:, 16:], expected[mcu : 2 * mcu])

    # strips with headers and without restart markers
    strips = [
        imagecodecs.jpeg_transcode(encoded, crop=(y, 0, 16, 16), restart=0)
        for y in (0, 16)
    ]
    merged = imagecodecs.jpeg_merge(strips, tiles=(2, 1))
    decoded = imagecodecs.jpeg_decode(merged, fancyupsampling=False)
    assert array_equal(decoded, expected)
    short = imagecodecs.jpeg_transcode(encoded, crop=(16, 0, 8, 16))
    merged = imagecodecs.jpeg_merge([strips[0], short], tiles=(2, 1))
    decoded = imagecodecs.jpeg_decode(merged, fancyupsampling=False)
    assert array_equal(decoded, expected[:24])


@requires_codec('jpeg', skip='legacy')
def test_jpeg_merge_errors() -> None:
    """Test jpeg_merge rejects tiles that cannot be joined."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.jpeg_encode(data, level=90, subsampling='444')
    strips = [
        imagecodecs.jpeg_transcode(encoded, crop=(y, 0, 16, 16))
        for y in (0, 16)
    ]
    imagecodecs.jpeg_merge(strips, tiles=(2, 1))

    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(strips, tiles=(1, 2))  # no restart markers
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge([strips[0], None], tiles=(2, 1))  # type: ignore[list-item]
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(strips, tiles=(2, 2))
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge(
            [imagecodecs.jpeg_transcode(s, progressive=True) for s in strips],
            tiles=(2, 1),
        )
    other = imagecodecs.jpeg_transcode(
        imagecodecs.jpeg_encode(data, level=50, subsampling='444'),
        crop=(16, 0, 16, 16),
    )
    with pytest.raises(ValueError):
        imagecodecs.jpeg_merge([strips[0], other], tiles=(2, 1))


@requires_codec('jpeg', skip='legacy')
@parametrize('subsampling', ['444', '420'])
@parametrize('itype', ['rgb', 'gray'])
def test_jpeg_transcode_tiles(itype: str, subsampling: str) -> None:
    """Test jpeg_transcode arranges, crops, and pads tiles losslessly."""
    if itype == 'gray' and subsampling == '420':
        pytest.skip('grayscale has no chroma subsampling')
    data = image_data(itype, 'uint8').squeeze()
    encoded = imagecodecs.jpeg_encode(data, level=90, subsampling=subsampling)
    expected = imagecodecs.jpeg_decode(encoded, fancyupsampling=False)
    tiles = [
        imagecodecs.jpeg_transcode(encoded, crop=(y, x, 16, 16))
        for y in (0, 16)
        for x in (0, 16)
    ]

    tiled = imagecodecs.jpeg_transcode(
        tiles, tiles=(2, 2), crop=(0, 0, 32, 31), optimize=True
    )
    decoded = imagecodecs.jpeg_decode(tiled, fancyupsampling=False)
    assert decoded.shape == expected.shape
    assert decoded.dtype == expected.dtype
    assert array_equal(decoded, expected)

    cropped = imagecodecs.jpeg_transcode(
        tiles, tiles=(2, 2), crop=(16, 16, 16, 15)
    )
    decoded = imagecodecs.jpeg_decode(cropped, fancyupsampling=False)
    assert array_equal(decoded, expected[16:, 16:])

    # padding and missing tiles decode to mid-gray
    padded = imagecodecs.jpeg_transcode(
        [tiles[0], tiles[1], None, b''], tiles=(2, 2), crop=(0, 0, 48, 31)
    )
    decoded = imagecodecs.jpeg_decode(padded, fancyupsampling=False)
    assert decoded.shape[:2] == (48, 31)
    assert array_equal(decoded[:16], expected[:16])
    assert numpy.all(decoded[16:] == 128)

    with pytest.raises(ValueError):
        imagecodecs.jpeg_transcode(encoded, crop=(1, 0, 8, 8))
    with pytest.raises(ValueError):
        imagecodecs.jpeg_transcode(tiles, tiles=(1, 2))
    with pytest.raises(ValueError):
        imagecodecs.jpeg_transcode([None, b''], tiles=(1, 2))
    other = imagecodecs.jpeg_transcode(
        imagecodecs.jpeg_encode(data, level=50, subsampling=subsampling),
        crop=(0, 16, 16, 16),
    )
    with pytest.raises(ValueError):
        imagecodecs.jpeg_transcode([tiles[0], other], tiles=(1, 2))


@requires_data
@requires_codec('jpeg', skip='legacy')
@parametrize(
    'filename',
    [
        'CMU-1_mirax_COM-IntelJPEG_ycbcr422.jpg',
        'CMU-1_pixelmed-dicom_RGB-component-ids-012_truncated-APP14-Adobe.jpg',
        'Hamamatsu-2_dicom_COM.jpg',
        'Leica-1_scn_DRI1-restart-every-MCU_COM-IntelIPP.jpg',
        'Leica-2_scn_DRI32-restart_COM-IntelIPP.jpg',
        'PerkinElmer-HandEcompressed_qptiff_RGB-component-ids-RGB_no-APP.jpg',
        (
            '3DHISTECH-1_white-fill_1024x1024_ycbcr420_progressive-7-'
            'scans-spectral-selection.jpg'
        ),
    ],
)
def test_jpeg_transcode_issue160(filename: str) -> None:
    """Test JPEG lossless transcode with files from issue #160."""
    # https://github.com/cgohlke/imagecodecs/issues/160
    file = DATA_PATH / 'issue160' / filename
    encoded = file.read_bytes()
    assert imagecodecs.jpeg_check(encoded)
    info = imagecodecs.jpeg_info(encoded)
    decoded = imagecodecs.jpeg_decode(encoded)

    transcoded = imagecodecs.jpeg_transcode(
        encoded, optimize=True, progressive=False
    )
    assert transcoded != encoded
    assert imagecodecs.jpeg_check(transcoded)
    info_transcoded = imagecodecs.jpeg_info(transcoded)
    for key in ('progressive', 'restartinterval'):
        del info[key]
        del info_transcoded[key]
    assert info_transcoded == info  # same metadata
    transcoded_decoded = imagecodecs.jpeg_decode(transcoded)  # same image
    assert array_equal(transcoded_decoded, decoded)


@requires_data
@requires_codec('mozjpeg')
def test_mozjpeg() -> None:
    """Test MOZJPEG codec parameters."""
    data = readfile('bytes.jpeg8.bin')
    tables = readfile('bytes.jpeg8_tables.bin')
    bytesimg = numpy.frombuffer(readfile('bytes.bin'), 'uint8').reshape(
        (16, 16)
    )

    decoded = imagecodecs.mozjpeg_decode(data, tables=tables)
    assert array_equal(bytesimg, decoded)

    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.mozjpeg_encode(
        data,
        level=90,
        outcolorspace='ycbcr',
        subsampling='444',
        quanttable=2,
        notrellis=True,
    )
    decoded = imagecodecs.mozjpeg_decode(encoded)
    assert_allclose(data, decoded, atol=16, rtol=0)


@requires_data
@requires_codec('jpegli')
def test_jpegli() -> None:
    """Test JPEGLI codec parameters."""
    assert imagecodecs.jpegli_version().startswith('jpegli ')

    data = readfile('bytes.jpeg8.bin')
    tables = readfile('bytes.jpeg8_tables.bin')
    bytesimg = numpy.frombuffer(readfile('bytes.bin'), 'uint8').reshape(
        (16, 16)
    )
    decoded = imagecodecs.jpegli_decode(data, tables=tables)
    assert decoded.shape == bytesimg.shape
    assert decoded.dtype == bytesimg.dtype
    assert_allclose(bytesimg, decoded, atol=1, rtol=0)

    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpegli_encode(data, level=90)
    assert imagecodecs.jpegli_check(encoded)
    # output is standard JPEG
    decoded = imagecodecs.jpeg_decode(encoded)
    assert_allclose(data, decoded, atol=24, rtol=0)

    for dtype in ('uint8', 'uint16', 'float32', '>u2', '>f4'):
        decoded = imagecodecs.jpegli_decode(encoded, dtype=dtype)
        assert decoded.shape == data.shape
        assert decoded.dtype == numpy.dtype(dtype)
        if decoded.dtype.kind == 'f':
            decoded = decoded * 255.0
        elif decoded.dtype.itemsize == 2:
            decoded = decoded / 257.0
        assert_allclose(data, decoded, atol=24, rtol=0)

    out = numpy.empty(data.shape, numpy.float32)
    decoded = imagecodecs.jpegli_decode(encoded, dtype=numpy.float32, out=out)
    assert numpy.shares_memory(decoded, out)

    with pytest.raises(ValueError):
        imagecodecs.jpegli_decode(encoded, dtype=numpy.float16)

    for dtype in ('uint16', 'float32', '>u2', '>f4'):
        src = data.astype(dtype)
        if src.dtype.kind == 'f':
            src /= 255.0
        else:
            src *= 257
        decoded = imagecodecs.jpegli_decode(
            imagecodecs.jpegli_encode(src, level=90)
        )
        assert_allclose(data, decoded, atol=24, rtol=0)

    for dtype in ('float16', 'uint32', 'int16', 'float64'):
        with pytest.raises(ValueError):
            imagecodecs.jpegli_encode(data.astype(dtype))

    for kwargs in (
        {'distance': 1.0},
        {'progressive': False},
        {'progressive': 1},
        {'adaptive': False},
        {'standardtables': True},
        {'optimize': True, 'smoothing': 10},
    ):
        encoded = imagecodecs.jpegli_encode(data, **kwargs)
        decoded = imagecodecs.jpeg_decode(encoded)
        assert_allclose(data, decoded, atol=32, rtol=0)

    info = imagecodecs.jpegli_info(imagecodecs.jpegli_encode(data))
    assert not info['progressive']
    info = imagecodecs.jpegli_info(
        imagecodecs.jpegli_encode(data, progressive=True)
    )
    assert info['progressive']

    # smaller distance produces larger output
    assert len(imagecodecs.jpegli_encode(data, distance=0.5)) > len(
        imagecodecs.jpegli_encode(data, distance=4.0)
    )

    with pytest.raises(ValueError):
        imagecodecs.jpegli_encode(data, progressive=-1)

    if imagecodecs.CMS.available:
        iccprofile = imagecodecs.cms_profile('srgb')
        encoded = imagecodecs.jpegli_encode(data, iccprofile=iccprofile)
        assert imagecodecs.jpegli_info(encoded)['iccprofile'] == iccprofile

    gray = image_data('gray', numpy.uint8).squeeze()
    decoded = imagecodecs.jpegli_decode(imagecodecs.jpegli_encode(gray))
    assert decoded.shape == gray.shape
    assert_allclose(gray, decoded, atol=24, rtol=0)

    with pytest.raises(imagecodecs.JpegliError):
        imagecodecs.jpegli_decode(b'\xff\xd8\xff\xd9')


@requires_codec('jpegli')
def test_jpegli_precision() -> None:
    """Test JPEGLI uint16 and float32 decoding exceeds 8-bit precision."""
    ramp = numpy.linspace(0.0, 1.0, 256 * 256).reshape(256, 256)
    data = numpy.stack([ramp, ramp[::-1], ramp.T], axis=-1)
    encoded = imagecodecs.jpegli_encode(
        (data * 65535).round().astype(numpy.uint16), level=95
    )
    error8 = numpy.abs(
        imagecodecs.jpegli_decode(encoded) / 255.0 - data
    ).mean()
    error16 = numpy.abs(
        imagecodecs.jpegli_decode(encoded, dtype=numpy.uint16) / 65535.0 - data
    ).mean()
    error32 = numpy.abs(
        imagecodecs.jpegli_decode(encoded, dtype=numpy.float32) - data
    ).mean()
    assert error16 < error8
    assert error32 < error8


@requires_codec('jpegli', 'jpeg')
@parametrize('progressive', [None, False, True, 1])
@parametrize('optimize', [None, True])
@parametrize('itype', ['rgb', 'gray'])
def test_jpegli_transcode(
    *, itype: str, optimize: bool | None, progressive: bool | int | None
) -> None:
    """Test JPEGLI lossless transcode."""
    data = image_data(itype, numpy.uint8)
    encoded = imagecodecs.jpeg_encode(data, level=95)
    transcoded = imagecodecs.jpegli_transcode(
        encoded, optimize=optimize, progressive=progressive
    )
    assert imagecodecs.jpegli_check(transcoded)
    info = imagecodecs.jpeg_info(transcoded)
    assert info['progressive'] == bool(progressive)
    assert array_equal(
        imagecodecs.jpeg_decode(encoded), imagecodecs.jpeg_decode(transcoded)
    )


@requires_codec('jpegli', 'jpeg', skip='legacy')
def test_jpegli_transcode_options() -> None:
    """Test JPEGLI transcode options."""
    data = image_data('rgb', numpy.uint8)
    encoded = bytes(imagecodecs.jpeg_encode(data, level=95))
    expected = imagecodecs.jpeg_decode(encoded)

    icc = b'ICC_PROFILE\x00\x01\x01' + b'iccdata'
    other = b'FPXR\x00' + b'otherdata'
    app2 = b''.join(
        b'\xff\xe2' + (len(d) + 2).to_bytes(2, 'big') + d for d in (icc, other)
    )
    withapp2 = encoded[:2] + app2 + encoded[2:]
    t = imagecodecs.jpegli_transcode(withapp2, copy='icc')
    assert icc in t
    assert other not in t
    t = imagecodecs.jpegli_transcode(withapp2)
    assert icc in t
    assert other in t
    t = imagecodecs.jpegli_transcode(withapp2, copy='none')
    assert icc not in t
    assert other not in t
    assert array_equal(expected, imagecodecs.jpeg_decode(t))

    with pytest.raises(ValueError):
        imagecodecs.jpegli_transcode(encoded, copy='invalid')
    with pytest.raises(ValueError):
        imagecodecs.jpegli_transcode(encoded, progressive=-1)

    t = imagecodecs.jpegli_transcode(encoded, restart=1)
    assert imagecodecs.jpeg_info(t)['restartinterval'] > 0
    assert array_equal(expected, imagecodecs.jpeg_decode(t))

    t = imagecodecs.jpegli_transcode(encoded, grayscale=True)
    decoded = imagecodecs.jpeg_decode(t)
    assert decoded.ndim == 2
    luma = imagecodecs.jpeg_decode(encoded, outcolorspace='ycbcr')[..., 0]
    assert_allclose(luma, decoded, atol=1, rtol=0)

    # output buffers
    t = imagecodecs.jpegli_transcode(encoded)
    out = bytearray(len(t) + 100)
    t2 = imagecodecs.jpegli_transcode(encoded, out=out)
    assert bytes(t2) == bytes(t)
    t2 = imagecodecs.jpegli_transcode(encoded, out=len(t))
    assert bytes(t2) == bytes(t)
    with pytest.raises(ValueError):
        imagecodecs.jpegli_transcode(encoded, out=len(t) - 1)

    # jpegli does not support arithmetic coding
    arithmetic = imagecodecs.jpeg_transcode(encoded, arithmetic=True)
    with pytest.raises(imagecodecs.JpegliError):
        imagecodecs.jpegli_transcode(arithmetic)


@requires_data
@parametrize('codec', ['jpeg', 'ljpeg', 'jpegsof3'])
@parametrize(
    ('filename', 'result'),
    [
        ('1px.ljp', ((1, 1), 'uint16', (0, 0), 0)),
        ('2ch.ljp', ((3528, 2640, 2), 'uint16', (1500, 1024, 1), 3195)),
        ('2dht.ljp', ((288, 384, 3), 'uint8', (22, 56), (150, 67, 166))),
        ('3dht.ljp', ((240, 320, 3), 'uint8', (140, 93), (184, 161, 110))),
        ('gray16.ljp', ((535, 800), 'uint16', (418, 478), 54227)),
        ('gray8.ljp', ((535, 800), 'uint8', (418, 478), 211)),
        ('rgb24.ljp', ((535, 800, 3), 'uint8', (418, 478), (226, 209, 190))),
        ('dng0.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng1.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng2.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng3.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng4.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng5.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng6.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dng7.ljp', ((256, 256), 'uint16', (111, 75), 51200)),
        ('dcm1-8bit.ljp', ((512, 512), 'uint8', (256, 256), 51)),
        ('dcm1.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm2.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm3.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm4.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm5.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm6.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        ('dcm7.ljp', ((256, 256), 'uint16', (169, 97), 1192)),
        # tile from Apple DNG
        ('linearraw.ljp', ((378, 504, 3), 'uint16', (20, 30), (114, 212, 88))),
        # https://github.com/cgohlke/imagecodecs/issues/61
        ('pvrg.ljp', ((4608, 2928), 'uint16', (823, 2166), 3050)),
    ],
)
def test_ljpeg(filename: str, result: tuple[Any, ...], codec: str) -> None:
    """Test Lossless JPEG decoders."""
    skip_codec_unavailable(codec)
    kwargs: dict[str, Any] = {}
    decode: Any
    if codec == 'jpeg':
        if imagecodecs.JPEG.legacy:
            pytest.skip('jpeg does not support lossless')
        decode = imagecodecs.jpeg_decode
        check = imagecodecs.jpeg_check
        if filename in {'2dht.ljp', 'linearraw.ljp'}:
            kwargs['colorspace'] = 'YCBCR'
        elif not imagecodecs.JPEG.all_precisions:
            # libjpeg-turbo 3.0.x
            if filename in {
                '2ch.ljp',  # Unsupported JPEG data precision 14
                # '2dht.ljp',  # Unsupported color conversion request
                'rgb24.ljp',  # Unsupported color conversion request
                # 'linearraw.ljp',  # Unsupported color conversion request
                'dng0.ljp',  # Invalid progressive/lossless parameters Ss=0 ...
                # 'dng1.ljp',  # Bogus Huffman table definition
                # 'dng2.ljp',  # Bogus Huffman table definition
                # 'dng3.ljp',  # Bogus Huffman table definition
                # 'dng4.ljp',  # Bogus Huffman table definition
                # 'dng5.ljp',  # Bogus Huffman table definition
                # 'dng6.ljp',  # Bogus Huffman table definition
                # 'dng7.ljp',  # Bogus Huffman table definition
            }:
                pytest.skip('xfail - libjpeg-turbo does not support this case')
        elif filename in {'rgb24.ljp', 'dng0.ljp'}:
            pytest.skip('xfail - libjpeg-turbo does not support this case')
        # elif filename in {'2dht.ljp', 'linearraw.ljp'}:
        #     kwargs["colorspace"] = "YCBCR"
    elif codec == 'ljpeg':
        decode = imagecodecs.ljpeg_decode
        check = imagecodecs.ljpeg_check
    else:
        if filename in {'dcm6.ljp', 'dcm7.ljp'}:
            pytest.skip('xfail - jpegsof3 segfault')
        if filename == 'dng0.ljp':
            pytest.skip('xfail - jpegsof3 known failure or crash')
        decode = imagecodecs.jpegsof3_decode
        check = imagecodecs.jpegsof3_check
    if filename == 'pvrg.ljp':
        pytest.skip('xfail - corrupted LJPEG produced by PVRG')

    data = readfile(os.path.join('ljpeg', filename))

    assert check(data) in {None, True}
    decoded = decode(data, **kwargs)

    shape, dtype, index, value = result
    assert decoded.shape == shape
    assert decoded.dtype == dtype
    assert array_equal(decoded[index], value)


@parametrize('codec', ['jpeg', 'ljpeg', 'jpegsof3'])
def test_ljpeg_modulo(codec: str) -> None:
    """Test Lossless JPEG decoder out-of-range predictor reconstruction."""
    # https://github.com/pydicom/pylibjpeg-libjpeg/issues/90
    skip_codec_unavailable(codec)
    decode = getattr(imagecodecs, f'{codec}_decode')

    assert array_equal(
        decode(
            base64.b64decode(
                '/9j/wwALCAAEAAYBAREA/8QAGAABAQEBAQAAAAAAAAAAAAAABAUGBwj'
                '/2gAIAQEAAQAA5n5L8tTPO/Psr538E43ivDy+fvAHgDz54Cw/G+K+N/Mcn//Z'
            )
        ),
        numpy.array(
            [
                [52, 128, 219, 200, 64, 255],
                [10, 130, 140, 90, 240, 128],
                [0, 127, 128, 129, 254, 1],
                [200, 100, 250, 50, 150, 128],
            ],
            dtype=numpy.uint8,
        ),
    )


@requires_data
@parametrize('output', ['new', 'out', 'bytearray'])
@parametrize('filename', ['gray8.ljp', 'gray16.ljp'])
@parametrize('codec', ['jpeg', 'jpegsof3', 'ljpeg'])
def test_jpegsof3(filename: str, output: str, codec: str) -> None:
    """Test JPEG SOF3 decoder with 8 and 16-bit images."""
    skip_codec_unavailable(codec)
    decode: Any
    match codec:
        case 'jpeg':
            if imagecodecs.JPEG.legacy:
                pytest.skip('jpeg does not support lossless')
            decode = imagecodecs.jpeg_decode
            check = imagecodecs.jpeg_check
        case 'ljpeg':
            decode = imagecodecs.ljpeg_decode
            check = imagecodecs.ljpeg_check
        case _:
            decode = imagecodecs.jpegsof3_decode
            check = imagecodecs.jpegsof3_check

    shape = 535, 800
    match filename:
        case 'gray8.ljp':
            dtype = 'uint8'
            value = 75
            memmap = True  # test read-only, jpegsof3_decode requires writable
        case 'gray16.ljp':
            dtype = 'uint16'
            value = 19275
            memmap = False

    data = readfile(os.path.join('ljpeg', filename), memmap=memmap)

    assert check(data) in {None, True}

    match output:
        case 'new':
            decoded = decode(data)
        case 'out':
            decoded = numpy.zeros(shape, dtype)
            decode(data, out=decoded)
        case 'bytearray':
            decoded = bytearray(535 * 800 * numpy.dtype(dtype).itemsize)
            decoded = decode(data, out=decoded)

    assert decoded.shape == shape
    assert decoded.dtype == dtype
    assert decoded[500, 600] == value


@requires_codec('jpegsof3')
def test_jpegsof3_crash() -> None:
    """Test crash in JPEG SOF3 decoder."""
    # https://github.com/cgohlke/imagecodecs/issues/157
    with pytest.raises(imagecodecs.Jpegsof3Error):
        imagecodecs.jpegsof3_decode(
            b'\xff\xd8\xff\xc4\x00\x00\x00\x10\xff\xff\xff'
        )


@requires_codec('jpegxl')
@parametrize('dtype', ['uint8', 'uint16', 'float16', 'float32'])
def test_jpegxl_planar(dtype: DTypeLike) -> None:
    """Test JPEG XL roundtrip with frames and planar channels."""
    image = image_data('channels', dtype, planar=True, frames=True)
    assert image.shape == (11, 8, 32, 31)
    encoded = imagecodecs.jpegxl_encode(image, photometric='gray', planar=True)
    decoded = imagecodecs.jpegxl_decode(encoded, planar=True)
    assert decoded.shape == image.shape
    assert decoded.dtype == image.dtype
    assert array_equal(image, decoded)

    decoded = imagecodecs.jpegxl_decode(encoded)
    assert array_equal(numpy.moveaxis(image, 1, -1), decoded)


@requires_codec('jpegxl')
@parametrize('dtype', ['uint8', 'uint16', '>u2', 'float16', 'float32'])
@parametrize('frames', [False, True])
@parametrize('planar', [False, True])
@parametrize('photometric', ['gray', 'rgb'])
@parametrize('extrasample', ['unspecified', 'assocalpha', 'unassalpha'])
@parametrize('extracount', [0, 1, 2, 5])
def test_jpegxl_extrasample(
    *,
    dtype: DTypeLike,
    frames: bool,
    planar: bool,
    photometric: str,
    extrasample: str,
    extracount: int,
) -> None:
    """Test JPEG XL roundtrip with extra samples."""
    CHANNEL = imagecodecs.JPEGXL.CHANNEL  # noqa: N806

    samples = extracount + (1 if photometric == 'gray' else 3)
    data = image_data('channels', numpy.dtype(dtype).newbyteorder('='))
    data = data[..., :samples]
    assert data.shape[-1] == samples
    if frames:
        data = numpy.stack([data, data[::-1], data[:, ::-1]])
    contig = data
    if planar:
        data = numpy.moveaxis(data, -1, -3)

    encoded = imagecodecs.jpegxl_encode(
        data.astype(dtype),
        photometric=photometric,
        extrasample=extrasample,
        planar=planar,
    )

    info = imagecodecs.jpegxl_info(encoded, planar=planar)
    extrachannels = [CHANNEL.OPTIONAL] * extracount
    if extracount > 0 and extrasample != 'unspecified':
        extrachannels[0] = CHANNEL.ALPHA
    assert info['extrachannels'] == tuple(extrachannels)
    assert info['frames'] == (3 if frames else 1)

    decoded = imagecodecs.jpegxl_decode(encoded, planar=planar)
    if samples == 1:
        data = contig = contig[..., 0]
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype
    assert array_equal(decoded, data)

    # channel order is independent of encoded layout
    out = numpy.zeros_like(contig)
    imagecodecs.jpegxl_decode(encoded, out=out)
    assert array_equal(out, contig)

    if frames:
        decoded = imagecodecs.jpegxl_decode(encoded, index=1, planar=planar)
        assert array_equal(decoded, data[1])


@requires_codec('jpegxl')
@parametrize('photometric', [None, 'gray', 'rgb'])
def test_jpegxl_frames(photometric: str | None) -> None:
    """Test JPEG XL frames parameter with 3D arrays."""
    data = image_data('channels', numpy.uint8)[..., :5]
    height, _, samples = data.shape

    encoded = imagecodecs.jpegxl_encode(
        data, photometric=photometric, frames=False
    )
    info = imagecodecs.jpegxl_info(encoded)
    assert info['frames'] == 1
    assert len(info['extrachannels']) == samples - (
        3 if photometric == 'rgb' else 1
    )
    assert array_equal(imagecodecs.jpegxl_decode(encoded), data)

    if photometric == 'rgb':
        return

    for frames in (None, True):
        encoded = imagecodecs.jpegxl_encode(
            data, photometric=photometric, frames=frames
        )
        assert imagecodecs.jpegxl_info(encoded)['frames'] == height
        assert array_equal(imagecodecs.jpegxl_decode(encoded), data)

    with pytest.raises(ValueError):
        imagecodecs.jpegxl_encode(
            numpy.stack([data, data]), photometric='gray', frames=False
        )


@requires_codec('jpegxl')
def test_jpegxl_hasalpha() -> None:
    """Test JPEG XL hasalpha matches shape and extrasample."""
    encode = imagecodecs.jpegxl_encode
    data = image_data('rgba', numpy.uint8)

    encode(data, hasalpha=True)
    encode(data, hasalpha=True, extrasample='assocalpha')
    encode(data, hasalpha=False, extrasample='unspecified')
    encode(data[..., :3], hasalpha=False)
    for kwargs in (
        {'hasalpha': False},
        {'hasalpha': False, 'extrasample': 'assocalpha'},
        {'hasalpha': True, 'extrasample': 'unspecified'},
    ):
        with pytest.raises(ValueError):
            encode(data, **kwargs)
    with pytest.raises(ValueError):
        encode(data[..., :3], hasalpha=True)


@requires_codec('jpegxl')
@parametrize('dtype', ['uint8', 'uint16', 'float16', 'float32'])
@parametrize('planar', [False, True])
@parametrize('frames', [False, True])
@parametrize('photometric', ['gray', 'rgb'])
@parametrize('extrasample', ['unspecified', 'unassalpha'])
@parametrize('extracount', [0, 1, 2])
def test_jpegxl_decode_hasalpha(
    *,
    dtype: DTypeLike,
    planar: bool,
    frames: bool,
    photometric: str,
    extrasample: str,
    extracount: int,
) -> None:
    """Test JPEG XL decoder hasalpha parameter."""
    colors = 1 if photometric == 'gray' else 3
    data = image_data('channels', dtype)[..., : colors + extracount]
    if frames:
        data = numpy.stack([data, data[::-1]])
    kwargs: dict[str, Any] = {}
    opaque = 1.0
    if data.dtype.kind == 'u':
        # opaque alpha depends on bits per sample
        bitspersample = data.itemsize * 8 - 3
        data = data >> 3
        kwargs['bitspersample'] = bitspersample
        opaque = 2**bitspersample - 1
    encoded = imagecodecs.jpegxl_encode(
        data, photometric=photometric, extrasample=extrasample, **kwargs
    )

    has_alpha = extracount > 0 and extrasample == 'unassalpha'
    for hasalpha in (None, False, True):
        expected = data
        if hasalpha and not has_alpha:
            alpha = numpy.full((*data.shape[:-1], 1), opaque, data.dtype)
            expected = numpy.concatenate([data, alpha], axis=-1)
        elif hasalpha is False and has_alpha:
            expected = numpy.delete(data, colors, axis=-1)
        if expected.shape[-1] == 1:
            expected = expected[..., 0]
        elif planar:
            expected = numpy.moveaxis(expected, -1, -3)

        decoded = imagecodecs.jpegxl_decode(
            encoded, planar=planar, hasalpha=hasalpha
        )
        assert decoded.shape == expected.shape
        assert decoded.dtype == expected.dtype
        assert array_equal(decoded, expected)
        info = imagecodecs.jpegxl_info(
            encoded, planar=planar, hasalpha=hasalpha
        )
        assert info['shape'] == expected.shape


@requires_codec('jpegxl')
@parametrize('planar', [False, True])
@parametrize('extrasample', ['unspecified', 'unassalpha'])
def test_jpegxl_extradistance(*, planar: bool, extrasample: str) -> None:
    """Test JPEG XL lossy compression of extra samples."""
    data = image_data('channels', numpy.uint8)[..., :5]
    kwargs: dict[str, Any] = {
        'photometric': 'rgb',
        'extrasample': extrasample,
        'planar': planar,
    }
    if planar:
        data = numpy.moveaxis(data, -1, 0)

    sizes = []
    for extradistance in (None, 0.0, 1.0, 10.0):
        encoded = imagecodecs.jpegxl_encode(
            data, distance=1.0, extradistance=extradistance, **kwargs
        )
        sizes.append(len(encoded))
        decoded = imagecodecs.jpegxl_decode(encoded, planar=planar)
        assert decoded.shape == data.shape
        extra = (slice(3, None),) if planar else (..., slice(3, None))
        assert array_equal(decoded[extra], data[extra]) == (not extradistance)
    assert sizes[0] == sizes[1] > sizes[2] > sizes[3]

    for lossless in ({}, {'lossless': True}, {'distance': 0.0}):
        with pytest.raises(ValueError):
            imagecodecs.jpegxl_encode(
                data, extradistance=1.0, **kwargs, **lossless
            )


@requires_codec('jpegxl')
def test_jpegxl_usecontainer() -> None:
    """Test JPEG XL container is used as documented."""

    def usecontainer(data: NDArray[Any], **kwargs: Any) -> Any:
        encoded = imagecodecs.jpegxl_encode(data, **kwargs)
        return imagecodecs.jpegxl_info(encoded)['usecontainer']

    data = image_data('channels', numpy.uint8)
    rgb = data[..., :3]
    assert not usecontainer(rgb)
    assert usecontainer(rgb, usecontainer=True)

    # container is required by libjxl
    kwargs: dict[str, Any] = {'usecontainer': False}
    assert not usecontainer(rgb, **kwargs)
    assert not usecontainer(data[..., :7], photometric='rgb', **kwargs)
    assert usecontainer(data[..., :8], photometric='rgb', **kwargs)
    for dtype in ('uint16', 'float16', 'float32'):
        data = image_data('rgba', dtype)
        rgb = data[..., :3]
        assert usecontainer(rgb, **kwargs)
        assert not usecontainer(rgb, distance=1.0, **kwargs)
        assert usecontainer(data, distance=1.0, **kwargs)
        assert usecontainer(
            rgb, distance=1.0, perceptualheuristics=False, **kwargs
        )
    rgb = image_data('rgb', numpy.uint16) >> 4
    assert not usecontainer(rgb, bitspersample=12, **kwargs)


@requires_codec('jpegxl')
def test_jpegxl_bitspersample() -> None:
    """Test JPEG XL with 12 bitspersample."""
    image = image_data('rgb', numpy.uint16)
    image >>= 4
    encoded = imagecodecs.jpegxl_encode(image, bitspersample=12)
    # TODO: verify that encoded is a 12-bit image
    # with open('12bit.jxl', 'wb') as fh: fh.write(encoded)
    # jxlinfo 12bit.jxl -> JPEG XL image, 31x32, lossless, 12-bit RGB
    decoded = imagecodecs.jpegxl_decode(encoded)
    assert array_equal(image, decoded)


@requires_codec('jpegxl')
@parametrize('dtype', ['uint8', 'uint16', 'float16', 'float32'])
@parametrize(
    ('primaries', 'transfer'),
    [
        (None, None),
        ('SRGB', None),
        (None, 'LINEAR'),
        ('P3', 'SRGB'),
        ('BT2100', 'PQ'),
        (11, 'HLG'),  # imagecodecs.JPEGXL.PRIMARIES.P3
        (1, 1),  # SRGB primaries, BT709 transfer as raw ints
    ],
)
def test_jpegxl_color_encoding(
    dtype: DTypeLike, primaries: str | int | None, transfer: str | int | None
) -> None:
    """Test JPEG XL roundtrip with primaries and transfer parameters."""
    image = image_data('rgb', dtype)
    if dtype in {'float16', 'float32'}:
        image = image * 4.0 - 2.0  # values in [-2, 2], including negatives
    encoded = imagecodecs.jpegxl_encode(
        image,
        lossless=True,
        primaries=primaries,
        transfer=transfer,
    )
    decoded = imagecodecs.jpegxl_decode(encoded)
    assert decoded.shape == image.shape
    assert decoded.dtype == image.dtype
    assert array_equal(image, decoded)
    if transfer is None:
        default = 'SRGB' if image.dtype.kind == 'u' else 'LINEAR'
        assert (
            imagecodecs.jpegxl_info(encoded)['transfer']
            == imagecodecs.JPEGXL.TRANSFER_FUNCTION[default]
        )


@requires_codec('jpegxl')
@parametrize(
    ('whitepoint', 'transfer', 'gamma'),
    [
        ('DCI', None, None),
        ('E', 'LINEAR', None),
        (None, None, 1 / 2.2),
        ('D65', 'GAMMA', 1 / 2.8),
    ],
)
def test_jpegxl_whitepoint_gamma(
    whitepoint: str | None, transfer: str | None, gamma: float | None
) -> None:
    """Test JPEG XL roundtrip with whitepoint and gamma parameters."""
    WHITE_POINT = imagecodecs.JPEGXL.WHITE_POINT  # noqa: N806
    TRANSFER = imagecodecs.JPEGXL.TRANSFER_FUNCTION  # noqa: N806

    image = image_data('rgb', numpy.uint16)
    encoded = imagecodecs.jpegxl_encode(
        image,
        lossless=True,
        primaries='P3',
        transfer=transfer,
        whitepoint=whitepoint,
        gamma=gamma,
    )
    decoded = imagecodecs.jpegxl_decode(encoded)
    assert decoded.shape == image.shape
    assert decoded.dtype == image.dtype
    assert array_equal(image, decoded)

    info = imagecodecs.jpegxl_info(encoded)
    assert info['primaries'] == imagecodecs.JPEGXL.PRIMARIES.P3
    assert info['whitepoint'] == WHITE_POINT[whitepoint or 'D65']
    if gamma is None:
        assert info['transfer'] == TRANSFER[transfer or 'SRGB']
        assert info['gamma'] is None
    else:
        assert info['transfer'] == TRANSFER.GAMMA
        assert info['gamma'] == pytest.approx(gamma, rel=1e-5)


@requires_codec('jpegxl', 'cms')
@parametrize('lossless', [True, False])
@parametrize('itype', ['gray', 'rgb'])
def test_jpegxl_iccprofile(itype: str, *, lossless: bool) -> None:
    """Test JPEG XL roundtrip with ICC profile."""
    image = image_data(itype, numpy.uint8)
    iccprofile = imagecodecs.cms_profile(
        'adobergb' if itype == 'rgb' else 'sgray'
    )
    encoded = imagecodecs.jpegxl_encode(
        image, lossless=lossless, iccprofile=iccprofile
    )
    decoded = imagecodecs.jpegxl_decode(encoded)
    image = image.squeeze()
    assert decoded.shape == image.shape
    assert decoded.dtype == image.dtype
    if lossless:
        assert array_equal(image, decoded)
    # libjxl may return an equivalent profile re-generated from its own
    # color encoding
    info_icc = imagecodecs.jpegxl_info(encoded)['iccprofile']
    assert isinstance(info_icc, bytes)
    assert info_icc[36:40] == b'acsp'


@requires_codec('jpegxl')
def test_jpegxl_decode_color_encoding() -> None:
    """Test JPEG XL decoding to different color encoding."""
    PRIMARIES = imagecodecs.JPEGXL.PRIMARIES  # noqa: N806
    TRANSFER = imagecodecs.JPEGXL.TRANSFER_FUNCTION  # noqa: N806

    image = image_data('rgb', numpy.uint8)

    # XYB image is converted
    encoded = imagecodecs.jpegxl_encode(image, distance=1.0)
    assert imagecodecs.jpegxl_info(encoded)['xyb']
    decoded = imagecodecs.jpegxl_decode(encoded)
    converted = imagecodecs.jpegxl_decode(
        encoded, primaries='P3', transfer='LINEAR'
    )
    assert converted.shape == decoded.shape
    assert converted.dtype == decoded.dtype
    assert not array_equal(converted, decoded)
    info = imagecodecs.jpegxl_info(encoded, primaries='P3', gamma=1 / 2.2)
    assert info['primaries'] == PRIMARIES.P3
    assert info['transfer'] == TRANSFER.GAMMA
    assert info['gamma'] == pytest.approx(1 / 2.2, rel=1e-5)

    # non-XYB image is returned unchanged or raises
    encoded = imagecodecs.jpegxl_encode(image)
    assert not imagecodecs.jpegxl_info(encoded)['xyb']
    decoded = imagecodecs.jpegxl_decode(
        encoded, primaries='SRGB', transfer='SRGB', whitepoint='D65'
    )
    assert array_equal(image, decoded)
    with pytest.raises(ValueError):
        imagecodecs.jpegxl_decode(encoded, transfer='LINEAR')


@requires_codec('jpegxl')
@parametrize('dtype', ['float32', 'float16'])
@parametrize('perceptualheuristics', [False, True])
def test_jpegxl_perceptualheuristics(
    *, dtype: DTypeLike, perceptualheuristics: bool
) -> None:
    """Test JPEG XL lossy roundtrip with perceptualheuristics=False."""
    image = image_data('gray', dtype).astype(dtype)[..., 0]
    image = image * 4.0 - 2.0  # values in [-2, 2], including negatives
    encoded = imagecodecs.jpegxl_encode(
        image,
        lossless=False,
        distance=0.5,
        perceptualheuristics=perceptualheuristics,
    )
    decoded = imagecodecs.jpegxl_decode(encoded)
    assert decoded.shape == image.shape
    assert decoded.dtype == numpy.dtype(dtype)
    assert decoded.min() < 0.0
    assert_allclose(
        image, decoded, atol=1.5 if perceptualheuristics else 0.1, rtol=0
    )


@requires_codec('jpegxl', 'jpeg')
def test_jpegxl_transcode() -> None:
    """Test JPEG XL transcoding to/from JPEG."""
    data = image_data('rgb', numpy.uint8)
    jpeg1 = imagecodecs.jpeg_encode(data)
    jpegxl = imagecodecs.jpegxl_encode_jpeg(jpeg1)
    jpeg2 = imagecodecs.jpegxl_decode_jpeg(jpegxl)
    assert isinstance(jpeg2, bytes | bytearray)
    assert imagecodecs.jpeg_check(jpeg2)
    assert array_equal(
        imagecodecs.jpeg_decode(jpeg1), imagecodecs.jpeg_decode(jpeg2)
    )
    out = bytearray(len(jpeg2))
    imagecodecs.jpegxl_decode_jpeg(jpegxl, out=out)
    assert array_equal(
        imagecodecs.jpeg_decode(jpeg1), imagecodecs.jpeg_decode(out)
    )


@requires_codec('jpegxl')
@parametrize('dtype', ['u2', 'f4'])
def test_jpegxl_big_endian(dtype: DTypeLike) -> None:
    """Test JPEG XL encodes big-endian arrays correctly."""
    data_le = image_data('rgb', dtype)
    data_be = numpy.asarray(data_le, dtype=f'>{dtype}')
    assert data_be.dtype.byteorder == '>'

    encoded_le = imagecodecs.jpegxl_encode(data_le, lossless=True)
    encoded_be = imagecodecs.jpegxl_encode(data_be, lossless=True)

    assert imagecodecs.jpegxl_check(encoded_le)
    assert imagecodecs.jpegxl_check(encoded_be)

    decoded_le = imagecodecs.jpegxl_decode(encoded_le)
    decoded_be = imagecodecs.jpegxl_decode(encoded_be)
    # assert decoded_be.dtype.byteorder == '>'

    assert array_equal(decoded_le, decoded_be)
    assert array_equal(decoded_le, data_le)


@requires_codec('jpegxl')
def test_jpegxl_index() -> None:
    """Test JPEG XL decode with frame index."""
    data = image_data('rgb', 'uint8', frames=True)
    nframes = data.shape[0]
    encoded = imagecodecs.jpegxl_encode(data, lossless=True)
    assert array_equal(imagecodecs.jpegxl_decode(encoded), data)
    for index in range(nframes):
        decoded = imagecodecs.jpegxl_decode(encoded, index=index)
        assert decoded.shape == data.shape[1:]
        assert array_equal(decoded, data[index])
    for index in (nframes, nframes + 20):
        with pytest.raises(IndexError):
            imagecodecs.jpegxl_decode(encoded, index=index)


@requires_codec('jpegxl')
def test_jpegxl_info() -> None:
    """Test jpegxl_info returns jpegxl_decode shape and dtype."""
    CHANNEL = imagecodecs.JPEGXL.CHANNEL  # noqa: N806
    COLOR_SPACE = imagecodecs.JPEGXL.COLOR_SPACE  # noqa: N806
    PRIMARIES = imagecodecs.JPEGXL.PRIMARIES  # noqa: N806
    TRANSFER = imagecodecs.JPEGXL.TRANSFER_FUNCTION  # noqa: N806

    data = image_data('rgba', numpy.uint16) >> 4
    encoded = imagecodecs.jpegxl_encode(data, bitspersample=12)
    info = imagecodecs.jpegxl_info(encoded)
    iccprofile = info.pop('iccprofile')
    assert isinstance(iccprofile, bytes)
    assert iccprofile[36:40] == b'acsp'
    assert info == {
        '_codec': 'jpegxl',
        'shape': data.shape,
        'dtype': data.dtype,
        'frames': 1,
        'planar': False,
        'bitspersample': 12,
        'extrachannels': (CHANNEL.ALPHA,),
        'orientation': 1,
        'animation': False,
        'usecontainer': False,
        'xyb': False,
        'colorspace': COLOR_SPACE.RGB,
        'primaries': PRIMARIES.SRGB,
        'transfer': TRANSFER.SRGB,
        'whitepoint': imagecodecs.JPEGXL.WHITE_POINT.D65,
        'gamma': None,
    }

    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpegxl_encode(
        data, distance=1.0, primaries='P3', transfer='SRGB'
    )
    info = imagecodecs.jpegxl_info(encoded)
    assert info['xyb']
    assert info['colorspace'] == COLOR_SPACE.RGB
    assert info['primaries'] == PRIMARIES.P3
    assert info['transfer'] == TRANSFER.SRGB
    assert isinstance(info['iccprofile'], bytes)

    data = image_data('channels', numpy.float32, planar=True, frames=True)
    encoded = imagecodecs.jpegxl_encode(
        data, photometric='gray', planar=True, usecontainer=True
    )
    info = imagecodecs.jpegxl_info(encoded, planar=True)
    decoded = imagecodecs.jpegxl_decode(encoded, planar=True)
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype
    assert info['frames'] == data.shape[0]
    assert info['planar']
    assert info['animation']
    assert info['usecontainer']
    assert len(info['extrachannels']) == data.shape[1] - 1

    data = image_data('gray', numpy.uint8).squeeze()
    info = imagecodecs.jpegxl_info(imagecodecs.jpegxl_encode(data))
    assert info['shape'] == data.shape
    assert info['planar'] is None
    assert info['colorspace'] == COLOR_SPACE.GRAY
    assert info['primaries'] is None
    assert info['transfer'] == TRANSFER.SRGB

    with pytest.raises(ValueError):
        imagecodecs.jpegxl_info(b'not a jpegxl stream')


@requires_codec('exr')
@parametrize(
    ('compression', 'level'),
    [
        ('NONE', None),
        ('ZIP', 5),
        ('ZIPS', 5),
        ('DWAA', 0.5),
        ('DWAB', 0.5),
        ('RLE', None),
        ('PIZ', None),
        ('PXR24', None),
        ('B44', None),
        ('B44A', None),
        ('HTJ2K256', None),
        ('HTJ2K32', None),
        ('LJ2K', 1.0),
        ('ZSTD', 5),
    ],
)
def test_exr_roundtrip(compression: str, level: float | None) -> None:
    """Test EXR roundtrip with 4D image."""
    lossless = compression not in {'PXR24', 'B44', 'B44A', 'LJ2K'}
    data = image_data('channels', numpy.float16, planar=True, frames=True)
    nframes, nsamples, height, width = data.shape

    encoded = imagecodecs.exr_encode(
        data,
        level=level,
        compression=compression,
        planar=True,
        frames=True,
    )

    decoded_planar = imagecodecs.exr_decode(encoded, index=None, planar=True)
    assert decoded_planar.shape == (nframes, nsamples, height, width)
    if lossless:
        assert array_equal(data, decoded_planar)
    else:
        assert_allclose(data, decoded_planar, atol=1e-2, rtol=0)

    decoded_nonplanar = imagecodecs.exr_decode(
        encoded, index=None, planar=False
    )
    assert decoded_nonplanar.shape == (nframes, height, width, nsamples)
    if lossless:
        assert array_equal(numpy.moveaxis(data, -3, -1), decoded_nonplanar)
    else:
        assert_allclose(
            numpy.moveaxis(data, -3, -1), decoded_nonplanar, atol=1e-2, rtol=0
        )

    for index in (0, nframes - 1):
        frame_planar = imagecodecs.exr_decode(
            encoded, index=index, planar=True
        )
        assert frame_planar.shape == (nsamples, height, width)
        assert array_equal(decoded_planar[index], frame_planar)

        frame_nonplanar = imagecodecs.exr_decode(
            encoded, index=index, planar=False
        )
        assert frame_nonplanar.shape == (height, width, nsamples)
        assert array_equal(decoded_nonplanar[index], frame_nonplanar)

    assert array_equal(
        imagecodecs.exr_decode(encoded, index=-1, planar=False),
        decoded_nonplanar[-1],
    )

    for index in (nframes, nframes + 20, -nframes - 1):
        with pytest.raises(IndexError):
            imagecodecs.exr_decode(encoded, index=index)


@requires_codec('exr')
def test_exr_info() -> None:
    """Test exr_info returns exr_decode shape, dtype, and metadata."""
    COMPRESSION = imagecodecs.EXR.COMPRESSION  # noqa: N806

    data = image_data('rgba', numpy.float16)
    encoded = imagecodecs.exr_encode(
        data, compression='PIZ', colorinteropid='lin_rec709_scene'
    )
    assert imagecodecs.exr_info(encoded) == {
        '_codec': 'exr',
        'shape': data.shape,
        'dtype': data.dtype,
        'frames': 1,
        'planar': False,
        'compression': COMPRESSION.PIZ,
        'colorinteropid': 'lin_rec709_scene',
        'channels': ('A', 'B', 'G', 'R'),
        'name': None,
        'tile': None,
    }

    data = image_data('channels', numpy.float32, planar=True, frames=True)
    nframes, nsamples = data.shape[:2]
    encoded = imagecodecs.exr_encode(data, planar=True, frames=True)
    info = imagecodecs.exr_info(encoded, index=None, planar=True)
    decoded = imagecodecs.exr_decode(encoded, index=None, planar=True)
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype
    assert info['frames'] == nframes
    assert info['planar']
    assert info['compression'] == COMPRESSION.ZIP
    assert info['colorinteropid'] is None
    assert len(info['channels']) == nsamples
    assert info['name'] == 'frame0'

    info = imagecodecs.exr_info(encoded, index=-1)
    assert info['shape'] == (*decoded.shape[2:], nsamples)
    assert info['frames'] == 1
    assert info['name'] == f'frame{nframes - 1}'

    data = image_data('gray', numpy.float32).squeeze()
    info = imagecodecs.exr_info(imagecodecs.exr_encode(data), planar=True)
    assert info['shape'] == data.shape
    assert info['planar'] is None
    assert info['channels'] == ('Y',)

    with pytest.raises(imagecodecs.ExrError):
        imagecodecs.exr_info(b'not an exr stream')


@requires_codec('exr')
@parametrize('dtype', ['float16', 'float32'])
@parametrize('itype', ['rgb', 'rgba'])
def test_exr_lj2k(itype: str, dtype: DTypeLike) -> None:
    """Test EXR lossy LJ2K roundtrip, which requires RGB channels."""
    data = image_data(itype, dtype)

    encoded = imagecodecs.exr_encode(data, 50, compression='LJ2K')
    decoded = imagecodecs.exr_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert not array_equal(data[..., :3], decoded[..., :3])
    assert_allclose(data, decoded, atol=0.5, rtol=0)
    if itype == 'rgba':
        # alpha is coded reversibly
        assert array_equal(data[..., 3], decoded[..., 3])

    # higher level is higher quality
    decoded = imagecodecs.exr_decode(
        imagecodecs.exr_encode(data, 97, compression='LJ2K')
    )
    assert_allclose(data, decoded, atol=0.15, rtol=0)


@requires_data
@requires_codec('jpegxr')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_jpegxr_decode(output: str) -> None:
    """Test JPEG XR decoder with RGBA32 image."""
    decode = imagecodecs.jpegxr_decode
    image = readfile('rgba32.jxr.bin')
    image = numpy.frombuffer(image, dtype=numpy.uint8).reshape((100, 100, -1))
    data = readfile('rgba32.jxr')
    decoded: Any

    assert imagecodecs.jpegxr_check(data) in {None, True}

    if output == 'new':
        decoded = decode(data)
    elif output == 'out':
        decoded = numpy.zeros_like(image)
        decode(data, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(image.size * image.itemsize)
        decoded = decode(data, out=decoded)
    assert array_equal(image, decoded)


@requires_data
@requires_codec('jpegxr')
@parametrize('fp2int', [False, True])
def test_jpegxr_fixedpoint(*, fp2int: bool) -> None:
    """Test JPEG XR decoder with Fixed Point 16 image."""
    # test file provided by E. Pojar on 2021.1.27
    data = readfile('fixedpoint.jxr')
    assert imagecodecs.jpegxr_check(data) in {None, True}
    decoded = imagecodecs.jpegxr_decode(data, fp2int=fp2int)
    if fp2int:
        assert decoded.dtype == 'int16'
        assert decoded[0, 0] == -32765
        assert decoded[255, 255] == 32766
    else:
        assert decoded.dtype == 'float32'
        assert abs(decoded[0, 0] + 3.9996338) < 1e-6
        assert abs(decoded[255, 255] - 3.9997559) < 1e-6


@requires_codec('jpegxr')
@parametrize(
    ('pixelformat', 'src_dtype', 'out_dtype', 'samples'),
    [
        ('Format24bppRGB', 'uint8', 'uint8', 3),
        ('Format48bppRGB', 'uint16', 'uint16', 3),
    ],
)
def test_jpegxr_pixelformat(
    pixelformat: str, src_dtype: DTypeLike, out_dtype: DTypeLike, samples: int
) -> None:
    """Test JPEG XR decoder pixelformat parameter."""
    data = image_data('rgb', numpy.dtype(src_dtype))
    encoded = imagecodecs.jpegxr_encode(data)
    decoded = imagecodecs.jpegxr_decode(
        encoded, pixelformat=imagecodecs.JPEGXR.PF[pixelformat]
    )
    assert decoded.dtype == numpy.dtype(out_dtype)
    assert decoded.shape == (*data.shape[:2], samples)


@requires_codec('jpegxr')
def test_jpegxr_info() -> None:
    """Test jpegxr_info returns jpegxr_decode shape and dtype."""
    JPEGXR = imagecodecs.JPEGXR  # noqa: N806
    data = image_data('rgba', numpy.uint8)
    encoded = imagecodecs.jpegxr_encode(
        data, hasalpha=True, resolution=(300.0, 200.0)
    )
    assert imagecodecs.jpegxr_info(encoded) == {
        '_codec': 'jpegxr',
        'shape': data.shape,
        'dtype': data.dtype,
        'pixelformat': JPEGXR.PF.Format32bppRGBA,
        'photometric': JPEGXR.PI.RGB,
        'hasalpha': True,
        'bitspersample': 8,
        'resolution': (300.0, 200.0),
        'iccprofile': None,
    }

    with pytest.raises(imagecodecs.JpegxrError):
        imagecodecs.jpegxr_info(encoded, pixelformat=JPEGXR.PF.Format48bppRGB)

    encoded = imagecodecs.jpegxr_encode(image_data('rgb', numpy.uint16))
    info = imagecodecs.jpegxr_info(
        encoded, pixelformat=JPEGXR.PF.Format48bppRGB
    )
    decoded = imagecodecs.jpegxr_decode(
        encoded, pixelformat=JPEGXR.PF.Format48bppRGB
    )
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype

    if not SKIP_DATA:
        data = readfile('fixedpoint.jxr')
        for fp2int in (False, True):
            info = imagecodecs.jpegxr_info(data, fp2int=fp2int)
            decoded = imagecodecs.jpegxr_decode(data, fp2int=fp2int)
            assert info['shape'] == decoded.shape
            assert info['dtype'] == decoded.dtype

    with pytest.raises(imagecodecs.JpegxrError):
        imagecodecs.jpegxr_info(b'not a jpegxr stream')


@requires_codec('jpegxr')
@parametrize('itype', ['gray', 'rgb'])
def test_jpegxr_iccprofile(itype: str) -> None:
    """Test JPEG XR roundtrip with ICC profile."""
    data = image_data(itype, 'uint8').squeeze()
    iccprofile = bytes(range(256)) * 3
    encoded = imagecodecs.jpegxr_encode(data, iccprofile=iccprofile)
    assert imagecodecs.jpegxr_info(encoded)['iccprofile'] == iccprofile
    decoded = imagecodecs.jpegxr_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert array_equal(data, decoded)

    encoded = imagecodecs.jpegxr_encode(data, iccprofile=bytearray(iccprofile))
    assert imagecodecs.jpegxr_info(encoded)['iccprofile'] == iccprofile

    encoded = imagecodecs.jpegxr_encode(data)
    assert imagecodecs.jpegxr_info(encoded)['iccprofile'] is None


@requires_data
@requires_codec('avif')
def test_avif_strict_disabled() -> None:
    """Test AVIF decoder with file created by old version of libavif."""
    data = readfile('rgba.u1.strict_disabled.avif')
    assert imagecodecs.avif_check(data)
    decoded = imagecodecs.avif_decode(data)
    assert decoded.dtype == 'uint8'
    assert decoded.shape == (32, 31, 4)
    assert tuple(decoded[16, 16]) == (44, 123, 57, 88)


@requires_codec('avif')
@parametrize('codec', ['auto', 'aom', 'svt'])  # 'rav1e', 'libgav1'
def test_avif_encoder(codec: str) -> None:
    """Test various AVIF encoder codecs."""
    data = image_data('rgb', numpy.uint8)
    if codec in {'svt', 'rav1e'}:
        if IS_ARM64 or not IS_CG:
            pytest.skip(f'AVIF {codec.upper()} not supported')
        if codec == 'svt' and IS_32BIT:
            pytest.skip('SVT-AV1 does not support 32-bit')
        # data = data[:200, :300]
        pixelformat = 'yuv420'
    else:
        pixelformat = None
    encoded = imagecodecs.avif_encode(
        data,
        level=95,
        speed=-1,  # AVIF_SPEED_DEFAULT
        codec=codec,
        pixelformat=pixelformat,
        numthreads=2,
    )
    decoded = imagecodecs.avif_decode(encoded, numthreads=2)
    assert_allclose(decoded, data, atol=13, rtol=0)


@requires_codec('avif')
@parametrize('codec', ['auto', 'aom', 'dav1d'])
def test_avif_decoder(codec: str) -> None:
    """Test various AVIF decoder codecs."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.avif_encode(data, level=95, numthreads=2)
    decoded = imagecodecs.avif_decode(encoded, codec=codec, numthreads=2)
    assert_allclose(decoded, data, atol=7, rtol=0)


@requires_codec('avif')
def test_avif_encoder_cicp() -> None:
    """Test various AVIF encoder with manual cicp settings."""
    data = image_data('rgb', numpy.uint16)
    assert imagecodecs.AVIF.MATRIX_COEFFICIENTS.BT2020_NCL == 9  # type: ignore[comparison-overlap]
    encoded = imagecodecs.avif_encode(
        data,
        level=95,
        codec='aom',
        pixelformat='yuv444',
        bitspersample=12,
        primaries=imagecodecs.AVIF.COLOR_PRIMARIES.BT2020,
        transfer=imagecodecs.AVIF.TRANSFER_CHARACTERISTICS.HLG,
        matrix=9,  # BT2020_NCL
        numthreads=25,
    )
    decoded = imagecodecs.avif_decode(encoded, numthreads=2)
    assert_allclose(decoded, data, atol=60)

    with pytest.raises(ValueError):
        imagecodecs.avif_encode(data, bitspersample=12, matrix=100)


@requires_codec('avif')
def test_avif_index() -> None:
    """Test AVIF decode with frame index."""
    data = image_data('rgb', numpy.uint8, frames=True)
    nframes = data.shape[0]
    encoded = imagecodecs.avif_encode(data, level=95, numthreads=2)
    decoded_all = imagecodecs.avif_decode(encoded)
    assert decoded_all.shape == data.shape
    for index in range(nframes):
        decoded = imagecodecs.avif_decode(encoded, index=index)
        assert decoded.shape == data.shape[1:]
        assert array_equal(decoded, decoded_all[index])
    for index in (nframes, nframes + 20):
        with pytest.raises(IndexError):
            imagecodecs.avif_decode(encoded, index=index)


@requires_codec('heif')
@parametrize('numthreads', [None, 0, 2])
@parametrize('level', [None, 90])
@parametrize('itype', ['rgb', 'rgba'])
def test_heif_roundtrip(
    itype: str, level: int | None, numthreads: int | None
) -> None:
    """Test HEIF encode/decode roundtrip."""
    data = image_data(itype, numpy.uint8)
    encoded = imagecodecs.heif_encode(data, level=level, numthreads=numthreads)
    assert imagecodecs.heif_check(encoded)
    decoded = imagecodecs.heif_decode(encoded, numthreads=numthreads)
    assert decoded.dtype == numpy.dtype('uint8')
    assert decoded.shape == data.shape
    if level is None:
        assert array_equal(data, decoded)
    else:
        assert_allclose(data, decoded, atol=10, rtol=0)


@requires_codec('heif')
@parametrize('level', [None, 90])
@parametrize('compression', ['HEVC', 'AV1'])
@parametrize('bitspersample', [10, 12])
@parametrize('itype', ['rgb', 'rgba', 'gray', 'graya'])
def test_heif_bitspersample(
    itype: str, bitspersample: int, compression: str, level: int | None
) -> None:
    """Test HEIF 10 and 12-bit encode/decode roundtrip."""
    data = image_data(itype, numpy.uint16)
    if itype == 'gray':
        data = data.squeeze(-1)
    data >>= 16 - bitspersample
    encoded = imagecodecs.heif_encode(
        data, level=level, bitspersample=bitspersample, compression=compression
    )
    assert imagecodecs.heif_check(encoded)
    photometric = 'MONOCHROME' if itype.startswith('gray') else None
    decoded = imagecodecs.heif_decode(encoded, photometric=photometric)
    assert decoded.shape == data.shape
    assert decoded.dtype == numpy.dtype('uint16')
    if level is None:
        assert array_equal(data, decoded)
    else:
        atol = 16 << (bitspersample - 10)
        assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_codec('heif')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('itype', ['rgb', 'rgba', 'gray', 'graya'])
def test_heif_info(itype: str, dtype: DTypeLike) -> None:
    """Test HEIF info matches decoded image."""
    data = image_data(itype, dtype, frames=True)
    if itype == 'gray':
        data = data.squeeze(-1)
    if dtype == 'uint16':
        data >>= 6
    nframes = data.shape[0]
    encoded = imagecodecs.heif_encode(data, level=90)
    samples = 4 if itype in {'rgba', 'graya'} else 3
    shape = (*data.shape[1:3], samples)

    info = imagecodecs.heif_info(encoded)
    assert info['_codec'] == 'heif'
    assert info['shape'] == shape
    assert info['dtype'] == numpy.dtype(dtype)
    assert info['shape'] == imagecodecs.heif_decode(encoded).shape
    assert info['frames'] == nframes
    assert info['hasalpha'] == (samples == 4)
    assert info['bitspersample'] == (8 if dtype == 'uint8' else 10)
    assert info['compression'] == imagecodecs.HEIF.COMPRESSION.HEVC
    assert info['iccprofile'] is None
    if itype.startswith('gray'):
        assert info['photometric'] == imagecodecs.HEIF.COLORSPACE.MONOCHROME
    else:
        assert info['photometric'] == imagecodecs.HEIF.COLORSPACE.YCBCR
    assert 'colorspace' not in info

    info = imagecodecs.heif_info(encoded, index=-1)
    assert info['shape'] == shape

    info = imagecodecs.heif_info(encoded, index=None)
    assert info['shape'] == (nframes, *shape)
    assert info['dtype'] == numpy.dtype(dtype)

    info = imagecodecs.heif_info(encoded, photometric='MONOCHROME')
    assert info['shape'] == shape[:2] + ((2,) if samples == 4 else ())
    assert info['dtype'] == numpy.dtype(dtype)

    for index in (nframes, -nframes - 1):
        with pytest.raises(IndexError):
            imagecodecs.heif_info(encoded, index=index)


@requires_codec('heif')
@parametrize('level', [None, 90])
@parametrize('compression', ['HEVC', 'AV1'])
@parametrize('itype', ['rgb', 'rgba', 'gray'])
def test_heif_iccprofile(
    itype: str, compression: str, level: int | None
) -> None:
    """Test HEIF ICC profile and heif_info encode parameter roundtrip."""
    data = image_data(itype, numpy.uint16)
    if itype == 'gray':
        data = data.squeeze(-1)
    data >>= 4
    iccprofile = b'imagecodecs_icc_profile'
    encoded = imagecodecs.heif_encode(
        data,
        level=level,
        bitspersample=12,
        compression=compression,
        iccprofile=iccprofile,
    )
    info = imagecodecs.heif_info(encoded)
    assert info['iccprofile'] == iccprofile
    assert info['bitspersample'] == 12
    assert info['compression'] == imagecodecs.HEIF.COMPRESSION[compression]
    if itype == 'gray':
        assert info['photometric'] == imagecodecs.HEIF.COLORSPACE.MONOCHROME
    else:
        assert info['photometric'] != imagecodecs.HEIF.COLORSPACE.MONOCHROME

    decoded = imagecodecs.heif_decode(encoded, photometric=info['photometric'])
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    if level is None:
        # nclx and ICC color boxes must both be written for lossless RGB
        assert array_equal(data, decoded)

    reencoded = imagecodecs.heif_encode(
        decoded,
        level=level,
        bitspersample=info['bitspersample'],
        photometric=info['photometric'],
        compression=info['compression'],
        iccprofile=info['iccprofile'],
    )
    reinfo = imagecodecs.heif_info(reencoded)
    for key in (
        'shape',
        'dtype',
        'bitspersample',
        'photometric',
        'compression',
        'iccprofile',
    ):
        assert reinfo[key] == info[key], key


@requires_codec('heif')
def test_heif_index() -> None:
    """Test HEIF multi-image encode/decode by index."""
    frames = image_data('rgb', numpy.uint8, frames=True)
    assert frames.ndim == 4
    encoded = imagecodecs.heif_encode(frames, level=90)
    assert imagecodecs.heif_check(encoded)
    decoded_all = imagecodecs.heif_decode(encoded, index=None)
    assert decoded_all.shape == frames.shape
    decoded_first = imagecodecs.heif_decode(encoded, index=0)
    assert array_equal(decoded_first, decoded_all[0])
    decoded_last = imagecodecs.heif_decode(encoded, index=frames.shape[0] - 1)
    assert array_equal(decoded_last, decoded_all[-1])
    for index in (frames.shape[0], frames.shape[0] + 20):
        with pytest.raises(IndexError):
            imagecodecs.heif_decode(encoded, index=index)


@requires_codec('heif')
@parametrize('compression', ['HEVC', 'JPEG'])
def test_heif_compression(compression: str) -> None:
    """Test HEIF lossy roundtrip with different compression formats."""
    data = image_data('rgb', numpy.uint8)
    try:
        encoded = imagecodecs.heif_encode(
            data, level=90, compression=compression
        )
    except Exception:
        pytest.skip(f'heif {compression} encoder not available')
    assert imagecodecs.heif_check(encoded)
    decoded = imagecodecs.heif_decode(encoded)
    assert decoded.dtype == numpy.dtype('uint8')
    assert decoded.shape == data.shape
    # libheif's JPEG encoder always uses 4:2:0 chroma subsampling
    atol = 40 if compression == 'JPEG' else 10
    assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_data
@requires_codec('jpegls')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_jpegls_decode(output: str) -> None:
    """Test JPEG LS decoder with RGBA32 image."""
    decode = imagecodecs.jpegls_decode
    data = readfile('rgba.u1.jls')
    dtype = 'uint8'
    shape = 32, 31, 4
    decoded: Any

    assert imagecodecs.jpegls_check(data) in {None, True}

    if output == 'new':
        decoded = decode(data)
    elif output == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(data, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2])
        decoded = decode(data, out=decoded)

    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert decoded[25, 25, 1] == 97
    assert decoded[-1, -1, -1] == 63


@requires_codec('jpegls')
def test_jpegls_encode() -> None:
    """Test JPEG LS encoder with RGBA32 image."""
    data = image_data('rgba', numpy.uint8)
    encoded = imagecodecs.jpegls_encode(data, transformation='hp3')
    decoded = imagecodecs.jpegls_decode(encoded)
    assert array_equal(decoded, data)
    info = imagecodecs.jpegls_info(encoded)
    assert info['_codec'] == 'jpegls'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['bitspersample'] == 8
    assert info['transformation'] == (
        imagecodecs.JPEGLS.COLOR_TRANSFORMATION.HP3
    )
    assert not info['spiff']

    encoded = imagecodecs.jpegls_encode(data, level=2)
    decoded = imagecodecs.jpegls_decode(encoded)
    assert_allclose(decoded, data, atol=2)

    encoded = imagecodecs.jpegls_encode(data, spiff=True)
    decoded = imagecodecs.jpegls_decode(encoded)
    assert array_equal(decoded, data)
    info = imagecodecs.jpegls_info(encoded)
    assert info['spiff']
    assert info['transformation'] == (
        imagecodecs.JPEGLS.COLOR_TRANSFORMATION.NONE
    )

    data = image_data('rgba', numpy.uint16)
    encoded = imagecodecs.jpegls_encode(data)
    decoded = imagecodecs.jpegls_decode(encoded)
    assert_allclose(decoded, data)

    encoded = imagecodecs.jpegls_encode(data, bitspersample=12)
    decoded = imagecodecs.jpegls_decode(encoded)
    assert_allclose(decoded, data)
    info = imagecodecs.jpegls_info(encoded)
    assert info['shape'] == data.shape
    assert info['dtype'] == numpy.uint16
    assert info['bitspersample'] == 12

    encoded_be = imagecodecs.jpegls_encode(
        data.astype('>u2'), bitspersample=12
    )
    assert bytes(encoded_be) == bytes(encoded)


@requires_codec('jpegls')
@parametrize('deplanar', [False, True])
@parametrize('enplanar', [False, True])
@parametrize('itype', ['rgb', 'rgba'])
def test_jpegls_planar(*, itype: str, enplanar: bool, deplanar: bool) -> None:
    """Test JPEG LS planar encoding and decoding."""
    INTERLEAVE = imagecodecs.JPEGLS.INTERLEAVE  # noqa: N806
    data = image_data(itype, numpy.uint8)
    planar_data = numpy.ascontiguousarray(numpy.moveaxis(data, -1, 0))

    encoded = imagecodecs.jpegls_encode(
        planar_data if enplanar else data, planar=enplanar
    )
    expected = planar_data if deplanar else data

    info = imagecodecs.jpegls_info(encoded, planar=deplanar)
    assert info['shape'] == expected.shape
    if enplanar:
        assert info['interleave'] == INTERLEAVE.NONE
    else:
        assert info['interleave'] != INTERLEAVE.NONE

    decoded = imagecodecs.jpegls_decode(encoded, planar=deplanar)
    assert decoded.shape == expected.shape
    assert decoded.dtype == expected.dtype
    assert array_equal(decoded, expected)

    out = numpy.zeros_like(expected)
    decoded = imagecodecs.jpegls_decode(encoded, planar=deplanar, out=out)
    assert decoded is out
    assert array_equal(out, expected)


@requires_data
@requires_codec('brunsli')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_brunsli_decode(output: str) -> None:
    """Test Brunsli decoder with RGBA32 image."""
    decode = imagecodecs.brunsli_decode
    data = readfile('rgba.u1.br')
    dtype = 'uint8'
    shape = 32, 31, 4
    decoded: Any

    assert imagecodecs.brunsli_check(data)

    if output == 'new':
        decoded = decode(data)
    elif output == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(data, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2])
        decoded = decode(data, out=decoded)

    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert decoded[25, 25, 1] == 100
    assert decoded[-1, -1, -1] == 81


@requires_data
@requires_codec('brunsli')
def test_brunsli_encode_jpeg() -> None:
    """Test Brunsli encoder with JPEG input."""
    encode = imagecodecs.brunsli_encode_jpeg
    decode = imagecodecs.brunsli_decode
    jpg = readfile('rgba.u1.jpg')
    jxl = readfile('rgba.u1.br')

    assert not imagecodecs.brunsli_check(jpg)
    assert imagecodecs.brunsli_check(jxl)

    encoded = encode(jpg)
    assert encoded == jxl

    decoded = decode(encoded)
    assert decoded.dtype == 'uint8'
    assert decoded.shape == (32, 31, 4)
    assert decoded[25, 25, 1] == 100
    assert decoded[-1, -1, -1] == 81


@requires_data
@requires_codec('brunsli', 'jpeg')
def test_brunsli_info() -> None:
    """Test brunsli_info."""
    info = imagecodecs.brunsli_info(readfile('rgba.u1.br'))
    jpeginfo = imagecodecs.jpeg_info(readfile('rgba.u1.jpg'))
    assert info['_codec'] == 'brunsli'
    assert info['shape'] == (32, 31, 4)
    assert info['dtype'] == numpy.uint8
    jpeginfo['_codec'] = 'brunsli'
    assert info == jpeginfo

    with pytest.raises(imagecodecs.BrunsliError):
        imagecodecs.brunsli_info(b'not a brunsli stream')


@requires_data
@requires_codec('brunsli')
@parametrize('output', ['new', 'bytearray', 'size', 'out'])
def test_brunsli_transcode(output: str) -> None:
    """Test Brunsli lossless transcoding to and from JPEG."""
    jpg = readfile('rgba.u1.jpg')
    brn = readfile('rgba.u1.br')

    if output == 'new':
        encoded = imagecodecs.brunsli_encode_jpeg(jpg)
        decoded = imagecodecs.brunsli_decode_jpeg(brn)
        assert isinstance(encoded, bytes)
        assert isinstance(decoded, bytes)
    elif output == 'bytearray':
        encoded = imagecodecs.brunsli_encode_jpeg(jpg, out=bytearray)
        decoded = imagecodecs.brunsli_decode_jpeg(brn, out=bytearray)
        assert isinstance(encoded, bytearray)
        assert isinstance(decoded, bytearray)
    elif output == 'size':
        encoded = imagecodecs.brunsli_encode_jpeg(jpg, out=len(brn) + 8)
        decoded = imagecodecs.brunsli_decode_jpeg(brn, out=len(jpg) + 8)
    elif output == 'out':
        encoded = bytearray(len(brn) + 8)
        decoded = bytearray(len(jpg) + 8)
        encoded = imagecodecs.brunsli_encode_jpeg(jpg, out=encoded)
        decoded = imagecodecs.brunsli_decode_jpeg(brn, out=decoded)
        with pytest.raises(ValueError):
            imagecodecs.brunsli_decode_jpeg(brn, out=bytearray(16))
    assert bytes(encoded) == brn
    assert bytes(decoded) == jpg

    with pytest.raises(imagecodecs.BrunsliError):
        imagecodecs.brunsli_decode_jpeg(jpg)
    with pytest.raises(imagecodecs.BrunsliError):
        imagecodecs.brunsli_encode_jpeg(brn)


@requires_data
@requires_codec('webp')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_webp_decode(output: str) -> None:
    """Test WebP decoder with RGBA32 image."""
    decode = imagecodecs.webp_decode
    data = readfile('rgba.u1.webp')
    dtype = 'uint8'
    shape = 32, 31, 4
    decoded: Any

    assert imagecodecs.webp_check(data)

    if output == 'new':
        decoded = decode(data)
    elif output == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(data, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2])
        decoded = decode(data, out=decoded)

    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert decoded[25, 25, 1] == 94  # lossy
    assert decoded[-1, -1, -1] == 63


@requires_data
@requires_codec('webp')
@parametrize('index', [0, 10, -2])
def test_webp_animated(index: int) -> None:
    """Test WebP decoder with animated image."""
    # gif2webp frames.u1.gif -kmin 1 -kmax 1 -o frames.webp
    decode = imagecodecs.webp_decode
    # TODO: test animation with partial frames
    data = readfile('frames.webp')
    assert imagecodecs.webp_check(data)
    decoded = decode(data, index=index)
    expected = image_data('gray', numpy.uint8, frames=True)[..., 0]
    assert array_equal(decoded[:, :, 0], expected[index])


@requires_codec('webp')
@parametrize('itype', ['rgb', 'rgba'])
def test_webp_encode_frames(itype: str) -> None:
    """Test WebP animated encode/decode roundtrip."""
    data = image_data(itype, numpy.uint8, frames=True)
    assert data.ndim == 4
    nframes = data.shape[0]

    encoded = imagecodecs.webp_encode(data, delay=40)
    assert imagecodecs.webp_check(encoded)

    # index=None returns all frames as 4D array
    decoded = imagecodecs.webp_decode(encoded)
    assert decoded.dtype == numpy.uint8
    assert decoded.shape == data.shape
    assert_allclose(decoded, data, atol=10, rtol=0)

    # index= returns single frame as 3D array
    frame = imagecodecs.webp_decode(encoded, index=0)
    assert frame.shape == data.shape[1:]
    assert array_equal(frame, decoded[0])

    frame = imagecodecs.webp_decode(encoded, index=-1)
    assert frame.shape == data.shape[1:]
    assert array_equal(frame, decoded[nframes - 1])

    # decode(index=i) == decode()[i] for all frames
    for i in range(nframes):
        frame = imagecodecs.webp_decode(encoded, index=i)
        assert array_equal(frame, decoded[i])

    for index in (nframes, nframes + 20, -nframes - 1):
        with pytest.raises(IndexError):
            imagecodecs.webp_decode(encoded, index=index)

    info = imagecodecs.webp_info(encoded)
    assert info['_codec'] == 'webp'
    assert info['shape'] == data.shape
    assert info['frames'] == nframes
    assert info['animation'] is True
    assert info['lossless'] is True
    assert info['delay'] == (40,) * nframes
    assert info['loopcount'] == 0
    assert info['iccprofile'] is None
    info = imagecodecs.webp_info(encoded, index=1)
    assert info['shape'] == data.shape[1:]

    out = numpy.zeros_like(data)
    imagecodecs.webp_decode(encoded, out=out)
    assert array_equal(out, decoded)

    decoded = imagecodecs.webp_decode(encoded, index=0, hasalpha=True)
    assert decoded.shape == (*data.shape[1:3], 4)

    for delay in (0, -1):
        with pytest.raises(ValueError):
            imagecodecs.webp_encode(data, delay=delay)

    # 5D input with non-contiguous pixels
    encoded = imagecodecs.webp_encode(data[None, :, :, ::-1])
    decoded = imagecodecs.webp_decode(encoded)
    assert array_equal(decoded, data[:, :, ::-1])


@requires_codec('webp')
@parametrize('frames', [False, True])
@parametrize('itype', ['rgb', 'rgba'])
@parametrize('lossless', [True, False])
def test_webp_iccprofile(itype: str, *, frames: bool, lossless: bool) -> None:
    """Test WebP roundtrip with ICC profile."""
    data = image_data(itype, numpy.uint8, frames=frames)
    iccprofile = bytes(range(256)) * 3
    encoded = imagecodecs.webp_encode(
        data, lossless=lossless, iccprofile=iccprofile
    )
    assert imagecodecs.webp_check(encoded)
    info = imagecodecs.webp_info(encoded)
    assert info['iccprofile'] == iccprofile
    assert info['lossless'] is lossless
    assert info['animation'] is frames
    decoded = imagecodecs.webp_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    if lossless:
        assert array_equal(decoded, data)

    encoded = imagecodecs.webp_encode(
        data, lossless=lossless, iccprofile=bytearray(iccprofile)
    )
    assert imagecodecs.webp_info(encoded)['iccprofile'] == iccprofile

    encoded = imagecodecs.webp_encode(data, lossless=lossless, iccprofile=b'')
    assert imagecodecs.webp_info(encoded)['iccprofile'] is None


@requires_codec('webp')
def test_webp_opaque() -> None:
    """Test WebP roundtrip with opaque image."""
    # libwebp drops all-opaque alpha channel
    data = image_data('rgba', numpy.uint8)
    data[..., 3] = 255

    encoded = imagecodecs.webp_encode(data, level=90, lossless=True, method=5)
    decoded = imagecodecs.webp_decode(encoded)
    assert decoded.shape == (data.shape[0], data.shape[1], 3)
    assert array_equal(decoded, data[..., :3])

    decoded = imagecodecs.webp_decode(encoded, hasalpha=True)
    assert array_equal(decoded, data)


@requires_codec('webp')
def test_webp_lossless_level() -> None:
    """Test WebP roundtrip with lossless and level settings."""
    # lossless unless level is given without lossless
    data = image_data('rgb', numpy.uint8)
    decoded = imagecodecs.webp_decode(imagecodecs.webp_encode(data))
    assert array_equal(decoded, data)
    encoded = imagecodecs.webp_encode(data, level=50)
    info = imagecodecs.webp_info(encoded)
    assert info['lossless'] is False
    assert info['animation'] is False
    assert info['hasalpha'] is False
    assert info['delay'] is None
    decoded = imagecodecs.webp_decode(encoded)
    assert not array_equal(decoded, data)
    assert_allclose(decoded, data, atol=64, rtol=0)

    # alpha of opaque animation is dropped
    data = image_data('rgba', numpy.uint8, frames=True)
    data[..., 3] = 255
    encoded = imagecodecs.webp_encode(data)
    assert imagecodecs.webp_info(encoded)['shape'] == (*data.shape[:3], 3)
    decoded = imagecodecs.webp_decode(encoded)
    assert array_equal(decoded, data[..., :3])


@requires_codec('wavpack')
@parametrize('level', [None, 1, 2, 3, 4])
@parametrize('dtype', ['int8', 'uint8', 'int16', 'uint16', 'int32', 'float32'])
@parametrize('itype', ['gray', 'rgb'])
def test_wavpack(itype: str, dtype: DTypeLike, level: int | None) -> None:
    """Test WavPack lossless roundtrip."""
    dtype = numpy.dtype(dtype)
    if itype == 'gray':
        # (H, W) -> (nsamples, nchannels)
        data = image_data('gray', dtype).squeeze()
    else:
        raw = image_data('rgb', dtype)  # (H, W, 3)
        data = raw.reshape(-1, raw.shape[-1])  # (H*W, 3)
    shape = data.shape

    encoded = imagecodecs.wavpack_encode(data, level=level)
    assert imagecodecs.wavpack_check(encoded)
    decoded = imagecodecs.wavpack_decode(encoded)
    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert array_equal(data, decoded)

    # encode to bytearray, decode to pre-allocated array
    encoded = bytearray(len(encoded))
    imagecodecs.wavpack_encode(data, level=level, out=encoded)
    out = numpy.empty(shape, dtype)
    imagecodecs.wavpack_decode(encoded, out=out)
    assert array_equal(data, out)

    info = imagecodecs.wavpack_info(encoded)
    assert isinstance(info, dict)
    assert info['shape'] == shape
    assert info['dtype'] == dtype
    assert info['lossless'] is True
    assert info['bitspersample'] == dtype.itemsize * 8
    assert info['samplerate'] == 44100
    assert len(info['channel_identities']) == (
        1 if data.ndim == 1 else shape[1]
    )


@requires_codec('wavpack')
def test_wavpack_lossy() -> None:
    """Test WavPack hybrid/lossy mode."""
    raw = image_data('rgb', numpy.int16)  # (H, W, 3)
    data = raw.reshape(-1, raw.shape[-1])  # (H*W, 3)
    encoded = imagecodecs.wavpack_encode(data, bitrate=3.5)
    assert imagecodecs.wavpack_check(encoded)
    decoded = imagecodecs.wavpack_decode(encoded)
    assert decoded.dtype == data.dtype
    assert decoded.shape == data.shape
    assert_allclose(data, decoded, atol=200, rtol=0)


@requires_codec('wavpack')
def test_wavpack_ndim_error() -> None:
    """Test WavPack encoder rejects ndim > 2."""
    data = image_data('rgb', numpy.uint8)  # 3D (H, W, C)
    with pytest.raises(ValueError):
        imagecodecs.wavpack_encode(data)


@requires_codec('zfp')
@parametrize('execution', [None, 'omp'])
@parametrize('mode_level', [(None, None), ('precision', None)])
@parametrize('deout', ['new', 'out', 'bytearray'])  # 'view',
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['rgba', 'view', 'gray', 'line'])
@parametrize('dtype', ['float32', 'float64', 'int32', 'int64'])
def test_zfp(
    dtype: DTypeLike,
    itype: str,
    enout: str,
    deout: str,
    mode_level: tuple[str | None, None],
    execution: str | None,
) -> None:
    """Test ZFP codec."""
    kwargs: dict[str, Any] = {}
    if execution == 'omp':
        if os.environ.get('SKIP_OMP', ''):
            pytest.skip('omp test skip because of environment variable')
        kwargs['numthreads'] = 2
        kwargs['chunksize'] = None
    decode = imagecodecs.zfp_decode
    encode = imagecodecs.zfp_encode
    mode, level = mode_level
    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data(itype, dtype)
    shape = data.shape

    kwargs = dict(mode=mode, level=level, execution=execution, **kwargs)
    encoded: Any = encode(data, **kwargs)
    decoded: Any

    assert imagecodecs.zfp_check(encoded)

    if enout == 'new':
        pass
    elif enout == 'out':
        # output must hold zfp_stream_maximum_size, which includes padding
        # of length-one dimensions to 4-wide blocks
        encoded = numpy.zeros(data.nbytes * 64 + 1024, 'uint8')
        encoded = encode(data, out=encoded, **kwargs)
    elif enout == 'bytearray':
        encoded = bytearray(data.nbytes * 64 + 1024)
        encoded = encode(data, out=encoded, **kwargs)

    if deout == 'new':
        decoded = decode(encoded)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(encoded, out=decoded)
    elif deout == 'view':
        temp = numpy.zeros((shape[0] + 5, shape[1] + 5, shape[2]), dtype)
        decoded = temp[2 : 2 + shape[0], 3 : 3 + shape[1], :]
        decode(encoded, out=decoded)
    elif deout == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * itemsize)
        decoded = decode(encoded, out=decoded)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    atol = 1e-6 if dtype.kind == 'f' else 25
    assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_codec('zfp')
@parametrize(
    ('mode', 'level'),
    [
        ('reversible', None),
        ('rate', 8.0),
        ('precision', 16),
        ('accuracy', 1e-3),
        ('expert', (8, 128, 32, -1074)),
    ],
)
@parametrize('dtype', ['float32', 'float64', 'int32', 'int64'])
def test_zfp_info(dtype: DTypeLike, mode: str, level: Any) -> None:
    """Test zfp_info returns zfp_encode parameters and decode shape."""
    dtype = numpy.dtype(dtype)
    if mode == 'accuracy' and dtype.kind == 'i':
        pytest.skip('fixed-accuracy mode not supported for integers')
    data = image_data('rgb', dtype)
    encoded = imagecodecs.zfp_encode(data, level, mode=mode)

    info = imagecodecs.zfp_info(encoded)
    assert info['_codec'] == 'zfp'
    assert info['shape'] == data.shape
    assert info['dtype'] == dtype
    assert info['maxsize'] >= len(encoded)
    assert info['mode'] == imagecodecs.ZFP.MODE[mode.upper()]
    if mode == 'accuracy':
        # zfp rounds tolerance down to a power of two
        assert 0 < info['level'] <= level
    else:
        assert info['level'] == level
    if mode == 'expert':
        assert (
            info['minbits'],
            info['maxbits'],
            info['maxprec'],
            info['minexp'],
        ) == level

    # re-encode with zfp_info parameters
    assert (
        imagecodecs.zfp_encode(data, info['level'], mode=info['mode'])
        == encoded
    )

    decoded = imagecodecs.zfp_decode(encoded)
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype

    # stream without metadata
    encoded = imagecodecs.zfp_encode(data, level, mode=mode, header=False)
    info2 = imagecodecs.zfp_info(encoded, shape=data.shape, dtype=dtype)
    assert info2['shape'] == data.shape
    assert info2['dtype'] == dtype
    assert info2['mode'] == info['mode']
    assert info2['level'] == info['level']

    with pytest.raises(imagecodecs.ZfpError):
        imagecodecs.zfp_info(b'not a zfp stream')


@requires_codec('zfp')
def test_zfp_empty() -> None:
    """Test ZFP codec with empty array."""
    # https://github.com/cgohlke/imagecodecs/issues/146
    with pytest.raises(ValueError):
        imagecodecs.zfp_encode(numpy.zeros((0, 0), numpy.float32))


@requires_codec('sz3')
@parametrize('deout', ['new', 'out', 'bytearray'])
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['rgba', 'view', 'gray', 'line'])
@parametrize('dtype', ['float32', 'float64'])
def test_sz3(dtype: DTypeLike, itype: str, enout: str, deout: str) -> None:
    """Test SZ3 codec."""
    decode = imagecodecs.sz3_decode
    encode = imagecodecs.sz3_encode

    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data(itype, dtype)
    shape = data.shape
    atol = 1e-3

    kwargs: dict[str, Any] = {'mode': imagecodecs.SZ3.MODE.ABS, 'abs': atol}
    encoded: Any = encode(data, **kwargs)
    decoded: Any

    assert imagecodecs.sz3_check(encoded)

    if enout == 'new':
        pass
    elif enout == 'out':
        encoded = numpy.zeros(len(encoded), 'uint8')
        encode(data, out=encoded, **kwargs)
    elif enout == 'bytearray':
        encoded = bytearray(len(encoded))
        encode(data, out=encoded, **kwargs)

    kwargs = {'shape': shape, 'dtype': dtype}
    if deout == 'new':
        decoded = decode(encoded, **kwargs)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(encoded, out=decoded, **kwargs)
    elif deout == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * itemsize)
        decoded = decode(encoded, out=decoded, **kwargs)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_data
@requires_codec('ultrahdr')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_ultrahdr_decode(output: str) -> None:
    """Test Ultra HDR decoder with image."""
    # TODO: fails on Apple ARM and AArch64, but not win-arm64
    data = readfile('rgba.uhdr')
    dtype = numpy.float16
    shape = (32, 31, 4)
    decoded: Any

    assert imagecodecs.ultrahdr_check(data)

    if output == 'new':
        decoded = imagecodecs.ultrahdr_decode(data)
    elif output == 'out':
        decoded = numpy.zeros(shape, dtype)
        imagecodecs.ultrahdr_decode(data, out=decoded)
    elif output == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * 2)
        decoded = imagecodecs.ultrahdr_decode(data, out=decoded)

    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert_allclose(decoded[25, 25, 1], 0.4668, atol=0.01)
    assert_allclose(decoded[-1, -1, -1], 1.0, atol=0.01)


@requires_data
@requires_codec('ultrahdr')
def test_ultrahdr() -> None:
    """Test Ultra HDR codec."""
    uhdr = readfile('rgba.uhdr')

    assert imagecodecs.ultrahdr_check(uhdr)
    f2 = imagecodecs.ultrahdr_decode(uhdr, dtype=numpy.float16)
    assert f2.dtype == numpy.float16
    assert f2.shape == (32, 31, 4)
    assert_allclose(f2[0, 0], [0.5405, 0.7485, 0.62, 1], atol=0.01)

    u1 = imagecodecs.ultrahdr_decode(uhdr, dtype=numpy.uint8)
    assert u1.dtype == numpy.uint8
    assert u1.shape == (32, 31, 4)
    # TODO: SDR is way too bright
    # assert_allclose(u1[0, 0], [128, 196, 160, 255])
    assert array_equal(u1[0, 0], [151, 175, 162, 255])

    u2 = imagecodecs.ultrahdr_decode(uhdr, dtype=numpy.uint16)
    assert u2.dtype == numpy.uint16
    assert u2.shape == (32, 31, 4)
    assert array_equal(u2[0, 0], [661, 718, 685, 3])

    u4 = imagecodecs.ultrahdr_decode(uhdr, dtype=numpy.uint32, transfer=1)
    assert u4.dtype == numpy.uint32
    assert u4.shape == (32, 31)
    assert u4[0, 0] == 3940235925  # 3894166016
    assert array_equal((u4 >> 10) & 1023, u2[..., 1])

    uhdr = imagecodecs.ultrahdr_encode(u4, level=100, transfer=1, gamut=1)

    assert imagecodecs.ultrahdr_check(uhdr)
    rgba = imagecodecs.ultrahdr_decode(uhdr, transfer=0)
    assert rgba.shape == (32, 31, 4)
    # TODO: values not identical
    # assert_allclose(rgba[0, 0], [0.4941, 0.7524, 0.6313, 1.0], atol=0.01)
    # assert_allclose(rgba[0, 0], [0.5244, 0.734, 0.5903, 1.0], atol=0.01)

    with pytest.raises(ValueError):
        # https://github.com/cgohlke/imagecodecs/issues/146
        imagecodecs.ultrahdr_decode(b'')


@requires_codec('ultrahdr')
@parametrize('deout', ['new', 'out', 'bytearray'])
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['rgba'])
def test_ultrahdr_roundtrip(itype: str, enout: str, deout: str) -> None:
    """Test Ultra HDR codec."""
    decode = imagecodecs.ultrahdr_decode
    encode = imagecodecs.ultrahdr_encode

    dtype = numpy.dtype(numpy.float16)
    data = image_data(itype, numpy.float32)
    data /= data.max()
    data[..., -1] = 1.0  # TODO: decode always return alpha=1.0?
    data = data.astype(dtype)
    shape = data.shape

    kwargs: dict[str, Any] = {'level': 100}
    encoded: Any = encode(data, **kwargs)
    decoded: Any

    assert imagecodecs.ultrahdr_check(encoded)

    if enout == 'new':
        pass
    elif enout == 'out':
        encoded = numpy.zeros(len(encoded), 'uint8')
        encode(data, out=encoded, **kwargs)
    elif enout == 'bytearray':
        encoded = bytearray(len(encoded))
        encode(data, out=encoded, **kwargs)

    kwargs = {'dtype': dtype}
    if deout == 'new':
        decoded = decode(encoded, **kwargs)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(encoded, out=decoded, **kwargs)
    elif deout == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * 2)
        decoded = decode(encoded, out=decoded, **kwargs)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    assert_allclose(data, decoded, atol=0.1)


@requires_codec('ultrahdr')
def test_ultrahdr_sdr() -> None:
    """Test Ultra HDR codec with explicit SDR companion image."""
    encode = imagecodecs.ultrahdr_encode
    decode = imagecodecs.ultrahdr_decode

    dtype = numpy.dtype(numpy.float16)
    hdr = image_data('rgba', numpy.float32)
    hdr /= hdr.max()
    hdr[..., -1] = 1.0
    hdr = hdr.astype(dtype)

    # build a simple SDR version
    sdr = numpy.clip(hdr.astype(numpy.float32), 0.0, 1.0)
    sdr = (sdr * 255).round().astype(numpy.uint8)

    encoded_auto = encode(hdr, level=100)
    encoded_sdr = encode(hdr, level=100, sdr=sdr)

    assert imagecodecs.ultrahdr_check(encoded_auto)
    assert imagecodecs.ultrahdr_check(encoded_sdr)

    decoded_auto = decode(encoded_auto, dtype=dtype)
    decoded_sdr = decode(encoded_sdr, dtype=dtype)

    assert decoded_auto.shape == hdr.shape
    assert decoded_sdr.shape == hdr.shape
    assert decoded_auto.dtype == dtype
    assert decoded_sdr.dtype == dtype
    assert_allclose(hdr, decoded_auto, atol=0.1)
    assert_allclose(hdr, decoded_sdr, atol=0.1)

    encoded_params = encode(
        hdr, level=100, gainmap_level=75, gainmap_gamma=1.0, multichannel=False
    )
    assert imagecodecs.ultrahdr_check(encoded_params)
    decoded_params = decode(encoded_params, dtype=dtype)
    assert decoded_params.shape == hdr.shape
    assert decoded_params.dtype == dtype
    assert_allclose(hdr, decoded_params, atol=0.1)


@requires_data
@requires_codec('ultrahdr')
@requires_codec('jpeg')
def test_ultrahdr_jpeg() -> None:
    """Test ULTRAHDR encode/decode roundtrip from JPEG components."""
    uhdr = readfile('rgba.uhdr')
    assert imagecodecs.ultrahdr_check(uhdr)

    base_jpeg, gainmap_jpeg, metadata = imagecodecs.ultrahdr_decode_jpeg(uhdr)
    assert isinstance(base_jpeg, bytes)
    assert isinstance(gainmap_jpeg, bytes)
    assert isinstance(metadata, dict)
    assert 'gainmap_gamma' in metadata
    assert 'boostmax' in metadata

    assert imagecodecs.jpeg_check(base_jpeg)
    img = imagecodecs.jpeg_decode(base_jpeg)
    assert img.shape == (32, 31, 3)
    assert img.dtype == numpy.uint8

    assert imagecodecs.jpeg_check(gainmap_jpeg)
    img = imagecodecs.jpeg_decode(gainmap_jpeg)
    assert img.shape == (32, 31, 3)
    assert img.dtype == numpy.uint8

    uhdr_merged = imagecodecs.ultrahdr_encode_jpeg(
        base_jpeg, gainmap_jpeg, **metadata
    )
    assert imagecodecs.ultrahdr_check(uhdr_merged)

    decoded_orig = imagecodecs.ultrahdr_decode(uhdr, dtype=numpy.float16)
    decoded_merged = imagecodecs.ultrahdr_decode(
        uhdr_merged, dtype=numpy.float16
    )

    assert_allclose(decoded_orig, decoded_merged, atol=0.001)


@requires_data
@requires_codec('ultrahdr')
def test_ultrahdr_info() -> None:
    """Test ultrahdr_info returns ultrahdr_decode shape, dtype, metadata."""
    CODEC = imagecodecs.ULTRAHDR.CODEC  # noqa: N806

    uhdr = readfile('rgba.uhdr')
    for dtype in ('float16', 'uint8', 'uint16', numpy.uint32):
        info = imagecodecs.ultrahdr_info(uhdr, dtype=dtype)
        decoded = imagecodecs.ultrahdr_decode(uhdr, dtype=dtype)
        assert info['_codec'] == 'ultrahdr'
        assert info['shape'] == decoded.shape
        assert info['dtype'] == decoded.dtype

    # gainmap metadata matches ultrahdr_decode_jpeg
    _, _, metadata = imagecodecs.ultrahdr_decode_jpeg(uhdr)
    info = imagecodecs.ultrahdr_info(uhdr)
    assert metadata.items() <= info.items()

    # encoder parameters are recovered
    data = image_data('rgba', numpy.float32)
    data /= data.max()
    data[..., -1] = 1.0
    data = data.astype(numpy.float16)
    encoded = imagecodecs.ultrahdr_encode(
        data, scale=2, nits=1000, gainmap_gamma=1.5
    )
    info = imagecodecs.ultrahdr_info(encoded)
    height, width = data.shape[:2]
    assert info['_codec'] == 'ultrahdr'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['codec'] == CODEC.JPEG
    assert info['scale'] == 2
    assert info['gainmap_shape'] == (height // 2, width // 2)
    assert_allclose(info['gainmap_gamma'], 1.5, rtol=1e-6)
    assert_allclose(info['nits'], 1000.0, rtol=1e-3)
    assert isinstance(info['boostmin'], float | tuple)
    assert isinstance(info['boostmax'], float | tuple)
    iccprofile = info['iccprofile']
    if iccprofile is not None:
        assert int.from_bytes(iccprofile[:4], 'big') == len(iccprofile)
        assert iccprofile[36:40] == b'acsp'


@requires_codec('sperr')
@parametrize('mode', ['bpp', 'psnr', 'pwe'])
@parametrize('deout', ['new', 'out'])
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['gray', 'stack'])
@parametrize('header', [True, False])
@parametrize('dtype', ['float32', 'float64'])
def test_sperr(
    *,
    dtype: DTypeLike,
    itype: str,
    enout: str,
    deout: str,
    mode: str,
    header: bool,
) -> None:
    """Test SPERR codec."""
    decode = imagecodecs.sperr_decode
    encode = imagecodecs.sperr_encode

    encoded: Any
    decoded: Any

    dtype = numpy.dtype(dtype)
    data = numpy.squeeze(image_data(itype, dtype))
    shape = data.shape

    if mode == 'bpp':
        level = 16.0
        atol = 1e-6
    elif mode == 'psnr':
        level = 100.0
        atol = 1e-4
    elif mode == 'pwe':
        level = 100.0
        atol = 0.5

    kwargs: dict[str, Any] = {'header': header, 'level': level, 'mode': mode}
    encoded = encode(data, **kwargs)
    encoded_len = len(encoded)

    assert imagecodecs.sperr_check(encoded) is None

    if enout == 'new':
        pass
    elif enout == 'out':
        encoded = numpy.zeros(encoded_len, 'uint8')
        encode(data, out=encoded, **kwargs)
        encoded = encoded[:encoded_len]
    elif enout == 'bytearray':
        encoded = bytearray(encoded_len)
        encode(data, out=encoded, **kwargs)

    assert len(encoded) == encoded_len

    if deout == 'new':
        kwargs = {} if header else {'shape': shape, 'dtype': dtype}
        decoded = decode(encoded, header=header, **kwargs)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(encoded, header=header, out=decoded)

    assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_codec('sperr')
def test_sperr_empty() -> None:
    """Test SPERR codec with empty input."""
    with pytest.raises(ValueError):
        imagecodecs.sperr_encode(
            numpy.empty((0, 0), numpy.float32), level=16, mode='bpp'
        )

    with pytest.raises(ValueError):
        imagecodecs.sperr_decode(b'')

    with pytest.raises(ValueError):
        imagecodecs.sperr_decode(
            b'', header=False, shape=(0, 0), dtype=numpy.float32
        )


@requires_codec('sperr')
@parametrize('chunked', [False, True])
@parametrize('itype', ['gray', 'stack'])
@parametrize('dtype', ['float32', 'float64'])
def test_sperr_info(*, dtype: DTypeLike, itype: str, chunked: bool) -> None:
    """Test sperr_info returns sperr_decode shape and dtype."""
    dtype = numpy.dtype(dtype)
    data = numpy.squeeze(image_data(itype, dtype))
    shape = data.shape
    chunks = None
    if data.ndim == 3:
        chunks = shape
        if chunked:
            chunks = (shape[0], shape[1] // 2, shape[2] // 2)
    elif chunked:
        pytest.skip('chunks not supported for 2D')

    encoded = imagecodecs.sperr_encode(
        data, level=16.0, mode='bpp', chunks=chunks
    )
    info = imagecodecs.sperr_info(encoded)
    assert info['_codec'] == 'sperr'
    assert info['shape'] == shape
    assert info['dtype'] == dtype
    assert info['chunks'] == chunks

    decoded = imagecodecs.sperr_decode(encoded)
    assert decoded.shape == info['shape']
    assert decoded.dtype == info['dtype']

    with pytest.raises(ValueError):
        imagecodecs.sperr_info(b'')


@parametrize(
    ('codec', 'dtype', 'shape', 'kwargs'),
    [
        ('rcomp', '>u2', (64,), {}),
        ('rcomp', '>u4', (64,), {}),
        ('pcodec', '>u2', (64,), {}),
        ('pcodec', '>f8', (64,), {}),
        ('sperr', '>f4', (16, 16), {'level': 16.0, 'mode': 'bpp'}),
        ('sperr', '>f8', (16, 16), {'level': 16.0, 'mode': 'bpp'}),
        ('sz3', '>f4', (16, 16), {}),
        ('sz3', '>f8', (16, 16), {}),
        ('lerc', '>f4', (16, 16), {}),
        ('ljpeg', '>u2', (16, 16), {}),
        ('rgbe', '>f4', (16, 16, 3), {}),
        ('ultrahdr', '>f2', (16, 16, 4), {}),
        ('zfp', '>f4', (16, 16), {}),
        ('png', '>u2', (16, 16), {}),
        ('jpegls', '>u2', (16, 16), {}),
        ('quantize', '>f4', (16, 16), {'mode': 'bitround', 'nsd': 8}),
    ],
)
def test_big_endian_input(
    codec: str, dtype: str, shape: tuple[int, ...], kwargs: dict[str, Any]
) -> None:
    """Test big-endian arrays encode like native arrays."""
    skip_codec_unavailable(codec)

    data_be = numpy.arange(numpy.prod(shape), dtype=dtype).reshape(shape)
    if dtype.startswith('>f'):
        data_be *= 1.234 / data_be.size
    data = data_be.astype(data_be.dtype.newbyteorder('='))

    encode_func = getattr(imagecodecs, f'{codec}_encode')
    assert bytes(encode_func(data_be, **kwargs)) == bytes(
        encode_func(data, **kwargs)
    )


@requires_codec('lerc')
@parametrize('version', [None])  # , 3
@parametrize('level', [None, 0.02])
@parametrize('planar', [None, True])
@parametrize('deout', ['new', 'out', 'bytearray'])
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['gray', 'rgb', 'rgba', 'channels', 'stack'])
@parametrize(
    'dtype', ['uint8', 'int8', 'uint16', 'int32', 'float32', 'float64']
)
def test_lerc(
    *,
    dtype: DTypeLike,
    itype: str,
    enout: str,
    deout: str,
    planar: bool | None,
    level: float | None,
    version: int | None,
) -> None:
    """Test LERC codec."""
    if version is not None and version < 4 and itype != 'gray':
        pytest.skip('xfail - lerc version does not support this case')
    decode = imagecodecs.lerc_decode
    encode = imagecodecs.lerc_encode
    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data(itype, dtype)
    shape = data.shape
    if level is not None and dtype.kind != 'f':
        level = level * 256

    kwargs: dict[str, Any] = {
        'level': level,
        'version': version,
        'planar': planar,
    }
    encoded: Any = encode(data, **kwargs)
    decoded: Any

    assert imagecodecs.lerc_check(encoded)

    if enout == 'new':
        pass
    elif enout == 'out':
        encoded = numpy.zeros(len(encoded), 'uint8')
        encode(data, out=encoded, **kwargs)
    elif enout == 'bytearray':
        encoded = bytearray(len(encoded))
        encode(data, out=encoded, **kwargs)

    if deout == 'new':
        decoded = decode(encoded)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        out = decoded if planar else numpy.squeeze(decoded)
        decode(encoded, out=out)
    elif deout == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * itemsize)
        decoded = decode(encoded, out=decoded)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    if itype == 'gray':
        decoded = decoded.reshape(shape)

    if level is None:
        level = 0.00001 if dtype.kind == 'f' else 0
    assert_allclose(data, decoded, atol=level, rtol=0)


@requires_data
@requires_codec('lerc')
@parametrize(
    'file',
    [
        'world.lerc1',
        'california_400_400_1_float.lerc2',
        'bluemarble_256_256_3_byte.lerc2',
        'zstd.lerc2',
    ],
)
def test_lerc_files(file: str) -> None:
    """Test LERC decoder with lerc testData files."""
    with open(datapath(f'lerc/{file}'), 'rb') as fh:
        encoded = fh.read()

    decoded = imagecodecs.lerc_decode(encoded, masks=False)
    decoded1, masks = imagecodecs.lerc_decode(encoded, masks=True)

    assert array_equal(decoded, decoded1)

    if file[:4] != 'zstd':
        assert masks is not None
        out = numpy.zeros_like(masks)
        decoded1, _ = imagecodecs.lerc_decode(encoded, masks=out)
        assert array_equal(decoded, decoded1)
        assert array_equal(masks, out)

    if file[:5] == 'world':
        assert masks is not None
        assert decoded.dtype == numpy.float32
        assert decoded.shape == (257, 257)
        assert int(decoded[146, 144]) == 1131
        assert masks.dtype == bool
        assert masks.shape == (257, 257)
        assert masks[146, 144] == bool(1)
    elif file[:4] == 'cali':
        assert masks is not None
        assert decoded.dtype == numpy.float32
        assert decoded.shape == (400, 400)
        assert int(decoded[200, 200]) == 1554
        assert masks.dtype == bool
        assert masks.shape == (400, 400)
        assert masks[200, 200] == bool(1)
    elif file[:4] == 'blue':
        assert masks is not None
        assert decoded.dtype == numpy.uint8
        assert decoded.shape == (3, 256, 256)
        assert tuple(decoded[:, 128, 128]) == (2, 5, 20)
        assert masks.dtype == bool
        assert masks.shape == (256, 256)
        assert masks[128, 128] == bool(1)
    elif file[:4] == 'zstd':
        assert decoded.dtype == numpy.uint8
        assert decoded.shape == (512, 512, 3)
        assert tuple(decoded[128, 128]) == (85, 89, 38)
        assert masks is None


@requires_codec('lerc')
@parametrize('compression', [None, 'zstd', 'deflate'])
def test_lerc_compression(
    compression: Literal['zstd', 'deflate'] | None,
) -> None:
    """Test LERC with compression."""
    data = image_data('rgb', numpy.uint16)
    compressionargs = {
        None: None,
        'zstd': {'level': 10},
        'deflate': {'level': 7},
    }[compression]
    compressed = imagecodecs.lerc_encode(
        data, compression=compression, compressionargs=compressionargs
    )
    decompressed = imagecodecs.lerc_decode(compressed)
    assert array_equal(data, decompressed)


@requires_codec('lerc')
def test_lerc_masks() -> None:
    """Test LERC codec with masks."""

    stack = image_data('stack', numpy.float32)
    masks = image_data('stack', bool)

    # 1 band, no mask
    data = stack[0]
    encoded = imagecodecs.lerc_encode(data)
    decoded, masks1 = imagecodecs.lerc_decode(encoded, masks=True)
    assert masks1 is None
    assert_allclose(data, decoded, atol=0.00001, rtol=0)

    # 1 band, 1 mask
    data = stack[0]
    encoded = imagecodecs.lerc_encode(data, masks=masks[0])
    decoded, masks1 = imagecodecs.lerc_decode(encoded, masks=True)
    assert masks1 is not None
    assert array_equal(masks[0], masks1)
    assert_allclose(data[masks1], decoded[masks1], atol=0.00001, rtol=0)

    # 3 bands, 1 mask
    data = stack[:3]
    encoded = imagecodecs.lerc_encode(data, masks=masks[0], planar=True)
    decoded, masks1 = imagecodecs.lerc_decode(encoded, masks=True)
    assert masks1 is not None
    assert array_equal(masks[0], masks1)
    assert_allclose(data[:, masks1], decoded[:, masks1], atol=0.00001, rtol=0)

    # 3 bands, 3 masks
    data = stack[:3]
    encoded = imagecodecs.lerc_encode(
        data,
        masks=masks[:3],
        planar=True,
    )
    decoded, masks1 = imagecodecs.lerc_decode(encoded, masks=True)
    assert masks1 is not None
    assert array_equal(masks[:3], masks1)
    assert_allclose(data[masks1], decoded[masks1], atol=0.00001, rtol=0)


@requires_codec('lerc')
@parametrize('compression', [None, 'zstd', 'deflate'])
@parametrize('planar', [False, True])
def test_lerc_info(
    *, planar: bool, compression: Literal['zstd', 'deflate'] | None
) -> None:
    """Test lerc_info returns lerc_decode shape and lerc_encode parameters."""
    data = image_data('rgb', numpy.float32)
    if planar:
        data = numpy.moveaxis(data, -1, 0).copy()
    masks = numpy.ones(
        data.shape[1:] if planar else data.shape[:2], numpy.bool_
    )
    masks[0, 0] = False
    encoded = imagecodecs.lerc_encode(
        data,
        0.01,
        masks=masks,
        planar=planar,
        compression=compression,
    )
    info = imagecodecs.lerc_info(encoded)
    assert info['_codec'] == 'lerc'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['planar'] == planar
    assert info['compression'] == compression
    assert info['masks'] == 1
    assert info['validpixels'] == masks.size - 1
    assert not info['nodata']
    assert 0.0 < info['level'] <= 0.01
    assert info['zmin'] <= info['zmax']

    decoded = imagecodecs.lerc_decode(encoded)
    assert decoded.shape == info['shape']
    assert decoded.dtype == info['dtype']

    with pytest.raises(imagecodecs.LercError):
        imagecodecs.lerc_info(b'not a lerc stream')

    # out
    out = numpy.zeros_like(masks)
    decoded, _ = imagecodecs.lerc_decode(encoded, masks=out)
    assert array_equal(masks, out)


@requires_codec('jpeg2k')
def test_jpeg2k_bitspersample() -> None:
    """Test JPEG 2000 bitspersample with int32/uint32 input."""
    # https://github.com/cgohlke/imagecodecs/issues/153
    data_u4 = RNG.integers(0, 4096, (32, 31), dtype=numpy.uint32)
    data_i4 = RNG.integers(-2048, 2048, (32, 31), dtype=numpy.int32)

    for data_ in (data_u4, data_i4):
        with pytest.raises(ValueError):
            imagecodecs.jpeg2k_encode(data_, bitspersample=12)
        with pytest.raises(ValueError):
            imagecodecs.jpeg2k_encode(
                data_, bitspersample=12, reversible=False
            )

    # uint16/int16 with bitspersample=12
    data_u2 = data_u4.astype(numpy.uint16)
    data_i2 = data_i4.astype(numpy.int16)
    for data, level, atol in [
        (data_u2, None, 1),
        (data_u2, 500, 2),
        (data_i2, None, 1),
        (data_i2, 500, 2),
    ]:
        encoded = imagecodecs.jpeg2k_encode(
            data, bitspersample=12, level=level
        )
        assert imagecodecs.jpeg2k_check(encoded) in {None, True}
        decoded = imagecodecs.jpeg2k_decode(encoded)
        assert decoded.dtype == data.dtype
        assert decoded.shape == data.shape
        assert_allclose(decoded, data, atol=atol, rtol=0)


@requires_codec('jpeg2k')
@parametrize('bitspersample', [12, 16])
def test_jpeg2k_low_psnr(bitspersample: int) -> None:
    """Test JPEG 2000 decoder with very low PSNR level."""
    # https://github.com/cgohlke/imagecodecs/issues/140
    # return  # TODO: this test is not stable
    data = RNG.integers(0, 2**bitspersample, (32, 32), dtype=numpy.uint16)
    encoded = imagecodecs.jpeg2k_encode(
        data,
        level=5,  # extremely low quality to collapse values toward midpoint
        colorspace='gray',
        mct=False,
        reversible=False,
        bitspersample=bitspersample,
    )
    assert imagecodecs.jpeg2k_check(encoded)
    decoded = imagecodecs.jpeg2k_decode(encoded)
    # very low quality should collapse many values toward midpoint
    midpoint = 2 ** (bitspersample - 1)
    tolerance = max(4, 2 ** (bitspersample - 3))
    assert (
        numpy.mean(numpy.abs(decoded.astype(numpy.int32) - midpoint))
        < tolerance
    )


@requires_data
@requires_codec('jpeg2k')
@parametrize('output', ['new', 'out', 'bytearray'])
def test_jpeg2k_int8_4bit(output: str) -> None:
    """Test JPEG 2000 decoder with int8, 4-bit image."""
    decode = imagecodecs.jpeg2k_decode
    data = readfile('int8_4bit.j2k')
    dtype = 'int8'
    shape = 256, 256

    assert imagecodecs.jpeg2k_check(data)

    if output == 'new':
        decoded = decode(data, verbose=2)
    elif output == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(data, out=decoded)
    elif output == 'bytearray':
        decoded_ba = bytearray(shape[0] * shape[1])
        decoded = decode(data, out=decoded_ba)  # type: ignore[arg-type]
        assert decoded_ba[0] == decoded[0, 0].astype(numpy.uint8)

    assert decoded.dtype == dtype
    assert decoded.shape == shape
    assert decoded[0, 0] == -6
    assert decoded[-1, -1] == 2


@requires_data
@requires_codec('jpeg2k')
def test_jpeg2k_ycbc() -> None:
    """Test JPEG 2000 decoder with subsampling."""
    decode = imagecodecs.jpeg2k_decode
    data = readfile('ycbc.j2k')

    assert imagecodecs.jpeg2k_check(data)

    decoded = decode(data, verbose=2)
    assert decoded.dtype == 'uint8'
    assert decoded.shape == (256, 256, 3)
    assert tuple(decoded[0, 0]) == (243, 243, 240)
    assert tuple(decoded[-1, -1]) == (0, 0, 0)

    decoded = decode(data, verbose=2, planar=True)
    assert decoded.dtype == 'uint8'
    assert decoded.shape == (3, 256, 256)
    assert tuple(decoded[:, 0, 0]) == (243, 243, 240)
    assert tuple(decoded[:, -1, -1]) == (0, 0, 0)


@requires_codec('jpeg2k')
@parametrize('codecformat', [0, 2])
def test_jpeg2k_codecformat(codecformat: int) -> None:
    """Test JPEG 2000 codecformats."""
    data = image_data('rgb', numpy.uint16)
    encoded = imagecodecs.jpeg2k_encode(
        data, codecformat=codecformat, verbose=2
    )
    assert imagecodecs.jpeg2k_check(encoded) in {None, True}
    decoded = imagecodecs.jpeg2k_decode(encoded, verbose=2)
    assert array_equal(data, decoded)


@requires_codec('jpeg2k')
@parametrize('numthreads', [1, 2])
def test_jpeg2k_numthreads(numthreads: int) -> None:
    """Test JPEG 2000 numthreads."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg2k_encode(data, numthreads=numthreads, verbose=2)
    assert imagecodecs.jpeg2k_check(encoded) in {None, True}
    decoded = imagecodecs.jpeg2k_decode(
        encoded, numthreads=numthreads, verbose=2
    )
    assert array_equal(data, decoded)


@requires_codec('jpeg2k')
@parametrize('reversible', [False, True])
def test_jpeg2k_reversible(*, reversible: bool) -> None:
    """Test JPEG 2000 reversible."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg2k_encode(
        data, level=50, reversible=reversible, verbose=2
    )
    assert imagecodecs.jpeg2k_check(encoded) in {None, True}
    decoded = imagecodecs.jpeg2k_decode(encoded, verbose=2)
    assert_allclose(data, decoded, atol=8)


@requires_codec('jpeg2k')
@parametrize('mct', [False, True])
def test_jpeg2k_mct(*, mct: bool) -> None:
    """Test JPEG 2000 mct."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg2k_encode(data, level=50, mct=mct, verbose=2)
    assert imagecodecs.jpeg2k_check(encoded) in {None, True}
    decoded = imagecodecs.jpeg2k_decode(encoded, verbose=2)
    assert_allclose(data, decoded, atol=8)


@requires_codec('jpeg2k')
@parametrize('dtype', ['uint8', 'int8', 'uint16', 'int16'])
def test_jpeg2k_mct_lossless(dtype: DTypeLike) -> None:
    """Test JPEG 2000 lossless RGB with worst-case wavelet input."""
    dtype = numpy.dtype(dtype)
    # signs of 5/3 low-pass filter coefficients maximize LL band
    sign = numpy.tile([1, 1, -1, 1], 16)
    positive = numpy.outer(sign, sign) > 0
    high = 2 ** (dtype.itemsize * 8) - 1
    data = numpy.stack([positive, ~positive, positive], axis=-1) * high
    if dtype.kind == 'i':
        data -= (high + 1) // 2
    data = data.astype(dtype)
    for resolutions in (1, 2, None):
        encoded = imagecodecs.jpeg2k_encode(
            data, colorspace='srgb', resolutions=resolutions
        )
        assert imagecodecs.jpeg2k_info(encoded)['mct']
        assert array_equal(imagecodecs.jpeg2k_decode(encoded), data)


@requires_codec('jpeg2k')
def test_jpeg2k_samples() -> None:
    """Test JPEG 2000 decoder with many samples."""
    data = image_data('channels', numpy.uint16)
    encoded = imagecodecs.jpeg2k_encode(data, verbose=2)
    assert imagecodecs.jpeg2k_check(encoded)
    decoded = imagecodecs.jpeg2k_decode(encoded, verbose=2)
    assert array_equal(data, decoded)

    data = numpy.moveaxis(data, -1, 0)
    encoded = imagecodecs.jpeg2k_encode(data, planar=True, verbose=2)
    decoded = imagecodecs.jpeg2k_decode(encoded, planar=True, verbose=2)
    assert array_equal(data, decoded)


@requires_codec('jpeg2k')
@parametrize(
    ('itype', 'dtype', 'kwargs', 'alpha'),
    [
        ('rgba', 'uint8', {}, 1),
        # OpenJPEG writes associated alpha as unassociated
        ('rgba', 'uint8', {'extrasample': 'assocalpha'}, 1),
        ('rgba', 'uint8', {'extrasample': 'unspecified'}, None),
        ('graya', 'uint8', {}, 1),
        ('graya', 'uint8', {'colorspace': 'gray'}, 1),
        (
            'rgba',
            'uint8',
            {'colorspace': 'gray', 'extrasample': 'unspecified'},
            None,
        ),
        ('rgba', 'int16', {'colorspace': 'srgb'}, 1),
        # signed RGB is not auto-detected: gray with 3 extra samples
        ('rgba', 'int16', {}, None),
    ],
)
def test_jpeg2k_extrasample(
    itype: str, dtype: DTypeLike, kwargs: dict[str, Any], alpha: int | None
) -> None:
    """Test JPEG 2000 alpha and extra samples."""
    data = image_data(itype, dtype)
    encoded = bytes(imagecodecs.jpeg2k_encode(data, verbose=2, **kwargs))
    assert imagecodecs.jpeg2k_check(encoded)

    # cdef box: N, then N entries of (channel, type, association)
    index = encoded.find(b'cdef')
    if alpha is None:
        assert index < 0
    else:
        assert index > 0
        samples = data.shape[-1]
        cdef = numpy.frombuffer(
            encoded, dtype='>u2', count=1 + 3 * samples, offset=index + 4
        )
        assert cdef[0] == samples
        assert tuple(cdef[-3:]) == (samples - 1, alpha, 0)

    decoded = imagecodecs.jpeg2k_decode(encoded, verbose=2)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert array_equal(data, decoded)


@requires_codec('jpeg2k')
def test_jpeg2k_realloc(caplog: pytest.LogCaptureFixture) -> None:
    """Test JPEG 2000 decoder with output larger than input."""
    # https://github.com/cgohlke/imagecodecs/issues/101
    data = RNG.integers(0, 255, (256, 256), numpy.uint8)
    encoded = imagecodecs.jpeg2k_encode(data, level=0, verbose=3)
    assert imagecodecs.jpeg2k_check(encoded)
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert array_equal(data, decoded)

    encoded2 = imagecodecs.jpeg2k_encode(
        data, level=0, out=len(encoded), verbose=3
    )
    assert encoded2 == encoded

    with pytest.raises(imagecodecs.Jpeg2kError):
        imagecodecs.jpeg2k_encode(
            data, level=0, out=len(encoded) - 1, verbose=3
        )
    assert 'Error on writing stream' in caplog.text


@requires_codec('jpeg2k')
def test_jpeg2k_trailing_bytes(caplog: pytest.LogCaptureFixture) -> None:
    """Test JPEG 2000 encoder is not leaving trailing bytes."""
    # https://github.com/cgohlke/imagecodecs/issues/104
    data = numpy.ones((146, 2960), dtype=numpy.uint16)
    jpeg2k = imagecodecs.jpeg2k_encode(data, level=0, verbose=3)
    assert len(jpeg2k) < 386
    for _ in range(10):
        encoded = bytes(imagecodecs.jpeg2k_encode(data, level=0, verbose=3))
        assert not encoded.endswith(b'\x00\x00\x00\x00')
        assert encoded == jpeg2k
        decoded = imagecodecs.jpeg2k_decode(encoded, verbose=3)
        assert 'stream error' not in caplog.text
        assert array_equal(decoded, data)


@requires_codec('jpeg2k')
def test_jpeg2k_info() -> None:
    """Test jpeg2k_info returns jpeg2k_encode parameters and decode shape."""
    JPEG2K = imagecodecs.JPEG2K  # noqa: N806
    data = image_data('rgba', numpy.uint16) // 16
    kwargs: dict[str, Any] = {
        'codecformat': JPEG2K.CODEC.JP2,
        'colorspace': JPEG2K.CLRSPC.SRGB,
        'bitspersample': 12,
        'resolutions': 2,
        'reversible': True,
        'mct': False,  # MCT applies to 3-sample RGB only
    }
    encoded = imagecodecs.jpeg2k_encode(data, level=0, **kwargs)
    info = imagecodecs.jpeg2k_info(encoded)
    assert info == {
        '_codec': 'jpeg2k',
        'shape': data.shape,
        'dtype': data.dtype,
        'tile': None,
        'layers': 1,
        'progression': 'LRCP',
        'subsampling': None,
        'iccprofile': None,
        **kwargs,
    }

    # re-encode with jpeg2k_info parameters
    params = {k: v for k, v in info.items() if k in kwargs}
    assert imagecodecs.jpeg2k_encode(data, level=0, **params) == encoded

    for planar, skipres in ((True, None), (False, 1)):
        info = imagecodecs.jpeg2k_info(encoded, planar=planar, skipres=skipres)
        decoded = imagecodecs.jpeg2k_decode(
            encoded, planar=planar, skipres=skipres
        )
        assert info['shape'] == decoded.shape
        assert info['dtype'] == decoded.dtype

    info = imagecodecs.jpeg2k_info(
        imagecodecs.jpeg2k_encode(data[..., 0], codecformat='j2k')
    )
    assert info['shape'] == data.shape[:2]
    assert info['codecformat'] == JPEG2K.CODEC.J2K

    with pytest.raises(imagecodecs.Jpeg2kError):
        imagecodecs.jpeg2k_info(b'not a jpeg2k stream')


@requires_codec('jpeg2k', 'cms')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('itype', ['gray', 'rgb'])
def test_jpeg2k_iccprofile(itype: str, dtype: str) -> None:
    """Test JPEG 2000 roundtrip with ICC profile."""
    data = image_data(itype, dtype).squeeze()
    iccprofile = imagecodecs.cms_profile('srgb' if itype == 'rgb' else 'sgray')
    encoded = imagecodecs.jpeg2k_encode(data, iccprofile=iccprofile)
    info = imagecodecs.jpeg2k_info(encoded)
    assert info['iccprofile'] == iccprofile
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert decoded.shape == info['shape'] == data.shape
    assert decoded.dtype == info['dtype'] == data.dtype
    assert array_equal(data, decoded)

    # sGray and sRGB profiles share the sRGB tone curve
    decoded = imagecodecs.jpeg2k_decode(encoded, applyicc=True)
    assert decoded.dtype == data.dtype
    if itype == 'gray':
        assert decoded.shape == (*data.shape, 3)
        for i in range(3):
            assert_allclose(data, decoded[..., i], atol=1, rtol=0)
    else:
        assert decoded.shape == data.shape
        assert_allclose(data, decoded, atol=1, rtol=0)

    encoded = imagecodecs.jpeg2k_encode(data, iccprofile=bytearray(iccprofile))
    assert imagecodecs.jpeg2k_info(encoded)['iccprofile'] == iccprofile

    with pytest.raises(ValueError):
        imagecodecs.jpeg2k_encode(
            data, codecformat='j2k', iccprofile=iccprofile
        )


@requires_codec('jpeg2k')
def test_jpeg2k_resolution() -> None:
    """Test JPEG 2000 codec resolution."""
    data = image_data('rgb', numpy.uint16)
    shape = data.shape

    encoded = imagecodecs.jpeg2k_encode(data, resolutions=5)
    decoded = imagecodecs.jpeg2k_decode(encoded, skipres=1)

    assert decoded.shape[0] == (shape[0] + 1) // 2
    assert decoded.shape[1] == (shape[1] + 1) // 2

    with pytest.raises(imagecodecs.Jpeg2kError):
        imagecodecs.jpeg2k_decode(encoded, skipres=10)


@requires_codec('jpeg2k')
@parametrize('signed', [False, True])
@parametrize('bitspersample', [None, 17, 22, 23, 24, 25])
@parametrize('colorspace', ['gray', 'srgb'])
def test_jpeg2k_precision(
    *, signed: bool, bitspersample: int | None, colorspace: str
) -> None:
    """Test JPEG 2000 lossless encoding of full range high precision data."""
    dtype = numpy.int32 if signed else numpy.uint32
    bits = 24 if bitspersample is None else bitspersample
    low = -(2 ** (bits - 1)) if signed else 0
    high = low + 2**bits - 1
    data = numpy.where(
        numpy.random.default_rng(42).integers(0, 2, (256, 256, 3)) > 0,
        high,
        low,
    ).astype(dtype)
    kwargs: dict[str, Any] = {
        'bitspersample': bitspersample,
        'colorspace': colorspace,
    }
    if colorspace == 'gray':
        kwargs['extrasample'] = 'unspecified'

    encoded = imagecodecs.jpeg2k_encode(data, **kwargs)
    info = imagecodecs.jpeg2k_info(encoded)
    assert info['bitspersample'] == bits
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert decoded.dtype == data.dtype
    assert array_equal(data, decoded)

    # irreversible transform must not overflow
    encoded = imagecodecs.jpeg2k_encode(data, reversible=False, **kwargs)
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert_allclose(data, decoded, atol=2 ** (bits - 10), rtol=0)

    for value in (high + 1, low - 1):
        if value < 0 and not signed:
            continue
        data[-1, -1, -1] = value
        with pytest.raises(ValueError):
            encoded = imagecodecs.jpeg2k_encode(data, **kwargs)
        # decoded = imagecodecs.jpeg2k_decode(encoded)
        # assert_allclose(data, decoded, atol=2 ** (bits - 10), rtol=0)


@requires_codec('jpeg2k')
def test_jpeg2k_out_of_range() -> None:
    """Test JPEG 2000 encoder rejects data exceeding bitspersample."""
    encode = imagecodecs.jpeg2k_encode
    data: NDArray[Any]
    for dtype, bitspersample, low, high in (
        ('uint8', 7, 0, 127),
        ('int8', 7, -64, 63),
        ('uint16', 12, 0, 4095),
        ('int16', 12, -2048, 2047),
    ):
        data = numpy.array([[low, high], [0, 1]], dtype)
        encoded = encode(data, bitspersample=bitspersample)
        assert array_equal(imagecodecs.jpeg2k_decode(encoded), data)
        for value in (low - 1, high + 1):
            if value < 0 and dtype[0] == 'u':
                continue
            data[1, 1] = value
            with pytest.raises(ValueError):
                encode(data, bitspersample=bitspersample)

    data = numpy.zeros((32, 32), numpy.uint32)
    with pytest.raises(ValueError):
        encode(data, bitspersample=26)
    data[0, 0] = 2**32 - 1
    with pytest.raises(ValueError):
        encode(data)


def jpeg2k_ycc(
    components: Sequence[NDArray[Any]],
    subsampling: Sequence[tuple[int, int]],
    size: tuple[int, int],
    offset: tuple[int, int],
) -> bytes:
    """Return J2K codestream of small, separately encoded components."""
    # with one resolution, a tile consists of one packet per component
    headers = b''
    packets = b''
    for component in components:
        encoded = bytes(
            imagecodecs.jpeg2k_encode(
                component, codecformat='j2k', resolutions=1
            )
        )
        headers = b''
        pos = 2
        while encoded[pos : pos + 2] != b'\xff\x90':  # SOT
            length = 2 + struct.unpack('>H', encoded[pos + 2 : pos + 4])[0]
            if encoded[pos : pos + 2] in {b'\xff\x52', b'\xff\x5c'}:
                headers += encoded[pos : pos + length]  # COD, QCD
            pos += length
        length = struct.unpack('>I', encoded[pos + 6 : pos + 10])[0]
        packets += encoded[pos + 14 : pos + length]
    bitdepth = components[0].itemsize * 8 - 1
    siz = struct.pack(
        '>HIIIIIIIIH',
        0,
        *(offset[1] + size[1], offset[0] + size[0]),
        *(offset[1], offset[0]),
        *(offset[1] + size[1], offset[0] + size[0]),
        *(0, 0),
        len(components),
    ) + b''.join(bytes((bitdepth, dx, dy)) for dy, dx in subsampling)
    return b''.join(
        (
            b'\xff\x4f\xff\x51',
            struct.pack('>H', len(siz) + 2),
            siz,
            headers,
            b'\xff\x90',
            struct.pack('>HHIBB', 10, 0, len(packets) + 14, 0, 1),
            b'\xff\x93',
            packets,
            b'\xff\xd9',
        )
    )


@requires_codec('jpeg2k')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('dy', [1, 2, 4])
@parametrize('dx', [1, 2, 4])
@parametrize('size', [(32, 32), (31, 29), (1, 1)])
@parametrize('offset', [(0, 0), (1, 3)])
def test_jpeg2k_subsampling(
    dtype: DTypeLike,
    dy: int,
    dx: int,
    size: tuple[int, int],
    offset: tuple[int, int],
) -> None:
    """Test JPEG 2000 decoder with chroma subsampling."""
    if (dy, dx) == (1, 1):
        pytest.skip('YCC is not detected without subsampling')
    dtype = numpy.dtype(dtype)
    height, width = size
    # chroma sample positions on reference grid
    y0, x0 = (offset[0] + dy - 1) // dy, (offset[1] + dx - 1) // dx
    y1 = (offset[0] + height + dy - 1) // dy
    x1 = (offset[1] + width + dx - 1) // dx
    if y1 <= y0 or x1 <= x0:
        pytest.skip('no chroma samples')
    rng = numpy.random.default_rng(42)
    high = 2 ** (dtype.itemsize * 8) - 1
    luma = rng.integers(0, high, size, dtype, endpoint=True)
    chroma = [
        rng.integers(0, high, (y1 - y0, x1 - x0), dtype, endpoint=True)
        for _ in range(2)
    ]
    subsampling = ((1, 1), (dy, dx), (dy, dx))
    encoded = jpeg2k_ycc([luma, *chroma], subsampling, size, offset)
    assert imagecodecs.jpeg2k_info(encoded)['subsampling'] == subsampling

    rows = (offset[0] + numpy.arange(height)) // dy - y0
    cols = (offset[1] + numpy.arange(width)) // dx - x0
    index = numpy.ix_(rows.clip(0), cols.clip(0))
    expected = numpy.stack([luma, *(c[index] for c in chroma)], axis=-1)
    decoded = imagecodecs.jpeg2k_decode(encoded, keepcolorspace=True)
    assert decoded.shape == (*size, 3)
    assert decoded.dtype == dtype
    assert array_equal(decoded, expected)

    y, cb, cr = numpy.moveaxis(expected.astype(numpy.float64), -1, 0)
    cb -= (high + 1) // 2
    cr -= (high + 1) // 2
    rgb = numpy.stack(
        [
            y + 1.402 * cr,
            y - 0.344136 * cb - 0.714136 * cr,
            y + 1.772 * cb,
        ],
        axis=-1,
    ).clip(0, high)
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert decoded.dtype == dtype
    # OpenJPEG uses truncated coefficients and results
    assert_allclose(decoded, rgb, atol=1.1 + high / 5000, rtol=0)


@requires_codec('jpeg2k')
@parametrize('dtype', ['uint8', 'int8', 'uint16', 'int16'])
@parametrize('subsampling', ['444', '422', '420', '411', '440', (4, 4)])
@parametrize('itype', ['rgb', 'rgba'])
@parametrize('planar', [False, True])
@parametrize('codecformat', ['jp2', 'j2k'])
@parametrize('size', [(32, 31), (29, 30), (1, 1)])
def test_jpeg2k_encode_subsampling(
    *,
    dtype: DTypeLike,
    subsampling: str | tuple[int, int],
    itype: str,
    planar: bool,
    codecformat: str,
    size: tuple[int, int],
) -> None:
    """Test JPEG 2000 lossless encoding with chroma subsampling."""
    height, width = size
    data = image_data(itype, dtype)[:height, :width]
    assert data.shape[:2] == size
    dx, dy = {
        '444': (1, 1),
        '422': (2, 1),
        '420': (2, 2),
        '411': (4, 1),
        '440': (1, 2),
        (4, 4): (4, 4),
    }[subsampling]

    expected = data.copy()
    for y in range(0, height, dy):
        for x in range(0, width, dx):
            block = data[y : y + dy, x : x + dx, 1:3].astype(numpy.float64)
            mean = block.mean(axis=(0, 1))
            # round half away from zero
            mean = numpy.copysign(numpy.floor(numpy.abs(mean) + 0.5), mean)
            expected[y : y + dy, x : x + dx, 1:3] = mean
    if planar:
        data = numpy.moveaxis(data, -1, 0)
        expected = numpy.moveaxis(expected, -1, 0)

    encoded = imagecodecs.jpeg2k_encode(
        data,
        colorspace='sycc',
        subsampling=subsampling,
        planar=planar,
        codecformat=codecformat,
    )
    info = imagecodecs.jpeg2k_info(encoded, planar=planar)
    assert info['shape'] == data.shape
    if dx == dy == 1:
        assert info['subsampling'] is None
    else:
        assert info['subsampling'][:3] == ((1, 1), (dy, dx), (dy, dx))
    decoded = imagecodecs.jpeg2k_decode(
        encoded, planar=planar, keepcolorspace=True
    )
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert array_equal(decoded, expected)


@requires_codec('jpeg2k')
def test_jpeg2k_encode_subsampling_lossy() -> None:
    """Test JPEG 2000 lossy encoding with chroma subsampling."""
    encode = imagecodecs.jpeg2k_encode
    # smooth image larger than precincts
    y, x = numpy.mgrid[:601, :703]
    data = numpy.stack(
        [
            numpy.sin(x / 50) * 100 + 128,
            numpy.cos(y / 60) * 100 + 128,
            numpy.sin((x + y) / 70) * 100 + 128,
        ],
        axis=-1,
    ).astype(numpy.uint8)
    kwargs: dict[str, Any] = {'colorspace': 'sycc', 'subsampling': '420'}
    options: list[dict[str, Any]] = [{'level': 60}, {'ratio': 20}]
    for lossy in options:
        encoded = encode(data, **kwargs, **lossy)
        decoded = imagecodecs.jpeg2k_decode(encoded, keepcolorspace=True)
        assert decoded.shape == data.shape
        assert_allclose(decoded, data, atol=12, rtol=0)
        decoded = imagecodecs.jpeg2k_decode(
            encoded, keepcolorspace=True, skipres=1
        )
        assert decoded.shape == (301, 352, 3)
        assert_allclose(decoded, data[::2, ::2], atol=16, rtol=0)

    for subsampling in ('123', (3, 1), (0, 1), (8, 1), (2, 2, 2)):
        with pytest.raises(ValueError):
            encode(data, colorspace='sycc', subsampling=subsampling)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        encode(data, subsampling='420')
    encode(data, subsampling='444')


@requires_codec('jpeg2k')
@parametrize('codecformat', ['jp2', 'j2k'])
@parametrize('itype', ['gray', 'rgb'])
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('reversible', [None, True])
def test_jpeg2k_ratio(
    *, codecformat: str, itype: str, dtype: str, reversible: bool | None
) -> None:
    """Test JPEG 2000 target compression ratio."""
    encode = imagecodecs.jpeg2k_encode
    samples = 1 if itype == 'gray' else 3
    data = numpy.random.default_rng(42).integers(
        0, 2 ** (8 * numpy.dtype(dtype).itemsize), (256, 256, samples), dtype
    )
    for ratio in (2, 10.0, 50):
        encoded = encode(
            data, ratio=ratio, codecformat=codecformat, reversible=reversible
        )
        size = data.nbytes / ratio
        # rate control truncates whole coding passes
        assert 0.75 * size < len(encoded) < 1.01 * size + 100
        info = imagecodecs.jpeg2k_info(encoded)
        assert info['reversible'] == bool(reversible)
        decoded = imagecodecs.jpeg2k_decode(encoded)
        assert decoded.shape == data.squeeze().shape
        assert decoded.dtype == data.dtype

    with pytest.raises(ValueError):
        encode(data, level=50, ratio=10)
    for ratio in (1, 0, -1, numpy.nan):
        with pytest.raises(ValueError):
            encode(data, ratio=ratio)


@requires_codec('jpeg2k')
def test_jpeg2k_keepcolorspace() -> None:
    """Test JPEG 2000 decoder keepcolorspace parameter."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.jpeg2k_encode(data, colorspace='sycc')
    decoded = imagecodecs.jpeg2k_decode(encoded, keepcolorspace=True)
    assert array_equal(data, decoded)
    decoded = imagecodecs.jpeg2k_decode(encoded)
    assert not array_equal(data, decoded)
    assert array_equal(
        imagecodecs.jpeg2k_decode(encoded, keepcolorspace=False), decoded
    )

    encoded = imagecodecs.jpeg2k_encode(data)
    decoded = imagecodecs.jpeg2k_decode(encoded, keepcolorspace=True)
    assert array_equal(data, decoded)

    with pytest.raises(ValueError):
        imagecodecs.jpeg2k_decode(encoded, keepcolorspace=True, applyicc=True)


@requires_codec('jpeg2k')
@parametrize('bitspersample', [None, True])
@parametrize('dtype', ['u1', 'u2', 'u4', 'i1', 'i2', 'i4'])
@parametrize('planar', [False, True])
def test_jpeg2k(
    *, dtype: DTypeLike, planar: bool, bitspersample: int | bool | None
) -> None:
    """Test JPEG 2000 codec."""
    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data('rgb', dtype)

    if bitspersample:
        if itemsize == 1:
            bitspersample = 7
            data //= 2
        elif itemsize == 2:
            bitspersample = 12
            if dtype != 'uint16':
                data //= 16
        elif itemsize == 4:
            bitspersample = 25  # max 25 bits
            data //= 128
    elif itemsize == 4:
        data //= 256  # default 24 bits

    if planar:
        data = numpy.moveaxis(data, -1, 0)

    encoded = imagecodecs.jpeg2k_encode(
        data, planar=planar, bitspersample=bitspersample, verbose=2
    )
    assert imagecodecs.jpeg2k_check(encoded) in {None, True}
    decoded = imagecodecs.jpeg2k_decode(encoded, planar=planar, verbose=2)
    assert array_equal(data, decoded)


@requires_codec('htj2k')
@parametrize('dtype', ['u1', 'u2', 'u4', 'i1', 'i2', 'i4', 'f4'])
@parametrize('planar', [False, True])
def test_htj2k_dtype(*, dtype: DTypeLike, planar: bool) -> None:
    """Test HTJ2K codec dtypes."""
    dtype = numpy.dtype(dtype)
    data = image_data('rgb', dtype)

    if planar:
        data = numpy.moveaxis(data, -1, 0)

    encoded = imagecodecs.htj2k_encode(data, planar=planar)
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded, planar=planar)
    assert array_equal(data, decoded)


@requires_codec('htj2k')
@parametrize('is_planar', [False, True])
@parametrize('to_planar', [False, True])
def test_htj2k_planar(*, is_planar: bool, to_planar: bool) -> None:
    """Test HTJ2K codec planar."""
    data = image_data('rgb', numpy.uint16)
    shape = data.shape
    if is_planar:
        data = numpy.moveaxis(data, -1, 0)

    encoded = imagecodecs.htj2k_encode(data, planar=is_planar, rgb=True)
    decoded = imagecodecs.htj2k_decode(encoded, planar=to_planar)

    if to_planar:
        assert decoded.shape == (3, shape[0], shape[1])
    else:
        assert decoded.shape == (shape[0], shape[1], 3)

    if to_planar != is_planar:
        if to_planar:
            decoded = numpy.moveaxis(decoded, 0, -1)
        else:
            decoded = numpy.moveaxis(decoded, -1, 0)
    assert array_equal(data, decoded)


@requires_codec('htj2k')
def test_htj2k_resolution() -> None:
    """Test HTJ2K codec resolution."""
    data = image_data('rgb', numpy.uint16)
    shape = data.shape

    encoded = imagecodecs.htj2k_encode(data, resolutions=5)
    decoded = imagecodecs.htj2k_decode(encoded, skipres=1)

    assert decoded.shape[0] == (shape[0] + 1) // 2
    assert decoded.shape[1] == (shape[1] + 1) // 2

    with pytest.raises(imagecodecs.Htj2kError):
        imagecodecs.htj2k_decode(encoded, skipres=10)


@requires_codec('htj2k')
def test_htj2k_reversible() -> None:
    """Test HTJ2K codec reversible."""
    data = image_data('rgb', numpy.uint16)

    encoded = imagecodecs.htj2k_encode(data, reversible=False)
    decoded = imagecodecs.htj2k_decode(encoded)
    with pytest.raises(AssertionError):
        assert array_equal(data, decoded)

    encoded = imagecodecs.htj2k_encode(data, level=0.01)
    decoded = imagecodecs.htj2k_decode(encoded)
    with pytest.raises(AssertionError):
        assert array_equal(data, decoded)

    encoded = imagecodecs.htj2k_encode(data, level=0.01, reversible=True)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert array_equal(data, decoded)


@requires_codec('htj2k')
def test_htj2k_tile() -> None:
    """Test HTJ2K codec tiling."""
    data = image_data('rgb', numpy.uint8)

    encoded = imagecodecs.htj2k_encode(
        data,
        level=0.0,
        tile=(16, 16),
        tlm=True,
        tilepart=(
            imagecodecs.HTJ2K.TILEPART.COMPONENTS
            | imagecodecs.HTJ2K.TILEPART.RESOLUTIONS
        ),
    )
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert array_equal(data, decoded)


@requires_codec('htj2k')
def test_htj2k_level() -> None:
    """Test HTJ2K codec level."""
    data = image_data('rgb', numpy.uint8)

    encoded = imagecodecs.htj2k_encode(data, level=0.0)  # lossless
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert array_equal(data, decoded)

    encoded = imagecodecs.htj2k_encode(data, level=0.01)  # qstep
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert_allclose(data, decoded, atol=6)

    encoded = imagecodecs.htj2k_encode(data, level=98)  # qfactor
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert_allclose(data, decoded, atol=6)


@requires_codec('htj2k')
def test_htj2k_info() -> None:
    """Test htj2k_info returns htj2k_encode parameters and decode shape."""
    data = image_data('rgb', numpy.uint16) // 16
    kwargs: dict[str, Any] = {
        'rgb': True,
        'planar': False,
        'bitspersample': 12,
        'tile': (data.shape[1] // 2, data.shape[0] // 2),
        'resolutions': 3,
        'reversible': True,
        'block_size': (32, 32),
        'prog_order': 'RPCL',
    }
    encoded = imagecodecs.htj2k_encode(data, **kwargs)
    info = imagecodecs.htj2k_info(encoded)
    assert info == {
        '_codec': 'htj2k',
        'shape': data.shape,
        'dtype': data.dtype,
        **kwargs,
    }

    # re-encode with htj2k_info parameters
    params = {k: v for k, v in info.items() if k in kwargs}
    assert imagecodecs.htj2k_encode(data, **params) == encoded

    for planar, skipres in ((True, None), (False, 1), (None, (2, 1))):
        info = imagecodecs.htj2k_info(encoded, planar=planar, skipres=skipres)
        decoded = imagecodecs.htj2k_decode(
            encoded, planar=planar, skipres=skipres
        )
        assert info['shape'] == decoded.shape
        assert info['dtype'] == decoded.dtype

    info = imagecodecs.htj2k_info(imagecodecs.htj2k_encode(data[..., 0]))
    assert info['shape'] == data.shape[:2]
    assert info['planar'] is None
    assert info['tile'] is None

    with pytest.raises(imagecodecs.Htj2kError):
        imagecodecs.htj2k_info(b'not a htj2k stream')


@requires_codec('htj2k')
@parametrize('planar', [False, True])
def test_htj2k_float32(*, planar: bool) -> None:
    """Test HTJ2K float32 lossless and lossy encode/decode."""
    dtype = numpy.float32
    data = image_data('rgb', dtype)
    if planar:
        data = numpy.moveaxis(data, -1, 0)

    # lossless: default reversible mode
    encoded = imagecodecs.htj2k_encode(data, planar=planar)
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded, planar=planar)
    assert decoded.dtype == dtype
    assert decoded.shape == data.shape
    assert array_equal(data, decoded)

    # lossy: irreversible with explicit quantization step
    encoded = imagecodecs.htj2k_encode(data, planar=planar, level=0.001)
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded, planar=planar)
    assert decoded.dtype == dtype
    assert decoded.shape == data.shape
    # lossy encoding treats float bits as integers; quantization error in
    # bit-pattern space maps to large errors in float value space
    with pytest.raises(AssertionError):
        assert array_equal(data, decoded)

    with pytest.raises(ValueError):
        imagecodecs.htj2k_encode(data.astype(numpy.float64))


@requires_codec('htj2k')
@parametrize('verbose', [0, 1])
@parallel_threads(1)
def test_htj2k_exception(
    capfd: pytest.CaptureFixture[str], verbose: int
) -> None:
    """Test HTJ2K codec error handling."""
    imagecodecs.htj2k_init(verbose=verbose)
    with pytest.raises(imagecodecs.Htj2kError):
        imagecodecs.htj2k_decode(b'')
    captured = capfd.readouterr()
    if verbose:
        assert 'error reading SIZ marker' in captured.err
    else:
        assert captured.err == ''
    imagecodecs.htj2k_init()


@requires_codec('htj2k')
@parametrize('dtype', ['u1', 'u2', 'u4'])
def test_htj2k_bitspersample(dtype: DTypeLike) -> None:
    """Test HTJ2K codec bitspersample."""
    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data('gray', dtype).squeeze()

    if itemsize == 1:
        bitspersample = 7
        data //= 2
    elif itemsize == 2:
        bitspersample = 12
        data //= 16
    else:
        bitspersample = 20
        data //= 4096

    encoded = imagecodecs.htj2k_encode(data, bitspersample=bitspersample)
    assert imagecodecs.htj2k_check(encoded)
    decoded = imagecodecs.htj2k_decode(encoded)
    assert decoded.dtype == dtype
    assert decoded.shape == data.shape
    assert array_equal(data, decoded)


@requires_codec('htj2k')
@parametrize('level', [None, 90])
@parametrize(
    ('dtype', 'bitspersample'),
    [('u1', 8), ('u2', 12), ('u2', 16), ('i1', 8), ('i2', 12), ('i2', 16)],
)
@parametrize(
    ('itype', 'is_planar', 'to_planar'),
    [
        ('gray', False, False),
        ('rgb', False, False),
        ('rgb', False, True),
        ('rgb', True, False),
        ('rgb', True, True),
    ],
)
def test_htj2k_clamp(
    *,
    itype: str,
    is_planar: bool,
    to_planar: bool,
    dtype: DTypeLike,
    bitspersample: int,
    level: int | None,
) -> None:
    """Test HTJ2K decoder clamps samples to range of bitspersample."""
    # https://github.com/cgohlke/imagecodecs/issues/171
    dtype = numpy.dtype(dtype)
    offset = 2 ** (bitspersample - 1) if dtype.kind == 'u' else 0
    vmin = offset - 2 ** (bitspersample - 1)
    vmax = offset + 2 ** (bitspersample - 1) - 1

    # samples at both limits cause overshoot
    data = image_data(itype, 'uint8').squeeze()
    data = numpy.where(data > numpy.median(data), vmax, vmin).astype(dtype)
    if is_planar:
        data = numpy.moveaxis(data, -1, 0)

    def decode(data: Any, bitspersample: int, **kwargs: Any) -> Any:
        encoded = imagecodecs.htj2k_encode(
            data,
            level=level,
            planar=is_planar,
            rgb=False,
            bitspersample=bitspersample,
        )
        return imagecodecs.htj2k_decode(encoded, planar=to_planar, **kwargs)

    if level is None:
        # reduced resolution of lossless image. int32 has headroom
        decoded = decode(data, bitspersample, skipres=1)
        expected = decode(data.astype('int32') - offset, 24, skipres=1)
        expected += offset
        assert expected.min() < vmin
        assert expected.max() > vmax
        assert decoded.dtype == dtype
        assert decoded.shape == expected.shape
        assert array_equal(decoded, expected.clip(vmin, vmax))
    else:
        decoded = decode(data, bitspersample)
        expected = data
        if is_planar and not to_planar:
            expected = numpy.moveaxis(data, 0, -1)
        elif to_planar and not is_planar:
            expected = numpy.moveaxis(data, -1, 0)
        assert decoded.dtype == dtype
        assert decoded.shape == expected.shape
        assert decoded.min() >= vmin
        assert decoded.max() <= vmax
        assert_allclose(
            decoded.astype('int32'),
            expected.astype('int32'),
            atol=2 ** (bitspersample - 2),
            rtol=0,
        )


@requires_codec('jpegxr')
@parametrize('level', [None, 90, 0.4])
@parametrize('deout', ['new', 'out', 'bytearray'])  # 'view',
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize(
    'itype',
    [
        'gray uint8',
        'gray uint16',
        'gray float16',
        'gray float32',
        'rgb uint8',
        'rgb uint16',
        'rgb float16',
        'rgb float32',
        'rgba uint8',
        'rgba uint16',
        'rgba float16',
        'rgba float32',
        'channels uint8',
        'channelsa uint8',
        'channels uint16',
        'channelsa uint16',
        'cmyk uint8',
        'cmyka uint8',
    ],
)
def test_jpegxr(
    itype: str, enout: str, deout: str, level: float | None
) -> None:
    """Test JPEG XR codec."""
    dtype: DTypeLike
    decode = imagecodecs.jpegxr_decode
    encode = imagecodecs.jpegxr_encode
    itype, dtype = itype.split()
    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data(itype, dtype)
    shape = data.shape

    kwargs: dict[str, Any] = {'level': level}
    if itype.startswith('cmyk'):
        kwargs['photometric'] = 'cmyk'
    if itype.endswith('a'):
        kwargs['hasalpha'] = True

    decoded: Any
    encoded: Any = encode(data, **kwargs)

    assert imagecodecs.jpegxr_check(encoded) in {None, True}

    if enout == 'new':
        pass
    elif enout == 'out':
        encoded = numpy.zeros(len(encoded), 'uint8')
        encode(data, out=encoded, **kwargs)
    elif enout == 'bytearray':
        encoded = bytearray(len(encoded))
        encode(data, out=encoded, **kwargs)

    if deout == 'new':
        decoded = decode(encoded)
    elif deout == 'out':
        decoded = numpy.zeros(shape, dtype)
        decode(encoded, out=numpy.squeeze(decoded))
    elif deout == 'view':
        temp = numpy.zeros((shape[0] + 5, shape[1] + 5, shape[2]), dtype)
        decoded = temp[2 : 2 + shape[0], 3 : 3 + shape[1], :]
        decode(encoded, out=numpy.squeeze(decoded))
    elif deout == 'bytearray':
        decoded = bytearray(shape[0] * shape[1] * shape[2] * itemsize)
        decoded = decode(encoded, out=decoded)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    if itype == 'gray':
        decoded = decoded.reshape(shape)

    if level is None:
        atol = 0.0001 if dtype.kind == 'f' else 1
    elif level == 90:
        if dtype.kind == 'f':
            atol = 0.005
        elif itype.startswith('cmyk') and dtype == numpy.dtype('uint8'):
            atol = 24  # OL_ONE reconstruction differs more for CMYK
        elif dtype == numpy.dtype('uint8'):
            atol = 8
        else:
            atol = 12
    else:
        atol = (
            0.1
            if dtype.kind == 'f'
            else 64 if dtype == numpy.dtype('uint8') else 700
        )
    assert_allclose(data, decoded, atol=atol, rtol=0)


@requires_codec('jpegxs')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('config', [None, 'p=MLS.12;nlx=2;nly=2'])
def test_jpegxs(dtype: DTypeLike, config: str | None) -> None:
    """Test JPEGXS codec."""
    bitspersample = 8 if dtype == 'uint8' else 12
    data = image_data('rgb', dtype).squeeze()
    encoded = imagecodecs.jpegxs_encode(
        data, config=config, bitspersample=bitspersample, verbose=2
    )
    assert imagecodecs.jpegxs_check(encoded)
    decoded = imagecodecs.jpegxs_decode(encoded)
    assert array_equal(data, decoded)


@requires_codec('jpegxs')
def test_jpegxs_fail() -> None:
    """Test JPEGXS codec with empty config fails."""
    data = image_data('rgb', numpy.uint8).squeeze()
    with pytest.raises(imagecodecs.JpegxsError):
        imagecodecs.jpegxs_encode(data, config='', verbose=2)
    # captured = capsys.readouterr()
    # assert 'Error: Image dimensions are not supported' in captured.out


@requires_codec('png')
def test_png_encode_fast() -> None:
    """Test PNG encoder with fast settings."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.png_encode(
        data,
        level=imagecodecs.PNG.COMPRESSION.SPEED,
        strategy=imagecodecs.PNG.STRATEGY.RLE,
        filter=imagecodecs.PNG.FILTER.SUB,
    )
    decoded = imagecodecs.png_decode(encoded)
    assert array_equal(data, decoded)

    info = imagecodecs.png_info(encoded)
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['bit_depth'] == 8
    assert info['bitspersample'] == 8
    assert info['interlace'] is False
    assert info['primaries'] is None
    assert info['transfer'] is None
    assert info['matrix'] is None
    assert info['fullrange'] is None
    assert info['iccprofile'] is None
    assert info['resolution'] is None
    assert info['resolutionunit'] is None


@requires_codec('apng')
def test_apng_encode_fast() -> None:
    """Test APNG encoder with fast settings."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.apng_encode(
        data,
        level=imagecodecs.APNG.COMPRESSION.SPEED,
        strategy=imagecodecs.APNG.STRATEGY.RLE,
        filter=imagecodecs.APNG.FILTER.SUB,
    )
    decoded = imagecodecs.apng_decode(encoded)
    assert array_equal(data, decoded)

    info = imagecodecs.apng_info(encoded)
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['bitspersample'] == 8
    assert info['primaries'] is None
    assert info['iccprofile'] is None
    assert info['resolution'] is None
    # single frame is written without acTL and fcTL chunks
    assert info['frames'] == 1
    assert info['delay'] is None
    assert info['num_plays'] is None
    assert info['first_frame_hidden'] is False


@requires_codec('png')
def test_png_encode_cicp() -> None:
    """Test PNG encoder with manual cicp settings."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.png_encode(
        data,
        level=5,
        primaries=imagecodecs.PNG.COLOR_PRIMARIES.BT2020,
        transfer=imagecodecs.PNG.TRANSFER_CHARACTERISTICS.HLG,
        matrix=imagecodecs.PNG.MATRIX_COEFFICIENTS.IDENTITY,
    )
    decoded = imagecodecs.png_decode(encoded)
    assert array_equal(decoded, data)

    info = imagecodecs.png_info(encoded)
    assert info['_codec'] == 'png'
    assert info['shape'] == data.shape
    assert info['photometric'] == 'rgb'
    assert info['color_type'] == imagecodecs.PNG.COLOR_TYPE.RGB
    assert info['primaries'] == imagecodecs.PNG.COLOR_PRIMARIES.BT2020
    assert info['transfer'] == imagecodecs.PNG.TRANSFER_CHARACTERISTICS.HLG
    assert info['matrix'] == imagecodecs.PNG.MATRIX_COEFFICIENTS.IDENTITY
    assert info['fullrange'] is True

    for matrix in (9, 100):
        with pytest.raises(ValueError):
            imagecodecs.png_encode(data, matrix=matrix)


@requires_codec('apng')
def test_apng_encode_cicp() -> None:
    """Test APNG encoder with manual cicp settings."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.apng_encode(
        data,
        level=5,
        primaries=imagecodecs.APNG.COLOR_PRIMARIES.BT2020,
        transfer=imagecodecs.APNG.TRANSFER_CHARACTERISTICS.HLG,
        matrix=imagecodecs.APNG.MATRIX_COEFFICIENTS.IDENTITY,
    )
    decoded = imagecodecs.apng_decode(encoded)
    assert array_equal(decoded, data)

    info = imagecodecs.apng_info(encoded)
    assert info['_codec'] == 'apng'
    assert info['shape'] == data.shape
    assert info['photometric'] == 'rgb'
    assert info['color_type'] == imagecodecs.APNG.COLOR_TYPE.RGB
    assert info['primaries'] == imagecodecs.APNG.COLOR_PRIMARIES.BT2020
    assert info['transfer'] == imagecodecs.APNG.TRANSFER_CHARACTERISTICS.HLG
    assert info['matrix'] == imagecodecs.APNG.MATRIX_COEFFICIENTS.IDENTITY
    assert info['fullrange'] is True

    for matrix in (9, 100):
        with pytest.raises(ValueError):
            imagecodecs.apng_encode(data, matrix=matrix)


@requires_codec('cms')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('itype', ['gray', 'rgb', 'rgba'])
@parametrize('codec', ['png', 'apng'])
def test_png_iccprofile(codec: str, itype: str, dtype: str) -> None:
    """Test PNG and APNG roundtrip with ICC profile."""
    skip_codec_unavailable(codec)
    encode = getattr(imagecodecs, f'{codec}_encode')
    decode = getattr(imagecodecs, f'{codec}_decode')
    info = getattr(imagecodecs, f'{codec}_info')
    data = image_data(itype, dtype).squeeze()
    iccprofile = imagecodecs.cms_profile(
        'sgray' if itype == 'gray' else 'srgb'
    )

    encoded = encode(data, iccprofile=iccprofile)
    assert info(encoded)['iccprofile'] == iccprofile
    decoded = decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert array_equal(data, decoded)

    encoded = encode(data, iccprofile=bytearray(iccprofile))
    assert info(encoded)['iccprofile'] == iccprofile

    encoded = encode(data)
    assert info(encoded)['iccprofile'] is None

    if itype == 'gray':
        # libpng drops RGB profile for grayscale PNG with warning
        encoded = encode(data, iccprofile=imagecodecs.cms_profile('srgb'))
        assert info(encoded)['iccprofile'] is None


@requires_codec('png')
def test_png_error() -> None:
    """Test PNG exceptions."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.png_encode(data)

    with pytest.raises(imagecodecs.PngError):
        imagecodecs.png_encode(data, out=bytearray(len(encoded) // 2))

    with pytest.raises(imagecodecs.PngError):
        imagecodecs.png_decode(encoded[: len(encoded) // 2])

    # missing or corrupt IEND chunk is ignored
    assert array_equal(imagecodecs.png_decode(encoded[:-12]), data)
    assert array_equal(imagecodecs.png_decode(encoded[:-1]), data)
    assert array_equal(
        imagecodecs.png_decode(bytes(encoded[:-4]) + b'\x00' * 4), data
    )


@requires_codec('apng')
def test_apng_error() -> None:
    """Test APNG exceptions."""
    data = image_data('rgb', numpy.uint8).squeeze()
    encoded = imagecodecs.apng_encode(data)

    with pytest.raises(imagecodecs.ApngError):
        imagecodecs.apng_encode(data, out=bytearray(len(encoded) // 2))

    with pytest.raises(imagecodecs.ApngError):
        imagecodecs.apng_decode(encoded[: len(encoded) // 2])

    # missing or corrupt IEND chunk is ignored
    assert array_equal(imagecodecs.apng_decode(encoded[:-12]), data)
    assert array_equal(imagecodecs.apng_decode(encoded[:-1]), data)
    assert array_equal(
        imagecodecs.apng_decode(bytes(encoded[:-4]) + b'\x00' * 4), data
    )


@requires_codec('apng')
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('samples', [1, 2, 3, 4])
def test_apng(samples: int, dtype: DTypeLike) -> None:
    """Test APNG codec."""
    shape = (9, 32, 31, samples) if samples > 1 else (9, 32, 31)
    data = RNG.integers(
        numpy.iinfo(dtype).max, size=9 * 32 * 31 * samples, dtype=dtype
    ).reshape(shape)
    encoded = imagecodecs.apng_encode(data, delay=100)
    decoded = imagecodecs.apng_decode(encoded)
    assert array_equal(data, decoded)

    info = imagecodecs.apng_info(encoded)
    assert info['shape'] == data.shape[1:]
    assert info['dtype'] == data.dtype
    assert info['photometric'] == ('gray' if samples <= 2 else 'rgb')
    assert info['bitspersample'] == data.itemsize * 8
    assert info['frames'] == 9
    assert info['delay'] == 100
    decoded = imagecodecs.apng_decode(encoded, index=0)
    assert array_equal(data[0], decoded)
    for index in (0, 5, 8):
        decoded = imagecodecs.apng_decode(encoded, index=index)
        assert array_equal(data[index], decoded)
    for index in (9, 29):
        with pytest.raises(IndexError):
            imagecodecs.apng_decode(encoded, index=index)
    if imagecodecs.PNG.available:
        assert array_equal(imagecodecs.png_decode(encoded), data[0])


@parametrize(
    'codec', ['jpeg', 'png', 'webp', 'jpegxl', 'jpeg2k', 'jpegxr', 'avif']
)
def test_image_strided(codec: str) -> None:
    """Test decoding into buffer with some dimensions of length 1."""
    # https://github.com/cgohlke/imagecodecs/issues/98
    data = image_data('rgb', numpy.uint8)
    out_shape = (1, data.shape[0], 1, data.shape[1], 1, data.shape[2], 1)
    out = numpy.empty(out_shape, data.dtype)
    skip_codec_unavailable(codec)
    encode = getattr(imagecodecs, f'{codec}_encode')
    decode = getattr(imagecodecs, f'{codec}_decode')
    encoded = encode(data)
    decoded = decode(encoded, out=out)
    assert decoded.shape == data.shape
    if codec != 'jpeg':
        assert array_equal(data, decoded)
        assert array_equal(data, out.squeeze())


@parametrize('codec', ['png', 'jpeg', 'jpegli', 'mozjpeg'])
def test_image_encode_strided(codec: str) -> None:
    """Test encoding arrays with leading length-1 axis or pixel strides."""
    skip_codec_unavailable(codec)
    encode = getattr(imagecodecs, f'{codec}_encode')
    data = image_data('rgb', numpy.uint8)

    assert encode(data[None]) == encode(data)

    strided = data[:, ::2]
    assert not strided.flags.c_contiguous
    assert encode(strided) == encode(numpy.ascontiguousarray(strided))


@requires_codec('spng')
@parametrize('itype', ['rgb', 'rgba', 'gray', 'graya'])
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize('level', [None, 5, -1])
def test_spng_encode(itype: str, dtype: DTypeLike, level: int | None) -> None:
    """Test SPNG encoder."""
    data = image_data(itype, numpy.dtype(dtype)).squeeze()
    encoded = imagecodecs.spng_encode(data, level=level)
    if imagecodecs.PNG.available:
        decoded = imagecodecs.png_decode(encoded)
        assert array_equal(data, decoded)
    decoded = imagecodecs.spng_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert array_equal(data, decoded)

    info = imagecodecs.spng_info(encoded)
    assert info == {
        '_codec': 'spng',
        'shape': data.shape,
        'dtype': data.dtype,
        'photometric': 'gray' if itype.startswith('gray') else 'rgb',
        'bitspersample': data.dtype.itemsize * 8,
        'bit_depth': data.dtype.itemsize * 8,
        'color_type': {
            'gray': imagecodecs.SPNG.COLOR_TYPE.GRAY,
            'graya': imagecodecs.SPNG.COLOR_TYPE.GRAY_ALPHA,
            'rgb': imagecodecs.SPNG.COLOR_TYPE.RGB,
            'rgba': imagecodecs.SPNG.COLOR_TYPE.RGB_ALPHA,
        }[itype],
        'interlace': False,
        'resolution': None,
        'resolutionunit': None,
        'iccprofile': None,
    }
    if imagecodecs.PNG.available:
        png_info = imagecodecs.png_info(encoded)
        for key in info.keys() - {'_codec'}:
            assert info[key] == png_info[key], key


@parametrize('data', [None, 'abc', b'', 1, (), (0,), (0, 0)])
@parametrize(
    'codec',
    [
        'apng',
        'avif',
        'b2nd',
        'bmp',
        'brunsli',
        'dds',
        'exr',
        'gif',
        'hcomp',
        'heif',
        'htj2k',
        'jpeg2k',
        'jpeg',
        'jpegli',
        'jpegls',
        'jpegxl',
        'jpegxr',
        'jpegxs',
        'lerc',
        'ljpeg',
        'meshopt',
        'mozjpeg',
        'pcodec',
        'pcx',
        'pixarlog',
        'plio',
        'png',
        'qoi',
        'rcomp',
        'rgbe',
        'sperr',
        'spng',
        'sz3',
        'tga',
        'tiff',
        'ultrahdr',
        'wavpack',
        'webp',
        'wic',
        'zfp',
    ],
)
def test_invalid_input_array(data: Any, codec: str) -> None:
    """Test various array codecs with empty/invalid input."""
    # https://github.com/cgohlke/imagecodecs/issues/151
    skip_codec_unavailable(codec)

    encode = getattr(imagecodecs, f'{codec}_encode')
    decode = getattr(imagecodecs, f'{codec}_decode')
    check = getattr(imagecodecs, f'{codec}_check')

    if isinstance(data, tuple):
        dtype = (
            numpy.float32 if codec in {'sperr', 'sz3', 'zfp'} else numpy.uint8
        )
        data = numpy.empty(data, dtype)

    if codec == 'sperr':
        encodeargs = {'level': 1.0, 'mode': imagecodecs.SPERR.MODE.PSNR}
    else:
        encodeargs = {}

    with pytest.raises(ValueError):
        encode(data, **encodeargs)

    with pytest.raises((ValueError, TypeError, RuntimeError)):
        decode(data)

    with contextlib.suppress(ValueError, TypeError):
        assert check(data) is False


@parametrize('data', [None, 'abc', 1, (), (0,)])
@parametrize(
    'codec',
    [
        'bitshuffle',
        'brotli',
        'blosc',
        'blosc2',
        'bz2',
        'chunked',
        'deflate',
        'gzip',
        'isal',
        'lz4',
        'lz4h5',
        'lz4f',
        'lzf',
        'lzfse',
        'lzham',
        'lzma',
        'lzw',
        'snappy',
        'szip',
        'zlib',
        'zlibng',
        'zopfli',
        'zstd',
        'zstd1',
    ],
)
def test_invalid_input_byte(data: Any, codec: str) -> None:
    """Test various byte codecs with empty/invalid input."""
    skip_codec_unavailable(codec)

    encode = getattr(imagecodecs, f'{codec}_encode')
    decode = getattr(imagecodecs, f'{codec}_decode')
    check = getattr(imagecodecs, f'{codec}_check')

    with pytest.raises((ValueError, TypeError)):
        encode(data)

    with pytest.raises((ValueError, TypeError)):
        decode(data)

    with contextlib.suppress(ValueError, TypeError):
        assert check(data) == (codec == 'bitshuffle')


@parametrize('level', [None, 5, -1])
@parametrize('deout', ['new', 'out', 'view', 'bytearray'])
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('itype', ['rgb', 'rgba', 'view', 'gray', 'graya'])
@parametrize('dtype', ['uint8', 'uint16'])
@parametrize(
    'codec',
    [
        'apng',
        'avif',
        'bmp',
        'brunsli',
        'exr',
        'gif',
        'heif',
        'htj2k',
        'jpeg_lossless',
        'jpeg2k',
        'jpeg',
        'jpegli',
        'jpegls',
        'jpegxl',
        'jpegxr',
        'jpegxs',
        'ljpeg',
        'mozjpeg',
        'pcx',
        'png',
        'qoi',
        'spng',
        'tga',
        'tiff',
        'webp',
        'wic',
    ],
)
def test_image_roundtrips(
    codec: str,
    dtype: DTypeLike,
    itype: str,
    enout: str,
    deout: str,
    level: float | None,
) -> None:
    """Test various image codecs."""
    encodeargs: dict[str, Any] = {}
    decodeargs: dict[str, Any] = {}
    skip_codec_unavailable('jpeg' if codec == 'jpeg_lossless' else codec)
    if codec == 'jpeg_lossless' and imagecodecs.JPEG.legacy:
        pytest.skip('LJPEG not supported')

    encode: Any
    decode: Any
    match codec:
        case 'apng':
            if deout == 'view':
                pytest.skip('xfail - apng does not support this case')
            decode = imagecodecs.apng_decode
            encode = imagecodecs.apng_encode
            check = imagecodecs.apng_check
        case 'avif':
            if deout == 'view':
                pytest.skip('xfail - avif does not support this case')
            decode = imagecodecs.avif_decode
            encode = imagecodecs.avif_encode
            check = imagecodecs.avif_check
            if dtype == 'uint16':
                encodeargs['bitspersample'] = 12
            if level:
                level += 95
            atol = 10
        case 'bmp':
            if itype == 'graya' or deout == 'view' or dtype != 'uint8':
                pytest.skip('xfail - bmp does not support this case')
            decode = imagecodecs.bmp_decode
            encode = imagecodecs.bmp_encode
            check = imagecodecs.bmp_check
            if level is not None:
                # duplicate test
                # pytest.skip(f'{codec} does not support level')
                level = None
        case 'brunsli':
            if (
                itype == 'graya'
                or deout == 'view'
                or dtype == 'uint16'
                or imagecodecs.JPEG.legacy
            ):
                pytest.skip('xfail - brunsli does not support this case')
            decode = imagecodecs.brunsli_decode
            encode = imagecodecs.brunsli_encode
            check = imagecodecs.brunsli_check
            atol = 24
            if level:
                level += 95
        case 'exr':
            if deout == 'view':
                pytest.skip('xfail - exr does not support this case')
            assert isinstance(dtype, str)
            dtype = {'uint8': 'float16', 'uint16': 'float32'}[dtype]
            check = imagecodecs.exr_check
            encode = imagecodecs.exr_encode
            decode = imagecodecs.exr_decode
            encodeargs = {'compression': 'zip'}
        case 'gif':
            if itype != 'gray' or deout == 'view' or dtype != 'uint8':
                pytest.skip('xfail - gif does not support this case')
            decode = imagecodecs.gif_decode
            encode = imagecodecs.gif_encode
            check = imagecodecs.gif_check
            decodeargs = {'asrgb': False}
            if level is not None:
                # duplicate test
                # pytest.skip(f'{codec} does not support level')
                level = None
        case 'heif':
            if (
                itype in {'gray', 'graya'}
                or deout == 'view'
                or dtype == 'uint16'
            ):
                pytest.skip('xfail - heif does not support this case')
            decode = imagecodecs.heif_decode
            encode = imagecodecs.heif_encode
            check = imagecodecs.heif_check
            atol = 10
            if level:
                level += 95
            if int(imagecodecs.heif_version().split('.')[1]) < 12:
                pytest.skip(
                    'xfail - libheif < 1.12 cannot encode small images'
                )
        case 'htj2k':
            if deout == 'view':
                pytest.skip('xfail - htj2k does not support this case')
            if level and level > 0:
                level = 0.0001
            check = imagecodecs.htj2k_check
            encode = imagecodecs.htj2k_encode
            decode = imagecodecs.htj2k_decode
            if itype == 'graya':
                decodeargs['planar'] = False
        case 'jpeg':
            if imagecodecs.JPEG.legacy and (
                dtype == 'uint16' or itype == 'rgba'
            ):
                pytest.skip('JPEG12 or RGBA not supported')
            if itype == 'graya' or deout == 'view':
                pytest.skip('xfail - jpeg does not support this case')
            decode = imagecodecs.jpeg_decode
            encode = imagecodecs.jpeg_encode
            check = imagecodecs.jpeg_check
            atol = 24 if dtype == 'uint8' else (24 * 16)
            if level:
                level += 95
        case 'jpeg_lossless':
            if itype == 'graya' or deout == 'view':
                pytest.skip('xfail - jpeg does not support this case')
            decode = imagecodecs.jpeg_decode
            encode = imagecodecs.jpeg_encode
            check = imagecodecs.jpeg_check
            if level is not None:
                # duplicate test
                # pytest.skip(f'{codec} does not support level')
                level = None
            encodeargs['bitspersample'] = 12 if dtype == 'uint16' else 8
            encodeargs['lossless'] = True
        case 'jpeg2k':
            if deout == 'view':
                pytest.skip('xfail - jpeg2k does not support this case')
            if level and level > 0:
                level = 100 - level  # psnr
            check = imagecodecs.jpeg2k_check
            encode = imagecodecs.jpeg2k_encode
            decode = imagecodecs.jpeg2k_decode
            # enable verbose mode for rare failures
            encodeargs['verbose'] = 3
            decodeargs['verbose'] = 3
        case 'jpegli':
            if itype == 'graya' or deout == 'view':
                pytest.skip('xfail - jpegli does not support this case')
            decode = imagecodecs.jpegli_decode
            encode = imagecodecs.jpegli_encode
            check = imagecodecs.jpegli_check
            decodeargs['dtype'] = dtype
            atol = 24 if dtype == 'uint8' else (24 * 257)
            if level:
                level += 95
        case 'jpegls':
            if itype == 'graya' or deout == 'view':
                pytest.skip('xfail - jpegls does not support this case')
            decode = imagecodecs.jpegls_decode
            encode = imagecodecs.jpegls_encode
            check = imagecodecs.jpegls_check
        case 'jpegxl':
            if deout == 'view':
                pytest.skip('xfail - jpegxl does not support this case')
            if level:
                level += 95
            decode = imagecodecs.jpegxl_decode
            encode = imagecodecs.jpegxl_encode
            check = imagecodecs.jpegxl_check
        case 'jpegxr':
            if itype == 'graya' or deout == 'view':
                pytest.skip('xfail - jpegxr does not support this case')
            decode = imagecodecs.jpegxr_decode
            encode = imagecodecs.jpegxr_encode
            check = imagecodecs.jpegxr_check
            atol = 10
            if level:
                level = (level + 95) / 100
        case 'jpegxs':
            if itype in {'rgba', 'gray', 'graya'} or deout == 'view':
                pytest.skip('xfail - jpegxs does not support this case')
            level = None
            decode = imagecodecs.jpegxs_decode
            encode = imagecodecs.jpegxs_encode
            check = imagecodecs.jpegxs_check
            if dtype == 'uint16':
                encodeargs['bitspersample'] = 12
        case 'ljpeg':
            if itype in {'rgb', 'rgba', 'view', 'graya'} or deout == 'view':
                pytest.skip('xfail - ljpeg does not support this case')
            decode = imagecodecs.ljpeg_decode
            encode = imagecodecs.ljpeg_encode
            check = imagecodecs.ljpeg_check
            if level is not None:
                # duplicate test
                # pytest.skip(f'{codec} does not support level')
                level = None
            if dtype == 'uint16':
                encodeargs['bitspersample'] = 12
        case 'mozjpeg':
            if itype == 'graya' or deout == 'view' or dtype == 'uint16':
                pytest.skip('xfail - mozjpeg does not support this case')
            decode = imagecodecs.mozjpeg_decode
            encode = imagecodecs.mozjpeg_encode
            check = imagecodecs.mozjpeg_check
            atol = 24
            if level:
                level += 95
        case 'pcx':
            if itype == 'graya' or deout == 'view' or dtype != 'uint8':
                pytest.skip('xfail - pcx does not support this case')
            decode = imagecodecs.pcx_decode
            encode = imagecodecs.pcx_encode
            check = imagecodecs.pcx_check
            if level is not None:
                level = None
        case 'png':
            decode = imagecodecs.png_decode
            encode = imagecodecs.png_encode
            check = imagecodecs.png_check
        case 'qoi':
            decode = imagecodecs.qoi_decode
            encode = imagecodecs.qoi_encode
            check = imagecodecs.qoi_check
            encodeargs['colorspace'] = 'srgb'
            level = None
            if (
                itype in {'gray', 'graya'}
                or deout == 'view'
                or dtype == 'uint16'
            ):
                pytest.skip('xfail - qoi does not support this case')
        case 'spng':
            if deout == 'view':
                pytest.skip('xfail - spng does not support this case')
            decode = imagecodecs.spng_decode
            encode = imagecodecs.spng_encode
            check = imagecodecs.spng_check
        case 'tga':
            if deout == 'view' or dtype != 'uint8':
                pytest.skip('xfail - tga does not support this case')
            decode = imagecodecs.tga_decode
            encode = imagecodecs.tga_encode
            check = imagecodecs.tga_check
            encodeargs['rle'] = True
            if level is not None:
                level = None
        case 'tiff':
            if itype in {'rgba', 'graya'} or deout == 'view':
                pytest.skip('xfail - tiff does not support this case')
            encode = imagecodecs.tiff_encode
            decode = imagecodecs.tiff_decode
            check = imagecodecs.tiff_check
            decodeargs['index'] = None
        case 'webp':
            decode = imagecodecs.webp_decode
            encode = imagecodecs.webp_encode
            check = imagecodecs.webp_check
            if dtype != 'uint8' or itype.startswith('gray'):
                pytest.skip('xfail - webp does not support this case')
            if itype == 'rgba':
                decodeargs['hasalpha'] = True
            if level:
                level += 95
        case 'wic':
            if (
                itype == 'graya'
                or enout in {'out', 'bytearray'}
                or deout == 'view'
                or (level is not None and level < 0)
            ):
                pytest.skip('xfail - wic does not support this case')
            encode = imagecodecs.wic_encode
            decode = imagecodecs.wic_decode
            check = imagecodecs.wic_check
        case _:
            raise ValueError(codec)

    dtype = numpy.dtype(dtype)
    itemsize = dtype.itemsize
    data = image_data(itype, dtype)
    shape = data.shape
    if level is not None:
        encodeargs['level'] = level

    match enout:
        case 'new':
            encoded = encode(data, **encodeargs)
        case 'out':
            encoded = numpy.zeros(1048576, 'uint8')
            ret = encode(data, out=encoded, **encodeargs)
            if codec == 'brunsli':
                # Brunsli decoder doesn't like extra bytes
                encoded = encoded[: len(ret)]
        case 'bytearray':
            encoded = bytearray(1048576)
            ret = encode(data, out=encoded, **encodeargs)
            if codec == 'brunsli':
                # Brunsli decoder doesn't like extra bytes
                encoded = encoded[: len(ret)]

    if enout != 'out':
        assert check(encoded) in {None, True}

    match deout:
        case 'new':
            decoded = decode(encoded, **decodeargs)
        case 'out':
            decoded = numpy.zeros(shape, dtype)
            decode(encoded, out=numpy.squeeze(decoded), **decodeargs)
        case 'view':
            temp = numpy.zeros((shape[0] + 5, shape[1] + 5, shape[2]), dtype)
            decoded = temp[2 : 2 + shape[0], 3 : 3 + shape[1], :]
            decode(encoded, out=numpy.squeeze(decoded), **decodeargs)
        case 'bytearray':
            decoded = bytearray(shape[0] * shape[1] * shape[2] * itemsize)
            decoded = decode(encoded, out=decoded, **decodeargs)
            decoded = numpy.asarray(decoded, dtype=dtype).reshape(shape)

    if itype == 'gray':
        decoded = decoded.reshape(shape)

    match codec:
        case 'webp' if level is not None:  # or itype == 'rgba'
            assert_allclose(data, decoded, atol=32)
        case 'jpeg' | 'jpegli' | 'jpegxr' | 'brunsli' | 'mozjpeg' | 'heif':
            assert_allclose(data, decoded, atol=atol)
        case 'jpegls' if level == 5:
            assert_allclose(data, decoded, atol=6)
        case 'jpeg2k' if level == 95:
            assert_allclose(data, decoded, atol=7)
        case 'htj2k' if level is not None and level > 0:
            assert_allclose(data, decoded, atol=16)
        case 'jpegxl' if level is not None:
            atol = 256 if dtype.itemsize > 1 else 8
            if level < 100:
                atol *= 4
            assert_allclose(data, decoded, atol=atol)
        case 'avif' if level == 94:
            atol = 70 if dtype.itemsize > 1 else 8
            assert_allclose(data, decoded, atol=atol)
        case _:
            assert array_equal(data, decoded)


@requires_codec('tga')
@parametrize('rle', [False, True])
@parametrize('itype', ['gray', 'graya', 'rgb', 'rgba'])
def test_tga_roundtrips(*, itype: str, rle: bool) -> None:
    """Test TGA codec RLE roundtrip."""
    dtype = numpy.dtype('uint8')
    data = numpy.squeeze(image_data(itype, dtype))
    encoded = imagecodecs.tga_encode(data, rle=rle)
    assert imagecodecs.tga_check(encoded) is True
    decoded = imagecodecs.tga_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == dtype
    assert array_equal(data, decoded)
    info = imagecodecs.tga_info(encoded)
    assert info['_codec'] == 'tga'
    assert info['shape'] == data.shape
    assert info['rle'] == rle
    assert info['version'] == 2
    # exactly sized output buffer
    encoded2 = imagecodecs.tga_encode(data, rle=rle, out=len(encoded))
    assert encoded2 == encoded


@requires_codec('pcx')
@parametrize('itype', ['gray', 'rgba'])
def test_pcx_roundtrips(itype: str) -> None:
    """Test PCX codec multi-frame DCX roundtrip."""
    dtype = numpy.dtype('uint8')
    data = numpy.squeeze(image_data(itype, dtype))
    nframes = 3
    frames = numpy.stack([data] * nframes)
    encoded = imagecodecs.pcx_encode(frames)
    assert imagecodecs.pcx_check(encoded) is True
    decoded = imagecodecs.pcx_decode(encoded)
    info = imagecodecs.pcx_info(encoded)
    assert info['_codec'] == 'pcx'
    assert info['shape'] == decoded.shape
    assert info['dtype'] == decoded.dtype
    assert decoded.shape == frames.shape
    assert decoded.dtype == dtype
    assert array_equal(frames, decoded)
    # test single page indexing
    for i in range(nframes):
        page = imagecodecs.pcx_decode(encoded, index=i)
        assert page.shape == data.shape
        assert array_equal(data, page)
    for index in (nframes, nframes + 20, -1):
        with pytest.raises(IndexError):
            imagecodecs.pcx_decode(encoded, index=index)
    single = imagecodecs.pcx_encode(data)
    assert array_equal(imagecodecs.pcx_decode(single, index=0), data)
    for index in (1, -1):
        with pytest.raises(IndexError):
            imagecodecs.pcx_decode(single, index=index)


@requires_codec('wic')
def test_wic_index() -> None:
    """Test WIC decode with out-of-range index."""
    data = image_data('rgb', numpy.uint8)
    encoded = imagecodecs.wic_encode(data, format='png')
    assert array_equal(imagecodecs.wic_decode(encoded, index=0), data)
    info = imagecodecs.wic_info(encoded)
    assert info['_codec'] == 'wic'
    assert info['format'] == 'png'
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert info['frames'] == 1
    assert info['bitspersample'] == 8
    for index in (1, 21, -1):
        with pytest.raises(IndexError):
            imagecodecs.wic_decode(encoded, index=index)


@requires_codec('gif')
@parametrize('deout', ['new', 'out', 'bytearray'])  # 'view'
@parametrize('enout', ['new', 'out', 'bytearray'])
@parametrize('frames', [False, True])
@parametrize('index', [None, 0])
def test_gif_roundtrips(
    *, index: int | None, frames: bool, enout: str, deout: str
) -> None:
    """Test GIF codec."""
    decode = imagecodecs.gif_decode
    encode = imagecodecs.gif_encode

    encoded: Any
    decoded: Any

    dtype = numpy.dtype('uint8')
    data = numpy.squeeze(image_data('gray', dtype, frames=frames))
    nframes = data.shape[0] if frames else 1
    info_shape = (*data.shape, 3)
    if index == 0 and frames:
        shaped = (*data.shape[1:], 3)
    else:
        shaped = (*data.shape, 3)
    sized = data.size * 3

    if enout == 'new':
        encoded = encode(data)
    elif enout == 'out':
        encoded = numpy.zeros(2 * data.size, 'uint8')
        encode(data, out=encoded)
    elif enout == 'bytearray':
        encoded = bytearray(2 * data.size)
        encode(data, out=encoded)

    assert imagecodecs.gif_check(encoded)

    if deout == 'new':
        decoded = decode(encoded, index=index)
    elif deout == 'out':
        decoded = numpy.zeros(shaped, dtype)
        decode(encoded, index=index, out=numpy.squeeze(decoded))
    elif deout == 'bytearray':
        decoded = bytearray(sized)
        decoded = decode(encoded, index=index, out=decoded)
        decoded = numpy.asarray(decoded, dtype=dtype).reshape(shaped)

    if index == 0 and frames:
        data = data[index]
    assert array_equal(data, decoded[..., 1])

    info = imagecodecs.gif_info(encoded)
    assert info['_codec'] == 'gif'
    assert info['shape'] == info_shape
    assert info['dtype'] == decoded.dtype
    assert info['frames'] == nframes


@requires_codec('gif')
def test_gif_index() -> None:
    """Test GIF decode with frame index."""
    data = numpy.squeeze(image_data('gray', numpy.uint8, frames=True))
    nframes = data.shape[0]
    encoded = imagecodecs.gif_encode(data)
    for index in range(nframes):
        decoded = imagecodecs.gif_decode(encoded, index=index)
        assert decoded.shape == (*data.shape[1:], 3)
        assert array_equal(decoded[..., 1], data[index])
    for index in (nframes, nframes + 20):
        with pytest.raises(IndexError):
            imagecodecs.gif_decode(encoded, index=index)


@requires_data
@requires_codec('png')
def test_png_rgba_palette() -> None:
    """Test decoding indexed PNG with transparency."""
    png = readfile('rgba.u1.pal.png')
    image = imagecodecs.png_decode(png)
    assert tuple(image[6, 15]) == (255, 255, 255, 0)
    assert tuple(image[6, 16]) == (141, 37, 52, 255)

    info = imagecodecs.png_info(png)
    assert info['shape'] == image.shape
    assert info['color_type'] == imagecodecs.PNG.COLOR_TYPE.PALETTE
    assert info['photometric'] == 'rgb'
    assert info['bitspersample'] == 8

    if imagecodecs.APNG.available:
        image = imagecodecs.apng_decode(png)
        assert tuple(image[6, 15]) == (255, 255, 255, 0)
        assert tuple(image[6, 16]) == (141, 37, 52, 255)

        info = imagecodecs.apng_info(png)
        assert info['shape'] == image.shape
        assert info['color_type'] == imagecodecs.APNG.COLOR_TYPE.PALETTE
        assert info['photometric'] == 'rgb'


@requires_data
@requires_codec('tiff')
@skipif(tifffile is None, reason='tifffile missing')
@parametrize('asrgb', [False, True])
@parametrize('name', [f.stem for f in dataglob('tiff/*.tif')])
def test_tiff_decode_files(*, name: str, asrgb: bool) -> None:
    """Test TIFF decode with existing files against tifffile."""
    assert tifffile is not None
    decode = imagecodecs.tiff_decode
    if (
        'depth' in name
        or 'png' in name
        or 'jpeg2000' in name
        or 'jpegxl' in name
        or 'jpegxr' in name
    ):
        pytest.skip('xfail - not supported by libtiff or tiff_decode')

    filename = DATA_PATH / f'tiff/{name}.tif'
    with open(filename, 'rb') as fh:
        encoded = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    assert imagecodecs.tiff_check(encoded)

    if asrgb:
        if (
            'b1' in name
            or 'u1' in name
            or 'u2' in name
            or 'i1' in name
            or 'i2' in name
        ):
            decoded = decode(encoded, index=0, asrgb=True, verbose=1)
            assert decoded.dtype.char in 'BH'
            assert decoded.ndim == 3
            assert decoded.shape[-1] in {3, 4}
        else:
            with pytest.raises(imagecodecs.TiffError):
                decoded = decode(encoded, index=0, asrgb=True, verbose=1)
        return

    assert tifffile is not None
    if not imagecodecs.JPEG.all_precisions and 'jpeg' in name and 'u2' in name:
        with pytest.raises(ValueError):
            data = tifffile.imread(filename)
    else:
        data = tifffile.imread(filename)
        decoded = decode(encoded, index=None, verbose=1)
        assert array_equal(data, decoded)


@requires_data
@requires_codec('tiff')
@skipif(tifffile is None, reason='tifffile missing')
@parametrize('index', [0, 3, 10, 1048576, None, list, slice])
def test_tiff_decode_index(index: Any) -> None:
    """Test TIFF decoder index arguments."""
    assert tifffile is not None
    filename = DATA_PATH / 'tiff/gray.series.u1.tif'
    with open(filename, 'rb') as fh:
        encoded = fh.read()
    if index in {10, 1048576}:
        with pytest.raises((IndexError, OverflowError)):
            decoded = imagecodecs.tiff_decode(encoded, index=index)
    elif index is list:
        data = tifffile.imread(filename, series=1)
        decoded = imagecodecs.tiff_decode(encoded, index=[1, 3, 5, 7])
        assert array_equal(data, decoded)
    elif index is slice:
        for idx in (slice(None), slice(1, None, None), slice(1, 3, None)):
            with pytest.raises((IndexError, ValueError)):
                decoded = imagecodecs.tiff_decode(encoded, index=idx)
        data = tifffile.imread(filename, series=1)
        for idx in (slice(1, None, 2), slice(1, 8, 2)):
            decoded = imagecodecs.tiff_decode(encoded, index=idx)
            assert array_equal(data, decoded)
    elif index is None:
        data = tifffile.imread(filename)
        decoded = imagecodecs.tiff_decode(encoded, index=None)
        assert array_equal(data, decoded)
    else:
        data = tifffile.imread(filename, key=index)
        decoded = imagecodecs.tiff_decode(encoded, index=index)
        assert array_equal(data, decoded)


@requires_data
@requires_codec('tiff')
@skipif(tifffile is None, reason='tifffile missing')
def test_tiff_decode_asrgb() -> None:
    """Test TIFF decoder asrgb arguments."""
    assert tifffile is not None
    filename = DATA_PATH / 'tiff/gray.series.u1.tif'
    with open(filename, 'rb') as fh:
        encoded = fh.read()

    data = tifffile.imread(filename, series=0)
    decoded = imagecodecs.tiff_decode(encoded, index=None, asrgb=True)
    assert decoded.shape[-1] == 4
    assert array_equal(data, decoded[..., 0])

    data = tifffile.imread(filename, series=1)
    decoded = imagecodecs.tiff_decode(encoded, index=[1, 3, 5, 7], asrgb=True)
    assert decoded.shape[-1] == 4
    assert array_equal(data, decoded[..., :3])


@requires_codec('tiff')
def test_tiff_info() -> None:
    """Test tiff_info returns tiff_encode parameters and tiff_decode shape."""
    TIFF = imagecodecs.TIFF  # noqa: N806
    data = image_data('rgba', numpy.uint16, planar=True, frames=True).squeeze()
    kwargs: dict[str, Any] = {
        'bigtiff': True,
        'byteorder': '>',
        'subfiletype': TIFF.FILETYPE.PAGE,
        'photometric': TIFF.PHOTOMETRIC.RGB,
        'planarconfig': TIFF.PLANARCONFIG.SEPARATE,
        'extrasample': TIFF.EXTRASAMPLE.ASSOCALPHA,
        'tile': (16, 16),
        'bitspersample': 16,
        'compression': TIFF.COMPRESSION.ZSTD,
        'predictor': TIFF.PREDICTOR.HORIZONTAL,
        'iccprofile': b'imagecodecs_icc_profile',
        'resolution': (72.0, 73.0),
        'resolutionunit': TIFF.RESUNIT.CENTIMETER,
        'description': 'Test imagecodecs.tiff_info',
        'datetime': '2026:01:01 12:00:00',
        'software': 'imagecodecs',
    }
    encoded = imagecodecs.tiff_encode(data, **kwargs)
    decoded = imagecodecs.tiff_decode(encoded, index=None)
    info = imagecodecs.tiff_info(encoded, index=None)
    assert info == {
        '_codec': 'tiff',
        'shape': decoded.shape,
        'dtype': decoded.dtype,
        'pages': data.shape[0],
        'imagewidth': data.shape[-1],
        'imagelength': data.shape[-2],
        'imagedepth': 1,
        'extrasamples': (TIFF.EXTRASAMPLE.ASSOCALPHA,),
        'orientation': TIFF.ORIENTATION.TOPLEFT,
        'subsampling': None,
        'volumetric': False,
        'rowsperstrip': None,
        'subcodec': None,
        'jpegtables': None,
        'subifds': 0,
        'colormap': None,
        **kwargs,
    }
    assert info['shape'] == data.shape
    assert info['dtype'] == data.dtype
    assert array_equal(decoded, data)

    # re-encode with tiff_info parameters
    params = {k: v for k, v in info.items() if k in kwargs}
    encoded = imagecodecs.tiff_encode(decoded, **params)
    assert imagecodecs.tiff_info(encoded, index=None) == info
    assert array_equal(imagecodecs.tiff_decode(encoded, index=None), data)


@requires_codec('tiff')
def test_tiff_encode() -> None:
    """Test TIFF encoder options."""
    data = image_data('rgba', numpy.uint16).squeeze()
    colormap_ = numpy.arange(65536, dtype=numpy.uint16)
    colormap = numpy.stack((colormap_, colormap_[::-1], colormap_), axis=0)
    if imagecodecs.CMS.available:
        iccprofile = imagecodecs.cms_profile('srgb')
    else:
        iccprofile = None

    encoded = imagecodecs.tiff_encode(
        data,
        12,  # level
        bigtiff=True,
        byteorder=imagecodecs.TIFF.ENDIAN.BIG,
        photometric=imagecodecs.TIFF.PHOTOMETRIC.RGB,
        extrasample=imagecodecs.TIFF.EXTRASAMPLE.UNASSALPHA,
        planarconfig=imagecodecs.TIFF.PLANARCONFIG.CONTIG,
        compression=imagecodecs.TIFF.COMPRESSION.DEFLATE,
        predictor=imagecodecs.TIFF.PREDICTOR.HORIZONTAL,
        tile=None,
        rowsperstrip=17,
        resolution=(72.0, 73.0),
        resolutionunit=imagecodecs.TIFF.RESUNIT.CENTIMETER,
        description='Test imagecodecs.tiff_encode',
        software='imagecodecs',
        datetime='2026:01:01 12:00:00',
        iccprofile=iccprofile,
        verbose=1,
        out=bytearray,
    )
    assert isinstance(encoded, bytearray)
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded, index=0)
    assert array_equal(decoded, data.reshape(decoded.shape))

    encoded = imagecodecs.tiff_encode(
        data[..., 0],
        subfiletype=imagecodecs.TIFF.FILETYPE.PAGE,
        photometric='palette',
        compression='lzw',
        predictor=True,
        tile=(32, 32),
        resolutionunit='none',
        colormap=colormap,
        description='',
        appendto=encoded,  # append to previous tiff
        verbose=1,
        out=bytes,
    )
    assert isinstance(encoded, bytes)
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded, index=1)
    assert array_equal(decoded, data[..., 0].reshape(decoded.shape))

    data = image_data('rgb', numpy.uint8, frames=True).squeeze()[:3]
    encoded = imagecodecs.tiff_encode(
        data,
        level=100,
        photometric=imagecodecs.TIFF.PHOTOMETRIC.YCBCR,
        compression=imagecodecs.TIFF.COMPRESSION.JPEG,
        tile=(16, 16),
        description='jpeg',
        appendto=encoded,  # append to previous tiff
        verbose=1,
        out=bytearray,
    )
    assert isinstance(encoded, bytearray)
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded, index=slice(2, None))
    assert_allclose(decoded, data.reshape(decoded.shape), atol=4)

    # with open('test_tiff_encode.tif', 'wb') as fh:
    #     fh.write(encoded)

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        assert tif.byteorder == '>'
        assert tif.is_bigtiff
        assert len(tif.pages) == 5
        page = tif.pages.first
        assert page.photometric == tifffile.PHOTOMETRIC.RGB
        assert page.extrasamples == (tifffile.EXTRASAMPLE.UNASSALPHA,)
        assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        assert page.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
        assert page.predictor == tifffile.PREDICTOR.HORIZONTAL
        assert page.resolutionunit == tifffile.RESUNIT.CENTIMETER
        assert page.resolution == (72.0, 73.0)
        assert page.description == 'Test imagecodecs.tiff_encode'
        assert page.tags['Software'].value == 'imagecodecs'
        assert page.tags['DateTime'].value == '2026:01:01 12:00:00'
        assert page.iccprofile == iccprofile
        assert page.rowsperstrip == 17
        page = tif.pages[1]
        assert page.subfiletype == tifffile.FILETYPE.PAGE
        assert page.photometric == tifffile.PHOTOMETRIC.PALETTE
        assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        assert page.compression == tifffile.COMPRESSION.LZW
        assert page.predictor == tifffile.PREDICTOR.HORIZONTAL
        assert page.resolutionunit == tifffile.RESUNIT.NONE
        assert page.resolution == (1.0, 1.0)
        assert page.description == ''
        assert page.tile == (32, 32)
        assert array_equal(page.colormap, colormap)
        page = tif.pages[2]
        assert page.photometric == tifffile.PHOTOMETRIC.YCBCR
        assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        assert page.compression == tifffile.COMPRESSION.JPEG
        assert page.tile == (16, 16)
        assert page.description == 'jpeg'
        page = tif.pages[4]
        assert page.photometric == tifffile.PHOTOMETRIC.YCBCR
        assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        assert page.compression == tifffile.COMPRESSION.JPEG
        assert page.tile == (16, 16)
        assert page.description == ''


@requires_codec('tiff')
def test_tiff_encode_issue_rc3() -> None:
    """Test TIFF encoder with big-endian input, no predictor."""
    # https://gitlab.com/libtiff/libtiff/-/work_items/860
    data = image_data('gray', numpy.uint16).squeeze()
    data_copy = data.copy()
    encoded = imagecodecs.tiff_encode(
        data,
        byteorder=imagecodecs.TIFF.ENDIAN.BIG,
        compression=imagecodecs.TIFF.COMPRESSION.PACKBITS,
        # packbits with predictor not supported by libtiff:
        # predictor=imagecodecs.TIFF.PREDICTOR.HORIZONTAL,
    )
    assert array_equal(data, data_copy)  # ensure input not modified
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded, index=0)
    assert array_equal(decoded, data.reshape(decoded.shape))


@requires_codec('tiff')
@parametrize(
    ('shape', 'dtype', 'kwargs', 'shaped', 'photometric'),
    [
        # 1D
        ((2,), 'u1', {}, (1, 1, 1, 1, 2, 1), 'minisblack'),
        # 2D
        ((2, 3), 'u1', {}, (1, 1, 1, 2, 3, 1), 'minisblack'),
        # 3D
        ((2, 4, 5), 'u1', {}, (2, 1, 1, 4, 5, 1), 'minisblack'),
        # 3D, auto RGB
        ((2, 4, 3), 'u1', {}, (1, 1, 1, 2, 4, 3), 'rgb'),
        # 3D, auto RGBA
        ((2, 3, 4), 'u2', {}, (1, 1, 1, 2, 3, 4), 'rgb'),
        # 3D, float gray
        ((2, 4, 3), 'f4', {}, (2, 1, 1, 4, 3, 1), 'minisblack'),
        # 3D, miniswhite
        (
            (2, 4, 3),
            'u1',
            {'photometric': 'miniswhite'},
            (2, 1, 1, 4, 3, 1),
            'miniswhite',
        ),
        # 3D, RGB, planar
        (
            (3, 4, 3),
            'u4',
            {'planarconfig': 'separate', 'photometric': 'rgb'},
            (1, 3, 1, 4, 3, 1),
            'rgb',
        ),
        # 3D, auto RGB, planar
        (
            (3, 4, 3),
            'u1',
            {'planarconfig': 'separate'},
            (1, 3, 1, 4, 3, 1),
            'rgb',
        ),
        # 3D, auto RGB, extrasamples
        (
            (3, 4, 5),
            'u1',
            {'extrasample': 'unassalpha'},
            (1, 1, 1, 3, 4, 5),
            'rgb',
        ),
        # 3D, auto RGB, planar, extrasamples
        (
            (5, 4, 3),
            'u1',
            {'extrasample': 'unassalpha', 'planarconfig': 'separate'},
            (1, 5, 1, 4, 3, 1),
            'rgb',
        ),
        # 3D, gray, extrasamples
        (
            (3, 4, 5),
            'u1',
            {'photometric': 'minisblack', 'extrasample': 'unassalpha'},
            (1, 1, 1, 3, 4, 5),
            'minisblack',
        ),
        # 3D, gray, planar, extrasamples
        (
            (5, 4, 3),
            'u1',
            {
                'photometric': 'minisblack',
                'extrasample': 'unassalpha',
                'planarconfig': 'separate',
            },
            (1, 5, 1, 4, 3, 1),
            'minisblack',
        ),
        # 5D
        ((2, 3, 2, 4, 5), 'u1', {}, (12, 1, 1, 4, 5, 1), 'minisblack'),
        # 5D, auto RGB
        ((2, 3, 2, 4, 3), 'u1', {}, (6, 1, 1, 2, 4, 3), 'rgb'),
        # 5D, auto RGBA
        ((2, 3, 2, 3, 4), 'u1', {}, (6, 1, 1, 2, 3, 4), 'rgb'),
        # 5D, float, gray
        ((2, 3, 2, 4, 3), 'f4', {}, (12, 1, 1, 4, 3, 1), 'minisblack'),
        # 5D, miniswhite
        (
            (2, 3, 2, 4, 3),
            'u1',
            {'photometric': 'miniswhite'},
            (12, 1, 1, 4, 3, 1),
            'miniswhite',
        ),
        # 5D, RGB, planar
        (
            (2, 3, 3, 4, 3),
            'u4',
            {'planarconfig': 'separate', 'photometric': 'rgb'},
            (6, 3, 1, 4, 3, 1),
            'rgb',
        ),
        # 5D, auto RGB, planar
        (
            (2, 3, 3, 4, 3),
            'u1',
            {'planarconfig': 'separate'},
            (6, 3, 1, 4, 3, 1),
            'rgb',
        ),
        # 5D, auto RGB, extrasamples
        (
            (2, 3, 3, 4, 5),
            'u1',
            {'extrasample': 'unassalpha'},
            (6, 1, 1, 3, 4, 5),
            'rgb',
        ),
        # 5D, auto RGB, planar, extrasamples
        (
            (2, 3, 5, 4, 3),
            'u1',
            {'extrasample': 'unassalpha', 'planarconfig': 'separate'},
            (6, 5, 1, 4, 3, 1),
            'rgb',
        ),
        # 5D, gray, extrasamples
        (
            (2, 3, 3, 4, 5),
            'u1',
            {'photometric': 'minisblack', 'extrasample': 'unassalpha'},
            (6, 1, 1, 3, 4, 5),
            'minisblack',
        ),
        # 5D, gray, planar, extrasamples
        (
            (2, 3, 5, 4, 3),
            'u1',
            {
                'photometric': 'minisblack',
                'extrasample': 'unassalpha',
                'planarconfig': 'separate',
            },
            (6, 5, 1, 4, 3, 1),
            'minisblack',
        ),
        # 3D, many pages
        ((2**15, 1, 1), 'u1', {}, (2**15, 1, 1, 1, 1, 1), 'minisblack'),
        # 3D, many extrasamples
        (
            (1, 1, 2**16 - 1),
            'u1',
            {'extrasample': 'unassalpha'},
            (1, 1, 1, 1, 1, 2**16 - 1),
            'rgb',
        ),
    ],
)
def test_tiff_encode_heuristics(
    shape: Any,
    dtype: DTypeLike,
    kwargs: dict[str, Any],
    shaped: tuple[int, ...],
    photometric: str,
) -> None:
    """Test TIFF encoder heuristics."""
    data = RNG.integers(0, 256, size=shape).astype(dtype)

    # tiled
    encoded = imagecodecs.tiff_encode(data, tile=(16, 16), **kwargs)
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded, index=None)
    assert array_equal(decoded, data.reshape(decoded.shape))

    # striped
    encoded = imagecodecs.tiff_encode(data, **kwargs)
    decoded = imagecodecs.tiff_decode(encoded, index=None)
    assert array_equal(decoded, data.reshape(decoded.shape))

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        page = tif.pages.first
        assert len(tif.pages) == shaped[0]
        assert page.shaped == shaped[1:]
        assert page.photometric == tifffile.enumarg(
            tifffile.PHOTOMETRIC, photometric
        )
        if shaped[1] == 1:
            assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        else:
            assert page.planarconfig == tifffile.PLANARCONFIG.SEPARATE
        photometric_samples = {
            tifffile.PHOTOMETRIC.RGB: 3,
            tifffile.PHOTOMETRIC.MINISBLACK: 1,
            tifffile.PHOTOMETRIC.MINISWHITE: 1,
        }[page.photometric]
        assert len(page.extrasamples) == (
            page.shaped[0] + page.shaped[-1] - photometric_samples - 1
        )


@requires_codec('tiff')
@parametrize('byteorder', [None, '>'])
@parametrize(
    'compression',
    ['deflate', 'lzma', 'zstd', 'lzw', 'packbits', 'jpeg', 'webp', 'lerc'],
)
@parametrize('level', [None, -1, 8])
@parametrize('predictor', [None, True])
@parametrize('dtype', ['u1', 'u2', 'f2'])
@parametrize('tile', [None, (16, 16)])
def test_tiff_encode_compression(
    *,
    byteorder: str | None,
    compression: str,
    level: int | None,
    predictor: bool | None,
    dtype: DTypeLike,
    tile: tuple[int, int] | None,
) -> None:
    """Test TIFF encoder compression."""
    data = image_data('rgb', dtype).squeeze()
    data_copy = data.copy()
    subcodec = None
    if compression == 'packbits':
        if predictor:
            pytest.skip('xfail - tiff/packbits does not support predictor')
    elif compression == 'jpeg':
        if dtype != 'u1' or predictor:
            pytest.skip('xfail - tiff/jpeg does not support this case')
        if level is not None and level > 0:
            level = 100
    elif compression == 'webp':
        if dtype != 'u1' or predictor:
            pytest.skip('xfail - tiff/webp does not support this case')
        if level is not None and level > 0:
            level = 100
    elif compression == 'lerc':
        if dtype == 'f2' or predictor:
            pytest.skip('xfail - tiff/lerc does not support this case')
        if level is not None and level > 0:
            level = 0.1  # type: ignore[assignment]
        subcodec = 'zstd'

    encoded = imagecodecs.tiff_encode(
        data,
        byteorder=byteorder,
        level=level,
        compression=compression,
        subcodec=subcodec,
        predictor=predictor,
        photometric='rgb',
        tile=tile,
    )
    assert array_equal(data, data_copy)  # not modified in-place
    decoded = imagecodecs.tiff_decode(encoded)
    assert decoded.dtype == dtype
    if compression == 'jpeg':
        atol = 4 if level is None or level > 0 else 16
        assert_allclose(decoded, data.reshape(decoded.shape), atol=atol)
    elif compression == 'webp' and level is not None and level < 0:
        assert_allclose(decoded, data.reshape(decoded.shape), atol=50)
    else:
        assert array_equal(decoded, data.reshape(decoded.shape))

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        page = tif.pages.first
        assert page.tile == tile


@requires_codec('tiff')
@parametrize('subcodec', [None, 'deflate', 'zstd'])
def test_tiff_encode_lerc_level(subcodec: str | None) -> None:
    """Test TIFF encoder applies level as LERC maximum error."""
    data = image_data('rgb', 'u1').squeeze()
    encoded = imagecodecs.tiff_encode(
        data, level=4, compression='lerc', subcodec=subcodec
    )
    decoded = imagecodecs.tiff_decode(encoded)
    assert decoded.shape == data.shape
    assert decoded.dtype == data.dtype
    assert not array_equal(data, decoded)
    assert_allclose(data, decoded, atol=4, rtol=0)


@requires_codec('tiff')
def test_tiff_encode_not_configured() -> None:
    """Test TIFF encoder raises if libtiff lacks the codec."""
    # imagecodecs builds of libtiff do not include JBIG
    data = image_data('gray', numpy.uint8).squeeze()
    with pytest.raises(
        imagecodecs.TiffError, match="'JBIG' compression not configured"
    ):
        imagecodecs.tiff_encode(data, compression='jbig')


@requires_codec('tiff')
@parametrize('tile', [None, (16, 16)])
@parametrize('samples', [1, 3, 4])
@parametrize('bitspersample', [1, 4, 12])
def test_tiff_bitspersample(
    bitspersample: int, samples: int, tile: tuple[int, int] | None
) -> None:
    """Test TIFF encoder with non-default bitspersample and optional tiling."""
    if bitspersample == 1 and samples > 1:
        pytest.skip('xfail - bilevel multi-sample not supported')

    shape = (32, 64) if samples == 1 else (32, 64, samples)

    if bitspersample == 1:
        data = RNG.integers(0, 2, shape, dtype=numpy.uint8).view(numpy.bool_)
    elif bitspersample <= 8:
        data = RNG.integers(0, (1 << bitspersample), shape, dtype=numpy.uint8)
    else:
        data = RNG.integers(0, (1 << bitspersample), shape, dtype=numpy.uint16)

    photometric = 'minisblack' if samples == 1 else 'rgb'
    kwargs: dict[str, Any] = {
        'bitspersample': bitspersample,
        'photometric': photometric,
        'tile': tile,
    }
    if samples == 4:
        kwargs['extrasample'] = 1

    encoded = imagecodecs.tiff_encode(data, **kwargs)
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded)
    assert array_equal(data, decoded)

    if bitspersample <= 8 and samples == 1:
        decoded = imagecodecs.tiff_decode(encoded, asrgb=True)
        expected = (
            data.astype(numpy.uint16) * 255 // (2**bitspersample - 1)
        ).astype(numpy.uint8)
        assert array_equal(decoded[..., 0], expected)

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        page = tif.pages.first
        assert page.bitspersample == bitspersample
        assert page.tile == tile


@requires_codec('tiff')
def test_tiff_encode_deflate_predictor() -> None:
    """Test TIFF deflate+horizontal-predictor with small near-random data."""
    # Regression for Pyodide wasm32 hang: libtiff's libdeflate codec enters an
    # infinite retry loop in TIFFLibDeflateEncode when libdeflate_zlib_compress
    # returns 0 (output buffer too small) for incompressible predictor-encoded
    # data
    data = RNG.integers(20, 235, (32, 48, 3), dtype=numpy.uint8)
    encoded = imagecodecs.tiff_encode(
        data,
        compression=imagecodecs.TIFF.COMPRESSION.DEFLATE,
        predictor=imagecodecs.TIFF.PREDICTOR.HORIZONTAL,
    )
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded)
    assert array_equal(decoded.reshape(data.shape), data)


@requires_codec('tiff')
@parametrize('tile', [None, (16, 64)])
@parametrize('compression', ['ccittrle', 'ccittfax3', 'ccittfax4'])
def test_tiff_encode_fax(
    compression: str, tile: tuple[int, int] | None
) -> None:
    """Test TIFF encoder with FAX/CCITT compression."""
    # FAX codecs require bilevel (1-bit) images
    data = RNG.integers(0, 2, (32, 64), dtype=numpy.uint8).view(numpy.bool_)

    encoded = imagecodecs.tiff_encode(
        data,
        compression=compression,
        photometric='minisblack',
        bitspersample=1,
        tile=tile,
    )
    assert imagecodecs.tiff_check(encoded)
    decoded = imagecodecs.tiff_decode(encoded)
    assert array_equal(data, decoded)

    decoded = imagecodecs.tiff_decode(encoded, asrgb=True)
    assert array_equal(decoded[..., 0], data.astype(numpy.uint8) * 255)

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        page = tif.pages.first
        assert page.bitspersample == 1
        assert page.tile == tile


@requires_codec('tiff')
@parametrize('dtype', ['u1', 'u2', 'f4'])
@parametrize('photometric', ['gray', 'rgb'])
def test_tiff_encode_pixarlog(photometric: str, dtype: DTypeLike) -> None:
    """Test TIFF encoder with PixarLog compression."""
    data = image_data(photometric, dtype).squeeze()

    encoded = imagecodecs.tiff_encode(
        data,
        compression='pixarlog',
        photometric='minisblack' if photometric == 'gray' else 'rgb',
    )
    assert imagecodecs.tiff_check(encoded)

    decoded = imagecodecs.tiff_decode(encoded)
    # PixarLog always writes BitsPerSample=8, SampleFormat=UINT to the TIFF IFD
    # regardless of input dtype; TIFFTAG_PIXARLOGDATAFMT is a pseudo-tag only
    assert decoded.dtype == numpy.uint8
    assert decoded.shape[0] == data.shape[0]
    assert decoded.shape[1] == data.shape[1]
    if photometric == 'rgb':
        assert decoded.shape[-1] == 3
    if data.dtype == numpy.uint8:
        assert array_equal(data, decoded)

    if tifffile is None:
        return

    with tifffile.TiffFile(io.BytesIO(encoded)) as tif:
        page = tif.pages.first
        assert page.compression.value == 32909  # COMPRESSION_PIXARLOG
        assert page.bitspersample == 8

        if not imagecodecs.PIXARLOG.available:
            return

        rows_per_strip = page.rowsperstrip
        image_height = page.imagelength
        total_rows = 0
        strips = []
        for offset, bytecount in zip(
            page.dataoffsets, page.databytecounts, strict=True
        ):
            strip_data = encoded[offset : offset + bytecount]
            rows_in_strip = min(rows_per_strip, image_height - total_rows)
            # (rows, width, channels) or (rows, width) for gray 2-D
            strip_shape = (rows_in_strip, *decoded.shape[1:])
            strips.append(
                imagecodecs.pixarlog_decode(
                    strip_data, shape=strip_shape, dtype=numpy.uint8
                )
            )
            total_rows += rows_in_strip
        reassembled = numpy.concatenate(strips, axis=0)
        assert array_equal(reassembled, decoded)


@requires_codec('pixarlog')
@parametrize('deflate', [True, False])
@parametrize('samples', [None, 1, 3])  # None = 2D
@parametrize('dtype', ['u1', 'u2', 'f4'])
def test_pixarlog(
    *, dtype: DTypeLike, samples: int | None, deflate: bool
) -> None:
    """Test PixarLog codec roundtrip for various dtypes and shapes."""
    height, width = 32, 31
    dtype = numpy.dtype(dtype)
    shape = (height, width) if samples is None else (height, width, samples)

    if dtype == numpy.uint8:
        data = RNG.integers(0, 256, shape, dtype=numpy.uint8)
    elif dtype == numpy.uint16:
        # Keep in the lower half of the u16 range; PixarLog clips near max
        data = RNG.integers(0, 32768, shape, dtype=numpy.uint16)
    else:
        # float32: keep in [0.0, 1.0]; values outside may be clipped
        data = RNG.random(shape).astype(numpy.float32)

    encoded = imagecodecs.pixarlog_encode(data, deflate=deflate)
    assert isinstance(encoded, bytes | bytearray)
    assert len(encoded) > 0

    decoded = imagecodecs.pixarlog_decode(
        encoded, shape=shape, dtype=dtype, deflate=deflate
    )
    assert decoded.shape == shape
    assert decoded.dtype == dtype

    if dtype == numpy.uint8:
        # u8 is lossless through the 11-bit log tables
        assert array_equal(decoded, data)
    elif dtype == numpy.uint16:
        # 11-bit log quantization; step grows in log-space, up to ~128 near max
        assert_allclose(decoded, data, atol=128, rtol=0)
    else:
        # float32 in [0, 1]; log quantization introduces small error
        assert_allclose(decoded, data, atol=0.02, rtol=0)


@requires_codec('plio')
@parametrize('dtype', ['u1', 'u2', 'i4'])
def test_plio(dtype: DTypeLike) -> None:
    """Test PLIO codec."""
    decode = imagecodecs.plio_decode
    encode = imagecodecs.plio_encode

    # PLIO requires non-negative integers; cast signed to unsigned range
    raw = image_data('gray', numpy.uint8).squeeze().ravel()
    data = raw.astype(dtype)

    encoded = encode(data)
    assert isinstance(encoded, bytes | bytearray)
    assert imagecodecs.plio_check(encoded)
    assert imagecodecs.plio_check(b'\x00\x00\x00') is False

    decoded = decode(encoded, npix=data.size)
    assert decoded.shape == (data.size,)
    assert decoded.dtype == numpy.int32
    assert array_equal(data, decoded)

    # out parameter: pre-allocated ndarray
    out = numpy.empty(data.size, dtype=numpy.int32)
    result = decode(encoded, out=out)
    assert result is out
    assert array_equal(data, out)

    # encode does not modify input
    original = data.copy()
    encode(data)
    assert array_equal(data, original)


@requires_codec('plio')
@parametrize(
    'data',
    [
        numpy.zeros(1, dtype=numpy.int32),
        numpy.zeros(100, dtype=numpy.int32),
        numpy.ones(100, dtype=numpy.int32),
        numpy.full(100, 4095, dtype=numpy.int32),
        numpy.full(100, 4096, dtype=numpy.int32),
        numpy.full(1, 16777215, dtype=numpy.int32),
        numpy.arange(100, dtype=numpy.int32),
        numpy.array([0, 1, 0, 0, 255, 0, 65535, 0, 16777215, 0], numpy.int32),
    ],
)
def test_plio_values(data: numpy.ndarray[Any, Any]) -> None:
    """Test PLIO codec with specific value patterns."""
    decoded = imagecodecs.plio_decode(
        imagecodecs.plio_encode(data), npix=data.size
    )
    assert decoded.shape == data.shape
    assert decoded.dtype == numpy.int32
    assert array_equal(data, decoded)


@requires_codec('plio')
def test_plio_errors() -> None:
    """Test PLIO codec error handling."""
    encode = imagecodecs.plio_encode
    decode = imagecodecs.plio_decode

    # 2D array
    with pytest.raises(ValueError, match='1-dimensional'):
        encode(numpy.zeros((4, 4), dtype=numpy.int32))

    # float input is rejected
    with pytest.raises(ValueError, match='integer'):
        encode(numpy.array([1.9, 2.5, 3.7], dtype=numpy.float32))

    # npix required when out is not an ndarray
    encoded = encode(numpy.zeros(10, dtype=numpy.int32))
    with pytest.raises(TypeError, match='npix'):
        decode(encoded)

    # truncated data
    with pytest.raises(ValueError, match='too short'):
        decode(b'\x00\x00', npix=10)

    # negative npix
    with pytest.raises(ValueError, match='npix'):
        decode(encoded, npix=-1)


@requires_data
@requires_codec('plio')
def test_plio_groundtruth() -> None:
    """Test PLIO encode/decode against tile compressed by astropy/cfitsio."""
    # The binary tile was produced with:
    #     astropy.io.fits.CompImageHDU(
    #         data2d, compression_type='PLIO_1', tile_shape=data2d.shape
    #     )
    # where data2d = image_data('gray', numpy.uint8)
    #   .squeeze().astype(numpy.int32),
    # and the raw COMPRESSED_DATA shorts were extracted from the BinTable heap
    # and byteswapped from FITS big-endian to native little-endian.

    # This encoder is byte-identical to cfitsio's pl_p2li after this byteswap.

    decode = imagecodecs.plio_decode
    encode = imagecodecs.plio_encode

    data = (
        image_data('gray', numpy.uint8).squeeze().ravel().astype(numpy.int32)
    )
    tile = (DATA_PATH / 'plio_i32_992.bin').read_bytes()

    assert encode(data) == tile

    decoded = decode(tile, npix=data.size)
    assert decoded.shape == (data.size,)
    assert decoded.dtype == numpy.int32
    assert array_equal(data, decoded)


@requires_codec('tiff')
@parametrize(
    ('shape', 'kwargs', 'exc'),
    [
        ((2, 4, 1), {'photometric': 'rgb'}, ValueError),
        ((2, 4, 3), {'photometric': 100}, ValueError),
        ((2, 4, 1), {'photometric': 'palette'}, ValueError),
        ((2, 4, 3), {'compression': 100}, ValueError),
        ((2, 4, 3), {'predictor': 100}, ValueError),
        ((2, 4, 3), {'planarconfig': 100}, ValueError),
        ((2, 4, 3), {'extrasample': 100}, ValueError),
        ((2, 4, 3), {'resolution': 100}, TypeError),
        ((2, 4, 3), {'resolutionunit': 100}, ValueError),
        ((2, 4, 3), {'tile': (15, 13)}, imagecodecs.TiffError),
        ((2, 4, 3), {'out': 100}, imagecodecs.TiffError),
        ((2, 4, 3), {'out': bytearray(100)}, imagecodecs.TiffError),
        ((4, 3, 2**16), {'extrasample': 1}, ValueError),
    ],
)
def test_tiff_encode_errors(
    shape: tuple[int, ...], kwargs: dict[str, Any], exc: type[Exception]
) -> None:
    """Test TIFF encoder exceptions."""
    data = numpy.ones(shape, dtype=numpy.uint8)
    with pytest.raises(exc):
        imagecodecs.tiff_encode(data, **kwargs)


@skipif(tifffile is None, reason='tifffile missing')
@parametrize('byteorder', ['<', '>'])
@parametrize('dtype', ['u1', 'u2', 'f2', 'f4'])
@parametrize('predictor', [False, True])
@parametrize(
    'codec',
    [
        'deflate',
        'lzw',
        'lzma',
        'zstd',
        'packbits',
        'webp',
        'jpeg',
        'jpegxl',
        'lerc',
        'lerc_zstd',
        'lerc_deflate',
    ],
)
def test_tifffile(
    *, byteorder: str, dtype: DTypeLike, codec: str, predictor: bool
) -> None:
    """Test tifffile compression."""
    assert tifffile is not None
    compressionargs = None
    if codec == 'deflate' and not imagecodecs.ZLIB.available:
        # TODO: this should pass in tifffile >= 2020
        pytest.skip('xfail - zlib missing')
    elif codec == 'lzma' and not imagecodecs.LZMA.available:
        pytest.skip('xfail - lzma missing')
    elif codec == 'lzw' and not imagecodecs.LZW.available:
        pytest.skip('xfail - lzw missing')
    elif codec == 'zstd' and not imagecodecs.ZSTD.available:
        pytest.skip('xfail - zstd missing')
    elif codec == 'packbits' and not imagecodecs.PACKBITS.available:
        pytest.skip('xfail - packbits missing')
    elif codec == 'jpeg':
        if not imagecodecs.JPEG.available:
            pytest.skip('xfail - jpeg missing')
        if predictor or dtype != 'u1':
            pytest.skip('xfail - tiff/jpeg do not support this case')
    elif codec == 'jpegxl':
        if not imagecodecs.JPEGXL.available:
            pytest.skip('xfail - jpegxl missing')
        if predictor:
            pytest.skip('xfail - jpegxl does not support predictor')
    elif codec[:4] == 'lerc':
        if not imagecodecs.LERC.available:
            pytest.skip('xfail - lerc missing')
        elif dtype == 'f2' or byteorder == '>':
            pytest.skip('xfail - dtype not supported by lerc')
        elif dtype == 'f4' and predictor:
            pytest.skip('xfail - lerc does not work with float predictor')
        if codec == 'lerc_zstd':
            if not imagecodecs.ZSTD.available:
                pytest.skip('xfail - zstd codec missing')
            compressionargs = {'compression': 'zstd'}
        elif codec == 'lerc_deflate':
            if not imagecodecs.ZLIB.available:
                pytest.skip('xfail - zlib codec missing')
            compressionargs = {'compression': 'deflate'}
        codec = 'lerc'
    elif codec == 'webp':
        if not imagecodecs.WEBP.available:
            pytest.skip('xfail - webp missing')
        elif dtype != 'u1':
            pytest.skip('xfail - dtype not supported')
        elif predictor:
            pytest.skip('xfail - webp does not support predictor')

    data = image_data('rgb', dtype)
    if byteorder == '>':
        data = data.byteswap()
        data = data.view(data.dtype.newbyteorder())

    with io.BytesIO() as fh:
        tifffile.imwrite(
            fh,
            data,
            photometric='rgb',
            compression=codec,
            compressionargs=compressionargs,
            predictor=predictor,
            byteorder=byteorder,
        )
        # with open(f'{codec}_{dtype}.tif', 'wb') as f:
        #     fh.seek(0)
        #     f.write(fh.read())
        fh.seek(0)
        with tifffile.TiffFile(fh) as tif:
            assert tif.byteorder == byteorder
            image = tif.asarray()
        if byteorder == '>':
            image = image.byteswap()
            image = image.view(image.dtype.newbyteorder())
        if codec != 'jpeg':
            assert array_equal(data, image)

        if not imagecodecs.TIFF.available or codec == 'jpegxl':
            # libtiff does not support jpegxl
            return
        if not (predictor and codec in {'packbits', 'lerc'}):
            # libtiff does not support {codec} with predictor
            fh.seek(0)
            image2 = imagecodecs.tiff_decode(fh.read())
            assert array_equal(image2, image)


@requires_codec('ljpeg', 'jpeg', skip='legacy')
@skipif(tifffile is None, reason='tifffile missing')
@parametrize('dtype', ['u1'])
def test_tifffile_ljpeg(dtype: DTypeLike) -> None:
    """Test tifffile with ljpeg compression."""
    assert tifffile is not None
    data = numpy.squeeze(image_data('gray', dtype))
    with io.BytesIO() as fh:
        tifffile.imwrite(
            fh,
            data,
            photometric='minisblack',
            # compression=(
            #     'jpeg', None, {'lossless': True, 'bitspersample': 8}
            # ),
            compression='jpeg',
            compressionargs={'lossless': True, 'bitspersample': 8},
        )
        fh.seek(0)
        image = tifffile.imread(fh)
    assert array_equal(data, image)


@requires_data
@requires_codec('jpegxr')
def test_czifile() -> None:
    """Test JpegXR compressed CZI file."""
    czifile = pytest.importorskip('czifile', reason='czifile missing')

    filename = datapath('jpegxr.czi')

    with czifile.CziFile(filename, squeeze=False) as czi:
        img = czi.scenes[0]
        assert img.shape == (1, 1, 15, 404, 356, 1)
        assert img.axes == 'BCZYXS'
        # verify data
        data = czi.asarray()
        assert data.flags['C_CONTIGUOUS']
        assert data.shape == (1, 1, 15, 404, 356, 1)
        assert data.dtype == 'uint16'
        assert data[0, 0, 14, 256, 146, 0] == 38086


@requires_data
@requires_codec('tiff')
def test_liffile() -> None:
    """Test reading TIFF-chunked XLIF dataset with liffile."""
    liffile = pytest.importorskip('liffile', reason='liffile missing')

    filename = DATA_PATH / 'lif/Metadata/ImageXYZ10C2.xlif'

    with liffile.LifFile(filename, mode='r', squeeze=True) as xlif:
        assert xlif.type == liffile.LifFileType.XLIF
        str(xlif)
        assert xlif.name == 'ImageXYZ10C2'
        assert xlif.version == 2
        assert len(xlif.children) == 0

        series = xlif.images
        str(series)
        assert len(series) == 1
        im = series[0]
        str(im)
        assert im.dtype == numpy.uint8
        assert im.itemsize == 1
        assert im.shape == (10, 2, 512, 512)
        assert im.dims == ('Z', 'C', 'Y', 'X')
        assert im.sizes == {'Z': 10, 'C': 2, 'Y': 512, 'X': 512}
        assert array_equal(im.coords['C'], ['Ch0', 'Ch1'])
        assert_allclose(
            im.coords['Z'][[0, -1]], [-2.345302e-05, 1.786591e-05], atol=1e-4
        )
        assert len(im.timestamps) == 20
        assert im.timestamps[0] == numpy.datetime64('2015-01-27T10:14:30.304')
        assert im.size == 5242880
        assert im.nbytes == 5242880
        assert im.ndim == 4

        data = im.asarray(mode='r', out='memmap')
        assert isinstance(data, numpy.memmap), type(data)
        assert data.sum(dtype=numpy.uint64) == 80177798


@requires_codec('lz4f')
def test_lz4f_no_content_size() -> None:
    """Test lz4f_decode with frame that has no content size in header."""
    data = RNG.integers(0, 256, 65537, dtype=numpy.uint8).tobytes()
    # test via lz4f_encode with contentsize=False
    encoded = imagecodecs.lz4f_encode(data, contentsize=False)
    assert imagecodecs.lz4f_check(encoded)
    decoded = imagecodecs.lz4f_decode(encoded)
    assert decoded == data

    if lz4 is not None:
        encoded = lz4.frame.compress(data, store_size=False)
        assert imagecodecs.lz4f_check(encoded)
        decoded = imagecodecs.lz4f_decode(encoded)
        assert decoded == data


@requires_codec('lz4f')
@parametrize('contentsize', [False, True])
@parametrize('length', [0, 1, 1000, 2**20])
def test_lz4f_decode_excess_output(*, length: int, contentsize: bool) -> None:
    """Test LZ4F decoding into oversized output buffer."""
    data = (
        numpy.random.default_rng(42)
        .integers(0, 4, length, numpy.uint8)
        .tobytes()
    )
    encoded = imagecodecs.lz4f_encode(data, contentsize=contentsize)

    out: bytearray | numpy.ndarray | int

    out = bytearray(length + 1021)
    ret = imagecodecs.lz4f_decode(encoded, out=out)
    assert len(ret) == length
    assert ret == data
    assert out[:length] == data

    out = numpy.zeros(length + 1021, numpy.uint8)
    ret = imagecodecs.lz4f_decode(encoded, out=out)  # type: ignore[assignment]
    assert len(ret) == length
    assert bytes(ret) == data
    assert out[:length].tobytes() == data

    ret = imagecodecs.lz4f_decode(encoded, out=length + 1021)
    assert isinstance(ret, bytes)
    assert ret == data


@requires_codec('lz4f')
def test_lz4f_info() -> None:
    """Test lz4f_info returns lz4f_encode parameters."""
    data = image_data('rgb', numpy.uint16).tobytes()
    kwargs: dict[str, Any] = {
        'blocksizeid': 4,
        'blockchecksum': True,
        'contentchecksum': True,
    }
    encoded = imagecodecs.lz4f_encode(data, **kwargs)
    info = imagecodecs.lz4f_info(encoded)
    # single-block frames are written with independent blocks
    assert isinstance(info.pop('blocklinked'), bool)
    assert info == {
        '_codec': 'lz4f',
        'size': len(data),
        'dictid': 0,
        **kwargs,
    }

    encoded = imagecodecs.lz4f_encode(data, contentsize=False)
    info = imagecodecs.lz4f_info(encoded)
    assert info['size'] is None
    assert not info['blockchecksum']
    assert not info['contentchecksum']

    with pytest.raises(imagecodecs.Lz4fError):
        imagecodecs.lz4f_info(b'not a lz4f stream')


@requires_data
@requires_codec('lz4f')
def test_sdtfile() -> None:
    """Test LZ4 compressed SDT file."""
    sdtfile = pytest.importorskip('sdtfile', reason='sdtfile missing')

    filename = datapath('lz4.sdt')

    with sdtfile.SdtFile(filename) as sdt:
        assert len(sdt.data) == 1
        data = sdt.data[0]
        assert data.dtype == 'uint16'
        assert data.shape == (256, 256, 256)
        assert data.sum(dtype=numpy.uint64) == 4937769


@requires_codec('tiff')
@parametrize('kind', ['uint8', 'uint16', 'float32', 'rgb'])
def test_roifile(kind: str) -> None:
    """Test ImageJ ROI with IMAGE subtype."""
    roifile = pytest.importorskip('roifile', reason='roifile missing')

    if kind == 'rgb':
        image: NDArray[Any] = numpy.arange(300, dtype=numpy.uint8).reshape(
            10, 10, 3
        )
    else:
        image = numpy.arange(100, dtype=kind).reshape(10, 10)

    roi = roifile.ImagejRoi()
    roi.version = 228
    roi.name = 'Image ROI'
    roi.roitype = roifile.ROI_TYPE.RECT
    roi.subtype = roifile.ROI_SUBTYPE.IMAGE
    roi.left = 50
    roi.top = 100
    roi.image_opacity = 128
    roi.image = image

    assert roi.subtype == roifile.ROI_SUBTYPE.IMAGE
    assert roi.image_size > 0
    assert roi.image_data is not None
    assert roi.right == roi.left + image.shape[1]
    assert roi.bottom == roi.top + image.shape[0]

    # test round-trip
    roi2 = roifile.ImagejRoi.frombytes(roi.tobytes())
    assert roi2 == roi
    assert roi2.subtype == roifile.ROI_SUBTYPE.IMAGE
    assert roi2.image_size == roi.image_size
    assert roi2.image_opacity == 128

    # test that image can be decoded
    decoded_image = roi2.image
    assert decoded_image is not None
    assert decoded_image.shape == image.shape
    assert array_equal(decoded_image, image)

    str(roi)
    str(roi2)


@requires_data
@requires_codec('jpeg', skip='legacy')
@skipif(IS_32BIT, reason='data too large for 32-bit')
@iterations(1)
@parallel_threads(1)  # too large for multiple threads
def test_jpeg_large() -> None:
    """Test JPEG 8-bit decoder with dimensions > 65000."""
    decode = imagecodecs.jpeg_decode
    try:
        data = readfile('33792x79872.jpg', memmap=True)
    except OSError:
        pytest.skip('large file not included with source distribution')

    assert imagecodecs.jpeg_check(data)

    decoded = decode(data, shape=(33792, 79872))
    assert decoded.shape == (33792, 79872, 3)
    assert decoded.dtype == 'uint8'
    assert tuple(decoded[33791, 79871]) == (204, 195, 180)


@skipif(
    not sysconfig.get_config_var('Py_GIL_DISABLED'),
    reason='not free-threaded Python',
)
def test_gil_disabled() -> None:
    """Test that GIL is disabled on free-threaded Python."""
    assert not sys._is_gil_enabled()


###############################################################################


def image_pattern(name: str, shape: tuple[int, int]) -> NDArray[Any]:
    """Return a boolean array of shape filled with named pattern."""
    h, w = shape
    if name == 'all_white':
        return numpy.zeros((h, w), dtype=numpy.bool_)
    if name == 'all_black':
        return numpy.ones((h, w), dtype=numpy.bool_)
    if name == 'h_stripes':
        a = numpy.zeros((h, w), dtype=numpy.bool_)
        a[::2] = True
        return a
    if name == 'v_stripes':
        a = numpy.zeros((h, w), dtype=numpy.bool_)
        a[:, ::2] = True
        return a
    if name == 'checkerboard':
        r, c = numpy.indices((h, w))
        return numpy.array((r + c) % 2 == 1).astype(numpy.bool_)
    if name == 'random':
        return RNG.integers(0, 2, (h, w), dtype=numpy.uint8).view(numpy.bool_)
    if name == 'center_pixel':
        a = numpy.zeros((h, w), dtype=numpy.bool_)
        a[h // 2, w // 2] = True
        return a
    if name == 'border':
        a = numpy.zeros((h, w), dtype=numpy.bool_)
        a[0] = a[-1] = True
        a[:, 0] = a[:, -1] = True
        return a
    msg = f'unknown pattern: {name}'
    raise ValueError(msg)


def tiff_info(source: Any) -> Any:
    """Return info about first page in TIFF file using tifffile.

    (compression, width, height, rowsperstrip, t4options, fillorder, strips)

    """
    assert tifffile is not None
    is_path = isinstance(source, (str, pathlib.Path))
    fobj = tifffile.TiffFile(source if is_path else io.BytesIO(source))
    with fobj as tif:
        page = tif.pages.first
        compression = page.compression
        width = page.imagewidth
        height = page.imagelength
        rowsperstrip = page.rowsperstrip or height
        t4_tag = page.tags.get('T4Options')
        t4options = int(t4_tag.value) if t4_tag is not None else 0
        fo_tag = page.tags.get('FillOrder')
        fillorder = int(fo_tag.value) if fo_tag is not None else 1  # 1=MSB
        fh = tif.filehandle
        strips = []
        for offset, bytecount in zip(
            page.dataoffsets, page.databytecounts, strict=True
        ):
            if is_path and bytecount == 0 and offset > 0:
                # stripByteCount tag is wrong; read from offset to EOF
                bytecount = (  # noqa: PLW2901
                    pathlib.Path(source).stat().st_size - offset
                )
            if bytecount <= 0:
                strips.append(b'')
            else:
                fh.seek(offset)
                strips.append(bytes(fh.read(bytecount)))
    return (
        compression,
        width,
        height,
        rowsperstrip,
        t4options,
        fillorder,
        strips,
    )


if __name__ == '__main__':
    import warnings

    # warnings.simplefilter('always')
    warnings.filterwarnings('ignore', category=ImportWarning)
    argv = sys.argv
    argv.append('-vv')
    sys.exit(pytest.main(argv))
