# imagecodecs/tests/_helpers.py

# Copyright (c) Christoph Gohlke
# SPDX-License-Identifier: BSD-3-Clause
# See LICENSE file in the project root for details.

"""Constants, functions, and decorators shared by imagecodecs test modules."""

from __future__ import annotations

__all__ = [
    'DATA_PATH',
    'HERE',
    'IS_32BIT',
    'IS_AARCH64',
    'IS_ARM64',
    'IS_CG',
    'IS_CIBW',
    'IS_FREETHREADED',
    'IS_MAC',
    'IS_WIN',
    'RNG',
    'SKIP_DATA',
    'SKIP_DEBUG',
    'dataglob',
    'datapath',
    'filterwarnings',
    'image_data',
    'iterations',
    'parallel_threads',
    'parametrize',
    'readfile',
    'requires_codec',
    'requires_data',
    'skip_codec_unavailable',
    'skipif',
    'timeout',
]

import functools
import mmap
import os
import pathlib
import platform
import sys
import sysconfig
from typing import Any

import numpy
import pytest

HERE = pathlib.Path(__file__).parent
DATA_PATH = HERE / 'data'

IS_32BIT = sys.maxsize < 2**32
IS_WIN = sys.platform == 'win32'
IS_MAC = sys.platform == 'darwin'
IS_AARCH64 = platform.machine() == 'aarch64'
IS_ARM64 = platform.machine() == 'ARM64'
# running on Windows development computer?
IS_CG = os.environ.get('COMPUTERNAME', '').startswith('CG-')
# running in cibuildwheel environment?
IS_CIBW = bool(os.environ.get('IMAGECODECS_CIBW', ''))
IS_FREETHREADED = sysconfig.get_config_var('Py_GIL_DISABLED')
SKIP_DEBUG = bool(os.environ.get('IMAGECODECS_DEBUG', ''))
# extra data are available?
SKIP_DATA = os.environ.get('SKIP_DATA', '') != '' or (
    not IS_CG and not DATA_PATH.is_dir()
)

# shared by all tests; results depend on the order tests are run
RNG = numpy.random.default_rng(42)

filterwarnings = pytest.mark.filterwarnings
iterations = pytest.mark.iterations
parallel_threads = pytest.mark.parallel_threads
parametrize = pytest.mark.parametrize
skipif = pytest.mark.skipif
timeout = pytest.mark.timeout
requires_data = pytest.mark.skipif(SKIP_DATA, reason='data not available')


def _missing_codecs(codecs: tuple[str, ...], skip: str | None) -> list[str]:
    """Return names of codecs that are not available."""
    import imagecodecs

    missing: list[str] = []
    for name in codecs:
        codec = getattr(imagecodecs, name.upper())
        if not codec.available or (
            skip is not None and getattr(codec, skip, False)
        ):
            missing.append(name.upper())
    return missing


def requires_codec(
    *codecs: str, skip: str | None = None
) -> pytest.MarkDecorator:
    """Skip test if any codec is not available.

    Also skip if ``skip`` is a truthy attribute of any codec.

    """
    missing = _missing_codecs(codecs, skip)
    return pytest.mark.skipif(
        bool(missing),
        reason=f'codec not available: {", ".join(missing)}',
    )


def skip_codec_unavailable(*codecs: str, skip: str | None = None) -> None:
    """Skip test if any codec is not available."""
    missing = _missing_codecs(codecs, skip)
    if missing:
        pytest.skip(f'codec not available: {", ".join(missing)}')


def datapath(pathname: os.PathLike[Any] | str, /) -> pathlib.Path:
    """Return path to data file."""
    return DATA_PATH / pathname


def dataglob(pattern: str, /) -> list[pathlib.Path]:
    """Return sorted paths of data files matching glob pattern."""
    return sorted(DATA_PATH.glob(pattern))


def readfile(
    filename: os.PathLike[Any] | str, /, *, memmap: bool = False
) -> Any:
    """Return content of data file."""
    data: Any
    with open(datapath(filename), 'rb') as fh:
        if memmap:
            data = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            data = fh.read()
    return data


@functools.cache
def _test_data() -> numpy.ndarray[Any, Any]:
    """Return (32, 31, 9) float64 test array; do not modify."""
    return numpy.load(HERE / 'test_data.npz')['arr_0']  # type: ignore[no-any-return]


def image_data(
    itype: str,
    /,
    dtype: numpy.typing.DTypeLike,
    *,
    planar: bool = False,
    frames: bool = False,
) -> numpy.ndarray[Any, Any]:
    """Return test image array."""
    data = _test_data() if frames else _test_data()[0]

    match itype:
        case 'rgb' | 'view':
            data = data[..., [0, 2, 4]]
        case 'rgba':
            data = data[..., [0, 2, 4, -1]]
        case 'cmyk':
            data = data[..., [0, 2, 4, 6]]
        case 'cmyka':
            data = data[..., [0, 2, 4, 6, -1]]
        case 'gray':
            data = data[..., 0:1]
        case 'graya':
            data = data[..., [0, -1]]
        case 'channels':
            data = data[..., :-1]
        case 'channelsa':
            data = data[..., :]
        case 'line':
            data = data[0:1, :, 0:1]
        case 'stack':
            # TODO: remove this
            assert not frames
            assert not planar
            data = numpy.moveaxis(data, -1, 0)
        case _:
            msg = f'{itype=} not found'
            raise ValueError(msg)

    if planar:
        data = numpy.moveaxis(data, -1, -3)

    data = data.copy()

    dtype = numpy.dtype(dtype)
    if dtype.char == '?':
        data = data > data.mean()
    elif dtype.kind in 'iu':
        iinfo = numpy.iinfo(dtype)  # type: ignore[type-var]
        if dtype.kind == 'u':
            data *= iinfo.max + 1
        else:
            data *= (iinfo.max - iinfo.min) / 2
            data -= 0.5
        data = numpy.rint(data)
        data = numpy.clip(data, iinfo.min, iinfo.max)
    elif dtype.kind != 'f':
        msg = f'{dtype=} not supported'
        raise NotImplementedError(msg)

    data = data.astype(dtype)

    if dtype == 'uint16':
        # 12-bit
        data //= 16

    if itype == 'view':
        assert not frames
        assert not planar
        shape = data.shape
        temp = numpy.zeros((shape[0] + 5, shape[1] + 5, shape[2]), dtype)
        temp[2 : 2 + shape[0], 3 : 3 + shape[1], :] = data
        data = temp[2 : 2 + shape[0], 3 : 3 + shape[1], :]

    return numpy.asarray(data)
