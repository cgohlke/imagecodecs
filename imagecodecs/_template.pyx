# imagecodecs/_template.pyx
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

"""TEMPLATE codec for the imagecodecs package."""

include '_shared.pxi'

from templatelib cimport *


class TEMPLATE:
    """TEMPLATE codec title.

    TEMPLATE codec description ...

    Implemented using the `template`_ library.

    Specified in ...

    See also :py:class:`CODEC`.

    """

    available = True


class TemplateError(RuntimeError):
    """TEMPLATE codec exception."""


def template_version():
    """Return templatelib library version."""
    return 'templatelib n/a'


def template_check(const uint8_t[::1] data not None, /):
    """Return whether data is TEMPLATE encoded or None if unknown."""
    return None if data.shape[0] >= 0 else False


def template_encode(
    data,
    /,
    level=None,
    *,
    numthreads=None,
    out=None,
):
    """Return TEMPLATE encoded data (not implemented)."""
    raise NotImplementedError('template_encode')


def template_decode(
    data,
    /,
    index=None,
    *,
    numthreads=None,
    out=None,
):
    """Return decoded TEMPLATE data (not implemented)."""
    raise NotImplementedError('template_decode')


def template_info(
    data,
    /,
    index=None,
):
    """Return information about TEMPLATE encoded data (not implemented)."""
    raise NotImplementedError('template_info')
