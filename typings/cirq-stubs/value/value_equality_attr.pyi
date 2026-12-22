# Copyright 2026 Infleqtion, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# `cirq.value_equality` returns the original class, but its return type is just `type`.
# TODO: Remove this stub once all supported versions of Cirq preserve the type of the class.

from collections.abc import Callable
from typing import TypeVar, overload

_ClassT = TypeVar("_ClassT", bound=type)

@overload
def value_equality(
    cls: _ClassT,
    *,
    unhashable: bool = ...,
    distinct_child_types: bool = ...,
    manual_cls: bool = ...,
    approximate: bool = ...,
) -> _ClassT: ...
@overload
def value_equality(
    *,
    unhashable: bool = ...,
    distinct_child_types: bool = ...,
    manual_cls: bool = ...,
    approximate: bool = ...,
) -> Callable[[_ClassT], _ClassT]: ...
