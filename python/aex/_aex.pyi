# Types of the extension module built from crates/aex-py.

from typing import Any

import numpy as np

Item = tuple[str, list[int]] | None
# Text, or (descr, shape, bytes) for numbers.
AttrValue = str | tuple[str, list[int], bytes]

# Per source axis: ("point", i), ("range", start, len, step) or ("fancy", indices).
AxisSel = tuple[Any, ...]

def resolve(
    shape: tuple[int, ...], dtype: str, key: tuple[Any, ...]
) -> tuple[str, list[int], list[AxisSel]]: ...

class Plan:
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def total_bytes(self) -> int: ...
    @property
    def applied_quality(self) -> dict[str, Any]: ...
    @property
    def is_inline(self) -> bool: ...

class Client:
    def __init__(self, url: str) -> None: ...
    def open(self, path: str) -> int: ...
    def close_file(self, handle: int) -> None: ...
    def get_item(self, handle: int, name: str) -> tuple[Item, dict[str, AttrValue]]: ...
    def list_children(
        self, handle: int, name: str
    ) -> list[tuple[str, Item, dict[str, AttrValue]]]: ...
    def prepare(
        self,
        handle: int,
        name: str,
        key: tuple[Any, ...],
        quality: dict[str, Any] | None = None,
    ) -> Plan: ...
    def fill(
        self,
        plan: Plan,
        handle: int,
        name: str,
        key: tuple[Any, ...],
        out: np.ndarray[Any, Any],
    ) -> None: ...
    def apply_function(
        self,
        handle: int,
        name: str,
        key: tuple[Any, ...],
        function: str,
        kwargs: dict[str, Any],
    ) -> tuple[str, list[int], bytes]: ...
    def apply_functions(
        self,
        handle: int,
        name: str,
        keys: list[tuple[Any, ...]],
        function: str,
        kwargs: dict[str, Any],
    ) -> list[tuple[str, list[int], bytes] | BaseException]: ...
    def stats(self) -> dict[str, Any]: ...
    def prepare_many(
        self, handle: int, name: str, keys: list[tuple[Any, ...]]
    ) -> list[Plan | BaseException]: ...
    def fill_many(
        self,
        plans: list[Plan],
        handle: int,
        name: str,
        keys: list[tuple[Any, ...]],
        outs: list[np.ndarray[Any, Any]],
    ) -> None: ...
    def disconnect(self) -> None: ...
