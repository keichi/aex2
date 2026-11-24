"""Results already transferred, and the requests they can answer.

An entry is the result of a selection made only of integers and slices, so
each of its axes is an arithmetic progression of source coordinates. A later
request whose coordinates all fall on those progressions is cut out of it with
numpy instead of crossing the network.
"""

import itertools
import threading
from collections import OrderedDict
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from . import _aex
from .errors import AexError

Key = tuple[Any, ...]
# (start, step, len) of the source coordinates along one axis.
Progression = tuple[int, int, int]


class _Entry(NamedTuple):
    handle: int
    name: str
    quality: Any
    axes: tuple[Progression, ...]
    # The result with its integer axes kept at length 1 and its new axes
    # dropped, so that it has one axis per source axis.
    data: npt.NDArray[Any]
    applied: dict[str, Any]


class Lookup(NamedTuple):
    """What a request found: the answer on a hit, and its resolved axes."""

    hit: npt.NDArray[Any] | None
    applied: dict[str, Any] | None
    axes: list[tuple[Any, ...]] | None


_MISS = Lookup(None, None, None)


Box = tuple[tuple[int, ...], tuple[int, ...]]


class _Boxes:
    """Where one dataset's entries at one quality lie, to find candidates without a scan.

    An entry can only answer a request inside its bounding box. Each is filed
    under the cells it touches in a grid whose cells are the smallest power of
    two wider than the box, at most two per axis; a request looks in the cell
    its corner falls in, one per grid in use. Trying every entry cost N^2 over
    a gather of N blocks.
    """

    def __init__(self) -> None:
        self.boxes: dict[int, Box] = {}
        self.cells: dict[tuple[int, tuple[int, ...]], set[int]] = {}
        # Entries per grid, so a lookup only visits the grids in use.
        self.levels: dict[int, int] = {}

    def add(self, entry_id: int, box: Box) -> None:
        self.boxes[entry_id] = box
        level = _level(box)
        self.levels[level] = self.levels.get(level, 0) + 1
        for cell in _cells(box, level):
            self.cells.setdefault((level, cell), set()).add(entry_id)

    def remove(self, entry_id: int) -> None:
        box = self.boxes.pop(entry_id)
        level = _level(box)
        self.levels[level] -= 1
        if not self.levels[level]:
            del self.levels[level]
        for cell in _cells(box, level):
            filed = self.cells[level, cell]
            filed.discard(entry_id)
            if not filed:
                del self.cells[level, cell]

    def holding(self, box: Box) -> list[int]:
        """Entries whose box holds `box`."""
        near: set[int] = set()
        for level in self.levels:
            near |= self.cells.get((level, tuple(v >> level for v in box[0])), set())
        return [i for i in near if _within(box, self.boxes[i])]

    def inside(self, box: Box) -> list[int]:
        """Entries whose box lies within `box`."""
        top = _level(box)
        levels = [level for level in self.levels if level <= top]
        cells = [(level, _cells(box, level)) for level in levels]
        if sum(len(c) for _, c in cells) > len(self.boxes):
            # A box wide against the entries; trying them all is cheaper.
            pool: set[int] | dict[int, Box] = self.boxes
        else:
            pool = set().union(*(self.cells.get((lv, c), ()) for lv, cs in cells for c in cs))
        return [i for i in pool if _within(self.boxes[i], box)]


def _level(box: Box) -> int:
    """log2 of the cell side for a box: the smallest power of two above its width."""
    return max((h - lo for lo, h in zip(*box, strict=True)), default=0).bit_length()


def _cells(box: Box, level: int) -> list[tuple[int, ...]]:
    lo, hi = box
    return list(
        itertools.product(
            *(range(a >> level, (b >> level) + 1) for a, b in zip(lo, hi, strict=True))
        )
    )


def _within(inner: Box, outer: Box) -> bool:
    return all(o <= i for o, i in zip(outer[0], inner[0], strict=True)) and all(
        i <= o for i, o in zip(inner[1], outer[1], strict=True)
    )


class Cache:
    """A byte-bounded LRU of transferred results, shared by a client's arrays.

    Holds the results themselves, which are read-only, so storing one copies
    nothing. The bound counts what the cache refers to; a result the caller
    still holds stays in memory after it is evicted.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._lock = threading.Lock()
        # Least recently used first.
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._boxes: dict[tuple[int, str, Any], _Boxes] = {}
        self._next_id = 0
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def lookup(
        self, handle: int, name: str, shape: tuple[int, ...], dtype: str, key: Key, quality: Any
    ) -> Lookup:
        """Answer `key` from an entry, or say how it resolved for `store`."""
        if self.capacity == 0:
            return _MISS
        try:
            _, _, axes = _aex.resolve(shape, dtype, key)
        except AexError:
            # The server raises the error the caller expects.
            return _MISS
        wanted = [_as_int64(axis) for axis in axes]
        quality = _quality_key(quality)
        with self._lock:
            best = None
            boxes = self._boxes.get((handle, name, quality))
            bounds = _wanted_box(wanted)
            if boxes is None:
                candidates: list[int] = []
            elif bounds is None:
                # An empty request fits anywhere; rare enough to try every entry.
                candidates = list(boxes.boxes)
            else:
                candidates = boxes.holding(bounds)
            for entry_id in candidates:
                entry = self._entries[entry_id]
                if best is not None and entry.data.nbytes >= best[1].data.nbytes:
                    continue
                if all(
                    _contains(have, want) for have, want in zip(entry.axes, wanted, strict=True)
                ):
                    best = (entry_id, entry)
            if best is None:
                self._misses += 1
                return Lookup(None, None, wanted)
            self._entries.move_to_end(best[0])
            self._hits += 1
        entry = best[1]
        # A transfer of a single element is a 0-d array, not a numpy scalar.
        hit = np.asarray(entry.data[_translate(key, entry.axes, wanted)])
        hit.flags.writeable = False
        return Lookup(hit, entry.applied, wanted)

    def store(
        self,
        handle: int,
        name: str,
        quality: Any,
        axes: list[tuple[Any, ...]] | None,
        out: npt.NDArray[Any],
        applied: dict[str, Any],
    ) -> None:
        """Keep `out`, the result of a request `lookup` missed."""
        if axes is None or out.nbytes > self.capacity:
            return
        if any(axis[0] == "fancy" for axis in axes):
            # Index arrays pick points, not a product of axes.
            return
        progressions = tuple(_progression(axis) for axis in axes)
        data = out.reshape([n for _, _, n in progressions])
        entry = _Entry(handle, name, _quality_key(quality), progressions, data, applied)
        box = _box(progressions)
        with self._lock:
            boxes = self._boxes.get(entry[:3])
            if boxes is None:
                boxes = self._boxes[entry[:3]] = _Boxes()
            # An entry the new one covers would never be the smallest to answer.
            for entry_id in boxes.inside(box):
                old = self._entries[entry_id]
                if all(
                    _contains(new, ("range", s, n, k))
                    for new, (s, k, n) in zip(progressions, old.axes, strict=True)
                ):
                    self._remove(entry_id)
            boxes.add(self._next_id, box)
            self._entries[self._next_id] = entry
            self._next_id += 1
            self._bytes += data.nbytes
            while self._bytes > self.capacity:
                self._remove(next(iter(self._entries)))
                self._evictions += 1

    def drop(self, handle: int) -> None:
        """Forget a file's entries, when it is closed."""
        with self._lock:
            for entry_id, entry in list(self._entries.items()):
                if entry.handle == handle:
                    self._remove(entry_id)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "entries": len(self._entries),
                "bytes": self._bytes,
            }

    def _remove(self, entry_id: int) -> None:
        entry = self._entries.pop(entry_id)
        self._bytes -= entry.data.nbytes
        # An emptied group stays: store may be about to add to it.
        self._boxes[entry[:3]].remove(entry_id)


def _box(axes: tuple[Progression, ...]) -> Box:
    """The lowest and highest source coordinate of an entry along each axis."""
    ends = [(start, start + step * (length - 1)) for start, step, length in axes]
    return tuple(min(e) for e in ends), tuple(max(e) for e in ends)


def _wanted_box(wanted: list[tuple[Any, ...]]) -> Box | None:
    """The box a request spans, or None if it is empty along some axis."""
    lo, hi = [], []
    for axis in wanted:
        if axis[0] == "point":
            first = last = axis[1]
        elif axis[0] == "range":
            _, start, length, step = axis
            if length == 0:
                return None
            first, last = start, start + step * (length - 1)
        else:
            if axis[1].size == 0:
                return None
            first, last = int(axis[1].min()), int(axis[1].max())
        lo.append(min(first, last))
        hi.append(max(first, last))
    return tuple(lo), tuple(hi)


def _quality_key(quality: dict[str, Any] | None) -> Any:
    return None if quality is None else tuple(sorted(quality.items()))


def _as_int64(axis: tuple[Any, ...]) -> tuple[Any, ...]:
    # Unsigned indices would wrap when an offset is subtracted.
    if axis[0] == "fancy":
        return ("fancy", axis[1].astype(np.int64))
    return axis


def _progression(axis: tuple[Any, ...]) -> Progression:
    if axis[0] == "point":
        return (axis[1], 1, 1)
    _, start, length, step = axis
    return (start, step, length)


def _offset(have: Progression, i: int) -> int | None:
    """Where coordinate `i` sits in `have`, if it is one of its coordinates."""
    start, step, length = have
    position, rest = divmod(i - start, step)
    return position if rest == 0 and 0 <= position < length else None


def _contains(have: Progression, want: tuple[Any, ...]) -> bool:
    kind = want[0]
    if kind == "point":
        return _offset(have, want[1]) is not None
    if kind == "range":
        _, start, length, step = want
        if length == 0:
            return True
        last = start + step * (length - 1)
        if _offset(have, start) is None or _offset(have, last) is None:
            return False
        # Both ends on the progression and a step that is a multiple of its
        # step put every coordinate in between on it too.
        return bool(length == 1 or step % have[1] == 0)
    indices = want[1]
    if indices.size == 0:
        return True
    start, step, length = have
    lo, hi = sorted((start, start + step * (length - 1)))
    if indices.min() < lo or indices.max() > hi:
        return False
    return bool(((indices - start) % step == 0).all())


def _translate(key: Key, have: tuple[Progression, ...], wanted: list[tuple[Any, ...]]) -> Key:
    """`key` rewritten for the entry, with the same structure.

    Each entry keeps its kind and position, and so does every ellipsis and new
    axis: where numpy puts the dimension of an index array depends on nothing
    else, so the result comes out in the order `dataset[key]` would have.
    """
    consuming = sum(1 for k in key if k is not None and k is not Ellipsis)
    implied = len(have) - consuming
    axis = 0
    out: list[Any] = []

    def take() -> Any:
        nonlocal axis
        rewritten = _rewrite(have[axis], wanted[axis])
        axis += 1
        return rewritten

    for k in key:
        if k is None:
            out.append(None)
        elif k is Ellipsis:
            out.extend(take() for _ in range(implied))
            # Kept, standing for no axes now, because it still separates.
            out.append(Ellipsis)
        else:
            out.append(take())
    while axis < len(have):
        out.append(take())
    return tuple(out)


def _rewrite(have: Progression, want: tuple[Any, ...]) -> Any:
    start, step, _ = have
    kind = want[0]
    if kind == "point":
        return (want[1] - start) // step
    if kind == "range":
        _, first, length, by = want
        if length == 0:
            return slice(0, 0)
        at = (first - start) // step
        by = by // step if length > 1 else 1
        stop = at + by * length
        return slice(at, None if stop < 0 else stop, by)
    return (want[1] - start) // step
