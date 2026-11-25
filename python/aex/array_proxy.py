"""ArrayProxy: a remote array that indexes like a numpy array."""

import inspect
import math
import operator
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt

from . import _aex
from .cache import Lookup
from .errors import AexError, AexFallbackError, AexFallbackWarning, AexQualityWarning

if TYPE_CHECKING:
    from .client import Client

__all__ = ["ArrayProxy", "QualityView", "set_fallback_policy", "set_fallback_threshold"]


def _attrs_from_wire(raw: dict[str, Any]) -> dict[str, Any]:
    """Decode what the extension returns: text as is, numbers as numpy.

    A scalar attribute comes back as a numpy scalar rather than a 0-d array,
    so ``_FillValue`` compares and casts the way h5py's does.
    """
    out: dict[str, Any] = {}
    for name, value in raw.items():
        if isinstance(value, str):
            out[name] = value
        else:
            descr, shape, data = value
            array = np.frombuffer(data, dtype=descr).reshape(shape)
            out[name] = array[()] if array.ndim == 0 else array
    return out


FallbackPolicy = Literal["warn", "allow", "error"]

_fallback_policy: FallbackPolicy = "warn"
_fallback_threshold = 64 * 1024 * 1024


def set_fallback_policy(policy: FallbackPolicy) -> None:
    """What to do when a numpy function has to download an array.

    ``"warn"`` warns above the threshold, ``"allow"`` stays silent, and
    ``"error"`` refuses every such download.
    """
    global _fallback_policy
    if policy not in ("warn", "allow", "error"):
        raise ValueError(f"unknown fallback policy {policy!r}")
    _fallback_policy = policy


def set_fallback_threshold(nbytes: int) -> None:
    """Downloads larger than this warn under the ``"warn"`` policy."""
    global _fallback_threshold
    _fallback_threshold = operator.index(nbytes)


Key = tuple[Any, ...]

# A gather batch holds at most the server's default max_transfers_per_session
# selections that need a plan (more would evict their own plans before they are
# fetched), and small ones up to inline bytes that one reply carries (under half
# the default 4 MiB message, which the server keeps for them). Small selections
# hold no plan, so 4^3 blocks no longer cost a round trip per 64.
_GATHER_PLANS = 1024
_GATHER_INLINE_BYTES = 1 << 20
_GATHER_MAX = 4096

# The server's default inline_limit_bytes, past which it refuses a reduction.
_INLINE_LIMIT = 64 * 1024

# Selections per reduce_many call, and the result bytes one reply may carry:
# half the server's default 4 MiB message, which it keeps for results.
_REDUCE_BATCH = 4096
_REDUCE_BATCH_BYTES = 2 << 20
_REDUCE_IN_FLIGHT = 4

# numpy functions the server computes, by the name it knows them by.
_SERVER_FUNCTIONS: dict[Callable[..., Any], str] = {
    getattr(np, name): name
    for name in (
        "sum",
        "prod",
        "mean",
        "max",
        "min",
        "std",
        "var",
        "all",
        "any",
        "argmax",
        "argmin",
        "nansum",
        "nanmean",
        "nanmax",
        "nanmin",
    )
}
_SERVER_FUNCTIONS[np.amax] = "max"
_SERVER_FUNCTIONS[np.amin] = "min"
_SERVER_ARGUMENTS = {"axis", "keepdims", "ddof"}

# Returned by a reduction that has to run locally instead.
_LOCAL = object()


class ArrayProxy:
    """An array on the server. Indexing it transfers the selection.

    ``arr[key]`` takes what numpy takes, integers, slices, ``...``, ``None``
    and integer or boolean arrays, and gives back a read-only ndarray.

    ``arr.view[key]`` is a proxy for a selection that transfers nothing, so
    that ``np.sum(arr.view[0:100])`` reads 100 rows on the server. Such a proxy
    reports ``is_view``, and only reductions and indexing work on it.

    These numpy functions run on the server, and only the result is sent:
    ``sum``, ``prod``, ``mean``, ``max``, ``min``, ``std``, ``var``, ``all``,
    ``any``, ``argmax``, ``argmin``, and the ``nan`` forms of sum, mean, max
    and min. Only ``axis``, ``keepdims`` and ``ddof`` go with them, and only
    results under 64 KiB. Anything else downloads the array and computes it
    here; ``set_fallback_policy`` says how loudly.
    """

    def __init__(
        self,
        client: "Client",
        handle: int,
        name: str,
        dtype: str,
        shape: tuple[int, ...],
        key: Key | None = None,
        attrs: dict[str, Any] | None = None,
        source_shape: tuple[int, ...] | None = None,
    ) -> None:
        self._client = client
        self._native = client._native
        self.handle = handle
        self.name = name
        self.dtype = np.dtype(dtype)
        self.shape = shape
        # The selection of the array this is a view of, in wire form.
        self._key = key
        # The shape of the dataset itself, which a view's key applies to.
        self._source_shape = shape if source_shape is None else source_shape
        # Fetched on first use when whoever built this proxy had none.
        self._attrs = attrs

    @property
    def attrs(self) -> dict[str, Any]:
        """The array's HDF5/netCDF attributes. Empty for a format without any."""
        if self._attrs is None:
            self._attrs = _attrs_from_wire(self._native.get_item(self.handle, self.name)[1])
        return self._attrs

    @property
    def view(self) -> "_Viewer":
        """Select without transferring: ``arr.view[key]``."""
        self._require_base("view")
        return _Viewer(self)

    @property
    def is_view(self) -> bool:
        """Whether this is a selection of an array rather than the array."""
        return self._key is not None

    def _wire_key(self, whole: Key) -> Key:
        """This proxy's selection, or `whole` if it stands for the array."""
        return whole if self._key is None else self._key

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        """What the whole array would take, were all of it transferred."""
        return self.size * self.dtype.itemsize

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self) -> Iterator[npt.NDArray[Any]]:
        if self.is_view:
            yield from self[...]
            return
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, key: Any) -> npt.NDArray[Any]:
        """Transfer a selection. The result is read-only.

        A view is transferred whole and ``key`` applied to it here, since the
        server cannot select from a selection.
        """
        if self.is_view:
            _check_fallback(f"indexing {self!r}", self.nbytes)
            return np.asarray(self._fetch_all()[key])
        return self._read(key, None)[0]

    def _read(
        self, key: Any, quality: dict[str, Any] | None
    ) -> tuple[npt.NDArray[Any], dict[str, Any]]:
        return self._fetch(_to_wire(key, self.shape), quality)

    def _fetch_all(self) -> npt.NDArray[Any]:
        return self._fetch(self._wire_key((Ellipsis,)), None)[0]

    def _lookup(self, wire_key: Key, quality: dict[str, Any] | None) -> Lookup:
        return self._client._cache.lookup(
            self.handle, self.name, self._source_shape, self.dtype.str, wire_key, quality
        )

    def _fetch(
        self, wire_key: Key, quality: dict[str, Any] | None
    ) -> tuple[npt.NDArray[Any], dict[str, Any]]:
        """Transfer a selection, or cut it out of one already transferred.

        Returns the result and the quality the server applied to it.
        """
        found = self._lookup(wire_key, quality)
        if found.hit is not None and found.applied is not None:
            return found.hit, found.applied
        plan = self._native.prepare(self.handle, self.name, wire_key, quality)
        # Shape and dtype are the server's answer, not worked out here.
        out = np.empty(plan.shape, dtype=plan.dtype)
        self._native.fill(plan, self.handle, self.name, wire_key, out)
        out.flags.writeable = False
        applied = plan.applied_quality
        self._client._cache.store(self.handle, self.name, quality, found.axes, out, applied)
        return out, applied

    def at(
        self,
        *,
        dtype: npt.DTypeLike | None = None,
        abs_error: float | None = None,
        rel_error: float | None = None,
        codec: str | None = None,
    ) -> "QualityView":
        """A view that asks the server for a cheaper encoding of the data.

        Give at most one of: ``dtype`` to narrow the elements, or ``abs_error``
        / ``rel_error`` for lossy compression. A server that cannot do it sends
        the exact data and the view warns; ``applied_quality`` says what was
        done. To take every n-th element, slice with a step instead: that is an
        ordinary selection and needs no quality at all.

        ``dtype`` narrows float64 to float32 or float32 to float16. Of the
        error bounds only ``abs_error`` is implemented, on float32 and float64,
        and only by a server and an extension module built with the ``sz`` or
        ``zfp`` feature. A bound relative to the value range would have to
        mean the range of the whole selection, and a compressed block only ever
        sees its own.

        ``codec`` names how the bytes travel. ``"sz"`` and ``"zfp"`` carry an
        error bound, and left out the server uses whichever it was built with.
        ``"gzip"`` goes with no quality at all: the data is exact and only the
        wire is smaller. It is there as a baseline, and an error bound beats it
        by more than an order of magnitude on real data.
        ``applied_quality["codec"]`` says what was actually used.
        """
        self._require_base("at")
        quality: dict[str, Any] = {}
        if dtype is not None:
            quality["dtype"] = np.dtype(dtype).newbyteorder("<").str
        if abs_error is not None:
            quality["abs_error"] = float(abs_error)
        if rel_error is not None:
            quality["rel_error"] = float(rel_error)
        kinds = {"error" if k.endswith("_error") else k for k in quality}
        if len(kinds) > 1:
            raise ValueError("give at most one of dtype or abs_error / rel_error")
        # The codec is how a quality travels, not which quality it is, so it
        # does not count towards the check above. On its own it means GZIP.
        if codec is not None:
            quality["codec"] = str(codec)
        if not quality:
            raise ValueError("give a dtype, an error bound, or a codec")
        return QualityView(self, quality)

    def read_into(self, out: npt.NDArray[Any], key: Any = Ellipsis) -> None:
        """Transfer a selection into ``out`` without allocating.

        ``out`` must be C-contiguous, writable, of the array's dtype and exactly
        the selection's size; nothing is copied to make it fit. If the transfer
        fails, the contents of ``out`` are undefined.
        """
        self._require_base("read_into")
        wire_key = _to_wire(key, self.shape)
        hit = self._lookup(wire_key, None).hit
        # Anything the transfer would refuse goes to it, for the same error.
        if (
            hit is not None
            and out.flags.c_contiguous
            and out.flags.writeable
            and out.dtype == hit.dtype
            and out.size == hit.size
        ):
            out.reshape(hit.shape)[...] = hit
            return
        # Not stored: the buffer is the caller's to change.
        plan = self._native.prepare(self.handle, self.name, wire_key)
        self._native.fill(plan, self.handle, self.name, wire_key, out)

    def get_async(self, key: Any) -> "Future[npt.NDArray[Any]]":
        """Start transferring a selection and return at once.

        The transfer runs on the client's worker threads; ``result()`` gives
        what ``self[key]`` would have.
        """
        return self._client._submit(self.__getitem__, key)

    def gather(self, keys: Sequence[Any]) -> list[npt.NDArray[Any]]:
        """Transfer several selections, resolving them in one round trip.

        Raises the error of the first selection that fails. The results are
        read-only.
        """
        self._require_base("gather")
        cache = self._client._cache
        results: list[npt.NDArray[Any]] = []
        all_keys = [_to_wire(key, self.shape) for key in keys]
        start = 0
        while start < len(all_keys):
            end = _gather_batch_end(all_keys, start, self.shape, self.dtype.str)
            wire_keys = all_keys[start:end]
            start = end
            found = [self._lookup(wire_key, None) for wire_key in wire_keys]
            batch = [f.hit for f in found]
            missing = [i for i, hit in enumerate(batch) if hit is None]
            if missing:
                missed_keys = [wire_keys[i] for i in missing]
                plans = self._native.prepare_many(self.handle, self.name, missed_keys)
                for plan in plans:
                    if isinstance(plan, BaseException):
                        raise plan
                ready = cast(list[_aex.Plan], plans)
                outs = [np.empty(plan.shape, dtype=plan.dtype) for plan in ready]
                self._native.fill_many(ready, self.handle, self.name, missed_keys, outs)
                for i, plan, out in zip(missing, ready, outs, strict=True):
                    out.flags.writeable = False
                    cache.store(
                        self.handle, self.name, None, found[i].axes, out, plan.applied_quality
                    )
                    batch[i] = out
            results.extend(cast(list[npt.NDArray[Any]], batch))
        return results

    def __array__(
        self, dtype: npt.DTypeLike | None = None, copy: bool | None = None
    ) -> npt.NDArray[Any]:
        data = self._fetch_all()
        if dtype is not None:
            data = data.astype(dtype, copy=False)
        return data.copy() if copy else data

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        name = _SERVER_FUNCTIONS.get(func)
        if name is not None:
            result = self._reduce(func, name, args, kwargs)
            if result is not _LOCAL:
                return result
        args, kwargs = _download(func, (args, kwargs))
        return func(*args, **kwargs)

    def _reduce(
        self, func: Callable[..., Any], name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Run a reduction on the server, or return _LOCAL if it cannot."""
        request = self._reduction(func, args, kwargs)
        if request is _LOCAL:
            return _LOCAL
        wire, cells, ddof = request
        key = self._wire_key(())
        reply = self._native.apply_function(self.handle, self.name, key, name, wire)
        # Past _reduced, this method and __array_function__ to the caller.
        return self._reduced(name, reply, cells, ddof, stacklevel=5)

    def _reduction(
        self, func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """``(wire kwargs, result cells, ddof)`` for the server, or _LOCAL."""
        spec = self._reduction_spec(func, args, kwargs)
        return _LOCAL if spec is _LOCAL else self._sized(spec)

    def _reduction_spec(
        self, func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """``(wire kwargs, reduced axes, result itemsize, ddof)``, or _LOCAL.

        It depends on the rank and type alone, so reduce_many works it out once
        rather than per selection, where binding and probing cost more than the
        round trip saved.
        """
        try:
            params = dict(inspect.signature(func).bind(*args, **kwargs).arguments)
        except TypeError:
            return _LOCAL
        if params.pop("a", None) is not self:
            return _LOCAL
        for default_only in ("dtype", "out"):
            if params.get(default_only, 0) is None:
                del params[default_only]
        if not params.keys() <= _SERVER_ARGUMENTS:
            return _LOCAL

        # numpy itself checks the arguments and names the result's dtype, on an
        # array of the same rank and type with one element.
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            probe = np.asarray(func(np.zeros((1,) * self.ndim, self.dtype), **params))
        axis = params.get("axis")
        if axis is None:
            reduced = set(range(self.ndim))
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            reduced = {operator.index(a) % self.ndim for a in axes}

        wire: dict[str, Any] = {}
        if axis is not None:
            wire["axis"] = (
                tuple(operator.index(a) for a in axis)
                if isinstance(axis, tuple)
                else operator.index(axis)
            )
        if "keepdims" in params:
            wire["keepdims"] = bool(params["keepdims"])
        ddof = params.get("ddof", 0)
        if "ddof" in params:
            wire["ddof"] = int(ddof) if isinstance(ddof, (int, np.integer)) else float(ddof)
        return wire, reduced, probe.dtype.itemsize, ddof

    def _sized(self, spec: tuple[dict[str, Any], set[int], int, Any]) -> Any:
        """``(wire kwargs, result cells, ddof)`` for this shape, or _LOCAL past the inline limit."""
        wire, reduced, itemsize, ddof = spec
        cells = math.prod(n for d, n in enumerate(self.shape) if d not in reduced)
        if cells * itemsize > _INLINE_LIMIT:
            return _LOCAL
        return wire, cells, ddof

    def _reduced(
        self,
        name: str,
        reply: tuple[str, list[int], bytes],
        cells: int,
        ddof: Any,
        stacklevel: int,
    ) -> Any:
        """A server's reduction as numpy would have returned it."""
        descr, shape, data = reply
        out = np.frombuffer(data, dtype=descr).reshape(shape)
        _warn_as_numpy(name, out, self.size // cells if cells else 1, ddof, stacklevel)
        return out[()] if out.ndim == 0 else out.copy()

    def reduce_many(
        self, func: Callable[..., Any], keys: Sequence[Any], **kwargs: Any
    ) -> list[Any]:
        """``[func(arr[key], **kwargs) for key in keys]``, computed on the server.

        One round trip for many selections, where calling ``func`` on each
        view would cost one apiece: a min and max per block, a mean per month.
        ``func`` is one of the reductions the server computes; anything it
        cannot do raises rather than downloading.
        """
        self._require_base("reduce_many")
        name = _SERVER_FUNCTIONS.get(func)
        if name is None:
            raise ValueError(f"{getattr(func, '__name__', func)!r} is not computed on the server")
        views = [self.view[key] for key in keys]
        specs: dict[int, Any] = {}
        for view in views:
            if view.ndim not in specs:
                specs[view.ndim] = view._reduction_spec(func, (view,), kwargs)
        if any(spec is _LOCAL for spec in specs.values()):
            raise ValueError(f"np.{name} with {kwargs} cannot be computed on the server")
        requests = [view._sized(specs[view.ndim]) for view in views]
        if any(r is _LOCAL for r in requests):
            raise ValueError(f"np.{name} with {kwargs} cannot be computed on the server")
        wire = requests[0][0] if requests else {}
        batches: list[tuple[int, int]] = []
        start = 0
        while start < len(views):
            # Bounded by count and by result bytes, which the server's reply has
            # to carry in one message.
            end, nbytes = start, 0
            while end < len(views) and end - start < _REDUCE_BATCH:
                nbytes += requests[end][1] * specs[views[end].ndim][2]
                if nbytes > _REDUCE_BATCH_BYTES and end > start:
                    break
                end += 1
            batches.append((start, end))
            start = end

        def call(start: int, end: int) -> list[Any]:
            keys = [v._wire_key(()) for v in views[start:end]]
            return cast(
                list[Any], self._native.apply_functions(self.handle, self.name, keys, name, wire)
            )

        # A few batches in flight, so that over WAN they do not wait a round trip
        # each; not more, as the server spreads each one over all its cores.
        pending = [self._client._submit(call, *b) for b in batches[:_REDUCE_IN_FLIGHT]]
        results: list[Any] = []
        for k, (start, end) in enumerate(batches):
            replies = pending[k].result()
            if k + _REDUCE_IN_FLIGHT < len(batches):
                pending.append(self._client._submit(call, *batches[k + _REDUCE_IN_FLIGHT]))
            for view, request, reply in zip(
                views[start:end], requests[start:end], replies, strict=True
            ):
                if isinstance(reply, BaseException):
                    raise reply
                results.append(view._reduced(name, reply, request[1], request[2], stacklevel=4))
        return results

    def _require_base(self, what: str) -> None:
        if self.is_view:
            raise TypeError(f"{what} is not supported on a view; use the array it came from")

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        inputs, kwargs = _download(ufunc, (inputs, kwargs))
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __repr__(self) -> str:
        kind = "ArrayProxy view" if self.is_view else "ArrayProxy"
        return f'<{kind} name "{self.name}", shape {self.shape}, type {self.dtype}>'


class _Viewer:
    """What ``ArrayProxy.view`` returns; indexing it makes a view."""

    def __init__(self, array: ArrayProxy) -> None:
        self._array = array

    def __getitem__(self, key: Any) -> ArrayProxy:
        array = self._array
        wire_key = _to_wire(key, array.shape)
        # Resolved with the function the server would have used. Asking the
        # server would cost a round trip, and leave it holding a plan for a
        # transfer that never comes.
        dtype, shape, _ = _aex.resolve(array.shape, array.dtype.str, wire_key)
        # A view is the same dataset, so its attributes are the same ones.
        return ArrayProxy(
            array._client,
            array.handle,
            array.name,
            dtype,
            tuple(shape),
            wire_key,
            array._attrs,
            array.shape,
        )


def _gather_batch_end(keys: list[Key], start: int, shape: tuple[int, ...], dtype: str) -> int:
    """Where a gather batch from `start` ends, within the plans and inline bytes of one reply."""
    plans = inline = 0
    end = start
    while end < len(keys) and end - start < _GATHER_MAX:
        try:
            out_dtype, out_shape, _ = _aex.resolve(shape, dtype, keys[end])
            nbytes = math.prod(out_shape) * np.dtype(out_dtype).itemsize
        except AexError:
            # The server reports it; count it as the costlier kind.
            nbytes = _INLINE_LIMIT + 1
        if nbytes <= _INLINE_LIMIT and inline + nbytes <= _GATHER_INLINE_BYTES:
            inline += nbytes
        elif plans < _GATHER_PLANS:
            plans += 1
        else:
            break
        end += 1
    return end


def _warn_as_numpy(
    name: str, out: npt.NDArray[Any], count: int, ddof: Any, stacklevel: int
) -> None:
    """Warn where numpy would have, which the server cannot."""
    message = None
    if name in ("mean", "var", "std") and count == 0:
        message = "Mean of empty slice."
    elif name in ("var", "std") and count - ddof <= 0:
        message = "Degrees of freedom <= 0 for slice"
    elif name in ("nanmax", "nanmin", "nanmean") and np.isnan(out).any():
        message = "All-NaN slice encountered"
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)


class QualityView:
    """An array read at a requested quality. Made by ``ArrayProxy.at``.

    ``applied_quality`` is None until the first read, then names the
    encoding the server chose and the codec that carried it.
    """

    def __init__(self, array: ArrayProxy, quality: dict[str, Any]) -> None:
        self.array = array
        self.quality = quality
        self.applied_quality: dict[str, Any] | None = None

    def __getitem__(self, key: Any) -> npt.NDArray[Any]:
        """Transfer a selection at this view's quality. The result is read-only."""
        out, applied = self.array._read(key, self.quality)
        if self.applied_quality is None and self._was_refused(applied):
            warnings.warn(
                f"the server cannot apply {self.quality}; the data is exact",
                AexQualityWarning,
                stacklevel=2,
            )
        self.applied_quality = applied
        return out

    def _was_refused(self, applied: dict[str, Any]) -> bool:
        """Whether the server gave back less than asked.

        For a codec alone the codec is the answer; for a quality, exact means
        refused.
        """
        asked_a_quality = any(k != "codec" for k in self.quality)
        if asked_a_quality:
            return bool(applied["encoding"] == "exact")
        return bool(applied.get("codec") != self.quality.get("codec"))

    def __repr__(self) -> str:
        return f"<QualityView of {self.array!r}, quality {self.quality}>"


def _to_wire(key: Any, shape: tuple[int, ...]) -> Key:
    """Turn a numpy key into what the server takes.

    Only spelling is changed here; normalising and checking against the shape
    is `aex-core`'s job, on whichever side runs it. The exception is a boolean
    mask, which becomes one index array per axis it covers and is checked
    against those axes, since it never reaches the wire.
    """
    entries = key if isinstance(key, tuple) else (key,)

    # How many axes each entry consumes, to place the masks.
    converted: list[Any] = []
    widths: list[int] = []
    for entry in entries:
        if entry is None or entry is Ellipsis:
            converted.append(entry)
            widths.append(0)
        elif isinstance(entry, slice):
            converted.append(
                slice(
                    *(
                        None if v is None else operator.index(v)
                        for v in (entry.start, entry.stop, entry.step)
                    )
                )
            )
            widths.append(1)
        elif isinstance(entry, (bool, np.bool_)):
            raise IndexError("a scalar boolean index is not supported")
        elif isinstance(entry, (int, np.integer)):
            converted.append(operator.index(entry))
            widths.append(1)
        else:
            array = np.asarray(entry)
            if array.dtype == np.bool_:
                converted.append(array)
                widths.append(max(array.ndim, 1))
            elif array.dtype.kind in "iu" or array.size == 0:
                if array.ndim == 0:
                    converted.append(int(array))
                elif array.ndim == 1:
                    converted.append(array.astype(np.int64))
                else:
                    raise IndexError(
                        "index arrays with more than one dimension are not supported; "
                        "flatten the array and reshape the result"
                    )
                widths.append(1)
            else:
                raise IndexError(
                    "only integers, slices, ellipsis, None, and integer or boolean "
                    f"arrays are valid indices, not {type(entry).__name__}"
                )

    implied = len(shape) - sum(widths)
    wire: list[Any] = []
    axis = 0
    for entry, width in zip(converted, widths, strict=True):
        if entry is Ellipsis:
            axis += max(implied, 0)
        if isinstance(entry, np.ndarray) and entry.dtype == np.bool_:
            covered = shape[axis : axis + width]
            if entry.shape != covered:
                raise IndexError(
                    f"boolean index of shape {entry.shape} does not match "
                    f"the indexed axes of shape {covered}"
                )
            wire.extend(i.astype(np.int64) for i in np.nonzero(entry))
        else:
            wire.append(entry)
        axis += width
    return tuple(wire)


def _download(func: Any, tree: Any) -> Any:
    """Replace every ArrayProxy in ``tree`` with its data, as the policy allows."""
    proxies: list[ArrayProxy] = []
    _collect(tree, proxies)
    # By proxy rather than by occurrence: np.add(arr, arr) is one transfer.
    unique = {id(proxy): proxy for proxy in proxies}
    nbytes = sum(p.nbytes for p in unique.values())
    _check_fallback(f"np.{getattr(func, '__name__', func)}", nbytes, stacklevel=4)
    return _replace(tree, {at: proxy._fetch_all() for at, proxy in unique.items()})


def _check_fallback(what: str, nbytes: int, stacklevel: int = 3) -> None:
    """Refuse or warn about a download, as the policy says."""
    if _fallback_policy == "error":
        raise AexFallbackError(
            f"{what} is not supported server-side, and the fallback policy forbids "
            f"downloading {nbytes / 2**20:.1f} MiB to compute locally.",
            "REQUEST",
        )
    if _fallback_policy == "warn" and nbytes > _fallback_threshold:
        warnings.warn(
            f"{what} is not supported server-side.\n"
            f"  Downloading {nbytes / 2**20:.1f} MiB to compute locally.\n"
            "  Use arr[...] explicitly to silence, or set aex.set_fallback_policy(...).",
            AexFallbackWarning,
            stacklevel=stacklevel,
        )


def _collect(tree: Any, found: list[ArrayProxy]) -> None:
    if isinstance(tree, ArrayProxy):
        found.append(tree)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            _collect(item, found)
    elif isinstance(tree, dict):
        for item in tree.values():
            _collect(item, found)


def _replace(tree: Any, data: dict[int, npt.NDArray[Any]]) -> Any:
    if isinstance(tree, ArrayProxy):
        return data[id(tree)]
    if isinstance(tree, (list, tuple)):
        return type(tree)(_replace(item, data) for item in tree)
    if isinstance(tree, dict):
        return {key: _replace(item, data) for key, item in tree.items()}
    return tree
