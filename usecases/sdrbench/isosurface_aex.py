"""Use case 2 through AEX2: extract an isosurface from only the blocks that contain it.

For each field: build a min/max table over the blocks with reduce_many (two round trips),
pick the blocks whose range holds the isovalue, gather them with their +1 overlap, run
marching cubes per block. Then move the isovalue and fetch only the newly picked blocks,
with the result cache holding the rest. Baseline: download the whole field and run
marching cubes once.

Usage: python usecases/sdrbench/isosurface_aex.py [host:port] [label]
"""

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

import aex

URL = sys.argv[1] if len(sys.argv) > 1 else "192.168.100.207:50291"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "native"
BLOCKS = [8, 16, 32]
# Two isovalues per field: the second is the "moved" one. Nyx and Isabel take value
# quantiles; Miranda sits on plateaus at 1 and 3, so its interface values.
ISOS = {"nyx-logrho": (0.99, 0.98), "isabel-QVAPOR": (0.99, 0.98), "miranda-density": (2.0, 2.5)}


def writable(a):
    # AEX2 hands out read-only results; skimage's Cython wants a writable buffer
    # though it only reads. The arrays own their memory, so the flag can be lifted.
    a.flags.writeable = True
    return a


def minmax_table(arr, b):
    """(nz, ny, nx, 2) min and max per block, each over the block and one more voxel.

    Marching-cubes cells straddle block faces; a surface between two blocks that
    each miss the isovalue would be lost without the overlap.
    """
    # Cells exist only up to shape - 1, so blocks start below that.
    n = [-(-(s - 1) // b) for s in arr.shape]
    origins = itertools.product(*(range(0, k * b, b) for k in n))
    keys = [tuple(slice(o, o + b + 1) for o in org) for org in origins]
    lo = np.array(arr.reduce_many(np.min, keys)).reshape(n)
    hi = np.array(arr.reduce_many(np.max, keys)).reshape(n)
    return np.stack([lo, hi], axis=-1)


def warm(arr):
    # A fresh connection sends little until TCP slow start opens its window, which at
    # long RTT costs a few round trips on the first big request. A user keeps one client,
    # so prime the control plane (a reduce_many over 4096 selections) and the data
    # connections (64 MiB through read_into, which bypasses the cache) before timing.
    keys = [tuple(slice(k % s, k % s + 1) for s in arr.shape) for k in range(4096)]
    arr.reduce_many(np.max, keys)
    n = min(arr.shape[0], max(1, (64 << 20) // (arr.nbytes // arr.shape[0])))
    arr.read_into(np.empty((n, *arr.shape[1:]), arr.dtype), np.s_[:n])


def surface(arr, table, b, iso, fetched):
    """Triangles of the iso surface from the picked blocks; fills `fetched` as a set of origins."""
    lo, hi = table[..., 0], table[..., 1]
    picked = [tuple(int(v) * b for v in idx) for idx in np.argwhere((lo <= iso) & (hi >= iso))]
    keys = [tuple(slice(o, o + b + 1) for o in org) for org in picked]
    new = sum(org not in fetched for org in picked)
    fetched.update(picked)
    t = time.perf_counter()
    blocks = arr.gather(keys)
    t_fetch = time.perf_counter() - t
    tris = 0
    for blk in blocks:
        # Flat blocks that only touch the value at one corner have no full cell.
        if min(blk.shape) >= 2 and blk.min() <= iso <= blk.max():
            try:
                _, f, _, _ = marching_cubes(writable(blk), iso)
                tris += len(f)
            except (ValueError, RuntimeError):
                pass
    return dict(
        picked=len(picked),
        new=new,
        fetch_s=t_fetch,
        total_s=time.perf_counter() - t,
        tris=tris,
        bytes=sum(k.nbytes for k in blocks),
    )


rows = []
for name, (q1, q2) in ISOS.items():
    # The isovalues come from the full field; a user would pick them from a histogram.
    with aex.Client(URL) as c:
        arr = c.open(f"sdrbench/{name}.npy")["array"]
        warm(arr)
        t = time.perf_counter()
        whole = writable(arr[...])
        t_dl = time.perf_counter() - t
        isos = (
            [q1, q2]
            if name == "miranda-density"
            else [float(np.quantile(whole, q)) for q in (q1, q2)]
        )
        t = time.perf_counter()
        _, f, _, _ = marching_cubes(whole, isos[0])
        rows.append(
            dict(
                field=name,
                block=None,
                iso=isos[0],
                step="whole",
                fetch_s=t_dl,
                total_s=t_dl + time.perf_counter() - t,
                tris=len(f),
                bytes=whole.nbytes,
                label=LABEL,
            )
        )
        print(name, "whole", f"{t_dl:.2f}s fetch", len(f), "tris", flush=True)
        del whole
    for b in BLOCKS:
        # A fresh client per block size, so the cache starts empty.
        with aex.Client(URL, cache_bytes=4 << 30) as c:
            arr = c.open(f"sdrbench/{name}.npy")["array"]
            warm(arr)
            t = time.perf_counter()
            table = minmax_table(arr, b)
            t_table = time.perf_counter() - t
            fetched = set()
            for step, iso in (("first", isos[0]), ("moved", isos[1])):
                r = surface(arr, table, b, iso, fetched)
                r.update(field=name, block=b, iso=iso, step=step, table_s=t_table, label=LABEL)
                rows.append(r)
                print(
                    name,
                    f"b={b:2d} {step:5s} picked={r['picked']:6d} new={r['new']:6d} "
                    f"bytes={r['bytes'] / 2**20:.1f}MiB fetch={r['fetch_s']:.2f}s "
                    f"total={r['total_s']:.2f}s tris={r['tris']}",
                    flush=True,
                )

# On the VMs results go outside the repository copy, which sync.sh --delete rewrites.
out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / f"isosurface_aex-{LABEL}.json").write_text(json.dumps(rows, indent=1))
