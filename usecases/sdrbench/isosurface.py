# /// script
# dependencies = ["numpy", "scikit-image", "scipy", "h5py", "hdf5plugin"]
# ///
"""Pilot: how much of a field an isosurface touches, and how lossy coding moves it.

1. Active-block fraction: blocks whose [min, max] straddles the isovalue.
2. Surface error under SZ3 / ZFP absolute bounds (via hdf5plugin filters in memory):
   symmetric Hausdorff and mean vertex distance, triangle count, compression ratio.
"""

import json
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

D = (
    sys.argv[1]
    if len(sys.argv) > 1
    else str(Path(__file__).resolve().parents[1] / "data" / "sdrbench")
)
FIELDS = {
    "nyx-logrho": ("nyx-logrho.f32", (512, 512, 512), "<f4"),
    "miranda-density": ("miranda-density.d64", (256, 384, 384), "<f8"),
    "isabel-QVAPOR": ("isabel-QVAPOR.f32", (100, 500, 500), "<f4"),
}
BLOCKS = [8, 16, 32, 64]
REL_BOUNDS = [1e-2, 1e-3, 1e-4]  # times value range, the SDRBench convention
QUANTILES = [0.5, 0.9, 0.99]
# Miranda sits on two plateaus (1 and 3); quantiles land on a plateau, so use the interface.
FIXED = {"miranda-density": [1.5, 2.0, 2.5]}


def load(name):
    f, shape, dt = FIELDS[name]
    a = np.fromfile(f"{D}/{f}", dtype=dt).reshape(shape)
    return a


def block_minmax(a, b):
    # Pad up to a multiple of b with edge values so partial blocks count too.
    pad = [(0, (-s) % b) for s in a.shape]
    p = np.pad(a, pad, mode="edge")
    nz, ny, nx = (s // b for s in p.shape)
    v = p.reshape(nz, b, ny, b, nx, b)
    return v.min(axis=(1, 3, 5)), v.max(axis=(1, 3, 5))


def active_fraction(a, iso, b):
    # Neighbouring blocks share a face for marching cubes; a half-open test
    # per block plus one-cell overlap is what a real reader would fetch.
    lo, hi = block_minmax(a, b)
    act = (lo <= iso) & (hi >= iso)
    return float(act.mean())


def roundtrip(a, filt):
    with h5py.File("mem.h5", "w", driver="core", backing_store=False) as h:
        chunks = tuple(min(s, 64) for s in a.shape)
        ds = h.create_dataset("x", data=a, chunks=chunks, **filt)
        out = ds[...]
        stored = ds.id.get_storage_size()
    return out, a.nbytes / stored


def surface(a, iso):
    v, f, _, _ = marching_cubes(a, iso)
    return v, f


def dist(v1, v2):
    # Subsample for speed: Hausdorff on up to 400k points each way.
    rng = np.random.default_rng(0)
    s1 = v1[rng.choice(len(v1), min(len(v1), 400_000), replace=False)]
    s2 = v2[rng.choice(len(v2), min(len(v2), 400_000), replace=False)]
    d12, _ = cKDTree(v2).query(s1, workers=-1)
    d21, _ = cKDTree(v1).query(s2, workers=-1)
    d = np.concatenate([d12, d21])
    return float(d.max()), float(d.mean()), float((d <= 0.5).mean())


if __name__ == "__main__":
    res = {"active": [], "lossy": []}
    for name in sys.argv[2:] or FIELDS:
        a = load(name)
        rng_ = float(a.max() - a.min())
        isos = FIXED.get(name) or [float(np.quantile(a, q)) for q in QUANTILES]
        for q, iso in zip(QUANTILES, isos, strict=True):
            for b in BLOCKS:
                fr = active_fraction(a, iso, b)
                res["active"].append(dict(field=name, q=q, iso=iso, block=b, frac=fr))
                print(name, f"q={q}", f"b={b}", f"active={fr:.3f}", flush=True)
        iso = isos[1]  # the 0.9 quantile surface for the error study
        v0, f0 = surface(a, iso)
        for rb in REL_BOUNDS:
            eb = rb * rng_
            for codec, filt in [
                ("sz3", hdf5plugin.SZ3(absolute=eb)),
                ("zfp", hdf5plugin.Zfp(accuracy=eb)),
            ]:
                t = time.time()
                r, ratio = roundtrip(a, filt)
                err = float(np.abs(r.astype(np.float64) - a).max())
                v, f = surface(r, iso)
                h, m, w = dist(v0, v)
                row = dict(
                    field=name,
                    codec=codec,
                    rel=rb,
                    abs=eb,
                    ratio=ratio,
                    maxerr=err,
                    hausdorff=h,
                    mean=m,
                    within05=w,
                    tris=len(f),
                    tris0=len(f0),
                )
                res["lossy"].append(row)
                print(row, f"{time.time() - t:.1f}s", flush=True)
                if rb == 1e-3:
                    np.save(f"{name}-{codec}.npy", r)
        np.save(f"{name}-iso.npy", np.array([iso, rng_]))

    json.dump(res, open(f"results-{'-'.join(sys.argv[2:]) or 'all'}.json", "w"), indent=1)
