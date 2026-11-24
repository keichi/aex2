"""Use case 3 pilot: estimate a distribution from random blocks and compare with the full field.

No AEX2: blocks are cut from the local array, as a gather would return them. For each
block size and sampled fraction, reports the bytes a client would fetch and how far the
estimate is from the full-field distribution (L1 over the histogram, and the error of a
far-tail quantile, which needs more samples than the bulk).

- nyx-logrho: 1-D PDF of log10 baryon density.
- miranda Q-R: joint PDF of the velocity-gradient invariants; blocks carry one extra
  voxel on each side so central differences at their interior match the full field's.

Usage: python usecases/sdrbench/sampling.py [data_dir]   (default usecases/data/sdrbench)
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

src = Path(
    sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "sdrbench"
)
BLOCKS = [4, 8, 16, 32]
FRACTIONS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
SEEDS = 5
TAIL_Q = 0.999
BINS = 100
BATCH_POINTS = 4_000_000  # bounds the memory of one batch of blocks


def qr(comps, interior):
    """Q and R at the interior of arrays whose last three axes are space."""
    axes = tuple(range(comps[0].ndim - 3, comps[0].ndim))
    # A[i][j] = d u_i / d x_j, axis 0 of a block is z, so x_j runs over the reversed axes.
    A = [[np.gradient(u, axis=ax)[interior] for ax in reversed(axes)] for u in comps]
    A2 = [[sum(A[i][k] * A[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    Q = -0.5 * sum(A2[i][i] for i in range(3))
    R = -sum(A2[i][k] * A[k][i] for i in range(3) for k in range(3)) / 3
    return Q, R


def blocks(arrs, origins, b, g):
    """Cut (n, b+2g, b+2g, b+2g) blocks at the given interior origins from each array."""
    o = np.arange(-g, b + g)
    z = origins[:, 0, None, None, None] + o[None, :, None, None]
    y = origins[:, 1, None, None, None] + o[None, None, :, None]
    x = origins[:, 2, None, None, None] + o[None, None, None, :]
    return [a[z, y, x] for a in arrs]


def run(name, arrs, g, values, edges, tail_ref):
    """values(blocks) -> tuple of 1-D sample arrays matching edges."""
    shape = arrs[0].shape
    total_points = np.prod([s - 2 * g for s in shape])
    whole_bytes = sum(a.nbytes for a in arrs)
    ref = hist(values_full[name], edges)
    ref /= ref.sum()
    rows = []
    for b in BLOCKS:
        for f in FRACTIONS:
            n = max(1, int(round(f * total_points / b**3)))
            l1s, tails = [], []
            t0 = time.time()
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                hi = np.array(shape) - g - b
                origins = rng.integers(g, hi + 1, size=(n, 3))
                h = np.zeros_like(ref)
                tail_samples = []
                per = max(1, BATCH_POINTS // (b + 2 * g) ** 3)
                for s in range(0, n, per):
                    vals = values(blocks(arrs, origins[s : s + per], b, g))
                    h += hist(vals, edges)
                    tail_samples.append(vals[0])
                p = h / h.sum()
                l1s.append(float(np.abs(p - ref).sum()))
                tq = float(np.quantile(np.concatenate(tail_samples), TAIL_Q))
                tails.append(abs(tq - tail_ref) / abs(tail_ref))
            fetched = n * (b + 2 * g) ** 3 * sum(a.itemsize for a in arrs)
            row = dict(
                field=name,
                block=b,
                target=f,
                n_blocks=n,
                point_frac=n * b**3 / total_points,
                bytes=fetched,
                bytes_frac=fetched / whole_bytes,
                l1_mean=float(np.mean(l1s)),
                l1_std=float(np.std(l1s)),
                tail_relerr_mean=float(np.mean(tails)),
            )
            rows.append(row)
            print(
                f"{name} b={b:2d} f={f:.0e} n={n:7d} bytes={row['bytes_frac']:.4f} "
                f"L1={row['l1_mean']:.4f}±{row['l1_std']:.4f} tail={row['tail_relerr_mean']:.4f} "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
    return rows


def hist(vals, edges):
    if len(edges) == 1:
        return np.histogram(vals[0].ravel(), bins=edges[0])[0].astype("f8")
    return np.histogram2d(vals[0].ravel(), vals[1].ravel(), bins=edges)[0]


values_full = {}
results = []

# Nyx: the values themselves, no ghost.
rho = np.load(src / "nyx-logrho.npy")
values_full["nyx-logrho"] = (rho,)
lo, hi = np.quantile(rho, [0.0005, 0.9995])
edges = [np.linspace(lo, hi, BINS + 1)]
results += run("nyx-logrho", [rho], 0, lambda bl: (bl[0],), edges, float(np.quantile(rho, TAIL_Q)))
del rho, values_full["nyx-logrho"]

# Miranda: Q-R from the three velocity components, scaled by the full field.
u = [np.load(src / f"miranda-v{c}.npy") for c in "xyz"]
inner = (slice(1, -1),) * 3
Q, R = qr(u, inner)
# Only the shape is compared, so any fixed scale will do; mean |Q| is cheap.
scale = float(np.mean(np.abs(Q)))
Qn, Rn = Q / scale, R / scale**1.5
del Q, R
qlo, qhi = np.quantile(Qn, [0.0005, 0.9995])
rlo, rhi = np.quantile(Rn, [0.0005, 0.9995])
edges = [np.linspace(qlo, qhi, BINS + 1), np.linspace(rlo, rhi, BINS + 1)]
values_full["miranda-QR"] = (Qn, Rn)
tail_ref = float(np.quantile(Qn, TAIL_Q))
del Qn, Rn


def qr_blocks(bl):
    q, r = qr(bl, (slice(None), slice(1, -1), slice(1, -1), slice(1, -1)))
    return (q / scale, r / scale**1.5)


results += run("miranda-QR", u, 1, qr_blocks, edges, tail_ref)

# On the VMs results go outside the repository copy, which sync.sh --delete rewrites.
out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / "sampling.json").write_text(json.dumps(results, indent=1))
