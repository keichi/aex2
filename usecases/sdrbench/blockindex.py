"""Precompute per-block min/max tables for the isosurface use case, next to each field.

Stands in for a batched reduction until AEX2 can compute them in one round trip.
A block [o, o+b) is summarised over [o, o+b+1): marching-cubes cells straddle block
faces, and a surface between two blocks that each miss the isovalue would be lost.

Writes <field>-minmax-b<b>.npy with shape (nz, ny, nx, 2).

Usage: python usecases/sdrbench/blockindex.py [data_dir]
"""

import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "sdrbench")
FIELDS = ["nyx-logrho", "miranda-density", "isabel-QVAPOR"]
BLOCKS = [8, 16, 32]


def minmax(a, b):
    # Cells exist only up to shape - 1, so blocks start below that.
    n = [-(-(s - 1) // b) for s in a.shape]
    out = np.empty((*n, 2), dtype=a.dtype)
    for k in range(n[0]):
        for j in range(n[1]):
            for i in range(n[2]):
                blk = a[k * b : k * b + b + 1, j * b : j * b + b + 1, i * b : i * b + b + 1]
                out[k, j, i] = blk.min(), blk.max()
    return out


for name in FIELDS:
    a = np.load(src / f"{name}.npy")
    for b in BLOCKS:
        np.save(src / f"{name}-minmax-b{b}.npy", minmax(a, b))
        print(name, b, flush=True)
