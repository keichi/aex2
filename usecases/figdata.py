"""Small arrays for the results page's figures, as one JSON of base64 uint8 grids.

Run on aex2-eval1, where the data is. Nothing here is timed; it only shows what the
use cases look at.

Usage: python usecases/figdata.py out.json   (USECASE_DATA defaults to /mnt/data/usecases)
"""

import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

data = Path(os.environ.get("USECASE_DATA", "/mnt/data/usecases"))
rng = np.random.default_rng(0)
out = {}


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def quant(a, lo, hi):
    """0..254 between lo and hi; 255 marks NaN."""
    q = np.clip((a - lo) / (hi - lo) * 254, 0, 254)
    return np.where(np.isnan(a), 255, np.round(np.nan_to_num(q))).astype(np.uint8)


# OISST: one day at the 2015 El Nino peak and its anomaly from the 1991-2020 same day.
sst = np.load(data / "oisst/sst.npy", mmap_mode="r")
t0 = np.datetime64("1982-01-01")
day = np.datetime64("2015-12-15")
same = [int((np.datetime64(f"{y}-12-15") - t0).astype(int)) for y in range(1991, 2021)]
coarse = lambda a: np.nanmean(a.reshape(180, 4, 360, 4), axis=(1, 3))  # noqa: E731
with np.errstate(all="ignore"):
    today = coarse(np.asarray(sst[int((day - t0).astype(int))]))
    clim = coarse(np.nanmean(np.asarray(sst[same]), axis=0))
out["sst"] = dict(
    date=str(day),
    w=360,
    h=180,
    lo=-2.0,
    hi=32.0,
    temp=b64(quant(today[::-1], -2, 32)),
    alo=-4.0,
    ahi=4.0,
    anom=b64(quant((today - clim)[::-1], -4, 4)),
)

# Isabel: a level where the eye and the spiral bands show, for the block-picking picture.
isa = np.load(data / "sdrbench/isabel-QVAPOR.npy", mmap_mode="r")
sl = np.asarray(isa[20])[::2, ::2]
lo, hi = float(sl.min()), float(sl.max())
out["isabel"] = dict(
    z=20,
    w=sl.shape[1],
    h=sl.shape[0],
    img=b64(quant(sl, lo, hi)),
    iso=float((np.quantile(sl, 0.85) - lo) / (hi - lo) * 254),
)

# Nyx: one slice for the block-picking picture; the PDF from all points and from 1 % in 8^3.
rho = np.load(data / "sdrbench/nyx-logrho.npy")
lo, hi = np.quantile(rho, [0.0005, 0.9995])
out["nyx"] = dict(w=256, h=256, img=b64(quant(rho[256, ::2, ::2], lo, hi)))
edges = np.linspace(lo, hi, 81)
full = np.histogram(rho, bins=edges)[0] / rho.size
b = 8
n = rho.size // b**3 // 100
org = rng.integers(0, 512 - b, size=(n, 3))
o = np.arange(b)
pick = rho[
    org[:, 0, None, None, None] + o[:, None, None],
    org[:, 1, None, None, None] + o[None, :, None],
    org[:, 2, None, None, None] + o[None, None, :],
]
samp = np.histogram(pick, bins=edges)[0] / pick.size
out["nyx"].update(
    edges=[float(lo), float(hi)],
    full=full.round(6).tolist(),
    sample=samp.round(6).tolist(),
    l1=float(np.abs(full - samp).sum()),
    blocks=int(n),
)
del rho, pick


# Miranda Q-R: the same, as log densities on a shared grid.
def qr(comps, interior):
    """Q and R as sdrbench/sampling.py has them (importing it runs the pilot)."""
    axes = tuple(range(comps[0].ndim - 3, comps[0].ndim))
    A = [[np.gradient(c, axis=ax)[interior] for ax in reversed(axes)] for c in comps]
    A2 = [[sum(A[i][k] * A[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return -0.5 * sum(A2[i][i] for i in range(3)), -sum(
        A2[i][k] * A[k][i] for i in range(3) for k in range(3)
    ) / 3


u = [np.load(data / f"sdrbench/miranda-v{c}.npy") for c in "xyz"]
Q, R = qr(u, (slice(1, -1),) * 3)
s = float(np.mean(np.abs(Q)))
Q, R = Q / s, R / s**1.5
qe = np.linspace(*np.quantile(Q, [0.01, 0.99]), 81)
re = np.linspace(*np.quantile(R, [0.01, 0.99]), 81)
hf = np.histogram2d(R.ravel(), Q.ravel(), bins=[re, qe])[0]
del Q, R
shape = u[0].shape
n = int(np.prod([d - 2 for d in shape]) // b**3 // 100)
org = np.stack([rng.integers(1, d - b - 1, size=n) for d in shape], axis=1)
o = np.arange(-1, b + 1)
bl = [
    a[
        org[:, 0, None, None, None] + o[:, None, None],
        org[:, 1, None, None, None] + o[None, :, None],
        org[:, 2, None, None, None] + o[None, None, :],
    ]
    for a in u
]
q, r = qr(bl, (slice(None), slice(1, -1), slice(1, -1), slice(1, -1)))
hs = np.histogram2d((r / s**1.5).ravel(), (q / s).ravel(), bins=[re, qe])[0]


def logd(h):
    d = h / h.sum()
    with np.errstate(divide="ignore"):
        lg = np.log10(d)
    return quant(np.where(np.isfinite(lg), lg, np.nan), -7, -1.5)


out["qr"] = dict(
    w=80,
    h=80,
    r=[float(re[0]), float(re[-1])],
    q=[float(qe[0]), float(qe[-1])],
    full=b64(logd(hf).T[::-1]),
    sample=b64(logd(hs).T[::-1]),
    blocks=n,
)

Path(sys.argv[1]).write_text(json.dumps(out, separators=(",", ":")))
print({k: [kk for kk in v] for k, v in out.items()})
