"""Use case 1 through AEX2: the ENSO workflow on OISST, three ways.

- reduce: the server averages. Nino3.4 is one np.nanmean over a view; the monthly
  maps of the tropical Pacific are one reduce_many, split into 25-row tiles so
  each result fits the 64 KiB inline limit.
- stream: fetch the tropical Pacific a month at a time, eight in flight, and
  average here. What a tool with only partial reads (OPeNDAP, say) does.
- stream-sz: as stream, at an absolute error bound, to see what the EOF keeps.

The whole array (62 GiB) does not fit the client's memory, so downloading it all is
not one of the ways. Coordinates follow from the grid: 0.25 degrees, a day apart from
1982-01-01 (convert.py checks there are no gaps).

Usage: python usecases/oisst/oisst_aex.py [host:port] [label] [abs_error]
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import aex

URL = sys.argv[1] if len(sys.argv) > 1 else "192.168.100.207:50291"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "native"
ABS_ERROR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
TILE_ROWS = 25

lat = -89.875 + 0.25 * np.arange(720)
lon = 0.125 + 0.25 * np.arange(1440)


def box(lat0, lat1, lon0, lon1):
    i = np.flatnonzero((lat >= lat0) & (lat <= lat1))
    j = np.flatnonzero((lon >= lon0) & (lon <= lon1))
    return slice(int(i[0]), int(i[-1]) + 1), slice(int(j[0]), int(j[-1]) + 1)


ni, nj = box(-5, 5, 190, 240)  # Nino3.4
pi, pj = box(-20, 20, 120, 280)  # tropical Pacific


def months_of(n_days):
    days = np.datetime64("1982-01-01") + np.arange(n_days)
    um, start = np.unique(days.astype("datetime64[M]"), return_index=True)
    return um, list(start) + [n_days]


def by_reduce(sst, um, bounds):
    t = time.perf_counter()
    nino = np.nanmean(sst.view[:, ni, nj], axis=(1, 2))
    t_nino = time.perf_counter() - t
    t = time.perf_counter()
    rows = range(pi.start, pi.stop, TILE_ROWS)
    keys = [
        (slice(bounds[k], bounds[k + 1]), slice(r, min(r + TILE_ROWS, pi.stop)), pj)
        for k in range(len(um))
        for r in rows
    ]
    tiles = sst.reduce_many(np.nanmean, keys, axis=0)
    per = len(rows)
    monthly = np.stack([np.concatenate(tiles[k * per : (k + 1) * per]) for k in range(len(um))])
    return nino, monthly, t_nino, time.perf_counter() - t


def by_stream(source, um, bounds):
    t = time.perf_counter()

    def month(k):
        block = source[bounds[k] : bounds[k + 1], pi, pj]
        # Nino3.4 lies inside the Pacific box.
        n = block[
            :, ni.start - pi.start : ni.stop - pi.start, nj.start - pj.start : nj.stop - pj.start
        ]
        return np.nanmean(n, axis=(1, 2)), np.nanmean(block, axis=0)

    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(month, range(len(um))))
    nino = np.concatenate([p[0] for p in parts])
    monthly = np.stack([p[1] for p in parts])
    return nino, monthly, 0.0, time.perf_counter() - t


def analyse(nino_daily, monthly, um, bounds):
    moy = um.astype(int) % 12
    base = (um >= np.datetime64("1991-01")) & (um <= np.datetime64("2020-12"))
    clim = np.stack([np.nanmean(monthly[base & (moy == m)], axis=0) for m in range(12)])
    anom = monthly - clim[moy]
    nino_m = np.array([nino_daily[bounds[k] : bounds[k + 1]].mean() for k in range(len(um))])
    nino_anom = nino_m - np.array([nino_m[base & (moy == m)].mean() for m in range(12)])[moy]
    oni = np.convolve(nino_anom, np.ones(3) / 3, mode="same")
    ocean = ~np.isnan(anom).any(axis=0)
    w = np.sqrt(np.cos(np.deg2rad(lat[pi])))[:, None] * np.ones(ocean.shape)
    u, s, vt = np.linalg.svd((anom[:, ocean] * w[ocean]).astype("f8"), full_matrices=False)
    return dict(
        oni=oni,
        pcs=u[:, :3] * s[:3],
        eofs=vt[:3],
        frac=(s**2 / (s**2).sum())[:5],
        corr=float(np.corrcoef(u[:, 0], nino_anom)[0, 1]),
        ocean=ocean,
    )


def warm(arr):
    # A fresh connection sends little until TCP slow start opens its window, which at
    # long RTT costs a few round trips on the first big request. A user keeps one client,
    # so prime the control plane (a reduce_many over 4096 selections) and the data
    # connections (64 MiB through read_into, which bypasses the cache) before timing.
    keys = [tuple(slice(k % s, k % s + 1) for s in arr.shape) for k in range(4096)]
    arr.reduce_many(np.max, keys)
    n = min(arr.shape[0], max(1, (64 << 20) // (arr.nbytes // arr.shape[0])))
    arr.read_into(np.empty((n, *arr.shape[1:]), arr.dtype), np.s_[:n])


rows = {}
results = {}
with warnings.catch_warnings(), aex.Client(URL) as c:
    warnings.simplefilter("ignore", RuntimeWarning)
    sst = c.open("oisst/sst.npy")["array"]
    um, bounds = months_of(sst.shape[0])
    warm(sst)
    for how in ("reduce", "stream", "stream-sz"):
        before = c.stats()["bytes"]
        if how == "reduce":
            nino, monthly, t_nino, t_monthly = by_reduce(sst, um, bounds)
        else:
            source = sst.at(abs_error=ABS_ERROR) if how == "stream-sz" else sst
            nino, monthly, t_nino, t_monthly = by_stream(source, um, bounds)
        t = time.perf_counter()
        r = analyse(nino, monthly, um, bounds)
        results[how] = r
        rows[how] = dict(
            nino_s=t_nino,
            monthly_s=t_monthly,
            analyse_s=time.perf_counter() - t,
            data_plane_bytes=c.stats()["bytes"] - before,
            oni_max=float(np.nanmax(r["oni"])),
            eof_frac=[round(float(f), 4) for f in r["frac"]],
            corr_pc1_nino=r["corr"],
        )
        print(how, json.dumps(rows[how]), flush=True)

# How far each way's EOFs are from the server's exact averages: the angle between
# the spanned subspaces of the leading three, and the correlation of the first.
ref = results["reduce"]
for how, r in results.items():
    both = ref["ocean"] & r["ocean"]
    a = ref["eofs"][:, both[ref["ocean"]]]
    b = r["eofs"][:, both[r["ocean"]]]
    qa, _ = np.linalg.qr(a.T)
    qb, _ = np.linalg.qr(b.T)
    cos = np.linalg.svd(qa.T @ qb, compute_uv=False)
    rows[how]["subspace_angle_deg"] = float(np.degrees(np.arccos(np.clip(cos.min(), -1, 1))))
    rows[how]["eof1_corr"] = float(abs(np.corrcoef(a[0], b[0])[0, 1]))
    print(
        how,
        "angle",
        round(rows[how]["subspace_angle_deg"], 4),
        "eof1 corr",
        round(rows[how]["eof1_corr"], 6),
    )

out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / f"oisst_aex-{LABEL}.json").write_text(
    json.dumps(dict(label=LABEL, abs_error=ABS_ERROR, ways=rows), indent=1)
)
