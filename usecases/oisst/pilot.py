"""ENSO workflow on the joined OISST array with plain numpy, to check the results and
count what each step reads against what it returns. No AEX2 yet.

Steps: daily Nino3.4 area mean; monthly means over the tropical Pacific; 1991-2020
monthly climatology and anomalies; EOF of the anomalies.

Usage: python usecases/oisst/pilot.py [data_dir]   (default usecases/data/oisst)
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

src = Path(
    sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "oisst"
)
sst = np.load(src / "sst.npy", mmap_mode="r")
c = np.load(src / "coords.npz")
days, lat, lon = c["time"], c["lat"], c["lon"]
months = days.astype("datetime64[M]")
log = []


def box(lat0, lat1, lon0, lon1):
    """Index slices for a lat/lon box, lon in degrees east."""
    i = np.flatnonzero((lat >= lat0) & (lat <= lat1))
    j = np.flatnonzero((lon >= lon0) & (lon <= lon1))
    return slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)


def step(name, read, returned, t0):
    log.append(
        dict(
            step=name, read_bytes=int(read), returned_bytes=int(returned), seconds=time.time() - t0
        )
    )
    print(
        f"{name}: read {read / 2**30:.2f} GiB, return {returned / 2**20:.3f} MiB, "
        f"{time.time() - t0:.1f} s",
        flush=True,
    )


# Nino3.4: 5S-5N, 170W-120W.
t0 = time.time()
ni, nj = box(-5, 5, 190, 240)
nino_daily = np.nanmean(sst[:, ni, nj], axis=(1, 2))
step("nino34 daily mean", sst[:, ni, nj].nbytes, nino_daily.nbytes, t0)

# Tropical Pacific for the EOF: 20S-20N, 120E-80W.
t0 = time.time()
pi, pj = box(-20, 20, 120, 280)
um, start = np.unique(months, return_index=True)
bounds = list(start) + [len(days)]
monthly = np.empty((len(um), pi.stop - pi.start, pj.stop - pj.start), dtype="f4")
for k in range(len(um)):
    monthly[k] = np.nanmean(sst[bounds[k] : bounds[k + 1], pi, pj], axis=0)
step("pacific monthly means", sst[:, pi, pj].nbytes, monthly.nbytes, t0)

# Anomalies against the 1991-2020 calendar-month climatology.
t0 = time.time()
moy = um.astype(int) % 12
base = (um >= np.datetime64("1991-01")) & (um <= np.datetime64("2020-12"))
clim = np.stack([np.nanmean(monthly[base & (moy == m)], axis=0) for m in range(12)])
anom = monthly - clim[moy]
nino_m = np.array([nino_daily[bounds[k] : bounds[k + 1]].mean() for k in range(len(um))])
nino_clim = np.array([nino_m[base & (moy == m)].mean() for m in range(12)])
nino_anom = nino_m - nino_clim[moy]
# ONI is the 3-month running mean.
oni = np.convolve(nino_anom, np.ones(3) / 3, mode="same")
step("climatology + anomalies", 0, 0, t0)

# EOF: SVD of area-weighted anomalies over ocean points.
t0 = time.time()
ocean = ~np.isnan(anom).any(axis=0)
w = np.sqrt(np.cos(np.deg2rad(lat[pi])))[:, None] * np.ones(ocean.shape)
X = (anom[:, ocean] * w[ocean]).astype("f8")
u, s, vt = np.linalg.svd(X, full_matrices=False)
frac = s**2 / (s**2).sum()
pc1 = u[:, 0] * s[0]
r = np.corrcoef(pc1, nino_anom)[0, 1]
step("EOF (SVD)", 0, 0, t0)

peaks = {str(um[k]): round(float(oni[k]), 2) for k in np.argsort(oni)[::-1][:40]}
top = {}
for m, v in peaks.items():
    # One peak per event: skip months within a year of a bigger one.
    if all(abs((np.datetime64(m) - np.datetime64(p)).astype(int)) > 12 for p in top):
        top[m] = v
summary = dict(
    shape=list(sst.shape),
    gib=sst.nbytes / 2**30,
    oni_peaks=dict(list(top.items())[:5]),
    eof_var_frac=[round(float(f), 3) for f in frac[:5]],
    corr_pc1_nino34=round(float(r), 3),
    steps=log,
)
print(json.dumps(summary, indent=1))
# On the VMs results go outside the repository copy, which sync.sh --delete rewrites.
out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / "pilot.json").write_text(json.dumps(summary, indent=1))
eof1 = np.full(ocean.shape, np.nan, dtype="f4")
eof1[ocean] = vt[0] / w[ocean]
np.savez(out / "pilot.npz", months=um, oni=oni, pc1=pc1, eof1=eof1, lat=lat[pi], lon=lon[pj])
