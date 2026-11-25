"""Use case 1 over OPeNDAP: the same ENSO workflow against THREDDS.

DAP2 has no standard way to average on the server, so this is oisst_aex.py's stream
way only: fetch the tropical Pacific a month at a time, eight processes in flight, and average
here. The files keep SST as int16, but DAP2's XDR encoding widens it to four bytes on the
wire, the same as the float32 AEX2 array.

Usage: python usecases/oisst/oisst_opendap.py [host[:port]] [label]
  The port, if any, is the AEX2 one usecases/sweep.sh passes; THREDDS is on 8080.
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

HOST = (sys.argv[1] if len(sys.argv) > 1 else "192.168.100.207").split(":")[0]
URL = f"http://{HOST}:8080/thredds/dodsC/oisst/sst.day"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "native"

lat = -89.875 + 0.25 * np.arange(720)
lon = 0.125 + 0.25 * np.arange(1440)


def box(lat0, lat1, lon0, lon1):
    i = np.flatnonzero((lat >= lat0) & (lat <= lat1))
    j = np.flatnonzero((lon >= lon0) & (lon <= lon1))
    return slice(int(i[0]), int(i[-1]) + 1), slice(int(j[0]), int(j[-1]) + 1)


ni, nj = box(-5, 5, 190, 240)
pi, pj = box(-20, 20, 120, 280)

t_open = time.perf_counter()
with netCDF4.Dataset(URL) as ds:
    n_days = len(ds["time"])
t_open = time.perf_counter() - t_open
days = np.datetime64("1982-01-01") + np.arange(n_days)
um, start = np.unique(days.astype("datetime64[M]"), return_index=True)
bounds = list(start) + [n_days]


def month(k):
    # Processes, not threads: netCDF-C is not thread-safe, even across datasets.
    ds = netCDF4.Dataset(URL)
    block = ds["sst"][bounds[k] : bounds[k + 1], 0, pi, pj]
    ds.close()
    block = np.ma.filled(block.astype("f4"), np.nan)
    n = block[:, ni.start - pi.start : ni.stop - pi.start, nj.start - pj.start : nj.stop - pj.start]
    return np.nanmean(n, axis=(1, 2)), np.nanmean(block, axis=0), block.size * 4


with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    t = time.perf_counter()
    with ProcessPoolExecutor(8) as ex:
        parts = list(ex.map(month, range(len(um))))
    t_monthly = time.perf_counter() - t
nino = np.concatenate([p[0] for p in parts])
monthly = np.stack([p[1] for p in parts])

moy = um.astype(int) % 12
base = (um >= np.datetime64("1991-01")) & (um <= np.datetime64("2020-12"))
nino_m = np.array([nino[bounds[k] : bounds[k + 1]].mean() for k in range(len(um))])
nino_anom = nino_m - np.array([nino_m[base & (moy == m)].mean() for m in range(12)])[moy]
oni = np.convolve(nino_anom, np.ones(3) / 3, mode="same")
row = dict(
    label=LABEL,
    open_s=t_open,
    monthly_s=t_monthly,
    values_bytes=sum(p[2] for p in parts),
    oni_max=float(np.nanmax(oni)),
)
print(json.dumps(row), flush=True)
out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / f"oisst_opendap-{LABEL}.json").write_text(json.dumps(row, indent=1))
