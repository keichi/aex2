"""Join OISST daily files into one (time, lat, lon) float32 .npy, NaN over land and ice-free gaps.

The files store sst as int16 hundredths of a degree; unpacking once here keeps the
lossy codecs, which only take floats, applicable. Coordinates go beside it in an .npz.

Usage: python usecases/oisst/convert.py [data_dir]   (default usecases/data/oisst)
"""

import sys
from pathlib import Path

import h5py
import numpy as np

src = Path(
    sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "oisst"
)
files = sorted(src.glob("[0-9][0-9][0-9][0-9]/oisst-avhrr-v02r01.*.nc"))
if not files:
    sys.exit(f"no daily files under {src}")

with h5py.File(files[0], "r") as f:
    lat, lon = f["lat"][:], f["lon"][:]
    scale = float(f["sst"].attrs["scale_factor"][0])
    fill = int(f["sst"].attrs["_FillValue"][0])

out = np.lib.format.open_memmap(
    src / "sst.npy", mode="w+", dtype="<f4", shape=(len(files), len(lat), len(lon))
)
days = np.empty(len(files), dtype="datetime64[D]")
for i, p in enumerate(files):
    d = p.name.split(".")[1][:8]
    days[i] = np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}")
    with h5py.File(p, "r") as f:
        raw = f["sst"][0, 0]
    day = raw.astype("<f4") * np.float32(scale)
    day[raw == fill] = np.nan
    out[i] = day
    if i % 1000 == 0:
        print(days[i], flush=True)
out.flush()

# A gap in the days would shift every index computed from a date.
assert (np.diff(days) == np.timedelta64(1, "D")).all(), "missing days"
np.savez(src / "coords.npz", time=days, lat=lat, lon=lon)
print(out.shape, out.nbytes / 2**30, "GiB")
