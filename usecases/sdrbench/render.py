# /// script
# dependencies = ["numpy", "scikit-image", "scipy", "h5py", "hdf5plugin", "pyvista"]
# ///
"""Render isosurfaces: original vs SZ3 / ZFP at a 1 % bound, coloured by distance
to the original surface; and the active blocks of one field."""

import sys

import hdf5plugin  # noqa: E402
import numpy as np
import pyvista as pv
from isosurface import FIELDS, FIXED, QUANTILES, block_minmax, load, roundtrip  # noqa: E402
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

pv.OFF_SCREEN = True
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ERR_CMAP = LinearSegmentedColormap.from_list("err", ["#d9d4c7", "#e8a33d", "#c4271b"])
REL = 1e-2
# Crop Nyx so the filaments are big enough to see; the others fit whole.
CROP = {"nyx-logrho": np.s_[:96, :96, :96]}


def mesh(a, iso):
    v, f, _, _ = marching_cubes(a, iso)
    faces = np.hstack([np.full((len(f), 1), 3), f]).ravel()
    return pv.PolyData(v[:, ::-1], faces), v


def shot(m, path, scalars=None, clim=None, cam=None):
    p = pv.Plotter(window_size=(900, 900))
    p.set_background("white")
    if scalars is None:
        p.add_mesh(m, color="#c9b48a", smooth_shading=True, specular=0.3)
    else:
        p.add_mesh(
            m,
            scalars=scalars,
            cmap=ERR_CMAP,
            clim=clim,
            smooth_shading=True,
            specular=0.3,
            show_scalar_bar=False,
        )
    p.camera_position = cam or "iso"
    p.camera.zoom(1.15)
    p.screenshot(path)
    cp = p.camera_position
    p.close()
    return cp


for name in FIELDS:
    a = load(name)
    iso = (FIXED.get(name) or [float(np.quantile(a, q)) for q in QUANTILES])[1]
    eb = REL * float(a.max() - a.min())
    c = CROP.get(name, np.s_[:, :, :])
    m0, v0 = mesh(a[c], iso)
    cam = shot(m0, f"{name}-orig.png")
    tree = cKDTree(v0)
    for codec, filt in [("sz3", hdf5plugin.SZ3(absolute=eb)), ("zfp", hdf5plugin.Zfp(accuracy=eb))]:
        r, _ = roundtrip(a, filt)
        m, v = mesh(r[c], iso)
        d, _ = tree.query(v, workers=-1)
        shot(m, f"{name}-{codec}.png", scalars=np.minimum(d, 0.5), clim=(0, 0.5), cam=cam)
        print(name, codec, "done", flush=True)

if "SKIP_ACTIVE" in __import__("os").environ:
    sys.exit()
# Active blocks: Isabel QVAPOR at the 0.99 quantile, 16^3 blocks.
a = load("isabel-QVAPOR")
iso = float(np.quantile(a, 0.99))
b = 16
lo, hi = block_minmax(a, b)
act = np.argwhere((lo <= iso) & (hi >= iso))
p = pv.Plotter(window_size=(1200, 700))
p.set_background("white")
m0, _ = mesh(a, iso)
p.add_mesh(m0, color="#4a7fb5", smooth_shading=True, opacity=0.9)
boxes = pv.MultiBlock(
    [pv.Box(bounds=(x * b, (x + 1) * b, y * b, (y + 1) * b, z * b, (z + 1) * b)) for z, y, x in act]
).combine()
p.add_mesh(boxes, style="wireframe", color="#d0632a", line_width=1, opacity=0.5)
p.add_mesh(
    pv.Box(bounds=(0, a.shape[2], 0, a.shape[1], 0, a.shape[0])), style="wireframe", color="#555555"
)
p.camera_position = "iso"
p.camera.elevation = 25
p.screenshot("isabel-active.png")
print("active blocks", len(act), "of", lo.size)
