"""Response times over the round-trip x rate grid, against the usual way, as one JSON.

For each use case, the time a user waits with the usual way and with AEX2:
- OISST: OPeNDAP, taking the range and averaging here, against the faster of AEX2's
  two ways (server-side means, or the same range averaged here). Both add the local
  analysis; OPeNDAP's run does not do it, so it takes AEX2's mean.
- Isosurface: the whole array, then marching cubes, against the 32^3 blocks that hold
  the surface, counting the min/max table.
- Sampling: the whole array against 1 % in random 8^3 blocks.

Usage: python usecases/grid_summary.py results_dir out.json
"""

import json
import sys
from pathlib import Path

RTTS = [0, 5, 20, 50, 100]
RATES = ["none", "2gbit", "1gbit", "500mbit", "200mbit", "100mbit"]
src = Path(sys.argv[1])


def load(name, label):
    p = src / f"{name}-{label}.json"
    return json.loads(p.read_text()) if p.exists() else None


def oisst(label):
    a, o = load("oisst_aex", label), load("oisst_opendap", label)
    if a is None or o is None:
        return None
    w = a["ways"]
    t = {k: v["nino_s"] + v["monthly_s"] + v["analyse_s"] for k, v in w.items()}
    analyse = sum(v["analyse_s"] for v in w.values()) / len(w)
    return dict(usual=o["monthly_s"] + analyse, aex=min(t["reduce"], t["stream"]), **t)


def iso(label, field):
    rows = load("isosurface_aex", label)
    if rows is None:
        return None
    rows = [r for r in rows if r["field"] == field]
    whole = next(r for r in rows if r["block"] is None)["total_s"]
    first = next(r for r in rows if r["block"] == 32 and r["step"] == "first")
    return dict(usual=whole, aex=first["table_s"] + first["total_s"])


def sampling(label, field):
    rows = load("sampling_aex", label)
    if rows is None:
        return None
    rows = [r for r in rows if r["field"] == field]
    whole = next(r for r in rows if r["block"] is None)["seconds"]
    part = next(r for r in rows if r["block"] == 8 and r["target"] == 0.01)["seconds"]
    return dict(usual=whole, aex=part)


cases = {
    "oisst": oisst,
    "iso-nyx": lambda lb: iso(lb, "nyx-logrho"),
    "iso-miranda": lambda lb: iso(lb, "miranda-density"),
    "iso-isabel": lambda lb: iso(lb, "isabel-QVAPOR"),
    "pdf-nyx": lambda lb: sampling(lb, "nyx-logrho"),
    "pdf-miranda": lambda lb: sampling(lb, "miranda-QR"),
}
out = dict(rtts=RTTS, rates=RATES, cases={})
for name, f in cases.items():
    out["cases"][name] = [[f(f"rtt{r}-{b}") for b in RATES] for r in RTTS]
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
for name, grid in out["cases"].items():
    print(name)
    for r, row in zip(RTTS, grid, strict=True):
        cells = [f"{c['usual'] / c['aex']:5.1f}" if c else "    -" for c in row]
        print(f"  rtt{r:<3}", " ".join(cells))
