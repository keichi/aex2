"""Use case 3 through AEX2: fetch random blocks with gather and time it.

The estimate itself is checked by sampling.py; this measures what fetching the same
blocks costs, against downloading the whole field.

Usage: python usecases/sdrbench/sampling_aex.py [host:port] [label]
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import aex

URL = sys.argv[1] if len(sys.argv) > 1 else "192.168.100.207:50291"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "native"
BLOCKS = [4, 8, 16, 32]
FRACTIONS = [1e-3, 1e-2, 1e-1]
CASES = {
    "nyx-logrho": (["sdrbench/nyx-logrho.npy"], 0),
    "miranda-QR": ([f"sdrbench/miranda-v{c}.npy" for c in "xyz"], 1),
}


def warm(arr):
    # A fresh connection sends little until TCP slow start opens its window, which at
    # long RTT costs a few round trips on the first big request. A user keeps one client,
    # so prime the control plane (a reduce_many over 4096 selections) and the data
    # connections (64 MiB through read_into, which bypasses the cache) before timing.
    keys = [tuple(slice(k % s, k % s + 1) for s in arr.shape) for k in range(4096)]
    arr.reduce_many(np.max, keys)
    n = min(arr.shape[0], max(1, (64 << 20) // (arr.nbytes // arr.shape[0])))
    arr.read_into(np.empty((n, *arr.shape[1:]), arr.dtype), np.s_[:n])


rows = []
with aex.Client(URL) as c:
    for name, (paths, g) in CASES.items():
        arrs = [c.open(p)["array"] for p in paths]
        shape = arrs[0].shape
        total = int(np.prod([s - 2 * g for s in shape]))
        whole = sum(a.nbytes for a in arrs)
        warm(arrs[0])
        t = time.perf_counter()
        for a in arrs:
            a[...]
        rows.append(
            dict(
                field=name,
                block=None,
                target=1.0,
                n_blocks=1,
                bytes=whole,
                seconds=time.perf_counter() - t,
                label=LABEL,
            )
        )
        print(name, "whole", f"{rows[-1]['seconds']:.2f}s", flush=True)
        for b in BLOCKS:
            for f in FRACTIONS:
                n = max(1, int(round(f * total / b**3)))
                rng = np.random.default_rng(0)
                origins = rng.integers(g, np.array(shape) - g - b + 1, size=(n, 3))
                keys = [tuple(slice(o - g, o + b + g) for o in org) for org in origins]
                t = time.perf_counter()
                for a in arrs:
                    a.gather(keys)
                sec = time.perf_counter() - t
                nbytes = n * (b + 2 * g) ** 3 * sum(a.dtype.itemsize for a in arrs)
                rows.append(
                    dict(
                        field=name,
                        block=b,
                        target=f,
                        n_blocks=n,
                        bytes=nbytes,
                        seconds=sec,
                        label=LABEL,
                    )
                )
                print(
                    name,
                    f"b={b:2d} f={f:.0e} n={n:6d} {nbytes / whole:.4f} of bytes "
                    f"{sec:.3f}s ({n / sec:.0f} blocks/s per field)",
                    flush=True,
                )

# On the VMs results go outside the repository copy, which sync.sh --delete rewrites.
out = Path(os.environ.get("USECASE_RESULTS", Path(__file__).resolve().parent / "results"))
out.mkdir(parents=True, exist_ok=True)
(out / f"sampling_aex-{LABEL}.json").write_text(json.dumps(rows, indent=1))
