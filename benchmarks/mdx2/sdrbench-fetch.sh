#!/bin/bash
#
# Fetch SDRBench fields from Hugging Face and serve them as .npy, with each
# field's value range, since a bound relative to the range is how SDRBench
# results are compared. Run on the server VM. See docs/benchmark-breakdown.md.
#
# Usage: benchmarks/mdx2/sdrbench-fetch.sh [dir]   (default /mnt/aexram/sdrbench)

set -euo pipefail

PY=${PY:-$HOME/aex2/.venv/bin/python}
DIR=${1:-/mnt/aexram/sdrbench}
HF=https://huggingface.co/datasets/sdrbench
# repo path name shape dtype: two fields per application, one smooth and one
# rough. CESM-ATM is left out: its 2-D fields are 26 MB, too short to time.
FIELDS=(
    "nyx 512x512x512/temperature.f32 nyx-temperature 512,512,512 <f4"
    "nyx 512x512x512/velocity_x.f32 nyx-velocity_x 512,512,512 <f4"
    "hurricane-isabel 100x500x500/Pf48.bin.f32 isabel-P 100,500,500 <f4"
    "hurricane-isabel 100x500x500/QVAPORf48.bin.f32 isabel-QVAPOR 100,500,500 <f4"
    "miranda 256x384x384/density.d64 miranda-density 256,384,384 <f8"
    "miranda 256x384x384/velocityx.d64 miranda-velocityx 256,384,384 <f8"
    "scale-letkf 98x1200x1200/T-98x1200x1200.f32 scale-T 98,1200,1200 <f4"
    "scale-letkf 98x1200x1200/QV-98x1200x1200.f32 scale-QV 98,1200,1200 <f4"
)

mkdir -p "$DIR"
cd "$DIR"
: > ranges.txt
for f in "${FIELDS[@]}"; do
    read -r repo path name shape dtype <<< "$f"
    if [ ! -f "$name.npy" ]; then
        curl -sSfL --retry 3 -o "$name.raw" "$HF/$repo/resolve/main/$path"
        # The header, then the raw bytes after it: no second copy in memory.
        "$PY" -c "
import numpy as np, sys
with open('$name.npy', 'wb') as f:
    np.lib.format.write_array_header_1_0(
        f, {'descr': '$dtype', 'fortran_order': False, 'shape': ($shape,)})
"
        cat "$name.raw" >> "$name.npy"
        rm "$name.raw"
    fi
    # name bytes itemsize min max non-finite
    "$PY" -c "
import numpy as np
a = np.load('$name.npy', mmap_mode='r')
ok = np.isfinite(a)
print('$name', a.nbytes, a.itemsize, float(a[ok].min()), float(a[ok].max()), int(a.size - ok.sum()))
" >> ranges.txt
done
cat ranges.txt
