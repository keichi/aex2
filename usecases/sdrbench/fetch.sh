#!/bin/bash
#
# Fetch the SDRBench fields the use cases need from Hugging Face, as .npy.
#
# Usage: usecases/sdrbench/fetch.sh
#   USECASE_DATA=dir puts the files under dir/sdrbench instead of usecases/data/sdrbench.

set -euo pipefail

DIR=${USECASE_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}/sdrbench
PY=${PY:-python3}
HF=https://huggingface.co/datasets/sdrbench
# repo path name shape dtype
FIELDS=(
    "nyx 512x512x512_log/baryon_density_log10.f32 nyx-logrho 512,512,512 <f4"
    "miranda 256x384x384/density.d64 miranda-density 256,384,384 <f8"
    "miranda 256x384x384/velocityx.d64 miranda-vx 256,384,384 <f8"
    "miranda 256x384x384/velocityy.d64 miranda-vy 256,384,384 <f8"
    "miranda 256x384x384/velocityz.d64 miranda-vz 256,384,384 <f8"
    "hurricane-isabel 100x500x500/QVAPORf48.bin.f32 isabel-QVAPOR 100,500,500 <f4"
)

mkdir -p "$DIR"
cd "$DIR"
for f in "${FIELDS[@]}"; do
    read -r repo path name shape dtype <<< "$f"
    [ -f "$name.npy" ] && continue
    curl -sSfL --retry 3 -o "$name.raw" "$HF/$repo/resolve/main/$path"
    # Write the header, then append the raw bytes: no second copy in memory.
    "$PY" -c "
import numpy as np
with open('$name.npy.part', 'wb') as f:
    np.lib.format.write_array_header_1_0(
        f, {'descr': '$dtype', 'fortran_order': False, 'shape': ($shape,)})
"
    cat "$name.raw" >> "$name.npy.part"
    rm "$name.raw"
    mv "$name.npy.part" "$name.npy"
    echo "$name"
done
