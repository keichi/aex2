#!/bin/bash
#
# Fetch NOAA OISST v2.1 daily SST from the NOAA Open Data mirror on AWS, one
# netCDF-4 file per day (1.7 MB). PSL's yearly files serve at under 100 KB/s;
# the mirror is per-file latency bound, so fetch many at once.
#
# Usage: usecases/oisst/fetch.sh [first_year] [last_year]   (default 1982 2025)
#   USECASE_DATA=dir puts the files under dir/oisst instead of usecases/data/oisst.

set -euo pipefail

DIR=${USECASE_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}/oisst
URL=https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr
mkdir -p "$DIR"

fetch() {
    local d=$1 m=${1:0:6} out=$DIR/${1:0:4}/oisst-avhrr-v02r01.$1.nc
    [ -s "$out" ] && return
    mkdir -p "${out%/*}"
    # The newest days exist only as preliminary files.
    curl -sSfL --retry 3 -o "$out.part" "$URL/$m/oisst-avhrr-v02r01.$d.nc" ||
        curl -sSfL --retry 3 -o "$out.part" "$URL/$m/oisst-avhrr-v02r01.${d}_preliminary.nc"
    mv "$out.part" "$out"
}
export -f fetch
export DIR URL

python3 -c "
import datetime as dt, sys
d, end = dt.date(int(sys.argv[1]), 1, 1), dt.date(int(sys.argv[2]), 12, 31)
while d <= end:
    print(d.strftime('%Y%m%d')); d += dt.timedelta(1)
" "${1:-1982}" "${2:-2025}" | xargs -P 16 -I{} bash -c 'fetch {}'
