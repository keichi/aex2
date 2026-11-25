#!/bin/bash
#
# Run the three use cases under each network condition. Run on aex2-eval2 (the
# client), with the use-case server up on aex2-eval1 (usecases/aex.toml).
#
# Socket buffers are tuned and idle restart is off throughout, as README.md
# recommends for a far server; without them the default ceilings and slow start
# after idle measure the kernel, not the use case.
#
# Usage: SERVER=192.168.100.207 CLIENT=192.168.101.235 usecases/sweep.sh [label...]
#   Labels pick conditions from the list below; none runs them all. SCRIPTS picks
#   the use cases, e.g. SCRIPTS=oisst/oisst_opendap.py with THREDDS up on the server.
#   RTTS and RATES replace the list with their product, e.g.
#   RTTS="0 20" RATES="none 1gbit" runs rtt0-none, rtt0-1gbit, rtt20-none, rtt20-1gbit.

set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/benchmarks/mdx2/netem.sh"
URL=$SERVER_IP:50291
export USECASE_RESULTS=${USECASE_RESULTS:-$HOME/usecase-results}
PY=$ROOT/.venv/bin/python

# label, added RTT in ms, rate cap (- for none)
CONDITIONS=(
    "native 0 -"
    "rtt10 10 -"
    "rtt50-1g 50 1gbit"
    "rtt50-100m 50 100mbit"
)
if [ -n "${RTTS:-}" ]; then
    CONDITIONS=()
    for r in $RTTS; do
        for b in $RATES; do
            CONDITIONS+=("rtt$r-$b $r $( [ "$b" = none ] && echo - || echo "$b" )")
        done
    done
fi

trap restore EXIT
set_buffers tuned
set_idle_restart off
for c in "${CONDITIONS[@]}"; do
    read -r label rtt rate <<< "$c"
    if [ $# -gt 0 ] && [[ " $* " != *" $label "* ]]; then
        continue
    fi
    [ "$rate" = - ] && rate=""
    set_rtt_rate "$rtt" "$rate"
    for script in ${SCRIPTS:-sdrbench/sampling_aex.py sdrbench/isosurface_aex.py oisst/oisst_aex.py}; do
        flush_metrics
        echo "== $label $script"
        "$PY" "$ROOT/usecases/$script" "$URL" "$label"
    done
done
