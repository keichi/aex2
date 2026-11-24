#!/bin/bash
#
# Where an error-bounded transfer's time goes, on SDRBench fields: the server's
# read, encode and write and the client's decode, each summed over the
# connections. See docs/benchmark-breakdown.md.
#
# Usage: benchmarks/mdx2/breakdown-sweep.sh [reps] > out.tsv    (on the client VM)
#   The server must be up with both codecs and its data plane at debug, which
#   is where the per-connection times are logged:
#     AEX_LOG=info,aex_server::dataplane=debug aex-server --config \
#         benchmarks/mdx2/aex.toml > ~/logs/aex.log
#   The fields must exist: benchmarks/mdx2/sdrbench-fetch.sh on the server.

set -euo pipefail

REPS=${1:-3}
. "$(dirname "$0")/netem.sh"

# Relative to each field's value range, as SDRBench results are reported.
BOUNDS=(1e-2 1e-3 1e-4)
CODECS=(sz zfp)
PORT=50191    # aex.toml
LOG=logs/aex.log
STREAMS=8

trap restore EXIT

RANGES=$(ssh "$SERVER" cat /mnt/aexram/sdrbench/ranges.txt)

# run <cond> <field> <bytes> <itemsize> <codec> <rel> <abs> <aexbench flags...>
run() {
    local cond=$1 field=$2 bytes=$3 item=$4 codec=$5 rel=$6 abs=$7
    shift 7
    local before out mibs ratio decode server
    flush_metrics
    before=$(ssh "$SERVER" "wc -l < $LOG")
    out=$(target/release/aexbench "http://$SERVER_IP:$PORT" "sdrbench/$field.npy" \
        --bytes "$bytes" --itemsize "$item" --reps 1 --prefault --pattern none \
        --streams "$STREAMS" "$@" --label x)
    mibs=$(sed -nE 's/.* median +([0-9]+) MiB.*/\1/p' <<< "$out")
    ratio=$(sed -nE 's/.*compressed ([0-9.]+)x.*/\1/p' <<< "$out")
    decode=$(sed -nE 's/.*decode=([0-9.]+)s.*/\1/p' <<< "$out")
    # The connections close when aexbench exits; the server logs a moment later.
    sleep 1
    server=$(ssh "$SERVER" "tail -n +$((before + 1)) $LOG" |
        sed 's/\x1b\[[0-9;]*m//g' | grep 'data connection closed' |
        awk '{ for (i = 1; i <= NF; i++) { split($i, kv, "=");
                   if (kv[1] ~ /_s$/) t[kv[1]] += kv[2] } n++ }
             END { printf "%d\t%.3f\t%.3f\t%.3f\t%.3f", n, t["wait_s"], t["read_s"],
                   t["encode_s"], t["write_s"] }')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cond" "$field" "$codec" "$rel" "$abs" \
        "$mibs" "${ratio:-1}" "${decode:-0}" "$server"
}

# Every field, exact and then every codec at every bound.
block() {
    local cond=$1 name bytes item lo hi abs
    # Its own descriptor: the ssh calls inside would otherwise eat the list.
    while read -r -u 3 name bytes item lo hi _; do
        run "$cond" "$name" "$bytes" "$item" none 0 0
        for rel in "${BOUNDS[@]}"; do
            abs=$(awk -v r="$rel" -v lo="$lo" -v hi="$hi" 'BEGIN { printf "%.6g", r * (hi - lo) }')
            for codec in "${CODECS[@]}"; do
                run "$cond" "$name" "$bytes" "$item" "$codec" "$rel" "$abs" \
                    --codec "$codec" --abs-error "$abs"
            done
        done
    done 3<<< "$RANGES"
}

printf 'cond\tfield\tcodec\trel\tabs\tMiB/s\tratio\tdecode_s\tconns\twait_s\tread_s\tencode_s\twrite_s\n'
set_buffers tuned
for r in $(seq "$REPS"); do
    # Cleared first: a cap left from the last rep would hide the cores' ceiling.
    clear_rtt
    block wide
    set_rtt_rate 10 1gbit
    block 1gbit
done
