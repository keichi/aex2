#!/bin/bash
#
# Run one command on an evaluation VM through Rex and print what it printed.
#
# The command gets a tab of its own in the host's Rex session, which is closed
# once its output is read. The exit status is the command's. Long-running work
# (a server, a sweep) gets a named tab instead; see docs/eval-mdx2.md.
#
# Usage: benchmarks/mdx2/rx.sh HOST 'command'    (HOST: aex2-eval1 or aex2-eval2)

set -uo pipefail

host=$1
shift
session=$(rex -S "$host" ls --json | jq -r '.sessions[0].session_id // empty')
# A host whose sessions were all closed gets one back.
[ -n "$session" ] || session=$(rex -S "$host" new "$host" --json | jq -r '.session_id')

# --wait prints the creation result, then an error line if the command failed.
out=$(rex -S "$host" run -s "$session" --focus=false --keep-open --json --wait \
    -- bash -lc "$*" 2>/dev/null)
status=$?
block=$(printf '%s\n' "$out" | sed -n '/^{/,/^}/p' | jq -r '.block_ids[0]')
rex -S "$host" capture -s "$session" -b "$block" --trim --unwrap
rex -S "$host" block close -s "$session" "$block" >/dev/null
exit "$status"
