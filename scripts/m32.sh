#!/bin/sh
# Run from the repository root. The Rust runner validates M23 before allocating shards.
set -eu
if [ "$#" -gt 2 ]; then
    echo "usage: sh scripts/m32.sh [soak.jsonl [stages.jsonl]]" >&2
    exit 2
fi
soak=${1:-target/soak.jsonl}
out=${2:-target/stages.jsonl}
if [ ! -s "$soak" ]; then
    echo "Missing completed M23 log: $soak" >&2
    exit 1
fi
if [ -e "$out" ] || [ -L "$out" ]; then
    echo "Choose a fresh output path. Already exists: $out" >&2
    exit 1
fi
cargo build --locked --release --example fleet_load
# Only publish a complete log. Keep any completed stages on a later failure.
log=$(mktemp "$out.partial.XXXXXX")
if TMPDIR="$PWD/target" target/release/examples/fleet_load stages "$soak" > "$log"; then
    ln "$log" "$out"
    rm "$log"
    echo "Completed M32. Results in $out"
else
    if [ -s "$log" ]; then
        echo "Incomplete experiment. Partial log in $log" >&2
    else
        rm "$log"
    fi
    exit 1
fi
