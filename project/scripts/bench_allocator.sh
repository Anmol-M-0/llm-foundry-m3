#!/usr/bin/env bash
# Controlled comparison of the process allocator: fslabsallocator versus the
# system allocator, on the real training + evaluation workload.
#
# Builds the CLI twice (identical code, only the #[global_allocator] differs),
# then runs configs/bench-alloc.toml REPS times per allocator, interleaved
# (fslabs, system, fslabs, ...) so drift in machine load hits both equally.
# Prints mean/sd/min/max of throughput, wall time and peak RSS per allocator.
#
#   scripts/bench_allocator.sh [REPS]      (default 5)
set -euo pipefail
cd "$(dirname "$0")/.."
REPS=${1:-5}
OUT=${BENCH_OUT:-runs/bench-alloc}
cargo build --release -p foundry-cli
CARGO_TARGET_DIR=target/sysalloc cargo build --release -p foundry-cli --features system-allocator
FSLABS=target/release/foundry
SYSTEM=target/sysalloc/release/foundry
$FSLABS doctor | grep allocator
$SYSTEM doctor | grep allocator
rm -rf "$OUT"
mkdir -p "$OUT/fslabs" "$OUT/system"
for i in $(seq 1 "$REPS"); do
  for a in fslabs system; do
    BIN=$FSLABS; [ "$a" = system ] && BIN=$SYSTEM
    sed "s#runs_dir = .*#runs_dir = \"$PWD/$OUT/$a\"#" configs/bench-alloc.toml > "$OUT/$a.toml"
    sed -i "s#dir = \"../data/tinyworld\"#dir = \"$PWD/data/tinyworld\"#" "$OUT/$a.toml"
    $BIN train "$OUT/$a.toml" --seed 7 --name "bench-$a-$i" > "$OUT/$a-$i.log"
    echo "rep $i $a: $(grep '^done in' "$OUT/$a-$i.log")"
  done
done
for a in fslabs system; do
  echo
  echo "== $a"
  $FSLABS runs compare "$OUT/$a"/bench-* | grep -E "runs:|metric|tokens_per_second|train_seconds|peak_rss_mib|final_val_loss"
done
