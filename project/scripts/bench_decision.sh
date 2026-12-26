#!/usr/bin/env bash
# Allocator benchmark on M3 decision training (set scorer, 1 thread).
# Runs each variant REPS times, interleaved, one process at a time.
#
#   scripts/bench_decision.sh OUT REPS STEPS name=binary[@FSLABS_CONF]...
#
# Prints one line per run: name, ms/step, peak RSS, hash of the losses.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$1 REPS=$2 STEPS=$3; shift 3
mkdir -p "$OUT"
sed -e "s#^dir = .*#dir = \"$PWD/data/decisions\"#" -e "s#^runs_dir = .*#runs_dir = \"$(realpath "$OUT")/runs\"#" \
  -e "s#^log_every = .*#log_every = 5#" -e "s#^\[eval\]#[eval]\nval_only = true#" configs/decision-set.toml > "$OUT/bench.toml"
export RAYON_NUM_THREADS=1
for i in $(seq 1 "$REPS"); do
  for v in "$@"; do
    name=${v%%=*} bin=${v#*=} conf=""
    if [[ $bin == *@* ]]; then conf=${bin#*@} bin=${bin%%@*}; fi
    log=$OUT/$name-$i.log
    env ${conf:+FSLABS_CONF=$conf} "$bin" train "$OUT/bench.toml" --seed 7 --steps "$STEPS" --name "$name-$i" > "$log" 2>&1
    t=$(cat "$OUT"/runs/"$name-$i"-*/summary.tsv)
    echo "$i $name $(awk '$1=="ms_per_step"{print $2}' <<< "$t") $(awk '$1=="mem.peak_rss_mib"{print $2}' <<< "$t") $(grep -o 'loss [0-9.]*' "$log" | sha256sum | cut -c1-12)"
  done
done | tee "$OUT/results.txt"
