#!/usr/bin/env bash
# M2 comparison: LM-only vs LM + listwise decision loss, same steps, seeds 42 43 44.
#   scripts/train_m2.sh [SEEDS...]
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${*:-"42 43 44"}
cargo build --release -p foundry-cli
mkdir -p runs/m2-logs
for s in $SEEDS; do
  for c in tinyworld-100k tinyworld-100k-decision; do
    ./target/release/foundry train configs/$c.toml --seed "$s" --name "$c-s$s" > "runs/m2-logs/$c-s$s.log" 2>&1
    echo "$c seed $s: $(grep '^done in' "runs/m2-logs/$c-s$s.log")"
  done
done
./target/release/foundry runs compare runs/tinyworld-100k-s* > runs/m2-logs/compare-lm.txt
./target/release/foundry runs compare runs/tinyworld-100k-decision-s* > runs/m2-logs/compare-decision.txt
