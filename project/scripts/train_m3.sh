#!/usr/bin/env bash
# M3 comparison: set scorer, independent scorer (ablation), and the M2-style decoder with and
# without next-token loss. Same data, batches, option orders and steps; one process per core.
#   scripts/train_m3.sh [SEEDS...]        JOBS=3 by default
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f data/decisions/train.tsv ] || scripts/prepare_decisions.sh
cargo build --release -p foundry-cli
LOGS=docs/results/m3/logs; mkdir -p "$LOGS"
for s in ${*:-42 43 44}; do for a in set independent decoder decoder-lm; do echo "$a $s"; done; done |
  xargs -P "${JOBS:-3}" -L 1 bash -c \
    './target/release/foundry train configs/decision-$0.toml --seed $1 --name decision-$0-s$1 > '"$LOGS"'/$0-s$1.log 2>&1; tail -n 3 '"$LOGS"'/$0-s$1.log | head -n 1'
for a in set independent decoder decoder-lm; do
  ./target/release/foundry runs compare runs/decision-$a-s[0-9]*-* > "docs/results/m3/compare-$a.txt"
done
python3 -I scripts/m3_tables.py runs > docs/results/m3/tables.md
