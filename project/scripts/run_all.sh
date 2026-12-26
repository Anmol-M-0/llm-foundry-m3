#!/usr/bin/env bash
# Build, test, check data, train the 100K decision model, verify and query it.
# Set FOUNDRY_RUN_KEY to authenticate the run seal (HMAC-SHA256).
# Multi-seed comparison: scripts/train_m2.sh. Allocator comparison: scripts/bench_allocator.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test --workspace --release
cargo build --release -p foundry-cli
BIN=target/release/foundry
$BIN doctor
[ -f data/tinyworld/train.txt ] || $BIN data prepare data/tinyworld
$BIN data audit data/tinyworld
$BIN validate configs/tinyworld-100k-decision.toml
$BIN train configs/tinyworld-100k-decision.toml | tee train.log
RUN=$(grep '^run directory:' train.log | cut -d' ' -f3)
$BIN verify "$RUN"
$BIN runs inspect "$RUN"
$BIN generate "$RUN" --prompt "count: 7 8 9" --max-tokens 8
# Native decision: prints an option ID or ABSTAIN.
$BIN decide "$RUN" --state "count: 36 37 38 39 40" --question family \
  --option A=add --option B=count --option C=copy --option D=fact --option E=sentence --task family --permutations 2
$BIN decide "$RUN" --state "3 + 4 = 8" --question correct --option A=yes --option B=no --task correct --json
# Typed layer over the same scorer.
$BIN s1 "$RUN" --state "3 + 4 = 8" --noul ok=correct --score size=size:low,medium,high
