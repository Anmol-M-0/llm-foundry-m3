#!/usr/bin/env bash
# Rebuild data/decisions from the bundled seed tables (deterministic).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
gzip -dc data/decision-seed/decisions.csv.gz > "$tmp/decisions.csv"
gzip -dc data/decision-seed/candidates.csv.gz > "$tmp/candidates.csv"
cargo run --release -q -p foundry-cli -- data import-seed "$tmp/decisions.csv" "$tmp/candidates.csv" data/decisions
