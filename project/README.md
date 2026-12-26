# LLM Foundry: build small LLMs and System One decision models close to the machine

A Rust workspace for building, training, evaluating and querying small
language models end to end on a plain CPU. It uses **Burn 0.22** (pure-Rust
`flex` backend) for tensors and autodiff, and the vendored, pure-Rust
**fslabsallocator** as the process allocator. Everything else (tokenizer,
config parser, SHA-256, JSON, RNG, data pipeline, run store, calibration) is
written in this workspace.

The flagship is a **~100K-parameter** Llama-style decoder trained on a bundled,
deterministic dataset (TinyWorld). The same trunk also serves typed,
calibrated **System One** decisions: a native `DecisionRequest` (state,
question, options with IDs) returns an option ID or `ABSTAIN`, with a
prediction set and per-task risk-controlled abstention. The typed `noul` /
`choice` / `score` layer is in the style of TypeSafe's Jev and the open laya
project.

The newest model (M3) only makes decisions: about 200,000 parameters, it scores
each option directly, so the order of the options cannot change its answer.

> Status: milestone M3 (see `docs/STATUS.md`; full record in `docs/WORKLOG.md`,
> commands in `docs/worklog/`). Every number comes from `docs/results/`.
> Evaluation data has zero overlap with training; M1's numbers did not and are
> superseded.

## Quick start

```bash
cargo build --release -p foundry-cli
./target/release/foundry doctor
./target/release/foundry data prepare data/tinyworld   # already included; regenerates byte-identically
./target/release/foundry data audit data/tinyworld     # overlap of every eval group with training
./target/release/foundry train configs/tinyworld-100k-decision.toml   # the M2 decision model (~8 min)
./target/release/foundry runs list --runs runs
./target/release/foundry verify runs/<run-id>
./target/release/foundry generate runs/<run-id> --prompt "count: 7 8 9" --max-tokens 8
./target/release/foundry decide runs/<run-id> --state "count: 36 37 38 39 40" --question family \
    --option A=add --option B=count --option C=copy --option D=fact --option E=sentence --task family
./target/release/foundry runs compare runs/tinyworld-100k-decision-s*   # mean/sd across seeds
```

The M3 decision model:

```bash
scripts/prepare_decisions.sh       # rebuild data/decisions from the research seed
./target/release/foundry train configs/decision-independent.toml   # about 50 min on one CPU thread
./target/release/foundry decide runs/<run-id> --task ranking --state "..." --question "..." \
    --option A="..." --option B="..."
```

Or run everything (tests, data, training, verification, queries) with `scripts/run_all.sh`.
`scripts/train_m2.sh` and `scripts/train_m3.sh` repeat the 3-seed comparisons and
`scripts/bench_allocator.sh` the allocator comparison. Set `FOUNDRY_RUN_KEY`
to authenticate run seals.

## What is in the box

| crate | what it does | external deps |
|---|---|---|
| `foundry-core` | strict TOML-subset config parser, SHA-256, JSON writer, seeded xoshiro RNG, run directories (append-only events, atomic artifacts, verify) | none |
| `foundry-mem` | fslabsallocator as `#[global_allocator]` (or the system allocator with `--features system-allocator`), memory meter, per-phase peaks, phase-end purge | vendored allocator |
| `foundry-tokenizer` | byte-level BPE: train, encode, decode, plain-text format | none |
| `foundry-data` | TinyWorld v2 generator with held-out domains and an overlap audit, task files (`heldout`/`seen`/`memorized` splits), four S1 splits, seeded batch sampler | none |
| `foundry-model` | M3 option scorer (`set` / `independent`); decoder (RMSNorm, RoPE, hand-written causal MHA, SwiGLU, tied embeddings), KV cache, seeded sampling (greedy, temperature, top-k, top-p) | burn |
| `foundry-s1` | System One: native decision API, batched option-ID scoring, listwise decision loss, temperature / per-task conformal / Clopper-Pearson risk thresholds on separate splits, `auto`/`review` routing | burn |
| `foundry-train` | experiment config, AdamW + warm-up/cosine + grad clipping, eval, checkpoints (safetensors), manifest, metrics | burn |
| `foundry-cli` | the `foundry` binary | none beyond the workspace |

**One external crate:** `burn` (default features off; `std, flex, autodiff,
optim, safetensors`). See `docs/DEPENDENCIES.md` for the policy and the
measured transitive count.

## Layout

```text
configs/            experiment files (decision-*.toml = M3, tinyworld-100k-decision.toml = M2 model, tinyworld-100k.toml = LM-only, smoke, bench-alloc)
crates/             the workspace crates above
data/decisions/     M3 decision splits, built from data/decision-seed/
data/tinyworld/     train / val text, generation tasks, System One calib + test cases (hash-pinned)
docs/               STATUS, WORKLOG (+ worklog/COMMANDS.md), ROADMAP, ARCHITECTURE, DEPENDENCIES, REFERENCES, results/
research/           the original seed research pack (landscape, gap analysis, catalogs)
scripts/            run_all.sh, train_m2.sh (3-seed comparison), bench_allocator.sh
vendor/fslabsallocator/   the allocator, plus docs/AI_MEMORY_REQUIREMENTS.md
```

## Attribution

Copyright 2026 **Anmol-M-0 (amaniyar000@gmail.com)**. Licensed under the
Apache License, Version 2.0 (`Apache-2.0`; see `LICENSE`). See `ATTRIBUTION.md`
for details. Third-party work keeps its own credit and licences; see `NOTICE`.
