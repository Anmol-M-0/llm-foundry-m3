# Implementation roadmap

The roadmap is milestone-based. Do not advance merely because code exists; advance when acceptance criteria and benchmarks pass.

## Milestone 0 — Scope and repository foundation (week 1)

**Deliverables**
- Cargo workspace, project README, license and contribution/security policy.
- Architecture decision records (ADR) for manifest, event schema, local storage and async runtime.
- Threat model and data/license provenance policy.
- Benchmark baseline plan and first sample workload.

**Acceptance**
- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` pass in CI once Rust is installed.
- Schema versioning is explicit.
- No secrets or fake production outputs in examples.

## Milestone 1 — Manifest, typed core, and CLI (weeks 2-3)

**Deliverables**
- Typed IDs, experiment spec, model/dataset/backend references, capability descriptors and run lifecycle.
- Real schema parser and validator (TOML/JSON; use serde + a maintained parser rather than hand-rolled production parsing).
- `foundry init`, `foundry doctor`, `foundry validate`.
- Unit and schema compatibility tests.

**Acceptance**
- Invalid model revision, missing dataset fingerprint, invalid limits and unsupported features are actionable errors.
- Manifest migration tests preserve behavior across schema versions.

## Milestone 2 — Run store and artifact integrity (weeks 3-5)

**Deliverables**
- Append-only run event store and local metadata database.
- Content-addressed artifact store.
- Crash-safe writes, atomic commits and artifact verification.
- Run state transitions and idempotency handling.

**Acceptance**
- Process kill during artifact commit does not expose a partial artifact.
- Repeated event delivery does not duplicate state transitions.
- Hash verification catches altered artifacts.

## Milestone 3 — First inference vertical slice (weeks 5-7)

**Deliverables**
- Generic OpenAI-compatible HTTP backend.
- One concrete Rust backend adapter (mistral.rs endpoint or SDK).
- JSONL dataset reader, sample executor and streaming capture.
- Per-example trace, latency metrics and summary report.

**Acceptance**
- Same pinned prompt set is replayed twice and traces show exact model/backend/config identifiers.
- Timeout, backend unavailable, malformed JSON, cancellation and partial streaming are tested.

## Milestone 4 — Cross-engine evaluation (weeks 7-9)

**Deliverables**
- llama.cpp server adapter and vLLM or SGLang adapter.
- Basic deterministic scorers and versioned suite definitions.
- Evaluation report comparing quality and performance.
- Normalization for tokenizer/template identity and backend capabilities.

**Acceptance**
- At least three engines run the same declared suite.
- Unsupported capabilities are surfaced, not silently ignored.
- Comparison includes median/p95 latency, TTFT, inter-token latency, tokens/s, errors and concurrency.

## Milestone 5 — Experiment reproduction and Python training adapter (weeks 9-11)

**Deliverables**
- Reproduce a run from its manifest and artifact references.
- Python worker protocol and one trainer integration (choose TRL or Axolotl first; add TorchTitan/Megatron later).
- Capture training config, code revision, environment, dataset fingerprints and checkpoint hashes.

**Acceptance**
- An external training run can be launched, monitored, stopped and resumed where the trainer supports it.
- Checkpoint and logs become discoverable artifacts.
- Failed process and incomplete checkpoint cases are handled safely.

## Milestone 6 — Research-grade evaluation and traces (weeks 11-13)

**Deliverables**
- Import/export or adapter for Inspect AI or lm-evaluation-harness.
- Model-graded scoring with judge provenance and calibration.
- Trace redaction and configurable retention.
- CI regression gates on deterministic test suite.

**Acceptance**
- Every metric is traceable to inputs, scorer version and model/backend config.
- Nondeterministic tests report variance rather than hiding it.

## Milestone 7 — Agentic rollout prototype (weeks 14-18)

**Deliverables**
- Environment adapter based on OpenEnv-style contract.
- Isolated worker/sandbox execution.
- Trajectory schema with policy revision, token stream, tools, observations and reward.
- One offline or toy RL integration with a known trainer.

**Acceptance**
- A rollout is reproducible/replayable from captured state and versioned tools where possible.
- Policy version and reward/scorer versions are recorded for each trajectory.
- Sandbox failure cannot compromise control-plane state.

## Milestone 8 — Performance research fork (after milestone 6)

Pick one hypothesis, write an RFC, benchmark against incumbent, and prototype only if the gap is evidenced:
- tokenization/packing throughput;
- artifact/checkpoint I/O;
- KV-cache metrics and reuse;
- portable attention or quantization kernel;
- local scheduler / rollout worker utilization.

**Acceptance**
- Baseline, dataset, hardware, warm-up, concurrency and metric methodology are published.
- Improvement is statistically meaningful and does not regress correctness or portability beyond explicit trade-offs.

## Project management rules

- Keep milestone status in an issue tracker; never mark acceptance complete based only on compilation.
- Every backend integration needs protocol tests and a reference workload.
- Track upstream versions and API changes in a compatibility matrix.
- Keep a `KNOWN_LIMITATIONS.md` and publish unsupported paths.
- Any change to schemas or event semantics requires an ADR and migration test.
