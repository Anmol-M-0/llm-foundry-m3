# Roadmap

Status legend: **done** (implemented and tested here) · **partial** · **open**
(not started) · **blocked** (needs hardware or access this environment lacks).
A milestone is closed only when its acceptance checks pass. Compiling is not
enough.

## Track A: model building library (Burn + Rust)

| # | item | status | notes / acceptance |
|---|---|---|---|
| A1 | Typed config, strict parser, unknown-key rejection | done | `foundry-core::config`, 2 tests |
| A2 | Byte-level BPE tokenizer (train / encode / decode / file) | done | lossless on any bytes, deterministic, 5 tests |
| A3 | Decoder model: RMSNorm, RoPE, causal MHA, SwiGLU, tied embeddings | done | param count analytic = Burn count; causality test |
| A4 | KV-cache incremental decoding | done | matches full forward within 1e-4 |
| A5 | Sampling: greedy, temperature, top-k, top-p, seeded | done | reproducible per seed |
| A6 | Training loop: AdamW, warm-up + cosine, grad-norm clip, eval | done | |
| A7 | Checkpoints (safetensors) + reload + hash verify | done | `load_run` refuses tampered runs |
| A8 | ~100K-param reference model trained on bundled data | done | see `docs/results/` |
| A9 | Gradient accumulation, mixed precision (bf16/f16) | open | Burn supports both; needs config + tests |
| A10 | Resume from checkpoint (optimizer state) | open | needs Burnpack record of AdamW state |
| A11 | GPU backends (wgpu / CUDA / ROCm / Metal via Burn features) | blocked | no GPU here; one feature flag away, untested |
| A12 | Data-parallel multi-device training | open | Burn has collective ops; not wired |
| A13 | Quantised inference (int8/int4 PTQ via Burn) | open | |
| A14 | Model import (safetensors from HF: Llama/Qwen shapes) | open | key remapping exists in burn-store |
| A15 | Long-context / sliding window, GQA | open | GQA is a small change to attention |
| A16 | Streaming token-packing data loader over large shards | open | current loader is in-memory |
| A17 | Custom CubeCL kernels (fused attention) | open | benchmark first (per seed spec) |

## Track B: System One decisions (Jev / laya style)

| # | item | status | notes |
|---|---|---|---|
| B1 | Typed questions: noul / choice (2..=255) / score (2..=10) | done | validation mirrors Jev's limits |
| B2 | All questions × options in **one** batched forward, no generation | done | batching-invariance test |
| B3 | Temperature calibration; NLL / Brier / ECE report | done | recovers a known 3x over-sharpening |
| B4 | Ground-truth calibration check (biased coins with known p) | done | `true_p_error` in metrics |
| B5 | Conformal prediction sets (α = 0.1) + risk-controlled abstain + route | done | idea from laya (Apache-2.0); coverage test |
| B5b | Separate splits for temperature / conformal / risk threshold / locked test; per-task (Mondrian) gates; Clopper-Pearson risk bound | done (M2) | replaces M1's shared split and `(errors+1)/(answered+1)` heuristic |
| B11 | Held-out evaluation domains with an overlap audit | done (M2) | `foundry data audit`; 0 overlap on every held-out group |
| B6 | Non-autoregressive marker encoding (all options in one sequence, laya style) | partial (M2) | native `DecisionRequest`: all options with ID markers in the prompt, scored by equal-length ID candidates; still one row per option |
| B7 | Training against proper scoring rules beyond cross-entropy (RLCD-like) | partial (M2) | listwise cross-entropy over option IDs (a proper scoring rule), compared to LM-only over 3 seeds; RLCD itself is not public, no parity claimed |
| B8 | Open-vocabulary questions (instructions the model has not seen) | open | needs a much larger, instruction-diverse corpus |
| B9 | HTTP / MCP server exposing `/v1/systemone`-shaped API | open | would add deps; discuss first |
| B12 | Decision-only model: scores options directly, order-independent by construction | done (M3) | 57-59% test macro accuracy against 36% for the M2 approach on the same data; `results/m3/README.md` |
| B13 | Options attend to each other (`set`) | done (M3), no benefit found | `independent` was as good or better on test in all 3 seeds; prefer it |
| B14 | Risk control outside the training distribution | open | about 19% error among answered on OOD against a 10% target; needs shift detection or recalibration |
| B15 | Tree, routing, ordinal and numeric skills | open | at or near chance or the majority answer, though simple rules solve tree and much of routing |
| B16 | An answered decision can have an empty prediction set | open | allowed by the conformal method, confusing for callers: abstain, or always include the chosen option |
| B10 | Reference: openjev model card (huggingface.co/openjev/openjev) | blocked | host not allowed in this session |

## Track C: experiment control plane (from the seed spec)

| # | item | status | notes |
|---|---|---|---|
| C1 | Run directories, append-only events, lifecycle state machine | done | |
| C2 | Content-addressed artifacts, atomic commit, `verify` | done | tamper test |
| C2b | Every data file hash-pinned; run seal with optional HMAC-SHA256 (`FOUNDRY_RUN_KEY`); manifest cross-check | done (M2) | unkeyed seals catch accidents only |
| C3 | Manifest: config, data fingerprints, environment, artifacts | done | |
| C4 | `runs list / inspect`, `verify`, `validate`, `doctor` | done | |
| C5 | `compare <run-a> <run-b>` with variance across seeds | done (M2) | `runs compare`, `--seed`, `summary.tsv` |
| C6 | `reproduce <run>` | open | everything needed is recorded |
| C7 | OpenAI-compatible HTTP inference adapter, cross-engine eval | open | seed Phase 2 |
| C8 | OpenTelemetry export | open | |
| C9 | CI workflow (fmt, clippy -D warnings, test) | open | commands documented in STATUS |

## Track D: allocator (fslabsallocator); see `vendor/fslabsallocator/docs/AI_MEMORY_REQUIREMENTS.md`

**Direction (owner's goal):** fslabsallocator evolves *alongside* LLM Foundry
and is built around AI use. It is not a general-purpose allocator that we only
benchmark. Each milestone should feed the allocator real AI memory patterns
(tensor buffers in training steps, per-phase train/eval peaks, KV caches,
weight loading, many-thread inference), and each allocator feature should be
measured on foundry workloads (`scripts/bench_allocator.sh` and the per-phase
peaks in every run manifest). Concretely, in order: the host tier tuned for
training and inference loops (M2: runtime config, limits, peaks, futex locks,
THP); then the paged KV-cache pool and the device-allocator core with a CPU
mock backend (D8–D10), wired into `foundry-model`; then real device backends
when hardware is available (D12+). The "keep it as an experiment" advice
from the M1 review applies to *claims*: it stays the default allocator, and a
benefit is claimed only once the controlled comparison shows one.

| # | item | status |
|---|---|---|
| D0 | Host allocator as the global allocator of every foundry binary, sampled per log step | done |
| D1 | Phase 1 host: runtime config builder + `FSLABS_CONF` | done (M2) |
| D2 | Phase 1: adaptive spin -> futex locks, 128-256+ arenas | done (M2): 3-state futex mutex, up to 256 arenas |
| D3 | Phase 1: O(1) size-segregated large-run search | done (owner's allocator update, 2026-12-23): segments indexed by longest free run; 16 GiB fragmented heap 47 s -> 76 ms (`vendor/fslabsallocator/docs/results/run-index.txt`) |
| D4 | Phase 1: background purge + cgroup v2 / PSI pressure hook | done, opt-in (owner's updates, 2026-12-23): `fslabsallocator_ctl::background` thread, idle-only `decay()`, purging from 80% / 95% of the cgroup limit, `on_pressure` callback. The owner's test under a 416-448 MiB limit was killed without it and completed with it. Open: a real cgroup v2 host (tested on fake files only), and use in foundry, where it is not switched on yet and has not been measured |
| D5 | Phase 1: THP opt-in, MADV_FREE vs DONTNEED policy | done (M2) |
| D6 | Phase 1: lock-free ctl metrics, peaks with reset, fragmentation ratio | done (M2); per-phase peaks recorded in every run manifest |
| D6b | AI workload profile + controlled benchmark against the system allocator | done (M2): +16-24% throughput, 1.76x peak RSS; `scripts/bench_allocator.sh` |
| D6c | Huge-block cache admission fitted to the AI workload (size-binned), phase-end purge from per-phase peaks | open (next): the owner's updates cut M2 peak RSS from 93 to 78 MiB (system allocator: 53). M3 shows a second need: its tens-of-MiB tensors seem to miss the cache, giving 4.0M page faults against 0.46M with the system allocator; huge pages hide this (0.35M) |
| D6d | Benchmark on M3 decision training | done (M3): no speed advantage over the system allocator, 6% more RSS; `scripts/bench_decision.sh`, `docs/results/m3/README.md` |
| D7 | Phase 1: debug mode (redzones, poison, double-free, leaks) | open |
| D8 | Phase 2: `fslabsallocator-device` traits + out-of-band metadata | open (next) |
| D9 | Phase 2: stream-ordered deferred free + **CPU mock backend** | open (next) |
| D10 | Phase 2: paged KV-cache block pool (refcount, COW, swap hooks) | open (next) |
| D11 | Phase 2: pinned-host pool abstraction | open |
| D12 | Phase 3: CUDA backend via dlopen, VMM expandable segments, graph pools, OOM ladder, ffi | blocked (no GPU/driver) |
| D13 | Phase 4: multi-GPU, IPC/fabric, NCCL/GDS/RDMA, ROCm, Metal, tenant quotas | blocked |
| D14 | NUMA arenas, hugetlbfs, mlock, shm pools | open (needs multi-socket host to validate) |

## Next three steps (proposed, after M3)

1. **Fix the families that learned nothing** (B15): tree and domain routing first, because simple
   rules show the information is in the text. Find out why the model misses it before scaling up.
2. **Make abstention safe on unfamiliar data** (B14), starting with a score for "this case does not
   look like the calibration data", and settle the empty prediction set (B16).
3. **Allocator, evolving with the AI workload:** D8-D10 (device-allocator core, CPU mock backend,
   paged KV pool wired into `foundry-model`'s KV cache), and measuring D4's background reclaimer
   on foundry runs. Each step is measured on foundry runs (`scripts/bench_allocator.sh`,
   `scripts/bench_decision.sh`); a benefit is claimed only when that comparison shows one.

Carried over from M2: held-out arithmetic is still weak (numeric choice is at chance on OOD), and
unseen question wording is still not tested.
