# Executive recommendation

## Recommendation

Create a project with the working name **Rust LLM Foundry**: a Rust-first, open, reproducible development workbench for LLM experiments and model systems. The name is provisional and has not been checked for trademark, package, or domain conflicts.

The project should initially own the *control plane and research workflow*, not every numerical kernel. Its job is to make model experiments portable, reproducible, measurable, and composable across the strongest existing engines.

### The initial product thesis

> One experiment specification should be able to describe a model, dataset, training or inference backend, evaluation suite, resource budget, and reproducibility requirements; execute through interchangeable engines; and produce a fully traceable run record with portable artifacts and comparable results.

This is an under-served integration layer between the fast-moving Python/GPU research ecosystem and Rust's strengths in reliable systems software, concurrency, storage, APIs, and tooling.

## Why this is the better starting point

1. **Avoids a losing day-one competition.** Megatron Core, PyTorch/TorchTitan, DeepSpeed, vLLM, SGLang, TensorRT-LLM, FlashAttention, and FlashInfer are large, specialist efforts. A new Rust project cannot match their hardware coverage or kernel maturity by recreating them all.
2. **Uses Rust where it is unusually valuable.** Experiment state, artifact integrity, scheduling, worker processes, data movement, event logs, API protocols, concurrency, and long-lived services benefit from explicit types and robust failure handling.
3. **Connects the ecosystem instead of fragmenting it.** Candle, Burn/CubeCL, mistral.rs, HF artifacts, Python training stacks, and current serving engines can be exposed through stable adapter contracts.
4. **Creates a useful user-facing result early.** A developer should be able to run the same evaluation suite against mistral.rs, llama.cpp, vLLM, SGLang, and hosted APIs, then compare quality, latency, throughput, memory, and cost with reproducible run metadata.
5. **Leaves room for frontier research.** Once a common measurement and execution platform exists, native Rust work can target high-value bottlenecks: model interoperability, KV-cache experiments, scheduling, data pipelines, small-scale training, quantization, kernels, or RL rollout coordination.

## The project wedge

### Phase 1 — Experiment and evaluation control plane

- Typed experiment, model, dataset, backend, metric, and artifact records.
- Deterministic run manifests and append-only event logs.
- CLI to validate, launch, inspect, compare, and reproduce runs.
- OpenAI-compatible inference adapter and subprocess adapter.
- Evaluation harness for exact, deterministic tests plus model-graded tasks with recorded judge prompts and versions.
- Per-example input/output traces and artifacts, with hashes and source provenance.

### Phase 2 — Real backend adapters

- **Inference:** mistral.rs in-process or HTTP; llama.cpp server; vLLM and SGLang HTTP APIs; optional TensorRT-LLM and MLX adapters.
- **Model assets:** Hugging Face Hub, safetensors, GGUF, tokenizer metadata, model config, chat templates, revision pins.
- **Training:** invoke and monitor existing scripts first (TorchTitan, Megatron, TRL, OpenRLHF, verl, Axolotl, Unsloth) and normalize their outputs/checkpoints. Do not claim native compatibility until tested.
- **Data:** Arrow/Parquet-compatible dataset manifests; HF datasets and DataTrove integration through external processes initially.

### Phase 3 — Training and agentic RL loop

- Dataset transformation and lineage.
- Rollout workers and environment adapters.
- Reward/scorer interfaces, GRPO/PPO/DPO experiment specifications, and trainer connectors.
- Separate policy/trainer and inference/rollout workers; explicit checkpoint transfer and versioning.
- Use OpenEnv-compatible isolated environments rather than executing untrusted tasks in the control-plane process.

### Phase 4 — Native Rust differentiation

Choose one narrow technical bet based on measured data:
- Portable GPU kernel and backend work using CubeCL or another validated runtime.
- A Rust-native model import/compatibility and conformance layer.
- A high-performance dataset streaming / token packing pipeline.
- KV cache and prompt-prefix reuse measurement or cache coordination.
- Small-model pretraining and post-training with Burn/Candle, then progressively scale only after numerical and systems validation.

## What not to build first

- A general-purpose replacement for PyTorch.
- A new CUDA kernel language before testing CubeCL, Triton, TileLang, and vendor kernels.
- A complete distributed pretraining stack intended to compete with Megatron/DeepSpeed.
- A new generic agent framework; agents are a consumer of the experiment and evaluation infrastructure.
- A new vector database, generic RAG wrapper, chat UI, or API-only provider abstraction as the central thesis.
- A “pure Rust” constraint that rejects the best available kernel libraries or Python training systems without a demonstrated advantage.

## Initial technical stack recommendation

| Concern | Initial choice | Rationale |
|---|---|---|
| Core language | Stable Rust | Type-safe orchestration and systems layer |
| Workspace | Cargo workspace, small crates | Clear boundaries and independent testing |
| Model inference | mistral.rs first; HTTP adapters for vLLM/SGLang/llama.cpp | A real Rust inference anchor plus industry interoperability |
| Numerical experimentation | Candle and Burn evaluated side-by-side | Two established Rust-native ML approaches; avoid premature lock-in |
| GPU kernel work | CubeCL as the first candidate; benchmark against Triton/CUDA backends | Multi-backend ambition, but benchmark before committing |
| Model assets | Hugging Face Hub, safetensors, GGUF, tokenizer.json, config.json | Interoperate with the ecosystem rather than invent formats |
| Data | Arrow/Parquet, Polars/DataFusion, HF Datasets/DataTrove adapters | Columnar formats and reusable pipelines |
| Experiment record | Versioned JSON/TOML manifest + append-only events + content hashes | Reproducibility and stable interchange |
| Observability | OpenTelemetry-compatible traces/metrics/logs | Connect to existing production tools |
| Evaluation | Native simple scorers + adapter to Inspect AI and lm-evaluation-harness | Avoid rebuilding every benchmark |
| Environments | OpenEnv-style external sandbox protocol | Isolate tools and RL rollouts |

## First 90-day success criteria

By the end of the first 90 days, the project should be able to:

1. Run a pinned evaluation suite against at least three engines (mistral.rs, llama.cpp, and one of vLLM/SGLang or a hosted OpenAI-compatible endpoint).
2. Produce one reproducible run manifest, per-example traces, and content-addressed output artifacts.
3. Report TTFT, inter-token latency, end-to-end latency, throughput, token counts, error rate, and memory measurements where the backend exposes them.
4. Compare runs across model revision, quantization, prompt template, backend, and hardware without conflating variables.
5. Run unit, protocol-conformance, golden-output, and failure-recovery tests in CI.
6. Demonstrate a small-model training or fine-tuning experiment through an external trainer adapter, with checkpoint provenance captured.

## Strategic positioning

Do not market the initial system as “the Rust PyTorch” or “frontier training in Rust.” Position it as **the reproducibility and systems layer for open LLM development**. Become useful to model researchers by reducing the friction between experiment design, engine selection, evaluation, and performance diagnosis. Earn the right to build lower-level pieces with evidence from real workloads.
