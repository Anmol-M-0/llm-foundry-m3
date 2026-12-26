# Gap analysis and research opportunities

## 1. Landscape map

| Area | Strong incumbents | Rust position | Opportunity level | Why |
|---|---|---|---|---|
| Transformer model definitions | Transformers, Megatron, OLMo-core, JAX/MaxText | Candle/Burn, incomplete architecture breadth | Medium | Build interoperability and conformance before a new model API |
| Single-node inference | llama.cpp, mistral.rs, MLX, vLLM | Good and improving | Medium | Model coverage, kernels and measured portability still matter |
| Multi-GPU inference and serving | vLLM, SGLang, TensorRT-LLM, Dynamo | Limited / emerging | High | Rust systems layer could add observability/control plane or targeted components |
| Distributed pretraining | Megatron, DeepSpeed, TorchTitan, NeMo | Early | High but high risk | Expensive to compete; start with orchestration and checkpoint contracts |
| SFT / DPO / RL | TRL, OpenRLHF, verl, NeMo RL | Fragmented | High | Rust can own reproducible rollout and job coordination around existing trainers |
| Agentic environments | OpenEnv and specialized sandboxes | Early Rust components | Medium-high | Safe isolation, deterministic replay and trajectory capture need strong systems |
| Data curation | DataTrove, NeMo Curator, FineWeb, Dolma, Argilla | Good general data foundations | Medium-high | Data provenance, token packing, lineage and quality tests are differentiators |
| Model evaluation | Inspect, lm-eval, HELM, MLPerf | No dominant Rust-native suite | High | Strong wedge for engine-neutral trace/evaluation infrastructure |
| GPU kernels | Triton, CUTLASS, FlashInfer, FlashAttention, TileLang | CubeCL and Rust bindings | High but specialist | Portability and safe systems interface, but peak performance is hard |
| Model assets | HF Hub, safetensors, GGUF, ONNX | Strong Rust foundations | Medium | Build compatibility/conformance, not a proprietary artifact format |

## 2. Ranked opportunity hypotheses

These are strategic hypotheses for validation, not factual claims that no competing project exists.

### Opportunity 1 — Cross-engine experiment and evaluation fabric

**Priority: Very high / recommended wedge.**

Build a reproducible evaluation and experiment system that can run the same pinned inputs and evaluation suites against local Rust engines, C++ runtimes, Python serving engines, and hosted APIs. Record full provenance and per-example traces.

Why it matters: model research, inference optimization, and deployment all need trustworthy comparisons. Existing benchmark frameworks are valuable, but a systems-focused Rust control plane can unify model assets, engine versions, hardware context, traces, metrics, and repeatable experiment runs.

Research questions:
- Can a single run manifest define equivalent model requests across engines despite chat template, tokenizer and sampling differences?
- What is the minimum metadata required for a truly reproducible generation result?
- How should warmup, concurrency, streaming, prompt-length distribution, and cache state be standardised?
- How to separate model capability regressions from backend or hardware regressions?

### Opportunity 2 — Rust-native agentic RL rollout coordinator

**Priority: High / phase 2-3.**

A durable runtime coordinating policy inference, environment workers, sandboxed tools, reward graders, trajectory storage and trainer updates. It should interoperate with TRL, OpenRLHF, verl, NeMo RL and OpenEnv rather than replacing them.

Research questions:
- How do rollouts remain attributable to the correct policy/checkpoint when training and inference run asynchronously?
- How do we capture exact generated tokens, tool results, environment state, reward version and sampling settings?
- What are the throughput/latency bottlenecks between rollout workers and trainer workers?
- How are task cancellation, retries, replay and sandbox isolation implemented safely?

### Opportunity 3 — Portable model compatibility and conformance suite

**Priority: High / phase 2.**

Create a cross-runtime conformance corpus for tokenizer, chat template, special tokens, structured output, log-probability, stop conditions, sampling and weight conversion. Build on existing artifacts; do not define a new format without a demonstrated need.

### Opportunity 4 — Dataset lineage and token pipeline

**Priority: Medium-high.**

Rust streaming ingestion, document extraction, deduplication, quality filters, tokenization, deterministic sequence packing and data provenance, using Arrow/Parquet, Polars/DataFusion, DataTrove and Hugging Face datasets as interoperability points.

### Opportunity 5 — KV cache and inference observability

**Priority: Medium-high.**

A cross-engine measurement layer for KV-cache occupancy, prefix reuse, context lengths, prefill/decode phase split, cache transfer, latency distribution, and request routing. Could grow into a cache coordination component after benchmarks show a gap.

### Opportunity 6 — Native Rust training framework for frontier models

**Priority: High impact but very high risk.**

A training stack based on Burn/CubeCL or numr/boostr could be valuable, but full distributed training requires broad kernel coverage, numerical stability, mature collectives, topology-aware communication, optimizer-state sharding, checkpointing, mixed precision and multi-vendor hardware. Build only a measured slice after evaluating existing efforts.

## 3. Differentiation matrix

| Candidate | User pain | Technical moat | Feasibility as first project | Reuse existing ecosystem | Recommendation |
|---|---|---|---|---|---|
| Another Rust agent framework | Medium | Low-medium | High | Medium | Do not choose as the main thesis |
| Another local inference engine | High | High | Low-medium | Low | Only with a specific kernel/model target |
| Rust tensor library | High | Very high | Low | Low | Avoid duplicating Burn/Candle/numr without strong evidence |
| Experiment/eval fabric | High | Medium-high | High | Very high | Start here |
| RL rollout/runtime coordinator | High | High | Medium | High | Build after control plane and adapters |
| Dataset pipeline and lineage | High | Medium | Medium-high | High | Strong optional second wedge |
| KV cache systems component | High | High | Medium-low | High | Research after measurement, not before |

## 4. Technical risks

- **Backend equivalence:** same prompt can produce different token IDs or outputs if templates, BOS/EOS handling, tokenizer versions, sampling defaults or stop sequences differ.
- **Benchmark contamination:** benchmarks can be in model training data or optimized against; keep hidden/private test splits where possible and rotate tasks.
- **Judge instability:** model-as-judge evaluation is version-sensitive and can be biased; store judge inputs, prompt, scoring schema and calibration results.
- **Performance noise:** GPU clocks, thermal state, concurrent processes, compilation, cache warmup, prompt lengths and sampling can dominate measured variance.
- **License restrictions:** model weights and training data may have additional terms; maintain a provenance and usage policy field for every asset.
- **Distributed state correctness:** stale checkpoints, duplicate rollouts, partial writes and inconsistent policy versions can silently invalidate results.
- **Rust ecosystem churn:** frameworks and crate APIs are moving quickly; isolate them behind adapter traits and pin versions.
- **GPU portability illusion:** shared API surface does not imply identical precision, kernel coverage, or peak performance.
- **Over-broad scope:** trying to own model architecture, training, inference, agents, databases and UI at once will stall the project.

## 5. What would falsify the recommended wedge?

Reconsider the project thesis if:
- Existing evaluation tooling already provides the complete engine-neutral provenance, trace and hardware comparison workflow you need with low integration cost.
- Target users do not value reproducibility or cross-engine comparison enough to adopt another tool.
- Backend APIs cannot expose the metadata required for fair comparison and the project cannot instrument them adequately.
- A Rust-native training system proves to be the compelling user pull and the team has the GPU/compiler expertise and compute budget to pursue it.

Interview 5-10 open-model maintainers, inference engineers, and applied research teams before expanding beyond the first measurable use case.
