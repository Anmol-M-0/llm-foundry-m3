# Architecture and component contracts

## 1. High-level architecture

```mermaid
flowchart TD
  CLI[CLI / API] --> CTRL[Experiment Control Plane]
  CTRL --> VAL[Manifest & Capability Validator]
  VAL --> SCHED[Local Scheduler / Worker Manager]
  CTRL --> META[(Run Metadata & Event Log)]
  SCHED --> INF[Inference Adapters]
  SCHED --> TRN[Training Adapters]
  SCHED --> EVAL[Evaluation Workers]
  INF --> M1[mistral.rs / Candle]
  INF --> M2[llama.cpp / vLLM / SGLang / MLX]
  TRN --> T1[TorchTitan / Megatron / TRL / verl]
  TRN --> T2[Burn / Candle native experiments]
  EVAL --> TRACE[Trace & Metric Pipeline]
  M1 --> TRACE
  M2 --> TRACE
  T1 --> ART[(Artifact Store)]
  T2 --> ART
  TRACE --> ART
  META --> REPORT[Comparison / Regression Reports]
  ART --> REPORT
```

The control plane owns declarative experiment state and coordination. Workers perform potentially expensive or unsafe operations in separate processes/containers. The artifact store is the durable source of truth for model/data snapshots, logs, traces, checkpoints and reports.

## 2. Key contracts

### Backend capability descriptor

Each backend reports:
- backend name, version and runtime build identifier;
- model architectures and weight formats supported;
- modalities supported (text, image, audio, video, action);
- dtypes and quantization formats;
- context length and streaming support;
- tool/structured-output/grammar support;
- parallelism modes and device topology support;
- prompt cache/KV-cache instrumentation availability;
- deterministic sampling guarantees and unsupported conditions;
- measurement hooks and known limitations.

Validation must reject unsupported requested features rather than silently ignoring configuration.

### Execution interface

The long-term trait should be async and cancellation-aware. A minimal conceptual API:

```rust
trait Backend {
    fn descriptor(&self) -> BackendDescriptor;
    async fn preflight(&self, spec: &ExperimentSpec) -> Result<PreflightReport>;
    async fn execute(&self, request: ExecutionRequest,
                     sink: EventSink,
                     cancel: CancellationToken) -> Result<ExecutionSummary>;
}
```

The starter code avoids dependencies and defines synchronous placeholder traits only. Production implementation should use Tokio or another chosen async runtime and an explicit cancellation primitive.

### Event model

Events are append-only and include:
- run_created / run_validated / run_started;
- worker_started / worker_heartbeat / worker_stopped;
- sample_started / token_stream / tool_call / tool_result / sample_completed;
- metric_recorded / artifact_committed;
- checkpoint_saved / checkpoint_restored;
- run_completed / run_failed / run_cancelled.

Each event carries `run_id`, sequence number, timestamp, producer, schema version and correlation IDs. Idempotency keys prevent duplicate writes during retries.

### Artifact model

Use content-addressed storage:
- `sha256:<digest>` identity;
- artifact type and media type;
- parent/source artifacts and transformation step;
- origin URI and immutable revision;
- size, checksum, created timestamp, retention class and license/provenance metadata.

Prefer existing payload formats: safetensors, GGUF, ONNX where appropriate, tokenizer.json, JSONL, Arrow/Parquet, and standard model configs.

### Trace model

A trace should preserve:
- normalized input and safe/redacted raw payload;
- model + tokenizer + template revisions;
- token IDs or token counts, where permitted;
- backend version, hardware, runtime and quantization;
- sampling settings, stop rules and determinism state;
- time-to-first-token, token inter-arrival, total latency, throughput;
- output, structured parse result and errors;
- tool calls, tool results, environment state and rewards for agentic tasks;
- scorer identity, grader prompt, judge version and metric result.

For streaming tasks, preserve event ordering and timestamps. Store raw traces separately from aggregates; make retention configurable.

## 3. Storage choice

Start local-first:
- metadata: SQLite or a simple append-only JSONL store for the first prototype;
- artifacts: content-addressed local filesystem with manifest index;
- large tables: Parquet/Arrow;
- remote expansion: S3-compatible object storage and PostgreSQL metadata when multi-user or distributed operation is needed.

Do not start with a custom database or distributed filesystem. Benchmark filesystem/object storage and consider 3FS only for a suitable scale-out deployment.

## 4. Worker execution and failure semantics

- Run adapters in child processes or containers.
- Capture stdout/stderr separately from structured events.
- Enforce timeouts, memory/GPU budgets and cancellation.
- Distinguish worker crash, backend error, invalid data, out-of-memory, timeout, cancellation and scorer failure.
- Retry only idempotent steps. Never blindly rerun training or tool execution after an ambiguous completion.
- Commit artifacts via temporary write + fsync + atomic rename or object-store multipart completion.
- A run may transition only through valid state transitions; terminal state is immutable unless an explicit recovery operation creates a new attempt.

## 5. Polyglot bridge

The Python bridge should be a thin protocol client/worker:
- receives a versioned JSON request or reads a manifest;
- launches the requested trainer (TRL, Megatron, TorchTitan, verl, etc.);
- streams normalized events and metrics;
- registers checkpoints/logs/artifacts with hashes;
- returns exit status and execution summary.

Do not duplicate framework internals or import unstable Python symbols into the Rust control plane. Keep the adapter as an isolated versioned integration.

## 6. Distribution evolution

1. **Local single machine:** one CLI, local process workers, SQLite/local files.
2. **Single node, multi-GPU:** resource-aware local worker manager, GPU topology and concurrency controls.
3. **Multi-node:** external scheduler integration (Slurm/Kubernetes/Ray adapters) rather than inventing a cluster manager immediately.
4. **Service mode:** authenticated API, tenant/project isolation, object storage, Postgres, worker pools, distributed event ingestion.
5. **Research cluster:** rollout and training worker pools with queue backpressure, policy version tracking and checkpoint orchestration.

## 7. Security requirements

- Signed or hash-verified manifests/artifacts for high-assurance mode.
- Secrets injected at execution time, never stored in manifests or traces.
- Per-project ACL and tenant boundaries for service mode.
- Sandboxed code execution and network policy for agent environments.
- Dataset PII/license scanning hooks and restricted artifact classes.
- Audit events for model/dataset import, execution, export and deletion.
