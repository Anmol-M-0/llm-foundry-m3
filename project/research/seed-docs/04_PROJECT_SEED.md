# Project seed: Rust LLM Foundry

## Product definition

**Rust LLM Foundry** is a local-first, reproducible workbench for defining and comparing LLM experiments across models, datasets, training tools, inference engines and evaluation suites.

The initial user is a model engineer, systems researcher, or advanced applied-ML developer who is tired of scattered scripts, inconsistent benchmark settings, missing run provenance, and difficulty comparing engines.

## Core objects

- **Project:** namespace and policies for an experiment collection.
- **ModelRef:** source, immutable revision, weight format, architecture metadata, tokenizer and template identity.
- **DatasetRef:** source, revision/snapshot, split, license/provenance, transform lineage and content fingerprint.
- **ExperimentSpec:** model + data + backend + method + parameters + seed + resource constraints + evaluation suite.
- **Run:** immutable experiment execution instance with lifecycle state and environment fingerprint.
- **Artifact:** content-addressed file/object, typed by role (checkpoint, logs, prediction, trace, dataset shard, tokenizer, report).
- **Event:** append-only lifecycle or measurement record.
- **Evaluation:** versioned task set, scorer and grader configuration.
- **Trace:** per-sample input, tokenized request metadata, output, tool/environment events, scoring and timing.
- **Backend:** an adapter with declared capabilities, version, runtime and health/preflight interface.

## Repository layout (target)

```text
rust-llm-foundry/
  Cargo.toml
  crates/
    foundry-core/          # stable types, IDs, manifests, events, capabilities
    foundry-manifest/      # schema, parsing, migration and validation
    foundry-store/         # artifact store, hashing, manifests, local/object storage
    foundry-engine/        # backend traits and execution contracts
    foundry-adapters/      # mistral.rs, HTTP, CLI/subprocess, Python trainer adapters
    foundry-eval/          # tasks, metrics, graders, comparison and regression gates
    foundry-trace/         # event model, trace schema, OpenTelemetry bridge
    foundry-scheduler/     # local workers first; distributed execution later
    foundry-cli/           # command line UX
    foundry-api/           # optional control API
  integrations/
    python/                # thin bridge for PyTorch/Megatron/TRL frameworks
    inspect-ai/            # importer/exporter or runner adapter
    hf-hub/                # Hub and artifact workflows
  schemas/
    experiment.schema.json
    run-event.schema.json
    trace.schema.json
  examples/
  benchmarks/
  docs/
```

The included seed workspace intentionally implements only the first types and CLI. It is a scaffold to establish boundaries, not a claim that these modules already work.

## Design principles

1. **Manifest-first.** Every run starts from a versioned, validated, reviewable specification.
2. **Immutable provenance.** Pin code revision, model revision, dataset snapshot, tokenizer, prompt template, hardware and environment.
3. **Adapters, not lock-in.** Backends declare capabilities. Avoid a lowest-common-denominator API that silently drops unsupported features.
4. **Capability-aware validation.** Fail before expensive work when a backend cannot support the requested feature or precision.
5. **Explicit randomness.** Record seeds, sampling settings, deterministic flags, and cases where the backend cannot guarantee determinism.
6. **Traceability by default.** Preserve per-example traces and aggregate metrics; allow privacy-safe redaction and retention policies.
7. **No implicit mock results.** If a backend is unavailable, fail clearly or enter explicit test mode; never fabricate production run results.
8. **Crash consistency.** Use append-only state transitions and atomically committed artifacts.
9. **Polyglot pragmatism.** Rust controls lifecycle and data contracts; Python/CUDA workers remain first-class where they have better kernels or research ergonomics.
10. **Benchmark before rewrite.** Native Rust implementation is a hypothesis to test, not a moral requirement.

## V0 command UX

```text
foundry init ./my-llm-project
foundry doctor
foundry validate experiment.toml
foundry run experiment.toml
foundry runs list
foundry runs inspect <run-id>
foundry compare <run-a> <run-b>
foundry eval list
foundry eval run <suite> --model <model-ref> --backend <backend>
foundry artifacts verify <run-id>
foundry reproduce <run-id>
```

Initial seed implements `init`, `doctor`, and a lightweight `validate`. The remaining commands are target UX, not yet implemented.

## V0 experiment manifest (illustrative)

```toml
schema_version = 1
name = "small-model-inference-baseline"
seed = 42

[model]
source = "hf://Qwen/Qwen3-0.6B"
revision = "PIN_A_COMMIT_OR_TAG"
format = "safetensors"
tokenizer = "tokenizer.json"
chat_template = "model-default"

[dataset]
source = "file://datasets/eval.jsonl"
revision = "sha256:REPLACE_WITH_CONTENT_HASH"
split = "test"

[backend]
type = "mistral-rs"
version = "PIN_BACKEND_VERSION"
endpoint = "http://127.0.0.1:1234"

[execution]
max_samples = 100
max_new_tokens = 128
concurrency = 1
warmup_requests = 5

[evaluation]
suite = "basic-generation-v1"
metrics = ["exact_match", "json_validity", "ttft_ms", "tokens_per_second"]
```

This is a documentation example; the minimal starter validator checks basic required fields and is not a complete TOML parser or production schema validator.

## First vertical slice

1. Create a manifest and validate required fields.
2. Launch or connect to one OpenAI-compatible inference endpoint.
3. Load a local JSONL prompt dataset.
4. Execute requests with explicit sampling and concurrency settings.
5. Capture each request/response, errors and timings in JSONL traces.
6. Write a run manifest with content hashes, versions, model/dataset metadata and environment details.
7. Produce a summary report and compare against a second run.
8. Add the same tests for mistral.rs and llama.cpp, then vLLM or SGLang.

## Security and trust boundaries

- Never execute arbitrary model-provided shell or Python tools inside the control-plane process.
- Use isolated containers/VMs for agentic environments and untrusted datasets.
- Treat downloaded model config, tokenizer metadata and remote artifacts as untrusted input.
- Verify hashes and record the origin of model weights and datasets.
- Redact credentials and sensitive prompt data from traces; support per-project retention controls.
- Do not log API keys, authorization headers, or secret-bearing environment variables.
- Apply resource quotas and cancellation to workers; never allow a task to silently outlive its run.
