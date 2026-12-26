# Benchmark methodology and success criteria

## 1. Why benchmarking is part of the product

The project should not become a benchmark aggregator that produces misleading ranks. Its value is controlled, reproducible, workload-aware comparison. Report the configuration and raw measurements that produced every aggregate.

## 2. Inference metrics

- Time to first token (TTFT): request start to first generated token.
- Inter-token latency (ITL): per-token time between streamed tokens; report median and tail percentiles.
- End-to-end latency (E2E): request start to completion.
- Output tokens per second and total tokens per second.
- Requests per second and concurrent in-flight requests.
- Error/timeout/cancel rate.
- Peak and steady-state memory: GPU VRAM, host RAM, KV-cache allocation where exposed.
- Cold start, model load time and compilation time.
- Cache state: cold/warm, prefix cache hit/miss/reuse ratio, context length.
- Cost and energy per token/request where reliable measurements are available.

Report p50, p90, p95 and p99 where sample size supports them. Never report a single fastest run as the result.

## 3. Training metrics

- tokens per second (global and per GPU), samples per second and step time;
- MFU or other clearly defined hardware utilisation metric;
- loss curves and validation outcomes;
- GPU utilization, memory, communication and data-loader wait;
- checkpoint time, checkpoint size, restart/recovery time;
- wall-clock cost and energy when measured;
- convergence and numerical parity, not only throughput.

## 4. Evaluation dimensions

- Accuracy / exact match / structured schema validity.
- Reasoning and task-specific outcomes.
- Coding completion, patch correctness and tests passed.
- Tool selection, argument validity and tool execution success.
- Agentic task success, step count, tool cost and wall time.
- Robustness to prompt variations and malformed inputs.
- Safety/refusal/prompt injection tests, under explicit policy and scope.
- Calibration and judge agreement where model-graded evaluation is used.

## 5. Fair-comparison controls

Pin and record:
- model repository and immutable revision;
- weight file hashes and quantization/conversion method;
- tokenizer revision and tokenizer file hash;
- chat template and prompt normalization;
- backend source commit, package version and build flags;
- hardware model, GPU architecture, driver, runtime and kernel libraries;
- context/input/output length distributions;
- batch/concurrency, sampling settings, seed, stop sequences;
- cache state, warmups and repeated runs;
- dataset fingerprint and sample IDs;
- evaluator and scorer versions.

For engine comparisons, define a common test protocol and separately identify cases where engine semantics differ. Do not normalize away meaningful differences silently.

## 6. Minimum benchmark suite

1. Tiny deterministic model test for protocol and trace correctness.
2. Medium instruct model for general text-generation quality/latency.
3. Long-context synthetic and real prompts for prefill, KV cache and memory behavior.
4. Structured-output/function-call tasks.
5. Concurrent request load test with latency distribution.
6. Multimodal task only when all compared engines support the same input/output modality.
7. Training smoke test and a small fine-tuning run with a known loss curve.
8. Agentic environment task with isolated sandbox and reproducible grader.

## 7. Quality gates

- Correctness tests before performance claims.
- No silent changes to tokenizer, template or sampling semantics.
- A performance improvement must be measured over multiple trials and include variance.
- A backend is not “supported” until an automated integration test is green.
- A model is not “supported” solely because weights load; include generation, stop, structured output and expected-format tests.
