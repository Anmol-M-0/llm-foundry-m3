# Architecture

```text
                 configs/*.toml (strict parser, pinned data hashes)
                                   |
 data/tinyworld --sha256 check--> foundry-train::run_experiment
                                   |
   +------------+-----------+------+-------+---------------+-----------------+
   | tokenizer  |  model    | train loop   | eval          | System One      |
   | BPE train  |  init     | AdamW, cos,  | val loss/ppl, | temp/conf/risk  |
   | + encode   |  (Burn)   | clip, events,| greedy tasks  | splits -> T, q̂, |
   |            |           | + listwise   | per split     | thresholds;     |
   |            |           | decision loss|               | locked test rpt |
   +------------+-----------+--------------+---------------+-----------------+
                                   |
              runs/<id>/ events.jsonl  artifacts.tsv  manifest.json
                         tokenizer.txt model.toml model.safetensors s1.toml metrics.json
                                   |
        seal.json summary.tsv
                                   |
     foundry verify | generate | decide | s1 | runs inspect | runs compare
```

## Model (`foundry-model`)

Pre-norm decoder, per block:
`x + Wo·attn(RoPE(Wq·n(x)), RoPE(Wk·n(x)), Wv·n(x))`, then
`h + Wdown(silu(Wgate·n(h)) ⊙ Wup·n(h))`. Here `n` is RMSNorm, the attention is
causal, scaled by 1/√d_head, and masked with `tril_mask(offset = cached
positions)`, so the same code serves training, prefill and KV-cache decoding.

Reference size (`ModelConfig::tiny(320)`): d_model 64, 2 layers, 4 heads,
d_ff 128, tied embeddings, giving **102,720 parameters**:
embedding 320×64 = 20,480; per layer 4·64² + 3·64·128 + 2·64 = 41,088 (×2);
final norm 64.

## Decision model (`foundry-model::decision`, M3)

State and options are encoded separately, each option attends to the state, and each gets one
scalar score; a softmax over the scores gives the probabilities. Nothing in the model sees an
option's position, so order cannot change the answer. Numbers get digit-place embeddings, and
digits are never merged by the tokenizer.

| `scorer` | options see | parameters |
|---|---|---|
| `independent` | the state and themselves (**preferred**: simpler, and at least as good) | 216,512 |
| `set` | also each other | 216,512 |
| `decoder` | M2-style: a causal model picks an option letter; `lm_weight` adds next-token loss | 200,000 |

Training uses listwise cross-entropy over the options. Calibration is the same as for System One
below, on separate `temp`, `conf` and `risk` splits.

## Memory (`foundry-mem` + fslabsallocator)

The binary declares `Fslabs` as `#[global_allocator]`, so Burn-flex tensor
buffers, token vectors and batches all go through its size-classed slabs and
thread caches. The trainer samples `allocated / active / mapped` every log
step and records them as events, and records the allocator settings and the
per-phase (train, eval) peaks and fragmentation in the manifest. Building with
`--features system-allocator` swaps in the system allocator with no other
change, for controlled comparisons. Between phases it calls `flush_thread_cache`
+ `purge` and records the bytes released.

## System One (`foundry-s1`)

A decision is a `DecisionRequest { state, question, options: [(id,
description)], task }`. The prompt lists the options with their IDs, in the
order given: `s1: <state> ? <question> [A] opt [B] opt ->`. Each candidate
continuation is `" <ID>\n"`, so all candidates have the same length and end in
a newline marker. Rows for every candidate are padded into one `[rows, len]`
batch, and `log_softmax` → `gather` → mask → sum gives log P(ID | prompt).
Scoring is tokenisation-consistent: the full line is encoded and the part
after the common prefix with the encoded prompt is scored. With
`permutations = k`, scores are averaged over k cyclic rotations of the option
order.

Probabilities are `softmax(ll / T)`. Each calibration quantity has its own
split, and the test split is touched only for the report:

| split | fits |
|---|---|
| `s1_temp` | temperature T (NLL) |
| `s1_conf` | split-conformal threshold q̂ per task (Mondrian), α = 0.1 |
| `s1_risk` | abstain threshold per task: the loosest confidence cut whose Clopper-Pearson upper bound on error among answered stays ≤ risk (δ = 0.1), scanned strict → loose with fixed-sequence testing and a label-free minimum of 30 answered cases; "always abstain" if none passes |
| `s1_test` | nothing: accuracy, ECE, NLL, coverage, answered rate, error among answered, order consistency |

Tasks with fewer than 50 calibration cases use the global gate. The result is
`DecisionResult { selected_id (None = abstain), top_id, confidence,
probabilities, prediction_set, abstain, route }`.

Training can add a **listwise decision loss** (`decision_weight`): cross-entropy
over the same option log-likelihoods, on fresh training-domain cases each
step. The typed `noul` / `choice` / `score` layer is built on top of the same
scorer.

## Run store (`foundry-core::run`)

Lifecycle `created -> running -> succeeded | failed` (terminal states are
final). Every data file is hash-pinned in the config. When the run ends,
`seal.json` records digests of `artifacts.tsv`, `events.jsonl` and
`manifest.json`, with an HMAC-SHA256 when `FOUNDRY_RUN_KEY` is set (without a
key the seal catches accidents, not a consistent forgery). The manifest's
artifact hashes are cross-checked against `artifacts.tsv`. Each artifact is written to `.<name>.tmp`, fsynced, renamed, and its
size and sha256 appended to `artifacts.tsv`. `verify` re-hashes everything,
and `load_run` refuses a run that fails verification.
