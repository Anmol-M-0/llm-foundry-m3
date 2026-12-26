# Work log: M1 → M2

This is the record of everything done to the uploaded M1 project: what was run, why, what came out,
and what went wrong along the way. It is written as the work happens. The full, ordered list of
shell commands (75+ entries, including the inline scripts that edited files) is in
[`worklog/COMMANDS.md`](worklog/COMMANDS.md); this file explains them.

Conventions: `$ROOT` = the project root (`llm-foundry/`). All timings are on the build machine
(4 vCPU, Linux 6.18, no GPU). Results are from single runs unless the section says "3 seeds".

---

## 0. Goal and inputs

Two requests, in order:

1. *"Work on it till you can train a model; evolve the allocator so that it can cater our
   requirements properly."* The requirements are `vendor/fslabsallocator/docs/AI_MEMORY_REQUIREMENTS.md`
   (Track D in the roadmap).
2. A pasted review, **"LLM Foundry M1 — Review"**, which found that the M1 numbers could not be trusted
   (evaluation leaked from training), that calibration reused one split for several jobs, that the
   decision format was not a real decision API, that integrity checks were bypassable, and listed
   packaging and documentation fixes. It recommended making M2 **decision-model-first** with multiple
   seeds and generalisation tests, keeping the allocator as an experiment, and not scaling up yet.

Decision taken: follow the review. Evaluation and decision quality come first; allocator work stays
on the host (CPU) side only, with a controlled comparison against the system allocator; nothing is
scaled. Naming, licence and attribution are the owner's calls, so they are flagged, not changed (§13).

---

## 1. Unpack, build and reproduce M1 (commands 1–17)

```bash
unzip llm-foundry-M1.zip -d /home/user/llm-foundry
cd $ROOT
cargo build --release -p foundry-cli          # 1m45s, clean
./target/release/foundry doctor
./target/release/foundry train configs/smoke.toml
./target/release/foundry train configs/tinyworld-100k.toml
git init && git add -A && git commit -m "M1 baseline as uploaded"   # commit 403f709
```

**Why:** before changing anything, confirm that M1 builds and trains here, and keep a baseline
commit so every later change is a reviewable diff.

**M1 result as shipped** (log: `results/m2/exploration/m1-code-rerun-before-changes.log`):
val_loss 0.594 after 1500 steps, ~34k tokens/s, 9.7 MiB peak allocated, tasks add 54% /
count 100% / copy 100% / fact 100%, "S1 accuracy 76.2%".

**What the review's leakage claim meant in practice.** Reading `foundry-data/src/synth.rs`
confirmed it: the task and S1 evaluation lines were drawn from the same generators and the same
small value domains as training, so most test prompts appeared verbatim in `train.txt`. The 100%
scores measured recall, not generalisation. Every M1 headline number is treated as void.

---

## 2. Data: TinyWorld v2 with held-out domains (commands 18–19)

File: `crates/foundry-data/src/synth.rs` (rewritten), `crates/foundry-data/src/lib.rs`.

**What changed**

- Each generator's value domain is **partitioned before generation** into a training part and a
  held-out part, using a fixed hash (`mix(...) % 5 == 0` → held out):
  - addition: unordered digit pairs;
  - counting: start values `3, 11, 17, 24, 30, 36` are held out;
  - copy: word triples;
  - facts: a `HELDOUT_FACTS` list;
  - decision sentences: subjects.
- `corpus()` draws only from the training domain. Evaluation draws from the held-out domain.
- `tasks.tsv` gains a **split** column (`kind split prompt expected`):
  - `heldout`: content never seen in training (the real test);
  - `seen`: training-domain references, kept so the gap is visible;
  - `memorized`: facts, which are recall by design.
  
  The 3-column M1 format is rejected rather than misread.
- Decisions use a native format: `s1: <state> ? <question> [A] opt [B] opt -> ID`. Options are
  shuffled per example, so the answer letter carries no signal.
- S1 evaluation is split into **four disjoint sets** with one job each:
  `s1_temp` (temperature), `s1_conf` (conformal sets), `s1_risk` (abstention threshold) and
  `s1_test` (locked test). 1200 cases each, seeds 11–14.
- An **overlap audit** (`synth::audit`) counts, per group, how many evaluation lines appear
  verbatim in training. It is written into `data/tinyworld/DATA.md` and checked at every training
  run.

**Result** (from `data/tinyworld/DATA.md`): every held-out group has **0 overlap** with training.
`seen`/`memorized` overlap by design. `coin` decisions overlap by design: five fixed states with
random outcomes, used to test calibration against a known probability. Training is 16,000 lines,
5,375 distinct. The 66% duplication is inherent to small synthetic domains and is now reported
rather than hidden.

**Why this way:** a held-out *domain* (unseen entities and compositions) is a stronger test than a
held-out *sample* from the same domain. It is what the review asked for, and the audit makes the
claim checkable rather than asserted.

---

## 3. Decision-native System One (commands 20–28)

File: `crates/foundry-s1/src/lib.rs` (rewritten).

**API.** `DecisionRequest { state, question, options: Vec<DecisionOption{id, description}>, task }`
→ `DecisionResult { selected_id: Option<String>, top_id, confidence, probabilities,
prediction_set, abstain, route }`. The external answer is either an option ID or `ABSTAIN`.
Inputs are validated: 2–26 options, unique IDs and descriptions, no brackets or newlines in
descriptions.

**Scoring.** Every candidate is `" {ID}\n"`. All candidates have the same length and end in a
newline marker, which removes the length bias and gives the end marker the review asked for.
Scores are computed tokenisation-consistently: the full line is encoded, the common prefix with
the encoded prompt is found, and the remainder is scored. Option order effects are reduced by
averaging over cyclic rotations of the options (`--permutations N`).

**Calibration chain**, each step on its own split:

1. temperature T fitted on `s1_temp`;
2. split-conformal prediction sets, **per task** (Mondrian) on `s1_conf`, giving 90% coverage;
3. selective-risk threshold per task on `s1_risk`. This replaces M1's `(errors+1)/(answered+1)`
   heuristic with a **Clopper–Pearson upper bound** and fixed-sequence testing. Thresholds are
   scanned from strict to loose (1.0 → 0.0, step 0.005) and the scan stops at the first threshold
   whose error bound exceeds the target. Thresholds with fewer than 30 answered cases are skipped,
   a rule that depends on scores only, never on labels, so validity is kept. If no threshold
   passes, the task **always abstains**. Tasks with fewer than 50 calibration cases use the
   global gate;
4. the locked `s1_test` is touched only for the final report.

**Problems hit and how they were fixed** (commands 24–28):

- *Fixed-sequence testing stopped immediately.* The strictest thresholds answer 1–2 cases, whose
  upper bound is huge, so the scan ended before reaching useful thresholds. Fix: skip thresholds
  with fewer than `MIN_ANSWERED = 30` answered cases. This is label-free, so the guarantee holds.
- *The test data was too weak to answer anything* (max confidence ≈ 0.94). The synthetic test
  scores were sharpened, which is a test fixture change, not a production change.
- *Per-repetition assertions were too strict for a statistical guarantee.* Split-conformal
  guarantees coverage on average over calibration draws, not in every draw (one draw gave 86.7%).
  The tests now assert mean coverage ≥ 89.5% with every draw ≥ 85%, and that the gate is useful in
  ≥ 80% of draws.

9 unit tests, including Clopper–Pearson against known values and a coverage simulation.

---

## 4. Training objective: listwise decision loss (commands 29–40)

Files: `crates/foundry-train/src/{config,lib}.rs`, `configs/tinyworld-100k-decision.toml`.

The review asked to compare *next-token scoring* with *direct decision training*. The LM objective
only learns decisions indirectly, from decision lines in the corpus. The added objective is a
**listwise cross-entropy over the option-ID log-likelihoods**. Fresh training-domain decision cases
are scored exactly as inference scores them (`option_loglik_tensor`, differentiable), and the loss
pushes probability onto the correct option. Settings: `decision_weight` (0 = off) and
`decision_batch`. The cases come from a separate seeded RNG stream (`"decision-batches"`), so the
LM batches are identical with and without the extra loss.

---

## 5. Integrity and provenance (commands 29–45)

Files: `foundry-core/src/{sha256,run}.rs`, `foundry-train/src/{data,lib}.rs`,
`foundry-train/build.rs`.

- **All 7 data files are pinned** by SHA-256 in the config (`data.<stem>_sha256`). With
  `require_pins = true` a missing or wrong pin is an error. M1 left `tasks.tsv` and the S1 files
  unpinned.
- **Run seal.** At the end of a run, `seal.json` records digests of `artifacts.tsv`,
  `events.jsonl` and `manifest.json`. The manifest must list every artifact's hash, and the two
  lists are cross-checked.
  - If `FOUNDRY_RUN_KEY` is set, the seal also carries an **HMAC-SHA256** (RFC 4231 test vectors
    pass), so a consistent forgery (edit a file, recompute every hash) is detected. Without a
    key, the run is "sealed without a key": it detects accidents, not deliberate tampering. The
    CLI says so.
  - A keyed seal checked without the key is reported as a problem, not a pass.
- **Provenance** is recorded in the manifest: git commit and dirty state, rustc version, build
  profile, target, optimisation level, CPU model, memory, kernel and the data version.
  `to_json` now includes `log_every` and every new field.
- Loading a run (`load_run`) **verifies first**. A tampered checkpoint is refused, and the
  end-to-end test checks this.

---

## 6. CLI (commands 40–48)

New or changed commands in `crates/foundry-cli/src/main.rs`:

```bash
foundry data audit data/tinyworld                       # overlap table
foundry train configs/X.toml --seed 43 --name X-s43     # seed override for multi-seed runs
foundry runs compare runs/X-s*                          # mean / sd / min / max of summary.tsv
foundry decide runs/<run> --state "3 + 4 = 8" --question correct \
    --option A=yes --option B=no --task correct [--permutations 2] [--json]
foundry verify runs/<run>                               # prints seal state
```

Each run writes `summary.tsv`, a flat key/value file that `runs compare` aggregates across seeds.
`decide` prints only the ID or `ABSTAIN` (with `--json`, the full result).

---

## 7. Smoke test of the new pipeline (commands 46–55)

```bash
cargo build --release -p foundry-cli
./target/release/foundry train configs/smoke.toml
./target/release/foundry verify runs/smoke-*
./target/release/foundry decide runs/smoke-* --state ... --json
```

- **Failure:** "prompt plus option is 69 tokens; the model's context is 64". The decision format is
  longer than M1's. Fix: `configs/smoke.toml` `max_seq_len` 64 → 128 (the reference model already
  used 128).
- **Then:** the run completed in 7.8 s. Held-out S1 accuracy was 37.8% and the gate abstained on
  everything, which is the correct behaviour for an untrained model. Conformal coverage per task
  was 87–92.5%, `verify` passed and `decide --json` returned an abstaining result.

---

## 8. First honest training numbers, 1500 steps (commands 56–60)

```bash
for s in 42 43 44; do for c in tinyworld-100k tinyworld-100k-decision; do
  ./target/release/foundry train configs/$c.toml --seed $s --name $c-s$s; done; done
```

Logs: `results/m2/exploration/lm-1500steps-s42.log` and
`results/m2/exploration/decision-w0.5-b8-1500steps-s42.log`.

| seed 42, 1500 steps | LM only | LM + 0.5 × decision (batch 8) |
|---|---|---|
| val loss | 0.527 | 0.550 |
| add / count / copy, **held-out** | 4% / 56% / 100% | 0% / 74% / 100% |
| add / count / copy, seen | 36% / 100% / 100% | 40% / 100% / 100% |
| **S1 held-out test accuracy** | 44.5% | 48.8% |
| S1 answered at ≤10% risk | 0% | 0% |
| same answer with options reversed | 53.5% | 21.8% |

**Reading:** once leakage is removed, M1's 76% S1 and 54% addition collapse. Held-out S1 is near
or below the majority baseline for most kinds, and held-out addition is near zero. The gate
correctly refuses to answer anything. These are the real numbers for this model size.

**Why the batch was stopped after seed 42:** the decision-loss arm was clearly under-trained. Its
`dec` loss was still 0.93, around chance for 2–5 options, and its order consistency was poor.
Running three seeds of an under-trained recipe would have cost ~20 minutes to measure noise
around a bad setting. The batch was stopped and the partial run directories deleted (they used the
same names as the planned final runs).

---

## 9. Finding a working decision recipe (one exploration run)

```bash
sed -e 's/^steps = 1500/steps = 3000/' -e 's/^decision_weight = 0.5/decision_weight = 1.0/' \
    -e 's/^decision_batch = 8/decision_batch = 16/' configs/tinyworld-100k-decision.toml > exp1.toml
./target/release/foundry train exp1.toml
```

A diagnostic was added first: S1 accuracy on 600 **fresh training-domain** cases (seed 21, used
for nothing else). This separates "cannot do the format" from "does not transfer to held-out
content".

Result (`results/m2/exploration/decision-w1-b16-3000steps-s42.log`), seed 42:

- **held-out S1 accuracy 68.2%** (from 48.8%), with coin 74.5%, family 75.0% (majority 22%),
  correct 51.2%, size 71.6%. Coin calibration error |p − true p| is 0.030 (was 0.20).
- **The gate now answers 15.2% of test decisions at 7.1% error** (target ≤ 10%): the family task
  answers 57.6% at 7.1% error, and the other tasks still abstain, which is correct given their
  accuracy.
- Held-out addition 8%, counting 74%, copy 94%; seen addition 72%.
- Order consistency 63.7%.
- **"correct" (is this arithmetic statement right?) is at chance** on both held-out and training
  domains. This model cannot verify sums, consistent with its held-out addition being ~8%.

**Decision:** adopt weight 1.0, batch 16, 3000 steps as the decision config. Give the LM-only
config **the same 3000 steps**, so the comparison differs only in the objective. This is one
exploration run on one seed. It chose the recipe, so it is not counted as evidence; the 3-seed runs
in §11 are.

---

## 10. Allocator: evolve the host allocator for the requirements (Track D)

Files: `vendor/fslabsallocator/fslabsallocator-core/src/{config,lock,segment,os,lib}.rs`,
`fslabsallocator-ctl/src/lib.rs`, two new test binaries, `crates/foundry-mem`.

Requirements addressed (from `AI_MEMORY_REQUIREMENTS.md`, host side only):

| need | what was built |
|---|---|
| Tunable without a rebuild | `config` module: decay time, huge-block cache size and slots, arena count, purge mode, huge-page policy and a hard limit. Set at run time with `config::configure()` or at start-up with `FSLABS_CONF="decay_ms:500,arenas:8,limit_mb:4096,purge:free,thp:always"`. Invalid text is reported by `env_status()`, never by aborting. |
| Bounded memory / fail gracefully | **Hard limit on mapped bytes.** Each mapping reserves its bytes with a CAS *before* `mmap`. Over the limit, the allocator first does an **emergency flush** (pooled segments and cached huge blocks back to the OS), then refuses. A refusal is a null return, so `try_reserve` gets an `Err` instead of the process aborting. Reservations are rolled back on every failure path. |
| Observability for training loops | Peaks (`peak_mapped`, `peak_active`) with `reset_peaks()` for per-phase peaks, counters (segments mapped/unmapped, huge maps, cache hits, limit rejections, emergency flushes, purged bytes) and fragmentation ratios. All reads are relaxed atomics, so they are cheap to sample. |
| Many threads | Up to 256 arenas (was 16), default `min(4 × CPUs, 256)`. Loops scan only the arenas that have been used. Contended locks now **sleep on a futex** after 64 spins instead of spinning or yielding forever (three-state mutex; falls back to yielding off Linux). |
| Large tensors | Transparent huge pages per policy (`MADV_HUGEPAGE`/`NOHUGEPAGE`) on segments and huge mappings. Optional `MADV_FREE` purging, which is cheaper and lazy; the purge path then reports "not zeroed", so zeroed allocations stay correct. |

`foundry-mem` exposes this to the trainer. Each run's manifest now records the allocator settings and
the **train and eval phase peaks and fragmentation**. `foundry doctor` prints the settings.

Tests (`cd vendor/fslabsallocator && cargo test --release --workspace`): **all pass, 37 tests**,
including two new binaries:

- `runtime_config`:
  - peaks rise and reset;
  - a 512 MiB request under a +96 MiB limit fails *recoverably*, while 48 MiB requests and
    2000 mixed objects still succeed under it;
  - 8 threads with 64 arenas, `MADV_FREE`, THP always and 0 ms decay run correctly;
  - memory purged with `MADV_FREE` still reads back zero when zeroed memory was asked for;
  - invalid configurations are rejected.
- `env_conf`: re-executes itself with `FSLABS_CONF` set (valid and invalid) and checks that the
  child applied it.

---

## 11. M2 comparison: 3 seeds × 2 objectives (running)

```bash
scripts/train_m2.sh            # seeds 42 43 44, both configs, then `foundry runs compare`
```

Results go in `results/m2/` and are summarised below when finished.

Both configs: 3000 steps, seeds 42/43/44, run sequentially on the same machine. LM-only took
~91 s per run and LM+decision ~455 s. All 6 runs are sealed and verified.

| held-out, mean ± sd over 3 seeds | LM only | LM + decision loss |
|---|---|---|
| S1 locked-test accuracy | 45.6% ± 0.1 | **63.9% ± 3.8** |
| order consistency (options reversed) | 28% | **73%** |
| coin calibration error | 0.241 | **0.071** |
| answered by the gate / error among answered | 0% / — | 11.7% / 10.4% ± 3.4 |
| val loss | 0.521 | 0.537 |

Conclusions, with full table and caveats in [`results/m2/README.md`](results/m2/README.md):

- Direct decision training beats next-token-only training for decisions, robustly across seeds.
  It is the M2 decision model.
- The 10% risk target holds on average; one seed reached 13.9%. That fits the δ = 0.1
  guarantee, but there is no margin, so this is reported rather than claimed as met.
- Arithmetic does not transfer to held-out content under either objective. That is the next
  problem.

```bash
./target/release/foundry runs compare runs/tinyworld-100k-s*            > compare-lm.txt
./target/release/foundry runs compare runs/tinyworld-100k-decision-s*   > compare-decision.txt
```

Note: the 1500-step runs from §8 were deleted before this batch started, so the `runs/` globs
above match only the six 3000-step runs.

---

## 11b. Controlled allocator comparison, and tuning it for the AI workload

```bash
scripts/bench_allocator.sh 5
```

**Method.** The CLI is built twice from identical code: the default build (fslabsallocator) and
`CARGO_TARGET_DIR=target/sysalloc cargo build --features system-allocator` (glibc malloc). The
script then runs `configs/bench-alloc.toml` (the LM reference model, 600 steps, plus full
evaluation and calibration) **5 times per allocator, interleaved** fslabs/system/fslabs/..., so
machine drift affects both equally. Final val loss and S1 accuracy were **bit-identical** across
all 10 runs (0.6073 / 44.42%), which confirms that the allocator changes nothing but speed and
memory.

A script bug was found along the way: the first version wrote `runs_dir` relative to the generated
config, so the runs landed in `runs/runs/bench-alloc`. They were moved back and the script now
writes an absolute path.

**Result 1, default settings** (`results/m2/allocator/bench-default-cache-256mb.txt`):

| 5 reps, mean ± sd | fslabsallocator | system |
|---|---|---|
| throughput | **28.5k ± 1.4k tok/s** | 24.6k ± 3.1k tok/s |
| training seconds | 21.6 ± 1.1 | 25.3 ± 3.7 |
| peak RSS | **184.5 MiB** | **52.3 MiB** |

That is faster, but it used **3.5× the memory**. The per-phase figures recorded in the manifest
(the §10 work) show where the memory went. During evaluation, peak *mapped* was 229 MiB while peak
*active* was 50 MiB (90% retained). S1 scoring allocates large, variably sized tensors, so the
256 MiB huge-block cache filled with blocks of sizes that the next request did not fit.

**Tuning with `FSLABS_CONF`** (2 reps each, `results/m2/allocator/tuning-cache-caps.txt`):

| setting | peak RSS | throughput |
|---|---|---|
| `huge_cache_mb:256` (default) | 185 MiB | 28.5k |
| `huge_cache_mb:64` | 127 MiB | 26.3k |
| `huge_cache_mb:16` | **92 MiB** | **30.0k** |
| `huge_cache_mb:16,decay_ms:100` | 90 MiB | 29.5k |

**Decision:** foundry applies an **AI workload profile** (`foundry_mem::AI_PROFILE =
"huge_cache_mb:16"`) at CLI start, unless `FSLABS_CONF` is set, which always wins. The
allocator's own general-purpose default is not changed, because this is evidence about one
workload. `foundry doctor` and every run manifest show the settings in effect. This is the first
instance of the roadmap direction (§13b): allocator behaviour driven by measured AI workload
patterns.

**Result 2, with the profile** (`results/m2/allocator/bench-ai-profile.txt`, same 5-rep
interleaved method; the machine was slower overall during this run, affecting both arms equally):

| 5 reps, mean ± sd | fslabsallocator + AI profile | system |
|---|---|---|
| throughput | **25.9k ± 1.7k tok/s (+24%)** | 20.8k ± 1.4k tok/s |
| training seconds | 23.8 ± 1.6 | 29.6 ± 2.1 |
| peak RSS | 92.0 MiB | 52.3 MiB |

Conclusion: on this workload fslabsallocator is consistently faster (+16% and +24% in two
independent comparisons). It still uses **1.76× the peak RSS** of glibc. The remaining gap is
retained memory during evaluation (peak mapped 104 MiB vs 50 MiB active). That is the next
allocator item: smarter huge-cache admission (size-class bins instead of FIFO), and an eval-phase
purge driven by the per-phase peaks. It is recorded in the roadmap.

### Regression found and fixed: global counter on the large-run path

```bash
git worktree add $SCRATCH/base HEAD           # the uploaded allocator, for a before/after build
cargo build --release --features fslabs --target-dir $SCRATCH/limits-base   # in base/.../tools/limits
cargo build --release --features fslabs --target-dir $SCRATCH/limits-new    # in the current tree
for t in "scale 4" "contend 4" "large 4" "huge 0" "scale 1"; do ...5 runs each, median...; done
```

The allocator's own harness (`tools/limits`) compared the uploaded allocator with the M2 version
(`results/m2/allocator/harness-before-after.txt`). Most workloads were the same or better
(`scale 1`: 133 → 94 ms), but **`large 4` doubled (13.4 → 27.9 ms)**.

- **Hypothesis:** the new global `RUN_ACTIVE` atomic (added for `peak_active`) is written on
  every large-run claim and release by all threads, so the cache line bounces between cores.
- **Test:** with those updates commented out, `large 4` dropped back to 14.7 ms. Confirmed.
- **Fix:** active units and their peak are tracked **per arena**, inside the arena state that is
  already locked on that path, so there are no shared writes. `peak_active()` sums the
  per-arena peaks plus the huge peak. That is an upper bound when several arenas peak at
  different moments (exact with one), and the docs say so.
- **After the fix:** `large 4` 14.5 ms, `contend 4` 13.9 ms, `scale 4` 38.9 ms, all at or
  better than baseline. 37/37 allocator tests and 55/55 foundry tests pass.
- **Remaining:** `huge 0` (a 4 ms microbenchmark of huge mappings) measured from parity to
  +40% across interleaved reruns. The likely cost is the per-mapping limit reservation (a CAS)
  plus config reads. That is small per `mmap` and is the price of the hard limit, but it is
  recorded, not hidden.

Lesson for the roadmap: every allocator change gets the harness before/after, not just the
unit tests. The tests all passed while the regression was present.

## 12. Tests across the workspace

```bash
cargo test --release --workspace          # foundry workspace
(cd vendor/fslabsallocator && cargo test --release --workspace)
```

Foundry: **55 tests pass.** These include a new end-to-end test (`crates/foundry-train/tests/end_to_end.rs`)
that:

1. generates the data into a temp dir;
2. trains a tiny model with both losses, with pins required;
3. checks the overlap audit, the seal and the manifest's provenance fields;
4. reloads the run and makes a decision whose probabilities sum to 1;
5. flips one byte of the checkpoint and checks that loading is refused.

---

## 13. Documentation and packaging fixes

- Parameter count corrected to **102,720** (STATUS/ARCHITECTURE said 102,592).
- `research/README.md`: links pointed at `docs/` and `seed/`, which do not exist in the archive.
  They now point to `seed-docs/`, and the missing seed workspace is explained. The "not compiled"
  caveat is scoped to the research snapshot. `research-metadata.json` gets a `status_note`
  marking its limitations as historical.
- `docs/ARCHITECTURE.md`: the System One section now describes the M2 decision API, the
  four calibration splits and the decision loss. The run-store section describes pins and seals.
- `vendor/fslabsallocator/docs/ARCHITECTURE.md`: arenas (256), a new section on runtime
  configuration, the limit and peaks, and the futex locks. A check made while writing it: the
  emergency flush is reached only with no lock held (`alloc_run` drops the arena guard before
  `map_segment`), so it cannot deadlock against the pool or huge-cache locks.
- `vendor/.../AI_MEMORY_REQUIREMENTS.md` status column and `docs/ROADMAP.md` (D1, D2, D5 and D6
  done; D4, B6 and B7 partial; B5b, B11, C2b and C5 added or done; new "next three steps").
- `scripts/run_all.sh` uses the decision config, `data audit`, `decide`, and real decision
  examples taken from the test file.
- **Left for the owner** (not changed, because they are naming, legal or authorship decisions):
  1. the project name collides with MosaicML's *LLM Foundry*;
  2. an `<attribution-text>` placeholder remains in the docs;
  3. the vendored allocator has **no LICENSE file**, which must be resolved before any
     distribution.

---

## 13b. Owner direction added to the roadmap

While documenting, the owner asked that the roadmap state that **fslabsallocator evolves alongside
the project, built around AI use**. `docs/ROADMAP.md` Track D now opens with that direction:
every allocator feature is driven by and measured on foundry's AI workloads. Its next step
(D8–D10 paged KV pool and device core, D3 and D4) is part of the "next three steps". This rule
also applies to every future documentation pass.

## 14. What did not change, on purpose

- No model scaling, no GPU/device memory tier: the review said not to yet.
- The allocator's *claims* stay experimental (it co-evolves with the project, see 13b): it is the default build, but `--features system-allocator`
  gives an identical binary on the system allocator, and `scripts/bench_allocator.sh` compares the two.

---

## 15. Housekeeping, commit and packaging

- **A slip, corrected before anything left the machine.** The local work-in-progress commit
  included `target-dev/` (a second build directory used for the test runs, 180 MB of compiler
  output), because `.gitignore` covered only `/target`. That commit had never been pushed, so
  it was folded into one clean M2 commit:
  - `.gitignore` gained `/target-*`, `**/target/` and `/runs/bench-alloc*`, plus an exception
    so that `docs/results/**/*.log` evidence is tracked;
  - the unreachable blobs were pruned.
  
  The history is now 2 commits and 0.6 MB: `403f709` (M1 as uploaded) and the M2 commit.
- Removed: the M1 run directories (old format, unsealed, from the leaky evaluation; their
  logs and metrics remain in `docs/results/` and `results/m1/STATUS-M1.md`), the 1500-step
  partial runs (§8), the smoke runs, the benchmark run directories (their summaries are in
  `results/m2/allocator/`) and the temporary git worktree.
- Kept in `runs/`: the six M2 trained models (3 seeds × 2 objectives), each with checkpoint,
  tokenizer, calibration (`s1.toml`), manifest, metrics and seal, plus `m2-logs/`.
  Each one can be used directly:

```bash
./target/release/foundry verify runs/tinyworld-100k-decision-s42-1798032406390
./target/release/foundry decide runs/tinyworld-100k-decision-s42-1798032406390 \
    --state "count: 36 37 38 39 40" --question family \
    --option A=add --option B=count --option C=copy --option D=fact --option E=sentence --task family
```

- **Packaging.** The zip contains the whole tree (code, vendored allocator, data, docs,
  research, scripts, configs, the trained M2 runs and the git history) and excludes only
  rebuildable compiler output (`target*/`):

```bash
cd /home/user/llm-foundry
zip -r -q llm-foundry/dist/llm-foundry-M2.zip llm-foundry \
    -x 'llm-foundry/target/*' 'llm-foundry/target-*' 'llm-foundry/vendor/fslabsallocator/target/*' \
       'llm-foundry/vendor/fslabsallocator/tools/limits/target*' 'llm-foundry/dist/*'
```

To rebuild from the zip: `cargo build --release -p foundry-cli` (about 2 minutes; Burn and
its dependencies come from crates.io), then any command above.

## 16. Where everything is

| what | where |
|---|---|
| current state, honest numbers, open gaps, owner decisions | `docs/STATUS.md` |
| this log / every command run | `docs/WORKLOG.md` / `docs/worklog/COMMANDS.md` |
| plan, including the allocator direction | `docs/ROADMAP.md` (Track D) |
| 3-seed model results | `docs/results/m2/README.md`, `compare-*.txt`, per-run files |
| allocator benchmark, tuning, harness before/after | `docs/results/m2/allocator/` |
| recipe-finding runs (not evidence) | `docs/results/m2/exploration/` |
| M1 status (superseded) | `docs/results/m1/STATUS-M1.md` |
| trained models | `runs/tinyworld-100k-decision-s4*` (M2 model), `runs/tinyworld-100k-s4*` (LM-only) |


---

# Milestone M3: a decision-only model on the seed's decision data

Commands with their outputs are in `docs/worklog/COMMANDS-M3.md`. Results are in
`docs/results/m3/README.md`.

## 17. Inputs, and checking them first

Three uploads: this log, the M2 archive, and the *decision-only model research seed* v1.1.0.

- **M2 as uploaded:** all 55 foundry tests passed. No M2 model was retrained. The allocator's own
  37 tests were not rerun, because its code was not changed in M3.
- **Seed audit.** M1's lesson was that a score means nothing until overlap is measured, so that
  came first. Counting an evaluation record as leaked when its state, instruction and option set
  also occur in training:

  | split | leaked |
  |---|---|
  | validation | 2,790 of 12,000 |
  | test | 2,799 of 12,000 (23%) |
  | OOD | 1,395 of 12,000 (12%) |

  In test this was 100% of `mcq_grounded` and `multi_question`, 69% of `abstention`, 40% of tree
  and 3.6% of ordinal. My first version of this check left out the instruction field; it was
  redone strictly before any number was reported.
- **Other faults found:** "oracle" columns that give away the answer; tree records whose right
  child was always named `p…` and always listed first; only 9 distinct `multi_question`
  questions, 35 `mcq` facts and 18 `abstention` texts; 357 records with more than 26 options,
  more than M2's letter IDs can name.

**Decision:** use the seed's records, but not its splits, and never read the oracle columns.

## 18. Data: re-split by content group

`foundry data import-seed` (`crates/foundry-data/src/decisions.rs`) groups records by the content
they share, assigns whole groups to one split, renames tree nodes and shuffles options.
`prepare` fails if any group or content overlaps, and training refuses overlapping splits.

| split | train | val | temp | conf | risk | test | ood |
|---|---|---|---|---|---|---|---|
| cases | 59,081 | 876 | 1,681 | 3,271 | 3,259 | 4,104 | 4,018 |

**Why seven splits:** the M2 rule, one split per fitted quantity. Only `val` was used while
developing. `test` and `ood` are scored once per final run.

**Why the headline is a macro average over 8 families:** `mcq_grounded`, `abstention` and
`multi_question` have too few distinct items to measure a skill (test holds 3 mcq facts and one
abstention group). They are reported but not averaged in.

## 19. Model: score options, do not spell their names

M2 generates an option's ID letter, so its answer can change when options are reordered (it kept
the same answer 73% of the time). M3 (`crates/foundry-model/src/decision.rs`) encodes state and
options, gives each option one scalar score, and applies a softmax over options. Nothing in it
sees an option's position, so order cannot matter, by construction. Tests check this.

| arm | what it isolates |
|---|---|
| `set` | the full design: options attend to each other |
| `independent` | same parameter count, but each option sees only itself: is the comparison between options worth it? |
| `decoder` | the M2 approach on the same data, batches and steps |

Numbers get digit-place embeddings, and the tokenizer never merges digits, because M2's
clearest weakness was arithmetic.

## 20. Finding the recipe (seed 42, validation only: not evidence)

| run | validation macro accuracy |
|---|---|
| set, lr 2e-3, 250 / 500 / 750 / 1000 steps | 52.0 / 53.4 / 55.5 / 56.8% |
| set, lr 5e-3 | 42-44% |
| set, 3 decision layers, 500 steps | 53.9-54.5% (no better than 1 layer) |
| decoder, lr 2e-3, same steps | 24.1 / 24.9 / 28.6 / 30.6% |
| decoder, lr 7e-4 and 5e-3, 500 steps | about 27% |

**Decision:** lr 2e-3, 2000 steps, one decision layer, the same for all arms. The slow `5e-3` run
and two decoder runs were stopped early to free the CPU. No learning rate rescued the decoder,
but its search was smaller than the set model's.

## 21. How much needs no learning?

`scripts/rule_baselines.py` scores one-line rules on test and OOD. It exposed shortcuts:

- **Tree:** "the goal if listed, else the child with the most children" scores **100%**. I had
  written in the code that the tree must be traversed. That was wrong and is corrected.
- **Graph:** adding two numbers printed in the option scores 98.8%.
- **Constrained choice:** the best quality among feasible options scores 94.4% (69.8% OOD).

So a high score there is not evidence of search or planning.

## 22. Speed experiments

- **Burn `simd` + `rayon`:** no gain for M3 on one thread, about 1.6x with four threads, but M2
  got slower on one thread (15k against 17-25k tok/s). Running three seeds side by side uses the
  cores better. **Reverted.**
- **Allocator:** raising `huge_cache_mb` (16 / 256 / 1024) did nothing for M3. `thp:always` cut a
  step from about 2.0 s to 1.34 s in a quick single test, with about half the kernel time. M3's
  tensors are tens of MiB, over half of the 16 MiB cache cap, so they are likely never cached and
  are faulted in again each step. On M2 it gained about 5% for 18% more memory. So
  `DECISION_PROFILE = "thp:always"` applies to decision runs only.

## 23. Slips and fixes

- A copied `target/` was newer than my edits, so cargo skipped rebuilding; fixed by touching the
  sources.
- Training output piped through `cut` was lost on a timeout; logs now go to files.
- The end-to-end test reached 78.9% against its 90% threshold with 200 steps. It now trains for
  500 steps. The threshold was not lowered.
- The final comparison was launched with a 2-hour limit but needed about 3. It was stopped once
  the three seed-42 runs were sealed. Seed 43, about 5 minutes in, was restarted from scratch,
  and seed 44 was run after it, all with the same binary. The aborted runs are not used.

## 24. Allocator update from the owner

While M3 trained, the owner supplied an updated fslabsallocator with fixes and confirmed them. I
read the whole difference against the vendored M2 version, then replaced the vendored copy with it
unchanged.

- **Faster large blocks:** segments are indexed by their longest free run instead of being
  scanned (roadmap D3).
- **Fewer false failures:** all fully free memory is released before a request is refused.
- **Correctness fixes:** `decay_ms` overflow, `MADV_FREE` bytes counted twice, `xallocx` shrinking
  a block that was already big enough, a thread losing its cache for good after one failure, and a
  clock that could block a forked child.
- **Duplicate tests removed:** seven tests appeared twice in `allocator_api.rs`. The duplicates
  were already in the M1 upload.
- **Meaning changed:** `stats::resident` now reports mapped bytes, not active bytes. Foundry does
  not read it, so no recorded number changes.

All nine final M3 runs use the binary built *before* this update, so the comparison between models
is not affected by it.

**Checked after the swap:** 44 allocator tests and 68 foundry tests pass, including both
end-to-end tests; formatting and clippy are clean for the allocator. The nightly-only
`alloc_trait` tests were not run here (no nightly toolchain).

## 25. Second allocator update: background reclaim

The owner supplied and confirmed a further update. I read the difference against section 24's
version and vendored it unchanged.

- **`decay()`**: gives back only memory that nothing used between two sweeps, so buffers reused
  every training step should stay mapped. `purge()` still releases everything free.
- **`purge_eager()`**: drops pages at once, for use close to a memory limit.
- **`fslabsallocator_ctl::background`**: an optional thread that runs `decay()` and purges harder
  as the process nears its cgroup limit, after calling back so that caches can be dropped.
- **Not switched on in foundry.** The thread is opt-in, and a step reuses its buffers, so a gain
  in training is not expected. It fits long-running serving better, together with the paged KV
  cache (D10). It should be measured on foundry runs before it becomes a default.
- **Not checked here:** the cgroup results quoted in the roadmap are the owner's. Their notes say
  cgroup v2 and PSI parsing were tested on fake files only.

The nine final M3 runs still use the binary from before both updates.

**Checked after the swap (release build):** 53 allocator tests and 68 foundry tests pass, including
both end-to-end tests; formatting and clippy are clean for the allocator. Not run: the
nightly-only `alloc_trait` tests and the cgroup kill test.

## 26. Was the M2-style baseline treated fairly?

The `decoder` arm finished near chance, which could mean a bug or a handicap, not a weak approach.
Three checks, on validation only:

| check (seed 42) | validation accuracy |
|---|---|
| decoder on `graph_navigation` alone, steps 250 / 500 / 750 (chance about 38%) | 46 / 62 / 68% |
| the same with next-token loss added | 53 / 50 / 55% |
| decoder on all data with next-token loss, 2000 steps | 35.8% macro, against 25.1% without |

- It can learn, so it is wired correctly.
- M2 trained on next-token loss as well, and I had left that out. On the full data it matters:
  the plain `decoder` arm **understates** the M2 approach.
- **Decision, made before looking at its test scores:** a fourth arm, `decoder-lm`
  (`configs/decision-decoder-lm.toml`), on the same three seeds. It is the fairer M2 baseline.
  The plain `decoder` stays in the tables.
- That arm needs `lm_weight`, so it uses a later binary than the other nine runs, with the same
  (pre-update) allocator. The new code is off unless `lm_weight` is set.
- Its validation score was still rising at 2000 steps, so more training might help it further.

`foundry decide` was also tried on the sealed seed-42 `set` run: three test cases, each with the
options in both orders. The answer was the same both ways every time (probabilities were printed
and identical for the graph case); the tree case abstained
(`docs/results/m3/decide-examples.txt`). In one case it answered with an *empty* prediction set.
Conformal sets can be empty by design, but a caller may find that surprising.

## 27. Results, and what they changed

All 12 final runs finished and verify. Full numbers and limits: `docs/results/m3/README.md`.

- **M3 beats the fair M2 baseline** by 22-24 points on test. The fair baseline is about 8 points
  better than the first one, so the extra hour was worth it.
- **My main design idea did not pay off.** Letting options attend to each other (`set`) was no
  better than scoring them separately, so `independent` is now the preferred model.
- **Averages hide failures.** Tree and routing were barely learned although simple rules solve
  them, so they are the first next step, ahead of a bigger model.

## 28. Allocator benchmark

Run after all training, one process at a time, 5 interleaved rounds, then one profiled run each
for page faults and kernel time, because the M3 timings vary too much between rounds.

- **M2:** 23% faster than the system allocator; the owner's updates cut peak memory from 93 to 78 MiB.
- **M3:** no speed advantage over the system allocator.
- **Correction to section 22:** `thp:always` is worth about 8% on M3, not the third that a quick
  test on a busy machine suggested. It stays on for decision runs, at 4% more memory.
- The profile supports section 22's guess about the cause (4.0 million page faults without huge
  pages, 0.35 million with), but the cache misses themselves were not traced.
