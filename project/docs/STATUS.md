# Status: milestone M3 (2026-12-23)

M3 is a small model that only makes decisions. It scores every option directly instead of
generating the option's letter as M2 did. The step-by-step record with the reasons is in
[`WORKLOG.md`](WORKLOG.md); commands and their output are in [`worklog/`](worklog/). M2's status is
kept in [`results/m2/STATUS-M2.md`](results/m2/STATUS-M2.md).

## Results (3 seeds, mean ± sd; details and limits in [`results/m3/README.md`](results/m3/README.md))

| | options compared (`set`) | options scored separately (`independent`) | M2 approach (`decoder-lm`) |
|---|---:|---:|---:|
| test macro accuracy | 57.5 ± 1.7% | **59.4 ± 2.5%** | 35.8 ± 2.4% |
| OOD macro accuracy | 45.9 ± 0.6% | **46.4 ± 1.5%** | 24.8 ± 1.4% |
| same answer with options reversed | 100% | 100% | 26.9% |
| answered / error among answered, test | 33.6 / 7.5% | 34.2 / 7.7% | 10.2 / 9.3% |
| answered / error among answered, OOD | 27.2 / 18.7% | 26.8 / 19.0% | 6.2 / 17.7% |

**Preferred model:** `independent`. Letting options attend to each other brought no benefit.

## What works

| check | result |
|---|---|
| Foundry tests (`cargo test --workspace --release`) | 68 passed, including two that train a model end to end |
| Vendored fslabsallocator tests (release) | 53 passed |
| Data | seven splits with no shared content; `prepare` and training refuse overlap |
| Runs | all 12 final runs sealed, and pass `foundry verify` |

## Known gaps (open)

1. **Uneven skill.** Tree is at chance and domain routing near it, although simple rules solve tree
   and much of routing. Ordinal gives its most common answer. Numeric choice falls to chance on OOD.
2. **The 10% risk target does not hold on unfamiliar data** (about 19% error among answered).
3. **Simple rules beat the model** on constrained choice and graph navigation.
4. An answered decision can come with an empty prediction set.
5. **Allocator:** on M2 training fslabsallocator is 23% faster than the system allocator with 1.5x its
   peak memory (78 against 53 MiB). On M3 training it shows no speed advantage and uses 6% more.
   Caching M3's very large tensors is the next target (roadmap D6c).
6. No GPU was available; everything here is CPU only.

## Owner decisions needed

* The name **LLM Foundry** collides with MosaicML's project of that name.
* `<attribution-text>` is still a placeholder (README, ATTRIBUTION.md, crate `authors`).
* `vendor/fslabsallocator` has **no LICENSE file**; required before any distribution.

## How to reproduce

```bash
scripts/run_all.sh            # tests, and the M2 model end to end
scripts/prepare_decisions.sh  # rebuild the M3 data from the research seed
scripts/train_m3.sh           # the M3 comparison: 12 runs, about 4 hours with 3 at a time
```
