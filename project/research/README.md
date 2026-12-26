# Rust LLM Frontier Research & Project Seed

**Research snapshot:** 23 December 2026 (kept as written; only links were repaired)  
**Purpose:** Identify the leading LLM research, training, inference, evaluation, agent, data, and hardware projects; map the Rust ecosystem; and propose a realistic seed for a frontier-oriented Rust project.

## Start here

1. [`seed-docs/00_EXECUTIVE_RECOMMENDATION.md`](seed-docs/00_EXECUTIVE_RECOMMENDATION.md) — conclusion and recommended project.
2. [`seed-docs/01_FRONTIER_LANDSCAPE.md`](seed-docs/01_FRONTIER_LANDSCAPE.md) — what leading labs and systems teams are working on.
3. [`seed-docs/02_RUST_ECOSYSTEM.md`](seed-docs/02_RUST_ECOSYSTEM.md) — Rust projects, strengths, gaps, and practical stack choices.
4. [`seed-docs/03_GAP_ANALYSIS.md`](seed-docs/03_GAP_ANALYSIS.md) — opportunity map and what not to build.
5. [`seed-docs/04_PROJECT_SEED.md`](seed-docs/04_PROJECT_SEED.md) and [`seed-docs/05_ARCHITECTURE.md`](seed-docs/05_ARCHITECTURE.md) — proposed project, components, and contracts.
6. [`seed-docs/06_ROADMAP.md`](seed-docs/06_ROADMAP.md) — staged implementation plan.
7. [`catalog/repository_catalog.csv`](catalog/repository_catalog.csv) — curated repository inventory (70+ entries).
8. [`catalog/lab_company_catalog.csv`](catalog/lab_company_catalog.csv) — companies, labs, communities, and standards organizations.
9. The `seed/` workspace starter that accompanied this research is not part of this archive: it was superseded by the workspace at the repository root (see `../docs/STATUS.md`).

## Main conclusion

Build a **Rust-first LLM research workbench and systems control plane**, not yet another model wrapper or general-purpose tensor library. The first wedge should be reproducible experiment orchestration and cross-engine evaluation: one model/dataset/run specification, adapters to existing training and inference engines, immutable artifacts, trace capture, benchmark comparison, and regression gates. Add native Rust training and kernels only where benchmarks show a compelling advantage or a clear missing capability.

## Scope and evidence standard

This is a curated landscape review, not an assertion that the catalogue is exhaustive or that repository popularity equals technical quality. “Foremost” is interpreted as influential, actively developed, technically important, or unusually relevant to the proposed project. Repository status and feature claims are based on public project pages observed on the research date; verify commit activity, release cadence, issue health, supported hardware, license terms, and security posture before adopting any dependency.

The report separates:
- **Mature / established:** widely used infrastructure with broad integrations or substantial production use.
- **Active / fast-moving:** credible project with meaningful adoption, but APIs or support matrices evolve quickly.
- **Emerging / watchlist:** promising but insufficiently validated as a foundational production dependency.
- **Maintenance / avoid as a foundation:** useful reference material, but not an active strategic building block.

## Important caveats

- Open weights are not the same as open source or fully open science. Training data, recipes, code, checkpoints, and licenses must be assessed separately.
- GitHub stars are a weak signal and are not used as a quality ranking.
- A “Rust” project can still depend on C/C++/CUDA vendor libraries. The language label does not guarantee a pure-Rust implementation or portability.
- At the time of this snapshot the seed workspace was a scaffold that had not been compiled (no `rustc` or `cargo` in that container; see `seed-docs/07_VALIDATION_NOTES.md`). That statement describes the research snapshot only. The current workspace at the repository root is compiled, tested and trained; its status is in `../docs/STATUS.md`.
