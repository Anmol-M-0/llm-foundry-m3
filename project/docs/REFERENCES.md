# References

| reference | what we used | licence / access |
|---|---|---|
| Rust LLM Frontier Research & Project Seed (2026-12-23), `research/` | requirements, architecture contracts, roadmap and benchmark rules (manifest-first, immutable provenance, no mock results, crash-consistent artifacts) | Apache-2.0 (seed scaffold) |
| fslabsallocator 0.1.0 (sanitized), `vendor/fslabsallocator` | process allocator; stats / purge API | as shipped in the upload (no LICENSE file was included; confirm terms with its owner) |
| AI Memory Allocator Requirements (owner spec), `vendor/fslabsallocator/docs/AI_MEMORY_REQUIREMENTS.md` | Track D of the roadmap | owner-provided |
| Burn 0.22.1, https://github.com/tracel-ai/burn | tensors, autodiff, nn modules, AdamW, safetensors store | MIT OR Apache-2.0 |
| jev-code, https://github.com/FrancoisChastel/jev-code | System One tool contract: classify/check/score/rank, `auto`/`review` decisions, default thresholds 0.85 / 0.5 | MIT |
| "Building a Harness with Jev", LangChain blog, 2026-09-17 (text pasted by the owner; the host is blocked here) | question types noul / choice / score, parallel evaluation of all questions, RLCD named as Jev's training method | blog post |
| TypeSafe AI, Jev / System One (owner-pasted summary) | limits: choice up to 255 options, score 2-10 levels | product docs |
| laya, https://github.com/NandhaKishorM/laya | ideas: conformal prediction sets (α 0.1), risk-controlled abstain, `route` = auto only for a single-option set; marker-encoded options (roadmap B6). No code copied. | Apache-2.0 |
| M, N.; M, A. "From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities", Preprints 2026, doi:10.20944/preprints202611.0781.v1 | cited by laya; background for B5/B6 | preprint |
| openjev, https://huggingface.co/openjev/openjev | **not read**: huggingface.co is blocked in this session | open |
| Vovk et al., split conformal prediction; Guo et al. 2017, "On Calibration of Modern Neural Networks" (temperature scaling) | methods behind `foundry-s1` | papers |
| Su et al., RoFormer (RoPE); Zhang & Sennrich, RMSNorm; Shazeer, GLU variants (SwiGLU); Loshchilov & Hutter, AdamW | model and optimiser components | papers |
