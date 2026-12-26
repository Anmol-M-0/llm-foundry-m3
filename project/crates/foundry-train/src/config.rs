// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Experiment configuration (one TOML file describes a whole run).

use std::path::{Path, PathBuf};

use foundry_core::config::Config;
use foundry_core::json::Json;
use foundry_core::{bail, Result};

/// Data files and their pinned fingerprints.
#[derive(Debug, Clone, PartialEq)]
pub struct DataConfig {
    /// Directory holding the files listed in [`crate::data::FILES`].
    pub dir: PathBuf,
    /// `(file, expected sha256:)` for every file; an empty value means not
    /// pinned (a warning is recorded, or an error with `require_pins`).
    /// Keys are `data.<file stem>_sha256`, e.g. `data.s1_test_sha256`.
    pub pins: Vec<(String, String)>,
    /// Refuse to run unless every file is pinned.
    pub require_pins: bool,
}

/// Optimisation settings.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// Optimizer steps.
    pub steps: usize,
    /// Sequences per step.
    pub batch_size: usize,
    /// Tokens per sequence.
    pub seq_len: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Final learning rate of the cosine decay.
    pub min_lr: f64,
    /// Linear warm-up steps.
    pub warmup_steps: usize,
    /// AdamW decoupled weight decay.
    pub weight_decay: f64,
    /// Global gradient-norm clip (0 = off).
    pub grad_clip: f64,
    /// Steps between progress events.
    pub log_every: usize,
    /// Steps between validation passes.
    pub eval_every: usize,
    /// Validation batches per pass.
    pub eval_batches: usize,
    /// Weight of the listwise decision loss added to the LM loss (0 = LM only).
    pub decision_weight: f64,
    /// Decision cases per step for the listwise loss.
    pub decision_batch: usize,
}

/// Evaluation settings.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalConfig {
    /// Token budget per generation task.
    pub max_new_tokens: usize,
    /// Cases per System One batched forward.
    pub s1_batch: usize,
    /// Conformal miscoverage level of prediction sets.
    pub s1_alpha: f64,
    /// Target error among answered decisions.
    pub s1_risk: f64,
    /// Failure probability of the risk bound.
    pub s1_delta: f64,
}

/// A complete experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentConfig {
    /// Run name prefix.
    pub name: String,
    /// Master seed (model init, batches, sampling derive from it).
    pub seed: u64,
    /// Data.
    pub data: DataConfig,
    /// BPE merges to learn (vocab = 256 + merges).
    pub tokenizer_merges: usize,
    /// Raw `[model]` overrides; resolved once the vocabulary size is known.
    pub model: ModelOverrides,
    /// Optimisation.
    pub train: TrainConfig,
    /// Evaluation.
    pub eval: EvalConfig,
    /// Where run directories go.
    pub runs_dir: PathBuf,
}

/// `[model]` values as written (vocab size comes from the tokenizer).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOverrides(pub String);

impl ExperimentConfig {
    /// Parse and validate a config file. Relative paths resolve against the
    /// file's directory.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| foundry_core::Error::new(format!("read {}: {e}", path.display())))?;
        let base = path.parent().unwrap_or(Path::new("."));
        Self::parse(&text, base).map_err(|e| foundry_core::Error::new(format!("{}: {e}", path.display())))
    }

    /// Parse config text.
    pub fn parse(text: &str, base: &Path) -> Result<Self> {
        let c = Config::parse(text)?;
        let schema = c.usize_or("schema_version", 0)?;
        if schema != 1 {
            bail!("schema_version must be 1 (found {schema})");
        }
        let rel = |p: String| -> PathBuf {
            let p = PathBuf::from(p);
            if p.is_absolute() { p } else { base.join(p) }
        };
        let cfg = Self {
            name: c.str_req("name")?,
            seed: c.u64_or("seed", 42)?,
            data: DataConfig {
                dir: rel(c.str_req("data.dir")?),
                pins: crate::data::FILES
                    .iter()
                    .map(|f| {
                        let stem = f.split('.').next().unwrap();
                        Ok((f.to_string(), c.str_or(&format!("data.{stem}_sha256"), "")?))
                    })
                    .collect::<Result<_>>()?,
                require_pins: c.bool_or("data.require_pins", false)?,
            },
            tokenizer_merges: c.usize_or("tokenizer.merges", 64)?,
            model: ModelOverrides(model_section(text)),
            train: TrainConfig {
                steps: c.usize_or("train.steps", 1500)?,
                batch_size: c.usize_or("train.batch_size", 16)?,
                seq_len: c.usize_or("train.seq_len", 64)?,
                lr: c.f64_or("train.lr", 3e-3)?,
                min_lr: c.f64_or("train.min_lr", 3e-4)?,
                warmup_steps: c.usize_or("train.warmup_steps", 100)?,
                weight_decay: c.f64_or("train.weight_decay", 0.01)?,
                grad_clip: c.f64_or("train.grad_clip", 1.0)?,
                log_every: c.usize_or("train.log_every", 50)?,
                eval_every: c.usize_or("train.eval_every", 250)?,
                eval_batches: c.usize_or("train.eval_batches", 16)?,
                decision_weight: c.f64_or("train.decision_weight", 0.0)?,
                decision_batch: c.usize_or("train.decision_batch", 8)?,
            },
            eval: EvalConfig {
                max_new_tokens: c.usize_or("eval.max_new_tokens", 12)?,
                s1_batch: c.usize_or("eval.s1_batch", 32)?,
                s1_alpha: c.f64_or("eval.s1_alpha", 0.1)?,
                s1_risk: c.f64_or("eval.s1_risk", 0.1)?,
                s1_delta: c.f64_or("eval.s1_delta", 0.1)?,
            },
            runs_dir: rel(c.str_or("output.runs_dir", "runs")?),
        };
        // [model] is validated by ModelConfig::from_config (with the real vocab size);
        // a dry run here catches typos and bad values before any work starts.
        foundry_model::ModelConfig::from_config(&c, 256)?;
        c.finish()?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let t = &self.train;
        if t.steps == 0 || t.batch_size == 0 || t.seq_len < 2 {
            bail!("train.steps and train.batch_size must be > 0 and train.seq_len >= 2");
        }
        if !(t.lr > 0.0) || !(t.min_lr >= 0.0) || t.min_lr > t.lr {
            bail!("need 0 <= train.min_lr <= train.lr and train.lr > 0");
        }
        if t.warmup_steps >= t.steps {
            bail!("train.warmup_steps ({}) must be < train.steps ({})", t.warmup_steps, t.steps);
        }
        if t.log_every == 0 || t.eval_every == 0 || t.eval_batches == 0 {
            bail!("train.log_every, train.eval_every and train.eval_batches must be > 0");
        }
        if t.grad_clip < 0.0 || t.weight_decay < 0.0 {
            bail!("train.grad_clip and train.weight_decay must be >= 0");
        }
        if self.tokenizer_merges > 4096 {
            bail!("tokenizer.merges must be <= 4096");
        }
        for (f, v) in &self.data.pins {
            if !v.is_empty() && !(v.starts_with("sha256:") && v.len() == 71) {
                bail!("data.{}_sha256 must be empty or 'sha256:<64 hex>'", f.split('.').next().unwrap());
            }
        }
        if t.decision_weight < 0.0 || (t.decision_weight > 0.0 && t.decision_batch == 0) {
            bail!("train.decision_weight must be >= 0, and train.decision_batch > 0 when it is used");
        }
        let e = &self.eval;
        for (k, v) in [("eval.s1_alpha", e.s1_alpha), ("eval.s1_risk", e.s1_risk), ("eval.s1_delta", e.s1_delta)] {
            if !(v > 0.0 && v < 1.0) {
                bail!("{k} must be in (0, 1)");
            }
        }
        Ok(())
    }

    /// Learning rate at `step` (linear warm-up, cosine decay to `min_lr`).
    pub fn lr_at(&self, step: usize) -> f64 {
        let t = &self.train;
        if step < t.warmup_steps {
            return t.lr * (step + 1) as f64 / t.warmup_steps as f64;
        }
        let progress = (step - t.warmup_steps) as f64 / (t.steps - t.warmup_steps).max(1) as f64;
        t.min_lr + 0.5 * (t.lr - t.min_lr) * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos())
    }

    /// JSON for the run manifest.
    pub fn to_json(&self) -> Json {
        let t = &self.train;
        Json::obj()
            .with("name", &self.name)
            .with("seed", self.seed)
            .with("data_dir", self.data.dir.display().to_string())
            .with("tokenizer_merges", self.tokenizer_merges)
            .with(
                "train",
                Json::obj()
                    .with("steps", t.steps)
                    .with("batch_size", t.batch_size)
                    .with("seq_len", t.seq_len)
                    .with("lr", t.lr)
                    .with("min_lr", t.min_lr)
                    .with("warmup_steps", t.warmup_steps)
                    .with("weight_decay", t.weight_decay)
                    .with("grad_clip", t.grad_clip)
                    .with("log_every", t.log_every)
                    .with("eval_every", t.eval_every)
                    .with("eval_batches", t.eval_batches)
                    .with("decision_weight", t.decision_weight)
                    .with("decision_batch", t.decision_batch),
            )
            .with(
                "eval",
                Json::obj()
                    .with("max_new_tokens", self.eval.max_new_tokens)
                    .with("s1_batch", self.eval.s1_batch)
                    .with("s1_alpha", self.eval.s1_alpha)
                    .with("s1_risk", self.eval.s1_risk)
                    .with("s1_delta", self.eval.s1_delta),
            )
            .with("data_pins", Json::Obj(self.data.pins.iter().map(|(f, v)| (f.clone(), Json::Str(v.clone()))).collect()))
            .with("model_section", self.model.0.clone())
    }
}

/// The `[model]` section re-emitted as standalone config text.
fn model_section(text: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            inside = l == "[model]";
        }
        if inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: &str = "schema_version = 1\nname = \"t\"\n[data]\ndir = \"d\"\n";

    #[test]
    fn defaults_and_paths() {
        let c = ExperimentConfig::parse(MIN, Path::new("/base")).unwrap();
        assert_eq!(c.data.dir, PathBuf::from("/base/d"));
        assert_eq!(c.train.steps, 1500);
        assert_eq!(c.runs_dir, PathBuf::from("/base/runs"));
    }

    #[test]
    fn schedule_shape() {
        let c = ExperimentConfig::parse(&format!("{MIN}[train]\nsteps = 100\nwarmup_steps = 10\nlr = 1.0\nmin_lr = 0.1\n"), Path::new(".")).unwrap();
        assert!((c.lr_at(0) - 0.1).abs() < 1e-9);
        assert!((c.lr_at(9) - 1.0).abs() < 1e-9);
        assert!((c.lr_at(10) - 1.0).abs() < 1e-9);
        assert!((c.lr_at(100) - 0.1).abs() < 1e-9);
        assert!(c.lr_at(50) < 1.0 && c.lr_at(50) > 0.1);
    }

    #[test]
    fn rejects_bad_configs() {
        let p = Path::new(".");
        assert!(ExperimentConfig::parse("name = \"t\"\n[data]\ndir=\"d\"\n", p).is_err(), "missing schema");
        assert!(ExperimentConfig::parse(&format!("{MIN}[train]\nsteps = 10\nwarmup_steps = 10\n"), p).is_err());
        assert!(ExperimentConfig::parse(&format!("{MIN}[train]\nlerning_rate = 1\n"), p).is_err(), "typo must fail");
        assert!(ExperimentConfig::parse("schema_version = 1\nname = \"t\"\n[data]\ndir = \"d\"\ntrain_sha256 = \"abc\"\n", p).is_err());
        assert!(ExperimentConfig::parse("schema_version = 1\nname = \"t\"\n[data]\ndir = \"d\"\ns1_test_sha256 = \"abc\"\n", p).is_err(), "every file can be pinned");
        assert!(ExperimentConfig::parse(&format!("{MIN}[eval]\ns1_risk = 1.5\n"), p).is_err());
    }

    #[test]
    fn model_section_is_extracted() {
        let c = ExperimentConfig::parse(&format!("{MIN}[model]\nd_model = 32\nn_heads = 2\n[train]\nsteps = 500\n"), Path::new(".")).unwrap();
        assert_eq!(c.model.0, "[model]\nd_model = 32\nn_heads = 2\n");
    }
}
