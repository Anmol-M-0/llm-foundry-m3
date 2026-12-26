// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Training and evaluation of the decision-only model (M3).
//!
//! Data comes from `foundry data import-seed` (content-disjoint splits). `val`
//! is the only split looked at during development. Temperature, prediction
//! sets and abstention use `temp`, `conf` and `risk`. `test` and `ood` are
//! scored once, at the end, and influence nothing.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::activation::log_softmax;
use foundry_core::config::Config as Cfg;
use foundry_core::json::Json;
use foundry_core::rng::Rng;
use foundry_core::run::{self, Run, RunStatus};
use foundry_core::sha256::digest_bytes;
use foundry_core::{bail, Error, Result};
use foundry_data::decisions::{self, Record, DECISIONS_VERSION, SPLITS};
use foundry_data::synth::S1Case;
use foundry_mem::{human_bytes, release_unused, MemoryMeter};
use foundry_model::decision::{digit_places, DecisionConfig, DecisionInput, DecisionModel, Padded, Scorer, MAX_OPTIONS};
use foundry_s1::{softmax_t, CalibrationReport, GateReport, Gatekeeper, Labelled};
use foundry_tokenizer::Tokenizer;

use crate::Progress;

/// Families with too few distinct items for a meaningful held-out score. They
/// are reported, but left out of the headline (macro) accuracy.
pub const SMALL_FAMILIES: [&str; 3] = ["mcq_grounded", "abstention", "multi_question"];

/// A decision experiment.
#[derive(Debug, Clone)]
pub struct DecisionExperiment {
    /// Run name.
    pub name: String,
    /// Seed of initialisation and batching.
    pub seed: u64,
    /// Data directory.
    pub dir: PathBuf,
    /// SHA-256 pin per split, in [`SPLITS`] order.
    pub pins: Vec<String>,
    /// Tokenizer merges.
    pub merges: usize,
    /// `[model]` section, parsed once the vocabulary is known.
    model: String,
    /// Optimiser steps.
    pub steps: usize,
    /// Decisions per step.
    pub batch: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Final learning rate.
    pub min_lr: f64,
    /// Warm-up steps.
    pub warmup: usize,
    /// AdamW weight decay.
    pub weight_decay: f64,
    /// Gradient norm clip.
    pub grad_clip: f64,
    /// Weight of the next-token loss over the prompt (decoder only; M2 used 1).
    pub lm_weight: f64,
    /// Steps between progress lines.
    pub log_every: usize,
    /// Steps between validation passes.
    pub eval_every: usize,
    /// Miscoverage of prediction sets.
    pub alpha: f64,
    /// Target error among answered decisions.
    pub risk: f64,
    /// Failure probability of the risk bound.
    pub delta: f64,
    /// Skip the locked splits (for recipe search).
    pub val_only: bool,
    /// Where runs go.
    pub runs_dir: PathBuf,
}

impl DecisionExperiment {
    /// Whether a config file describes a decision experiment.
    pub fn is_decision_config(path: &Path) -> Result<bool> {
        Ok(Cfg::from_file(path)?.str_or("kind", "")? == "decision")
    }

    /// Read a config file (paths are relative to it).
    pub fn from_file(path: &Path) -> Result<Self> {
        let c = Cfg::from_file(path)?;
        let base = path.parent().unwrap_or(Path::new("."));
        if c.str_req("kind")? != "decision" || c.usize_or("schema_version", 0)? != 1 {
            bail!("{}: expected kind = \"decision\" and schema_version = 1", path.display());
        }
        // Validates the [model] keys; the real vocabulary size comes later.
        let model = DecisionConfig::from_config(&c, 256)?.to_config_text();
        let e = Self {
            name: c.str_req("name")?,
            seed: c.u64_or("seed", 42)?,
            dir: base.join(c.str_req("data.dir")?),
            pins: SPLITS.iter().map(|s| c.str_req(&format!("data.{s}_sha256"))).collect::<Result<_>>()?,
            merges: c.usize_or("tokenizer.merges", 256)?,
            model,
            steps: c.usize_or("train.steps", 3000)?,
            batch: c.usize_or("train.batch_size", 32)?,
            lr: c.f64_or("train.lr", 2e-3)?,
            min_lr: c.f64_or("train.min_lr", 1e-4)?,
            warmup: c.usize_or("train.warmup_steps", 200)?,
            weight_decay: c.f64_or("train.weight_decay", 0.01)?,
            grad_clip: c.f64_or("train.grad_clip", 1.0)?,
            lm_weight: c.f64_or("train.lm_weight", 0.0)?,
            log_every: c.usize_or("train.log_every", 100)?,
            eval_every: c.usize_or("train.eval_every", 500)?,
            alpha: c.f64_or("eval.alpha", 0.1)?,
            risk: c.f64_or("eval.risk", 0.1)?,
            delta: c.f64_or("eval.delta", 0.05)?,
            val_only: c.bool_or("eval.val_only", false)?,
            runs_dir: base.join(c.str_or("output.runs_dir", "../runs")?),
        };
        c.finish()?;
        if !(e.lm_weight >= 0.0) || (e.lm_weight > 0.0 && !e.model.contains("scorer = \"decoder\"")) {
            bail!("train.lm_weight must be >= 0 and needs the decoder scorer");
        }
        if e.steps == 0 || e.batch == 0 || e.log_every == 0 || e.eval_every == 0 {
            bail!("train.steps, batch_size, log_every and eval_every must be > 0");
        }
        Ok(e)
    }

    /// The architecture for a tokenizer with `vocab` entries.
    pub fn model_config(&self, vocab: usize) -> Result<DecisionConfig> {
        let c = Cfg::parse(&self.model)?;
        DecisionConfig::from_config(&c, vocab)
    }

    fn lr_at(&self, step: usize) -> f64 {
        if step < self.warmup {
            return self.lr * (step + 1) as f64 / self.warmup as f64;
        }
        let p = (step - self.warmup) as f64 / self.steps.saturating_sub(self.warmup).max(1) as f64;
        self.min_lr + 0.5 * (self.lr - self.min_lr) * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos())
    }

    fn to_json(&self) -> Json {
        Json::obj()
            .with("kind", "decision")
            .with("name", &self.name)
            .with("seed", self.seed)
            .with("data_dir", self.dir.display().to_string())
            .with("pins", Json::Arr(self.pins.iter().map(|p| Json::Str(p.clone())).collect()))
            .with("tokenizer_merges", self.merges)
            .with("steps", self.steps)
            .with("batch_size", self.batch)
            .with("lr", self.lr)
            .with("min_lr", self.min_lr)
            .with("warmup_steps", self.warmup)
            .with("weight_decay", self.weight_decay)
            .with("grad_clip", self.grad_clip)
            .with("lm_weight", self.lm_weight)
            .with("log_every", self.log_every)
            .with("eval_every", self.eval_every)
            .with("alpha", self.alpha)
            .with("risk", self.risk)
            .with("delta", self.delta)
            .with("val_only", self.val_only)
    }
}

/// Load the pinned splits.
pub fn load_splits(dir: &Path, pins: &[String]) -> Result<Vec<Vec<Record>>> {
    SPLITS
        .iter()
        .zip(pins)
        .map(|(s, pin)| {
            let p = dir.join(format!("{s}.tsv"));
            let text = std::fs::read_to_string(&p).map_err(|e| Error::new(format!("read {}: {e} (run scripts/prepare_decisions.sh)", p.display())))?;
            let d = digest_bytes(text.as_bytes());
            if d != *pin {
                bail!("{}: digest {d} does not match the pin {pin}", p.display());
            }
            decisions::from_tsv(&text).map_err(|e| Error::new(format!("{}: {e}", p.display())))
        })
        .collect()
}

/// Train the tokenizer with digits masked out, so every digit stays one token.
pub fn train_tokenizer(train: &[Record], merges: usize) -> Tokenizer {
    let mut text = String::new();
    // A few thousand records cover the templates.
    for r in train.iter().step_by((train.len() / 6000).max(1)) {
        text.push_str(&format!("{}\n{}\n{}\n", r.case.state, r.case.question, r.case.options.join("\n")));
    }
    Tokenizer::train(&text.replace(|c: char| c.is_ascii_digit(), "\u{1}"), merges)
}

type Tokens = (Vec<i64>, Vec<i64>);

/// A tokenised decision.
#[derive(Debug, Clone)]
pub struct Encoded {
    context: Tokens,
    options: Vec<Tokens>,
    answer: usize,
}

impl Encoded {
    /// Tokens the scorer has to process.
    fn len(&self) -> usize {
        self.context.0.len() + self.options.iter().map(|o| o.0.len() + 1).sum::<usize>() + 1
    }
}

fn encode_text(tok: &Tokenizer, text: &str) -> Tokens {
    let place = digit_places(text);
    let ids = tok.encode(text);
    let mut at = 0;
    let mut out = (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len()));
    for id in ids {
        let len = tok.piece(id).map_or(1, <[u8]>::len);
        out.0.push(id as i64);
        out.1.push(if len == 1 { place[at] } else { 0 });
        at += len;
    }
    out
}

/// Tokenise a case.
pub fn encode_case(tok: &Tokenizer, c: &S1Case) -> Result<Encoded> {
    if c.options.is_empty() || c.options.len() > MAX_OPTIONS {
        bail!("{} options; the model supports 1 to {MAX_OPTIONS}", c.options.len());
    }
    // The question comes first: what to look for, then where.
    Ok(Encoded { context: encode_text(tok, &format!("{}\n{}", c.question, c.state)), options: c.options.iter().map(|o| encode_text(tok, o)).collect(), answer: c.answer })
}

/// Build the model input for a batch. `sep` is the first special token id.
fn collate(batch: &[&Encoded], scorer: Scorer, sep: i64, max_seq: usize) -> Result<DecisionInput> {
    let too_long = |n: usize| -> Result<()> {
        if n > max_seq {
            bail!("a decision needs {n} tokens; model.max_seq_len is {max_seq}");
        }
        Ok(())
    };
    if scorer == Scorer::Decoder {
        let rows: Vec<Tokens> = batch
            .iter()
            .map(|e| {
                let mut r = e.context.clone();
                for (i, o) in e.options.iter().enumerate() {
                    r.0.push(sep + 1 + i as i64);
                    r.1.push(0);
                    r.0.extend(&o.0);
                    r.1.extend(&o.1);
                }
                r.0.push(sep);
                r.1.push(0);
                r
            })
            .collect();
        let prompt = Padded::new(&rows);
        too_long(prompt.cols)?;
        return Ok(DecisionInput::Prompt { prompt, counts: batch.iter().map(|e| e.options.len()).collect() });
    }
    let slots = batch.iter().map(|e| e.options.len()).max().unwrap_or(1);
    let ctx: Vec<Tokens> = batch.iter().map(|e| e.context.clone()).collect();
    let mut opts: Vec<Tokens> = Vec::with_capacity(batch.len() * slots);
    for e in batch {
        opts.extend(e.options.iter().cloned());
        opts.resize(opts.len() + slots - e.options.len(), Tokens::default());
    }
    let (context, options) = (Padded::new(&ctx), Padded::new(&opts));
    too_long(context.cols.max(options.cols))?;
    Ok(DecisionInput::Split { context, options, slots })
}

/// Listwise cross-entropy of the right option.
fn listwise_loss(scores: Tensor<2>, answers: &[usize], device: &Device) -> Tensor<1> {
    let lp = log_softmax(scores, 1);
    let y: Vec<i64> = answers.iter().map(|a| *a as i64).collect();
    lp.gather(1, Tensor::<1, Int>::from_ints(y.as_slice(), device).reshape([y.len(), 1])).mean().neg()
}

/// Scores of every option of every case, in input order.
pub fn score_cases(model: &DecisionModel, cfg: &DecisionConfig, cases: &[Encoded], device: &Device) -> Result<Vec<Vec<f64>>> {
    let mut order: Vec<usize> = (0..cases.len()).collect();
    order.sort_by_key(|&i| (cases[i].len(), i));
    let mut out = vec![Vec::new(); cases.len()];
    for chunk in order.chunks(32) {
        let b: Vec<&Encoded> = chunk.iter().map(|&i| &cases[i]).collect();
        let s = model.forward(&collate(&b, cfg.scorer, cfg.vocab_size as i64, cfg.max_seq_len)?, device);
        let n = s.dims()[1];
        let v: Vec<f32> = s.into_data().try_into_vec().map_err(|e| Error::new(format!("scores: {e:?}")))?;
        for (r, &i) in v.chunks(n).zip(chunk) {
            out[i] = r[..cases[i].options.len()].iter().map(|x| *x as f64).collect();
        }
    }
    Ok(out)
}

/// Length-bucketed training batches: draws `POOL` batches at a time, sorts the
/// pool by length, and visits the batches in random order.
struct Sampler {
    rng: Rng,
    epoch: Vec<usize>,
    ready: Vec<Vec<usize>>,
}

const POOL: usize = 16;

impl Sampler {
    fn next(&mut self, data: &[Encoded], batch: usize) -> Vec<usize> {
        if self.ready.is_empty() {
            let mut pool = Vec::with_capacity(batch * POOL);
            while pool.len() < batch * POOL {
                if self.epoch.is_empty() {
                    self.epoch = (0..data.len()).collect();
                    self.rng.shuffle(&mut self.epoch);
                }
                pool.push(self.epoch.pop().unwrap());
            }
            pool.sort_by_key(|&i| (data[i].len(), i));
            self.ready = pool.chunks(batch).map(<[usize]>::to_vec).collect();
            self.rng.shuffle(&mut self.ready);
        }
        self.ready.pop().unwrap()
    }
}

fn permuted(e: &Encoded, rng: &mut Rng) -> Encoded {
    let mut order: Vec<usize> = (0..e.options.len()).collect();
    rng.shuffle(&mut order);
    Encoded { context: e.context.clone(), options: order.iter().map(|&j| e.options[j].clone()).collect(), answer: order.iter().position(|&j| j == e.answer).unwrap() }
}

/// Mean accuracy over the families that have enough distinct test items.
pub fn macro_accuracy(r: &CalibrationReport) -> f64 {
    let v: Vec<f64> = r.by_kind.iter().filter(|k| !SMALL_FAMILIES.contains(&k.0.as_str())).map(|k| k.1).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Scores of simple baselines that need no training.
pub fn baseline_scores(name: &str, cases: &[S1Case]) -> Vec<Vec<f64>> {
    let words = |s: &str| -> Vec<String> { s.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty()).map(String::from).collect() };
    cases
        .iter()
        .map(|c| match name {
            // Share of the option's words that occur in the state or question.
            "lexical" => {
                let ctx: std::collections::HashSet<String> = words(&c.state).into_iter().chain(words(&c.question)).collect();
                c.options.iter().map(|o| { let w = words(o); w.iter().filter(|x| ctx.contains(*x)).count() as f64 / w.len().max(1) as f64 }).collect()
            }
            // Pick the option that says "abstain", if there is one.
            _ => c.options.iter().map(|o| o.to_lowercase().contains("abstain") as u8 as f64).collect(),
        })
        .collect()
}

/// Expected accuracy by family when ties and all-equal scores are broken at random.
fn expected_accuracy(cases: &[S1Case], scores: &[Vec<f64>]) -> Vec<(String, f64)> {
    let mut by: std::collections::BTreeMap<&str, (f64, f64)> = Default::default();
    for (c, s) in cases.iter().zip(scores) {
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ties = s.iter().filter(|x| **x == m).count() as f64;
        let e = by.entry(&c.kind).or_default();
        e.0 += if s[c.answer] == m { 1.0 / ties } else { 0.0 };
        e.1 += 1.0;
    }
    by.into_iter().map(|(k, (h, n))| (k.to_string(), h / n)).collect()
}

/// A trained decision model loaded from a run directory.
pub struct LoadedDecision {
    /// Weights.
    pub model: DecisionModel,
    /// Architecture.
    pub config: DecisionConfig,
    /// Tokenizer.
    pub tokenizer: Tokenizer,
    /// Fitted temperature.
    pub temperature: f64,
    /// Fitted gate.
    pub gate: Option<Gatekeeper>,
    device: Device,
}

impl LoadedDecision {
    /// Whether `dir` holds a decision-model run.
    pub fn is_decision_run(dir: &Path) -> bool {
        Cfg::from_file(&dir.join("model.toml")).and_then(|c| c.str_or("model.kind", "")).is_ok_and(|k| k == "decision")
    }

    /// Verify and load a run.
    pub fn load(dir: &Path) -> Result<Self> {
        let problems = run::verify(dir)?;
        if !problems.is_empty() {
            bail!("run {} failed verification:\n  {}", dir.display(), problems.join("\n  "));
        }
        let tokenizer = Tokenizer::from_text(&std::fs::read_to_string(dir.join("tokenizer.txt"))?)?;
        let c = Cfg::from_file(&dir.join("model.toml"))?;
        if c.str_or("model.kind", "")? != "decision" || c.usize_or("model.vocab_size", 0)? != tokenizer.vocab_size() {
            bail!("{}: not a decision model, or its tokenizer does not match", dir.display());
        }
        let config = DecisionConfig::from_config(&c, tokenizer.vocab_size())?;
        c.finish()?;
        let device = Device::flex();
        let mut model = config.init(&device);
        let mut store = SafetensorsStore::from_file(dir.join("model.safetensors"));
        model.load_from(&mut store).map_err(|e| Error::new(format!("load weights: {e:?}")))?;
        let cal = dir.join("s1.toml");
        let (temperature, gate) = if cal.exists() {
            let c = Cfg::from_file(&cal)?;
            let r = (c.f64_or("s1.temperature", 1.0)?, Some(Gatekeeper::from_config(&c)?));
            c.finish()?;
            r
        } else {
            (1.0, None)
        };
        Ok(Self { model, config, tokenizer, temperature, gate, device })
    }

    /// Calibrated option probabilities.
    pub fn probabilities(&self, case: &S1Case) -> Result<Vec<f64>> {
        let s = score_cases(&self.model, &self.config, &[encode_case(&self.tokenizer, case)?], &self.device)?;
        Ok(softmax_t(&s[0], self.temperature))
    }
}

/// What a decision experiment produced.
#[derive(Debug, Clone)]
pub struct DecisionOutcome {
    /// Run directory.
    pub run_dir: PathBuf,
    /// Macro accuracy on `val`.
    pub val_macro: f64,
    /// Macro accuracy on `test`, unless `val_only`.
    pub test_macro: Option<f64>,
}

/// Run a decision experiment.
pub fn run_decision(cfg: &DecisionExperiment, progress: Progress<'_>) -> Result<DecisionOutcome> {
    let mut run = Run::create(&cfg.runs_dir, &cfg.name)?;
    progress(&format!("run {} -> {}", run.id(), run.dir().display()));
    let r = run_inner(cfg, &mut run, progress);
    if let Err(e) = &r {
        let _ = run.transition(RunStatus::Failed, Json::obj().with("error", &e.message));
        let _ = run.seal(run::key_from_env().as_deref());
    }
    r
}

fn kinds(r: &CalibrationReport) -> String {
    r.by_kind.iter().map(|(k, a, ..)| format!("{k} {:.1}%", a * 100.0)).collect::<Vec<_>>().join(", ")
}

fn cases_of(r: &[Record]) -> Vec<S1Case> {
    r.iter().map(|r| r.case.clone()).collect()
}

fn run_inner(cfg: &DecisionExperiment, run: &mut Run, progress: Progress<'_>) -> Result<DecisionOutcome> {
    foundry_mem::apply_decision_profile();
    let mut meter = MemoryMeter::start();
    let started = Instant::now();
    run.transition(RunStatus::Running, Json::obj().with("config", cfg.to_json()))?;
    run.commit_bytes("config", "experiment.json", cfg.to_json().to_pretty().as_bytes())?;

    let splits = load_splits(&cfg.dir, &cfg.pins)?;
    let rows = decisions::audit(&splits);
    let leaks: usize = rows.iter().map(|r| r.shared_group + r.shared_content).sum::<usize>() + decisions::cross_split_groups(&splits);
    if leaks > 0 {
        bail!("evaluation splits overlap training or each other ({leaks} cases); refusing to train");
    }
    progress(&format!("data: {} ({DECISIONS_VERSION}); overlap audit clean", SPLITS.iter().zip(&splits).map(|(n, s)| format!("{n} {}", s.len())).collect::<Vec<_>>().join(", ")));

    let tok = train_tokenizer(&splits[0], cfg.merges);
    run.commit_bytes("tokenizer", "tokenizer.txt", tok.to_text().as_bytes())?;
    let enc = |r: &[Record]| r.iter().map(|r| encode_case(&tok, &r.case)).collect::<Result<Vec<_>>>();
    let train = enc(&splits[0])?;
    let val_cases = cases_of(&splits[1]);
    let val = enc(&splits[1])?;
    let mc = cfg.model_config(tok.vocab_size())?;
    let device = Device::flex();
    let tdev = device.clone().autodiff();
    tdev.seed(cfg.seed);
    let mut model = mc.init(&tdev);
    let params = model.num_params();
    if params != mc.param_count() {
        bail!("parameter count mismatch: burn {params} vs analytic {}", mc.param_count());
    }
    run.commit_bytes("model-config", "model.toml", mc.to_config_text().as_bytes())?;
    run.event("model_initialised", mc.to_json())?;
    progress(&format!("model: {} scorer, {params} parameters, vocab {}; ready in {:.1}s", mc.scorer.as_str(), tok.vocab_size(), started.elapsed().as_secs_f64()));

    // ---- train
    let mut opt = AdamWConfig::new().with_weight_decay(cfg.weight_decay as f32);
    if cfg.grad_clip > 0.0 {
        opt = opt.with_grad_clipping(Some(GradientClippingConfig::Norm(cfg.grad_clip as f32)));
    }
    let mut optim = opt.init();
    let mut sampler = Sampler { rng: Rng::derive(cfg.seed, "decision-order"), epoch: Vec::new(), ready: Vec::new() };
    let mut perm = Rng::derive(cfg.seed, "option-order");
    foundry_mem::start_phase();
    let t0 = Instant::now();
    let mut eval_secs = 0.0;
    let (mut sum, mut n, mut tokens) = (0.0, 0usize, 0usize);
    let mut val_macro = 0.0;
    let mut curve = Vec::new();
    for step in 0..cfg.steps {
        // Same cases and option orders for every scorer at a given seed.
        let b: Vec<Encoded> = sampler.next(&train, cfg.batch).into_iter().map(|i| permuted(&train[i], &mut perm)).collect();
        tokens += b.iter().map(Encoded::len).sum::<usize>();
        let refs: Vec<&Encoded> = b.iter().collect();
        let input = collate(&refs, mc.scorer, mc.vocab_size as i64, mc.max_seq_len)?;
        let answers: Vec<usize> = b.iter().map(|e| e.answer).collect();
        // The logged loss is the decision loss alone, so arms stay comparable.
        let (loss, lv) = match &input {
            DecisionInput::Prompt { prompt, counts } if cfg.lm_weight > 0.0 => {
                let (scores, lm) = model.forward_with_lm(prompt, counts, &tdev);
                let d = listwise_loss(scores, &answers, &tdev);
                let lv = d.clone().into_scalar::<f32>() as f64;
                (d + lm * cfg.lm_weight, lv)
            }
            _ => {
                let d = listwise_loss(model.forward(&input, &tdev), &answers, &tdev);
                let lv = d.clone().into_scalar::<f32>() as f64;
                (d, lv)
            }
        };
        if !lv.is_finite() {
            bail!("loss became {lv} at step {step}; lower train.lr");
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(cfg.lr_at(step), model, grads);
        sum += lv;
        n += 1;
        let s = step + 1;
        if s % cfg.log_every == 0 || s == cfg.steps {
            let mem = meter.sample();
            let secs = t0.elapsed().as_secs_f64() - eval_secs;
            run.event("train_progress", Json::obj().with("step", s).with("loss", sum / n as f64).with("tokens_per_s", tokens as f64 / secs).with("mem_allocated", mem.allocated).with("mem_mapped", mem.mapped))?;
            progress(&format!("step {s:>5}  loss {:.4}  {:.0} tok/s  {:.0} ms/step  mem {}", sum / n as f64, tokens as f64 / secs, secs * 1e3 / s as f64, human_bytes(mem.allocated)));
            (sum, n) = (0.0, 0);
        }
        if s % cfg.eval_every == 0 || s == cfg.steps {
            let e0 = Instant::now();
            let r = foundry_s1::report(&val_cases, &score_cases(&model.valid(), &mc, &val, &device)?, 1.0);
            val_macro = macro_accuracy(&r);
            curve.push(Json::obj().with("step", s).with("val_macro_accuracy", val_macro).with("val_nll", r.nll));
            run.event("eval", Json::obj().with("step", s).with("report", r.to_json()))?;
            progress(&format!("step {s:>5}  val macro {:.1}%  nll {:.3}  ({})", val_macro * 100.0, r.nll, kinds(&r)));
            eval_secs += e0.elapsed().as_secs_f64();
        }
    }
    let train_secs = t0.elapsed().as_secs_f64() - eval_secs;
    let train_mem = foundry_mem::phase_report();
    let infer = model.valid();
    drop(model);
    drop(optim);
    release_unused();
    foundry_mem::start_phase();
    let tmp = run.dir().join(".model.safetensors.tmp");
    {
        let mut store = SafetensorsStore::from_file(&tmp).metadata("foundry_run", run.id());
        infer.save_into(&mut store).map_err(|e| Error::new(format!("save weights: {e:?}")))?;
    }
    run.commit_existing("checkpoint", &tmp, "model.safetensors")?;

    let mut flat: Vec<(String, f64)> = vec![
        ("params".into(), params as f64),
        ("val.macro".into(), val_macro),
        ("train_seconds".into(), train_secs),
        ("tokens_per_second".into(), tokens as f64 / train_secs),
        ("ms_per_step".into(), train_secs * 1e3 / cfg.steps as f64),
    ];
    let mut summary = Json::obj().with("run_id", run.id()).with("data_version", DECISIONS_VERSION).with("model", mc.to_json()).with("val_curve", Json::Arr(curve));

    // ---- calibration, then the locked splits
    let mut test_macro = None;
    if !cfg.val_only {
        let score = |r: &[Record]| -> Result<(Vec<S1Case>, Vec<Vec<f64>>)> { Ok((cases_of(r), score_cases(&infer, &mc, &enc(r)?, &device)?)) };
        let (tc, ts) = score(&splits[2])?;
        let temperature = foundry_s1::calibrate(&tc, &ts);
        let (cc, cs) = score(&splits[3])?;
        let (rc, rs) = score(&splits[4])?;
        let gk = Gatekeeper::fit(&Labelled::new(&cc, &cs, temperature), &Labelled::new(&rc, &rs, temperature), cfg.alpha, cfg.risk, cfg.delta)?;
        run.commit_bytes("s1-calibration", "s1.toml", format!("# foundry decision calibration (temperature: temp; sets: conf; abstention: risk)\n[s1]\ntemperature = {temperature:?}\n{}", gk.to_config_text()).as_bytes())?;
        flat.push(("temperature".into(), temperature));
        summary = summary.with("gatekeeper", gk.to_json());
        for (name, recs) in [("test", &splits[5]), ("ood", &splits[6])] {
            let e0 = Instant::now();
            let (cases, s) = score(recs)?;
            let ms = e0.elapsed().as_secs_f64() * 1e3 / cases.len() as f64;
            let raw = foundry_s1::report(&cases, &s, 1.0);
            let r = foundry_s1::report(&cases, &s, temperature);
            let gate = GateReport::new(&gk, &Labelled::new(&cases, &s, temperature));
            let rev: Vec<S1Case> = cases.iter().map(foundry_s1::reversed).collect();
            let rev_enc = rev.iter().map(|c| encode_case(&tok, c)).collect::<Result<Vec<_>>>()?;
            let consistency = foundry_s1::order_consistency(&cases, &s, &score_cases(&infer, &mc, &rev_enc, &device)?);
            let m = macro_accuracy(&r);
            if name == "test" {
                test_macro = Some(m);
            }
            progress(&format!("{name}: macro {:.1}%  all {:.1}%  ECE {:.3} -> {:.3}  same answer reversed {:.1}%  {ms:.1} ms/decision", m * 100.0, r.accuracy * 100.0, raw.ece, r.ece, consistency * 100.0));
            progress(&format!("{name}: {}", kinds(&r)));
            flat.extend([(format!("{name}.macro"), m), (format!("{name}.accuracy"), r.accuracy), (format!("{name}.ece"), r.ece), (format!("{name}.nll"), r.nll), (format!("{name}.order_consistency"), consistency), (format!("{name}.ms_per_decision"), ms)]);
            flat.extend(r.by_kind.iter().map(|(k, a, ..)| (format!("{name}.acc.{k}"), *a)));
            for (t, _, cov, _, ans, err) in &gate.rows {
                progress(&format!("{name} gate {t:<18} coverage {:5.1}%  answered {:5.1}%  error among answered {:5.1}%", cov * 100.0, ans * 100.0, err * 100.0));
                // The error rate of an empty set of answers is undefined, not zero.
                flat.extend([(format!("{name}.gate.{t}.coverage"), *cov), (format!("{name}.gate.{t}.answered"), *ans), (format!("{name}.gate.{t}.error"), if *ans > 0.0 { *err } else { f64::NAN })]);
            }
            let mut base = Json::obj();
            for b in ["chance", "lexical", "abstain"] {
                let sc = if b == "chance" { cases.iter().map(|c| vec![0.0; c.options.len()]).collect() } else { baseline_scores(b, &cases) };
                let acc = expected_accuracy(&cases, &sc);
                flat.extend(acc.iter().map(|(k, a)| (format!("{name}.baseline.{b}.{k}"), *a)));
                base = base.with(b, Json::Obj(acc.into_iter().map(|(k, a)| (k, Json::from(a))).collect()));
            }
            summary = summary.with(name, Json::obj().with("raw", raw.to_json()).with("calibrated", r.to_json()).with("gate", gate.to_json()).with("order_consistency", consistency).with("baselines", base));
        }
    }

    let eval_mem = foundry_mem::phase_report();
    let phase = |r: Option<foundry_mem::PhaseReport>| r.map_or(Json::Null, |r| Json::obj().with("peak_mapped", r.peak_mapped).with("peak_active", r.peak_active).with("retained_fraction", r.retained_fraction).with("huge_cache_hits_total", r.huge_cache_hits));
    let mib = |b: usize| b as f64 / 1048576.0;
    for (n, p) in [("train", &train_mem), ("eval", &eval_mem)] {
        if let Some(p) = p {
            flat.extend([(format!("mem.{n}.peak_mapped_mib"), mib(p.peak_mapped)), (format!("mem.{n}.peak_active_mib"), mib(p.peak_active))]);
        }
    }
    flat.push(("mem.peak_rss_mib".into(), foundry_mem::peak_rss().map_or(f64::NAN, mib)));
    summary = summary.with("memory", Json::obj().with("allocator", foundry_mem::ALLOCATOR_NAME).with("settings", foundry_mem::allocator_settings()).with("train_phase", phase(train_mem)).with("eval_phase", phase(eval_mem)));
    run.commit_bytes("metrics", "metrics.json", summary.to_pretty().as_bytes())?;
    run.commit_bytes("summary", "summary.tsv", flat.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect::<String>().as_bytes())?;
    let manifest = Json::obj()
        .with("schema_version", 2u32)
        .with("run_id", run.id())
        .with("experiment", cfg.to_json())
        .with("model", mc.to_json())
        .with("data", Json::obj().with("version", DECISIONS_VERSION))
        .with("environment", crate::environment())
        .with("artifacts", Json::Arr(run::read_artifacts(run.dir())?.iter().map(|a| Json::obj().with("role", &a.role).with("file", &a.file).with("sha256", &a.sha256).with("bytes", a.bytes)).collect()));
    run.commit_bytes("manifest", "manifest.json", manifest.to_pretty().as_bytes())?;
    run.transition(RunStatus::Succeeded, Json::obj().with("seconds", started.elapsed().as_secs_f64()))?;
    run.seal(run::key_from_env().as_deref())?;
    progress(&format!("done in {:.0}s (training {train_secs:.0}s), peak RSS {}", started.elapsed().as_secs_f64(), foundry_mem::peak_rss().map(human_bytes).unwrap_or_default()));
    Ok(DecisionOutcome { run_dir: run.dir().to_path_buf(), val_macro, test_macro })
}
