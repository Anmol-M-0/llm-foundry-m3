// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! End-to-end experiment pipeline: data -> tokenizer -> model -> training ->
//! evaluation -> System One calibration -> sealed run record.
//!
//! Calibration uses three disjoint splits (temperature, conformal sets,
//! abstention threshold) and reports on a fourth, locked test split that
//! influences nothing. Generation tasks are reported per split (`heldout`,
//! `seen`, `memorized`), so in-distribution recall is never presented as
//! generalisation.
//!
//! [`run_experiment`] is what `foundry train <config>` calls. Each phase is
//! logged to the run's append-only event log; every file it produces is
//! committed atomically with its SHA-256; memory is sampled from
//! fslabsallocator and returned to the OS between phases.

#![deny(missing_docs)]

pub mod config;
pub mod data;
pub mod decision;

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use foundry_core::config::Config as Cfg;
use foundry_core::json::Json;
use foundry_core::rng::Rng;
use foundry_core::run::{self, Run, RunStatus};
use foundry_core::{bail, Error, Result};
use foundry_data::synth::{self, Domain, S1Case};
use foundry_data::{Batch, TaskCase, TokenStream};
use foundry_mem::{human_bytes, release_unused, MemoryMeter};
use foundry_model::sample::{generate, SamplerConfig};
use foundry_model::{Model, ModelConfig};
use foundry_s1::{GateReport, Gatekeeper, Labelled, SystemOne};
use foundry_tokenizer::Tokenizer;

pub use config::ExperimentConfig;

/// Seed of the training-domain decision diagnostic.
pub const SEEN_DIAGNOSTIC_SEED: u64 = 21;

/// Progress callback: one human-readable line per event.
pub type Progress<'a> = &'a mut dyn FnMut(&str);

/// What an experiment produced.
#[derive(Debug, Clone)]
pub struct ExperimentOutcome {
    /// Run directory.
    pub run_dir: PathBuf,
    /// Trainable parameters.
    pub params: usize,
    /// Validation loss before training (random init).
    pub initial_val_loss: f64,
    /// Validation loss after training.
    pub final_val_loss: f64,
    /// Exact-match accuracy of generation tasks per `kind/split`.
    pub task_accuracy: Vec<(String, f64)>,
    /// System One test metrics after calibration.
    pub s1: foundry_s1::CalibrationReport,
    /// Training throughput.
    pub tokens_per_second: f64,
}

/// Everything needed for inference, loaded from a run directory.
pub struct LoadedModel {
    /// Model on a plain (non-autodiff) device.
    pub model: Model,
    /// Its tokenizer.
    pub tokenizer: Tokenizer,
    /// Architecture.
    pub config: ModelConfig,
    /// Fitted System One temperature.
    pub temperature: f64,
    /// Fitted prediction-set and abstention gate.
    pub gatekeeper: Option<Gatekeeper>,
    /// Device the model lives on.
    pub device: Device,
}

impl LoadedModel {
    /// System One evaluator configured with the run's calibration.
    pub fn system_one(&self) -> SystemOne<'_> {
        let mut s = SystemOne::new(&self.model, &self.tokenizer, self.device.clone());
        s.temperature = self.temperature;
        s.gatekeeper = self.gatekeeper.clone();
        s
    }
}

fn to_tensor_2d(ids: &[u32], rows: usize, cols: usize, device: &Device) -> Tensor<2, Int> {
    let v: Vec<i64> = ids.iter().map(|&i| i as i64).collect();
    Tensor::<1, Int>::from_ints(v.as_slice(), device).reshape([rows, cols])
}

fn batch_loss(model: &Model, b: &Batch, device: &Device) -> Tensor<1> {
    let x = to_tensor_2d(&b.inputs, b.batch, b.seq_len, device);
    let y: Vec<i64> = b.targets.iter().map(|&i| i as i64).collect();
    let y = Tensor::<1, Int>::from_ints(y.as_slice(), device);
    let logits = model.forward(x);
    let [bb, t, v] = logits.dims();
    CrossEntropyLossConfig::new().init(device).forward(logits.reshape([bb * t, v]), y)
}

fn scalar(t: Tensor<1>) -> f64 {
    t.into_scalar::<f32>() as f64
}

/// Mean validation loss over deterministic windows.
pub fn eval_loss(model: &Model, val: &TokenStream, batch: usize, seq_len: usize, max_batches: usize, device: &Device) -> Result<f64> {
    let batches = val.sequential_batches(batch, seq_len, max_batches)?;
    if batches.is_empty() {
        bail!("validation stream too short");
    }
    let mut total = 0.0;
    let mut n = 0.0;
    for b in &batches {
        let w = b.batch as f64;
        total += scalar(batch_loss(model, b, device)) * w;
        n += w;
    }
    Ok(total / n)
}

/// Greedy-decode each task prompt up to the newline and compare exactly.
/// Returns accuracy per `kind/split` and up to `keep` example transcripts.
pub fn eval_tasks(model: &Model, tok: &Tokenizer, tasks: &[TaskCase], max_new: usize, device: &Device, keep: usize) -> Result<(Vec<(String, f64, usize)>, Vec<Json>)> {
    let newline = b'\n' as u32;
    let mut by: Vec<(String, usize, usize)> = Vec::new();
    let mut examples = Vec::new();
    let mut rng = Rng::new(0);
    for t in tasks {
        let g = generate(model, &tok.encode(&t.prompt), max_new, &SamplerConfig::greedy(), &mut rng, |id| id == newline, device)?;
        let mut text = tok.decode(&g.tokens)?;
        if let Some(i) = text.find('\n') {
            text.truncate(i);
        }
        let ok = text == t.expected;
        let key = format!("{}/{}", t.kind, t.split);
        match by.iter_mut().find(|e| e.0 == key) {
            Some(e) => {
                e.1 += ok as usize;
                e.2 += 1;
            }
            None => by.push((key, ok as usize, 1)),
        }
        if examples.len() < keep && (t.split == "heldout" || examples.len() % 3 == 0) {
            examples.push(Json::obj().with("kind", &t.kind).with("split", &t.split).with("prompt", &t.prompt).with("expected", &t.expected).with("got", text).with("correct", ok));
        }
    }
    Ok((by.into_iter().map(|(k, c, n)| (k, c as f64 / n as f64, n)).collect(), examples))
}

/// Write the model architecture as Foundry config text.
pub fn model_config_text(c: &ModelConfig) -> String {
    format!(
        "# foundry model architecture\n[model]\nvocab_size = {}\nd_model = {}\nn_layers = {}\nn_heads = {}\nd_ff = {}\nmax_seq_len = {}\nrope_theta = {:?}\nnorm_eps = {:?}\ntie_embeddings = {}\n",
        c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.d_ff, c.max_seq_len, c.rope_theta, c.norm_eps, c.tie_embeddings
    )
}

fn calibration_text(t: f64, g: &Gatekeeper) -> String {
    format!("# foundry System One calibration (temperature: s1_temp; sets: s1_conf; abstention: s1_risk)\n[s1]\ntemperature = {t:?}\n{}", g.to_config_text())
}

/// Load a trained run for inference. Verifies the run (artifacts, manifest,
/// seal) first.
pub fn load_run(dir: &Path) -> Result<LoadedModel> {
    let problems = run::verify(dir)?;
    if !problems.is_empty() {
        bail!("run {} failed verification:\n  {}", dir.display(), problems.join("\n  "));
    }
    let tokenizer = Tokenizer::from_text(&std::fs::read_to_string(dir.join("tokenizer.txt"))?)?;
    let mc = Cfg::from_file(&dir.join("model.toml"))?;
    let vocab = mc.usize_or("model.vocab_size", 0)?;
    if vocab != tokenizer.vocab_size() {
        bail!("model vocab {vocab} != tokenizer vocab {}", tokenizer.vocab_size());
    }
    let config = ModelConfig::from_config(&mc, vocab)?;
    mc.finish()?;
    let device = Device::flex();
    let mut model = config.init(&device);
    let mut store = SafetensorsStore::from_file(dir.join("model.safetensors"));
    model.load_from(&mut store).map_err(|e| Error::new(format!("load weights: {e:?}")))?;
    let (temperature, gatekeeper) = match Cfg::from_file(&dir.join("s1.toml")) {
        Ok(c) => {
            let t = c.f64_or("s1.temperature", 1.0)?;
            let g = Gatekeeper::from_config(&c)?;
            c.finish()?;
            (t, Some(g))
        }
        Err(_) => (1.0, None),
    };
    Ok(LoadedModel { model, tokenizer, config, temperature, gatekeeper, device })
}

/// Run a whole experiment. `progress` receives one line per milestone.
pub fn run_experiment(cfg: &ExperimentConfig, progress: Progress<'_>) -> Result<ExperimentOutcome> {
    let mut run = Run::create(&cfg.runs_dir, &cfg.name)?;
    progress(&format!("run {} -> {}", run.id(), run.dir().display()));
    match run_inner(cfg, &mut run, progress) {
        Ok(out) => Ok(out),
        Err(e) => {
            let _ = run.transition(RunStatus::Failed, Json::obj().with("error", &e.message));
            let _ = run.seal(run::key_from_env().as_deref());
            Err(e)
        }
    }
}

fn kinds_json(r: &foundry_s1::CalibrationReport) -> String {
    r.by_kind.iter().map(|(k, a, _, c)| format!("{k} {:.1}% (majority {:.0}%)", a * 100.0, c * 100.0)).collect::<Vec<_>>().join(", ")
}

fn run_inner(cfg: &ExperimentConfig, run: &mut Run, progress: Progress<'_>) -> Result<ExperimentOutcome> {
    let mut meter = MemoryMeter::start();
    let started = Instant::now();
    run.transition(RunStatus::Running, Json::obj().with("config", cfg.to_json()))?;
    run.commit_bytes("config", "experiment.json", cfg.to_json().to_pretty().as_bytes())?;

    // ---- data
    let ds = data::load(&cfg.data)?;
    for w in &ds.warnings {
        progress(&format!("warning: {w}"));
        run.event("warning", Json::obj().with("message", w))?;
    }
    let audit = ds.audit();
    run.event("data_loaded", ds.to_json().with("audit", data::audit_json(&audit)))?;
    progress(&format!(
        "data: train {} B ({} lines, {} distinct), {} tasks, s1 splits {}/{}/{}/{} (temp/conf/risk/test)",
        ds.train.len(),
        audit.train_lines,
        audit.train_unique,
        ds.tasks.len(),
        ds.s1_temp.len(),
        ds.s1_conf.len(),
        ds.s1_risk.len(),
        ds.s1_test.len()
    ));
    let leaked: Vec<String> = audit
        .rows
        .iter()
        .filter(|r| r.in_train > 0 && !(r.name.ends_with("/seen") || r.name.ends_with("/memorized") || r.name.ends_with(":coin")))
        .map(|r| format!("{} {}/{}", r.name, r.in_train, r.cases))
        .collect();
    if leaked.is_empty() {
        progress("data: overlap audit clean (held-out groups share no exact text with training)");
    } else {
        progress(&format!("warning: held-out groups overlap training: {}", leaked.join(", ")));
        run.event("warning", Json::obj().with("message", format!("overlap: {}", leaked.join(", "))))?;
    }

    // ---- tokenizer
    let t0 = Instant::now();
    let tok = Tokenizer::train(&ds.train, cfg.tokenizer_merges);
    run.commit_bytes("tokenizer", "tokenizer.txt", tok.to_text().as_bytes())?;
    let train = TokenStream::new(tok.encode(&ds.train));
    let val = TokenStream::new(tok.encode(&ds.val));
    let bytes_per_token = ds.train.len() as f64 / train.len() as f64;
    run.event(
        "tokenizer_trained",
        Json::obj().with("vocab_size", tok.vocab_size()).with("train_tokens", train.len()).with("val_tokens", val.len()).with("bytes_per_token", bytes_per_token).with("ms", t0.elapsed().as_millis() as u64),
    )?;
    progress(&format!("tokenizer: vocab {}, {} train tokens ({bytes_per_token:.2} bytes/token)", tok.vocab_size(), train.len()));

    // ---- model
    let mc = ModelConfig::from_config(&Cfg::parse(&cfg.model.0)?, tok.vocab_size())?;
    if cfg.train.seq_len > mc.max_seq_len {
        bail!("train.seq_len ({}) exceeds model.max_seq_len ({})", cfg.train.seq_len, mc.max_seq_len);
    }
    let infer_dev = Device::flex();
    let train_dev = infer_dev.clone().autodiff();
    train_dev.seed(cfg.seed);
    let mut model = mc.init(&train_dev);
    let params = model.num_params();
    if params != mc.param_count() {
        bail!("parameter count mismatch: burn {params} vs analytic {}", mc.param_count());
    }
    run.commit_bytes("model-config", "model.toml", model_config_text(&mc).as_bytes())?;
    run.event("model_initialised", mc.to_json())?;
    progress(&format!(
        "model: {params} parameters (d_model {}, {} layers, {} heads, d_ff {}, ctx {})",
        mc.d_model, mc.n_layers, mc.n_heads, mc.d_ff, mc.max_seq_len
    ));

    let t = &cfg.train;
    let initial_val_loss = eval_loss(&model.valid(), &val, t.batch_size, t.seq_len, t.eval_batches, &infer_dev)?;
    run.event("eval", Json::obj().with("step", 0u32).with("val_loss", initial_val_loss))?;
    progress(&format!("step     0  val_loss {initial_val_loss:.4}  (uniform would be {:.4})", (tok.vocab_size() as f64).ln()));
    if t.decision_weight > 0.0 {
        progress(&format!("objective: LM + {} x listwise decision loss ({} training-domain cases per step)", t.decision_weight, t.decision_batch));
    } else {
        progress("objective: LM next-token loss only");
    }

    // ---- train
    let mut opt_cfg = AdamWConfig::new().with_weight_decay(t.weight_decay as f32);
    if t.grad_clip > 0.0 {
        opt_cfg = opt_cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(t.grad_clip as f32)));
    }
    let mut optim = opt_cfg.init();
    foundry_mem::start_phase();
    let mut rng = Rng::derive(cfg.seed, "batches");
    let mut drng = Rng::derive(cfg.seed, "decision-batches");
    let (mut window_loss, mut window_dec, mut window_n) = (0.0, 0.0, 0usize);
    let train_start = Instant::now();
    let mut last_val = initial_val_loss;
    let mut best_val = initial_val_loss;
    let mut curve = vec![Json::obj().with("step", 0u32).with("val_loss", initial_val_loss)];
    for step in 0..t.steps {
        let lr = cfg.lr_at(step);
        let b = train.sample_batch(&mut rng, t.batch_size, t.seq_len)?;
        let lm = batch_loss(&model, &b, &train_dev);
        let lv = scalar(lm.clone());
        let loss = if t.decision_weight > 0.0 {
            let cases: Vec<S1Case> = (0..t.decision_batch).map(|_| synth::s1_case(&mut drng, Domain::Train)).collect();
            let dl = foundry_s1::decision_loss(&model, &tok, &cases, &train_dev)?;
            window_dec += scalar(dl.clone());
            lm + dl.mul_scalar(t.decision_weight as f32)
        } else {
            lm
        };
        if !lv.is_finite() {
            bail!("loss became {lv} at step {step}; lower train.lr");
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(lr, model, grads);
        window_loss += lv;
        window_n += 1;

        let s = step + 1;
        if s % t.log_every == 0 || s == t.steps {
            let mem = meter.sample();
            let elapsed = train_start.elapsed().as_secs_f64();
            let tps = (s * t.batch_size * t.seq_len) as f64 / elapsed;
            let avg = window_loss / window_n as f64;
            let dec = window_dec / window_n as f64;
            run.event(
                "train_progress",
                Json::obj().with("step", s).with("loss", avg).with("decision_loss", dec).with("lr", lr).with("tokens_per_s", tps).with("mem_allocated", mem.allocated).with("mem_mapped", mem.mapped),
            )?;
            let dec_txt = if t.decision_weight > 0.0 { format!("  dec {dec:.4}") } else { String::new() };
            progress(&format!("step {s:>5}  loss {avg:.4}{dec_txt}  lr {lr:.2e}  {tps:>8.0} tok/s  mem {}", human_bytes(mem.allocated)));
            window_loss = 0.0;
            window_dec = 0.0;
            window_n = 0;
        }
        if s % t.eval_every == 0 || s == t.steps {
            last_val = eval_loss(&model.valid(), &val, t.batch_size, t.seq_len, t.eval_batches, &infer_dev)?;
            best_val = best_val.min(last_val);
            curve.push(Json::obj().with("step", s).with("val_loss", last_val));
            run.event("eval", Json::obj().with("step", s).with("val_loss", last_val))?;
            progress(&format!("step {s:>5}  val_loss {last_val:.4}  ppl {:.2}", last_val.exp()));
        }
    }
    let train_secs = train_start.elapsed().as_secs_f64();
    let tokens_per_second = (t.steps * t.batch_size * t.seq_len) as f64 / train_secs;
    let flops = mc.flops_per_token(t.seq_len) as f64 * 3.0 * tokens_per_second; // fwd + bwd ~ 3x fwd

    let train_mem = foundry_mem::phase_report();
    // ---- checkpoint
    let infer = model.valid();
    drop(model);
    drop(optim);
    let released = release_unused();
    run.event("phase_end", Json::obj().with("phase", "train").with("released_bytes", released))?;
    foundry_mem::start_phase();
    let tmp = run.dir().join(".model.safetensors.tmp");
    {
        let mut store = SafetensorsStore::from_file(&tmp).metadata("foundry_run", run.id());
        infer.save_into(&mut store).map_err(|e| Error::new(format!("save weights: {e:?}")))?;
    }
    let ck = run.commit_existing("checkpoint", &tmp, "model.safetensors")?;
    progress(&format!("checkpoint: model.safetensors {} {}", human_bytes(ck.bytes as usize), ck.sha256));

    // ---- generation tasks
    let (task_acc, examples) = eval_tasks(&infer, &tok, &ds.tasks, cfg.eval.max_new_tokens, &infer_dev, 12)?;
    for (k, a, n) in &task_acc {
        progress(&format!("task {k:<18} exact-match {:5.1}% ({n} cases)", a * 100.0));
    }
    run.event("tasks_evaluated", Json::obj().with("accuracy", Json::Obj(task_acc.iter().map(|(k, a, n)| (k.clone(), Json::obj().with("accuracy", *a).with("cases", *n))).collect())))?;

    // ---- System One: temperature (s1_temp) -> sets (s1_conf) -> abstention (s1_risk) -> test (s1_test)
    let s1_t0 = Instant::now();
    let e = &cfg.eval;
    let ll = |cases: &[S1Case]| foundry_s1::case_logliks(&infer, &tok, cases, &infer_dev, e.s1_batch);
    let temp_ll = ll(&ds.s1_temp)?;
    let temperature = foundry_s1::calibrate(&ds.s1_temp, &temp_ll);
    let conf_ll = ll(&ds.s1_conf)?;
    let risk_ll = ll(&ds.s1_risk)?;
    let gk = Gatekeeper::fit(&Labelled::new(&ds.s1_conf, &conf_ll, temperature), &Labelled::new(&ds.s1_risk, &risk_ll, temperature), e.s1_alpha, e.s1_risk, e.s1_delta)?;
    let test_ll = ll(&ds.s1_test)?;
    let raw = foundry_s1::report(&ds.s1_test, &test_ll, 1.0);
    let s1 = foundry_s1::report(&ds.s1_test, &test_ll, temperature);
    let gate = GateReport::new(&gk, &Labelled::new(&ds.s1_test, &test_ll, temperature));
    let reversed: Vec<S1Case> = ds.s1_test.iter().map(foundry_s1::reversed).collect();
    let rev_ll = ll(&reversed)?;
    let consistency = foundry_s1::order_consistency(&ds.s1_test, &test_ll, &rev_ll);
    let rev_acc = foundry_s1::report(&reversed, &rev_ll, temperature).accuracy;
    // Diagnostic only: fresh training-domain cases (same distribution as the
    // decision lines in the corpus; used for nothing else). Separates "cannot
    // do the format" from "does not generalise to held-out content".
    let seen_cases = synth::s1_cases(SEEN_DIAGNOSTIC_SEED, 600, Domain::Train);
    let seen_ll = ll(&seen_cases)?;
    let seen = foundry_s1::report(&seen_cases, &seen_ll, temperature);
    let s1_ms = s1_t0.elapsed().as_secs_f64() * 1e3;
    run.commit_bytes("s1-calibration", "s1.toml", calibration_text(temperature, &gk).as_bytes())?;
    run.event(
        "s1_calibrated",
        Json::obj()
            .with("raw", raw.to_json())
            .with("calibrated", s1.to_json())
            .with("gatekeeper", gk.to_json())
            .with("gate_test", gate.to_json())
            .with("order_consistency", consistency)
            .with("reversed_accuracy", rev_acc)
            .with("seen_domain_diagnostic", seen.to_json()),
    )?;
    progress(&format!(
        "s1 test (held-out): accuracy {:.1}%  ECE {:.3} -> {:.3}  NLL {:.3} -> {:.3}  T={temperature:.2}",
        s1.accuracy * 100.0, raw.ece, s1.ece, raw.nll, s1.nll
    ));
    progress(&format!("s1 by kind: {}", kinds_json(&s1)));
    progress(&format!("s1 diagnostic, training-domain cases: accuracy {:.1}% ({})", seen.accuracy * 100.0, kinds_json(&seen)));
    if let Some(err) = s1.true_p_error {
        progress(&format!("s1: coin |p(yes) - true p| = {err:.3}"));
    }
    progress(&format!("s1: same answer with options reversed {:.1}% (accuracy reversed {:.1}%)", consistency * 100.0, rev_acc * 100.0));
    for (task, n, cov, set, ans, err) in &gate.rows {
        let g = gk.for_task((task != "*").then_some(task.as_str()));
        progress(&format!(
            "s1 gate {task:<8} n {n:>4}  coverage {:5.1}% (target {:.0}%)  set {set:.2}  answered {:5.1}%  error among answered {:5.1}% (target <= {:.0}%, abstain below {:.3})",
            cov * 100.0,
            (1.0 - gk.alpha) * 100.0,
            ans * 100.0,
            err * 100.0,
            gk.risk * 100.0,
            g.abstain.threshold.min(1.0)
        ));
    }

    // ---- report + manifest
    let eval_mem = foundry_mem::phase_report();
    let phase_json = |r: Option<foundry_mem::PhaseReport>| match r {
        None => Json::Null,
        Some(r) => Json::obj()
            .with("peak_mapped", r.peak_mapped)
            .with("peak_active", r.peak_active)
            .with("internal_fragmentation", r.internal_fragmentation)
            .with("retained_fraction", r.retained_fraction)
            .with("segments_mapped_total", r.segments_mapped)
            .with("huge_cache_hits_total", r.huge_cache_hits),
    };
    let mem_peak = meter.peak();
    let summary = Json::obj()
        .with("run_id", run.id())
        .with("data_version", synth::DATA_VERSION)
        .with("params", params)
        .with("initial_val_loss", initial_val_loss)
        .with("final_val_loss", last_val)
        .with("best_val_loss", best_val)
        .with("final_val_ppl", last_val.exp())
        .with("train_seconds", train_secs)
        .with("tokens_per_second", tokens_per_second)
        .with("approx_train_flops_per_second", flops)
        .with("total_seconds", started.elapsed().as_secs_f64())
        .with("s1_eval_ms", s1_ms)
        .with("val_curve", Json::Arr(curve))
        .with("task_accuracy", Json::Obj(task_acc.iter().map(|(k, a, n)| (k.clone(), Json::obj().with("accuracy", *a).with("cases", *n))).collect()))
        .with("task_examples", Json::Arr(examples))
        .with("data_audit", data::audit_json(&audit))
        .with("s1_test_raw", raw.to_json())
        .with("s1_test_calibrated", s1.to_json())
        .with("s1_gatekeeper", gk.to_json())
        .with("s1_gate_test", gate.to_json())
        .with("s1_order_consistency", consistency)
        .with("s1_reversed_accuracy", rev_acc)
        .with("s1_seen_domain_diagnostic", seen.to_json())
        .with(
            "memory",
            Json::obj()
                .with("allocator", foundry_mem::ALLOCATOR_NAME)
                .with("peak_allocated", mem_peak.allocated)
                .with("peak_active", mem_peak.active)
                .with("peak_mapped", mem_peak.mapped)
                .with("peak_rss", foundry_mem::peak_rss().map(Json::from).unwrap_or(Json::Null))
                .with("samples", meter.samples())
                .with("settings", if foundry_mem::ALLOCATOR_NAME == "system" { Json::Null } else { Json::Str(foundry_mem::allocator_settings()) })
                .with("train_phase", phase_json(train_mem))
                .with("eval_phase", phase_json(eval_mem)),
        );
    run.commit_bytes("metrics", "metrics.json", summary.to_pretty().as_bytes())?;
    let mut flat: Vec<(String, f64)> = vec![
        ("final_val_loss".into(), last_val),
        ("tokens_per_second".into(), tokens_per_second),
        ("train_seconds".into(), train_secs),
        ("peak_rss_mib".into(), foundry_mem::peak_rss().map(|b| b as f64 / 1048576.0).unwrap_or(f64::NAN)),
        ("s1.accuracy".into(), s1.accuracy),
        ("s1.ece".into(), s1.ece),
        ("s1.nll".into(), s1.nll),
        ("s1.temperature".into(), temperature),
        ("s1.coin_true_p_error".into(), s1.true_p_error.unwrap_or(f64::NAN)),
        ("s1.order_consistency".into(), consistency),
    ];
    flat.extend(task_acc.iter().map(|(k, a, _)| (format!("task.{k}"), *a)));
    flat.extend(s1.by_kind.iter().map(|(k, a, _, _)| (format!("s1.acc.{k}"), *a)));
    flat.push(("s1_seen.accuracy".into(), seen.accuracy));
    flat.extend(seen.by_kind.iter().map(|(k, a, _, _)| (format!("s1_seen.acc.{k}"), *a)));
    for (task, _, cov, _, ans, err) in &gate.rows {
        flat.push((format!("gate.{task}.coverage"), *cov));
        flat.push((format!("gate.{task}.answered"), *ans));
        flat.push((format!("gate.{task}.error_answered"), *err));
    }
    let tsv: String = flat.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
    run.commit_bytes("summary", "summary.tsv", tsv.as_bytes())?;
    let manifest = Json::obj()
        .with("schema_version", 2u32)
        .with("run_id", run.id())
        .with("experiment", cfg.to_json())
        .with("model", mc.to_json())
        .with("data", ds.to_json().with("version", synth::DATA_VERSION))
        .with("environment", environment())
        .with("artifacts", Json::Arr(run::read_artifacts(run.dir())?.iter().map(|a| Json::obj().with("role", &a.role).with("file", &a.file).with("sha256", &a.sha256).with("bytes", a.bytes)).collect()));
    run.commit_bytes("manifest", "manifest.json", manifest.to_pretty().as_bytes())?;
    run.transition(RunStatus::Succeeded, Json::obj().with("final_val_loss", last_val).with("seconds", started.elapsed().as_secs_f64()))?;
    let key = run::key_from_env();
    run.seal(key.as_deref())?;
    progress(&format!(
        "done in {:.1}s; peak allocated {}, peak RSS {}; seal: {}",
        started.elapsed().as_secs_f64(),
        human_bytes(mem_peak.allocated),
        foundry_mem::peak_rss().map(human_bytes).unwrap_or_else(|| "n/a".into()),
        if key.is_some() { "HMAC (FOUNDRY_RUN_KEY)" } else { "unkeyed (set FOUNDRY_RUN_KEY to authenticate)" }
    ));

    Ok(ExperimentOutcome {
        run_dir: run.dir().to_path_buf(),
        params,
        initial_val_loss,
        final_val_loss: last_val,
        task_accuracy: task_acc.into_iter().map(|(k, a, _)| (k, a)).collect(),
        s1,
        tokens_per_second,
    })
}

fn first_line_with(path: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string())
}

fn environment() -> Json {
    Json::obj()
        .with("os", std::env::consts::OS)
        .with("arch", std::env::consts::ARCH)
        .with("cpus", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .with("cpu_model", first_line_with("/proc/cpuinfo", "model name").unwrap_or_else(|| "unknown".into()))
        .with("mem_total", first_line_with("/proc/meminfo", "MemTotal").unwrap_or_else(|| "unknown".into()))
        .with("kernel", std::fs::read_to_string("/proc/sys/kernel/osrelease").map(|s| s.trim().to_string()).unwrap_or_else(|_| "unknown".into()))
        .with("backend", "burn-flex (pure Rust CPU)")
        .with("burn", "0.22.1")
        .with("allocator", foundry_mem::ALLOCATOR_NAME)
        .with("foundry", env!("CARGO_PKG_VERSION"))
        .with(
            "build",
            Json::obj()
                .with("rustc", env!("FOUNDRY_RUSTC"))
                .with("profile", env!("FOUNDRY_BUILD_PROFILE"))
                .with("opt_level", env!("FOUNDRY_BUILD_OPT_LEVEL"))
                .with("debug", env!("FOUNDRY_BUILD_DEBUG"))
                .with("target", env!("FOUNDRY_BUILD_TARGET"))
                .with("git_commit", env!("FOUNDRY_GIT_COMMIT"))
                .with("git_tree", env!("FOUNDRY_GIT_TREE")),
        )
}
