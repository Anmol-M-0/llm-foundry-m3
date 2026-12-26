// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! System One: decisions over typed options from a small language model.
//!
//! # Decision representation (M2)
//!
//! A [`DecisionRequest`] is a state, a question and options, each option an
//! *identifier* plus a *description*. The model is shown the options with
//! positional identifiers and scores only the identifier it would answer:
//!
//! ```text
//! s1: 3 + 4 = 8 ? correct [A] no [B] yes ->   score " A", " B"
//! ```
//!
//! Every candidate is one letter plus an end-of-line marker, so candidates
//! have the same length and the comparison is free of the length bias of
//! summing log-probabilities of free-text options. Identifiers in the request
//! are the caller's own (`"A"`, `"yes"`, `"opt-17"`...): they are mapped to
//! positions on the way in and back on the way out. The result is the
//! selected identifier, or none when the gate abstains.
//!
//! All options of all questions go into one batched forward pass; nothing is
//! generated. Probabilities go through a fitted temperature ([`calibrate`]).
//!
//! # Calibration pipeline
//!
//! Each step uses its own split, and the final test split influences nothing:
//!
//! 1. temperature: fitted on `s1_temp` ([`calibrate`]);
//! 2. prediction sets: split-conformal quantiles fitted on `s1_conf`, per task
//!    (Mondrian) with a global fallback ([`Gatekeeper::fit`]);
//! 3. abstention: a confidence threshold per task fitted on `s1_risk` so that,
//!    with probability at least `1 - delta`, the error rate among answered
//!    cases is at most `risk` ([`fit_selective_threshold`]: Clopper-Pearson
//!    upper bounds, fixed-sequence testing over a fixed threshold grid);
//! 4. `s1_test`: reporting only.
//!
//! Typed questions ([`Question`]: `noul` / `choice` / `score`) are kept as a
//! convenience layer over the same representation.

#![deny(missing_docs)]

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use foundry_core::json::Json;
use foundry_core::{bail, Error, Result};
use foundry_data::synth::{decision_prompt, option_id, S1Case};
use foundry_model::Model;
use foundry_tokenizer::Tokenizer;

/// Most options a decision may have (one letter each).
pub const MAX_OPTIONS: usize = 26;

// ---------------------------------------------------------------------------
// Native decisions

/// One option: a caller-chosen identifier and what it means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionOption {
    /// Stable identifier returned when this option is selected.
    pub id: String,
    /// What the option stands for, in the model's vocabulary.
    pub description: String,
}

impl DecisionOption {
    /// New option.
    pub fn new(id: &str, description: &str) -> Self {
        Self { id: id.into(), description: description.into() }
    }
}

/// A decision: pick one option for `question` about `state`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionRequest {
    /// Evidence.
    pub state: String,
    /// What to decide.
    pub question: String,
    /// 2..=26 options.
    pub options: Vec<DecisionOption>,
    /// Task family used to pick per-task calibration (e.g. `correct`); the
    /// global calibration is used when absent or unknown.
    pub task: Option<String>,
}

impl DecisionRequest {
    /// Request with options given as `(id, description)` pairs.
    pub fn new(state: &str, question: &str, options: &[(&str, &str)]) -> Self {
        Self { state: state.into(), question: question.into(), options: options.iter().map(|(i, d)| DecisionOption::new(i, d)).collect(), task: None }
    }

    /// Set the task family.
    pub fn with_task(mut self, task: &str) -> Self {
        self.task = Some(task.into());
        self
    }

    fn validate(&self) -> Result<()> {
        if self.state.trim().is_empty() || self.state.contains('\n') {
            bail!("state must be non-empty single-line text");
        }
        if self.question.trim().is_empty() || self.question.contains('\n') {
            bail!("question must be non-empty single-line text");
        }
        let n = self.options.len();
        if !(2..=MAX_OPTIONS).contains(&n) {
            bail!("a decision needs 2..={MAX_OPTIONS} options, got {n}");
        }
        for (i, o) in self.options.iter().enumerate() {
            if o.id.trim().is_empty() || o.description.trim().is_empty() {
                bail!("options[{i}]: id and description must be non-empty");
            }
            for bad in ['\n', '[', ']'] {
                if o.description.contains(bad) || o.id.contains('\n') {
                    bail!("options[{i}]: description must be single-line text without '[' or ']'");
                }
            }
            if self.options[..i].iter().any(|p| p.id == o.id) {
                bail!("duplicate option id '{}'", o.id);
            }
            if self.options[..i].iter().any(|p| p.description == o.description) {
                bail!("duplicate option description '{}'", o.description);
            }
        }
        Ok(())
    }
}

/// Outcome of a decision.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionResult {
    /// The chosen identifier; `None` when the gate abstains.
    pub selected_id: Option<String>,
    /// Most probable identifier (even when abstaining).
    pub top_id: String,
    /// Probability of the top option.
    pub confidence: f64,
    /// `(id, probability)` in request order.
    pub probabilities: Vec<(String, f64)>,
    /// Identifiers the answer could still be at the conformal level, when a
    /// gate is configured.
    pub prediction_set: Option<Vec<String>>,
    /// The model declines to commit.
    pub abstain: bool,
    /// `auto` (answer, singleton set) or `review`.
    pub route: &'static str,
}

impl DecisionResult {
    /// What the external interface prints: the identifier, or `ABSTAIN`.
    pub fn answer_text(&self) -> &str {
        self.selected_id.as_deref().unwrap_or("ABSTAIN")
    }

    /// JSON form.
    pub fn to_json(&self) -> Json {
        let mut j = Json::obj()
            .with("selected_id", self.selected_id.clone().map(Json::Str).unwrap_or(Json::Null))
            .with("top_id", &self.top_id)
            .with("confidence", round4(self.confidence))
            .with("probabilities", Json::Obj(self.probabilities.iter().map(|(k, v)| (k.clone(), Json::Num(round4(*v)))).collect()))
            .with("abstain", self.abstain)
            .with("route", self.route);
        if let Some(s) = &self.prediction_set {
            j = j.with("prediction_set", s.clone());
        }
        j
    }
}

// ---------------------------------------------------------------------------
// Typed questions (convenience layer)

/// Question type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuestionKind {
    /// Yes/no.
    Noul,
    /// One of these options.
    Choice(Vec<String>),
    /// Ordered levels, lowest first.
    Score(Vec<String>),
}

/// One named typed question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    /// Key in the response.
    pub name: String,
    /// What to decide, in the vocabulary the model was trained on.
    pub instructions: String,
    /// Type and options.
    pub kind: QuestionKind,
    /// Task family for per-task calibration.
    pub task: Option<String>,
}

impl Question {
    /// Yes/no question.
    pub fn noul(name: &str, instructions: &str) -> Self {
        Self { name: name.into(), instructions: instructions.into(), kind: QuestionKind::Noul, task: None }
    }
    /// Choice question.
    pub fn choice(name: &str, instructions: &str, options: &[&str]) -> Self {
        Self { name: name.into(), instructions: instructions.into(), kind: QuestionKind::Choice(options.iter().map(|s| s.to_string()).collect()), task: None }
    }
    /// Score question.
    pub fn score(name: &str, instructions: &str, levels: &[&str]) -> Self {
        Self { name: name.into(), instructions: instructions.into(), kind: QuestionKind::Score(levels.iter().map(|s| s.to_string()).collect()), task: None }
    }
    /// Set the task family.
    pub fn with_task(mut self, task: &str) -> Self {
        self.task = Some(task.into());
        self
    }

    fn options(&self) -> Vec<String> {
        match &self.kind {
            QuestionKind::Noul => vec!["yes".into(), "no".into()],
            QuestionKind::Choice(o) | QuestionKind::Score(o) => o.clone(),
        }
    }

    fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            bail!("question name must not be empty");
        }
        if self.instructions.trim().is_empty() {
            bail!("questions.{}.instructions must not be empty", self.name);
        }
        let opts = self.options();
        let (lo, hi, what) = match self.kind {
            QuestionKind::Noul => (2, 2, "options"),
            QuestionKind::Choice(_) => (2, MAX_OPTIONS, "options"),
            QuestionKind::Score(_) => (2, 10, "levels"),
        };
        if opts.len() < lo || opts.len() > hi {
            bail!("questions.{}: needs {lo}..={hi} {what}, got {}", self.name, opts.len());
        }
        for (i, o) in opts.iter().enumerate() {
            if o.trim().is_empty() || o.contains('\n') {
                bail!("questions.{}.{what}[{i}] must be non-empty single-line text", self.name);
            }
            if opts[..i].contains(o) {
                bail!("questions.{}.{what}: duplicate '{o}'", self.name);
            }
        }
        Ok(())
    }

    fn to_request(&self, state: &str) -> DecisionRequest {
        let opts = self.options();
        DecisionRequest {
            state: state.into(),
            question: self.instructions.clone(),
            options: opts.iter().map(|o| DecisionOption::new(o, o)).collect(),
            task: self.task.clone(),
        }
    }
}

/// Decision thresholds of the typed layer (defaults follow the jev-code tool contract).
#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds {
    /// Choice/score: top probability needed for `auto`.
    pub auto_accept: f64,
    /// Choice: gap between best and second needed for `auto`.
    pub min_margin: f64,
    /// Noul: `p_yes >= yes_at` is `yes`, `p_yes <= 1 - yes_at` is `no`.
    pub yes_at: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self { auto_accept: 0.85, min_margin: 0.5, yes_at: 0.85 }
    }
}

/// A typed answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// Noul result.
    Noul {
        /// Probability the statement is true.
        p_yes: f64,
        /// `yes`, `no` or `uncertain`.
        verdict: &'static str,
    },
    /// Choice result.
    Choice {
        /// Most probable option.
        label: String,
        /// `(option, probability)` in request order.
        probabilities: Vec<(String, f64)>,
        /// Best minus second-best probability.
        margin: f64,
        /// 1 - normalised entropy.
        confidence: f64,
        /// `auto` or `review`.
        decision: &'static str,
    },
    /// Score result.
    Score {
        /// Expected level position, 0 (lowest) to 1 (highest).
        score: f64,
        /// Level nearest to the score.
        level: String,
        /// `(level, probability)` lowest first.
        distribution: Vec<(String, f64)>,
        /// 1 - normalised entropy.
        confidence: f64,
        /// `auto` or `review`.
        decision: &'static str,
    },
}

impl Answer {
    /// Probability vector in option order.
    pub fn probs(&self) -> Vec<f64> {
        match self {
            Answer::Noul { p_yes, .. } => vec![*p_yes, 1.0 - p_yes],
            Answer::Choice { probabilities: p, .. } | Answer::Score { distribution: p, .. } => p.iter().map(|(_, v)| *v).collect(),
        }
    }

    /// JSON form.
    pub fn to_json(&self) -> Json {
        let dist = |p: &[(String, f64)]| Json::Obj(p.iter().map(|(k, v)| (k.clone(), Json::Num(round4(*v)))).collect());
        match self {
            Answer::Noul { p_yes, verdict } => Json::obj().with("type", "noul").with("noul", round4(*p_yes)).with("verdict", *verdict),
            Answer::Choice { label, probabilities, margin, confidence, decision } => Json::obj()
                .with("type", "choice")
                .with("label", label)
                .with("probabilities", dist(probabilities))
                .with("margin", round4(*margin))
                .with("confidence", round4(*confidence))
                .with("decision", *decision),
            Answer::Score { score, level, distribution, confidence, decision } => Json::obj()
                .with("type", "score")
                .with("score", round4(*score))
                .with("level", level)
                .with("distribution", dist(distribution))
                .with("confidence", round4(*confidence))
                .with("decision", *decision),
        }
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

// ---------------------------------------------------------------------------
// Statistics: Clopper-Pearson bounds and the selective-risk threshold

fn ln_choose(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (0..k).map(|i| ((n - i) as f64).ln() - ((i + 1) as f64).ln()).sum()
}

/// P(X <= k) for X ~ Binomial(n, p).
pub fn binom_cdf(k: usize, n: usize, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let (lp, lq) = (p.ln(), (1.0 - p).ln());
    let terms: Vec<f64> = (0..=k).map(|i| ln_choose(n, i) + i as f64 * lp + (n - i) as f64 * lq).collect();
    let m = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (m + terms.iter().map(|t| (t - m).exp()).sum::<f64>().ln()).exp().min(1.0)
}

/// One-sided Clopper-Pearson upper confidence bound on a binomial rate:
/// with probability at least `1 - delta`, the true rate is at most this,
/// having seen `k` events in `n` trials.
pub fn clopper_pearson_upper(k: usize, n: usize, delta: f64) -> f64 {
    if n == 0 || k >= n {
        return 1.0;
    }
    let (mut lo, mut hi) = (k as f64 / n as f64, 1.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if binom_cdf(k, n, mid) > delta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// A fitted abstention threshold and the evidence for it.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectiveThreshold {
    /// Answer only when the top probability is at least this
    /// (`> 1` means always abstain).
    pub threshold: f64,
    /// Calibration cases answered at the threshold.
    pub answered: usize,
    /// Errors among them.
    pub errors: usize,
    /// Upper confidence bound on the selective error at the threshold.
    pub risk_ucb: f64,
}

/// Fewest answered calibration cases at which a threshold is tested.
pub const MIN_ANSWERED: usize = 30;

/// Value meaning "never answer".
pub const ALWAYS_ABSTAIN: f64 = 1.0 + 1e-9;

/// Fit an abstention threshold on `(top probability, top is correct)` pairs
/// so that the error rate among answered inputs is at most `risk` with
/// probability at least `1 - delta`.
///
/// Thresholds come from a fixed grid (1.000, 0.995, ..., 0.000), tested from
/// the strictest down. Thresholds that answer fewer than
/// [`MIN_ANSWERED`] calibration cases are skipped (which ones are skipped
/// depends only on the confidence scores, never on the labels). At each
/// remaining one the Clopper-Pearson upper bound of the selective error must
/// be `<= risk`; testing stops at the first failure (fixed-sequence testing,
/// so no multiplicity correction is needed). If none passes, the result is
/// [`ALWAYS_ABSTAIN`].
///
/// The guarantee is the usual one for selective classifiers (Geifman and
/// El-Yaniv, 2017): it holds for inputs exchangeable with the risk split, and
/// it is about the error among answered inputs, not about any single answer.
pub fn fit_selective_threshold(tops: &[(f64, bool)], risk: f64, delta: f64) -> SelectiveThreshold {
    let mut best = SelectiveThreshold { threshold: ALWAYS_ABSTAIN, answered: 0, errors: 0, risk_ucb: 0.0 };
    for j in 0..=200 {
        let lambda = 1.0 - j as f64 * 0.005;
        let answered: Vec<&(f64, bool)> = tops.iter().filter(|(p, _)| *p >= lambda - 1e-12).collect();
        let n = answered.len();
        if n < MIN_ANSWERED {
            continue;
        }
        let k = answered.iter().filter(|(_, ok)| !ok).count();
        let ucb = clopper_pearson_upper(k, n, delta);
        if ucb > risk {
            break;
        }
        best = SelectiveThreshold { threshold: lambda, answered: n, errors: k, risk_ucb: ucb };
    }
    best
}

// ---------------------------------------------------------------------------
// Conformal sets + abstention, per task

/// Calibration of one task (or the global fallback).
#[derive(Debug, Clone, PartialEq)]
pub struct TaskGate {
    /// Task family (`*` for the global fallback).
    pub task: String,
    /// Conformal quantile: an option is in the set when `1 - p <= qhat`.
    pub qhat: f64,
    /// Calibration cases behind `qhat`.
    pub conf_cases: usize,
    /// Abstention threshold and its evidence.
    pub abstain: SelectiveThreshold,
}

/// Prediction sets and abstention, fitted on two disjoint labelled splits.
#[derive(Debug, Clone, PartialEq)]
pub struct Gatekeeper {
    /// Miscoverage level of the sets (0.10 = sets cover the true answer on
    /// at least 90% of exchangeable inputs, per task).
    pub alpha: f64,
    /// Target error among answered inputs.
    pub risk: f64,
    /// Failure probability of the risk bound.
    pub delta: f64,
    /// Global fallback.
    pub global: TaskGate,
    /// Per-task gates.
    pub tasks: Vec<TaskGate>,
}

/// Tasks with fewer calibration cases than this use the global gate.
pub const MIN_TASK_CASES: usize = 50;

/// Gate fields attached to one answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    /// Options (by index) the answer could still be.
    pub prediction_set: Vec<usize>,
    /// The model declines to commit.
    pub abstain: bool,
    /// `auto` or `review`.
    pub route: &'static str,
}

fn conformal_qhat(scores: &mut [f64], alpha: f64) -> f64 {
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let rank = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    if rank > n {
        1.0
    } else {
        scores[rank - 1]
    }
}

fn top_index(p: &[f64]) -> usize {
    (0..p.len()).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap()
}

/// Calibrated probabilities plus labels of one split.
pub struct Labelled<'a> {
    /// Task of each case.
    pub tasks: Vec<&'a str>,
    /// Probabilities (temperature applied).
    pub probs: Vec<Vec<f64>>,
    /// True answer index.
    pub answers: Vec<usize>,
}

impl<'a> Labelled<'a> {
    /// From cases and their option log-likelihoods at temperature `t`.
    pub fn new(cases: &'a [S1Case], ll: &[Vec<f64>], t: f64) -> Self {
        Self { tasks: cases.iter().map(|c| c.kind.as_str()).collect(), probs: ll.iter().map(|l| softmax_t(l, t)).collect(), answers: cases.iter().map(|c| c.answer).collect() }
    }
}

impl Gatekeeper {
    /// Fit conformal quantiles on `conf` and abstention thresholds on `risk_split`.
    pub fn fit(conf: &Labelled<'_>, risk_split: &Labelled<'_>, alpha: f64, risk: f64, delta: f64) -> Result<Self> {
        if conf.probs.is_empty() || risk_split.probs.is_empty() {
            bail!("gate fitting needs non-empty conformal and risk splits");
        }
        for (a, b) in [(alpha, "alpha"), (risk, "risk"), (delta, "delta")] {
            if !(a > 0.0 && a < 1.0) {
                bail!("{b} must be in (0, 1)");
            }
        }
        let fit_one = |task: Option<&str>| -> Option<TaskGate> {
            let pick = |t: &str| task.is_none_or(|k| k == t);
            let mut scores: Vec<f64> = (0..conf.probs.len()).filter(|&i| pick(conf.tasks[i])).map(|i| 1.0 - conf.probs[i][conf.answers[i]]).collect();
            let tops: Vec<(f64, bool)> = (0..risk_split.probs.len())
                .filter(|&i| pick(risk_split.tasks[i]))
                .map(|i| {
                    let p = &risk_split.probs[i];
                    let t = top_index(p);
                    (p[t], t == risk_split.answers[i])
                })
                .collect();
            if scores.len() < MIN_TASK_CASES || tops.len() < MIN_TASK_CASES {
                return None;
            }
            let n = scores.len();
            Some(TaskGate { task: task.unwrap_or("*").into(), qhat: conformal_qhat(&mut scores, alpha), conf_cases: n, abstain: fit_selective_threshold(&tops, risk, delta) })
        };
        let global = fit_one(None).ok_or_else(|| Error::new(format!("gate fitting needs at least {MIN_TASK_CASES} cases per split")))?;
        let mut names: Vec<&str> = conf.tasks.clone();
        names.sort();
        names.dedup();
        let tasks = names.into_iter().filter_map(|t| fit_one(Some(t))).collect();
        Ok(Self { alpha, risk, delta, global, tasks })
    }

    /// The gate used for `task`.
    pub fn for_task(&self, task: Option<&str>) -> &TaskGate {
        task.and_then(|t| self.tasks.iter().find(|g| g.task == t)).unwrap_or(&self.global)
    }

    /// Gate one probability vector.
    pub fn gate(&self, task: Option<&str>, p: &[f64]) -> Gate {
        let g = self.for_task(task);
        let prediction_set: Vec<usize> = (0..p.len()).filter(|&i| 1.0 - p[i] <= g.qhat + 1e-12).collect();
        let abstain = p[top_index(p)] < g.abstain.threshold;
        let route = if !abstain && prediction_set.len() == 1 { "auto" } else { "review" };
        Gate { prediction_set, abstain, route }
    }

    /// Calibration file text (`[s1]` section, see [`Gatekeeper::from_config`]).
    pub fn to_config_text(&self) -> String {
        let list = |f: &dyn Fn(&TaskGate) -> String| self.tasks.iter().map(f).collect::<Vec<_>>().join(", ");
        format!(
            "alpha = {:?}\nrisk = {:?}\ndelta = {:?}\nqhat = {:?}\nabstain_below = {:?}\ntasks = [{}]\ntask_qhat = [{}]\ntask_abstain_below = [{}]\n",
            self.alpha,
            self.risk,
            self.delta,
            self.global.qhat,
            self.global.abstain.threshold,
            list(&|g| format!("\"{}\"", g.task)),
            list(&|g| format!("{:?}", g.qhat)),
            list(&|g| format!("{:?}", g.abstain.threshold)),
        )
    }

    /// Read the `[s1]` keys written by [`Gatekeeper::to_config_text`].
    pub fn from_config(c: &foundry_core::config::Config) -> Result<Self> {
        let tg = |task: &str, qhat: f64, thr: f64| TaskGate { task: task.into(), qhat, conf_cases: 0, abstain: SelectiveThreshold { threshold: thr, answered: 0, errors: 0, risk_ucb: f64::NAN } };
        let names = c.strs_or("s1.tasks", &[])?;
        let q = c.f64s_or("s1.task_qhat", &[])?;
        let a = c.f64s_or("s1.task_abstain_below", &[])?;
        if names.len() != q.len() || names.len() != a.len() {
            bail!("s1.tasks, s1.task_qhat and s1.task_abstain_below must have the same length");
        }
        Ok(Self {
            alpha: c.f64_or("s1.alpha", 0.1)?,
            risk: c.f64_or("s1.risk", 0.1)?,
            delta: c.f64_or("s1.delta", 0.1)?,
            global: tg("*", c.f64_or("s1.qhat", 1.0)?, c.f64_or("s1.abstain_below", ALWAYS_ABSTAIN)?),
            tasks: names.iter().zip(q.iter().zip(&a)).map(|(n, (q, a))| tg(n, *q, *a)).collect(),
        })
    }

    /// JSON form.
    pub fn to_json(&self) -> Json {
        let g = |t: &TaskGate| {
            Json::obj()
                .with("qhat", round4(t.qhat))
                .with("conf_cases", t.conf_cases)
                .with("abstain_below", round4(t.abstain.threshold))
                .with("risk_answered", t.abstain.answered)
                .with("risk_errors", t.abstain.errors)
                .with("risk_ucb", round4(t.abstain.risk_ucb))
        };
        Json::obj()
            .with("alpha", self.alpha)
            .with("risk", self.risk)
            .with("delta", self.delta)
            .with("global", g(&self.global))
            .with("tasks", Json::Obj(self.tasks.iter().map(|t| (t.task.clone(), g(t))).collect()))
    }
}

// ---------------------------------------------------------------------------
// Scoring

/// The candidate continuation scored for option index `i`: ` <ID>\n`.
pub fn candidate(i: usize) -> String {
    format!(" {}\n", option_id(i))
}

/// Split `prompt + continuation` into (context, scored) tokens the way the
/// tokenizer splits the whole line during training: the scored part starts
/// where the joint encoding stops agreeing with the prompt's encoding.
pub fn scoring_row(tok: &Tokenizer, prompt: &str, continuation: &str) -> Result<(Vec<u32>, Vec<u32>)> {
    let full = tok.encode(&format!("{prompt}{continuation}"));
    let p = tok.encode(prompt);
    let k = p.iter().zip(&full).take_while(|(a, b)| a == b).count().min(full.len() - 1);
    if k == 0 {
        bail!("prompt is empty after tokenisation");
    }
    Ok((full[..k].to_vec(), full[k..].to_vec()))
}

fn rows_tensors(rows: &[(Vec<u32>, Vec<u32>)], max_seq: usize, device: &Device) -> Result<(Tensor<2, Int>, Tensor<3, Int>, Tensor<2>)> {
    let len = rows.iter().map(|(p, o)| p.len() + o.len()).max().unwrap() - 1;
    if len + 1 > max_seq {
        bail!("prompt plus option is {} tokens; the model's context is {max_seq}", len + 1);
    }
    let r = rows.len();
    let mut input = vec![0i64; r * len];
    let mut target = vec![0i64; r * len];
    let mut mask = vec![0f32; r * len];
    for (i, (p, o)) in rows.iter().enumerate() {
        if p.is_empty() || o.is_empty() {
            bail!("empty prompt or option");
        }
        let seq: Vec<u32> = p.iter().chain(o.iter()).copied().collect();
        for j in 0..seq.len() - 1 {
            input[i * len + j] = seq[j] as i64;
            target[i * len + j] = seq[j + 1] as i64;
            if j + 1 >= p.len() {
                mask[i * len + j] = 1.0;
            }
        }
    }
    let x = Tensor::<1, Int>::from_ints(input.as_slice(), device).reshape([r, len]);
    let tgt = Tensor::<1, Int>::from_ints(target.as_slice(), device).reshape([r, len, 1]);
    let m = Tensor::<1>::from_floats(mask.as_slice(), device).reshape([r, len]);
    Ok((x, tgt, m))
}

/// Per-row sum of the scored tokens' log-probabilities, as a tensor (works on
/// an autodiff device, for training).
pub fn option_loglik_tensor(model: &Model, rows: &[(Vec<u32>, Vec<u32>)], device: &Device) -> Result<Tensor<1>> {
    if rows.is_empty() {
        bail!("no rows to score");
    }
    let (x, tgt, m) = rows_tensors(rows, model.max_seq_len(), device)?;
    let [r, len] = m.dims();
    let logp = log_softmax(model.forward(x), 2).gather(2, tgt).reshape([r, len]);
    Ok((logp * m).sum_dim(1).reshape([r]))
}

/// Per-row sum of the scored tokens' log-probabilities, all rows in one
/// padded forward pass.
pub fn option_loglik(model: &Model, rows: &[(Vec<u32>, Vec<u32>)], device: &Device) -> Result<Vec<f64>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let ll: Vec<f32> = option_loglik_tensor(model, rows, device)?.into_data().try_into_vec().map_err(|e| Error::new(format!("read scores: {e:?}")))?;
    Ok(ll.into_iter().map(|v| v as f64).collect())
}

fn case_rows(tok: &Tokenizer, state: &str, question: &str, options: &[String]) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
    let p = decision_prompt(state, question, options);
    (0..options.len()).map(|i| scoring_row(tok, &p, &candidate(i))).collect()
}

/// Listwise decision loss: mean cross-entropy of the true identifier among
/// each case's candidate identifiers (the same scores inference uses).
pub fn decision_loss(model: &Model, tok: &Tokenizer, cases: &[S1Case], device: &Device) -> Result<Tensor<1>> {
    if cases.is_empty() {
        bail!("decision loss needs cases");
    }
    let mut rows = Vec::new();
    let mut spans = Vec::new();
    for c in cases {
        spans.push((rows.len(), c.options.len(), c.answer));
        rows.extend(case_rows(tok, &c.state, &c.question, &c.options)?);
    }
    let ll = option_loglik_tensor(model, &rows, device)?;
    let picked: Vec<Tensor<1>> = spans.iter().map(|&(s, n, a)| log_softmax(ll.clone().slice([s..s + n]), 0).slice([a..a + 1])).collect();
    Ok(Tensor::cat(picked, 0).mean().neg())
}

/// Raw option log-likelihoods for labelled cases, `batch` cases per forward.
pub fn case_logliks(model: &Model, tok: &Tokenizer, cases: &[S1Case], device: &Device, batch: usize) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(cases.len());
    for chunk in cases.chunks(batch.max(1)) {
        let mut rows = Vec::new();
        for c in chunk {
            rows.extend(case_rows(tok, &c.state, &c.question, &c.options)?);
        }
        let ll = option_loglik(model, &rows, device)?;
        let mut at = 0;
        for c in chunk {
            out.push(ll[at..at + c.options.len()].to_vec());
            at += c.options.len();
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Evaluator

/// Response to a batch of typed questions.
#[derive(Debug, Clone)]
pub struct Response {
    /// `(question name, answer)` in request order.
    pub answers: Vec<(String, Answer)>,
    /// Gate results, when a gatekeeper is configured.
    pub decisions: Vec<DecisionResult>,
    /// Rows in the batched forward pass.
    pub rows: usize,
    /// Tokens processed.
    pub tokens: usize,
    /// Wall time.
    pub latency_ms: f64,
}

impl Response {
    /// JSON form.
    pub fn to_json(&self) -> Json {
        let answers = self
            .answers
            .iter()
            .zip(&self.decisions)
            .map(|((k, a), d)| {
                let mut j = a.to_json();
                if let Json::Obj(f) = &mut j {
                    if let Some(s) = &d.prediction_set {
                        f.push(("prediction_set".into(), s.clone().into()));
                    }
                    f.push(("abstain".into(), d.abstain.into()));
                    f.push(("route".into(), d.route.into()));
                }
                (k.clone(), j)
            })
            .collect();
        Json::obj()
            .with("answers", Json::Obj(answers))
            .with("usage", Json::obj().with("rows", self.rows).with("tokens", self.tokens))
            .with("latency_ms", round4(self.latency_ms))
    }
}

/// The System One evaluator: a trained model, its tokenizer and calibration.
pub struct SystemOne<'a> {
    /// Model (inference copy).
    pub model: &'a Model,
    /// Tokenizer it was trained with.
    pub tokenizer: &'a Tokenizer,
    /// Device holding the model.
    pub device: Device,
    /// Calibration temperature (1.0 = raw likelihoods).
    pub temperature: f64,
    /// Typed-layer thresholds.
    pub thresholds: Thresholds,
    /// Optional prediction-set and abstention gate.
    pub gatekeeper: Option<Gatekeeper>,
    /// Score each request under this many cyclic rotations of its options
    /// and average (1 = as given). Reduces position bias.
    pub permutations: usize,
}

impl<'a> SystemOne<'a> {
    /// Evaluator with temperature 1, no gate, one permutation.
    pub fn new(model: &'a Model, tokenizer: &'a Tokenizer, device: Device) -> Self {
        Self { model, tokenizer, device, temperature: 1.0, thresholds: Thresholds::default(), gatekeeper: None, permutations: 1 }
    }

    /// Decide several requests in one batched forward pass.
    pub fn decide_all(&self, reqs: &[DecisionRequest]) -> Result<(Vec<DecisionResult>, usize, usize)> {
        if reqs.is_empty() {
            bail!("at least one decision is required");
        }
        let mut rows = Vec::new();
        let mut plan = Vec::new(); // (request, rotation, first row)
        for (ri, r) in reqs.iter().enumerate() {
            r.validate()?;
            let n = r.options.len();
            for rot in 0..self.permutations.clamp(1, n) {
                let shown: Vec<String> = (0..n).map(|i| r.options[(i + rot) % n].description.clone()).collect();
                plan.push((ri, rot, rows.len()));
                rows.extend(case_rows(self.tokenizer, &r.state, &r.question, &shown)?);
            }
        }
        let tokens = rows.iter().map(|(p, o)| p.len() + o.len()).sum();
        let ll = option_loglik(self.model, &rows, &self.device)?;
        let mut acc: Vec<Vec<f64>> = reqs.iter().map(|r| vec![0.0; r.options.len()]).collect();
        let mut count = vec![0usize; reqs.len()];
        for &(ri, rot, at) in &plan {
            let n = reqs[ri].options.len();
            let p = softmax_t(&ll[at..at + n], self.temperature);
            for (i, v) in p.iter().enumerate() {
                acc[ri][(i + rot) % n] += v;
            }
            count[ri] += 1;
        }
        let out = reqs
            .iter()
            .zip(acc)
            .zip(count)
            .map(|((r, a), c)| {
                let p: Vec<f64> = a.iter().map(|v| v / c as f64).collect();
                self.result(r, &p)
            })
            .collect();
        Ok((out, rows.len(), tokens))
    }

    /// Decide one request.
    pub fn decide(&self, req: &DecisionRequest) -> Result<DecisionResult> {
        Ok(self.decide_all(std::slice::from_ref(req))?.0.remove(0))
    }

    fn result(&self, r: &DecisionRequest, p: &[f64]) -> DecisionResult {
        let top = top_index(p);
        let (prediction_set, abstain, route) = match &self.gatekeeper {
            Some(g) => {
                let gate = g.gate(r.task.as_deref(), p);
                (Some(gate.prediction_set.iter().map(|&i| r.options[i].id.clone()).collect()), gate.abstain, gate.route)
            }
            None => (None, false, "review"),
        };
        DecisionResult {
            selected_id: (!abstain).then(|| r.options[top].id.clone()),
            top_id: r.options[top].id.clone(),
            confidence: p[top],
            probabilities: r.options.iter().map(|o| o.id.clone()).zip(p.iter().copied()).collect(),
            prediction_set,
            abstain,
            route,
        }
    }

    /// Answer typed questions about `state` in one batched forward pass.
    pub fn evaluate(&self, state: &str, questions: &[Question]) -> Result<Response> {
        if questions.is_empty() {
            bail!("at least one question is required");
        }
        for (i, q) in questions.iter().enumerate() {
            q.validate()?;
            if questions[..i].iter().any(|p| p.name == q.name) {
                bail!("duplicate question name '{}'", q.name);
            }
        }
        let start = Instant::now();
        let reqs: Vec<DecisionRequest> = questions.iter().map(|q| q.to_request(state)).collect();
        let (decisions, rows, tokens) = self.decide_all(&reqs)?;
        let answers = questions.iter().zip(&decisions).map(|(q, d)| (q.name.clone(), self.answer(q, &d.probabilities.iter().map(|(_, v)| *v).collect::<Vec<_>>()))).collect();
        Ok(Response { answers, decisions, rows, tokens, latency_ms: start.elapsed().as_secs_f64() * 1e3 })
    }

    fn answer(&self, q: &Question, p: &[f64]) -> Answer {
        let t = &self.thresholds;
        let opts = q.options();
        let conf = confidence(p);
        match &q.kind {
            QuestionKind::Noul => {
                let verdict = if p[0] >= t.yes_at { "yes" } else if p[0] <= 1.0 - t.yes_at { "no" } else { "uncertain" };
                Answer::Noul { p_yes: p[0], verdict }
            }
            QuestionKind::Choice(_) => {
                let mut order: Vec<usize> = (0..p.len()).collect();
                order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
                let margin = p[order[0]] - p[order[1]];
                let decision = if p[order[0]] >= t.auto_accept && margin >= t.min_margin { "auto" } else { "review" };
                Answer::Choice { label: opts[order[0]].clone(), probabilities: opts.iter().cloned().zip(p.iter().copied()).collect(), margin, confidence: conf, decision }
            }
            QuestionKind::Score(_) => {
                let k = (p.len() - 1) as f64;
                let score: f64 = p.iter().enumerate().map(|(i, v)| v * i as f64 / k).sum();
                let level = opts[(score * k).round() as usize].clone();
                let top = p.iter().cloned().fold(0.0, f64::max);
                Answer::Score { score, level, distribution: opts.iter().cloned().zip(p.iter().copied()).collect(), confidence: conf, decision: if top >= t.auto_accept { "auto" } else { "review" } }
            }
        }
    }
}

fn confidence(p: &[f64]) -> f64 {
    if p.len() < 2 {
        return 1.0;
    }
    let h: f64 = p.iter().filter(|v| **v > 0.0).map(|v| -v * v.ln()).sum();
    (1.0 - h / (p.len() as f64).ln()).clamp(0.0, 1.0)
}

/// Softmax of `logits / t`.
pub fn softmax_t(logits: &[f64], t: f64) -> Vec<f64> {
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits.iter().map(|l| ((l - m) / t).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

// ---------------------------------------------------------------------------
// Reports

/// Calibration and accuracy report over labelled cases.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// Temperature used.
    pub temperature: f64,
    /// Cases evaluated.
    pub cases: usize,
    /// Top-1 accuracy.
    pub accuracy: f64,
    /// Mean negative log-likelihood of the true answer.
    pub nll: f64,
    /// Mean multi-class Brier score.
    pub brier: f64,
    /// Expected calibration error of the top probability (10 bins).
    pub ece: f64,
    /// Mean |p(yes) - true p| over cases with a known true probability.
    pub true_p_error: Option<f64>,
    /// `(kind, accuracy, cases, chance accuracy)` per case kind.
    pub by_kind: Vec<(String, f64, usize, f64)>,
}

impl CalibrationReport {
    /// JSON form.
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("temperature", round4(self.temperature))
            .with("cases", self.cases)
            .with("accuracy", round4(self.accuracy))
            .with("nll", round4(self.nll))
            .with("brier", round4(self.brier))
            .with("ece", round4(self.ece))
            .with("true_p_error", self.true_p_error.map(round4))
            .with(
                "by_kind",
                Json::Obj(self.by_kind.iter().map(|(k, a, n, c)| (k.clone(), Json::obj().with("accuracy", round4(*a)).with("cases", *n).with("majority_baseline", round4(*c)))).collect()),
            )
    }
}

/// Metrics of `logliks` (from [`case_logliks`]) at temperature `t`.
pub fn report(cases: &[S1Case], logliks: &[Vec<f64>], t: f64) -> CalibrationReport {
    let n = cases.len().max(1) as f64;
    let (mut correct, mut nll, mut brier) = (0.0, 0.0, 0.0);
    let mut bins = [(0.0f64, 0.0f64, 0usize); 10];
    let mut kinds: Vec<(String, f64, usize, Vec<String>)> = Vec::new();
    let (mut perr, mut pn) = (0.0, 0usize);
    for (c, ll) in cases.iter().zip(logliks) {
        let p = softmax_t(ll, t);
        let top = top_index(&p);
        let hit = (top == c.answer) as u8 as f64;
        correct += hit;
        nll -= p[c.answer].max(1e-12).ln();
        brier += p.iter().enumerate().map(|(i, v)| (v - (i == c.answer) as u8 as f64).powi(2)).sum::<f64>();
        let b = ((p[top] * 10.0) as usize).min(9);
        bins[b].0 += p[top];
        bins[b].1 += hit;
        bins[b].2 += 1;
        let ans = c.options[c.answer].clone();
        match kinds.iter_mut().find(|(k, ..)| *k == c.kind) {
            Some(e) => {
                e.1 += hit;
                e.2 += 1;
                e.3.push(ans);
            }
            None => kinds.push((c.kind.clone(), hit, 1, vec![ans])),
        }
        if let (Some(tp), Some(y)) = (c.true_p_yes, c.yes_index()) {
            perr += (p[y] - tp).abs();
            pn += 1;
        }
    }
    let ece = bins.iter().filter(|b| b.2 > 0).map(|b| (b.0 - b.1).abs() / n).sum();
    let mut by_kind: Vec<(String, f64, usize, f64)> = kinds
        .into_iter()
        .map(|(k, h, cnt, mut answers)| {
            answers.sort();
            let mut best = 0;
            let mut run = 0;
            for i in 0..answers.len() {
                run = if i > 0 && answers[i] == answers[i - 1] { run + 1 } else { 1 };
                best = best.max(run);
            }
            (k, h / cnt as f64, cnt, best as f64 / cnt as f64)
        })
        .collect();
    by_kind.sort_by(|a, b| a.0.cmp(&b.0));
    CalibrationReport { temperature: t, cases: cases.len(), accuracy: correct / n, nll: nll / n, brier: brier / n, ece, true_p_error: (pn > 0).then(|| perr / pn as f64), by_kind }
}

/// Fit the temperature minimising NLL on `cases` (log-spaced grid 0.2..5
/// then a local refinement).
pub fn calibrate(cases: &[S1Case], logliks: &[Vec<f64>]) -> f64 {
    let nll = |t: f64| report(cases, logliks, t).nll;
    let mut best = (1.0, nll(1.0));
    for i in 0..=40 {
        let t = (0.2f64.ln() + (5.0f64.ln() - 0.2f64.ln()) * i as f64 / 40.0).exp();
        let v = nll(t);
        if v < best.1 {
            best = (t, v);
        }
    }
    let mut step = best.0 * 0.05;
    for _ in 0..30 {
        for cand in [best.0 - step, best.0 + step] {
            if cand > 0.05 {
                let v = nll(cand);
                if v < best.1 {
                    best = (cand, v);
                }
            }
        }
        step *= 0.7;
    }
    best.0
}

/// Gate outcome on a labelled split, overall and per task.
#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    /// `(task, cases, coverage, mean set size, answered rate, error among answered)`;
    /// the first row is `*` (all tasks).
    pub rows: Vec<(String, usize, f64, f64, f64, f64)>,
}

impl GateReport {
    /// Evaluate `gk` on labelled cases.
    pub fn new(gk: &Gatekeeper, data: &Labelled<'_>) -> Self {
        let mut names: Vec<&str> = data.tasks.clone();
        names.sort();
        names.dedup();
        let mut rows = Vec::new();
        for task in std::iter::once(None).chain(names.into_iter().map(Some)) {
            let (mut n, mut cov, mut set, mut ans, mut wrong) = (0usize, 0usize, 0usize, 0usize, 0usize);
            for i in 0..data.probs.len() {
                if task.is_some_and(|t| t != data.tasks[i]) {
                    continue;
                }
                let p = &data.probs[i];
                let g = gk.gate(Some(data.tasks[i]), p);
                n += 1;
                cov += g.prediction_set.contains(&data.answers[i]) as usize;
                set += g.prediction_set.len();
                if !g.abstain {
                    ans += 1;
                    wrong += (top_index(p) != data.answers[i]) as usize;
                }
            }
            let nf = n.max(1) as f64;
            rows.push((task.unwrap_or("*").to_string(), n, cov as f64 / nf, set as f64 / nf, ans as f64 / nf, if ans > 0 { wrong as f64 / ans as f64 } else { 0.0 }));
        }
        Self { rows }
    }

    /// JSON form.
    pub fn to_json(&self) -> Json {
        Json::Obj(
            self.rows
                .iter()
                .map(|(t, n, c, s, a, e)| {
                    (t.clone(), Json::obj().with("cases", *n).with("coverage", round4(*c)).with("mean_set_size", round4(*s)).with("answered_rate", round4(*a)).with("error_among_answered", round4(*e)))
                })
                .collect(),
        )
    }
}

/// Fraction of cases whose top option (by description) is the same when the
/// options are shown in reverse order.
pub fn order_consistency(cases: &[S1Case], ll: &[Vec<f64>], ll_reversed: &[Vec<f64>]) -> f64 {
    let same = cases
        .iter()
        .zip(ll.iter().zip(ll_reversed))
        .filter(|(c, (a, b))| {
            let n = c.options.len();
            top_index(a) == n - 1 - top_index(b)
        })
        .count();
    same as f64 / cases.len().max(1) as f64
}

/// The case with its options in reverse order.
pub fn reversed(c: &S1Case) -> S1Case {
    let perm: Vec<usize> = (0..c.options.len()).rev().collect();
    c.permuted(&perm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foundry_core::rng::Rng;
    use foundry_model::ModelConfig;

    fn case(answer: usize, p: Option<f64>) -> S1Case {
        S1Case { kind: "k".into(), state: "s".into(), question: "q".into(), options: vec!["yes".into(), "no".into()], answer, true_p_yes: p }
    }

    #[test]
    fn calibration_recovers_temperature() {
        let mut rng = Rng::new(5);
        let mut cases = Vec::new();
        let mut lls = Vec::new();
        for _ in 0..4000 {
            let z = rng.f64() * 4.0 - 2.0;
            let p_yes = 1.0 / (1.0 + (-z).exp());
            cases.push(case(if rng.f64() < p_yes { 0 } else { 1 }, Some(p_yes)));
            lls.push(vec![3.0 * z, 0.0]);
        }
        let t = calibrate(&cases, &lls);
        assert!((t - 3.0).abs() < 0.35, "fitted {t}");
        let before = report(&cases, &lls, 1.0);
        let after = report(&cases, &lls, t);
        assert!(after.nll < before.nll && after.ece < before.ece, "{before:?} {after:?}");
        assert!(after.true_p_error.unwrap() < 0.05);
    }

    #[test]
    fn clopper_pearson_matches_known_values() {
        // Rule of three: 0 events in n trials -> upper 95% bound ~ 3/n.
        let u = clopper_pearson_upper(0, 300, 0.05);
        assert!((u - (1.0 - 0.05f64.powf(1.0 / 300.0))).abs() < 1e-6, "{u}");
        // Monotone in k and above the point estimate.
        let a = clopper_pearson_upper(5, 100, 0.1);
        let b = clopper_pearson_upper(10, 100, 0.1);
        assert!(a > 0.05 && b > a && b > 0.10);
        assert!((binom_cdf(2, 4, 0.5) - 11.0 / 16.0).abs() < 1e-12);
        assert_eq!(clopper_pearson_upper(3, 3, 0.1), 1.0);
    }

    fn synth(rng: &mut Rng, n: usize, sharp: f64) -> (Vec<Vec<f64>>, Vec<usize>) {
        let mut ps = Vec::new();
        let mut ans = Vec::new();
        for _ in 0..n {
            let z = (rng.f64() * 6.0 - 3.0) * sharp;
            let p = softmax_t(&[z, 0.0, -1.0], 1.0);
            let r = rng.f64();
            ans.push(if r < p[0] { 0 } else if r < p[0] + p[1] { 1 } else { 2 });
            ps.push(p);
        }
        (ps, ans)
    }

    fn labelled<'a>(task: &'a str, (probs, answers): (Vec<Vec<f64>>, Vec<usize>)) -> Labelled<'a> {
        Labelled { tasks: vec![task; probs.len()], probs, answers }
    }

    #[test]
    fn selective_risk_is_controlled_on_fresh_data() {
        // Over many repetitions, the realised selective error exceeds the
        // target in at most about delta of them.
        let mut rng = Rng::new(8);
        let (risk, delta) = (0.1, 0.1);
        let mut violations = 0;
        let mut useful = 0;
        let mut cov_sum = 0.0;
        let reps = 60;
        for _ in 0..reps {
            let conf = labelled("t", synth(&mut rng, 600, 2.0));
            let calib = labelled("t", synth(&mut rng, 600, 2.0));
            let gk = Gatekeeper::fit(&conf, &calib, 0.1, risk, delta).unwrap();
            let test = labelled("t", synth(&mut rng, 20_000, 2.0));
            let r = GateReport::new(&gk, &test);
            let (_, _, cov, _, ans, err) = r.rows[0].clone();
            assert!(cov >= 0.85, "coverage {cov}");
            cov_sum += cov;
            useful += (ans > 0.2) as usize;
            violations += (err > risk) as usize;
        }
        // Split-conformal coverage holds on average over calibration draws.
        assert!(cov_sum / reps as f64 >= 0.895, "mean coverage {}", cov_sum / reps as f64);
        assert!(useful >= reps * 8 / 10, "only {useful}/{reps} runs answered a useful share");
        assert!(violations as f64 / reps as f64 <= delta + 0.08, "{violations}/{reps} runs broke the risk bound");
    }

    #[test]
    fn uninformative_task_always_abstains_and_tasks_are_separate() {
        let mut rng = Rng::new(9);
        // Task "good": informative. Task "coin": a fair coin the model cannot predict.
        let mut conf = labelled("good", synth(&mut rng, 600, 2.0));
        let mut calib = labelled("good", synth(&mut rng, 600, 2.0));
        for l in [&mut conf, &mut calib] {
            for _ in 0..400 {
                l.tasks.push("coin");
                l.probs.push(vec![0.55, 0.45]);
                l.answers.push((rng.f64() < 0.5) as usize);
            }
        }
        let gk = Gatekeeper::fit(&conf, &calib, 0.1, 0.1, 0.1).unwrap();
        assert_eq!(gk.for_task(Some("coin")).abstain.threshold, ALWAYS_ABSTAIN);
        assert!(gk.for_task(Some("good")).abstain.threshold < 1.0);
        assert!(gk.gate(Some("coin"), &[0.55, 0.45]).abstain);
        assert_eq!(gk.for_task(Some("unknown")).task, "*");
        // config round trip
        let text = format!("[s1]\n{}", gk.to_config_text());
        let c = foundry_core::config::Config::parse(&text).unwrap();
        let back = Gatekeeper::from_config(&c).unwrap();
        c.finish().unwrap();
        assert_eq!(back.tasks.len(), gk.tasks.len());
        assert_eq!(back.for_task(Some("coin")).abstain.threshold, ALWAYS_ABSTAIN);
        assert!((back.for_task(Some("good")).qhat - gk.for_task(Some("good")).qhat).abs() < 1e-12);
    }

    #[test]
    fn validation_rules() {
        assert!(Question::choice("c", "x", &["a"]).validate().is_err());
        assert!(Question::choice("c", "x", &["a", "a"]).validate().is_err());
        let many: Vec<String> = (0..11).map(|i| format!("l{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(Question::score("s", "x", &many).validate().is_err());
        assert!(Question::score("s", "x", &many[..10]).validate().is_ok());
        assert!(Question::noul("n", " ").validate().is_err());
        assert!(DecisionRequest::new("s", "q", &[("A", "x")]).validate().is_err());
        assert!(DecisionRequest::new("s", "q", &[("A", "x"), ("A", "y")]).validate().is_err());
        assert!(DecisionRequest::new("s", "q", &[("A", "x"), ("B", "x")]).validate().is_err());
        assert!(DecisionRequest::new("s", "q", &[("A", "x [B] y"), ("B", "z")]).validate().is_err());
        assert!(DecisionRequest::new("s", "q", &[("A", "x"), ("B", "y")]).validate().is_ok());
    }

    #[test]
    fn scoring_rows_follow_training_tokenisation() {
        // A tokenizer that merges "> " and " A" must still score the same
        // tokens as in the training line.
        let corpus = "s1: x ? q [A] a [B] b -> A\n".repeat(50);
        let tok = Tokenizer::train(&corpus, 20);
        let p = decision_prompt("x", "q", &["a".into(), "b".into()]);
        let (ctx, scored) = scoring_row(&tok, &p, &candidate(0)).unwrap();
        let mut joined = ctx.clone();
        joined.extend(&scored);
        assert_eq!(joined, tok.encode(&format!("{p}{}", candidate(0))));
        assert!(!scored.is_empty() && !ctx.is_empty());
    }

    #[test]
    fn decide_maps_ids_and_batching_is_invariant() {
        let dev = Device::flex();
        dev.seed(3);
        let tok = Tokenizer::bytes_only();
        let model = ModelConfig::tiny(tok.vocab_size()).init(&dev);
        let mut s1 = SystemOne::new(&model, &tok, dev.clone());
        let a = DecisionRequest::new("3 + 4 = 7", "correct", &[("yes-id", "yes"), ("no-id", "no")]);
        let b = DecisionRequest::new("count: 1 2 3", "family", &[("x", "add"), ("y", "count"), ("z", "copy")]);
        let (both, rows, _) = s1.decide_all(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(rows, 5);
        let alone = s1.decide(&b).unwrap();
        for ((_, x), (_, y)) in both[1].probabilities.iter().zip(&alone.probabilities) {
            assert!((x - y).abs() < 1e-4);
        }
        assert!(["yes-id", "no-id"].contains(&both[0].top_id.as_str()));
        assert_eq!(both[0].selected_id.as_deref(), Some(both[0].top_id.as_str()), "no gate: never abstains");
        // rotations average to a proper distribution
        s1.permutations = 3;
        let r = s1.decide(&b).unwrap();
        let s: f64 = r.probabilities.iter().map(|(_, v)| v).sum();
        assert!((s - 1.0).abs() < 1e-9);
        // typed layer still works on top
        let qs = [Question::noul("ok", "correct"), Question::score("size", "size", &["low", "medium", "high"])];
        s1.permutations = 1;
        let resp = s1.evaluate("3 + 4 = 7", &qs).unwrap();
        assert_eq!(resp.rows, 5);
        assert!(resp.to_json().to_compact().contains("\"type\":\"noul\""));
        assert!(s1.evaluate("x", &[qs[0].clone(), qs[0].clone()]).is_err());
    }

    #[test]
    fn decision_loss_is_finite_and_differentiable() {
        let dev = Device::flex().autodiff();
        dev.seed(1);
        let tok = Tokenizer::bytes_only();
        let model = ModelConfig::tiny(tok.vocab_size()).init(&dev);
        let cases = foundry_data::synth::s1_cases(1, 6, foundry_data::synth::Domain::Train);
        let loss = decision_loss(&model, &tok, &cases, &dev).unwrap();
        let v: f32 = loss.clone().into_scalar();
        assert!(v.is_finite() && v > 0.0);
        let _grads = loss.backward();
    }

    #[test]
    fn decisions_follow_thresholds() {
        let dev = Device::flex();
        let tok = Tokenizer::bytes_only();
        let model = ModelConfig::tiny(256).init(&dev);
        let s1 = SystemOne::new(&model, &tok, dev);
        let q = Question::choice("c", "x", &["a", "b", "c"]);
        match s1.answer(&q, &[0.9, 0.05, 0.05]) {
            Answer::Choice { decision, label, .. } => assert_eq!((decision, label.as_str()), ("auto", "a")),
            _ => unreachable!(),
        }
        match s1.answer(&Question::noul("n", "x"), &[0.5, 0.5]) {
            Answer::Noul { verdict, .. } => assert_eq!(verdict, "uncertain"),
            _ => unreachable!(),
        }
        match s1.answer(&Question::score("s", "x", &["l", "m", "h"]), &[0.0, 0.1, 0.9]) {
            Answer::Score { level, score, .. } => {
                assert_eq!(level, "h");
                assert!((score - 0.95).abs() < 1e-9);
            }
            _ => unreachable!(),
        }
    }
}
