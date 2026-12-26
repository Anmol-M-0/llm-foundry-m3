// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! `foundry`: build, train, inspect and query small LLMs and System One
//! decision models. fslabsallocator is the process allocator.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foundry_data::synth::S1Case;
use foundry_core::json::{read_flat_field, Json};
use foundry_core::rng::Rng;
use foundry_core::run;
use foundry_core::{bail, Error, Result};
use foundry_model::sample::{generate, SamplerConfig};
use foundry_s1::{DecisionOption, DecisionRequest, Question};
use foundry_train::decision::{run_decision, DecisionExperiment, LoadedDecision};
use foundry_train::{data, load_run, run_experiment, ExperimentConfig};

foundry_mem::install_global_allocator!();

const HELP: &str = "\
foundry - build small LLMs close to the machine (Rust + Burn + fslabsallocator)

USAGE:
  foundry <COMMAND> [ARGS]

COMMANDS:
  doctor                          Check the toolchain, backend and allocator
  data prepare <dir>              Write the bundled TinyWorld dataset (deterministic)
  data audit <dir>                Exact-text overlap of every evaluation group with training
  data import-seed <decisions.csv> <candidates.csv> <dir>
                                  Convert the decision-only seed into content-disjoint splits
  validate <config.toml>          Parse and validate an experiment config
  train <config.toml> [--seed N] [--name NAME] [--steps N, decision models only]
                                  Run an experiment: tokenizer, training, eval, calibration
  runs list [--runs <dir>]        List run directories and their status
  runs inspect <run-dir>          Print a run's summary metrics
  runs compare <run-dir>...       Mean, sd, min and max of every summary metric across runs
  verify <run-dir>                Re-hash artifacts, cross-check the manifest, check the seal
                                  (HMAC-authenticated when FOUNDRY_RUN_KEY is set)
  generate <run-dir> --prompt <text> [--max-tokens N] [--temperature T]
                                  [--top-k K] [--top-p P] [--seed S]
  decide <run-dir> --state <text> --question <text> --option ID=description...
                [--task <kind>] [--permutations N] [--json]
                                  One decision: prints the chosen ID, or ABSTAIN
  s1 <run-dir> --state <text> [--noul name=instructions]...
                [--choice name=instructions:opt1,opt2,...]...
                [--score name=instructions:low,mid,high]... [--task <kind>]
                                  Typed, calibrated decisions as JSON
  version                         Print the version
";

fn main() -> ExitCode {
    // Allocator settings tuned for this workload (FSLABS_CONF overrides).
    foundry_mem::apply_ai_profile();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String]) -> Result<()> {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        [] | ["help"] | ["-h"] | ["--help"] => {
            print!("{HELP}");
            Ok(())
        }
        ["version"] | ["-V"] | ["--version"] => {
            println!("foundry {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        ["doctor"] => doctor(),
        ["data", "prepare", dir] => {
            for (f, d) in data::prepare_tinyworld(Path::new(dir))? {
                println!("{f:<14} {d}");
            }
            Ok(())
        }
        ["data", "import-seed", decisions, candidates, out] => {
            for (f, d) in foundry_data::decisions::prepare(Path::new(decisions), Path::new(candidates), Path::new(out))? {
                println!("{f:<14} {d}");
            }
            println!("audit: {}/DATA.md", out.trim_end_matches('/'));
            Ok(())
        }
        ["data", "audit", dir] => {
            let cfg = foundry_train::config::DataConfig { dir: PathBuf::from(dir), pins: Vec::new(), require_pins: false };
            let ds = data::load(&cfg)?;
            print!("{}", ds.audit().to_markdown());
            Ok(())
        }
        ["validate", path] => {
            let cfg = ExperimentConfig::from_file(Path::new(path))?;
            println!("ok: {} (seed {}, {} steps, batch {}x{})", cfg.name, cfg.seed, cfg.train.steps, cfg.train.batch_size, cfg.train.seq_len);
            let ds = data::load(&cfg.data)?;
            for w in ds.warnings {
                println!("warning: {w}");
            }
            println!("data ok: {}", cfg.data.dir.display());
            Ok(())
        }
        ["train", path, rest @ ..] if DecisionExperiment::is_decision_config(Path::new(path))? => {
            let mut cfg = DecisionExperiment::from_file(Path::new(path))?;
            let fl = flags(rest, &["seed", "name", "steps"])?;
            cfg.seed = num(&fl, "seed", cfg.seed)?;
            cfg.steps = num(&fl, "steps", cfg.steps)?;
            if let Some(n) = one(&fl, "name")? {
                cfg.name = n.to_string();
            }
            let out = run_decision(&cfg, &mut |line| println!("{line}"))?;
            println!("\nrun directory: {}", out.run_dir.display());
            Ok(())
        }
        ["train", path, rest @ ..] => {
            let mut cfg = ExperimentConfig::from_file(Path::new(path))?;
            let fl = flags(rest, &["seed", "name"])?;
            if let Some(s) = one(&fl, "seed")? {
                cfg.seed = s.parse().map_err(|_| Error::new(format!("--seed: cannot parse '{s}'")))?;
            }
            if let Some(n) = one(&fl, "name")? {
                cfg.name = n.to_string();
            }
            let out = run_experiment(&cfg, &mut |line| println!("{line}"))?;
            println!("\nrun directory: {}", out.run_dir.display());
            Ok(())
        }
        ["runs", "list", rest @ ..] => runs_list(rest),
        ["runs", "inspect", dir] => runs_inspect(Path::new(dir)),
        ["runs", "compare", dirs @ ..] if !dirs.is_empty() => runs_compare(dirs),
        ["verify", dir] => {
            let problems = run::verify(Path::new(dir))?;
            if problems.is_empty() {
                let n = run::read_artifacts(Path::new(dir))?.len();
                let (state, _) = run::check_seal(Path::new(dir), run::key_from_env().as_deref())?;
                println!("ok: {n} artifacts match artifacts.tsv and the manifest; {}", state.describe());
                Ok(())
            } else {
                bail!("{} problem(s):\n  {}", problems.len(), problems.join("\n  "))
            }
        }
        ["generate", dir, rest @ ..] => cmd_generate(Path::new(dir), rest),
        ["s1", dir, rest @ ..] => cmd_s1(Path::new(dir), rest),
        ["decide", dir, rest @ ..] => cmd_decide(Path::new(dir), rest),
        _ => bail!("unknown command '{}'; run 'foundry help'", a.join(" ")),
    }
}

/// Flags that take no value.
const SWITCHES: &[&str] = &["json"];

/// Parse `--flag value` pairs; repeated flags keep every value. Switches
/// (see [`SWITCHES`]) get the value `true`.
fn flags<'a>(rest: &[&'a str], allowed: &[&str]) -> Result<Vec<(&'a str, &'a str)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        let f = rest[i];
        let Some(name) = f.strip_prefix("--") else { bail!("unexpected argument '{f}'") };
        if !allowed.contains(&name) {
            bail!("unknown flag '{f}' (allowed: --{})", allowed.join(", --"));
        }
        if SWITCHES.contains(&name) {
            out.push((name, "true"));
            i += 1;
            continue;
        }
        let Some(v) = rest.get(i + 1) else { bail!("flag '{f}' needs a value") };
        out.push((name, *v));
        i += 2;
    }
    Ok(out)
}

fn one<'a>(fl: &[(&str, &'a str)], name: &str) -> Result<Option<&'a str>> {
    let v: Vec<&str> = fl.iter().filter(|(k, _)| *k == name).map(|(_, v)| *v).collect();
    match v.len() {
        0 => Ok(None),
        1 => Ok(Some(v[0])),
        _ => bail!("--{name} given more than once"),
    }
}

fn num<T: std::str::FromStr>(fl: &[(&str, &str)], name: &str, default: T) -> Result<T> {
    match one(fl, name)? {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| Error::new(format!("--{name}: cannot parse '{v}'"))),
    }
}

fn cmd_generate(dir: &Path, rest: &[&str]) -> Result<()> {
    let fl = flags(rest, &["prompt", "max-tokens", "temperature", "top-k", "top-p", "seed"])?;
    let prompt = one(&fl, "prompt")?.ok_or_else(|| Error::new("--prompt is required"))?;
    let lm = load_run(dir)?;
    let cfg = SamplerConfig { temperature: num(&fl, "temperature", 0.0)?, top_k: num(&fl, "top-k", 0)?, top_p: num(&fl, "top-p", 1.0)? };
    let mut rng = Rng::new(num(&fl, "seed", 0u64)?);
    let max = num(&fl, "max-tokens", 48usize)?;
    let g = generate(&lm.model, &lm.tokenizer.encode(prompt), max, &cfg, &mut rng, |_| false, &lm.device)?;
    println!("{}{}", prompt, lm.tokenizer.decode(&g.tokens)?);
    Ok(())
}

fn split_q(spec: &str, flag: &str) -> Result<(String, String, Option<Vec<String>>)> {
    let (name, rest) = spec.split_once('=').ok_or_else(|| Error::new(format!("--{flag} expects name=instructions[:options]")))?;
    match rest.rsplit_once(':') {
        Some((instr, opts)) if flag != "noul" => Ok((name.into(), instr.into(), Some(opts.split(',').map(|s| s.trim().to_string()).collect()))),
        _ if flag != "noul" => bail!("--{flag} {spec}: options are required after ':'"),
        _ => Ok((name.into(), rest.into(), None)),
    }
}

fn cmd_decide(dir: &Path, rest: &[&str]) -> Result<()> {
    let fl = flags(rest, &["state", "question", "option", "task", "permutations", "json"])?;
    let state = one(&fl, "state")?.ok_or_else(|| Error::new("--state is required"))?;
    let question = one(&fl, "question")?.ok_or_else(|| Error::new("--question is required"))?;
    let mut options = Vec::new();
    for (k, v) in &fl {
        if *k == "option" {
            let (id, desc) = v.split_once('=').ok_or_else(|| Error::new(format!("--option {v}: expected ID=description")))?;
            options.push(DecisionOption::new(id.trim(), desc.trim()));
        }
    }
    let req = DecisionRequest { state: state.into(), question: question.into(), options, task: one(&fl, "task")?.map(String::from) };
    if LoadedDecision::is_decision_run(dir) {
        return decide_m3(dir, &req, one(&fl, "json")?.is_some());
    }
    let lm = load_run(dir)?;
    let mut s1 = lm.system_one();
    s1.permutations = num(&fl, "permutations", 1usize)?;
    let r = s1.decide(&req)?;
    if one(&fl, "json")?.is_some() {
        print!("{}", r.to_json().with("model", dir.display().to_string()).with("temperature", lm.temperature).to_pretty());
    } else {
        println!("{}", r.answer_text());
    }
    Ok(())
}

fn decide_m3(dir: &Path, req: &DecisionRequest, json: bool) -> Result<()> {
    for (i, o) in req.options.iter().enumerate() {
        if req.options[..i].iter().any(|p| p.id == o.id || p.description == o.description) {
            bail!("option '{}' repeats an earlier ID or description", o.id);
        }
    }
    if req.options.len() < 2 {
        bail!("a decision needs at least 2 options");
    }
    let m = LoadedDecision::load(dir)?;
    let case = S1Case {
        kind: req.task.clone().unwrap_or_default(),
        state: req.state.clone(),
        question: req.question.clone(),
        options: req.options.iter().map(|o| o.description.clone()).collect(),
        answer: 0,
        true_p_yes: None,
    };
    let p = m.probabilities(&case)?;
    let top = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
    let gate = m.gate.as_ref().map(|g| g.gate(req.task.as_deref(), &p));
    let abstain = gate.as_ref().is_none_or(|g| g.abstain);
    let id = |i: usize| req.options[i].id.clone();
    if json {
        let set = gate.map(|g| g.prediction_set).unwrap_or_else(|| (0..p.len()).collect());
        let j = Json::obj()
            .with("selected_id", if abstain { Json::Null } else { Json::Str(id(top)) })
            .with("top_id", id(top))
            .with("confidence", p[top])
            .with("probabilities", Json::Obj(p.iter().enumerate().map(|(i, v)| (id(i), Json::from(*v))).collect()))
            .with("prediction_set", Json::Arr(set.into_iter().map(|i| Json::Str(id(i))).collect()))
            .with("abstain", abstain)
            .with("model", dir.display().to_string());
        print!("{}", j.to_pretty());
    } else {
        println!("{}", if abstain { "ABSTAIN".to_string() } else { id(top) });
    }
    Ok(())
}

fn cmd_s1(dir: &Path, rest: &[&str]) -> Result<()> {
    let fl = flags(rest, &["state", "noul", "choice", "score", "task"])?;
    let task = one(&fl, "task")?;
    let state = one(&fl, "state")?.ok_or_else(|| Error::new("--state is required"))?;
    let mut qs = Vec::new();
    for (k, v) in &fl {
        match *k {
            "noul" => {
                let (n, i, _) = split_q(v, "noul")?;
                qs.push(Question::noul(&n, &i));
                if let Some(t) = task {
                    let q = qs.pop().unwrap();
                    qs.push(q.with_task(t));
                }
            }
            "choice" | "score" => {
                let (n, i, o) = split_q(v, k)?;
                let o = o.unwrap_or_default();
                let o: Vec<&str> = o.iter().map(String::as_str).collect();
                let q = if *k == "choice" { Question::choice(&n, &i, &o) } else { Question::score(&n, &i, &o) };
                qs.push(match task {
                    Some(t) => q.with_task(t),
                    None => q,
                });
            }
            _ => {}
        }
    }
    let lm = load_run(dir)?;
    let resp = lm.system_one().evaluate(state, &qs)?;
    print!("{}", resp.to_json().with("model", dir.display().to_string()).with("temperature", lm.temperature).to_pretty());
    Ok(())
}

fn runs_list(rest: &[&str]) -> Result<()> {
    let fl = flags(rest, &["runs"])?;
    let root = PathBuf::from(one(&fl, "runs")?.unwrap_or("runs"));
    let dirs = run::list(&root)?;
    if dirs.is_empty() {
        println!("no runs under {}", root.display());
    }
    for d in dirs {
        let status = run::last_status(&d)?;
        let loss = std::fs::read_to_string(d.join("metrics.json")).ok().and_then(|m| read_flat_field(&m, "final_val_loss")).unwrap_or_else(|| "-".into());
        println!("{:<10} val_loss {:<20} {}", status, loss, d.display());
    }
    Ok(())
}

fn runs_inspect(dir: &Path) -> Result<()> {
    println!("status: {}", run::last_status(dir)?);
    let m = std::fs::read_to_string(dir.join("metrics.json")).map_err(|e| Error::new(format!("{}: no metrics.json ({e})", dir.display())))?;
    for k in ["run_id", "data_version", "params", "initial_val_loss", "final_val_loss", "final_val_ppl", "tokens_per_second", "train_seconds", "total_seconds", "s1_order_consistency"] {
        if let Some(v) = read_flat_field(&m, k) {
            println!("{k:<18} {v}");
        }
    }
    println!("artifacts:");
    for a in run::read_artifacts(dir)? {
        println!("  {:<16} {:<20} {:>9} B  {}", a.role, a.file, a.bytes, a.sha256);
    }
    let (state, _) = run::check_seal(dir, run::key_from_env().as_deref())?;
    println!("seal: {}", state.describe());
    println!("full metrics: {}", dir.join("metrics.json").display());
    Ok(())
}

fn runs_compare(dirs: &[&str]) -> Result<()> {
    let mut keys: Vec<String> = Vec::new();
    let mut table: Vec<Vec<(String, f64)>> = Vec::new();
    for d in dirs {
        let problems = run::verify(Path::new(d))?;
        if !problems.is_empty() {
            bail!("{d} failed verification: {}", problems.join("; "));
        }
        let text = std::fs::read_to_string(Path::new(d).join("summary.tsv")).map_err(|e| Error::new(format!("{d}: no summary.tsv ({e})")))?;
        let mut row = Vec::new();
        for l in text.lines() {
            if let Some((k, v)) = l.split_once('\t') {
                if !keys.iter().any(|x| x == k) {
                    keys.push(k.to_string());
                }
                row.push((k.to_string(), v.parse().unwrap_or(f64::NAN)));
            }
        }
        table.push(row);
    }
    println!("{} runs: {}", dirs.len(), dirs.join(" "));
    println!("{:<34} {:>10} {:>9} {:>10} {:>10}  n", "metric", "mean", "sd", "min", "max");
    for k in &keys {
        let v: Vec<f64> = table.iter().filter_map(|r| r.iter().find(|(x, _)| x == k).map(|(_, v)| *v)).filter(|v| v.is_finite()).collect();
        if v.is_empty() {
            continue;
        }
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let sd = if v.len() > 1 { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() } else { f64::NAN };
        let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
        println!("{k:<34} {mean:>10.4} {sd:>9.4} {lo:>10.4} {hi:>10.4}  {}", v.len());
    }
    Ok(())
}

fn doctor() -> Result<()> {
    println!("foundry {}", env!("CARGO_PKG_VERSION"));
    println!("[ok] backend: burn 0.22.1 flex (pure Rust CPU), autodiff enabled");
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("[ok] cpus: {cpus}");
    if foundry_mem::ALLOCATOR_NAME == "system" {
        println!("[ok] allocator: system (built with --features system-allocator)");
    } else if foundry_mem::MemSnapshot::allocator_active() {
        let s = foundry_mem::MemSnapshot::now();
        println!("[ok] allocator: fslabsallocator (allocated {}, mapped {})", foundry_mem::human_bytes(s.allocated), foundry_mem::human_bytes(s.mapped));
        println!("[ok] allocator settings: {} (override with FSLABS_CONF)", foundry_mem::allocator_settings());
    } else {
        println!("[!!] allocator: fslabsallocator is NOT serving allocations");
    }
    let dev = burn::prelude::Device::flex();
    let x = burn::prelude::Tensor::<2>::ones([2, 2], &dev);
    let s: f32 = x.clone().matmul(x).sum().into_scalar();
    if (s - 8.0).abs() < 1e-6 {
        println!("[ok] tensor smoke test: matmul");
    } else {
        bail!("tensor smoke test failed: got {s}, want 8");
    }
    let _ = Json::Null;
    Ok(())
}
