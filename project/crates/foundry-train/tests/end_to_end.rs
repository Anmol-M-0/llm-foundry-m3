// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! The whole pipeline on a tiny model: data -> train (LM + decision loss) ->
//! calibrate -> sealed run -> reload -> decide.

use std::path::PathBuf;

use foundry_core::run;
use foundry_s1::DecisionRequest;
use foundry_train::{data, load_run, run_experiment, ExperimentConfig};

foundry_mem::install_global_allocator!();

#[test]
fn train_seal_reload_decide() {
    let root = std::env::temp_dir().join(format!("foundry-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let data_dir = root.join("data");
    let pins = data::prepare_tinyworld(&data_dir).unwrap();
    let pin_text: String = pins.iter().map(|(f, d)| format!("{}_sha256 = \"{d}\"\n", f.split('.').next().unwrap())).collect();
    let toml = format!(
        "schema_version = 1\nname = \"e2e\"\nseed = 3\n[data]\ndir = \"data\"\nrequire_pins = true\n{pin_text}\
         [tokenizer]\nmerges = 16\n[model]\nd_model = 32\nn_layers = 1\nn_heads = 2\nd_ff = 64\nmax_seq_len = 128\n\
         [train]\nsteps = 12\nbatch_size = 4\nseq_len = 32\nwarmup_steps = 2\nlog_every = 6\neval_every = 12\neval_batches = 2\n\
         decision_weight = 0.5\ndecision_batch = 2\n[eval]\ns1_batch = 64\n[output]\nruns_dir = \"runs\"\n"
    );
    let cfg_path = root.join("e2e.toml");
    std::fs::write(&cfg_path, toml).unwrap();
    let cfg = ExperimentConfig::from_file(&cfg_path).unwrap();
    let mut lines = Vec::new();
    let out = run_experiment(&cfg, &mut |l| lines.push(l.to_string())).unwrap();
    let text = lines.join("\n");
    assert!(text.contains("overlap audit clean"), "{text}");
    assert!(text.contains("listwise decision loss"), "{text}");
    assert!(out.final_val_loss < out.initial_val_loss);

    let dir: PathBuf = out.run_dir.clone();
    assert!(run::verify_with_key(&dir, None).unwrap().is_empty());
    for f in ["summary.tsv", "s1.toml", "manifest.json", "seal.json"] {
        assert!(dir.join(f).exists(), "{f}");
    }
    let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    for k in ["\"rustc\"", "\"git_commit\"", "\"cpu_model\"", "\"log_every\"", "\"s1_test.tsv\"", "tinyworld-v2"] {
        assert!(manifest.contains(k), "manifest lacks {k}");
    }

    let lm = load_run(&dir).unwrap();
    let s1 = lm.system_one();
    let r = s1.decide(&DecisionRequest::new("3 + 4 = 8", "correct", &[("A", "yes"), ("B", "no")]).with_task("correct")).unwrap();
    let s: f64 = r.probabilities.iter().map(|(_, p)| p).sum();
    assert!((s - 1.0).abs() < 1e-6);
    assert!(r.abstain == r.selected_id.is_none());

    // Tampering with the checkpoint is refused at load time.
    let ck = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&ck).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&ck, bytes).unwrap();
    assert!(load_run(&dir).is_err());
    std::fs::remove_dir_all(&root).unwrap();
}
