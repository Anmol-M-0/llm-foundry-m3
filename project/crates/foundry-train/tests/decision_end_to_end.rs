// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Seed tables -> disjoint splits -> training -> calibration -> sealed run -> decisions.

use foundry_data::decisions;
use foundry_data::synth::S1Case;
use foundry_train::decision::{run_decision, DecisionExperiment, LoadedDecision};

foundry_mem::install_global_allocator!();

/// `binary_gate` rows: "is the light X?", answerable by matching one word.
fn write_seed(dir: &std::path::Path) {
    let mut d = String::from("example_id,split,task_family,state_text,instruction,template_id,source_ref\n");
    let mut c = String::from("example_id,action_text,is_target\n");
    let colours = ["red", "green", "blue", "white"];
    for i in 0..2400 {
        let k = (i * 7 + i / 5) % 4;
        let split = if i % 10 == 9 { "ood" } else { "train" };
        d.push_str(&format!("e{i},{split},numeric_choice,\"Lamp {i}: {}\",Which colour?,t,s\n", colours[k]));
        for (j, col) in colours.iter().enumerate() {
            c.push_str(&format!("e{i},{col},{}\n", (j == k) as u8));
        }
    }
    std::fs::write(dir.join("d.csv"), d).unwrap();
    std::fs::write(dir.join("c.csv"), c).unwrap();
}

#[test]
fn trains_calibrates_reloads_and_refuses_tampering() {
    let dir = std::env::temp_dir().join(format!("foundry-m3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_seed(&dir);
    let files = decisions::prepare(&dir.join("d.csv"), &dir.join("c.csv"), &dir.join("data")).unwrap();
    let pins: String = files.iter().map(|(f, d)| format!("{}_sha256 = \"{d}\"\n", f.trim_end_matches(".tsv"))).collect();
    let text = format!(
        "kind = \"decision\"\nschema_version = 1\nname = \"t\"\n[data]\ndir = \"data\"\n{pins}[tokenizer]\nmerges = 32\n[model]\nscorer = \"set\"\nd_model = 32\nn_heads = 2\nd_ff = 48\nn_layers = 1\nmax_seq_len = 64\n[train]\nsteps = 500\nbatch_size = 16\nlr = 5e-3\nwarmup_steps = 10\n[output]\nruns_dir = \"runs\"\n"
    );
    let path = dir.join("c.toml");
    std::fs::write(&path, &text).unwrap();
    assert!(DecisionExperiment::is_decision_config(&path).unwrap());
    let cfg = DecisionExperiment::from_file(&path).unwrap();
    let out = run_decision(&cfg, &mut |_| {}).unwrap();
    assert!(out.test_macro.unwrap() > 0.9, "test accuracy {:?}", out.test_macro);

    let summary = std::fs::read_to_string(out.run_dir.join("summary.tsv")).unwrap();
    assert!(summary.contains("test.order_consistency\t1\n"), "{summary}");

    // Reordering options reorders the probabilities.
    assert!(LoadedDecision::is_decision_run(&out.run_dir));
    let m = LoadedDecision::load(&out.run_dir).unwrap();
    let case = S1Case { kind: "numeric_choice".into(), state: "Lamp 9: blue".into(), question: "Which colour?".into(), options: vec!["red".into(), "blue".into(), "white".into()], answer: 1, true_p_yes: None };
    let p = m.probabilities(&case).unwrap();
    let q = m.probabilities(&foundry_s1::reversed(&case)).unwrap();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9 && p[1] > p[0] && p[1] > p[2], "{p:?}");
    assert!(p.iter().zip(q.iter().rev()).all(|(a, b)| (a - b).abs() < 1e-4), "{p:?} {q:?}");

    // A changed data file is refused by its pin.
    let train = dir.join("data/train.tsv");
    let old = std::fs::read_to_string(&train).unwrap();
    std::fs::write(&train, old.replacen("red", "blue", 1)).unwrap();
    assert!(run_decision(&cfg, &mut |_| {}).unwrap_err().message.contains("does not match the pin"));

    // A changed checkpoint is refused.
    let ck = out.run_dir.join("model.safetensors");
    let mut b = std::fs::read(&ck).unwrap();
    let n = b.len();
    b[n - 5] ^= 1;
    std::fs::write(&ck, b).unwrap();
    assert!(LoadedDecision::load(&out.run_dir).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
