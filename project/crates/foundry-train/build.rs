// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Records build provenance (compiler, profile, target, git commit) for run
//! manifests. Values are captured when this crate is compiled.
use std::process::Command;

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let set = |k: &str, v: String| println!("cargo:rustc-env={k}={}", v.replace('\n', " "));
    set("FOUNDRY_RUSTC", run(&rustc, &["-V"]).unwrap_or_else(|| "unknown".into()));
    for k in ["PROFILE", "TARGET", "OPT_LEVEL", "DEBUG"] {
        set(&format!("FOUNDRY_BUILD_{k}"), std::env::var(k).unwrap_or_else(|_| "unknown".into()));
    }
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let commit = run("git", &["-C", &dir, "rev-parse", "HEAD"]).unwrap_or_else(|| "unknown (not a git checkout)".into());
    let dirty = run("git", &["-C", &dir, "status", "--porcelain", "--untracked-files=no"]).map(|s| if s.is_empty() { "clean" } else { "dirty" }).unwrap_or("unknown");
    set("FOUNDRY_GIT_COMMIT", commit);
    set("FOUNDRY_GIT_TREE", dirty.to_string());
    println!("cargo:rerun-if-changed=build.rs");
    // Refresh the commit when HEAD moves (path is relative to this crate).
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/index");
}
