// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Run directories: one immutable record per training or evaluation run.
//!
//! ```text
//! runs/<run-id>/
//!   events.jsonl      append-only lifecycle + metric events (seq, timestamp)
//!   artifacts.tsv     role, file, sha256, bytes   (one line per committed file)
//!   manifest.json     resolved config, fingerprints, environment, summary
//!   <artifacts>       tokenizer, checkpoints, reports ...
//! ```
//!
//! Artifacts are written to a temporary file, flushed with `fsync`, then
//! renamed into place, so a crash never leaves a partial file under its final
//! name. Lifecycle transitions are checked: a terminal run cannot restart.
//!
//! # Seal
//!
//! A finished run is sealed ([`Run::seal`]): `seal.json` records the digests of
//! `artifacts.tsv`, `events.jsonl` and `manifest.json`, and [`verify`] checks
//! them, plus every artifact and every artifact digest listed in the manifest.
//! That detects accidental corruption and casual edits.
//!
//! On its own it does **not** authenticate anything: whoever can rewrite a
//! checkpoint can also rewrite the index and the seal. When the environment
//! variable [`KEY_ENV`] holds a secret at seal time, the seal also carries an
//! HMAC-SHA256 over those digests; [`verify`] then refuses the run unless the
//! same key is present and the HMAC matches. Without the key, a keyed seal is
//! reported as unverifiable rather than passed.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::Json;
use crate::sha256;
use crate::{bail, Error, Result};

/// Lifecycle of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    /// Directory created.
    Created,
    /// Executing.
    Running,
    /// Finished successfully (terminal).
    Succeeded,
    /// Finished with an error (terminal).
    Failed,
}

impl RunStatus {
    /// Name used in event logs.
    pub fn as_str(self) -> &'static str {
        match self {
            RunStatus::Created => "created",
            RunStatus::Running => "running",
            RunStatus::Succeeded => "succeeded",
            RunStatus::Failed => "failed",
        }
    }

    /// Terminal states never change.
    pub fn is_terminal(self) -> bool {
        matches!(self, RunStatus::Succeeded | RunStatus::Failed)
    }

    /// Allowed transitions.
    pub fn can_transition_to(self, next: RunStatus) -> bool {
        use RunStatus::*;
        matches!((self, next), (Created, Running) | (Created, Failed) | (Running, Succeeded) | (Running, Failed))
    }
}

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// One committed artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactRecord {
    /// Role, e.g. `checkpoint`, `tokenizer`, `report`.
    pub role: String,
    /// File name relative to the run directory.
    pub file: String,
    /// `sha256:<hex>`.
    pub sha256: String,
    /// Size in bytes.
    pub bytes: u64,
}

/// Environment variable holding the run-sealing key.
pub const KEY_ENV: &str = "FOUNDRY_RUN_KEY";

/// Handle to a run directory.
pub struct Run {
    dir: PathBuf,
    id: String,
    seq: u64,
    status: RunStatus,
    events: File,
    sealed: bool,
}

impl Run {
    /// Create a fresh run directory under `root`. The id is
    /// `<name>-<unix-ms>`; an existing directory is never reused.
    pub fn create(root: &Path, name: &str) -> Result<Self> {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            bail!("run name '{name}' must be non-empty and use only [A-Za-z0-9_-]");
        }
        fs::create_dir_all(root)?;
        let mut ts = now_ms();
        let (id, dir) = loop {
            let id = format!("{name}-{ts}");
            let dir = root.join(&id);
            match fs::create_dir(&dir) {
                Ok(()) => break (id, dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => ts += 1,
                Err(e) => return Err(e.into()),
            }
        };
        let events = OpenOptions::new().create_new(true).append(true).open(dir.join("events.jsonl"))?;
        File::create(dir.join("artifacts.tsv"))?;
        let mut run = Self { dir, id, seq: 0, status: RunStatus::Created, events, sealed: false };
        run.event("run_created", Json::obj())?;
        Ok(run)
    }

    /// Run id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Run directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Current status.
    pub fn status(&self) -> RunStatus {
        self.status
    }

    /// Append an event. `fields` must be a JSON object.
    pub fn event(&mut self, kind: &str, fields: Json) -> Result<()> {
        if self.sealed {
            bail!("run {} is sealed", self.id);
        }
        let mut obj = Json::obj().with("seq", self.seq).with("ts_ms", now_ms()).with("run_id", &self.id).with("event", kind);
        if let (Json::Obj(dst), Json::Obj(src)) = (&mut obj, fields) {
            dst.extend(src);
        }
        let mut line = obj.to_compact();
        line.push('\n');
        self.events.write_all(line.as_bytes())?;
        self.seq += 1;
        Ok(())
    }

    /// Move to a new lifecycle state, recording a `run_<state>` event.
    pub fn transition(&mut self, next: RunStatus, fields: Json) -> Result<()> {
        if !self.status.can_transition_to(next) {
            bail!("invalid run transition {} -> {}", self.status.as_str(), next.as_str());
        }
        self.status = next;
        self.event(&format!("run_{}", next.as_str()), fields)?;
        if next.is_terminal() {
            self.events.sync_all()?;
        }
        Ok(())
    }

    /// Atomically write `bytes` as `file` in the run directory and record it.
    pub fn commit_bytes(&mut self, role: &str, file: &str, bytes: &[u8]) -> Result<ArtifactRecord> {
        check_file_name(file)?;
        let tmp = self.dir.join(format!(".{file}.tmp"));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, self.dir.join(file))?;
        self.record(role, file, sha256::digest_bytes(bytes), bytes.len() as u64)
    }

    /// Record a file that a library already wrote into the run directory
    /// (for example a checkpoint written by Burn). Write it under a temporary
    /// name and pass that as `tmp_file`; it is fsynced, renamed, then hashed.
    pub fn commit_existing(&mut self, role: &str, tmp_file: &Path, file: &str) -> Result<ArtifactRecord> {
        check_file_name(file)?;
        File::open(tmp_file)?.sync_all()?;
        let dst = self.dir.join(file);
        fs::rename(tmp_file, &dst)?;
        let bytes = fs::metadata(&dst)?.len();
        let digest = sha256::digest_file(&dst)?;
        self.record(role, file, digest, bytes)
    }

    /// Seal a finished run (see the module docs). `key` (usually from
    /// [`key_from_env`]) adds an HMAC. Nothing can be appended afterwards.
    pub fn seal(&mut self, key: Option<&[u8]>) -> Result<()> {
        if !self.status.is_terminal() {
            bail!("only a finished run can be sealed");
        }
        let d = seal_digests(&self.dir)?;
        let mut j = Json::obj().with("schema", 1u32).with("run_id", &self.id).with("artifacts_sha256", &d[0]).with("events_sha256", &d[1]).with("manifest_sha256", &d[2]);
        j = match key {
            Some(k) => j.with("hmac_sha256", sha256::hex(&sha256::hmac_sha256(k, seal_message(&self.id, &d).as_bytes()))),
            None => j.with("hmac_sha256", Json::Null),
        };
        let tmp = self.dir.join(".seal.json.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(j.to_pretty().as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, self.dir.join("seal.json"))?;
        self.sealed = true;
        Ok(())
    }

    fn record(&mut self, role: &str, file: &str, digest: String, bytes: u64) -> Result<ArtifactRecord> {
        let rec = ArtifactRecord { role: role.into(), file: file.into(), sha256: digest, bytes };
        let mut idx = OpenOptions::new().append(true).open(self.dir.join("artifacts.tsv"))?;
        writeln!(idx, "{}\t{}\t{}\t{}", rec.role, rec.file, rec.sha256, rec.bytes)?;
        idx.sync_all()?;
        self.event(
            "artifact_committed",
            Json::obj().with("role", role).with("file", file).with("sha256", &rec.sha256).with("bytes", bytes),
        )?;
        Ok(rec)
    }
}

fn check_file_name(file: &str) -> Result<()> {
    if file.is_empty() || file.contains('/') || file.contains('\\') || file.starts_with('.') || file.contains('\t') {
        bail!("artifact file name '{file}' must be a plain file name");
    }
    Ok(())
}

/// Read the artifact index of a run directory.
pub fn read_artifacts(dir: &Path) -> Result<Vec<ArtifactRecord>> {
    let text = fs::read_to_string(dir.join("artifacts.tsv"))
        .map_err(|e| Error::new(format!("{}: not a run directory ({e})", dir.display())))?;
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let p: Vec<&str> = l.split('\t').collect();
            if p.len() != 4 {
                bail!("malformed artifacts.tsv line: {l}");
            }
            Ok(ArtifactRecord {
                role: p[0].into(),
                file: p[1].into(),
                sha256: p[2].into(),
                bytes: p[3].parse().map_err(|_| Error::new(format!("bad size in: {l}")))?,
            })
        })
        .collect()
}

/// The sealing key from [`KEY_ENV`], if set and non-empty.
pub fn key_from_env() -> Option<Vec<u8>> {
    std::env::var(KEY_ENV).ok().filter(|k| !k.is_empty()).map(String::into_bytes)
}

fn seal_digests(dir: &Path) -> Result<[String; 3]> {
    let d = |f: &str| -> Result<String> {
        let p = dir.join(f);
        if p.exists() {
            sha256::digest_file(&p)
        } else {
            Ok("absent".into())
        }
    };
    Ok([d("artifacts.tsv")?, d("events.jsonl")?, d("manifest.json")?])
}

fn seal_message(id: &str, d: &[String; 3]) -> String {
    format!("foundry-seal-v1\n{id}\n{}\n{}\n{}\n", d[0], d[1], d[2])
}

/// How far a run's seal could be checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealState {
    /// No `seal.json`.
    Missing,
    /// Digests match; no HMAC (integrity against accidents only).
    Unkeyed,
    /// Digests match and the HMAC verified with the configured key.
    Authenticated,
    /// Digests match, but the seal has an HMAC and no key is configured.
    KeyUnavailable,
    /// A digest or the HMAC does not match.
    Broken,
}

impl SealState {
    /// Short description.
    pub fn describe(self) -> &'static str {
        match self {
            SealState::Missing => "unsealed (run unfinished, or written before seals existed)",
            SealState::Unkeyed => "sealed without a key: detects corruption, does not authenticate",
            SealState::Authenticated => "sealed and authenticated (HMAC-SHA256)",
            SealState::KeyUnavailable => "sealed with a key, but FOUNDRY_RUN_KEY is not set: cannot authenticate",
            SealState::Broken => "seal does not match",
        }
    }
}

/// Check a run's seal with `key`.
pub fn check_seal(dir: &Path, key: Option<&[u8]>) -> Result<(SealState, Vec<String>)> {
    let p = dir.join("seal.json");
    if !p.exists() {
        return Ok((SealState::Missing, Vec::new()));
    }
    let text = fs::read_to_string(p)?;
    let id = crate::json::read_flat_field(&text, "run_id").unwrap_or_default();
    let d = seal_digests(dir)?;
    let mut problems = Vec::new();
    for (k, v) in ["artifacts_sha256", "events_sha256", "manifest_sha256"].iter().zip(&d) {
        if crate::json::read_flat_field(&text, k).as_deref() != Some(v.as_str()) {
            problems.push(format!("seal: {k} does not match the file"));
        }
    }
    let mac = crate::json::read_flat_field(&text, "hmac_sha256").filter(|m| m != "null");
    let state = match (&mac, key) {
        _ if !problems.is_empty() => SealState::Broken,
        (None, _) => SealState::Unkeyed,
        (Some(_), None) => SealState::KeyUnavailable,
        (Some(m), Some(k)) => {
            let want = sha256::hex(&sha256::hmac_sha256(k, seal_message(&id, &d).as_bytes()));
            if sha256::ct_eq(want.as_bytes(), m.as_bytes()) {
                SealState::Authenticated
            } else {
                problems.push("seal: HMAC does not match (wrong key, or the run was altered)".into());
                SealState::Broken
            }
        }
    };
    Ok((state, problems))
}

/// Verify a run: every artifact against `artifacts.tsv`, every artifact
/// digest the manifest lists, and the seal (with the key from [`KEY_ENV`]).
/// Returns one line per problem; empty means everything checked out. A seal
/// made with a key fails when the key is unavailable.
pub fn verify(dir: &Path) -> Result<Vec<String>> {
    verify_with_key(dir, key_from_env().as_deref())
}

/// [`verify`] with an explicit key.
pub fn verify_with_key(dir: &Path, key: Option<&[u8]>) -> Result<Vec<String>> {
    let mut problems = Vec::new();
    let (state, seal_problems) = check_seal(dir, key)?;
    problems.extend(seal_problems);
    match state {
        SealState::Missing => problems.push(format!("not sealed: {}", SealState::Missing.describe())),
        SealState::KeyUnavailable => problems.push(SealState::KeyUnavailable.describe().into()),
        _ => {}
    }
    let artifacts = read_artifacts(dir)?;
    if let Ok(manifest) = fs::read_to_string(dir.join("manifest.json")) {
        for a in artifacts.iter().filter(|a| a.file != "manifest.json") {
            if !manifest.contains(&a.sha256) {
                problems.push(format!("{}: digest in artifacts.tsv is not the one the manifest lists", a.file));
            }
        }
    }
    for a in read_artifacts(dir)? {
        let path = dir.join(&a.file);
        match fs::metadata(&path) {
            Err(_) => problems.push(format!("{}: missing", a.file)),
            Ok(m) if m.len() != a.bytes => {
                problems.push(format!("{}: size {} != recorded {}", a.file, m.len(), a.bytes))
            }
            Ok(_) => {
                let d = sha256::digest_file(&path)?;
                if d != a.sha256 {
                    problems.push(format!("{}: digest {d} != recorded {}", a.file, a.sha256));
                }
            }
        }
    }
    Ok(problems)
}

/// Run directories under `root`, oldest first.
pub fn list(root: &Path) -> Result<Vec<PathBuf>> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut dirs: Vec<PathBuf> = fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("events.jsonl").is_file())
        .collect();
    dirs.sort();
    Ok(dirs)
}

/// Last lifecycle state recorded in a run's event log.
pub fn last_status(dir: &Path) -> Result<String> {
    let text = fs::read_to_string(dir.join("events.jsonl"))?;
    let mut status = "unknown".to_string();
    for line in text.lines() {
        if let Some(ev) = crate::json::read_flat_field(line, "event") {
            if let Some(s) = ev.strip_prefix("run_") {
                status = s.to_string();
            }
        }
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("foundry-core-test-{tag}-{}-{}", std::process::id(), now_ms()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn lifecycle_artifacts_and_verify() {
        let root = tmp_root("life");
        let mut run = Run::create(&root, "t").unwrap();
        run.transition(RunStatus::Running, Json::obj()).unwrap();
        run.commit_bytes("report", "r.txt", b"hello").unwrap();
        run.transition(RunStatus::Succeeded, Json::obj()).unwrap();
        assert!(run.transition(RunStatus::Running, Json::obj()).is_err());
        let dir = run.dir().to_path_buf();
        assert!(verify_with_key(&dir, None).unwrap()[0].contains("not sealed"));
        run.seal(None).unwrap();
        assert!(run.event("late", Json::obj()).is_err(), "sealed runs are append-closed");
        assert!(verify_with_key(&dir, None).unwrap().is_empty());
        assert_eq!(check_seal(&dir, None).unwrap().0, SealState::Unkeyed);
        assert_eq!(last_status(&dir).unwrap(), "succeeded");
        assert_eq!(list(&root).unwrap(), vec![dir.clone()]);
        assert!(!dir.join(".r.txt.tmp").exists());

        fs::write(dir.join("r.txt"), b"HELLO").unwrap();
        let problems = verify_with_key(&dir, None).unwrap();
        assert_eq!(problems.len(), 1, "{problems:?}");
        fs::remove_file(dir.join("r.txt")).unwrap();
        assert!(verify_with_key(&dir, None).unwrap()[0].contains("missing"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn keyed_seal_detects_a_consistent_forgery() {
        let root = tmp_root("keyed");
        let mut run = Run::create(&root, "k").unwrap();
        run.transition(RunStatus::Running, Json::obj()).unwrap();
        run.commit_bytes("checkpoint", "w.bin", b"weights").unwrap();
        run.commit_bytes("manifest", "manifest.json", b"{\"w\": \"sha256:x\"}").unwrap();
        run.transition(RunStatus::Succeeded, Json::obj()).unwrap();
        let key = b"secret";
        run.seal(Some(key)).unwrap();
        let dir = run.dir().to_path_buf();
        assert!(verify_with_key(&dir, Some(key)).unwrap().iter().all(|p| p.contains("manifest lists")), "only the toy manifest is incomplete");
        assert_eq!(check_seal(&dir, Some(key)).unwrap().0, SealState::Authenticated);
        assert_eq!(check_seal(&dir, None).unwrap().0, SealState::KeyUnavailable);
        assert!(!verify_with_key(&dir, None).unwrap().is_empty(), "a keyed seal is not passed without the key");
        // An attacker swaps the checkpoint and rewrites the index and the seal's digests.
        fs::write(dir.join("w.bin"), b"evil").unwrap();
        let idx = fs::read_to_string(dir.join("artifacts.tsv")).unwrap();
        let old = sha256::digest_bytes(b"weights");
        fs::write(dir.join("artifacts.tsv"), idx.replace(&old, &sha256::digest_bytes(b"evil")).replace("\t7\n", "\t4\n")).unwrap();
        let seal = fs::read_to_string(dir.join("seal.json")).unwrap();
        let d = seal_digests(&dir).unwrap();
        let forged = seal.lines().map(|l| if l.contains("artifacts_sha256") { format!("  \"artifacts_sha256\": \"{}\",", d[0]) } else { l.to_string() }).collect::<Vec<_>>().join("\n");
        fs::write(dir.join("seal.json"), forged).unwrap();
        assert_eq!(check_seal(&dir, None).unwrap().0, SealState::KeyUnavailable, "without a key the forgery is not detectable");
        assert_eq!(check_seal(&dir, Some(key)).unwrap().0, SealState::Broken, "with the key it is");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_bad_names() {
        let root = tmp_root("names");
        assert!(Run::create(&root, "bad name").is_err());
        let mut run = Run::create(&root, "ok").unwrap();
        assert!(run.commit_bytes("x", "../escape", b"").is_err());
        assert!(run.commit_bytes("x", ".hidden", b"").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn events_are_sequenced() {
        let root = tmp_root("seq");
        let mut run = Run::create(&root, "s").unwrap();
        run.event("metric", Json::obj().with("loss", 1.5f64)).unwrap();
        let text = fs::read_to_string(run.dir().join("events.jsonl")).unwrap();
        let seqs: Vec<String> = text.lines().map(|l| crate::json::read_flat_field(l, "seq").unwrap()).collect();
        assert_eq!(seqs, vec!["0", "1"]);
        fs::remove_dir_all(root).unwrap();
    }
}
