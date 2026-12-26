// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Data for small language models: the bundled TinyWorld corpus generator,
//! evaluation task files, and a seeded batch sampler over token streams.

#![deny(missing_docs)]

pub mod decisions;
pub mod synth;

use std::path::Path;

use foundry_core::rng::Rng;
use foundry_core::{bail, Error, Result};

/// One evaluation case: the model sees `prompt` and should continue with
/// exactly `expected` before the end of the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCase {
    /// Task family (e.g. `add`, `count`, `copy`, `fact`).
    pub kind: String,
    /// Evaluation split: `heldout` (never in training), `seen` (in-domain
    /// reference) or `memorized` (recall of trained text, by design).
    pub split: String,
    /// Text the model is given.
    pub prompt: String,
    /// Required continuation (up to, not including, the newline).
    pub expected: String,
}

/// Serialise task cases as TSV (`kind<TAB>split<TAB>prompt<TAB>expected`).
pub fn tasks_to_tsv(cases: &[TaskCase]) -> String {
    let mut s = String::from("# kind\tsplit\tprompt\texpected\n");
    for c in cases {
        s.push_str(&format!("{}\t{}\t{}\t{}\n", c.kind, c.split, c.prompt, c.expected));
    }
    s
}

/// Parse task TSV. Lines starting with `#` are comments.
pub fn tasks_from_tsv(text: &str) -> Result<Vec<TaskCase>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 || parts.iter().any(|p| p.is_empty()) {
            bail!("tasks line {}: expected 'kind<TAB>split<TAB>prompt<TAB>expected'", i + 1);
        }
        out.push(TaskCase { kind: parts[0].into(), split: parts[1].into(), prompt: parts[2].into(), expected: parts[3].into() });
    }
    Ok(out)
}

/// Load task cases from a file.
pub fn load_tasks(path: &Path) -> Result<Vec<TaskCase>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::new(format!("read {}: {e}", path.display())))?;
    tasks_from_tsv(&text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

/// A flat token stream with random fixed-length windows for next-token
/// training: each sample is `seq_len + 1` consecutive tokens, split into input
/// (`[..seq_len]`) and target (`[1..]`).
#[derive(Debug, Clone)]
pub struct TokenStream {
    tokens: Vec<u32>,
}

/// One batch, row-major `[batch, seq_len]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// Input ids.
    pub inputs: Vec<u32>,
    /// Target ids (inputs shifted left by one).
    pub targets: Vec<u32>,
    /// Rows.
    pub batch: usize,
    /// Columns.
    pub seq_len: usize,
}

impl TokenStream {
    /// Wrap tokens.
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether empty.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Underlying tokens.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn check(&self, seq_len: usize) -> Result<usize> {
        if seq_len == 0 {
            bail!("seq_len must be > 0");
        }
        if self.tokens.len() < seq_len + 1 {
            bail!("token stream has {} tokens; need at least seq_len + 1 = {}", self.tokens.len(), seq_len + 1);
        }
        Ok(self.tokens.len() - seq_len)
    }

    /// Random windows (training).
    pub fn sample_batch(&self, rng: &mut Rng, batch: usize, seq_len: usize) -> Result<Batch> {
        let starts = self.check(seq_len)?;
        let offsets: Vec<usize> = (0..batch).map(|_| rng.index(starts)).collect();
        Ok(self.gather(&offsets, seq_len))
    }

    /// Deterministic, non-overlapping windows covering the stream (evaluation).
    pub fn sequential_batches(&self, batch: usize, seq_len: usize, max_batches: usize) -> Result<Vec<Batch>> {
        self.check(seq_len)?;
        let offsets: Vec<usize> = (0..).map(|i| i * seq_len).take_while(|o| o + seq_len < self.tokens.len()).collect();
        Ok(offsets.chunks(batch).take(max_batches).map(|c| self.gather(c, seq_len)).collect())
    }

    fn gather(&self, offsets: &[usize], seq_len: usize) -> Batch {
        let mut inputs = Vec::with_capacity(offsets.len() * seq_len);
        let mut targets = Vec::with_capacity(offsets.len() * seq_len);
        for &o in offsets {
            inputs.extend_from_slice(&self.tokens[o..o + seq_len]);
            targets.extend_from_slice(&self.tokens[o + 1..o + seq_len + 1]);
        }
        Batch { inputs, targets, batch: offsets.len(), seq_len }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_are_shifted_by_one() {
        let s = TokenStream::new((0..100).collect());
        let mut rng = Rng::new(3);
        let b = s.sample_batch(&mut rng, 4, 8).unwrap();
        assert_eq!(b.inputs.len(), 32);
        for r in 0..4 {
            for c in 0..8 {
                assert_eq!(b.targets[r * 8 + c], b.inputs[r * 8 + c] + 1);
            }
        }
        let b2 = s.sample_batch(&mut Rng::new(3), 4, 8).unwrap();
        assert_eq!(b, b2, "same seed, same batch");
    }

    #[test]
    fn sequential_covers_without_overlap() {
        let s = TokenStream::new((0..50).collect());
        let bs = s.sequential_batches(2, 10, 100).unwrap();
        let firsts: Vec<u32> = bs.iter().flat_map(|b| b.inputs.chunks(10).map(|c| c[0])).collect();
        assert_eq!(firsts, vec![0, 10, 20, 30]);
        assert_eq!(bs.last().unwrap().targets.last(), Some(&40));
    }

    #[test]
    fn too_short_is_an_error() {
        let s = TokenStream::new(vec![1, 2, 3]);
        assert!(s.sample_batch(&mut Rng::new(0), 1, 3).is_err());
        assert!(s.sample_batch(&mut Rng::new(0), 1, 0).is_err());
    }

    #[test]
    fn task_tsv_roundtrip() {
        let cases = vec![TaskCase { kind: "add".into(), split: "heldout".into(), prompt: "2 + 3 =".into(), expected: " 5".into() }];
        assert_eq!(tasks_from_tsv(&tasks_to_tsv(&cases)).unwrap(), cases);
        assert!(tasks_from_tsv("add\tonly-two").is_err());
        assert!(tasks_from_tsv("add\t2 + 3 =\t 5").is_err(), "M1 three-column files are rejected");
    }
}
