// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Byte-level BPE tokenizer, trained and applied without external crates.
//!
//! * Ids `0..256` are raw bytes, so any input round-trips losslessly.
//! * Each learned merge adds one id (`256 + rank`).
//! * Text is pre-split into chunks (a run of letters/digits with at most one
//!   leading space, or a single other byte) and merges never cross chunks,
//!   which keeps training fast and the vocabulary word-shaped.
//!
//! The on-disk format is plain text (`foundry-bpe v1`, then one merge per
//! line as two ids), so a tokenizer is easy to diff, hash and audit.

#![deny(missing_docs)]

use std::collections::HashMap;

use foundry_core::{bail, Error, Result};

const HEADER: &str = "foundry-bpe v1";

/// A trained tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokenizer {
    merges: Vec<(u32, u32)>,
    ranks: HashMap<(u32, u32), u32>,
    pieces: Vec<Vec<u8>>,
}

impl Tokenizer {
    /// Byte-only tokenizer (no merges, vocabulary 256).
    pub fn bytes_only() -> Self {
        Self::from_merges(Vec::new()).expect("empty merge list is valid")
    }

    /// Build from an ordered merge list.
    pub fn from_merges(merges: Vec<(u32, u32)>) -> Result<Self> {
        let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut ranks = HashMap::new();
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let next = pieces.len() as u32;
            if a >= next || b >= next {
                bail!("merge {rank} ({a},{b}) references an id that does not exist yet");
            }
            if ranks.insert((a, b), rank as u32).is_some() {
                bail!("duplicate merge ({a},{b})");
            }
            let mut p = pieces[a as usize].clone();
            p.extend_from_slice(&pieces[b as usize]);
            pieces.push(p);
        }
        Ok(Self { merges, ranks, pieces })
    }

    /// Learn `num_merges` merges from `text`. Deterministic: ties break on
    /// the smallest pair.
    pub fn train(text: &str, num_merges: usize) -> Self {
        let mut words: HashMap<Vec<u32>, u64> = HashMap::new();
        for chunk in pre_split(text.as_bytes()) {
            *words.entry(chunk.iter().map(|&b| b as u32).collect()).or_default() += 1;
        }
        let mut words: Vec<(Vec<u32>, u64)> = words.into_iter().collect();
        words.sort();

        let mut merges = Vec::with_capacity(num_merges);
        for step in 0..num_merges {
            let mut counts: HashMap<(u32, u32), u64> = HashMap::new();
            for (w, n) in &words {
                for pair in w.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_default() += n;
                }
            }
            let best = counts
                .into_iter()
                .filter(|(_, c)| *c >= 2)
                .max_by(|(pa, ca), (pb, cb)| ca.cmp(cb).then(pb.cmp(pa)));
            let Some(((a, b), _)) = best else { break };
            let new_id = 256 + step as u32;
            for (w, _) in words.iter_mut() {
                merge_in_place(w, a, b, new_id);
            }
            merges.push((a, b));
        }
        Self::from_merges(merges).expect("trained merges are consistent")
    }

    /// Vocabulary size (`256 + merges`).
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Ordered merges.
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }

    /// Bytes of one token.
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        self.pieces.get(id as usize).map(Vec::as_slice)
    }

    /// Encode text to ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2);
        for chunk in pre_split(text.as_bytes()) {
            let mut ids: Vec<u32> = chunk.iter().map(|&b| b as u32).collect();
            loop {
                let best = ids
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, p)| self.ranks.get(&(p[0], p[1])).map(|r| (*r, i)))
                    .min();
                let Some((rank, _)) = best else { break };
                let (a, b) = self.merges[rank as usize];
                merge_in_place(&mut ids, a, b, 256 + rank);
            }
            out.extend_from_slice(&ids);
        }
        out
    }

    /// Decode ids to text (invalid UTF-8 is replaced, unknown ids rejected).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }

    /// Decode ids to raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            match self.pieces.get(id as usize) {
                Some(p) => out.extend_from_slice(p),
                None => bail!("token id {id} outside vocabulary of {}", self.pieces.len()),
            }
        }
        Ok(out)
    }

    /// Serialise to the text format.
    pub fn to_text(&self) -> String {
        let mut s = format!("{HEADER}\n");
        for (a, b) in &self.merges {
            s.push_str(&format!("{a} {b}\n"));
        }
        s
    }

    /// Parse the text format.
    pub fn from_text(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        if lines.next() != Some(HEADER) {
            bail!("not a foundry tokenizer (expected '{HEADER}' header)");
        }
        let mut merges = Vec::new();
        for (i, line) in lines.enumerate() {
            if line.is_empty() {
                continue;
            }
            let mut it = line.split(' ');
            let parse = |s: Option<&str>| -> Result<u32> {
                s.and_then(|v| v.parse().ok()).ok_or_else(|| Error::new(format!("tokenizer line {}: bad merge '{line}'", i + 2)))
            };
            let a = parse(it.next())?;
            let b = parse(it.next())?;
            if it.next().is_some() {
                bail!("tokenizer line {}: trailing data", i + 2);
            }
            merges.push((a, b));
        }
        Self::from_merges(merges)
    }
}

fn merge_in_place(ids: &mut Vec<u32>, a: u32, b: u32, new_id: u32) {
    let mut w = 0;
    let mut r = 0;
    while r < ids.len() {
        if r + 1 < ids.len() && ids[r] == a && ids[r + 1] == b {
            ids[w] = new_id;
            r += 2;
        } else {
            ids[w] = ids[r];
            r += 1;
        }
        w += 1;
    }
    ids.truncate(w);
}

/// Split bytes into merge domains: `[ ]?[A-Za-z0-9\x80-\xff]+` or one byte.
fn pre_split(bytes: &[u8]) -> Vec<&[u8]> {
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b >= 0x80;
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b' ' && i + 1 < bytes.len() && is_word(bytes[i + 1]) {
            i += 1;
        }
        if is_word(bytes[i]) {
            while i < bytes.len() && is_word(bytes[i]) {
                i += 1;
            }
        } else {
            i += 1;
        }
        out.push(&bytes[start..i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "the cat sat on the mat. the cat ate the rat.\nthe dog sat on the log.\n";

    #[test]
    fn bytes_only_roundtrip_including_unicode() {
        let t = Tokenizer::bytes_only();
        let s = "héllo wörld ✓\n\t";
        let ids = t.encode(s);
        assert_eq!(ids.len(), s.len());
        assert_eq!(t.decode(&ids).unwrap(), s);
    }

    #[test]
    fn training_compresses_and_roundtrips() {
        let t = Tokenizer::train(TEXT, 20);
        assert!(t.vocab_size() > 256);
        let ids = t.encode(TEXT);
        assert!(ids.len() < TEXT.len(), "{} !< {}", ids.len(), TEXT.len());
        assert_eq!(t.decode(&ids).unwrap(), TEXT);
        // unseen text still round-trips
        let other = "a zebra ate 42 apples!";
        assert_eq!(t.decode(&t.encode(other)).unwrap(), other);
    }

    #[test]
    fn training_is_deterministic() {
        assert_eq!(Tokenizer::train(TEXT, 30), Tokenizer::train(TEXT, 30));
    }

    #[test]
    fn serialisation_roundtrip_and_validation() {
        let t = Tokenizer::train(TEXT, 15);
        let back = Tokenizer::from_text(&t.to_text()).unwrap();
        assert_eq!(t, back);
        assert!(Tokenizer::from_text("nope\n").is_err());
        assert!(Tokenizer::from_text("foundry-bpe v1\n999 1\n").is_err());
        assert!(Tokenizer::from_text("foundry-bpe v1\n1 x\n").is_err());
        assert!(t.decode(&[t.vocab_size() as u32]).is_err());
    }

    #[test]
    fn merges_do_not_cross_chunks() {
        let t = Tokenizer::train("ab.ab.ab.ab.", 10);
        for id in 256..t.vocab_size() as u32 {
            let p = t.piece(id).unwrap();
            assert!(!p.contains(&b'.') || p.len() == 1, "{:?}", String::from_utf8_lossy(p));
        }
    }
}
