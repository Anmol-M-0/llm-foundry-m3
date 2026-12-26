// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Token sampling and autoregressive generation.
//!
//! Sampling runs on the host over the last position's logits with Foundry's
//! own seeded RNG, so a given (model, prompt, settings, seed) always produces
//! the same text on every backend that computes the same logits.

use burn::prelude::*;
use foundry_core::rng::Rng;
use foundry_core::{bail, Result};

use crate::{KvCache, Model};

/// Decoding settings.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    /// 0 means greedy (argmax).
    pub temperature: f32,
    /// Keep only the k most likely tokens (0 = off).
    pub top_k: usize,
    /// Keep the smallest set whose probability reaches p (1.0 = off).
    pub top_p: f32,
}

impl SamplerConfig {
    /// Greedy decoding.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0 }
    }

    /// Check ranges.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature >= 0.0) || !self.temperature.is_finite() {
            bail!("temperature must be >= 0");
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            bail!("top_p must be in (0, 1]");
        }
        Ok(())
    }
}

/// Pick one token id from a logit vector.
pub fn sample(logits: &[f32], cfg: &SamplerConfig, rng: &mut Rng) -> u32 {
    assert!(!logits.is_empty());
    if cfg.temperature == 0.0 {
        return argmax(logits) as u32;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    if cfg.top_k > 0 {
        idx.truncate(cfg.top_k);
    }
    let max = logits[idx[0]];
    let mut probs: Vec<f64> = idx.iter().map(|&i| (((logits[i] - max) / cfg.temperature) as f64).exp()).collect();
    let total: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    if cfg.top_p < 1.0 {
        let mut acc = 0.0;
        let mut keep = probs.len();
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if acc >= cfg.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        idx.truncate(keep);
        let total: f64 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= total);
    }
    let r = rng.f64();
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if r < acc {
            return idx[i] as u32;
        }
    }
    *idx.last().unwrap() as u32
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Result of [`generate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// Newly generated ids (the stop token, if hit, is included).
    pub tokens: Vec<u32>,
    /// Whether generation ended on a stop token.
    pub stopped: bool,
}

/// Generate up to `max_new` tokens after `prompt`, stopping after any token
/// for which `is_stop` returns true. Uses the KV cache; when the context
/// window fills, the cache is rebuilt from the most recent half window.
pub fn generate(
    model: &Model,
    prompt: &[u32],
    max_new: usize,
    cfg: &SamplerConfig,
    rng: &mut Rng,
    is_stop: impl Fn(u32) -> bool,
    device: &Device,
) -> Result<Generation> {
    cfg.validate()?;
    if prompt.is_empty() {
        bail!("prompt must contain at least one token");
    }
    let window = model.max_seq_len();
    let mut context: Vec<u32> = prompt.to_vec();
    if context.len() > window {
        context.drain(..context.len() - window);
    }
    let mut cache = KvCache::new();
    let mut logits = last_logits(model, &context, &mut cache, device)?;
    let mut out = Vec::new();
    for _ in 0..max_new {
        let next = sample(&logits, cfg, rng);
        out.push(next);
        context.push(next);
        if is_stop(next) {
            return Ok(Generation { tokens: out, stopped: true });
        }
        if cache.len() + 1 > window {
            let keep = window / 2;
            let recent = context[context.len() - keep..].to_vec();
            cache = KvCache::new();
            logits = last_logits(model, &recent, &mut cache, device)?;
        } else {
            logits = last_logits(model, &[next], &mut cache, device)?;
        }
    }
    Ok(Generation { tokens: out, stopped: false })
}

fn last_logits(model: &Model, ids: &[u32], cache: &mut KvCache, device: &Device) -> Result<Vec<f32>> {
    let t = ids.len();
    let data: Vec<i64> = ids.iter().map(|&i| i as i64).collect();
    let input = Tensor::<1, Int>::from_ints(data.as_slice(), device).reshape([1, t]);
    let logits = model.forward_cached(input, cache);
    let [_, _, v] = logits.dims();
    logits
        .slice([0..1, t - 1..t, 0..v])
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| foundry_core::Error::new(format!("read logits: {e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelConfig;

    #[test]
    fn greedy_is_argmax_and_filters_work() {
        let logits = [0.1, 3.0, 2.9, -1.0];
        let mut rng = Rng::new(0);
        assert_eq!(sample(&logits, &SamplerConfig::greedy(), &mut rng), 1);
        let k1 = SamplerConfig { temperature: 1.0, top_k: 1, top_p: 1.0 };
        for _ in 0..20 {
            assert_eq!(sample(&logits, &k1, &mut rng), 1);
        }
        let p = SamplerConfig { temperature: 1.0, top_k: 0, top_p: 0.6 };
        for _ in 0..50 {
            let s = sample(&logits, &p, &mut rng);
            assert!(s == 1 || s == 2, "{s}");
        }
        assert!(SamplerConfig { temperature: -1.0, top_k: 0, top_p: 1.0 }.validate().is_err());
        assert!(SamplerConfig { temperature: 1.0, top_k: 0, top_p: 0.0 }.validate().is_err());
    }

    #[test]
    fn generation_is_seeded_and_respects_limits() {
        let dev = Device::flex();
        dev.seed(5);
        let cfg = ModelConfig { max_seq_len: 8, ..ModelConfig::tiny(30) };
        let model = cfg.init(&dev);
        let s = SamplerConfig { temperature: 1.0, top_k: 0, top_p: 1.0 };
        let a = generate(&model, &[1, 2, 3], 20, &s, &mut Rng::new(9), |_| false, &dev).unwrap();
        let b = generate(&model, &[1, 2, 3], 20, &s, &mut Rng::new(9), |_| false, &dev).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.tokens.len(), 20, "window rollover must keep generating");
        assert!(!a.stopped);
        let g = generate(&model, &[1], 50, &s, &mut Rng::new(1), |t| t == a.tokens[0] || t < 30, &dev).unwrap();
        assert!(g.stopped && g.tokens.len() == 1);
        assert!(generate(&model, &[], 1, &s, &mut Rng::new(1), |_| false, &dev).is_err());
    }
}
