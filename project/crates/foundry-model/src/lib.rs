// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! A small, explicit decoder-only transformer on Burn.
//!
//! Architecture (Llama-style, pre-norm):
//!
//! ```text
//! tokens -> embedding -> [ RMSNorm -> causal MHA (RoPE) -> +residual
//!                          RMSNorm -> SwiGLU MLP        -> +residual ] x n_layers
//!        -> RMSNorm -> logits (weights tied to the embedding by default)
//! ```
//!
//! Attention is written out by hand (projections, reshape to heads, RoPE,
//! scaled scores, causal mask, softmax, weighted sum) rather than hidden
//! behind a library module, so every tensor shape is visible and the
//! inference path can reuse a KV cache. [`ModelConfig::param_count`] computes
//! the parameter count analytically and is checked against Burn's own count.

#![deny(missing_docs)]

pub mod decision;
pub mod sample;

use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};
use foundry_core::config::Config as Cfg;
use foundry_core::json::Json;
use foundry_core::{bail, Result};

/// Hyper-parameters of the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Vocabulary size (must match the tokenizer).
    pub vocab_size: usize,
    /// Residual width.
    pub d_model: usize,
    /// Transformer blocks.
    pub n_layers: usize,
    /// Attention heads (`d_model % n_heads == 0`, head dim even for RoPE).
    pub n_heads: usize,
    /// Hidden width of the SwiGLU MLP.
    pub d_ff: usize,
    /// Longest sequence the RoPE table covers.
    pub max_seq_len: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub norm_eps: f64,
    /// Share embedding and output weights.
    pub tie_embeddings: bool,
}

impl ModelConfig {
    /// The ~100K-parameter reference configuration for a given vocabulary.
    pub fn tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            d_ff: 128,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            tie_embeddings: true,
        }
    }

    /// Read the `[model]` section (vocab size comes from the tokenizer).
    pub fn from_config(c: &Cfg, vocab_size: usize) -> Result<Self> {
        let d = Self::tiny(vocab_size);
        let cfg = Self {
            vocab_size,
            d_model: c.usize_or("model.d_model", d.d_model)?,
            n_layers: c.usize_or("model.n_layers", d.n_layers)?,
            n_heads: c.usize_or("model.n_heads", d.n_heads)?,
            d_ff: c.usize_or("model.d_ff", d.d_ff)?,
            max_seq_len: c.usize_or("model.max_seq_len", d.max_seq_len)?,
            rope_theta: c.f64_or("model.rope_theta", d.rope_theta as f64)? as f32,
            norm_eps: c.f64_or("model.norm_eps", d.norm_eps)?,
            tie_embeddings: c.bool_or("model.tie_embeddings", d.tie_embeddings)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Check the shape constraints.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 || self.d_ff == 0 {
            bail!("model dimensions must all be > 0: {self:?}");
        }
        if self.d_model % self.n_heads != 0 {
            bail!("d_model ({}) must be divisible by n_heads ({})", self.d_model, self.n_heads);
        }
        if (self.d_model / self.n_heads) % 2 != 0 {
            bail!("head dim ({}) must be even for RoPE", self.d_model / self.n_heads);
        }
        if self.max_seq_len < 2 {
            bail!("max_seq_len must be >= 2");
        }
        if !(self.norm_eps > 0.0) || !(self.rope_theta > 0.0) {
            bail!("norm_eps and rope_theta must be > 0");
        }
        Ok(())
    }

    /// Head dimension.
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Exact trainable parameter count, computed from the shapes.
    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let attn = 4 * d * d;
        let mlp = 3 * d * self.d_ff;
        let norms = 2 * d;
        let blocks = self.n_layers * (attn + mlp + norms);
        let embed = self.vocab_size * d;
        let head = if self.tie_embeddings { 0 } else { self.vocab_size * d };
        embed + blocks + d + head
    }

    /// Approximate forward FLOPs per token at context length `t`
    /// (2 x multiply-adds of the matmuls, attention included).
    pub fn flops_per_token(&self, t: usize) -> usize {
        let d = self.d_model;
        let per_layer = 2 * (4 * d * d + 3 * d * self.d_ff) + 2 * 2 * t * d;
        self.n_layers * per_layer + 2 * d * self.vocab_size
    }

    /// JSON description for run manifests.
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("vocab_size", self.vocab_size)
            .with("d_model", self.d_model)
            .with("n_layers", self.n_layers)
            .with("n_heads", self.n_heads)
            .with("d_ff", self.d_ff)
            .with("max_seq_len", self.max_seq_len)
            .with("rope_theta", self.rope_theta)
            .with("norm_eps", self.norm_eps)
            .with("tie_embeddings", self.tie_embeddings)
            .with("param_count", self.param_count())
    }

    /// Build a randomly initialised model on `device`.
    pub fn init(&self, device: &Device) -> Model {
        let d = self.d_model;
        let lin = |i, o| LinearConfig::new(i, o).with_bias(false).init(device);
        let blocks = (0..self.n_layers)
            .map(|_| Block {
                attn_norm: RmsNormConfig::new(d).with_epsilon(self.norm_eps).init(device),
                wq: lin(d, d),
                wk: lin(d, d),
                wv: lin(d, d),
                wo: lin(d, d),
                mlp_norm: RmsNormConfig::new(d).with_epsilon(self.norm_eps).init(device),
                w_gate: lin(d, self.d_ff),
                w_up: lin(d, self.d_ff),
                w_down: lin(self.d_ff, d),
            })
            .collect();
        Model {
            embed: EmbeddingConfig::new(self.vocab_size, d)
                .with_initializer(burn::nn::Initializer::Normal { mean: 0.0, std: 0.02 })
                .init(device),
            blocks,
            final_norm: RmsNormConfig::new(d).with_epsilon(self.norm_eps).init(device),
            lm_head: if self.tie_embeddings { None } else { Some(lin(d, self.vocab_size)) },
            rope: RotaryEncodingConfig::new(self.max_seq_len, self.head_dim())
                .with_theta(self.rope_theta)
                .init(device),
            n_heads: self.n_heads,
        }
    }
}

/// One transformer block.
#[derive(Module, Debug)]
pub struct Block {
    attn_norm: RmsNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    mlp_norm: RmsNorm,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

/// Cached keys/values of one layer, `[batch, heads, positions, head_dim]`.
#[derive(Debug, Clone)]
pub struct LayerCache {
    k: Tensor<4>,
    v: Tensor<4>,
}

/// KV cache for incremental decoding.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    layers: Vec<Option<LayerCache>>,
    len: usize,
}

impl KvCache {
    /// Empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Positions already cached.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The decoder-only language model.
#[derive(Module, Debug)]
pub struct Model {
    embed: Embedding,
    blocks: Vec<Block>,
    final_norm: RmsNorm,
    lm_head: Option<Linear>,
    rope: RotaryEncoding,
    n_heads: usize,
}

impl Block {
    fn attention(&self, x: Tensor<3>, rope: &RotaryEncoding, n_heads: usize, start: usize, cache: Option<&mut Option<LayerCache>>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let hd = d / n_heads;
        let heads = |y: Tensor<3>| y.reshape([b, t, n_heads, hd]).swap_dims(1, 2); // [b, h, t, hd]
        let q = rope.apply(heads(self.wq.forward(x.clone())), start);
        let k_new = rope.apply(heads(self.wk.forward(x.clone())), start);
        let v_new = heads(self.wv.forward(x));

        let (k, v) = match cache {
            Some(slot) => {
                let (k, v) = match slot.take() {
                    Some(c) => (Tensor::cat(vec![c.k, k_new], 2), Tensor::cat(vec![c.v, v_new], 2)),
                    None => (k_new, v_new),
                };
                *slot = Some(LayerCache { k: k.clone(), v: v.clone() });
                (k, v)
            }
            None => (k_new, v_new),
        };
        let total = k.dims()[2];

        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt(); // [b, h, t, total]
        // Query i sits at absolute position start + i and may see keys 0..=start+i.
        let mask = Tensor::<2, Bool>::tril_mask([t, total], (total - t) as i64, &scores.device())
            .unsqueeze::<4>()
            .expand([b, n_heads, t, total]);
        let probs = softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3);
        let out = probs.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
        self.wo.forward(out)
    }

    fn forward(&self, x: Tensor<3>, rope: &RotaryEncoding, n_heads: usize, start: usize, cache: Option<&mut Option<LayerCache>>) -> Tensor<3> {
        let h = x.clone() + self.attention(self.attn_norm.forward(x), rope, n_heads, start, cache);
        let m = self.mlp_norm.forward(h.clone());
        let ff = self.w_down.forward(silu(self.w_gate.forward(m.clone())) * self.w_up.forward(m));
        h + ff
    }
}

impl Model {
    /// Logits for every position: `[batch, seq] -> [batch, seq, vocab]`.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let mut x = self.embed.forward(tokens);
        for block in &self.blocks {
            x = block.forward(x, &self.rope, self.n_heads, 0, None);
        }
        self.logits(x)
    }

    /// Incremental forward: process `tokens` (new positions only) after the
    /// positions already in `cache`, updating it.
    pub fn forward_cached(&self, tokens: Tensor<2, Int>, cache: &mut KvCache) -> Tensor<3> {
        let t = tokens.dims()[1];
        if cache.layers.len() != self.blocks.len() {
            cache.layers = vec![None; self.blocks.len()];
            cache.len = 0;
        }
        let start = cache.len;
        let mut x = self.embed.forward(tokens);
        for (block, slot) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            x = block.forward(x, &self.rope, self.n_heads, start, Some(slot));
        }
        cache.len += t;
        self.logits(x)
    }

    fn logits(&self, x: Tensor<3>) -> Tensor<3> {
        let x = self.final_norm.forward(x);
        match &self.lm_head {
            Some(head) => head.forward(x),
            None => {
                let [b, t, d] = x.dims();
                let w = self.embed.weight.val(); // [vocab, d]
                let vocab = w.dims()[0];
                x.reshape([b * t, d]).matmul(w.transpose()).reshape([b, t, vocab])
            }
        }
    }

    /// Longest context the RoPE table supports.
    pub fn max_seq_len(&self) -> usize {
        self.rope.freq_complex.dims()[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Device {
        let d = Device::flex();
        d.seed(11);
        d
    }

    #[test]
    fn tiny_is_about_100k_params_and_count_matches_burn() {
        let cfg = ModelConfig::tiny(320);
        let model = cfg.init(&device());
        assert!((90_000..=110_000).contains(&cfg.param_count()), "{}", cfg.param_count());
        // Burn also counts the (non-trainable) RoPE table if it is a param; it is a plain tensor here.
        assert_eq!(model.num_params(), cfg.param_count());

        let untied = ModelConfig { tie_embeddings: false, ..cfg.clone() };
        assert_eq!(untied.init(&device()).num_params(), untied.param_count());
    }

    #[test]
    fn output_shape() {
        let dev = device();
        let model = ModelConfig::tiny(300).init(&dev);
        let x = Tensor::<2, Int>::zeros([3, 7], &dev);
        assert_eq!(model.forward(x).dims(), [3, 7, 300]);
    }

    #[test]
    fn causal_future_tokens_do_not_change_past_logits() {
        let dev = device();
        let model = ModelConfig::tiny(50).init(&dev);
        let a = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5]], &dev);
        let b = Tensor::<2, Int>::from_ints([[1, 2, 3, 9, 9]], &dev);
        let la: Vec<f32> = model.forward(a).slice([0..1, 0..3]).into_data().try_into_vec().unwrap();
        let lb: Vec<f32> = model.forward(b).slice([0..1, 0..3]).into_data().try_into_vec().unwrap();
        for (x, y) in la.iter().zip(&lb) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        let dev = device();
        let model = ModelConfig::tiny(40).init(&dev);
        let ids = [3i64, 7, 1, 9, 4, 4, 2];
        let full: Vec<f32> = model.forward(Tensor::<2, Int>::from_ints([ids], &dev)).into_data().try_into_vec().unwrap();

        let mut cache = KvCache::new();
        let mut inc = Vec::new();
        // prefill 3 tokens, then one at a time
        let pre: Vec<f32> = model.forward_cached(Tensor::<2, Int>::from_ints([[ids[0], ids[1], ids[2]]], &dev), &mut cache).into_data().try_into_vec().unwrap();
        inc.extend(pre);
        for &id in &ids[3..] {
            let step: Vec<f32> = model.forward_cached(Tensor::<2, Int>::from_ints([[id]], &dev), &mut cache).into_data().try_into_vec().unwrap();
            inc.extend(step);
        }
        assert_eq!(cache.len(), ids.len());
        assert_eq!(full.len(), inc.len());
        let max_diff = full.iter().zip(&inc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max diff {max_diff}");
    }

    #[test]
    fn config_validation() {
        assert!(ModelConfig { n_heads: 3, ..ModelConfig::tiny(10) }.validate().is_err());
        assert!(ModelConfig { d_model: 36, n_heads: 4, ..ModelConfig::tiny(10) }.validate().is_err()); // head dim 9 is odd
        assert!(ModelConfig::tiny(10).validate().is_ok());
    }
}
