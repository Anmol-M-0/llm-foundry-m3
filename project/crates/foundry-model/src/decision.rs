// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Decision-only model: scores a caller-supplied set of options.
//!
//! ```text
//! state + question -> shared encoder ----------------------------+
//! option text      -> shared encoder -> cross-attention to it ->  mean pool
//!      -> decision blocks: [ attention over options -> cross-attention -> MLP ] -> score
//! ```
//!
//! The option axis has no positions and no letters, so reordering the options
//! reorders the scores and changes nothing else. Three scorers share the same
//! building blocks so they can be compared:
//!
//! * [`Scorer::Set`]: options attend to each other;
//! * [`Scorer::Independent`]: the same network and parameter count, but each
//!   option attends only to itself;
//! * [`Scorer::Decoder`]: the M2 approach. One causal sequence lists lettered
//!   options and the model predicts the letter.
//!
//! Digits carry a place embedding (units, tens, ..., tenths, ...), so numbers
//! can be compared without learning place value from position.

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, silu, softmax};
use foundry_core::config::Config as Cfg;
use foundry_core::json::Json;
use foundry_core::{bail, Result};

/// Largest option count the decoder has letters for.
pub const MAX_OPTIONS: usize = 32;

/// Special tokens after the tokenizer's vocabulary: separator, then letters.
pub const N_SPECIAL: usize = 1 + MAX_OPTIONS;

/// Number of digit-place classes (0 = not a digit).
pub const N_PLACES: usize = 11;

/// Score given to padding options.
pub const MASKED: f32 = -1e9;

/// How options are scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scorer {
    /// Options attend to each other (no positions).
    Set,
    /// Each option is scored on its own.
    Independent,
    /// Causal model predicting an option letter (M2 approach).
    Decoder,
}

impl Scorer {
    /// Config name.
    pub fn as_str(self) -> &'static str {
        match self {
            Scorer::Set => "set",
            Scorer::Independent => "independent",
            Scorer::Decoder => "decoder",
        }
    }

    /// Parse a config name.
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "set" => Scorer::Set,
            "independent" => Scorer::Independent,
            "decoder" => Scorer::Decoder,
            _ => bail!("model.scorer must be set, independent or decoder, found '{s}'"),
        })
    }
}

/// Hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionConfig {
    /// Tokenizer vocabulary (special tokens are added on top).
    pub vocab_size: usize,
    /// Scorer.
    pub scorer: Scorer,
    /// Width.
    pub d_model: usize,
    /// Attention heads.
    pub n_heads: usize,
    /// MLP width.
    pub d_ff: usize,
    /// Encoder layers (all layers, for the decoder).
    pub n_layers: usize,
    /// Token-level cross-attention layers (0 for the decoder).
    pub n_cross: usize,
    /// Option-level decision blocks (0 for the decoder).
    pub n_decision: usize,
    /// Longest token sequence.
    pub max_seq_len: usize,
}

impl DecisionConfig {
    /// Read the `[model]` section.
    pub fn from_config(c: &Cfg, vocab_size: usize) -> Result<Self> {
        let scorer = Scorer::parse(&c.str_or("model.scorer", "set")?)?;
        let dec = scorer == Scorer::Decoder;
        let cfg = Self {
            vocab_size,
            scorer,
            d_model: c.usize_or("model.d_model", 64)?,
            n_heads: c.usize_or("model.n_heads", 4)?,
            d_ff: c.usize_or("model.d_ff", 128)?,
            n_layers: c.usize_or("model.n_layers", if dec { 4 } else { 2 })?,
            n_cross: c.usize_or("model.n_cross", if dec { 0 } else { 1 })?,
            n_decision: c.usize_or("model.n_decision", if dec { 0 } else { 1 })?,
            max_seq_len: c.usize_or("model.max_seq_len", 1536)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Check the shapes.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_heads == 0 || self.d_ff == 0 || self.n_layers == 0 {
            bail!("model dimensions must all be > 0: {self:?}");
        }
        if self.d_model % self.n_heads != 0 || (self.d_model / self.n_heads) % 2 != 0 {
            bail!("d_model ({}) must be an even multiple of n_heads ({})", self.d_model, self.n_heads);
        }
        if self.scorer == Scorer::Decoder && self.n_cross + self.n_decision > 0 {
            bail!("the decoder scorer has no cross or decision blocks");
        }
        if self.scorer != Scorer::Decoder && (self.n_cross == 0 || self.n_decision == 0) {
            bail!("set and independent scorers need n_cross >= 1 and n_decision >= 1");
        }
        Ok(())
    }

    /// Exact trainable parameter count.
    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let attn = 4 * d * d + d;
        let mlp = 3 * d * self.d_ff + d;
        let head = if self.scorer == Scorer::Decoder { 0 } else { d };
        (self.vocab_size + N_SPECIAL + N_PLACES) * d + (self.n_layers + self.n_cross) * (attn + mlp) + self.n_decision * (2 * attn + mlp) + d + head
    }

    /// `[model]` section text.
    pub fn to_config_text(&self) -> String {
        format!(
            "# foundry decision model architecture\n[model]\nkind = \"decision\"\nvocab_size = {}\nscorer = \"{}\"\nd_model = {}\nn_heads = {}\nd_ff = {}\nn_layers = {}\nn_cross = {}\nn_decision = {}\nmax_seq_len = {}\n",
            self.vocab_size, self.scorer.as_str(), self.d_model, self.n_heads, self.d_ff, self.n_layers, self.n_cross, self.n_decision, self.max_seq_len
        )
    }

    /// JSON description.
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("kind", "decision")
            .with("scorer", self.scorer.as_str())
            .with("vocab_size", self.vocab_size)
            .with("d_model", self.d_model)
            .with("n_heads", self.n_heads)
            .with("d_ff", self.d_ff)
            .with("n_layers", self.n_layers)
            .with("n_cross", self.n_cross)
            .with("n_decision", self.n_decision)
            .with("max_seq_len", self.max_seq_len)
            .with("param_count", self.param_count())
    }

    /// Randomly initialised model.
    pub fn init(&self, device: &Device) -> DecisionModel {
        let d = self.d_model;
        let emb = |n| EmbeddingConfig::new(n, d).with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 }).init(device);
        let attn = || Attention::new(d, self.n_heads, device);
        let mlp = || Mlp::new(d, self.d_ff, device);
        DecisionModel {
            embed: emb(self.vocab_size + N_SPECIAL),
            place: emb(N_PLACES),
            encoder: (0..self.n_layers).map(|_| EncoderBlock { attn: attn(), mlp: mlp() }).collect(),
            cross: (0..self.n_cross).map(|_| EncoderBlock { attn: attn(), mlp: mlp() }).collect(),
            decision: (0..self.n_decision).map(|_| DecisionBlock { among: attn(), read: attn(), mlp: mlp() }).collect(),
            norm: RmsNormConfig::new(d).with_epsilon(1e-5).init(device),
            score: (self.scorer != Scorer::Decoder).then(|| Initializer::Zeros.init([d], device)),
            rope: RotaryEncodingConfig::new(self.max_seq_len, d / self.n_heads).init(device),
            vocab: self.vocab_size,
            decoder: self.scorer == Scorer::Decoder,
            independent: self.scorer == Scorer::Independent,
        }
    }
}

/// Pre-norm multi-head attention with separate queries and keys.
#[derive(Module, Debug)]
pub struct Attention {
    norm: RmsNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    heads: usize,
}

impl Attention {
    fn new(d: usize, heads: usize, device: &Device) -> Self {
        let lin = || LinearConfig::new(d, d).with_bias(false).init(device);
        Self { norm: RmsNormConfig::new(d).with_epsilon(1e-5).init(device), wq: lin(), wk: lin(), wv: lin(), wo: lin(), heads }
    }

    /// `x + attention(norm(x) -> memory)`. `memory = None` is self-attention.
    /// `hide` is true where a query (dim 2) may not see a key (dim 3).
    fn forward(&self, x: Tensor<3>, memory: Option<Tensor<3>>, hide: Tensor<4, Bool>, rope: Option<&RotaryEncoding>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let hd = d / self.heads;
        let n = self.norm.forward(x.clone());
        let m = memory.unwrap_or_else(|| n.clone());
        let s = m.dims()[1];
        let split = |y: Tensor<3>, len: usize| y.reshape([b, len, self.heads, hd]).swap_dims(1, 2);
        let mut q = split(self.wq.forward(n), t);
        let mut k = split(self.wk.forward(m.clone()), s);
        let v = split(self.wv.forward(m), s);
        if let Some(r) = rope {
            q = r.apply(q, 0);
            k = r.apply(k, 0);
        }
        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt();
        let w = softmax(scores.mask_fill(hide.expand([b, self.heads, t, s]), MASKED), 3);
        x + self.wo.forward(w.matmul(v).swap_dims(1, 2).reshape([b, t, d]))
    }
}

/// Pre-norm SwiGLU MLP with a residual.
#[derive(Module, Debug)]
pub struct Mlp {
    norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn new(d: usize, h: usize, device: &Device) -> Self {
        let lin = |i, o| LinearConfig::new(i, o).with_bias(false).init(device);
        Self { norm: RmsNormConfig::new(d).with_epsilon(1e-5).init(device), gate: lin(d, h), up: lin(d, h), down: lin(h, d) }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let n = self.norm.forward(x.clone());
        x + self.down.forward(silu(self.gate.forward(n.clone())) * self.up.forward(n))
    }
}

/// Attention (self or cross) plus MLP.
#[derive(Module, Debug)]
pub struct EncoderBlock {
    attn: Attention,
    mlp: Mlp,
}

/// Attention over options, then cross-attention to the state, then MLP.
#[derive(Module, Debug)]
pub struct DecisionBlock {
    among: Attention,
    read: Attention,
    mlp: Mlp,
}

/// A padded batch of token ids. `place` has the digit-place class per token.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Padded {
    /// Row-major ids, 0 where padded.
    pub ids: Vec<i64>,
    /// Digit-place classes, same shape.
    pub place: Vec<i64>,
    /// True where padded.
    pub pad: Vec<bool>,
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub cols: usize,
}

impl Padded {
    /// Pad `(ids, places)` rows to the longest (at least one column).
    pub fn new(rows: &[(Vec<i64>, Vec<i64>)]) -> Self {
        let cols = rows.iter().map(|r| r.0.len()).max().unwrap_or(0).max(1);
        let mut p = Self { rows: rows.len(), cols, ..Self::default() };
        for (ids, place) in rows {
            let fill = cols - ids.len();
            p.ids.extend(ids);
            p.ids.extend(std::iter::repeat_n(0, fill));
            p.place.extend(place);
            p.place.extend(std::iter::repeat_n(0, fill));
            p.pad.extend(std::iter::repeat_n(false, ids.len()));
            p.pad.extend(std::iter::repeat_n(true, fill));
        }
        p
    }

    fn ints(v: &[i64], shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
        Tensor::<1, Int>::from_ints(v, device).reshape(shape)
    }
}

/// Model input for a batch of decisions.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionInput {
    /// State and options separately: `options` has `batch * slots` rows.
    Split {
        /// State + question tokens, one row per decision.
        context: Padded,
        /// Option tokens; absent options are all padding.
        options: Padded,
        /// Option slots per decision.
        slots: usize,
    },
    /// One prompt per decision (decoder), with its option count.
    Prompt {
        /// Whole prompts.
        prompt: Padded,
        /// Options of each decision.
        counts: Vec<usize>,
    },
}

/// Digit-place class of every byte of `text`: 1.. for units, tens, ... (capped
/// at 7) and 8.. for tenths, hundredths, further (capped at 10); 0 otherwise.
/// Digits glued to letters (`n42`, `p95`, `H2O`) are names, not quantities.
pub fn digit_places(text: &str) -> Vec<i64> {
    let b = text.as_bytes();
    let mut out = vec![0; b.len()];
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let name = start > 0 && (b[start - 1].is_ascii_alphabetic() || b[start - 1] == b'_');
        if !name {
            for (j, o) in out[start..i].iter_mut().enumerate() {
                *o = (i - start - j).min(7) as i64;
            }
        }
        if !name && i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
            let frac = i + 1;
            i = frac;
            while i < b.len() && b[i].is_ascii_digit() {
                out[i] = (8 + i - frac).min(10) as i64;
                i += 1;
            }
        }
    }
    out
}

/// The decision model.
#[derive(Module, Debug)]
pub struct DecisionModel {
    embed: Embedding,
    place: Embedding,
    encoder: Vec<EncoderBlock>,
    cross: Vec<EncoderBlock>,
    decision: Vec<DecisionBlock>,
    norm: RmsNorm,
    score: Option<Param<Tensor<1>>>,
    rope: RotaryEncoding,
    vocab: usize,
    decoder: bool,
    independent: bool,
}

impl DecisionModel {
    fn tokens(&self, p: &Padded, device: &Device) -> Tensor<3> {
        let shape = [p.rows, p.cols];
        self.embed.forward(Padded::ints(&p.ids, shape, device)) + self.place.forward(Padded::ints(&p.place, shape, device))
    }

    fn hide(pad: &[bool], rows: usize, cols: usize, device: &Device) -> Tensor<4, Bool> {
        Tensor::<1, Bool>::from_data(TensorData::new(pad.to_vec(), [pad.len()]), device).reshape([rows, 1, 1, cols])
    }

    fn encode(&self, p: &Padded, hide: &Tensor<4, Bool>, device: &Device) -> Tensor<3> {
        let mut x = self.tokens(p, device);
        for b in &self.encoder {
            x = b.mlp.forward(b.attn.forward(x, None, hide.clone(), Some(&self.rope)));
        }
        x
    }

    /// Option scores `[batch, slots]`; absent options get [`MASKED`].
    pub fn forward(&self, input: &DecisionInput, device: &Device) -> Tensor<2> {
        match input {
            DecisionInput::Split { context, options, slots } => self.forward_split(context, options, *slots, device),
            DecisionInput::Prompt { prompt, counts } => self.forward_prompt(prompt, counts, false, device).0,
        }
    }

    /// Decoder only: option scores plus the next-token cross-entropy over the
    /// whole prompt, which M2 trained together with the decision loss.
    pub fn forward_with_lm(&self, prompt: &Padded, counts: &[usize], device: &Device) -> (Tensor<2>, Tensor<1>) {
        let (s, lm) = self.forward_prompt(prompt, counts, true, device);
        (s, lm.expect("requested above"))
    }

    fn next_token_loss(&self, x: Tensor<3>, p: &Padded, device: &Device) -> Tensor<1> {
        let [b, t, d] = x.dims();
        let n = t - 1;
        let logits = self.norm.forward(x.slice([0..b, 0..n, 0..d])).reshape([b * n, d]).matmul(self.embed.weight.val().transpose());
        let next: Vec<i64> = p.ids.chunks(t).flat_map(|r| r[1..].iter().copied()).collect();
        let real: Vec<f32> = p.pad.chunks(t).flat_map(|r| r[1..].iter().map(|q| if *q { 0.0 } else { 1.0 })).collect();
        let count = real.iter().sum::<f32>().max(1.0);
        let lp = log_softmax(logits, 1).gather(1, Tensor::<1, Int>::from_ints(next.as_slice(), device).reshape([b * n, 1]));
        (lp * Tensor::<1>::from_floats(real.as_slice(), device).reshape([b * n, 1])).sum().neg() / count
    }

    fn forward_split(&self, context: &Padded, options: &Padded, n: usize, device: &Device) -> Tensor<2> {
        let (b, to) = (context.rows, options.cols);
        let ctx_hide = Self::hide(&context.pad, b, context.cols, device);
        let opt_hide = Self::hide(&options.pad, b * n, to, device);
        let ctx = self.encode(context, &ctx_hide, device);
        let opt = self.encode(options, &opt_hide, device);
        let d = ctx.dims()[2];

        // Every option token reads the state.
        let mut x = opt.reshape([b, n * to, d]);
        for c in &self.cross {
            x = c.mlp.forward(c.attn.forward(x, Some(ctx.clone()), ctx_hide.clone(), None));
        }
        // Mean over each option's real tokens.
        let keep: Vec<f32> = options.pad.iter().map(|p| if *p { 0.0 } else { 1.0 }).collect();
        let absent: Vec<bool> = keep.chunks(to).map(|r| r.iter().all(|k| *k == 0.0)).collect();
        let norm: Vec<f32> = keep.chunks(to).flat_map(|r| {
            let s = r.iter().sum::<f32>().max(1.0);
            r.iter().map(move |k| k / s)
        }).collect();
        let w = Tensor::<1>::from_floats(norm.as_slice(), device).reshape([b * n, to, 1]);
        let mut h = (x.reshape([b * n, to, d]) * w).sum_dim(1).reshape([b, n, d]);

        let among_hide = if self.independent {
            let own: Vec<bool> = (0..n * n).map(|i| i / n != i % n).collect();
            Tensor::<1, Bool>::from_data(TensorData::new(own, [n * n]), device).reshape([1, 1, n, n])
        } else {
            Self::hide(&absent, b, n, device)
        };
        for blk in &self.decision {
            h = blk.among.forward(h, None, among_hide.clone().expand([b, 1, if self.independent { n } else { 1 }, n]), None);
            h = blk.mlp.forward(blk.read.forward(h, Some(ctx.clone()), ctx_hide.clone(), None));
        }
        let w = self.score.as_ref().expect("split scorers have a score head").val();
        let s = self.norm.forward(h).reshape([b * n, d]).matmul(w.reshape([d, 1])).reshape([b, n]);
        s.mask_fill(Tensor::<1, Bool>::from_data(TensorData::new(absent, [b * n]), device).reshape([b, n]), MASKED)
    }

    fn forward_prompt(&self, p: &Padded, counts: &[usize], lm: bool, device: &Device) -> (Tensor<2>, Option<Tensor<1>>) {
        let (b, t) = (p.rows, p.cols);
        // Prompts are padded on the right, so the causal mask also hides padding.
        let hide = Tensor::<2, Bool>::tril_mask([t, t], 0, device).reshape([1, 1, t, t]);
        let x = self.encode(p, &hide, device);
        let d = x.dims()[2];
        let lm = lm.then(|| self.next_token_loss(x.clone(), p, device));
        let last: Vec<i64> = p.pad.chunks(t).map(|r| r.iter().filter(|q| !**q).count() as i64 - 1).collect();
        let idx = Tensor::<1, Int>::from_ints(last.as_slice(), device).reshape([b, 1, 1]).expand([b, 1, d]);
        let h = self.norm.forward(x.gather(1, idx)).reshape([b, d]);
        let n = counts.iter().copied().max().unwrap_or(1);
        let letters = self.embed.weight.val().slice([self.vocab + 1..self.vocab + 1 + n, 0..d]);
        let absent: Vec<bool> = counts.iter().flat_map(|c| (0..n).map(move |i| i >= *c)).collect();
        let s = h.matmul(letters.transpose()).mask_fill(Tensor::<1, Bool>::from_data(TensorData::new(absent, [b * n]), device).reshape([b, n]), MASKED);
        (s, lm)
    }

    /// Longest supported sequence.
    pub fn max_seq_len(&self) -> usize {
        self.rope.freq_complex.dims()[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(scorer: Scorer) -> DecisionConfig {
        let dec = scorer == Scorer::Decoder;
        DecisionConfig { vocab_size: 50, scorer, d_model: 32, n_heads: 4, d_ff: 48, n_layers: 2, n_cross: !dec as usize, n_decision: !dec as usize, max_seq_len: 64 }
    }

    fn row(v: &[i64]) -> (Vec<i64>, Vec<i64>) {
        (v.to_vec(), vec![0; v.len()])
    }

    /// The score head starts at zero; make it non-trivial.
    fn model(scorer: Scorer, dev: &Device) -> DecisionModel {
        dev.seed(3);
        let mut m = cfg(scorer).init(dev);
        if m.score.is_some() {
            m.score = Some(Initializer::Normal { mean: 0.0, std: 1.0 }.init([32], dev));
        }
        m
    }

    fn scores(m: &DecisionModel, ctx: &[i64], opts: &[&[i64]], slots: usize, dev: &Device) -> Vec<f32> {
        let mut o: Vec<_> = opts.iter().map(|o| row(o)).collect();
        o.resize(slots, row(&[]));
        let input = DecisionInput::Split { context: Padded::new(&[row(ctx)]), options: Padded::new(&o), slots };
        m.forward(&input, dev).into_data().try_into_vec().unwrap()
    }

    #[test]
    fn param_count_matches_burn() {
        for s in [Scorer::Set, Scorer::Independent, Scorer::Decoder] {
            let c = cfg(s);
            assert_eq!(c.init(&Device::flex()).num_params(), c.param_count(), "{s:?}");
        }
        assert_eq!(cfg(Scorer::Set).param_count(), cfg(Scorer::Independent).param_count());
    }

    #[test]
    fn scores_follow_the_options_when_reordered() {
        let dev = Device::flex();
        for s in [Scorer::Set, Scorer::Independent] {
            let m = model(s, &dev);
            let a = scores(&m, &[1, 2, 3], &[&[4, 5], &[6], &[7, 8, 9]], 3, &dev);
            let b = scores(&m, &[1, 2, 3], &[&[7, 8, 9], &[4, 5], &[6]], 3, &dev);
            for (x, y) in [(a[0], b[1]), (a[1], b[2]), (a[2], b[0])] {
                assert!((x - y).abs() < 1e-4, "{s:?}: {a:?} vs {b:?}");
            }
            assert!((a[0] - a[1]).abs() > 1e-3);
        }
    }

    #[test]
    fn padding_changes_nothing() {
        let dev = Device::flex();
        let m = model(Scorer::Set, &dev);
        let a = scores(&m, &[1, 2, 3], &[&[4, 5], &[6]], 2, &dev);
        let input = DecisionInput::Split {
            context: Padded::new(&[row(&[1, 2, 3]), row(&[9; 12])]),
            options: Padded::new(&[row(&[4, 5]), row(&[6]), row(&[]), row(&[1; 7]), row(&[2]), row(&[3])]),
            slots: 3,
        };
        let b: Vec<f32> = m.forward(&input, &dev).into_data().try_into_vec().unwrap();
        assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4, "{a:?} {b:?}");
        assert_eq!(b[2], MASKED);
    }

    #[test]
    fn only_the_set_scorer_sees_the_other_options() {
        let dev = Device::flex();
        for (s, changes) in [(Scorer::Set, true), (Scorer::Independent, false)] {
            let m = model(s, &dev);
            let a = scores(&m, &[1, 2, 3], &[&[4, 5], &[6]], 2, &dev);
            let b = scores(&m, &[1, 2, 3], &[&[4, 5], &[30, 31]], 2, &dev);
            assert_eq!((a[0] - b[0]).abs() > 1e-4, changes, "{s:?}: {a:?} {b:?}");
        }
    }

    #[test]
    fn decoder_ignores_right_padding() {
        let dev = Device::flex();
        let m = model(Scorer::Decoder, &dev);
        let one = DecisionInput::Prompt { prompt: Padded::new(&[row(&[1, 2, 3])]), counts: vec![2] };
        let two = DecisionInput::Prompt { prompt: Padded::new(&[row(&[1, 2, 3]), row(&[4; 9])]), counts: vec![2, 3] };
        let a: Vec<f32> = m.forward(&one, &dev).into_data().try_into_vec().unwrap();
        let b: Vec<f32> = m.forward(&two, &dev).into_data().try_into_vec().unwrap();
        assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
        assert_eq!(b[2], MASKED);
    }

    #[test]
    fn untrained_lm_loss_is_near_uniform_and_ignores_padding() {
        let dev = Device::flex();
        let m = model(Scorer::Decoder, &dev);
        let (short, long) = (row(&[3, 5, 7, 9]), row(&[1, 2, 3, 4, 5, 6, 7, 8]));
        let loss = |rows: &[(Vec<i64>, Vec<i64>)]| {
            let p = Padded::new(rows);
            let counts = vec![2; rows.len()];
            let (s, l) = m.forward_with_lm(&p, &counts, &dev);
            // Asking for the text loss must not change the scores.
            let plain = m.forward(&DecisionInput::Prompt { prompt: p, counts }, &dev);
            assert!((s - plain).abs().max().into_scalar::<f32>() < 1e-6);
            l.into_scalar::<f32>()
        };
        let (a, b, both) = (loss(&[short.clone()]), loss(&[long.clone()]), loss(&[short, long]));
        let uniform = ((cfg(Scorer::Decoder).vocab_size + N_SPECIAL) as f32).ln();
        assert!((a - uniform).abs() < 0.5, "{a} vs {uniform}");
        // 3 and 7 predicted tokens: the batch is their token-weighted mean.
        assert!((both - (3.0 * a + 7.0 * b) / 10.0).abs() < 1e-4, "{both}");
    }

    #[test]
    fn digit_place_classes() {
        assert_eq!(digit_places("a 120"), [0, 0, 3, 2, 1]);
        assert_eq!(digit_places("0.329;"), [1, 0, 8, 9, 10, 0]);
        assert_eq!(digit_places("n42"), [0, 0, 0]);
        assert_eq!(digit_places("=7."), [0, 1, 0]);
    }
}
