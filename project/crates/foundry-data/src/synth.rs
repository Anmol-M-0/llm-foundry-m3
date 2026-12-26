// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! TinyWorld v2: a deterministic synthetic corpus sized for ~100K-parameter
//! models, with **held-out evaluation domains**.
//!
//! | family     | example                                         | skill                   |
//! |------------|-------------------------------------------------|-------------------------|
//! | `add`      | `3 + 4 = 7`                                     | arithmetic              |
//! | `count`    | `count: 5 6 7 8 9`                              | successor rule          |
//! | `copy`     | `copy: red fox sun \| red fox sun`              | attention / induction   |
//! | `fact`     | `the sun is hot.`                               | memorised facts         |
//! | `sentence` | `a small cat sees the green ball.`              | grammar (loss only)     |
//! | `s1`       | `s1: 3 + 4 = 8 ? correct [A] no [B] yes -> A`   | decisions over options  |
//!
//! # Held-out domains (M2)
//!
//! M1 drew evaluation cases from the same tiny domains as training, so most
//! test prompts were verbatim training lines. v2 partitions every domain
//! *before* generating anything:
//!
//! * `add`: about 20% of the unordered digit pairs `{a, b}` never appear in
//!   training, in any family (not as sums, not inside `s1` states);
//! * `count`: [`HELDOUT_COUNT_STARTS`] never start a training line;
//! * `copy`: about 20% of the word triples never appear in training;
//! * `fact`: [`HELDOUT_FACTS`] never appear in training (they are used only as
//!   states of the `family` decision); the trained facts can only be recalled,
//!   so the `fact` generation task is reported as split `memorized`;
//! * `sentence`: about 20% of (adjective, noun) subjects never appear in training.
//!
//! Evaluation files only use the held-out side ([`Domain::Heldout`]), except
//! where a split says otherwise (`seen` reference tasks, `memorized` facts,
//! and `coin` decisions, whose states are four fixed coins by design: the
//! outcome is random, and what is tested is calibration against the known
//! probability). [`audit`] measures the overlap, and a test pins it at zero.
//!
//! # Decision format
//!
//! Every decision presents its options with stable identifiers, and the
//! answer is the identifier, not the option text:
//!
//! ```text
//! s1: <state> ? <question> [A] <option> [B] <option> ... -> <ID>
//! ```
//!
//! The option order is shuffled per example, so the model has to read what
//! each identifier stands for. Identifiers are single letters, so candidate
//! answers all have the same length (no length bias in scoring).

use std::collections::HashSet;

use foundry_core::rng::Rng;

use crate::TaskCase;

/// Version tag of the generator, recorded in manifests.
pub const DATA_VERSION: &str = "tinyworld-v2";

const COPY_WORDS: &[&str] = &["red", "blue", "green", "cat", "dog", "fox", "sun", "moon", "tree", "rock", "fish", "bird"];
const ADJ: &[&str] = &["small", "big", "red", "green", "quiet", "fast", "old", "young"];
const NOUN: &[&str] = &["cat", "dog", "bird", "fox", "fish", "frog", "child", "robot"];
const VERB: &[&str] = &["sees", "likes", "finds", "chases", "follows", "draws"];
const OBJ: &[&str] = &["ball", "tree", "house", "river", "box", "stone", "song", "map"];
const DET: &[&str] = &["the", "a"];

/// Facts that appear in training (prompt, completion).
pub const FACTS: &[(&str, &str)] = &[
    ("the sun is", " hot."),
    ("the snow is", " cold."),
    ("the sky is", " blue."),
    ("the grass is", " green."),
    ("the night is", " dark."),
    ("the sea is", " deep."),
    ("a stone is", " hard."),
    ("a feather is", " light."),
    ("fire is", " hot."),
    ("ice is", " cold."),
    ("a mouse is", " small."),
    ("a whale is", " big."),
];

/// Facts that never appear in training. They are only used as states of the
/// `family` decision, to test classification of unseen lines.
pub const HELDOUT_FACTS: &[(&str, &str)] = &[
    ("the moon is", " bright."),
    ("a rock is", " heavy."),
    ("the rain is", " wet."),
    ("sand is", " dry."),
    ("a lemon is", " sour."),
    ("honey is", " sweet."),
    ("an ant is", " tiny."),
    ("the wind is", " strong."),
];

/// Counting start points `0..COUNT_STARTS`.
pub const COUNT_STARTS: u64 = 40;

/// Counting starts that never begin a training line.
pub const HELDOUT_COUNT_STARTS: &[u64] = &[3, 11, 17, 24, 30, 36];

/// Families, in the order used by the generator.
pub const FAMILIES: &[&str] = &["add", "count", "copy", "fact", "sentence", "s1"];

/// Coins of the `s1` coin decision and their true probability of `yes`.
pub const COINS: &[(&str, f64)] = &[("red", 0.9), ("blue", 0.7), ("green", 0.5), ("gold", 0.3), ("gray", 0.1)];

/// Options of the `s1` family choice.
pub const FAMILY_OPTIONS: &[&str] = &["add", "count", "copy", "fact", "sentence"];

/// Ordered levels of the `s1` size score.
pub const SIZE_LEVELS: &[&str] = &["low", "medium", "high"];

/// Decision kinds, in generator order.
pub const S1_KINDS: &[&str] = &["correct", "coin", "family", "size"];

/// Level index of a sum for the size score: 0..=5 low, 6..=11 medium, 12.. high.
pub fn size_level(sum: u64) -> usize {
    match sum {
        0..=5 => 0,
        6..=11 => 1,
        _ => 2,
    }
}

/// Which side of the train / held-out partition to draw from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// Content that appears in training.
    Train,
    /// Content that never appears in training.
    Heldout,
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Whether the unordered digit pair `{a, b}` is held out.
pub fn pair_heldout(a: u64, b: u64) -> bool {
    let (x, y) = (a.min(b), a.max(b));
    mix(0xadd0_0000 + x * 10 + y) % 5 == 0
}

/// Whether a copy triple (indices into the copy vocabulary) is held out.
pub fn triple_heldout(w: [usize; 3]) -> bool {
    mix(0xc0b7_0000 + (w[0] * 144 + w[1] * 12 + w[2]) as u64) % 5 == 0
}

/// Whether a sentence subject (adjective, noun) is held out.
pub fn subject_heldout(adj: usize, noun: usize) -> bool {
    mix(0x5e47_0000 + (adj * 8 + noun) as u64) % 5 == 0
}

/// Single-letter identifier of option `i` (`A`, `B`, ...).
pub fn option_id(i: usize) -> String {
    assert!(i < 26, "at most 26 option identifiers");
    ((b'A' + i as u8) as char).to_string()
}

/// A labelled decision example. `options` are in presentation order; the
/// identifier of `options[i]` is [`option_id`]`(i)`.
#[derive(Debug, Clone, PartialEq)]
pub struct S1Case {
    /// `correct`, `coin`, `family` or `size`.
    pub kind: String,
    /// Evidence.
    pub state: String,
    /// Question text, as trained.
    pub question: String,
    /// Option descriptions in presentation order.
    pub options: Vec<String>,
    /// Index of the right (or sampled) answer in `options`.
    pub answer: usize,
    /// True probability of the option `yes`, when known (coin decisions).
    pub true_p_yes: Option<f64>,
}

/// The decision prompt (everything before the answer identifier).
pub fn decision_prompt(state: &str, question: &str, options: &[String]) -> String {
    let mut s = format!("s1: {state} ? {question}");
    for (i, o) in options.iter().enumerate() {
        s.push_str(&format!(" [{}] {o}", option_id(i)));
    }
    s.push_str(" ->");
    s
}

impl S1Case {
    /// The training line for this case.
    pub fn line(&self) -> String {
        format!("{} {}", decision_prompt(&self.state, &self.question, &self.options), option_id(self.answer))
    }

    /// Index of the option `yes`, if any.
    pub fn yes_index(&self) -> Option<usize> {
        self.options.iter().position(|o| o == "yes")
    }

    /// Same case with options presented in `perm` order
    /// (`new.options[i] = old.options[perm[i]]`).
    pub fn permuted(&self, perm: &[usize]) -> S1Case {
        let options = perm.iter().map(|&j| self.options[j].clone()).collect();
        let answer = perm.iter().position(|&j| j == self.answer).expect("perm is a permutation");
        S1Case { options, answer, ..self.clone() }
    }
}

/// Shuffle `opts`, returning the new options and where `answer` went.
fn shuffled(rng: &mut Rng, opts: &[&str], answer: usize) -> (Vec<String>, usize) {
    let mut order: Vec<usize> = (0..opts.len()).collect();
    rng.shuffle(&mut order);
    let options = order.iter().map(|&j| opts[j].to_string()).collect();
    let pos = order.iter().position(|&j| j == answer).unwrap();
    (options, pos)
}

fn digit_pair(rng: &mut Rng, d: Domain) -> (u64, u64) {
    loop {
        let a = rng.below(10);
        let b = rng.below(10);
        if pair_heldout(a, b) == (d == Domain::Heldout) {
            return (a, b);
        }
    }
}

/// One random decision example from domain `d`.
pub fn s1_case(rng: &mut Rng, d: Domain) -> S1Case {
    match rng.index(4) {
        0 => {
            let (a, b) = digit_pair(rng, d);
            let right = rng.index(2) == 0;
            let shown = if right {
                a + b
            } else {
                let off = 1 + rng.below(3);
                if rng.index(2) == 0 || a + b < off { a + b + off } else { a + b - off }
            };
            let (options, answer) = shuffled(rng, &["yes", "no"], if right { 0 } else { 1 });
            S1Case { kind: "correct".into(), state: format!("{a} + {b} = {shown}"), question: "correct".into(), options, answer, true_p_yes: None }
        }
        1 => {
            let (coin, p) = *rng.choose(COINS);
            let yes = rng.f64() < p;
            let (options, answer) = shuffled(rng, &["yes", "no"], if yes { 0 } else { 1 });
            S1Case { kind: "coin".into(), state: format!("coin {coin}"), question: "heads".into(), options, answer, true_p_yes: Some(p) }
        }
        2 => {
            let fam = rng.index(FAMILY_OPTIONS.len());
            let state = line_of(fam, rng, d);
            let (options, answer) = shuffled(rng, FAMILY_OPTIONS, fam);
            S1Case { kind: "family".into(), state, question: "family".into(), options, answer, true_p_yes: None }
        }
        _ => {
            let (a, b) = digit_pair(rng, d);
            let (options, answer) = shuffled(rng, SIZE_LEVELS, size_level(a + b));
            S1Case { kind: "size".into(), state: format!("{a} + {b}"), question: "size".into(), options, answer, true_p_yes: None }
        }
    }
}

/// `n` labelled decision cases from `seed`, drawn from domain `d`.
pub fn s1_cases(seed: u64, n: usize, d: Domain) -> Vec<S1Case> {
    let mut rng = Rng::derive(seed, "tinyworld-s1");
    (0..n).map(|_| s1_case(&mut rng, d)).collect()
}

/// Serialise cases as TSV: kind, state, question, options (`|`-joined), answer index, true p.
pub fn s1_to_tsv(cases: &[S1Case]) -> String {
    let mut s = String::from("# kind\tstate\tquestion\toptions\tanswer\ttrue_p_yes\n");
    for c in cases {
        let p = c.true_p_yes.map(|p| p.to_string()).unwrap_or_default();
        s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\n", c.kind, c.state, c.question, c.options.join("|"), c.answer, p));
    }
    s
}

/// Parse [`s1_to_tsv`] output.
pub fn s1_from_tsv(text: &str) -> foundry_core::Result<Vec<S1Case>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let p: Vec<&str> = line.split('\t').collect();
        let bad = || foundry_core::Error::new(format!("s1 line {}: malformed", i + 1));
        if p.len() != 6 {
            return Err(bad());
        }
        let options: Vec<String> = p[3].split('|').map(String::from).collect();
        let answer: usize = p[4].parse().map_err(|_| bad())?;
        if answer >= options.len() || options.len() > 26 {
            return Err(bad());
        }
        let true_p_yes = if p[5].is_empty() { None } else { Some(p[5].parse().map_err(|_| bad())?) };
        out.push(S1Case { kind: p[0].into(), state: p[1].into(), question: p[2].into(), options, answer, true_p_yes });
    }
    Ok(out)
}

fn add_line(rng: &mut Rng, d: Domain) -> (String, String) {
    let (a, b) = digit_pair(rng, d);
    (format!("{a} + {b} ="), format!(" {}", a + b))
}

fn count_line(rng: &mut Rng, d: Domain) -> (String, String) {
    let s = loop {
        let s = rng.below(COUNT_STARTS);
        if HELDOUT_COUNT_STARTS.contains(&s) == (d == Domain::Heldout) {
            break s;
        }
    };
    (format!("count: {} {} {}", s, s + 1, s + 2), format!(" {} {}", s + 3, s + 4))
}

fn copy_line(rng: &mut Rng, d: Domain) -> (String, String) {
    let w = loop {
        let w = [rng.index(COPY_WORDS.len()), rng.index(COPY_WORDS.len()), rng.index(COPY_WORDS.len())];
        if triple_heldout(w) == (d == Domain::Heldout) {
            break w;
        }
    };
    let words = w.iter().map(|&i| COPY_WORDS[i]).collect::<Vec<_>>().join(" ");
    (format!("copy: {words} |"), format!(" {words}"))
}

fn fact_line(rng: &mut Rng, d: Domain) -> (String, String) {
    let (p, e) = rng.choose(if d == Domain::Train { FACTS } else { HELDOUT_FACTS });
    (p.to_string(), e.to_string())
}

fn sentence_line(rng: &mut Rng, d: Domain) -> String {
    let (a1, n) = loop {
        let a1 = rng.index(ADJ.len());
        let n = rng.index(NOUN.len());
        if subject_heldout(a1, n) == (d == Domain::Heldout) {
            break (a1, n);
        }
    };
    let d1 = rng.choose(DET);
    let v = rng.choose(VERB);
    let d2 = rng.choose(DET);
    let a2 = rng.choose(ADJ);
    let o = rng.choose(OBJ);
    format!("{d1} {} {} {v} {d2} {a2} {o}.", ADJ[a1], NOUN[n])
}

fn line_of(family: usize, rng: &mut Rng, d: Domain) -> String {
    let (p, e) = match family {
        0 => add_line(rng, d),
        1 => count_line(rng, d),
        2 => copy_line(rng, d),
        3 => fact_line(rng, d),
        4 => return sentence_line(rng, d),
        _ => return s1_case(rng, d).line(),
    };
    format!("{p}{e}")
}

/// Generate `lines` training-domain corpus lines (each ending in `\n`) from
/// `seed`. Families are drawn uniformly at random.
pub fn corpus(seed: u64, lines: usize) -> String {
    let mut rng = Rng::derive(seed, "tinyworld-corpus");
    let mut out = String::with_capacity(lines * 24);
    for _ in 0..lines {
        let fam = rng.index(FAMILIES.len());
        out.push_str(&line_of(fam, &mut rng, Domain::Train));
        out.push('\n');
    }
    out
}

/// Generation tasks: `heldout` cases of `add`, `count`, `copy` (never seen in
/// training), `seen` reference cases of the same families, and `memorized`
/// fact recall.
pub fn tasks(seed: u64, heldout: usize, seen: usize) -> Vec<TaskCase> {
    let mut rng = Rng::derive(seed, "tinyworld-tasks");
    let mut out = Vec::new();
    for (split, d, n) in [("heldout", Domain::Heldout, heldout), ("seen", Domain::Train, seen)] {
        for name in ["add", "count", "copy"] {
            for _ in 0..n {
                let (prompt, expected) = match name {
                    "add" => add_line(&mut rng, d),
                    "count" => count_line(&mut rng, d),
                    _ => copy_line(&mut rng, d),
                };
                out.push(TaskCase { kind: name.into(), split: split.into(), prompt, expected });
            }
        }
    }
    for _ in 0..heldout {
        let (prompt, expected) = fact_line(&mut rng, Domain::Train);
        out.push(TaskCase { kind: "fact".into(), split: "memorized".into(), prompt, expected });
    }
    out
}

/// Seeds of the bundled decision splits (temperature, conformal, risk, test).
pub const S1_SPLITS: &[(&str, u64)] = &[("s1_temp", 11), ("s1_conf", 12), ("s1_risk", 13), ("s1_test", 14)];

/// Cases per bundled decision split.
pub const S1_SPLIT_CASES: usize = 1200;

/// The standard bundled dataset.
pub struct Standard {
    /// Training text.
    pub train: String,
    /// Validation text (training domain; measures LM fit, not generalisation).
    pub val: String,
    /// Generation tasks.
    pub tasks: Vec<TaskCase>,
    /// Decision splits `(name, cases)`, all from the held-out domain.
    pub s1: Vec<(String, Vec<S1Case>)>,
}

/// The standard bundled dataset.
pub fn standard() -> Standard {
    Standard {
        train: corpus(1, 16_000),
        val: corpus(2, 1_600),
        tasks: tasks(3, 50, 25),
        s1: S1_SPLITS.iter().map(|(n, s)| (n.to_string(), s1_cases(*s, S1_SPLIT_CASES, Domain::Heldout))).collect(),
    }
}

/// Overlap between evaluation cases and the training corpus.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlapRow {
    /// `task:<kind>/<split>` or `<s1 split>:<kind>`.
    pub name: String,
    /// Cases.
    pub cases: usize,
    /// Cases whose exact text (task line, or decision state + question, or
    /// family-decision state line) occurs in training.
    pub in_train: usize,
}

/// Overlap audit of a dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct Audit {
    /// Training lines.
    pub train_lines: usize,
    /// Distinct training lines.
    pub train_unique: usize,
    /// One row per evaluation group.
    pub rows: Vec<OverlapRow>,
}

/// Measure exact-text overlap of every evaluation case with training.
pub fn audit(train: &str, tasks: &[TaskCase], s1: &[(String, Vec<S1Case>)]) -> Audit {
    let lines: Vec<&str> = train.lines().collect();
    let set: HashSet<&str> = lines.iter().copied().collect();
    // "state ? question" of every training decision line.
    let decided: HashSet<&str> = lines
        .iter()
        .filter_map(|l| l.strip_prefix("s1: "))
        .filter_map(|l| l.find(" [A] ").map(|i| &l[..i]))
        .collect();
    let mut rows: Vec<OverlapRow> = Vec::new();
    let mut bump = |name: String, hit: bool| match rows.iter_mut().find(|r| r.name == name) {
        Some(r) => {
            r.cases += 1;
            r.in_train += hit as usize;
        }
        None => rows.push(OverlapRow { name, cases: 1, in_train: hit as usize }),
    };
    for t in tasks {
        let line = format!("{}{}", t.prompt, t.expected);
        bump(format!("task:{}/{}", t.kind, t.split), set.contains(line.as_str()));
    }
    for (split, cases) in s1 {
        for c in cases {
            let key = format!("{} ? {}", c.state, c.question);
            let hit = decided.contains(key.as_str()) || (c.kind == "family" && set.contains(c.state.as_str()));
            bump(format!("{split}:{}", c.kind), hit);
        }
    }
    Audit { train_lines: lines.len(), train_unique: set.len(), rows }
}

impl Audit {
    /// Markdown table.
    pub fn to_markdown(&self) -> String {
        let mut s = format!(
            "Training lines: {} ({} distinct, {:.1}% duplicates; the domains are small by design).\n\n| group | cases | exact text in training |\n|---|---|---|\n",
            self.train_lines,
            self.train_unique,
            100.0 * (1.0 - self.train_unique as f64 / self.train_lines.max(1) as f64)
        );
        for r in &self.rows {
            s.push_str(&format!("| `{}` | {} | {} ({:.1}%) |\n", r.name, r.cases, r.in_train, 100.0 * r.in_train as f64 / r.cases.max(1) as f64));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_well_formed() {
        assert_eq!(corpus(7, 200), corpus(7, 200));
        assert_ne!(corpus(7, 200), corpus(8, 200));
        let c = corpus(7, 500);
        assert_eq!(c.lines().count(), 500);
        for line in c.lines() {
            assert!(!line.is_empty() && !line.contains('\t'));
        }
    }

    #[test]
    fn partitions_are_nontrivial() {
        let pairs = (0..10u64).flat_map(|a| (0..10u64).map(move |b| (a, b))).filter(|&(a, b)| pair_heldout(a, b)).count();
        assert!((10..=35).contains(&pairs), "{pairs} held-out ordered pairs");
        let n = COPY_WORDS.len();
        let triples = (0..n * n * n).filter(|&i| triple_heldout([i / (n * n), (i / n) % n, i % n])).count();
        assert!((250..=450).contains(&triples), "{triples}");
        let subj = (0..64).filter(|&i| subject_heldout(i / 8, i % 8)).count();
        assert!((6..=20).contains(&subj), "{subj}");
        assert!(pair_heldout(2, 7) == pair_heldout(7, 2), "pairs are unordered");
    }

    #[test]
    fn task_answers_are_correct() {
        for t in tasks(5, 30, 10) {
            match t.kind.as_str() {
                "add" => {
                    let nums: Vec<u64> = t.prompt.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
                    assert_eq!(t.expected, format!(" {}", nums[0] + nums[1]));
                    assert_eq!(pair_heldout(nums[0], nums[1]), t.split == "heldout");
                }
                "count" => {
                    let last: u64 = t.prompt.rsplit(' ').next().unwrap().parse().unwrap();
                    assert_eq!(t.expected, format!(" {} {}", last + 1, last + 2));
                    assert_eq!(HELDOUT_COUNT_STARTS.contains(&(last - 2)), t.split == "heldout");
                }
                "copy" => {
                    let words = t.prompt.trim_start_matches("copy: ").trim_end_matches(" |");
                    assert_eq!(t.expected, format!(" {words}"));
                }
                "fact" => assert!(FACTS.iter().any(|(p, e)| *p == t.prompt && *e == t.expected)),
                other => panic!("unexpected family {other}"),
            }
        }
    }

    #[test]
    fn heldout_evaluation_never_overlaps_training() {
        let train = corpus(1, 16_000);
        let s1: Vec<(String, Vec<S1Case>)> = S1_SPLITS.iter().map(|(n, s)| (n.to_string(), s1_cases(*s, 400, Domain::Heldout))).collect();
        let a = audit(&train, &tasks(3, 50, 25), &s1);
        for r in &a.rows {
            if r.name.contains("/heldout") || (r.name.starts_with("s1_") && !r.name.ends_with(":coin")) {
                assert_eq!(r.in_train, 0, "{r:?}");
            }
            if r.name.ends_with("/memorized") {
                assert_eq!(r.in_train, r.cases, "facts are recall by design: {r:?}");
            }
        }
        assert!(a.rows.iter().any(|r| r.name == "task:copy/seen" && r.in_train > 0));
        // Held-out facts never appear in training at all.
        for (p, e) in HELDOUT_FACTS {
            assert!(!train.contains(&format!("{p}{e}")));
        }
    }

    #[test]
    fn s1_cases_are_consistent_and_roundtrip() {
        let cases = s1_cases(4, 400, Domain::Heldout);
        for c in &cases {
            assert!(c.answer < c.options.len());
            match c.kind.as_str() {
                "correct" => {
                    let n: Vec<u64> = c.state.split(|ch: char| !ch.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
                    assert_eq!(c.options[c.answer] == "yes", n[0] + n[1] == n[2], "{c:?}");
                    assert!(pair_heldout(n[0], n[1]));
                }
                "size" => {
                    let n: Vec<u64> = c.state.split(" + ").map(|x| x.parse().unwrap()).collect();
                    assert_eq!(c.options[c.answer], SIZE_LEVELS[size_level(n[0] + n[1])]);
                }
                "coin" => assert!(c.true_p_yes.is_some() && c.yes_index().is_some()),
                "family" => assert_eq!(c.options.len(), 5),
                k => panic!("{k}"),
            }
        }
        assert_eq!(s1_from_tsv(&s1_to_tsv(&cases)).unwrap(), cases);
        // options really are shuffled
        assert!(cases.iter().any(|c| c.kind == "correct" && c.options[0] == "no"));
        assert!(cases.iter().any(|c| c.kind == "correct" && c.options[0] == "yes"));
        // permutation keeps the answer text
        let c = cases.iter().find(|c| c.kind == "family").unwrap();
        let p = c.permuted(&[4, 3, 2, 1, 0]);
        assert_eq!(p.options[p.answer], c.options[c.answer]);
        // coin frequencies follow the true bias
        let mut rng = Rng::new(1);
        let reds: Vec<S1Case> = (0..4000).map(|_| s1_case(&mut rng, Domain::Train)).filter(|c| c.state == "coin red").collect();
        let yes = reds.iter().filter(|c| c.options[c.answer] == "yes").count() as f64 / reds.len() as f64;
        assert!((yes - 0.9).abs() < 0.06, "{yes}");
    }

    #[test]
    fn decision_line_format() {
        let c = S1Case { kind: "correct".into(), state: "3 + 4 = 8".into(), question: "correct".into(), options: vec!["no".into(), "yes".into()], answer: 0, true_p_yes: None };
        assert_eq!(c.line(), "s1: 3 + 4 = 8 ? correct [A] no [B] yes -> A");
    }

    #[test]
    fn every_family_appears() {
        let c = corpus(1, 2000);
        assert!(c.contains(" + "));
        assert!(c.contains("count: "));
        assert!(c.contains("copy: "));
        assert!(c.contains("the sun is hot."));
        assert!(c.contains("s1: ") && c.contains(" [A] ") && c.contains(" -> "));
        assert!(c.lines().any(|l| l.starts_with("a ") || (l.starts_with("the ") && l.split(' ').count() == 7)));
    }
}
