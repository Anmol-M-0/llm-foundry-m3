// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Importer for the decision-only research seed, with content-disjoint splits.
//!
//! The seed's own splits are not usable for evaluation: exact copies of
//! training records appear in its validation, test and OOD splits. This module
//! ignores the seed's in-distribution split labels and re-splits by **content
//! group** (the fact, the tree shape, the graph, the use case, ...), so a group
//! is in exactly one split.
//!
//! It also removes label leaks:
//!
//! * columns computed by the oracle (`is_valid`, `target_rank`,
//!   `subtree_contains_goal`, `feature_note`) are never read into a case;
//! * in tree cases the right child is always called `p<k>` and always listed
//!   first. Nodes are renamed at random, and adjacency lines and child lists
//!   are shuffled. One shortcut remains and needs a new generator to remove:
//!   side branches never have more than one child, so "the goal if listed,
//!   else the child with most children" is always right without any traversal
//!   (`scripts/rule_baselines.py`);
//! * action identifiers are dropped. Options are only their text.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use foundry_core::rng::Rng;
use foundry_core::sha256::{digest_bytes, Sha256};
use foundry_core::{bail, Error, Result};

use crate::synth::S1Case;

/// Version tag of the converted dataset.
pub const DECISIONS_VERSION: &str = "seed-v1.1.0-resplit-1";

/// Split names, in assignment order (`ood` is the seed's structural shift).
pub const SPLITS: [&str; 7] = ["train", "val", "temp", "conf", "risk", "test", "ood"];

/// Cumulative share of content groups for the six in-distribution splits.
const CUMULATIVE: [f64; 6] = [0.70, 0.74, 0.79, 0.85, 0.91, 1.0];

/// Cases kept per family and split (`usize::MAX` = all).
const CAPS: [usize; 7] = [usize::MAX, 100, 200, 400, 400, 500, 500];

/// One converted record.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// Seed `example_id`.
    pub id: String,
    /// Content group (short hash).
    pub group: String,
    /// The decision.
    pub case: S1Case,
}

/// Parse RFC 4180 CSV text (quoted fields may contain commas, quotes, newlines).
pub fn parse_csv(text: &str) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                field.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => row.push(std::mem::take(&mut field)),
            '\r' if !quoted => {}
            '\n' if !quoted => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            c => field.push(c),
        }
    }
    if quoted {
        bail!("csv: unterminated quoted field");
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

struct Table {
    cols: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::new(format!("read {}: {e}", path.display())))?;
        let mut rows = parse_csv(&text)?;
        if rows.is_empty() {
            bail!("{}: empty", path.display());
        }
        let head = rows.remove(0);
        if let Some(i) = rows.iter().position(|r| r.len() != head.len()) {
            bail!("{}: record {} has {} fields, header has {}", path.display(), i + 1, rows[i].len(), head.len());
        }
        Ok(Self { cols: head.into_iter().enumerate().map(|(i, c)| (c, i)).collect(), rows })
    }

    fn col(&self, name: &str) -> Result<usize> {
        self.cols.get(name).copied().ok_or_else(|| Error::new(format!("missing column '{name}'")))
    }
}

fn short_hash(s: &str) -> String {
    let d = digest_bytes(s.as_bytes());
    d.trim_start_matches("sha256:")[..16].to_string()
}

/// Shape of a seed tree, independent of node names and sibling order: for each
/// level of the goal path, how many side branches it has and how many of those
/// continue one step.
fn tree_shape(state: &str) -> String {
    let mut levels: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for l in state.lines().skip(1) {
        let Some((node, kids)) = l.split_once(" -> ") else { continue };
        if let Some(rest) = node.strip_prefix('d') {
            if !rest.ends_with("_leaf") {
                let level = rest.split('_').next().and_then(|x| x.parse().ok()).unwrap_or(0);
                let e = levels.entry(level).or_default();
                e.0 += 1;
                e.1 += (kids != "LEAF") as usize;
            }
        }
    }
    format!("{levels:?}")
}

fn rename_nodes(text: &str, names: &HashMap<String, String>) -> String {
    let mut out = String::new();
    let mut word = String::new();
    let flush = |w: &mut String, out: &mut String| {
        out.push_str(names.get(w.as_str()).unwrap_or(w));
        w.clear();
    };
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Give tree nodes random names and shuffle adjacency lines and child lists.
fn anonymise_tree(state: &str, options: &[String], rng: &mut Rng) -> Result<(String, Vec<String>)> {
    let mut lines = state.lines();
    let head = lines.next().unwrap_or_default().to_string();
    let mut adj: Vec<(String, Vec<String>)> = Vec::new();
    for l in lines {
        let Some((n, k)) = l.split_once(" -> ") else { bail!("tree: bad adjacency line '{l}'") };
        adj.push((n.to_string(), if k == "LEAF" { Vec::new() } else { k.split(',').map(String::from).collect() }));
    }
    if adj.len() > 90 {
        bail!("tree: {} nodes, at most 90 supported", adj.len());
    }
    let mut ids: Vec<usize> = (10..100).collect();
    rng.shuffle(&mut ids);
    let names: HashMap<String, String> = adj.iter().zip(&ids).map(|((n, _), i)| (n.clone(), format!("n{i}"))).collect();
    rng.shuffle(&mut adj);
    let mut s = head;
    for (n, kids) in &mut adj {
        rng.shuffle(kids);
        s.push_str(&format!("\n{n} -> {}", if kids.is_empty() { "LEAF".to_string() } else { kids.join(",") }));
    }
    Ok((rename_nodes(&s, &names), options.iter().map(|o| rename_nodes(o, &names)).collect()))
}

/// The content group of a record; `None` means the family has too few distinct
/// items for a held-out test, so the record may only be used for training.
fn group_key(family: &str, template: &str, source: &str, state: &str, question: &str, options: &[String]) -> Option<String> {
    let mut sorted = options.to_vec();
    sorted.sort();
    match family {
        "mcq_grounded" => Some(source.to_string()),
        "tree_branch" => Some(tree_shape(state)),
        // 9 questions over 3 scenarios in total.
        "multi_question" => None,
        // Two of the three templates have a single fixed text.
        "abstention" if template != "abstain-none_feasible" => None,
        // The state is (nearly) constant; the content is in the options.
        "ranking" | "constrained_choice" => Some(format!("{state}|{question}|{sorted:?}")),
        _ => Some(state.to_string()),
    }
}

/// Exact content of a case, ignoring option order.
pub fn content_key(c: &S1Case) -> String {
    let mut o = c.options.clone();
    o.sort();
    format!("{}\u{1}{}\u{1}{}", c.state, c.question, o.join("\u{1}"))
}

/// Convert the seed's `decisions.csv` and `candidates.csv` (decompressed) into
/// re-split records, one list per entry of [`SPLITS`].
pub fn import(decisions: &Path, candidates: &Path) -> Result<Vec<Vec<Record>>> {
    let cand = Table::read(candidates)?;
    let (ce, ct, cy) = (cand.col("example_id")?, cand.col("action_text")?, cand.col("is_target")?);
    let mut opts: HashMap<&str, (Vec<String>, Vec<usize>)> = HashMap::new();
    for r in &cand.rows {
        let e = opts.entry(&r[ce]).or_default();
        if r[cy] == "1" {
            e.1.push(e.0.len());
        }
        e.0.push(r[ct].clone());
    }
    let dec = Table::read(decisions)?;
    let c = |n: &str| dec.col(n);
    let (id, split, fam, st, ins, tpl, src) = (c("example_id")?, c("split")?, c("task_family")?, c("state_text")?, c("instruction")?, c("template_id")?, c("source_ref")?);

    struct Item {
        rec: Record,
        ood: bool,
        key: Option<String>,
    }
    let mut items: Vec<Item> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for r in &dec.rows {
        let Some((options, targets)) = opts.get(r[id].as_str()) else { bail!("{}: no candidates", r[id]) };
        let [answer] = targets[..] else { bail!("{}: {} targets, expected 1", r[id], targets.len()) };
        if options.iter().collect::<HashSet<_>>().len() != options.len() {
            bail!("{}: duplicate option texts", r[id]);
        }
        let key = group_key(&r[fam], &r[tpl], &r[src], &r[st], &r[ins], options).map(|k| format!("{}|{k}", r[fam]));
        // Dedupe on the original text, before trees are renamed.
        let raw = S1Case { kind: r[fam].clone(), state: r[st].clone(), question: r[ins].clone(), options: options.clone(), answer, true_p_yes: None };
        if !seen.insert(content_key(&raw)) {
            continue;
        }
        let mut case = raw;
        if case.kind == "tree_branch" {
            let mut rng = Rng::derive(1, &r[id]);
            (case.state, case.options) = anonymise_tree(&case.state, &case.options, &mut rng)?;
        }
        let group = short_hash(key.as_deref().unwrap_or(&content_key(&case)));
        items.push(Item { rec: Record { id: r[id].clone(), group, case }, ood: r[split] == "ood", key });
    }

    // Assign whole groups, per family, in hash order.
    let mut groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for i in items.iter().filter(|i| !i.ood && i.key.is_some()) {
        groups.entry(i.rec.case.kind.clone()).or_default().insert(i.rec.group.clone());
    }
    let mut slot: HashMap<(String, String), usize> = HashMap::new();
    for (family, g) in &groups {
        let n = g.len() as f64;
        for (i, h) in g.iter().enumerate() {
            let s = CUMULATIVE.iter().position(|c| (i as f64) < (c * n).round()).unwrap_or(5);
            slot.insert((family.clone(), h.clone()), s);
        }
    }
    let mut out: Vec<Vec<Record>> = vec![Vec::new(); SPLITS.len()];
    let mut used: HashMap<(usize, String), usize> = HashMap::new();
    for i in items {
        let assigned = slot.get(&(i.rec.case.kind.clone(), i.rec.group.clone())).copied();
        let s = match (i.ood, &i.key) {
            (false, None) => 0,
            (false, Some(_)) => assigned.expect("every in-distribution group has a slot"),
            (true, None) => continue,
            // An OOD record is usable only if its content was not trained or calibrated on.
            (true, Some(_)) if assigned.is_none_or(|a| a == 5) => 6,
            (true, Some(_)) => continue,
        };
        let n = used.entry((s, i.rec.case.kind.clone())).or_default();
        if *n < CAPS[s] {
            *n += 1;
            out[s].push(i.rec);
        }
    }
    Ok(out)
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n")
}

fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        match c {
            '\\' => match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(o) => out.push(o),
                None => out.push('\\'),
            },
            c => out.push(c),
        }
    }
    out
}

/// One line per record: `id family group answer state question option...`.
pub fn to_tsv(records: &[Record]) -> String {
    let mut s = String::new();
    for r in records {
        let c = &r.case;
        s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}", r.id, c.kind, r.group, c.answer, esc(&c.state), esc(&c.question)));
        for o in &c.options {
            s.push('\t');
            s.push_str(&esc(o));
        }
        s.push('\n');
    }
    s
}

/// Parse [`to_tsv`] output.
pub fn from_tsv(text: &str) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for (i, l) in text.lines().enumerate() {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 8 {
            bail!("line {}: {} fields, expected at least 8", i + 1, f.len());
        }
        let options: Vec<String> = f[6..].iter().map(|o| unesc(o)).collect();
        let answer: usize = f[3].parse().map_err(|_| Error::new(format!("line {}: bad answer '{}'", i + 1, f[3])))?;
        if answer >= options.len() {
            bail!("line {}: answer {answer} out of range", i + 1);
        }
        out.push(Record {
            id: f[0].into(),
            group: f[2].into(),
            case: S1Case { kind: f[1].into(), state: unesc(f[4]), question: unesc(f[5]), options, answer, true_p_yes: None },
        });
    }
    Ok(out)
}

/// Overlap of one split and family with training.
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    /// Split name.
    pub split: String,
    /// Task family.
    pub family: String,
    /// Cases.
    pub cases: usize,
    /// Distinct content groups among them.
    pub groups: usize,
    /// Cases whose group is in training.
    pub shared_group: usize,
    /// Cases whose exact content (option order ignored) is in training.
    pub shared_content: usize,
}

/// Recompute overlap with training from the converted records themselves.
pub fn audit(splits: &[Vec<Record>]) -> Vec<Overlap> {
    let groups: HashSet<&str> = splits[0].iter().map(|r| r.group.as_str()).collect();
    let content: HashSet<String> = splits[0].iter().map(|r| content_key(&r.case)).collect();
    let mut out = Vec::new();
    for (name, recs) in SPLITS.iter().zip(splits) {
        let mut by: BTreeMap<&str, (Overlap, HashSet<&str>)> = BTreeMap::new();
        for r in recs {
            let e = by.entry(&r.case.kind).or_insert_with(|| {
                (Overlap { split: name.to_string(), family: r.case.kind.clone(), cases: 0, groups: 0, shared_group: 0, shared_content: 0 }, HashSet::new())
            });
            e.0.cases += 1;
            e.1.insert(&r.group);
            if *name != "train" {
                e.0.shared_group += groups.contains(r.group.as_str()) as usize;
                e.0.shared_content += content.contains(&content_key(&r.case)) as usize;
            }
        }
        out.extend(by.into_values().map(|(mut o, g)| {
            o.groups = g.len();
            o
        }));
    }
    out
}

/// Groups that occur in more than one evaluation or calibration split
/// (`test` and `ood` may share: both are only ever tested on).
pub fn cross_split_groups(splits: &[Vec<Record>]) -> usize {
    let mut at: HashMap<&str, BTreeSet<usize>> = HashMap::new();
    for (i, recs) in splits.iter().enumerate() {
        for r in recs {
            at.entry(&r.group).or_default().insert(i.min(5));
        }
    }
    at.values().filter(|s| s.len() > 1).count()
}

/// Markdown table of [`audit`].
pub fn audit_markdown(rows: &[Overlap]) -> String {
    let mut s = String::from("| split | family | cases | distinct groups | group in train | exact content in train |\n|---|---|---|---|---|---|\n");
    for r in rows {
        s.push_str(&format!("| {} | {} | {} | {} | {} | {} |\n", r.split, r.family, r.cases, r.groups, r.shared_group, r.shared_content));
    }
    s
}

/// Import the seed and write one TSV per split plus `DATA.md` into `out`.
/// Returns `(file, sha256)` per split.
pub fn prepare(decisions: &Path, candidates: &Path, out: &Path) -> Result<Vec<(String, String)>> {
    let splits = import(decisions, candidates)?;
    let rows = audit(&splits);
    let leaked: usize = rows.iter().map(|r| r.shared_group + r.shared_content).sum();
    let crossed = cross_split_groups(&splits);
    if leaked + crossed > 0 {
        bail!("re-split is not disjoint: {leaked} overlaps with train, {crossed} groups in several splits");
    }
    std::fs::create_dir_all(out)?;
    let mut files = Vec::new();
    for (name, recs) in SPLITS.iter().zip(&splits) {
        let text = to_tsv(recs);
        let mut h = Sha256::new();
        h.update(text.as_bytes());
        std::fs::write(out.join(format!("{name}.tsv")), &text)?;
        files.push((format!("{name}.tsv"), format!("sha256:{}", foundry_core::sha256::hex(&h.finalize()))));
    }
    let mut md = format!("# Decision data ({DECISIONS_VERSION})\n\nGenerated by `foundry data import-seed`. Do not edit.\n\n| file | sha256 |\n|---|---|\n");
    for (f, d) in &files {
        md.push_str(&format!("| {f} | `{d}` |\n"));
    }
    md.push_str("\n## Overlap audit\n\n");
    md.push_str(&audit_markdown(&rows));
    std::fs::write(out.join("DATA.md"), md)?;
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_quotes_and_newlines() {
        let r = parse_csv("a,b\n\"x, \"\"y\"\"\nz\",2\n").unwrap();
        assert_eq!(r, vec![vec!["a".to_string(), "b".into()], vec!["x, \"y\"\nz".into(), "2".into()]]);
        assert!(parse_csv("\"open").is_err());
    }

    const TREE: &str = "Goal node: p2. Current node: p0. Directed tree adjacency:\np0 -> p1,d0_0\np1 -> p2,d1_0\np2 -> LEAF\nd0_0 -> d0_0_leaf\nd0_0_leaf -> LEAF\nd1_0 -> LEAF";

    #[test]
    fn tree_renaming_hides_the_path_and_keeps_the_answer() {
        let opts = vec!["Take branch to child node d0_0".to_string(), "Take branch to child node p1".to_string()];
        let mut first = 0;
        for seed in 0..200 {
            let (s, o) = anonymise_tree(TREE, &opts, &mut Rng::new(seed)).unwrap();
            assert!(!s.contains("p1") && !s.contains("d0") && !s.contains("_leaf"), "{s}");
            // Walk up from the goal in the renamed tree; it must reach option 1.
            let goal = s.split("Goal node: ").nth(1).unwrap().split('.').next().unwrap().to_string();
            let cur = s.split("Current node: ").nth(1).unwrap().split('.').next().unwrap().to_string();
            let mut node = goal;
            loop {
                let l = s.lines().skip(1).find(|l| l.split_once(" -> ").unwrap().1.split(',').any(|k| k == node)).unwrap();
                let (parent, kids) = l.split_once(" -> ").unwrap();
                if parent == cur {
                    first += kids.starts_with(&node) as usize;
                    break;
                }
                node = parent.to_string();
            }
            assert!(o[1].ends_with(&node));
        }
        assert!((60..140).contains(&first), "right child listed first {first}/200 times");
    }

    #[test]
    fn tree_shape_ignores_sibling_names() {
        let a = "h\np0 -> p1,d0_0,d0_1\nd0_0 -> d0_0_leaf\nd0_1 -> LEAF\nd0_0_leaf -> LEAF";
        let b = "h\np0 -> p1,d0_0,d0_1\nd0_0 -> LEAF\nd0_1 -> d0_1_leaf\nd0_1_leaf -> LEAF";
        assert_eq!(tree_shape(a), tree_shape(b));
        assert_ne!(tree_shape(a), tree_shape(TREE));
    }

    #[test]
    fn import_dedupes_and_separates_groups() {
        let dir = std::env::temp_dir().join(format!("foundry-dec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut d = String::from("example_id,split,task_family,state_text,instruction,template_id,source_ref\n");
        let mut c = String::from("example_id,action_text,is_target,feature_note\n");
        // Every state appears twice under different seed splits.
        for i in 0..400 {
            let sp = ["train", "test", "ood"][i % 3];
            d.push_str(&format!("e{i},{sp},binary_gate,state {},q,t,s\n", i / 2));
            c.push_str(&format!("e{i},Yes,1,LEAK\ne{i},No,0,LEAK\n"));
        }
        std::fs::write(dir.join("d.csv"), d).unwrap();
        std::fs::write(dir.join("c.csv"), c).unwrap();
        let s = import(&dir.join("d.csv"), &dir.join("c.csv")).unwrap();
        assert_eq!(s.iter().map(Vec::len).sum::<usize>(), 200);
        assert_eq!(cross_split_groups(&s), 0);
        assert!(audit(&s).iter().all(|r| r.shared_group + r.shared_content == 0));
        assert!(s.iter().all(|r| !r.is_empty()));
        let tsv = to_tsv(&s[0]);
        assert!(!tsv.contains("LEAK"));
        assert_eq!(from_tsv(&tsv).unwrap(), s[0]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn escaping_round_trips() {
        for s in ["a\\nb", "x\ty\nz", "\\", "\\\\n"] {
            assert_eq!(unesc(&esc(s)), s);
        }
    }
}
