// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Strict parser for the TOML subset used by Foundry experiment files.
//!
//! Supported: `# comments`, `[section]` headers, and `key = value` where value
//! is a basic `"string"`, integer, float, `true`/`false`, or a one-line array
//! of those. Anything else is a parse error with a line number, never silently
//! ignored. Readers consume keys through typed getters, and
//! [`Config::finish`] rejects keys nobody read, so typos fail loudly.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::{bail, Error, Result};

/// A parsed scalar or array value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Basic string.
    Str(String),
    /// Integer.
    Int(i64),
    /// Float.
    Float(f64),
    /// Boolean.
    Bool(bool),
    /// One-line array.
    Arr(Vec<Value>),
}

impl Value {
    fn type_name(&self) -> &'static str {
        match self {
            Value::Str(_) => "string",
            Value::Int(_) => "integer",
            Value::Float(_) => "float",
            Value::Bool(_) => "boolean",
            Value::Arr(_) => "array",
        }
    }
}

/// A parsed config: `section.key -> value` (top-level keys have no prefix).
#[derive(Debug, Default)]
pub struct Config {
    values: BTreeMap<String, (Value, usize)>,
    used: RefCell<BTreeSet<String>>,
}

impl Config {
    /// Parse config text.
    pub fn parse(text: &str) -> Result<Self> {
        let mut values = BTreeMap::new();
        let mut section = String::new();
        for (idx, raw) in text.lines().enumerate() {
            let lineno = idx + 1;
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('[') {
                let Some(name) = rest.strip_suffix(']') else {
                    bail!("line {lineno}: unterminated section header");
                };
                let name = name.trim();
                if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                    bail!("line {lineno}: invalid section name '{name}'");
                }
                section = name.to_string();
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                bail!("line {lineno}: expected 'key = value'");
            };
            let key = key.trim();
            if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                bail!("line {lineno}: invalid key '{key}'");
            }
            let value = parse_value(val.trim()).map_err(|e| Error::new(format!("line {lineno}: {e}")))?;
            let full = if section.is_empty() { key.to_string() } else { format!("{section}.{key}") };
            if values.insert(full.clone(), (value, lineno)).is_some() {
                bail!("line {lineno}: duplicate key '{full}'");
            }
        }
        Ok(Self { values, used: RefCell::new(BTreeSet::new()) })
    }

    /// Read and parse a file.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::new(format!("read {}: {e}", path.display())))?;
        Self::parse(&text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
    }

    fn get(&self, key: &str) -> Option<&Value> {
        self.used.borrow_mut().insert(key.to_string());
        self.values.get(key).map(|(v, _)| v)
    }

    /// Whether `key` is present.
    pub fn has(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// String value, or `default` when absent.
    pub fn str_or(&self, key: &str, default: &str) -> Result<String> {
        match self.get(key) {
            None => Ok(default.to_string()),
            Some(Value::Str(s)) => Ok(s.clone()),
            Some(v) => bail!("'{key}' must be a string, found {}", v.type_name()),
        }
    }

    /// Required string value.
    pub fn str_req(&self, key: &str) -> Result<String> {
        match self.get(key) {
            None => bail!("missing required key '{key}'"),
            Some(Value::Str(s)) => Ok(s.clone()),
            Some(v) => bail!("'{key}' must be a string, found {}", v.type_name()),
        }
    }

    /// Non-negative integer value, or `default` when absent.
    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize> {
        match self.get(key) {
            None => Ok(default),
            Some(Value::Int(i)) if *i >= 0 => Ok(*i as usize),
            Some(Value::Int(i)) => bail!("'{key}' must be >= 0, found {i}"),
            Some(v) => bail!("'{key}' must be an integer, found {}", v.type_name()),
        }
    }

    /// `u64` value, or `default` when absent.
    pub fn u64_or(&self, key: &str, default: u64) -> Result<u64> {
        self.usize_or(key, default as usize).map(|v| v as u64)
    }

    /// Float value (integers accepted), or `default` when absent.
    pub fn f64_or(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(Value::Float(f)) => Ok(*f),
            Some(Value::Int(i)) => Ok(*i as f64),
            Some(v) => bail!("'{key}' must be a number, found {}", v.type_name()),
        }
    }

    /// Boolean value, or `default` when absent.
    pub fn bool_or(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key) {
            None => Ok(default),
            Some(Value::Bool(b)) => Ok(*b),
            Some(v) => bail!("'{key}' must be a boolean, found {}", v.type_name()),
        }
    }

    /// Array of strings, or `default` when absent.
    pub fn strs_or(&self, key: &str, default: &[&str]) -> Result<Vec<String>> {
        match self.get(key) {
            None => Ok(default.iter().map(|s| s.to_string()).collect()),
            Some(Value::Arr(items)) => items
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    other => bail!("'{key}' must contain strings, found {}", other.type_name()),
                })
                .collect(),
            Some(v) => bail!("'{key}' must be an array, found {}", v.type_name()),
        }
    }

    /// Array of numbers (integers are widened), or `default` when absent.
    pub fn f64s_or(&self, key: &str, default: &[f64]) -> Result<Vec<f64>> {
        match self.get(key) {
            None => Ok(default.to_vec()),
            Some(Value::Arr(items)) => items
                .iter()
                .map(|v| match v {
                    Value::Float(f) => Ok(*f),
                    Value::Int(i) => Ok(*i as f64),
                    other => bail!("'{key}' must contain numbers, found {}", other.type_name()),
                })
                .collect(),
            Some(v) => bail!("'{key}' must be an array, found {}", v.type_name()),
        }
    }

    /// Fail if any key was never read: catches typos such as `lerning_rate`.
    pub fn finish(&self) -> Result<()> {
        let used = self.used.borrow();
        let unknown: Vec<String> = self
            .values
            .iter()
            .filter(|(k, _)| !used.contains(*k))
            .map(|(k, (_, line))| format!("'{k}' (line {line})"))
            .collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            bail!("unknown config keys: {}", unknown.join(", "))
        }
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        match c {
            '\\' if in_str && !escaped => {
                escaped = true;
                continue;
            }
            '"' if !escaped => in_str = !in_str,
            '#' if !in_str => return &line[..i],
            _ => {}
        }
        escaped = false;
    }
    line
}

fn parse_value(s: &str) -> std::result::Result<Value, String> {
    if s.is_empty() {
        return Err("missing value".into());
    }
    if let Some(inner) = s.strip_prefix('[') {
        let inner = inner.strip_suffix(']').ok_or("unterminated array (arrays must be on one line)")?;
        let mut items = Vec::new();
        for part in split_array(inner)? {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            items.push(parse_value(part)?);
        }
        return Ok(Value::Arr(items));
    }
    if let Some(inner) = s.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = inner.chars();
        loop {
            match chars.next() {
                None => return Err("unterminated string".into()),
                Some('"') => break,
                Some('\\') => match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    other => return Err(format!("unsupported escape \\{}", other.unwrap_or(' '))),
                },
                Some(c) => out.push(c),
            }
        }
        if !chars.as_str().trim().is_empty() {
            return Err("unexpected text after string".into());
        }
        return Ok(Value::Str(out));
    }
    match s {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        _ => {}
    }
    let clean: String = s.chars().filter(|c| *c != '_').collect();
    if let Ok(i) = clean.parse::<i64>() {
        return Ok(Value::Int(i));
    }
    if let Ok(f) = clean.parse::<f64>() {
        if f.is_finite() {
            return Ok(Value::Float(f));
        }
    }
    Err(format!("cannot parse value '{s}' (strings need double quotes)"))
}

fn split_array(s: &str) -> std::result::Result<Vec<&str>, String> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_str = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        match c {
            '\\' if in_str && !escaped => {
                escaped = true;
                continue;
            }
            '"' if !escaped => in_str = !in_str,
            ',' if !in_str => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            '[' if !in_str => return Err("nested arrays are not supported".into()),
            _ => {}
        }
        escaped = false;
    }
    parts.push(&s[start..]);
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sections_and_types() {
        let c = Config::parse(
            "name = \"x # not a comment\" # comment\nseed = 1_000\n[model]\nd = 64\nlr = 3e-4\non = true\nm = [\"a\", \"b\"]\n",
        )
        .unwrap();
        assert_eq!(c.str_req("name").unwrap(), "x # not a comment");
        assert_eq!(c.u64_or("seed", 0).unwrap(), 1000);
        assert_eq!(c.usize_or("model.d", 0).unwrap(), 64);
        assert!((c.f64_or("model.lr", 0.0).unwrap() - 3e-4).abs() < 1e-12);
        assert!(c.bool_or("model.on", false).unwrap());
        assert_eq!(c.strs_or("model.m", &[]).unwrap(), vec!["a", "b"]);
        c.finish().unwrap();
    }

    #[test]
    fn rejects_unknown_and_bad_values() {
        let c = Config::parse("[train]\nlerning_rate = 1\n").unwrap();
        let _ = c.f64_or("train.learning_rate", 0.1);
        let err = c.finish().unwrap_err().message;
        assert!(err.contains("train.lerning_rate"), "{err}");

        assert!(Config::parse("x = bare").is_err());
        assert!(Config::parse("x = 1\nx = 2").is_err());
        assert!(Config::parse("[bad").is_err());
        let c = Config::parse("n = -1").unwrap();
        assert!(c.usize_or("n", 0).is_err());
        let c = Config::parse("n = \"1\"").unwrap();
        assert!(c.usize_or("n", 0).is_err());
    }
}
