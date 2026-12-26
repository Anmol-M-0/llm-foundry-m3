// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Dependency-free building blocks shared by every Foundry crate.
//!
//! * [`config`]: a strict parser for the TOML subset Foundry configs use.
//! * [`sha256`]: content hashing for artifacts and datasets.
//! * [`json`]: a small JSON writer for manifests and event logs.
//! * [`rng`]: a seeded, portable pseudo-random generator.
//! * [`run`]: run directories, append-only event logs and an artifact index.
//!
//! Nothing here pulls in an external crate: these pieces are small, easy to
//! audit, and keep the build close to the machine.

#![deny(missing_docs)]

pub mod config;
pub mod json;
pub mod rng;
pub mod run;
pub mod sha256;

use std::fmt;

/// Error type used across Foundry crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// Human-readable, actionable description.
    pub message: String,
}

impl Error {
    /// Build an error from any message.
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::new(format!("I/O error: {e}"))
    }
}

/// Result alias using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Shorthand for `Err(Error::new(format!(...)))`.
#[macro_export]
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::Error::new(format!($($arg)*)))
    };
}
