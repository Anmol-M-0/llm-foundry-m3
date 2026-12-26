// Copyright 2026 Anmol-M-0 (amaniyar000@gmail.com)
// SPDX-License-Identifier: Apache-2.0

//! Memory layer: fslabsallocator as the process allocator, plus measurement.
//!
//! A binary opts in with one line:
//!
//! ```ignore
//! foundry_mem::install_global_allocator!();
//! ```
//!
//! Every tensor buffer, token vector and batch the CPU backend allocates then
//! goes through fslabsallocator's size-classed slabs and per-thread caches.
//! [`MemoryMeter`] samples allocator statistics (cheap enough per training
//! step at the default interval) and [`release_unused`] returns freed memory
//! to the OS between phases (train -> eval -> generate).

#![deny(missing_docs)]

pub use fslabsallocator::Fslabs;

/// The allocator [`install_global_allocator!`] installs: fslabsallocator, or
/// the system allocator with the `system-allocator` feature.
#[cfg(not(feature = "system-allocator"))]
pub type GlobalImpl = Fslabs;
/// The allocator [`install_global_allocator!`] installs: fslabsallocator, or
/// the system allocator with the `system-allocator` feature.
#[cfg(feature = "system-allocator")]
pub type GlobalImpl = std::alloc::System;

/// Value of the installed allocator.
#[cfg(not(feature = "system-allocator"))]
pub const GLOBAL: GlobalImpl = Fslabs;
/// Value of the installed allocator.
#[cfg(feature = "system-allocator")]
pub const GLOBAL: GlobalImpl = std::alloc::System;

/// Name of the allocator this build installs.
pub const ALLOCATOR_NAME: &str = if cfg!(feature = "system-allocator") { "system" } else { "fslabsallocator" };

/// Declare the process allocator ([`GlobalImpl`]) as the `#[global_allocator]`
/// of the calling crate. Use it once, in a binary (or test) crate.
#[macro_export]
macro_rules! install_global_allocator {
    () => {
        #[global_allocator]
        static FOUNDRY_GLOBAL_ALLOCATOR: $crate::GlobalImpl = $crate::GLOBAL;
    };
}

/// Peak resident set size of this process (`VmHWM`), in bytes. Independent
/// of the allocator, so it is the fair number for comparisons. `None` where
/// `/proc` is unavailable.
pub fn peak_rss() -> Option<usize> {
    proc_kib("/proc/self/status", "VmHWM:")
}

/// Current resident set size (`VmRSS`), in bytes.
pub fn current_rss() -> Option<usize> {
    proc_kib("/proc/self/status", "VmRSS:")
}

fn proc_kib(path: &str, key: &str) -> Option<usize> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().find(|l| l.starts_with(key))?;
    let kib: usize = line[key.len()..].trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib * 1024)
}

/// A point-in-time view of the allocator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemSnapshot {
    /// Bytes handed out to the program.
    pub allocated: usize,
    /// Bytes in spans/runs currently in use (includes slab slack).
    pub active: usize,
    /// Bytes mapped from the OS.
    pub mapped: usize,
}

impl MemSnapshot {
    /// Read current statistics. Only meaningful when fslabsallocator is the
    /// global allocator; otherwise every field reads zero or near zero.
    pub fn now() -> Self {
        let s = fslabsallocator_ctl::snapshot();
        Self { allocated: s.allocated, active: s.active, mapped: s.mapped }
    }

    /// Whether fslabsallocator appears to be serving allocations.
    pub fn allocator_active() -> bool {
        if cfg!(feature = "system-allocator") {
            return false;
        }
        let probe = vec![0u8; 1 << 16];
        let live = Self::now().allocated >= probe.len();
        drop(probe);
        live
    }
}

/// Tracks peak allocator usage over a phase.
#[derive(Debug, Clone, Default)]
pub struct MemoryMeter {
    start: MemSnapshot,
    peak: MemSnapshot,
    samples: u64,
}

impl MemoryMeter {
    /// Start measuring from the current state.
    pub fn start() -> Self {
        let s = MemSnapshot::now();
        Self { start: s, peak: s, samples: 1 }
    }

    /// Take a sample and update the peaks; returns the sample.
    pub fn sample(&mut self) -> MemSnapshot {
        let s = MemSnapshot::now();
        self.peak.allocated = self.peak.allocated.max(s.allocated);
        self.peak.active = self.peak.active.max(s.active);
        self.peak.mapped = self.peak.mapped.max(s.mapped);
        self.samples += 1;
        s
    }

    /// State at [`MemoryMeter::start`].
    pub fn start_snapshot(&self) -> MemSnapshot {
        self.start
    }

    /// Peak of each field across samples.
    pub fn peak(&self) -> MemSnapshot {
        self.peak
    }

    /// Number of samples taken.
    pub fn samples(&self) -> u64 {
        self.samples
    }
}

/// Allocator-level counters for one phase, or `None` under the system allocator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseReport {
    /// Peak bytes mapped from the OS during the phase.
    pub peak_mapped: usize,
    /// Peak bytes active (segment units in use plus huge blocks).
    pub peak_active: usize,
    /// `1 - allocated / active` at the end of the phase.
    pub internal_fragmentation: f64,
    /// `1 - active / mapped` at the end of the phase.
    pub retained_fraction: f64,
    /// Segments mapped so far (process lifetime).
    pub segments_mapped: usize,
    /// Huge requests served from the cache so far.
    pub huge_cache_hits: usize,
}

/// Read the allocator's peaks and fragmentation for the phase that started at
/// the last [`start_phase`], or `None` when fslabsallocator is not installed.
pub fn phase_report() -> Option<PhaseReport> {
    if !MemSnapshot::allocator_active() {
        return None;
    }
    let c = fslabsallocator_ctl::counters();
    let f = fslabsallocator_ctl::fragmentation();
    Some(PhaseReport {
        peak_mapped: c.peak_mapped,
        peak_active: c.peak_active,
        internal_fragmentation: f.internal,
        retained_fraction: f.retained,
        segments_mapped: c.segments_mapped,
        huge_cache_hits: c.huge_cache_hits,
    })
}

/// Allocator settings for foundry's training and evaluation workload, in
/// `FSLABS_CONF` syntax. Measured on `configs/bench-alloc.toml` (see
/// `docs/results/m2/allocator/`): the default 256 MiB huge-block cache held
/// blocks of many sizes during S1 evaluation, so peak RSS was 185 MiB for
/// 50 MiB active. A 16 MiB cap gave 92 MiB at the same throughput.
pub const AI_PROFILE: &str = "huge_cache_mb:16";

/// Extra settings for the decision model (M3), whose attention tensors are tens
/// of MiB and change size every batch. They miss the 16 MiB block cache, so each
/// one is mapped and page-faulted afresh; huge pages cut the number of faults.
/// Not in [`AI_PROFILE`]: on the M2 workload it bought ~5% time for 18% more RSS
/// (see `docs/results/m3/README.md`).
pub const DECISION_PROFILE: &str = "thp:always";

/// Add [`DECISION_PROFILE`] unless the user set `FSLABS_CONF`.
pub fn apply_decision_profile() -> String {
    apply(DECISION_PROFILE)
}

/// Apply [`AI_PROFILE`] unless the user set `FSLABS_CONF` (which then wins).
/// Returns the settings in effect. A no-op under the system allocator.
pub fn apply_ai_profile() -> String {
    apply(AI_PROFILE)
}

fn apply(profile: &str) -> String {
    if ALLOCATOR_NAME == "system" {
        return "system allocator".into();
    }
    if std::env::var_os("FSLABS_CONF").is_none() {
        use fslabsallocator_ctl::config::{configure, current};
        if let Ok(c) = current().parse_onto(profile) {
            let _ = configure(&c);
        }
    }
    allocator_settings()
}

/// Start a new measurement phase: reset the allocator's peak counters.
pub fn start_phase() {
    fslabsallocator_ctl::reset_peaks();
}

/// The allocator settings in effect, as `key:value` text (`FSLABS_CONF` syntax).
pub fn allocator_settings() -> String {
    use fslabsallocator_ctl::config::{current, PurgeMode, Thp};
    let c = current();
    format!(
        "decay_ms:{},huge_cache_mb:{},huge_cache_slots:{},arenas:{},purge:{},thp:{},limit_mb:{}",
        c.decay_ms,
        c.huge_cache_bytes >> 20,
        c.huge_cache_slots,
        c.arenas,
        if c.purge == PurgeMode::Free { "free" } else { "dontneed" },
        match c.thp {
            Thp::Always => "always",
            Thp::Never => "never",
            _ => "default",
        },
        c.limit_bytes >> 20
    )
}

/// Flush this thread's cache and return unused memory to the OS. Returns the
/// bytes released. Call between phases, not in the hot loop.
pub fn release_unused() -> usize {
    fslabsallocator::flush_thread_cache();
    fslabsallocator::purge()
}

/// Format a byte count as KiB/MiB/GiB.
pub fn human_bytes(n: usize) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    install_global_allocator!();

    #[test]
    fn rss_is_readable_on_linux() {
        if cfg!(target_os = "linux") {
            let peak = peak_rss().unwrap();
            assert!(peak > 0 && peak >= current_rss().unwrap() / 2);
        }
    }

    #[test]
    #[cfg(not(feature = "system-allocator"))]
    fn allocator_is_live_and_measured() {
        assert!(MemSnapshot::allocator_active());
        let mut meter = MemoryMeter::start();
        let big = vec![1u8; 8 << 20];
        let s = meter.sample();
        assert!(s.allocated >= big.len());
        assert!(meter.peak().allocated >= big.len());
        assert!(s.mapped >= s.active);
        drop(big);
        let _ = release_unused();
        assert_eq!(meter.samples(), 2);
    }

    #[test]
    fn human_units() {
        assert_eq!(human_bytes(10), "10 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(3 << 20), "3.0 MiB");
    }
}
