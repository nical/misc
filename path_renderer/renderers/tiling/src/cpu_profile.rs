//! Opt-in CPU timings of the tiling renderer, for benchmarking.
//!
//! Set `TILING_CPU_PROFILE` to enable them:
//! - `1`: print the renderer's prepare and upload times once per frame;
//! - `2`: also time the steps of each path (binning, sort, scan, bounds,
//!   copy). This adds a few timestamp reads per path, so the totals are
//!   slightly inflated at this level.
//!
//! The output is one line per frame starting with `tiling-cpu:`.

use std::sync::OnceLock;

pub(crate) fn level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("TILING_CPU_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// A cheap timestamp in arbitrary units, converted to time with the ratio
/// measured over the whole prepare step.
#[inline(always)]
pub(crate) fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

/// Time spent in each step of the per-path work, in ticks.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct StepTicks {
    /// Flattening and binning (`Tiler::tile_path`).
    pub bin: u64,
    /// Sorting the events on the CPU.
    pub sort: u64,
    /// The CPU scan producing the tile instances (CPU tiling only).
    pub scan: u64,
    /// The reserved instance bounds (compute tiling only).
    pub bounds: u64,
    /// Copying the events into the compute input (compute tiling only).
    pub copy: u64,
}

/// Measures the elapsed ticks of a step when `enabled`.
pub(crate) struct StepTimer {
    start: u64,
}

impl StepTimer {
    #[inline(always)]
    pub fn start(enabled: bool) -> Self {
        StepTimer { start: if enabled { ticks() } else { 0 } }
    }

    #[inline(always)]
    pub fn stop(self, enabled: bool, counter: &mut u64) {
        if enabled {
            *counter += ticks() - self.start;
        }
    }
}

/// The timings of one frame.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct FrameProfile {
    pub prepare_ms: f64,
    pub prepare_ticks: u64,
    pub steps: StepTicks,
    pub paths: u32,
    pub events: u32,
    /// Instances produced by the CPU tiling, or reserved by the compute tiling.
    pub instances: u32,
    /// Size of the first render pass's target.
    pub target: (i32, i32),
}

impl FrameProfile {
    pub fn print(&self, upload_ms: f64, compute_upload_ms: f64) {
        let ms_per_tick = if self.prepare_ticks > 0 {
            self.prepare_ms / self.prepare_ticks as f64
        } else {
            0.0
        };
        let ms = |t: u64| t as f64 * ms_per_tick;
        let s = &self.steps;
        println!(
            "tiling-cpu: prepare={:.4} bin={:.4} sort={:.4} scan={:.4} bounds={:.4} copy={:.4} \
             upload={:.4} compute_upload={:.4} paths={} events={} instances={} target={}x{}",
            self.prepare_ms,
            ms(s.bin),
            ms(s.sort),
            ms(s.scan),
            ms(s.bounds),
            ms(s.copy),
            upload_ms,
            compute_upload_ms,
            self.paths,
            self.events,
            self.instances,
            self.target.0,
            self.target.1,
        );
    }
}
