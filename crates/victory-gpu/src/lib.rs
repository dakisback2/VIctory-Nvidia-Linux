//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
mod config;
pub mod console;
#[cfg(windows)]
mod cores;
#[cfg_attr(not(windows), allow(dead_code))]
mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
mod dxgi;
mod fence;
mod frame;
#[cfg(windows)]
mod host;
#[cfg(windows)]
pub mod hwrt;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod land;
#[cfg_attr(not(windows), allow(dead_code))]
mod list;
#[cfg(windows)]
mod memory;
pub mod object;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod overlay;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod pipeline;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
mod query;
mod queue;
#[cfg(windows)]
mod residency;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
mod signature;
#[cfg_attr(not(windows), allow(dead_code))]
mod switch;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod views;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use views::{
    SectionWindow, title_memory_section, title_memory_section_gone, title_memory_section_window,
    title_memory_view,
};
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_demand_active, title_memory_freed,
    title_memory_has_demand_ranges, title_memory_has_demand_sections, title_memory_placeholder,
    title_memory_pull_demand_ranges, title_memory_pull_demand_sections, title_memory_reading,
    title_memory_remapped, title_memory_remapped_views, title_memory_remapping,
    title_memory_splitting, title_memory_unmapping, title_memory_unmapping_batch,
    title_memory_written, writing as kernel_will_write,
};
