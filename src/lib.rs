//! `wgpu-rattle` is a Rattle rewrite of the host-independent validation core of
//! [wgpu](https://github.com/gfx-rs/wgpu).
//!
//! This crate is ordinary `.rs` source interpreted by Rattle's Rust dialect.
//! It contains no GPU calls and no foreign code. The goal is a first vertical
//! slice that can be verified and differentially tested:
//!
//! * [`extent`]: mip extents, physical extents and mip counts.
//! * [`format`]: all `TextureFormat` variants and their texel-block metadata.
//! * [`limits`]: the full `Limits` data model with WebGPU defaults.
//! * [`flags`]: usage, feature and downlevel flag models used by validation.
//! * [`texture`]: `validate_texture_descriptor` and its dimension sub-checks.
//! * [`buffer`]: `validate_buffer_descriptor`.
//! * [`binding`]: buffer binding offset/range/size validation.
//! * [`copy`]: the WebGPU linear texture data algorithm for buffer/texture
//!   copies, used by both `copy_buffer_to_texture` and `copy_texture_to_buffer`.
//!
//! The crate is not a replacement for wgpu's device, queue, shader compiler or
//! GPU backends. See `README.md` and `docs/porting-roadmap.md` for the mapping
//! to upstream and the remaining work.
//!
//! # Rattle
//!
//! Rattle gives this Rust-dialect crate its memory-safety verdict (no data
//! races or undefined behaviour, with checked arithmetic and indexing). It
//! does not yet carry AnTT functional contracts for these functions; those
//! contracts and the differential test oracle are described in
//! `docs/verification-plan.md`.
//!
//! # Cargo
//!
//! The same files compile as a small Cargo library so that an executable
//! differential suite can compare the port with upstream `wgpu-types` on any
//! host. Cargo is a development convenience, not the Rattle build system.

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod bind_group;
pub mod bind_group_resource;
pub mod binding;
pub mod buffer;
pub mod copy;
pub mod command;
pub mod copy_command;
pub mod extent;
pub mod flags;
pub mod format;
pub mod format_features;
pub mod limits;
pub mod origin;
pub mod pass;
pub mod attachment_overlap;
pub mod pipeline;
pub mod pipeline_layout;
pub mod query;
pub mod sampler;
pub mod texture;
pub mod units;
pub mod vertex;
pub mod view;
pub mod wgsl_lexer;
pub mod wgsl_lower;
pub mod wgsl_parser;
pub mod wgsl_emit;
pub mod wgsl_pipeline;
pub mod wgsl_semantics;
pub mod naga_ir;
pub mod naga_validate;
pub mod wgsl_interface;
pub mod wgsl_const_eval;
pub mod pass_query;
pub mod pipeline_limits;
pub mod usage_scope;

#[cfg(test)]
mod tests;
