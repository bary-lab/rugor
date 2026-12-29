//! Rugor — AI-native pure-Rust GPU procedural 4K PBR material node engine.
#![forbid(unsafe_code)]

pub mod audit;
pub mod cpu;
pub mod dsl;
pub mod export;
pub mod gpu;
pub mod image;
pub mod json;
pub mod mcp;
pub mod mipmap;
pub mod mix;
pub mod photo;
pub mod presets;
pub mod preview;
pub mod wasm_api;

pub use crate::mix::{
    mix_pbr_materials, pack_material_atlas, AtlasResult, AtlasTileRect, MixMaskMode, MixOptions,
};

/// Shared lossless zlib-to-UTF-8 static asset inflater (with CRLF -> LF normalization),
/// deduplicated across presets, op specs, HTML5 inspector, MCP schema, and CLI help.
#[inline(never)]
pub fn inflate_static_text_zlib(bytes: &'static [u8]) -> &'static str {
    let Ok(raw) = miniz_oxide::inflate::decompress_to_vec_zlib(bytes) else {
        return "";
    };
    let Ok(text) = String::from_utf8(raw) else {
        return "";
    };
    let clean = if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    };
    Box::leak(clean.into_boxed_str())
}

/// Compact stable insertion sort replacing `slice::sort` on small metadata/control-point vectors
/// (eliminating ~50 KB of Rust `driftsort`/`ipnsort` monomorphization bloat in `release-lite`).
pub fn compact_sort_by<T>(slice: &mut [T], mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    for i in 1..slice.len() {
        let mut j = i;
        while j > 0 && cmp(&slice[j - 1], &slice[j]) == std::cmp::Ordering::Greater {
            slice.swap(j - 1, j);
            j -= 1;
        }
    }
}

use crate::dsl::MaterialGraph;
use crate::image::PbrMaps;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalBackend {
    Auto,
    Gpu,
    Cpu,
}

impl EvalBackend {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(EvalBackend::Auto),
            "gpu" => Ok(EvalBackend::Gpu),
            "cpu" | "lite" => Ok(EvalBackend::Cpu),
            other => Err(format!("unknown backend '{other}' (expected auto|gpu|cpu)")),
        }
    }
}

/// Evaluate a procedural `MaterialGraph` on the selected backend (GPU compute with clean CPU SIMD fallback).
/// When `res_override` is `Some(r)`, evaluates at square `r x r`; when `None`, uses `(graph.width, graph.height)`.
pub fn evaluate(
    graph: &MaterialGraph,
    res_override: Option<u32>,
    backend: EvalBackend,
) -> Result<PbrMaps, String> {
    let dims = res_override.map(|r| (r, r));
    evaluate_dims(graph, dims, backend)
}

/// Evaluate a procedural `MaterialGraph` with optional explicit non-square `(width, height)` override.
pub fn evaluate_dims(
    graph: &MaterialGraph,
    dims_override: Option<(u32, u32)>,
    backend: EvalBackend,
) -> Result<PbrMaps, String> {
    match backend {
        EvalBackend::Cpu => cpu::evaluate_cpu_dims(graph, dims_override),
        EvalBackend::Gpu => gpu::evaluate_gpu_dims(graph, dims_override),
        EvalBackend::Auto => {
            if gpu::is_available() {
                match gpu::evaluate_gpu_dims(graph, dims_override) {
                    Ok(maps) => Ok(maps),
                    Err(_) => cpu::evaluate_cpu_dims(graph, dims_override),
                }
            } else {
                cpu::evaluate_cpu_dims(graph, dims_override)
            }
        }
    }
}
