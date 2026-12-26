//! Rugor — AI-native pure-Rust GPU procedural 4K PBR material node engine.

pub mod audit;
pub mod cpu;
pub mod dsl;
pub mod export;
pub mod gpu;
pub mod image;
pub mod json;
pub mod mcp;
pub mod presets;
pub mod preview;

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
pub fn evaluate(
    graph: &MaterialGraph,
    res_override: Option<u32>,
    backend: EvalBackend,
) -> Result<PbrMaps, String> {
    match backend {
        EvalBackend::Cpu => cpu::evaluate_cpu(graph, res_override),
        EvalBackend::Gpu => gpu::evaluate_gpu(graph, res_override),
        EvalBackend::Auto => {
            if gpu::is_available() {
                match gpu::evaluate_gpu(graph, res_override) {
                    Ok(maps) => Ok(maps),
                    Err(_) => cpu::evaluate_cpu(graph, res_override),
                }
            } else {
                cpu::evaluate_cpu(graph, res_override)
            }
        }
    }
}
