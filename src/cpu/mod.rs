//! Multi-core CPU SIMD-friendly DAG evaluator (`lite` tier & GPU fallback).

pub mod filters;
pub mod noise;
pub mod patterns;

use crate::cpu::noise::{
    eval_fbm, eval_voronoi, perlin_periodic_2d, run_parallel_scalar, torus_simplex_2d, DistMetric,
    FbmMode, VoronoiMode,
};
use crate::cpu::patterns::{
    eval_aniso_scratch, eval_caustics, eval_cracks, eval_crater, eval_crystal_facets,
    eval_fabric_weave, eval_gabor_noise, eval_gradient, eval_herringbone_op, eval_hex_tile,
    eval_knurling, eval_marble_veins, eval_reaction_diffusion, eval_ripple, eval_scales_shingles,
    eval_scratches, eval_shape, eval_shape_splatter, eval_splatter, eval_spline_stroke,
    eval_tile_gen, eval_tri_tile, eval_weave, eval_wood_grain, ScratchMode, SplatterBlend,
    SplatterParams, SplatterPattern, TileOutput, TileParams, TilePattern, WeavePattern,
};
use crate::dsl::{ArgVal, MaterialGraph, NodeDef};
use crate::image::{ColorBuf, NodeBuf, NormalFormat, PbrMaps, ScalarBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[inline]
fn find_buf<'a>(bufs: &'a [(String, NodeBuf)], id: &str) -> Option<&'a NodeBuf> {
    bufs.iter().find(|(k, _)| k == id).map(|(_, v)| v)
}

pub fn evaluate_cpu(graph: &MaterialGraph, res_override: Option<u32>) -> Result<PbrMaps, String> {
    evaluate_cpu_dims(graph, res_override.map(|r| (r, r)))
}

/// Per-node CPU profiling measurement emitted by `profile_cpu_dims`.
#[derive(Debug, Clone)]
pub struct NodeProfile {
    pub id: String,
    pub op: String,
    pub ms: f64,
    pub pct: f64,
}

/// Full per-node performance profile of a `MaterialGraph` on CPU.
#[derive(Debug, Clone)]
pub struct GraphProfile {
    pub material: String,
    pub width: u32,
    pub height: u32,
    pub total_ms: f64,
    pub mpix_per_sec: f64,
    pub nodes: Vec<NodeProfile>,
    pub hotspots: Vec<NodeProfile>,
}

impl GraphProfile {
    pub fn to_json(&self) -> crate::json::JsonValue {
        use crate::json::JsonValue;
        let map_node = |n: &NodeProfile| {
            JsonValue::obj(vec![
                ("id", JsonValue::s(n.id.clone())),
                ("op", JsonValue::s(n.op.clone())),
                ("ms", JsonValue::n((n.ms * 1000.0).round() / 1000.0)),
                ("pct", JsonValue::n((n.pct * 100.0).round() / 100.0)),
            ])
        };
        JsonValue::obj(vec![
            ("material", JsonValue::s(self.material.clone())),
            ("width", JsonValue::u(self.width as usize)),
            ("height", JsonValue::u(self.height as usize)),
            (
                "total_ms",
                JsonValue::n((self.total_ms * 1000.0).round() / 1000.0),
            ),
            (
                "mpix_per_sec",
                JsonValue::n((self.mpix_per_sec * 100.0).round() / 100.0),
            ),
            (
                "nodes",
                JsonValue::arr(self.nodes.iter().map(map_node).collect()),
            ),
            (
                "hotspots",
                JsonValue::arr(self.hotspots.iter().map(map_node).collect()),
            ),
        ])
    }
}

/// Evaluate a `MaterialGraph` on CPU while timing every live node individually to pinpoint
/// technical-artist hotspots, percentage shares, and overall throughput (MPix/s).
pub fn profile_cpu_dims(
    graph: &MaterialGraph,
    dims_override: Option<(u32, u32)>,
) -> Result<GraphProfile, String> {
    let order = graph.topo_order()?;
    let (w, h) = dims_override.unwrap_or((graph.width, graph.height));
    let live = graph.live_nodes();

    let mut bufs: Vec<(String, NodeBuf)> = Vec::with_capacity(order.len());
    let mut ff_cache: Vec<((String, u32, bool), filters::FloodFillField)> = Vec::new();
    let mut raw_timings: Vec<(String, String, f64)> = Vec::with_capacity(live.len());

    for idx in order {
        let node = &graph.nodes[idx];
        if !live.contains(&node.id) {
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let tn = Instant::now();
        let val = eval_node(
            node,
            w,
            h,
            graph.seed,
            graph.normal_format,
            &bufs,
            &mut ff_cache,
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        let node_ms = tn.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let node_ms = 0.0;
        raw_timings.push((node.id.clone(), node.op.clone(), node_ms));
        bufs.push((node.id.clone(), val));
    }

    let total_ms: f64 = raw_timings.iter().map(|(_, _, ms)| *ms).sum();
    let denom = if total_ms > 1e-9 { total_ms } else { 1.0 };
    let nodes: Vec<NodeProfile> = raw_timings
        .into_iter()
        .map(|(id, op, ms)| NodeProfile {
            id,
            op,
            ms,
            pct: if total_ms > 1e-9 { ms * 100.0 / denom } else { 0.0 },
        })
        .collect();
    let mut hotspots = nodes.clone();
    crate::compact_sort_by(&mut hotspots, |a, b| b.ms.total_cmp(&a.ms));
    hotspots.truncate(5);

    let mpix = (w as f64 * h as f64) / 1_000_000.0;
    let mpix_per_sec = if total_ms > 1e-6 {
        mpix / (total_ms / 1000.0)
    } else {
        0.0
    };

    Ok(GraphProfile {
        material: graph.name.clone(),
        width: w,
        height: h,
        total_ms,
        mpix_per_sec,
        nodes,
        hotspots,
    })
}

pub fn evaluate_cpu_dims(
    graph: &MaterialGraph,
    dims_override: Option<(u32, u32)>,
) -> Result<PbrMaps, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let order = graph.topo_order()?;
    let (w, h) = dims_override.unwrap_or((graph.width, graph.height));
    let live = graph.live_nodes();

    let mut bufs: Vec<(String, NodeBuf)> = Vec::with_capacity(order.len());
    let mut ff_cache: Vec<((String, u32, bool), filters::FloodFillField)> = Vec::new();

    for idx in order {
        let node = &graph.nodes[idx];
        if !live.contains(&node.id) {
            continue;
        }
        let val = eval_node(
            node,
            w,
            h,
            graph.seed,
            graph.normal_format,
            &bufs,
            &mut ff_cache,
        )?;
        bufs.push((node.id.clone(), val));
    }

    let get = |id: &str| -> Result<&NodeBuf, String> {
        find_buf(&bufs, id)
            .ok_or_else(|| format!("missing evaluated node '{id}'"))
    };

    let albedo = get(&graph.output.albedo)?.as_color();
    let normal = get(&graph.output.normal)?.as_color();
    let roughness = get(&graph.output.roughness)?.as_scalar();
    let metallic = get(&graph.output.metallic)?.as_scalar();
    let height = get(&graph.output.height)?.as_scalar();
    let ao = get(&graph.output.ao)?.as_scalar();
    let emissive = match graph.output.emissive {
        Some(ref id) => Some(get(id)?.as_color()),
        None => None,
    };
    let clearcoat = match graph.output.clearcoat {
        Some(ref id) => Some(get(id)?.as_scalar()),
        None => None,
    };
    let bent_normal = match graph.output.bent_normal {
        Some(ref id) => Some(get(id)?.as_color()),
        None => None,
    };
    let anisotropy = match graph.output.anisotropy {
        Some(ref id) => Some(get(id)?.as_scalar()),
        None => None,
    };
    let subsurface = match graph.output.subsurface {
        Some(ref id) => Some(get(id)?.as_scalar()),
        None => None,
    };
    let opacity = match graph.output.opacity {
        Some(ref id) => Some(get(id)?.as_scalar()),
        None => None,
    };

    #[cfg(not(target_arch = "wasm32"))]
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_arch = "wasm32")]
    let ms = 0.0;
    Ok(PbrMaps {
        name: graph.name.clone(),
        width: w,
        height_px: h,
        normal_format: graph.normal_format,
        albedo,
        normal,
        roughness,
        metallic,
        height,
        ao,
        emissive,
        clearcoat,
        bent_normal,
        anisotropy,
        subsurface,
        opacity,
        backend: "cpu-simd".to_string(),
        compute_ms: ms,
        kernel_ms: ms,
    })
}

#[inline(never)]
fn req_scalar(node: &NodeDef, key: &str, bufs: &[(String, NodeBuf)]) -> Result<ScalarBuf, String> {
    let id = node
        .get_ref(key)
        .ok_or_else(|| format!("node '{}' ({}) requires input '{key}'", node.id, node.op))?;
    find_buf(bufs, id)
        .map(|b| b.as_scalar())
        .ok_or_else(|| format!("node '{}' references unknown node '{id}'", node.id))
}

#[inline(never)]
fn req_node<'a>(node: &NodeDef, key: &str, bufs: &'a [(String, NodeBuf)]) -> Result<&'a NodeBuf, String> {
    let id = node
        .get_ref(key)
        .ok_or_else(|| format!("node '{}' ({}) requires input '{key}'", node.id, node.op))?;
    find_buf(bufs, id)
        .ok_or_else(|| format!("node '{}' references unknown node '{id}'", node.id))
}

fn eval_node(
    node: &NodeDef,
    w: u32,
    h: u32,
    base_seed: u32,
    mat_normal_fmt: NormalFormat,
    bufs: &[(String, NodeBuf)],
    ff_cache: &mut Vec<((String, u32, bool), filters::FloodFillField)>,
) -> Result<NodeBuf, String> {
    let seed = base_seed.wrapping_add(node.get_u32("seed", 0));

    match node.op.as_str() {
        "constant" => {
            let v = match node.get_arg("value").or_else(|| node.get_arg("_0")) {
                Some(ArgVal::Float(f)) => *f,
                _ => 0.5,
            };
            Ok(NodeBuf::Scalar(ScalarBuf::new(w, h, v.clamp(0.0, 1.0))))
        }
        "color" => {
            let rgb = match node.get_arg("value").or_else(|| node.get_arg("_0")) {
                Some(ArgVal::Color(c)) => *c,
                _ => node.get_color("value", [0.5, 0.5, 0.5]),
            };
            Ok(NodeBuf::Color(ColorBuf::new(
                w,
                h,
                [rgb[0], rgb[1], rgb[2], 1.0],
            )))
        }
        "perlin" => {
            let scale = node.get_f32("scale", 8.0).round().max(1.0) as i32;
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                perlin_periodic_2d(u, v, scale, scale, seed)
            })))
        }
        "simplex" => {
            let scale = node.get_f32("scale", 8.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                torus_simplex_2d(u, v, scale, seed)
            })))
        }
        "fbm" => {
            let mode = FbmMode::from_str(node.get_str("mode", "simplex"));
            let scale = node.get_f32("scale", 6.0);
            let octaves = node.get_u32("octaves", 5);
            let lac = node.get_f32("lacunarity", 2.0);
            let gain = node.get_f32("gain", 0.5);
            let warp = node.get_f32("warp", 0.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_fbm(u, v, mode, scale, octaves, lac, gain, warp, seed)
            })))
        }
        "gabor_noise" => {
            let freq = node.get_f32("freq", 12.0);
            let angle = node.get_f32("angle", 0.0);
            let anisotropy = node.get_f32("anisotropy", 0.75);
            let density = node.get_u32("density", 4);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_gabor_noise(u, v, freq, angle, anisotropy, density, seed)
            })))
        }
        "voronoi" => {
            let sc = node.get_f32("scale", 8.0);
            let sx = node.get_f32("scale_x", sc).round().max(1.0) as i32;
            let sy = node.get_f32("scale_y", sc).round().max(1.0) as i32;
            let jitter = node.get_f32("jitter", 0.85);
            let mode = VoronoiMode::from_str(node.get_str("mode", "f1"));
            let metric = DistMetric::from_str(node.get_str("metric", "euclidean"));
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_voronoi(u, v, sx, sy, jitter, mode, metric, seed)
            })))
        }
        "tile_gen" => {
            let params = TileParams {
                pattern: TilePattern::from_str(node.get_str("pattern", "brick")),
                tiles_x: node.get_u32("tiles_x", 6),
                tiles_y: node.get_u32("tiles_y", 12),
                mortar: node.get_f32("mortar", 0.05),
                bevel: node.get_f32("bevel", 0.06),
                offset: node.get_f32("offset", 0.5),
                rand_height: node.get_f32("rand_height", 0.25),
                rand_rot: node.get_f32("rand_rot", 0.0),
                rand_scale: node.get_f32("rand_scale", 0.0),
                damage: node.get_f32("damage", 0.0),
                out: TileOutput::from_str(node.get_str("out", "height")),
                seed,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_tile_gen(u, v, &params)
            })))
        }
        "weave" => {
            let pattern = WeavePattern::from_str(node.get_str("pattern", "twill"));
            let tx = node.get_u32("warp_count", node.get_u32("threads_x", 24));
            let ty = node.get_u32("weft_count", node.get_u32("threads_y", 24));
            let width = node.get_f32("thread_width", node.get_f32("width", 0.86));
            let arch = node.get_f32("crimp", node.get_f32("arch", 0.65));
            let twist = node.get_f32("twist", 0.2);
            let gap = node.get_f32("gap", 0.04);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_weave(u, v, pattern, tx, ty, width, arch, twist, gap)
            })))
        }
        "fabric_weave" => {
            let pattern = WeavePattern::from_str(node.get_str("pattern", "twill"));
            let wx = node.get_u32("warp_count", node.get_u32("threads_x", 24));
            let wy = node.get_u32("weft_count", node.get_u32("threads_y", 24));
            let tw = node.get_f32("thread_width", node.get_f32("width", 0.84));
            let crimp = node.get_f32("crimp", node.get_f32("arch", 0.68));
            let twist = node.get_f32("twist", 0.22);
            let gap = node.get_f32("gap", 0.05);
            let out_mode = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "warp_mask" | "warp" => 1,
                "weft_mask" | "weft" => 2,
                "crevice" | "gap_mask" | "ao" => 3,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_fabric_weave(u, v, pattern, wx, wy, tw, crimp, twist, gap, out_mode)
            })))
        }
        "wood_grain" => {
            let rings = node.get_f32("rings", 12.0);
            let distortion = node.get_f32("distortion", 0.35);
            let knots = node.get_u32("knots", 2);
            let fiber_scale = node.get_f32("fiber_scale", 28.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_wood_grain(u, v, rings, distortion, knots, fiber_scale, seed)
            })))
        }
        "aniso_scratch" => {
            let mode = ScratchMode::from_str(node.get_str("mode", "linear"));
            let scale = node.get_f32("scale", 24.0);
            let angle = node.get_f32("angle", 0.0);
            let density = node.get_f32("density", 0.6);
            let length = node.get_f32("length", 0.7);
            let depth = node.get_f32("depth", 0.45);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_aniso_scratch(u, v, mode, scale, angle, density, length, depth, seed)
            })))
        }
        "scratches" => {
            let count = node.get_u32("count", 24);
            let length = node.get_f32("length", 0.22);
            let width_f = node.get_f32("width", 0.004);
            let angle = node.get_f32("angle", 35.0);
            let jitter = node.get_f32("jitter", 0.35);
            let curvature = node.get_f32("curvature", 0.18);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_scratches(u, v, count, length, width_f, angle, jitter, curvature, seed)
            })))
        }
        "gradient" => {
            let mode = node.get_str("mode", "linear").to_string();
            let scale = node.get_f32("scale", 1.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_gradient(u, v, &mode, scale)
            })))
        }
        "shape" => {
            let kind = node.get_str("kind", "circle").to_string();
            let sides = node.get_u32("sides", 6);
            let rx = node.get_u32("repeat_x", 4);
            let ry = node.get_u32("repeat_y", 4);
            let radius = node.get_f32("radius", 0.35);
            let roundness = node.get_f32("roundness", 0.05);
            let falloff = node.get_f32("falloff", 0.04);
            let rot = node.get_f32("rotation", 0.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_shape(u, v, &kind, sides, rx, ry, radius, roundness, falloff, rot)
            })))
        }
        "splatter" => {
            let params = SplatterParams {
                pattern: SplatterPattern::from_str(node.get_str("pattern", "splat")),
                count: node.get_u32("count", node.get_u32("grid", 6)),
                layers: node.get_u32("layers", 2),
                scale: node.get_f32("scale", 0.42),
                scale_var: node.get_f32("scale_var", 0.45),
                rot_var: node.get_f32("rot_var", 1.0),
                lum_var: node.get_f32("lum_var", 0.35),
                jitter: node.get_f32("jitter", 0.85),
                density: node.get_f32("density", 0.85),
                softness: node.get_f32("softness", 0.15),
                blend_mode: SplatterBlend::from_str(node.get_str("blend_mode", "max")),
                seed,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_splatter(u, v, &params)
            })))
        }
        "spline_stroke" => {
            let pts = match node.get_arg("points") {
                Some(ArgVal::Curve(p)) => p.clone(),
                _ => vec![(0.0, 0.5), (0.33, 0.72), (0.67, 0.28), (1.0, 0.5)],
            };
            let width_f = node.get_f32("width", 0.035);
            let softness = node.get_f32("softness", 0.01);
            let repeat = node.get_f32("repeat", 1.0);
            let closed = node.get_f32("closed", 0.0) > 0.5
                || node.get_str("closed", "false").eq_ignore_ascii_case("true");
            let polyline = node.get_str("mode", "bezier").eq_ignore_ascii_case("polyline");
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_spline_stroke(u, v, &pts, width_f, softness, repeat, closed, polyline)
            })))
        }
        "reaction_diffusion" => {
            let feed = node.get_f32("feed", 0.037);
            let kill = node.get_f32("kill", 0.060);
            let iters = node.get_u32("iters", 200);
            let scale = node.get_f32("scale", 4.0);
            Ok(NodeBuf::Scalar(eval_reaction_diffusion(
                w, h, feed, kill, iters, scale, seed,
            )))
        }
        "cracks" => {
            let scale = node.get_f32("scale", 6.0);
            let width_f = node.get_f32("width", 0.04);
            let warp = node.get_f32("warp", 0.15);
            let octaves = node.get_u32("octaves", 2);
            let taper = node.get_f32("taper", 0.5);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_cracks(u, v, scale, width_f, warp, octaves, taper, seed)
            })))
        }
        "marble_veins" => {
            let veins = node.get_f32("veins", 4.0);
            let turbulence = node.get_f32("turbulence", 0.65);
            let sharpness = node.get_f32("sharpness", 3.0);
            let angle = node.get_f32("angle", 35.0);
            let octaves = node.get_u32("octaves", 4);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_marble_veins(u, v, veins, turbulence, sharpness, angle, octaves, seed)
            })))
        }
        "shape_splatter" => {
            let count = node.get_u32("count", 48);
            let radius = node.get_f32("radius", 0.06);
            let scale_var = node.get_f32("scale_var", 0.4);
            let shape = node.get_str("shape", "circle");
            let blend = node.get_str("blend", "max");
            let softness = node.get_f32("softness", 0.15);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_shape_splatter(u, v, count, radius, scale_var, shape, blend, softness, seed)
            })))
        }
        "scales" => {
            let cols = node.get_u32("cols", 8);
            let rows = node.get_u32("rows", 8);
            let overlap = node.get_f32("overlap", 0.35);
            let bevel = node.get_f32("bevel", 0.25);
            let jitter = node.get_f32("jitter", 0.1);
            let out_id = node.get_str("out", "height").eq_ignore_ascii_case("id");
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_scales_shingles(u, v, cols, rows, overlap, bevel, jitter, out_id, seed)
            })))
        }
        "herringbone" => {
            let scale = node.get_u32("scale", 4);
            let ratio = node.get_u32("ratio", 2);
            let grout = node.get_f32("grout", 0.06);
            let bevel = node.get_f32("bevel", 0.12);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "orient" | "orientation" | "dir" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_herringbone_op(u, v, scale, ratio, grout, bevel, out_mode, seed)
            })))
        }
        "chevron" => {
            let cols = node.get_u32("cols", 4);
            let rows = node.get_u32("rows", 6);
            let slope = node.get_f32("slope", 1.0);
            let grout = node.get_f32("grout", 0.04);
            let bevel = node.get_f32("bevel", 0.12);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "side" | "wing" | "dir" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_chevron(u, v, cols, rows, slope, grout, bevel, out_mode, seed)
            })))
        }
        "diamond_plate" => {
            let scale = node.get_u32("scale", 6);
            let bars = node.get_u32("bars", 5);
            let length = node.get_f32("length", 0.65);
            let width = node.get_f32("width", 0.22);
            let bevel = node.get_f32("bevel", 0.25);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_diamond_plate(u, v, scale, bars, length, width, bevel)
            })))
        }
        "stained_glass" => {
            let scale = node.get_u32("scale", 8);
            let lead_width = node.get_f32("lead_width", 0.05);
            let bevel = node.get_f32("bevel", 0.12);
            let jitter = node.get_f32("jitter", 0.85);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "lead" | "frame" | "solder" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_stained_glass(u, v, scale, lead_width, bevel, jitter, out_mode, seed)
            })))
        }
        "rivets" => {
            let cols = node.get_u32("cols", 8);
            let rows = node.get_u32("rows", 8);
            let radius = node.get_f32("radius", 0.22);
            let shape: u32 = match node.get_str("shape", "dome").to_ascii_lowercase().as_str() {
                "hex" | "bolt" => 1,
                "slotted" | "slot" => 2,
                "phillips" | "cross" => 3,
                _ => 0,
            };
            let recess = node.get_f32("recess", 0.12);
            let stagger = node.get_f32("stagger", 0.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_rivets(u, v, cols, rows, radius, shape, recess, stagger)
            })))
        }
        "carbon_fiber" => {
            let scale = node.get_u32("scale", 12);
            let twill = node.get_u32("twill", 2);
            let gap = node.get_f32("gap", 0.06);
            let fibers = node.get_u32("fibers", 6);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "orient" | "orientation" | "dir" => 1,
                "sheen" | "gloss" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_carbon_fiber(u, v, scale, twill, gap, fibers, out_mode)
            })))
        }
        "circuit_board" => {
            let cells = node.get_u32("cells", 8);
            let trace_width = node.get_f32("trace_width", 0.18);
            let pad_radius = node.get_f32("pad_radius", 0.24);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "traces" | "trace" => 1,
                "pads" | "pad" | "vias" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_circuit_board(u, v, cells, trace_width, pad_radius, out_mode, seed)
            })))
        }
        "chainmail" => {
            let cols = node.get_u32("cols", 10);
            let rows = node.get_u32("rows", 10);
            let wire = node.get_f32("wire", 0.18);
            let tilt = node.get_f32("tilt", 0.35);
            let out_mode: u32 = if node.get_str("out", "height").eq_ignore_ascii_case("mask") {
                1
            } else {
                0
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_chainmail(u, v, cols, rows, wire, tilt, out_mode)
            })))
        }
        "fan_cobble" => {
            let scale = node.get_u32("scale", 4);
            let rings = node.get_u32("rings", 4);
            let stones = node.get_u32("stones", 7);
            let grout = node.get_f32("grout", 0.06);
            let bevel = node.get_f32("bevel", 0.12);
            let out_mode: u32 = if node.get_str("out", "height").eq_ignore_ascii_case("id") {
                1
            } else {
                0
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_fan_cobble(u, v, scale, rings, stones, grout, bevel, out_mode, seed)
            })))
        }
        "lathe_spin" => {
            let tiles = node.get_u32("tiles", 2);
            let rings = node.get_f32("rings", 48.0);
            let noise = node.get_f32("noise", 0.3);
            let radial = node.get_f32("radial", 0.2);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_lathe_spin(u, v, tiles, rings, noise, radial, seed)
            })))
        }
        "tufted_leather" => {
            let cols = node.get_u32("cols", 6);
            let rows = node.get_u32("rows", 6);
            let puff = node.get_f32("puff", 0.8);
            let crease = node.get_f32("crease", 0.35);
            let button = node.get_f32("button", 0.14);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_tufted_leather(u, v, cols, rows, puff, crease, button)
            })))
        }
        "rattan_weave" => {
            let scale = node.get_u32("scale", 8);
            let strip = node.get_f32("strip", 0.65);
            let bevel = node.get_f32("bevel", 0.2);
            let over = node.get_u32("over", 2);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_rattan_weave(u, v, scale, strip, bevel, over)
            })))
        }
        "zellige" => {
            let scale = node.get_u32("scale", 4);
            let grout = node.get_f32("grout", 0.05);
            let bevel = node.get_f32("bevel", 0.12);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "mask" | "star" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                patterns::eval_zellige(u, v, scale, grout, bevel, out_mode, seed)
            })))
        }
        "ripple" => {
            let sources = node.get_u32("sources", 4);
            let freq = node.get_f32("freq", 8.0);
            let decay = node.get_f32("decay", 0.35);
            let phase = node.get_f32("phase", 0.0);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_ripple(u, v, sources, freq, decay, phase, seed)
            })))
        }
        "crater" => {
            let count = node.get_u32("count", 28);
            let radius = node.get_f32("radius", 0.08);
            let scale_var = node.get_f32("scale_var", 0.5);
            let rim_height = node.get_f32("rim_height", 0.35);
            let depth = node.get_f32("depth", 0.75);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_crater(u, v, count, radius, scale_var, rim_height, depth, seed)
            })))
        }
        "hex_tile" => {
            let scale = node.get_u32("scale", 8);
            let grout = node.get_f32("grout", 0.06);
            let bevel = node.get_f32("bevel", 0.14);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "dist" | "distance" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_hex_tile(u, v, scale, grout, bevel, out_mode, seed)
            })))
        }
        "tri_tile" => {
            let scale = node.get_u32("scale", 8);
            let grout = node.get_f32("grout", 0.06);
            let bevel = node.get_f32("bevel", 0.14);
            let out_mode: u32 = match node.get_str("out", "height").to_ascii_lowercase().as_str() {
                "id" => 1,
                "dist" | "distance" => 2,
                _ => 0,
            };
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_tri_tile(u, v, scale, grout, bevel, out_mode, seed)
            })))
        }
        "chromatic_shift" => {
            let src = req_node(node, "src", bufs)?;
            let offset = node.get_f32("offset", 0.008);
            let angle = node.get_f32("angle", 0.0);
            Ok(NodeBuf::Color(filters::chromatic_shift(src, offset, angle)))
        }
        "swirl" => {
            let src = req_node(node, "src", bufs)?;
            let strength = node.get_f32("strength", 2.5);
            let radius = node.get_f32("radius", 0.35);
            let cx = node.get_f32("cx", 0.5);
            let cy = node.get_f32("cy", 0.5);
            let tiles = node.get_u32("tiles", 1);
            Ok(filters::swirl(src, strength, radius, cx, cy, tiles))
        }
        "emboss" => {
            let src = req_scalar(node, "src", bufs)?;
            let angle = node.get_f32("angle", 45.0);
            let strength = node.get_f32("strength", 2.0);
            let bias = node.get_f32("bias", 0.5);
            Ok(NodeBuf::Scalar(filters::emboss(&src, angle, strength, bias)))
        }
        "channel_mix" => {
            let src = req_node(node, "src", bufs)?;
            let r_m = filters::parse_channel_mix_mode(node.get_str("r", "r"), 0);
            let g_m = filters::parse_channel_mix_mode(node.get_str("g", "g"), 1);
            let b_m = filters::parse_channel_mix_mode(node.get_str("b", "b"), 2);
            let gr = node.get_f32("gain_r", 1.0);
            let gg = node.get_f32("gain_g", 1.0);
            let gb = node.get_f32("gain_b", 1.0);
            Ok(NodeBuf::Color(filters::channel_mix(
                src, r_m, g_m, b_m, gr, gg, gb,
            )))
        }
        "knurling" => {
            let cx = node.get_u32("cells_x", 16);
            let cy = node.get_u32("cells_y", 16);
            let mode = node.get_str("mode", "diamond");
            let flat_top = node.get_f32("flat_top", 0.15);
            let bevel = node.get_f32("bevel", 0.35);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_knurling(u, v, cx, cy, mode, flat_top, bevel)
            })))
        }
        "caustics" => {
            let scale = node.get_f32("scale", 6.0);
            let sharpness = node.get_f32("sharpness", 4.0);
            let distortion = node.get_f32("distortion", 0.35);
            let octaves = node.get_u32("octaves", 2);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_caustics(u, v, scale, sharpness, distortion, octaves, seed)
            })))
        }
        "crystal_facets" => {
            let scale = node.get_f32("scale", 8.0);
            let jitter = node.get_f32("jitter", 0.85);
            let tilt = node.get_f32("tilt", 0.6);
            Ok(NodeBuf::Scalar(run_parallel_scalar(w, h, |_, _, u, v| {
                eval_crystal_facets(u, v, scale, jitter, tilt, seed)
            })))
        }
        "edge_detect" => {
            let src = req_scalar(node, "src", bufs)?;
            let width_f = node.get_f32("width", 0.008);
            let strength = node.get_f32("strength", 2.5);
            let roundness = node.get_f32("roundness", 0.5);
            let mode = node.get_str("mode", "sobel");
            Ok(NodeBuf::Scalar(filters::edge_detect(
                &src, width_f, strength, roundness, mode,
            )))
        }
        "edge_mask" => {
            let src = req_node(node, "src", bufs)?;
            let width_px = node.get_f32("width", 1.5);
            let threshold = node.get_f32("threshold", 0.08);
            let softness = node.get_f32("softness", 0.1);
            let inv = node.get_f32("invert", 0.0) > 0.5
                || node.get_str("invert", "false").eq_ignore_ascii_case("true");
            Ok(NodeBuf::Scalar(filters::edge_mask(
                src, width_px, threshold, softness, inv,
            )))
        }
        "dust_accumulate" => {
            let src = req_scalar(node, "src", bufs)?;
            let azimuth = node.get_f32("azimuth", 90.0);
            let tilt = node.get_f32("tilt", 0.5);
            let contrast = node.get_f32("contrast", 2.0);
            let crevice_bias = node.get_f32("crevice_bias", 0.4);
            Ok(NodeBuf::Scalar(filters::dust_accumulate(
                &src,
                azimuth,
                tilt,
                contrast,
                crevice_bias,
            )))
        }
        "flood_fill_random" | "flood_fill_gradient" | "flood_fill_bbox" => {
            let src_id = node
                .get_ref("src")
                .ok_or_else(|| format!("node '{}' ({}) requires input 'src'", node.id, node.op))?
                .to_string();
            let threshold = node.get_f32("threshold", 0.5).clamp(0.001, 0.999);
            let connect_8 = node.get_u32("connect", 4) >= 8;
            let cache_key = (src_id, threshold.to_bits(), connect_8);
            let field_idx = if let Some(pos) = ff_cache.iter().position(|(k, _)| *k == cache_key) {
                pos
            } else {
                let src = req_scalar(node, "src", bufs)?;
                ff_cache.push((cache_key, filters::build_flood_fill_field(&src, threshold, connect_8)));
                ff_cache.len() - 1
            };
            let field = &ff_cache[field_idx].1;
            let out = match node.op.as_str() {
                "flood_fill_random" => filters::flood_fill_random_from_field(
                    field,
                    node.get_f32("min", 0.05),
                    node.get_f32("max", 1.0),
                    seed,
                ),
                "flood_fill_gradient" => filters::flood_fill_gradient_from_field(
                    field,
                    node.get_f32("angle", 0.0),
                    node.get_f32("angle_var", 1.0),
                    node.get_f32("min", 0.0),
                    node.get_f32("max", 1.0),
                    seed,
                ),
                _ => {
                    let inv = node.get_f32("invert", 0.0) > 0.5
                        || node.get_str("invert", "false").eq_ignore_ascii_case("true");
                    filters::flood_fill_bbox_from_field(field, node.get_str("mode", "radial"), inv)
                }
            };
            Ok(NodeBuf::Scalar(out))
        }
        "image_input" => {
            let path = node
                .get_ref("path")
                .or_else(|| node.get_ref("_0"))
                .ok_or_else(|| format!("node '{}' (image_input) requires 'path'", node.id))?;
            let mode = node.get_str("mode", "luma");
            let linear = node.get_str("colorspace", "srgb").eq_ignore_ascii_case("linear")
                || mode.eq_ignore_ascii_case("luma");
            filters::load_image_input(path, mode, linear, w, h)
        }
        "dir_warp" => {
            let src = req_node(node, "src", bufs)?;
            let wm = req_scalar(node, "warp_map", bufs)?;
            let intensity = node.get_f32("intensity", 0.04);
            let angle = node.get_f32("angle", 0.0);
            Ok(filters::dir_warp(src, &wm, intensity, angle))
        }
        "multi_dir_warp" => {
            let src = req_node(node, "src", bufs)?;
            let wm = req_scalar(node, "warp_map", bufs)?;
            let intensity = node.get_f32("intensity", 0.03);
            let dirs = node.get_u32("directions", 4);
            let angle = node.get_f32("angle", 0.0);
            let mode = node.get_str("mode", "avg");
            Ok(filters::multi_dir_warp(src, &wm, intensity, dirs, angle, mode))
        }
        "dir_blur" => {
            let src = req_node(node, "src", bufs)?;
            let angle = node.get_f32("angle", 0.0);
            let length = node.get_f32("length", 0.04);
            let samples = node.get_u32("samples", 16);
            let kernel = node.get_str("kernel", "gaussian");
            Ok(filters::dir_blur(src, angle, length, samples, kernel))
        }
        "stochastic_tile" => {
            let src = req_node(node, "src", bufs)?;
            let scale = node.get_f32("scale", 4.0);
            let rot_jitter = node.get_f32("rot_jitter", 1.0);
            let blend = node.get_f32("blend", 0.4);
            Ok(filters::stochastic_tile(src, scale, rot_jitter, blend, seed))
        }
        "tile_heal" => {
            let src = req_node(node, "src", bufs)?;
            let blend = node.get_f32("blend", 0.22);
            let mode = node.get_str("mode", "diamond");
            Ok(filters::tile_heal(src, blend, mode, seed))
        }
        "delight" => {
            let src = req_node(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.06);
            let strength = node.get_f32("strength", 0.65);
            Ok(filters::delight(src, radius, strength))
        }
        "slope_blur" => {
            let src = req_node(node, "src", bufs)?;
            let slope = req_scalar(node, "slope", bufs)
                .or_else(|_| req_scalar(node, "guide", bufs))?;
            let intensity = node.get_f32("intensity", 0.02);
            let samples = node.get_u32("samples", 10);
            let mode = node.get_str("mode", "min");
            Ok(filters::slope_blur_buf(
                src, &slope, intensity, samples, mode,
            ))
        }
        "non_uniform_blur" => {
            let src = req_node(node, "src", bufs)?;
            let blur_map = req_scalar(node, "blur_map", bufs)
                .or_else(|_| req_scalar(node, "mask", bufs))?;
            let radius = node.get_f32("radius", 6.0);
            Ok(filters::non_uniform_blur(src, &blur_map, radius))
        }
        "non_uniform_dir_blur" => {
            let src = req_node(node, "src", bufs)?;
            let blur_map = req_scalar(node, "blur_map", bufs)
                .or_else(|_| req_scalar(node, "mask", bufs))?;
            let angle = node.get_f32("angle", 0.0);
            let length = node.get_f32("length", 0.05);
            let samples = node.get_u32("samples", 12);
            Ok(filters::non_uniform_dir_blur(
                src, &blur_map, angle, length, samples,
            ))
        }
        "histogram_scan" => {
            let src = req_scalar(node, "src", bufs)?;
            let pos = node.get_f32("position", 0.5);
            let contrast = node.get_f32("contrast", 0.5);
            let inv = node.get_f32("invert", 0.0) > 0.5
                || node.get_str("invert", "false").eq_ignore_ascii_case("true");
            Ok(NodeBuf::Scalar(filters::histogram_scan(&src, pos, contrast, inv)))
        }
        "histogram_range" => {
            let src = req_scalar(node, "src", bufs)?;
            let range = node.get_f32("range", 0.5);
            let pos = node.get_f32("position", 0.5);
            Ok(NodeBuf::Scalar(filters::histogram_range(&src, range, pos)))
        }
        "levels" => {
            let src = req_scalar(node, "src", bufs)?;
            let in_lo = node.get_f32("in_low", 0.0);
            let in_hi = node.get_f32("in_high", 1.0);
            let gamma = node.get_f32("gamma", 1.0);
            let out_lo = node.get_f32("out_low", 0.0);
            let out_hi = node.get_f32("out_high", 1.0);
            Ok(NodeBuf::Scalar(filters::levels(
                &src, in_lo, in_hi, gamma, out_lo, out_hi,
            )))
        }
        "auto_levels" => {
            let src = req_node(node, "src", bufs)?;
            let low_clip = node.get_f32("low_clip", 0.0);
            let high_clip = node.get_f32("high_clip", 1.0);
            Ok(filters::auto_levels(src, low_clip, high_clip))
        }
        "curve" => {
            let src = req_scalar(node, "src", bufs)?;
            let pts = node.get_curve("points");
            Ok(NodeBuf::Scalar(filters::curve(&src, pts)))
        }
        "quantize" => {
            let src = req_node(node, "src", bufs)?;
            let steps = node.get_u32("steps", 8);
            let dither = node.get_f32("dither", 0.0);
            let softness = node.get_f32("softness", 0.0);
            Ok(filters::quantize(src, steps, dither, softness))
        }
        "bevel" => {
            let src = req_scalar(node, "src", bufs)?;
            let dist = node.get_f32("distance", 0.03);
            let smooth = node.get_f32("smoothness", 0.005);
            let prof = node.get_str("profile", "round");
            Ok(NodeBuf::Scalar(filters::bevel(&src, dist, smooth, prof)))
        }
        "distance" => {
            let src = req_scalar(node, "src", bufs)?;
            let threshold = node.get_f32("threshold", 0.5);
            let max_dist = node.get_f32("max_dist", 0.15);
            let mode = node.get_str("mode", "outside");
            Ok(NodeBuf::Scalar(filters::distance_transform(
                &src, threshold, max_dist, mode,
            )))
        }
        "halftone" => {
            let src = node
                .get_ref("src")
                .and_then(|id| find_buf(bufs, id))
                .map(|b| b.as_scalar());
            let cells = node.get_u32("cells", 16);
            let shape = node.get_str("shape", "circle");
            let angle = node.get_f32("angle", 0.0);
            let softness = node.get_f32("softness", 0.05);
            let density = node.get_f32("density", 0.5);
            Ok(NodeBuf::Scalar(filters::halftone(
                src.as_ref(),
                w,
                h,
                cells,
                shape,
                angle,
                softness,
                density,
            )))
        }
        "blur" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.006);
            Ok(NodeBuf::Scalar(filters::gaussian_blur(&src, radius)))
        }
        "bilateral_blur" => {
            let src = req_node(node, "src", bufs)?;
            let radius = node.get_u32("radius", 3);
            let sigma_spatial = node.get_f32("sigma_spatial", 2.0);
            let sigma_range = node.get_f32("sigma_range", 0.15);
            Ok(filters::bilateral_blur(src, radius, sigma_spatial, sigma_range))
        }
        "tonemap" => {
            let src = req_node(node, "src", bufs)?;
            let mode = node.get_str("mode", "aces");
            let exposure = node.get_f32("exposure", 1.0);
            let contrast = node.get_f32("contrast", 1.0);
            Ok(filters::tonemap(src, mode, exposure, contrast))
        }
        "unsharp_mask" => {
            let src = req_node(node, "src", bufs)?;
            let radius = node.get_f32("radius", 3.0);
            let amount = node.get_f32("amount", 1.2);
            let threshold = node.get_f32("threshold", 0.02);
            Ok(filters::unsharp_mask(src, radius, amount, threshold))
        }
        "posterize_smooth" => {
            let src = req_node(node, "src", bufs)?;
            let levels = node.get_f32("levels", 6.0);
            let softness = node.get_f32("softness", 0.15);
            Ok(filters::posterize_smooth(src, levels, softness))
        }
        "crosshatch" => {
            let src = node.get_ref("src").and_then(|id| find_buf(bufs, id)).map(|v| v.as_scalar());
            let cells = node.get_f32("cells", 16.0);
            let angle = node.get_f32("angle", 45.0);
            let layers = node.get_u32("layers", 3);
            let line_width = node.get_f32("line_width", 0.25);
            Ok(NodeBuf::Scalar(filters::crosshatch(
                src.as_ref(),
                w,
                h,
                cells,
                angle,
                layers,
                line_width,
            )))
        }
        "kuwahara" => {
            let src = req_node(node, "src", bufs)?;
            let radius = node.get_u32("radius", 3);
            Ok(filters::kuwahara(src, radius))
        }
        "morphology" => {
            let src = req_node(node, "src", bufs)?;
            let mode = node.get_str("mode", "dilate");
            let radius = node.get_u32("radius", 2);
            let kernel = node.get_str("kernel", "disk");
            Ok(filters::morphology(src, mode, radius, kernel))
        }
        "height_to_normal" => {
            let src = req_scalar(node, "src", bufs)?;
            let strength = node.get_f32("strength", 3.5);
            let kernel = node.get_str("kernel", "scharr");
            let fmt = node
                .get_ref("format")
                .and_then(NormalFormat::from_str_name)
                .unwrap_or(mat_normal_fmt);
            Ok(NodeBuf::Color(filters::height_to_normal(
                &src, strength, kernel, fmt,
            )))
        }
        "height_to_ao" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.03);
            let dirs = node.get_u32("directions", 10);
            let steps = node.get_u32("steps", 8);
            let strength = node.get_f32("strength", 1.15);
            let bias = node.get_f32("bias", 0.02);
            Ok(NodeBuf::Scalar(filters::height_to_ao(
                &src, radius, dirs, steps, strength, bias,
            )))
        }
        "height_to_thickness" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.04);
            let dirs = node.get_u32("directions", 10);
            let steps = node.get_u32("steps", 8);
            let strength = node.get_f32("strength", 1.25);
            let bias = node.get_f32("bias", 0.02);
            let inv = node.get_f32("invert", 0.0) > 0.5
                || node.get_str("invert", "false").eq_ignore_ascii_case("true");
            Ok(NodeBuf::Scalar(filters::height_to_thickness(
                &src, radius, dirs, steps, strength, bias, inv,
            )))
        }
        "normal_blend" => {
            let base = req_node(node, "base", bufs)
                .or_else(|_| req_node(node, "a", bufs))?
                .as_color();
            let detail = req_node(node, "detail", bufs)
                .or_else(|_| req_node(node, "b", bufs))?
                .as_color();
            let strength = node.get_f32("strength", 1.0);
            let mode = node.get_str("mode", "rnm");
            Ok(NodeBuf::Color(filters::normal_blend(
                &base, &detail, strength, mode,
            )))
        }
        "height_to_bent_normal" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.03);
            let dirs = node.get_u32("directions", 12);
            let steps = node.get_u32("steps", 8);
            let strength = node.get_f32("strength", 1.2);
            let bias = node.get_f32("bias", 0.02);
            let fmt = node
                .get_ref("format")
                .and_then(NormalFormat::from_str_name)
                .unwrap_or(mat_normal_fmt);
            Ok(NodeBuf::Color(filters::height_to_bent_normal(
                &src, radius, dirs, steps, strength, bias, fmt,
            )))
        }
        "curvature" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.008);
            let intensity = node.get_f32("intensity", 1.5);
            let mode = node.get_str("mode", "laplacian");
            Ok(NodeBuf::Scalar(filters::curvature(&src, radius, intensity, mode)))
        }
        "curvature_ms" => {
            let src = req_scalar(node, "src", bufs)?;
            let radius = node.get_f32("radius", 0.01);
            let strength = node.get_f32("strength", node.get_f32("intensity", 1.5));
            let mode = node.get_str("mode", "both");
            Ok(NodeBuf::Scalar(filters::curvature_ms(
                &src, radius, strength, mode,
            )))
        }
        "weathering" => {
            let kind = node.get_str("kind", "moss");
            let height = req_scalar(node, "height", bufs)?;
            let ao = req_scalar(node, "ao", bufs)?;
            let curv = req_scalar(node, "curv", bufs)?;
            let amount = node.get_f32("amount", 0.35);
            Ok(NodeBuf::Scalar(filters::weathering(
                kind, &height, &ao, &curv, amount, seed,
            )))
        }
        "blend" => {
            let a = req_node(node, "a", bufs)?;
            let b = req_node(node, "b", bufs)?;
            let mask = node
                .get_ref("mask")
                .and_then(|id| find_buf(bufs, id))
                .map(|m| m.as_scalar());
            let opacity = node.get_f32("opacity", 1.0);
            let mode = node.get_str("mode", "mix");
            let contrast = node.get_f32("contrast", 0.2);
            Ok(filters::blend(a, b, mask.as_ref(), opacity, mode, contrast))
        }
        "height_blend" => {
            let a = req_node(node, "a", bufs)?;
            let b = req_node(node, "b", bufs)?;
            let ha = req_scalar(node, "ha", bufs)?;
            let hb = req_scalar(node, "hb", bufs)?;
            let mask = node
                .get_ref("mask")
                .and_then(|id| find_buf(bufs, id))
                .map(|m| m.as_scalar());
            let contrast = node.get_f32("contrast", 0.15);
            Ok(filters::height_blend(a, b, &ha, &hb, mask.as_ref(), contrast))
        }
        "color_ramp" => {
            let src = req_scalar(node, "src", bufs)?;
            let stops = node.get_stops("stops");
            let h_shift = node.get_f32("hue_shift", 0.0);
            let sat = node.get_f32("sat", 1.0);
            let val = node.get_f32("val", 1.0);
            Ok(NodeBuf::Color(filters::color_ramp(
                &src, stops, h_shift, sat, val,
            )))
        }
        "gradient_dynamic" => {
            let src = req_scalar(node, "src", bufs)?;
            let grad = req_node(node, "gradient", bufs)?.as_color();
            let axis = node.get_str("axis", "u");
            let v_pos = node.get_f32("v_pos", node.get_f32("pos", 0.5));
            Ok(NodeBuf::Color(filters::gradient_dynamic(
                &src, &grad, axis, v_pos,
            )))
        }
        "hsl_adjust" => {
            let src = req_node(node, "src", bufs)?.as_color();
            let hue = node.get_f32("hue", 0.0);
            let sat = node.get_f32("sat", 1.0);
            let light = node.get_f32("light", 0.0);
            let contrast = node.get_f32("contrast", 1.0);
            let exposure = node.get_f32("exposure", 0.0);
            Ok(NodeBuf::Color(filters::hsl_adjust(
                &src, hue, sat, light, contrast, exposure,
            )))
        }
        "color_balance" => {
            let src = req_node(node, "src", bufs)?.as_color();
            let sr = node.get_f32("shadow_r", node.get_f32("sr", 0.0));
            let sg = node.get_f32("shadow_g", node.get_f32("sg", 0.0));
            let sb = node.get_f32("shadow_b", node.get_f32("sb", 0.0));
            let mr = node.get_f32("mid_r", node.get_f32("mr", 0.0));
            let mg = node.get_f32("mid_g", node.get_f32("mg", 0.0));
            let mb = node.get_f32("mid_b", node.get_f32("mb", 0.0));
            let hr = node.get_f32("high_r", node.get_f32("hr", 0.0));
            let hg = node.get_f32("high_g", node.get_f32("hg", 0.0));
            let hb = node.get_f32("high_b", node.get_f32("hb", 0.0));
            let preserve_luma = node.get_f32("preserve_luma", 0.0) > 0.5
                || node
                    .get_str("preserve_luma", "false")
                    .eq_ignore_ascii_case("true");
            Ok(NodeBuf::Color(filters::color_balance(
                &src,
                [sr, sg, sb],
                [mr, mg, mb],
                [hr, hg, hb],
                preserve_luma,
            )))
        }
        "flow_warp" => {
            let src = req_node(node, "src", bufs)?;
            let guide = req_scalar(node, "guide", bufs)?;
            let strength = node.get_f32("strength", 0.04);
            let steps = node.get_u32("steps", 4);
            let gravity = node.get_f32("gravity", 0.5);
            Ok(filters::flow_warp(src, &guide, strength, steps, gravity))
        }
        "transform" => {
            let src = req_node(node, "src", bufs)?;
            let ox = node.get_f32("offset_x", 0.0);
            let oy = node.get_f32("offset_y", 0.0);
            let tx = node.get_f32("tile_x", 1.0);
            let ty = node.get_f32("tile_y", 1.0);
            let r90 = node.get_f32("rot_90", 0.0).round() as i32;
            Ok(filters::transform(src, ox, oy, tx, ty, r90))
        }
        "invert" => {
            let src = req_node(node, "src", bufs)?;
            Ok(filters::invert(src))
        }
        "math" => {
            let a = req_scalar(node, "a", bufs)
                .or_else(|_| req_scalar(node, "src", bufs))?;
            let b = node.get_ref("b").and_then(|id| find_buf(bufs, id)).map(|v| v.as_scalar());
            let op = node.get_str("op", "mul");
            let value = node.get_f32("value", 1.0);
            let min_v = node.get_f32("min", 0.0);
            let max_v = node.get_f32("max", 1.0);
            Ok(NodeBuf::Scalar(filters::math_op(
                &a,
                b.as_ref(),
                op,
                value,
                min_v,
                max_v,
            )))
        }
        "pbr_clamp" => {
            let src = req_node(node, "src", bufs)?.as_color();
            let met = node
                .get_ref("metallic")
                .and_then(|id| find_buf(bufs, id))
                .map(|v| v.as_scalar());
            let min_l = node.get_f32("min_luma", 0.03);
            let max_l = node.get_f32("max_luma", 0.85);
            Ok(NodeBuf::Color(filters::pbr_clamp(
                &src,
                met.as_ref(),
                min_l,
                max_l,
            )))
        }
        "normal_normalize" => {
            let src = req_node(node, "src", bufs)?.as_color();
            let min_z = node.get_f32("min_z", 0.15);
            Ok(NodeBuf::Color(filters::normal_normalize(&src, min_z)))
        }
        "seam_fix" => {
            let src = req_node(node, "src", bufs)?;
            let wf = node.get_f32("width", 0.06);
            Ok(filters::seam_fix(src, wf))
        }
        other => Err(format!("unsupported op '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::parse_rgm;
    use crate::presets::find_preset;

    #[test]
    fn test_profile_cpu_dims_hotspots_and_percentages_sum_to_100() {
        let dsl = find_preset("weathered_brick").unwrap().dsl;
        let g = parse_rgm(dsl).unwrap();
        let prof = profile_cpu_dims(&g, Some((64, 64))).unwrap();
        assert_eq!(prof.width, 64);
        assert_eq!(prof.height, 64);
        assert_eq!(prof.nodes.len(), g.live_nodes().len());
        assert!(!prof.hotspots.is_empty() && prof.hotspots.len() <= 5);
        for w in prof.hotspots.windows(2) {
            assert!(w[0].ms >= w[1].ms, "hotspots must be sorted descending");
        }
        let pct_sum: f64 = prof.nodes.iter().map(|n| n.pct).sum();
        assert!(
            (pct_sum - 100.0).abs() < 0.1,
            "node percentage shares must sum to ~100%: {pct_sum}"
        );
        assert!(prof.mpix_per_sec > 0.0);
        let j = prof.to_json();
        assert_eq!(j.get("material").unwrap().as_str(), Some("weathered_brick"));
    }
}
