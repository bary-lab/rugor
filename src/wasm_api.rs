//! Zero-File-I/O Browser WASM & Embedded In-Memory Public API (`wasm32-unknown-unknown` & native).
//! Provides direct string/byte entry points for browser UIs (e.g. `bary-web`) and embedded hosts
//! without requiring filesystem access or threads.

use crate::audit::{
    analyze_pbr_histograms, analyze_tiling_repetition, audit_pbr_maps, diff_pbr_maps,
    validate_dsl_source, ValidatePolicy,
};
use crate::cpu::profile_cpu_dims;
use crate::dsl::{
    diff_graphs, export_graph_dot as dsl_export_graph_dot,
    export_graph_mermaid as dsl_export_graph_mermaid, format_dsl, format_graph, graph_to_ir_json,
    ir_json_to_graph, optimize_graph, optimize_graph_dne, parse_rgm,
};
use crate::export::{
    encode_contact_sheet_png, encode_normal_buf_png, encode_normal_png, encode_packed_png,
    encode_tile_check_2x2_png, glb, mtlx, obj, parse_param_sweep_spec, png, run_param_sweep, usd,
    PackFormat,
};
use crate::image::{f32_to_u16, f32_to_u8, linear_to_srgb, NormalFormat};
use crate::json::JsonValue;
use crate::mipmap::generate_pbr_mipmaps;
use crate::mix::{mix_pbr_materials, pack_material_atlas, MixMaskMode, MixOptions};
use crate::preview::render_material_ball_png;
use crate::{evaluate, EvalBackend};

/// Evaluate a `.rgm` DSL string in memory at `res x res` and return a structured JSON report
/// containing synthesis metadata, active extended channels, and full deterministic PBR audit metrics.
pub fn synthesize_and_audit_json(dsl: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let r = res.clamp(64, 4096);
    let maps = evaluate(&graph, Some(r), EvalBackend::Auto)?;
    let audit = audit_pbr_maps(&maps);
    let obj = JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name)),
        ("width", JsonValue::u(maps.width as usize)),
        ("height", JsonValue::u(maps.height_px as usize)),
        ("normal_format", JsonValue::s(maps.normal_format.as_str())),
        ("backend", JsonValue::s(maps.backend)),
        (
            "compute_ms",
            JsonValue::n((maps.compute_ms * 100.0).round() / 100.0),
        ),
        ("tokens", JsonValue::u(graph.estimated_tokens())),
        ("has_emissive", JsonValue::b(maps.emissive.is_some())),
        ("has_clearcoat", JsonValue::b(maps.clearcoat.is_some())),
        ("has_bent_normal", JsonValue::b(maps.bent_normal.is_some())),
        ("has_anisotropy", JsonValue::b(maps.anisotropy.is_some())),
        ("has_subsurface", JsonValue::b(maps.subsurface.is_some())),
        ("has_opacity", JsonValue::b(maps.opacity.is_some())),
        ("audit", audit.to_json()),
    ]);
    Ok(obj.to_json_pretty())
}

/// Static DAG inspection of a `.rgm` DSL string without running texture synthesis.
pub fn inspect_dsl_json(dsl: &str, res_override: Option<u32>) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let dims = res_override.map(|r| {
        let c = r.clamp(64, 8192);
        (c, c)
    });
    let stats = graph.inspect_stats(dims)?;
    let hist = JsonValue::obj(
        stats
            .op_histogram
            .iter()
            .map(|(op, cnt)| (op.as_str(), JsonValue::u(*cnt)))
            .collect(),
    );
    let obj = JsonValue::obj(vec![
        ("material", JsonValue::s(stats.material)),
        ("width", JsonValue::u(stats.width as usize)),
        ("height", JsonValue::u(stats.height as usize)),
        ("normal_format", JsonValue::s(stats.normal_format)),
        ("seed", JsonValue::u(stats.seed as usize)),
        ("total_nodes", JsonValue::u(stats.total_nodes)),
        ("live_nodes", JsonValue::u(stats.live_nodes)),
        ("dead_nodes", JsonValue::u(stats.dead_nodes)),
        ("dag_depth", JsonValue::u(stats.dag_depth)),
        ("estimated_tokens", JsonValue::u(stats.estimated_tokens)),
        (
            "channels",
            JsonValue::arr(stats.channels.into_iter().map(JsonValue::s).collect()),
        ),
        ("op_histogram", hist),
        ("est_cpu_mem_mb", JsonValue::n(stats.est_cpu_mem_mb)),
        ("est_gpu_mem_mb", JsonValue::n(stats.est_gpu_mem_mb)),
    ]);
    Ok(obj.to_json_pretty())
}

/// Evaluate a `.rgm` DSL in memory and return PBR channel dynamic-range & histogram diagnostics
/// (`p05 / p50 / p95`, `clip_low_pct / clip_high_pct`, and truncation warnings).
pub fn inspect_histogram_json(dsl: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    Ok(analyze_pbr_histograms(&maps).to_json().to_json_pretty())
}

/// Semantic structural diff between two `.rgm` DSL strings, plus optional visual PSNR/MAE delta when `res_override` is `Some(res)`.
pub fn diff_dsl_json(
    old_dsl: &str,
    new_dsl: &str,
    res_override: Option<u32>,
) -> Result<String, String> {
    let old_g = parse_rgm(old_dsl)?;
    let new_g = parse_rgm(new_dsl)?;
    let gdiff = diff_graphs(&old_g, &new_g);

    let visual = match res_override {
        Some(r) => {
            let c = r.clamp(64, 2048);
            let old_maps = evaluate(&old_g, Some(c), EvalBackend::Auto)?;
            let new_maps = evaluate(&new_g, Some(c), EvalBackend::Auto)?;
            let v = diff_pbr_maps(&old_maps, &new_maps);
            JsonValue::obj(vec![
                ("width", JsonValue::u(v.width as usize)),
                ("height", JsonValue::u(v.height as usize)),
                ("old_score", JsonValue::u(v.old_score as usize)),
                ("new_score", JsonValue::u(v.new_score as usize)),
                ("score_delta", JsonValue::i(v.score_delta as i64)),
                (
                    "channels",
                    JsonValue::arr(
                        v.channels
                            .into_iter()
                            .map(|ch| {
                                JsonValue::obj(vec![
                                    ("channel", JsonValue::s(ch.channel)),
                                    ("mae", JsonValue::n(ch.mae)),
                                    ("rmse", JsonValue::n(ch.rmse)),
                                    ("psnr_db", JsonValue::n(ch.psnr_db)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ])
        }
        None => JsonValue::Null,
    };

    let mod_arr = JsonValue::arr(
        gdiff
            .modified_nodes
            .into_iter()
            .map(|m| {
                JsonValue::obj(vec![
                    ("id", JsonValue::s(m.id)),
                    ("old_op", JsonValue::s(m.old_op)),
                    ("new_op", JsonValue::s(m.new_op)),
                    (
                        "changed_params",
                        JsonValue::arr(m.changed_params.into_iter().map(JsonValue::s).collect()),
                    ),
                ])
            })
            .collect(),
    );

    let obj = JsonValue::obj(vec![
        ("old_material", JsonValue::s(gdiff.old_material)),
        ("new_material", JsonValue::s(gdiff.new_material)),
        (
            "header_changes",
            JsonValue::arr(gdiff.header_changes.into_iter().map(JsonValue::s).collect()),
        ),
        (
            "added_nodes",
            JsonValue::arr(gdiff.added_nodes.into_iter().map(JsonValue::s).collect()),
        ),
        (
            "removed_nodes",
            JsonValue::arr(gdiff.removed_nodes.into_iter().map(JsonValue::s).collect()),
        ),
        ("modified_nodes", mod_arr),
        (
            "output_changes",
            JsonValue::arr(gdiff.output_changes.into_iter().map(JsonValue::s).collect()),
        ),
        ("old_tokens", JsonValue::u(gdiff.old_tokens)),
        ("new_tokens", JsonValue::u(gdiff.new_tokens)),
        ("token_delta", JsonValue::i(gdiff.token_delta as i64)),
        ("visual", visual),
    ]);
    Ok(obj.to_json_pretty())
}

/// Synthesize a `.rgm` DSL at `res x res` and render a Cook-Torrance GGX studio material ball PNG in memory.
pub fn render_preview_png_bytes(dsl: &str, res: u32, size: u32) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(render_material_ball_png(&maps, size.clamp(64, 1024)))
}

/// Synthesize a `.rgm` DSL at `res x res` and encode a Khronos glTF 2.0 material sphere `.glb` entirely in memory.
pub fn export_glb_bytes(dsl: &str, res: u32, glb_max_res: u32) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(glb::encode_glb_material_sphere(&maps, glb_max_res.clamp(64, 2048)))
}

/// Synthesize a `.rgm` DSL at `res x res` and encode a real-time engine channel-packed PNG
/// (`orm` -> R=AO,G=Rough,B=Metal; `rma` -> R=Rough,G=Metal,B=AO; `unity` -> R=Metal,G=AO,B=Height,A=1-Rough).
pub fn export_packed_png_bytes(dsl: &str, res: u32, pack_format: &str) -> Result<Vec<u8>, String> {
    let fmt = PackFormat::from_str_name(pack_format)?;
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(encode_packed_png(&maps, fmt))
}

/// Synthesize a `.rgm` DSL at `res x res` and encode the tangent-space normal map PNG (8-bit or 16-bit)
/// in either OpenGL (`gl`/`opengl`, `+Y`) or DirectX (`dx`/`directx`, `-Y`) green-channel convention.
pub fn export_normal_png_bytes(
    dsl: &str,
    res: u32,
    normal_format: &str,
    normal_16bit: bool,
) -> Result<Vec<u8>, String> {
    let target = NormalFormat::from_str_name(normal_format)
        .ok_or_else(|| format!("unknown normal_format '{normal_format}' (expected gl|dx)"))?;
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(encode_normal_png(&maps, target, normal_16bit))
}

/// Synthesize a `.rgm` DSL and encode a specific physically-based PBR mipmap level PNG in memory
/// (linear-light sRGB albedo, unit-renormalized normals, and Toksvig anti-aliased roughness).
pub fn export_mipmap_png_bytes(
    dsl: &str,
    res: u32,
    level: usize,
    channel: &str,
    normal_format: Option<&str>,
    normal_16bit: bool,
) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    let target_nf = match normal_format {
        Some(s) => NormalFormat::from_str_name(s)
            .ok_or_else(|| format!("unknown normal_format '{s}' (expected gl|dx)"))?,
        None => maps.normal_format,
    };
    let chain = generate_pbr_mipmaps(&maps, Some(level + 1));
    let mip = chain
        .get(level)
        .ok_or_else(|| format!("mip level {level} out of range (max {})", chain.len() - 1))?;
    let w = mip.width;
    let h = mip.height;
    match channel.trim().to_ascii_lowercase().as_str() {
        "albedo" => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for p in &mip.albedo.data {
                rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                rgb.push(f32_to_u8(linear_to_srgb(p[2])));
            }
            Ok(png::encode_rgb8(w, h, &rgb))
        }
        "normal" => Ok(encode_normal_buf_png(
            &mip.normal,
            target_nf != mip.normal_format,
            normal_16bit,
        )),
        "roughness" => Ok(png::encode_gray8(
            w,
            h,
            &mip.roughness.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        "metallic" => Ok(png::encode_gray8(
            w,
            h,
            &mip.metallic.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        "height" => Ok(png::encode_gray16(
            w,
            h,
            &mip.height_map.data.iter().map(|&v| f32_to_u16(v)).collect::<Vec<u16>>(),
        )),
        "ao" => Ok(png::encode_gray8(
            w,
            h,
            &mip.ao.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        other => Err(format!(
            "unknown mipmap channel '{other}' (expected albedo|normal|roughness|metallic|height|ao)"
        )),
    }
}

/// Synthesize a `.rgm` DSL and encode an ASWF MaterialX v1.38 `.mtlx` XML document in memory.
pub fn export_mtlx_string(dsl: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(mtlx::encode_mtlx(&maps, "png"))
}

/// Run studio CI quality validation (`rugor validate`) on a `.rgm` DSL string in memory and return JSON.
pub fn validate_dsl_json(
    source: &str,
    dsl: &str,
    res: u32,
    min_score: u32,
    max_dead_nodes: usize,
    max_periodicity: f64,
    strict: bool,
) -> String {
    let policy = ValidatePolicy {
        res: res.clamp(64, 1024),
        min_score,
        max_dead_nodes,
        max_periodicity,
        strict,
    };
    validate_dsl_source(source, dsl, &policy, EvalBackend::Auto)
        .to_json()
        .to_json_pretty()
}

/// Synthesize a `.rgm` DSL and encode an OpenUSD `#usda 1.0` scene + `UsdPreviewSurface` in memory.
pub fn export_usda_string(dsl: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(usd::encode_usda(&maps, "png"))
}

/// Synthesize a `.rgm` DSL and export its `height` channel as a watertight, smooth-normal
/// Wavefront `.obj` 3D displaced relief mesh in memory (ready for Blender / ZBrush / CNC / 3D printing).
pub fn export_displaced_obj_str(
    dsl: &str,
    res: u32,
    mesh_res: u32,
    disp_scale: f32,
) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 2048)), EvalBackend::Auto)?;
    Ok(obj::export_displaced_obj(&maps, mesh_res, disp_scale))
}

/// Search all 40 built-in presets by free-text query and optional `--has` extended PBR channel filter.
pub fn search_presets_json(query: &str, has_channel: Option<&str>) -> String {
    let hits = crate::presets::search_presets(query, has_channel);
    let items: Vec<JsonValue> = hits
        .into_iter()
        .map(|p| {
            let tags = crate::presets::preset_tags(p);
            let exts = crate::presets::preset_extended_channels(p);
            JsonValue::obj(vec![
                ("id", JsonValue::s(p.id)),
                ("category", JsonValue::s(p.category)),
                ("tags", JsonValue::arr(tags.into_iter().map(JsonValue::s).collect())),
                (
                    "extended_channels",
                    JsonValue::arr(exts.into_iter().map(JsonValue::s).collect()),
                ),
                ("summary", JsonValue::s(p.summary)),
            ])
        })
        .collect();
    JsonValue::obj(vec![
        ("query", JsonValue::s(query)),
        ("count", JsonValue::u(items.len())),
        ("presets", JsonValue::arr(items)),
    ])
    .to_json_pretty()
}

/// Match raw PNG reference photo bytes against all 40 built-in presets, returning Top-K JSON rankings.
pub fn match_png_bytes_json(png_bytes: &[u8], top_k: usize, res: u32) -> Result<String, String> {
    let matches = crate::presets::match_png_bytes_to_presets(png_bytes, top_k, res)?;
    let arr: Vec<JsonValue> = matches.iter().map(crate::presets::PresetMatch::to_json).collect();
    Ok(JsonValue::obj(vec![
        ("top_k", JsonValue::u(arr.len())),
        ("res", JsonValue::u(res.clamp(32, 128) as usize)),
        ("matches", JsonValue::arr(arr)),
    ])
    .to_json_pretty())
}

/// Match raw PNG reference photo bytes against built-in presets and emit cleanly formatted,
/// auto-tinted editable `.rgm` procedural DSL source (with an inserted `hsl_adjust` node).
pub fn match_and_emit_rgm(png_bytes: &[u8], res: u32) -> Result<String, String> {
    Ok(crate::presets::match_png_bytes_and_emit_rgm(png_bytes, 3, res)?.rgm_source)
}

/// Synthesize a `.rgm` DSL and export its heightfield as a strictly closed, watertight 2-manifold
/// binary `.stl` 3D relief solid tile (`X,Y in [0, size_mm]`, flat bottom `Z=0`, top `base_mm + h*disp_mm`).
pub fn export_displaced_stl_bytes(
    dsl: &str,
    res: u32,
    mesh_res: u32,
    size_mm: f32,
    disp_mm: f32,
    base_mm: f32,
) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    Ok(crate::export::stl::export_displaced_stl(
        &maps, mesh_res, size_mm, disp_mm, base_mm,
    ))
}

/// Synthesize a `.rgm` DSL and emit a drop-in native game/web engine material file string
/// (`godot` `.tres` | `unity` `.mat` YAML | `threejs` `.mjs` ES module).
pub fn export_engine_material_str(dsl: &str, res: u32, engine: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    crate::export::engine::export_engine_material_str(&maps, engine)
}

/// Synthesize a `.rgm` DSL and pack custom 3- or 4-channel PNG bytes using `--pack-expr` syntax
/// (e.g. `"R=ao,G=roughness,B=metallic,A=opacity"` or `"R=metallic,G=ao,B=height,A=1-roughness"`).
pub fn pack_channels_png_bytes(dsl: &str, res: u32, expr: &str) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    Ok(crate::export::encode_packed_expr_png(&maps, expr)?.0)
}

/// Synthesize a `.rgm` DSL, apply a custom `--pack-expr`, and return base64-encoded PNG data
/// for zero-copy JavaScript / WASM browser consumption.
pub fn rugor_pack_channels_png_base64(dsl: &str, res: u32, expr: &str) -> Result<String, String> {
    let bytes = pack_channels_png_bytes(dsl, res, expr)?;
    Ok(crate::export::html::base64_encode(&bytes))
}

/// Synthesize a `.rgm` DSL and generate energy-conserving multi-LOD metrics JSON (dimensions,
/// mean linear albedo, Toksvig roughness, and opacity coverage) for `--lods` CSV sizes.
pub fn generate_lods_metrics_json(dsl: &str, res: u32, lods_csv: &str) -> Result<String, String> {
    let lods = crate::mipmap::parse_lods_spec(lods_csv)?;
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    let chain = crate::mipmap::generate_pbr_mipmaps(&maps, None);
    let mut items = Vec::with_capacity(lods.len());
    for sz in lods {
        if let Some(lod) = crate::mipmap::generate_pbr_lod_from_chain(&chain, sz) {
            let n = lod.albedo.data.len().max(1) as f64;
            let alb_mean = lod
                .albedo
                .data
                .iter()
                .map(|p| (p[0] + p[1] + p[2]) as f64 / 3.0)
                .sum::<f64>()
                / n;
            let rgh_mean = lod.roughness.data.iter().map(|&v| v as f64).sum::<f64>() / n;
            let op_mean = lod
                .opacity
                .as_ref()
                .map(|b| b.data.iter().map(|&v| v as f64).sum::<f64>() / n)
                .unwrap_or(1.0);
            items.push(JsonValue::obj(vec![
                ("target", JsonValue::u(sz as usize)),
                ("width", JsonValue::u(lod.width as usize)),
                ("height", JsonValue::u(lod.height as usize)),
                ("albedo_mean", JsonValue::n((alb_mean * 10_000.0).round() / 10_000.0)),
                ("roughness_mean", JsonValue::n((rgh_mean * 10_000.0).round() / 10_000.0)),
                ("opacity_mean", JsonValue::n((op_mean * 10_000.0).round() / 10_000.0)),
            ]));
        }
    }
    Ok(JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name)),
        ("lods", JsonValue::arr(items)),
    ])
    .to_json_pretty())
}

/// Synthesize two `.rgm` DSLs at `res x res` and encode a false-color PBR difference heatmap PNG
/// (`black=0`, `cyan=minor`, `yellow/red=major`) in memory.
pub fn diff_dsl_heatmap_png_bytes(
    old_dsl: &str,
    new_dsl: &str,
    res: u32,
) -> Result<Vec<u8>, String> {
    let old_g = parse_rgm(old_dsl)?;
    let new_g = parse_rgm(new_dsl)?;
    let r = res.clamp(64, 1024);
    let old_m = evaluate(&old_g, Some(r), EvalBackend::Auto)?;
    let new_m = evaluate(&new_g, Some(r), EvalBackend::Auto)?;
    Ok(crate::audit::encode_diff_heatmap_png(&old_m, &new_m))
}

/// Format a `.rgm` DSL string into canonical form (optionally running CSE+DNE optimization first).
pub fn format_dsl_str(dsl: &str, optimize: bool) -> Result<String, String> {
    format_dsl(dsl, optimize)
}

/// Convert a `.rgm` DSL string into the lossless JSON Graph IR (`version: 1`).
pub fn dsl_to_ir_json(dsl: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    graph_to_ir_json(&graph)
}

/// Convert a JSON Graph IR document back into canonical `.rgm` DSL source.
pub fn ir_json_to_dsl(ir_json: &str) -> Result<String, String> {
    let graph = ir_json_to_graph(ir_json)?;
    format_graph(&graph)
}

/// Export a `.rgm` material DAG as a Mermaid `flowchart LR` diagram string in memory.
pub fn export_graph_mermaid(dsl: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    dsl_export_graph_mermaid(&graph)
}

/// Export a `.rgm` material DAG as a Graphviz DOT (`digraph`) diagram string in memory.
pub fn export_graph_dot(dsl: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    dsl_export_graph_dot(&graph)
}

/// Run Dead-Node Elimination (`optimize_graph_dne`) on a `.rgm` DSL in memory and return JSON
/// containing `before_nodes`, `after_nodes`, `removed_nodes`, and the pruned `dsl`.
pub fn optimize_dsl_dne_json(dsl: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let (opt, rep) = optimize_graph_dne(&graph)?;
    let obj = JsonValue::obj(vec![
        ("before_nodes", JsonValue::u(rep.before_nodes)),
        ("after_nodes", JsonValue::u(rep.after_nodes)),
        (
            "removed_nodes",
            JsonValue::arr(rep.removed_nodes.into_iter().map(JsonValue::s).collect()),
        ),
        ("dsl", JsonValue::s(opt.to_dsl())),
    ]);
    Ok(obj.to_json_pretty())
}

/// Run combined CSE + DNE optimization (`optimize_graph`) on a `.rgm` DSL in memory and return
/// JSON with `before_nodes`, `after_nodes`, `cse_merged`, `dne_removed`, and optimized `dsl`.
pub fn optimize_dsl_json(dsl: &str) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let (opt, rep) = optimize_graph(&graph)?;
    let obj = JsonValue::obj(vec![
        ("before_nodes", JsonValue::u(rep.before_nodes)),
        ("after_nodes", JsonValue::u(rep.after_nodes)),
        ("cse_merged", JsonValue::u(rep.cse_merged)),
        ("dne_removed", JsonValue::u(rep.dne_removed)),
        (
            "removed_nodes",
            JsonValue::arr(rep.removed_nodes.into_iter().map(JsonValue::s).collect()),
        ),
        ("dsl", JsonValue::s(opt.to_dsl())),
    ]);
    Ok(obj.to_json_pretty())
}

/// Profile every live node in a `.rgm` DSL at `res x res` on CPU and return JSON timings/hotspots.
pub fn profile_dsl_json(dsl: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let r = res.clamp(64, 2048);
    let prof = profile_cpu_dims(&graph, Some((r, r)))?;
    Ok(prof.to_json().to_json_pretty())
}

/// Synthesize a `.rgm` DSL and encode an exact 2x2 albedo seamlessness QA PNG in memory.
pub fn export_tile_check_png_bytes(dsl: &str, res: u32) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    Ok(encode_tile_check_2x2_png(&maps))
}

/// Synthesize a `.rgm` DSL and encode a 2x3 6-channel PBR contact sheet PNG in memory.
pub fn export_contact_sheet_png_bytes(dsl: &str, res: u32, cell: u32) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let maps = evaluate(&graph, Some(res.clamp(64, 1024)), EvalBackend::Auto)?;
    Ok(encode_contact_sheet_png(&maps, cell))
}

/// Run a Look-Dev parameter sweep (`<node.key=v1,v2,...>`) in memory and return JSON metrics.
pub fn sweep_dsl_json(dsl: &str, param_spec: &str, res: u32) -> Result<String, String> {
    let graph = parse_rgm(dsl)?;
    let (key, vals) = parse_param_sweep_spec(param_spec)?;
    let sw = run_param_sweep(&graph, &key, &vals, res, EvalBackend::Auto)?;
    Ok(sw.to_json().to_json_pretty())
}

/// Run a Look-Dev parameter sweep (`<node.key=v1,v2,...>`) in memory and return the stitched
/// horizontal sRGB albedo comparison strip PNG bytes.
pub fn sweep_dsl_png_bytes(dsl: &str, param_spec: &str, res: u32) -> Result<Vec<u8>, String> {
    let graph = parse_rgm(dsl)?;
    let (key, vals) = parse_param_sweep_spec(param_spec)?;
    let sw = run_param_sweep(&graph, &key, &vals, res, EvalBackend::Auto)?;
    Ok(sw.strip_png)
}

/// Mix two `.rgm` PBR materials in memory across all channels (`height|noise|gradient|constant`)
/// and return structured JSON containing audit score, tiling repetition report, and active channels.
pub fn mix_dsl_and_audit_json(
    dsl_a: &str,
    dsl_b: &str,
    mask_mode: &str,
    amount: f32,
    contrast: f32,
    res: u32,
) -> Result<String, String> {
    let ga = parse_rgm(dsl_a)?;
    let gb = parse_rgm(dsl_b)?;
    let r = res.clamp(64, 2048);
    let ma = evaluate(&ga, Some(r), EvalBackend::Auto)?;
    let mb = evaluate(&gb, Some(r), EvalBackend::Auto)?;
    let mode = MixMaskMode::from_str_name(mask_mode)?;
    let mixed = mix_pbr_materials(
        &ma,
        &mb,
        &MixOptions {
            mask_mode: mode,
            amount,
            contrast,
            seed: ga.seed ^ gb.seed.rotate_left(7),
        },
    )?;
    let audit = audit_pbr_maps(&mixed);
    let tiling = analyze_tiling_repetition(&mixed);
    let obj = JsonValue::obj(vec![
        ("material", JsonValue::s(mixed.name)),
        ("width", JsonValue::u(mixed.width as usize)),
        ("height", JsonValue::u(mixed.height_px as usize)),
        ("mask_mode", JsonValue::s(mode.as_str())),
        ("amount", JsonValue::n((amount as f64 * 1000.0).round() / 1000.0)),
        ("audit", audit.to_json()),
        ("tiling", tiling.to_json()),
    ]);
    Ok(obj.to_json_pretty())
}

/// Mix two `.rgm` PBR materials in memory and return a raytraced preview material ball PNG.
pub fn mix_dsl_preview_png_bytes(
    dsl_a: &str,
    dsl_b: &str,
    mask_mode: &str,
    amount: f32,
    contrast: f32,
    res: u32,
    preview_size: u32,
) -> Result<Vec<u8>, String> {
    let ga = parse_rgm(dsl_a)?;
    let gb = parse_rgm(dsl_b)?;
    let r = res.clamp(64, 2048);
    let ma = evaluate(&ga, Some(r), EvalBackend::Auto)?;
    let mb = evaluate(&gb, Some(r), EvalBackend::Auto)?;
    let mode = MixMaskMode::from_str_name(mask_mode)?;
    let mixed = mix_pbr_materials(
        &ma,
        &mb,
        &MixOptions {
            mask_mode: mode,
            amount,
            contrast,
            seed: ga.seed ^ gb.seed.rotate_left(7),
        },
    )?;
    Ok(render_material_ball_png(&mixed, preview_size.clamp(64, 1024)))
}

/// Pack 1..=16 `.rgm` DSL materials in memory into a PBR trim-sheet / atlas and return the JSON
/// manifest containing pixel rects, normalized UV bounds, channels, and per-tile audit scores.
pub fn pack_atlas_manifest_json(
    dsls: &[&str],
    res: u32,
    cols: Option<u32>,
) -> Result<String, String> {
    let r = res.clamp(64, 1024);
    let mut items = Vec::with_capacity(dsls.len());
    for (idx, dsl) in dsls.iter().enumerate() {
        let g = parse_rgm(dsl)?;
        let m = evaluate(&g, Some(r), EvalBackend::Auto)?;
        items.push((format!("tile_{idx}"), m));
    }
    let atlas = pack_material_atlas(&items, cols)?;
    Ok(atlas.manifest_json(&[]).to_json_pretty())
}

/// Pack 1..=16 `.rgm` DSL materials in memory into a PBR atlas and encode one channel
/// (`albedo|normal|roughness|metallic|height|ao`) as PNG bytes.
pub fn pack_atlas_channel_png_bytes(
    dsls: &[&str],
    res: u32,
    cols: Option<u32>,
    channel: &str,
) -> Result<Vec<u8>, String> {
    let r = res.clamp(64, 1024);
    let mut items = Vec::with_capacity(dsls.len());
    for (idx, dsl) in dsls.iter().enumerate() {
        let g = parse_rgm(dsl)?;
        let m = evaluate(&g, Some(r), EvalBackend::Auto)?;
        items.push((format!("tile_{idx}"), m));
    }
    let atlas = pack_material_atlas(&items, cols)?;
    let (w, h) = (atlas.maps.width, atlas.maps.height_px);
    match channel.trim().to_ascii_lowercase().as_str() {
        "albedo" => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for p in &atlas.maps.albedo.data {
                rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                rgb.push(f32_to_u8(linear_to_srgb(p[2])));
            }
            Ok(png::encode_rgb8(w, h, &rgb))
        }
        "normal" => Ok(encode_normal_png(&atlas.maps, atlas.maps.normal_format, false)),
        "roughness" => Ok(png::encode_gray8(
            w,
            h,
            &atlas.maps.roughness.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        "metallic" => Ok(png::encode_gray8(
            w,
            h,
            &atlas.maps.metallic.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        "height" => Ok(png::encode_gray16(
            w,
            h,
            &atlas.maps.height.data.iter().map(|&v| f32_to_u16(v)).collect::<Vec<u16>>(),
        )),
        "ao" => Ok(png::encode_gray8(
            w,
            h,
            &atlas.maps.ao.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
        )),
        other => Err(format!(
            "unknown atlas channel '{other}' (expected albedo|normal|roughness|metallic|height|ao)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;
    use crate::presets::find_preset;

    #[test]
    fn test_wasm_api_end_to_end_and_malformed_zero_panic() {
        let dsl = find_preset("brushed_titanium").unwrap().dsl;

        let synth = parse_json(&synthesize_and_audit_json(dsl, 64).unwrap()).unwrap();
        assert_eq!(synth.get("audit").unwrap().get("score").unwrap().as_u64(), Some(100));

        let insp = parse_json(&inspect_dsl_json(dsl, Some(1024)).unwrap()).unwrap();
        assert_eq!(insp.get("width").unwrap().as_u64(), Some(1024));
        assert!(insp.get("dag_depth").unwrap().as_u64().unwrap() >= 3);

        let dsl2 = dsl.replace("seed: 101", "seed: 202");
        let diff = parse_json(&diff_dsl_json(dsl, &dsl2, Some(64)).unwrap()).unwrap();
        assert!(diff.get("visual").unwrap().get("channels").unwrap().as_array().unwrap().len() >= 6);

        let png = render_preview_png_bytes(dsl, 64, 64).unwrap();
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let glb_b = export_glb_bytes(dsl, 64, 64).unwrap();
        assert_eq!(&glb_b[0..4], b"glTF");

        for fmt in ["orm", "rma", "unity"] {
            let p_bytes = export_packed_png_bytes(dsl, 64, fmt).unwrap();
            assert_eq!(&p_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }
        assert!(export_packed_png_bytes(dsl, 64, "bogus").is_err());

        for nf in ["gl", "dx"] {
            let n8 = export_normal_png_bytes(dsl, 64, nf, false).unwrap();
            let n16 = export_normal_png_bytes(dsl, 64, nf, true).unwrap();
            assert_eq!(&n8[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
            assert_eq!(&n16[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }
        assert!(export_normal_png_bytes(dsl, 64, "invalid", false).is_err());

        let mip1_alb = export_mipmap_png_bytes(dsl, 64, 1, "albedo", None, false).unwrap();
        let mip1_rgh = export_mipmap_png_bytes(dsl, 64, 1, "roughness", None, false).unwrap();
        assert_eq!(&mip1_alb[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&mip1_rgh[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(export_mipmap_png_bytes(dsl, 64, 1, "bogus", None, false).is_err());

        let mtlx_s = export_mtlx_string(dsl, 64).unwrap();
        assert!(mtlx_s.contains("<materialx version=\"1.38\">"));

        let usda_s = export_usda_string(dsl, 64).unwrap();
        assert!(usda_s.starts_with("#usda 1.0\n"));

        // Malformed DSL must return clean Err without panicking!
        assert!(synthesize_and_audit_json("not valid {{{", 64).is_err());
        assert!(inspect_dsl_json("", None).is_err());
        assert!(diff_dsl_json("bad", dsl, None).is_err());
        assert!(export_glb_bytes("material \"x\" { }", 64, 64).is_err());
    }

    #[test]
    fn test_wasm_api_export_usda_spec_channels() {
        let dsl = find_preset("calacatta_gold_marble").unwrap().dsl;
        let usda = export_usda_string(dsl, 64).unwrap();
        assert!(usda.starts_with("#usda 1.0\n"));
        assert!(usda.contains("uniform token info:id = \"UsdPreviewSurface\""));
        assert!(usda.contains("uniform token info:id = \"UsdPrimvarReader_float2\""));
        assert!(usda.contains("float4 inputs:scale = (2, 2, 2, 1)"));
        assert!(usda.contains("float4 inputs:bias = (-1, -1, -1, 0)"));
        assert!(usda.contains("token inputs:sourceColorSpace = \"sRGB\""));
        assert!(usda.contains("token inputs:sourceColorSpace = \"raw\""));
        assert!(usda.contains("inputs:clearcoat.connect"));
        assert!(usda.contains("float inputs:clearcoatRoughness = 0.08"));
        assert!(usda.contains("inputs:subsurface.connect"));

        let mmd = export_graph_mermaid(dsl).unwrap();
        assert!(mmd.starts_with("flowchart LR\n"));
        assert!(mmd.contains("==>|albedo| PBR_OUTPUT"));
        let dot = export_graph_dot(dsl).unwrap();
        assert!(dot.starts_with("digraph "));
        let dne = parse_json(&optimize_dsl_dne_json(dsl).unwrap()).unwrap();
        assert_eq!(dne.get("before_nodes").unwrap().as_u64(), dne.get("after_nodes").unwrap().as_u64());
    }

    #[test]
    fn test_wasm_api_optimize_dsl_cse_dne() {
        let dsl = r#"material "wasm_opt" {
  res: 64
  seed: 5
  a = fbm(mode=simplex, scale=4, octaves=3)
  b = fbm(octaves=3, mode=simplex, scale=4)
  dead = perlin(scale=8)
  h = blend(a=a, b=b, mode=mix, opacity=0.5)
  n = height_to_normal(src=h, strength=2.0)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color_ramp(src=h, stops=[0.0:#4a4a4a, 1.0:#b8b8b8])
  r = constant(0.5)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
        let opt = parse_json(&optimize_dsl_json(dsl).unwrap()).unwrap();
        assert_eq!(opt.get("before_nodes").unwrap().as_u64(), Some(9));
        assert_eq!(opt.get("cse_merged").unwrap().as_u64(), Some(1));
        assert_eq!(opt.get("dne_removed").unwrap().as_u64(), Some(1));
        assert_eq!(opt.get("after_nodes").unwrap().as_u64(), Some(7));

        let prof = parse_json(&profile_dsl_json(dsl, 64).unwrap()).unwrap();
        assert_eq!(prof.get("nodes").unwrap().as_array().unwrap().len(), 8);

        let t2 = export_tile_check_png_bytes(dsl, 64).unwrap();
        assert_eq!(&t2[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let cs = export_contact_sheet_png_bytes(dsl, 64, 64).unwrap();
        assert_eq!(&cs[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let sw_j = parse_json(&sweep_dsl_json(dsl, "r.value=0.3,0.6", 64).unwrap()).unwrap();
        assert_eq!(sw_j.get("variants").unwrap().as_array().unwrap().len(), 2);
        let sw_p = sweep_dsl_png_bytes(dsl, "r.value=0.3,0.6", 64).unwrap();
        assert_eq!(&sw_p[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let dsl_b = find_preset("weathered_brick").unwrap().dsl;
        let mix_j = parse_json(&mix_dsl_and_audit_json(dsl, dsl_b, "height", 0.5, 4.0, 64).unwrap()).unwrap();
        assert!(mix_j.get("audit").is_some() && mix_j.get("tiling").is_some());
        let mix_p = mix_dsl_preview_png_bytes(dsl, dsl_b, "noise", 0.4, 3.0, 64, 64).unwrap();
        assert_eq!(&mix_p[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    }

    #[test]
    fn test_wasm_api_pack_atlas_2x2_and_channels() {
        let a = find_preset("brushed_titanium").unwrap().dsl;
        let b = find_preset("weathered_brick").unwrap().dsl;
        let c = find_preset("walnut_parquet_wood").unwrap().dsl;
        let d = find_preset("hex_ceramic_mosaic").unwrap().dsl;
        let mj = parse_json(&pack_atlas_manifest_json(&[a, b, c, d], 64, Some(2)).unwrap()).unwrap();
        assert_eq!(mj.get("width").unwrap().as_u64(), Some(128));
        assert_eq!(mj.get("height").unwrap().as_u64(), Some(128));
        assert_eq!(mj.get("tiles").unwrap().as_array().unwrap().len(), 4);
        for ch in ["albedo", "normal", "roughness", "metallic", "height", "ao"] {
            let bytes = pack_atlas_channel_png_bytes(&[a, b, c, d], 64, Some(2), ch).unwrap();
            assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }
        assert!(pack_atlas_channel_png_bytes(&[a, b], 64, Some(2), "bogus").is_err());
    }

    #[test]
    fn test_wasm_api_validate_dsl_json_pass_and_violations() {
        let good = find_preset("calacatta_gold_marble").unwrap().dsl;
        let ok_j = parse_json(&validate_dsl_json("marble.rgm", good, 64, 90, 0, 0.85, false)).unwrap();
        assert_eq!(ok_j.get("passed").unwrap().as_bool(), Some(true));
        assert_eq!(ok_j.get("score").unwrap().as_u64(), Some(100));
        assert_eq!(ok_j.get("dead_nodes").unwrap().as_u64(), Some(0));

        // Regular 4x4 geometric mosaic cleanly triggers periodicity gate under tight threshold
        let geom = find_preset("moroccan_zellige_mosaic").unwrap().dsl;
        let per_j = parse_json(&validate_dsl_json("zellige.rgm", geom, 64, 90, 0, 0.50, false)).unwrap();
        assert_eq!(per_j.get("passed").unwrap().as_bool(), Some(false));
        assert_eq!(per_j.get("score").unwrap().as_u64(), Some(100));

        let bad_j = parse_json(&validate_dsl_json("bad.rgm", "invalid {{{", 64, 85, 0, 0.85, true)).unwrap();
        assert_eq!(bad_j.get("passed").unwrap().as_bool(), Some(false));
        assert!(!bad_j.get("violations").unwrap().as_array().unwrap().is_empty());
    }

    #[test]
    fn test_wasm_api_format_dsl_and_bidirectional_ir_json() {
        let raw = find_preset("moroccan_zellige_mosaic").unwrap().dsl;
        let fmt1 = format_dsl_str(raw, false).unwrap();
        let fmt2 = format_dsl_str(&fmt1, false).unwrap();
        assert_eq!(fmt1, fmt2);

        let ir = dsl_to_ir_json(&fmt1).unwrap();
        let ir_j = parse_json(&ir).unwrap();
        assert_eq!(ir_j.get("version").unwrap().as_u64(), Some(1));
        assert!(ir_j.get("nodes").unwrap().as_array().unwrap().len() >= 10);
        let back = ir_json_to_dsl(&ir).unwrap();
        assert_eq!(fmt1, back);

        assert!(ir_json_to_dsl("{bad json").is_err());
        assert!(ir_json_to_dsl("{\"version\": 99}").is_err());
    }

    #[test]
    fn test_wasm_api_search_match_and_displaced_obj() {
        let sj = parse_json(&search_presets_json("marble", Some("subsurface"))).unwrap();
        assert!(sj.get("count").unwrap().as_u64().unwrap() >= 1);

        let dsl = find_preset("weathered_brick").unwrap().dsl;
        let obj = export_displaced_obj_str(dsl, 64, 16, 0.1).unwrap();
        assert!(obj.contains("o weathered_brick"));
        assert!(obj.contains("v ") && obj.contains("vt ") && obj.contains("vn ") && obj.contains("f "));

        let g = parse_rgm(dsl).unwrap();
        let maps = evaluate(&g, Some(64), EvalBackend::Cpu).unwrap();
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for px in &maps.albedo.data {
            rgb.push(f32_to_u8(linear_to_srgb(px[0])));
            rgb.push(f32_to_u8(linear_to_srgb(px[1])));
            rgb.push(f32_to_u8(linear_to_srgb(px[2])));
        }
        let png_bytes = png::encode_rgb8(64, 64, &rgb);
        let mj = parse_json(&match_png_bytes_json(&png_bytes, 3, 64).unwrap()).unwrap();
        let top0 = &mj.get("matches").unwrap().as_array().unwrap()[0];
        assert_eq!(top0.get("id").unwrap().as_str(), Some("weathered_brick"));
        assert!(top0.get("similarity").unwrap().as_f64().unwrap() > 98.0);
    }

    #[test]
    fn test_wasm_api_stl_bytes_and_match_emit_rgm() {
        let dsl = find_preset("weathered_brick").unwrap().dsl;
        let stl = export_displaced_stl_bytes(dsl, 64, 12, 50.0, 3.0, 2.0).unwrap();
        let expected_tris = 2 * 12 * 12 + 12 * 12;
        assert_eq!(stl.len(), 84 + 50 * expected_tris);

        let g = parse_rgm(dsl).unwrap();
        let maps = evaluate(&g, Some(64), EvalBackend::Cpu).unwrap();
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for px in &maps.albedo.data {
            rgb.push(f32_to_u8(linear_to_srgb(px[0])));
            rgb.push(f32_to_u8(linear_to_srgb(px[1])));
            rgb.push(f32_to_u8(linear_to_srgb(px[2])));
        }
        let png_bytes = png::encode_rgb8(64, 64, &rgb);
        let emitted_dsl = match_and_emit_rgm(&png_bytes, 64).unwrap();
        assert!(emitted_dsl.contains("hsl_adjust"));
        assert!(parse_rgm(&emitted_dsl).is_ok());
    }

    #[test]
    fn test_wasm_api_engine_material_exports_and_diff_heatmap() {
        let dsl_a = find_preset("cathedral_stained_glass").unwrap().dsl;
        let dsl_b = find_preset("weathered_brick").unwrap().dsl;

        let tres = export_engine_material_str(dsl_a, 64, "godot").unwrap();
        assert!(tres.contains("StandardMaterial3D") && tres.contains("emission_enabled = true"));
        let mat = export_engine_material_str(dsl_a, 64, "unity").unwrap();
        assert!(mat.starts_with("%YAML 1.1") && mat.contains("_MaskMap") && mat.contains("_EmissionMap"));
        let js = export_engine_material_str(dsl_a, 64, "threejs").unwrap();
        assert!(js.contains("MeshPhysicalMaterial") && js.contains("emissiveMap"));
        let ue = export_engine_material_str(dsl_a, 64, "unreal").unwrap();
        assert!(ue.contains("import unreal") && ue.contains("MaterialInstanceConstant"));
        let bl = export_engine_material_str(dsl_a, 64, "blender").unwrap();
        assert!(bl.contains("import bpy") && bl.contains("BSDF_PRINCIPLED") && bl.contains("Emission Color"));
        assert!(export_engine_material_str(dsl_a, 64, "unknown").is_err());

        let same_hm = diff_dsl_heatmap_png_bytes(dsl_a, dsl_a, 64).unwrap();
        let same_dec = png::decode_png(&same_hm).unwrap();
        assert!(same_dec.rgba.iter().all(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0));

        let diff_hm = diff_dsl_heatmap_png_bytes(dsl_a, dsl_b, 64).unwrap();
        let diff_dec = png::decode_png(&diff_hm).unwrap();
        assert!(diff_dec.rgba.iter().any(|p| p[0] > 0.5 || p[1] > 0.5));
    }

    #[test]
    fn test_wasm_api_opacity_channel_glb_usda_mtlx_and_ir() {
        let dsl = r#"material "wasm_cutout_mesh" {
  res: 64
  dots = halftone(cells=6, shape=circle, softness=0.04)
  mask = invert(src=dots)
  alb = color(#9aa4b0)
  n = height_to_normal(src=mask, strength=2.0)
  r = constant(0.32)
  m = constant(0.88)
  ao = constant(0.95)
  output {
    albedo: alb
    normal: n
    roughness: r
    metallic: m
    height: mask
    ao: ao
    opacity: mask
  }
}"#;
        let synth = parse_json(&synthesize_and_audit_json(dsl, 64).unwrap()).unwrap();
        assert_eq!(synth.get("has_opacity").unwrap().as_bool(), Some(true));

        let ir = dsl_to_ir_json(dsl).unwrap();
        let back = ir_json_to_dsl(&ir).unwrap();
        assert!(back.contains("opacity: mask"));

        let glb = export_glb_bytes(dsl, 64, 64).unwrap();
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let glb_json = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
        assert!(glb_json.contains("\"alphaMode\":\"MASK\"") || glb_json.contains("\"alphaMode\": \"MASK\""));

        let usda = export_usda_string(dsl, 64).unwrap();
        assert!(usda.contains("inputs:opacity.connect") && usda.contains("inputs:opacityThreshold = 0.5"));

        let mtlx = export_mtlx_string(dsl, 64).unwrap();
        assert!(mtlx.contains("geometry_opacity") && mtlx.contains("out_opacity_c3"));

        let bl = export_engine_material_str(dsl, 64, "blender").unwrap();
        assert!(bl.contains("bsdf.inputs['Alpha']") && bl.contains("mat.blend_method = 'CLIP'"));
    }

    #[test]
    fn test_wasm_api_presets_41_and_42_opacity_audit_and_five_engines() {
        for id in ["perforated_speaker_grille", "autumn_leaf_scatter"] {
            let dsl = find_preset(id).unwrap().dsl;
            let synth = parse_json(&synthesize_and_audit_json(dsl, 64).unwrap()).unwrap();
            assert_eq!(synth.get("has_opacity").unwrap().as_bool(), Some(true));
            assert_eq!(synth.get("audit").unwrap().get("score").unwrap().as_u64(), Some(100));

            let glb = export_glb_bytes(dsl, 64, 64).unwrap();
            let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
            let glb_json = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
            assert!(glb_json.contains("MASK"));

            let usda = export_usda_string(dsl, 64).unwrap();
            assert!(usda.contains("inputs:opacityThreshold = 0.5"));

            let mtlx = export_mtlx_string(dsl, 64).unwrap();
            assert!(mtlx.contains("geometry_opacity") && mtlx.contains("out_opacity_c3"));

            for eng in ["godot", "unity", "threejs", "unreal", "blender"] {
                let src = export_engine_material_str(dsl, 64, eng).unwrap();
                assert!(!src.is_empty(), "{id} empty export for {eng}");
            }
        }
    }

    #[test]
    fn test_wasm_api_search_opacity_channel_json() {
        let j = parse_json(&search_presets_json("", Some("opacity"))).unwrap();
        assert!(j.get("count").unwrap().as_u64().unwrap() >= 2);
        let arr = j.get("presets").unwrap().as_array().unwrap();
        let ids: Vec<&str> = arr
            .iter()
            .filter_map(|v| v.get("id").and_then(|s| s.as_str()))
            .collect();
        assert!(ids.contains(&"perforated_speaker_grille"));
        assert!(ids.contains(&"autumn_leaf_scatter"));
    }

    #[test]
    fn test_wasm_api_pack_expr_png_and_base64() {
        let dsl = find_preset("perforated_speaker_grille").unwrap().dsl;
        let png_b = pack_channels_png_bytes(dsl, 64, "R=ao,G=roughness,B=metallic,A=opacity").unwrap();
        let dec = png::decode_png(&png_b).unwrap();
        assert_eq!((dec.width, dec.height), (64, 64));
        assert!(dec.rgba.iter().any(|p| p[3] < 0.5) && dec.rgba.iter().any(|p| p[3] > 0.5));

        let b64 = rugor_pack_channels_png_base64(dsl, 64, "R=metallic,G=ao,B=1-roughness").unwrap();
        assert!(b64.starts_with("iVBORw0KGgo"), "PNG base64 must start with PNG magic header");
        assert!(pack_channels_png_bytes(dsl, 64, "R=invalid_channel,G=ao,B=height").is_err());
    }

    #[test]
    fn test_wasm_api_lods_metrics_json() {
        let dsl = find_preset("perforated_speaker_grille").unwrap().dsl;
        let j = parse_json(&generate_lods_metrics_json(dsl, 64, "32,16").unwrap()).unwrap();
        let lods = j.get("lods").unwrap().as_array().unwrap();
        assert_eq!(lods.len(), 2);
        assert_eq!(lods[0].get("width").unwrap().as_u64(), Some(32));
        assert_eq!(lods[1].get("width").unwrap().as_u64(), Some(16));
        assert!(generate_lods_metrics_json(dsl, 64, "bad").is_err());
    }
}
