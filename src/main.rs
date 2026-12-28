#![forbid(unsafe_code)]
//! Rugor CLI — Zero-dependency command-line interface & MCP server for procedural 4K PBR synthesis.

use rugor::audit::{
    analyze_pbr_histograms, analyze_tiling_repetition, audit_pbr_maps, autofix_graph, diff_pbr_maps,
    encode_diff_heatmap_png, validate_all_presets, validate_path, ValidatePolicy,
};
use rugor::cpu::profile_cpu_dims;
use rugor::dsl::{
    all_op_specs, diff_graphs, export_graph_dot, export_graph_mermaid, format_dsl, format_graph,
    graph_to_ir_json, ir_json_to_graph, optimize_graph, optimize_graph_cse, optimize_graph_dne,
    parse_res_spec, parse_rgm, MaterialGraph,
};
use rugor::export::{
    export_pbr_maps, parse_param_sweep_spec, run_batch_dir, run_param_sweep, sanitize_name,
    EngineTargets, ExportOptions, PackTarget,
};
use rugor::image::NormalFormat;
use rugor::mix::{
    mix_pbr_materials, pack_material_atlas, MixMaskMode, MixOptions,
};
use rugor::photo::{photo_to_pbr, PhotoToPbrOptions};
use rugor::presets::{
    find_preset, match_png_bytes_and_emit_rgm, match_png_bytes_to_presets,
    preset_extended_channels, preset_tags, search_presets, PRESETS,
};
use rugor::preview::{render_contact_sheet_png, render_material_ball_png, render_tiled_2x2_png};
use rugor::{evaluate, evaluate_dims, EvalBackend};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn print_help() {
    println!(
        r#"rugor {} — Pure-Rust GPU/WASM Procedural 4K/8K PBR Material Engine
Backend: {}

USAGE:
  rugor <COMMAND> [OPTIONS]

COMMANDS:
  generate    Evaluate .rgm or --preset -> PNG/EXR/ORM/RMA/MaskMap/.glb/.mtlx/.usda (alias: build)
  from-image  Convert PNG photo -> seamless 4K PBR maps + .glb/.mtlx/.html
  mix         Full-channel physical PBR layer mixer (--a/--preset-a + --b/--preset-b)
  atlas       Pack 2-16 PBR materials into trim-sheet/atlas (--items a,b,c,d) + atlas_manifest.json
  batch       Studio CI batch build of *.rgm in <input_dir> -> <out_dir>/<stem>/ + catalog.json
  sweep       Look-Dev param sweep (--param node.key=v1,v2,...) -> sweep_albedo.png + metrics
  validate    Studio CI quality gate on .rgm file/dir or --all-presets (non-zero exit on fail)
  eval        Deterministic PBR physics & seamless-MSE audit (--autofix)
  inspect     DAG stats + channel dynamic-range quantiles + tiling repetition audit
  graph       Export DAG flowchart as Mermaid or Graphviz DOT (--format mermaid|dot [--optimize])
  diff        Semantic .rgm diff + optional --res N visual PSNR/MAE & --heatmap <diff.png>
  preview     Cook-Torrance GGX raytraced material ball + 2x2 tiled & contact sheets
  patch       Semantically patch <node>.<param>=<val> in a .rgm graph
  bench       Per-node profiler (--res 512 [--json]) or multi-res 1K/2K/4K/8K benchmark
  presets     List 42 built-in AAA PBR presets (--dump <id>)
  search      Search 42 presets by query/tags & --has/--channel clearcoat|subsurface|emissive|anisotropy|opacity
  match       Reverse-match reference <photo.png> to Top-K presets (--top 3 --emit-rgm <out.rgm>)
  ops         List all 100 periodic procedural ops & params
  fmt         Format & validate .rgm (--optimize, --check, -w/--write)
  ir          Bidirectional lossless JSON Graph IR (<file.rgm>|--preset <id> | --from-ir <f.json> --to-dsl)
  mcp         Start Slim 5-tool MCP JSON-RPC 2.0 stdio server

OPTIONS:
  -i, --input <file.rgm>   Input .rgm graph         --preset <id>           Built-in preset
  -o, --out <dir>          Output dir (./out)       -r, --res <px|WxH>      Resolution (64..8192)
  --width/--height <px>    Non-square trim sheets   --backend <auto|gpu|cpu> Execution backend
  --pack <orm|rma|unity|godot|all>                  --engine <godot|unity|threejs|unreal|blender|all>
  --normal-format <gl|dx>  --normal-16bit           --mipmaps  --tile-check  --contact-sheet
  --exr  --no-glb  --html  --mtlx  --usda/--usd
  --obj [--mesh-res 64] [--disp-scale 0.08]         (export displaced 3D relief .obj mesh)
  --stl [--mesh-res 64] [--size-mm 50] [--disp-mm 3.0] [--base-mm 2.0]  (watertight binary .stl solid)
  --variants <N>  --tile/--no-tile  --tileable  --autofix  --write-fixed <f>  --write-rgm <f>  --json
"#,
        env!("CARGO_PKG_VERSION"),
        rugor::gpu::backend_label()
    );
}

fn load_graph(args: &[String]) -> Result<MaterialGraph, String> {
    let mut input: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--preset" => {
                i += 1;
                preset = args.get(i).cloned();
            }
            other if !other.starts_with('-') && input.is_none() && preset.is_none() => {
                if other.ends_with(".rgm") || PathBuf::from(other).exists() {
                    input = Some(other.to_string());
                } else if find_preset(other).is_some() {
                    preset = Some(other.to_string());
                }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(path) = input {
        let src = fs::read_to_string(&path).map_err(|e| format!("read '{path}' failed: {e}"))?;
        parse_rgm(&src)
    } else if let Some(p) = preset {
        let info = find_preset(&p).ok_or_else(|| format!("unknown preset '{p}'"))?;
        parse_rgm(info.dsl)
    } else {
        Err("specify an input file (-i <file.rgm>) or --preset <id>".to_string())
    }
}

fn flag_val(args: &[String], short: &str, long: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if (!short.is_empty() && args[i] == short) || args[i] == long {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_backend(args: &[String]) -> Result<EvalBackend, String> {
    flag_val(args, "", "--backend")
        .map(|s| EvalBackend::from_str_name(&s))
        .transpose()
        .map(|o| o.unwrap_or(EvalBackend::Auto))
}

fn parse_u32_flag(args: &[String], short: &str, long: &str) -> Result<Option<u32>, String> {
    flag_val(args, short, long)
        .map(|s| s.parse::<u32>().map_err(|_| format!("invalid {long} '{s}'")))
        .transpose()
}

fn parse_f32_flag(args: &[String], long: &str, default: f32) -> Result<f32, String> {
    Ok(flag_val(args, "", long)
        .map(|s| s.parse::<f32>().map_err(|_| format!("invalid {long} '{s}'")))
        .transpose()?
        .unwrap_or(default))
}

fn write_file(path: &std::path::Path, data: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, data).map_err(|e| format!("write '{}' failed: {e}", path.display()))
}

fn out_dir_flag(args: &[String], default: &str) -> PathBuf {
    PathBuf::from(flag_val(args, "-o", "--out").unwrap_or_else(|| default.to_string()))
}

fn str_arr(v: Vec<String>) -> rugor::json::JsonValue {
    rugor::json::JsonValue::arr(v.into_iter().map(rugor::json::JsonValue::s).collect())
}

fn parse_export_options(args: &[String]) -> Result<ExportOptions, String> {
    let pack = flag_val(args, "", "--pack")
        .map(|s| PackTarget::from_str_name(&s))
        .transpose()?
        .unwrap_or(PackTarget::Unreal);
    let normal_format = flag_val(args, "", "--normal-format")
        .map(|s| {
            NormalFormat::from_str_name(&s).ok_or_else(|| {
                format!("unknown --normal-format '{s}' (expected gl|dx|opengl|directx)")
            })
        })
        .transpose()?;
    Ok(ExportOptions {
        png: !has_flag(args, "--no-png"),
        exr: has_flag(args, "--exr"),
        orm: !has_flag(args, "--no-orm"),
        pack,
        glb: has_flag(args, "--glb") || !has_flag(args, "--no-glb"),
        glb_max_res: flag_val(args, "", "--glb-res")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024),
        html: has_flag(args, "--html"),
        mtlx: has_flag(args, "--mtlx"),
        usd: has_flag(args, "--usd") || has_flag(args, "--usda"),
        normal_16bit: has_flag(args, "--normal-16bit"),
        normal_format,
        mipmaps: has_flag(args, "--mipmaps"),
        tile_check: has_flag(args, "--tile-check"),
        contact_sheet: has_flag(args, "--contact-sheet"),
        obj: has_flag(args, "--obj"),
        mesh_res: parse_u32_flag(args, "", "--mesh-res")?.unwrap_or(64),
        disp_scale: parse_f32_flag(args, "--disp-scale", 0.08)?,
        stl: has_flag(args, "--stl"),
        size_mm: parse_f32_flag(args, "--size-mm", 50.0)?,
        disp_mm: parse_f32_flag(args, "--disp-mm", 3.0)?,
        base_mm: parse_f32_flag(args, "--base-mm", 2.0)?,
        engine: flag_val(args, "", "--engine")
            .map(|s| EngineTargets::from_str_name(&s))
            .transpose()?
            .unwrap_or(EngineTargets::NONE),
    })
}

fn load_graph_spec(spec: &str) -> Result<MaterialGraph, String> {
    let s = spec.trim();
    if let Some(pid) = s.strip_prefix("preset:") {
        let info = find_preset(pid).ok_or_else(|| format!("unknown preset '{pid}'"))?;
        return parse_rgm(info.dsl);
    }
    if s.ends_with(".rgm") || PathBuf::from(s).exists() {
        let src = fs::read_to_string(s).map_err(|e| format!("read '{s}' failed: {e}"))?;
        parse_rgm(&src)
    } else if let Some(info) = find_preset(s) {
        parse_rgm(info.dsl)
    } else {
        Err(format!("cannot find .rgm file or preset '{s}'"))
    }
}

fn parse_dims_flags(args: &[String], graph: &MaterialGraph) -> Result<Option<(u32, u32)>, String> {
    let res_dims = flag_val(args, "-r", "--res")
        .map(|s| parse_res_spec(&s))
        .transpose()?;
    let w_flag = parse_u32_flag(args, "", "--width")?;
    let h_flag = parse_u32_flag(args, "", "--height")?;
    if res_dims.is_none() && w_flag.is_none() && h_flag.is_none() {
        return Ok(None);
    }
    let (base_w, base_h) = res_dims.unwrap_or((graph.width, graph.height));
    let w = w_flag.unwrap_or(base_w);
    let h = h_flag.unwrap_or(base_h);
    if !(64..=8192).contains(&w) || !(64..=8192).contains(&h) {
        return Err("width and height must be between 64 and 8192".to_string());
    }
    Ok(Some((w, h)))
}

fn run() -> Result<(), String> {
    let argv: Vec<String> = env::args().collect();
    if argv.len() < 2 || matches!(argv[1].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(());
    }
    if matches!(argv[1].as_str(), "-V" | "--version") {
        println!("rugor {} ({})", env!("CARGO_PKG_VERSION"), rugor::gpu::backend_label());
        return Ok(());
    }

    let cmd = argv[1].as_str();
    let rest = &argv[2..];

    match cmd {
        "presets" => {
            if let Some(id) = flag_val(rest, "", "--dump") {
                let p = find_preset(&id).ok_or_else(|| format!("unknown preset '{id}'"))?;
                print!("{}", p.dsl);
                return Ok(());
            }
            for p in PRESETS {
                let g = parse_rgm(p.dsl)?;
                println!(
                    "{:<20} [{:<10}] {:>3} tok  {}",
                    p.id,
                    p.category,
                    g.estimated_tokens(),
                    p.summary
                );
            }
            Ok(())
        }
        "search" => {
            let has_ch = flag_val(rest, "", "--has").or_else(|| flag_val(rest, "", "--channel"));
            let mut query_parts: Vec<&str> = Vec::new();
            let mut i = 0usize;
            while i < rest.len() {
                let a = rest[i].as_str();
                if a == "--has" || a == "--channel" {
                    i += 2;
                    continue;
                }
                if a == "--json" {
                    i += 1;
                    continue;
                }
                if !a.starts_with('-') {
                    query_parts.push(a);
                }
                i += 1;
            }
            let query = query_parts.join(" ");
            let hits = search_presets(&query, has_ch.as_deref());
            if has_flag(rest, "--json") {
                use rugor::json::JsonValue;
                let arr: Vec<JsonValue> = hits
                    .iter()
                    .map(|p| {
                        JsonValue::obj(vec![
                            ("id", JsonValue::s(p.id)),
                            ("category", JsonValue::s(p.category)),
                            (
                                "tags",
                                JsonValue::arr(
                                    preset_tags(p).into_iter().map(JsonValue::s).collect(),
                                ),
                            ),
                            (
                                "extended_channels",
                                JsonValue::arr(
                                    preset_extended_channels(p)
                                        .into_iter()
                                        .map(JsonValue::s)
                                        .collect(),
                                ),
                            ),
                            ("summary", JsonValue::s(p.summary)),
                        ])
                    })
                    .collect();
                let obj = JsonValue::obj(vec![
                    ("query", JsonValue::s(&query)),
                    ("count", JsonValue::u(arr.len())),
                    ("presets", JsonValue::arr(arr)),
                ]);
                println!("{}", obj.to_json_pretty());
            } else {
                for p in hits {
                    let exts = preset_extended_channels(p);
                    let ext_s = if exts.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", exts.join(","))
                    };
                    println!("{:<28} [{:<8}]{:<22} {}", p.id, p.category, ext_s, p.summary);
                }
            }
            Ok(())
        }
        "match" => {
            let top_k = parse_u32_flag(rest, "", "--top")?.unwrap_or(3) as usize;
            let res = parse_u32_flag(rest, "-r", "--res")?.unwrap_or(64);
            let emit_rgm = flag_val(rest, "", "--emit-rgm");
            let photo_path = flag_val(rest, "-i", "--input").or_else(|| {
                let mut i = 0usize;
                while i < rest.len() {
                    let a = rest[i].as_str();
                    if matches!(a, "--top" | "-r" | "--res" | "-i" | "--input" | "--emit-rgm") {
                        i += 2;
                        continue;
                    }
                    if !a.starts_with('-') {
                        return Some(a.to_string());
                    }
                    i += 1;
                }
                None
            });
            let path = photo_path.ok_or_else(|| {
                "usage: rugor match <photo.png> [--top 3] [--res 64] [--emit-rgm <out.rgm>] [--json]"
                    .to_string()
            })?;
            let bytes = fs::read(&path).map_err(|e| format!("read '{path}' failed: {e}"))?;

            let (matches, emitted_info) = if let Some(ref out_rgm) = emit_rgm {
                let res_m = match_png_bytes_and_emit_rgm(&bytes, top_k, res)?;
                write_file(&PathBuf::from(out_rgm), &res_m.rgm_source)?;
                (
                    res_m.matches,
                    Some((out_rgm.clone(), res_m.hue_shift_deg, res_m.sat_scale, res_m.light_offset)),
                )
            } else {
                (match_png_bytes_to_presets(&bytes, top_k, res)?, None)
            };

            if has_flag(rest, "--json") {
                use rugor::json::JsonValue;
                let mut fields = vec![
                    ("photo", JsonValue::s(&path)),
                    ("top_k", JsonValue::u(matches.len())),
                    ("res", JsonValue::u(res.clamp(32, 128) as usize)),
                    (
                        "matches",
                        JsonValue::arr(matches.iter().map(|m| m.to_json()).collect()),
                    ),
                ];
                if let Some((ref rgm_path, hue, sat, light)) = emitted_info {
                    fields.push(("emitted_rgm", JsonValue::s(rgm_path)));
                    fields.push(("hue_shift_deg", JsonValue::n(hue as f64)));
                    fields.push(("sat_scale", JsonValue::n(sat as f64)));
                    fields.push(("light_offset", JsonValue::n(light as f64)));
                }
                println!("{}", JsonValue::obj(fields).to_json_pretty());
            } else {
                println!("Top-{} preset matches for '{}' (res={}):", matches.len(), path, res);
                for (idx, m) in matches.iter().enumerate() {
                    println!(
                        "  #{:<2} {:<28} {:>6.2}% (dist={:.4}) [{}] {}",
                        idx + 1,
                        m.id,
                        m.similarity,
                        m.distance,
                        m.category,
                        m.summary
                    );
                }
                if let Some((ref rgm_path, hue, sat, light)) = emitted_info {
                    println!(
                        "  -> emitted auto-tinted .rgm: {rgm_path} (hue={hue:.1}deg, sat={sat:.2}x, light={light:+.3})"
                    );
                }
            }
            Ok(())
        }
        "ops" => {
            for &(op, cat, params) in all_op_specs() {
                println!("{:<18} [{:<9}]  {}", op, cat, params);
            }
            Ok(())
        }
        "fmt" => {
            let opt = has_flag(rest, "--optimize");
            let check = has_flag(rest, "--check");
            let write_in_place = has_flag(rest, "-w") || has_flag(rest, "--write");

            let file_path = flag_val(rest, "-i", "--input").or_else(|| {
                let mut i = 0usize;
                while i < rest.len() {
                    let a = rest[i].as_str();
                    if matches!(a, "-i" | "--input" | "--preset" | "-o" | "--out") {
                        i += 2;
                        continue;
                    }
                    if !a.starts_with('-') && (a.ends_with(".rgm") || PathBuf::from(a).exists()) {
                        return Some(a.to_string());
                    }
                    i += 1;
                }
                None
            });

            if let Some(path) = file_path {
                let raw = fs::read_to_string(&path).map_err(|e| format!("read '{path}' failed: {e}"))?;
                let formatted = format_dsl(&raw, opt)?;
                if check {
                    if raw != formatted {
                        eprintln!("needs formatting: {path}");
                        process::exit(1);
                    }
                    return Ok(());
                }
                if write_in_place {
                    write_file(&PathBuf::from(&path), &formatted)?;
                    println!("Formatted -> {path}");
                } else if let Some(out_path) = flag_val(rest, "-o", "--out") {
                    write_file(&PathBuf::from(&out_path), &formatted)?;
                } else {
                    print!("{formatted}");
                }
                Ok(())
            } else {
                let graph = load_graph(rest)?;
                let formatted = if opt {
                    let (g_opt, _) = optimize_graph(&graph)?;
                    format_graph(&g_opt)?
                } else {
                    format_graph(&graph)?
                };
                if check {
                    return Err("--check requires a .rgm input file path".to_string());
                }
                if let Some(out_path) = flag_val(rest, "-o", "--out") {
                    write_file(&PathBuf::from(&out_path), &formatted)?;
                } else {
                    print!("{formatted}");
                }
                Ok(())
            }
        }
        "ir" => {
            if let Some(ir_path) = flag_val(rest, "", "--from-ir") {
                let ir_raw = fs::read_to_string(&ir_path)
                    .map_err(|e| format!("read IR '{ir_path}' failed: {e}"))?;
                let graph = ir_json_to_graph(&ir_raw)?;
                let out_txt = if has_flag(rest, "--to-dsl") || !has_flag(rest, "--to-ir") {
                    format_graph(&graph)?
                } else {
                    graph_to_ir_json(&graph)?
                };
                if let Some(out_path) = flag_val(rest, "-o", "--out") {
                    write_file(&PathBuf::from(&out_path), &out_txt)?;
                } else {
                    print!("{out_txt}");
                }
                Ok(())
            } else {
                let graph = load_graph(rest)?;
                let ir = graph_to_ir_json(&graph)?;
                if let Some(out_path) = flag_val(rest, "-o", "--out") {
                    write_file(&PathBuf::from(&out_path), &ir)?;
                } else {
                    println!("{ir}");
                }
                Ok(())
            }
        }
        "graph" => {
            let mut graph = load_graph(rest)?;
            if has_flag(rest, "--optimize") {
                let (opt, _rep) = optimize_graph(&graph)?;
                graph = opt;
            } else if has_flag(rest, "--cse") {
                let (opt, _rep) = optimize_graph_cse(&graph)?;
                graph = opt;
            } else if has_flag(rest, "--dne") {
                let (opt, _rep) = optimize_graph_dne(&graph)?;
                graph = opt;
            }
            let fmt = flag_val(rest, "-f", "--format").unwrap_or_else(|| "mermaid".to_string());
            let diagram = match fmt.to_ascii_lowercase().as_str() {
                "mermaid" | "mmd" => export_graph_mermaid(&graph)?,
                "dot" | "graphviz" => export_graph_dot(&graph)?,
                other => {
                    return Err(format!(
                        "unknown --format '{other}' (expected mermaid|dot)"
                    ))
                }
            };
            if let Some(out_path) = flag_val(rest, "-o", "--out") {
                write_file(&PathBuf::from(&out_path), &diagram)?;
                println!("Wrote {fmt} DAG diagram -> {out_path}");
            } else {
                print!("{diagram}");
            }
            Ok(())
        }
        "inspect" => {
            let graph = load_graph(rest)?;
            let dims = parse_dims_flags(rest, &graph)?;
            let stats = graph.inspect_stats(dims)?;
            let skip_hist = has_flag(rest, "--static") || has_flag(rest, "--no-eval");
            let hist_res = flag_val(rest, "", "--hist-res")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(128)
                .clamp(64, 1024);
            let eval_reports = if skip_hist {
                None
            } else {
                let backend = parse_backend(rest)?;
                evaluate(&graph, Some(hist_res), backend)
                    .ok()
                    .map(|maps| (analyze_pbr_histograms(&maps), analyze_tiling_repetition(&maps)))
            };
            if has_flag(rest, "--json") {
                let hist = rugor::json::JsonValue::obj(
                    stats
                        .op_histogram
                        .iter()
                        .map(|(op, cnt)| (op.as_str(), rugor::json::JsonValue::u(*cnt)))
                        .collect(),
                );
                let mut fields = vec![
                    ("material", rugor::json::JsonValue::s(stats.material)),
                    ("width", rugor::json::JsonValue::u(stats.width as usize)),
                    ("height", rugor::json::JsonValue::u(stats.height as usize)),
                    ("normal_format", rugor::json::JsonValue::s(stats.normal_format)),
                    ("seed", rugor::json::JsonValue::u(stats.seed as usize)),
                    ("total_nodes", rugor::json::JsonValue::u(stats.total_nodes)),
                    ("live_nodes", rugor::json::JsonValue::u(stats.live_nodes)),
                    ("dead_nodes", rugor::json::JsonValue::u(stats.dead_nodes)),
                    ("dag_depth", rugor::json::JsonValue::u(stats.dag_depth)),
                    ("estimated_tokens", rugor::json::JsonValue::u(stats.estimated_tokens)),
                    ("channels", str_arr(stats.channels)),
                    ("op_histogram", hist),
                    ("est_cpu_mem_mb", rugor::json::JsonValue::n(stats.est_cpu_mem_mb)),
                    ("est_gpu_mem_mb", rugor::json::JsonValue::n(stats.est_gpu_mem_mb)),
                ];
                if let Some((ref hr, ref tr)) = eval_reports {
                    fields.push(("histogram", hr.to_json()));
                    fields.push(("tiling", tr.to_json()));
                }
                let obj = rugor::json::JsonValue::obj(fields);
                println!("{}", obj.to_json_pretty());
            } else {
                println!(
                    "Material: {} ({}x{}, normal={}, seed={})\n  Nodes: {} total ({} live, {} dead) | DAG Depth: {} | Est. Tokens: ~{}\n  Channels ({}): {}\n  Est. Working Memory: GPU ~{:.2} MB | CPU ~{:.2} MB\n  Op Histogram:",
                    stats.material, stats.width, stats.height, stats.normal_format, stats.seed,
                    stats.total_nodes, stats.live_nodes, stats.dead_nodes, stats.dag_depth, stats.estimated_tokens,
                    stats.channels.len(), stats.channels.join(", "),
                    stats.est_gpu_mem_mb, stats.est_cpu_mem_mb
                );
                for (op, cnt) in &stats.op_histogram {
                    println!("    {:<22} {}", op, cnt);
                }
                if let Some((ref hr, ref tr)) = eval_reports {
                    println!("  Channel Dynamic Range ({}x{}):", hr.width, hr.height);
                    for ch in &hr.channels {
                        println!(
                            "    {:<12} p05={:.3}  p50={:.3}  p95={:.3}  clip_lo={:>4.1}%  clip_hi={:>4.1}%",
                            ch.channel, ch.p05, ch.p50, ch.p95, ch.clip_low_pct, ch.clip_high_pct
                        );
                    }
                    for w in &hr.warnings {
                        println!("    [WARN] {w}");
                    }
                    println!(
                        "  Tiling & Repetition Audit: seam_delta={:.4} ({:.2}x) | autocorr_half={:.3} | autocorr_qtr={:.3} | periodicity={:.3}",
                        tr.seam_edge_delta_max, tr.seam_gradient_ratio, tr.autocorr_half, tr.autocorr_quarter, tr.periodicity_index
                    );
                    for w in &tr.warnings {
                        println!("    [WARN] {w}");
                    }
                }
            }
            Ok(())
        }
        "diff" => {
            let heatmap_path = flag_val(rest, "", "--heatmap");
            let mut specs: Vec<String> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                if matches!(
                    a,
                    "-r" | "--res" | "--width" | "--height" | "--backend" | "--heatmap"
                ) {
                    i += 2;
                    continue;
                }
                if !a.starts_with('-') {
                    specs.push(a.to_string());
                }
                i += 1;
            }
            if specs.len() < 2 {
                return Err(
                    "diff requires two .rgm files or presets: `rugor diff <old.rgm> <new.rgm> [--res 256] [--heatmap <diff.png>] [--json]`"
                        .to_string(),
                );
            }
            let old_g = load_graph_spec(&specs[0])?;
            let new_g = load_graph_spec(&specs[1])?;
            let gdiff = diff_graphs(&old_g, &new_g);

            let dims = parse_dims_flags(rest, &new_g)?
                .or_else(|| heatmap_path.as_ref().map(|_| (256u32, 256u32)));
            let visual = if let Some((w, h)) = dims {
                let backend = parse_backend(rest)?;
                let old_maps = evaluate_dims(&old_g, Some((w, h)), backend)?;
                let new_maps = evaluate_dims(&new_g, Some((w, h)), backend)?;
                if let Some(ref hm_path) = heatmap_path {
                    let png_bytes = encode_diff_heatmap_png(&old_maps, &new_maps);
                    write_file(&PathBuf::from(hm_path), &png_bytes)?;
                }
                Some(diff_pbr_maps(&old_maps, &new_maps))
            } else {
                None
            };

            if has_flag(rest, "--json") {
                let mod_arr = rugor::json::JsonValue::arr(
                    gdiff
                        .modified_nodes
                        .iter()
                        .map(|m| {
                            rugor::json::JsonValue::obj(vec![
                                ("id", rugor::json::JsonValue::s(m.id.clone())),
                                ("old_op", rugor::json::JsonValue::s(m.old_op.clone())),
                                ("new_op", rugor::json::JsonValue::s(m.new_op.clone())),
                                ("changed_params", str_arr(m.changed_params.clone())),
                            ])
                        })
                        .collect(),
                );
                let vis_val = match &visual {
                    Some(v) => rugor::json::JsonValue::obj(vec![
                        ("width", rugor::json::JsonValue::u(v.width as usize)),
                        ("height", rugor::json::JsonValue::u(v.height as usize)),
                        ("old_score", rugor::json::JsonValue::u(v.old_score as usize)),
                        ("new_score", rugor::json::JsonValue::u(v.new_score as usize)),
                        ("score_delta", rugor::json::JsonValue::i(v.score_delta as i64)),
                        (
                            "channels",
                            rugor::json::JsonValue::arr(
                                v.channels
                                    .iter()
                                    .map(|c| {
                                        rugor::json::JsonValue::obj(vec![
                                            ("channel", rugor::json::JsonValue::s(c.channel.clone())),
                                            ("mae", rugor::json::JsonValue::n(c.mae)),
                                            ("rmse", rugor::json::JsonValue::n(c.rmse)),
                                            ("psnr_db", rugor::json::JsonValue::n(c.psnr_db)),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ),
                    ]),
                    None => rugor::json::JsonValue::Null,
                };
                let mut fields = vec![
                    ("old_material", rugor::json::JsonValue::s(gdiff.old_material)),
                    ("new_material", rugor::json::JsonValue::s(gdiff.new_material)),
                    ("header_changes", str_arr(gdiff.header_changes)),
                    ("added_nodes", str_arr(gdiff.added_nodes)),
                    ("removed_nodes", str_arr(gdiff.removed_nodes)),
                    ("modified_nodes", mod_arr),
                    ("output_changes", str_arr(gdiff.output_changes)),
                    ("old_tokens", rugor::json::JsonValue::u(gdiff.old_tokens)),
                    ("new_tokens", rugor::json::JsonValue::u(gdiff.new_tokens)),
                    ("token_delta", rugor::json::JsonValue::i(gdiff.token_delta as i64)),
                    ("visual", vis_val),
                ];
                if let Some(ref hm_path) = heatmap_path {
                    fields.push(("heatmap", rugor::json::JsonValue::s(hm_path)));
                }
                let obj = rugor::json::JsonValue::obj(fields);
                println!("{}", obj.to_json_pretty());
            } else {
                println!(
                    "Diff: '{}' -> '{}' | tokens: {} -> {} ({:+})",
                    gdiff.old_material,
                    gdiff.new_material,
                    gdiff.old_tokens,
                    gdiff.new_tokens,
                    gdiff.token_delta
                );
                if !gdiff.header_changes.is_empty() {
                    println!("  Headers: {}", gdiff.header_changes.join(", "));
                }
                if !gdiff.added_nodes.is_empty() {
                    println!("  + Added nodes ({}): {}", gdiff.added_nodes.len(), gdiff.added_nodes.join(", "));
                }
                if !gdiff.removed_nodes.is_empty() {
                    println!("  - Removed nodes ({}): {}", gdiff.removed_nodes.len(), gdiff.removed_nodes.join(", "));
                }
                for m in &gdiff.modified_nodes {
                    let op_s = if m.old_op == m.new_op {
                        m.new_op.clone()
                    } else {
                        format!("{} -> {}", m.old_op, m.new_op)
                    };
                    println!("  ~ {} ({}): {}", m.id, op_s, m.changed_params.join(", "));
                }
                if !gdiff.output_changes.is_empty() {
                    println!("  Outputs: {}", gdiff.output_changes.join(", "));
                }
                if let Some(ref v) = visual {
                    println!(
                        "  Visual Diff ({}x{}) | Audit Score: {} -> {} ({:+})",
                        v.width, v.height, v.old_score, v.new_score, v.score_delta
                    );
                    for c in &v.channels {
                        println!(
                            "    {:<12} MAE={:.5}  RMSE={:.5}  PSNR={:>6.2} dB",
                            c.channel, c.mae, c.rmse, c.psnr_db
                        );
                    }
                }
                if let Some(ref hm_path) = heatmap_path {
                    println!("  -> Diff heatmap: {hm_path}");
                }
            }
            Ok(())
        }
        "generate" | "gen" | "build" => {
            let graph = load_graph(rest)?;
            let dims = parse_dims_flags(rest, &graph)?;
            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "out");
            let opts = parse_export_options(rest)?;

            let variants: u32 = parse_u32_flag(rest, "", "--variants")?.unwrap_or(1);
            if !(1..=64).contains(&variants) {
                return Err("--variants must be between 1 and 64".to_string());
            }

            if variants > 1 {
                let t_batch = Instant::now();
                fs::create_dir_all(&out_dir)
                    .map_err(|e| format!("create_dir_all failed: {e}"))?;
                let mut entries: Vec<rugor::json::JsonValue> = Vec::with_capacity(variants as usize);
                let mut last_backend = String::new();
                let mut out_w = graph.width;
                let mut out_h = graph.height;
                for k in 0..variants {
                    let mut vg = graph.clone();
                    vg.seed = graph.seed.wrapping_add(k);
                    let vdir = out_dir.join(format!("variant_{k}"));
                    let maps = evaluate_dims(&vg, dims, backend)?;
                    let audit = audit_pbr_maps(&maps);
                    let summary = export_pbr_maps(&maps, &vdir, &opts)?;
                    if has_flag(rest, "--preview") {
                        let sz: u32 = flag_val(rest, "", "--preview-size")
                            .and_then(|s| s.parse().ok())
                            .unwrap_or(512);
                        let prefix = sanitize_name(&maps.name);
                        fs::write(
                            vdir.join(format!("{prefix}_ball.png")),
                            render_material_ball_png(&maps, sz),
                        )
                        .map_err(|e| format!("write preview failed: {e}"))?;
                    }
                    last_backend = maps.backend.clone();
                    out_w = maps.width;
                    out_h = maps.height_px;
                    entries.push(rugor::json::JsonValue::obj(vec![
                        ("variant", rugor::json::JsonValue::u(k as usize)),
                        ("seed", rugor::json::JsonValue::u(vg.seed as usize)),
                        ("dir", rugor::json::JsonValue::s(format!("variant_{k}"))),
                        (
                            "compute_ms",
                            rugor::json::JsonValue::n((maps.compute_ms * 100.0).round() / 100.0),
                        ),
                        (
                            "export_ms",
                            rugor::json::JsonValue::n((summary.export_ms * 100.0).round() / 100.0),
                        ),
                        ("score", rugor::json::JsonValue::u(audit.score as usize)),
                        ("passed", rugor::json::JsonValue::b(audit.passed)),
                        ("file_count", rugor::json::JsonValue::u(summary.files.len())),
                    ]));
                }
                let total_ms = t_batch.elapsed().as_secs_f64() * 1000.0;
                let batch_manifest = rugor::json::JsonValue::obj(vec![
                    ("material", rugor::json::JsonValue::s(graph.name.clone())),
                    ("width", rugor::json::JsonValue::u(out_w as usize)),
                    ("height", rugor::json::JsonValue::u(out_h as usize)),
                    ("base_seed", rugor::json::JsonValue::u(graph.seed as usize)),
                    ("variant_count", rugor::json::JsonValue::u(variants as usize)),
                    ("backend", rugor::json::JsonValue::s(last_backend.clone())),
                    (
                        "total_ms",
                        rugor::json::JsonValue::n((total_ms * 100.0).round() / 100.0),
                    ),
                    ("variants", rugor::json::JsonValue::arr(entries)),
                ]);
                let bm_path = out_dir.join("batch_manifest.json");
                fs::write(&bm_path, batch_manifest.to_json_pretty())
                    .map_err(|e| format!("write batch_manifest.json failed: {e}"))?;
                if has_flag(rest, "--json") {
                    println!("{}", batch_manifest.to_json_pretty());
                } else {
                    println!(
                        "Generated {} variants of '{}' ({}x{}) via [{}] in {:.2} ms -> {}",
                        variants,
                        graph.name,
                        out_w,
                        out_h,
                        last_backend,
                        total_ms,
                        bm_path.display()
                    );
                }
                return Ok(());
            }

            let maps = evaluate_dims(&graph, dims, backend)?;
            let audit = audit_pbr_maps(&maps);
            let summary = export_pbr_maps(&maps, &out_dir, &opts)?;

            if has_flag(rest, "--preview") {
                let sz: u32 = flag_val(rest, "", "--preview-size")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(512);
                let prefix = sanitize_name(&maps.name);
                fs::write(
                    out_dir.join(format!("{prefix}_ball.png")),
                    render_material_ball_png(&maps, sz),
                )
                .map_err(|e| format!("write preview failed: {e}"))?;
            }

            if has_flag(rest, "--json") {
                println!("{}", audit.to_json().to_json_pretty());
            } else {
                println!(
                    "Generated '{}' ({}x{}) via [{}] in {:.2} ms | export {:.2} ms | PBR audit: {}/100 ({})",
                    maps.name,
                    maps.width,
                    maps.height_px,
                    maps.backend,
                    maps.compute_ms,
                    summary.export_ms,
                    audit.score,
                    if audit.passed { "PASS" } else { "FAIL" }
                );
                for f in &summary.files {
                    println!("  -> {}", f.display());
                }
            }
            Ok(())
        }
        "from-image" => {
            let input_path = flag_val(rest, "-i", "--input").or_else(|| {
                let mut i = 0;
                while i < rest.len() {
                    let a = rest[i].as_str();
                    if matches!(
                        a,
                        "-o" | "--out"
                            | "-r"
                            | "--res"
                            | "--width"
                            | "--height"
                            | "--backend"
                            | "--pack"
                            | "--name"
                            | "--scale"
                            | "--tile-mode"
                            | "--rot-jitter"
                            | "--delight"
                            | "--normal-strength"
                            | "--seed"
                            | "--glb-res"
                            | "--preview-size"
                            | "--write-rgm"
                    ) {
                        i += 2;
                        continue;
                    }
                    if !a.starts_with('-') {
                        return Some(a.to_string());
                    }
                    i += 1;
                }
                None
            }).ok_or_else(|| "from-image requires an input PNG path: `rugor from-image <input.png> -r 1024 -o out`".to_string())?;

            let default_name = PathBuf::from(&input_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .map(sanitize_name)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "photo_material".to_string());

            let res_dims = flag_val(rest, "-r", "--res")
                .map(|s| parse_res_spec(&s))
                .transpose()?;
            let w_flag = parse_u32_flag(rest, "", "--width")?;
            let h_flag = parse_u32_flag(rest, "", "--height")?;
            let (bw, bh) = res_dims.unwrap_or((1024, 1024));
            let width = w_flag.unwrap_or(bw);
            let height = h_flag.unwrap_or(bh);
            if !(64..=8192).contains(&width) || !(64..=8192).contains(&height) {
                return Err("width and height must be between 64 and 8192".to_string());
            }

            let tile = !has_flag(rest, "--no-tile");
            let tileable = has_flag(rest, "--tileable");
            let tile_heal_mode = flag_val(rest, "", "--tile-mode")
                .unwrap_or_else(|| "diamond".to_string());
            let photo_opts = PhotoToPbrOptions {
                name: flag_val(rest, "", "--name").unwrap_or(default_name),
                width,
                height,
                tile,
                tileable,
                tile_heal_mode,
                tile_scale: flag_val(rest, "", "--scale")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4.0),
                rot_jitter: flag_val(rest, "", "--rot-jitter")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.35),
                delight_strength: flag_val(rest, "", "--delight")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.65),
                normal_strength: flag_val(rest, "", "--normal-strength")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(3.6),
                seed: flag_val(rest, "", "--seed")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(42),
                ..Default::default()
            };

            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "out");
            let export_opts = parse_export_options(rest)?;

            let (graph, maps, audit) = photo_to_pbr(&input_path, &photo_opts, backend)?;
            let summary = export_pbr_maps(&maps, &out_dir, &export_opts)?;

            if let Some(rgm_path) = flag_val(rest, "", "--write-rgm") {
                write_file(&PathBuf::from(&rgm_path), graph.to_dsl())?;
            }
            if has_flag(rest, "--preview") {
                let sz: u32 = flag_val(rest, "", "--preview-size")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(512);
                let prefix = sanitize_name(&maps.name);
                write_file(
                    &out_dir.join(format!("{prefix}_ball.png")),
                    render_material_ball_png(&maps, sz),
                )?;
            }

            if has_flag(rest, "--json") {
                println!("{}", audit.to_json().to_json_pretty());
            } else {
                println!(
                    "Extracted PBR '{}' from '{}' ({}x{}) via [{}] in {:.2} ms | export {:.2} ms | PBR audit: {}/100 ({})",
                    maps.name,
                    input_path,
                    maps.width,
                    maps.height_px,
                    maps.backend,
                    maps.compute_ms,
                    summary.export_ms,
                    audit.score,
                    if audit.passed { "PASS" } else { "FAIL" }
                );
                for f in &summary.files {
                    println!("  -> {}", f.display());
                }
            }
            Ok(())
        }
        "eval" => {
            let graph = load_graph(rest)?;
            let dims = parse_dims_flags(rest, &graph)?.or(Some((512, 512)));
            let backend = parse_backend(rest)?;
            let autofix = has_flag(rest, "--autofix");

            let maps = evaluate_dims(&graph, dims, backend)?;
            let before = audit_pbr_maps(&maps);

            if !autofix {
                if has_flag(rest, "--json") {
                    println!("{}", before.to_json().to_json_pretty());
                } else {
                    print_audit(&before);
                }
                if !before.passed {
                    process::exit(2);
                }
                return Ok(());
            }

            let (fixed_graph, patches) = autofix_graph(&graph, &before);
            let fixed_maps = evaluate_dims(&fixed_graph, dims, backend)?;
            let after = audit_pbr_maps(&fixed_maps);

            if let Some(out_rgm) = flag_val(rest, "", "--write-fixed") {
                write_file(&PathBuf::from(&out_rgm), fixed_graph.to_dsl())?;
            }

            if has_flag(rest, "--json") {
                let obj = rugor::json::JsonValue::obj(vec![
                    ("before", before.to_json()),
                    ("after", after.to_json()),
                    ("patches", str_arr(patches)),
                    ("fixed_dsl", rugor::json::JsonValue::s(fixed_graph.to_dsl())),
                ]);
                println!("{}", obj.to_json_pretty());
            } else {
                println!("=== BEFORE AUTOFIX ===");
                print_audit(&before);
                println!("=== APPLIED {} PATCH(ES) ===", patches.len());
                for p in &patches {
                    println!("  * {p}");
                }
                println!("=== AFTER AUTOFIX ===");
                print_audit(&after);
            }
            if !after.passed {
                process::exit(2);
            }
            Ok(())
        }
        "preview" => {
            let graph = load_graph(rest)?;
            let dims = parse_dims_flags(rest, &graph)?;
            let size: u32 = flag_val(rest, "", "--size")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "out");
            fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

            let maps = evaluate_dims(&graph, dims, backend)?;
            let prefix = sanitize_name(&maps.name);
            let t0 = Instant::now();
            let ball_path = out_dir.join(format!("{prefix}_ball.png"));
            write_file(&ball_path, render_material_ball_png(&maps, size))?;
            let tile_path = out_dir.join(format!("{prefix}_tiled2x2.png"));
            write_file(&tile_path, render_tiled_2x2_png(&maps, size))?;
            let sheet_path = out_dir.join(format!("{prefix}_contact.png"));
            write_file(&sheet_path, render_contact_sheet_png(&maps, (size / 2).max(256)))?;
            let html_path = if has_flag(rest, "--html") {
                let hp = out_dir.join(format!("{prefix}_viewer.html"));
                write_file(&hp, rugor::export::html::encode_html_viewer(&maps, size.min(512)))?;
                Some(hp)
            } else {
                None
            };
            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!(
                "Rendered preview for '{}' ({}x{} maps via [{}] in {:.2} ms, raytrace+sheets {:.2} ms):\n  -> {}\n  -> {}\n  -> {}",
                maps.name, maps.width, maps.height_px, maps.backend, maps.compute_ms, render_ms,
                ball_path.display(), tile_path.display(), sheet_path.display()
            );
            if let Some(hp) = html_path {
                println!("  -> {}", hp.display());
            }
            Ok(())
        }
        "patch" => {
            let mut graph = load_graph(rest)?;
            let mut i = 0;
            while i < rest.len() {
                if rest[i] == "--set" {
                    i += 1;
                    let kv = rest.get(i).ok_or("--set requires key=value")?;
                    let (k, v) = kv
                        .split_once('=')
                        .ok_or_else(|| format!("--set expects key=value, got '{kv}'"))?;
                    let msg = graph.apply_patch(k, v)?;
                    eprintln!("patched: {msg}");
                }
                i += 1;
            }
            if let Some(out_path) = flag_val(rest, "-o", "--out") {
                write_file(&PathBuf::from(&out_path), graph.to_dsl())?;
            } else {
                print!("{}", graph.to_dsl());
            }
            Ok(())
        }
        "mix" => {
            let load_side = |file_flag: &str, preset_flag: &str, label: &str| -> Result<MaterialGraph, String> {
                if let Some(path) = flag_val(rest, "", file_flag) {
                    load_graph_spec(&path)
                } else if let Some(pid) = flag_val(rest, "", preset_flag) {
                    load_graph_spec(&format!("preset:{pid}"))
                } else {
                    Err(format!("mix requires {file_flag} <file.rgm> or {preset_flag} <id> for layer {label}"))
                }
            };
            let ga = load_side("--a", "--preset-a", "A")?;
            let gb = load_side("--b", "--preset-b", "B")?;
            let mask_mode = flag_val(rest, "", "--mask")
                .map(|s| MixMaskMode::from_str_name(&s))
                .transpose()?
                .unwrap_or(MixMaskMode::Height);
            let amount = parse_f32_flag(rest, "--amount", 0.5)?;
            let contrast = parse_f32_flag(rest, "--contrast", 4.0)?;
            let seed = parse_u32_flag(rest, "", "--seed")?.unwrap_or(42);
            let res = parse_u32_flag(rest, "-r", "--res")?.unwrap_or(512);
            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "./out");
            let opts = parse_export_options(rest)?;

            let ma = evaluate(&ga, Some(res), backend)?;
            let mb = evaluate(&gb, Some(res), backend)?;
            let mixed = mix_pbr_materials(
                &ma,
                &mb,
                &MixOptions { mask_mode, amount, contrast, seed },
            )?;
            let audit = audit_pbr_maps(&mixed);
            let tiling = analyze_tiling_repetition(&mixed);
            let summary = export_pbr_maps(&mixed, &out_dir, &opts)?;

            if has_flag(rest, "--json") {
                let obj = rugor::json::JsonValue::obj(vec![
                    ("material", rugor::json::JsonValue::s(mixed.name)),
                    ("layer_a", rugor::json::JsonValue::s(ga.name)),
                    ("layer_b", rugor::json::JsonValue::s(gb.name)),
                    ("mask_mode", rugor::json::JsonValue::s(mask_mode.as_str())),
                    ("amount", rugor::json::JsonValue::n((amount as f64 * 1000.0).round() / 1000.0)),
                    ("contrast", rugor::json::JsonValue::n((contrast as f64 * 1000.0).round() / 1000.0)),
                    ("width", rugor::json::JsonValue::u(mixed.width as usize)),
                    ("height", rugor::json::JsonValue::u(mixed.height_px as usize)),
                    ("audit", audit.to_json()),
                    ("tiling", tiling.to_json()),
                    ("files", rugor::json::JsonValue::u(summary.files.len())),
                ]);
                println!("{}", obj.to_json_pretty());
            } else {
                println!(
                    "Mixed '{}' + '{}' -> '{}' ({}x{}, mask={}, amount={:.2}, contrast={:.1}) | Score: {}/100 [{}] | {} files -> {}",
                    ga.name,
                    gb.name,
                    mixed.name,
                    mixed.width,
                    mixed.height_px,
                    mask_mode.as_str(),
                    amount,
                    contrast,
                    audit.score,
                    if audit.passed { "PASS" } else { "FAIL" },
                    summary.files.len(),
                    out_dir.display()
                );
            }
            Ok(())
        }
        "atlas" => {
            let raw_items = flag_val(rest, "", "--items")
                .ok_or_else(|| "atlas requires --items <preset_or_rgm_1,preset_or_rgm_2,...>".to_string())?;
            let specs: Vec<String> = raw_items
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if specs.is_empty() {
                return Err("--items cannot be empty".to_string());
            }
            let res = parse_u32_flag(rest, "-r", "--res")?.unwrap_or(256).clamp(64, 2048);
            let cols = parse_u32_flag(rest, "", "--cols")?;
            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "./out");
            let mut opts = parse_export_options(rest)?;
            if !has_flag(rest, "--glb") {
                opts.glb = false;
            }

            let mut evaluated = Vec::with_capacity(specs.len());
            for spec in &specs {
                let g = load_graph_spec(spec)?;
                let m = evaluate(&g, Some(res), backend)?;
                evaluated.push((spec.clone(), m));
            }
            let atlas = pack_material_atlas(&evaluated, cols)?;
            let summary = export_pbr_maps(&atlas.maps, &out_dir, &opts)?;
            let file_names: Vec<String> = summary
                .files
                .iter()
                .map(|p| {
                    p.file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default()
                })
                .collect();
            let manifest_json = atlas.manifest_json(&file_names).to_json_pretty();
            let manifest_path = out_dir.join("atlas_manifest.json");
            write_file(&manifest_path, &manifest_json)?;

            if has_flag(rest, "--json") {
                println!("{manifest_json}");
            } else {
                println!(
                    "Packed {}x{} PBR Atlas ({}x{} px, {} tiles @ {}x{}) -> {} ({} files):",
                    atlas.cols,
                    atlas.rows,
                    atlas.maps.width,
                    atlas.maps.height_px,
                    atlas.tiles.len(),
                    atlas.tile_width,
                    atlas.tile_height,
                    out_dir.display(),
                    summary.files.len()
                );
                for t in &atlas.tiles {
                    println!(
                        "  [{}] ({},{}) {:<22} uv=[{:.3}, {:.3}, {:.3}, {:.3}]  score={}/100",
                        t.index, t.col, t.row, t.material, t.uv_rect[0], t.uv_rect[1], t.uv_rect[2], t.uv_rect[3], t.score
                    );
                }
                println!("  -> {}", manifest_path.display());
            }
            Ok(())
        }
        "sweep" => {
            let graph = load_graph(rest)?;
            let param_spec = flag_val(rest, "-p", "--param")
                .ok_or_else(|| "sweep requires --param <node.key=v1,v2,...>".to_string())?;
            let (key, vals) = parse_param_sweep_spec(&param_spec)?;
            let res = parse_u32_flag(rest, "-r", "--res")?.unwrap_or(256);
            let backend = parse_backend(rest)?;
            let out_dir = out_dir_flag(rest, "./out");
            fs::create_dir_all(&out_dir)
                .map_err(|e| format!("create '{}' failed: {e}", out_dir.display()))?;

            let sw = run_param_sweep(&graph, &key, &vals, res, backend)?;
            let strip_path = out_dir.join("sweep_albedo.png");
            write_file(&strip_path, &sw.strip_png)?;
            let json_str = sw.to_json().to_json_pretty();
            let rep_path = out_dir.join("sweep_report.json");
            write_file(&rep_path, &json_str)?;

            if has_flag(rest, "--json") {
                println!("{json_str}");
            } else {
                println!(
                    "Look-Dev Sweep '{}' | param={} ({} variants, tile={}px, strip={}x{}):\n  {:<14} {:>7} {:>10} {:>11} {:>11} {:>9}",
                    sw.material, sw.param, sw.entries.len(), sw.tile_res, sw.strip_width, sw.strip_height,
                    "VALUE", "SCORE", "ROUGH_AVG", "ALBEDO_AVG", "SEAM_MSE", "TIME_MS"
                );
                for e in &sw.entries {
                    println!(
                        "  {:<14} {:>4}/100 {:>10.4} {:>11.4} {:>11.6} {:>9.2}",
                        e.value, e.score, e.roughness_mean, e.albedo_luma_mean, e.seam_mse_max, e.compute_ms
                    );
                }
                println!("  -> {}\n  -> {}", strip_path.display(), rep_path.display());
            }
            Ok(())
        }
        "batch" => {
            let input_dir = flag_val(rest, "-i", "--input")
                .or_else(|| {
                    rest.iter()
                        .find(|a| !a.starts_with('-'))
                        .cloned()
                })
                .ok_or_else(|| "batch requires <input_dir> containing *.rgm files".to_string())?;
            let out_dir = out_dir_flag(rest, "./out");
            let res = parse_u32_flag(rest, "-r", "--res")?;
            let backend = parse_backend(rest)?;
            let opts = parse_export_options(rest)?;

            let catalog = run_batch_dir(PathBuf::from(&input_dir).as_path(), &out_dir, res, backend, &opts)?;
            if has_flag(rest, "--json") {
                println!("{}", catalog.to_json().to_json_pretty());
            } else {
                println!(
                    "Batch Build '{}' -> '{}' | {}/{} ok ({} audit PASS, {} failed) in {:.2} ms",
                    catalog.input_dir,
                    catalog.out_dir,
                    catalog.succeeded,
                    catalog.total,
                    catalog.passed_audit,
                    catalog.failed,
                    catalog.total_ms
                );
                for m in &catalog.materials {
                    if m.ok {
                        println!(
                            "  [{}] {:<26} score={:>3}/100  {:.1} ms  ({} files)",
                            if m.passed { "PASS" } else { "WARN" },
                            m.file,
                            m.score,
                            m.total_ms,
                            m.files.len()
                        );
                    } else {
                        println!(
                            "  [FAIL] {:<26} error: {}",
                            m.file,
                            m.error.as_deref().unwrap_or("unknown")
                        );
                    }
                }
                println!("  -> {}", out_dir.join("catalog.json").display());
            }
            if catalog.failed > 0 {
                return Err(format!(
                    "batch build completed with {}/{} failed materials (see catalog.json)",
                    catalog.failed, catalog.total
                ));
            }
            Ok(())
        }
        "bench" => {
            let has_file = flag_val(rest, "-i", "--input").is_some()
                || rest.iter().any(|a| !a.starts_with('-') && (a.ends_with(".rgm") || PathBuf::from(a).exists()));
            let wants_profile = has_file
                || flag_val(rest, "-r", "--res").is_some()
                || flag_val(rest, "", "--width").is_some()
                || has_flag(rest, "--json")
                || has_flag(rest, "--profile");

            if wants_profile {
                let graph = if has_file || flag_val(rest, "", "--preset").is_some() {
                    load_graph(rest)?
                } else {
                    let info = find_preset("weathered_brick")
                        .ok_or_else(|| "default preset weathered_brick missing".to_string())?;
                    parse_rgm(info.dsl)?
                };
                let dims = parse_dims_flags(rest, &graph)?.unwrap_or((512, 512));
                let prof = profile_cpu_dims(&graph, Some(dims))?;
                if has_flag(rest, "--json") {
                    println!("{}", prof.to_json().to_json_pretty());
                } else {
                    println!(
                        "Per-Node Profile '{}' ({}x{}, {} live nodes) | Total: {:.2} ms | Throughput: {:.2} MPix/s",
                        prof.material,
                        prof.width,
                        prof.height,
                        prof.nodes.len(),
                        prof.total_ms,
                        prof.mpix_per_sec
                    );
                    for (hdr, list) in [("Top Hotspots", &prof.hotspots), ("All Nodes (Topological)", &prof.nodes)] {
                        println!("  {hdr}:");
                        for n in list {
                            println!("    {:<20} [{:<20}] {:>8.2} ms ({:>5.1}%)", n.id, n.op, n.ms, n.pct);
                        }
                    }
                }
                return Ok(());
            }

            let preset_id = flag_val(rest, "", "--preset").unwrap_or_else(|| "weathered_brick".to_string());
            let info = find_preset(&preset_id).ok_or_else(|| format!("unknown preset '{preset_id}'"))?;
            let graph = parse_rgm(info.dsl)?;
            let backend = parse_backend(rest)?;

            // Warm up GPU context/shader pipeline before timed measurements
            let _ = evaluate(&graph, Some(256), backend)?;

            println!(
                "Benchmarking '{}' ({} nodes, ~{} tokens) on [{}]",
                graph.name,
                graph.nodes.len(),
                graph.estimated_tokens(),
                rugor::gpu::backend_label()
            );
            let res_list: &[u32] = if has_flag(rest, "--8k") {
                &[1024, 2048, 4096, 8192]
            } else {
                &[1024, 2048, 4096]
            };
            for &res in res_list {
                if has_flag(rest, "--max-2k") && res > 2048 {
                    continue;
                }
                let cold_ms = {
                    let cold = evaluate(&graph, Some(res), backend)?;
                    cold.compute_ms
                };
                let warm = evaluate(&graph, Some(res), backend)?;
                let audit = audit_pbr_maps(&warm);
                println!(
                    "  {:>4}x{:<4} [{}] : warm={:>7.2} ms (gpu={:>6.2} ms) | cold={:>7.2} ms | seam_mse={:.6} | nrm_err={:.5} | score={}/100",
                    res, res, warm.backend, warm.compute_ms, warm.kernel_ms, cold_ms, audit.seam_mse_max, audit.normal_len_max_err, audit.score
                );
            }
            Ok(())
        }
        "mcp" => rugor::mcp::run_mcp_stdio(),
        "validate" => {
            let res = parse_u32_flag(rest, "-r", "--res")?.unwrap_or(256);
            let min_score = parse_u32_flag(rest, "", "--min-score")?.unwrap_or(85);
            let max_dead_nodes = parse_u32_flag(rest, "", "--max-dead-nodes")?.unwrap_or(0) as usize;
            let max_periodicity = flag_val(rest, "", "--max-periodicity")
                .map(|s| {
                    s.parse::<f64>()
                        .map_err(|_| format!("invalid --max-periodicity '{s}'"))
                })
                .transpose()?
                .unwrap_or(0.85);
            let strict = has_flag(rest, "--strict");
            let backend = parse_backend(rest)?;
            let policy = ValidatePolicy {
                res,
                min_score,
                max_dead_nodes,
                max_periodicity,
                strict,
            };
            let summary = if has_flag(rest, "--all-presets") {
                validate_all_presets(&policy, backend)
            } else {
                let mut target = flag_val(rest, "-i", "--input");
                if target.is_none() {
                    let mut idx = 0usize;
                    while idx < rest.len() {
                        let a = rest[idx].as_str();
                        if matches!(
                            a,
                            "-r" | "--res"
                                | "--min-score"
                                | "--max-dead-nodes"
                                | "--max-periodicity"
                                | "--backend"
                                | "-i"
                                | "--input"
                        ) {
                            idx += 2;
                            continue;
                        }
                        if !a.starts_with('-') {
                            target = Some(a.to_string());
                            break;
                        }
                        idx += 1;
                    }
                }
                let path_str = target.ok_or_else(|| {
                    "usage: rugor validate <file_or_dir> [--res 256] [--min-score 85] [--max-dead-nodes 0] [--max-periodicity 0.85] [--strict] [--json] | --all-presets".to_string()
                })?;
                validate_path(&PathBuf::from(path_str), &policy, backend)?
            };

            if has_flag(rest, "--json") {
                println!("{}", summary.to_json().to_json_pretty());
            } else {
                println!(
                    "Rugor Validate: {}/{} PASSED ({} FAILED) [res={} min_score={} max_dead={} max_periodicity={:.2}{}]",
                    summary.passed,
                    summary.total,
                    summary.failed,
                    policy.res,
                    policy.min_score,
                    policy.max_dead_nodes,
                    policy.max_periodicity,
                    if policy.strict { " strict" } else { "" }
                );
                for it in &summary.items {
                    println!(
                        "  [{}] {} | score={}/100 dead={} seam={:.4} per={:.3}",
                        if it.passed { "PASS" } else { "FAIL" },
                        it.source,
                        it.score,
                        it.dead_nodes,
                        it.seam_edge_delta_max,
                        it.periodicity_index
                    );
                    for v in &it.violations {
                        println!("      - {v}");
                    }
                }
            }
            if !summary.all_passed {
                process::exit(1);
            }
            Ok(())
        }
        other => Err(format!("unknown command '{other}'. Run `rugor --help`.")),
    }
}

fn print_audit(r: &rugor::audit::AuditReport) {
    println!(
        "Material: {} ({}x{}) | Score: {}/100 [{}]\n  seam_mse_max={:.6} (ratio={:.2}x) | normal_len_err={:.5} (min_z={:.3}) | rough_min={:.3} | ao_min={:.3} | height_std={:.4}",
        r.material, r.width, r.height, r.score, if r.passed { "PASS" } else { "FAIL" },
        r.seam_mse_max, r.seam_ratio_max, r.normal_len_max_err, r.normal_min_z, r.roughness_min, r.ao_min, r.height_std
    );
    for issue in &r.issues {
        println!(
            "  [{}] {} ({}) [-{}]: {}",
            issue.severity.to_ascii_uppercase(),
            issue.code,
            issue.channel,
            issue.penalty,
            issue.message
        );
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
