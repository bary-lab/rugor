#![forbid(unsafe_code)]
//! Rugor CLI — Zero-dependency command-line interface & MCP server for procedural 4K PBR synthesis.

use rugor::audit::{
    analyze_pbr_histograms, analyze_tiling_repetition, audit_pbr_maps, autofix_graph, diff_pbr_maps,
};
use rugor::cpu::profile_cpu_dims;
use rugor::dsl::{
    all_op_specs, diff_graphs, export_graph_dot, export_graph_mermaid, optimize_graph,
    optimize_graph_cse, optimize_graph_dne, parse_res_spec, parse_rgm, MaterialGraph,
};
use rugor::export::{
    export_pbr_maps, parse_param_sweep_spec, run_batch_dir, run_param_sweep, sanitize_name,
    ExportOptions, PackTarget,
};
use rugor::image::NormalFormat;
use rugor::mix::{mix_pbr_materials, MixMaskMode, MixOptions};
use rugor::photo::{photo_to_pbr, PhotoToPbrOptions};
use rugor::presets::{find_preset, PRESETS};
use rugor::preview::{render_contact_sheet_png, render_material_ball_png, render_tiled_2x2_png};
use rugor::{evaluate, evaluate_dims, EvalBackend};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn print_help() {
    println!(
        r#"rugor {} — AI-Native Pure-Rust GPU Procedural 4K PBR Material Node Engine
Backend: {}

USAGE:
  rugor <COMMAND> [OPTIONS]

COMMANDS:
  generate    Evaluate .rgm or --preset and export PBR maps (alias: build; PNG/EXR/ORM/RMA/MaskMap/.glb/.mtlx/.usda)
  from-image  Convert ANY PNG photo into seamless 4K PBR maps + .glb/.mtlx/.html (Deliot-Heitz + delight)
  eval        Run deterministic PBR physics & seamless-MSE audit (with optional --autofix)
  inspect     Static DAG diagnostics (depth, live/dead nodes, op histogram, tokens, channels, est. RAM)
  graph       Export material DAG flowchart as Mermaid or Graphviz DOT (`--format mermaid|dot [--optimize|--cse|--dne]`)
  diff        Semantic .rgm graph diff + optional --res N visual PSNR/MAE & PBR score delta
  preview     Render Cook-Torrance GGX raytraced studio material ball + 2x2 tiled & contact sheets
  patch       Semantically patch parameters (<node>.<param>=<val>) in a .rgm graph
  mix         Full-channel physical PBR material mixer (`--a/--preset-a` + `--b/--preset-b` -> height-blended maps)
  sweep       Look-Dev parameter sweep (`--param <node.key=v1,v2,...>`) -> horizontal strip PNG + metrics table
  batch       Studio CI batch build of all `*.rgm` in `<input_dir>` -> `<out_dir>/<stem>/` + `catalog.json`
  bench       Per-node technical-artist profiler (`--res 512 [--json]`) or multi-res 1K/2K/4K/8K benchmark
  presets     List built-in AAA procedural PBR presets (use --dump <id> to print .rgm DSL)
  ops         List all supported procedural node ops & parameters
  fmt         Format and validate a .rgm material file
  mcp         Start the Slim 5-tool MCP JSON-RPC 2.0 stdio server

COMMON OPTIONS:
  -i, --input <file.rgm>   Input .rgm material graph
  --preset <id>            Use built-in preset (e.g. weathered_brick, lacquered_carbon_emissive)
  -o, --out <dir>          Output directory (default: ./out)
  -r, --res <px|WxH>       Override resolution (e.g. 1024, 4096, or trim-sheet 2048x1024)
  --width <px>             Explicit output width (64..8192, for non-square trim sheets)
  --height <px>            Explicit output height (64..8192, for non-square trim sheets)
  --backend <auto|gpu|cpu> Execution backend (default: auto)
  --pack <preset[,...]>    Channel packing: orm (Unreal/glTF), rma, unity (MaskMap), godot, all (comma multi-select)
  --tile / --no-tile       (from-image) Enable/disable Deliot-Heitz hex stochastic tiling (default on)
  --tileable               (from-image) Heal seams via variance-preserving tile_heal (--tile-mode diamond|hex)
  --html                   Export zero-CDN single-file interactive HTML5 PBR inspector
  --mtlx                   Export ASWF MaterialX v1.38 .mtlx XML (OpenPBR + Standard Surface)
  --usd, --usda            Export OpenUSD #usda 1.0 scene + UsdPreviewSurface PBR material (.usda)
  --normal-16bit           Export 16-bit RGB PNG tangent-space normals (zero specular banding)
  --normal-format <gl|dx>  Convert exported normal Green channel: gl (+Y OpenGL/glTF) or dx (-Y DirectX/Unreal)
  --mipmaps                Export physically-based PBR mipmap pyramid (linear sRGB + unit normals + Toksvig roughness) into mipmaps/
  --tile-check             Export exact 2x2 seamless tiling QA image (`tile_2x2.png`)
  --contact-sheet          Export 2x3 6-channel PBR QA overview (`contact_sheet.png`: Albedo/Normal/Rough/Metal/AO/Height)
  --variants <N>           (generate) Synthesize N seed variations in one warm GPU session + batch_manifest.json
  --exr                    Export lossless 32-bit float OpenEXR channels
  --no-glb                 Skip Khronos glTF 2.0 .glb material sphere export
  --autofix                (eval) Automatically repair graph & re-verify 100/100 score
  --write-fixed <file.rgm> (eval --autofix) Write repaired .rgm DSL to disk
  --write-rgm <file.rgm>   (from-image) Save synthesized photo-to-PBR .rgm graph to disk
  --json                   Emit machine-readable JSON output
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

fn parse_dims_flags(args: &[String], graph: &MaterialGraph) -> Result<Option<(u32, u32)>, String> {
    let res_dims = flag_val(args, "-r", "--res")
        .map(|s| parse_res_spec(&s))
        .transpose()?;
    let w_flag = flag_val(args, "", "--width")
        .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --width '{s}'")))
        .transpose()?;
    let h_flag = flag_val(args, "", "--height")
        .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --height '{s}'")))
        .transpose()?;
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
        "ops" => {
            for &(op, cat, params) in all_op_specs() {
                println!("{:<18} [{:<9}]  {}", op, cat, params);
            }
            Ok(())
        }
        "fmt" => {
            let graph = load_graph(rest)?;
            print!("{}", graph.to_dsl());
            Ok(())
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
                fs::write(&out_path, &diagram)
                    .map_err(|e| format!("write '{out_path}' failed: {e}"))?;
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
                let backend = flag_val(rest, "", "--backend")
                    .map(|s| EvalBackend::from_str_name(&s))
                    .transpose()?
                    .unwrap_or(EvalBackend::Auto);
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
                    (
                        "channels",
                        rugor::json::JsonValue::arr(
                            stats.channels.into_iter().map(rugor::json::JsonValue::s).collect(),
                        ),
                    ),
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
                    "Material: {} ({}x{}, normal={}, seed={})",
                    stats.material, stats.width, stats.height, stats.normal_format, stats.seed
                );
                println!(
                    "  Nodes: {} total ({} live, {} dead) | DAG Depth: {} | Est. Tokens: ~{}",
                    stats.total_nodes, stats.live_nodes, stats.dead_nodes, stats.dag_depth, stats.estimated_tokens
                );
                println!("  Channels ({}): {}", stats.channels.len(), stats.channels.join(", "));
                println!(
                    "  Est. Working Memory: GPU ~{:.2} MB | CPU ~{:.2} MB",
                    stats.est_gpu_mem_mb, stats.est_cpu_mem_mb
                );
                println!("  Op Histogram:");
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
            let mut specs: Vec<String> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                let a = rest[i].as_str();
                if matches!(a, "-r" | "--res" | "--width" | "--height" | "--backend") {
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
                    "diff requires two .rgm files or presets: `rugor diff <old.rgm> <new.rgm> [--res 256] [--json]`"
                        .to_string(),
                );
            }
            let load_one = |spec: &str| -> Result<MaterialGraph, String> {
                if spec.ends_with(".rgm") || PathBuf::from(spec).exists() {
                    let src = fs::read_to_string(spec)
                        .map_err(|e| format!("read '{spec}' failed: {e}"))?;
                    parse_rgm(&src)
                } else if let Some(p) = find_preset(spec) {
                    parse_rgm(p.dsl)
                } else {
                    Err(format!("cannot find file or preset '{spec}'"))
                }
            };
            let old_g = load_one(&specs[0])?;
            let new_g = load_one(&specs[1])?;
            let gdiff = diff_graphs(&old_g, &new_g);

            let dims = parse_dims_flags(rest, &new_g)?;
            let visual = if let Some((w, h)) = dims {
                let backend = flag_val(rest, "", "--backend")
                    .map(|s| EvalBackend::from_str_name(&s))
                    .transpose()?
                    .unwrap_or(EvalBackend::Auto);
                let old_maps = evaluate_dims(&old_g, Some((w, h)), backend)?;
                let new_maps = evaluate_dims(&new_g, Some((w, h)), backend)?;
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
                                (
                                    "changed_params",
                                    rugor::json::JsonValue::arr(
                                        m.changed_params
                                            .iter()
                                            .cloned()
                                            .map(rugor::json::JsonValue::s)
                                            .collect(),
                                    ),
                                ),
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
                let obj = rugor::json::JsonValue::obj(vec![
                    ("old_material", rugor::json::JsonValue::s(gdiff.old_material)),
                    ("new_material", rugor::json::JsonValue::s(gdiff.new_material)),
                    (
                        "header_changes",
                        rugor::json::JsonValue::arr(
                            gdiff
                                .header_changes
                                .into_iter()
                                .map(rugor::json::JsonValue::s)
                                .collect(),
                        ),
                    ),
                    (
                        "added_nodes",
                        rugor::json::JsonValue::arr(
                            gdiff
                                .added_nodes
                                .into_iter()
                                .map(rugor::json::JsonValue::s)
                                .collect(),
                        ),
                    ),
                    (
                        "removed_nodes",
                        rugor::json::JsonValue::arr(
                            gdiff
                                .removed_nodes
                                .into_iter()
                                .map(rugor::json::JsonValue::s)
                                .collect(),
                        ),
                    ),
                    ("modified_nodes", mod_arr),
                    (
                        "output_changes",
                        rugor::json::JsonValue::arr(
                            gdiff
                                .output_changes
                                .into_iter()
                                .map(rugor::json::JsonValue::s)
                                .collect(),
                        ),
                    ),
                    ("old_tokens", rugor::json::JsonValue::u(gdiff.old_tokens)),
                    ("new_tokens", rugor::json::JsonValue::u(gdiff.new_tokens)),
                    ("token_delta", rugor::json::JsonValue::i(gdiff.token_delta as i64)),
                    ("visual", vis_val),
                ]);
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
            }
            Ok(())
        }
        "generate" | "gen" | "build" => {
            let graph = load_graph(rest)?;
            let dims = parse_dims_flags(rest, &graph)?;
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let out_dir = PathBuf::from(flag_val(rest, "-o", "--out").unwrap_or_else(|| "out".to_string()));
            let pack = flag_val(rest, "", "--pack")
                .map(|s| PackTarget::from_str_name(&s))
                .transpose()?
                .unwrap_or(PackTarget::Unreal);
            let normal_format = flag_val(rest, "", "--normal-format")
                .map(|s| {
                    NormalFormat::from_str_name(&s).ok_or_else(|| {
                        format!("unknown --normal-format '{s}' (expected gl|dx|opengl|directx)")
                    })
                })
                .transpose()?;
            let opts = ExportOptions {
                png: !has_flag(rest, "--no-png"),
                exr: has_flag(rest, "--exr"),
                orm: !has_flag(rest, "--no-orm"),
                pack,
                glb: !has_flag(rest, "--no-glb"),
                glb_max_res: flag_val(rest, "", "--glb-res")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1024),
                html: has_flag(rest, "--html"),
                mtlx: has_flag(rest, "--mtlx"),
                usd: has_flag(rest, "--usd") || has_flag(rest, "--usda"),
                normal_16bit: has_flag(rest, "--normal-16bit"),
                normal_format,
                mipmaps: has_flag(rest, "--mipmaps"),
                tile_check: has_flag(rest, "--tile-check"),
                contact_sheet: has_flag(rest, "--contact-sheet"),
            };

            let variants: u32 = flag_val(rest, "", "--variants")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --variants '{s}'")))
                .transpose()?
                .unwrap_or(1);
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
            let w_flag = flag_val(rest, "", "--width")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --width '{s}'")))
                .transpose()?;
            let h_flag = flag_val(rest, "", "--height")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --height '{s}'")))
                .transpose()?;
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

            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let out_dir = PathBuf::from(
                flag_val(rest, "-o", "--out").unwrap_or_else(|| "out".to_string()),
            );
            let pack = flag_val(rest, "", "--pack")
                .map(|s| PackTarget::from_str_name(&s))
                .transpose()?
                .unwrap_or(PackTarget::Unreal);
            let normal_format = flag_val(rest, "", "--normal-format")
                .map(|s| {
                    NormalFormat::from_str_name(&s).ok_or_else(|| {
                        format!("unknown --normal-format '{s}' (expected gl|dx|opengl|directx)")
                    })
                })
                .transpose()?;
            let export_opts = ExportOptions {
                png: !has_flag(rest, "--no-png"),
                exr: has_flag(rest, "--exr"),
                orm: !has_flag(rest, "--no-orm"),
                pack,
                glb: !has_flag(rest, "--no-glb"),
                glb_max_res: flag_val(rest, "", "--glb-res")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1024),
                html: has_flag(rest, "--html"),
                mtlx: has_flag(rest, "--mtlx"),
                usd: has_flag(rest, "--usd") || has_flag(rest, "--usda"),
                normal_16bit: has_flag(rest, "--normal-16bit"),
                normal_format,
                mipmaps: has_flag(rest, "--mipmaps"),
                tile_check: has_flag(rest, "--tile-check"),
                contact_sheet: has_flag(rest, "--contact-sheet"),
            };

            let (graph, maps, audit) = photo_to_pbr(&input_path, &photo_opts, backend)?;
            let summary = export_pbr_maps(&maps, &out_dir, &export_opts)?;

            if let Some(rgm_path) = flag_val(rest, "", "--write-rgm") {
                fs::write(&rgm_path, graph.to_dsl())
                    .map_err(|e| format!("write '{rgm_path}' failed: {e}"))?;
            }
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
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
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
                fs::write(&out_rgm, fixed_graph.to_dsl())
                    .map_err(|e| format!("write '{out_rgm}' failed: {e}"))?;
            }

            if has_flag(rest, "--json") {
                let obj = rugor::json::JsonValue::obj(vec![
                    ("before", before.to_json()),
                    ("after", after.to_json()),
                    (
                        "patches",
                        rugor::json::JsonValue::arr(
                            patches.into_iter().map(rugor::json::JsonValue::s).collect(),
                        ),
                    ),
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
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let out_dir = PathBuf::from(flag_val(rest, "-o", "--out").unwrap_or_else(|| "out".to_string()));
            fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

            let maps = evaluate_dims(&graph, dims, backend)?;
            let prefix = sanitize_name(&maps.name);
            let t0 = Instant::now();
            let ball_path = out_dir.join(format!("{prefix}_ball.png"));
            fs::write(&ball_path, render_material_ball_png(&maps, size))
                .map_err(|e| format!("write ball failed: {e}"))?;
            let tile_path = out_dir.join(format!("{prefix}_tiled2x2.png"));
            fs::write(&tile_path, render_tiled_2x2_png(&maps, size))
                .map_err(|e| format!("write tiled failed: {e}"))?;
            let sheet_path = out_dir.join(format!("{prefix}_contact.png"));
            fs::write(&sheet_path, render_contact_sheet_png(&maps, (size / 2).max(256)))
                .map_err(|e| format!("write contact failed: {e}"))?;
            let html_path = if has_flag(rest, "--html") {
                let hp = out_dir.join(format!("{prefix}_viewer.html"));
                fs::write(&hp, rugor::export::html::encode_html_viewer(&maps, size.min(512)))
                    .map_err(|e| format!("write html viewer failed: {e}"))?;
                Some(hp)
            } else {
                None
            };
            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!(
                "Rendered preview for '{}' ({}x{} maps via [{}] in {:.2} ms, raytrace+sheets {:.2} ms):",
                maps.name, maps.width, maps.height_px, maps.backend, maps.compute_ms, render_ms
            );
            println!("  -> {}", ball_path.display());
            println!("  -> {}", tile_path.display());
            println!("  -> {}", sheet_path.display());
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
                fs::write(&out_path, graph.to_dsl())
                    .map_err(|e| format!("write '{out_path}' failed: {e}"))?;
            } else {
                print!("{}", graph.to_dsl());
            }
            Ok(())
        }
        "mix" => {
            let load_side = |file_flag: &str, preset_flag: &str, label: &str| -> Result<MaterialGraph, String> {
                if let Some(path) = flag_val(rest, "", file_flag) {
                    let src = fs::read_to_string(&path)
                        .map_err(|e| format!("read '{path}' failed: {e}"))?;
                    parse_rgm(&src)
                } else if let Some(pid) = flag_val(rest, "", preset_flag) {
                    let info = find_preset(&pid)
                        .ok_or_else(|| format!("unknown preset '{pid}' for {preset_flag}"))?;
                    parse_rgm(info.dsl)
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
            let amount: f32 = flag_val(rest, "", "--amount")
                .map(|s| s.parse::<f32>().map_err(|_| format!("invalid --amount '{s}'")))
                .transpose()?
                .unwrap_or(0.5);
            let contrast: f32 = flag_val(rest, "", "--contrast")
                .map(|s| s.parse::<f32>().map_err(|_| format!("invalid --contrast '{s}'")))
                .transpose()?
                .unwrap_or(4.0);
            let seed: u32 = flag_val(rest, "", "--seed")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --seed '{s}'")))
                .transpose()?
                .unwrap_or(42);
            let res: u32 = flag_val(rest, "-r", "--res")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --res '{s}'")))
                .transpose()?
                .unwrap_or(512);
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let out_dir = PathBuf::from(
                flag_val(rest, "-o", "--out").unwrap_or_else(|| "./out".to_string()),
            );
            let pack = match flag_val(rest, "", "--pack") {
                Some(s) => PackTarget::from_str_name(&s)?,
                None => PackTarget::Unreal,
            };
            let normal_format = match flag_val(rest, "", "--normal-format") {
                Some(s) => Some(
                    NormalFormat::from_str_name(&s).ok_or_else(|| {
                        format!("invalid --normal-format '{s}' (expected gl|dx)")
                    })?,
                ),
                None => None,
            };
            let opts = ExportOptions {
                png: true,
                exr: has_flag(rest, "--exr"),
                orm: !has_flag(rest, "--no-orm"),
                pack,
                glb: has_flag(rest, "--glb") || !has_flag(rest, "--no-glb"),
                glb_max_res: 1024,
                html: has_flag(rest, "--html"),
                mtlx: has_flag(rest, "--mtlx"),
                usd: has_flag(rest, "--usd") || has_flag(rest, "--usda"),
                normal_16bit: has_flag(rest, "--normal-16bit"),
                normal_format,
                mipmaps: has_flag(rest, "--mipmaps"),
                tile_check: has_flag(rest, "--tile-check"),
                contact_sheet: has_flag(rest, "--contact-sheet"),
            };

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
        "sweep" => {
            let graph = load_graph(rest)?;
            let param_spec = flag_val(rest, "-p", "--param")
                .ok_or_else(|| "sweep requires --param <node.key=v1,v2,...>".to_string())?;
            let (key, vals) = parse_param_sweep_spec(&param_spec)?;
            let res = flag_val(rest, "-r", "--res")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --res '{s}'")))
                .transpose()?
                .unwrap_or(256);
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let out_dir = PathBuf::from(flag_val(rest, "-o", "--out").unwrap_or_else(|| "./out".to_string()));
            fs::create_dir_all(&out_dir)
                .map_err(|e| format!("create '{}' failed: {e}", out_dir.display()))?;

            let sw = run_param_sweep(&graph, &key, &vals, res, backend)?;
            let strip_path = out_dir.join("sweep_albedo.png");
            fs::write(&strip_path, &sw.strip_png)
                .map_err(|e| format!("write '{}' failed: {e}", strip_path.display()))?;
            let json_str = sw.to_json().to_json_pretty();
            let rep_path = out_dir.join("sweep_report.json");
            fs::write(&rep_path, &json_str)
                .map_err(|e| format!("write '{}' failed: {e}", rep_path.display()))?;

            if has_flag(rest, "--json") {
                println!("{json_str}");
            } else {
                println!(
                    "Look-Dev Sweep '{}' | param={} ({} variants, tile={}px, strip={}x{}):",
                    sw.material, sw.param, sw.entries.len(), sw.tile_res, sw.strip_width, sw.strip_height
                );
                println!("  {:<14} {:>7} {:>10} {:>11} {:>11} {:>9}", "VALUE", "SCORE", "ROUGH_AVG", "ALBEDO_AVG", "SEAM_MSE", "TIME_MS");
                for e in &sw.entries {
                    println!(
                        "  {:<14} {:>4}/100 {:>10.4} {:>11.4} {:>11.6} {:>9.2}",
                        e.value, e.score, e.roughness_mean, e.albedo_luma_mean, e.seam_mse_max, e.compute_ms
                    );
                }
                println!("  -> {}", strip_path.display());
                println!("  -> {}", rep_path.display());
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
            let out_dir = PathBuf::from(
                flag_val(rest, "-o", "--out").unwrap_or_else(|| "./out".to_string()),
            );
            let res = flag_val(rest, "-r", "--res")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid --res '{s}'")))
                .transpose()?;
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);
            let pack = match flag_val(rest, "", "--pack") {
                Some(s) => PackTarget::from_str_name(&s)?,
                None => PackTarget::Unreal,
            };
            let normal_format = match flag_val(rest, "", "--normal-format") {
                Some(s) => Some(
                    NormalFormat::from_str_name(&s).ok_or_else(|| {
                        format!("invalid --normal-format '{s}' (expected gl|dx)")
                    })?,
                ),
                None => None,
            };
            let opts = ExportOptions {
                png: true,
                exr: has_flag(rest, "--exr"),
                orm: !has_flag(rest, "--no-orm"),
                pack,
                glb: has_flag(rest, "--glb") || !has_flag(rest, "--no-glb"),
                glb_max_res: 1024,
                html: has_flag(rest, "--html"),
                mtlx: has_flag(rest, "--mtlx"),
                usd: has_flag(rest, "--usd") || has_flag(rest, "--usda"),
                normal_16bit: has_flag(rest, "--normal-16bit"),
                normal_format,
                mipmaps: has_flag(rest, "--mipmaps"),
                tile_check: has_flag(rest, "--tile-check"),
                contact_sheet: has_flag(rest, "--contact-sheet"),
            };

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
                    println!("  Top Hotspots:");
                    for h in &prof.hotspots {
                        println!(
                            "    {:<20} [{:<20}] {:>8.2} ms ({:>5.1}%)",
                            h.id, h.op, h.ms, h.pct
                        );
                    }
                    println!("  All Nodes (Topological):");
                    for n in &prof.nodes {
                        println!(
                            "    {:<20} [{:<20}] {:>8.2} ms ({:>5.1}%)",
                            n.id, n.op, n.ms, n.pct
                        );
                    }
                }
                return Ok(());
            }

            let preset_id = flag_val(rest, "", "--preset").unwrap_or_else(|| "weathered_brick".to_string());
            let info = find_preset(&preset_id).ok_or_else(|| format!("unknown preset '{preset_id}'"))?;
            let graph = parse_rgm(info.dsl)?;
            let backend = flag_val(rest, "", "--backend")
                .map(|s| EvalBackend::from_str_name(&s))
                .transpose()?
                .unwrap_or(EvalBackend::Auto);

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
        other => Err(format!("unknown command '{other}'. Run `rugor --help`.")),
    }
}

fn print_audit(r: &rugor::audit::AuditReport) {
    println!(
        "Material: {} ({}x{}) | Score: {}/100 [{}]",
        r.material,
        r.width,
        r.height,
        r.score,
        if r.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "  seam_mse_max={:.6} (ratio={:.2}x) | normal_len_err={:.5} (min_z={:.3}) | rough_min={:.3} | ao_min={:.3} | height_std={:.4}",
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
