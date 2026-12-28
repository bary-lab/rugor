//! Slim 5-tool Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.
//! Supports both LSP `Content-Length` framing and newline-delimited JSON-RPC (NDJSON).
//! Tools:
//! 1. `rugor_describe` — Inspect available procedural ops, params, and built-in AAA material presets
//! 2. `rugor_generate` — Synthesize 6-channel PBR maps (PNG/EXR/ORM/glTF `.glb`) from `.rgm` DSL or preset
//! 3. `rugor_eval`     — Deterministic PBR physics & seamless-MSE audit with optional `--autofix` DSL repair
//! 4. `rugor_preview`  — Render Cook-Torrance GGX raytraced studio material ball, 2x2 tiled sheet & 6-ch contact sheet
//! 5. `rugor_patch`    — Semantically patch node parameters/colors/seed in `.rgm` DSL without rewriting whole graph

use crate::audit::{audit_pbr_maps, autofix_graph};
use crate::dsl::{all_op_specs, parse_res_spec, parse_rgm, MaterialGraph};
use crate::export::{export_pbr_maps, sanitize_name, ExportOptions, PackTarget};
use crate::json::{parse_json, JsonValue};
use crate::presets::{find_preset, PRESETS};
use crate::preview::{render_contact_sheet_png, render_material_ball_png, render_tiled_2x2_png};
use crate::{evaluate, evaluate_dims, EvalBackend};
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

pub fn run_mcp_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    while let Some((msg, framed)) = read_mcp_message(&mut reader)? {
        if let Some(resp) = handle_jsonrpc(&msg) {
            write_mcp_message(&mut writer, &resp, framed)?;
        }
    }
    Ok(())
}

fn read_mcp_message<R: BufRead>(reader: &mut R) -> Result<Option<(JsonValue, bool)>, String> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Newline-delimited JSON-RPC
        if trimmed.starts_with('{') {
            let val = parse_json(trimmed)?;
            return Ok(Some((val, false)));
        }
        // Content-Length framed JSON-RPC
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let len: usize = rest
                .trim()
                .parse()
                .map_err(|_| format!("invalid Content-Length '{trimmed}'"))?;
            // Read remaining headers until blank line
            loop {
                line.clear();
                let r = reader
                    .read_line(&mut line)
                    .map_err(|e| format!("header read error: {e}"))?;
                if r == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; len];
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("body read error: {e}"))?;
            let text = String::from_utf8(body).map_err(|_| "non-UTF8 MCP payload".to_string())?;
            let val = parse_json(&text)?;
            return Ok(Some((val, true)));
        }
    }
}

fn write_mcp_message<W: Write>(writer: &mut W, msg: &JsonValue, framed: bool) -> Result<(), String> {
    let body = msg.to_json_string();
    if framed {
        write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)
            .map_err(|e| format!("stdout write error: {e}"))?;
    } else {
        writeln!(writer, "{body}").map_err(|e| format!("stdout write error: {e}"))?;
    }
    writer.flush().map_err(|e| format!("stdout flush error: {e}"))
}

pub fn handle_jsonrpc(req: &JsonValue) -> Option<JsonValue> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params");

    // Notifications (no id) require no response
    if id.is_none() && method.starts_with("notifications/") {
        return None;
    }
    let id_val = id.unwrap_or(JsonValue::Null);

    match method {
        "initialize" => Some(ok_resp(
            id_val,
            JsonValue::obj(vec![
                ("protocolVersion", JsonValue::s("2024-11-05")),
                (
                    "capabilities",
                    JsonValue::obj(vec![("tools", JsonValue::obj(vec![]))]),
                ),
                (
                    "serverInfo",
                    JsonValue::obj(vec![
                        ("name", JsonValue::s("rugor")),
                        ("version", JsonValue::s(env!("CARGO_PKG_VERSION"))),
                    ]),
                ),
            ]),
        )),
        "ping" => Some(ok_resp(id_val, JsonValue::obj(vec![]))),
        "tools/list" => Some(ok_resp(
            id_val,
            JsonValue::obj(vec![("tools", tool_schemas())]),
        )),
        "tools/call" => {
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = params
                .and_then(|p| p.get("arguments"))
                .cloned()
                .unwrap_or_else(|| JsonValue::obj(vec![]));
            let (is_err, payload) = match dispatch_tool(name, &args) {
                Ok(val) => (false, val.to_json_pretty()),
                Err(e) => (true, JsonValue::obj(vec![("error", JsonValue::s(e))]).to_json_pretty()),
            };
            Some(ok_resp(
                id_val,
                JsonValue::obj(vec![
                    ("isError", JsonValue::b(is_err)),
                    (
                        "content",
                        JsonValue::arr(vec![JsonValue::obj(vec![
                            ("type", JsonValue::s("text")),
                            ("text", JsonValue::s(payload)),
                        ])]),
                    ),
                ]),
            ))
        }
        other => Some(err_resp(id_val, -32601, &format!("method not found: {other}"))),
    }
}

fn ok_resp(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn err_resp(id: JsonValue, code: i64, msg: &str) -> JsonValue {
    JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", id),
        (
            "error",
            JsonValue::obj(vec![("code", JsonValue::i(code)), ("message", JsonValue::s(msg))]),
        ),
    ])
}

fn tool_schemas() -> JsonValue {
    // Compact static spec format (zero static pointer tables in __DATA_CONST):
    // `@name|required_csv|description` followed by `key|type|description` lines.
    const SPEC: &str = "\
@rugor_describe||List procedural ops, parameters, backend, and built-in AAA PBR presets.
preset|string|Optional preset id to return full .rgm DSL
@rugor_generate||Synthesize .rgm DSL, preset, or PNG photo (`image_path`) into seamless PBR maps + .glb/.mtlx/.usda/.html.
dsl|string|Declarative .rgm DSL
preset|string|Built-in preset id
image_path|string|PNG photo for seamless Photo-to-PBR
tile|boolean|Enable hex stochastic tiling for image_path (default true)
res|integer|Target square resolution (64..8192) or WxH
width|integer|Explicit width (64..8192)
height|integer|Explicit height (64..8192)
out_dir|string|Output directory
pack|string|Channel packing: unreal|orm|rma|unity|godot|all
exr|boolean|Export 32-bit OpenEXR
glb|boolean|Export glTF 2.0 .glb
html|boolean|Export offline HTML5 PBR viewer
mtlx|boolean|Export MaterialX v1.38 .mtlx
usd|boolean|Export OpenUSD #usda 1.0 (.usda)
usda|boolean|Alias for usd
normal_16bit|boolean|Export 16-bit RGB normal PNG
normal_format|string|Normal convention: gl (+Y) or dx (-Y)
mipmaps|boolean|Export PBR mipmap pyramid (Toksvig AA)
tile_check|boolean|Export 2x2 seamless QA tile_2x2.png
contact_sheet|boolean|Export 2x3 PBR QA contact_sheet.png
@rugor_eval||Run deterministic PBR physics & seamlessness audit (autofix=true repairs DSL).
dsl|string|Declarative .rgm DSL
preset|string|Built-in preset id
res|integer|Audit resolution (default 512)
autofix|boolean|Repair issues and return fixed DSL + patches
@rugor_preview|out_dir|Render Cook-Torrance GGX studio material ball PNG + optional 2x2 & contact sheets.
dsl|string|Declarative .rgm DSL
preset|string|Built-in preset id
res|integer|Synthesis resolution (default 1024)
size|integer|Preview size in px (default 512)
out_dir|string|Output directory
sheets|boolean|Also write 2x2 tiled & contact sheets
@rugor_patch|patches|Semantically patch <node>.<param> in a .rgm graph and return updated DSL + audit.
dsl|string|Input .rgm DSL
preset|string|Built-in preset id
patches|object|Map of <node>.<param> -> value
audit|boolean|Run PBR audit after patching (default true)";

    struct ToolAcc<'a> {
        name: &'a str,
        req_csv: &'a str,
        desc: &'a str,
        props: Vec<(&'a str, JsonValue)>,
    }
    let mut tools = Vec::new();
    let mut cur: Option<ToolAcc<'_>> = None;
    let flush = |tools: &mut Vec<JsonValue>, c: ToolAcc<'_>| {
        let reqs: Vec<JsonValue> = c
            .req_csv
            .split(',')
            .filter(|s| !s.is_empty())
            .map(JsonValue::s)
            .collect();
        tools.push(JsonValue::obj(vec![
            ("name", JsonValue::s(c.name)),
            ("description", JsonValue::s(c.desc)),
            (
                "inputSchema",
                JsonValue::obj(vec![
                    ("type", JsonValue::s("object")),
                    ("properties", JsonValue::obj(c.props)),
                    ("required", JsonValue::arr(reqs)),
                ]),
            ),
        ]));
    };
    for line in SPEC.lines() {
        if let Some(rest) = line.strip_prefix('@') {
            if let Some(prev) = cur.take() {
                flush(&mut tools, prev);
            }
            let mut it = rest.splitn(3, '|');
            if let (Some(name), Some(req_csv), Some(desc)) = (it.next(), it.next(), it.next()) {
                cur = Some(ToolAcc { name, req_csv, desc, props: Vec::new() });
            }
        } else if let Some(ref mut acc) = cur {
            let mut it = line.splitn(3, '|');
            if let (Some(k), Some(ty), Some(d)) = (it.next(), it.next(), it.next()) {
                acc.props.push((
                    k,
                    JsonValue::obj(vec![
                        ("type", JsonValue::s(ty)),
                        ("description", JsonValue::s(d)),
                    ]),
                ));
            }
        }
    }
    if let Some(prev) = cur {
        flush(&mut tools, prev);
    }
    JsonValue::arr(tools)
}

fn load_dsl_from_args(args: &JsonValue) -> Result<String, String> {
    if let Some(d) = args.get("dsl").and_then(|v| v.as_str())
        && !d.trim().is_empty()
    {
        return Ok(d.to_string());
    }
    if let Some(p) = args.get("preset").and_then(|v| v.as_str()) {
        let info = find_preset(p).ok_or_else(|| format!("unknown preset '{p}'"))?;
        return Ok(info.dsl.to_string());
    }
    Err("provide either 'dsl' or 'preset'".to_string())
}

fn parse_mcp_dims(args: &JsonValue, graph: &MaterialGraph, default_dims: Option<(u32, u32)>) -> Result<Option<(u32, u32)>, String> {
    let res_dims = match args.get("res") {
        Some(JsonValue::Number(n)) if *n >= 64.0 => {
            let r = (*n as u32).clamp(64, 8192);
            Some((r, r))
        }
        Some(JsonValue::String(s)) => Some(parse_res_spec(s)?),
        _ => None,
    };
    let w_opt = args.get("width").and_then(|v| v.as_u64()).map(|v| (v as u32).clamp(64, 8192));
    let h_opt = args.get("height").and_then(|v| v.as_u64()).map(|v| (v as u32).clamp(64, 8192));
    if res_dims.is_none() && w_opt.is_none() && h_opt.is_none() {
        return Ok(default_dims);
    }
    let (bw, bh) = res_dims.unwrap_or((graph.width, graph.height));
    Ok(Some((w_opt.unwrap_or(bw), h_opt.unwrap_or(bh))))
}

fn dispatch_tool(name: &str, args: &JsonValue) -> Result<JsonValue, String> {
    match name {
        "rugor_describe" => {
            let preset_dsl = args
                .get("preset")
                .and_then(|v| v.as_str())
                .and_then(find_preset)
                .map(|p| JsonValue::s(p.dsl))
                .unwrap_or(JsonValue::Null);
            Ok(JsonValue::obj(vec![
                ("engine", JsonValue::s("rugor")),
                ("version", JsonValue::s(env!("CARGO_PKG_VERSION"))),
                ("backend", JsonValue::s(crate::gpu::backend_label())),
                (
                    "ops",
                    JsonValue::arr(
                        all_op_specs()
                            .iter()
                            .map(|&(op, cat, params)| {
                                JsonValue::obj(vec![
                                    ("op", JsonValue::s(op)),
                                    ("category", JsonValue::s(cat)),
                                    ("params", JsonValue::s(params)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "presets",
                    JsonValue::arr(
                        PRESETS
                            .iter()
                            .map(|p| {
                                JsonValue::obj(vec![
                                    ("id", JsonValue::s(p.id)),
                                    ("category", JsonValue::s(p.category)),
                                    ("summary", JsonValue::s(p.summary)),
                                ])
                            })
                            .collect(),
                    ),
                ),
                ("preset_dsl", preset_dsl),
            ]))
        }
        "rugor_generate" => {
            let (graph, maps, audit) = if let Some(img_path) = args
                .get("image_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                let res_dims = match args.get("res") {
                    Some(JsonValue::Number(n)) if *n >= 64.0 => {
                        let r = (*n as u32).clamp(64, 8192);
                        Some((r, r))
                    }
                    Some(JsonValue::String(s)) => Some(parse_res_spec(s)?),
                    _ => None,
                };
                let (bw, bh) = res_dims.unwrap_or((1024, 1024));
                let width = args
                    .get("width")
                    .and_then(|v| v.as_u64())
                    .map(|v| (v as u32).clamp(64, 8192))
                    .unwrap_or(bw);
                let height = args
                    .get("height")
                    .and_then(|v| v.as_u64())
                    .map(|v| (v as u32).clamp(64, 8192))
                    .unwrap_or(bh);
                let default_name = PathBuf::from(img_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(sanitize_name)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "photo_material".to_string());
                let opts = crate::photo::PhotoToPbrOptions {
                    name: default_name,
                    width,
                    height,
                    tile: args.get("tile").and_then(|v| v.as_bool()).unwrap_or(true),
                    ..Default::default()
                };
                crate::photo::photo_to_pbr(img_path, &opts, EvalBackend::Auto)?
            } else {
                let dsl = load_dsl_from_args(args)?;
                let graph = parse_rgm(&dsl)?;
                let dims = parse_mcp_dims(args, &graph, None)?;
                let maps = evaluate_dims(&graph, dims, EvalBackend::Auto)?;
                let audit = audit_pbr_maps(&maps);
                (graph, maps, audit)
            };
            let mut out_files = Vec::new();
            let mut export_ms = 0.0;
            if let Some(dir) = args.get("out_dir").and_then(|v| v.as_str()) {
                let pack = args
                    .get("pack")
                    .and_then(|v| v.as_str())
                    .map(PackTarget::from_str_name)
                    .transpose()?
                    .unwrap_or(PackTarget::Unreal);
                let normal_format = args
                    .get("normal_format")
                    .and_then(|v| v.as_str())
                    .map(|s| {
                        crate::image::NormalFormat::from_str_name(s)
                            .ok_or_else(|| format!("unknown normal_format '{s}' (expected gl|dx)"))
                    })
                    .transpose()?;
                let engine = args
                    .get("engine")
                    .and_then(|v| v.as_str())
                    .map(crate::export::EngineTargets::from_str_name)
                    .transpose()?
                    .unwrap_or(crate::export::EngineTargets::NONE);
                let opts = ExportOptions {
                    png: true,
                    exr: args.get("exr").and_then(|v| v.as_bool()).unwrap_or(false),
                    orm: true,
                    pack,
                    glb: args.get("glb").and_then(|v| v.as_bool()).unwrap_or(true),
                    glb_max_res: 1024,
                    html: args.get("html").and_then(|v| v.as_bool()).unwrap_or(false),
                    mtlx: args.get("mtlx").and_then(|v| v.as_bool()).unwrap_or(false),
                    usd: args.get("usd").and_then(|v| v.as_bool()).unwrap_or(false)
                        || args.get("usda").and_then(|v| v.as_bool()).unwrap_or(false),
                    normal_16bit: args.get("normal_16bit").and_then(|v| v.as_bool()).unwrap_or(false),
                    normal_format,
                    mipmaps: args.get("mipmaps").and_then(|v| v.as_bool()).unwrap_or(false),
                    tile_check: args.get("tile_check").and_then(|v| v.as_bool()).unwrap_or(false),
                    contact_sheet: args.get("contact_sheet").and_then(|v| v.as_bool()).unwrap_or(false),
                    obj: args.get("obj").and_then(|v| v.as_bool()).unwrap_or(false),
                    mesh_res: args.get("mesh_res").and_then(|v| v.as_u64()).unwrap_or(64) as u32,
                    disp_scale: args.get("disp_scale").and_then(|v| v.as_f64()).unwrap_or(0.08) as f32,
                    stl: args.get("stl").and_then(|v| v.as_bool()).unwrap_or(false),
                    size_mm: args.get("size_mm").and_then(|v| v.as_f64()).unwrap_or(50.0) as f32,
                    disp_mm: args.get("disp_mm").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32,
                    base_mm: args.get("base_mm").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32,
                    engine,
                };
                let summary = export_pbr_maps(&maps, &PathBuf::from(dir), &opts)?;
                export_ms = summary.export_ms;
                out_files = summary
                    .files
                    .into_iter()
                    .map(|p| JsonValue::s(p.display().to_string()))
                    .collect();
            }
            Ok(JsonValue::obj(vec![
                ("material", JsonValue::s(maps.name)),
                ("resolution", JsonValue::u(maps.width.max(maps.height_px) as usize)),
                ("width", JsonValue::u(maps.width as usize)),
                ("height", JsonValue::u(maps.height_px as usize)),
                ("has_emissive", JsonValue::b(maps.emissive.is_some())),
                ("has_clearcoat", JsonValue::b(maps.clearcoat.is_some())),
                ("has_bent_normal", JsonValue::b(maps.bent_normal.is_some())),
                ("has_anisotropy", JsonValue::b(maps.anisotropy.is_some())),
                ("has_subsurface", JsonValue::b(maps.subsurface.is_some())),
                ("has_opacity", JsonValue::b(maps.opacity.is_some())),
                ("backend", JsonValue::s(maps.backend)),
                ("compute_ms", JsonValue::n((maps.compute_ms * 100.0).round() / 100.0)),
                ("export_ms", JsonValue::n((export_ms * 100.0).round() / 100.0)),
                ("tokens", JsonValue::u(graph.estimated_tokens())),
                ("audit", audit.to_json()),
                ("files", JsonValue::arr(out_files)),
            ]))
        }
        "rugor_eval" => {
            let dsl = load_dsl_from_args(args)?;
            let graph = parse_rgm(&dsl)?;
            let dims = parse_mcp_dims(args, &graph, Some((512, 512)))?;
            let autofix = args.get("autofix").and_then(|v| v.as_bool()).unwrap_or(false);
            let maps = evaluate_dims(&graph, dims, EvalBackend::Auto)?;
            let before = audit_pbr_maps(&maps);
            if !autofix {
                return Ok(before.to_json());
            }
            let (fixed_graph, patches) = autofix_graph(&graph, &before);
            let fixed_maps = evaluate_dims(&fixed_graph, dims, EvalBackend::Auto)?;
            let after = audit_pbr_maps(&fixed_maps);
            Ok(JsonValue::obj(vec![
                ("before", before.to_json()),
                ("after", after.to_json()),
                (
                    "patches",
                    JsonValue::arr(patches.into_iter().map(JsonValue::s).collect()),
                ),
                ("fixed_dsl", JsonValue::s(fixed_graph.to_dsl())),
            ]))
        }
        "rugor_preview" => {
            let dsl = load_dsl_from_args(args)?;
            let graph = parse_rgm(&dsl)?;
            let dims = parse_mcp_dims(args, &graph, Some((1024, 1024)))?;
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as u32;
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .ok_or("rugor_preview requires 'out_dir'")?;
            let sheets = args.get("sheets").and_then(|v| v.as_bool()).unwrap_or(true);
            let maps = evaluate_dims(&graph, dims, EvalBackend::Auto)?;
            let dir = PathBuf::from(out_dir);
            fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
            let prefix = sanitize_name(&maps.name);

            let mut files = Vec::new();
            let ball_path = dir.join(format!("{prefix}_ball.png"));
            fs::write(&ball_path, render_material_ball_png(&maps, size))
                .map_err(|e| format!("write ball png failed: {e}"))?;
            files.push(JsonValue::s(ball_path.display().to_string()));

            if sheets {
                let tile_path = dir.join(format!("{prefix}_tiled2x2.png"));
                fs::write(&tile_path, render_tiled_2x2_png(&maps, size))
                    .map_err(|e| format!("write tiled png failed: {e}"))?;
                files.push(JsonValue::s(tile_path.display().to_string()));

                let sheet_path = dir.join(format!("{prefix}_contact.png"));
                fs::write(&sheet_path, render_contact_sheet_png(&maps, (size / 2).max(256)))
                    .map_err(|e| format!("write contact sheet failed: {e}"))?;
                files.push(JsonValue::s(sheet_path.display().to_string()));
            }
            Ok(JsonValue::obj(vec![
                ("material", JsonValue::s(maps.name)),
                ("backend", JsonValue::s(maps.backend)),
                ("compute_ms", JsonValue::n((maps.compute_ms * 100.0).round() / 100.0)),
                ("files", JsonValue::arr(files)),
            ]))
        }
        "rugor_patch" => {
            let dsl = load_dsl_from_args(args)?;
            let mut graph = parse_rgm(&dsl)?;
            let patch_obj = args
                .get("patches")
                .and_then(|v| v.as_object())
                .ok_or("rugor_patch requires 'patches' object")?;
            let mut applied = Vec::new();
            for (k, v) in patch_obj {
                let raw = match v {
                    JsonValue::String(s) => s.clone(),
                    JsonValue::Number(n) => format!("{n}"),
                    JsonValue::Bool(b) => if *b { "1".to_string() } else { "0".to_string() },
                    _ => v.to_json_string(),
                };
                applied.push(JsonValue::s(graph.apply_patch(k, &raw)?));
            }
            let do_audit = args.get("audit").and_then(|v| v.as_bool()).unwrap_or(true);
            let audit_val = if do_audit {
                let maps = evaluate(&graph, Some(256), EvalBackend::Auto)?;
                audit_pbr_maps(&maps).to_json()
            } else {
                JsonValue::Null
            };
            Ok(JsonValue::obj(vec![
                ("applied", JsonValue::arr(applied)),
                ("tokens", JsonValue::u(graph.estimated_tokens())),
                ("dsl", JsonValue::s(graph.to_dsl())),
                ("audit", audit_val),
            ]))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_mcp_protocol_ping_notification_and_unknown_method() {
        let ping = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(9)),
            ("method", JsonValue::s("ping")),
        ]))
        .unwrap();
        assert!(ping.get("result").is_some());

        // Notification (no id) returns None
        let notif = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("method", JsonValue::s("notifications/initialized")),
        ]));
        assert!(notif.is_none());

        let unknown = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(10)),
            ("method", JsonValue::s("bogus/method")),
        ]))
        .unwrap();
        assert_eq!(unknown.get("error").unwrap().get("code").unwrap().as_i64(), Some(-32601));
    }

    #[test]
    fn test_mcp_unknown_tool_and_malformed_dsl_return_is_error() {
        let resp = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(1)),
            ("method", JsonValue::s("tools/call")),
            (
                "params",
                JsonValue::obj(vec![
                    ("name", JsonValue::s("nonexistent_tool")),
                    ("arguments", JsonValue::obj(vec![])),
                ]),
            ),
        ]))
        .unwrap();
        assert_eq!(resp.get("result").unwrap().get("isError").unwrap().as_bool(), Some(true));

        let bad_dsl = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(2)),
            ("method", JsonValue::s("tools/call")),
            (
                "params",
                JsonValue::obj(vec![
                    ("name", JsonValue::s("rugor_eval")),
                    ("arguments", JsonValue::obj(vec![("dsl", JsonValue::s("material bad {"))])),
                ]),
            ),
        ]))
        .unwrap();
        assert_eq!(bad_dsl.get("result").unwrap().get("isError").unwrap().as_bool(), Some(true));
    }

    #[test]
    fn test_mcp_framed_and_ndjson_transport_roundtrip() {
        let msg = JsonValue::obj(vec![("jsonrpc", JsonValue::s("2.0")), ("method", JsonValue::s("ping"))]);
        let mut buf_framed = Vec::new();
        write_mcp_message(&mut buf_framed, &msg, true).unwrap();
        let mut cur_f = Cursor::new(buf_framed);
        let (parsed_f, was_framed) = read_mcp_message(&mut cur_f).unwrap().unwrap();
        assert!(was_framed);
        assert_eq!(parsed_f, msg);

        let mut buf_nd = Vec::new();
        write_mcp_message(&mut buf_nd, &msg, false).unwrap();
        let mut cur_n = Cursor::new(buf_nd);
        let (parsed_n, was_framed_n) = read_mcp_message(&mut cur_n).unwrap().unwrap();
        assert!(!was_framed_n);
        assert_eq!(parsed_n, msg);
    }

    #[test]
    fn test_mcp_non_square_generate_and_extended_flags() {
        let resp = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(77)),
            ("method", JsonValue::s("tools/call")),
            (
                "params",
                JsonValue::obj(vec![
                    ("name", JsonValue::s("rugor_generate")),
                    (
                        "arguments",
                        JsonValue::obj(vec![
                            ("preset", JsonValue::s("lacquered_carbon_emissive")),
                            ("width", JsonValue::i(128)),
                            ("height", JsonValue::i(64)),
                        ]),
                    ),
                ]),
            ),
        ]))
        .unwrap();
        let res = resp.get("result").unwrap();
        assert_eq!(res.get("isError").unwrap().as_bool(), Some(false));
        let txt = res.get("content").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap();
        let doc = parse_json(txt).unwrap();
        assert_eq!(doc.get("width").unwrap().as_u64(), Some(128));
        assert_eq!(doc.get("height").unwrap().as_u64(), Some(64));
        assert_eq!(doc.get("has_emissive").unwrap().as_bool(), Some(true));
        assert_eq!(doc.get("has_clearcoat").unwrap().as_bool(), Some(true));
    }
}
