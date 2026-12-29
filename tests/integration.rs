use rugor::audit::{audit_pbr_maps, autofix_graph};
use rugor::dsl::parse_rgm;
use rugor::export::{export_pbr_maps, ExportOptions, PackTarget};
use rugor::json::{parse_json, JsonValue};
use rugor::mcp::handle_jsonrpc;
use rugor::presets::{find_preset, PRESETS};
use rugor::preview::{render_contact_sheet_png, render_material_ball_png, render_tiled_2x2_png};
use rugor::{evaluate, evaluate_dims, EvalBackend};
use std::fs;

#[test]
fn test_all_presets_token_budget_roundtrip_and_audit() {
    assert!(PRESETS.len() >= 11);
    for p in PRESETS {
        let g = parse_rgm(p.dsl).unwrap_or_else(|e| panic!("preset '{}' failed parse: {e}", p.id));
        let tok = g.estimated_tokens();
        assert!(
            tok < 1000,
            "preset '{}' exceeded 1000 token budget: {tok} tokens",
            p.id
        );
        // Round-trip format -> re-parse
        let formatted = g.to_dsl();
        let g2 = parse_rgm(&formatted).unwrap_or_else(|e| panic!("round-trip '{}' failed: {e}", p.id));
        assert_eq!(g.nodes.len(), g2.nodes.len());

        // Evaluate and verify 100% seamless & physically valid PBR score >= 95!
        let maps = evaluate(&g, Some(128), EvalBackend::Auto).unwrap();
        let report = audit_pbr_maps(&maps);
        assert!(
            report.passed && report.score >= 95,
            "preset '{}' failed audit: score={}/100 issues={:?}",
            p.id,
            report.score,
            report.issues
        );
        assert!(
            report.normal_len_max_err < 0.02,
            "preset '{}' normal non-unit: {}",
            p.id,
            report.normal_len_max_err
        );
        assert!(
            report.normal_min_z > 0.05,
            "preset '{}' normal min_z too low: {}",
            p.id,
            report.normal_min_z
        );
    }
}

#[test]
fn test_every_generator_and_filter_op_seamless() {
    let dsl = r#"material "op_coverage" {
  res: 128
  normal_format: directx
  seed: 13

  p1 = perlin(scale=6)
  p2 = simplex(scale=5.5)
  p3 = fbm(mode=billow, scale=6, octaves=4, warp=0.05)
  v1 = voronoi(scale=6, mode=smooth_f1, metric=manhattan)
  t1 = tile_gen(pattern=scales, tiles_x=6, tiles_y=6, mortar=0.04, bevel=0.06, damage=0.1)
  w1 = weave(pattern=basket, threads_x=16, threads_y=16)
  a1 = aniso_scratch(mode=crosshatch, scale=18)
  g1 = gradient(mode=radial, scale=2)
  sh = shape(kind=polygon, sides=5, repeat_x=4, repeat_y=4, radius=0.32)
  sp = splatter(pattern=chip, count=6, layers=2, scale=0.4, density=0.75, blend_mode=height)

  ed = edge_detect(src=t1, width=0.015, strength=2.5, roundness=0.5, mode=morph)
  dw = dir_warp(src=t1, warp_map=p2, intensity=0.03, angle=45)
  sb = slope_blur(src=dw, slope=p1, intensity=0.015, samples=6, mode=blur)
  hs = histogram_scan(src=sh, position=0.45, contrast=0.7)
  hr = histogram_range(src=p3, range=0.4, position=0.5)
  cv = curve(src=v1, points=[0.0:0.1, 0.4:0.65, 1.0:0.95])
  bv = bevel(src=hs, distance=0.04, smoothness=0.008, profile=round)
  bl = blur(src=bv, radius=0.006)
  tr = transform(src=w1, offset_x=0.25, offset_y=0.5, tile_x=2, tile_y=2, rot_90=1)
  iv = invert(src=g1)
  m1 = math(a=a1, b=hr, op=max)
  hb = blend(a=sb, b=bl, mask=cv, mode=height_blend, contrast=0.25)
  h_sp = blend(a=hb, b=sp, mode=overlay, opacity=0.12)
  h_all = blend(a=h_sp, b=m1, mode=soft_light, opacity=0.3)
  height = blend(a=h_all, b=tr, mode=overlay, opacity=0.15)
  em_col = color_ramp(src=ed, stops=[0.0:#000000, 1.0:#00d8ff])
  cc_map = levels(src=ed, in_low=0.0, in_high=1.0, out_low=0.9, out_high=0.2)

  normal = height_to_normal(src=height, strength=3.5, kernel=sobel)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.1)
  curv = curvature(src=height, radius=0.01, intensity=1.5, mode=edge_wear)
  w_mask = weathering(kind=water, height=height, ao=ao, curv=curv, amount=0.3)

  c1 = color_ramp(src=height, stops=[0.0:#4a443e, 0.5:#7c7468, 1.0:#b2a898])
  c2 = color(#3e5266)
  albedo = blend(a=c1, b=c2, mask=w_mask, mode=mix, opacity=0.5)
  roughness = levels(src=iv, in_low=0.0, in_high=1.0, out_low=0.25, out_high=0.85)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    emissive: em_col
    clearcoat: cc_map
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse coverage graph");
    let maps_cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu eval");
    let audit_cpu = audit_pbr_maps(&maps_cpu);
    assert!(
        audit_cpu.passed,
        "cpu coverage failed audit: {:?}",
        audit_cpu.issues
    );

    if rugor::gpu::is_available() {
        let maps_gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu eval");
        let audit_gpu = audit_pbr_maps(&maps_gpu);
        assert!(
            audit_gpu.passed,
            "gpu coverage failed audit: {:?}",
            audit_gpu.issues
        );
    }
}

#[test]
fn test_cpu_gpu_parity() {
    let mae = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / a.len() as f32
    };
    let mae_col = |a: &[[f32; 4]], b: &[[f32; 4]]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                ((x[0] - y[0]).abs() + (x[1] - y[1]).abs() + (x[2] - y[2]).abs()) / 3.0
            })
            .sum::<f32>()
            / a.len() as f32
    };

    if !rugor::gpu::is_available() {
        // On headless Linux CI (no hardware Vulkan adapter), wgpu cleanly falls back to cpu-simd.
        // On macOS with GPU feature enabled outside headless CI, require Metal GPU availability.
        #[cfg(all(feature = "gpu", target_os = "macos"))]
        if std::env::var("CI").is_err() {
            panic!(
                "GPU feature enabled on macOS but Metal GPU initialization failed! backend={}",
                rugor::gpu::backend_label()
            );
        }
        eprintln!(
            "SKIP GPU parity: no hardware GPU adapter available (backend={}); verifying CPU fallback determinism.",
            rugor::gpu::backend_label()
        );
        let g = parse_rgm(find_preset("chipped_painted_metal").unwrap().dsl).unwrap();
        let r1 = evaluate(&g, Some(128), EvalBackend::Auto).unwrap();
        let r2 = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
        assert_eq!(mae(&r1.height.data, &r2.height.data), 0.0);
        assert_eq!(mae_col(&r1.albedo.data, &r2.albedo.data), 0.0);
        return;
    }

    for preset_id in [
        "weathered_brick",
        "rusty_steel",
        "carbon_fiber",
        "brushed_titanium",
        "lacquered_carbon_emissive",
        "chipped_painted_metal",
        "slate_flagstone_courtyard",
    ] {
        let g = parse_rgm(find_preset(preset_id).unwrap().dsl).unwrap();
        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();

        let h_mae = mae(&cpu.height.data, &gpu.height.data);
        let a_mae = mae_col(&cpu.albedo.data, &gpu.albedo.data);
        let n_mae = mae_col(&cpu.normal.data, &gpu.normal.data);
        let r_mae = mae(&cpu.roughness.data, &gpu.roughness.data);
        let ao_mae = mae(&cpu.ao.data, &gpu.ao.data);

        assert!(
            h_mae < 0.015 && a_mae < 0.015 && n_mae < 0.025 && r_mae < 0.015 && ao_mae < 0.02,
            "CPU/GPU parity drift on {preset_id}: h={h_mae:.4} a={a_mae:.4} n={n_mae:.4} r={r_mae:.4} ao={ao_mae:.4}"
        );
        if let (Some(ce), Some(ge)) = (&cpu.emissive, &gpu.emissive) {
            let e_mae = mae_col(&ce.data, &ge.data);
            assert!(e_mae < 0.015, "CPU/GPU emissive parity drift on {preset_id}: {e_mae:.4}");
        }
        if let (Some(cc), Some(gc)) = (&cpu.clearcoat, &gpu.clearcoat) {
            let c_mae = mae(&cc.data, &gc.data);
            assert!(c_mae < 0.015, "CPU/GPU clearcoat parity drift on {preset_id}: {c_mae:.4}");
        }
    }
}

#[test]
fn test_eval_autofix_repairs_broken_material_to_100() {
    // Intentionally physically broken material:
    // - pitch-black dielectric albedo (#030303)
    // - zero roughness (GGX division-by-zero fireflies!)
    // - broken non-unit / inverted-Z normal map (all #101010)
    // - crushed zero AO
    let broken_dsl = r#"material "broken_demo" {
  res: 128
  normal_format: opengl
  seed: 1

  h = fbm(mode=simplex, scale=6, octaves=4)
  bad_albedo = color(#030303)
  bad_normal = color(#101010)
  bad_rough = constant(0.0)
  bad_ao = constant(0.0)
  met = constant(0.0)

  output {
    albedo: bad_albedo
    normal: bad_normal
    roughness: bad_rough
    metallic: met
    height: h
    ao: bad_ao
  }
}
"#;
    let graph = parse_rgm(broken_dsl).unwrap();
    let maps_before = evaluate(&graph, Some(128), EvalBackend::Auto).unwrap();
    let before = audit_pbr_maps(&maps_before);
    assert!(!before.passed);
    assert!(before.score <= 35, "expected low broken score, got {}", before.score);

    let (fixed_graph, patches) = autofix_graph(&graph, &before);
    assert!(patches.len() >= 4, "expected >=4 autofix patches, got {:?}", patches);

    // Ensure repaired DSL still parses & stays compact
    let reparsed = parse_rgm(&fixed_graph.to_dsl()).unwrap();
    assert!(reparsed.estimated_tokens() < 400);

    let maps_after = evaluate(&reparsed, Some(128), EvalBackend::Auto).unwrap();
    let after = audit_pbr_maps(&maps_after);
    assert!(
        after.passed && after.score == 100,
        "autofix should achieve 100/100, got {}/100 issues={:?}",
        after.score,
        after.issues
    );
}

#[test]
fn test_export_png_exr_glb_and_preview() {
    let g = parse_rgm(find_preset("hex_gold_tiles").unwrap().dsl).unwrap();
    let maps = evaluate(&g, Some(128), EvalBackend::Auto).unwrap();

    let tmp_dir = std::env::temp_dir().join("rugor_test_export");
    let _ = fs::remove_dir_all(&tmp_dir);

    let opts = ExportOptions {
        png: true,
        exr: true,
        orm: true,
        pack: PackTarget::Unreal,
        glb: true,
        glb_max_res: 128,
        html: false,
        mtlx: false,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    let summary = export_pbr_maps(&maps, &tmp_dir, &opts).unwrap();
    assert!(summary.files.len() >= 15);

    // Verify PNG header on albedo & 16-bit height
    let alb_bytes = fs::read(tmp_dir.join("hex_gold_tiles_albedo.png")).unwrap();
    assert_eq!(&alb_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let hgt_bytes = fs::read(tmp_dir.join("hex_gold_tiles_height.png")).unwrap();
    assert_eq!(&hgt_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert_eq!(hgt_bytes[24], 16, "height PNG must be 16-bit");

    // Verify OpenEXR magic + version 2
    let exr_bytes = fs::read(tmp_dir.join("hex_gold_tiles_height.exr")).unwrap();
    assert_eq!(u32::from_le_bytes(exr_bytes[0..4].try_into().unwrap()), 20000630);
    assert_eq!(u32::from_le_bytes(exr_bytes[4..8].try_into().unwrap()), 2);

    // Verify Khronos glTF 2.0 .glb binary structure
    let glb_bytes = fs::read(tmp_dir.join("hex_gold_tiles_sphere.glb")).unwrap();
    assert_eq!(&glb_bytes[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(glb_bytes[4..8].try_into().unwrap()), 2);
    let total_len = u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total_len, glb_bytes.len());
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb_bytes[16..20], b"JSON");
    let gltf_json_str = std::str::from_utf8(&glb_bytes[20..20 + json_len]).unwrap();
    let gltf_doc = parse_json(gltf_json_str.trim()).unwrap();
    assert_eq!(
        gltf_doc.get("asset").unwrap().get("version").unwrap().as_str(),
        Some("2.0")
    );

    // Verify built-in PBR raytraced sphere + 2x2 tiled + 6-ch contact sheet
    let ball_png = render_material_ball_png(&maps, 128);
    assert_eq!(&ball_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let tiled_png = render_tiled_2x2_png(&maps, 128);
    assert_eq!(&tiled_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let contact_png = render_contact_sheet_png(&maps, 64);
    assert_eq!(&contact_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_mcp_slim_5_tools_end_to_end() {
    // 1. initialize
    let init_resp = handle_jsonrpc(&JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", JsonValue::i(1)),
        ("method", JsonValue::s("initialize")),
    ]))
    .unwrap();
    assert!(init_resp.get("result").is_some());

    // 2. tools/list -> assert exactly 5 slim tools
    let list_resp = handle_jsonrpc(&JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", JsonValue::i(2)),
        ("method", JsonValue::s("tools/list")),
    ]))
    .unwrap();
    let tools = list_resp
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(tools.len(), 5, "MCP must expose exactly 5 slim tools");

    // 3. rugor_describe
    let call = |id: i64, name: &str, args: JsonValue| -> JsonValue {
        let resp = handle_jsonrpc(&JsonValue::obj(vec![
            ("jsonrpc", JsonValue::s("2.0")),
            ("id", JsonValue::i(id)),
            ("method", JsonValue::s("tools/call")),
            (
                "params",
                JsonValue::obj(vec![("name", JsonValue::s(name)), ("arguments", args)]),
            ),
        ]))
        .unwrap();
        let res = resp.get("result").unwrap();
        assert_eq!(res.get("isError").unwrap().as_bool(), Some(false), "tool {name} errored: {}", res.to_json_pretty());
        let txt = res
            .get("content")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap();
        parse_json(txt).unwrap()
    };

    let desc = call(3, "rugor_describe", JsonValue::obj(vec![("preset", JsonValue::s("carbon_fiber"))]));
    assert!(desc.get("preset_dsl").unwrap().as_str().unwrap().contains("weave("));

    // 4. rugor_patch
    let patched = call(
        4,
        "rugor_patch",
        JsonValue::obj(vec![
            ("preset", JsonValue::s("weathered_brick")),
            (
                "patches",
                JsonValue::obj(vec![
                    ("bricks.damage", JsonValue::s("0.32")),
                    ("seed", JsonValue::i(99)),
                ]),
            ),
        ]),
    );
    assert!(patched.get("dsl").unwrap().as_str().unwrap().contains("seed: 99"));

    // 5. rugor_eval (autofix)
    let ev = call(
        5,
        "rugor_eval",
        JsonValue::obj(vec![
            ("preset", JsonValue::s("rusty_steel")),
            ("res", JsonValue::i(128)),
            ("autofix", JsonValue::b(true)),
        ]),
    );
    assert_eq!(ev.get("after").unwrap().get("passed").unwrap().as_bool(), Some(true));

    // 6. rugor_generate + 7. rugor_preview
    let tmp_dir = std::env::temp_dir().join("rugor_test_mcp");
    let _ = fs::remove_dir_all(&tmp_dir);
    let gen_res = call(
        6,
        "rugor_generate",
        JsonValue::obj(vec![
            ("preset", JsonValue::s("carbon_fiber")),
            ("res", JsonValue::i(128)),
            ("out_dir", JsonValue::s(tmp_dir.display().to_string())),
            ("glb", JsonValue::b(true)),
        ]),
    );
    assert!(gen_res.get("files").unwrap().as_array().unwrap().len() >= 8);

    let prev = call(
        7,
        "rugor_preview",
        JsonValue::obj(vec![
            ("preset", JsonValue::s("carbon_fiber")),
            ("res", JsonValue::i(128)),
            ("size", JsonValue::i(128)),
            ("out_dir", JsonValue::s(tmp_dir.display().to_string())),
        ]),
    );
    assert_eq!(prev.get("files").unwrap().as_array().unwrap().len(), 3);
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_seam_discontinuity_detected_and_cured() {
    // Construct a synthetic non-seamless buffer (linear ramp x/W with hard 1.0 -> 0.0 wrap jump!)
    let g = parse_rgm(find_preset("brushed_titanium").unwrap().dsl).unwrap();
    let mut maps = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let w = maps.width as usize;
    let h = maps.height_px as usize;
    for y in 0..h {
        for x in 0..w {
            let ramp = x as f32 / (w - 1) as f32;
            maps.roughness.data[y * w + x] = 0.1 + 0.85 * ramp;
        }
    }
    let bad = audit_pbr_maps(&maps);
    assert!(
        bad.issues.iter().any(|i| i.code == "SEAM_DISCONTINUITY" && i.channel == "roughness"),
        "audit MUST detect hard wrap seam on roughness, got {:?}",
        bad.issues
    );
    // Apply periodic seam_fix and verify boundary discontinuity is eliminated!
    let fixed_r = rugor::cpu::filters::seam_fix(&rugor::image::NodeBuf::Scalar(maps.roughness.clone()), 0.10);
    maps.roughness = fixed_r.as_scalar();
    let cured = audit_pbr_maps(&maps);
    assert!(
        !cured.issues.iter().any(|i| i.code == "SEAM_DISCONTINUITY"),
        "seam_fix must eliminate SEAM_DISCONTINUITY, got {:?}",
        cured.issues
    );
}

#[test]
fn test_non_square_trim_sheet_and_extended_pbr_pipeline() {
    let g = parse_rgm(find_preset("lacquered_carbon_emissive").unwrap().dsl).unwrap();
    let maps = evaluate_dims(&g, Some((256, 128)), EvalBackend::Auto).unwrap();
    assert_eq!((maps.width, maps.height_px), (256, 128));
    assert!(maps.emissive.is_some());
    assert!(maps.clearcoat.is_some());

    let report = audit_pbr_maps(&maps);
    assert!(
        report.passed && report.score == 100,
        "non-square extended preset audit failed: {}/100 {:?}",
        report.score,
        report.issues
    );

    if rugor::gpu::is_available() {
        let cpu = evaluate_dims(&g, Some((256, 128)), EvalBackend::Cpu).unwrap();
        let gpu = evaluate_dims(&g, Some((256, 128)), EvalBackend::Gpu).unwrap();
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        assert!(h_mae < 0.015, "non-square CPU/GPU height drift: {h_mae:.5}");
    }

    let tmp_dir = std::env::temp_dir().join("rugor_test_ext_trim");
    let _ = fs::remove_dir_all(&tmp_dir);
    let opts = ExportOptions {
        png: true,
        exr: true,
        orm: true,
        pack: PackTarget::Unreal,
        glb: true,
        glb_max_res: 256,
        html: false,
        mtlx: false,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    let summary = export_pbr_maps(&maps, &tmp_dir, &opts).unwrap();
    assert!(tmp_dir.join("lacquered_carbon_emissive_emissive.png").exists());
    assert!(tmp_dir.join("lacquered_carbon_emissive_clearcoat.png").exists());
    assert!(tmp_dir.join("lacquered_carbon_emissive_emissive.exr").exists());
    assert!(tmp_dir.join("lacquered_carbon_emissive_clearcoat.exr").exists());
    assert!(summary.files.len() >= 19);

    // Verify 4x2 extended contact sheet & raytraced clearcoat+emissive ball
    let sheet = render_contact_sheet_png(&maps, 64);
    assert_eq!(u32::from_be_bytes(sheet[16..20].try_into().unwrap()), 256); // 4 * 64
    assert_eq!(u32::from_be_bytes(sheet[20..24].try_into().unwrap()), 128); // 2 * 64
    let ball = render_material_ball_png(&maps, 128);
    assert_eq!(&ball[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_image_input_multi_engine_pack_and_html_inspector() {
    let tmp_dir = std::env::temp_dir().join("rugor_test_v110_features");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Create a seamless periodic 64x64 synthetic PNG height/color texture
    let (sw, sh) = (64u32, 64u32);
    let mut rgb = Vec::with_capacity((sw * sh * 3) as usize);
    for y in 0..sh {
        let vy = (y as f32 / sh as f32 * std::f32::consts::TAU).sin() * 0.5 + 0.5;
        for x in 0..sw {
            let ux = (x as f32 / sw as f32 * std::f32::consts::TAU).cos() * 0.5 + 0.5;
            let v = (0.35 + 0.45 * ux * vy).clamp(0.0, 1.0);
            rgb.push((v * 220.0) as u8);
            rgb.push((v * 180.0) as u8);
            rgb.push((v * 150.0) as u8);
        }
    }
    let img_path = tmp_dir.join("seed_pattern.png");
    fs::write(&img_path, rugor::export::png::encode_rgb8(sw, sh, &rgb)).unwrap();
    let dsl_path = img_path.to_string_lossy().replace('\\', "/");

    let dsl = format!(
        r#"material "img_pack_test" {{
  res: 128
  normal_format: directx
  seed: 5

  h = image_input(path="{dsl_path}", mode=luma, colorspace=linear)
  alb = image_input(path="{dsl_path}", mode=rgb)
  n = height_to_normal(src=h, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=h, radius=0.03, directions=8, steps=6)
  r = levels(src=h, in_low=0.0, in_high=1.0, out_low=0.25, out_high=0.75)
  m = constant(0.15)

  output {{
    albedo: alb
    normal: n
    roughness: r
    metallic: m
    height: h
    ao: ao
  }}
}}
"#
    );

    let g = parse_rgm(&dsl).expect("parse image_input graph");
    // Verify quoted path round-trip through to_dsl()
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip image_input DSL");
    let maps_cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu image_input eval");
    let audit = audit_pbr_maps(&maps_cpu);
    assert!(audit.passed, "image_input material audit failed: {:?}", audit.issues);

    if rugor::gpu::is_available() {
        let maps_gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu image_input eval");
        let h_mae = maps_cpu
            .height
            .data
            .iter()
            .zip(maps_gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / maps_cpu.height.data.len() as f32;
        assert!(h_mae < 0.005, "image_input CPU/GPU height mismatch: {h_mae:.5}");
    }

    // Export with PackTarget::All + HTML5 viewer
    let out_all = tmp_dir.join("out_all");
    let opts_all = ExportOptions {
        png: true,
        exr: false,
        orm: true,
        pack: PackTarget::All,
        glb: true,
        glb_max_res: 128,
        html: true,
        mtlx: false,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&maps_cpu, &out_all, &opts_all).unwrap();
    assert!(out_all.join("img_pack_test_orm.png").exists());
    let mask_bytes = fs::read(out_all.join("img_pack_test_maskmap.png")).unwrap();
    let mask_dec = rugor::export::png::decode_png(&mask_bytes).unwrap();
    assert_eq!(mask_dec.color_type, 6, "Unity MaskMap must be RGBA8");
    // Verify Unity MaskMap R=Metallic (~0.15) and A=Smoothness (1-Roughness)
    assert!((mask_dec.rgba[0][0] - 0.15).abs() < 0.02);
    let expected_smooth = 1.0 - maps_cpu.roughness.data[0];
    assert!((mask_dec.rgba[0][3] - expected_smooth).abs() < 0.02);

    let html_str = fs::read_to_string(out_all.join("img_pack_test_viewer.html")).unwrap();
    assert!(html_str.contains("<!DOCTYPE html>"));
    assert!(html_str.contains("data:image/png;base64,"));
    assert!(!html_str.contains("https://"));

    // Export with PackTarget::Godot -> ensures OpenGL normal_gl.png even from DirectX source
    let out_godot = tmp_dir.join("out_godot");
    let opts_godot = ExportOptions {
        png: true,
        exr: false,
        orm: true,
        pack: PackTarget::Godot,
        glb: false,
        glb_max_res: 128,
        html: false,
        mtlx: false,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&maps_cpu, &out_godot, &opts_godot).unwrap();
    assert!(out_godot.join("img_pack_test_orm.png").exists());
    assert!(out_godot.join("img_pack_test_normal_gl.png").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_bent_normal_multi_dir_warp_parity_and_mtlx_export() {
    let dsl = r#"material "vfx_bent_mtlx" {
  res: 128
  normal_format: opengl
  seed: 77

  base = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.06, bevel=0.08, rand_height=0.2)
  warp_n = fbm(mode=simplex, scale=6, octaves=4, gain=0.5)
  w_min = multi_dir_warp(src=base, warp_map=warp_n, intensity=0.025, directions=4, angle=15, mode=min)
  w_chain = multi_dir_warp(src=w_min, warp_map=warp_n, intensity=0.02, directions=4, mode=chain)
  height = blend(a=w_min, b=w_chain, mode=mix, opacity=0.45)
  normal = height_to_normal(src=height, strength=4.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=10, steps=6, strength=1.2)
  bn = height_to_bent_normal(src=height, radius=0.03, directions=10, steps=6, strength=1.3)
  albedo = color_ramp(src=height, stops=[0.0:#4d4640, 0.5:#7d6b5d, 1.0:#a89684])
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.85, out_high=0.45)
  metallic = constant(0.0)
  cc = constant(0.6)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    clearcoat: cc
    bent_normal: bn
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse vfx_bent_mtlx");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip bent_normal DSL");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval");
    assert!(cpu.bent_normal.is_some());
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "audit failed: {:?}", audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval");
        let mae_col = |a: &[[f32; 4]], b: &[[f32; 4]]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    ((x[0] - y[0]).abs() + (x[1] - y[1]).abs() + (x[2] - y[2]).abs()) / 3.0
                })
                .sum::<f32>()
                / a.len() as f32
        };
        let bn_mae = mae_col(
            &cpu.bent_normal.as_ref().unwrap().data,
            &gpu.bent_normal.as_ref().unwrap().data,
        );
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        assert!(h_mae < 0.015, "multi_dir_warp CPU/GPU height drift: {h_mae:.5}");
        assert!(bn_mae < 0.015, "bent_normal CPU/GPU drift: {bn_mae:.5}");
    }

    let tmp_dir = std::env::temp_dir().join("rugor_test_v120_mtlx");
    let _ = fs::remove_dir_all(&tmp_dir);
    let opts = ExportOptions {
        png: true,
        exr: true,
        orm: true,
        pack: PackTarget::Unreal,
        glb: false,
        glb_max_res: 128,
        html: false,
        mtlx: true,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&cpu, &tmp_dir, &opts).unwrap();
    assert!(tmp_dir.join("vfx_bent_mtlx_bent_normal.png").exists());
    assert!(tmp_dir.join("vfx_bent_mtlx_bent_normal.exr").exists());
    let mtlx_str = fs::read_to_string(tmp_dir.join("vfx_bent_mtlx.mtlx")).unwrap();
    assert!(mtlx_str.contains("<materialx version=\"1.38\">"));
    assert!(mtlx_str.contains("<open_pbr_surface "));
    assert!(mtlx_str.contains("vfx_bent_mtlx_bent_normal.png"));
    assert!(mtlx_str.contains("vfx_bent_mtlx_clearcoat.png"));
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_stochastic_tile_delight_gpu_parity_and_photo_to_pbr() {
    let tmp_dir = std::env::temp_dir().join("rugor_test_v130_photo");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Synthesize a deliberately NON-SEAMLESS brick/stone photograph with strong uneven directional lighting!
    let (sw, sh) = (128u32, 128u32);
    let mut rgb = Vec::with_capacity((sw * sh * 3) as usize);
    for y in 0..sh {
        for x in 0..sw {
            let u = x as f32 / sw as f32;
            let v = y as f32 / sh as f32;
            // Non-integer brick frequency (3.7 x 5.3) guarantees hard seam mismatch on source photo!
            let row = (v * 5.3).floor() as i32;
            let bx = (u * 3.7 + if row % 2 == 0 { 0.0 } else { 0.5 }).fract();
            let by = (v * 5.3).fract();
            let mortar = bx < 0.08 || by < 0.10;
            // Uneven diagonal cast shadow from top-left bright to bottom-right dark
            let lighting = 0.58 + 0.55 * (1.0 - 0.65 * u - 0.35 * v);
            let grain = ((x.wrapping_mul(37) ^ y.wrapping_mul(91)) & 31) as f32 / 255.0;
            let (r, g, b) = if mortar {
                (0.32, 0.30, 0.28)
            } else {
                (0.62 + grain, 0.34 + grain * 0.5, 0.24 + grain * 0.3)
            };
            rgb.push(((r * lighting).clamp(0.0, 1.0) * 255.0) as u8);
            rgb.push(((g * lighting).clamp(0.0, 1.0) * 255.0) as u8);
            rgb.push(((b * lighting).clamp(0.0, 1.0) * 255.0) as u8);
        }
    }
    let photo_path = tmp_dir.join("nonseamless_brick_photo.png");
    fs::write(&photo_path, rugor::export::png::encode_rgb8(sw, sh, &rgb)).unwrap();
    let photo_str = photo_path.to_string_lossy().to_string();

    let opts = rugor::photo::PhotoToPbrOptions {
        name: "brick_photo_pbr".to_string(),
        width: 128,
        height: 128,
        tile: true,
        ..Default::default()
    };

    let (graph, maps_cpu, audit_cpu) =
        rugor::photo::photo_to_pbr(&photo_str, &opts, EvalBackend::Cpu).expect("cpu photo_to_pbr");
    assert_eq!(
        audit_cpu.score, 100,
        "photo_to_pbr must achieve 100/100 PBR audit score, got {}/100: {:?}",
        audit_cpu.score, audit_cpu.issues
    );
    assert!(audit_cpu.passed);
    assert!(
        audit_cpu.seam_mse_max < 0.005,
        "stochastic_tile photo_to_pbr seam_mse_max too high: {:.6}",
        audit_cpu.seam_mse_max
    );
    assert!(maps_cpu.bent_normal.is_some());

    // Verify CPU <-> GPU parity on the full photo_to_pbr graph (stochastic_tile + delight + bent_normal)!
    if rugor::gpu::is_available() {
        let maps_gpu = evaluate(&graph, Some(128), EvalBackend::Gpu).expect("gpu photo_to_pbr");
        let audit_gpu = audit_pbr_maps(&maps_gpu);
        assert_eq!(
            audit_gpu.score, 100,
            "GPU photo_to_pbr audit score must be 100/100, got {:?}",
            audit_gpu.issues
        );
        let alb_mae = maps_cpu
            .albedo
            .data
            .iter()
            .zip(maps_gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / maps_cpu.albedo.data.len() as f32;
        let h_mae = maps_cpu
            .height
            .data
            .iter()
            .zip(maps_gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / maps_cpu.height.data.len() as f32;
        assert!(alb_mae < 0.015, "stochastic_tile+delight CPU/GPU albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "stochastic_tile+delight CPU/GPU height drift: {h_mae:.5}");
    }

    // Export full PBR + GLB + MaterialX + HTML5 inspector
    let out_dir = tmp_dir.join("out");
    let exp_opts = ExportOptions {
        png: true,
        exr: false,
        orm: true,
        pack: PackTarget::Unreal,
        glb: true,
        glb_max_res: 128,
        html: true,
        mtlx: true,
        usd: false,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&maps_cpu, &out_dir, &exp_opts).unwrap();
    assert!(out_dir.join("brick_photo_pbr_sphere.glb").exists());
    assert!(out_dir.join("brick_photo_pbr.mtlx").exists());
    assert!(out_dir.join("brick_photo_pbr_viewer.html").exists());
    assert!(out_dir.join("brick_photo_pbr_bent_normal.png").exists());

    // Also test MCP rugor_generate with image_path!
    let mcp_out = tmp_dir.join("mcp_out");
    let mcp_resp = handle_jsonrpc(&JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", JsonValue::i(99)),
        ("method", JsonValue::s("tools/call")),
        (
            "params",
            JsonValue::obj(vec![
                ("name", JsonValue::s("rugor_generate")),
                (
                    "arguments",
                    JsonValue::obj(vec![
                        ("image_path", JsonValue::s(&photo_str)),
                        ("res", JsonValue::i(128)),
                        ("out_dir", JsonValue::s(mcp_out.display().to_string())),
                        ("mtlx", JsonValue::b(true)),
                        ("html", JsonValue::b(true)),
                    ]),
                ),
            ]),
        ),
    ]))
    .unwrap();
    let mcp_payload = mcp_resp
        .get("result")
        .unwrap()
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap();
    let mcp_res = parse_json(mcp_payload).unwrap();
    assert_eq!(
        mcp_res.get("audit").unwrap().get("score").unwrap().as_u64(),
        Some(100)
    );
    assert!(mcp_out.join("nonseamless_brick_photo.mtlx").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_spline_stroke_anisotropy_parity_and_usd_export() {
    let dsl = r#"material "welded_brushed_panel" {
  res: 128
  normal_format: opengl
  seed: 314

  brush = aniso_scratch(mode=linear, scale=48, angle=0, density=0.85, depth=0.3)
  weld = spline_stroke(points=[0.0:0.5, 0.33:0.74, 0.67:0.26, 1.0:0.5], width=0.055, softness=0.015, repeat=2, closed=0, mode=bezier)
  trace = spline_stroke(points=[0.2:0.2, 0.8:0.2, 0.8:0.8, 0.2:0.8], width=0.03, softness=0.008, repeat=1, closed=1, mode=polyline)
  seams = blend(a=weld, b=trace, mode=max, opacity=0.7)
  height = blend(a=brush, b=seams, mode=add, opacity=0.45)
  normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.0)
  albedo = color_ramp(src=height, stops=[0.0:#9a9ea4, 0.6:#bec3ca, 1.0:#dde1e6])
  roughness = levels(src=seams, in_low=0.0, in_high=1.0, out_low=0.22, out_high=0.48)
  metallic = constant(0.95)
  aniso = levels(src=seams, in_low=0.0, in_high=1.0, out_low=0.85, out_high=0.15)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    anisotropy: aniso
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse spline_stroke + anisotropy graph");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip spline_stroke + anisotropy DSL");
    assert_eq!(g_rt.output.anisotropy.as_deref(), Some("aniso"));

    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval");
    assert!(cpu.anisotropy.is_some());
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "spline_stroke + anisotropy audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let an_mae = cpu
            .anisotropy
            .as_ref()
            .unwrap()
            .data
            .iter()
            .zip(gpu.anisotropy.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.anisotropy.as_ref().unwrap().data.len() as f32;
        assert!(h_mae < 0.015, "spline_stroke CPU/GPU height drift: {h_mae:.5}");
        assert!(an_mae < 0.015, "anisotropy CPU/GPU drift: {an_mae:.5}");
    }

    // Verify anisotropic GGX raytracer renders cleanly
    let ball = render_material_ball_png(&cpu, 128);
    assert_eq!(&ball[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // Export PNG + EXR + MaterialX + OpenUSD (.usda)
    let tmp_dir = std::env::temp_dir().join("rugor_test_v140_usd");
    let _ = fs::remove_dir_all(&tmp_dir);
    let opts = ExportOptions {
        png: true,
        exr: true,
        orm: true,
        pack: PackTarget::Unreal,
        glb: false,
        glb_max_res: 128,
        html: false,
        mtlx: true,
        usd: true,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&cpu, &tmp_dir, &opts).unwrap();
    assert!(tmp_dir.join("welded_brushed_panel_anisotropy.png").exists());
    assert!(tmp_dir.join("welded_brushed_panel_anisotropy.exr").exists());
    let usda = fs::read_to_string(tmp_dir.join("welded_brushed_panel.usda")).unwrap();
    assert!(usda.starts_with("#usda 1.0\n"));
    assert!(usda.contains("UsdPreviewSurface"));
    assert!(usda.contains("def Mesh \"ShaderBall\""));
    assert!(usda.contains("@./welded_brushed_panel_anisotropy.png@"));
    let mtlx = fs::read_to_string(tmp_dir.join("welded_brushed_panel.mtlx")).unwrap();
    assert!(mtlx.contains("specular_roughness_anisotropy"));

    // Verify MCP rugor_generate with usd: true
    let mcp_out = tmp_dir.join("mcp_usd");
    let mcp_resp = handle_jsonrpc(&JsonValue::obj(vec![
        ("jsonrpc", JsonValue::s("2.0")),
        ("id", JsonValue::i(140)),
        ("method", JsonValue::s("tools/call")),
        (
            "params",
            JsonValue::obj(vec![
                ("name", JsonValue::s("rugor_generate")),
                (
                    "arguments",
                    JsonValue::obj(vec![
                        ("dsl", JsonValue::s(dsl)),
                        ("res", JsonValue::i(128)),
                        ("out_dir", JsonValue::s(mcp_out.display().to_string())),
                        ("usd", JsonValue::b(true)),
                    ]),
                ),
            ]),
        ),
    ]))
    .unwrap();
    let mcp_txt = mcp_resp
        .get("result")
        .unwrap()
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap();
    let mcp_res = parse_json(mcp_txt).unwrap();
    assert_eq!(mcp_res.get("has_anisotropy").unwrap().as_bool(), Some(true));
    assert!(mcp_out.join("welded_brushed_panel.usda").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_height_to_thickness_subsurface_and_cli_inspect() {
    let dsl = r#"material "carved_jade_sss" {
  res: 128
  normal_format: opengl
  seed: 88

  cells = voronoi(scale=5, jitter=0.85, mode=f2_f1)
  veins = fbm(mode=simplex, scale=6, octaves=4, gain=0.55)
  height = blend(a=cells, b=veins, mode=mix, opacity=0.35)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.035, directions=10, steps=6, strength=1.1)
  sss = height_to_thickness(src=height, radius=0.05, directions=10, steps=6, strength=1.4, invert=1)
  albedo = color_ramp(src=height, stops=[0.0:#2c5e4b, 0.5:#4c8c6e, 1.0:#8cc4a2])
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.28, out_high=0.14)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    subsurface: sss
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse carved_jade_sss");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip subsurface DSL");
    assert_eq!(g_rt.output.subsurface.as_deref(), Some("sss"));

    let stats = g_rt.inspect_stats(Some((2048, 2048))).expect("inspect_stats");
    assert_eq!(stats.total_nodes, 9);
    assert_eq!(stats.live_nodes, 9);
    assert!(stats.dag_depth >= 3);
    assert_eq!(stats.channels.len(), 7);
    assert!(stats.channels.iter().any(|c| c == "subsurface"));
    assert!(stats.est_gpu_mem_mb > 10.0 && stats.est_cpu_mem_mb > stats.est_gpu_mem_mb);

    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu sss eval");
    assert!(cpu.subsurface.is_some());
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "subsurface jade audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu sss eval");
        let sss_mae = cpu
            .subsurface
            .as_ref()
            .unwrap()
            .data
            .iter()
            .zip(gpu.subsurface.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.subsurface.as_ref().unwrap().data.len() as f32;
        assert!(sss_mae < 0.015, "height_to_thickness CPU/GPU drift: {sss_mae:.5}");
    }

    // Raytraced SSS material ball PNG renders cleanly
    let ball = render_material_ball_png(&cpu, 128);
    assert_eq!(&ball[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // Export PNG + EXR + MaterialX + OpenUSD
    let tmp_dir = std::env::temp_dir().join("rugor_test_v141_sss");
    let _ = fs::remove_dir_all(&tmp_dir);
    let opts = ExportOptions {
        png: true,
        exr: true,
        orm: true,
        pack: PackTarget::Unreal,
        glb: false,
        glb_max_res: 128,
        html: false,
        mtlx: true,
        usd: true,
        normal_16bit: false,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&cpu, &tmp_dir, &opts).unwrap();
    assert!(tmp_dir.join("carved_jade_sss_subsurface.png").exists());
    assert!(tmp_dir.join("carved_jade_sss_subsurface.exr").exists());
    let mtlx = fs::read_to_string(tmp_dir.join("carved_jade_sss.mtlx")).unwrap();
    assert!(mtlx.contains("subsurface_weight"));
    let usda = fs::read_to_string(tmp_dir.join("carved_jade_sss.usda")).unwrap();
    assert!(usda.contains("@./carved_jade_sss_subsurface.png@"));

    // Verify `rugor inspect` CLI binary on a real .rgm file (--json & human text)
    let rgm_path = tmp_dir.join("jade.rgm");
    fs::write(&rgm_path, dsl).unwrap();
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out_json = std::process::Command::new(bin)
        .args(["inspect", rgm_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rugor inspect --json");
    assert!(out_json.status.success(), "rugor inspect failed: {:?}", out_json.stderr);
    let parsed = parse_json(std::str::from_utf8(&out_json.stdout).unwrap()).unwrap();
    assert_eq!(parsed.get("material").unwrap().as_str(), Some("carved_jade_sss"));
    assert_eq!(parsed.get("total_nodes").unwrap().as_u64(), Some(9));
    assert!(parsed.get("dag_depth").unwrap().as_u64().unwrap() >= 3);
    assert!(parsed.get("op_histogram").unwrap().get("height_to_thickness").is_some());

    let out_txt = std::process::Command::new(bin)
        .args(["inspect", "--preset", "weathered_brick"])
        .output()
        .expect("run rugor inspect --preset");
    assert!(out_txt.status.success());
    let txt_str = std::str::from_utf8(&out_txt.stdout).unwrap();
    assert!(txt_str.contains("DAG Depth:"));
    assert!(txt_str.contains("Op Histogram:"));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_normal_blend_rnm_16bit_normal_and_variants_cli() {
    let dsl = r#"material "rnm_detail_panel" {
  res: 128
  normal_format: opengl
  seed: 55

  macro_h = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.05, bevel=0.08, rand_height=0.25)
  micro_h = fbm(mode=simplex, scale=18, octaves=4, gain=0.55)
  n_macro = height_to_normal(src=macro_h, strength=4.5, kernel=scharr)
  n_micro = height_to_normal(src=micro_h, strength=2.2, kernel=scharr)
  n_rnm = normal_blend(base=n_macro, detail=n_micro, strength=0.85, mode=rnm)
  n_udn = normal_blend(base=n_macro, detail=n_micro, strength=0.85, mode=udn)
  n_wo = normal_blend(base=n_macro, detail=n_micro, strength=0.85, mode=whiteout)
  normal = normal_blend(base=n_rnm, detail=n_wo, strength=0.2, mode=rnm)
  ao = height_to_ao(src=macro_h, radius=0.03, directions=8, steps=6, strength=1.1)
  albedo = color_ramp(src=macro_h, stops=[0.0:#504842, 0.5:#7d7167, 1.0:#a6988c])
  roughness = levels(src=micro_h, in_low=0.0, in_high=1.0, out_low=0.35, out_high=0.72)
  metallic = constant(0.0)
  height = blend(a=macro_h, b=micro_h, mode=add, opacity=0.12)
  bn = normal_blend(base=n_udn, detail=n_micro, strength=0.3, mode=rnm)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    bent_normal: bn
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse rnm_detail_panel");
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu rnm eval");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "RNM normal_blend audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );
    assert!(
        audit.normal_len_max_err < 0.002,
        "RNM normal unit length error too large: {}",
        audit.normal_len_max_err
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu rnm eval");
        let n_mae = cpu
            .normal
            .data
            .iter()
            .zip(gpu.normal.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.normal.data.len() as f32;
        assert!(n_mae < 0.015, "normal_blend RNM CPU/GPU drift: {n_mae:.5}");
    }

    // Export 16-bit tangent-space normal PNG and verify bit depth & < 1e-4 roundtrip quantization
    let tmp_dir = std::env::temp_dir().join("rugor_test_v142_rnm");
    let _ = fs::remove_dir_all(&tmp_dir);
    let opts = ExportOptions {
        png: true,
        exr: false,
        orm: false,
        pack: PackTarget::Unreal,
        glb: false,
        glb_max_res: 128,
        html: false,
        mtlx: false,
        usd: false,
        normal_16bit: true,
        normal_format: None,
        mipmaps: false,
        tile_check: false,
        contact_sheet: false,
        ..Default::default()
    };
    export_pbr_maps(&cpu, &tmp_dir, &opts).unwrap();
    let n16_bytes = fs::read(tmp_dir.join("rnm_detail_panel_normal.png")).unwrap();
    let n16_dec = rugor::export::png::decode_png(&n16_bytes).unwrap();
    assert_eq!(n16_dec.bit_depth, 16, "normal PNG must be 16-bit when normal_16bit=true");
    assert_eq!(n16_dec.color_type, 2, "normal PNG must be RGB");
    let max_q_err = cpu
        .normal
        .data
        .iter()
        .zip(n16_dec.rgba.iter())
        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
        .fold(0.0f32, f32::max);
    assert!(max_q_err < 1e-4, "16-bit normal quantization error too high: {max_q_err:.6}");

    // Test CLI `--variants 2 --normal-16bit` batch synthesis + batch_manifest.json
    let batch_dir = tmp_dir.join("batch");
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .args([
            "generate",
            "--preset",
            "brushed_titanium",
            "-r",
            "64",
            "--variants",
            "2",
            "--normal-16bit",
            "--no-glb",
            "-o",
            batch_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor generate --variants 2");
    assert!(out.status.success(), "rugor --variants failed: {:?}", out.stderr);
    let bm_str = fs::read_to_string(batch_dir.join("batch_manifest.json")).unwrap();
    let bm = parse_json(&bm_str).unwrap();
    assert_eq!(bm.get("variant_count").unwrap().as_u64(), Some(2));
    assert_eq!(bm.get("variants").unwrap().as_array().unwrap().len(), 2);
    let v0_nrm = fs::read(batch_dir.join("variant_0/brushed_titanium_normal.png")).unwrap();
    let v1_nrm = fs::read(batch_dir.join("variant_1/brushed_titanium_normal.png")).unwrap();
    assert_eq!(v0_nrm[24], 16);
    assert_eq!(v1_nrm[24], 16);
    assert_ne!(v0_nrm, v1_nrm, "variant_0 and variant_1 must differ by seed");

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hsl_adjust_cpu_gpu_parity() {
    let dsl = r#"material "hsl_graded_brick" {
  res: 128
  normal_format: opengl
  seed: 19

  h = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.05, bevel=0.06, rand_height=0.2)
  raw_col = color_ramp(src=h, stops=[0.0:#55382c, 0.5:#944632, 1.0:#c86442])
  albedo = hsl_adjust(src=raw_col, hue=145, sat=0.85, light=0.04, contrast=1.12, exposure=0.1)
  normal = height_to_normal(src=h, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=h, radius=0.03, directions=8, steps=6, strength=1.0)
  roughness = levels(src=h, in_low=0.0, in_high=1.0, out_low=0.82, out_high=0.42)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: h
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse hsl_graded_brick");
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu hsl eval");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "hsl_adjust material audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );
    // Warm brick hue shifted +145 deg -> green/teal dominates red channel!
    let mean_r: f32 = cpu.albedo.data.iter().map(|p| p[0]).sum::<f32>() / cpu.albedo.data.len() as f32;
    let mean_g: f32 = cpu.albedo.data.iter().map(|p| p[1]).sum::<f32>() / cpu.albedo.data.len() as f32;
    assert!(mean_g > mean_r + 0.05, "hue +145 shift should make green exceed red: r={mean_r:.4}, g={mean_g:.4}");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu hsl eval");
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(alb_mae < 0.015, "hsl_adjust CPU/GPU albedo drift: {alb_mae:.5}");
    }
}

#[test]
fn test_morphology_gpu_parity_and_cli_diff() {
    let dsl_v1 = r#"material "morph_ceramic" {
  res: 128
  normal_format: opengl
  seed: 31

  tiles = tile_gen(pattern=hex, tiles_x=4, tiles_y=6, mortar=0.06, bevel=0.04, rand_height=0.15)
  dil = morphology(src=tiles, mode=dilate, radius=2, kernel=disk)
  ero = morphology(src=tiles, mode=erode, radius=2, kernel=box)
  opn = morphology(src=tiles, mode=open, radius=1, kernel=disk)
  cls = morphology(src=tiles, mode=close, radius=1, kernel=box)
  h_a = blend(a=dil, b=ero, mode=mix, opacity=0.45)
  h_b = blend(a=opn, b=cls, mode=mix, opacity=0.5)
  height = blend(a=h_a, b=h_b, mode=mix, opacity=0.5)
  normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.1)
  raw_alb = color_ramp(src=height, stops=[0.0:#4c565e, 0.5:#768894, 1.0:#a6bac6])
  albedo = morphology(src=raw_alb, mode=open, radius=1, kernel=disk)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.68, out_high=0.28)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g1 = parse_rgm(dsl_v1).expect("parse morph_ceramic");
    let cpu = evaluate(&g1, Some(128), EvalBackend::Cpu).expect("cpu morph eval");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "morphology material audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g1, Some(128), EvalBackend::Gpu).expect("gpu morph eval");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "morphology scalar CPU/GPU drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "morphology color CPU/GPU drift: {alb_mae:.5}");
    }

    // Create modified v2 graph and test `rugor diff <v1> <v2> --res 64 --json`
    let mut g2 = g1.clone();
    g2.apply_patch("seed", "99").unwrap();
    g2.apply_patch("dil.radius", "4").unwrap();
    let tmp_dir = std::env::temp_dir().join("rugor_test_v144_diff");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let p1 = tmp_dir.join("v1.rgm");
    let p2 = tmp_dir.join("v2.rgm");
    fs::write(&p1, g1.to_dsl()).unwrap();
    fs::write(&p2, g2.to_dsl()).unwrap();

    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .args([
            "diff",
            p1.to_str().unwrap(),
            p2.to_str().unwrap(),
            "--res",
            "64",
            "--json",
        ])
        .output()
        .expect("run rugor diff --json");
    assert!(out.status.success(), "rugor diff failed: {:?}", out.stderr);
    let parsed = parse_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    assert_eq!(parsed.get("modified_nodes").unwrap().as_array().unwrap().len(), 1);
    let vis = parsed.get("visual").unwrap();
    assert_eq!(vis.get("old_score").unwrap().as_u64(), Some(100));
    assert_eq!(vis.get("new_score").unwrap().as_u64(), Some(100));
    let chs = vis.get("channels").unwrap().as_array().unwrap();
    assert_eq!(chs.len(), 6);
    let h_ch = chs.iter().find(|c| c.get("channel").unwrap().as_str() == Some("height")).unwrap();
    assert!(h_ch.get("mae").unwrap().as_f64().unwrap() > 0.001, "radius change should alter height");
    assert!(h_ch.get("psnr_db").unwrap().as_f64().unwrap() < 90.0);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_dir_blur_and_reaction_diffusion_gpu_parity() {
    let dsl = r#"material "damascus_coral_pbr" {
  res: 128
  normal_format: opengl
  seed: 73

  rd = reaction_diffusion(feed=0.037, kill=0.060, iters=180, scale=4)
  streaks = dir_blur(src=rd, angle=25, length=0.05, samples=16, kernel=gaussian)
  height = blend(a=rd, b=streaks, mode=mix, opacity=0.35)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.1)
  raw_alb = color_ramp(src=height, stops=[0.0:#b4bac2, 0.5:#cdd3da, 1.0:#e4e9ee])
  albedo = dir_blur(src=raw_alb, angle=25, length=0.03, samples=11, kernel=box)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.55, out_high=0.22)
  metallic = constant(0.85)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse damascus_coral_pbr");
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu rd+dir_blur eval");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "damascus_coral_pbr audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );
    let (_, _, _, h_std) = cpu.height.min_max_mean_std();
    assert!(h_std > 0.12, "RD + dir_blur must produce rich Turing height contrast, std={h_std}");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu rd+dir_blur eval");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "reaction_diffusion+dir_blur CPU/GPU height drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "dir_blur color CPU/GPU albedo drift: {alb_mae:.5}");
    }
}

#[test]
fn test_wasm_api_in_memory_and_damascus_preset_cpu_gpu_parity() {
    let preset = find_preset("damascus_forged_steel").expect("damascus_forged_steel preset");
    let g = parse_rgm(preset.dsl).expect("parse damascus_forged_steel");
    assert!(
        g.estimated_tokens() < 650,
        "damascus_forged_steel exceeded 650 token budget: {}",
        g.estimated_tokens()
    );

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu damascus eval");
    assert!(cpu.anisotropy.is_some());
    assert!(cpu.clearcoat.is_some());
    let audit_cpu = audit_pbr_maps(&cpu);
    assert!(
        audit_cpu.passed && audit_cpu.score == 100,
        "damascus_forged_steel CPU audit failed: {}/100 {:?}",
        audit_cpu.score,
        audit_cpu.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu damascus eval");
        let audit_gpu = audit_pbr_maps(&gpu);
        assert!(
            audit_gpu.passed && audit_gpu.score == 100,
            "damascus_forged_steel GPU audit failed: {}/100 {:?}",
            audit_gpu.score,
            audit_gpu.issues
        );
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        assert!(h_mae < 0.015, "damascus_forged_steel CPU/GPU height drift: {h_mae:.5}");
    }

    // Exercise pure in-memory wasm_api on damascus_forged_steel
    let synth = parse_json(&rugor::wasm_api::synthesize_and_audit_json(preset.dsl, 128).unwrap()).unwrap();
    assert_eq!(synth.get("has_anisotropy").unwrap().as_bool(), Some(true));
    assert_eq!(synth.get("has_clearcoat").unwrap().as_bool(), Some(true));
    assert_eq!(synth.get("audit").unwrap().get("score").unwrap().as_u64(), Some(100));

    let glb_bytes = rugor::wasm_api::export_glb_bytes(preset.dsl, 128, 128).unwrap();
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let png_bytes = rugor::wasm_api::render_preview_png_bytes(preset.dsl, 128, 128).unwrap();
    assert_eq!(&png_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
}

#[test]
fn test_gradient_dynamic_and_quantize_cpu_gpu_parity() {
    let dsl = r#"material "terraced_patina_50ops" {
  res: 128
  normal_format: opengl
  seed: 505

  base_n = fbm(mode=simplex, scale=4, octaves=4, gain=0.55)
  terraced = quantize(src=base_n, steps=6, dither=0.0, softness=0.45)
  dithered = quantize(src=base_n, steps=5, dither=0.6, softness=0.0)
  height = blend(a=terraced, b=dithered, mode=mix, opacity=0.25)

  // 2D procedural patina palette driven by gradient_dynamic (both u and v axis!)
  pal_driver = gradient(mode=linear, scale=1)
  pal_raw = color_ramp(src=pal_driver, stops=[0.0:#3b5249, 0.5:#588172, 1.0:#b38452])
  pal_2d = dir_warp(src=pal_raw, warp_map=base_n, intensity=0.04, angle=30)
  col_u = gradient_dynamic(src=terraced, gradient=pal_2d, axis=u, v_pos=0.35)
  col_v = gradient_dynamic(src=terraced, gradient=pal_2d, axis=v, v_pos=0.65)
  col_mix = blend(a=col_u, b=col_v, mode=mix, opacity=0.35)
  albedo = quantize(src=col_mix, steps=12, dither=0.5, softness=0.2)

  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.1)
  roughness = levels(src=terraced, in_low=0.0, in_high=1.0, out_low=0.78, out_high=0.36)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse terraced_patina_50ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 50ops DSL");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 50ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "terraced_patina_50ops audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 50ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "quantize CPU/GPU height drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "gradient_dynamic+quantize CPU/GPU albedo drift: {alb_mae:.5}");
    }
}

#[test]
fn test_cracks_and_curvature_ms_cpu_gpu_parity() {
    let dsl = r#"material "cracked_terracotta_52ops" {
  res: 128
  normal_format: opengl
  seed: 808

  clay = fbm(mode=simplex, scale=5, octaves=4, gain=0.55)
  frac = cracks(scale=6, width=0.055, warp=0.18, octaves=2, taper=0.55)
  height = blend(a=clay, b=frac, mode=sub, opacity=0.65)

  // Multi-scale curvature: convex edge highlights + concave crevice grime
  wear = curvature_ms(src=height, radius=0.015, strength=1.8, mode=convex)
  grime = curvature_ms(src=height, radius=0.015, strength=1.8, mode=concave)
  curv_both = curvature_ms(src=height, radius=0.015, strength=1.5, mode=both)

  clay_col = color_ramp(src=clay, stops=[0.0:#6b4a3a, 0.5:#94684f, 1.0:#b88a6d])
  edge_tint = color(#cfb095)
  crevice_col = color(#3d2b22)
  col1 = blend(a=clay_col, b=edge_tint, mask=wear, mode=mix, opacity=0.45)
  albedo = blend(a=col1, b=crevice_col, mask=grime, mode=mix, opacity=0.6)

  normal = height_to_normal(src=height, strength=4.2, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.2)
  roughness = levels(src=curv_both, in_low=0.0, in_high=1.0, out_low=0.88, out_high=0.48)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse cracked_terracotta_52ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 52ops DSL");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 52ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "cracked_terracotta_52ops audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );
    let (_, _, _, h_std) = cpu.height.min_max_mean_std();
    assert!(h_std > 0.10, "cracks height contrast too flat: std={h_std}");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 52ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        let rgh_mae = cpu
            .roughness
            .data
            .iter()
            .zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.roughness.data.len() as f32;
        assert!(h_mae < 0.015, "cracks CPU/GPU height drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "cracks+curvature_ms CPU/GPU albedo drift: {alb_mae:.5}");
        assert!(rgh_mae < 0.015, "curvature_ms CPU/GPU roughness drift: {rgh_mae:.5}");
    }
}

#[test]
fn test_kuwahara_and_kintsugi_preset_cpu_gpu_parity() {
    let preset = find_preset("kintsugi_cracked_porcelain").expect("kintsugi_cracked_porcelain preset");
    let g = parse_rgm(preset.dsl).expect("parse kintsugi_cracked_porcelain");
    assert!(
        g.estimated_tokens() < 650,
        "kintsugi_cracked_porcelain exceeded 650 token budget: {}",
        g.estimated_tokens()
    );

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu kintsugi eval");
    assert!(cpu.clearcoat.is_some());
    assert!(cpu.subsurface.is_some());
    let audit_cpu = audit_pbr_maps(&cpu);
    assert!(
        audit_cpu.passed && audit_cpu.score == 100,
        "kintsugi_cracked_porcelain CPU audit failed: {}/100 {:?}",
        audit_cpu.score,
        audit_cpu.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu kintsugi eval");
        let audit_gpu = audit_pbr_maps(&gpu);
        assert!(
            audit_gpu.passed && audit_gpu.score == 100,
            "kintsugi_cracked_porcelain GPU audit failed: {}/100 {:?}",
            audit_gpu.score,
            audit_gpu.issues
        );
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let sss_mae = cpu
            .subsurface
            .as_ref()
            .unwrap()
            .data
            .iter()
            .zip(gpu.subsurface.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        assert!(alb_mae < 0.015, "kintsugi kuwahara CPU/GPU albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "kintsugi cracks CPU/GPU height drift: {h_mae:.5}");
        assert!(sss_mae < 0.015, "kintsugi subsurface CPU/GPU drift: {sss_mae:.5}");
    }

    // Also verify scalar kuwahara parity directly
    let scalar_dsl = r#"material "kuwahara_scalar_test" {
  res: 128
  normal_format: opengl
  seed: 33
  n = fbm(mode=simplex, scale=5, octaves=4, gain=0.55)
  k = kuwahara(src=n, radius=3)
  nrm = height_to_normal(src=k, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=k, radius=0.03, directions=8, steps=6, strength=1.0)
  alb = color_ramp(src=k, stops=[0.0:#4a5a64, 1.0:#a2b6c2])
  rgh = levels(src=k, in_low=0.0, in_high=1.0, out_low=0.75, out_high=0.35)
  met = constant(0.0)
  output { albedo: alb  normal: nrm  roughness: rgh  metallic: met  height: k  ao: ao }
}
"#;
    let gs = parse_rgm(scalar_dsl).unwrap();
    let cs = evaluate(&gs, Some(128), EvalBackend::Cpu).unwrap();
    assert_eq!(audit_pbr_maps(&cs).score, 100);
    if rugor::gpu::is_available() {
        let gpus = evaluate(&gs, Some(128), EvalBackend::Gpu).unwrap();
        let k_mae = cs
            .height
            .data
            .iter()
            .zip(gpus.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cs.height.data.len() as f32;
        assert!(k_mae < 0.015, "scalar kuwahara CPU/GPU drift: {k_mae:.5}");
    }
}

#[test]
fn test_wood_grain_and_fabric_weave_cpu_gpu_parity() {
    let wood_dsl = r#"material "walnut_annual_rings_55ops" {
  res: 128
  normal_format: opengl
  seed: 404

  grain = wood_grain(rings=12, distortion=0.38, knots=3, fiber_scale=30)
  albedo = color_ramp(src=grain, stops=[0.0:#3c2516, 0.45:#6e462b, 0.8:#986742, 1.0:#b6855c])
  normal = height_to_normal(src=grain, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=grain, radius=0.025, directions=8, steps=6, strength=1.05)
  roughness = levels(src=grain, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.32)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: grain
    ao: ao
  }
}
"#;

    let fabric_dsl = r#"material "indigo_denim_twill31_55ops" {
  res: 128
  normal_format: opengl
  seed: 505

  h_denim = fabric_weave(pattern=twill_3_1, warp_count=20, weft_count=20, thread_width=0.86, crimp=0.72, twist=0.22, gap=0.04, out=height)
  warp_m = fabric_weave(pattern=twill_3_1, warp_count=20, weft_count=20, thread_width=0.86, crimp=0.72, twist=0.22, gap=0.04, out=warp_mask)
  crev = fabric_weave(pattern=twill_3_1, warp_count=20, weft_count=20, thread_width=0.86, crimp=0.72, twist=0.22, gap=0.04, out=crevice)
  sub_w = weave(pattern=basket, warp_count=12, weft_count=12, thread_width=0.82, crimp=0.6)
  height = blend(a=h_denim, b=sub_w, mode=mix, opacity=0.12)

  indigo = color(#3b5074)
  ecru = color(#c6bfa8)
  albedo = blend(a=ecru, b=indigo, mask=warp_m, mode=mix, opacity=0.92)
  normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
  ao = levels(src=crev, in_low=0.0, in_high=1.0, out_low=1.0, out_high=0.35)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.92, out_high=0.64)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    for (label, dsl) in [("wood_grain", wood_dsl), ("fabric_weave", fabric_dsl)] {
        let g = parse_rgm(dsl).expect(label);
        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu eval");
        let audit_cpu = audit_pbr_maps(&cpu);
        assert!(
            audit_cpu.passed && audit_cpu.score == 100,
            "{label} CPU audit failed: {}/100 {:?}",
            audit_cpu.score,
            audit_cpu.issues
        );
        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu eval");
            let h_mae = cpu
                .height
                .data
                .iter()
                .zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu.height.data.len() as f32;
            let alb_mae = cpu
                .albedo
                .data
                .iter()
                .zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>()
                / cpu.albedo.data.len() as f32;
            assert!(h_mae < 0.015, "{label} CPU/GPU height drift: {h_mae:.5}");
            assert!(alb_mae < 0.015, "{label} CPU/GPU albedo drift: {alb_mae:.5}");
        } else {
            // Headless CI graceful CPU determinism fallback verification
            let cpu2 = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu determin");
            assert_eq!(cpu.height.data, cpu2.height.data);
        }
    }
}

#[test]
fn test_cli_inspect_histogram_quantiles_and_clipping_warnings() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join("rugor_test_v1410_inspect");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Clean preset -> histogram contains p05/p50/p95 & clip percentages
    let clean_out = std::process::Command::new(bin)
        .args(["inspect", "--preset", "brushed_titanium", "--json"])
        .output()
        .expect("run rugor inspect --preset");
    assert!(clean_out.status.success());
    let clean_json = parse_json(&String::from_utf8_lossy(&clean_out.stdout)).unwrap();
    assert!(clean_json.get("dag_depth").unwrap().as_u64().unwrap() >= 3);
    let hist = clean_json.get("histogram").expect("histogram field present");
    let chs = hist.get("channels").unwrap().as_array().unwrap();
    assert!(chs.len() >= 5);
    assert!(chs[0].get("p05").is_some() && chs[0].get("p50").is_some() && chs[0].get("p95").is_some());
    assert!(chs[0].get("clip_low_pct").is_some() && chs[0].get("clip_high_pct").is_some());

    // 2. Deliberately clipped height + mirror-clipped roughness -> emits automatic truncation warnings!
    let clipped_dsl = r#"material "clipped_diag_test" {
  res: 128
  normal_format: opengl
  seed: 7
  raw = fbm(mode=simplex, scale=4, octaves=3)
  h = histogram_scan(src=raw, position=0.5, contrast=0.98)
  n = height_to_normal(src=h, strength=2.5)
  ao = height_to_ao(src=h, radius=0.03)
  alb = color_ramp(src=h, stops=[0.0:#505050, 1.0:#a0a0a0])
  rgh = levels(src=raw, in_low=0.35, in_high=0.85, out_low=0.0, out_high=0.45)
  met = constant(0.0)
  output { albedo: alb  normal: n  roughness: rgh  metallic: met  height: h  ao: ao }
}"#;
    let clip_path = tmp_dir.join("clipped.rgm");
    fs::write(&clip_path, clipped_dsl).unwrap();

    let clip_out = std::process::Command::new(bin)
        .args(["inspect", clip_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rugor inspect clipped");
    assert!(clip_out.status.success());
    let clip_json = parse_json(&String::from_utf8_lossy(&clip_out.stdout)).unwrap();
    let warns = clip_json
        .get("histogram")
        .unwrap()
        .get("warnings")
        .unwrap()
        .as_array()
        .unwrap();
    assert!(
        warns.len() >= 2,
        "expected roughness + height clipping warnings, got: {:?}",
        warns
    );

    // Human-readable output also renders dynamic range & [WARN] lines
    let txt_out = std::process::Command::new(bin)
        .args(["inspect", clip_path.to_str().unwrap()])
        .output()
        .expect("run rugor inspect text");
    assert!(txt_out.status.success());
    let stdout = String::from_utf8_lossy(&txt_out.stdout);
    assert!(stdout.contains("Channel Dynamic Range"));
    assert!(stdout.contains("p05=") && stdout.contains("p50=") && stdout.contains("p95="));
    assert!(stdout.contains("[WARN]"));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_pack_orm_rma_unity_cli_and_exact_channel_verification() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join("rugor_test_v1411_pack");
    let _ = fs::remove_dir_all(&tmp_dir);

    // Run CLI `rugor build --preset walnut_parquet_wood -r 64 --pack orm,rma,unity --no-glb`
    let out = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "walnut_parquet_wood",
            "-r",
            "64",
            "--pack",
            "orm,rma,unity",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --pack orm,rma,unity");
    assert!(
        out.status.success(),
        "rugor build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Verify both standard packed_*.png names and prefix-scoped names exist!
    let p_orm = tmp_dir.join("packed_orm.png");
    let p_rma = tmp_dir.join("packed_rma.png");
    let p_unity = tmp_dir.join("packed_maskmap.png");
    assert!(p_orm.exists() && tmp_dir.join("walnut_parquet_wood_orm.png").exists());
    assert!(p_rma.exists() && tmp_dir.join("walnut_parquet_wood_rma.png").exists());
    assert!(p_unity.exists() && tmp_dir.join("walnut_parquet_wood_maskmap.png").exists());

    // Decode exported single channels & packed textures and verify 0-error per-pixel correspondence!
    let dec_ao = rugor::export::png::decode_png(&fs::read(tmp_dir.join("walnut_parquet_wood_ao.png")).unwrap()).unwrap();
    let dec_rgh = rugor::export::png::decode_png(&fs::read(tmp_dir.join("walnut_parquet_wood_roughness.png")).unwrap()).unwrap();
    let dec_met = rugor::export::png::decode_png(&fs::read(tmp_dir.join("walnut_parquet_wood_metallic.png")).unwrap()).unwrap();
    let dec_orm = rugor::export::png::decode_png(&fs::read(&p_orm).unwrap()).unwrap();
    let dec_rma = rugor::export::png::decode_png(&fs::read(&p_rma).unwrap()).unwrap();
    let dec_uni = rugor::export::png::decode_png(&fs::read(&p_unity).unwrap()).unwrap();

    for i in 0..dec_orm.rgba.len() {
        let ao_u = (dec_ao.rgba[i][0] * 255.0).round() as i32;
        let rgh_u = (dec_rgh.rgba[i][0] * 255.0).round() as i32;
        let met_u = (dec_met.rgba[i][0] * 255.0).round() as i32;

        // ORM: R=AO, G=Roughness, B=Metallic
        assert_eq!((dec_orm.rgba[i][0] * 255.0).round() as i32, ao_u);
        assert_eq!((dec_orm.rgba[i][1] * 255.0).round() as i32, rgh_u);
        assert_eq!((dec_orm.rgba[i][2] * 255.0).round() as i32, met_u);

        // RMA: R=Roughness, G=Metallic, B=AO
        assert_eq!((dec_rma.rgba[i][0] * 255.0).round() as i32, rgh_u);
        assert_eq!((dec_rma.rgba[i][1] * 255.0).round() as i32, met_u);
        assert_eq!((dec_rma.rgba[i][2] * 255.0).round() as i32, ao_u);

        // Unity MaskMap: R=Metallic, G=AO, A=Smoothness (1.0 - Roughness)
        assert_eq!((dec_uni.rgba[i][0] * 255.0).round() as i32, met_u);
        assert_eq!((dec_uni.rgba[i][1] * 255.0).round() as i32, ao_u);
        assert_eq!((dec_uni.rgba[i][3] * 255.0).round() as i32, 255 - rgh_u);
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_presets_14_walnut_and_15_denim_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 15);
    for id in ["walnut_parquet_wood", "denim_twill_fabric"] {
        let preset = find_preset(id).unwrap_or_else(|| panic!("missing preset {id}"));
        let g = parse_rgm(preset.dsl).unwrap_or_else(|e| panic!("parse {id} failed: {e}"));
        assert!(
            g.estimated_tokens() < 650,
            "{id} exceeded 650 token budget: {}",
            g.estimated_tokens()
        );

        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu eval");
        let audit_cpu = audit_pbr_maps(&cpu);
        assert!(
            audit_cpu.passed && audit_cpu.score == 100,
            "{id} CPU audit failed: {}/100 {:?}",
            audit_cpu.score,
            audit_cpu.issues
        );

        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu eval");
            let audit_gpu = audit_pbr_maps(&gpu);
            assert!(
                audit_gpu.passed && audit_gpu.score == 100,
                "{id} GPU audit failed: {}/100 {:?}",
                audit_gpu.score,
                audit_gpu.issues
            );
            let h_mae = cpu
                .height
                .data
                .iter()
                .zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu.height.data.len() as f32;
            let alb_mae = cpu
                .albedo
                .data
                .iter()
                .zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>()
                / cpu.albedo.data.len() as f32;
            let rgh_mae = cpu
                .roughness
                .data
                .iter()
                .zip(gpu.roughness.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu.roughness.data.len() as f32;
            assert!(h_mae < 0.015, "{id} CPU/GPU height drift: {h_mae:.5}");
            assert!(alb_mae < 0.015, "{id} CPU/GPU albedo drift: {alb_mae:.5}");
            assert!(rgh_mae < 0.015, "{id} CPU/GPU roughness drift: {rgh_mae:.5}");
        }
    }
}

#[test]
fn test_height_blend_and_scratches_cpu_gpu_parity() {
    let dsl = r#"material "scratched_mossy_cobble_57ops" {
  res: 128
  normal_format: opengl
  seed: 1412

  stone_h = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.06, bevel=0.07, rand_height=0.22)
  moss_h = fbm(mode=simplex, scale=6, octaves=4, gain=0.55, seed=19)
  mask_n = fbm(mode=perlin, scale=3, octaves=3, gain=0.5, seed=31)
  wear_scr = scratches(count=42, length=0.26, width=0.006, angle=25, jitter=0.45, curvature=0.28, seed=77)

  stone_col = color_ramp(src=stone_h, stops=[0.0:#534d47, 0.6:#7f776e, 1.0:#a69d92])
  moss_col = color_ramp(src=moss_h, stops=[0.0:#3b5234, 1.0:#68844c])

  // Physical height_blend: moss settles into recessed mortar joints before raised brick tops!
  albedo = height_blend(a=stone_col, b=moss_col, ha=stone_h, hb=moss_h, mask=mask_n, contrast=0.82)
  blended_h = height_blend(a=stone_h, b=moss_h, ha=stone_h, hb=moss_h, mask=mask_n, contrast=0.82)
  height = blend(a=blended_h, b=wear_scr, mode=sub, opacity=0.18)

  normal = height_to_normal(src=height, strength=3.6, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.1)
  r_stone = levels(src=wear_scr, in_low=0.0, in_high=1.0, out_low=0.62, out_high=0.88)
  r_moss = constant(0.86)
  roughness = height_blend(a=r_stone, b=r_moss, ha=stone_h, hb=moss_h, mask=mask_n, contrast=0.82)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse 57ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 57ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 57ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "scratched_mossy_cobble_57ops audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 57ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        let rgh_mae = cpu
            .roughness
            .data
            .iter()
            .zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.roughness.data.len() as f32;
        assert!(h_mae < 0.015, "height_blend+scratches CPU/GPU height drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "height_blend CPU/GPU albedo drift: {alb_mae:.5}");
        assert!(rgh_mae < 0.015, "height_blend+scratches CPU/GPU roughness drift: {rgh_mae:.5}");
    }
}

#[test]
fn test_cli_normal_format_gl_vs_dx_8bit_and_16bit_exact_inversion() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join("rugor_test_v1412_nrm_fmt");
    let _ = fs::remove_dir_all(&tmp_dir);

    for (tag, extra_16) in [("8bit", false), ("16bit", true)] {
        let out_gl = tmp_dir.join(format!("gl_{tag}"));
        let out_dx = tmp_dir.join(format!("dx_{tag}"));

        for (fmt, dir) in [("gl", &out_gl), ("dx", &out_dx)] {
            let mut args = vec![
                "build",
                "--preset",
                "weathered_brick",
                "-r",
                "64",
                "--normal-format",
                fmt,
                "--no-glb",
                "--backend",
                "cpu",
                "-o",
                dir.to_str().unwrap(),
            ];
            if extra_16 {
                args.push("--normal-16bit");
            }
            let st = std::process::Command::new(bin)
                .args(&args)
                .output()
                .expect("run rugor build --normal-format");
            assert!(st.status.success(), "rugor build --normal-format {fmt} failed: {}", String::from_utf8_lossy(&st.stderr));
        }

        let gl_png = rugor::export::png::decode_png(&fs::read(out_gl.join("weathered_brick_normal.png")).unwrap()).unwrap();
        let dx_png = rugor::export::png::decode_png(&fs::read(out_dx.join("weathered_brick_normal.png")).unwrap()).unwrap();
        let max_v: u32 = if extra_16 { 65535 } else { 255 };
        let scale: f32 = max_v as f32;

        for i in 0..gl_png.rgba.len() {
            let rg = (gl_png.rgba[i][0] * scale).round() as u32;
            let gg = (gl_png.rgba[i][1] * scale).round() as u32;
            let bg = (gl_png.rgba[i][2] * scale).round() as u32;

            let rd = (dx_png.rgba[i][0] * scale).round() as u32;
            let gd = (dx_png.rgba[i][1] * scale).round() as u32;
            let bd = (dx_png.rgba[i][2] * scale).round() as u32;

            assert_eq!(rd, rg, "{tag} R mismatch at {i}");
            assert_eq!(bd, bg, "{tag} B mismatch at {i}");
            assert_eq!(gd, max_v - gg, "{tag} G_dx != {max_v} - G_gl at {i}");
        }

        let man_dx = fs::read_to_string(out_dx.join("weathered_brick_manifest.json")).unwrap();
        assert!(man_dx.contains("\"normal_format\": \"directx\""));
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_60ops_gabor_distance_halftone_cpu_gpu_parity() {
    let dsl = r#"material "perforated_gabor_panel_60ops" {
  res: 128
  normal_format: opengl
  seed: 1413

  ripples = gabor_noise(freq=14, angle=20, anisotropy=0.82, density=4, seed=11)
  dots = halftone(src=ripples, cells=12, shape=circle, angle=30, softness=0.05)
  grille = halftone(cells=16, shape=diamond, angle=45, softness=0.04, density=0.4)
  d_out = distance(src=dots, threshold=0.5, max_dist=0.18, mode=outside)
  d_sdf = distance(src=grille, threshold=0.5, max_dist=0.15, mode=signed)

  h1 = blend(a=ripples, b=d_out, mode=mix, opacity=0.45)
  height = blend(a=h1, b=d_sdf, mode=mix, opacity=0.35)
  albedo = color_ramp(src=height, stops=[0.0:#4a5058, 0.5:#7d8590, 1.0:#b5bec8])
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.1)
  roughness = levels(src=d_sdf, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.28)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse 60ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 60ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 60ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "perforated_gabor_panel_60ops audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 60ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let rgh_mae = cpu
            .roughness
            .data
            .iter()
            .zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.roughness.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "60ops gabor+distance+halftone CPU/GPU height drift: {h_mae:.5}");
        assert!(rgh_mae < 0.015, "60ops distance signed CPU/GPU roughness drift: {rgh_mae:.5}");
        assert!(alb_mae < 0.015, "60ops CPU/GPU albedo drift: {alb_mae:.5}");
    } else {
        // Headless CI graceful CPU determinism fallback verification
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 60ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_cli_mipmaps_pyramid_and_presets_16_17_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 17);
    for id in ["perforated_brushed_aluminum", "mossy_cobblestone_paving"] {
        let preset = find_preset(id).unwrap_or_else(|| panic!("missing preset {id}"));
        let g = parse_rgm(preset.dsl).unwrap_or_else(|e| panic!("parse {id} failed: {e}"));
        assert!(
            g.estimated_tokens() < 650,
            "{id} exceeded 650 token budget: {}",
            g.estimated_tokens()
        );
        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu eval");
        let audit_cpu = audit_pbr_maps(&cpu);
        assert!(
            audit_cpu.passed && audit_cpu.score == 100,
            "{id} CPU audit failed: {}/100 {:?}",
            audit_cpu.score,
            audit_cpu.issues
        );
        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu eval");
            let audit_gpu = audit_pbr_maps(&gpu);
            assert!(
                audit_gpu.passed && audit_gpu.score == 100,
                "{id} GPU audit failed: {}/100 {:?}",
                audit_gpu.score,
                audit_gpu.issues
            );
            let h_mae = cpu
                .height
                .data
                .iter()
                .zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu.height.data.len() as f32;
            let alb_mae = cpu
                .albedo
                .data
                .iter()
                .zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>()
                / cpu.albedo.data.len() as f32;
            let rgh_mae = cpu
                .roughness
                .data
                .iter()
                .zip(gpu.roughness.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / cpu.roughness.data.len() as f32;
            assert!(h_mae < 0.015, "{id} CPU/GPU height drift: {h_mae:.5}");
            assert!(alb_mae < 0.015, "{id} CPU/GPU albedo drift: {alb_mae:.5}");
            assert!(rgh_mae < 0.015, "{id} CPU/GPU roughness drift: {rgh_mae:.5}");
        }
    }

    // End-to-end CLI `rugor build --mipmaps` verification down to 1x1!
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join("rugor_test_v1414_mipmaps");
    let _ = fs::remove_dir_all(&tmp_dir);
    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "perforated_brushed_aluminum",
            "-r",
            "64",
            "--mipmaps",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --mipmaps");
    assert!(st.status.success(), "rugor build --mipmaps failed: {}", String::from_utf8_lossy(&st.stderr));

    let mip_dir = tmp_dir.join("mipmaps");
    // 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1 (levels 0..=6)
    for (lvl, expected_dim) in [(0, 64), (1, 32), (2, 16), (3, 8), (4, 4), (5, 2), (6, 1)] {
        let nrm = rugor::export::png::decode_png(&fs::read(mip_dir.join(format!("mip{lvl}_normal.png"))).unwrap()).unwrap();
        assert_eq!((nrm.width, nrm.height), (expected_dim, expected_dim));
        for px in &nrm.rgba {
            let nx = px[0] * 2.0 - 1.0;
            let ny = px[1] * 2.0 - 1.0;
            let nz = px[2] * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 0.025, "mip{lvl} normal non-unit: {len}");
        }
        assert!(mip_dir.join(format!("mip{lvl}_albedo.png")).exists());
        assert!(mip_dir.join(format!("mip{lvl}_roughness.png")).exists());
    }
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_62ops_tile_heal_and_marble_veins_cpu_gpu_parity() {
    let dsl = r#"material "carrara_marble_healed_62ops" {
  res: 128
  normal_format: opengl
  seed: 1415

  veins_p = marble_veins(veins=4, turbulence=0.68, sharpness=3.2, angle=35, octaves=4, seed=11)
  veins_s = marble_veins(veins=7, turbulence=0.55, sharpness=5.0, angle=120, octaves=3, seed=29)
  raw_h = blend(a=veins_p, b=veins_s, mode=max, opacity=0.45)
  healed_d = tile_heal(src=raw_h, blend=0.22, mode=diamond, seed=7)
  healed_h = tile_heal(src=raw_h, blend=0.22, mode=hex, seed=7)
  height = blend(a=healed_d, b=healed_h, mode=mix, opacity=0.35)

  raw_col = color_ramp(src=height, stops=[0.0:#d8d5ce, 0.65:#a8a49c, 1.0:#524f4c])
  albedo = tile_heal(src=raw_col, blend=0.20, mode=diamond, seed=13)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.05)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.14, out_high=0.46)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;

    let g = parse_rgm(dsl).expect("parse 62ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 62ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 62ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "carrara_marble_healed_62ops audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 62ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "62ops tile_heal+marble_veins CPU/GPU height drift: {h_mae:.5}");
        assert!(alb_mae < 0.015, "62ops tile_heal color CPU/GPU albedo drift: {alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 62ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_cli_from_image_tileable_variance_preserving_seam_heal() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join("rugor_test_v1415_tileable");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // Synthesize a strongly non-seamless photo with directional gradient + fine grain
    let (sw, sh) = (96u32, 96u32);
    let mut rgb = Vec::with_capacity((sw * sh * 3) as usize);
    for y in 0..sh {
        for x in 0..sw {
            let u = x as f32 / (sw - 1) as f32;
            let v = y as f32 / (sh - 1) as f32;
            let grain = ((x.wrapping_mul(41) ^ y.wrapping_mul(73)) & 31) as f32 / 255.0;
            let r = (0.28 + 0.50 * u + grain).clamp(0.0, 1.0);
            let g = (0.30 + 0.35 * v + grain * 0.7).clamp(0.0, 1.0);
            let b = (0.35 + 0.25 * (1.0 - u) + grain * 0.5).clamp(0.0, 1.0);
            rgb.push((r * 255.0) as u8);
            rgb.push((g * 255.0) as u8);
            rgb.push((b * 255.0) as u8);
        }
    }
    let photo_path = tmp_dir.join("harsh_seam_photo.png");
    fs::write(&photo_path, rugor::export::png::encode_rgb8(sw, sh, &rgb)).unwrap();

    let out_dir = tmp_dir.join("out");
    let st = std::process::Command::new(bin)
        .args([
            "from-image",
            photo_path.to_str().unwrap(),
            "--tileable",
            "--tile-mode",
            "diamond",
            "-r",
            "128",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor from-image --tileable");
    assert!(st.status.success(), "from-image --tileable failed: {}", String::from_utf8_lossy(&st.stderr));
    let report = parse_json(&String::from_utf8_lossy(&st.stdout)).unwrap();
    assert_eq!(report.get("score").unwrap().as_u64(), Some(100));
    assert!(out_dir.join("harsh_seam_photo_albedo.png").exists());
    assert!(out_dir.join("harsh_seam_photo_normal.png").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_64ops_shape_splatter_color_balance_and_calacatta_preset_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 64);

    // 1. shape_splatter (pebble + add/max) + color_balance (preserve_luma=0/1) CPU↔GPU parity
    let dsl = r#"material "terrazzo_splatter_64" {
  res: 128
  normal_format: opengl
  seed: 64

  peb = shape_splatter(count=56, radius=0.055, scale_var=0.4, shape=pebble, blend=max, softness=0.15, seed=11)
  riv = shape_splatter(count=32, radius=0.035, scale_var=0.25, shape=diamond, blend=add, softness=0.12, seed=29)
  height = blend(a=peb, b=riv, mode=max, opacity=0.85)
  raw_col = color_ramp(src=height, stops=[0.0:#4a4e54, 0.5:#8d867a, 1.0:#d2c8b6])
  albedo = color_balance(src=raw_col, shadow_r=-0.03, shadow_g=0.0, shadow_b=0.06, mid_r=0.04, mid_g=0.01, mid_b=-0.02, high_r=0.03, high_g=0.02, high_b=-0.01, preserve_luma=1)
  normal = height_to_normal(src=height, strength=3.2, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.03, directions=8, steps=6, strength=1.1)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.26)
  metallic = constant(0.0)
  output { albedo: albedo  normal: normal  roughness: roughness  metallic: metallic  height: height  ao: ao }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "terrazzo_splatter_64 CPU audit: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / cpu.height.data.len() as f32;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "shape_splatter CPU/GPU height drift: {h_mae:.5}");
        assert!(a_mae < 0.015, "color_balance CPU/GPU albedo drift: {a_mae:.5}");
    }

    // 2. 18th flagship preset `calacatta_gold_marble` — compact token budget, 100/100 on CPU & GPU, < 0.015 MAE
    let preset = find_preset("calacatta_gold_marble").expect("preset 18 calacatta_gold_marble must exist");
    assert!(PRESETS.len() >= 18);
    let pg = parse_rgm(preset.dsl).unwrap();
    assert!(pg.estimated_tokens() < 600, "calacatta_gold_marble tokens too high: {}", pg.estimated_tokens());
    let p_cpu = evaluate(&pg, Some(128), EvalBackend::Cpu).unwrap();
    let p_cpu_rep = audit_pbr_maps(&p_cpu);
    assert_eq!(p_cpu_rep.score, 100, "calacatta_gold_marble CPU audit: {:?}", p_cpu_rep.issues);
    assert!(p_cpu.clearcoat.is_some() && p_cpu.subsurface.is_some());

    if rugor::gpu::is_available() {
        let p_gpu = evaluate(&pg, Some(128), EvalBackend::Gpu).unwrap();
        let p_gpu_rep = audit_pbr_maps(&p_gpu);
        assert_eq!(p_gpu_rep.score, 100, "calacatta_gold_marble GPU audit: {:?}", p_gpu_rep.issues);
        let alb_mae = p_cpu.albedo.data.iter().zip(p_gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / p_cpu.albedo.data.len() as f32;
        let h_mae = p_cpu.height.data.iter().zip(p_gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / p_cpu.height.data.len() as f32;
        let r_mae = p_cpu.roughness.data.iter().zip(p_gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / p_cpu.roughness.data.len() as f32;
        let cc_mae = p_cpu.clearcoat.as_ref().unwrap().data.iter()
            .zip(p_gpu.clearcoat.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / p_cpu.height.data.len() as f32;
        let sss_mae = p_cpu.subsurface.as_ref().unwrap().data.iter()
            .zip(p_gpu.subsurface.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / p_cpu.height.data.len() as f32;
        assert!(alb_mae < 0.015, "calacatta albedo MAE: {alb_mae:.5}");
        assert!(h_mae < 0.015, "calacatta height MAE: {h_mae:.5}");
        assert!(r_mae < 0.015, "calacatta roughness MAE: {r_mae:.5}");
        assert!(cc_mae < 0.015, "calacatta clearcoat MAE: {cc_mae:.5}");
        assert!(sss_mae < 0.015, "calacatta subsurface MAE: {sss_mae:.5}");
    }
}

#[test]
fn test_cli_usda_flag_end_to_end_and_spec_validation() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join(format!(
        "rugor_cli_usda_v1417_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "venetian_terrazzo_stone",
            "-r",
            "64",
            "--usda",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor build --usda");
    assert!(st.status.success(), "rugor build --usda failed: {}", String::from_utf8_lossy(&st.stderr));

    let usda_path = tmp_dir.join("venetian_terrazzo_stone.usda");
    assert!(usda_path.exists(), "missing generated .usda file");
    let usda = fs::read_to_string(&usda_path).unwrap();
    assert!(usda.starts_with("#usda 1.0\n"));
    assert!(usda.contains("uniform token info:id = \"UsdPreviewSurface\""));
    assert!(usda.contains("uniform token info:id = \"UsdPrimvarReader_float2\""));
    assert!(usda.contains("float4 inputs:scale = (2, 2, 2, 1)"));
    assert!(usda.contains("float4 inputs:bias = (-1, -1, -1, 0)"));
    assert!(usda.contains("token inputs:sourceColorSpace = \"sRGB\""));
    assert!(usda.contains("token inputs:sourceColorSpace = \"raw\""));
    assert!(usda.contains("inputs:clearcoat.connect"));
    assert!(usda.contains("float inputs:clearcoatRoughness = 0.08"));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_20_presets_milestone_terrazzo_and_corrugated_iron_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 20, "expected >= 20 flagship AAA presets milestone");

    for id in ["venetian_terrazzo_stone", "corrugated_rusted_iron"] {
        let p = find_preset(id).unwrap_or_else(|| panic!("preset '{id}' must exist"));
        let g = parse_rgm(p.dsl).unwrap();
        assert!(g.estimated_tokens() < 600, "preset '{id}' tokens too high: {}", g.estimated_tokens());

        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
        let cpu_rep = audit_pbr_maps(&cpu);
        assert_eq!(cpu_rep.score, 100, "preset '{id}' CPU audit failed: {:?}", cpu_rep.issues);

        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
            let gpu_rep = audit_pbr_maps(&gpu);
            assert_eq!(gpu_rep.score, 100, "preset '{id}' GPU audit failed: {:?}", gpu_rep.issues);

            let n = cpu.height.data.len() as f32;
            let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>() / n;
            let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let m_mae = cpu.metallic.data.iter().zip(gpu.metallic.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            assert!(alb_mae < 0.015, "{id} albedo CPU/GPU drift: {alb_mae:.5}");
            assert!(h_mae < 0.015, "{id} height CPU/GPU drift: {h_mae:.5}");
            assert!(r_mae < 0.015, "{id} roughness CPU/GPU drift: {r_mae:.5}");
            assert!(m_mae < 0.015, "{id} metallic CPU/GPU drift: {m_mae:.5}");
        }
    }
}

#[test]
fn test_dne_bit_exact_and_cli_graph_mermaid_dot() {
    let dsl_with_dead = r#"material "dead_branch_demo" {
  res: 128
  normal_format: opengl
  seed: 18

  base_h = fbm(mode=simplex, scale=6, octaves=4, gain=0.55)
  unused_noise = voronoi(scale=8, mode=f1)
  unused_warp = invert(src=unused_noise)
  unused_color = color_ramp(src=unused_warp, stops=[0.0:#222222, 1.0:#eeeeee])

  albedo = color_ramp(src=base_h, stops=[0.0:#4a443e, 1.0:#b8aa98])
  normal = height_to_normal(src=base_h, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=base_h, radius=0.025, directions=8, steps=6, strength=1.0)
  roughness = levels(src=base_h, in_low=0.0, in_high=1.0, out_low=0.75, out_high=0.35)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: base_h
    ao: ao
  }
}
"#;
    let raw_g = parse_rgm(dsl_with_dead).unwrap();
    let (opt_g, rep) = rugor::dsl::optimize_graph_dne(&raw_g).unwrap();
    assert_eq!(rep.before_nodes, 9);
    assert_eq!(rep.after_nodes, 6);
    assert_eq!(rep.removed_nodes.len(), 3);

    // Bit-exact per-pixel equivalence across ALL PBR channels after DNE!
    let m_raw = evaluate(&raw_g, Some(128), EvalBackend::Cpu).unwrap();
    let m_opt = evaluate(&opt_g, Some(128), EvalBackend::Cpu).unwrap();
    assert_eq!(m_raw.albedo.data, m_opt.albedo.data);
    assert_eq!(m_raw.normal.data, m_opt.normal.data);
    assert_eq!(m_raw.roughness.data, m_opt.roughness.data);
    assert_eq!(m_raw.metallic.data, m_opt.metallic.data);
    assert_eq!(m_raw.height.data, m_opt.height.data);
    assert_eq!(m_raw.ao.data, m_opt.ao.data);

    // CLI `rugor graph --format mermaid|dot` & `rugor inspect --json` dead_nodes check
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join(format!("rugor_graph_v1418_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let rgm_path = tmp_dir.join("dead_branch.rgm");
    fs::write(&rgm_path, dsl_with_dead).unwrap();

    let insp = std::process::Command::new(bin)
        .args(["inspect", "-i", rgm_path.to_str().unwrap(), "--static", "--json"])
        .output()
        .expect("run rugor inspect");
    assert!(insp.status.success());
    let insp_j = parse_json(&String::from_utf8_lossy(&insp.stdout)).unwrap();
    assert_eq!(insp_j.get("dead_nodes").unwrap().as_u64(), Some(3));

    let mmd_out = tmp_dir.join("dag.mmd");
    let st1 = std::process::Command::new(bin)
        .args([
            "graph",
            "-i",
            rgm_path.to_str().unwrap(),
            "--format",
            "mermaid",
            "-o",
            mmd_out.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor graph mermaid");
    assert!(st1.status.success());
    let mmd = fs::read_to_string(&mmd_out).unwrap();
    assert!(mmd.starts_with("flowchart LR\n"));
    assert!(mmd.contains("[DEAD]"));
    assert!(mmd.contains("==>|albedo| PBR_OUTPUT"));

    let st2 = std::process::Command::new(bin)
        .args([
            "graph",
            "-i",
            rgm_path.to_str().unwrap(),
            "--format",
            "dot",
            "--dne",
        ])
        .output()
        .expect("run rugor graph dot --dne");
    assert!(st2.status.success());
    let dot = String::from_utf8_lossy(&st2.stdout);
    assert!(dot.starts_with("digraph \"dead_branch_demo\" {\n"));
    assert!(!dot.contains("unused_noise"));
    assert!(dot.contains("-> \"PBR_OUTPUT\" [label=\"height\""));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_66ops_flow_warp_and_scales_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 66);

    let dsl = r#"material "rain_streaked_slate_shingles_66" {
  res: 128
  normal_format: opengl
  seed: 66

  shingles = scales(cols=6, rows=8, overlap=0.35, bevel=0.22, jitter=0.1, out=height, seed=11)
  shingle_id = scales(cols=6, rows=8, overlap=0.35, bevel=0.22, jitter=0.1, out=id, seed=11)
  stains_raw = fbm(mode=simplex, scale=8, octaves=4, gain=0.55, seed=29)
  stains = flow_warp(src=stains_raw, guide=shingles, strength=0.05, steps=5, gravity=0.7)

  height = blend(a=shingles, b=stains, mode=overlay, opacity=0.14)
  raw_col = color_ramp(src=shingle_id, stops=[0.0:#4a5058, 0.5:#5c646d, 1.0:#737b84])
  albedo = flow_warp(src=raw_col, guide=shingles, strength=0.03, steps=4, gravity=0.6)
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.028, directions=8, steps=6, strength=1.1)
  roughness = levels(src=stains, in_low=0.0, in_high=1.0, out_low=0.78, out_high=0.36)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "shingles 66ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "scales CPU/GPU height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "flow_warp scalar CPU/GPU drift: {r_mae:.5}");
        assert!(a_mae < 0.015, "flow_warp color CPU/GPU drift: {a_mae:.5}");
    }
}

#[test]
fn test_cse_dne_bit_exact_and_cli_graph_optimize() {
    let dup_and_dead = r#"material "cse_dne_bit_exact" {
  res: 128
  normal_format: opengl
  seed: 19

  n_a = fbm(mode=simplex, scale=6, octaves=4, gain=0.55)
  n_b = fbm(gain=0.55, octaves=4, scale=6, mode=simplex)
  inv_a = invert(src=n_a)
  inv_b = invert(src=n_b)
  dead_x = voronoi(scale=5, mode=f1)
  dead_y = invert(src=dead_x)

  height = blend(a=inv_a, b=inv_b, mode=mix, opacity=0.5)
  albedo = color_ramp(src=height, stops=[0.0:#4a4844, 1.0:#b8b2a8])
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.0)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.75, out_high=0.35)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let raw_g = parse_rgm(dup_and_dead).unwrap();
    let (opt_g, rep) = rugor::dsl::optimize_graph(&raw_g).unwrap();
    assert_eq!(rep.before_nodes, 12);
    assert_eq!(rep.cse_merged, 2, "expected n_b->n_a and inv_b->inv_a merges");
    assert_eq!(rep.dne_removed, 2, "expected dead_x and dead_y pruned");
    assert_eq!(rep.after_nodes, 8);

    // Strictly bit-exact per-pixel equivalence across ALL PBR channels!
    let m_raw = evaluate(&raw_g, Some(128), EvalBackend::Cpu).unwrap();
    let m_opt = evaluate(&opt_g, Some(128), EvalBackend::Cpu).unwrap();
    assert_eq!(m_raw.albedo.data, m_opt.albedo.data);
    assert_eq!(m_raw.normal.data, m_opt.normal.data);
    assert_eq!(m_raw.roughness.data, m_opt.roughness.data);
    assert_eq!(m_raw.metallic.data, m_opt.metallic.data);
    assert_eq!(m_raw.height.data, m_opt.height.data);
    assert_eq!(m_raw.ao.data, m_opt.ao.data);

    // Verify CLI `rugor graph --optimize` removes duplicates and dead branches
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_cse_opt_{}.rgm", std::process::id()));
    fs::write(&tmp, dup_and_dead).unwrap();
    let out = std::process::Command::new(bin)
        .args(["graph", "-i", tmp.to_str().unwrap(), "--optimize", "--format", "mermaid"])
        .output()
        .expect("run rugor graph --optimize");
    let _ = fs::remove_file(&tmp);
    assert!(out.status.success());
    let mmd = String::from_utf8_lossy(&out.stdout);
    assert!(mmd.starts_with("flowchart LR\n"));
    assert!(!mmd.contains("n_n_b"));
    assert!(!mmd.contains("n_inv_b"));
    assert!(!mmd.contains("n_dead_x"));
}

#[test]
fn test_cli_bench_per_node_profiler_json_and_text() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out_j = std::process::Command::new(bin)
        .args(["bench", "--preset", "slate_roof_shingles", "--res", "128", "--json"])
        .output()
        .expect("run rugor bench --json");
    assert!(out_j.status.success(), "rugor bench --json failed: {}", String::from_utf8_lossy(&out_j.stderr));
    let prof = parse_json(&String::from_utf8_lossy(&out_j.stdout)).unwrap();
    assert_eq!(prof.get("material").unwrap().as_str(), Some("slate_roof_shingles"));
    assert_eq!(prof.get("width").unwrap().as_u64(), Some(128));
    assert!(prof.get("total_ms").unwrap().as_f64().unwrap() > 0.0);
    assert!(prof.get("mpix_per_sec").unwrap().as_f64().unwrap() > 0.0);
    let hotspots = prof.get("hotspots").unwrap().as_array().unwrap();
    assert!(!hotspots.is_empty() && hotspots.len() <= 5);

    let out_t = std::process::Command::new(bin)
        .args(["bench", "--preset", "rain_streaked_concrete", "--res", "64"])
        .output()
        .expect("run rugor bench text");
    assert!(out_t.status.success());
    let text = String::from_utf8_lossy(&out_t.stdout);
    assert!(text.contains("Top Hotspots:"));
    assert!(text.contains("MPix/s"));
}

#[test]
fn test_22_presets_slate_shingles_and_rain_concrete_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 22, "expected >= 22 flagship AAA presets");

    for id in ["slate_roof_shingles", "rain_streaked_concrete"] {
        let p = find_preset(id).unwrap_or_else(|| panic!("preset '{id}' must exist"));
        let g = parse_rgm(p.dsl).unwrap();
        assert!(g.estimated_tokens() < 600, "preset '{id}' tokens too high: {}", g.estimated_tokens());

        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
        let cpu_rep = audit_pbr_maps(&cpu);
        assert_eq!(cpu_rep.score, 100, "preset '{id}' CPU audit failed: {:?}", cpu_rep.issues);

        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
            let gpu_rep = audit_pbr_maps(&gpu);
            assert_eq!(gpu_rep.score, 100, "preset '{id}' GPU audit failed: {:?}", gpu_rep.issues);

            let n = cpu.height.data.len() as f32;
            let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>() / n;
            let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            assert!(alb_mae < 0.015, "{id} albedo CPU/GPU drift: {alb_mae:.5}");
            assert!(h_mae < 0.015, "{id} height CPU/GPU drift: {h_mae:.5}");
            assert!(r_mae < 0.015, "{id} roughness CPU/GPU drift: {r_mae:.5}");
        }
    }
}

#[test]
fn test_68ops_knurling_caustics_parity_and_cli_tile_check_contact_sheet() {
    assert!(rugor::dsl::all_op_specs().len() >= 68);

    // 1. knurling (diamond + straight) + caustics CPU↔GPU parity
    let dsl = r#"material "cnc_knurled_caustic_lens_68" {
  res: 128
  normal_format: opengl
  seed: 68

  k_dia = knurling(cells_x=12, cells_y=12, mode=diamond, flat_top=0.18, bevel=0.35)
  k_str = knurling(cells_x=16, cells_y=16, mode=straight, flat_top=0.22, bevel=0.4)
  caus = caustics(scale=6, sharpness=4.0, distortion=0.35, octaves=2, seed=42)

  height = blend(a=k_dia, b=k_str, mode=mix, opacity=0.25)
  albedo = color_ramp(src=height, stops=[0.0:#aeb4bc, 0.5:#c6ccd4, 1.0:#dfe4ec])
  emissive = color_ramp(src=caus, stops=[0.0:#000000, 0.6:#0e6e8c, 1.0:#6be8ff])
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.1)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.42, out_high=0.18)
  metallic = constant(0.95)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
    emissive: emissive
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "68ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let em_mae = cpu.emissive.as_ref().unwrap().data.iter()
            .zip(gpu.emissive.as_ref().unwrap().data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "knurling CPU/GPU height drift: {h_mae:.5}");
        assert!(em_mae < 0.015, "caustics CPU/GPU emissive drift: {em_mae:.5}");
    }

    // 2. CLI `--tile-check` & `--contact-sheet` end-to-end verification
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join(format!("rugor_qa_v1420_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "weathered_brick",
            "-r",
            "64",
            "--tile-check",
            "--contact-sheet",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --tile-check --contact-sheet");
    assert!(st.status.success(), "CLI failed: {}", String::from_utf8_lossy(&st.stderr));

    let tile_bytes = fs::read(tmp_dir.join("tile_2x2.png")).expect("tile_2x2.png missing");
    let t_dec = rugor::export::png::decode_png(&tile_bytes).unwrap();
    assert_eq!((t_dec.width, t_dec.height), (128, 128));
    // Verify quadrant exact pixel equality on sample coordinates
    for (x, y) in [(0usize, 0usize), (17, 29), (63, 63)] {
        let p00 = t_dec.rgba[y * 128 + x];
        assert_eq!(p00, t_dec.rgba[y * 128 + (x + 64)]);
        assert_eq!(p00, t_dec.rgba[(y + 64) * 128 + x]);
        assert_eq!(p00, t_dec.rgba[(y + 64) * 128 + (x + 64)]);
    }

    let cs_bytes = fs::read(tmp_dir.join("contact_sheet.png")).expect("contact_sheet.png missing");
    let cs_dec = rugor::export::png::decode_png(&cs_bytes).unwrap();
    // cell = 64, gap = 2 -> 64*3+4 = 196, 64*2+2 = 130
    assert_eq!((cs_dec.width, cs_dec.height), (196, 130));

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_70ops_crystal_facets_and_edge_mask_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 70);

    let dsl = r#"material "hammered_crystal_70ops" {
  res: 128
  normal_format: opengl
  seed: 70

  facets = crystal_facets(scale=7, jitter=0.85, tilt=0.65, seed=19)
  seams_s = edge_mask(src=facets, width=1.5, threshold=0.06, softness=0.08, invert=0)
  col_base = color_ramp(src=facets, stops=[0.0:#584a70, 0.5:#7d689e, 1.0:#b29cd4])
  seams_c = edge_mask(src=col_base, width=1.5, threshold=0.06, softness=0.08, invert=0)

  height = blend(a=facets, b=seams_s, mode=sub, opacity=0.14)
  edge_col = color(#dcd2ec)
  albedo = blend(a=col_base, b=edge_col, mask=seams_c, mode=mix, opacity=0.45)
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.05)
  roughness = levels(src=seams_s, in_low=0.0, in_high=1.0, out_low=0.22, out_high=0.65)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "70ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "crystal_facets CPU/GPU height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "edge_mask scalar CPU/GPU drift: {r_mae:.5}");
        assert!(a_mae < 0.015, "edge_mask color CPU/GPU drift: {a_mae:.5}");
    }
}

#[test]
fn test_preset_23_knurled_anodized_titanium_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 23);
    let p = find_preset("knurled_anodized_titanium").expect("preset 23 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 23 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "knurled_anodized_titanium CPU audit failed: {:?}", cpu_rep.issues);
    assert!(cpu.anisotropy.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "knurled_anodized_titanium GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let an_mae = cpu.anisotropy.as_ref().unwrap().data.iter()
            .zip(gpu.anisotropy.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 23 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 23 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 23 roughness drift: {r_mae:.5}");
        assert!(an_mae < 0.015, "preset 23 anisotropy drift: {an_mae:.5}");
    }
}

#[test]
fn test_cli_ops_lists_all_70_ops_and_23_presets() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 70, "CLI `rugor ops` must list >= 70 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("crystal_facets")));
    assert!(ops_lines.iter().any(|l| l.starts_with("edge_mask")));

    let pre_out = std::process::Command::new(bin).args(["presets"]).output().expect("rugor presets");
    assert!(pre_out.status.success());
    let pre_txt = String::from_utf8_lossy(&pre_out.stdout);
    assert!(pre_txt.contains("knurled_anodized_titanium"));
    assert!(pre_txt.contains("slate_roof_shingles"));
    assert!(pre_txt.contains("rain_streaked_concrete"));
}

#[test]
fn test_25_presets_milestone_copper_patina_pool_mosaic_and_glb_clearcoat_emissive() {
    assert!(PRESETS.len() >= 25, "expected >= 25 flagship AAA presets milestone");

    for id in ["hammered_copper_patina", "pool_caustics_mosaic"] {
        let p = find_preset(id).unwrap_or_else(|| panic!("preset '{id}' must exist"));
        let g = parse_rgm(p.dsl).unwrap();
        assert!(g.estimated_tokens() < 550, "preset '{id}' tokens too high: {}", g.estimated_tokens());

        let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
        let cpu_rep = audit_pbr_maps(&cpu);
        assert_eq!(cpu_rep.score, 100, "preset '{id}' CPU audit failed: {:?}", cpu_rep.issues);

        if rugor::gpu::is_available() {
            let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
            let gpu_rep = audit_pbr_maps(&gpu);
            assert_eq!(gpu_rep.score, 100, "preset '{id}' GPU audit failed: {:?}", gpu_rep.issues);
            let n = cpu.height.data.len() as f32;
            let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>() / n;
            let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
                .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            assert!(alb_mae < 0.015, "{id} albedo drift: {alb_mae:.5}");
            assert!(h_mae < 0.015, "{id} height drift: {h_mae:.5}");
            assert!(r_mae < 0.015, "{id} roughness drift: {r_mae:.5}");
        }
    }

    // End-to-end CLI GLB export of `pool_caustics_mosaic` verifying KHR_materials_clearcoat + emissiveTexture + valid binary PNGs!
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp_dir = std::env::temp_dir().join(format!("rugor_glb_ext_v1422_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "pool_caustics_mosaic",
            "-r",
            "64",
            "--backend",
            "cpu",
            "-o",
            tmp_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build pool_caustics_mosaic");
    assert!(st.status.success(), "CLI failed: {}", String::from_utf8_lossy(&st.stderr));

    let glb = fs::read(tmp_dir.join("pool_caustics_mosaic_sphere.glb")).expect("pool_caustics_mosaic_sphere.glb missing");
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0);
    let doc = parse_json(std::str::from_utf8(&glb[20..20 + json_len]).unwrap().trim()).unwrap();
    let exts = doc.get("extensionsUsed").unwrap().as_array().unwrap();
    assert!(exts.iter().any(|v| v.as_str() == Some("KHR_materials_clearcoat")));
    let mat = &doc.get("materials").unwrap().as_array().unwrap()[0];
    assert!(mat.get("emissiveTexture").is_some());
    assert!(mat.get("emissiveFactor").is_some());
    let cc = mat.get("extensions").unwrap().get("KHR_materials_clearcoat").unwrap();
    assert_eq!(cc.get("clearcoatFactor").unwrap().as_f64(), Some(1.0));
    assert!(cc.get("clearcoatTexture").is_some());
    assert!(cc.get("clearcoatRoughnessFactor").is_some());
    assert_eq!(doc.get("images").unwrap().as_array().unwrap().len(), 5);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_72ops_herringbone_dust_accumulate_parity_and_cli_sweep() {
    assert!(rugor::dsl::all_op_specs().len() >= 72);

    let dsl = r#"material "dusty_herringbone_parquet_72ops" {
  res: 128
  normal_format: opengl
  seed: 72

  hb_h = herringbone(scale=3, ratio=2, grout=0.07, bevel=0.14, out=height, seed=11)
  hb_id = herringbone(scale=3, ratio=2, grout=0.07, bevel=0.14, out=id, seed=11)
  hb_ori = herringbone(scale=3, ratio=2, grout=0.07, bevel=0.14, out=orient, seed=11)
  grain_h = fbm(mode=perlin, scale=8, octaves=3, gain=0.5, seed=21)
  grain_v = transform(src=grain_h, rotate=90)
  grain = blend(a=grain_h, b=grain_v, mask=hb_ori, mode=mix, opacity=1.0)
  height = blend(a=hb_h, b=grain, mode=mul, opacity=0.18)

  dust = dust_accumulate(src=height, azimuth=90, tilt=0.55, contrast=2.2, crevice_bias=0.45)
  wood_col = color_ramp(src=hb_id, stops=[0.0:#5d3c24, 0.5:#7c5234, 1.0:#a2714c])
  dust_col = color(#b5afa4)
  albedo = blend(a=wood_col, b=dust_col, mask=dust, mode=mix, opacity=0.35)
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.05)
  roughness = levels(src=dust, in_low=0.0, in_high=1.0, out_low=0.38, out_high=0.86)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "72ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "herringbone CPU/GPU height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "dust_accumulate CPU/GPU roughness drift: {r_mae:.5}");
        assert!(a_mae < 0.015, "herringbone+dust CPU/GPU albedo drift: {a_mae:.5}");
    }

    // End-to-end CLI `rugor ops` (exact 72) + `rugor sweep` test
    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 72, "CLI `rugor ops` must list >= 72 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("herringbone")));
    assert!(ops_lines.iter().any(|l| l.starts_with("dust_accumulate")));

    let tmp_dir = std::env::temp_dir().join(format!("rugor_sweep_v1423_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "sweep",
            "--preset",
            "weathered_brick",
            "--param",
            "bricks.damage=0.05,0.25,0.45",
            "--res",
            "64",
            "--backend",
            "cpu",
            "--out",
            tmp_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor sweep");
    assert!(st.status.success(), "rugor sweep failed: {}", String::from_utf8_lossy(&st.stderr));

    let j = parse_json(&String::from_utf8_lossy(&st.stdout)).unwrap();
    assert_eq!(j.get("param").unwrap().as_str(), Some("bricks.damage"));
    assert_eq!(j.get("strip_width").unwrap().as_u64(), Some(196));
    assert_eq!(j.get("strip_height").unwrap().as_u64(), Some(64));
    assert_eq!(j.get("variants").unwrap().as_array().unwrap().len(), 3);

    let png_bytes = fs::read(tmp_dir.join("sweep_albedo.png")).expect("sweep_albedo.png missing");
    let dec = rugor::export::png::decode_png(&png_bytes).unwrap();
    assert_eq!((dec.width, dec.height), (196, 64));
    assert!(tmp_dir.join("sweep_report.json").exists());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_74ops_ripple_and_channel_mix_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 74);

    let dsl = r#"material "zen_ripple_swizzle_74ops" {
  res: 128
  normal_format: opengl
  seed: 74

  rip = ripple(sources=5, freq=9.0, decay=0.45, phase=0.2, seed=74)
  raw_col = color_ramp(src=rip, stops=[0.0:#325874, 0.5:#5b8ca8, 1.0:#94c4da])
  albedo = channel_mix(src=raw_col, r=b, g=g, b=r, gain_r=0.95, gain_g=0.92, gain_b=0.88)
  normal = height_to_normal(src=rip, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=rip, radius=0.025, directions=8, steps=6, strength=1.05)
  roughness = levels(src=rip, in_low=0.0, in_high=1.0, out_low=0.35, out_high=0.18)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: rip
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "74ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "ripple CPU/GPU height drift: {h_mae:.5}");
        assert!(a_mae < 0.015, "channel_mix CPU/GPU albedo drift: {a_mae:.5}");
    }

    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 74, "CLI `rugor ops` must list >= 74 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("ripple")));
    assert!(ops_lines.iter().any(|l| l.starts_with("channel_mix")));
}

#[test]
fn test_preset_26_herringbone_dusted_oak_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 26, "expected >= 26 flagship AAA presets");
    let p = find_preset("herringbone_dusted_oak").expect("preset 26 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 26 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "herringbone_dusted_oak CPU audit failed: {:?}", cpu_rep.issues);
    assert!(cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "herringbone_dusted_oak GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let cc_mae = cpu.clearcoat.as_ref().unwrap().data.iter()
            .zip(gpu.clearcoat.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 26 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 26 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 26 roughness drift: {r_mae:.5}");
        assert!(cc_mae < 0.015, "preset 26 clearcoat drift: {cc_mae:.5}");
    }
}

#[test]
fn test_76ops_crater_and_hex_tile_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 76);

    let dsl = r#"material "lunar_hex_armor_76ops" {
  res: 128
  normal_format: opengl
  seed: 76

  hex_h = hex_tile(scale=6, grout=0.06, bevel=0.14, out=height, seed=76)
  hex_id = hex_tile(scale=6, grout=0.06, bevel=0.14, out=id, seed=76)
  hex_d = hex_tile(scale=6, grout=0.06, bevel=0.14, out=dist, seed=76)
  pits = crater(count=24, radius=0.07, scale_var=0.45, rim_height=0.35, depth=0.75, seed=76)
  height = blend(a=hex_h, b=pits, mode=mul, opacity=0.32)

  albedo = color_ramp(src=hex_id, stops=[0.0:#4a5460, 0.5:#6a7684, 1.0:#8e9aa8])
  normal = height_to_normal(src=height, strength=3.4, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=6, strength=1.08)
  roughness = levels(src=hex_d, in_low=0.0, in_high=1.0, out_low=0.78, out_high=0.36)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "76ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(h_mae < 0.015, "crater+hex_tile CPU/GPU height drift: {h_mae:.5}");
        assert!(a_mae < 0.015, "hex_tile(id) CPU/GPU albedo drift: {a_mae:.5}");
        assert!(r_mae < 0.015, "hex_tile(dist) CPU/GPU roughness drift: {r_mae:.5}");
    }

    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 76, "CLI `rugor ops` must list >= 76 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("crater")));
    assert!(ops_lines.iter().any(|l| l.starts_with("hex_tile")));
}

#[test]
fn test_cli_batch_studio_pipeline_catalog_and_nonzero_on_error() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let base = std::env::temp_dir().join(format!("rugor_batch_cli_v1425_{}", std::process::id()));
    let in_ok = base.join("in_ok");
    let out_ok = base.join("out_ok");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&in_ok).unwrap();

    fs::write(in_ok.join("a_brick.rgm"), find_preset("weathered_brick").unwrap().dsl).unwrap();
    fs::write(in_ok.join("b_titanium.rgm"), find_preset("brushed_titanium").unwrap().dsl).unwrap();

    // 1. Clean batch build with --pack orm --normal-format dx --usda --glb --json
    let ok_res = std::process::Command::new(bin)
        .args([
            "batch",
            in_ok.to_str().unwrap(),
            "--out",
            out_ok.to_str().unwrap(),
            "--res",
            "64",
            "--pack",
            "orm",
            "--normal-format",
            "dx",
            "--usda",
            "--glb",
            "--backend",
            "cpu",
            "--json",
        ])
        .output()
        .expect("run rugor batch ok");
    assert!(ok_res.status.success(), "rugor batch failed: {}", String::from_utf8_lossy(&ok_res.stderr));
    let j = parse_json(&String::from_utf8_lossy(&ok_res.stdout)).unwrap();
    assert_eq!(j.get("total").unwrap().as_u64(), Some(2));
    assert_eq!(j.get("succeeded").unwrap().as_u64(), Some(2));
    assert_eq!(j.get("failed").unwrap().as_u64(), Some(0));
    assert_eq!(j.get("passed_audit").unwrap().as_u64(), Some(2));
    let mats = j.get("materials").unwrap().as_array().unwrap();
    assert_eq!(mats[0].get("stem").unwrap().as_str(), Some("a_brick"));
    assert_eq!(mats[1].get("stem").unwrap().as_str(), Some("b_titanium"));
    assert!(out_ok.join("catalog.json").exists());
    assert!(out_ok.join("a_brick/packed_orm.png").exists());
    assert!(out_ok.join("a_brick/weathered_brick.usda").exists());
    assert!(out_ok.join("b_titanium/brushed_titanium_sphere.glb").exists());

    // 2. Add a syntax-broken .rgm -> must still emit catalog.json without panic, and exit non-zero!
    fs::write(in_ok.join("c_invalid.rgm"), "material \"oops\" { invalid {{{ ").unwrap();
    let out_err = base.join("out_err");
    let err_res = std::process::Command::new(bin)
        .args([
            "batch",
            in_ok.to_str().unwrap(),
            "--out",
            out_err.to_str().unwrap(),
            "--res",
            "64",
            "--no-glb",
            "--backend",
            "cpu",
            "--json",
        ])
        .output()
        .expect("run rugor batch partial fail");
    assert!(!err_res.status.success(), "batch with broken .rgm must exit non-zero for CI");
    let cat_txt = fs::read_to_string(out_err.join("catalog.json")).expect("catalog.json written even on partial failure");
    let cat_j = parse_json(&cat_txt).unwrap();
    assert_eq!(cat_j.get("total").unwrap().as_u64(), Some(3));
    assert_eq!(cat_j.get("succeeded").unwrap().as_u64(), Some(2));
    assert_eq!(cat_j.get("failed").unwrap().as_u64(), Some(1));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_78ops_tri_tile_and_chromatic_shift_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 78);

    let dsl = r#"material "holographic_tri_armor_78ops" {
  res: 128
  normal_format: opengl
  seed: 78

  tri_h = tri_tile(scale=6, grout=0.06, bevel=0.14, out=height, seed=78)
  tri_id = tri_tile(scale=6, grout=0.06, bevel=0.14, out=id, seed=78)
  tri_d = tri_tile(scale=6, grout=0.06, bevel=0.14, out=dist, seed=78)
  raw_col = color_ramp(src=tri_id, stops=[0.0:#3b5278, 0.5:#6a84a8, 1.0:#a6bed8])
  albedo = chromatic_shift(src=raw_col, offset=0.012, angle=25.0)
  normal = height_to_normal(src=tri_h, strength=3.2, kernel=scharr)
  ao = height_to_ao(src=tri_h, radius=0.025, directions=8, steps=6, strength=1.08)
  roughness = levels(src=tri_d, in_low=0.0, in_high=1.0, out_low=0.72, out_high=0.26)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: tri_h
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "78ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(h_mae < 0.015, "tri_tile CPU/GPU height drift: {h_mae:.5}");
        assert!(a_mae < 0.015, "chromatic_shift CPU/GPU albedo drift: {a_mae:.5}");
        assert!(r_mae < 0.015, "tri_tile(dist) CPU/GPU roughness drift: {r_mae:.5}");
    }

    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 78, "CLI `rugor ops` must list >= 78 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("tri_tile")));
    assert!(ops_lines.iter().any(|l| l.starts_with("chromatic_shift")));
}

#[test]
fn test_preset_27_lunar_basalt_regolith_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 28, "expected >= 28 flagship AAA presets");
    let p = find_preset("lunar_basalt_regolith").expect("preset 27 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 27 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "lunar_basalt_regolith CPU audit failed: {:?}", cpu_rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "lunar_basalt_regolith GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 27 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 27 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 27 roughness drift: {r_mae:.5}");
    }
}

#[test]
fn test_preset_28_hex_ceramic_mosaic_cpu_gpu_parity() {
    let p = find_preset("hex_ceramic_mosaic").expect("preset 28 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 28 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "hex_ceramic_mosaic CPU audit failed: {:?}", cpu_rep.issues);
    assert!(cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "hex_ceramic_mosaic GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let cc_mae = cpu.clearcoat.as_ref().unwrap().data.iter()
            .zip(gpu.clearcoat.as_ref().unwrap().data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 28 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 28 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 28 roughness drift: {r_mae:.5}");
        assert!(cc_mae < 0.015, "preset 28 clearcoat drift: {cc_mae:.5}");
    }
}

#[test]
fn test_80ops_milestone_swirl_and_emboss_cpu_gpu_parity() {
    assert!(rugor::dsl::all_op_specs().len() >= 80);

    let dsl = r#"material "embossed_vortex_coin_80ops" {
  res: 128
  normal_format: opengl
  seed: 80

  base_n = fbm(mode=simplex, scale=6, octaves=4, gain=0.55, seed=80)
  vortex = swirl(src=base_n, strength=2.8, radius=0.38, cx=0.5, cy=0.5, tiles=2)
  relief = emboss(src=vortex, angle=45.0, strength=2.4, bias=0.5)
  raw_col = color_ramp(src=relief, stops=[0.0:#584a36, 0.5:#8e7856, 1.0:#ccb388])
  albedo = swirl(src=raw_col, strength=-1.4, radius=0.32, cx=0.5, cy=0.5, tiles=1)
  normal = height_to_normal(src=vortex, strength=3.2, kernel=scharr)
  ao = height_to_ao(src=vortex, radius=0.025, directions=8, steps=6, strength=1.08)
  roughness = levels(src=relief, in_low=0.0, in_high=1.0, out_low=0.68, out_high=0.32)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: vortex
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "80ops CPU audit failed: {:?}", rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let a_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "swirl scalar CPU/GPU drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "emboss CPU/GPU drift: {r_mae:.5}");
        assert!(a_mae < 0.015, "swirl color CPU/GPU drift: {a_mae:.5}");
    }

    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).args(["ops"]).output().expect("rugor ops");
    assert!(ops_out.status.success());
    let ops_lines: Vec<&str> = std::str::from_utf8(&ops_out.stdout).unwrap().lines().collect();
    assert!(ops_lines.len() >= 80, "CLI `rugor ops` must list >= 80 ops");
    assert!(ops_lines.iter().any(|l| l.starts_with("swirl")));
    assert!(ops_lines.iter().any(|l| l.starts_with("emboss")));
}

#[test]
fn test_preset_29_geodesic_tri_armor_cpu_gpu_parity() {
    assert!(PRESETS.len() >= 30, "expected >= 30 flagship AAA presets milestone");
    let p = find_preset("geodesic_tri_armor").expect("preset 29 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 29 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "geodesic_tri_armor CPU audit failed: {:?}", cpu_rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "geodesic_tri_armor GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 29 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 29 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 29 roughness drift: {r_mae:.5}");
    }
}

#[test]
fn test_preset_30_zen_raked_sand_garden_cpu_gpu_parity() {
    let p = find_preset("zen_raked_sand_garden").expect("preset 30 must exist");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset 30 tokens too high: {}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let cpu_rep = audit_pbr_maps(&cpu);
    assert_eq!(cpu_rep.score, 100, "zen_raked_sand_garden CPU audit failed: {:?}", cpu_rep.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let gpu_rep = audit_pbr_maps(&gpu);
        assert_eq!(gpu_rep.score, 100, "zen_raked_sand_garden GPU audit failed: {:?}", gpu_rep.issues);
        let n = cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter())
            .map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        assert!(alb_mae < 0.015, "preset 30 albedo drift: {alb_mae:.5}");
        assert!(h_mae < 0.015, "preset 30 height drift: {h_mae:.5}");
        assert!(r_mae < 0.015, "preset 30 roughness drift: {r_mae:.5}");
    }
}

#[test]
fn test_cli_mix_two_presets_full_channel_height_blend_and_export() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out_dir = std::env::temp_dir().join(format!("rugor_mix_v1428_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);

    let out = std::process::Command::new(bin)
        .args([
            "mix",
            "--preset-a",
            "mossy_cobblestone_paving",
            "--preset-b",
            "weathered_brick",
            "--mask",
            "height",
            "--amount",
            "0.45",
            "--contrast",
            "5.0",
            "--res",
            "64",
            "--pack",
            "orm",
            "--usda",
            "--glb",
            "--backend",
            "cpu",
            "--out",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor mix");
    assert!(out.status.success(), "rugor mix failed: {}", String::from_utf8_lossy(&out.stderr));

    let j = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(j.get("mask_mode").unwrap().as_str(), Some("height"));
    assert_eq!(j.get("width").unwrap().as_u64(), Some(64));
    assert_eq!(j.get("audit").unwrap().get("score").unwrap().as_u64(), Some(100));
    assert!(j.get("tiling").unwrap().get("periodicity_index").is_some());
    assert!(out_dir.join("packed_orm.png").exists());
    assert!(out_dir.join("mossy_cobblestone_paving_mix_weathered_brick.usda").exists());
    assert!(out_dir.join("mossy_cobblestone_paving_mix_weathered_brick_sphere.glb").exists());

    // Decode exported normal map & verify unit length across every pixel!
    let n_bytes = fs::read(out_dir.join("mossy_cobblestone_paving_mix_weathered_brick_normal.png")).unwrap();
    let n_dec = rugor::export::png::decode_png(&n_bytes).unwrap();
    for p in &n_dec.rgba {
        let nx = p[0] * 2.0 - 1.0;
        let ny = p[1] * 2.0 - 1.0;
        let nz = p[2] * 2.0 - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.03, "exported mixed normal non-unit: {len}");
        assert!(nz > 0.0);
    }

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn test_cli_inspect_tiling_repetition_audit_checkerboard_vs_organic() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_tiling_v1428_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let checker_dsl = r#"material "periodic_checker_audit" {
  res: 128
  seed: 1
  h = gradient(mode=checker, scale=4)
  n = height_to_normal(src=h, strength=2.0)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color_ramp(src=h, stops=[0.0:#303030, 1.0:#d0d0d0])
  r = constant(0.5)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
    let organic_dsl = r#"material "organic_fbm_audit" {
  res: 128
  seed: 17
  h = fbm(mode=simplex, scale=3, octaves=4, gain=0.55, warp=0.2)
  n = height_to_normal(src=h, strength=2.5)
  ao = height_to_ao(src=h, radius=0.02, directions=6, steps=4)
  alb = color_ramp(src=h, stops=[0.0:#4a443c, 1.0:#a69d90])
  r = constant(0.65)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
    let p_chk = tmp.join("checker.rgm");
    let p_org = tmp.join("organic.rgm");
    fs::write(&p_chk, checker_dsl).unwrap();
    fs::write(&p_org, organic_dsl).unwrap();

    let out_chk = std::process::Command::new(bin)
        .args(["inspect", p_chk.to_str().unwrap(), "--json"])
        .output()
        .expect("inspect checker");
    assert!(out_chk.status.success());
    let j_chk = parse_json(&String::from_utf8_lossy(&out_chk.stdout)).unwrap();
    let t_chk = j_chk.get("tiling").expect("tiling block present");
    let p_idx_chk = t_chk.get("periodicity_index").unwrap().as_f64().unwrap();
    assert!(p_idx_chk > 0.85, "checkerboard periodicity expected >0.85, got {p_idx_chk}");

    let out_org = std::process::Command::new(bin)
        .args(["inspect", p_org.to_str().unwrap(), "--json"])
        .output()
        .expect("inspect organic");
    assert!(out_org.status.success());
    let j_org = parse_json(&String::from_utf8_lossy(&out_org.stdout)).unwrap();
    let t_org = j_org.get("tiling").expect("tiling block present");
    let p_idx_org = t_org.get("periodicity_index").unwrap().as_f64().unwrap();
    assert!(p_idx_org < 0.45, "organic FBM periodicity expected <0.45, got {p_idx_org}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_atlas_2x2_mixed_rgm_and_presets_exact_pixels_and_manifest() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let base = std::env::temp_dir().join(format!("rugor_atlas_v1429_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // Mix a file .rgm item + `preset:<id>` + bare preset IDs into a 2x2 128x128 atlas!
    let custom_rgm = base.join("custom_brick.rgm");
    fs::write(&custom_rgm, find_preset("weathered_brick").unwrap().dsl).unwrap();
    let items_arg = format!(
        "{},preset:brushed_titanium,walnut_parquet_wood,hex_ceramic_mosaic",
        custom_rgm.display()
    );
    let out_dir = base.join("atlas_out");

    let out = std::process::Command::new(bin)
        .args([
            "atlas",
            "--items",
            &items_arg,
            "--res",
            "64",
            "--cols",
            "2",
            "--pack",
            "orm",
            "--usda",
            "--backend",
            "cpu",
            "--out",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor atlas");
    assert!(out.status.success(), "rugor atlas failed: {}", String::from_utf8_lossy(&out.stderr));

    let j = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(j.get("width").unwrap().as_u64(), Some(128));
    assert_eq!(j.get("height").unwrap().as_u64(), Some(128));
    assert_eq!(j.get("cols").unwrap().as_u64(), Some(2));
    assert_eq!(j.get("rows").unwrap().as_u64(), Some(2));
    let tiles = j.get("tiles").unwrap().as_array().unwrap();
    assert_eq!(tiles.len(), 4);
    assert!(out_dir.join("atlas_manifest.json").exists());
    assert!(out_dir.join("atlas_albedo.png").exists());
    assert!(out_dir.join("atlas_normal.png").exists());
    assert!(out_dir.join("atlas_roughness.png").exists());
    assert!(out_dir.join("atlas_metallic.png").exists());
    assert!(out_dir.join("atlas_ao.png").exists());
    assert!(out_dir.join("atlas_height.png").exists());
    assert!(out_dir.join("packed_orm.png").exists());
    assert!(out_dir.join("atlas.usda").exists());

    // Decode atlas_roughness.png and verify quadrant (1,0) matches standalone brushed_titanium bit-for-bit!
    let atlas_rgh = rugor::export::png::decode_png(&fs::read(out_dir.join("atlas_roughness.png")).unwrap()).unwrap();
    assert_eq!((atlas_rgh.width, atlas_rgh.height), (128, 128));
    let ti_maps = evaluate(&parse_rgm(find_preset("brushed_titanium").unwrap().dsl).unwrap(), Some(64), EvalBackend::Cpu).unwrap();
    for y in 0..64usize {
        for x in 0..64usize {
            let expected = rugor::image::f32_to_u8(ti_maps.roughness.data[y * 64 + x]);
            let got = (atlas_rgh.rgba[y * 128 + (64 + x)][0] * 255.0).round() as u8;
            assert_eq!(got, expected, "atlas quadrant (1,0) roughness mismatch at ({x},{y})");
        }
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_compact_sort_by_preserves_stable_ordering() {
    let mut pairs = vec![(3, "a"), (1, "b"), (2, "c"), (1, "d"), (3, "e"), (0, "f")];
    rugor::compact_sort_by(&mut pairs, |x, y| x.0.cmp(&y.0));
    assert_eq!(
        pairs,
        vec![(0, "f"), (1, "b"), (1, "d"), (2, "c"), (3, "a"), (3, "e")]
    );
}

#[test]
fn test_82ops_milestone_catalog_and_cli_ops() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 82, "v1.4.30+ must expose >= 82 periodic procedural ops");
    for required in ["non_uniform_blur", "non_uniform_dir_blur", "slope_blur"] {
        assert!(
            specs.iter().any(|&(op, _, _)| op == required),
            "missing required op '{required}' in all_op_specs()"
        );
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .arg("ops")
        .output()
        .expect("run rugor ops");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line_cnt = stdout.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(line_cnt >= 82, "`rugor ops` must print >= 82 ops");
    assert!(stdout.contains("non_uniform_blur") && stdout.contains("non_uniform_dir_blur"));
}

#[test]
fn test_82ops_non_uniform_blur_and_dir_blur_cpu_gpu_parity() {
    let dsl = r#"
material "weathered_blur_82ops" {
  res: 128
  seed: 307

  tiles = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.05, bevel=0.04, rand_height=0.25, seed=11)
  bmask = fbm(mode=simplex, scale=3, octaves=3, gain=0.5, seed=29)
  soft_h = non_uniform_blur(src=tiles, blur_map=bmask, radius=6.0)
  dir_h = non_uniform_dir_blur(src=soft_h, blur_map=bmask, angle=30, length=0.04, samples=12)
  base_col = color_ramp(src=tiles, stops=[0:#48423d, 0.5:#7d5240, 1:#a66e54])
  alb_soft = non_uniform_blur(src=base_col, blur_map=bmask, radius=5.0)
  albedo = non_uniform_dir_blur(src=alb_soft, blur_map=bmask, angle=25, length=0.03, samples=10)
  normal = height_to_normal(src=dir_h, strength=2.6, kernel=scharr)
  ao = height_to_ao(src=dir_h, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=dir_h, in_low=0.05, in_high=0.95, out_low=0.82, out_high=0.42)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: dir_h
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 82ops blur graph");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 82ops blur graph");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 82ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "82ops blur graph audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 82ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "82ops non_uniform_blur+dir_blur CPU/GPU height MAE: {h_mae:.5}");
        assert!(alb_mae < 0.015, "82ops non_uniform_blur+dir_blur CPU/GPU albedo MAE: {alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 82ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
        assert_eq!(cpu.albedo.data, cpu2.albedo.data);
    }
}

#[test]
fn test_slope_blur_guide_alias_scalar_color_monotonicity_and_gpu_parity() {
    let make_dsl = |mode: &str| {
        format!(
            r#"
material "slope_blur_{mode}" {{
  res: 128
  seed: 55

  tiles = tile_gen(pattern=brick, tiles_x=4, tiles_y=8, mortar=0.06, bevel=0.03, rand_height=0.2, seed=7)
  guide_n = fbm(mode=perlin, scale=5, octaves=3, gain=0.5, seed=19)
  h = slope_blur(src=tiles, guide=guide_n, intensity=0.04, samples=6, mode={mode})
  col0 = color_ramp(src=tiles, stops=[0:#3e3a36, 0.5:#7c5646, 1:#b07e64])
  albedo = slope_blur(src=col0, guide=guide_n, intensity=0.04, samples=6, mode={mode})
  normal = height_to_normal(src=h, strength=2.4, kernel=scharr)
  ao = height_to_ao(src=h, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=h, in_low=0.05, in_high=0.95, out_low=0.80, out_high=0.45)
  metallic = constant(0.0)

  output {{
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: h
    ao: ao
  }}
}}
"#
        )
    };

    let g_min = parse_rgm(&make_dsl("min")).unwrap();
    let g_blur = parse_rgm(&make_dsl("blur")).unwrap();
    let g_max = parse_rgm(&make_dsl("max")).unwrap();

    let c_min = evaluate(&g_min, Some(128), EvalBackend::Cpu).unwrap();
    let c_blur = evaluate(&g_blur, Some(128), EvalBackend::Cpu).unwrap();
    let c_max = evaluate(&g_max, Some(128), EvalBackend::Cpu).unwrap();

    // Verify 100% pixel monotonicity min <= blur <= max on CPU (Scalar height & Color albedo)
    for i in 0..c_min.height.data.len() {
        assert!(
            c_min.height.data[i] <= c_blur.height.data[i] + 1e-5
                && c_blur.height.data[i] <= c_max.height.data[i] + 1e-5,
            "CPU slope_blur height monotonicity failed at {i}"
        );
        for ch in 0..3 {
            assert!(
                c_min.albedo.data[i][ch] <= c_blur.albedo.data[i][ch] + 1e-5
                    && c_blur.albedo.data[i][ch] <= c_max.albedo.data[i][ch] + 1e-5,
                "CPU slope_blur color monotonicity failed at {i}[{ch}]"
            );
        }
    }

    if rugor::gpu::is_available() {
        let g_min_m = evaluate(&g_min, Some(128), EvalBackend::Gpu).unwrap();
        let g_blur_m = evaluate(&g_blur, Some(128), EvalBackend::Gpu).unwrap();
        let g_max_m = evaluate(&g_max, Some(128), EvalBackend::Gpu).unwrap();

        for (label, c, g) in [("min", &c_min, &g_min_m), ("blur", &c_blur, &g_blur_m), ("max", &c_max, &g_max_m)] {
            let h_mae = c
                .height
                .data
                .iter()
                .zip(g.height.data.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / c.height.data.len() as f32;
            let alb_mae = c
                .albedo
                .data
                .iter()
                .zip(g.albedo.data.iter())
                .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
                .sum::<f32>()
                / c.albedo.data.len() as f32;
            assert!(h_mae < 0.015, "slope_blur({label}) CPU/GPU height MAE: {h_mae:.5}");
            assert!(alb_mae < 0.015, "slope_blur({label}) CPU/GPU color MAE: {alb_mae:.5}");
        }
        for i in 0..g_min_m.height.data.len() {
            assert!(
                g_min_m.height.data[i] <= g_blur_m.height.data[i] + 2e-3
                    && g_blur_m.height.data[i] <= g_max_m.height.data[i] + 2e-3,
                "GPU slope_blur height monotonicity failed at {i}"
            );
        }
    }
}

#[test]
fn test_84ops_milestone_catalog_and_cli_ops() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 84, "v1.4.31+ must expose >= 84 periodic procedural ops");
    for required in ["chevron", "unsharp_mask"] {
        assert!(
            specs.iter().any(|&(op, _, _)| op == required),
            "missing required op '{required}' in all_op_specs()"
        );
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.lines().filter(|l| !l.trim().is_empty()).count() >= 84);
    assert!(stdout.contains("chevron") && stdout.contains("unsharp_mask"));
}

#[test]
fn test_84ops_chevron_and_unsharp_mask_cpu_gpu_parity() {
    let dsl = r#"
material "french_chevron_oak_84ops" {
  res: 128
  seed: 314

  ch_h = chevron(cols=4, rows=6, slope=1.0, grout=0.04, bevel=0.12, out=height, seed=42)
  ch_id = chevron(cols=4, rows=6, slope=1.0, grout=0.04, bevel=0.12, out=id, seed=42)
  ch_side = chevron(cols=4, rows=6, slope=1.0, grout=0.04, bevel=0.12, out=side, seed=42)
  grain = fbm(mode=simplex, scale=10, octaves=3, gain=0.5, seed=7)
  h_mix = blend(a=ch_h, b=grain, mode=mul, opacity=0.18)
  height = unsharp_mask(src=h_mix, radius=3.0, amount=1.2, threshold=0.02)
  col_l = color_ramp(src=ch_id, stops=[0:#6b4e35, 0.5:#8b6646, 1:#a87f5a])
  col_r = color_ramp(src=ch_id, stops=[0:#5e442f, 0.5:#7d5b3e, 1:#9a7351])
  col_mix = blend(a=col_l, b=col_r, mask=ch_side, mode=mix)
  albedo = unsharp_mask(src=col_mix, radius=2.5, amount=1.0, threshold=0.015)
  normal = height_to_normal(src=height, strength=2.6, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=height, in_low=0.05, in_high=0.95, out_low=0.68, out_high=0.35)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 84ops graph");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 84ops graph");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu eval 84ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(
        audit.passed && audit.score == 100,
        "84ops chevron+unsharp_mask audit failed: {}/100 {:?}",
        audit.score,
        audit.issues
    );

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu eval 84ops");
        let h_mae = cpu
            .height
            .data
            .iter()
            .zip(gpu.height.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu
            .albedo
            .data
            .iter()
            .zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>()
            / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "84ops chevron+unsharp_mask CPU/GPU height MAE: {h_mae:.5}");
        assert!(alb_mae < 0.015, "84ops chevron+unsharp_mask CPU/GPU albedo MAE: {alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 84ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
        assert_eq!(cpu.albedo.data, cpu2.albedo.data);
    }
}

#[test]
fn test_all_30_presets_catalog_integrity_and_cli_list() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .arg("presets")
        .output()
        .expect("run rugor presets");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), rugor::presets::PRESETS.len(), "`rugor presets` must list all built-in presets");

    for p in rugor::presets::PRESETS {
        assert!(stdout.contains(p.id), "CLI presets missing '{}'", p.id);
        let g = parse_rgm(p.dsl).unwrap();
        let (opt, rep) = rugor::dsl::optimize_graph_dne(&g).unwrap();
        assert_eq!(rep.removed_nodes.len(), 0, "preset '{}' had dead nodes", p.id);
        assert_eq!(opt.nodes.len(), g.nodes.len());
    }
}

#[test]
fn test_multi_preset_mix_atlas_sweep_boundary_workflows() {
    // 1. Mix 2 distinct presets with noise mask & verify 100/100 audit
    let ga = parse_rgm(find_preset("geodesic_tri_armor").unwrap().dsl).unwrap();
    let gb = parse_rgm(find_preset("zen_raked_sand_garden").unwrap().dsl).unwrap();
    let ma = evaluate(&ga, Some(64), EvalBackend::Cpu).unwrap();
    let mb = evaluate(&gb, Some(64), EvalBackend::Cpu).unwrap();
    let mixed = rugor::mix::mix_pbr_materials(
        &ma,
        &mb,
        &rugor::mix::MixOptions {
            mask_mode: rugor::mix::MixMaskMode::Noise,
            amount: 0.45,
            contrast: 3.5,
            seed: 99,
        },
    )
    .unwrap();
    let m_audit = audit_pbr_maps(&mixed);
    assert!(m_audit.passed && m_audit.score >= 95, "mixed audit failed: {:?}", m_audit.issues);

    // 2. Pack a 3-item horizontal 3x1 trim-sheet strip (192x64)
    let gc = parse_rgm(find_preset("lunar_basalt_regolith").unwrap().dsl).unwrap();
    let mc = evaluate(&gc, Some(64), EvalBackend::Cpu).unwrap();
    let strip = rugor::mix::pack_material_atlas(
        &[
            ("armor".to_string(), ma),
            ("sand".to_string(), mb),
            ("lunar".to_string(), mc),
        ],
        Some(3),
    )
    .unwrap();
    assert_eq!((strip.cols, strip.rows, strip.maps.width, strip.maps.height_px), (3, 1, 192, 64));
    assert_eq!(strip.tiles.len(), 3);

    // 3. Sweep chevron slope across 2 values and verify strip PNG dimensions
    let ch_dsl = r#"
material "chevron_sweep" {
  res: 64
  seed: 1
  ch = chevron(cols=3, rows=4, slope=1.0, grout=0.05, bevel=0.12, out=height, seed=1)
  albedo = color_ramp(src=ch, stops=[0:#443322, 1:#aa8866])
  normal = height_to_normal(src=ch, strength=2.0)
  ao = height_to_ao(src=ch, radius=0.02, directions=6, steps=4, strength=1.0)
  roughness = constant(0.55)
  metallic = constant(0.0)
  output { albedo: albedo normal: normal roughness: roughness metallic: metallic height: ch ao: ao }
}
"#;
    let cg = parse_rgm(ch_dsl).unwrap();
    let sw = rugor::export::run_param_sweep(
        &cg,
        "ch.slope",
        &["0.5".to_string(), "1.8".to_string()],
        64,
        EvalBackend::Cpu,
    )
    .unwrap();
    assert_eq!(sw.entries.len(), 2);
    assert_eq!(sw.strip_width, 64 * 2 + 2);
    assert_eq!(sw.strip_height, 64);
}

#[test]
fn test_86ops_and_32_presets_milestone_catalog() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 86, "v1.4.32+ must expose >= 86 periodic procedural ops");
    assert!(PRESETS.len() >= 32, "v1.4.32+ must ship >= 32 flagship AAA presets");
    for required in ["diamond_plate", "posterize_smooth"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required));
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).count() >= 86);
}

#[test]
fn test_86ops_diamond_plate_and_posterize_smooth_cpu_gpu_parity() {
    let dsl = r#"
material "agate_tread_86ops" {
  res: 128
  seed: 320

  dp = diamond_plate(scale=6, bars=3, length=0.66, width=0.22, bevel=0.25)
  bands = fbm(mode=simplex, scale=4, octaves=4, gain=0.5, seed=19)
  banded_h = posterize_smooth(src=bands, levels=6, softness=0.18)
  height = blend(a=dp, b=banded_h, mode=mix, opacity=0.35)
  col_raw = color_ramp(src=bands, stops=[0:#325852, 0.5:#548a78, 1:#8ec4aa])
  albedo = posterize_smooth(src=col_raw, levels=5, softness=0.15)
  normal = height_to_normal(src=height, strength=2.8, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=height, in_low=0.05, in_high=0.95, out_low=0.72, out_high=0.32)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 86ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 86ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 86ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "86ops audit failed: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 86ops");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "86ops height CPU/GPU MAE: {h_mae:.5}");
        assert!(alb_mae < 0.015, "86ops albedo CPU/GPU MAE: {alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 86ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_preset_31_french_chevron_walnut_cpu_gpu_parity() {
    let p = find_preset("french_chevron_walnut").expect("preset #31 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #31");
    assert!(g.estimated_tokens() < 600, "preset #31 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #31");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #31 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #31");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #31 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #31 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #31 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_32_industrial_diamond_steel_cpu_gpu_parity() {
    let p = find_preset("industrial_diamond_steel").expect("preset #32 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #32");
    assert!(g.estimated_tokens() < 600, "preset #32 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #32");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #32 CPU audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #32");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #32 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #32 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #32 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_88ops_and_33_presets_milestone_catalog() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 88, "v1.4.33+ must expose >= 88 periodic procedural ops");
    assert!(PRESETS.len() >= 33, "v1.4.33+ must ship >= 33 flagship AAA presets");
    for required in ["stained_glass", "crosshatch"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required));
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).count() >= 88);
}

#[test]
fn test_88ops_stained_glass_and_crosshatch_cpu_gpu_parity() {
    let dsl = r#"
material "cathedral_etched_glass_88ops" {
  res: 128
  seed: 330

  sg_h = stained_glass(scale=6, lead_width=0.05, bevel=0.12, jitter=0.82, out=height, seed=42)
  sg_id = stained_glass(scale=6, lead_width=0.05, bevel=0.12, jitter=0.82, out=id, seed=42)
  sg_lead = stained_glass(scale=6, lead_width=0.05, bevel=0.12, jitter=0.82, out=lead, seed=42)
  etch_tone = crosshatch(src=sg_id, cells=16, angle=45, layers=3, line_width=0.25)
  etch_bg = crosshatch(cells=12, angle=30, layers=2, line_width=0.22)
  h1 = blend(a=sg_h, b=sg_lead, mode=max)
  height = blend(a=h1, b=etch_bg, mode=mul, opacity=0.12)
  glass_col = color_ramp(src=sg_id, stops=[0:#2d5a8c, 0.35:#8c3248, 0.7:#c29436, 1:#368468])
  lead_col = color(#3b3e42)
  albedo = blend(a=glass_col, b=lead_col, mask=sg_lead, mode=mix)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=etch_tone, in_low=0.0, in_high=1.0, out_low=0.48, out_high=0.16)
  metallic = levels(src=sg_lead, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.35)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 88ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 88ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 88ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "88ops audit failed: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 88ops");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let r_mae = cpu.roughness.data.iter().zip(gpu.roughness.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.roughness.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "88ops stained_glass+crosshatch height MAE={h_mae:.5}");
        assert!(r_mae < 0.015, "88ops crosshatch(src) roughness MAE={r_mae:.5}");
        assert!(alb_mae < 0.015, "88ops stained_glass albedo MAE={alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 88ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_preset_33_agate_banded_geode_cpu_gpu_parity() {
    let p = find_preset("agate_banded_geode").expect("preset #33 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #33");
    assert!(g.estimated_tokens() < 600, "preset #33 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #33");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #33 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.clearcoat.is_some() && cpu.subsurface.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #33");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #33 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #33 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #33 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_90ops_and_35_presets_double_milestone_catalog() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 90, "v1.4.34+ must expose >= 90 periodic procedural ops");
    assert!(PRESETS.len() >= 35, "v1.4.34+ must ship >= 35 flagship AAA presets");
    for required in ["rivets", "bilateral_blur"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required));
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).count() >= 90);
}

#[test]
fn test_90ops_rivets_and_bilateral_blur_cpu_gpu_parity() {
    let dsl = r#"
material "bolted_bilateral_panel_90ops" {
  res: 128
  seed: 340

  r_hex = rivets(cols=6, rows=6, radius=0.22, shape=hex, recess=0.10, stagger=0.5)
  r_phi = rivets(cols=6, rows=6, radius=0.18, shape=phillips, recess=0.08, stagger=0.0)
  grain = fbm(mode=simplex, scale=18, octaves=3, gain=0.5, seed=17)
  h_noisy = blend(a=r_hex, b=grain, mode=overlay, opacity=0.14)
  height = bilateral_blur(src=h_noisy, radius=3, sigma_spatial=2.0, sigma_range=0.15)
  col_raw = color_ramp(src=r_phi, stops=[0:#4a5864, 0.5:#7c8c98, 1:#b4c0ca])
  albedo = bilateral_blur(src=col_raw, radius=2, sigma_spatial=1.8, sigma_range=0.14)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=height, in_low=0.05, in_high=0.95, out_low=0.62, out_high=0.28)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 90ops");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 90ops");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 90ops");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "90ops audit failed: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 90ops");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "90ops rivets+bilateral_blur height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "90ops bilateral_blur color MAE={alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 90ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_preset_34_cathedral_stained_glass_cpu_gpu_parity() {
    let p = find_preset("cathedral_stained_glass").expect("preset #34 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #34");
    assert!(g.estimated_tokens() < 600, "preset #34 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #34");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #34 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.emissive.is_some() && cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #34");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #34 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #34 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #34 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_35_riveted_aircraft_hull_cpu_gpu_parity() {
    let p = find_preset("riveted_aircraft_hull").expect("preset #35 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #35");
    assert!(g.estimated_tokens() < 600, "preset #35 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #35");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #35 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.anisotropy.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #35");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #35 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #35 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #35 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_93ops_milestone_catalog_and_cli_ops() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 93, "v1.4.35+ must expose >= 93 periodic procedural ops");
    for required in ["carbon_fiber", "circuit_board", "tonemap"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required));
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).count() >= 93);
}

#[test]
fn test_93ops_carbon_fiber_and_tonemap_cpu_gpu_parity() {
    let dsl = r#"
material "twill_carbon_aces_93ops" {
  res: 128
  seed: 351

  cf_h = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=height)
  cf_o = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=orient)
  cf_s = carbon_fiber(scale=12, twill=2, gap=0.06, fibers=6, out=sheen)
  height = tonemap(src=cf_h, mode=reinhard, exposure=1.35, contrast=1.15)
  base_col = color_ramp(src=cf_s, stops=[0:#42474f, 0.5:#545c68, 1:#788292])
  albedo = tonemap(src=base_col, mode=aces, exposure=1.25, contrast=1.05)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=cf_o, in_low=0.0, in_high=1.0, out_low=0.22, out_high=0.34)
  metallic = constant(0.15)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 93ops carbon");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 93ops carbon");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 93ops carbon");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "93ops carbon audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 93ops carbon");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "93ops carbon_fiber+tonemap height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "93ops tonemap(aces) color MAE={alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 93ops");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_93ops_circuit_board_and_exposure_tonemap_cpu_gpu_parity() {
    let dsl = r#"
material "pcb_cyber_panel_93ops" {
  res: 128
  seed: 352

  pcb_h = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=height, seed=42)
  pcb_t = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=traces, seed=42)
  pcb_p = circuit_board(cells=8, trace_width=0.18, pad_radius=0.24, out=pads, seed=42)
  pcb_col = color_ramp(src=pcb_h, stops=[0:#204532, 0.45:#2a6042, 0.75:#b58c44, 1:#d8ba6c])
  albedo = tonemap(src=pcb_col, mode=exposure, exposure=1.4, contrast=1.05)
  normal = height_to_normal(src=pcb_h, strength=2.8, kernel=scharr)
  ao = height_to_ao(src=pcb_h, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=pcb_t, in_low=0.0, in_high=1.0, out_low=0.45, out_high=0.22)
  metallic = levels(src=pcb_p, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.45)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: pcb_h
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 93ops pcb");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 93ops pcb");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 93ops pcb");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "93ops pcb audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 93ops pcb");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "93ops circuit_board height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "93ops circuit_board albedo MAE={alb_mae:.5}");
    } else {
        let cpu2 = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu determin 93ops pcb");
        assert_eq!(cpu.height.data, cpu2.height.data);
    }
}

#[test]
fn test_96ops_and_37_presets_milestone_catalog() {
    let specs = rugor::dsl::all_op_specs();
    assert!(specs.len() >= 96, "v1.4.36+ must expose >= 96 periodic procedural ops");
    assert!(PRESETS.len() >= 37, "v1.4.36+ must ship >= 37 flagship AAA presets");
    for required in ["chainmail", "fan_cobble", "lathe_spin"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required));
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()).count() >= 96);
}

#[test]
fn test_96ops_chainmail_and_lathe_spin_cpu_gpu_parity() {
    let dsl = r#"
material "chainmail_lathe_96ops" {
  res: 128
  seed: 361

  cm_h = chainmail(cols=8, rows=8, wire=0.18, tilt=0.35, out=height)
  cm_m = chainmail(cols=8, rows=8, wire=0.18, tilt=0.35, out=mask)
  spin = lathe_spin(tiles=2, rings=40, noise=0.3, radial=0.25, seed=42)
  height = blend(a=cm_h, b=spin, mode=overlay, opacity=0.18)
  albedo = color_ramp(src=height, stops=[0:#484d54, 0.5:#7c828a, 1:#b8bec6])
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=cm_m, in_low=0.0, in_high=1.0, out_low=0.68, out_high=0.26)
  metallic = levels(src=cm_m, in_low=0.0, in_high=1.0, out_low=0.0, out_high=0.45)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 96ops chainmail");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 96ops chainmail");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 96ops chainmail");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "96ops chainmail audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 96ops chainmail");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        assert!(h_mae < 0.015, "96ops chainmail+lathe_spin height MAE={h_mae:.5}");
    }
}

#[test]
fn test_96ops_fan_cobble_cpu_gpu_parity() {
    let dsl = r#"
material "porphyry_fan_96ops" {
  res: 128
  seed: 362

  fc_h = fan_cobble(scale=4, rings=4, stones=7, grout=0.06, bevel=0.12, out=height, seed=42)
  fc_id = fan_cobble(scale=4, rings=4, stones=7, grout=0.06, bevel=0.12, out=id, seed=42)
  albedo = color_ramp(src=fc_id, stops=[0:#5a4d48, 0.5:#7d6b64, 1:#a08d84])
  normal = height_to_normal(src=fc_h, strength=2.8, kernel=scharr)
  ao = height_to_ao(src=fc_h, radius=0.02, directions=8, steps=5, strength=1.0)
  roughness = levels(src=fc_h, in_low=0.0, in_high=1.0, out_low=0.84, out_high=0.46)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: fc_h
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 96ops fan_cobble");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 96ops fan_cobble");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 96ops fan_cobble");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "96ops fan_cobble audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 96ops fan_cobble");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "96ops fan_cobble height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "96ops fan_cobble id/albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_36_glossy_carbon_fiber_cpu_gpu_parity() {
    let p = find_preset("glossy_carbon_fiber").expect("preset #36 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #36");
    assert!(g.estimated_tokens() < 500, "preset #36 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #36");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #36 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.clearcoat.is_some() && cpu.anisotropy.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #36");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #36 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #36 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #36 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_37_cyber_pcb_motherboard_cpu_gpu_parity() {
    let p = find_preset("cyber_pcb_motherboard").expect("preset #37 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #37");
    assert!(g.estimated_tokens() < 500, "preset #37 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #37");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #37 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #37");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #37 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #37 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #37 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_100ops_and_40_presets_historic_milestone_catalog() {
    let specs = rugor::dsl::all_op_specs();
    assert_eq!(specs.len(), 100, "v1.4.37 must expose EXACT 100 periodic procedural ops");
    assert!(PRESETS.len() >= 42, "v1.4.45 must ship >= 42 flagship AAA presets");
    for required in ["tufted_leather", "rattan_weave", "zellige", "auto_levels"] {
        assert!(specs.iter().any(|&(op, _, _)| op == required), "missing op {required}");
    }
    let bin = env!("CARGO_BIN_EXE_rugor");
    let ops_out = std::process::Command::new(bin).arg("ops").output().expect("run rugor ops");
    assert!(ops_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ops_out.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count(),
        100,
        "CLI `rugor ops` must print exact 100 ops"
    );
    let pre_out = std::process::Command::new(bin).arg("presets").output().expect("run rugor presets");
    assert!(pre_out.status.success());
    let pre_txt = String::from_utf8_lossy(&pre_out.stdout);
    for id in [
        "medieval_chainmail_armor",
        "european_fan_cobble",
        "moroccan_zellige_mosaic",
    ] {
        assert!(pre_txt.contains(id), "CLI `rugor presets` missing {id}");
    }
}

#[test]
fn test_100ops_tufted_leather_and_auto_levels_cpu_gpu_parity() {
    let dsl = r#"
material "chesterfield_tufted_100ops" {
  res: 128
  seed: 371

  tuft = tufted_leather(cols=6, rows=6, puff=0.8, crease=0.35, button=0.14)
  narrow = levels(src=tuft, in_low=0.0, in_high=1.0, out_low=0.30, out_high=0.70)
  height = auto_levels(src=narrow, low_clip=0.0, high_clip=1.0)
  raw_col = color_ramp(src=height, stops=[0:#3e2418, 0.5:#5c3524, 1:#7d4a34])
  albedo_hi = auto_levels(src=raw_col, low_clip=0.02, high_clip=0.98)
  albedo = blend(a=raw_col, b=albedo_hi, mode=mix, opacity=0.35)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=5, strength=1.1)
  roughness = levels(src=height, in_low=0.0, in_high=1.0, out_low=0.62, out_high=0.28)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 100ops tufted_leather");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 100ops tufted_leather");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 100ops tufted_leather");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "100ops tufted audit: {}/100 {:?}", audit.score, audit.issues);
    let (hmin, hmax, _, _) = cpu.height.min_max_mean_std();
    assert!(hmin < 0.01 && hmax > 0.99, "auto_levels must normalize height to [0,1]: {hmin}..{hmax}");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 100ops tufted_leather");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "100ops tufted_leather+auto_levels height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "100ops auto_levels(Color) albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_100ops_rattan_weave_and_zellige_cpu_gpu_parity() {
    let dsl = r#"
material "rattan_zellige_100ops" {
  res: 128
  seed: 372

  rat = rattan_weave(scale=8, strip=0.65, bevel=0.2, over=2)
  zel_h = zellige(scale=4, grout=0.05, bevel=0.12, out=height, seed=42)
  zel_id = zellige(scale=4, grout=0.05, bevel=0.12, out=id, seed=42)
  zel_m = zellige(scale=4, grout=0.05, bevel=0.12, out=mask, seed=42)
  height = blend(a=zel_h, b=rat, mask=zel_m, mode=mix, opacity=0.45)
  c_star = color_ramp(src=zel_id, stops=[0:#2d658c, 1:#4798a8])
  c_cross = color_ramp(src=rat, stops=[0:#6b5234, 1:#b89464])
  albedo = blend(a=c_cross, b=c_star, mask=zel_m, mode=mix)
  normal = height_to_normal(src=height, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=height, radius=0.025, directions=8, steps=5, strength=1.05)
  roughness = levels(src=zel_m, in_low=0.0, in_high=1.0, out_low=0.68, out_high=0.24)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: height
    ao: ao
  }
}
"#;
    let g = parse_rgm(dsl).expect("parse 100ops rattan_zellige");
    let g_rt = parse_rgm(&g.to_dsl()).expect("roundtrip 100ops rattan_zellige");
    let cpu = evaluate(&g_rt, Some(128), EvalBackend::Cpu).expect("cpu 100ops rattan_zellige");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "100ops rattan+zellige audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g_rt, Some(128), EvalBackend::Gpu).expect("gpu 100ops rattan_zellige");
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "100ops rattan+zellige height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "100ops rattan+zellige albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_38_medieval_chainmail_armor_cpu_gpu_parity() {
    let p = find_preset("medieval_chainmail_armor").expect("preset #38 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #38");
    assert!(g.estimated_tokens() < 550, "preset #38 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #38");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #38 CPU audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #38");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #38 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #38 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #38 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_39_european_fan_cobble_cpu_gpu_parity() {
    let p = find_preset("european_fan_cobble").expect("preset #39 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #39");
    assert!(g.estimated_tokens() < 550, "preset #39 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #39");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #39 CPU audit: {}/100 {:?}", audit.score, audit.issues);

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #39");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #39 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #39 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #39 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_40_moroccan_zellige_mosaic_cpu_gpu_parity() {
    let p = find_preset("moroccan_zellige_mosaic").expect("preset #40 missing");
    let g = parse_rgm(p.dsl).expect("parse preset #40");
    assert!(g.estimated_tokens() < 550, "preset #40 tokens={}", g.estimated_tokens());
    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).expect("cpu preset #40");
    let audit = audit_pbr_maps(&cpu);
    assert!(audit.passed && audit.score == 100, "preset #40 CPU audit: {}/100 {:?}", audit.score, audit.issues);
    assert!(cpu.clearcoat.is_some());

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).expect("gpu preset #40");
        let g_audit = audit_pbr_maps(&gpu);
        assert!(g_audit.passed && g_audit.score == 100, "preset #40 GPU audit: {}/100 {:?}", g_audit.score, g_audit.issues);
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / cpu.height.data.len() as f32;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / cpu.albedo.data.len() as f32;
        assert!(h_mae < 0.015, "preset #40 height MAE={h_mae:.5}");
        assert!(alb_mae < 0.015, "preset #40 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_all_40_presets_catalog_integrity_and_fast_smoke_eval() {
    assert_eq!(PRESETS.len(), 42);
    let mut seen = std::collections::HashSet::new();
    for p in PRESETS {
        assert!(seen.insert(p.id), "duplicate preset {}", p.id);
        assert!(!p.category.is_empty() && !p.summary.is_empty());
        let g = parse_rgm(p.dsl).unwrap_or_else(|e| panic!("preset {} parse failed: {e}", p.id));
        let stats = g.inspect_stats(None).unwrap_or_else(|e| panic!("preset {} inspect failed: {e}", p.id));
        assert_eq!(stats.dead_nodes, 0, "preset {} has dead nodes", p.id);
        assert!(stats.estimated_tokens < 700, "preset {} tokens={}", p.id, stats.estimated_tokens);
    }
    // Smoke-verify all 3 new milestone presets via wasm_api zero-I/O JSON pipeline
    for id in ["medieval_chainmail_armor", "european_fan_cobble", "moroccan_zellige_mosaic"] {
        let p = find_preset(id).unwrap();
        let json = rugor::wasm_api::synthesize_and_audit_json(p.dsl, 64).expect("wasm_api eval");
        assert!(json.contains("\"score\": 100") || json.contains("\"score\":100"), "preset {id} wasm_api audit failed: {json}");
    }
}

fn assert_mtlx_xml_balanced(xml: &str) {
    let mut stack: Vec<String> = Vec::new();
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let end = xml[i..].find('>').expect("unclosed XML tag") + i;
            let inner = xml[i + 1..end].trim();
            if inner.starts_with('?') || inner.starts_with("!--") {
                i = end + 1;
                continue;
            }
            if let Some(closing) = inner.strip_prefix('/') {
                let top = stack.pop().expect("unexpected closing tag");
                assert_eq!(top, closing.trim(), "mismatched XML tag");
            } else if !inner.ends_with('/') {
                let tag = inner.split_whitespace().next().unwrap_or("");
                assert!(!tag.is_empty());
                stack.push(tag.to_string());
            }
            i = end + 1;
        } else {
            i += 1;
        }
    }
    assert!(stack.is_empty(), "unclosed XML tags: {:?}", stack);
}

#[test]
fn test_mtlx_clearcoat_presets_moroccan_zellige_and_glossy_carbon() {
    for id in ["moroccan_zellige_mosaic", "glossy_carbon_fiber"] {
        let p = find_preset(id).unwrap();
        let xml = rugor::wasm_api::export_mtlx_string(p.dsl, 64).expect("export_mtlx_string");
        assert_mtlx_xml_balanced(&xml);
        assert!(xml.contains("img_clearcoat"), "{id} missing img_clearcoat");
        assert!(xml.contains("name=\"coat\" type=\"float\""), "{id} standard_surface missing coat");
        assert!(xml.contains("name=\"coat_roughness\" type=\"float\""), "{id} missing coat_roughness");
        assert!(xml.contains("name=\"coat_weight\" type=\"float\""), "{id} open_pbr missing coat_weight");
        assert!(xml.contains(&format!("MAT_STD_{id}")), "{id} missing MAT_STD binding");
    }
    // glossy_carbon_fiber also exports anisotropy
    let cf_xml = rugor::wasm_api::export_mtlx_string(
        find_preset("glossy_carbon_fiber").unwrap().dsl,
        64,
    )
    .unwrap();
    assert!(cf_xml.contains("img_anisotropy"));
    assert!(cf_xml.contains("name=\"specular_anisotropy\""));
    assert!(cf_xml.contains("name=\"specular_roughness_anisotropy\""));
}

#[test]
fn test_mtlx_subsurface_presets_agate_geode_and_kintsugi_porcelain() {
    for id in ["agate_banded_geode", "kintsugi_cracked_porcelain"] {
        let p = find_preset(id).unwrap();
        let xml = rugor::wasm_api::export_mtlx_string(p.dsl, 64).expect("export_mtlx_string");
        assert_mtlx_xml_balanced(&xml);
        assert!(xml.contains("img_subsurface"), "{id} missing img_subsurface");
        assert!(xml.contains("name=\"subsurface\" type=\"float\""), "{id} standard_surface missing subsurface");
        assert!(xml.contains("name=\"subsurface_scale\" type=\"float\""), "{id} missing subsurface_scale");
        assert!(xml.contains("name=\"subsurface_color\" type=\"color3\""), "{id} missing subsurface_color");
        assert!(xml.contains("name=\"subsurface_weight\" type=\"float\""), "{id} open_pbr missing subsurface_weight");
        assert!(xml.contains("name=\"subsurface_radius_scale\" type=\"float\""), "{id} missing subsurface_radius_scale");
    }
}

#[test]
fn test_mtlx_anisotropy_preset_riveted_aircraft_hull() {
    let p = find_preset("riveted_aircraft_hull").unwrap();
    let xml = rugor::wasm_api::export_mtlx_string(p.dsl, 64).expect("export_mtlx_string");
    assert_mtlx_xml_balanced(&xml);
    assert!(xml.contains("img_anisotropy"));
    assert!(xml.contains("out_anisotropy"));
    assert!(xml.contains("name=\"specular_anisotropy\" type=\"float\""));
    assert!(xml.contains("name=\"specular_roughness_anisotropy\" type=\"float\""));
}

#[test]
fn test_mtlx_emissive_presets_cathedral_glass_and_pool_caustics() {
    for id in ["cathedral_stained_glass", "pool_caustics_mosaic"] {
        let p = find_preset(id).unwrap();
        let xml = rugor::wasm_api::export_mtlx_string(p.dsl, 64).expect("export_mtlx_string");
        assert_mtlx_xml_balanced(&xml);
        assert!(xml.contains("img_emissive"), "{id} missing img_emissive");
        assert!(xml.contains("name=\"emission\" type=\"float\" value=\"1.0\""), "{id} standard_surface missing emission");
        assert!(xml.contains("name=\"emission_color\" type=\"color3\""), "{id} missing emission_color");
        assert!(xml.contains("name=\"emission_luminance\" type=\"float\""), "{id} open_pbr missing emission_luminance");
        assert!(xml.contains("name=\"coat\" type=\"float\""), "{id} missing coat");
    }
}

#[test]
fn test_cli_build_mtlx_full_extended_pbr_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_mtlx_v1438_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    for (preset, must_have) in [
        ("moroccan_zellige_mosaic", &["name=\"coat\"", "name=\"coat_roughness\"", "MAT_STD_moroccan_zellige_mosaic"][..]),
        ("agate_banded_geode", &["name=\"subsurface\"", "name=\"subsurface_scale\"", "name=\"coat\""][..]),
        ("cathedral_stained_glass", &["name=\"emission\"", "name=\"emission_color\"", "name=\"coat\""][..]),
    ] {
        let out_dir = tmp.join(preset);
        let st = std::process::Command::new(bin)
            .args([
                "build",
                "--preset",
                preset,
                "-r",
                "64",
                "--mtlx",
                "--no-glb",
                "--backend",
                "cpu",
                "-o",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run rugor build --mtlx");
        assert!(st.status.success(), "CLI mtlx {preset} failed: {}", String::from_utf8_lossy(&st.stderr));
        let xml = fs::read_to_string(out_dir.join(format!("{preset}.mtlx"))).expect("read .mtlx");
        assert_mtlx_xml_balanced(&xml);
        for tok in must_have {
            assert!(xml.contains(tok), "{preset}.mtlx missing {tok}");
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_validate_recursive_dir_pass_and_nonzero_exit_on_violations() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_validate_v1439_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let sub_a = tmp.join("clean").join("stone");
    let sub_b = tmp.join("clean").join("metal");
    fs::create_dir_all(&sub_a).unwrap();
    fs::create_dir_all(&sub_b).unwrap();

    fs::write(
        sub_a.join("brick.rgm"),
        find_preset("weathered_brick").unwrap().dsl,
    )
    .unwrap();
    fs::write(
        sub_b.join("titanium.rgm"),
        find_preset("brushed_titanium").unwrap().dsl,
    )
    .unwrap();

    // 1. Clean recursive directory -> exits 0 with valid JSON report
    let ok = std::process::Command::new(bin)
        .args([
            "validate",
            tmp.join("clean").to_str().unwrap(),
            "--res",
            "64",
            "--min-score",
            "90",
            "--max-dead-nodes",
            "0",
            "--max-periodicity",
            "0.95",
            "--backend",
            "cpu",
            "--json",
        ])
        .output()
        .expect("run rugor validate clean dir");
    assert!(
        ok.status.success(),
        "clean dir should pass: {}",
        String::from_utf8_lossy(&ok.stdout)
    );
    let j_ok = parse_json(&String::from_utf8_lossy(&ok.stdout)).unwrap();
    assert_eq!(j_ok.get("total").unwrap().as_u64(), Some(2));
    assert_eq!(j_ok.get("passed").unwrap().as_u64(), Some(2));
    assert_eq!(j_ok.get("all_passed").unwrap().as_bool(), Some(true));

    // 2. Inject a broken/dead-node material -> MUST exit non-zero (CI fail) and list concrete violations!
    let bad_dsl = r#"material "ci_offender" {
  res: 64
  h = fbm(mode=simplex, scale=4, octaves=3)
  dead_junk = perlin(scale=6)
  alb = color(#ffffff)
  n = height_to_normal(src=h, strength=2.0)
  ao = constant(0.01)
  r = constant(0.01)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
    let bad_path = sub_b.join("offender.rgm");
    fs::write(&bad_path, bad_dsl).unwrap();

    let fail = std::process::Command::new(bin)
        .args([
            "validate",
            tmp.join("clean").to_str().unwrap(),
            "--res",
            "64",
            "--min-score",
            "90",
            "--max-dead-nodes",
            "0",
            "--strict",
            "--backend",
            "cpu",
            "--json",
        ])
        .output()
        .expect("run rugor validate failing dir");
    assert!(!fail.status.success(), "dir with offending material MUST exit non-zero");
    let j_fail = parse_json(&String::from_utf8_lossy(&fail.stdout)).unwrap();
    assert_eq!(j_fail.get("total").unwrap().as_u64(), Some(3));
    assert_eq!(j_fail.get("failed").unwrap().as_u64(), Some(1));
    assert_eq!(j_fail.get("all_passed").unwrap().as_bool(), Some(false));

    // 3. Single file validation works directly
    let single = std::process::Command::new(bin)
        .args([
            "validate",
            sub_a.join("brick.rgm").to_str().unwrap(),
            "--res",
            "64",
            "--backend",
            "cpu",
        ])
        .output()
        .expect("run rugor validate single file");
    assert!(single.status.success());
    let txt = String::from_utf8_lossy(&single.stdout);
    assert!(txt.contains("1/1 PASSED") && txt.contains("[PASS]"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_validate_all_presets_40_pass_and_json_report() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .args([
            "validate",
            "--all-presets",
            "--res",
            "64",
            "--min-score",
            "95",
            "--max-dead-nodes",
            "0",
            "--max-periodicity",
            "1.0",
            "--backend",
            "cpu",
            "--json",
        ])
        .output()
        .expect("run rugor validate --all-presets");
    assert!(
        out.status.success(),
        "validate --all-presets failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let j = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(j.get("total").unwrap().as_u64(), Some(42));
    assert_eq!(j.get("passed").unwrap().as_u64(), Some(42));
    assert_eq!(j.get("failed").unwrap().as_u64(), Some(0));
    assert_eq!(j.get("all_passed").unwrap().as_bool(), Some(true));
}

#[test]
fn test_cli_html_viewer_upgraded_split_wipe_env_and_tiling_zero_cdn() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_html_v1439_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "moroccan_zellige_mosaic",
            "-r",
            "64",
            "--html",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --html");
    assert!(st.status.success(), "CLI --html failed: {}", String::from_utf8_lossy(&st.stderr));

    let html = fs::read_to_string(tmp.join("moroccan_zellige_mosaic_viewer.html"))
        .expect("read viewer html");
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(!html.contains("http://") && !html.contains("https://"), "must be zero-CDN offline HTML5");
    assert!(html.contains("Split-Wipe") && html.contains("id=\"wipe-line\"") && html.contains("u_sw_pos"));
    assert!(html.contains("Studio") && html.contains("Outdoor") && html.contains("Warm") && html.contains("u_env"));
    assert!(html.contains("setTile(1)") && html.contains("setTile(2)") && html.contains("setTile(3)"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_fmt_check_write_optimize_and_bit_exact_eval() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_fmt_v1440_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let rgm_path = tmp.join("unformatted.rgm");

    let unformatted = r#"material "fmt_opt_demo" {
res: 64
seed: 40
normal_format: opengl
alb = color_ramp(stops=[1.0:#b8b0a0, 0.0:#4a443c], src=h)
n = height_to_normal(strength=3.0, src=h)
ao = height_to_ao(steps=4, directions=6, radius=0.025, src=h)
r = constant(0.55)
m = constant(0.0)
dead_branch = voronoi(scale=6, mode=f1)
h_dup = fbm(octaves=3, mode=simplex, scale=4)
h = fbm(scale=4, mode=simplex, octaves=3)
h_final = blend(b=h_dup, a=h, mode=mix, opacity=0.5)
output { ao: ao  height: h_final  metallic: m  roughness: r  normal: n  albedo: alb }
}"#;
    fs::write(&rgm_path, unformatted).unwrap();

    // 1. --check on unformatted file MUST fail with non-zero exit code
    let chk1 = std::process::Command::new(bin)
        .args(["fmt", rgm_path.to_str().unwrap(), "--check"])
        .output()
        .expect("run rugor fmt --check");
    assert!(!chk1.status.success(), "unformatted file must fail --check");

    // Evaluate original before rewrite
    let before = evaluate(&parse_rgm(unformatted).unwrap(), Some(64), EvalBackend::Cpu).unwrap();

    // 2. Rewrite in place with `-w --optimize`
    let wr = std::process::Command::new(bin)
        .args(["fmt", rgm_path.to_str().unwrap(), "--optimize", "-w"])
        .output()
        .expect("run rugor fmt --optimize -w");
    assert!(wr.status.success(), "fmt -w failed: {}", String::from_utf8_lossy(&wr.stderr));

    let rewritten = fs::read_to_string(&rgm_path).unwrap();
    assert!(!rewritten.contains("dead_branch"));
    assert!(!rewritten.contains("h_dup"));

    // 3. Second `--check` MUST succeed (strict idempotency!)
    let chk2 = std::process::Command::new(bin)
        .args(["fmt", rgm_path.to_str().unwrap(), "--check"])
        .output()
        .expect("run rugor fmt --check after -w");
    assert!(chk2.status.success(), "formatted file must pass --check");

    // 4. Bit-exact per-pixel equivalence across ALL PBR channels!
    let after = evaluate(&parse_rgm(&rewritten).unwrap(), Some(64), EvalBackend::Cpu).unwrap();
    assert_eq!(before.albedo.data, after.albedo.data);
    assert_eq!(before.normal.data, after.normal.data);
    assert_eq!(before.roughness.data, after.roughness.data);
    assert_eq!(before.metallic.data, after.metallic.data);
    assert_eq!(before.height.data, after.height.data);
    assert_eq!(before.ao.data, after.ao.data);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_ir_bidirectional_roundtrip_and_bit_exact_eval() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_ir_v1440_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Sample diverse presets spanning core + all 4 extended PBR channels (clearcoat, subsurface, anisotropy, emissive)
    for id in [
        "weathered_brick",
        "moroccan_zellige_mosaic",
        "agate_banded_geode",
        "glossy_carbon_fiber",
        "cathedral_stained_glass",
        "medieval_chainmail_armor",
    ] {
        let ir_path = tmp.join(format!("{id}.ir.json"));
        let dsl_path = tmp.join(format!("{id}.roundtrip.rgm"));

        let st_to_ir = std::process::Command::new(bin)
            .args(["ir", "--preset", id, "-o", ir_path.to_str().unwrap()])
            .output()
            .expect("run rugor ir --preset");
        assert!(st_to_ir.status.success(), "ir export {id} failed: {}", String::from_utf8_lossy(&st_to_ir.stderr));

        let ir_txt = fs::read_to_string(&ir_path).unwrap();
        let ir_j = parse_json(&ir_txt).unwrap();
        assert_eq!(ir_j.get("version").unwrap().as_u64(), Some(1));
        assert!(ir_j.get("nodes").unwrap().as_array().unwrap().len() >= 6);
        assert!(ir_j.get("outputs").unwrap().get("albedo").is_some());

        let st_to_dsl = std::process::Command::new(bin)
            .args([
                "ir",
                "--from-ir",
                ir_path.to_str().unwrap(),
                "--to-dsl",
                "-o",
                dsl_path.to_str().unwrap(),
            ])
            .output()
            .expect("run rugor ir --from-ir --to-dsl");
        assert!(st_to_dsl.status.success(), "ir->dsl {id} failed: {}", String::from_utf8_lossy(&st_to_dsl.stderr));

        let orig_g = parse_rgm(find_preset(id).unwrap().dsl).unwrap();
        let rt_g = parse_rgm(&fs::read_to_string(&dsl_path).unwrap()).unwrap();
        assert_eq!(orig_g.nodes.len(), rt_g.nodes.len());

        let m0 = evaluate(&orig_g, Some(64), EvalBackend::Cpu).unwrap();
        let m1 = evaluate(&rt_g, Some(64), EvalBackend::Cpu).unwrap();
        assert_eq!(m0.albedo.data, m1.albedo.data, "{id} IR roundtrip albedo drifted");
        assert_eq!(m0.normal.data, m1.normal.data, "{id} IR roundtrip normal drifted");
        assert_eq!(m0.roughness.data, m1.roughness.data, "{id} IR roundtrip roughness drifted");
        assert_eq!(m0.metallic.data, m1.metallic.data, "{id} IR roundtrip metallic drifted");
        assert_eq!(m0.height.data, m1.height.data, "{id} IR roundtrip height drifted");
        assert_eq!(m0.ao.data, m1.ao.data, "{id} IR roundtrip ao drifted");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_ir_json_all_arg_variants_stops_curve_color_and_non_square() {
    let dsl = r#"material "all_arg_variants_trim" {
  res: 128x64
  normal_format: directx
  seed: 404

  base = fbm(mode=simplex, scale=6, octaves=3, gain=0.55)
  curved = curve(src=base, points=[0.0:0.1, 0.45:0.7, 1.0:0.95])
  col_a = color_ramp(src=curved, stops=[0.0:#3a424c, 0.5:#76828e, 1.0:#c4ced8])
  col_b = color(#a86c44)
  albedo = blend(a=col_a, b=col_b, mask=base, mode=mix, opacity=0.35)
  normal = height_to_normal(src=curved, strength=3.0, kernel=scharr)
  ao = height_to_ao(src=curved, radius=0.025, directions=8, steps=5)
  roughness = constant(0.45)
  metallic = constant(0.0)

  output {
    albedo: albedo
    normal: normal
    roughness: roughness
    metallic: metallic
    height: curved
    ao: ao
  }
}"#;
    let g0 = parse_rgm(dsl).unwrap();
    let ir = rugor::dsl::graph_to_ir_json(&g0).unwrap();
    let g1 = rugor::dsl::ir_json_to_graph(&ir).unwrap();
    assert_eq!((g1.width, g1.height), (128, 64));
    assert_eq!(g1.normal_format, rugor::image::NormalFormat::DirectX);
    let m0 = evaluate(&g0, None, EvalBackend::Cpu).unwrap();
    let m1 = evaluate(&g1, None, EvalBackend::Cpu).unwrap();
    assert_eq!(m0.albedo.data, m1.albedo.data);
    assert_eq!(m0.normal.data, m1.normal.data);
    assert_eq!(m0.height.data, m1.height.data);
}

#[test]
fn test_cli_search_presets_query_has_channel_and_json() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .args(["search", "ceramic", "--has", "clearcoat", "--json"])
        .output()
        .expect("run rugor search");
    assert!(out.status.success(), "rugor search failed: {}", String::from_utf8_lossy(&out.stderr));
    let j = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
    let arr = j.get("presets").unwrap().as_array().unwrap();
    assert!(arr.len() >= 2);
    assert!(arr.iter().any(|p| p.get("id").unwrap().as_str() == Some("moroccan_zellige_mosaic")));

    let out_txt = std::process::Command::new(bin)
        .args(["search", "--has", "emissive"])
        .output()
        .expect("run rugor search text");
    assert!(out_txt.status.success());
    let txt = String::from_utf8_lossy(&out_txt.stdout);
    assert!(txt.contains("cathedral_stained_glass") && txt.contains("pool_caustics_mosaic"));
}

#[test]
fn test_cli_match_photo_png_self_hit_top1_over_98_percent() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_match_v1441_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    for preset in ["moroccan_zellige_mosaic", "cyber_pcb_motherboard"] {
        let pdir = tmp.join(preset);
        let bld = std::process::Command::new(bin)
            .args([
                "build",
                "--preset",
                preset,
                "-r",
                "64",
                "--no-glb",
                "--backend",
                "cpu",
                "-o",
                pdir.to_str().unwrap(),
            ])
            .output()
            .expect("build preset albedo for match");
        assert!(bld.status.success());

        let alb_png = pdir.join(format!("{preset}_albedo.png"));
        let m_out = std::process::Command::new(bin)
            .args([
                "match",
                alb_png.to_str().unwrap(),
                "--top",
                "3",
                "--res",
                "64",
                "--json",
            ])
            .output()
            .expect("run rugor match");
        assert!(m_out.status.success(), "rugor match failed: {}", String::from_utf8_lossy(&m_out.stderr));
        let j = parse_json(&String::from_utf8_lossy(&m_out.stdout)).unwrap();
        let list = j.get("matches").unwrap().as_array().unwrap();
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].get("id").unwrap().as_str(), Some(preset), "Top-1 self-hit failed for {preset}: {j:?}");
        let sim = list[0].get("similarity").unwrap().as_f64().unwrap();
        assert!(sim > 98.0, "expected >98% self-hit similarity for {preset}, got {sim:.2}%");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_build_obj_relief_mesh_end_to_end_topology_and_normals() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_obj_v1441_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "weathered_brick",
            "-r",
            "64",
            "--obj",
            "--mesh-res",
            "32",
            "--disp-scale",
            "0.10",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --obj");
    assert!(st.status.success(), "CLI --obj failed: {}", String::from_utf8_lossy(&st.stderr));

    let obj = fs::read_to_string(tmp.join("weathered_brick_relief.obj")).expect("read _relief.obj");
    let expected_v = 33 * 33;
    let expected_f = 2 * 32 * 32;
    let mut v_cnt = 0usize;
    let mut vn_cnt = 0usize;
    let mut f_cnt = 0usize;
    let mut max_y = 0.0f32;
    for line in obj.lines() {
        if let Some(r) = line.strip_prefix("v ") {
            let ns: Vec<f32> = r.split_whitespace().map(|s| s.parse().unwrap()).collect();
            assert_eq!(ns.len(), 3);
            assert!((0.0..=0.1001).contains(&ns[1]));
            max_y = max_y.max(ns[1]);
            v_cnt += 1;
        } else if let Some(r) = line.strip_prefix("vn ") {
            let ns: Vec<f32> = r.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let len = (ns[0] * ns[0] + ns[1] * ns[1] + ns[2] * ns[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-3);
            vn_cnt += 1;
        } else if line.starts_with("f ") {
            f_cnt += 1;
        }
    }
    assert_eq!(v_cnt, expected_v);
    assert_eq!(vn_cnt, expected_v);
    assert_eq!(f_cnt, expected_f);
    assert!(max_y > 0.05, "relief mesh must exhibit real displacement: max_y={max_y}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_build_stl_closed_manifold_euler_2_and_positive_volume() {
    use std::collections::BTreeMap;

    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_stl_v1442_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "weathered_brick",
            "-r",
            "64",
            "--stl",
            "--mesh-res",
            "20",
            "--size-mm",
            "40",
            "--disp-mm",
            "4.0",
            "--base-mm",
            "2.5",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --stl");
    assert!(
        st.status.success(),
        "CLI --stl failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    let bytes = fs::read(tmp.join("weathered_brick_relief.stl")).expect("read _relief.stl");
    let n = 20usize;
    let expected_tris = 2 * n * n + 12 * n;
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    assert_eq!(tri_count, expected_tris);
    assert_eq!(bytes.len(), 84 + 50 * tri_count);

    let read_f32 = |off: usize| -> f32 {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let mut verts: BTreeMap<[u32; 3], usize> = BTreeMap::new();
    let mut edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut vol6 = 0.0f64;

    for t in 0..tri_count {
        let base = 84 + t * 50;
        let mut pts = [[0.0f32; 3]; 3];
        let mut ids = [0usize; 3];
        for k in 0..3 {
            let po = base + 12 + k * 12;
            let p = [read_f32(po), read_f32(po + 4), read_f32(po + 8)];
            pts[k] = p;
            let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            let nid = verts.len();
            ids[k] = *verts.entry(key).or_insert(nid);
        }
        for &(u, v) in &[(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
            *edges.entry((u, v)).or_insert(0) += 1;
        }
        let a = [pts[0][0] as f64, pts[0][1] as f64, pts[0][2] as f64];
        let b = [pts[1][0] as f64, pts[1][1] as f64, pts[1][2] as f64];
        let c = [pts[2][0] as f64, pts[2][1] as f64, pts[2][2] as f64];
        vol6 += a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    for (&(u, v), &cnt) in &edges {
        assert_eq!(cnt, 1, "duplicate directed edge ({u}, {v})");
        assert_eq!(edges.get(&(v, u)).copied(), Some(1), "missing twin ({v}, {u})");
    }
    let v_cnt = verts.len();
    let e_cnt = edges.len() / 2;
    assert_eq!(v_cnt as isize - e_cnt as isize + tri_count as isize, 2);
    let vol = vol6 / 6.0;
    // Slab base volume alone is 40*40*2.5 = 4000 mm^3; upper bound is 40*40*(2.5+4.0) = 10400 mm^3
    assert!(vol > 4000.0 && vol < 10400.0, "unexpected relief solid volume: {vol:.2} mm^3");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_match_emit_rgm_auto_tinted_recompiles_and_matches_photo_color() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_emit_rgm_v1442_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Synthesize a hue/lightness-shifted photo PNG based on weathered_brick
    let base_g = parse_rgm(find_preset("weathered_brick").unwrap().dsl).unwrap();
    let base_maps = evaluate(&base_g, Some(64), EvalBackend::Cpu).unwrap();
    let shifted = rugor::cpu::filters::hsl_adjust(&base_maps.albedo, -42.0, 1.3, 0.12, 1.0, 0.0);
    let mean_rgb = |buf: &rugor::image::ColorBuf| -> [f32; 3] {
        let n = buf.data.len() as f32;
        let mut s = [0.0f32; 3];
        for px in &buf.data {
            s[0] += px[0];
            s[1] += px[1];
            s[2] += px[2];
        }
        [s[0] / n, s[1] / n, s[2] / n]
    };
    let dist = |a: [f32; 3], b: [f32; 3]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let target_mean = mean_rgb(&shifted);

    let mut rgb = Vec::with_capacity(64 * 64 * 3);
    for px in &shifted.data {
        rgb.push(rugor::image::f32_to_u8(rugor::image::linear_to_srgb(px[0])));
        rgb.push(rugor::image::f32_to_u8(rugor::image::linear_to_srgb(px[1])));
        rgb.push(rugor::image::f32_to_u8(rugor::image::linear_to_srgb(px[2])));
    }
    let photo_path = tmp.join("tinted_ref.png");
    fs::write(&photo_path, rugor::export::png::encode_rgb8(64, 64, &rgb)).unwrap();

    let out_rgm = tmp.join("matched_auto.rgm");
    let m_out = std::process::Command::new(bin)
        .args([
            "match",
            photo_path.to_str().unwrap(),
            "--top",
            "3",
            "--res",
            "64",
            "--emit-rgm",
            out_rgm.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor match --emit-rgm");
    assert!(
        m_out.status.success(),
        "rugor match --emit-rgm failed: {}",
        String::from_utf8_lossy(&m_out.stderr)
    );
    let j = parse_json(&String::from_utf8_lossy(&m_out.stdout)).unwrap();
    let best_id = j.get("matches").unwrap().as_array().unwrap()[0]
        .get("id")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(j.get("emitted_rgm").unwrap().as_str(), out_rgm.to_str());

    let emitted_src = fs::read_to_string(&out_rgm).expect("read emitted .rgm");
    assert!(emitted_src.contains("hsl_adjust"));

    // Verify emitted .rgm compiles cleanly via CLI `rugor build`
    let build_dir = tmp.join("rebuilt");
    let b_out = std::process::Command::new(bin)
        .args([
            "build",
            "-i",
            out_rgm.to_str().unwrap(),
            "-r",
            "64",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            build_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build on emitted .rgm");
    assert!(
        b_out.status.success(),
        "rebuild emitted .rgm failed: {}",
        String::from_utf8_lossy(&b_out.stderr)
    );

    // Confirm mean color moved significantly closer to reference photo than un-tinted matched preset
    let orig_maps = evaluate(
        &parse_rgm(find_preset(best_id).unwrap().dsl).unwrap(),
        Some(64),
        EvalBackend::Cpu,
    )
    .unwrap();
    let new_maps = evaluate(&parse_rgm(&emitted_src).unwrap(), Some(64), EvalBackend::Cpu).unwrap();
    let d_before = dist(mean_rgb(&orig_maps.albedo), target_mean);
    let d_after = dist(mean_rgb(&new_maps.albedo), target_mean);
    assert!(
        d_after < d_before * 0.5,
        "emitted .rgm color should be significantly closer to photo (before={d_before:.4}, after={d_after:.4}, best={best_id})"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_build_engine_godot_unity_threejs_all_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_engine_v1443_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "cathedral_stained_glass",
            "-r",
            "64",
            "--pack",
            "unity",
            "--engine",
            "all",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --engine all");
    assert!(
        st.status.success(),
        "CLI --engine all failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // Verify packed Unity MaskMap + all 3 native engine material assets exist and bind extended channels
    assert!(tmp.join("packed_maskmap.png").exists());

    let godot = fs::read_to_string(tmp.join("cathedral_stained_glass_godot.tres"))
        .expect("read _godot.tres");
    assert!(godot.starts_with("[gd_resource type=\"StandardMaterial3D\""));
    assert!(godot.contains("albedo_texture = ExtResource(\"1\")"));
    assert!(godot.contains("normal_enabled = true"));
    assert!(godot.contains("emission_enabled = true"));
    assert!(godot.contains("clearcoat_enabled = true"));

    let unity = fs::read_to_string(tmp.join("cathedral_stained_glass_unity.mat"))
        .expect("read _unity.mat");
    assert!(unity.starts_with("%YAML 1.1"));
    assert!(unity.contains("- _BaseMap: # cathedral_stained_glass_albedo.png"));
    assert!(unity.contains("- _BumpMap: # cathedral_stained_glass_normal.png"));
    assert!(unity.contains("- _MaskMap: # packed_maskmap.png"));
    assert!(unity.contains("- _ParallaxMap: # cathedral_stained_glass_height.png"));
    assert!(unity.contains("- _EmissionMap: # cathedral_stained_glass_emissive.png"));
    assert!(unity.contains("- _ClearCoatMap: # cathedral_stained_glass_clearcoat.png"));

    let threejs = fs::read_to_string(tmp.join("cathedral_stained_glass_threejs.mjs"))
        .expect("read _threejs.mjs");
    assert!(threejs.contains("import * as THREE from 'three';"));
    assert!(threejs.contains("new THREE.MeshPhysicalMaterial({"));
    assert!(threejs.contains("clearcoatMap: loadTex('cathedral_stained_glass_clearcoat.png')"));
    assert!(threejs.contains("emissiveMap: loadTex('cathedral_stained_glass_emissive.png', true)"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_diff_heatmap_identical_vs_perturbed_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_diff_hm_v1443_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Identical preset -> pure black heatmap PNG (every RGB byte == 0)
    let hm_same = tmp.join("same_diff.png");
    let out1 = std::process::Command::new(bin)
        .args([
            "diff",
            "weathered_brick",
            "weathered_brick",
            "--res",
            "64",
            "--heatmap",
            hm_same.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor diff identical --heatmap");
    assert!(out1.status.success(), "diff same failed: {}", String::from_utf8_lossy(&out1.stderr));
    let j1 = parse_json(&String::from_utf8_lossy(&out1.stdout)).unwrap();
    assert_eq!(j1.get("heatmap").unwrap().as_str(), hm_same.to_str());
    let dec1 = rugor::export::png::decode_png(&fs::read(&hm_same).unwrap()).unwrap();
    assert_eq!((dec1.width, dec1.height), (64, 64));
    assert!(
        dec1.rgba.iter().all(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0),
        "identical diff heatmap must be pure black"
    );

    // 2. Two distinct materials -> vivid non-black heatmap PNG
    let hm_diff = tmp.join("changed_diff.png");
    let out2 = std::process::Command::new(bin)
        .args([
            "diff",
            "weathered_brick",
            "moroccan_zellige_mosaic",
            "--res",
            "64",
            "--heatmap",
            hm_diff.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rugor diff changed --heatmap");
    assert!(out2.status.success(), "diff changed failed: {}", String::from_utf8_lossy(&out2.stderr));
    let dec2 = rugor::export::png::decode_png(&fs::read(&hm_diff).unwrap()).unwrap();
    assert_eq!((dec2.width, dec2.height), (64, 64));
    let bright = dec2
        .rgba
        .iter()
        .filter(|p| p[0] > 0.5 || p[1] > 0.5 || p[2] > 0.5)
        .count();
    assert!(bright > 500, "distinct materials must produce substantial bright heatmap regions, got {bright}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_opacity_channel_full_pipeline_cpu_gpu_png_rgba_glb_usda_mtlx_and_mix() {
    let dsl = r#"material "perforated_cutout_plate" {
  res: 64
  normal_format: opengl
  seed: 44

  holes = halftone(cells=6, shape=circle, softness=0.02)
  mask = invert(src=holes)
  plate_col = color_ramp(src=mask, stops=[0.0:#4a5058, 1.0:#b8c0c8])
  n = height_to_normal(src=mask, strength=2.6, kernel=scharr)
  ao = height_to_ao(src=mask, radius=0.02, directions=8, steps=4, strength=0.9)
  r = levels(src=mask, in_low=0.0, in_high=1.0, out_low=0.45, out_high=0.22)
  m = constant(0.92)

  output {
    albedo: plate_col
    normal: n
    roughness: r
    metallic: m
    height: mask
    ao: ao
    opacity: mask
  }
}
"#;
    let g = parse_rgm(dsl).unwrap();
    let cpu = evaluate(&g, Some(64), EvalBackend::Cpu).unwrap();
    let op_cpu = cpu.opacity.as_ref().expect("CPU opacity channel missing");
    assert!(op_cpu.data.iter().any(|&v| v < 0.05), "must have transparent holes");
    assert!(op_cpu.data.iter().any(|&v| v > 0.95), "must have opaque metal");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(64), EvalBackend::Gpu).unwrap();
        let op_gpu = gpu.opacity.as_ref().expect("GPU opacity channel missing");
        let mae = op_cpu
            .data
            .iter()
            .zip(op_gpu.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / op_cpu.data.len() as f32;
        assert!(mae < 0.015, "opacity CPU/GPU MAE too high: {mae:.5}");
    }

    // Verify `rugor mix` preserves & blends opacity cleanly against an opaque preset
    let brick = evaluate(
        &parse_rgm(find_preset("weathered_brick").unwrap().dsl).unwrap(),
        Some(64),
        EvalBackend::Cpu,
    )
    .unwrap();
    let mixed = rugor::mix_pbr_materials(
        &cpu,
        &brick,
        &rugor::MixOptions {
            mask_mode: rugor::MixMaskMode::Constant,
            amount: 0.5,
            contrast: 1.0,
            seed: 1,
        },
    )
    .unwrap();
    let op_mix = mixed.opacity.as_ref().expect("mixed opacity missing");
    // Transparent hole (0.0) mixed 50% with opaque brick (default 1.0) -> ~0.5
    assert!(op_mix.data.iter().any(|&v| (0.45..=0.55).contains(&v)));

    // End-to-end CLI build with PNG RGBA, opacity.png, GLB alphaMode MASK, USDA, MTLX, and all 5 engines
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_opacity_v1444_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let rgm_path = tmp.join("cutout.rgm");
    fs::write(&rgm_path, dsl).unwrap();

    let out_dir = tmp.join("out");
    let st = std::process::Command::new(bin)
        .args([
            "build",
            "-i",
            rgm_path.to_str().unwrap(),
            "-r",
            "64",
            "--mtlx",
            "--usda",
            "--pack",
            "unity,orm",
            "--engine",
            "all",
            "--backend",
            "cpu",
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build with opacity");
    assert!(
        st.status.success(),
        "CLI opacity build failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // 1. Albedo PNG has exact alpha == 0 in holes and alpha == 1 in solid regions
    let alb_dec = rugor::export::png::decode_png(
        &fs::read(out_dir.join("perforated_cutout_plate_albedo.png")).unwrap(),
    )
    .unwrap();
    let holes_px = alb_dec.rgba.iter().filter(|p| p[3] == 0.0).count();
    let solid_px = alb_dec.rgba.iter().filter(|p| p[3] == 1.0).count();
    assert!(holes_px > 100 && solid_px > 100, "albedo RGBA alpha missing cutout: holes={holes_px}, solid={solid_px}");

    // 2. Standalone opacity.png exists and matches hole/solid structure
    let op_dec = rugor::export::png::decode_png(
        &fs::read(out_dir.join("perforated_cutout_plate_opacity.png")).unwrap(),
    )
    .unwrap();
    assert_eq!((op_dec.width, op_dec.height), (64, 64));

    // 3. GLB declares alphaMode=MASK and alphaCutoff=0.5
    let glb = fs::read(out_dir.join("perforated_cutout_plate_sphere.glb")).unwrap();
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let glb_doc = parse_json(std::str::from_utf8(&glb[20..20 + json_len]).unwrap()).unwrap();
    let mat = &glb_doc.get("materials").unwrap().as_array().unwrap()[0];
    assert_eq!(mat.get("alphaMode").unwrap().as_str(), Some("MASK"));
    assert_eq!(mat.get("alphaCutoff").unwrap().as_f64(), Some(0.5));

    // 4. OpenUSD .usda & MaterialX .mtlx bind opacity
    let usda = fs::read_to_string(out_dir.join("perforated_cutout_plate.usda")).unwrap();
    assert!(usda.contains("inputs:opacity.connect") && usda.contains("inputs:opacityThreshold = 0.5"));
    let mtlx = fs::read_to_string(out_dir.join("perforated_cutout_plate.mtlx")).unwrap();
    assert!(mtlx.contains("geometry_opacity") && mtlx.contains("out_opacity_c3"));

    // 5. All 5 engine exports present with opacity bindings
    assert!(fs::read_to_string(out_dir.join("perforated_cutout_plate_godot.tres")).unwrap().contains("transparency = 2"));
    assert!(fs::read_to_string(out_dir.join("perforated_cutout_plate_unity.mat")).unwrap().contains("_ALPHATEST_ON"));
    assert!(fs::read_to_string(out_dir.join("perforated_cutout_plate_threejs.mjs")).unwrap().contains("alphaTest: 0.5"));
    assert!(fs::read_to_string(out_dir.join("perforated_cutout_plate_unreal.py")).unwrap().contains("BLEND_MASKED"));
    assert!(fs::read_to_string(out_dir.join("perforated_cutout_plate_blender.py")).unwrap().contains("bsdf.inputs['Alpha']"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_engine_five_ecosystems_unreal_and_blender_scripts() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_ue_bl_v1444_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "agate_banded_geode",
            "-r",
            "64",
            "--engine",
            "unreal,blender",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --engine unreal,blender");
    assert!(st.status.success(), "CLI --engine unreal,blender failed: {}", String::from_utf8_lossy(&st.stderr));

    // Only unreal & blender should be emitted (not godot/unity/threejs)
    assert!(!tmp.join("agate_banded_geode_godot.tres").exists());
    assert!(!tmp.join("agate_banded_geode_unity.mat").exists());
    assert!(!tmp.join("agate_banded_geode_threejs.mjs").exists());

    let ue = fs::read_to_string(tmp.join("agate_banded_geode_unreal.py")).unwrap();
    assert!(ue.contains("import unreal") && ue.contains("TC_NORMALMAP") && ue.contains("('ClearCoat'") && ue.contains("('Subsurface'"));
    let bl = fs::read_to_string(tmp.join("agate_banded_geode_blender.py")).unwrap();
    assert!(bl.contains("import bpy") && bl.contains("Coat Weight") && bl.contains("Subsurface Weight") && bl.contains("ShaderNodeDisplacement"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_preset_41_perforated_speaker_grille_cpu_gpu_parity_and_cutout() {
    let p = find_preset("perforated_speaker_grille").expect("preset #41 missing");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 500, "preset #41 tokens={}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "preset #41 CPU audit failed: {:?}", rep.issues);

    let op = cpu.opacity.as_ref().expect("preset #41 opacity missing");
    let hole_frac = op.data.iter().filter(|&&v| v < 0.5).count() as f32 / op.data.len() as f32;
    assert!((0.20..=0.65).contains(&hole_frac), "preset #41 hole_frac={hole_frac:.3}");
    assert!(cpu.anisotropy.is_some(), "preset #41 must expose anisotropy");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let grep = audit_pbr_maps(&gpu);
        assert_eq!(grep.score, 100, "preset #41 GPU audit failed: {:?}", grep.issues);
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let op_mae = op.data.iter().zip(gpu.opacity.as_ref().unwrap().data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "preset #41 height MAE={h_mae:.5}");
        assert!(op_mae < 0.015, "preset #41 opacity MAE={op_mae:.5}");
        assert!(alb_mae < 0.015, "preset #41 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_preset_42_autumn_leaf_scatter_cpu_gpu_parity_and_cutout() {
    let p = find_preset("autumn_leaf_scatter").expect("preset #42 missing");
    let g = parse_rgm(p.dsl).unwrap();
    assert!(g.estimated_tokens() < 550, "preset #42 tokens={}", g.estimated_tokens());

    let cpu = evaluate(&g, Some(128), EvalBackend::Cpu).unwrap();
    let rep = audit_pbr_maps(&cpu);
    assert_eq!(rep.score, 100, "preset #42 CPU audit failed: {:?}", rep.issues);

    let op = cpu.opacity.as_ref().expect("preset #42 opacity missing");
    let hole_frac = op.data.iter().filter(|&&v| v < 0.5).count() as f32 / op.data.len() as f32;
    assert!((0.15..=0.75).contains(&hole_frac), "preset #42 hole_frac={hole_frac:.3}");
    assert!(cpu.subsurface.is_some(), "preset #42 must expose subsurface");

    if rugor::gpu::is_available() {
        let gpu = evaluate(&g, Some(128), EvalBackend::Gpu).unwrap();
        let grep = audit_pbr_maps(&gpu);
        assert_eq!(grep.score, 100, "preset #42 GPU audit failed: {:?}", grep.issues);
        let n = cpu.height.data.len() as f32;
        let h_mae = cpu.height.data.iter().zip(gpu.height.data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let op_mae = op.data.iter().zip(gpu.opacity.as_ref().unwrap().data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let sss_mae = cpu.subsurface.as_ref().unwrap().data.iter().zip(gpu.subsurface.as_ref().unwrap().data.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
        let alb_mae = cpu.albedo.data.iter().zip(gpu.albedo.data.iter())
            .map(|(a, b)| ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0)
            .sum::<f32>() / n;
        assert!(h_mae < 0.015, "preset #42 height MAE={h_mae:.5}");
        assert!(op_mae < 0.015, "preset #42 opacity MAE={op_mae:.5}");
        assert!(sss_mae < 0.015, "preset #42 subsurface MAE={sss_mae:.5}");
        assert!(alb_mae < 0.015, "preset #42 albedo MAE={alb_mae:.5}");
    }
}

#[test]
fn test_cli_search_channel_opacity_and_ir_roundtrip_42_presets() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let out = std::process::Command::new(bin)
        .args(["search", "--channel", "opacity", "--json"])
        .output()
        .expect("run rugor search --channel opacity");
    assert!(out.status.success(), "search --channel failed: {}", String::from_utf8_lossy(&out.stderr));
    let j = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
    let arr = j.get("presets").unwrap().as_array().unwrap();
    assert!(arr.len() >= 2);
    let ids: Vec<&str> = arr.iter().filter_map(|v| v.get("id").and_then(|s| s.as_str())).collect();
    assert!(ids.contains(&"perforated_speaker_grille"));
    assert!(ids.contains(&"autumn_leaf_scatter"));

    // Verify CLI `rugor ir` preserves `opacity` on both #41 and #42
    for preset in ["perforated_speaker_grille", "autumn_leaf_scatter"] {
        let ir_out = std::process::Command::new(bin)
            .args(["ir", "--preset", preset])
            .output()
            .expect("run rugor ir");
        assert!(ir_out.status.success());
        let ir_str = String::from_utf8_lossy(&ir_out.stdout);
        assert!(ir_str.contains("\"opacity\""), "{preset} IR missing opacity");
    }
}

#[test]
fn test_cli_build_preset_41_and_42_html_opacity_and_five_engines_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_v1445_cutout_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    for preset in ["perforated_speaker_grille", "autumn_leaf_scatter"] {
        let out_dir = tmp.join(preset);
        let st = std::process::Command::new(bin)
            .args([
                "build",
                "--preset",
                preset,
                "-r",
                "64",
                "--html",
                "--mtlx",
                "--usda",
                "--pack",
                "unity,orm",
                "--engine",
                "all",
                "--backend",
                "cpu",
                "-o",
                out_dir.to_str().unwrap(),
            ])
            .output()
            .expect("run rugor build preset 41/42");
        assert!(st.status.success(), "{preset} build failed: {}", String::from_utf8_lossy(&st.stderr));

        let html = fs::read_to_string(out_dir.join(format!("{preset}_viewer.html"))).unwrap();
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(html.contains("HAS_OP=true"));
        assert!(html.contains("if(u_has_op==1&&op<0.5)discard;"));
        assert!(html.contains("gl_FrontFacing"));
        assert!(html.contains("Dramatic Rim"));
        assert!(html.contains("setTile(4)"));
        assert!(html.contains("Right: Opacity"));

        // Verify RGBA cutout albedo + all 5 engines
        let alb = rugor::export::png::decode_png(&fs::read(out_dir.join(format!("{preset}_albedo.png"))).unwrap()).unwrap();
        assert!(alb.rgba.iter().any(|p| p[3] < 0.5) && alb.rgba.iter().any(|p| p[3] > 0.5));
        assert!(out_dir.join(format!("{preset}_godot.tres")).exists());
        assert!(out_dir.join(format!("{preset}_unity.mat")).exists());
        assert!(out_dir.join(format!("{preset}_threejs.mjs")).exists());
        assert!(out_dir.join(format!("{preset}_unreal.py")).exists());
        assert!(out_dir.join(format!("{preset}_blender.py")).exists());
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_pack_expr_custom_3ch_4ch_invert_and_invalid_error() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_pack_expr_v1446_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. 4-channel RGBA custom pack expression orthogonal to --pack orm
    let d4 = tmp.join("rgba4");
    let st4 = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "perforated_speaker_grille",
            "-r",
            "64",
            "--pack",
            "orm",
            "--pack-expr",
            "R=metallic,G=ao,B=height,A=1-roughness",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            d4.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --pack-expr 4ch");
    assert!(st4.status.success(), "4ch --pack-expr failed: {}", String::from_utf8_lossy(&st4.stderr));
    assert!(d4.join("packed_orm.png").exists(), "--pack orm must remain orthogonal");

    let packed = rugor::export::png::decode_png(&fs::read(d4.join("perforated_speaker_grille_packed.png")).unwrap()).unwrap();
    let met = rugor::export::png::decode_png(&fs::read(d4.join("perforated_speaker_grille_metallic.png")).unwrap()).unwrap();
    let ao = rugor::export::png::decode_png(&fs::read(d4.join("perforated_speaker_grille_ao.png")).unwrap()).unwrap();
    let rgh = rugor::export::png::decode_png(&fs::read(d4.join("perforated_speaker_grille_roughness.png")).unwrap()).unwrap();
    for idx in [0usize, 137, 1024, 3999] {
        assert!((packed.rgba[idx][0] - met.rgba[idx][0]).abs() < 0.01);
        assert!((packed.rgba[idx][1] - ao.rgba[idx][0]).abs() < 0.01);
        assert!((packed.rgba[idx][3] - (1.0 - rgh.rgba[idx][0])).abs() < 0.015);
    }

    // 2. 3-channel RGB custom pack expression with opacity in B
    let d3 = tmp.join("rgb3");
    let st3 = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "perforated_speaker_grille",
            "-r",
            "64",
            "--pack-expr",
            "R=ao,G=roughness,B=opacity",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            d3.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --pack-expr 3ch");
    assert!(st3.status.success());
    let p3 = rugor::export::png::decode_png(&fs::read(d3.join("perforated_speaker_grille_packed.png")).unwrap()).unwrap();
    assert!(p3.rgba.iter().any(|p| p[2] < 0.5) && p3.rgba.iter().any(|p| p[2] > 0.5));

    // 3. Invalid expression fails cleanly with clear error (non-zero exit, zero panic)
    let bad = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "weathered_brick",
            "-r",
            "64",
            "--pack-expr",
            "R=ao,G=nonexistent_chan,B=height",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.join("bad").to_str().unwrap(),
        ])
        .output()
        .expect("run invalid --pack-expr");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unknown pack channel"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_lods_energy_conserving_multi_size_toksvig_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_rugor");
    let tmp = std::env::temp_dir().join(format!("rugor_lods_v1446_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let st = std::process::Command::new(bin)
        .args([
            "build",
            "--preset",
            "perforated_speaker_grille",
            "-r",
            "128",
            "--lods",
            "64,32,16",
            "--no-glb",
            "--backend",
            "cpu",
            "-o",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run rugor build --lods");
    assert!(st.status.success(), "CLI --lods failed: {}", String::from_utf8_lossy(&st.stderr));

    let base_rgh = rugor::export::png::decode_png(&fs::read(tmp.join("perforated_speaker_grille_roughness.png")).unwrap()).unwrap();
    let base_r_mean = base_rgh.rgba.iter().map(|p| p[0]).sum::<f32>() / base_rgh.rgba.len() as f32;

    let mut prev_r_mean = base_r_mean;
    for sz in [64u32, 32, 16] {
        let dir = tmp.join(format!("lod_{sz}"));
        let alb = rugor::export::png::decode_png(&fs::read(dir.join("perforated_speaker_grille_albedo.png")).unwrap()).unwrap();
        let nrm = rugor::export::png::decode_png(&fs::read(dir.join("perforated_speaker_grille_normal.png")).unwrap()).unwrap();
        let rgh = rugor::export::png::decode_png(&fs::read(dir.join("perforated_speaker_grille_roughness.png")).unwrap()).unwrap();
        let op = rugor::export::png::decode_png(&fs::read(dir.join("perforated_speaker_grille_opacity.png")).unwrap()).unwrap();
        assert_eq!((alb.width, alb.height), (sz, sz));
        assert_eq!((nrm.width, nrm.height), (sz, sz));
        assert_eq!((op.width, op.height), (sz, sz));

        // Verify unit-length normals across every LOD texel
        for p in &nrm.rgba {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = p[2] * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 0.03, "lod_{sz} normal non-unit: {len}");
        }
        // Verify Toksvig roughness never drops below finer LOD
        let r_mean = rgh.rgba.iter().map(|p| p[0]).sum::<f32>() / rgh.rgba.len() as f32;
        assert!(r_mean + 0.01 >= prev_r_mean, "lod_{sz} roughness dropped: {r_mean} < {prev_r_mean}");
        prev_r_mean = r_mean;
        // Verify non-degenerate opacity coverage
        let op_mean = op.rgba.iter().map(|p| p[0]).sum::<f32>() / op.rgba.len() as f32;
        assert!((0.35..=0.75).contains(&op_mean), "lod_{sz} opacity coverage drift: {op_mean}");
    }

    let _ = fs::remove_dir_all(&tmp);
}
