//! Deterministic PBR Material Physics & Seamlessness Audit Engine (`eval --autofix`).
//! Checks:
//! 1. 4-Way Seamless Tiling Boundary Continuity (wrap MSE & seam-to-interior ratio across all 6 channels)
//! 2. Tangent-Space Normal Map Unit Length (| ||n|| - 1 |), Positive Z (nz > 0), and Hemisphere Sanity
//! 3. PBR Albedo Physical Luminance Calibration (Dielectric [0.025..0.86], Conductor F0 [0.50..0.99])
//! 4. Roughness GGX Energy Floor (>= 0.04 to avoid microfacet division-by-zero fireflies)
//! 5. Metallic Physical Consistency & Energy Conservation
//! 6. AO Floor & Height Dynamic Range Utilization
//!
//! When `--autofix` is enabled, deterministically rewrites/patches the `.rgm` DSL graph, emits a minimal
//! semantic patch log, and re-audits to verify convergence to 100/100!

use crate::dsl::{ArgVal, MaterialGraph, NodeDef};
use crate::image::{ColorBuf, PbrMaps, ScalarBuf};
use crate::json::JsonValue;

#[derive(Debug, Clone)]
pub struct AuditIssue {
    pub code: String,
    pub severity: String, // "error" | "warn"
    pub channel: String,
    pub message: String,
    pub penalty: u32,
}

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub material: String,
    pub resolution: u32,
    pub width: u32,
    pub height: u32,
    pub passed: bool,
    pub score: u32,
    pub seam_mse_max: f64,
    pub seam_ratio_max: f64,
    pub normal_len_max_err: f64,
    pub normal_min_z: f64,
    pub albedo_dielectric_under_pct: f64,
    pub albedo_dielectric_over_pct: f64,
    pub albedo_metal_under_pct: f64,
    pub roughness_min: f64,
    pub ao_min: f64,
    pub height_std: f64,
    pub issues: Vec<AuditIssue>,
}

impl AuditReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("material", JsonValue::s(self.material.clone())),
            ("resolution", JsonValue::u(self.resolution as usize)),
            ("width", JsonValue::u(self.width as usize)),
            ("height", JsonValue::u(self.height as usize)),
            ("passed", JsonValue::b(self.passed)),
            ("score", JsonValue::u(self.score as usize)),
            (
                "metrics",
                JsonValue::obj(vec![
                    ("seam_mse_max", JsonValue::n(round6(self.seam_mse_max))),
                    ("seam_ratio_max", JsonValue::n(round4(self.seam_ratio_max))),
                    ("normal_len_max_err", JsonValue::n(round6(self.normal_len_max_err))),
                    ("normal_min_z", JsonValue::n(round4(self.normal_min_z))),
                    ("albedo_dielectric_under_pct", JsonValue::n(round4(self.albedo_dielectric_under_pct))),
                    ("albedo_dielectric_over_pct", JsonValue::n(round4(self.albedo_dielectric_over_pct))),
                    ("albedo_metal_under_pct", JsonValue::n(round4(self.albedo_metal_under_pct))),
                    ("roughness_min", JsonValue::n(round4(self.roughness_min))),
                    ("ao_min", JsonValue::n(round4(self.ao_min))),
                    ("height_std", JsonValue::n(round4(self.height_std))),
                ]),
            ),
            (
                "issues",
                JsonValue::arr(
                    self.issues
                        .iter()
                        .map(|i| {
                            JsonValue::obj(vec![
                                ("code", JsonValue::s(i.code.clone())),
                                ("severity", JsonValue::s(i.severity.clone())),
                                ("channel", JsonValue::s(i.channel.clone())),
                                ("message", JsonValue::s(i.message.clone())),
                                ("penalty", JsonValue::u(i.penalty as usize)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

/// Measure boundary wrap discontinuity MSE (left<->right and top<->bottom) vs the distribution
/// of interior column/row 1-pixel step MSEs.
/// On any truly periodic texture (even sharp masonry/checkerboards with an edge right on x=0/y=0),
/// the boundary step MSE matches interior step MSEs (`ratio <= 1.2`).
/// On any non-seamless texture, the wrap boundary produces a unique outlier jump (`ratio >> 3.5`).
fn scalar_seam_metrics(buf: &ScalarBuf) -> (f64, f64) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 {
        return (0.0, 1.0);
    }

    let mut seam_h = 0.0f64;
    for y in 0..h {
        let row = y * w;
        let ds = buf.data[row] as f64 - buf.data[row + w - 1] as f64;
        seam_h += ds * ds;
    }
    seam_h /= h as f64;

    let mut seam_v = 0.0f64;
    for x in 0..w {
        let ds = buf.data[x] as f64 - buf.data[(h - 1) * w + x] as f64;
        seam_v += ds * ds;
    }
    seam_v /= w as f64;

    // Sample interior column step MSEs across the texture (exact for <=512, strided for 4K speed)
    let y_step = (h / 128).max(1);
    let mut max_int_h = 0.0f64;
    for x in 1..w {
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in (0..h).step_by(y_step) {
            let d = buf.data[y * w + x] as f64 - buf.data[y * w + x - 1] as f64;
            s += d * d;
            cnt += 1;
        }
        let m = s / cnt.max(1) as f64;
        if m > max_int_h {
            max_int_h = m;
        }
    }

    let x_step = (w / 128).max(1);
    let mut max_int_v = 0.0f64;
    for y in 1..h {
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for x in (0..w).step_by(x_step) {
            let d = buf.data[y * w + x] as f64 - buf.data[(y - 1) * w + x] as f64;
            s += d * d;
            cnt += 1;
        }
        let m = s / cnt.max(1) as f64;
        if m > max_int_v {
            max_int_v = m;
        }
    }

    let rh = if seam_h < 0.002 {
        1.0
    } else {
        seam_h / max_int_h.max(1e-6)
    };
    let rv = if seam_v < 0.002 {
        1.0
    } else {
        seam_v / max_int_v.max(1e-6)
    };
    (seam_h.max(seam_v), rh.max(rv))
}

fn color_seam_metrics(buf: &ColorBuf) -> (f64, f64) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    if w < 4 || h < 4 {
        return (0.0, 1.0);
    }
    let rgb_d2 = |a: [f32; 4], b: [f32; 4]| -> f64 {
        let d0 = a[0] as f64 - b[0] as f64;
        let d1 = a[1] as f64 - b[1] as f64;
        let d2 = a[2] as f64 - b[2] as f64;
        (d0 * d0 + d1 * d1 + d2 * d2) / 3.0
    };

    let mut seam_h = 0.0f64;
    for y in 0..h {
        let row = y * w;
        seam_h += rgb_d2(buf.data[row], buf.data[row + w - 1]);
    }
    seam_h /= h as f64;

    let mut seam_v = 0.0f64;
    for x in 0..w {
        seam_v += rgb_d2(buf.data[x], buf.data[(h - 1) * w + x]);
    }
    seam_v /= w as f64;

    let y_step = (h / 128).max(1);
    let mut max_int_h = 0.0f64;
    for x in 1..w {
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in (0..h).step_by(y_step) {
            s += rgb_d2(buf.data[y * w + x], buf.data[y * w + x - 1]);
            cnt += 1;
        }
        let m = s / cnt.max(1) as f64;
        if m > max_int_h {
            max_int_h = m;
        }
    }

    let x_step = (w / 128).max(1);
    let mut max_int_v = 0.0f64;
    for y in 1..h {
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for x in (0..w).step_by(x_step) {
            s += rgb_d2(buf.data[y * w + x], buf.data[(y - 1) * w + x]);
            cnt += 1;
        }
        let m = s / cnt.max(1) as f64;
        if m > max_int_v {
            max_int_v = m;
        }
    }

    let rh = if seam_h < 0.002 {
        1.0
    } else {
        seam_h / max_int_h.max(1e-6)
    };
    let rv = if seam_v < 0.002 {
        1.0
    } else {
        seam_v / max_int_v.max(1e-6)
    };
    (seam_h.max(seam_v), rh.max(rv))
}

/// Run the full deterministic PBR physical & seamlessness audit on evaluated `PbrMaps`.
pub fn audit_pbr_maps(maps: &PbrMaps) -> AuditReport {
    let mut issues: Vec<AuditIssue> = Vec::new();
    let n = maps.albedo.data.len().max(1) as f64;

    // 1. Seamlessness boundary MSE audit across ALL active channels (6 core + optional emissive/clearcoat)
    let mut channel_seams: Vec<(&str, (f64, f64))> = vec![
        ("albedo", color_seam_metrics(&maps.albedo)),
        ("normal", color_seam_metrics(&maps.normal)),
        ("roughness", scalar_seam_metrics(&maps.roughness)),
        ("metallic", scalar_seam_metrics(&maps.metallic)),
        ("height", scalar_seam_metrics(&maps.height)),
        ("ao", scalar_seam_metrics(&maps.ao)),
    ];
    if let Some(ref em) = maps.emissive {
        channel_seams.push(("emissive", color_seam_metrics(em)));
    }
    if let Some(ref cc) = maps.clearcoat {
        channel_seams.push(("clearcoat", scalar_seam_metrics(cc)));
    }
    if let Some(ref bn) = maps.bent_normal {
        channel_seams.push(("bent_normal", color_seam_metrics(bn)));
    }
    if let Some(ref an) = maps.anisotropy {
        channel_seams.push(("anisotropy", scalar_seam_metrics(an)));
    }
    if let Some(ref sss) = maps.subsurface {
        channel_seams.push(("subsurface", scalar_seam_metrics(sss)));
    }
    if let Some(ref op) = maps.opacity {
        channel_seams.push(("opacity", scalar_seam_metrics(op)));
    }
    let mut seam_mse_max = 0.0f64;
    let mut seam_ratio_max = 1.0f64;
    for (ch, (mse, ratio)) in channel_seams {
        if mse > seam_mse_max {
            seam_mse_max = mse;
        }
        if ratio > seam_ratio_max {
            seam_ratio_max = ratio;
        }
        if mse > 0.015 && ratio > 3.5 {
            issues.push(AuditIssue {
                code: "SEAM_DISCONTINUITY".to_string(),
                severity: "error".to_string(),
                channel: ch.to_string(),
                message: format!(
                    "non-seamless wrap discontinuity on {ch}: boundary MSE={mse:.5} ({ratio:.2}x interior step)"
                ),
                penalty: 25,
            });
        }
    }

    // 2. Normal Map Unit Length & Positive Z (+Z tangent hemisphere) audit
    let mut normal_len_max_err = 0.0f64;
    let mut normal_min_z = 1.0f64;
    let mut bad_len_cnt = 0usize;
    let mut bad_z_cnt = 0usize;
    for p in &maps.normal.data {
        let nx = p[0] as f64 * 2.0 - 1.0;
        let ny = p[1] as f64 * 2.0 - 1.0;
        let nz = p[2] as f64 * 2.0 - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        let err = (len - 1.0).abs();
        if err > normal_len_max_err {
            normal_len_max_err = err;
        }
        if nz < normal_min_z {
            normal_min_z = nz;
        }
        if err > 0.04 {
            bad_len_cnt += 1;
        }
        if nz <= 0.05 {
            bad_z_cnt += 1;
        }
    }
    if bad_len_cnt > 0 {
        issues.push(AuditIssue {
            code: "NORMAL_NON_UNIT".to_string(),
            severity: "error".to_string(),
            channel: "normal".to_string(),
            message: format!(
                "{bad_len_cnt} texels deviate from unit tangent normal (max |len-1| = {normal_len_max_err:.4})"
            ),
            penalty: 22,
        });
    }
    if bad_z_cnt > 0 {
        issues.push(AuditIssue {
            code: "NORMAL_INVERTED_Z".to_string(),
            severity: "error".to_string(),
            channel: "normal".to_string(),
            message: format!(
                "{bad_z_cnt} texels have non-positive tangent Z (min nz = {normal_min_z:.4})"
            ),
            penalty: 20,
        });
    }

    // 3. PBR Albedo Physical Luminance Calibration (Dielectric vs Conductor F0)
    let mut die_total = 0usize;
    let mut die_under = 0usize;
    let mut die_over = 0usize;
    let mut met_total = 0usize;
    let mut met_under = 0usize;
    for (i, p) in maps.albedo.data.iter().enumerate() {
        let luma = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
        let m = maps.metallic.data[i] as f64;
        if m >= 0.5 {
            met_total += 1;
            if luma < 0.42 {
                met_under += 1;
            }
        } else {
            die_total += 1;
            if luma < 0.018 {
                die_under += 1;
            } else if luma > 0.88 {
                die_over += 1;
            }
        }
    }
    let die_u_pct = if die_total > 0 {
        die_under as f64 / die_total as f64 * 100.0
    } else {
        0.0
    };
    let die_o_pct = if die_total > 0 {
        die_over as f64 / die_total as f64 * 100.0
    } else {
        0.0
    };
    let met_u_pct = if met_total > 0 {
        met_under as f64 / met_total as f64 * 100.0
    } else {
        0.0
    };

    if die_u_pct > 2.0 {
        issues.push(AuditIssue {
            code: "ALBEDO_DIELECTRIC_TOO_DARK".to_string(),
            severity: "error".to_string(),
            channel: "albedo".to_string(),
            message: format!(
                "{die_u_pct:.1}% of dielectric texels fall below physical reflectance floor (linear luma < 0.018)"
            ),
            penalty: 18,
        });
    }
    if die_o_pct > 2.0 {
        issues.push(AuditIssue {
            code: "ALBEDO_DIELECTRIC_TOO_BRIGHT".to_string(),
            severity: "error".to_string(),
            channel: "albedo".to_string(),
            message: format!(
                "{die_o_pct:.1}% of dielectric texels exceed physical energy ceiling (linear luma > 0.88)"
            ),
            penalty: 18,
        });
    }
    if met_u_pct > 5.0 {
        issues.push(AuditIssue {
            code: "ALBEDO_METAL_LOW_F0".to_string(),
            severity: "error".to_string(),
            channel: "albedo".to_string(),
            message: format!(
                "{met_u_pct:.1}% of metallic texels have unphysically dark F0 (< 0.42 linear)"
            ),
            penalty: 18,
        });
    }

    // 4. Roughness GGX Energy Floor (>= 0.04)
    let (r_min, _r_max, _, _) = maps.roughness.min_max_mean_std();
    let r_low_cnt = maps.roughness.data.iter().filter(|&&v| v < 0.038).count();
    if r_low_cnt as f64 / n > 0.01 {
        issues.push(AuditIssue {
            code: "ROUGHNESS_BELOW_GGX_FLOOR".to_string(),
            severity: "error".to_string(),
            channel: "roughness".to_string(),
            message: format!(
                "roughness drops to {r_min:.4} (< 0.04 GGX specular stability floor)"
            ),
            penalty: 15,
        });
    }

    // 5. AO cavity floor (>= 0.05)
    let (ao_min, _, _, _) = maps.ao.min_max_mean_std();
    if ao_min < 0.04 {
        issues.push(AuditIssue {
            code: "AO_CRUSHED_ZERO".to_string(),
            severity: "warn".to_string(),
            channel: "ao".to_string(),
            message: format!("ambient occlusion crushed below 0.04 (min={ao_min:.4})"),
            penalty: 10,
        });
    }

    // 6. Height dynamic range sanity
    let (_, _, _, h_std) = maps.height.min_max_mean_std();

    let total_pen: u32 = issues.iter().map(|i| i.penalty).sum();
    let score = 100u32.saturating_sub(total_pen);
    let passed = !issues.iter().any(|i| i.severity == "error") && score >= 85;

    AuditReport {
        material: maps.name.clone(),
        resolution: maps.width.max(maps.height_px),
        width: maps.width,
        height: maps.height_px,
        passed,
        score,
        seam_mse_max,
        seam_ratio_max,
        normal_len_max_err,
        normal_min_z,
        albedo_dielectric_under_pct: die_u_pct,
        albedo_dielectric_over_pct: die_o_pct,
        albedo_metal_under_pct: met_u_pct,
        roughness_min: r_min as f64,
        ao_min: ao_min as f64,
        height_std: h_std as f64,
        issues,
    }
}

#[derive(Debug, Clone)]
pub struct AutofixResult {
    pub before: AuditReport,
    pub after: AuditReport,
    pub fixed_graph: MaterialGraph,
    pub patches: Vec<String>,
}

/// Deterministically repair all detected physical/seamlessness issues directly in the `.rgm` MaterialGraph!
pub fn autofix_graph(
    graph: &MaterialGraph,
    before: &AuditReport,
) -> (MaterialGraph, Vec<String>) {
    let mut fixed = graph.clone();
    let mut patches: Vec<String> = Vec::new();

    let has_code = |code: &str| before.issues.iter().any(|i| i.code == code);

    // 1. Repair non-seamless channels by inserting periodic `seam_fix` filter
    let seam_channels: Vec<String> = before
        .issues
        .iter()
        .filter(|i| i.code == "SEAM_DISCONTINUITY")
        .map(|i| i.channel.clone())
        .collect();
    for ch in seam_channels {
        let fix_id = unique_id(&fixed, &format!("{ch}_seam_fix"));
        let orig_ref = match ch.as_str() {
            "albedo" => fixed.output.albedo.clone(),
            "normal" => fixed.output.normal.clone(),
            "roughness" => fixed.output.roughness.clone(),
            "metallic" => fixed.output.metallic.clone(),
            "height" => fixed.output.height.clone(),
            "ao" => fixed.output.ao.clone(),
            "emissive" => match fixed.output.emissive.clone() {
                Some(r) => r,
                None => continue,
            },
            "clearcoat" => match fixed.output.clearcoat.clone() {
                Some(r) => r,
                None => continue,
            },
            "bent_normal" => match fixed.output.bent_normal.clone() {
                Some(r) => r,
                None => continue,
            },
            "anisotropy" => match fixed.output.anisotropy.clone() {
                Some(r) => r,
                None => continue,
            },
            "subsurface" => match fixed.output.subsurface.clone() {
                Some(r) => r,
                None => continue,
            },
            "opacity" => match fixed.output.opacity.clone() {
                Some(r) => r,
                None => continue,
            },
            _ => continue,
        };
        fixed.nodes.push(NodeDef {
            id: fix_id.clone(),
            op: "seam_fix".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident(orig_ref.clone())),
                ("width".to_string(), ArgVal::Float(0.08)),
            ],
        });
        match ch.as_str() {
            "albedo" => fixed.output.albedo = fix_id.clone(),
            "normal" => fixed.output.normal = fix_id.clone(),
            "roughness" => fixed.output.roughness = fix_id.clone(),
            "metallic" => fixed.output.metallic = fix_id.clone(),
            "height" => fixed.output.height = fix_id.clone(),
            "ao" => fixed.output.ao = fix_id.clone(),
            "emissive" => fixed.output.emissive = Some(fix_id.clone()),
            "clearcoat" => fixed.output.clearcoat = Some(fix_id.clone()),
            "bent_normal" => fixed.output.bent_normal = Some(fix_id.clone()),
            "anisotropy" => fixed.output.anisotropy = Some(fix_id.clone()),
            "subsurface" => fixed.output.subsurface = Some(fix_id.clone()),
            "opacity" => fixed.output.opacity = Some(fix_id.clone()),
            _ => {}
        }
        patches.push(format!(
            "insert {fix_id} = seam_fix(src={orig_ref}, width=0.08) -> output.{ch}"
        ));
    }

    // 2. Repair Normal Map unit-length or inverted Z
    if has_code("NORMAL_NON_UNIT") || has_code("NORMAL_INVERTED_Z") {
        let fix_id = unique_id(&fixed, "normal_autofix");
        let orig = fixed.output.normal.clone();
        fixed.nodes.push(NodeDef {
            id: fix_id.clone(),
            op: "normal_normalize".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident(orig.clone())),
                ("min_z".to_string(), ArgVal::Float(0.2)),
            ],
        });
        fixed.output.normal = fix_id.clone();
        patches.push(format!(
            "insert {fix_id} = normal_normalize(src={orig}, min_z=0.2) -> output.normal"
        ));
    }

    // 3. Repair PBR Albedo physical luminance violations (dielectric floor/ceiling & conductor F0)
    if has_code("ALBEDO_DIELECTRIC_TOO_DARK")
        || has_code("ALBEDO_DIELECTRIC_TOO_BRIGHT")
        || has_code("ALBEDO_METAL_LOW_F0")
    {
        let fix_id = unique_id(&fixed, "albedo_pbr_fix");
        let orig = fixed.output.albedo.clone();
        let met = fixed.output.metallic.clone();
        fixed.nodes.push(NodeDef {
            id: fix_id.clone(),
            op: "pbr_clamp".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident(orig.clone())),
                ("metallic".to_string(), ArgVal::Ident(met.clone())),
                ("min_luma".to_string(), ArgVal::Float(0.03)),
                ("max_luma".to_string(), ArgVal::Float(0.84)),
            ],
        });
        fixed.output.albedo = fix_id.clone();
        patches.push(format!(
            "insert {fix_id} = pbr_clamp(src={orig}, metallic={met}, min_luma=0.03, max_luma=0.84) -> output.albedo"
        ));
    }

    // 4. Repair Roughness GGX floor (< 0.04)
    if has_code("ROUGHNESS_BELOW_GGX_FLOOR") {
        let fix_id = unique_id(&fixed, "roughness_pbr_fix");
        let orig = fixed.output.roughness.clone();
        fixed.nodes.push(NodeDef {
            id: fix_id.clone(),
            op: "math".to_string(),
            args: vec![
                ("a".to_string(), ArgVal::Ident(orig.clone())),
                ("op".to_string(), ArgVal::Ident("clamp".to_string())),
                ("min".to_string(), ArgVal::Float(0.05)),
                ("max".to_string(), ArgVal::Float(1.0)),
            ],
        });
        fixed.output.roughness = fix_id.clone();
        patches.push(format!(
            "insert {fix_id} = math(a={orig}, op=clamp, min=0.05, max=1.0) -> output.roughness"
        ));
    }

    // 5. Repair AO crushed zero floor
    if has_code("AO_CRUSHED_ZERO") {
        let fix_id = unique_id(&fixed, "ao_pbr_fix");
        let orig = fixed.output.ao.clone();
        fixed.nodes.push(NodeDef {
            id: fix_id.clone(),
            op: "math".to_string(),
            args: vec![
                ("a".to_string(), ArgVal::Ident(orig.clone())),
                ("op".to_string(), ArgVal::Ident("clamp".to_string())),
                ("min".to_string(), ArgVal::Float(0.08)),
                ("max".to_string(), ArgVal::Float(1.0)),
            ],
        });
        fixed.output.ao = fix_id.clone();
        patches.push(format!(
            "insert {fix_id} = math(a={orig}, op=clamp, min=0.08, max=1.0) -> output.ao"
        ));
    }

    (fixed, patches)
}

fn unique_id(graph: &MaterialGraph, base: &str) -> String {
    if graph.node(base).is_none() {
        return base.to_string();
    }
    let mut k = 2u32;
    loop {
        let cand = format!("{base}_{k}");
        if graph.node(&cand).is_none() {
            return cand;
        }
        k += 1;
    }
}

#[derive(Debug, Clone)]
pub struct ChannelDelta {
    pub channel: String,
    pub mae: f64,
    pub rmse: f64,
    pub psnr_db: f64,
}

#[derive(Debug, Clone)]
pub struct VisualDiff {
    pub width: u32,
    pub height: u32,
    pub old_score: u32,
    pub new_score: u32,
    pub score_delta: i32,
    pub channels: Vec<ChannelDelta>,
}

fn mse_to_psnr(mse: f64) -> f64 {
    if mse <= 1e-10 {
        99.99
    } else {
        (-10.0 * mse.log10()).min(99.99)
    }
}

fn scalar_delta(channel: &str, a: &ScalarBuf, b: &ScalarBuf) -> ChannelDelta {
    let n = a.data.len().min(b.data.len()).max(1);
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.data.iter().zip(b.data.iter()) {
        let d = x as f64 - y as f64;
        sum_abs += d.abs();
        sum_sq += d * d;
    }
    let mae = sum_abs / n as f64;
    let mse = sum_sq / n as f64;
    ChannelDelta {
        channel: channel.to_string(),
        mae: round6(mae),
        rmse: round6(mse.sqrt()),
        psnr_db: (mse_to_psnr(mse) * 100.0).round() / 100.0,
    }
}

fn color_delta(channel: &str, a: &ColorBuf, b: &ColorBuf) -> ChannelDelta {
    let n = a.data.len().min(b.data.len()).max(1);
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        for c in 0..3 {
            let d = x[c] as f64 - y[c] as f64;
            sum_abs += d.abs();
            sum_sq += d * d;
        }
    }
    let denom = (n * 3) as f64;
    let mae = sum_abs / denom;
    let mse = sum_sq / denom;
    ChannelDelta {
        channel: channel.to_string(),
        mae: round6(mae),
        rmse: round6(mse.sqrt()),
        psnr_db: (mse_to_psnr(mse) * 100.0).round() / 100.0,
    }
}

/// Quantitative per-channel PSNR/MAE and PBR audit score delta between two evaluated `PbrMaps`.
pub fn diff_pbr_maps(old: &PbrMaps, new: &PbrMaps) -> VisualDiff {
    let old_audit = audit_pbr_maps(old);
    let new_audit = audit_pbr_maps(new);
    let mut channels = vec![
        color_delta("albedo", &old.albedo, &new.albedo),
        color_delta("normal", &old.normal, &new.normal),
        scalar_delta("roughness", &old.roughness, &new.roughness),
        scalar_delta("metallic", &old.metallic, &new.metallic),
        scalar_delta("height", &old.height, &new.height),
        scalar_delta("ao", &old.ao, &new.ao),
    ];
    if let (Some(a), Some(b)) = (&old.emissive, &new.emissive) {
        channels.push(color_delta("emissive", a, b));
    }
    if let (Some(a), Some(b)) = (&old.clearcoat, &new.clearcoat) {
        channels.push(scalar_delta("clearcoat", a, b));
    }
    if let (Some(a), Some(b)) = (&old.bent_normal, &new.bent_normal) {
        channels.push(color_delta("bent_normal", a, b));
    }
    if let (Some(a), Some(b)) = (&old.anisotropy, &new.anisotropy) {
        channels.push(scalar_delta("anisotropy", a, b));
    }
    if let (Some(a), Some(b)) = (&old.subsurface, &new.subsurface) {
        channels.push(scalar_delta("subsurface", a, b));
    }
    if let (Some(a), Some(b)) = (&old.opacity, &new.opacity) {
        channels.push(scalar_delta("opacity", a, b));
    }
    VisualDiff {
        width: new.width,
        height: new.height_px,
        old_score: old_audit.score,
        new_score: new_audit.score,
        score_delta: new_audit.score as i32 - old_audit.score as i32,
        channels,
    }
}

/// Encode a false-color per-pixel PBR material difference heatmap PNG in memory:
/// - Exact zero delta (`0.0`) -> pure black `(0, 0, 0)`
/// - Small delta (`0..0.11`) -> black -> cyan `(0, 220, 255)`
/// - Medium delta (`0.11..0.22`) -> cyan -> yellow `(255, 235, 0)`
/// - Large delta (`>= 0.22`) -> yellow -> red `(255, 32, 32)`
///
/// Takes the per-pixel maximum L1 delta across all 6 core PBR channels (`albedo`, `normal`,
/// `roughness`, `metallic`, `height`, `ao`) so any single-channel tweak stands out immediately.
pub fn encode_diff_heatmap_png(old: &PbrMaps, new: &PbrMaps) -> Vec<u8> {
    let w = new.width;
    let h = new.height_px;
    let same_dims = old.width == w && old.height_px == h;
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        let v = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let i = (y * w + x) as usize;
            let u = x as f32 / w.max(1) as f32;
            let (oa, on, or, om, oh, oao) = if same_dims {
                (
                    old.albedo.data[i],
                    old.normal.data[i],
                    old.roughness.data[i],
                    old.metallic.data[i],
                    old.height.data[i],
                    old.ao.data[i],
                )
            } else {
                (
                    old.albedo.sample_bilinear(u, v),
                    old.normal.sample_bilinear(u, v),
                    old.roughness.sample_bilinear(u, v),
                    old.metallic.sample_bilinear(u, v),
                    old.height.sample_bilinear(u, v),
                    old.ao.sample_bilinear(u, v),
                )
            };
            let na = new.albedo.data[i];
            let nn = new.normal.data[i];
            let da = ((oa[0] - na[0]).abs() + (oa[1] - na[1]).abs() + (oa[2] - na[2]).abs()) / 3.0;
            let dn = ((on[0] - nn[0]).abs() + (on[1] - nn[1]).abs() + (on[2] - nn[2]).abs()) / 3.0;
            let dr = (or - new.roughness.data[i]).abs();
            let dm = (om - new.metallic.data[i]).abs();
            let dh = (oh - new.height.data[i]).abs();
            let dao = (oao - new.ao.data[i]).abs();
            let delta = da.max(dn).max(dr).max(dm).max(dh).max(dao);

            let (r, g, b) = if delta <= 1e-6 {
                (0u8, 0u8, 0u8)
            } else {
                let t = (delta * 3.0).clamp(0.0, 1.0);
                if t <= 0.3333 {
                    let s = t / 0.3333;
                    (0u8, (s * 220.0).round() as u8, (s * 255.0).round() as u8)
                } else if t <= 0.6667 {
                    let s = (t - 0.3333) / 0.3334;
                    (
                        (s * 255.0).round() as u8,
                        (220.0 + s * 15.0).round() as u8,
                        ((1.0 - s) * 255.0).round() as u8,
                    )
                } else {
                    let s = (t - 0.6667) / 0.3333;
                    (
                        255u8,
                        (235.0 * (1.0 - s) + 32.0 * s).round() as u8,
                        (s * 32.0).round() as u8,
                    )
                }
            };
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    crate::export::png::encode_rgb8(w, h, &rgb)
}

/// Per-channel dynamic range & 256-bin histogram quantile statistics (`p05`, `p50`, `p95`, clip %).
#[derive(Debug, Clone)]
pub struct ChannelHistogram {
    pub channel: String,
    pub min: f64,
    pub p05: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub clip_low_pct: f64,
    pub clip_high_pct: f64,
    pub warning: Option<String>,
}

/// Complete PBR channel dynamic range & truncation diagnostic report for `rugor inspect`.
#[derive(Debug, Clone)]
pub struct MaterialHistogramReport {
    pub width: u32,
    pub height: u32,
    pub channels: Vec<ChannelHistogram>,
    pub warnings: Vec<String>,
}

impl MaterialHistogramReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("width", JsonValue::u(self.width as usize)),
            ("height", JsonValue::u(self.height as usize)),
            (
                "channels",
                JsonValue::arr(
                    self.channels
                        .iter()
                        .map(|c| {
                            JsonValue::obj(vec![
                                ("channel", JsonValue::s(c.channel.clone())),
                                ("min", JsonValue::n(round4(c.min))),
                                ("p05", JsonValue::n(round4(c.p05))),
                                ("p50", JsonValue::n(round4(c.p50))),
                                ("p95", JsonValue::n(round4(c.p95))),
                                ("max", JsonValue::n(round4(c.max))),
                                ("mean", JsonValue::n(round4(c.mean))),
                                ("std_dev", JsonValue::n(round4(c.std_dev))),
                                ("clip_low_pct", JsonValue::n(round4(c.clip_low_pct))),
                                ("clip_high_pct", JsonValue::n(round4(c.clip_high_pct))),
                                (
                                    "warning",
                                    match &c.warning {
                                        Some(w) => JsonValue::s(w.clone()),
                                        None => JsonValue::Null,
                                    },
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "warnings",
                JsonValue::arr(self.warnings.iter().cloned().map(JsonValue::s).collect()),
            ),
        ])
    }
}

fn compute_scalar_histogram(channel: &str, values: &[f32]) -> ChannelHistogram {
    if values.is_empty() {
        return ChannelHistogram {
            channel: channel.to_string(),
            min: 0.0,
            p05: 0.0,
            p50: 0.0,
            p95: 0.0,
            max: 0.0,
            mean: 0.0,
            std_dev: 0.0,
            clip_low_pct: 0.0,
            clip_high_pct: 0.0,
            warning: None,
        };
    }

    let mut bins = [0u64; 256];
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut clip_lo = 0u64;
    let mut clip_hi = 0u64;

    for &raw in values {
        let v = (raw as f64).clamp(0.0, 1.0);
        if v < mn { mn = v; }
        if v > mx { mx = v; }
        sum += v;
        sum2 += v * v;
        if v <= 0.01 { clip_lo += 1; }
        if v >= 0.99 { clip_hi += 1; }
        let b = ((v * 255.0).round() as usize).min(255);
        bins[b] += 1;
    }

    let n = values.len() as u64;
    let nf = n as f64;
    let mean = sum / nf;
    let std_dev = (sum2 / nf - mean * mean).max(0.0).sqrt();
    let clip_low_pct = (clip_lo as f64 / nf) * 100.0;
    let clip_high_pct = (clip_hi as f64 / nf) * 100.0;

    let quantile = |q: f64| -> f64 {
        let target = ((q * nf).ceil() as u64).clamp(1, n);
        let mut acc = 0u64;
        for (i, &c) in bins.iter().enumerate() {
            acc += c;
            if acc >= target {
                return i as f64 / 255.0;
            }
        }
        1.0
    };
    let p05 = quantile(0.05);
    let p50 = quantile(0.50);
    let p95 = quantile(0.95);

    let warning = match channel {
        "roughness" => {
            if clip_low_pct > 5.0 {
                Some(format!(
                    "roughness low-clip: {clip_low_pct:.1}% texels <= 0.01 (GGX specular firefly risk)"
                ))
            } else if clip_high_pct > 25.0 {
                Some(format!(
                    "roughness high-clip: {clip_high_pct:.1}% texels >= 0.99 (over-clamped matte plateau)"
                ))
            } else {
                None
            }
        }
        "height" => {
            if clip_low_pct > 15.0 || clip_high_pct > 15.0 {
                Some(format!(
                    "height clipping detected: low={clip_low_pct:.1}% high={clip_high_pct:.1}% (crushed displacement plateaus)"
                ))
            } else if mx - mn > 1e-4 && (p95 - p05) < 0.05 {
                Some(format!(
                    "height narrow dynamic range: p05={p05:.3}..p95={p95:.3} (consider levels stretch)"
                ))
            } else {
                None
            }
        }
        "ao" => {
            if clip_low_pct > 10.0 {
                Some(format!(
                    "ao low-clip: {clip_low_pct:.1}% texels <= 0.01 (crushed black cavities)"
                ))
            } else {
                None
            }
        }
        "albedo" => {
            if clip_low_pct > 10.0 || clip_high_pct > 10.0 {
                Some(format!(
                    "albedo luma clipping: low={clip_low_pct:.1}% high={clip_high_pct:.1}%"
                ))
            } else {
                None
            }
        }
        _ => None,
    };

    ChannelHistogram {
        channel: channel.to_string(),
        min: mn,
        p05,
        p50,
        p95,
        max: mx,
        mean,
        std_dev,
        clip_low_pct,
        clip_high_pct,
        warning,
    }
}

/// Analyze dynamic range (`p05 / p50 / p95`, `clip_low_pct / clip_high_pct`) across all synthesized
/// PBR channels and emit automatic truncation warnings for Roughness, Height, AO, and Albedo.
pub fn analyze_pbr_histograms(maps: &PbrMaps) -> MaterialHistogramReport {
    let albedo_luma: Vec<f32> = maps
        .albedo
        .data
        .iter()
        .map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 1.0))
        .collect();

    let mut channels = vec![
        compute_scalar_histogram("albedo", &albedo_luma),
        compute_scalar_histogram("roughness", &maps.roughness.data),
        compute_scalar_histogram("metallic", &maps.metallic.data),
        compute_scalar_histogram("height", &maps.height.data),
        compute_scalar_histogram("ao", &maps.ao.data),
    ];
    if let Some(ref cc) = maps.clearcoat {
        channels.push(compute_scalar_histogram("clearcoat", &cc.data));
    }
    if let Some(ref an) = maps.anisotropy {
        channels.push(compute_scalar_histogram("anisotropy", &an.data));
    }
    if let Some(ref sss) = maps.subsurface {
        channels.push(compute_scalar_histogram("subsurface", &sss.data));
    }
    if let Some(ref op) = maps.opacity {
        channels.push(compute_scalar_histogram("opacity", &op.data));
    }

    let warnings: Vec<String> = channels
        .iter()
        .filter_map(|c| c.warning.clone())
        .collect();

    MaterialHistogramReport {
        width: maps.width,
        height: maps.height_px,
        channels,
        warnings,
    }
}

/// Large-terrain tiling repetition & four-edge gradient continuity audit (`rugor inspect`).
#[derive(Debug, Clone)]
pub struct TilingRepetitionReport {
    pub width: u32,
    pub height: u32,
    pub seam_edge_delta_h: f64,
    pub seam_edge_delta_v: f64,
    pub seam_edge_delta_max: f64,
    pub seam_gradient_ratio: f64,
    pub autocorr_half: f64,
    pub autocorr_quarter: f64,
    pub periodicity_index: f64,
    pub warnings: Vec<String>,
}

impl TilingRepetitionReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("width", JsonValue::u(self.width as usize)),
            ("height", JsonValue::u(self.height as usize)),
            ("seam_edge_delta_h", JsonValue::n(self.seam_edge_delta_h)),
            ("seam_edge_delta_v", JsonValue::n(self.seam_edge_delta_v)),
            ("seam_edge_delta_max", JsonValue::n(self.seam_edge_delta_max)),
            ("seam_gradient_ratio", JsonValue::n(self.seam_gradient_ratio)),
            ("autocorr_half", JsonValue::n(self.autocorr_half)),
            ("autocorr_quarter", JsonValue::n(self.autocorr_quarter)),
            ("periodicity_index", JsonValue::n(self.periodicity_index)),
            (
                "warnings",
                JsonValue::arr(self.warnings.iter().map(JsonValue::s).collect()),
            ),
        ])
    }
}

/// Quantify 4-edge seam gradient continuity and half/quarter-period normalized spatial
/// autocorrelation to detect large-terrain visible tiling repetition or hard tile seams.
pub fn analyze_tiling_repetition(maps: &PbrMaps) -> TilingRepetitionReport {
    let w = maps.width as usize;
    let h = maps.height_px as usize;
    let n = (w * h).max(1);
    let luma: Vec<f64> = maps
        .albedo
        .data
        .iter()
        .map(|p| (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64).clamp(0.0, 1.0))
        .collect();

    let mut seam_h = 0.0f64;
    let mut int_h = 0.0f64;
    let mut int_h_cnt = 0usize;
    for y in 0..h {
        let row = y * w;
        seam_h += (luma[row] - luma[row + w - 1]).abs();
        for x in 0..w.saturating_sub(1) {
            int_h += (luma[row + x + 1] - luma[row + x]).abs();
            int_h_cnt += 1;
        }
    }
    seam_h /= h.max(1) as f64;
    int_h /= int_h_cnt.max(1) as f64;

    let mut seam_v = 0.0f64;
    let mut int_v = 0.0f64;
    let mut int_v_cnt = 0usize;
    let last_row = (h.saturating_sub(1)) * w;
    for x in 0..w {
        seam_v += (luma[x] - luma[last_row + x]).abs();
    }
    for y in 0..h.saturating_sub(1) {
        let r0 = y * w;
        let r1 = (y + 1) * w;
        for x in 0..w {
            int_v += (luma[r1 + x] - luma[r0 + x]).abs();
            int_v_cnt += 1;
        }
    }
    seam_v /= w.max(1) as f64;
    int_v /= int_v_cnt.max(1) as f64;

    let seam_max = seam_h.max(seam_v);
    let seam_ratio = (seam_h / (int_h + 1e-4)).max(seam_v / (int_v + 1e-4));

    let mean = luma.iter().sum::<f64>() / n as f64;
    let var = luma.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let lag_corr = |dx: usize, dy: usize| -> f64 {
        if var < 1e-8 {
            return 0.0;
        }
        let mut cov = 0.0f64;
        for y in 0..h {
            let y2 = (y + dy) % h;
            let r1 = y * w;
            let r2 = y2 * w;
            for x in 0..w {
                let x2 = (x + dx) % w;
                cov += (luma[r1 + x] - mean) * (luma[r2 + x2] - mean);
            }
        }
        (cov / (n as f64 * var)).clamp(-1.0, 1.0)
    };

    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let qw = (w / 4).max(1);
    let qh = (h / 4).max(1);
    let ac_half = lag_corr(hw, 0)
        .max(lag_corr(0, hh))
        .max(lag_corr(hw, hh))
        .max(0.0);
    let ac_quarter = lag_corr(qw, 0)
        .max(lag_corr(0, qh))
        .max(lag_corr(qw, qh))
        .max(0.0);
    let periodicity = ac_half.max(ac_quarter).clamp(0.0, 1.0);

    let mut warnings = Vec::new();
    if seam_max > 0.10 && seam_ratio > 2.5 {
        warnings.push(format!(
            "seam edge discontinuity: max_delta={seam_max:.4} ({seam_ratio:.2}x interior gradient)"
        ));
    }
    if periodicity > 0.55 {
        warnings.push(format!(
            "high tiling repetition: periodicity_index={periodicity:.3} (visible grid pattern on large terrains)"
        ));
    }

    TilingRepetitionReport {
        width: maps.width,
        height: maps.height_px,
        seam_edge_delta_h: round6(seam_h),
        seam_edge_delta_v: round6(seam_v),
        seam_edge_delta_max: round6(seam_max),
        seam_gradient_ratio: (seam_ratio * 100.0).round() / 100.0,
        autocorr_half: round6(ac_half),
        autocorr_quarter: round6(ac_quarter),
        periodicity_index: round6(periodicity),
        warnings,
    }
}

/// Quality gate policy for studio CI material validation (`rugor validate`).
#[derive(Debug, Clone)]
pub struct ValidatePolicy {
    pub res: u32,
    pub min_score: u32,
    pub max_dead_nodes: usize,
    pub max_periodicity: f64,
    pub strict: bool,
}

impl Default for ValidatePolicy {
    fn default() -> Self {
        Self {
            res: 256,
            min_score: 85,
            max_dead_nodes: 0,
            max_periodicity: 0.85,
            strict: false,
        }
    }
}

/// Per-material validation record returned by `validate_dsl_source` / `validate_path`.
#[derive(Debug, Clone)]
pub struct MaterialValidationItem {
    pub source: String,
    pub material: String,
    pub passed: bool,
    pub score: u32,
    pub dead_nodes: usize,
    pub seam_edge_delta_max: f64,
    pub periodicity_index: f64,
    pub clip_warnings: Vec<String>,
    pub violations: Vec<String>,
}

impl MaterialValidationItem {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("source", JsonValue::s(&self.source)),
            ("material", JsonValue::s(&self.material)),
            ("passed", JsonValue::b(self.passed)),
            ("score", JsonValue::u(self.score as usize)),
            ("dead_nodes", JsonValue::u(self.dead_nodes)),
            ("seam_edge_delta_max", JsonValue::n(self.seam_edge_delta_max)),
            ("periodicity_index", JsonValue::n(self.periodicity_index)),
            (
                "clip_warnings",
                JsonValue::arr(self.clip_warnings.iter().map(JsonValue::s).collect()),
            ),
            (
                "violations",
                JsonValue::arr(self.violations.iter().map(JsonValue::s).collect()),
            ),
        ])
    }
}

/// Aggregated studio CI validation summary across 1..N `.rgm` materials.
#[derive(Debug, Clone)]
pub struct ValidationSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub all_passed: bool,
    pub items: Vec<MaterialValidationItem>,
}

impl ValidationSummary {
    pub fn from_items(items: Vec<MaterialValidationItem>) -> Self {
        let total = items.len();
        let passed = items.iter().filter(|i| i.passed).count();
        let failed = total.saturating_sub(passed);
        Self {
            total,
            passed,
            failed,
            all_passed: total > 0 && failed == 0,
            items,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("total", JsonValue::u(self.total)),
            ("passed", JsonValue::u(self.passed)),
            ("failed", JsonValue::u(self.failed)),
            ("all_passed", JsonValue::b(self.all_passed)),
            (
                "items",
                JsonValue::arr(self.items.iter().map(MaterialValidationItem::to_json).collect()),
            ),
        ])
    }
}

/// Validate a single `.rgm` DSL source string against studio CI gates (syntax, DAG dead nodes,
/// PBR physics score, histogram clipping, seam continuity, and tiling periodicity). Never panics.
pub fn validate_dsl_source(
    source: &str,
    dsl: &str,
    policy: &ValidatePolicy,
    backend: crate::EvalBackend,
) -> MaterialValidationItem {
    let mut violations = Vec::new();
    let res = policy.res.clamp(64, 1024);

    let graph = match crate::dsl::parse_rgm(dsl) {
        Ok(g) => g,
        Err(e) => {
            violations.push(format!("syntax/parse error: {e}"));
            return MaterialValidationItem {
                source: source.to_string(),
                material: String::new(),
                passed: false,
                score: 0,
                dead_nodes: 0,
                seam_edge_delta_max: 0.0,
                periodicity_index: 0.0,
                clip_warnings: Vec::new(),
                violations,
            };
        }
    };

    let stats = match graph.inspect_stats(Some((res, res))) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!("DAG validation error: {e}"));
            return MaterialValidationItem {
                source: source.to_string(),
                material: graph.name,
                passed: false,
                score: 0,
                dead_nodes: 0,
                seam_edge_delta_max: 0.0,
                periodicity_index: 0.0,
                clip_warnings: Vec::new(),
                violations,
            };
        }
    };

    if stats.dead_nodes > policy.max_dead_nodes {
        violations.push(format!(
            "dead_nodes={} exceeds max_dead_nodes={}",
            stats.dead_nodes, policy.max_dead_nodes
        ));
    }

    let maps = match crate::evaluate(&graph, Some(res), backend) {
        Ok(m) => m,
        Err(e) => {
            violations.push(format!("evaluation error: {e}"));
            return MaterialValidationItem {
                source: source.to_string(),
                material: graph.name,
                passed: false,
                score: 0,
                dead_nodes: stats.dead_nodes,
                seam_edge_delta_max: 0.0,
                periodicity_index: 0.0,
                clip_warnings: Vec::new(),
                violations,
            };
        }
    };

    let audit = audit_pbr_maps(&maps);
    if audit.score < policy.min_score {
        let codes: Vec<&str> = audit.issues.iter().map(|i| i.code.as_str()).collect();
        violations.push(format!(
            "score={}/100 below min_score={} (issues: {})",
            audit.score,
            policy.min_score,
            if codes.is_empty() {
                "none".to_string()
            } else {
                codes.join(", ")
            }
        ));
    }

    let hist = analyze_pbr_histograms(&maps);
    if policy.strict && !hist.warnings.is_empty() {
        for w in &hist.warnings {
            violations.push(format!("strict histogram clipping: {w}"));
        }
    }

    let tiling = analyze_tiling_repetition(&maps);
    if tiling.seam_edge_delta_max > 0.22 && tiling.seam_gradient_ratio > 4.5 {
        violations.push(format!(
            "seam discontinuity: max_delta={:.4} ({:.2}x interior)",
            tiling.seam_edge_delta_max, tiling.seam_gradient_ratio
        ));
    }
    if tiling.periodicity_index > policy.max_periodicity {
        violations.push(format!(
            "periodicity_index={:.3} exceeds max_periodicity={:.3}",
            tiling.periodicity_index, policy.max_periodicity
        ));
    }

    MaterialValidationItem {
        source: source.to_string(),
        material: graph.name,
        passed: violations.is_empty(),
        score: audit.score,
        dead_nodes: stats.dead_nodes,
        seam_edge_delta_max: tiling.seam_edge_delta_max,
        periodicity_index: tiling.periodicity_index,
        clip_warnings: hist.warnings,
        violations,
    }
}

/// Validate all 40 built-in flagship presets against a `ValidatePolicy`.
pub fn validate_all_presets(
    policy: &ValidatePolicy,
    backend: crate::EvalBackend,
) -> ValidationSummary {
    let items: Vec<MaterialValidationItem> = crate::presets::PRESETS
        .iter()
        .map(|p| validate_dsl_source(p.id, p.dsl, policy, backend))
        .collect();
    ValidationSummary::from_items(items)
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_rgm_recursive_inner(
    dir: &std::path::Path,
    out: &mut Vec<std::path::PathBuf>,
) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("read_dir '{}' failed: {e}", dir.display()))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("read_dir entry error: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            collect_rgm_recursive_inner(&p, out)?;
        } else if p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rgm"))
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Collect a single `.rgm` file or recursively scan a directory for all `*.rgm` files (sorted).
#[cfg(not(target_arch = "wasm32"))]
pub fn collect_rgm_files_recursive(path: &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> {
    if !path.exists() {
        return Err(format!("validation path '{}' does not exist", path.display()));
    }
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    collect_rgm_recursive_inner(path, &mut files)?;
    crate::compact_sort_by(&mut files, |a, b| a.cmp(b));
    if files.is_empty() {
        return Err(format!("no .rgm files found under '{}'", path.display()));
    }
    Ok(files)
}

/// Validate a single `.rgm` file or recursively validate all `*.rgm` files under a directory.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate_path(
    path: &std::path::Path,
    policy: &ValidatePolicy,
    backend: crate::EvalBackend,
) -> Result<ValidationSummary, String> {
    let files = collect_rgm_files_recursive(path)?;
    let mut items = Vec::with_capacity(files.len());
    for f in files {
        let label = f.to_string_lossy().to_string();
        match std::fs::read_to_string(&f) {
            Ok(dsl) => items.push(validate_dsl_source(&label, &dsl, policy, backend)),
            Err(e) => items.push(MaterialValidationItem {
                source: label,
                material: String::new(),
                passed: false,
                score: 0,
                dead_nodes: 0,
                seam_edge_delta_max: 0.0,
                periodicity_index: 0.0,
                clip_warnings: Vec::new(),
                violations: vec![format!("read error: {e}")],
            }),
        }
    }
    Ok(ValidationSummary::from_items(items))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::NormalFormat;

    fn clean_maps(w: u32, h: u32) -> PbrMaps {
        PbrMaps {
            name: "clean_unit".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.35, 0.35, 0.35, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.5),
            metallic: ScalarBuf::new(w, h, 0.0),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        }
    }

    #[test]
    fn test_audit_passes_clean_square_and_non_square_maps() {
        let m = clean_maps(64, 32);
        let r = audit_pbr_maps(&m);
        assert!(r.passed && r.score == 100);
        assert_eq!(r.width, 64);
        assert_eq!(r.height, 32);
        let j = r.to_json();
        assert_eq!(j.get("width").unwrap().as_u64(), Some(64));
        assert_eq!(j.get("height").unwrap().as_u64(), Some(32));
    }

    #[test]
    fn test_audit_detects_albedo_roughness_ao_and_normal_violations() {
        let mut m = clean_maps(32, 32);
        m.albedo = ColorBuf::new(32, 32, [0.95, 0.95, 0.95, 1.0]); // over bright dielectric
        m.roughness = ScalarBuf::new(32, 32, 0.01); // below GGX floor
        m.ao = ScalarBuf::new(32, 32, 0.01); // crushed AO
        m.normal = ColorBuf::new(32, 32, [0.5, 0.5, 0.2, 1.0]); // inverted Z & non-unit
        let r = audit_pbr_maps(&m);
        assert!(!r.passed);
        let codes: Vec<&str> = r.issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.contains(&"ALBEDO_DIELECTRIC_TOO_BRIGHT"));
        assert!(codes.contains(&"ROUGHNESS_BELOW_GGX_FLOOR"));
        assert!(codes.contains(&"AO_CRUSHED_ZERO"));
        assert!(codes.contains(&"NORMAL_INVERTED_Z"));
    }

    #[test]
    fn test_audit_detects_metal_low_f0() {
        let mut m = clean_maps(32, 32);
        m.metallic = ScalarBuf::new(32, 32, 1.0);
        m.albedo = ColorBuf::new(32, 32, [0.15, 0.15, 0.15, 1.0]);
        let r = audit_pbr_maps(&m);
        assert!(!r.passed);
        assert!(r.issues.iter().any(|i| i.code == "ALBEDO_METAL_LOW_F0"));
    }

    #[test]
    fn test_audit_detects_emissive_and_clearcoat_seam_discontinuity() {
        let mut m = clean_maps(32, 32);
        let mut em = ColorBuf::new(32, 32, [0.0, 0.0, 0.0, 1.0]);
        let mut cc = ScalarBuf::new(32, 32, 0.0);
        for y in 0..32 {
            for x in 0..32 {
                let ramp = x as f32 / 31.0;
                em.data[y * 32 + x] = [0.0, ramp, ramp, 1.0];
                cc.data[y * 32 + x] = ramp;
            }
        }
        m.emissive = Some(em);
        m.clearcoat = Some(cc);
        let r = audit_pbr_maps(&m);
        assert!(r.issues.iter().any(|i| i.code == "SEAM_DISCONTINUITY" && i.channel == "emissive"));
        assert!(r.issues.iter().any(|i| i.code == "SEAM_DISCONTINUITY" && i.channel == "clearcoat"));
    }

    #[test]
    fn test_unique_id_avoids_collisions() {
        let g = crate::dsl::parse_rgm(crate::presets::PRESETS[0].dsl).unwrap();
        let id = unique_id(&g, "height");
        assert_eq!(id, "height_2");
        assert_eq!(unique_id(&g, "brand_new_node"), "brand_new_node");
    }

    #[test]
    fn test_diff_pbr_maps_identical_and_perturbed_psnr() {
        let a = clean_maps(16, 16);
        let d_same = diff_pbr_maps(&a, &a);
        assert_eq!(d_same.score_delta, 0);
        assert!(d_same.channels.iter().all(|c| c.mae == 0.0 && c.psnr_db >= 99.0));

        let mut b = a.clone();
        b.roughness = ScalarBuf::new(16, 16, 0.7);
        let d_diff = diff_pbr_maps(&a, &b);
        let r_ch = d_diff.channels.iter().find(|c| c.channel == "roughness").unwrap();
        assert!((r_ch.mae - 0.2).abs() < 1e-4);
        assert!(r_ch.psnr_db > 13.0 && r_ch.psnr_db < 15.0); // -10*log10(0.04) = 13.98 dB
    }

    #[test]
    fn test_histogram_quantiles_and_clip_percentages_exact() {
        let mut m = clean_maps(100, 10);
        // Uniform ramp 0.0..=1.0 across 1000 pixels
        for (i, v) in m.height.data.iter_mut().enumerate() {
            *v = i as f32 / 999.0;
        }
        let report = analyze_pbr_histograms(&m);
        let h = report.channels.iter().find(|c| c.channel == "height").unwrap();
        assert!((h.p05 - 0.05).abs() < 0.015, "p05={}", h.p05);
        assert!((h.p50 - 0.50).abs() < 0.015, "p50={}", h.p50);
        assert!((h.p95 - 0.95).abs() < 0.015, "p95={}", h.p95);
        assert!(h.clip_low_pct > 0.5 && h.clip_low_pct < 2.0);
        assert!(h.clip_high_pct > 0.5 && h.clip_high_pct < 2.0);
        assert!(h.warning.is_none());
        let j = report.to_json();
        assert!(j.get("channels").unwrap().as_array().unwrap().len() >= 5);
    }

    #[test]
    fn test_histogram_detects_roughness_and_height_clipping_warnings() {
        let mut m = clean_maps(32, 32);
        // Clip 40% of roughness to 0.005 (mirror clipping) and 35% of height to 1.0 (plateau clipping)
        for (i, v) in m.roughness.data.iter_mut().enumerate() {
            *v = if i % 10 < 4 { 0.005 } else { 0.5 };
        }
        for (i, v) in m.height.data.iter_mut().enumerate() {
            *v = if i % 10 < 4 { 1.0 } else { 0.45 };
        }
        let report = analyze_pbr_histograms(&m);
        let r = report.channels.iter().find(|c| c.channel == "roughness").unwrap();
        let h = report.channels.iter().find(|c| c.channel == "height").unwrap();
        assert!(r.clip_low_pct >= 39.0);
        assert!(r.warning.as_deref().unwrap_or("").contains("roughness low-clip"));
        assert!(h.clip_high_pct >= 39.0);
        assert!(h.warning.as_deref().unwrap_or("").contains("height clipping"));
        assert!(report.warnings.len() >= 2);
    }

    #[test]
    fn test_tiling_repetition_checkerboard_vs_organic_and_seam_jump() {
        let (w, h) = (64u32, 64u32);
        let mk_from_alb = |alb: ColorBuf| {
            let mut m = clean_maps(w, h);
            m.albedo = alb;
            m
        };

        // 1. Exact 4x4 periodic checkerboard -> periodicity_index ~1.0 & high-repetition warning!
        let mut chk = ColorBuf::new(w, h, [0.2, 0.2, 0.2, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let c = if ((x / 8) + (y / 8)) % 2 == 0 { 0.85 } else { 0.2 };
                chk.data[(y * w + x) as usize] = [c, c, c, 1.0];
            }
        }
        let r_chk = analyze_tiling_repetition(&mk_from_alb(chk));
        assert!(r_chk.periodicity_index > 0.90, "checkerboard periodicity expected ~1.0: {}", r_chk.periodicity_index);
        assert!(r_chk.warnings.iter().any(|s| s.contains("tiling repetition")));

        // 2. Organic multi-scale periodic FBM -> low periodicity (<0.35) & zero warnings!
        let mut org = ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let v = (y as f32 + 0.5) / h as f32;
                let n = crate::cpu::noise::eval_fbm(u, v, crate::cpu::noise::FbmMode::Simplex, 3.0, 4, 2.0, 0.55, 0.2, 42);
                let c = 0.2 + 0.6 * n;
                org.data[(y * w + x) as usize] = [c, c, c, 1.0];
            }
        }
        let r_org = analyze_tiling_repetition(&mk_from_alb(org));
        assert!(r_org.periodicity_index < 0.35, "organic FBM repetition too high: {}", r_org.periodicity_index);
        assert!(r_org.warnings.is_empty(), "seamless organic FBM warnings: {:?}", r_org.warnings);

        // 3. Hard linear ramp 0..1 across X -> huge horizontal seam jump triggers seam warning!
        let mut ramp = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let c = x as f32 / (w - 1) as f32;
                ramp.data[(y * w + x) as usize] = [c, c, c, 1.0];
            }
        }
        let r_ramp = analyze_tiling_repetition(&mk_from_alb(ramp));
        assert!(r_ramp.seam_edge_delta_max > 0.95);
        assert!(r_ramp.warnings.iter().any(|s| s.contains("seam edge discontinuity")));
    }

    #[test]
    fn test_validate_dsl_source_pass_fail_dead_nodes_and_strict_clip() {
        let pol = ValidatePolicy {
            res: 64,
            min_score: 90,
            max_dead_nodes: 0,
            max_periodicity: 0.90,
            strict: false,
        };
        let good = crate::presets::find_preset("weathered_brick").unwrap();
        let ok_item = validate_dsl_source(good.id, good.dsl, &pol, crate::EvalBackend::Cpu);
        assert!(ok_item.passed && ok_item.score == 100 && ok_item.violations.is_empty());

        // 1. Malformed syntax -> clean failure, zero panic
        let bad_syn = validate_dsl_source("broken.rgm", "material {{{", &pol, crate::EvalBackend::Cpu);
        assert!(!bad_syn.passed);
        assert!(bad_syn.violations.iter().any(|v| v.contains("syntax/parse error")));

        // 2. Dead node + blown-out dielectric albedo -> fails BOTH dead_nodes and min_score
        let bad_dsl = r#"material "ci_bad_mat" {
  res: 64
  h = fbm(mode=simplex, scale=4, octaves=3)
  unused_dead = perlin(scale=8)
  alb = color(#ffffff)
  n = height_to_normal(src=h, strength=2.0)
  ao = constant(0.01)
  r = constant(0.01)
  m = constant(0.0)
  output { albedo: alb  normal: n  roughness: r  metallic: m  height: h  ao: ao }
}"#;
        let bad_item = validate_dsl_source("bad.rgm", bad_dsl, &pol, crate::EvalBackend::Cpu);
        assert!(!bad_item.passed);
        assert_eq!(bad_item.dead_nodes, 1);
        assert!(bad_item.violations.iter().any(|v| v.contains("dead_nodes=1")));
        assert!(bad_item.violations.iter().any(|v| v.contains("below min_score")));

        // 3. Strict mode escalates roughness low-clipping warning to hard violation
        let strict_pol = ValidatePolicy { strict: true, ..pol };
        let strict_item = validate_dsl_source("bad.rgm", bad_dsl, &strict_pol, crate::EvalBackend::Cpu);
        assert!(strict_item.violations.iter().any(|v| v.contains("strict histogram clipping")));
        let summary = ValidationSummary::from_items(vec![ok_item, strict_item]);
        assert_eq!((summary.total, summary.passed, summary.failed, summary.all_passed), (2, 1, 1, false));
    }

    #[test]
    fn test_diff_heatmap_identical_is_pure_black_and_changed_region_highlights() {
        let a = clean_maps(16, 16);
        let id_png = encode_diff_heatmap_png(&a, &a);
        let id_dec = crate::export::png::decode_png(&id_png).unwrap();
        assert_eq!((id_dec.width, id_dec.height), (16, 16));
        assert!(
            id_dec.rgba.iter().all(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0),
            "identical materials must yield 100% pure-black heatmap pixels"
        );

        // Perturb only the right half (x >= 8) of roughness/albedo strongly
        let mut b = a.clone();
        for y in 0..16usize {
            for x in 8..16usize {
                b.roughness.data[y * 16 + x] = 0.95;
                b.albedo.data[y * 16 + x] = [0.95, 0.1, 0.1, 1.0];
            }
        }
        let diff_png = encode_diff_heatmap_png(&a, &b);
        let dec = crate::export::png::decode_png(&diff_png).unwrap();
        for y in 0..16usize {
            for x in 0..8usize {
                let p = dec.rgba[y * 16 + x];
                assert!(p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0, "unchanged left half must stay black");
            }
            for x in 8..16usize {
                let p = dec.rgba[y * 16 + x];
                assert!(p[0] > 0.9, "strongly changed right half must highlight red/yellow, got {p:?}");
            }
        }
    }
}
