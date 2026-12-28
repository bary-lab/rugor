//! Built-in AAA PBR Material Presets (40 production presets, compact `.rgm` DSL < 650 tokens each).
//! Stored as human-readable UTF-8 in `src/presets_data.txt`, losslessly zlib-compressed at build
//! time into `$OUT_DIR/presets.zlib` (~56 KB binary savings across both `lite` and `gpu` tiers),
//! and lazily inflated once on first access with zero `unsafe` and zero panics.

use std::ops::Deref;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct PresetInfo {
    pub id: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub dsl: &'static str,
}

const PRESETS_ZLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/presets.zlib"));

fn parse_presets_str(raw: &'static str) -> Vec<PresetInfo> {
    let mut out = Vec::with_capacity(40);
    for block in raw.split("=== PRESET ") {
        if block.is_empty() {
            continue;
        }
        let Some((header, rest)) = block.split_once(" ===\n") else {
            continue;
        };
        let Some((id, category)) = header.split_once(" | ") else {
            continue;
        };
        let Some((summary, dsl_raw)) = rest.split_once("\n---\n") else {
            continue;
        };
        let dsl = dsl_raw.strip_suffix('\n').unwrap_or(dsl_raw);
        out.push(PresetInfo {
            id: id.trim(),
            category: category.trim(),
            summary: summary.trim(),
            dsl,
        });
    }
    out
}

fn parse_presets_normalized(text: String) -> Vec<PresetInfo> {
    let clean = if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    };
    let leaked: &'static str = Box::leak(clean.into_boxed_str());
    parse_presets_str(leaked)
}

fn all_presets() -> &'static [PresetInfo] {
    static CACHE: OnceLock<Vec<PresetInfo>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let Ok(bytes) = miniz_oxide::inflate::decompress_to_vec_zlib(PRESETS_ZLIB) else {
                return Vec::new();
            };
            let Ok(text) = String::from_utf8(bytes) else {
                return Vec::new();
            };
            parse_presets_normalized(text)
        })
        .as_slice()
}

/// Zero-sized catalog handle preserving 100% source compatibility with `&[PresetInfo]`
/// (`PRESETS.len()`, `PRESETS[i]`, `PRESETS.iter()`, `for p in PRESETS`, `for p in &PRESETS`).
#[derive(Debug, Clone, Copy)]
pub struct PresetCatalog;

impl PresetCatalog {
    #[inline]
    pub fn as_slice(&self) -> &'static [PresetInfo] {
        all_presets()
    }

    #[inline]
    pub fn len(&self) -> usize {
        all_presets().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        all_presets().is_empty()
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'static, PresetInfo> {
        all_presets().iter()
    }
}

impl Deref for PresetCatalog {
    type Target = [PresetInfo];

    #[inline]
    fn deref(&self) -> &Self::Target {
        all_presets()
    }
}

impl IntoIterator for PresetCatalog {
    type Item = &'static PresetInfo;
    type IntoIter = std::slice::Iter<'static, PresetInfo>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        all_presets().iter()
    }
}

impl IntoIterator for &PresetCatalog {
    type Item = &'static PresetInfo;
    type IntoIter = std::slice::Iter<'static, PresetInfo>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        all_presets().iter()
    }
}

pub const PRESETS: PresetCatalog = PresetCatalog;

pub fn find_preset(name: &str) -> Option<&'static PresetInfo> {
    let q = name.trim().to_ascii_lowercase();
    PRESETS
        .iter()
        .find(|p| p.id == q || p.id.replace('_', "-") == q)
}

/// Active extended PBR channels declared in a preset's `output { ... }` block.
pub fn preset_extended_channels(p: &PresetInfo) -> Vec<&'static str> {
    let mut out = Vec::new();
    let tail = p.dsl.split("output {").nth(1).unwrap_or("");
    for ch in [
        "clearcoat",
        "subsurface",
        "emissive",
        "anisotropy",
        "bent_normal",
        "opacity",
    ] {
        if tail.contains(&format!("{ch}:")) {
            out.push(ch);
        }
    }
    out
}

/// Zero-pointer compact domain tags derived directly from a preset's category, id, and summary.
pub fn preset_tags(p: &PresetInfo) -> Vec<&'static str> {
    let mut tags: Vec<&'static str> = Vec::with_capacity(6);
    let mut push = |t: &'static str| {
        if !tags.contains(&t) {
            tags.push(t);
        }
    };
    let cat = p.category;
    let id = p.id;
    let sum = p.summary;
    match cat {
        "metal" => push("metal"),
        "wood" => {
            push("wood");
            push("architectural");
        }
        "stone" | "masonry" | "concrete" => {
            push("stone");
            push("architectural");
        }
        "fabric" | "textile" => push("fabric"),
        "ceramic" | "tile" | "glass" => {
            push("ceramic");
            push("architectural");
        }
        "organic" | "nature" => push("organic"),
        "tech" | "scifi" => push("scifi"),
        _ => {}
    }
    if id.contains("carbon") || id.contains("pcb") || id.contains("geodesic") || id.contains("titanium") {
        push("scifi");
    }
    if id.contains("glass") || sum.contains("glass") {
        push("glass");
    }
    if id.contains("brick") || id.contains("tile") || id.contains("cobble") || id.contains("parquet") || id.contains("roof") || id.contains("mosaic") || id.contains("zellige") || id.contains("chevron") || id.contains("herringbone") {
        push("architectural");
    }
    if id.contains("moss") || id.contains("sand") || id.contains("lunar") || id.contains("agate") {
        push("organic");
    }
    if id.contains("steel") || id.contains("iron") || id.contains("copper") || id.contains("aluminum") || id.contains("chainmail") || id.contains("hull") || id.contains("armor") {
        push("metal");
    }
    tags
}

/// Multi-dimensional preset search matching free-text query (against id, category, tags, summary,
/// and ops) and optional comma-separated `--has` extended PBR channel filter
/// (`clearcoat`, `subsurface`, `emissive`, `anisotropy`, `bent_normal`).
pub fn search_presets(query: &str, has_channel: Option<&str>) -> Vec<&'static PresetInfo> {
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let req_channels: Vec<String> = has_channel
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    PRESETS
        .iter()
        .filter(|p| {
            let exts = preset_extended_channels(p);
            for rc in &req_channels {
                if !exts.contains(&rc.as_str()) {
                    return false;
                }
            }
            if terms.is_empty() {
                return true;
            }
            let tags = preset_tags(p);
            let id_lc = p.id.to_ascii_lowercase();
            let cat_lc = p.category.to_ascii_lowercase();
            let sum_lc = p.summary.to_ascii_lowercase();
            terms.iter().all(|term| {
                id_lc.contains(term)
                    || cat_lc.contains(term)
                    || sum_lc.contains(term)
                    || tags.iter().any(|t| t.contains(term.as_str()))
                    || exts.iter().any(|e| e.contains(term.as_str()))
            })
        })
        .collect()
}

/// Compact 12-D perceptual visual descriptor extracted in sRGB space for reverse photo-to-preset
/// matching (`rugor match`): mean RGB (3), std RGB (3), HSV circular hue/sat/val (4), Sobel edge
/// energy (1), and normalized high-frequency detail ratio (1).
#[derive(Debug, Clone, Copy)]
pub struct VisualFeatures {
    pub v: [f32; 12],
}

fn extract_features_from_srgb_grid(w: usize, h: usize, rgb: &[[f32; 3]]) -> VisualFeatures {
    let n = (w * h).max(1) as f32;
    let mut sum_rgb = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];
    let mut sum_hx = 0.0f64;
    let mut sum_hy = 0.0f64;
    let mut sum_s = 0.0f64;
    let mut sum_v = 0.0f64;
    let mut luma = Vec::with_capacity(w * h);

    for &[r, g, b] in rgb {
        let rf = r as f64;
        let gf = g as f64;
        let bf = b as f64;
        sum_rgb[0] += rf;
        sum_rgb[1] += gf;
        sum_rgb[2] += bf;
        sum_sq[0] += rf * rf;
        sum_sq[1] += gf * gf;
        sum_sq[2] += bf * bf;

        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let d = mx - mn;
        let sat = if mx > 1e-5 { d / mx } else { 0.0 };
        let hue = if d <= 1e-5 {
            0.0f32
        } else if (mx - r).abs() < 1e-6 {
            ((g - b) / d).rem_euclid(6.0) / 6.0
        } else if (mx - g).abs() < 1e-6 {
            ((b - r) / d + 2.0) / 6.0
        } else {
            ((r - g) / d + 4.0) / 6.0
        };
        let ang = hue * std::f32::consts::TAU;
        sum_hx += (ang.cos() * sat) as f64;
        sum_hy += (ang.sin() * sat) as f64;
        sum_s += sat as f64;
        sum_v += mx as f64;
        luma.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
    }

    let nf = n as f64;
    let mean = [
        (sum_rgb[0] / nf) as f32,
        (sum_rgb[1] / nf) as f32,
        (sum_rgb[2] / nf) as f32,
    ];
    let std = [
        (sum_sq[0] / nf - (mean[0] as f64).powi(2)).max(0.0).sqrt() as f32,
        (sum_sq[1] / nf - (mean[1] as f64).powi(2)).max(0.0).sqrt() as f32,
        (sum_sq[2] / nf - (mean[2] as f64).powi(2)).max(0.0).sqrt() as f32,
    ];

    let mut sobel_sum = 0.0f64;
    let mut hf_sum = 0.0f64;
    let mut l_mean = 0.0f64;
    for &lv in &luma {
        l_mean += lv as f64;
    }
    l_mean /= nf;
    let mut l_var = 0.0f64;
    for &lv in &luma {
        let d = lv as f64 - l_mean;
        l_var += d * d;
    }
    let l_std = (l_var / nf).sqrt() + 0.02;

    if w >= 2 && h >= 2 {
        let at = |x: usize, y: usize| -> f32 { luma[(y % h) * w + (x % w)] };
        for y in 0..h {
            let ym = (y + h - 1) % h;
            let yp = (y + 1) % h;
            for x in 0..w {
                let xm = (x + w - 1) % w;
                let xp = (x + 1) % w;
                let tl = at(xm, ym);
                let tc = at(x, ym);
                let tr = at(xp, ym);
                let ml = at(xm, y);
                let mc = at(x, y);
                let mr = at(xp, y);
                let bl = at(xm, yp);
                let bc = at(x, yp);
                let br = at(xp, yp);
                let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                sobel_sum += ((gx * gx + gy * gy).sqrt() * 0.25) as f64;
                let avg4 = 0.25 * (tc + bc + ml + mr);
                hf_sum += (mc - avg4).abs() as f64;
            }
        }
    }

    let edge_energy = (sobel_sum / nf).clamp(0.0, 1.0) as f32;
    let hf_ratio = ((hf_sum / nf) / l_std).clamp(0.0, 1.0) as f32;

    VisualFeatures {
        v: [
            mean[0],
            mean[1],
            mean[2],
            std[0],
            std[1],
            std[2],
            (sum_hx / nf) as f32,
            (sum_hy / nf) as f32,
            (sum_s / nf) as f32,
            (sum_v / nf) as f32,
            edge_energy,
            hf_ratio,
        ],
    }
}

/// Extract visual features from a linear `ColorBuf` (converted to perceptual sRGB so it matches
/// exported 8-bit sRGB PNG albedo textures with near-zero quantization drift).
pub fn extract_features_color_buf(buf: &crate::image::ColorBuf, target_res: u32) -> VisualFeatures {
    let tr = target_res.clamp(16, 128) as usize;
    let mut rgb = Vec::with_capacity(tr * tr);
    let sw = buf.width as usize;
    let sh = buf.height as usize;
    for y in 0..tr {
        let sy = (y * sh) / tr;
        for x in 0..tr {
            let sx = (x * sw) / tr;
            let p = buf.data[sy * sw + sx];
            rgb.push([
                crate::image::linear_to_srgb(p[0]),
                crate::image::linear_to_srgb(p[1]),
                crate::image::linear_to_srgb(p[2]),
            ]);
        }
    }
    extract_features_from_srgb_grid(tr, tr, &rgb)
}

/// Extract visual features directly from decoded sRGB PNG bytes (`decode_png`).
pub fn extract_features_png_bytes(png_bytes: &[u8], target_res: u32) -> Result<VisualFeatures, String> {
    let dec = crate::export::png::decode_png(png_bytes)?;
    let tr = target_res.clamp(16, 128) as usize;
    let sw = dec.width as usize;
    let sh = dec.height as usize;
    let mut rgb = Vec::with_capacity(tr * tr);
    for y in 0..tr {
        let sy = (y * sh) / tr;
        for x in 0..tr {
            let sx = (x * sw) / tr;
            let px = dec.rgba[sy * sw + sx];
            rgb.push([px[0], px[1], px[2]]);
        }
    }
    Ok(extract_features_from_srgb_grid(tr, tr, &rgb))
}

fn feature_distance(a: &VisualFeatures, b: &VisualFeatures) -> f32 {
    const W: [f32; 12] = [1.5, 1.5, 1.5, 1.2, 1.2, 1.2, 1.4, 1.4, 1.1, 1.1, 1.3, 1.0];
    let mut acc = 0.0f32;
    for ((&av, &bv), &wt) in a.v.iter().zip(b.v.iter()).zip(W.iter()) {
        let d = av - bv;
        acc += wt * d * d;
    }
    acc.sqrt()
}

/// Ranked preset match entry returned by `match_png_bytes_to_presets` / `rugor match`.
#[derive(Debug, Clone)]
pub struct PresetMatch {
    pub id: &'static str,
    pub category: &'static str,
    pub similarity: f64,
    pub distance: f64,
    pub summary: &'static str,
}

impl PresetMatch {
    pub fn to_json(&self) -> crate::json::JsonValue {
        use crate::json::JsonValue;
        JsonValue::obj(vec![
            ("id", JsonValue::s(self.id)),
            ("category", JsonValue::s(self.category)),
            ("similarity", JsonValue::n(self.similarity)),
            ("distance", JsonValue::n(self.distance)),
            ("summary", JsonValue::s(self.summary)),
        ])
    }
}

fn preset_feature_bank_64() -> &'static [(&'static PresetInfo, VisualFeatures)] {
    static BANK: OnceLock<Vec<(&'static PresetInfo, VisualFeatures)>> = OnceLock::new();
    BANK.get_or_init(|| {
        let mut out = Vec::with_capacity(PRESETS.len());
        for p in PRESETS {
            if let Ok(g) = crate::dsl::parse_rgm(p.dsl)
                && let Ok(maps) = crate::evaluate(&g, Some(64), crate::EvalBackend::Cpu)
            {
                let feat = extract_features_color_buf(&maps.albedo, 64);
                out.push((p, feat));
            }
        }
        out
    })
    .as_slice()
}

fn rank_features(target: &VisualFeatures, top_k: usize, res: u32) -> Result<Vec<PresetMatch>, String> {
    let r = res.clamp(32, 128);
    let owned_bank: Vec<(&'static PresetInfo, VisualFeatures)>;
    let bank: &[(&'static PresetInfo, VisualFeatures)] = if r == 64 {
        preset_feature_bank_64()
    } else {
        let mut tmp = Vec::with_capacity(PRESETS.len());
        for p in PRESETS {
            let g = crate::dsl::parse_rgm(p.dsl)?;
            let maps = crate::evaluate(&g, Some(r), crate::EvalBackend::Cpu)?;
            tmp.push((p, extract_features_color_buf(&maps.albedo, r)));
        }
        owned_bank = tmp;
        &owned_bank
    };

    let mut scored: Vec<PresetMatch> = bank
        .iter()
        .map(|&(p, ref feat)| {
            let dist = feature_distance(target, feat) as f64;
            let sim = (100.0 * (-dist * 2.2).exp()).clamp(0.0, 100.0);
            PresetMatch {
                id: p.id,
                category: p.category,
                similarity: (sim * 100.0).round() / 100.0,
                distance: (dist * 100_000.0).round() / 100_000.0,
                summary: p.summary,
            }
        })
        .collect();
    crate::compact_sort_by(&mut scored, |a, b| a.distance.total_cmp(&b.distance));
    scored.truncate(top_k.clamp(1, PRESETS.len()));
    Ok(scored)
}

/// Match raw reference PNG bytes against all 40 built-in presets, returning Top-K ranked matches.
pub fn match_png_bytes_to_presets(
    png_bytes: &[u8],
    top_k: usize,
    res: u32,
) -> Result<Vec<PresetMatch>, String> {
    let r = res.clamp(32, 128);
    let feat = extract_features_png_bytes(png_bytes, r)?;
    rank_features(&feat, top_k, r)
}

/// Auto-tinted editable `.rgm` result produced by `match_png_bytes_and_emit_rgm` (`rugor match --emit-rgm`).
#[derive(Debug, Clone)]
pub struct MatchedRgm {
    pub best_match: PresetMatch,
    pub matches: Vec<PresetMatch>,
    pub hue_shift_deg: f32,
    pub sat_scale: f32,
    pub light_offset: f32,
    pub rgm_source: String,
}

fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].clamp(0.0, 1.0);
    let g = rgb[1].clamp(0.0, 1.0);
    let b = rgb[2].clamp(0.0, 1.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let l = 0.5 * (mx + mn);
    let s = if d < 1e-6 {
        0.0
    } else {
        (d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6)).clamp(0.0, 1.0)
    };
    let h = if d < 1e-6 {
        0.0
    } else if (mx - r).abs() < 1e-6 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (mx - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    [h, s, l]
}

fn mean_linear_rgb_buf(buf: &crate::image::ColorBuf) -> [f32; 3] {
    let n = buf.data.len().max(1) as f64;
    let mut s = [0.0f64; 3];
    for px in &buf.data {
        s[0] += px[0].clamp(0.0, 1.0) as f64;
        s[1] += px[1].clamp(0.0, 1.0) as f64;
        s[2] += px[2].clamp(0.0, 1.0) as f64;
    }
    [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
}

/// Match raw PNG reference photo bytes against all 40 built-in presets, then automatically compute
/// linear-space HSL tint deltas between the photo and the Top-1 preset's albedo, insert a canonical
/// `hsl_adjust` node before `output.albedo`, and emit cleanly formatted editable `.rgm` DSL source.
pub fn match_png_bytes_and_emit_rgm(
    png_bytes: &[u8],
    top_k: usize,
    res: u32,
) -> Result<MatchedRgm, String> {
    let r = res.clamp(32, 128);
    let matches = match_png_bytes_to_presets(png_bytes, top_k.max(1), r)?;
    let best = matches
        .first()
        .cloned()
        .ok_or_else(|| "no presets available for matching".to_string())?;
    let info = find_preset(best.id)
        .ok_or_else(|| format!("matched preset '{}' not found", best.id))?;
    let mut graph = crate::dsl::parse_rgm(info.dsl)?;
    let preset_maps = crate::evaluate(&graph, Some(r), crate::EvalBackend::Cpu)?;

    let dec = crate::export::png::decode_png(png_bytes)?;
    let n = dec.rgba.len().max(1) as f64;
    let mut ts_lin = [0.0f64; 3];
    for px in &dec.rgba {
        ts_lin[0] += crate::image::srgb_to_linear(px[0]) as f64;
        ts_lin[1] += crate::image::srgb_to_linear(px[1]) as f64;
        ts_lin[2] += crate::image::srgb_to_linear(px[2]) as f64;
    }
    let target_lin = [(ts_lin[0] / n) as f32, (ts_lin[1] / n) as f32, (ts_lin[2] / n) as f32];
    let preset_lin = mean_linear_rgb_buf(&preset_maps.albedo);

    let thsl = rgb_to_hsl(target_lin);
    let phsl = rgb_to_hsl(preset_lin);

    let hue_deg = if thsl[1] >= 0.03 && phsl[1] >= 0.03 {
        let mut dh = (thsl[0] - phsl[0]).rem_euclid(1.0);
        if dh > 0.5 {
            dh -= 1.0;
        }
        (dh * 360.0).clamp(-180.0, 180.0)
    } else {
        0.0
    };
    let mut sat_mul = if phsl[1] >= 0.03 {
        (thsl[1] / phsl[1]).clamp(0.0, 2.5)
    } else {
        1.0
    };
    let mut light_off = (thsl[2] - phsl[2]).clamp(-0.5, 0.5);

    // One-pass nonlinear HSL refinement against the actual evaluated preset albedo buffer.
    let trial = crate::cpu::filters::hsl_adjust(
        &preset_maps.albedo,
        hue_deg,
        sat_mul,
        light_off,
        1.0,
        0.0,
    );
    let trial_hsl = rgb_to_hsl(mean_linear_rgb_buf(&trial));
    light_off = (light_off + (thsl[2] - trial_hsl[2])).clamp(-0.5, 0.5);
    if phsl[1] >= 0.03 && trial_hsl[1] > 0.02 {
        sat_mul = (sat_mul * (thsl[1] / trial_hsl[1])).clamp(0.0, 2.5);
    }

    let hue_r = (hue_deg * 10.0).round() / 10.0;
    let sat_r = (sat_mul * 100.0).round() / 100.0;
    let light_r = (light_off * 1000.0).round() / 1000.0;

    let mut tint_id = "match_tint".to_string();
    let mut suffix = 1u32;
    while graph.nodes.iter().any(|n| n.id == tint_id) {
        tint_id = format!("match_tint_{suffix}");
        suffix += 1;
    }
    let orig_albedo = graph.output.albedo.clone();
    graph.nodes.push(crate::dsl::NodeDef {
        id: tint_id.clone(),
        op: "hsl_adjust".to_string(),
        args: vec![
            ("src".to_string(), crate::dsl::ArgVal::Ident(orig_albedo)),
            ("hue".to_string(), crate::dsl::ArgVal::Float(hue_r)),
            ("sat".to_string(), crate::dsl::ArgVal::Float(sat_r)),
            ("light".to_string(), crate::dsl::ArgVal::Float(light_r)),
        ],
    });
    graph.output.albedo = tint_id;
    let rgm_source = crate::dsl::format_graph(&graph)?;

    Ok(MatchedRgm {
        best_match: best,
        matches,
        hue_shift_deg: hue_r,
        sat_scale: sat_r,
        light_offset: light_r,
        rgm_source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_presets_by_query_category_and_extended_channel() {
        assert_eq!(search_presets("", None).len(), 42);
        let cc = search_presets("", Some("clearcoat"));
        assert!(cc.len() >= 8);
        assert!(cc.iter().any(|p| p.id == "moroccan_zellige_mosaic"));
        assert!(cc.iter().any(|p| p.id == "glossy_carbon_fiber"));

        let sss = search_presets("", Some("subsurface"));
        assert!(sss.iter().any(|p| p.id == "agate_banded_geode"));
        assert!(sss.iter().any(|p| p.id == "kintsugi_cracked_porcelain"));

        let wood = search_presets("wood", None);
        assert!(wood.iter().any(|p| p.id == "walnut_parquet_wood"));
        assert!(wood.iter().any(|p| p.id == "french_chevron_walnut"));

        let scifi_aniso = search_presets("scifi", Some("anisotropy"));
        assert!(scifi_aniso.iter().any(|p| p.id == "glossy_carbon_fiber"));
    }

    #[test]
    fn test_match_png_self_hit_top1_over_98_percent() {
        for id in ["weathered_brick", "moroccan_zellige_mosaic", "cyber_pcb_motherboard"] {
            let p = find_preset(id).unwrap();
            let g = crate::dsl::parse_rgm(p.dsl).unwrap();
            let maps = crate::evaluate(&g, Some(64), crate::EvalBackend::Cpu).unwrap();
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for px in &maps.albedo.data {
                rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[0])));
                rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[1])));
                rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[2])));
            }
            let png = crate::export::png::encode_rgb8(64, 64, &rgb);
            let top = match_png_bytes_to_presets(&png, 3, 64).unwrap();
            assert_eq!(top.len(), 3);
            assert_eq!(top[0].id, id, "expected exact self-hit for {id}, got {:?}", top);
            assert!(
                top[0].similarity > 98.0,
                "self-hit similarity for {id} too low: {:.2}%",
                top[0].similarity
            );
        }
    }

    fn rgb_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dr = a[0] - b[0];
        let dg = a[1] - b[1];
        let db = a[2] - b[2];
        (dr * dr + dg * dg + db * db).sqrt()
    }

    #[test]
    fn test_match_and_emit_rgm_pulls_albedo_color_toward_tinted_photo() {
        // Take weathered_brick and synthesize a noticeably shifted reference photo (warmer/brighter)
        let base_p = find_preset("weathered_brick").unwrap();
        let base_g = crate::dsl::parse_rgm(base_p.dsl).unwrap();
        let base_maps = crate::evaluate(&base_g, Some(64), crate::EvalBackend::Cpu).unwrap();
        let tinted_buf =
            crate::cpu::filters::hsl_adjust(&base_maps.albedo, 48.0, 1.35, 0.14, 1.0, 0.0);
        let target_lin = mean_linear_rgb_buf(&tinted_buf);

        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for px in &tinted_buf.data {
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[0])));
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[1])));
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[2])));
        }
        let photo_png = crate::export::png::encode_rgb8(64, 64, &rgb);

        let emitted = match_png_bytes_and_emit_rgm(&photo_png, 3, 64).unwrap();
        assert!(emitted.rgm_source.contains("hsl_adjust"));
        assert!(emitted.rgm_source.contains("match_tint"));

        // Compare un-tinted matched preset vs auto-tinted emitted .rgm against target photo
        let matched_orig = find_preset(emitted.best_match.id).unwrap();
        let orig_maps = crate::evaluate(
            &crate::dsl::parse_rgm(matched_orig.dsl).unwrap(),
            Some(64),
            crate::EvalBackend::Cpu,
        )
        .unwrap();
        let dist_before = rgb_dist(mean_linear_rgb_buf(&orig_maps.albedo), target_lin);

        let new_g = crate::dsl::parse_rgm(&emitted.rgm_source).unwrap();
        let new_maps = crate::evaluate(&new_g, Some(64), crate::EvalBackend::Cpu).unwrap();
        let dist_after = rgb_dist(mean_linear_rgb_buf(&new_maps.albedo), target_lin);

        assert!(
            dist_after < dist_before * 0.5,
            "auto-tinted .rgm should pull albedo much closer to photo (before={dist_before:.4}, after={dist_after:.4}, best={})",
            emitted.best_match.id
        );
    }

    #[test]
    fn test_match_and_emit_rgm_self_photo_near_identity() {
        let p = find_preset("moroccan_zellige_mosaic").unwrap();
        let g = crate::dsl::parse_rgm(p.dsl).unwrap();
        let maps = crate::evaluate(&g, Some(64), crate::EvalBackend::Cpu).unwrap();
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for px in &maps.albedo.data {
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[0])));
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[1])));
            rgb.push(crate::image::f32_to_u8(crate::image::linear_to_srgb(px[2])));
        }
        let png = crate::export::png::encode_rgb8(64, 64, &rgb);
        let emitted = match_png_bytes_and_emit_rgm(&png, 3, 64).unwrap();
        assert_eq!(emitted.best_match.id, "moroccan_zellige_mosaic");
        assert!(emitted.hue_shift_deg.abs() < 5.0);
        assert!((emitted.sat_scale - 1.0).abs() < 0.1);
        assert!(emitted.light_offset.abs() < 0.05);
        assert!(crate::dsl::parse_rgm(&emitted.rgm_source).is_ok());
    }

    #[test]
    fn test_presets_catalog_parser_crlf_resilience_all_40_presets() {
        let raw_bytes = miniz_oxide::inflate::decompress_to_vec_zlib(PRESETS_ZLIB).unwrap();
        let raw_lf = String::from_utf8(raw_bytes).unwrap();
        assert!(!raw_lf.contains('\r'), "build.rs presets.zlib must store canonical LF");

        // Simulate a Windows git autocrlf checkout by converting every LF to CRLF
        let crlf_text = raw_lf.replace('\n', "\r\n");
        let parsed = parse_presets_normalized(crlf_text);
        assert_eq!(parsed.len(), 42, "CRLF catalog must parse all 42 presets");
        for (a, b) in parsed.iter().zip(PRESETS.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.category, b.category);
            assert_eq!(a.summary, b.summary);
            assert_eq!(a.dsl, b.dsl);
            assert!(!a.id.contains('\r') && !a.summary.contains('\r') && !a.dsl.contains('\r'));
        }
    }

    #[test]
    fn test_search_presets_opacity_channel_finds_41_and_42() {
        let op_hits = search_presets("", Some("opacity"));
        assert!(op_hits.len() >= 2, "expected >=2 opacity presets, got {}", op_hits.len());
        assert!(op_hits.iter().any(|p| p.id == "perforated_speaker_grille"));
        assert!(op_hits.iter().any(|p| p.id == "autumn_leaf_scatter"));

        let grille = search_presets("speaker", Some("opacity"));
        assert_eq!(grille.len(), 1);
        assert_eq!(grille[0].id, "perforated_speaker_grille");

        let foliage = search_presets("foliage", Some("opacity"));
        assert_eq!(foliage.len(), 1);
        assert_eq!(foliage[0].id, "autumn_leaf_scatter");
    }

    #[test]
    fn test_presets_41_and_42_opacity_cutout_ratios_non_degenerate() {
        for id in ["perforated_speaker_grille", "autumn_leaf_scatter"] {
            let p = find_preset(id).unwrap_or_else(|| panic!("preset {id} missing"));
            let g = crate::dsl::parse_rgm(p.dsl).unwrap();
            assert!(g.estimated_tokens() < 600, "{id} tokens={}", g.estimated_tokens());
            let maps = crate::evaluate(&g, Some(64), crate::EvalBackend::Cpu).unwrap();
            let audit = crate::audit::audit_pbr_maps(&maps);
            assert_eq!(audit.score, 100, "{id} audit failed: {:?}", audit.issues);
            let op = maps.opacity.as_ref().expect("opacity channel missing");
            let total = op.data.len() as f32;
            let holes = op.data.iter().filter(|&&v| v < 0.5).count() as f32 / total;
            let solid = 1.0 - holes;
            assert!(
                (0.15..=0.75).contains(&holes),
                "{id} hole ratio degenerate: {:.1}%",
                holes * 100.0
            );
            assert!(
                (0.25..=0.85).contains(&solid),
                "{id} solid ratio degenerate: {:.1}%",
                solid * 100.0
            );
        }
    }
}
