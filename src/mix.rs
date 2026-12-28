//! Quixel Mixer-grade full-channel physical PBR material layer mixer (`mix_pbr_materials`).
//! Synchronizes all PBR channels (Albedo, Height, Roughness, Metallic, AO, Emissive, Clearcoat,
//! Anisotropy, Subsurface) via unified height-priority or mask weights while blending tangent-space
//! Normal & Bent-Normal maps via exact renormalized vector interpolation (`|‖n‖ - 1| < 0.02`).

use crate::audit::audit_pbr_maps;
use crate::cpu::noise::{eval_fbm, FbmMode};
use crate::image::{ColorBuf, NormalFormat, PbrMaps, ScalarBuf};
use crate::json::JsonValue;
use std::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixMaskMode {
    /// Physical height-field competition between layer A and layer B (`height_blend`).
    Height,
    /// Periodic simplex FBM organic noise mask modulated by height competition.
    Noise,
    /// Smooth periodic vertical gradient wave modulated by height competition.
    Gradient,
    /// Pure uniform linear blend across all texels (`w = amount`).
    Constant,
}

impl MixMaskMode {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "height" | "h" => Ok(MixMaskMode::Height),
            "noise" | "fbm" => Ok(MixMaskMode::Noise),
            "gradient" | "grad" => Ok(MixMaskMode::Gradient),
            "constant" | "const" | "linear" => Ok(MixMaskMode::Constant),
            other => Err(format!(
                "unknown --mask mode '{other}' (expected height|noise|gradient|constant)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            MixMaskMode::Height => "height",
            MixMaskMode::Noise => "noise",
            MixMaskMode::Gradient => "gradient",
            MixMaskMode::Constant => "constant",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MixOptions {
    pub mask_mode: MixMaskMode,
    /// Layer B coverage amount in `[0.0, 1.0]` (`0.0` = 100% A, `1.0` = 100% B).
    pub amount: f32,
    /// Height-competition transition sharpness (`0.1..=20.0`, default `4.0`).
    pub contrast: f32,
    /// Deterministic seed used by `MixMaskMode::Noise`.
    pub seed: u32,
}

impl Default for MixOptions {
    fn default() -> Self {
        Self {
            mask_mode: MixMaskMode::Height,
            amount: 0.5,
            contrast: 4.0,
            seed: 42,
        }
    }
}

#[inline]
fn blend_normal_vec(na_p: [f32; 4], nb_p: [f32; 4], w: f32, flip_b_y: bool) -> [f32; 4] {
    let nb_g = if flip_b_y { 1.0 - nb_p[1] } else { nb_p[1] };
    if w <= 0.0 {
        return na_p;
    }
    if w >= 1.0 {
        return [nb_p[0], nb_g, nb_p[2], 1.0];
    }
    let ax = na_p[0] * 2.0 - 1.0;
    let ay = na_p[1] * 2.0 - 1.0;
    let az = (na_p[2] * 2.0 - 1.0).max(0.05);
    let al = (ax * ax + ay * ay + az * az).sqrt().max(1e-6);

    let bx = nb_p[0] * 2.0 - 1.0;
    let by = nb_g * 2.0 - 1.0;
    let bz = (nb_p[2] * 2.0 - 1.0).max(0.05);
    let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);

    let nx = (ax / al) * (1.0 - w) + (bx / bl) * w;
    let ny = (ay / al) * (1.0 - w) + (by / bl) * w;
    let nz = ((az / al) * (1.0 - w) + (bz / bl) * w).max(0.05);
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
    [
        (nx / len * 0.5 + 0.5).clamp(0.0, 1.0),
        (ny / len * 0.5 + 0.5).clamp(0.0, 1.0),
        (nz / len * 0.5 + 0.5).clamp(0.0, 1.0),
        1.0,
    ]
}

fn mix_scalar(a: &ScalarBuf, b: &ScalarBuf, weights: &[f32]) -> ScalarBuf {
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .zip(weights.iter())
        .map(|((&va, &vb), &w)| (va * (1.0 - w) + vb * w).clamp(0.0, 1.0))
        .collect();
    ScalarBuf {
        width: a.width,
        height: a.height,
        data,
    }
}

fn mix_opt_scalar(
    a: Option<&ScalarBuf>,
    b: Option<&ScalarBuf>,
    weights: &[f32],
    w: u32,
    h: u32,
) -> Option<ScalarBuf> {
    match (a, b) {
        (None, None) => None,
        (Some(sa), Some(sb)) => Some(mix_scalar(sa, sb, weights)),
        (Some(sa), None) => {
            let data = sa
                .data
                .iter()
                .zip(weights.iter())
                .map(|(&va, &wt)| (va * (1.0 - wt)).clamp(0.0, 1.0))
                .collect();
            Some(ScalarBuf { width: w, height: h, data })
        }
        (None, Some(sb)) => {
            let data = sb
                .data
                .iter()
                .zip(weights.iter())
                .map(|(&vb, &wt)| (vb * wt).clamp(0.0, 1.0))
                .collect();
            Some(ScalarBuf { width: w, height: h, data })
        }
    }
}

fn mix_color(a: &ColorBuf, b: &ColorBuf, weights: &[f32]) -> ColorBuf {
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .zip(weights.iter())
        .map(|((pa, pb), &w)| {
            let iw = 1.0 - w;
            [
                (pa[0] * iw + pb[0] * w).clamp(0.0, 1.0),
                (pa[1] * iw + pb[1] * w).clamp(0.0, 1.0),
                (pa[2] * iw + pb[2] * w).clamp(0.0, 1.0),
                1.0,
            ]
        })
        .collect();
    ColorBuf {
        width: a.width,
        height: a.height,
        data,
    }
}

fn mix_opt_color(
    a: Option<&ColorBuf>,
    b: Option<&ColorBuf>,
    weights: &[f32],
    w: u32,
    h: u32,
) -> Option<ColorBuf> {
    match (a, b) {
        (None, None) => None,
        (Some(ca), Some(cb)) => Some(mix_color(ca, cb, weights)),
        (Some(ca), None) => {
            let data = ca
                .data
                .iter()
                .zip(weights.iter())
                .map(|(pa, &wt)| {
                    let iw = 1.0 - wt;
                    [
                        (pa[0] * iw).clamp(0.0, 1.0),
                        (pa[1] * iw).clamp(0.0, 1.0),
                        (pa[2] * iw).clamp(0.0, 1.0),
                        1.0,
                    ]
                })
                .collect();
            Some(ColorBuf { width: w, height: h, data })
        }
        (None, Some(cb)) => {
            let data = cb
                .data
                .iter()
                .zip(weights.iter())
                .map(|(pb, &wt)| {
                    [
                        (pb[0] * wt).clamp(0.0, 1.0),
                        (pb[1] * wt).clamp(0.0, 1.0),
                        (pb[2] * wt).clamp(0.0, 1.0),
                        1.0,
                    ]
                })
                .collect();
            Some(ColorBuf { width: w, height: h, data })
        }
    }
}

fn mix_normal_buf(a: &ColorBuf, b: &ColorBuf, weights: &[f32], flip_b_y: bool) -> ColorBuf {
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .zip(weights.iter())
        .map(|((&pa, &pb), &w)| blend_normal_vec(pa, pb, w, flip_b_y))
        .collect();
    ColorBuf {
        width: a.width,
        height: a.height,
        data,
    }
}

fn mix_opt_normal(
    a: Option<&ColorBuf>,
    b: Option<&ColorBuf>,
    weights: &[f32],
    flip_b_y: bool,
    w: u32,
    h: u32,
) -> Option<ColorBuf> {
    let flat = [0.5f32, 0.5, 1.0, 1.0];
    match (a, b) {
        (None, None) => None,
        (Some(na), Some(nb)) => Some(mix_normal_buf(na, nb, weights, flip_b_y)),
        (Some(na), None) => {
            let data = na
                .data
                .iter()
                .zip(weights.iter())
                .map(|(&pa, &wt)| blend_normal_vec(pa, flat, wt, false))
                .collect();
            Some(ColorBuf { width: w, height: h, data })
        }
        (None, Some(nb)) => {
            let data = nb
                .data
                .iter()
                .zip(weights.iter())
                .map(|(&pb, &wt)| blend_normal_vec(flat, pb, wt, flip_b_y))
                .collect();
            Some(ColorBuf { width: w, height: h, data })
        }
    }
}

/// Mix two full PBR materials across all core & extended channels using unified physical
/// height-priority weights and renormalized tangent-space normal vector blending.
pub fn mix_pbr_materials(a: &PbrMaps, b: &PbrMaps, opts: &MixOptions) -> Result<PbrMaps, String> {
    if a.width != b.width || a.height_px != b.height_px {
        return Err(format!(
            "cannot mix materials of mismatched dimensions ({}x{} vs {}x{})",
            a.width, a.height_px, b.width, b.height_px
        ));
    }
    let w = a.width;
    let h = a.height_px;
    let n = (w as usize) * (h as usize);
    let amount = opts.amount.clamp(0.0, 1.0);
    let contrast = opts.contrast.clamp(0.1, 20.0);

    let mut weights = vec![0.0f32; n];
    if amount <= 0.0 {
        // Exact 100% Material A
    } else if amount >= 1.0 {
        weights.fill(1.0);
    } else if opts.mask_mode == MixMaskMode::Constant {
        weights.fill(amount);
    } else {
        let inv_w = 1.0 / w.max(1) as f32;
        let inv_h = 1.0 / h.max(1) as f32;
        let k = contrast * 3.0;
        for y in 0..h {
            let v = (y as f32 + 0.5) * inv_h;
            let row_off = (y * w) as usize;
            for x in 0..w {
                let idx = row_off + x as usize;
                let m = match opts.mask_mode {
                    MixMaskMode::Height => amount,
                    MixMaskMode::Noise => {
                        let u = (x as f32 + 0.5) * inv_w;
                        let ns = eval_fbm(u, v, FbmMode::Simplex, 3.0, 4, 2.0, 0.55, 0.15, opts.seed);
                        (ns + (amount - 0.5) * 1.5).clamp(0.0, 1.0)
                    }
                    MixMaskMode::Gradient => {
                        let g = 0.5 - 0.5 * (v * TAU).cos();
                        (g + (amount - 0.5) * 1.5).clamp(0.0, 1.0)
                    }
                    MixMaskMode::Constant => amount,
                };
                let ma = a.height.data[idx] + (1.0 - m);
                let mb = b.height.data[idx] + m;
                let z = ((mb - ma) * k).clamp(-20.0, 20.0);
                weights[idx] = 1.0 / (1.0 + (-z).exp());
            }
        }
    }

    let flip_b_y = b.normal_format != a.normal_format;
    let out_fmt: NormalFormat = a.normal_format;

    Ok(PbrMaps {
        name: format!("{}_mix_{}", a.name, b.name),
        width: w,
        height_px: h,
        normal_format: out_fmt,
        albedo: mix_color(&a.albedo, &b.albedo, &weights),
        normal: mix_normal_buf(&a.normal, &b.normal, &weights, flip_b_y),
        roughness: mix_scalar(&a.roughness, &b.roughness, &weights),
        metallic: mix_scalar(&a.metallic, &b.metallic, &weights),
        height: mix_scalar(&a.height, &b.height, &weights),
        ao: mix_scalar(&a.ao, &b.ao, &weights),
        emissive: mix_opt_color(a.emissive.as_ref(), b.emissive.as_ref(), &weights, w, h),
        clearcoat: mix_opt_scalar(a.clearcoat.as_ref(), b.clearcoat.as_ref(), &weights, w, h),
        bent_normal: mix_opt_normal(
            a.bent_normal.as_ref(),
            b.bent_normal.as_ref(),
            &weights,
            flip_b_y,
            w,
            h,
        ),
        anisotropy: mix_opt_scalar(a.anisotropy.as_ref(), b.anisotropy.as_ref(), &weights, w, h),
        subsurface: mix_opt_scalar(a.subsurface.as_ref(), b.subsurface.as_ref(), &weights, w, h),
        opacity: match (a.opacity.as_ref(), b.opacity.as_ref()) {
            (None, None) => None,
            (oa, ob) => {
                let mut data = Vec::with_capacity(n);
                for (i, &wt) in weights.iter().enumerate() {
                    let va = oa.map_or(1.0, |s| s.data[i]);
                    let vb = ob.map_or(1.0, |s| s.data[i]);
                    data.push((va + (vb - va) * wt).clamp(0.0, 1.0));
                }
                Some(ScalarBuf { width: w, height: h, data })
            }
        },
        backend: format!("{}+mix", a.backend),
        compute_ms: a.compute_ms + b.compute_ms,
        kernel_ms: a.kernel_ms + b.kernel_ms,
    })
}

/// Placement rectangle and normalized UV bounds for one material inside a packed PBR atlas.
#[derive(Debug, Clone)]
pub struct AtlasTileRect {
    pub index: usize,
    pub label: String,
    pub material: String,
    pub col: u32,
    pub row: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub uv_rect: [f64; 4],
    pub score: u32,
    pub passed: bool,
}

/// Combined multi-material PBR trim-sheet / atlas (`pack_material_atlas`).
#[derive(Debug, Clone)]
pub struct AtlasResult {
    pub maps: PbrMaps,
    pub cols: u32,
    pub rows: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles: Vec<AtlasTileRect>,
}

impl AtlasResult {
    pub fn manifest_json(&self, files: &[String]) -> JsonValue {
        let tile_arr: Vec<JsonValue> = self
            .tiles
            .iter()
            .map(|t| {
                JsonValue::obj(vec![
                    ("index", JsonValue::u(t.index)),
                    ("label", JsonValue::s(&t.label)),
                    ("material", JsonValue::s(&t.material)),
                    ("col", JsonValue::u(t.col as usize)),
                    ("row", JsonValue::u(t.row as usize)),
                    ("x", JsonValue::u(t.x as usize)),
                    ("y", JsonValue::u(t.y as usize)),
                    ("width", JsonValue::u(t.width as usize)),
                    ("height", JsonValue::u(t.height as usize)),
                    (
                        "uv_rect",
                        JsonValue::arr(t.uv_rect.iter().map(|&v| JsonValue::n(v)).collect()),
                    ),
                    ("score", JsonValue::u(t.score as usize)),
                    ("passed", JsonValue::b(t.passed)),
                ])
            })
            .collect();
        let mut channels = vec!["albedo", "normal", "roughness", "metallic", "height", "ao"];
        if self.maps.emissive.is_some() {
            channels.push("emissive");
        }
        if self.maps.clearcoat.is_some() {
            channels.push("clearcoat");
        }
        if self.maps.bent_normal.is_some() {
            channels.push("bent_normal");
        }
        if self.maps.anisotropy.is_some() {
            channels.push("anisotropy");
        }
        if self.maps.subsurface.is_some() {
            channels.push("subsurface");
        }
        if self.maps.opacity.is_some() {
            channels.push("opacity");
        }
        JsonValue::obj(vec![
            ("name", JsonValue::s(&self.maps.name)),
            ("width", JsonValue::u(self.maps.width as usize)),
            ("height", JsonValue::u(self.maps.height_px as usize)),
            ("cols", JsonValue::u(self.cols as usize)),
            ("rows", JsonValue::u(self.rows as usize)),
            ("tile_width", JsonValue::u(self.tile_width as usize)),
            ("tile_height", JsonValue::u(self.tile_height as usize)),
            ("normal_format", JsonValue::s(self.maps.normal_format.as_str())),
            (
                "channels",
                JsonValue::arr(channels.into_iter().map(JsonValue::s).collect()),
            ),
            ("tiles", JsonValue::arr(tile_arr)),
            (
                "files",
                JsonValue::arr(files.iter().map(JsonValue::s).collect()),
            ),
        ])
    }
}

fn blit_scalar(dst: &mut ScalarBuf, src: &ScalarBuf, ox: u32, oy: u32) {
    let dw = dst.width as usize;
    let sw = src.width as usize;
    for y in 0..src.height as usize {
        let d_off = (oy as usize + y) * dw + ox as usize;
        let s_off = y * sw;
        dst.data[d_off..d_off + sw].copy_from_slice(&src.data[s_off..s_off + sw]);
    }
}

fn blit_color(dst: &mut ColorBuf, src: &ColorBuf, ox: u32, oy: u32, flip_g: bool) {
    let dw = dst.width as usize;
    let sw = src.width as usize;
    for y in 0..src.height as usize {
        let d_off = (oy as usize + y) * dw + ox as usize;
        let s_off = y * sw;
        if !flip_g {
            dst.data[d_off..d_off + sw].copy_from_slice(&src.data[s_off..s_off + sw]);
        } else {
            for x in 0..sw {
                let p = src.data[s_off + x];
                dst.data[d_off + x] = [p[0], 1.0 - p[1], p[2], p[3]];
            }
        }
    }
}

/// Pack 1..=16 same-sized PBR materials into a unified full-channel trim-sheet / texture atlas
/// with exact pixel-for-pixel preservation and normalized UV rectangles covering `[0, 1]^2`.
pub fn pack_material_atlas(
    items: &[(String, PbrMaps)],
    cols_override: Option<u32>,
) -> Result<AtlasResult, String> {
    if items.is_empty() {
        return Err("atlas requires at least 1 material item".to_string());
    }
    if items.len() > 16 {
        return Err(format!("atlas supports at most 16 items (got {})", items.len()));
    }
    let tile_w = items[0].1.width;
    let tile_h = items[0].1.height_px;
    let base_fmt = items[0].1.normal_format;
    for (label, m) in items.iter().skip(1) {
        if m.width != tile_w || m.height_px != tile_h {
            return Err(format!(
                "atlas item '{label}' size {}x{} does not match tile size {}x{}",
                m.width, m.height_px, tile_w, tile_h
            ));
        }
    }

    let n = items.len() as u32;
    let cols = match cols_override {
        Some(c) => c.clamp(1, n),
        None => {
            if n <= 1 {
                1
            } else if n <= 4 {
                2
            } else if n <= 9 {
                3
            } else {
                4
            }
        }
    };
    let rows = n.div_ceil(cols);
    let aw = tile_w.checked_mul(cols).ok_or("atlas width overflow")?;
    let ah = tile_h.checked_mul(rows).ok_or("atlas height overflow")?;

    let mut albedo = ColorBuf::new(aw, ah, [0.5, 0.5, 0.5, 1.0]);
    let mut normal = ColorBuf::new(aw, ah, [0.5, 0.5, 1.0, 1.0]);
    let mut roughness = ScalarBuf::new(aw, ah, 0.5);
    let mut metallic = ScalarBuf::new(aw, ah, 0.0);
    let mut height = ScalarBuf::new(aw, ah, 0.5);
    let mut ao = ScalarBuf::new(aw, ah, 1.0);

    let mut emissive = items
        .iter()
        .any(|(_, m)| m.emissive.is_some())
        .then(|| ColorBuf::new(aw, ah, [0.0, 0.0, 0.0, 1.0]));
    let mut clearcoat = items
        .iter()
        .any(|(_, m)| m.clearcoat.is_some())
        .then(|| ScalarBuf::new(aw, ah, 0.0));
    let mut bent_normal = items
        .iter()
        .any(|(_, m)| m.bent_normal.is_some())
        .then(|| ColorBuf::new(aw, ah, [0.5, 0.5, 1.0, 1.0]));
    let mut anisotropy = items
        .iter()
        .any(|(_, m)| m.anisotropy.is_some())
        .then(|| ScalarBuf::new(aw, ah, 0.0));
    let mut subsurface = items
        .iter()
        .any(|(_, m)| m.subsurface.is_some())
        .then(|| ScalarBuf::new(aw, ah, 0.0));
    let mut opacity = items
        .iter()
        .any(|(_, m)| m.opacity.is_some())
        .then(|| ScalarBuf::new(aw, ah, 1.0));

    let mut tiles = Vec::with_capacity(items.len());
    let mut total_compute = 0.0f64;
    let mut total_kernel = 0.0f64;

    for (idx, (label, m)) in items.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = col * tile_w;
        let oy = row * tile_h;
        let flip_g = m.normal_format != base_fmt;

        blit_color(&mut albedo, &m.albedo, ox, oy, false);
        blit_color(&mut normal, &m.normal, ox, oy, flip_g);
        blit_scalar(&mut roughness, &m.roughness, ox, oy);
        blit_scalar(&mut metallic, &m.metallic, ox, oy);
        blit_scalar(&mut height, &m.height, ox, oy);
        blit_scalar(&mut ao, &m.ao, ox, oy);

        if let (Some(dst), Some(src)) = (emissive.as_mut(), m.emissive.as_ref()) {
            blit_color(dst, src, ox, oy, false);
        }
        if let (Some(dst), Some(src)) = (clearcoat.as_mut(), m.clearcoat.as_ref()) {
            blit_scalar(dst, src, ox, oy);
        }
        if let (Some(dst), Some(src)) = (bent_normal.as_mut(), m.bent_normal.as_ref()) {
            blit_color(dst, src, ox, oy, flip_g);
        }
        if let (Some(dst), Some(src)) = (anisotropy.as_mut(), m.anisotropy.as_ref()) {
            blit_scalar(dst, src, ox, oy);
        }
        if let (Some(dst), Some(src)) = (subsurface.as_mut(), m.subsurface.as_ref()) {
            blit_scalar(dst, src, ox, oy);
        }
        if let (Some(dst), Some(src)) = (opacity.as_mut(), m.opacity.as_ref()) {
            blit_scalar(dst, src, ox, oy);
        }

        let audit = audit_pbr_maps(m);
        total_compute += m.compute_ms;
        total_kernel += m.kernel_ms;

        let u0 = col as f64 / cols as f64;
        let v0 = row as f64 / rows as f64;
        let u1 = (col + 1) as f64 / cols as f64;
        let v1 = (row + 1) as f64 / rows as f64;
        tiles.push(AtlasTileRect {
            index: idx,
            label: label.clone(),
            material: m.name.clone(),
            col,
            row,
            x: ox,
            y: oy,
            width: tile_w,
            height: tile_h,
            uv_rect: [
                (u0 * 1_000_000.0).round() / 1_000_000.0,
                (v0 * 1_000_000.0).round() / 1_000_000.0,
                (u1 * 1_000_000.0).round() / 1_000_000.0,
                (v1 * 1_000_000.0).round() / 1_000_000.0,
            ],
            score: audit.score,
            passed: audit.passed,
        });
    }

    Ok(AtlasResult {
        maps: PbrMaps {
            name: "atlas".to_string(),
            width: aw,
            height_px: ah,
            normal_format: base_fmt,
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
            backend: format!("{}+atlas", items[0].1.backend),
            compute_ms: total_compute,
            kernel_ms: total_kernel,
        },
        cols,
        rows,
        tile_width: tile_w,
        tile_height: tile_h,
        tiles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::parse_rgm;
    use crate::presets::find_preset;
    use crate::{evaluate, EvalBackend};

    #[test]
    fn test_mix_pbr_endpoints_exact_identity() {
        let ga = parse_rgm(find_preset("weathered_brick").unwrap().dsl).unwrap();
        let gb = parse_rgm(find_preset("brushed_titanium").unwrap().dsl).unwrap();
        let ma = evaluate(&ga, Some(64), EvalBackend::Cpu).unwrap();
        let mb = evaluate(&gb, Some(64), EvalBackend::Cpu).unwrap();

        let only_a = mix_pbr_materials(
            &ma,
            &mb,
            &MixOptions { mask_mode: MixMaskMode::Height, amount: 0.0, contrast: 5.0, seed: 1 },
        )
        .unwrap();
        let only_b = mix_pbr_materials(
            &ma,
            &mb,
            &MixOptions { mask_mode: MixMaskMode::Height, amount: 1.0, contrast: 5.0, seed: 1 },
        )
        .unwrap();

        for i in 0..ma.height.data.len() {
            assert!((only_a.height.data[i] - ma.height.data[i]).abs() < 1e-5);
            assert!((only_a.roughness.data[i] - ma.roughness.data[i]).abs() < 1e-5);
            assert!((only_a.albedo.data[i][0] - ma.albedo.data[i][0]).abs() < 1e-5);
            assert!((only_a.normal.data[i][1] - ma.normal.data[i][1]).abs() < 1e-5);

            assert!((only_b.height.data[i] - mb.height.data[i]).abs() < 1e-5);
            assert!((only_b.roughness.data[i] - mb.roughness.data[i]).abs() < 1e-5);
            assert!((only_b.albedo.data[i][0] - mb.albedo.data[i][0]).abs() < 1e-5);
            assert!((only_b.normal.data[i][1] - mb.normal.data[i][1]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_mix_pbr_height_priority_crevice_fill_and_unit_normals() {
        let (w, h) = (32u32, 32u32);
        let n = (w * h) as usize;
        // Material A: raised crown (x<16 -> h=0.92) & deep groove (x>=16 -> h=0.08), tilted normal
        let mut ha = ScalarBuf::new(w, h, 0.08);
        let mut na = ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]);
        let mut nb = ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                ha.data[idx] = if x < 16 { 0.92 } else { 0.08 };
                // Two distinct steep tilted normals to stress-test unit renormalization
                let (ax, ay, az) = (0.5f32, -0.3f32, (1.0f32 - 0.25 - 0.09).sqrt());
                na.data[idx] = [ax * 0.5 + 0.5, ay * 0.5 + 0.5, az * 0.5 + 0.5, 1.0];
                let (bx, by, bz) = (-0.4f32, 0.45f32, (1.0f32 - 0.16 - 0.2025).sqrt());
                nb.data[idx] = [bx * 0.5 + 0.5, by * 0.5 + 0.5, bz * 0.5 + 0.5, 1.0];
            }
        }
        let mk = |name: &str, alb: [f32; 4], height: ScalarBuf, normal: ColorBuf, rough: f32, cc: Option<f32>| PbrMaps {
            name: name.to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, alb),
            normal,
            roughness: ScalarBuf::new(w, h, rough),
            metallic: ScalarBuf::new(w, h, 0.0),
            height,
            ao: ScalarBuf::new(w, h, 0.9),
            emissive: None,
            clearcoat: cc.map(|v| ScalarBuf::new(w, h, v)),
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };
        let ma = mk("stone", [0.8, 0.2, 0.2, 1.0], ha, na, 0.4, Some(0.8));
        let mb = mk("moss", [0.2, 0.8, 0.2, 1.0], ScalarBuf::new(w, h, 0.5), nb, 0.9, None);

        let mixed = mix_pbr_materials(
            &ma,
            &mb,
            &MixOptions { mask_mode: MixMaskMode::Height, amount: 0.5, contrast: 6.0, seed: 42 },
        )
        .unwrap();

        // Deep groove (x=24) must fill preferentially with Material B (green moss, rough ~0.9)!
        let groove = (16 * w + 24) as usize;
        let crown = (16 * w + 8) as usize;
        assert!(mixed.albedo.data[groove][1] > 0.75, "groove should fill with B: {:?}", mixed.albedo.data[groove]);
        assert!(mixed.albedo.data[crown][0] > 0.75, "crown should remain A: {:?}", mixed.albedo.data[crown]);
        assert!(mixed.roughness.data[groove] > 0.85 && mixed.roughness.data[crown] < 0.45);
        assert!(mixed.clearcoat.is_some());
        assert!(mixed.clearcoat.as_ref().unwrap().data[crown] > 0.75);
        assert!(mixed.clearcoat.as_ref().unwrap().data[groove] < 0.10);

        // Every single mixed normal texel must remain strictly unit-length (|‖n‖ - 1| < 0.02)!
        for (i, &p) in mixed.normal.data.iter().enumerate().take(n) {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = p[2] * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 0.02, "non-unit mixed normal at {i}: len={len}");
            assert!(nz > 0.0);
        }

        // Verify all remaining mask modes execute cleanly without panic
        for mode in [MixMaskMode::Noise, MixMaskMode::Gradient, MixMaskMode::Constant] {
            let m2 = mix_pbr_materials(
                &ma,
                &mb,
                &MixOptions { mask_mode: mode, amount: 0.5, contrast: 4.0, seed: 9 },
            )
            .unwrap();
            assert_eq!(m2.width, w);
        }
    }

    #[test]
    fn test_pack_material_atlas_2x2_exact_pixels_and_uv_coverage() {
        let ids = [
            "weathered_brick",
            "brushed_titanium",
            "walnut_parquet_wood",
            "hex_ceramic_mosaic",
        ];
        let mut items = Vec::new();
        for id in ids {
            let g = parse_rgm(find_preset(id).unwrap().dsl).unwrap();
            let m = evaluate(&g, Some(64), EvalBackend::Cpu).unwrap();
            items.push((id.to_string(), m));
        }

        let atlas = pack_material_atlas(&items, Some(2)).unwrap();
        assert_eq!((atlas.cols, atlas.rows), (2, 2));
        assert_eq!((atlas.maps.width, atlas.maps.height_px), (128, 128));
        assert_eq!(atlas.tiles.len(), 4);
        assert_eq!(atlas.tiles[0].uv_rect, [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(atlas.tiles[1].uv_rect, [0.5, 0.0, 1.0, 0.5]);
        assert_eq!(atlas.tiles[2].uv_rect, [0.0, 0.5, 0.5, 1.0]);
        assert_eq!(atlas.tiles[3].uv_rect, [0.5, 0.5, 1.0, 1.0]);
        assert!(atlas.maps.clearcoat.is_some());

        // Exact 0-error per-pixel verification across all 4 quadrants & all 6 core PBR channels!
        for (idx, (_, src)) in items.iter().enumerate() {
            let t = &atlas.tiles[idx];
            assert_eq!(t.score, 100);
            for y in 0..64usize {
                for x in 0..64usize {
                    let si = y * 64 + x;
                    let ai = (t.y as usize + y) * 128 + (t.x as usize + x);
                    assert_eq!(atlas.maps.albedo.data[ai], src.albedo.data[si]);
                    assert_eq!(atlas.maps.normal.data[ai], src.normal.data[si]);
                    assert_eq!(atlas.maps.roughness.data[ai], src.roughness.data[si]);
                    assert_eq!(atlas.maps.metallic.data[ai], src.metallic.data[si]);
                    assert_eq!(atlas.maps.height.data[ai], src.height.data[si]);
                    assert_eq!(atlas.maps.ao.data[ai], src.ao.data[si]);
                }
            }
        }
        let mj = atlas.manifest_json(&["atlas_albedo.png".to_string()]);
        assert_eq!(mj.get("tiles").unwrap().as_array().unwrap().len(), 4);
    }

    #[test]
    fn test_mix_pbr_all_four_mask_modes_and_mismatch_error() {
        let ga = parse_rgm(find_preset("weathered_brick").unwrap().dsl).unwrap();
        let gb = parse_rgm(find_preset("brushed_titanium").unwrap().dsl).unwrap();
        let ma = evaluate(&ga, Some(64), EvalBackend::Cpu).unwrap();
        let mb = evaluate(&gb, Some(64), EvalBackend::Cpu).unwrap();
        let mc = evaluate(&gb, Some(32), EvalBackend::Cpu).unwrap();
        assert!(
            mix_pbr_materials(&ma, &mc, &MixOptions::default()).is_err(),
            "mismatched resolutions must return clean Err"
        );
        let mut means = Vec::new();
        for mode in [
            MixMaskMode::Height,
            MixMaskMode::Noise,
            MixMaskMode::Gradient,
            MixMaskMode::Constant,
        ] {
            let m = mix_pbr_materials(
                &ma,
                &mb,
                &MixOptions { mask_mode: mode, amount: 0.45, contrast: 4.5, seed: 13 },
            )
            .unwrap();
            let mean_r: f32 = m.roughness.data.iter().sum::<f32>() / m.roughness.data.len() as f32;
            assert!(mean_r.is_finite() && (0.04..=1.0).contains(&mean_r));
            means.push(mean_r);
        }
        assert!((means[0] - means[3]).abs() > 1e-4, "height mask must differ from constant mask");
    }

    #[test]
    fn test_pack_material_atlas_edge_cases_1_3_6_tiles_and_errors() {
        assert!(pack_material_atlas(&[], None).is_err(), "empty items must fail cleanly");
        let g = parse_rgm(find_preset("brushed_titanium").unwrap().dsl).unwrap();
        let m = evaluate(&g, Some(32), EvalBackend::Cpu).unwrap();

        // 1 tile -> 1x1 full [0,0,1,1] UV
        let a1 = pack_material_atlas(&[("only".to_string(), m.clone())], None).unwrap();
        assert_eq!((a1.cols, a1.rows, a1.maps.width, a1.maps.height_px), (1, 1, 32, 32));
        assert_eq!(a1.tiles[0].uv_rect, [0.0, 0.0, 1.0, 1.0]);

        // 3 tiles -> auto 2x2 grid with valid UV rects inside [0, 1]
        let items3: Vec<_> = (0..3).map(|i| (format!("t{i}"), m.clone())).collect();
        let a3 = pack_material_atlas(&items3, None).unwrap();
        assert_eq!((a3.cols, a3.rows, a3.maps.width, a3.maps.height_px), (2, 2, 64, 64));
        assert_eq!(a3.tiles.len(), 3);

        // 6 tiles with explicit cols=3 -> 3x2 grid (96x64)
        let items6: Vec<_> = (0..6).map(|i| (format!("t{i}"), m.clone())).collect();
        let a6 = pack_material_atlas(&items6, Some(3)).unwrap();
        assert_eq!((a6.cols, a6.rows, a6.maps.width, a6.maps.height_px), (3, 2, 96, 64));
        assert!((a6.tiles[5].uv_rect[2] - 1.0).abs() < 1e-5);
        assert!((a6.tiles[5].uv_rect[3] - 1.0).abs() < 1e-5);

        // > 16 tiles -> clean error
        let items17: Vec<_> = (0..17).map(|i| (format!("t{i}"), m.clone())).collect();
        assert!(pack_material_atlas(&items17, None).is_err());
    }
}
