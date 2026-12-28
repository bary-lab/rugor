//! Quixel Mixer-grade full-channel physical PBR material layer mixer (`mix_pbr_materials`).
//! Synchronizes all PBR channels (Albedo, Height, Roughness, Metallic, AO, Emissive, Clearcoat,
//! Anisotropy, Subsurface) via unified height-priority or mask weights while blending tangent-space
//! Normal & Bent-Normal maps via exact renormalized vector interpolation (`|‖n‖ - 1| < 0.02`).

use crate::cpu::noise::{eval_fbm, FbmMode};
use crate::image::{ColorBuf, NormalFormat, PbrMaps, ScalarBuf};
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
        backend: format!("{}+mix", a.backend),
        compute_ms: a.compute_ms + b.compute_ms,
        kernel_ms: a.kernel_ms + b.kernel_ms,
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
        for i in 0..n {
            let p = mixed.normal.data[i];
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
}
