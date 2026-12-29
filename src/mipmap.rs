//! Physically-Based PBR Mipmap Pyramid Generator (pure-Rust, `wasm32`-ready, zero `unsafe`).
//!
//! Features:
//! - **Albedo**: Linear-light energy-conserving 2×2 box downsampling (`sRGB -> Linear -> 2×2 avg -> sRGB`),
//!   eliminating gamma darkening (a 50/50 black/white checkerboard downsamples to linear `0.5` -> sRGB `~188`).
//! - **Normal**: Unpacks tangent-space normals to `[-1, 1]`, averages 2×2 vectors, tracks average vector
//!   length $r = \|\bar{\mathbf{n}}\| \le 1$, and renormalizes strictly to unit length.
//! - **Roughness (Toksvig 2005 Specular Anti-Aliasing)**: Fuses lost high-frequency normal variance
//!   ($r < 1$) directly into the GGX roughness channel ($\alpha'^2 = \mathrm{clamp}(\alpha^2 + 0.5 (1-r)/r, \alpha^2, 1)$)
//!   to eliminate distant specular shimmering while preserving flat-surface roughness exactly.

use crate::image::{ColorBuf, NormalFormat, PbrMaps, ScalarBuf};

/// One mip level in a physically-based PBR mipmap pyramid.
#[derive(Debug, Clone)]
pub struct MipLevel {
    pub level: usize,
    pub width: u32,
    pub height: u32,
    pub normal_format: NormalFormat,
    pub albedo: ColorBuf,
    pub normal: ColorBuf,
    pub roughness: ScalarBuf,
    pub metallic: ScalarBuf,
    pub height_map: ScalarBuf,
    pub ao: ScalarBuf,
    pub opacity: Option<ScalarBuf>,
}

/// Downsample a linear-space `ColorBuf` by 2×2 box averaging with periodic wrap.
pub fn downsample_color_linear_2x2(src: &ColorBuf) -> ColorBuf {
    let nw = (src.width / 2).max(1);
    let nh = (src.height / 2).max(1);
    let mut data = Vec::with_capacity((nw as usize) * (nh as usize));
    for y in 0..nh {
        let y0 = (y * 2) as i32;
        let y1 = if src.height > 1 { y0 + 1 } else { y0 };
        for x in 0..nw {
            let x0 = (x * 2) as i32;
            let x1 = if src.width > 1 { x0 + 1 } else { x0 };
            let c00 = src.get_wrap(x0, y0);
            let c10 = src.get_wrap(x1, y0);
            let c01 = src.get_wrap(x0, y1);
            let c11 = src.get_wrap(x1, y1);
            data.push([
                (0.25 * (c00[0] + c10[0] + c01[0] + c11[0])).clamp(0.0, 1.0),
                (0.25 * (c00[1] + c10[1] + c01[1] + c11[1])).clamp(0.0, 1.0),
                (0.25 * (c00[2] + c10[2] + c01[2] + c11[2])).clamp(0.0, 1.0),
                (0.25 * (c00[3] + c10[3] + c01[3] + c11[3])).clamp(0.0, 1.0),
            ]);
        }
    }
    ColorBuf {
        width: nw,
        height: nh,
        data,
    }
}

/// Downsample a `ScalarBuf` by 2×2 box averaging with periodic wrap.
pub fn downsample_scalar_2x2(src: &ScalarBuf) -> ScalarBuf {
    let nw = (src.width / 2).max(1);
    let nh = (src.height / 2).max(1);
    let mut data = Vec::with_capacity((nw as usize) * (nh as usize));
    for y in 0..nh {
        let y0 = (y * 2) as i32;
        let y1 = if src.height > 1 { y0 + 1 } else { y0 };
        for x in 0..nw {
            let x0 = (x * 2) as i32;
            let x1 = if src.width > 1 { x0 + 1 } else { x0 };
            let v = 0.25
                * (src.get_wrap(x0, y0)
                    + src.get_wrap(x1, y0)
                    + src.get_wrap(x0, y1)
                    + src.get_wrap(x1, y1));
            data.push(v.clamp(0.0, 1.0));
        }
    }
    ScalarBuf {
        width: nw,
        height: nh,
        data,
    }
}

/// Downsample tangent-space `normal` and `roughness` jointly:
/// 1. Unpacks 2×2 normals to `[-1, 1]`, averages them to `n_bar`, computes dispersion length `r = ||n_bar|| <= 1`,
///    and renormalizes `n_bar / r` back to exact unit length.
/// 2. Applies Toksvig variance-to-roughness anti-aliasing (`alpha2' = clamp(alpha2 + 0.5*(1-r)/r, alpha2, 1.0)`)
///    to suppress specular shimmering on distant mips without altering flat-surface roughness.
pub fn downsample_normal_and_roughness_toksvig_2x2(
    normal: &ColorBuf,
    roughness: &ScalarBuf,
) -> (ColorBuf, ScalarBuf) {
    let nw = (normal.width / 2).max(1);
    let nh = (normal.height / 2).max(1);
    let n = (nw as usize) * (nh as usize);
    let mut n_data = Vec::with_capacity(n);
    let mut r_data = Vec::with_capacity(n);

    for y in 0..nh {
        let y0 = (y * 2) as i32;
        let y1 = if normal.height > 1 { y0 + 1 } else { y0 };
        for x in 0..nw {
            let x0 = (x * 2) as i32;
            let x1 = if normal.width > 1 { x0 + 1 } else { x0 };

            let p00 = normal.get_wrap(x0, y0);
            let p10 = normal.get_wrap(x1, y0);
            let p01 = normal.get_wrap(x0, y1);
            let p11 = normal.get_wrap(x1, y1);

            let unpack = |p: [f32; 4]| -> (f32, f32, f32) {
                let nx = p[0] * 2.0 - 1.0;
                let ny = p[1] * 2.0 - 1.0;
                let nz = p[2] * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                (nx / len, ny / len, nz / len)
            };

            let n00 = unpack(p00);
            let n10 = unpack(p10);
            let n01 = unpack(p01);
            let n11 = unpack(p11);

            let ax = 0.25 * (n00.0 + n10.0 + n01.0 + n11.0);
            let ay = 0.25 * (n00.1 + n10.1 + n01.1 + n11.1);
            let az = 0.25 * (n00.2 + n10.2 + n01.2 + n11.2);
            let r_len = (ax * ax + ay * ay + az * az).sqrt().clamp(0.0, 1.0);

            let (ux, uy, uz) = if r_len > 1e-4 {
                (ax / r_len, ay / r_len, (az / r_len).max(0.05))
            } else {
                (0.0, 0.0, 1.0)
            };
            let u_inv = 1.0 / (ux * ux + uy * uy + uz * uz).sqrt().max(1e-6);
            n_data.push([
                (ux * u_inv * 0.5 + 0.5).clamp(0.0, 1.0),
                (uy * u_inv * 0.5 + 0.5).clamp(0.0, 1.0),
                (uz * u_inv * 0.5 + 0.5).clamp(0.0, 1.0),
                1.0,
            ]);

            // Base 2x2 average roughness
            let r_avg = (0.25
                * (roughness.get_wrap(x0, y0)
                    + roughness.get_wrap(x1, y0)
                    + roughness.get_wrap(x0, y1)
                    + roughness.get_wrap(x1, y1)))
            .clamp(0.04, 1.0);

            // Toksvig (2005) normal dispersion -> GGX roughness variance fusion
            let tok_var = if r_len < 0.9999 {
                0.5 * (1.0 - r_len) / r_len.max(0.1)
            } else {
                0.0
            };
            let alpha2 = r_avg * r_avg;
            let alpha2_aa = (alpha2 + tok_var).clamp(alpha2, 1.0);
            r_data.push(alpha2_aa.sqrt().clamp(0.04, 1.0));
        }
    }

    (
        ColorBuf {
            width: nw,
            height: nh,
            data: n_data,
        },
        ScalarBuf {
            width: nw,
            height: nh,
            data: r_data,
        },
    )
}

/// Generate a complete physically-based PBR mipmap pyramid starting from `level 0` (original maps)
/// down to `1×1` (or capped at `max_levels` total levels if specified).
pub fn generate_pbr_mipmaps(maps: &PbrMaps, max_levels: Option<usize>) -> Vec<MipLevel> {
    let limit = max_levels.unwrap_or(16).max(1);
    let mut chain = Vec::with_capacity(limit.min(14));

    let mut cur = MipLevel {
        level: 0,
        width: maps.width,
        height: maps.height_px,
        normal_format: maps.normal_format,
        albedo: maps.albedo.clone(),
        normal: maps.normal.clone(),
        roughness: maps.roughness.clone(),
        metallic: maps.metallic.clone(),
        height_map: maps.height.clone(),
        ao: maps.ao.clone(),
        opacity: maps.opacity.clone(),
    };
    chain.push(cur.clone());

    while chain.len() < limit && (cur.width > 1 || cur.height > 1) {
        let next_albedo = downsample_color_linear_2x2(&cur.albedo);
        let (next_normal, next_roughness) =
            downsample_normal_and_roughness_toksvig_2x2(&cur.normal, &cur.roughness);
        let next_metallic = downsample_scalar_2x2(&cur.metallic);
        let next_height = downsample_scalar_2x2(&cur.height_map);
        let next_ao = downsample_scalar_2x2(&cur.ao);
        let next_opacity = cur.opacity.as_ref().map(downsample_scalar_2x2);

        cur = MipLevel {
            level: chain.len(),
            width: next_albedo.width,
            height: next_albedo.height,
            normal_format: cur.normal_format,
            albedo: next_albedo,
            normal: next_normal,
            roughness: next_roughness,
            metallic: next_metallic,
            height_map: next_height,
            ao: next_ao,
            opacity: next_opacity,
        };
        chain.push(cur.clone());
    }

    chain
}

/// Parse a comma-separated `--lods` list (e.g. `"256,128,64"`), validating `8..=4096`,
/// deduplicating, and sorting descending from largest to smallest.
pub fn parse_lods_spec(raw: &str) -> Result<Vec<u32>, String> {
    let mut out: Vec<u32> = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let sz: u32 = tok
            .parse()
            .map_err(|_| format!("invalid LOD size '{tok}' in --lods '{raw}' (expected integer 8..=4096)"))?;
        if !(8..=4096).contains(&sz) {
            return Err(format!("LOD size {sz} out of range (expected 8..=4096)"));
        }
        if !out.contains(&sz) {
            out.push(sz);
        }
    }
    if out.is_empty() {
        return Err("empty --lods list (expected e.g. --lods 256,128,64)".to_string());
    }
    crate::compact_sort_by(&mut out, |a, b| b.cmp(a));
    Ok(out)
}

fn resample_color_area(src: &ColorBuf, tw: u32, th: u32) -> ColorBuf {
    let mut data = Vec::with_capacity((tw as usize) * (th as usize));
    for y in 0..th {
        let v = (y as f32 + 0.5) / th as f32;
        for x in 0..tw {
            let u = (x as f32 + 0.5) / tw as f32;
            data.push(src.sample_bilinear(u, v));
        }
    }
    ColorBuf { width: tw, height: th, data }
}

fn resample_scalar_area(src: &ScalarBuf, tw: u32, th: u32) -> ScalarBuf {
    let mut data = Vec::with_capacity((tw as usize) * (th as usize));
    for y in 0..th {
        let v = (y as f32 + 0.5) / th as f32;
        for x in 0..tw {
            let u = (x as f32 + 0.5) / tw as f32;
            data.push(src.sample_bilinear(u, v).clamp(0.0, 1.0));
        }
    }
    ScalarBuf { width: tw, height: th, data }
}

/// Extract an energy-conserving LOD of max dimension `target_size` from a precomputed physically-based
/// mipmap pyramid (exact power-of-two match uses the Toksvig mip directly; non-power-of-two resamples
/// cleanly from the closest finer mip with unit normal renormalization).
pub fn generate_pbr_lod_from_chain(chain: &[MipLevel], target_size: u32) -> Option<MipLevel> {
    if chain.is_empty() {
        return None;
    }
    let mut best = &chain[0];
    for mip in chain {
        let mdim = mip.width.max(mip.height);
        if mdim == target_size {
            return Some(mip.clone());
        }
        if mdim > target_size {
            best = mip;
        }
    }
    let src_max = best.width.max(best.height).max(1);
    let scale = target_size as f64 / src_max as f64;
    let tw = ((best.width as f64 * scale).round() as u32).max(1);
    let th = ((best.height as f64 * scale).round() as u32).max(1);

    let albedo = resample_color_area(&best.albedo, tw, th);
    let mut normal = resample_color_area(&best.normal, tw, th);
    for p in &mut normal.data {
        let nx = p[0] * 2.0 - 1.0;
        let ny = p[1] * 2.0 - 1.0;
        let nz = (p[2] * 2.0 - 1.0).max(0.05);
        let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        *p = [
            (nx * inv * 0.5 + 0.5).clamp(0.0, 1.0),
            (ny * inv * 0.5 + 0.5).clamp(0.0, 1.0),
            (nz * inv * 0.5 + 0.5).clamp(0.0, 1.0),
            1.0,
        ];
    }
    let roughness = resample_scalar_area(&best.roughness, tw, th);
    let metallic = resample_scalar_area(&best.metallic, tw, th);
    let height_map = resample_scalar_area(&best.height_map, tw, th);
    let ao = resample_scalar_area(&best.ao, tw, th);
    let opacity = best.opacity.as_ref().map(|op| resample_scalar_area(op, tw, th));

    Some(MipLevel {
        level: best.level,
        width: tw,
        height: th,
        normal_format: best.normal_format,
        albedo,
        normal,
        roughness,
        metallic,
        height_map,
        ao,
        opacity,
    })
}

/// Generate a single energy-conserving LOD of max dimension `target_size` directly from `maps`.
pub fn generate_pbr_lod(maps: &PbrMaps, target_size: u32) -> MipLevel {
    let chain = generate_pbr_mipmaps(maps, None);
    generate_pbr_lod_from_chain(&chain, target_size).unwrap_or_else(|| chain[0].clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{f32_to_u8, linear_to_srgb, srgb_to_linear};

    fn make_base_maps(w: u32, h: u32) -> PbrMaps {
        PbrMaps {
            name: "mip_test".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.2),
            metallic: ScalarBuf::new(w, h, 0.0),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 1.0),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        }
    }

    #[test]
    fn test_mipmap_srgb_checkerboard_linear_energy_conservation() {
        // 50/50 pure black (sRGB 0) / pure white (sRGB 255) checkerboard
        let (w, h) = (16u32, 16u32);
        let mut maps = make_base_maps(w, h);
        for y in 0..h {
            for x in 0..w {
                let srgb_v = if (x ^ y) & 1 == 0 { 0.0 } else { 1.0 };
                let lin = srgb_to_linear(srgb_v);
                maps.albedo.data[(y * w + x) as usize] = [lin, lin, lin, 1.0];
            }
        }
        let mips = generate_pbr_mipmaps(&maps, None);
        assert_eq!(mips.len(), 5); // 16 -> 8 -> 4 -> 2 -> 1
        assert_eq!((mips[4].width, mips[4].height), (1, 1));

        // Every mip >= 1 must average in linear space to 0.5 -> sRGB ~188 (186..=190), NOT naive 128!
        for mip in &mips[1..] {
            for p in &mip.albedo.data {
                assert!((p[0] - 0.5).abs() < 1e-5, "linear albedo drifted from 0.5: {}", p[0]);
                let srgb8 = f32_to_u8(linear_to_srgb(p[0]));
                assert!(
                    (186..=190).contains(&srgb8),
                    "sRGB linear-light checkerboard mip must be 186..=190, got {srgb8}"
                );
            }
        }
    }

    #[test]
    fn test_mipmap_normal_unit_length_and_toksvig_roughness_anti_aliasing() {
        // High-frequency opposing tilted normals (+0.7, 0, 0.714) and (-0.7, 0, 0.714)
        let (w, h) = (16u32, 16u32);
        let mut bumpy = make_base_maps(w, h);
        let nz = (1.0f32 - 0.7 * 0.7).sqrt();
        for y in 0..h {
            for x in 0..w {
                let nx = if (x ^ y) & 1 == 0 { 0.7 } else { -0.7 };
                bumpy.normal.data[(y * w + x) as usize] = [
                    nx * 0.5 + 0.5,
                    0.5,
                    nz * 0.5 + 0.5,
                    1.0,
                ];
            }
        }
        let flat = make_base_maps(w, h);

        let mips_bumpy = generate_pbr_mipmaps(&bumpy, None);
        let mips_flat = generate_pbr_mipmaps(&flat, None);

        // 1. Every pixel in every mip level has exact unit-length normal (|len - 1| < 0.025)
        for mip in &mips_bumpy {
            for p in &mip.normal.data {
                let nx = p[0] * 2.0 - 1.0;
                let ny = p[1] * 2.0 - 1.0;
                let nz_v = p[2] * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz_v * nz_v).sqrt();
                assert!(
                    (len - 1.0).abs() < 0.005,
                    "mip {} normal non-unit: len={len}",
                    mip.level
                );
            }
        }

        // 2. Flat surface roughness stays unchanged across all mip levels (0.200)
        for mip in &mips_flat {
            assert!((mip.roughness.data[0] - 0.2).abs() < 1e-4);
        }

        // 3. High-frequency bumpy normal increases mip1 roughness monotonically via Toksvig variance!
        let r0 = mips_bumpy[0].roughness.data[0];
        let r1 = mips_bumpy[1].roughness.data[0];
        assert!(
            r1 > r0 + 0.15,
            "Toksvig anti-aliasing must raise roughness on bumpy mip1: r0={r0:.4} -> r1={r1:.4}"
        );
        // Never decreases in deeper mips
        for k in 1..mips_bumpy.len() {
            assert!(mips_bumpy[k].roughness.data[0] + 1e-5 >= mips_bumpy[k - 1].roughness.data[0]);
        }
    }

    #[test]
    fn test_parse_lods_spec_valid_dedup_sort_and_errors() {
        assert_eq!(parse_lods_spec("64, 256, 128, 64").unwrap(), vec![256, 128, 64]);
        assert!(parse_lods_spec("").is_err());
        assert!(parse_lods_spec("4").is_err());
        assert!(parse_lods_spec("9999").is_err());
        assert!(parse_lods_spec("abc").is_err());
    }

    #[test]
    fn test_generate_pbr_lod_energy_conservation_unit_normals_toksvig_and_opacity() {
        let (w, h) = (64u32, 64u32);
        let mut maps = make_base_maps(w, h);
        let mut op = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let chk = (x + y).is_multiple_of(2);
                maps.albedo.data[i] = if chk { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] };
                let nx: f32 = if chk { 0.85 } else { 0.15 };
                let nz = (1.0f32 - (nx * 2.0 - 1.0).powi(2)).sqrt() * 0.5 + 0.5;
                maps.normal.data[i] = [nx, 0.5, nz, 1.0];
                maps.roughness.data[i] = 0.20;
                op.data[i] = if x < 32 { 1.0 } else { 0.0 };
            }
        }
        maps.opacity = Some(op);

        let chain = generate_pbr_mipmaps(&maps, None);
        let lod32 = generate_pbr_lod_from_chain(&chain, 32).unwrap();
        let lod16 = generate_pbr_lod_from_chain(&chain, 16).unwrap();
        let lod24 = generate_pbr_lod_from_chain(&chain, 24).unwrap();
        assert_eq!((lod32.width, lod32.height), (32, 32));
        assert_eq!((lod16.width, lod16.height), (16, 16));
        assert_eq!((lod24.width, lod24.height), (24, 24));

        for lod in [&lod32, &lod16, &lod24] {
            let mean_alb = lod.albedo.data.iter().map(|p| p[0]).sum::<f32>() / lod.albedo.data.len() as f32;
            assert!((mean_alb - 0.5).abs() < 0.02, "albedo energy drift: {mean_alb}");
            for p in &lod.normal.data {
                let nx = p[0] * 2.0 - 1.0;
                let ny = p[1] * 2.0 - 1.0;
                let nz = p[2] * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                assert!((len - 1.0).abs() < 1e-3, "LOD normal non-unit: {len}");
            }
            let mean_r = lod.roughness.data.iter().sum::<f32>() / lod.roughness.data.len() as f32;
            assert!(mean_r > 0.28, "expected Toksvig roughness compensation > 0.28, got {mean_r}");
            let mean_op = lod.opacity.as_ref().unwrap().data.iter().sum::<f32>() / lod.albedo.data.len() as f32;
            assert!((mean_op - 0.5).abs() < 0.05, "opacity coverage drift: {mean_op}");
        }
    }
}
