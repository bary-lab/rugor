//! Unified industrial 6-to-8-channel PBR exporter:
//! - 8/16-bit PNG, OpenEXR float32, multi-engine packed textures (`unreal` ORM / `unity` HDRP MaskMap / `godot` ORM+OpenGL normal)
//! - Khronos glTF 2.0 `.glb`, zero-CDN interactive HTML5 PBR inspector (`*_viewer.html`), and `manifest.json`.

pub mod exr;
pub mod glb;
pub mod html;
pub mod mtlx;
pub mod png;
pub mod usd;

use crate::image::{f32_to_u16, f32_to_u8, ColorBuf, NormalFormat, PbrMaps};
#[cfg(not(target_arch = "wasm32"))]
use crate::image::linear_to_srgb;
#[cfg(not(target_arch = "wasm32"))]
use crate::json::JsonValue;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// Single channel-packed texture format for real-time game engines (pure in-memory, `wasm32`-ready).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackFormat {
    /// glTF 2.0 / Unreal Engine ORM (RGB: R=AO, G=Roughness, B=Metallic)
    Orm,
    /// DCC / UE RMA variant (RGB: R=Roughness, G=Metallic, B=AO)
    Rma,
    /// Unity URP/HDRP MaskMap (RGBA: R=Metallic, G=AO, B=Height/Detail, A=Smoothness = 1-Roughness)
    Unity,
}

impl PackFormat {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "orm" | "unreal" | "ue" | "ue5" => Ok(PackFormat::Orm),
            "rma" => Ok(PackFormat::Rma),
            "unity" | "hdrp" | "urp" | "maskmap" => Ok(PackFormat::Unity),
            other => Err(format!(
                "unknown pack format '{other}' (expected orm|rma|unity)"
            )),
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            PackFormat::Orm => "packed_orm.png",
            PackFormat::Rma => "packed_rma.png",
            PackFormat::Unity => "packed_maskmap.png",
        }
    }
}

/// Encode glTF 2.0 / Unreal Engine ORM PNG in memory: `R=AO, G=Roughness, B=Metallic`.
pub fn encode_packed_orm_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(f32_to_u8(maps.ao.data[i]));
        rgb.push(f32_to_u8(maps.roughness.data[i]));
        rgb.push(f32_to_u8(maps.metallic.data[i]));
    }
    png::encode_rgb8(maps.width, maps.height_px, &rgb)
}

/// Encode DCC / UE RMA PNG in memory: `R=Roughness, G=Metallic, B=AO`.
pub fn encode_packed_rma_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(f32_to_u8(maps.roughness.data[i]));
        rgb.push(f32_to_u8(maps.metallic.data[i]));
        rgb.push(f32_to_u8(maps.ao.data[i]));
    }
    png::encode_rgb8(maps.width, maps.height_px, &rgb)
}

/// Encode Unity URP/HDRP MaskMap RGBA PNG in memory:
/// `R=Metallic, G=AO, B=Height/Detail, A=Smoothness (1.0 - Roughness)`.
pub fn encode_packed_unity_maskmap_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgba = Vec::with_capacity(n * 4);
    for i in 0..n {
        rgba.push(f32_to_u8(maps.metallic.data[i]));
        rgba.push(f32_to_u8(maps.ao.data[i]));
        rgba.push(f32_to_u8(maps.height.data[i]));
        rgba.push(f32_to_u8(1.0 - maps.roughness.data[i]));
    }
    png::encode_rgba8(maps.width, maps.height_px, &rgba)
}

/// Encode a tangent-space normal buffer as 8-bit or 16-bit RGB PNG with exact discrete Green-channel
/// inversion (`255 - g` / `65535 - g`) when `flip_green` is true (OpenGL `+Y` <-> DirectX `-Y`).
pub fn encode_normal_buf_png(buf: &ColorBuf, flip_green: bool, normal_16bit: bool) -> Vec<u8> {
    let n = (buf.width as usize) * (buf.height as usize);
    if normal_16bit {
        let mut rgb16 = Vec::with_capacity(n * 3);
        for p in &buf.data {
            let g_raw = f32_to_u16(p[1]);
            let g = if flip_green { 65535u16 - g_raw } else { g_raw };
            rgb16.push(f32_to_u16(p[0]));
            rgb16.push(g);
            rgb16.push(f32_to_u16(p[2]));
        }
        png::encode_rgb16(buf.width, buf.height, &rgb16)
    } else {
        let mut rgb = Vec::with_capacity(n * 3);
        for p in &buf.data {
            let g_raw = f32_to_u8(p[1]);
            let g = if flip_green { 255u8 - g_raw } else { g_raw };
            rgb.push(f32_to_u8(p[0]));
            rgb.push(g);
            rgb.push(f32_to_u8(p[2]));
        }
        png::encode_rgb8(buf.width, buf.height, &rgb)
    }
}

/// Encode `maps.normal` as 8-bit or 16-bit RGB PNG converted to `target_format` (`OpenGl` `+Y` or `DirectX` `-Y`).
pub fn encode_normal_png(
    maps: &PbrMaps,
    target_format: NormalFormat,
    normal_16bit: bool,
) -> Vec<u8> {
    let flip = target_format != maps.normal_format;
    encode_normal_buf_png(&maps.normal, flip, normal_16bit)
}

/// Encode any real-time engine channel-packed PNG in memory.
pub fn encode_packed_png(maps: &PbrMaps, format: PackFormat) -> Vec<u8> {
    match format {
        PackFormat::Orm => encode_packed_orm_png(maps),
        PackFormat::Rma => encode_packed_rma_png(maps),
        PackFormat::Unity => encode_packed_unity_maskmap_png(maps),
    }
}

const PACK_BIT_ORM: u8 = 1 << 0;
const PACK_BIT_RMA: u8 = 1 << 1;
const PACK_BIT_UNITY: u8 = 1 << 2;
const PACK_BIT_GODOT_GL: u8 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackTarget {
    /// Unreal Engine / glTF ORM (RGB: R=AO, G=Roughness, B=Metallic)
    Unreal,
    /// DCC / UE RMA (RGB: R=Roughness, G=Metallic, B=AO)
    Rma,
    /// Unity HDRP/URP MaskMap (RGBA: R=Metallic, G=AO, B=Detail/Height, A=Smoothness = 1-Roughness)
    Unity,
    /// Godot 4 (ORM + guaranteed OpenGL +Y normal map)
    Godot,
    /// Export ORM + RMA + Unity MaskMap
    All,
    /// Comma-separated combination bitmask (e.g. `orm,rma`, `orm,unity`, `orm,rma,unity`)
    Custom(u8),
}

impl PackTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            PackTarget::Unreal => "unreal",
            PackTarget::Rma => "rma",
            PackTarget::Unity => "unity",
            PackTarget::Godot => "godot",
            PackTarget::All => "all",
            PackTarget::Custom(_) => "custom",
        }
    }

    pub fn want_orm(self) -> bool {
        match self {
            PackTarget::Unreal | PackTarget::Godot | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_ORM) != 0,
            _ => false,
        }
    }

    pub fn want_rma(self) -> bool {
        match self {
            PackTarget::Rma | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_RMA) != 0,
            _ => false,
        }
    }

    pub fn want_unity(self) -> bool {
        match self {
            PackTarget::Unity | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_UNITY) != 0,
            _ => false,
        }
    }

    pub fn want_godot_gl_normal(self) -> bool {
        match self {
            PackTarget::Godot => true,
            PackTarget::Custom(b) => (b & PACK_BIT_GODOT_GL) != 0,
            _ => false,
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("empty --pack specification (expected orm|rma|unity|unreal|godot|all)".to_string());
        }
        if parts.len() == 1 {
            return match parts[0].to_ascii_lowercase().as_str() {
                "unreal" | "ue" | "ue5" | "orm" => Ok(PackTarget::Unreal),
                "rma" => Ok(PackTarget::Rma),
                "unity" | "hdrp" | "urp" | "maskmap" => Ok(PackTarget::Unity),
                "godot" | "godot4" => Ok(PackTarget::Godot),
                "all" | "both" => Ok(PackTarget::All),
                other => Err(format!(
                    "unknown --pack target '{other}' (expected orm|rma|unity|unreal|godot|all)"
                )),
            };
        }
        let mut bits = 0u8;
        for part in parts {
            match part.to_ascii_lowercase().as_str() {
                "unreal" | "ue" | "ue5" | "orm" => bits |= PACK_BIT_ORM,
                "rma" => bits |= PACK_BIT_RMA,
                "unity" | "hdrp" | "urp" | "maskmap" => bits |= PACK_BIT_UNITY,
                "godot" | "godot4" => bits |= PACK_BIT_ORM | PACK_BIT_GODOT_GL,
                "all" | "both" => bits |= PACK_BIT_ORM | PACK_BIT_RMA | PACK_BIT_UNITY,
                other => {
                    return Err(format!(
                        "unknown --pack target '{other}' in '{s}' (expected orm|rma|unity|unreal|godot|all)"
                    ));
                }
            }
        }
        Ok(PackTarget::Custom(bits))
    }
}

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub png: bool,
    pub exr: bool,
    pub orm: bool,
    pub pack: PackTarget,
    pub glb: bool,
    pub glb_max_res: u32,
    pub html: bool,
    pub mtlx: bool,
    pub usd: bool,
    pub normal_16bit: bool,
    pub normal_format: Option<NormalFormat>,
    pub mipmaps: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            png: true,
            exr: false,
            orm: true,
            pack: PackTarget::Unreal,
            glb: true,
            glb_max_res: 1024,
            html: false,
            mtlx: false,
            usd: false,
            normal_16bit: false,
            normal_format: None,
            mipmaps: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub files: Vec<PathBuf>,
    pub export_ms: f64,
}

/// Export all requested PBR channels in parallel across CPU threads!
#[cfg(target_arch = "wasm32")]
pub fn export_pbr_maps(
    _maps: &PbrMaps,
    _out_dir: &Path,
    _opts: &ExportOptions,
) -> Result<ExportSummary, String> {
    Err("filesystem export_pbr_maps is unavailable on wasm32; use in-memory encoders (png/exr/glb/html/mtlx/usd)".to_string())
}

/// Export all requested PBR channels in parallel across CPU threads!
#[cfg(not(target_arch = "wasm32"))]
pub fn export_pbr_maps(
    maps: &PbrMaps,
    out_dir: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

    let w = maps.width;
    let h = maps.height_px;
    let n = (w as usize) * (h as usize);
    let prefix = sanitize_name(&maps.name);

    let mut files: Vec<PathBuf> = Vec::new();

    let out_normal_fmt = opts.normal_format.unwrap_or(maps.normal_format);
    let flip_normal_y = out_normal_fmt != maps.normal_format;

    if opts.png {
        let want_orm = opts.orm && opts.pack.want_orm();
        let want_rma = opts.orm && opts.pack.want_rma();
        let want_unity_mask = opts.orm && opts.pack.want_unity();
        let want_godot_gl_nrm = opts.pack.want_godot_gl_normal();

        // Encode PNG channels in parallel using std::thread::scope!
        let (alb_b, nrm_b, rgh_b, met_b, hgt_b, ao_b, orm_b, rma_b, mask_b, nrm_gl_b, emi_b, cc_b, bn_b, an_b, sss_b) =
            std::thread::scope(|s| -> Result<_, String> {
                let t_alb = s.spawn(|| {
                    let mut rgb = Vec::with_capacity(n * 3);
                    for p in &maps.albedo.data {
                        rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                        rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                        rgb.push(f32_to_u8(linear_to_srgb(p[2])));
                    }
                    png::encode_rgb8(w, h, &rgb)
                });
                let t_nrm = s.spawn(|| encode_normal_png(maps, out_normal_fmt, opts.normal_16bit));
                let t_rgh = s.spawn(|| {
                    let gray: Vec<u8> = maps.roughness.data.iter().map(|&v| f32_to_u8(v)).collect();
                    png::encode_gray8(w, h, &gray)
                });
                let t_met = s.spawn(|| {
                    let gray: Vec<u8> = maps.metallic.data.iter().map(|&v| f32_to_u8(v)).collect();
                    png::encode_gray8(w, h, &gray)
                });
                let t_hgt = s.spawn(|| {
                    // 16-bit PNG height map for zero stair-stepping displacement!
                    let g16: Vec<u16> = maps.height.data.iter().map(|&v| f32_to_u16(v)).collect();
                    png::encode_gray16(w, h, &g16)
                });
                let t_ao = s.spawn(|| {
                    let gray: Vec<u8> = maps.ao.data.iter().map(|&v| f32_to_u8(v)).collect();
                    png::encode_gray8(w, h, &gray)
                });
                let t_orm = s.spawn(|| {
                    if !want_orm {
                        return Vec::new();
                    }
                    encode_packed_orm_png(maps)
                });
                let t_rma = s.spawn(|| {
                    if !want_rma {
                        return Vec::new();
                    }
                    encode_packed_rma_png(maps)
                });
                let t_mask = s.spawn(|| {
                    if !want_unity_mask {
                        return Vec::new();
                    }
                    encode_packed_unity_maskmap_png(maps)
                });
                let t_nrm_gl = s.spawn(|| {
                    if !want_godot_gl_nrm {
                        return Vec::new();
                    }
                    encode_normal_png(maps, NormalFormat::OpenGl, opts.normal_16bit)
                });
                let t_emi = s.spawn(|| {
                    maps.emissive.as_ref().map(|em| {
                        let mut rgb = Vec::with_capacity(n * 3);
                        for p in &em.data {
                            rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                            rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                            rgb.push(f32_to_u8(linear_to_srgb(p[2])));
                        }
                        png::encode_rgb8(w, h, &rgb)
                    })
                });
                let t_cc = s.spawn(|| {
                    maps.clearcoat.as_ref().map(|cc| {
                        let gray: Vec<u8> = cc.data.iter().map(|&v| f32_to_u8(v)).collect();
                        png::encode_gray8(w, h, &gray)
                    })
                });
                let t_bn = s.spawn(|| {
                    maps.bent_normal
                        .as_ref()
                        .map(|bn| encode_normal_buf_png(bn, flip_normal_y, opts.normal_16bit))
                });
                let t_an = s.spawn(|| {
                    maps.anisotropy.as_ref().map(|an| {
                        let gray: Vec<u8> = an.data.iter().map(|&v| f32_to_u8(v)).collect();
                        png::encode_gray8(w, h, &gray)
                    })
                });
                let t_sss = s.spawn(|| {
                    maps.subsurface.as_ref().map(|sss| {
                        let gray: Vec<u8> = sss.data.iter().map(|&v| f32_to_u8(v)).collect();
                        png::encode_gray8(w, h, &gray)
                    })
                });

                let join_err = |lbl: &str| format!("PNG encoder worker '{lbl}' panicked");
                Ok((
                    t_alb.join().map_err(|_| join_err("albedo"))?,
                    t_nrm.join().map_err(|_| join_err("normal"))?,
                    t_rgh.join().map_err(|_| join_err("roughness"))?,
                    t_met.join().map_err(|_| join_err("metallic"))?,
                    t_hgt.join().map_err(|_| join_err("height"))?,
                    t_ao.join().map_err(|_| join_err("ao"))?,
                    t_orm.join().map_err(|_| join_err("orm"))?,
                    t_rma.join().map_err(|_| join_err("rma"))?,
                    t_mask.join().map_err(|_| join_err("maskmap"))?,
                    t_nrm_gl.join().map_err(|_| join_err("normal_gl"))?,
                    t_emi.join().map_err(|_| join_err("emissive"))?,
                    t_cc.join().map_err(|_| join_err("clearcoat"))?,
                    t_bn.join().map_err(|_| join_err("bent_normal"))?,
                    t_an.join().map_err(|_| join_err("anisotropy"))?,
                    t_sss.join().map_err(|_| join_err("subsurface"))?,
                ))
            })?;

        let mut write_named = |fname: String, bytes: &[u8]| -> Result<(), String> {
            let p = out_dir.join(fname);
            fs::write(&p, bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
            Ok(())
        };

        write_named(format!("{prefix}_albedo.png"), &alb_b)?;
        write_named(format!("{prefix}_normal.png"), &nrm_b)?;
        write_named(format!("{prefix}_roughness.png"), &rgh_b)?;
        write_named(format!("{prefix}_metallic.png"), &met_b)?;
        write_named(format!("{prefix}_height.png"), &hgt_b)?;
        write_named(format!("{prefix}_ao.png"), &ao_b)?;
        if want_orm {
            write_named(format!("{prefix}_orm.png"), &orm_b)?;
            write_named("packed_orm.png".to_string(), &orm_b)?;
        }
        if want_rma {
            write_named(format!("{prefix}_rma.png"), &rma_b)?;
            write_named("packed_rma.png".to_string(), &rma_b)?;
        }
        if want_unity_mask {
            write_named(format!("{prefix}_maskmap.png"), &mask_b)?;
            write_named("packed_maskmap.png".to_string(), &mask_b)?;
        }
        if want_godot_gl_nrm {
            write_named(format!("{prefix}_normal_gl.png"), &nrm_gl_b)?;
        }
        if let Some(ref em_bytes) = emi_b {
            write_named(format!("{prefix}_emissive.png"), em_bytes)?;
        }
        if let Some(ref cc_bytes) = cc_b {
            write_named(format!("{prefix}_clearcoat.png"), cc_bytes)?;
        }
        if let Some(ref bn_bytes) = bn_b {
            write_named(format!("{prefix}_bent_normal.png"), bn_bytes)?;
        }
        if let Some(ref an_bytes) = an_b {
            write_named(format!("{prefix}_anisotropy.png"), an_bytes)?;
        }
        if let Some(ref sss_bytes) = sss_b {
            write_named(format!("{prefix}_subsurface.png"), sss_bytes)?;
        }
    }

    if opts.exr {
        let (alb_e, nrm_e, hgt_e, rgh_e, met_e, ao_e, emi_e, cc_e, bn_e, an_e, sss_e) =
            std::thread::scope(|s| -> Result<_, String> {
                let t1 = s.spawn(|| exr::encode_exr_rgb_f32(w, h, &maps.albedo.data));
                let t2 = s.spawn(|| {
                    if flip_normal_y {
                        let flipped: Vec<[f32; 4]> = maps
                            .normal
                            .data
                            .iter()
                            .map(|p| [p[0], (1.0 - p[1]).clamp(0.0, 1.0), p[2], p[3]])
                            .collect();
                        exr::encode_exr_rgb_f32(w, h, &flipped)
                    } else {
                        exr::encode_exr_rgb_f32(w, h, &maps.normal.data)
                    }
                });
                let t3 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.height.data));
                let t4 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.roughness.data));
                let t5 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.metallic.data));
                let t6 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.ao.data));
                let t7 = s.spawn(|| {
                    maps.emissive
                        .as_ref()
                        .map(|em| exr::encode_exr_rgb_f32(w, h, &em.data))
                });
                let t8 = s.spawn(|| {
                    maps.clearcoat
                        .as_ref()
                        .map(|cc| exr::encode_exr_scalar_f32(w, h, &cc.data))
                });
                let t9 = s.spawn(|| {
                    maps.bent_normal
                        .as_ref()
                        .map(|bn| exr::encode_exr_rgb_f32(w, h, &bn.data))
                });
                let t10 = s.spawn(|| {
                    maps.anisotropy
                        .as_ref()
                        .map(|an| exr::encode_exr_scalar_f32(w, h, &an.data))
                });
                let t11 = s.spawn(|| {
                    maps.subsurface
                        .as_ref()
                        .map(|sss| exr::encode_exr_scalar_f32(w, h, &sss.data))
                });
                let join_err = |lbl: &str| format!("EXR encoder worker '{lbl}' panicked");
                Ok((
                    t1.join().map_err(|_| join_err("albedo"))?,
                    t2.join().map_err(|_| join_err("normal"))?,
                    t3.join().map_err(|_| join_err("height"))?,
                    t4.join().map_err(|_| join_err("roughness"))?,
                    t5.join().map_err(|_| join_err("metallic"))?,
                    t6.join().map_err(|_| join_err("ao"))?,
                    t7.join().map_err(|_| join_err("emissive"))?,
                    t8.join().map_err(|_| join_err("clearcoat"))?,
                    t9.join().map_err(|_| join_err("bent_normal"))?,
                    t10.join().map_err(|_| join_err("anisotropy"))?,
                    t11.join().map_err(|_| join_err("subsurface"))?,
                ))
            })?;
        for (suffix, bytes) in [
            ("albedo.exr", alb_e),
            ("normal.exr", nrm_e),
            ("height.exr", hgt_e),
            ("roughness.exr", rgh_e),
            ("metallic.exr", met_e),
            ("ao.exr", ao_e),
        ] {
            let p = out_dir.join(format!("{prefix}_{suffix}"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
        if let Some(bytes) = emi_e {
            let p = out_dir.join(format!("{prefix}_emissive.exr"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
        if let Some(bytes) = cc_e {
            let p = out_dir.join(format!("{prefix}_clearcoat.exr"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
        if let Some(bytes) = bn_e {
            let p = out_dir.join(format!("{prefix}_bent_normal.exr"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
        if let Some(bytes) = an_e {
            let p = out_dir.join(format!("{prefix}_anisotropy.exr"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
        if let Some(bytes) = sss_e {
            let p = out_dir.join(format!("{prefix}_subsurface.exr"));
            fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
        }
    }

    if opts.glb {
        let glb_bytes = glb::encode_glb_material_sphere(maps, opts.glb_max_res);
        let p = out_dir.join(format!("{prefix}_sphere.glb"));
        fs::write(&p, &glb_bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
        files.push(p);
    }

    if opts.html {
        let html_str = html::encode_html_viewer(maps, opts.glb_max_res.min(512));
        let p = out_dir.join(format!("{prefix}_viewer.html"));
        fs::write(&p, html_str.as_bytes())
            .map_err(|e| format!("write {} failed: {e}", p.display()))?;
        files.push(p);
    }

    if opts.mtlx {
        let ext = if opts.exr && !opts.png { "exr" } else { "png" };
        let mtlx_str = mtlx::encode_mtlx(maps, ext);
        let p = out_dir.join(format!("{prefix}.mtlx"));
        fs::write(&p, mtlx_str.as_bytes())
            .map_err(|e| format!("write {} failed: {e}", p.display()))?;
        files.push(p);
    }

    if opts.usd {
        let ext = if opts.exr && !opts.png { "exr" } else { "png" };
        let usda_str = usd::encode_usda(maps, ext);
        let p = out_dir.join(format!("{prefix}.usda"));
        fs::write(&p, usda_str.as_bytes())
            .map_err(|e| format!("write {} failed: {e}", p.display()))?;
        files.push(p);
    }

    if opts.mipmaps {
        let mip_dir = out_dir.join("mipmaps");
        fs::create_dir_all(&mip_dir).map_err(|e| format!("create mipmaps dir failed: {e}"))?;
        let chain = crate::mipmap::generate_pbr_mipmaps(maps, None);
        for mip in &chain {
            let mw = mip.width;
            let mh = mip.height;
            let mn = (mw as usize) * (mh as usize);
            let lvl = mip.level;

            let mut alb_rgb = Vec::with_capacity(mn * 3);
            for p in &mip.albedo.data {
                alb_rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                alb_rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                alb_rgb.push(f32_to_u8(linear_to_srgb(p[2])));
            }
            let alb_png = png::encode_rgb8(mw, mh, &alb_rgb);
            let nrm_png = encode_normal_buf_png(&mip.normal, flip_normal_y, opts.normal_16bit);
            let rgh_png = png::encode_gray8(
                mw,
                mh,
                &mip.roughness.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
            );
            let met_png = png::encode_gray8(
                mw,
                mh,
                &mip.metallic.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
            );
            let hgt_png = png::encode_gray16(
                mw,
                mh,
                &mip.height_map.data.iter().map(|&v| f32_to_u16(v)).collect::<Vec<u16>>(),
            );
            let ao_png = png::encode_gray8(
                mw,
                mh,
                &mip.ao.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>(),
            );

            for (ch, bytes) in [
                ("albedo", alb_png),
                ("normal", nrm_png),
                ("roughness", rgh_png),
                ("metallic", met_png),
                ("height", hgt_png),
                ("ao", ao_png),
            ] {
                let p = mip_dir.join(format!("mip{lvl}_{ch}.png"));
                fs::write(&p, &bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
                files.push(p);
            }
        }
    }

    // Write manifest.json
    let manifest = JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name.clone())),
        ("width", JsonValue::u(w as usize)),
        ("height", JsonValue::u(h as usize)),
        ("normal_format", JsonValue::s(out_normal_fmt.as_str())),
        ("normal_16bit", JsonValue::b(opts.normal_16bit)),
        ("pack_target", JsonValue::s(opts.pack.as_str())),
        ("has_emissive", JsonValue::b(maps.emissive.is_some())),
        ("has_clearcoat", JsonValue::b(maps.clearcoat.is_some())),
        ("has_bent_normal", JsonValue::b(maps.bent_normal.is_some())),
        ("has_anisotropy", JsonValue::b(maps.anisotropy.is_some())),
        ("has_subsurface", JsonValue::b(maps.subsurface.is_some())),
        ("backend", JsonValue::s(maps.backend.clone())),
        ("compute_ms", JsonValue::n((maps.compute_ms * 100.0).round() / 100.0)),
        (
            "files",
            JsonValue::arr(
                files
                    .iter()
                    .map(|p| JsonValue::s(p.file_name().unwrap_or_default().to_string_lossy().to_string()))
                    .collect(),
            ),
        ),
    ]);
    let mp = out_dir.join(format!("{prefix}_manifest.json"));
    fs::write(&mp, manifest.to_json_pretty())
        .map_err(|e| format!("write manifest failed: {e}"))?;
    files.push(mp);

    Ok(ExportSummary {
        files,
        export_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

pub fn sanitize_name(name: &str) -> String {
    let mut s = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            s.push(ch);
        } else {
            s.push('_');
        }
    }
    if s.is_empty() {
        "material".to_string()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, NormalFormat, ScalarBuf};

    #[test]
    fn test_pack_target_single_and_comma_multi_parse() {
        let orm = PackTarget::from_str_name("orm").unwrap();
        assert!(orm.want_orm() && !orm.want_rma() && !orm.want_unity());
        let rma = PackTarget::from_str_name("rma").unwrap();
        assert!(!rma.want_orm() && rma.want_rma() && !rma.want_unity());
        let unity = PackTarget::from_str_name("unity").unwrap();
        assert!(!unity.want_orm() && !unity.want_rma() && unity.want_unity());

        let multi = PackTarget::from_str_name("orm,rma,unity").unwrap();
        assert!(multi.want_orm() && multi.want_rma() && multi.want_unity());
        let pair = PackTarget::from_str_name("rma,unity").unwrap();
        assert!(!pair.want_orm() && pair.want_rma() && pair.want_unity());
        assert!(PackTarget::from_str_name("invalid_pack").is_err());
        assert!(PackTarget::from_str_name("orm,bad").is_err());
    }

    #[test]
    fn test_packed_orm_rma_unity_maskmap_exact_per_pixel_channels() {
        let (w, h) = (4u32, 2u32);
        let n = (w * h) as usize;
        let mut ao = ScalarBuf::new(w, h, 0.0);
        let mut rough = ScalarBuf::new(w, h, 0.0);
        let mut metal = ScalarBuf::new(w, h, 0.0);
        let mut height = ScalarBuf::new(w, h, 0.0);
        for i in 0..n {
            ao.data[i] = (i as f32 + 1.0) / 10.0;
            rough.data[i] = 0.15 + (i as f32) * 0.10;
            metal.data[i] = if i % 2 == 0 { 0.0 } else { 0.92 };
            height.data[i] = 0.05 + (i as f32) * 0.12;
        }
        let maps = PbrMaps {
            name: "pack_exact".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: rough.clone(),
            metallic: metal.clone(),
            height: height.clone(),
            ao: ao.clone(),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };

        // 1. ORM: R=AO, G=Roughness, B=Metallic
        let dec_orm = png::decode_png(&encode_packed_png(&maps, PackFormat::Orm)).unwrap();
        assert_eq!((dec_orm.width, dec_orm.height), (w, h));
        for i in 0..n {
            let px = dec_orm.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(ao.data[i]), "ORM R!=AO at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(rough.data[i]), "ORM G!=Rough at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(metal.data[i]), "ORM B!=Metal at {i}");
        }

        // 2. RMA: R=Roughness, G=Metallic, B=AO
        let dec_rma = png::decode_png(&encode_packed_png(&maps, PackFormat::Rma)).unwrap();
        for i in 0..n {
            let px = dec_rma.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(rough.data[i]), "RMA R!=Rough at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(metal.data[i]), "RMA G!=Metal at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(ao.data[i]), "RMA B!=AO at {i}");
        }

        // 3. Unity MaskMap: R=Metallic, G=AO, B=Height, A=Smoothness (1.0 - Roughness)
        let dec_u = png::decode_png(&encode_packed_png(&maps, PackFormat::Unity)).unwrap();
        for i in 0..n {
            let px = dec_u.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(metal.data[i]), "Unity R!=Metal at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(ao.data[i]), "Unity G!=AO at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(height.data[i]), "Unity B!=Height at {i}");
            assert_eq!(
                f32_to_u8(px[3]),
                f32_to_u8(1.0 - rough.data[i]),
                "Unity A!=Smoothness(1-Rough) at {i}"
            );
        }
    }

    #[test]
    fn test_normal_format_gl_vs_dx_exact_8bit_and_16bit_inversion() {
        let (w, h) = (4u32, 2u32);
        let n = (w * h) as usize;
        let mut nrm = ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]);
        for i in 0..n {
            let nx = 0.2 + (i as f32) * 0.08;
            let ny = 0.1 + (i as f32) * 0.11;
            let nz = 0.85 + (i as f32) * 0.015;
            nrm.data[i] = [nx, ny, nz, 1.0];
        }
        let maps = PbrMaps {
            name: "nrm_fmt_test".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: nrm,
            roughness: ScalarBuf::new(w, h, 0.5),
            metallic: ScalarBuf::new(w, h, 0.0),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 1.0),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };

        // 8-bit exact G_dx == 255 - G_gl, R & B unchanged!
        let gl8 = png::decode_png(&encode_normal_png(&maps, NormalFormat::OpenGl, false)).unwrap();
        let dx8 = png::decode_png(&encode_normal_png(&maps, NormalFormat::DirectX, false)).unwrap();
        for i in 0..n {
            let (rg, gg, bg) = (
                (gl8.rgba[i][0] * 255.0).round() as u32,
                (gl8.rgba[i][1] * 255.0).round() as u32,
                (gl8.rgba[i][2] * 255.0).round() as u32,
            );
            let (rd, gd, bd) = (
                (dx8.rgba[i][0] * 255.0).round() as u32,
                (dx8.rgba[i][1] * 255.0).round() as u32,
                (dx8.rgba[i][2] * 255.0).round() as u32,
            );
            assert_eq!(rd, rg, "8-bit R changed at {i}");
            assert_eq!(bd, bg, "8-bit B changed at {i}");
            assert_eq!(gd, 255 - gg, "8-bit G_dx != 255 - G_gl at {i}: {gd} vs {}", 255 - gg);
        }

        // 16-bit exact G_dx == 65535 - G_gl, R & B unchanged!
        let gl16 = png::decode_png(&encode_normal_png(&maps, NormalFormat::OpenGl, true)).unwrap();
        let dx16 = png::decode_png(&encode_normal_png(&maps, NormalFormat::DirectX, true)).unwrap();
        for i in 0..n {
            let (rg, gg, bg) = (
                (gl16.rgba[i][0] * 65535.0).round() as u32,
                (gl16.rgba[i][1] * 65535.0).round() as u32,
                (gl16.rgba[i][2] * 65535.0).round() as u32,
            );
            let (rd, gd, bd) = (
                (dx16.rgba[i][0] * 65535.0).round() as u32,
                (dx16.rgba[i][1] * 65535.0).round() as u32,
                (dx16.rgba[i][2] * 65535.0).round() as u32,
            );
            assert_eq!(rd, rg, "16-bit R changed at {i}");
            assert_eq!(bd, bg, "16-bit B changed at {i}");
            assert_eq!(gd, 65535 - gg, "16-bit G_dx != 65535 - G_gl at {i}: {gd} vs {}", 65535 - gg);
        }
    }
}
