//! Unified industrial 6-to-8-channel PBR exporter:
//! - 8/16-bit PNG, OpenEXR float32, multi-engine packed textures (`unreal` ORM / `unity` HDRP MaskMap / `godot` ORM+OpenGL normal)
//! - Khronos glTF 2.0 `.glb`, zero-CDN interactive HTML5 PBR inspector (`*_viewer.html`), and `manifest.json`.

pub mod exr;
pub mod glb;
pub mod html;
pub mod mtlx;
pub mod png;
pub mod usd;

#[cfg(not(target_arch = "wasm32"))]
use crate::image::{f32_to_u16, f32_to_u8, linear_to_srgb, NormalFormat};
use crate::image::PbrMaps;
#[cfg(not(target_arch = "wasm32"))]
use crate::json::JsonValue;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackTarget {
    /// Unreal Engine / glTF ORM (RGB: R=AO, G=Roughness, B=Metallic)
    Unreal,
    /// Unity HDRP/URP MaskMap (RGBA: R=Metallic, G=AO, B=Detail/Height, A=Smoothness = 1-Roughness)
    Unity,
    /// Godot 4 (ORM + guaranteed OpenGL +Y normal map)
    Godot,
    /// Export both ORM and Unity MaskMap
    All,
}

impl PackTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            PackTarget::Unreal => "unreal",
            PackTarget::Unity => "unity",
            PackTarget::Godot => "godot",
            PackTarget::All => "all",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "unreal" | "ue" | "ue5" | "orm" => Ok(PackTarget::Unreal),
            "unity" | "hdrp" | "urp" | "maskmap" => Ok(PackTarget::Unity),
            "godot" | "godot4" => Ok(PackTarget::Godot),
            "all" | "both" => Ok(PackTarget::All),
            other => Err(format!(
                "unknown --pack target '{other}' (expected unreal|unity|godot|all)"
            )),
        }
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

    if opts.png {
        let want_orm = opts.orm && matches!(opts.pack, PackTarget::Unreal | PackTarget::Godot | PackTarget::All);
        let want_unity_mask = opts.orm && matches!(opts.pack, PackTarget::Unity | PackTarget::All);
        let want_godot_gl_nrm = opts.pack == PackTarget::Godot;

        // Encode PNG channels in parallel using std::thread::scope!
        let (alb_b, nrm_b, rgh_b, met_b, hgt_b, ao_b, orm_b, mask_b, nrm_gl_b, emi_b, cc_b, bn_b, an_b, sss_b) =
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
                let t_nrm = s.spawn(|| {
                    if opts.normal_16bit {
                        let mut rgb16 = Vec::with_capacity(n * 3);
                        for p in &maps.normal.data {
                            rgb16.push(f32_to_u16(p[0]));
                            rgb16.push(f32_to_u16(p[1]));
                            rgb16.push(f32_to_u16(p[2]));
                        }
                        png::encode_rgb16(w, h, &rgb16)
                    } else {
                        let mut rgb = Vec::with_capacity(n * 3);
                        for p in &maps.normal.data {
                            rgb.push(f32_to_u8(p[0]));
                            rgb.push(f32_to_u8(p[1]));
                            rgb.push(f32_to_u8(p[2]));
                        }
                        png::encode_rgb8(w, h, &rgb)
                    }
                });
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
                    let mut rgb = Vec::with_capacity(n * 3);
                    for i in 0..n {
                        rgb.push(f32_to_u8(maps.ao.data[i]));
                        rgb.push(f32_to_u8(maps.roughness.data[i]));
                        rgb.push(f32_to_u8(maps.metallic.data[i]));
                    }
                    png::encode_rgb8(w, h, &rgb)
                });
                let t_mask = s.spawn(|| {
                    if !want_unity_mask {
                        return Vec::new();
                    }
                    // Unity HDRP/URP MaskMap: R=Metallic, G=AO, B=Detail/Height, A=Smoothness (1-Roughness)
                    let mut rgba = Vec::with_capacity(n * 4);
                    for i in 0..n {
                        rgba.push(f32_to_u8(maps.metallic.data[i]));
                        rgba.push(f32_to_u8(maps.ao.data[i]));
                        rgba.push(f32_to_u8(maps.height.data[i]));
                        rgba.push(f32_to_u8(1.0 - maps.roughness.data[i]));
                    }
                    png::encode_rgba8(w, h, &rgba)
                });
                let t_nrm_gl = s.spawn(|| {
                    if !want_godot_gl_nrm {
                        return Vec::new();
                    }
                    let flip = maps.normal_format == NormalFormat::DirectX;
                    if opts.normal_16bit {
                        let mut rgb16 = Vec::with_capacity(n * 3);
                        for p in &maps.normal.data {
                            let g = if flip { 1.0 - p[1] } else { p[1] };
                            rgb16.push(f32_to_u16(p[0]));
                            rgb16.push(f32_to_u16(g));
                            rgb16.push(f32_to_u16(p[2]));
                        }
                        png::encode_rgb16(w, h, &rgb16)
                    } else {
                        let mut rgb = Vec::with_capacity(n * 3);
                        for p in &maps.normal.data {
                            let g = if flip { 1.0 - p[1] } else { p[1] };
                            rgb.push(f32_to_u8(p[0]));
                            rgb.push(f32_to_u8(g));
                            rgb.push(f32_to_u8(p[2]));
                        }
                        png::encode_rgb8(w, h, &rgb)
                    }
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
                    maps.bent_normal.as_ref().map(|bn| {
                        if opts.normal_16bit {
                            let mut rgb16 = Vec::with_capacity(n * 3);
                            for p in &bn.data {
                                rgb16.push(f32_to_u16(p[0]));
                                rgb16.push(f32_to_u16(p[1]));
                                rgb16.push(f32_to_u16(p[2]));
                            }
                            png::encode_rgb16(w, h, &rgb16)
                        } else {
                            let mut rgb = Vec::with_capacity(n * 3);
                            for p in &bn.data {
                                rgb.push(f32_to_u8(p[0]));
                                rgb.push(f32_to_u8(p[1]));
                                rgb.push(f32_to_u8(p[2]));
                            }
                            png::encode_rgb8(w, h, &rgb)
                        }
                    })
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
                    t_mask.join().map_err(|_| join_err("maskmap"))?,
                    t_nrm_gl.join().map_err(|_| join_err("normal_gl"))?,
                    t_emi.join().map_err(|_| join_err("emissive"))?,
                    t_cc.join().map_err(|_| join_err("clearcoat"))?,
                    t_bn.join().map_err(|_| join_err("bent_normal"))?,
                    t_an.join().map_err(|_| join_err("anisotropy"))?,
                    t_sss.join().map_err(|_| join_err("subsurface"))?,
                ))
            })?;

        let mut write_file = |suffix: &str, bytes: &[u8]| -> Result<(), String> {
            let p = out_dir.join(format!("{prefix}_{suffix}"));
            fs::write(&p, bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
            files.push(p);
            Ok(())
        };

        write_file("albedo.png", &alb_b)?;
        write_file("normal.png", &nrm_b)?;
        write_file("roughness.png", &rgh_b)?;
        write_file("metallic.png", &met_b)?;
        write_file("height.png", &hgt_b)?;
        write_file("ao.png", &ao_b)?;
        if want_orm {
            write_file("orm.png", &orm_b)?;
        }
        if want_unity_mask {
            write_file("maskmap.png", &mask_b)?;
        }
        if want_godot_gl_nrm {
            write_file("normal_gl.png", &nrm_gl_b)?;
        }
        if let Some(ref em_bytes) = emi_b {
            write_file("emissive.png", em_bytes)?;
        }
        if let Some(ref cc_bytes) = cc_b {
            write_file("clearcoat.png", cc_bytes)?;
        }
        if let Some(ref bn_bytes) = bn_b {
            write_file("bent_normal.png", bn_bytes)?;
        }
        if let Some(ref an_bytes) = an_b {
            write_file("anisotropy.png", an_bytes)?;
        }
        if let Some(ref sss_bytes) = sss_b {
            write_file("subsurface.png", sss_bytes)?;
        }
    }

    if opts.exr {
        let (alb_e, nrm_e, hgt_e, rgh_e, met_e, ao_e, emi_e, cc_e, bn_e, an_e, sss_e) =
            std::thread::scope(|s| -> Result<_, String> {
                let t1 = s.spawn(|| exr::encode_exr_rgb_f32(w, h, &maps.albedo.data));
                let t2 = s.spawn(|| exr::encode_exr_rgb_f32(w, h, &maps.normal.data));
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

    // Write manifest.json
    let manifest = JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name.clone())),
        ("width", JsonValue::u(w as usize)),
        ("height", JsonValue::u(h as usize)),
        ("normal_format", JsonValue::s(maps.normal_format.as_str())),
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
