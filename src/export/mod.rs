//! Unified industrial 6-channel PBR exporter (8/16-bit PNG, OpenEXR float32, ORM, Khronos glTF 2.0 `.glb`, manifest.json).

pub mod exr;
pub mod glb;
pub mod png;

use crate::image::{f32_to_u16, f32_to_u8, linear_to_srgb, PbrMaps};
use crate::json::JsonValue;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub png: bool,
    pub exr: bool,
    pub orm: bool,
    pub glb: bool,
    pub glb_max_res: u32,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            png: true,
            exr: false,
            orm: true,
            glb: true,
            glb_max_res: 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub files: Vec<PathBuf>,
    pub export_ms: f64,
}

/// Export all requested PBR channels in parallel across CPU threads!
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
        // Encode PNG channels in parallel using std::thread::scope!
        let (alb_b, nrm_b, rgh_b, met_b, hgt_b, ao_b, orm_b) = std::thread::scope(|s| {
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
                let mut rgb = Vec::with_capacity(n * 3);
                for p in &maps.normal.data {
                    rgb.push(f32_to_u8(p[0]));
                    rgb.push(f32_to_u8(p[1]));
                    rgb.push(f32_to_u8(p[2]));
                }
                png::encode_rgb8(w, h, &rgb)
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
                if !opts.orm {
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

            (
                t_alb.join().unwrap(),
                t_nrm.join().unwrap(),
                t_rgh.join().unwrap(),
                t_met.join().unwrap(),
                t_hgt.join().unwrap(),
                t_ao.join().unwrap(),
                t_orm.join().unwrap(),
            )
        });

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
        if opts.orm {
            write_file("orm.png", &orm_b)?;
        }
    }

    if opts.exr {
        let (alb_e, nrm_e, hgt_e, rgh_e, met_e, ao_e) = std::thread::scope(|s| {
            let t1 = s.spawn(|| exr::encode_exr_rgb_f32(w, h, &maps.albedo.data));
            let t2 = s.spawn(|| exr::encode_exr_rgb_f32(w, h, &maps.normal.data));
            let t3 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.height.data));
            let t4 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.roughness.data));
            let t5 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.metallic.data));
            let t6 = s.spawn(|| exr::encode_exr_scalar_f32(w, h, &maps.ao.data));
            (
                t1.join().unwrap(),
                t2.join().unwrap(),
                t3.join().unwrap(),
                t4.join().unwrap(),
                t5.join().unwrap(),
                t6.join().unwrap(),
            )
        });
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
    }

    if opts.glb {
        let glb_bytes = glb::encode_glb_material_sphere(maps, opts.glb_max_res);
        let p = out_dir.join(format!("{prefix}_sphere.glb"));
        fs::write(&p, &glb_bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
        files.push(p);
    }

    // Write manifest.json
    let manifest = JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name.clone())),
        ("width", JsonValue::u(w as usize)),
        ("height", JsonValue::u(h as usize)),
        ("normal_format", JsonValue::s(maps.normal_format.as_str())),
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
