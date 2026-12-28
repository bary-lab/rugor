//! Pure-Rust Wavefront `.obj` 3D Displaced Relief Mesh Exporter (`--obj`).
//! Bakes any procedural material's `height` channel into a watertight, seamless, smooth-normal
//! UV-mapped 3D displaced surface grid ready for Blender, ZBrush, CNC milling, and 3D printing.

use crate::export::sanitize_name;
use crate::image::PbrMaps;
use std::fmt::Write as _;

/// Export `maps.height` as a watertight Wavefront `.obj` displaced 3D relief grid of
/// `(mesh_res + 1) x (mesh_res + 1)` vertices over `x, z in [-0.5, 0.5]`, `y = h * disp_scale`,
/// with exact seamless periodic smooth normals and UV coordinates.
pub fn export_displaced_obj(maps: &PbrMaps, mesh_res: u32, disp_scale: f32) -> String {
    let n = mesh_res.clamp(8, 256) as usize;
    let scale = disp_scale.clamp(0.001, 2.0);
    let verts = n + 1;
    let inv_n = 1.0 / n as f32;
    let du = inv_n;
    let obj_name = sanitize_name(&maps.name);

    let mut out = String::with_capacity(verts * verts * 64 + n * n * 48);
    let _ = writeln!(
        out,
        "# Rugor {} Displaced 3D Relief Mesh ({}x{} grid, disp_scale={:.4})",
        env!("CARGO_PKG_VERSION"),
        n,
        n,
        scale
    );
    let _ = writeln!(out, "o {obj_name}");

    // 1. Displaced vertex positions: x in [-0.5, 0.5], y = h * scale, z in [-0.5, 0.5]
    for j in 0..verts {
        let v = j as f32 * inv_n;
        let z = v - 0.5;
        for i in 0..verts {
            let u = i as f32 * inv_n;
            let x = u - 0.5;
            let h = maps.height.sample_bilinear(u, v).clamp(0.0, 1.0);
            let y = h * scale;
            let _ = writeln!(out, "v {x:.6} {y:.6} {z:.6}");
        }
    }

    // 2. Texture coordinates (u, v) in [0, 1]^2
    for j in 0..verts {
        let v = j as f32 * inv_n;
        for i in 0..verts {
            let u = i as f32 * inv_n;
            let _ = writeln!(out, "vt {u:.6} {:.6}", 1.0 - v);
        }
    }

    // 3. Smooth unit vertex normals via periodic central height differences
    for j in 0..verts {
        let v = j as f32 * inv_n;
        for i in 0..verts {
            let u = i as f32 * inv_n;
            let hl = maps.height.sample_bilinear(u - du, v) * scale;
            let hr = maps.height.sample_bilinear(u + du, v) * scale;
            let hd = maps.height.sample_bilinear(u, v - du) * scale;
            let hu = maps.height.sample_bilinear(u, v + du) * scale;
            let dh_dx = (hr - hl) / (2.0 * du);
            let dh_dz = (hu - hd) / (2.0 * du);
            let nx = -dh_dx;
            let ny = 1.0f32;
            let nz = -dh_dz;
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let _ = writeln!(
                out,
                "vn {:.6} {:.6} {:.6}",
                nx * inv_len,
                ny * inv_len,
                nz * inv_len
            );
        }
    }

    // 4. Watertight CCW triangle faces (2 * n * n triangles, 1-based v/vt/vn indices)
    for j in 0..n {
        for i in 0..n {
            let i00 = j * verts + i + 1;
            let i10 = j * verts + (i + 1) + 1;
            let i01 = (j + 1) * verts + i + 1;
            let i11 = (j + 1) * verts + (i + 1) + 1;
            let _ = writeln!(out, "f {i00}/{i00}/{i00} {i01}/{i01}/{i01} {i11}/{i11}/{i11}");
            let _ = writeln!(out, "f {i00}/{i00}/{i00} {i11}/{i11}/{i11} {i10}/{i10}/{i10}");
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, NormalFormat, ScalarBuf};

    #[test]
    fn test_displaced_obj_height_range_unit_normals_and_valid_indices() {
        let (w, h) = (32u32, 32u32);
        let mut height = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let wave = 0.5
                    + 0.5 * (u * std::f32::consts::TAU).sin() * (v * std::f32::consts::TAU).cos();
                height.data[(y * w + x) as usize] = wave;
            }
        }
        let maps = PbrMaps {
            name: "relief_wave".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.5),
            metallic: ScalarBuf::new(w, h, 0.0),
            height,
            ao: ScalarBuf::new(w, h, 1.0),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };

        let mesh_res = 24u32;
        let disp_scale = 0.12f32;
        let obj = export_displaced_obj(&maps, mesh_res, disp_scale);
        let expected_verts = ((mesh_res + 1) * (mesh_res + 1)) as usize;
        let expected_faces = (2 * mesh_res * mesh_res) as usize;

        let mut v_cnt = 0usize;
        let mut vt_cnt = 0usize;
        let mut vn_cnt = 0usize;
        let mut f_cnt = 0usize;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;

        for line in obj.lines() {
            if let Some(rest) = line.strip_prefix("v ") {
                let nums: Vec<f32> = rest
                    .split_whitespace()
                    .map(|s| s.parse::<f32>().unwrap())
                    .collect();
                assert_eq!(nums.len(), 3);
                y_min = y_min.min(nums[1]);
                y_max = y_max.max(nums[1]);
                v_cnt += 1;
            } else if line.starts_with("vt ") {
                vt_cnt += 1;
            } else if let Some(rest) = line.strip_prefix("vn ") {
                let nums: Vec<f32> = rest
                    .split_whitespace()
                    .map(|s| s.parse::<f32>().unwrap())
                    .collect();
                assert_eq!(nums.len(), 3);
                let len = (nums[0] * nums[0] + nums[1] * nums[1] + nums[2] * nums[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-3, "non-unit OBJ normal: len={len}");
                assert!(nums[1] > 0.0, "OBJ normal must point upward (+Y)");
                vn_cnt += 1;
            } else if let Some(rest) = line.strip_prefix("f ") {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                assert_eq!(toks.len(), 3);
                for tok in toks {
                    let parts: Vec<usize> = tok.split('/').map(|s| s.parse().unwrap()).collect();
                    assert_eq!(parts.len(), 3);
                    for idx in parts {
                        assert!((1..=expected_verts).contains(&idx), "face index {idx} out of bounds");
                    }
                }
                f_cnt += 1;
            }
        }
        assert_eq!(v_cnt, expected_verts);
        assert_eq!(vt_cnt, expected_verts);
        assert_eq!(vn_cnt, expected_verts);
        assert_eq!(f_cnt, expected_faces);
        assert!((-1e-4..0.015).contains(&y_min), "unexpected y_min={y_min}");
        assert!((disp_scale * 0.90..=disp_scale + 1e-4).contains(&y_max), "unexpected y_max={y_max}");
    }
}
