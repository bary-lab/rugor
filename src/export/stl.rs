//! Pure-Rust Watertight Closed Binary `.stl` 3D Displaced Relief Solid Exporter (`--stl`).
//! Builds a strictly 2-manifold, Euler-characteristic-2 ($\chi = V - E + F = 2$) positive-volume
//! physical relief tile with top displaced heightfield, 4 closed skirt walls, and a flat baseplate
//! ready for Bambu Studio, PrusaSlicer, Cura, CNC milling, and finite-element analysis.

use crate::image::PbrMaps;

#[inline]
fn push_f32_le(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_tri(buf: &mut Vec<u8>, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let ny = ab[2] * ac[0] - ab[0] * ac[2];
    let nz = ab[0] * ac[1] - ab[1] * ac[0];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    let (ux, uy, uz) = if len > 1e-12 {
        (nx / len, ny / len, nz / len)
    } else {
        (0.0, 0.0, 1.0)
    };
    push_f32_le(buf, ux);
    push_f32_le(buf, uy);
    push_f32_le(buf, uz);
    for p in [a, b, c] {
        push_f32_le(buf, p[0]);
        push_f32_le(buf, p[1]);
        push_f32_le(buf, p[2]);
    }
    buf.extend_from_slice(&0u16.to_le_bytes());
}

/// Export `maps.height` as a strictly closed, watertight 2-manifold binary `.stl` solid tile in
/// Z-up millimeter coordinates (`X, Y in [0, size_mm]`, flat bottom at `Z = 0`, displaced top at
/// `Z = base_mm + height * disp_mm`).
///
/// Exact topology for grid resolution `n = mesh_res.clamp(4, 256)`:
/// - Unique vertices: `V = (n + 1)^2 + 4*n + 1 = n^2 + 6*n + 2`
/// - Triangles: `F = 2*n^2 + 12*n` (exact binary length `84 + 50 * F` bytes)
/// - Edges: `E = 3*n^2 + 18*n`, yielding exact Euler characteristic `V - E + F = 2`.
pub fn export_displaced_stl(
    maps: &PbrMaps,
    mesh_res: u32,
    size_mm: f32,
    disp_mm: f32,
    base_mm: f32,
) -> Vec<u8> {
    let n = mesh_res.clamp(4, 256) as usize;
    let size = size_mm.clamp(5.0, 1000.0);
    let disp = disp_mm.clamp(0.1, 200.0);
    let base = base_mm.clamp(0.2, 200.0);
    let verts = n + 1;
    let inv_n = 1.0 / n as f32;

    // 1. Precompute exact shared top-grid vertex coordinates so adjacent faces share identical f32 bits.
    let mut top = Vec::with_capacity(verts * verts);
    for j in 0..verts {
        let v = j as f32 * inv_n;
        let y = v * size;
        for i in 0..verts {
            let u = i as f32 * inv_n;
            let x = u * size;
            let h = maps.height.sample_bilinear(u, v).clamp(0.0, 1.0);
            top.push([x, y, base + h * disp]);
        }
    }

    // 2. CCW perimeter loop (viewed from +Z) of length 4*n matching exact directed top boundary edges.
    let perim_len = 4 * n;
    let mut perim_top = Vec::with_capacity(perim_len);
    perim_top.extend_from_slice(&top[..n]); // j = 0, i: 0 -> n-1
    for j in 0..n {
        perim_top.push(top[j * verts + n]); // i = n, j: 0 -> n-1
    }
    for step in 0..n {
        let i = n - step;
        perim_top.push(top[n * verts + i]); // j = n, i: n -> 1
    }
    for step in 0..n {
        let j = n - step;
        perim_top.push(top[j * verts]); // i = 0, j: n -> 1
    }
    let perim_bot: Vec<[f32; 3]> = perim_top.iter().map(|&p| [p[0], p[1], 0.0]).collect();
    let bot_center = [size * 0.5, size * 0.5, 0.0];

    let tri_count = (2 * n * n + 12 * n) as u32;
    let mut out = Vec::with_capacity(84 + 50 * tri_count as usize);

    // 80-byte binary STL header
    let mut header = [0u8; 80];
    let tag = b"Rugor Binary STL Watertight Relief Solid (mm, Z-up)";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&tri_count.to_le_bytes());

    // A. Top relief surface (2*n^2 triangles, outward +Z)
    for j in 0..n {
        for i in 0..n {
            let p00 = top[j * verts + i];
            let p10 = top[j * verts + (i + 1)];
            let p01 = top[(j + 1) * verts + i];
            let p11 = top[(j + 1) * verts + (i + 1)];
            write_tri(&mut out, p00, p10, p11);
            write_tri(&mut out, p00, p11, p01);
        }
    }

    // B. Four closed skirt side walls (8*n triangles, outward normals)
    for k in 0..perim_len {
        let kn = (k + 1) % perim_len;
        let t0 = perim_top[k];
        let t1 = perim_top[kn];
        let b0 = perim_bot[k];
        let b1 = perim_bot[kn];
        write_tri(&mut out, t1, t0, b0);
        write_tri(&mut out, t1, b0, b1);
    }

    // C. Flat bottom cap fan (4*n triangles, outward -Z)
    for k in 0..perim_len {
        let kn = (k + 1) % perim_len;
        write_tri(&mut out, bot_center, perim_bot[kn], perim_bot[k]);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, NormalFormat, ScalarBuf};
    use std::collections::BTreeMap;

    fn make_maps(height: ScalarBuf) -> PbrMaps {
        let (w, h) = (height.width, height.height);
        PbrMaps {
            name: "stl_test".to_string(),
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
        }
    }

    fn verify_closed_manifold_stl(bytes: &[u8]) -> (usize, usize, usize, f64) {
        assert!(bytes.len() >= 84);
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        assert_eq!(bytes.len(), 84 + 50 * tri_count);

        let mut vert_ids: BTreeMap<[u32; 3], usize> = BTreeMap::new();
        let mut directed_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut signed_vol6 = 0.0f64;

        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        for t in 0..tri_count {
            let base = 84 + t * 50;
            let n = [read_f32(base), read_f32(base + 4), read_f32(base + 8)];
            let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((nlen - 1.0).abs() < 1e-4, "non-unit STL normal: {nlen}");

            let mut pts = [[0.0f32; 3]; 3];
            let mut ids = [0usize; 3];
            for k in 0..3 {
                let po = base + 12 + k * 12;
                let p = [read_f32(po), read_f32(po + 4), read_f32(po + 8)];
                pts[k] = p;
                let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                let next_id = vert_ids.len();
                ids[k] = *vert_ids.entry(key).or_insert(next_id);
            }
            for &(u, v) in &[(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                assert_ne!(u, v, "degenerate zero-length edge");
                *directed_edges.entry((u, v)).or_insert(0) += 1;
            }
            let a = [pts[0][0] as f64, pts[0][1] as f64, pts[0][2] as f64];
            let b = [pts[1][0] as f64, pts[1][1] as f64, pts[1][2] as f64];
            let c = [pts[2][0] as f64, pts[2][1] as f64, pts[2][2] as f64];
            let cx = b[1] * c[2] - b[2] * c[1];
            let cy = b[2] * c[0] - b[0] * c[2];
            let cz = b[0] * c[1] - b[1] * c[0];
            signed_vol6 += a[0] * cx + a[1] * cy + a[2] * cz;
        }

        // Strict 2-manifold check: every directed edge occurs once and has exact 1 reversed twin.
        for (&(u, v), &cnt) in &directed_edges {
            assert_eq!(cnt, 1, "non-manifold duplicate directed edge ({u}, {v})");
            assert_eq!(
                directed_edges.get(&(v, u)).copied(),
                Some(1),
                "open boundary edge ({u}, {v}) missing twin"
            );
        }

        let v_cnt = vert_ids.len();
        let e_cnt = directed_edges.len() / 2;
        let f_cnt = tri_count;
        assert_eq!(
            v_cnt as isize - e_cnt as isize + f_cnt as isize,
            2,
            "Euler characteristic must be 2 (V={v_cnt}, E={e_cnt}, F={f_cnt})"
        );
        let vol = signed_vol6 / 6.0;
        assert!(vol > 0.0, "signed volume must be strictly positive, got {vol}");
        (v_cnt, e_cnt, f_cnt, vol)
    }

    #[test]
    fn test_displaced_stl_watertight_manifold_euler_2_and_positive_volume() {
        let mut h = ScalarBuf::new(32, 32, 0.0);
        for y in 0..32u32 {
            let v = y as f32 / 32.0;
            for x in 0..32u32 {
                let u = x as f32 / 32.0;
                h.data[(y * 32 + x) as usize] =
                    0.5 + 0.5 * (u * std::f32::consts::TAU).sin() * (v * std::f32::consts::TAU).cos();
            }
        }
        let maps = make_maps(h);
        let n = 24usize;
        let bytes = export_displaced_stl(&maps, n as u32, 50.0, 3.0, 2.0);
        let (v, e, f, vol) = verify_closed_manifold_stl(&bytes);
        assert_eq!(v, n * n + 6 * n + 2);
        assert_eq!(f, 2 * n * n + 12 * n);
        assert_eq!(e, 3 * n * n + 18 * n);
        // Expected mean height = 0.5 -> total mean thickness = 2.0 + 1.5 = 3.5 mm -> vol ~ 50*50*3.5 = 8750 mm^3
        assert!((vol - 8750.0).abs() < 120.0, "unexpected relief volume: {vol:.2} mm^3");
    }

    #[test]
    fn test_displaced_stl_exact_flat_slab_analytic_volume() {
        let maps = make_maps(ScalarBuf::new(16, 16, 0.5));
        let bytes = export_displaced_stl(&maps, 12, 40.0, 4.0, 2.0);
        let (_, _, _, vol) = verify_closed_manifold_stl(&bytes);
        // Exact analytic volume: 40 * 40 * (2.0 + 0.5 * 4.0) = 6400.0 mm^3
        assert!((vol - 6400.0).abs() < 1e-2, "analytic slab volume mismatch: {vol:.4}");
    }
}
