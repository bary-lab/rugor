//! Seamless periodic procedural noise generators:
//! - Periodic 2D Gradient Perlin
//! - 4D Torus-Mapped Seamless Gradient/Simplex Noise (C-infinity periodic on [0,1)^2)
//! - Multi-Octave Seamless FBM (perlin, simplex, ridged, billow, domain warp)
//! - Periodic Worley / Voronoi (f1, f2, f2_f1/cracks, cell_id, smooth_f1; euclidean/manhattan/chebyshev)

use crate::image::{ColorBuf, ScalarBuf};
use std::f32::consts::{SQRT_2, TAU};

#[inline(always)]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
pub fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393);
    h = h.wrapping_add((y as u32).wrapping_mul(668_265_263));
    h ^= seed.wrapping_mul(1_442_695_041);
    hash_u32(h)
}

#[inline(always)]
pub fn hash4(x: i32, y: i32, z: i32, w: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393);
    h = h.wrapping_add((y as u32).wrapping_mul(668_265_263));
    h = h.wrapping_add((z as u32).wrapping_mul(2_147_483_647));
    h = h.wrapping_add((w as u32).wrapping_mul(1_274_126_177));
    h ^= seed.wrapping_mul(1_442_695_041);
    hash_u32(h)
}

#[inline(always)]
pub fn hash_f32(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Exact periodic 2D gradient Perlin noise in [0, 1].
#[inline]
pub fn perlin_periodic_2d(u: f32, v: f32, period_x: i32, period_y: i32, seed: u32) -> f32 {
    let px = period_x.max(1);
    let py = period_y.max(1);
    let x = u.rem_euclid(1.0) * px as f32;
    let y = v.rem_euclid(1.0) * py as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let ux = fade(fx);
    let uy = fade(fy);

    let gx0 = x0.rem_euclid(px);
    let gy0 = y0.rem_euclid(py);
    let gx1 = (gx0 + 1) % px;
    let gy1 = (gy0 + 1) % py;

    #[inline(always)]
    fn grad2(h: u32, dx: f32, dy: f32) -> f32 {
        match h & 7 {
            0 => dx + dy,
            1 => -dx + dy,
            2 => dx - dy,
            3 => -dx - dy,
            4 => dx * SQRT_2,
            5 => -dx * SQRT_2,
            6 => dy * SQRT_2,
            _ => -dy * SQRT_2,
        }
    }

    let n00 = grad2(hash2(gx0, gy0, seed), fx, fy);
    let n10 = grad2(hash2(gx1, gy0, seed), fx - 1.0, fy);
    let n01 = grad2(hash2(gx0, gy1, seed), fx, fy - 1.0);
    let n11 = grad2(hash2(gx1, gy1, seed), fx - 1.0, fy - 1.0);

    let nx0 = lerp(n00, n10, ux);
    let nx1 = lerp(n01, n11, ux);
    (lerp(nx0, nx1, uy) * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// 4D Simplex noise (Gustavson's 4D simplex lattice) mapped from 2D UV via a flat 4D torus:
/// (u, v) -> R * (cos(2*pi*u), sin(2*pi*u), cos(2*pi*v), sin(2*pi*v))
/// Guarantees exact C-infinity 4-way seamless periodicity at ANY continuous scale!
#[inline]
pub fn simplex_4d(x: f32, y: f32, z: f32, w: f32, seed: u32) -> f32 {
    const F4: f32 = 0.309_017; // (sqrt(5) - 1) / 4
    const G4: f32 = 0.138_196_6; // (5 - sqrt(5)) / 20

    let s = (x + y + z + w) * F4;
    let i = (x + s).floor() as i32;
    let j = (y + s).floor() as i32;
    let k = (z + s).floor() as i32;
    let l = (w + s).floor() as i32;

    let t = (i + j + k + l) as f32 * G4;
    let x0 = x - (i as f32 - t);
    let y0 = y - (j as f32 - t);
    let z0 = z - (k as f32 - t);
    let w0 = w - (l as f32 - t);

    // Rank coordinates to determine which of the 24 4D simplices we occupy
    let mut rx = 0i32;
    let mut ry = 0i32;
    let mut rz = 0i32;
    let mut rw = 0i32;
    if x0 > y0 { rx += 1; } else { ry += 1; }
    if x0 > z0 { rx += 1; } else { rz += 1; }
    if x0 > w0 { rx += 1; } else { rw += 1; }
    if y0 > z0 { ry += 1; } else { rz += 1; }
    if y0 > w0 { ry += 1; } else { rw += 1; }
    if z0 > w0 { rz += 1; } else { rw += 1; }

    let i1 = i32::from(rx >= 3);
    let j1 = i32::from(ry >= 3);
    let k1 = i32::from(rz >= 3);
    let l1 = i32::from(rw >= 3);

    let i2 = i32::from(rx >= 2);
    let j2 = i32::from(ry >= 2);
    let k2 = i32::from(rz >= 2);
    let l2 = i32::from(rw >= 2);

    let i3 = i32::from(rx >= 1);
    let j3 = i32::from(ry >= 1);
    let k3 = i32::from(rz >= 1);
    let l3 = i32::from(rw >= 1);

    let x1 = x0 - i1 as f32 + G4;
    let y1 = y0 - j1 as f32 + G4;
    let z1 = z0 - k1 as f32 + G4;
    let w1 = w0 - l1 as f32 + G4;

    let x2 = x0 - i2 as f32 + 2.0 * G4;
    let y2 = y0 - j2 as f32 + 2.0 * G4;
    let z2 = z0 - k2 as f32 + 2.0 * G4;
    let w2 = w0 - l2 as f32 + 2.0 * G4;

    let x3 = x0 - i3 as f32 + 3.0 * G4;
    let y3 = y0 - j3 as f32 + 3.0 * G4;
    let z3 = z0 - k3 as f32 + 3.0 * G4;
    let w3 = w0 - l3 as f32 + 3.0 * G4;

    let x4 = x0 - 1.0 + 4.0 * G4;
    let y4 = y0 - 1.0 + 4.0 * G4;
    let z4 = z0 - 1.0 + 4.0 * G4;
    let w4 = w0 - 1.0 + 4.0 * G4;

    #[inline(always)]
    fn grad4(h: u32, x: f32, y: f32, z: f32, w: f32) -> f32 {
        // 32 standard 4D simplex gradients (permutations of (+-1, +-1, +-1, 0))
        let idx = h & 31;
        let s0 = if (idx & 1) == 0 { 1.0 } else { -1.0 };
        let s1 = if (idx & 2) == 0 { 1.0 } else { -1.0 };
        let s2 = if (idx & 4) == 0 { 1.0 } else { -1.0 };
        match (idx >> 3) & 3 {
            0 => s0 * x + s1 * y + s2 * z,
            1 => s0 * x + s1 * y + s2 * w,
            2 => s0 * x + s1 * z + s2 * w,
            _ => s0 * y + s1 * z + s2 * w,
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn contrib(cx: i32, cy: i32, cz: i32, cw: i32, dx: f32, dy: f32, dz: f32, dw: f32, seed: u32) -> f32 {
        let t = 0.6 - dx * dx - dy * dy - dz * dz - dw * dw;
        if t <= 0.0 {
            0.0
        } else {
            let t2 = t * t;
            t2 * t2 * grad4(hash4(cx, cy, cz, cw, seed), dx, dy, dz, dw)
        }
    }

    let n0 = contrib(i, j, k, l, x0, y0, z0, w0, seed);
    let n1 = contrib(i + i1, j + j1, k + k1, l + l1, x1, y1, z1, w1, seed);
    let n2 = contrib(i + i2, j + j2, k + k2, l + l2, x2, y2, z2, w2, seed);
    let n3 = contrib(i + i3, j + j3, k + k3, l + l3, x3, y3, z3, w3, seed);
    let n4 = contrib(i + 1, j + 1, k + 1, l + 1, x4, y4, z4, w4, seed);

    // Scale into [0, 1]
    (27.0 * (n0 + n1 + n2 + n3 + n4) * 0.5 + 0.5).clamp(0.0, 1.0)
}

#[inline]
pub fn torus_simplex_2d(u: f32, v: f32, scale: f32, seed: u32) -> f32 {
    let r = scale.max(0.25) / TAU;
    let au = u.rem_euclid(1.0) * TAU;
    let av = v.rem_euclid(1.0) * TAU;
    simplex_4d(au.cos() * r, au.sin() * r, av.cos() * r, av.sin() * r, seed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FbmMode {
    Perlin,
    Simplex,
    Ridged,
    Billow,
}

impl FbmMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "perlin" => FbmMode::Perlin,
            "ridged" => FbmMode::Ridged,
            "billow" => FbmMode::Billow,
            _ => FbmMode::Simplex,
        }
    }
}

/// Seamless multi-octave FBM (4D torus simplex or periodic Perlin) with optional domain warp.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_fbm(
    u: f32,
    v: f32,
    mode: FbmMode,
    scale: f32,
    octaves: u32,
    lacunarity: f32,
    gain: f32,
    warp: f32,
    seed: u32,
) -> f32 {
    let octs = octaves.clamp(1, 10);
    let mut su = u;
    let mut sv = v;
    if warp.abs() > 1e-5 {
        let wx = torus_simplex_2d(u, v, scale * 0.5, seed.wrapping_add(911)) - 0.5;
        let wy = torus_simplex_2d(u + 0.37, v + 0.61, scale * 0.5, seed.wrapping_add(1733)) - 0.5;
        su += wx * warp;
        sv += wy * warp;
    }

    let mut sum = 0.0f32;
    let mut amp = 1.0f32;
    let mut norm = 0.0f32;
    let mut freq = scale.max(1.0);
    let lac = lacunarity.clamp(1.2, 4.0);
    let g = gain.clamp(0.1, 0.9);

    for o in 0..octs {
        let o_seed = seed.wrapping_add(o.wrapping_mul(1013));
        let raw = match mode {
            FbmMode::Perlin => {
                let p = freq.round().max(1.0) as i32;
                perlin_periodic_2d(su, sv, p, p, o_seed)
            }
            FbmMode::Simplex => torus_simplex_2d(su, sv, freq, o_seed),
            FbmMode::Ridged => {
                let n = torus_simplex_2d(su, sv, freq, o_seed);
                let r = 1.0 - (2.0 * n - 1.0).abs();
                r * r
            }
            FbmMode::Billow => {
                let n = torus_simplex_2d(su, sv, freq, o_seed);
                (2.0 * n - 1.0).abs()
            }
        };
        sum += raw * amp;
        norm += amp;
        amp *= g;
        freq *= if mode == FbmMode::Perlin {
            lac.round().max(2.0)
        } else {
            lac
        };
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoronoiMode {
    F1,
    F2,
    F2MinusF1,
    CellId,
    SmoothF1,
}

impl VoronoiMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "f2" => VoronoiMode::F2,
            "f2_f1" | "cracks" | "edge" | "distance_to_edge" => VoronoiMode::F2MinusF1,
            "cell_id" | "id" | "cells" => VoronoiMode::CellId,
            "smooth_f1" | "smooth" => VoronoiMode::SmoothF1,
            _ => VoronoiMode::F1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistMetric {
    Euclidean,
    Manhattan,
    Chebyshev,
}

impl DistMetric {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "manhattan" | "l1" => DistMetric::Manhattan,
            "chebyshev" | "linf" => DistMetric::Chebyshev,
            _ => DistMetric::Euclidean,
        }
    }
}

/// Strictly periodic Worley/Voronoi on wrapped (sx x sy) cell lattice.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_voronoi(
    u: f32,
    v: f32,
    sx: i32,
    sy: i32,
    jitter: f32,
    mode: VoronoiMode,
    metric: DistMetric,
    seed: u32,
) -> f32 {
    let px = sx.max(1);
    let py = sy.max(1);
    let jit = jitter.clamp(0.0, 1.0);
    let x = u.rem_euclid(1.0) * px as f32;
    let y = v.rem_euclid(1.0) * py as f32;
    let cx = x.floor() as i32;
    let cy = y.floor() as i32;
    let fx = x - cx as f32;
    let fy = y - cy as f32;

    let mut d1 = 1e9f32;
    let mut d2 = 1e9f32;
    let mut best_id = 0.0f32;
    let mut smooth_acc = 0.0f32;
    let smooth_k = 14.0f32;

    for oy in -1..=1 {
        for ox in -1..=1 {
            let nx = (cx + ox).rem_euclid(px);
            let ny = (cy + oy).rem_euclid(py);
            let h = hash2(nx, ny, seed);
            let h2 = hash_u32(h.wrapping_add(0x9e37_79b9));
            let rx = 0.5 + (hash_f32(h) - 0.5) * jit;
            let ry = 0.5 + (hash_f32(h2) - 0.5) * jit;
            let dx = ox as f32 + rx - fx;
            let dy = oy as f32 + ry - fy;
            let dist = match metric {
                DistMetric::Euclidean => (dx * dx + dy * dy).sqrt(),
                DistMetric::Manhattan => dx.abs() + dy.abs(),
                DistMetric::Chebyshev => dx.abs().max(dy.abs()),
            };
            if mode == VoronoiMode::SmoothF1 {
                smooth_acc += (-smooth_k * dist).exp();
            }
            if dist < d1 {
                d2 = d1;
                d1 = dist;
                best_id = hash_f32(hash_u32(h ^ 0x517c_c1b7));
            } else if dist < d2 {
                d2 = dist;
            }
        }
    }

    match mode {
        VoronoiMode::F1 => d1.clamp(0.0, 1.0),
        VoronoiMode::F2 => (d2 * 0.7).clamp(0.0, 1.0),
        VoronoiMode::F2MinusF1 => (d2 - d1).clamp(0.0, 1.0),
        VoronoiMode::CellId => best_id,
        VoronoiMode::SmoothF1 => (-(smooth_acc.max(1e-12).ln()) / smooth_k).clamp(0.0, 1.0),
    }
}

/// Shared parallel row dispatcher compiled once per pixel type (`f32`, `[f32; 4]`),
/// keeping monomorphized inner row loops while eliminating ~60x duplicated `std::thread::scope`
/// codegen across CPU generators and filters.
#[inline(never)]
pub fn dispatch_parallel_rows<T: Send>(
    width: usize,
    height: usize,
    data: &mut [T],
    fill_row: &(dyn Fn(u32, &mut [T]) + Sync),
) {
    if width == 0 || height == 0 {
        return;
    }
    #[cfg(target_arch = "wasm32")]
    {
        for y in 0..height {
            fill_row(y as u32, &mut data[y * width..(y + 1) * width]);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(height);
        let rows_per_chunk = height.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_idx, slice) in data.chunks_mut(rows_per_chunk * width).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    let rows = slice.len() / width;
                    for local_y in 0..rows {
                        let y = (y_start + local_y) as u32;
                        fill_row(y, &mut slice[local_y * width..(local_y + 1) * width]);
                    }
                });
            }
        });
    }
}

#[inline(never)]
pub(crate) fn alloc_dispatch_scalar(
    width: u32,
    height: u32,
    fill_row: &(dyn Fn(u32, &mut [f32]) + Sync),
) -> ScalarBuf {
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![0.0f32; w * h];
    dispatch_parallel_rows(w, h, &mut data, fill_row);
    ScalarBuf {
        width,
        height,
        data,
    }
}

#[inline(never)]
pub(crate) fn alloc_dispatch_color(
    width: u32,
    height: u32,
    fill_row: &(dyn Fn(u32, &mut [[f32; 4]]) + Sync),
) -> ColorBuf {
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![[0.0f32; 4]; w * h];
    dispatch_parallel_rows(w, h, &mut data, fill_row);
    ColorBuf {
        width,
        height,
        data,
    }
}

pub fn run_parallel_scalar<F>(width: u32, height: u32, f: F) -> ScalarBuf
where
    F: Fn(u32, u32, f32, f32) -> f32 + Sync,
{
    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;
    alloc_dispatch_scalar(width, height, &|y, row| {
        let v = (y as f32 + 0.5) * inv_h;
        for (x_idx, dst) in row.iter_mut().enumerate() {
            let u = (x_idx as f32 + 0.5) * inv_w;
            *dst = f(x_idx as u32, y, u, v);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_perlin_periodic_bounds_and_determinism() {
        for i in 0..32 {
            let t = i as f32 / 32.0;
            let a = perlin_periodic_2d(0.0, t, 6, 6, 42);
            let b = perlin_periodic_2d(1.0, t, 6, 6, 42);
            assert!((a - b).abs() < 1e-6, "perlin not periodic in u: {a} vs {b}");
            let c = perlin_periodic_2d(t, 0.0, 6, 6, 42);
            let d = perlin_periodic_2d(t, 1.0, 6, 6, 42);
            assert!((c - d).abs() < 1e-6, "perlin not periodic in v: {c} vs {d}");
            assert!(a.is_finite() && (0.0..=1.0).contains(&a));
        }
        assert_eq!(
            perlin_periodic_2d(0.37, 0.71, 5, 7, 99),
            perlin_periodic_2d(0.37, 0.71, 5, 7, 99)
        );
    }

    #[test]
    fn test_torus_simplex_exact_c_inf_periodicity() {
        // Any non-integer continuous scale must still be exactly periodic on [0, 1)^2!
        for scale in [1.5f32, 3.7, 11.3] {
            for i in 0..24 {
                let t = i as f32 / 24.0;
                let u0 = torus_simplex_2d(0.0, t, scale, 13);
                let u1 = torus_simplex_2d(1.0, t, scale, 13);
                let v0 = torus_simplex_2d(t, 0.0, scale, 13);
                let v1 = torus_simplex_2d(t, 1.0, scale, 13);
                assert!((u0 - u1).abs() < 1e-5, "u seam mismatch at scale={scale}");
                assert!((v0 - v1).abs() < 1e-5, "v seam mismatch at scale={scale}");
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            }
        }
    }

    #[test]
    fn test_fbm_all_modes_finite_periodic_and_warped() {
        for mode in [FbmMode::Perlin, FbmMode::Simplex, FbmMode::Ridged, FbmMode::Billow] {
            let mut min_v = 1.0f32;
            let mut max_v = 0.0f32;
            for i in 0..16 {
                let u = i as f32 / 16.0;
                let v = (i * 5 % 16) as f32 / 16.0;
                let a = eval_fbm(u, v, mode, 5.0, 4, 2.0, 0.5, 0.06, 7);
                let b = eval_fbm(u + 1.0, v + 1.0, mode, 5.0, 4, 2.0, 0.5, 0.06, 7);
                assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                assert!((a - b).abs() < 1e-4, "fbm {mode:?} failed periodic wrap");
                min_v = min_v.min(a);
                max_v = max_v.max(a);
            }
            assert!(max_v > min_v, "fbm {mode:?} produced constant output");
        }
    }

    #[test]
    fn test_voronoi_all_modes_and_metrics_periodic() {
        for mode in [
            VoronoiMode::F1,
            VoronoiMode::F2,
            VoronoiMode::F2MinusF1,
            VoronoiMode::CellId,
            VoronoiMode::SmoothF1,
        ] {
            for metric in [DistMetric::Euclidean, DistMetric::Manhattan, DistMetric::Chebyshev] {
                for i in 0..12 {
                    let t = i as f32 / 12.0;
                    let a = eval_voronoi(0.0, t, 5, 7, 0.85, mode, metric, 21);
                    let b = eval_voronoi(1.0, t, 5, 7, 0.85, mode, metric, 21);
                    assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                    assert!((a - b).abs() < 1e-5, "voronoi {mode:?}/{metric:?} non-periodic");
                }
            }
        }
    }

    #[test]
    fn test_run_parallel_scalar_non_square_dims() {
        let buf = run_parallel_scalar(64, 32, |_, _, u, v| (u + v) * 0.5);
        assert_eq!(buf.width, 64);
        assert_eq!(buf.height, 32);
        assert_eq!(buf.data.len(), 64 * 32);
        assert!(buf.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}
