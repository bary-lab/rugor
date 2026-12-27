//! Substance-grade periodic filters, physical erosion, PBR derivations, and compositors:
//! - Directional Warp
//! - Slope Blur (min/max/blur — rock/concrete/brick edge weathering!)
//! - Histogram Scan / Histogram Range / Levels / Cubic Hermite Curve
//! - Multi-Directional Bevel (Exact O(N) periodic 2D Euclidean Distance Transform!)
//! - Separable Periodic Gaussian Blur
//! - Height-to-Normal (Exact Sobel / Scharr, OpenGL +Y / DirectX -Y, unit-length!)
//! - Height-to-AO (Multi-directional Horizon-Based AO with exponential step marching!)
//! - Curvature (Multi-scale Laplacian / edge-wear / cavity mask!)
//! - Physical Weathering Masks (Moss, Rust, Water/Puddle, Dust)
//! - Blend (10 modes including Substance Height Blend!)
//! - Color Ramp (multi-stop linear RGB with HSV micro-shift)
//! - Transform, Invert, Math, PBR Clamp, Normal Normalize, Seam Fix

use crate::cpu::noise::{eval_fbm, FbmMode};
use crate::image::{ColorBuf, NodeBuf, NormalFormat, ScalarBuf};
use std::f32::consts::TAU;

fn parallel_rows_scalar<F>(width: u32, height: u32, f: F) -> ScalarBuf
where
    F: Fn(u32, u32) -> f32 + Sync,
{
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![0.0f32; w * h];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(h.max(1));
    let chunk_rows = h.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, slice) in data.chunks_mut(chunk_rows * w).enumerate() {
            let y0 = ci * chunk_rows;
            let f_ref = &f;
            s.spawn(move || {
                let rows = slice.len() / w;
                for ly in 0..rows {
                    let y = (y0 + ly) as u32;
                    let row = &mut slice[ly * w..(ly + 1) * w];
                    for x in 0..width {
                        row[x as usize] = f_ref(x, y);
                    }
                }
            });
        }
    });
    ScalarBuf {
        width,
        height,
        data,
    }
}

fn parallel_rows_color<F>(width: u32, height: u32, f: F) -> ColorBuf
where
    F: Fn(u32, u32) -> [f32; 4] + Sync,
{
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![[0.0f32; 4]; w * h];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(h.max(1));
    let chunk_rows = h.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, slice) in data.chunks_mut(chunk_rows * w).enumerate() {
            let y0 = ci * chunk_rows;
            let f_ref = &f;
            s.spawn(move || {
                let rows = slice.len() / w;
                for ly in 0..rows {
                    let y = (y0 + ly) as u32;
                    let row = &mut slice[ly * w..(ly + 1) * w];
                    for x in 0..width {
                        row[x as usize] = f_ref(x, y);
                    }
                }
            });
        }
    });
    ColorBuf {
        width,
        height,
        data,
    }
}

/// Directional Warp: warps `src` along vector `angle_deg` scaled by `warp_map`.
pub fn dir_warp(src: &NodeBuf, warp_map: &ScalarBuf, intensity: f32, angle_deg: f32) -> NodeBuf {
    let rad = angle_deg.to_radians();
    let dx = rad.cos() * intensity;
    let dy = rad.sin() * intensity;
    let w = warp_map.width;
    let h = warp_map.height;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
            let m = warp_map.data[(y * w + x) as usize] - 0.5;
            let u = (x as f32 + 0.5) * inv_w + dx * m;
            let v = (y as f32 + 0.5) * inv_h + dy * m;
            s.sample_bilinear(u, v)
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
            let m = warp_map.data[(y * w + x) as usize] - 0.5;
            let u = (x as f32 + 0.5) * inv_w + dx * m;
            let v = (y as f32 + 0.5) * inv_h + dy * m;
            c.sample_bilinear(u, v)
        })),
    }
}

/// Slope Blur: Substance's signature edge-chipping & rock-erosion filter.
/// Marches `samples` steps along the gradient of `slope` map and aggregates with `min`, `max`, or `blur`.
pub fn slope_blur(
    src: &ScalarBuf,
    slope: &ScalarBuf,
    intensity: f32,
    samples: u32,
    mode: &str,
) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let steps = samples.clamp(2, 32);
    let step_scale = intensity / steps as f32;
    let mode_code: u8 = match mode.to_ascii_lowercase().as_str() {
        "max" => 1,
        "blur" | "avg" => 2,
        _ => 0, // min (sharp rocky erosion / brick chipping)
    };

    parallel_rows_scalar(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let mut cur_u = (x as f32 + 0.5) * inv_w;
        let mut cur_v = (y as f32 + 0.5) * inv_h;
        let mut acc = src.get_wrap(xi, yi);
        let w_f = w as f32;
        let h_f = h as f32;
        for _ in 0..steps {
            let sx = (cur_u.rem_euclid(1.0) * w_f).floor() as i32;
            let sy = (cur_v.rem_euclid(1.0) * h_f).floor() as i32;
            let gx = slope.get_wrap(sx + 1, sy) - slope.get_wrap(sx - 1, sy);
            let gy = slope.get_wrap(sx, sy + 1) - slope.get_wrap(sx, sy - 1);
            cur_u += gx * step_scale * 10.0;
            cur_v += gy * step_scale * 10.0;
            let s_val = src.sample_bilinear(cur_u, cur_v);
            match mode_code {
                0 => {
                    if s_val < acc {
                        acc = s_val;
                    }
                }
                1 => {
                    if s_val > acc {
                        acc = s_val;
                    }
                }
                _ => {
                    acc += s_val;
                }
            }
        }
        if mode_code == 2 {
            (acc / (steps as f32 + 1.0)).clamp(0.0, 1.0)
        } else {
            acc.clamp(0.0, 1.0)
        }
    })
}

pub fn histogram_scan(src: &ScalarBuf, position: f32, contrast: f32, invert: bool) -> ScalarBuf {
    let pos = position.clamp(0.0, 1.0);
    let con = contrast.clamp(0.0, 0.999);
    let half_w = (1.0 - con).max(0.001) * 0.5;
    let lo = pos - half_w;
    let hi = pos + half_w;
    let inv_span = 1.0 / (hi - lo).max(1e-5);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let mut x = ((v - lo) * inv_span).clamp(0.0, 1.0);
            if invert {
                x = 1.0 - x;
            }
            x
        })
        .collect();
    ScalarBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

pub fn histogram_range(src: &ScalarBuf, range: f32, position: f32) -> ScalarBuf {
    let r = range.clamp(0.0, 1.0);
    let p = position.clamp(0.0, 1.0);
    let lo = (p - r * 0.5).clamp(0.0, 1.0);
    let hi = (p + r * 0.5).clamp(0.0, 1.0);
    let data = src
        .data
        .iter()
        .map(|&v| (lo + v.clamp(0.0, 1.0) * (hi - lo)).clamp(0.0, 1.0))
        .collect();
    ScalarBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

pub fn levels(
    src: &ScalarBuf,
    in_low: f32,
    in_high: f32,
    gamma: f32,
    out_low: f32,
    out_high: f32,
) -> ScalarBuf {
    let inv_in = 1.0 / (in_high - in_low).max(1e-5);
    let inv_g = 1.0 / gamma.clamp(0.05, 10.0);
    let data = src
        .data
        .iter()
        .map(|&v| {
            let t = ((v - in_low) * inv_in).clamp(0.0, 1.0).powf(inv_g);
            (out_low + t * (out_high - out_low)).clamp(0.0, 1.0)
        })
        .collect();
    ScalarBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

/// Piecewise monotonic cubic Hermite curve remapper using a 1024-entry LUT.
pub fn curve(src: &ScalarBuf, mut points: Vec<(f32, f32)>) -> ScalarBuf {
    if points.is_empty() {
        return src.clone();
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    if points.first().unwrap().0 > 0.0 {
        points.insert(0, (0.0, points[0].1));
    }
    if points.last().unwrap().0 < 1.0 {
        points.push((1.0, points.last().unwrap().1));
    }

    // Build 1025-sample LUT with Fritsch-Carlson / Catmull-Rom smooth interpolation
    let mut lut = [0.0f32; 1025];
    let n = points.len();
    for (idx, slot) in lut.iter_mut().enumerate() {
        let x = idx as f32 / 1024.0;
        let mut seg = 0usize;
        while seg + 1 < n && points[seg + 1].0 < x {
            seg += 1;
        }
        if seg + 1 >= n {
            *slot = points[n - 1].1.clamp(0.0, 1.0);
            continue;
        }
        let (x0, y0) = points[seg];
        let (x1, y1) = points[seg + 1];
        let h = (x1 - x0).max(1e-6);
        let t = ((x - x0) / h).clamp(0.0, 1.0);
        let m0 = if seg == 0 {
            (y1 - y0) / h
        } else {
            (y1 - points[seg - 1].1) / (x1 - points[seg - 1].0).max(1e-6)
        };
        let m1 = if seg + 2 >= n {
            (y1 - y0) / h
        } else {
            (points[seg + 2].1 - y0) / (points[seg + 2].0 - x0).max(1e-6)
        };
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        *slot = (h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1).clamp(0.0, 1.0);
    }

    let data = src
        .data
        .iter()
        .map(|&v| {
            let f = v.clamp(0.0, 1.0) * 1024.0;
            let i = (f as usize).min(1023);
            let frac = f - i as f32;
            lut[i] + (lut[i + 1] - lut[i]) * frac
        })
        .collect();
    ScalarBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

/// Exact periodic 1D squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
/// via tripled periodic buffer -> exact O(N) wrap-around Euclidean distance!
fn edt_1d_periodic(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    let m = n * 3;
    let mut v = vec![0i32; m];
    let mut z = vec![0.0f32; m + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    #[inline(always)]
    fn f_at(f: &[f32], q: usize, n: usize) -> f32 {
        f[q % n]
    }

    for q in 1..m {
        let fq = f_at(f, q, n);
        let qf = q as f32;
        loop {
            let vk = v[k] as usize;
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f_at(f, vk, n) + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q as i32;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q as i32;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut kk = 0usize;
    for q in n..(2 * n) {
        let qf = q as f32;
        while z[kk + 1] < qf {
            kk += 1;
        }
        let vk = v[kk] as usize;
        let dq = qf - vk as f32;
        out[q - n] = dq * dq + f_at(f, vk, n);
    }
}

/// Multi-Directional Bevel: computes exact omnidirectional periodic 2D Euclidean Distance Field
/// inside foreground (> 0.5) to create smooth linear/round/stepped bevels, with optional smoothing!
pub fn bevel(src: &ScalarBuf, distance: f32, smoothness: f32, profile: &str) -> ScalarBuf {
    let w = src.width as usize;
    let h = src.height as usize;
    let inf = 1e12f32;
    let mut g = vec![0.0f32; w * h];

    // Pass 1: Horizontal 1D periodic EDT per row
    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let mut row_in = vec![0.0f32; w];
        for (x, slot) in row_in.iter_mut().enumerate() {
            *slot = if src.data[y * w + x] > 0.5 { inf } else { 0.0 };
        }
        edt_1d_periodic(&row_in, &mut horiz[y * w..(y + 1) * w]);
    }

    // Pass 2: Vertical 1D periodic EDT per column
    let mut col_in = vec![0.0f32; h];
    let mut col_out = vec![0.0f32; h];
    for x in 0..w {
        for (y, slot) in col_in.iter_mut().enumerate() {
            *slot = horiz[y * w + x];
        }
        edt_1d_periodic(&col_in, &mut col_out);
        for (y, &dist2) in col_out.iter().enumerate() {
            g[y * w + x] = dist2.sqrt();
        }
    }

    let max_d = (distance.clamp(0.002, 0.25) * (w.max(h) as f32)).max(1.0);
    let prof_code = match profile.to_ascii_lowercase().as_str() {
        "round" | "smooth" => 1u8,
        "step" => 2u8,
        _ => 0u8,
    };

    let data: Vec<f32> = g
        .into_iter()
        .map(|d| {
            let t = (d / max_d).clamp(0.0, 1.0);
            match prof_code {
                1 => (1.0 - (1.0 - t) * (1.0 - t)).sqrt(),
                2 => (t * 4.0).floor() / 4.0,
                _ => t,
            }
        })
        .collect();

    let out = ScalarBuf {
        width: src.width,
        height: src.height,
        data,
    };
    if smoothness > 0.001 {
        gaussian_blur(&out, smoothness * 0.5)
    } else {
        out
    }
}

/// Fast periodic separable Gaussian blur (H pass + V pass).
pub fn gaussian_blur(src: &ScalarBuf, radius: f32) -> ScalarBuf {
    let w = src.width as usize;
    let h = src.height as usize;
    let sigma = (radius.clamp(0.0005, 0.1) * (w.max(h) as f32)).max(0.5);
    let r = (sigma * 2.5).ceil().min(32.0) as i32;
    let mut weights = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0f32;
    for i in -r..=r {
        let wt = (-(i * i) as f32 / (2.0 * sigma * sigma)).exp();
        weights.push(wt);
        sum += wt;
    }
    for wt in &mut weights {
        *wt /= sum;
    }

    // Horizontal pass
    let tmp = parallel_rows_scalar(src.width, src.height, |x, y| {
        let mut acc = 0.0f32;
        let row = y as usize * w;
        for (k, &wt) in weights.iter().enumerate() {
            let ox = k as i32 - r;
            let sx = (x as i32 + ox).rem_euclid(w as i32) as usize;
            acc += src.data[row + sx] * wt;
        }
        acc
    });

    // Vertical pass
    parallel_rows_scalar(src.width, src.height, |x, y| {
        let mut acc = 0.0f32;
        for (k, &wt) in weights.iter().enumerate() {
            let oy = k as i32 - r;
            let sy = (y as i32 + oy).rem_euclid(h as i32) as usize;
            acc += tmp.data[sy * w + x as usize] * wt;
        }
        acc
    })
}

/// Substance-grade periodic Edge Detect filter (`sobel`, `laplacian`, `morph` / `outline`).
/// Extracts crisp or softened edge masks from height/tile/shape maps for chipped paint, edge wear, and panel seams.
pub fn edge_detect(
    src: &ScalarBuf,
    width_frac: f32,
    strength: f32,
    roundness: f32,
    mode: &str,
) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let r = (width_frac.clamp(0.001, 0.05) * w.max(h) as f32).round().max(1.0) as i32;
    let gain = strength.clamp(0.1, 20.0);
    let rnd = roundness.clamp(0.0, 1.0);
    // Higher roundness softens contrast via gamma; lower roundness sharpens edges
    let gamma = 0.35 + rnd * 1.3;
    let mode_code: u8 = match mode.to_ascii_lowercase().as_str() {
        "laplacian" | "ridge" => 1,
        "morph" | "outline" | "morphological" => 2,
        _ => 0, // sobel
    };

    parallel_rows_scalar(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let tl = src.get_wrap(xi - r, yi - r);
        let t = src.get_wrap(xi, yi - r);
        let tr = src.get_wrap(xi + r, yi - r);
        let l = src.get_wrap(xi - r, yi);
        let c = src.get_wrap(xi, yi);
        let ri = src.get_wrap(xi + r, yi);
        let bl = src.get_wrap(xi - r, yi + r);
        let b = src.get_wrap(xi, yi + r);
        let br = src.get_wrap(xi + r, yi + r);

        let raw = match mode_code {
            1 => {
                // Absolute 8-neighbor Laplacian
                let avg = (tl + t + tr + l + ri + bl + b + br) * 0.125;
                (c - avg).abs() * 2.4 * gain
            }
            2 => {
                // Morphological gradient: dilation - erosion across 3x3 ring of radius r
                let hi = tl.max(t).max(tr).max(l).max(c).max(ri).max(bl).max(b).max(br);
                let lo = tl.min(t).min(tr).min(l).min(c).min(ri).min(bl).min(b).min(br);
                (hi - lo) * gain
            }
            _ => {
                // Periodic Sobel gradient magnitude
                let gx = (tr + 2.0 * ri + br - tl - 2.0 * l - bl) * 0.25;
                let gy = (bl + 2.0 * b + br - tl - 2.0 * t - tr) * 0.25;
                (gx * gx + gy * gy).sqrt() * gain
            }
        };

        raw.clamp(0.0, 1.0).powf(gamma).clamp(0.0, 1.0)
    })
}

/// Height-to-Normal using exact periodic Sobel or Scharr 3x3 derivative filters.
/// Supports both OpenGL (+Y up) and DirectX (-Y up). Guaranteed unit-length with nz > 0!
pub fn height_to_normal(
    src: &ScalarBuf,
    strength: f32,
    kernel: &str,
    format: NormalFormat,
) -> ColorBuf {
    let w = src.width;
    let h = src.height;
    let use_scharr = kernel.eq_ignore_ascii_case("scharr");
    // Scale derivative proportionally to resolution so perceived bump height stays resolution-independent!
    let res_scale = (w.max(h) as f32 / 1024.0).sqrt().max(0.5);
    let st = strength.clamp(0.01, 40.0) * res_scale;
    let y_sign = match format {
        NormalFormat::OpenGl => 1.0f32,
        NormalFormat::DirectX => -1.0f32,
    };

    parallel_rows_color(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let tl = src.get_wrap(xi - 1, yi - 1);
        let t = src.get_wrap(xi, yi - 1);
        let tr = src.get_wrap(xi + 1, yi - 1);
        let l = src.get_wrap(xi - 1, yi);
        let r = src.get_wrap(xi + 1, yi);
        let bl = src.get_wrap(xi - 1, yi + 1);
        let b = src.get_wrap(xi, yi + 1);
        let br = src.get_wrap(xi + 1, yi + 1);

        let (dx, dy) = if use_scharr {
            let gx = (3.0 * tr + 10.0 * r + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (1.0 / 16.0);
            let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * t - 3.0 * tr) * (1.0 / 16.0);
            (gx, gy)
        } else {
            let gx = (tr + 2.0 * r + br - tl - 2.0 * l - bl) * 0.25;
            let gy = (bl + 2.0 * b + br - tl - 2.0 * t - tr) * 0.25;
            (gx, gy)
        };

        // In texture space (u right, v down): dH/du = dx, dH/dv = dy.
        // OpenGL tangent space (+X right, +Y up, +Z out): nx = -dx*st, ny = +dy*st, nz = 1.0.
        // DirectX tangent space (+X right, -Y down, +Z out): nx = -dx*st, ny = -dy*st, nz = 1.0.
        let nx = -dx * st;
        let ny = dy * st * y_sign;
        let nz = 1.0f32;
        let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
        [
            (nx * inv_len) * 0.5 + 0.5,
            (ny * inv_len) * 0.5 + 0.5,
            (nz * inv_len) * 0.5 + 0.5,
            1.0,
        ]
    })
}

/// Multi-Directional Horizon-Based Ambient Occlusion (HBAO) from Height map.
/// Casts `directions` periodic horizon rays with exponentially-spaced steps for crisp crevices + wide bounce!
pub fn height_to_ao(
    src: &ScalarBuf,
    radius: f32,
    directions: u32,
    steps: u32,
    strength: f32,
    bias: f32,
) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let dirs = directions.clamp(4, 24);
    let stps = steps.clamp(3, 16);
    let rad_px = (radius.clamp(0.004, 0.15) * w.max(h) as f32).max(2.0);
    let str_k = strength.clamp(0.1, 4.0);
    let b = bias.clamp(0.0, 0.25);
    let height_scale = rad_px * 0.28;

    let mut dir_vecs = Vec::with_capacity(dirs as usize);
    for d in 0..dirs {
        let ang = (d as f32 / dirs as f32) * TAU;
        dir_vecs.push((ang.cos(), ang.sin()));
    }

    // Precompute exponential step radii in pixels
    let mut step_r = Vec::with_capacity(stps as usize);
    for s in 1..=stps {
        let t = s as f32 / stps as f32;
        step_r.push((t * t * rad_px).max(1.0));
    }

    parallel_rows_scalar(w, h, |x, y| {
        let h0 = src.data[(y * w + x) as usize];
        let mut occ_sum = 0.0f32;

        for &(dx, dy) in &dir_vecs {
            let mut max_sin = 0.0f32;
            for &r in &step_r {
                let sx = (x as f32 + dx * r).round() as i32;
                let sy = (y as f32 + dy * r).round() as i32;
                let hs = src.get_wrap(sx, sy);
                let dh = (hs - h0) * height_scale - b;
                if dh > 0.0 {
                    let sin_elev = dh / (dh * dh + r * r).sqrt();
                    let atten = 1.0 - (r / (rad_px * 1.15)).clamp(0.0, 1.0) * 0.45;
                    let s_eff = sin_elev * atten;
                    if s_eff > max_sin {
                        max_sin = s_eff;
                    }
                }
            }
            occ_sum += max_sin;
        }
        let avg_occ = (occ_sum / dirs as f32) * str_k;
        (1.0 - avg_occ).clamp(0.08, 1.0)
    })
}

/// Multi-Scale Curvature (Convexity / Concavity Edge-Wear Mask).
/// Centered around 0.5: >0.5 = convex exposed edge (wear/chipped paint), <0.5 = concave crevice (dirt/rust).
pub fn curvature(src: &ScalarBuf, radius: f32, intensity: f32, mode: &str) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let r1 = (radius.clamp(0.001, 0.08) * w.max(h) as f32).round().max(1.0) as i32;
    let r2 = (r1 * 2).max(2);
    let gain = intensity.clamp(0.1, 10.0) * 3.0;
    let m: u8 = match mode.to_ascii_lowercase().as_str() {
        "convex" | "edge_wear" => 1,
        "cavity" | "concave" => 2,
        _ => 0, // laplacian centered at 0.5
    };

    parallel_rows_scalar(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let c = src.get_wrap(xi, yi);
        let avg1 = 0.25
            * (src.get_wrap(xi - r1, yi)
                + src.get_wrap(xi + r1, yi)
                + src.get_wrap(xi, yi - r1)
                + src.get_wrap(xi, yi + r1));
        let avg2 = 0.25
            * (src.get_wrap(xi - r2, yi - r2)
                + src.get_wrap(xi + r2, yi - r2)
                + src.get_wrap(xi - r2, yi + r2)
                + src.get_wrap(xi + r2, yi + r2));
        // Positive laplacian = higher than surroundings = convex edge
        let lap = ((c - avg1) * 0.65 + (c - avg2) * 0.35) * gain;
        match m {
            1 => (lap * 1.8).clamp(0.0, 1.0),
            2 => (-lap * 1.8).clamp(0.0, 1.0),
            _ => (0.5 + lap).clamp(0.0, 1.0),
        }
    })
}

/// Physical Weathering Mask generator: moss, rust, water/puddle, dust.
pub fn weathering(
    kind: &str,
    height: &ScalarBuf,
    ao: &ScalarBuf,
    curv: &ScalarBuf,
    amount: f32,
    seed: u32,
) -> ScalarBuf {
    let w = height.width;
    let h = height.height;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let amt = amount.clamp(0.0, 1.0);
    let kind_code: u8 = match kind.to_ascii_lowercase().as_str() {
        "rust" => 1,
        "water" | "puddle" => 2,
        "dust" | "dirt" => 3,
        _ => 0, // moss
    };

    parallel_rows_scalar(w, h, |x, y| {
        let idx = (y * w + x) as usize;
        let hv = height.data[idx];
        let aov = ao.data[idx];
        let cv = curv.data[idx];
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;

        match kind_code {
            0 => {
                // Moss: accumulates in crevices (low AO & low height), broken up by organic FBM
                let n = eval_fbm(u, v, FbmMode::Simplex, 9.0, 4, 2.0, 0.55, 0.06, seed);
                let crevice = (1.0 - aov) * 0.55 + (1.0 - hv) * 0.45;
                let score = crevice * 0.72 + n * 0.42 - (cv - 0.5).max(0.0) * 0.35;
                let thresh = 1.05 - amt * 0.85;
                ((score - thresh) * 6.0).clamp(0.0, 1.0)
            }
            1 => {
                // Rust: favors concave crevices + 100% seamless anisotropic vertical gravity streaks + oxidation patches
                let au = u * TAU;
                let av = v * TAU;
                let ru = 12.0 / TAU;
                let rv = 3.0 / TAU;
                let s1 = crate::cpu::noise::simplex_4d(
                    au.cos() * ru,
                    au.sin() * ru,
                    av.cos() * rv,
                    av.sin() * rv,
                    seed,
                );
                let s2 = crate::cpu::noise::simplex_4d(
                    au.cos() * ru * 2.0,
                    au.sin() * ru * 2.0,
                    av.cos() * rv * 2.0,
                    av.sin() * rv * 2.0,
                    seed.wrapping_add(1013),
                );
                let streak = s1 * 0.65 + s2 * 0.35;
                let patch = eval_fbm(u, v, FbmMode::Simplex, 5.0, 4, 2.0, 0.5, 0.0, seed + 37);
                let cavity = (0.5 - cv).max(0.0) * 1.4 + (1.0 - aov) * 0.75;
                let score = cavity * 0.65 + streak * 0.35 + patch * 0.35;
                let thresh = 1.08 - amt * 0.90;
                ((score - thresh) * 5.0).clamp(0.0, 1.0)
            }
            2 => {
                // Water / Puddle: collects strictly below height water-level with smooth meniscus
                let level = amt * 0.65;
                ((level - hv) * 18.0).clamp(0.0, 1.0)
            }
            _ => {
                // Dust / Dirt: gentle settling in occluded low pockets
                let n = eval_fbm(u, v, FbmMode::Simplex, 11.0, 3, 2.0, 0.5, 0.0, seed);
                let pocket = (1.0 - aov) * 0.6 + (1.0 - hv) * 0.4;
                ((pocket + n * 0.25 - (1.0 - amt * 0.75)) * 4.0).clamp(0.0, 1.0)
            }
        }
    })
}

/// Multi-mode Substance Blend (mix, add, sub, mul, screen, overlay, min, max, height_blend, soft_light).
pub fn blend(
    a: &NodeBuf,
    b: &NodeBuf,
    mask: Option<&ScalarBuf>,
    opacity: f32,
    mode: &str,
    contrast: f32,
) -> NodeBuf {
    let op = opacity.clamp(0.0, 1.0);
    let mode_lc = mode.to_ascii_lowercase();

    #[inline(always)]
    fn blend_f32(va: f32, vb: f32, mode_id: u8) -> f32 {
        match mode_id {
            1 => (va + vb).clamp(0.0, 1.0),
            2 => (va - vb).clamp(0.0, 1.0),
            3 => (va * vb).clamp(0.0, 1.0),
            4 => (1.0 - (1.0 - va) * (1.0 - vb)).clamp(0.0, 1.0),
            5 => {
                if va < 0.5 {
                    (2.0 * va * vb).clamp(0.0, 1.0)
                } else {
                    (1.0 - 2.0 * (1.0 - va) * (1.0 - vb)).clamp(0.0, 1.0)
                }
            }
            6 => va.min(vb),
            7 => va.max(vb),
            8 => {
                // Soft light (Pegtop)
                ((1.0 - 2.0 * vb) * va * va + 2.0 * vb * va).clamp(0.0, 1.0)
            }
            _ => vb, // mix
        }
    }

    let mode_id: u8 = match mode_lc.as_str() {
        "add" => 1,
        "sub" | "subtract" => 2,
        "mul" | "multiply" => 3,
        "screen" => 4,
        "overlay" => 5,
        "min" | "darken" => 6,
        "max" | "lighten" => 7,
        "soft_light" => 8,
        "height_blend" => 9,
        _ => 0,
    };

    if a.is_color() || b.is_color() {
        let ca = a.as_color();
        let cb = b.as_color();
        let w = ca.width;
        let h = ca.height;
        let c_sharp = contrast.clamp(0.05, 1.0);
        let data = (0..ca.data.len())
            .map(|i| {
                let pa = ca.data[i];
                let pb = cb.data[i];
                let t = if mode_id == 9 {
                    let ha = 0.2126 * pa[0] + 0.7152 * pa[1] + 0.0722 * pa[2];
                    let hb = 0.2126 * pb[0] + 0.7152 * pb[1] + 0.0722 * pb[2];
                    let mv = mask.map(|m| m.data[i]).unwrap_or(0.5);
                    let diff = (hb + mv) - (ha + (1.0 - mv));
                    ((diff / c_sharp) * 0.5 + 0.5).clamp(0.0, 1.0) * op
                } else {
                    mask.map(|m| m.data[i]).unwrap_or(1.0) * op
                };
                let mut out = [0.0f32; 4];
                for ch in 0..3 {
                    let target = if mode_id == 9 { pb[ch] } else { blend_f32(pa[ch], pb[ch], mode_id) };
                    out[ch] = pa[ch] + (target - pa[ch]) * t;
                }
                out[3] = 1.0;
                out
            })
            .collect();
        NodeBuf::Color(ColorBuf {
            width: w,
            height: h,
            data,
        })
    } else {
        let sa = a.as_scalar();
        let sb = b.as_scalar();
        let c_sharp = contrast.clamp(0.05, 1.0);
        let data = (0..sa.data.len())
            .map(|i| {
                let va = sa.data[i];
                let vb = sb.data[i];
                if mode_id == 9 {
                    let mv = mask.map(|m| m.data[i]).unwrap_or(0.5);
                    let diff = (vb + mv) - (va + (1.0 - mv));
                    let t = ((diff / c_sharp) * 0.5 + 0.5).clamp(0.0, 1.0) * op;
                    va + (vb - va) * t
                } else {
                    let t = mask.map(|m| m.data[i]).unwrap_or(1.0) * op;
                    let target = blend_f32(va, vb, mode_id);
                    va + (target - va) * t
                }
            })
            .collect();
        NodeBuf::Scalar(ScalarBuf {
            width: sa.width,
            height: sa.height,
            data,
        })
    }
}

/// Multi-stop Color Ramp (maps grayscale [0, 1] to linear RGB albedo with optional HSV adjustment).
pub fn color_ramp(
    src: &ScalarBuf,
    mut stops: Vec<(f32, [f32; 3])>,
    hue_shift: f32,
    sat: f32,
    val: f32,
) -> ColorBuf {
    if stops.is_empty() {
        stops = vec![(0.0, [0.05, 0.05, 0.05]), (1.0, [0.75, 0.75, 0.75])];
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));

    let data = src
        .data
        .iter()
        .map(|&t_raw| {
            let t = t_raw.clamp(0.0, 1.0);
            let mut rgb = if t <= stops[0].0 {
                stops[0].1
            } else if t >= stops[stops.len() - 1].0 {
                stops[stops.len() - 1].1
            } else {
                let mut res = stops[0].1;
                for win in stops.windows(2) {
                    let (p0, c0) = win[0];
                    let (p1, c1) = win[1];
                    if t >= p0 && t <= p1 {
                        let f = ((t - p0) / (p1 - p0).max(1e-6)).clamp(0.0, 1.0);
                        res = [
                            c0[0] + (c1[0] - c0[0]) * f,
                            c0[1] + (c1[1] - c0[1]) * f,
                            c0[2] + (c1[2] - c0[2]) * f,
                        ];
                        break;
                    }
                }
                res
            };

            if hue_shift.abs() > 1e-4 || (sat - 1.0).abs() > 1e-4 || (val - 1.0).abs() > 1e-4 {
                rgb = adjust_hsv(rgb, hue_shift, sat, val);
            }
            [rgb[0].clamp(0.0, 1.0), rgb[1].clamp(0.0, 1.0), rgb[2].clamp(0.0, 1.0), 1.0]
        })
        .collect();

    ColorBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

fn adjust_hsv(rgb: [f32; 3], hue_shift: f32, sat_mul: f32, val_mul: f32) -> [f32; 3] {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let mut h = if d < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = if max < 1e-6 { 0.0 } else { d / max };
    let v = (max * val_mul).clamp(0.0, 1.0);
    h = (h + hue_shift).rem_euclid(1.0);
    let s = (s * sat_mul).clamp(0.0, 1.0);

    let c = v * s;
    let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (rr, gg, bb) = match (h * 6.0).floor() as i32 % 6 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [rr + m, gg + m, bb + m]
}

/// Seamless 2D Transform (periodic offset, integer tiling, 90-degree rotation).
pub fn transform(
    src: &NodeBuf,
    offset_x: f32,
    offset_y: f32,
    tile_x: f32,
    tile_y: f32,
    rot_90: i32,
) -> NodeBuf {
    let tx = tile_x.max(1.0).round();
    let ty = tile_y.max(1.0).round();
    let r90 = rot_90.rem_euclid(4);

    let map_uv = |u: f32, v: f32| -> (f32, f32) {
        let (ru, rv) = match r90 {
            1 => (1.0 - v, u),
            2 => (1.0 - u, 1.0 - v),
            3 => (v, 1.0 - u),
            _ => (u, v),
        };
        ((ru * tx + offset_x).rem_euclid(1.0), (rv * ty + offset_y).rem_euclid(1.0))
    };

    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width as f32;
            let inv_h = 1.0 / s.height as f32;
            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let (u, v) = map_uv((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h);
                s.sample_bilinear(u, v)
            }))
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width as f32;
            let inv_h = 1.0 / c.height as f32;
            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let (u, v) = map_uv((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h);
                c.sample_bilinear(u, v)
            }))
        }
    }
}

pub fn invert(src: &NodeBuf) -> NodeBuf {
    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(ScalarBuf {
            width: s.width,
            height: s.height,
            data: s.data.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect(),
        }),
        NodeBuf::Color(c) => NodeBuf::Color(ColorBuf {
            width: c.width,
            height: c.height,
            data: c
                .data
                .iter()
                .map(|p| [1.0 - p[0], 1.0 - p[1], 1.0 - p[2], p[3]])
                .collect(),
        }),
    }
}

pub fn math_op(
    a: &ScalarBuf,
    b: Option<&ScalarBuf>,
    op: &str,
    value: f32,
    min_v: f32,
    max_v: f32,
) -> ScalarBuf {
    let op_lc = op.to_ascii_lowercase();
    let data = (0..a.data.len())
        .map(|i| {
            let va = a.data[i];
            let vb = b.map(|bb| bb.data[i]).unwrap_or(value);
            let out = match op_lc.as_str() {
                "add" => va + vb,
                "sub" => va - vb,
                "mul" => va * vb,
                "div" => va / vb.max(1e-5),
                "pow" => va.max(0.0).powf(vb),
                "min" => va.min(vb),
                "max" => va.max(vb),
                "abs" => (va - 0.5).abs() * 2.0,
                "clamp" => va.clamp(min_v, max_v),
                "smoothstep" => {
                    let t = ((va - min_v) / (max_v - min_v).max(1e-5)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                }
                _ => va,
            };
            out.clamp(0.0, 1.0)
        })
        .collect();
    ScalarBuf {
        width: a.width,
        height: a.height,
        data,
    }
}

/// PBR physical albedo calibration node (inserted by `eval --autofix` when dielectric/conductor reflectance violates physics).
pub fn pbr_clamp(
    src: &ColorBuf,
    metallic: Option<&ScalarBuf>,
    min_luma: f32,
    max_luma: f32,
) -> ColorBuf {
    let data = src
        .data
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let m = metallic.map(|mb| mb.data[i]).unwrap_or(0.0);
            let lo = if m >= 0.5 { 0.50f32.max(min_luma) } else { min_luma.max(0.025) };
            let hi = if m >= 0.5 { 0.98f32 } else { max_luma.min(0.86) };
            let luma = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(1e-6);
            if luma < lo {
                let s = lo / luma;
                if luma < 0.002 {
                    [lo, lo, lo, 1.0]
                } else {
                    [
                        (p[0] * s).clamp(0.0, 1.0),
                        (p[1] * s).clamp(0.0, 1.0),
                        (p[2] * s).clamp(0.0, 1.0),
                        1.0,
                    ]
                }
            } else if luma > hi {
                let s = hi / luma;
                [p[0] * s, p[1] * s, p[2] * s, 1.0]
            } else {
                *p
            }
        })
        .collect();
    ColorBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

/// Normal-map tangent-space unit-length & +Z safety re-normalizer (used by `eval --autofix`).
pub fn normal_normalize(src: &ColorBuf, min_z: f32) -> ColorBuf {
    let mz = min_z.clamp(0.1, 0.95);
    let data = src
        .data
        .iter()
        .map(|p| {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = (p[2] * 2.0 - 1.0).max(mz);
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            [
                (nx * inv) * 0.5 + 0.5,
                (ny * inv) * 0.5 + 0.5,
                (nz * inv) * 0.5 + 0.5,
                1.0,
            ]
        })
        .collect();
    ColorBuf {
        width: src.width,
        height: src.height,
        data,
    }
}

/// Periodic boundary harmonization filter (blends opposing tile borders with cosine falloff if a non-seamless map needs repair).
pub fn seam_fix(src: &NodeBuf, width_frac: f32) -> NodeBuf {
    let wf = width_frac.clamp(0.01, 0.25);
    match src {
        NodeBuf::Scalar(s) => {
            let w = s.width as usize;
            let h = s.height as usize;
            let bx = ((w as f32 * wf).round() as usize).clamp(2, w / 4);
            let by = ((h as f32 * wf).round() as usize).clamp(2, h / 4);
            let mut out = s.data.clone();
            // Blend left/right edges
            for y in 0..h {
                for k in 0..bx {
                    let t = 0.5 * (1.0 - (k as f32 / bx as f32 * std::f32::consts::PI).cos());
                    // t = 0 at boundary, 1 at interior
                    let l = s.data[y * w + k];
                    let r = s.data[y * w + (w - 1 - k)];
                    let avg = 0.5 * (l + r);
                    out[y * w + k] = avg + (l - avg) * t;
                    out[y * w + (w - 1 - k)] = avg + (r - avg) * t;
                }
            }
            let tmp = out.clone();
            // Blend top/bottom edges
            for x in 0..w {
                for k in 0..by {
                    let t = 0.5 * (1.0 - (k as f32 / by as f32 * std::f32::consts::PI).cos());
                    let top = tmp[k * w + x];
                    let bot = tmp[(h - 1 - k) * w + x];
                    let avg = 0.5 * (top + bot);
                    out[k * w + x] = avg + (top - avg) * t;
                    out[(h - 1 - k) * w + x] = avg + (bot - avg) * t;
                }
            }
            NodeBuf::Scalar(ScalarBuf {
                width: s.width,
                height: s.height,
                data: out,
            })
        }
        NodeBuf::Color(c) => {
            let w = c.width as usize;
            let h = c.height as usize;
            let bx = ((w as f32 * wf).round() as usize).clamp(2, w / 4);
            let by = ((h as f32 * wf).round() as usize).clamp(2, h / 4);
            let mut out = c.data.clone();
            for y in 0..h {
                for k in 0..bx {
                    let t = 0.5 * (1.0 - (k as f32 / bx as f32 * std::f32::consts::PI).cos());
                    let l = c.data[y * w + k];
                    let r = c.data[y * w + (w - 1 - k)];
                    for ch in 0..3 {
                        let avg = 0.5 * (l[ch] + r[ch]);
                        out[y * w + k][ch] = avg + (l[ch] - avg) * t;
                        out[y * w + (w - 1 - k)][ch] = avg + (r[ch] - avg) * t;
                    }
                }
            }
            let tmp = out.clone();
            for x in 0..w {
                for k in 0..by {
                    let t = 0.5 * (1.0 - (k as f32 / by as f32 * std::f32::consts::PI).cos());
                    let top = tmp[k * w + x];
                    let bot = tmp[(h - 1 - k) * w + x];
                    for ch in 0..3 {
                        let avg = 0.5 * (top[ch] + bot[ch]);
                        out[k * w + x][ch] = avg + (top[ch] - avg) * t;
                        out[(h - 1 - k) * w + x][ch] = avg + (bot[ch] - avg) * t;
                    }
                }
            }
            NodeBuf::Color(ColorBuf {
                width: c.width,
                height: c.height,
                data: out,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_square_buf(w: u32, h: u32) -> ScalarBuf {
        let mut buf = ScalarBuf::new(w, h, 0.0);
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                buf.data[(y * w + x) as usize] = 1.0;
            }
        }
        buf
    }

    #[test]
    fn test_edge_detect_all_modes_on_flat_and_step() {
        let flat = ScalarBuf::new(32, 32, 0.5);
        let sq = synthetic_square_buf(64, 64);
        for mode in ["sobel", "laplacian", "morph"] {
            let ef = edge_detect(&flat, 0.02, 3.0, 0.5, mode);
            assert!(ef.data.iter().all(|&v| v < 1e-5), "flat input should yield 0 edge in {mode}");

            let es = edge_detect(&sq, 0.02, 3.0, 0.4, mode);
            let center = es.get_wrap(32, 32);
            let border = es.get_wrap(16, 32);
            assert!(border > 0.5, "mode {mode} missed square border: border={border}");
            assert!(center < 0.05, "mode {mode} fired in flat center: center={center}");
            assert!(es.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn test_height_to_normal_unit_length_and_opengl_vs_directx() {
        let mut slope = ScalarBuf::new(32, 32, 0.0);
        for y in 0..32 {
            for x in 0..32 {
                // Periodic wave along Y
                let v = (y as f32 / 32.0 * TAU).sin() * 0.5 + 0.5;
                slope.data[(y * 32 + x) as usize] = v;
            }
        }
        let gl = height_to_normal(&slope, 4.0, "scharr", NormalFormat::OpenGl);
        let dx = height_to_normal(&slope, 4.0, "scharr", NormalFormat::DirectX);
        for (p_gl, p_dx) in gl.data.iter().zip(dx.data.iter()) {
            let nx = p_gl[0] * 2.0 - 1.0;
            let ny = p_gl[1] * 2.0 - 1.0;
            let nz = p_gl[2] * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal non-unit: {len}");
            assert!(nz > 0.0);
            // OpenGL +Y vs DirectX -Y must be exact Y mirror
            assert!(((p_gl[1] + p_dx[1]) - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_height_to_ao_flat_vs_cavity() {
        let flat = ScalarBuf::new(32, 32, 0.5);
        let ao_flat = height_to_ao(&flat, 0.08, 8, 6, 1.2, 0.01);
        assert!(ao_flat.data.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        let mut pit = ScalarBuf::new(64, 64, 0.9);
        for y in 29..35 {
            for x in 29..35 {
                pit.data[y * 64 + x] = 0.05;
            }
        }
        let ao_pit = height_to_ao(&pit, 0.14, 8, 6, 1.5, 0.01);
        assert!(ao_pit.get_wrap(32, 32) < 0.70, "pit center must be occluded, got {}", ao_pit.get_wrap(32, 32));
        assert!(ao_pit.get_wrap(0, 0) > 0.95, "flat rim should stay unoccluded");
    }

    #[test]
    fn test_bevel_and_gaussian_blur_periodic() {
        let sq = synthetic_square_buf(64, 64);
        let bev = bevel(&sq, 0.15, 0.0, "round");
        assert!(bev.get_wrap(32, 32) > 0.9, "interior should reach full bevel height");
        assert!(bev.get_wrap(0, 0) < 0.01, "outside should stay 0");
        assert!(bev.get_wrap(18, 32) > 0.1 && bev.get_wrap(18, 32) < 0.95);

        let blurred = gaussian_blur(&sq, 0.03);
        assert!(blurred.get_wrap(16, 32) > 0.2 && blurred.get_wrap(16, 32) < 0.8);
    }

    #[test]
    fn test_histogram_levels_curve_and_math_ops() {
        let mut ramp = ScalarBuf::new(32, 1, 0.0);
        for (x, dst) in ramp.data.iter_mut().enumerate().take(32) {
            *dst = x as f32 / 31.0;
        }
        let hs = histogram_scan(&ramp, 0.5, 0.9, false);
        assert!(hs.data[0] < 0.01 && hs.data[31] > 0.99);
        let hr = histogram_range(&ramp, 0.4, 0.5);
        assert!((hr.data[0] - 0.3).abs() < 1e-4 && (hr.data[31] - 0.7).abs() < 1e-4);
        let lv = levels(&ramp, 0.0, 1.0, 2.0, 0.2, 0.8);
        assert!((lv.data[0] - 0.2).abs() < 1e-4 && (lv.data[31] - 0.8).abs() < 1e-4);
        let cv = curve(&ramp, vec![(0.0, 0.1), (0.5, 0.8), (1.0, 0.9)]);
        assert!((cv.data[0] - 0.1).abs() < 1e-3 && (cv.data[31] - 0.9).abs() < 1e-3);

        let clamped = math_op(&ramp, None, "clamp", 0.0, 0.25, 0.75);
        assert!(clamped.data.iter().all(|&v| (0.25..=0.75).contains(&v)));
    }

    #[test]
    fn test_blend_modes_color_ramp_transform_and_invert() {
        let a = NodeBuf::Scalar(ScalarBuf::new(16, 16, 0.3));
        let b = NodeBuf::Scalar(ScalarBuf::new(16, 16, 0.7));
        let mask = ScalarBuf::new(16, 16, 0.5);
        for mode in [
            "mix", "add", "sub", "mul", "screen", "overlay", "min", "max", "soft_light", "height_blend",
        ] {
            let out = blend(&a, &b, Some(&mask), 1.0, mode, 0.2).as_scalar();
            assert!(out.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        }

        let cr = color_ramp(
            &ScalarBuf::new(8, 8, 0.5),
            vec![(0.0, [0.0, 0.0, 0.0]), (1.0, [1.0, 0.5, 0.25])],
            0.0,
            1.0,
            1.0,
        );
        assert!((cr.data[0][0] - 0.5).abs() < 1e-4);

        let inv = invert(&a).as_scalar();
        assert!((inv.data[0] - 0.7).abs() < 1e-5);

        let tr = transform(&a, 0.25, 0.5, 2.0, 2.0, 1).as_scalar();
        assert!((tr.data[0] - 0.3).abs() < 1e-5);
    }

    #[test]
    fn test_pbr_clamp_and_normal_normalize_repairs() {
        let dark_die = ColorBuf::new(8, 8, [0.001, 0.001, 0.001, 1.0]);
        let met = ScalarBuf::new(8, 8, 0.0);
        let fixed = pbr_clamp(&dark_die, Some(&met), 0.03, 0.85);
        assert!(fixed.data[0][0] >= 0.029);

        let bad_nrm = ColorBuf::new(8, 8, [0.1, 0.1, 0.1, 1.0]);
        let fixed_nrm = normal_normalize(&bad_nrm, 0.25);
        let nx = fixed_nrm.data[0][0] * 2.0 - 1.0;
        let ny = fixed_nrm.data[0][1] * 2.0 - 1.0;
        let nz = fixed_nrm.data[0][2] * 2.0 - 1.0;
        assert!(((nx * nx + ny * ny + nz * nz).sqrt() - 1.0).abs() < 1e-4);
        assert!(nz > 0.18, "normalized positive Z expected > 0.18, got {nz}");
    }
}
