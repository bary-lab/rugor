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

use crate::cpu::noise::{dispatch_parallel_rows, eval_fbm, FbmMode};
use crate::image::{ColorBuf, NodeBuf, NormalFormat, ScalarBuf};
use std::f32::consts::TAU;

fn parallel_rows_scalar<F>(width: u32, height: u32, f: F) -> ScalarBuf
where
    F: Fn(u32, u32) -> f32 + Sync,
{
    let w = width as usize;
    let h = height as usize;
    let mut data = vec![0.0f32; w * h];
    dispatch_parallel_rows(w, h, &mut data, &|y, row| {
        for (x_idx, dst) in row.iter_mut().enumerate() {
            *dst = f(x_idx as u32, y);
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
    dispatch_parallel_rows(w, h, &mut data, &|y, row| {
        for (x_idx, dst) in row.iter_mut().enumerate() {
            *dst = f(x_idx as u32, y);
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

/// Substance-grade Multi-Directional Warp (`avg`, `min`, `max`, `chain`) across `2..=8` directions.
pub fn multi_dir_warp(
    src: &NodeBuf,
    warp_map: &ScalarBuf,
    intensity: f32,
    directions: u32,
    angle_deg: f32,
    mode: &str,
) -> NodeBuf {
    let w = warp_map.width;
    let h = warp_map.height;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let dirs = directions.clamp(2, 8);
    let base_rad = angle_deg.to_radians();
    let mode_code: u8 = match mode.to_ascii_lowercase().as_str() {
        "min" => 1,
        "max" => 2,
        "chain" => 3,
        _ => 0, // avg
    };

    let mut dir_vecs = Vec::with_capacity(dirs as usize);
    for k in 0..dirs {
        let a = base_rad + (k as f32 / dirs as f32) * TAU;
        dir_vecs.push((a.cos() * intensity, a.sin() * intensity));
    }

    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
            let u0 = (x as f32 + 0.5) * inv_w;
            let v0 = (y as f32 + 0.5) * inv_h;
            if mode_code == 3 {
                // Chain mode: sequential multi-directional domain warp
                let mut cu = u0;
                let mut cv = v0;
                let step_k = 1.0 / dirs as f32;
                for &(dx, dy) in &dir_vecs {
                    let m = warp_map.sample_bilinear(cu, cv) - 0.5;
                    cu += dx * m * step_k;
                    cv += dy * m * step_k;
                }
                return s.sample_bilinear(cu, cv).clamp(0.0, 1.0);
            }
            let m = warp_map.data[(y * w + x) as usize] - 0.5;
            let mut acc = match mode_code {
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => 0.0,
            };
            for &(dx, dy) in &dir_vecs {
                let sv = s.sample_bilinear(u0 + dx * m, v0 + dy * m);
                match mode_code {
                    1 => acc = acc.min(sv),
                    2 => acc = acc.max(sv),
                    _ => acc += sv,
                }
            }
            if mode_code == 0 {
                (acc / dirs as f32).clamp(0.0, 1.0)
            } else {
                acc.clamp(0.0, 1.0)
            }
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
            let u0 = (x as f32 + 0.5) * inv_w;
            let v0 = (y as f32 + 0.5) * inv_h;
            if mode_code == 3 {
                let mut cu = u0;
                let mut cv = v0;
                let step_k = 1.0 / dirs as f32;
                for &(dx, dy) in &dir_vecs {
                    let m = warp_map.sample_bilinear(cu, cv) - 0.5;
                    cu += dx * m * step_k;
                    cv += dy * m * step_k;
                }
                return c.sample_bilinear(cu, cv);
            }
            let m = warp_map.data[(y * w + x) as usize] - 0.5;
            let mut acc = match mode_code {
                1 => [f32::INFINITY; 4],
                2 => [f32::NEG_INFINITY; 4],
                _ => [0.0f32; 4],
            };
            for &(dx, dy) in &dir_vecs {
                let cv = c.sample_bilinear(u0 + dx * m, v0 + dy * m);
                for ch in 0..3 {
                    match mode_code {
                        1 => acc[ch] = acc[ch].min(cv[ch]),
                        2 => acc[ch] = acc[ch].max(cv[ch]),
                        _ => acc[ch] += cv[ch],
                    }
                }
            }
            if mode_code == 0 {
                let inv_d = 1.0 / dirs as f32;
                [
                    (acc[0] * inv_d).clamp(0.0, 1.0),
                    (acc[1] * inv_d).clamp(0.0, 1.0),
                    (acc[2] * inv_d).clamp(0.0, 1.0),
                    1.0,
                ]
            } else {
                [
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                    1.0,
                ]
            }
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
    crate::compact_sort_by(&mut points, |a, b| a.0.total_cmp(&b.0));
    if let Some(&(first_x, first_y)) = points.first()
        && first_x > 0.0
    {
        points.insert(0, (0.0, first_y));
    }
    if let Some(&(last_x, last_y)) = points.last()
        && last_x < 1.0
    {
        points.push((1.0, last_y));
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

/// Controllable-Width Scharr Edge / Seam Detector (`edge_mask`, Scalar & Color).
/// Evaluates torus-periodic 3x3 Scharr gradient magnitude at configurable pixel `width` (0.5..8 px)
/// with smooth threshold & optional inversion, accurately detecting edges even on isoluminant Color ID maps.
pub fn edge_mask(
    src: &NodeBuf,
    width_px: f32,
    threshold: f32,
    softness: f32,
    invert: bool,
) -> ScalarBuf {
    let r_px = width_px.clamp(0.5, 8.0);
    let thr = threshold.clamp(0.001, 0.99);
    let soft = softness.clamp(0.002, 0.5);
    let lo = (thr - soft * 0.5).max(0.0);
    let hi = (lo + soft.max(1e-4)).min(1.0);
    let inv_span = 1.0 / (hi - lo).max(1e-5);

    let finish = |mag: f32| -> f32 {
        let t = ((mag - lo) * inv_span).clamp(0.0, 1.0);
        let m = t * t * (3.0 - 2.0 * t);
        if invert { 1.0 - m } else { m }
    };

    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;
            let du = r_px * inv_w;
            let dv = r_px * inv_h;
            parallel_rows_scalar(s.width, s.height, |x, y| {
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let tl = s.sample_bilinear(u - du, v - dv);
                let t = s.sample_bilinear(u, v - dv);
                let tr = s.sample_bilinear(u + du, v - dv);
                let l = s.sample_bilinear(u - du, v);
                let ri = s.sample_bilinear(u + du, v);
                let bl = s.sample_bilinear(u - du, v + dv);
                let b = s.sample_bilinear(u, v + dv);
                let br = s.sample_bilinear(u + du, v + dv);
                let gx = (3.0 * tr + 10.0 * ri + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (1.0 / 32.0);
                let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * t - 3.0 * tr) * (1.0 / 32.0);
                finish((gx * gx + gy * gy).sqrt())
            })
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;
            let du = r_px * inv_w;
            let dv = r_px * inv_h;
            parallel_rows_scalar(c.width, c.height, |x, y| {
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let tl = c.sample_bilinear(u - du, v - dv);
                let t = c.sample_bilinear(u, v - dv);
                let tr = c.sample_bilinear(u + du, v - dv);
                let l = c.sample_bilinear(u - du, v);
                let ri = c.sample_bilinear(u + du, v);
                let bl = c.sample_bilinear(u - du, v + dv);
                let b = c.sample_bilinear(u, v + dv);
                let br = c.sample_bilinear(u + du, v + dv);
                let mut m2 = 0.0f32;
                for ch in 0..3 {
                    let gx = (3.0 * tr[ch] + 10.0 * ri[ch] + 3.0 * br[ch]
                        - 3.0 * tl[ch]
                        - 10.0 * l[ch]
                        - 3.0 * bl[ch])
                        * (1.0 / 32.0);
                    let gy = (3.0 * bl[ch] + 10.0 * b[ch] + 3.0 * br[ch]
                        - 3.0 * tl[ch]
                        - 10.0 * t[ch]
                        - 3.0 * tr[ch])
                        * (1.0 / 32.0);
                    m2 += gx * gx + gy * gy;
                }
                finish(m2.sqrt())
            })
        }
    }
}

/// Directional Normal + Crevice Dust / Snow / Moss Accumulation Mask (`dust_accumulate`).
/// Derives surface normals from input heightfield `src` via periodic Scharr gradients, projects
/// onto the deposit direction `(azimuth, tilt)`, and combines with local recess `crevice_bias`.
pub fn dust_accumulate(
    src: &ScalarBuf,
    azimuth_deg: f32,
    tilt: f32,
    contrast: f32,
    crevice_bias: f32,
) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let az = azimuth_deg.to_radians();
    let t = tilt.clamp(0.0, 1.0);
    let dx = az.cos() * t;
    let dy = -az.sin() * t; // 90 deg -> -Y (top-facing ledges)
    let dz = (1.0 - t * t).max(0.0).sqrt();
    let con = contrast.clamp(0.2, 8.0);
    let cb = crevice_bias.clamp(0.0, 1.0);
    let st = 6.0f32 * ((w.max(h) as f32) / 512.0).sqrt().max(0.5);
    let r = (w.max(h) as i32 / 64).clamp(1, 8);

    parallel_rows_scalar(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let tl = src.get_wrap(xi - 1, yi - 1);
        let top = src.get_wrap(xi, yi - 1);
        let tr = src.get_wrap(xi + 1, yi - 1);
        let l = src.get_wrap(xi - 1, yi);
        let c = src.get_wrap(xi, yi);
        let ri = src.get_wrap(xi + 1, yi);
        let bl = src.get_wrap(xi - 1, yi + 1);
        let b = src.get_wrap(xi, yi + 1);
        let br = src.get_wrap(xi + 1, yi + 1);

        let gx = (3.0 * tr + 10.0 * ri + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (st / 32.0);
        let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * top - 3.0 * tr) * (st / 32.0);
        let inv_len = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
        let nx = -gx * inv_len;
        let ny = -gy * inv_len;
        let nz = inv_len;
        let align = (nx * dx + ny * dy + nz * dz).clamp(0.0, 1.0);

        let avg = 0.125
            * (src.get_wrap(xi - r, yi)
                + src.get_wrap(xi + r, yi)
                + src.get_wrap(xi, yi - r)
                + src.get_wrap(xi, yi + r)
                + src.get_wrap(xi - r, yi - r)
                + src.get_wrap(xi + r, yi - r)
                + src.get_wrap(xi - r, yi + r)
                + src.get_wrap(xi + r, yi + r));
        let crevice = ((avg - c) * 4.0 + 0.5).clamp(0.0, 1.0);

        let raw = align * (1.0 - cb * 0.45) + crevice * (cb * 0.55);
        ((raw - 0.5) * con + 0.5).clamp(0.0, 1.0)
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

/// Multi-Directional Inverted-Height Subsurface Thickness Baker from Height map.
/// Casts periodic horizon rays on the inverted height shell (`h0 - hs`) so thin protruding ridges/edges
/// produce low thickness (high subsurface transmission) while thick valleys/slabs remain near `1.0`.
/// Set `invert = true` to output transmission/subsurface weight directly (`1.0` = thinnest / strongest glow).
pub fn height_to_thickness(
    src: &ScalarBuf,
    radius: f32,
    directions: u32,
    steps: u32,
    strength: f32,
    bias: f32,
    invert: bool,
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
    let mut step_r = Vec::with_capacity(stps as usize);
    for s in 1..=stps {
        let t = s as f32 / stps as f32;
        step_r.push((t * t * rad_px).max(1.0));
    }

    parallel_rows_scalar(w, h, |x, y| {
        let h0 = src.data[(y * w + x) as usize];
        let mut thin_sum = 0.0f32;

        for &(dx, dy) in &dir_vecs {
            let mut max_sin = 0.0f32;
            for &r in &step_r {
                let sx = (x as f32 + dx * r).round() as i32;
                let sy = (y as f32 + dy * r).round() as i32;
                let hs = src.get_wrap(sx, sy);
                // Inverted-height horizon elevation: protruding point (h0 > hs) is thin!
                let dh = (h0 - hs) * height_scale - b;
                if dh > 0.0 {
                    let sin_elev = dh / (dh * dh + r * r).sqrt();
                    let atten = 1.0 - (r / (rad_px * 1.15)).clamp(0.0, 1.0) * 0.45;
                    let s_eff = sin_elev * atten;
                    if s_eff > max_sin {
                        max_sin = s_eff;
                    }
                }
            }
            thin_sum += max_sin;
        }
        let avg_thin = (thin_sum / dirs as f32) * str_k;
        let thick = (1.0 - avg_thin).clamp(0.04, 1.0);
        if invert {
            (1.0 - thick).clamp(0.0, 1.0)
        } else {
            thick
        }
    })
}

/// Tangent-space Reoriented Normal Mapping (`rnm`, Barré-Brisebois & Hill 2012), plus `udn` and `whiteout`.
/// Preserves steep micro-detail curvature over macro normals while guaranteeing unit length & positive +Z hemisphere.
pub fn normal_blend(base: &ColorBuf, detail: &ColorBuf, strength: f32, mode: &str) -> ColorBuf {
    let w = base.width;
    let h = base.height;
    let st = strength.clamp(0.0, 4.0);
    let mode_id: u8 = match mode.to_ascii_lowercase().as_str() {
        "udn" => 1,
        "whiteout" => 2,
        _ => 0, // rnm (default)
    };

    parallel_rows_color(w, h, |x, y| {
        let idx = (y * w + x) as usize;
        let pb = base.data[idx];
        let pd = detail.data[idx];

        let bx = pb[0] * 2.0 - 1.0;
        let by = pb[1] * 2.0 - 1.0;
        let bz = (pb[2] * 2.0 - 1.0).max(0.05);
        let b_inv = 1.0 / (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
        let n1 = (bx * b_inv, by * b_inv, bz * b_inv);

        let dx = (pd[0] * 2.0 - 1.0) * st;
        let dy = (pd[1] * 2.0 - 1.0) * st;
        let dz = (pd[2] * 2.0 - 1.0).max(0.05);
        let d_inv = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let d = (dx * d_inv, dy * d_inv, dz * d_inv);

        let (rx, ry, rz) = match mode_id {
            1 => {
                // UDN
                (n1.0 + d.0, n1.1 + d.1, n1.2.max(0.10))
            }
            2 => {
                // Whiteout
                (n1.0 + d.0, n1.1 + d.1, (n1.2 * d.2).max(0.10))
            }
            _ => {
                // Barré-Brisebois & Hill Reoriented Normal Mapping (RNM)
                let tx = n1.0;
                let ty = n1.1;
                let tz = n1.2 + 1.0;
                let ux = -d.0;
                let uy = -d.1;
                let uz = d.2;
                let k = (tx * ux + ty * uy + tz * uz) / tz.max(1e-4);
                (tx * k - ux, ty * k - uy, (tz * k - uz).max(0.10))
            }
        };
        let xy_len = (rx * rx + ry * ry).sqrt();
        let rz_safe = rz.max(xy_len * 0.10).max(0.10);

        let inv_r = 1.0 / (rx * rx + ry * ry + rz_safe * rz_safe).sqrt().max(1e-6);
        [
            (rx * inv_r * 0.5 + 0.5).clamp(0.0, 1.0),
            (ry * inv_r * 0.5 + 0.5).clamp(0.0, 1.0),
            (rz_safe * inv_r * 0.5 + 0.5).clamp(0.0, 1.0),
            1.0,
        ]
    })
}

/// Multi-Directional Horizon Bent Normal Baker from Height map.
/// Computes the normalized average unoccluded sky direction in tangent space (OpenGL +Y or DirectX -Y),
/// eliminating indirect specular light-leaking in Unreal Engine 5 and Unity HDRP.
pub fn height_to_bent_normal(
    src: &ScalarBuf,
    radius: f32,
    directions: u32,
    steps: u32,
    strength: f32,
    bias: f32,
    format: NormalFormat,
) -> ColorBuf {
    let w = src.width;
    let h = src.height;
    let dirs = directions.clamp(4, 24);
    let stps = steps.clamp(3, 16);
    let rad_px = (radius.clamp(0.004, 0.15) * w.max(h) as f32).max(2.0);
    let str_k = strength.clamp(0.1, 4.0);
    let b = bias.clamp(0.0, 0.25);
    let height_scale = rad_px * 0.28;
    let y_sign = match format {
        NormalFormat::OpenGl => 1.0f32,
        NormalFormat::DirectX => -1.0f32,
    };

    let mut dir_vecs = Vec::with_capacity(dirs as usize);
    for d in 0..dirs {
        let ang = (d as f32 / dirs as f32) * TAU;
        dir_vecs.push((ang.cos(), ang.sin()));
    }
    let mut step_r = Vec::with_capacity(stps as usize);
    for s in 1..=stps {
        let t = s as f32 / stps as f32;
        step_r.push((t * t * rad_px).max(1.0));
    }

    parallel_rows_color(w, h, |x, y| {
        let h0 = src.data[(y * w + x) as usize];
        let mut bx = 0.0f32;
        let mut by = 0.0f32;
        let mut bz = 0.0f32;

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
                    let s_eff = (sin_elev * atten).min(0.99);
                    if s_eff > max_sin {
                        max_sin = s_eff;
                    }
                }
            }
            let alpha = max_sin.asin();
            let phi_mid = 0.5 * (alpha + std::f32::consts::FRAC_PI_2);
            let w_open = (1.0 - max_sin).max(0.02);
            let c_phi = phi_mid.cos();
            let s_phi = phi_mid.sin();
            bx += dx * c_phi * w_open * str_k;
            by += dy * c_phi * w_open * str_k;
            bz += s_phi * w_open;
        }

        // Convert texture-space (+u right, +v down) to tangent-space (+X right, +Y up in OpenGL / -Y in DirectX)
        let nx = bx;
        let ny = -by * y_sign;
        let nz = bz.max(0.15 * dirs as f32);
        let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        [
            (nx * inv_len) * 0.5 + 0.5,
            (ny * inv_len) * 0.5 + 0.5,
            (nz * inv_len) * 0.5 + 0.5,
            1.0,
        ]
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
    crate::compact_sort_by(&mut stops, |a, b| a.0.total_cmp(&b.0));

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

// ---------- Periodic Torus Flood Fill Suite (Union-Find Wrapping All 4 Edges) ----------

#[derive(Debug, Clone)]
pub struct FloodFillField {
    pub width: u32,
    pub height: u32,
    /// Per-pixel island index (`u32::MAX` for background pixels below threshold).
    pub labels: Vec<u32>,
    /// Per-island circular centroid (u_bar, v_bar) in [0, 1)^2 and wrap-invariant hash seed.
    pub islands: Vec<IslandMeta>,
}

#[derive(Debug, Clone, Copy)]
pub struct IslandMeta {
    pub u_bar: f32,
    pub v_bar: f32,
    pub du_min: f32,
    pub du_max: f32,
    pub dv_min: f32,
    pub dv_max: f32,
    pub max_r: f32,
    pub inv_hash: u32,
}

#[inline]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

#[inline]
fn uf_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
    }
}

/// Compute exact 4-way (or 8-way) torus-wrapping connected-component islands on [0, 1)^2.
/// Islands crossing x=0/x=W-1 or y=0/y=H-1 are stitched into a single component with unwrapped
/// circular-mean centroids so random IDs, tilted gradients, and bounding boxes have ZERO seams!
pub fn build_flood_fill_field(src: &ScalarBuf, threshold: f32, connect_8: bool) -> FloodFillField {
    let w = src.width as usize;
    let h = src.height as usize;
    let n = w * h;
    let thr = threshold.clamp(0.001, 0.999);

    let mut fg = vec![false; n];
    let mut parent = vec![0u32; n];
    for i in 0..n {
        if src.data[i] >= thr {
            fg[i] = true;
            parent[i] = i as u32;
        } else {
            parent[i] = u32::MAX;
        }
    }

    // Pass 1: Interior union scan
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !fg[idx] {
                continue;
            }
            if x > 0 && fg[idx - 1] {
                uf_union(&mut parent, idx as u32, (idx - 1) as u32);
            }
            if y > 0 && fg[idx - w] {
                uf_union(&mut parent, idx as u32, (idx - w) as u32);
            }
            if connect_8 && y > 0 {
                if x > 0 && fg[idx - w - 1] {
                    uf_union(&mut parent, idx as u32, (idx - w - 1) as u32);
                }
                if x + 1 < w && fg[idx - w + 1] {
                    uf_union(&mut parent, idx as u32, (idx - w + 1) as u32);
                }
            }
        }
    }

    // Pass 2: Periodic torus wrap stitching across Left<->Right and Top<->Bottom edges
    if w > 1 {
        for y in 0..h {
            let l = y * w;
            let r = y * w + (w - 1);
            if fg[l] && fg[r] {
                uf_union(&mut parent, l as u32, r as u32);
            }
            if connect_8 && h > 1 {
                let y_up = (y + h - 1) % h;
                let y_dn = (y + 1) % h;
                if fg[l] && fg[y_up * w + (w - 1)] {
                    uf_union(&mut parent, l as u32, (y_up * w + (w - 1)) as u32);
                }
                if fg[l] && fg[y_dn * w + (w - 1)] {
                    uf_union(&mut parent, l as u32, (y_dn * w + (w - 1)) as u32);
                }
            }
        }
    }
    if h > 1 {
        let bot_row = (h - 1) * w;
        for x in 0..w {
            let t = x;
            let b = bot_row + x;
            if fg[t] && fg[b] {
                uf_union(&mut parent, t as u32, b as u32);
            }
            if connect_8 && w > 1 {
                let xl = (x + w - 1) % w;
                let xr = (x + 1) % w;
                if fg[t] && fg[bot_row + xl] {
                    uf_union(&mut parent, t as u32, (bot_row + xl) as u32);
                }
                if fg[t] && fg[bot_row + xr] {
                    uf_union(&mut parent, t as u32, (bot_row + xr) as u32);
                }
            }
        }
    }

    // Pass 3: Compact root IDs to dense island indices 0..num_islands and compute circular centroids
    let mut root_to_id = vec![u32::MAX; n];
    let mut labels = vec![u32::MAX; n];
    let mut cos_u: Vec<f64> = Vec::new();
    let mut sin_u: Vec<f64> = Vec::new();
    let mut cos_v: Vec<f64> = Vec::new();
    let mut sin_v: Vec<f64> = Vec::new();

    // Precompute trig tables per column/row for blazing speed even at 4K!
    let inv_w = 1.0 / w.max(1) as f64;
    let inv_h = 1.0 / h.max(1) as f64;
    let tau64 = std::f64::consts::TAU;
    let cu_tab: Vec<f64> = (0..w).map(|x| (((x as f64 + 0.5) * inv_w) * tau64).cos()).collect();
    let su_tab: Vec<f64> = (0..w).map(|x| (((x as f64 + 0.5) * inv_w) * tau64).sin()).collect();
    let cv_tab: Vec<f64> = (0..h).map(|y| (((y as f64 + 0.5) * inv_h) * tau64).cos()).collect();
    let sv_tab: Vec<f64> = (0..h).map(|y| (((y as f64 + 0.5) * inv_h) * tau64).sin()).collect();

    for y in 0..h {
        let cv = cv_tab[y];
        let sv = sv_tab[y];
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if !fg[idx] {
                continue;
            }
            let root = uf_find(&mut parent, idx as u32) as usize;
            let id = if root_to_id[root] == u32::MAX {
                let next = cos_u.len() as u32;
                root_to_id[root] = next;
                cos_u.push(0.0);
                sin_u.push(0.0);
                cos_v.push(0.0);
                sin_v.push(0.0);
                next
            } else {
                root_to_id[root]
            };
            labels[idx] = id;
            let iu = id as usize;
            cos_u[iu] += cu_tab[x];
            sin_u[iu] += su_tab[x];
            cos_v[iu] += cv;
            sin_v[iu] += sv;
        }
    }

    let num_islands = cos_u.len();
    let mut islands = Vec::with_capacity(num_islands);
    for k in 0..num_islands {
        let u_bar = (sin_u[k].atan2(cos_u[k]) / tau64).rem_euclid(1.0) as f32;
        let v_bar = (sin_v[k].atan2(cos_v[k]) / tau64).rem_euclid(1.0) as f32;
        // Resolution- and wrap-invariant deterministic hash from quantized circular centroid
        let qx = (u_bar * 4096.0).round() as i32;
        let qy = (v_bar * 4096.0).round() as i32;
        let inv_hash = crate::cpu::noise::hash2(qx, qy, 0x9e37_79b9);
        islands.push(IslandMeta {
            u_bar,
            v_bar,
            du_min: f32::INFINITY,
            du_max: f32::NEG_INFINITY,
            dv_min: f32::INFINITY,
            dv_max: f32::NEG_INFINITY,
            max_r: 1e-5,
            inv_hash,
        });
    }

    // Pass 4: Compute exact toroidal bounding boxes and max radius per island
    let inv_wf = 1.0 / w.max(1) as f32;
    let inv_hf = 1.0 / h.max(1) as f32;
    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_hf;
        let row = y * w;
        for x in 0..w {
            let id = labels[row + x];
            if id == u32::MAX {
                continue;
            }
            let u = (x as f32 + 0.5) * inv_wf;
            let meta = &mut islands[id as usize];
            let du = (u - meta.u_bar + 0.5).rem_euclid(1.0) - 0.5;
            let dv = (v - meta.v_bar + 0.5).rem_euclid(1.0) - 0.5;
            if du < meta.du_min { meta.du_min = du; }
            if du > meta.du_max { meta.du_max = du; }
            if dv < meta.dv_min { meta.dv_min = dv; }
            if dv > meta.dv_max { meta.dv_max = dv; }
            let r = (du * du + dv * dv).sqrt();
            if r > meta.max_r {
                meta.max_r = r;
            }
        }
    }

    FloodFillField {
        width: src.width,
        height: src.height,
        labels,
        islands,
    }
}

/// `flood_fill_random`: assigns a unique deterministic grayscale value in `[min_v, max_v]` per wrapped island.
pub fn flood_fill_random_from_field(
    field: &FloodFillField,
    min_v: f32,
    max_v: f32,
    seed: u32,
) -> ScalarBuf {
    let lo = min_v.clamp(0.0, 1.0);
    let hi = max_v.clamp(0.0, 1.0);
    let vals: Vec<f32> = field
        .islands
        .iter()
        .map(|isl| {
            let h = crate::cpu::noise::hash_u32(isl.inv_hash ^ seed.wrapping_mul(0x85eb_ca6b));
            lo + (hi - lo) * crate::cpu::noise::hash_f32(h)
        })
        .collect();
    let data = field
        .labels
        .iter()
        .map(|&id| if id == u32::MAX { 0.0 } else { vals[id as usize] })
        .collect();
    ScalarBuf {
        width: field.width,
        height: field.height,
        data,
    }
}

pub fn flood_fill_random(
    src: &ScalarBuf,
    threshold: f32,
    min_v: f32,
    max_v: f32,
    seed: u32,
) -> ScalarBuf {
    let field = build_flood_fill_field(src, threshold, false);
    flood_fill_random_from_field(&field, min_v, max_v, seed)
}

/// `flood_fill_gradient`: assigns a random-angle linear slope gradient normalized across each wrapped island.
pub fn flood_fill_gradient_from_field(
    field: &FloodFillField,
    angle_deg: f32,
    angle_var: f32,
    min_v: f32,
    max_v: f32,
    seed: u32,
) -> ScalarBuf {
    let w = field.width as usize;
    let h = field.height as usize;
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let base_rad = angle_deg.to_radians();
    let avar = angle_var.clamp(0.0, 1.0);
    let lo = min_v.clamp(0.0, 1.0);
    let hi = max_v.clamp(0.0, 1.0);

    let dirs: Vec<(f32, f32)> = field
        .islands
        .iter()
        .map(|isl| {
            let h0 = crate::cpu::noise::hash_u32(isl.inv_hash ^ seed.wrapping_mul(0xc2b2_ae35));
            let ang = base_rad + (crate::cpu::noise::hash_f32(h0) - 0.5) * TAU * avar;
            (ang.cos(), ang.sin())
        })
        .collect();

    let n_isl = field.islands.len();
    let mut p_min = vec![f32::INFINITY; n_isl];
    let mut p_max = vec![f32::NEG_INFINITY; n_isl];

    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        let row = y * w;
        for x in 0..w {
            let id = field.labels[row + x];
            if id == u32::MAX {
                continue;
            }
            let iu = id as usize;
            let u = (x as f32 + 0.5) * inv_w;
            let meta = field.islands[iu];
            let du = (u - meta.u_bar + 0.5).rem_euclid(1.0) - 0.5;
            let dv = (v - meta.v_bar + 0.5).rem_euclid(1.0) - 0.5;
            let (dx, dy) = dirs[iu];
            let proj = du * dx + dv * dy;
            if proj < p_min[iu] { p_min[iu] = proj; }
            if proj > p_max[iu] { p_max[iu] = proj; }
        }
    }

    let mut data = vec![0.0f32; w * h];
    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        let row = y * w;
        for x in 0..w {
            let id = field.labels[row + x];
            if id == u32::MAX {
                continue;
            }
            let iu = id as usize;
            let u = (x as f32 + 0.5) * inv_w;
            let meta = field.islands[iu];
            let du = (u - meta.u_bar + 0.5).rem_euclid(1.0) - 0.5;
            let dv = (v - meta.v_bar + 0.5).rem_euclid(1.0) - 0.5;
            let (dx, dy) = dirs[iu];
            let proj = du * dx + dv * dy;
            let span = (p_max[iu] - p_min[iu]).max(1e-6);
            let t = ((proj - p_min[iu]) / span).clamp(0.0, 1.0);
            data[row + x] = (lo + (hi - lo) * t).clamp(0.0, 1.0);
        }
    }

    ScalarBuf {
        width: field.width,
        height: field.height,
        data,
    }
}

pub fn flood_fill_gradient(
    src: &ScalarBuf,
    threshold: f32,
    angle_deg: f32,
    angle_var: f32,
    min_v: f32,
    max_v: f32,
    seed: u32,
) -> ScalarBuf {
    let field = build_flood_fill_field(src, threshold, false);
    flood_fill_gradient_from_field(&field, angle_deg, angle_var, min_v, max_v, seed)
}

/// `flood_fill_bbox`: per-island normalized radial center-distance or bounding-box coordinate (`radial|box|u|v`).
pub fn flood_fill_bbox_from_field(
    field: &FloodFillField,
    mode: &str,
    invert_val: bool,
) -> ScalarBuf {
    let w = field.width as usize;
    let h = field.height as usize;
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let m: u8 = match mode.to_ascii_lowercase().as_str() {
        "box" | "rect" | "edge" => 1,
        "u" | "x" => 2,
        "v" | "y" => 3,
        _ => 0, // radial center-distance (1.0 at center, 0.0 at perimeter)
    };

    let mut data = vec![0.0f32; w * h];
    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        let row = y * w;
        for x in 0..w {
            let id = field.labels[row + x];
            if id == u32::MAX {
                continue;
            }
            let u = (x as f32 + 0.5) * inv_w;
            let meta = field.islands[id as usize];
            let du = (u - meta.u_bar + 0.5).rem_euclid(1.0) - 0.5;
            let dv = (v - meta.v_bar + 0.5).rem_euclid(1.0) - 0.5;
            let nx = ((du - meta.du_min) / (meta.du_max - meta.du_min).max(1e-6)).clamp(0.0, 1.0);
            let ny = ((dv - meta.dv_min) / (meta.dv_max - meta.dv_min).max(1e-6)).clamp(0.0, 1.0);
            let mut out = match m {
                1 => (nx.min(1.0 - nx).min(ny).min(1.0 - ny) * 2.0).clamp(0.0, 1.0),
                2 => nx,
                3 => ny,
                _ => (1.0 - (du * du + dv * dv).sqrt() / meta.max_r.max(1e-6)).clamp(0.0, 1.0),
            };
            if invert_val {
                out = 1.0 - out;
            }
            data[row + x] = out;
        }
    }
    ScalarBuf {
        width: field.width,
        height: field.height,
        data,
    }
}

pub fn flood_fill_bbox(src: &ScalarBuf, threshold: f32, mode: &str, invert_val: bool) -> ScalarBuf {
    let field = build_flood_fill_field(src, threshold, false);
    flood_fill_bbox_from_field(&field, mode, invert_val)
}

/// Load an external PNG image/heightmap and bilinearly resample it to `(width, height)`.
/// `mode`: `"rgb"`/`"color"` returns `NodeBuf::Color`; `"luma"` (default) returns `NodeBuf::Scalar`.
/// `linear`: if true, skips sRGB->linear decoding (for heightmaps/masks).
pub fn load_image_input(
    path: &str,
    mode: &str,
    linear: bool,
    width: u32,
    height: u32,
) -> Result<NodeBuf, String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, mode, linear, width, height);
        return Err("image_input filesystem I/O is unavailable on wasm32".to_string());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
    let raw_bytes =
        std::fs::read(path).map_err(|e| format!("image_input failed to read '{path}': {e}"))?;
    let dec = crate::export::png::decode_png(&raw_bytes)
        .map_err(|e| format!("image_input failed to decode PNG '{path}': {e}"))?;

    let is_rgb = matches!(mode.to_ascii_lowercase().as_str(), "rgb" | "color" | "rgba");
    let src_col = ColorBuf {
        width: dec.width,
        height: dec.height,
        data: dec
            .rgba
            .into_iter()
            .map(|p| {
                if linear {
                    p
                } else {
                    [
                        crate::image::srgb_to_linear(p[0]),
                        crate::image::srgb_to_linear(p[1]),
                        crate::image::srgb_to_linear(p[2]),
                        p[3],
                    ]
                }
            })
            .collect(),
    };

    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;

    if is_rgb {
        let out = parallel_rows_color(width, height, |x, y| {
            let u = (x as f32 + 0.5) * inv_w;
            let v = (y as f32 + 0.5) * inv_h;
            src_col.sample_bilinear(u, v)
        });
        Ok(NodeBuf::Color(out))
    } else {
        let src_s = src_col.to_scalar_luma();
        let out = parallel_rows_scalar(width, height, |x, y| {
            let u = (x as f32 + 0.5) * inv_w;
            let v = (y as f32 + 0.5) * inv_h;
            src_s.sample_bilinear(u, v)
        });
        Ok(NodeBuf::Scalar(out))
    }
    }
}

/// Exact RGB <-> HSL Color Grading filter: Hue rotation (degrees), Saturation multiplier,
/// Lightness offset, Contrast (around 0.5), and Exposure (EV stops), strictly clamped to [0, 1].
pub fn hsl_adjust(
    src: &ColorBuf,
    hue_deg: f32,
    sat: f32,
    light: f32,
    contrast: f32,
    exposure: f32,
) -> ColorBuf {
    let h_shift = hue_deg / 360.0;
    let s_mul = sat.clamp(0.0, 3.0);
    let l_off = light.clamp(-1.0, 1.0);
    let con = contrast.clamp(0.0, 4.0);
    let exp_mul = 2.0f32.powf(exposure.clamp(-4.0, 4.0));

    parallel_rows_color(src.width, src.height, |x, y| {
        let p = src.data[(y * src.width + x) as usize];
        let r = p[0].clamp(0.0, 1.0);
        let g = p[1].clamp(0.0, 1.0);
        let b = p[2].clamp(0.0, 1.0);

        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let d = max_c - min_c;
        let l = 0.5 * (max_c + min_c);

        let s = if d < 1e-6 {
            0.0
        } else {
            (d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6)).clamp(0.0, 1.0)
        };
        let h = if d < 1e-6 {
            0.0
        } else if (max_c - r).abs() < 1e-6 {
            ((g - b) / d).rem_euclid(6.0) / 6.0
        } else if (max_c - g).abs() < 1e-6 {
            ((b - r) / d + 2.0) / 6.0
        } else {
            ((r - g) / d + 4.0) / 6.0
        };

        let h2 = (h + h_shift).rem_euclid(1.0);
        let s2 = (s * s_mul).clamp(0.0, 1.0);
        let l2 = (l + l_off).clamp(0.0, 1.0);

        let c = (1.0 - (2.0 * l2 - 1.0).abs()) * s2;
        let hp = h2 * 6.0;
        let x_v = c * (1.0 - (hp.rem_euclid(2.0) - 1.0).abs());
        let m = l2 - 0.5 * c;
        let (r1, g1, b1) = if hp < 1.0 {
            (c, x_v, 0.0)
        } else if hp < 2.0 {
            (x_v, c, 0.0)
        } else if hp < 3.0 {
            (0.0, c, x_v)
        } else if hp < 4.0 {
            (0.0, x_v, c)
        } else if hp < 5.0 {
            (x_v, 0.0, c)
        } else {
            (c, 0.0, x_v)
        };

        let mut rr = ((r1 + m - 0.5) * con + 0.5) * exp_mul;
        let mut gg = ((g1 + m - 0.5) * con + 0.5) * exp_mul;
        let mut bb = ((b1 + m - 0.5) * con + 0.5) * exp_mul;
        rr = rr.clamp(0.0, 1.0);
        gg = gg.clamp(0.0, 1.0);
        bb = bb.clamp(0.0, 1.0);
        [rr, gg, bb, 1.0]
    })
}

/// Periodic 2D Morphological Filter (`dilate`, `erode`, `open`, `close`) with `disk` or `box` kernel (`1..=8` px).
/// Works seamlessly across all 4 torus boundaries on both Scalar masks and Color maps.
pub fn morphology(src: &NodeBuf, mode: &str, radius: u32, kernel: &str) -> NodeBuf {
    let r = radius.clamp(1, 8) as i32;
    let is_disk = !kernel.eq_ignore_ascii_case("box");

    let morph_step = |buf: &NodeBuf, is_erode: bool| -> NodeBuf {
        let mut offsets: Vec<(i32, i32)> = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
        let r2 = r * r;
        for oy in -r..=r {
            for ox in -r..=r {
                if !is_disk || ox * ox + oy * oy <= r2 {
                    offsets.push((ox, oy));
                }
            }
        }
        match buf {
            NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let mut acc = if is_erode { f32::INFINITY } else { f32::NEG_INFINITY };
                for &(ox, oy) in &offsets {
                    let v = s.get_wrap(xi + ox, yi + oy);
                    if is_erode {
                        if v < acc {
                            acc = v;
                        }
                    } else if v > acc {
                        acc = v;
                    }
                }
                acc.clamp(0.0, 1.0)
            })),
            NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let init = if is_erode { f32::INFINITY } else { f32::NEG_INFINITY };
                let mut acc = [init, init, init, 1.0];
                for &(ox, oy) in &offsets {
                    let p = c.get_wrap(xi + ox, yi + oy);
                    if is_erode {
                        acc[0] = acc[0].min(p[0]);
                        acc[1] = acc[1].min(p[1]);
                        acc[2] = acc[2].min(p[2]);
                    } else {
                        acc[0] = acc[0].max(p[0]);
                        acc[1] = acc[1].max(p[1]);
                        acc[2] = acc[2].max(p[2]);
                    }
                }
                [
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                    1.0,
                ]
            })),
        }
    };

    match mode.to_ascii_lowercase().as_str() {
        "erode" => morph_step(src, true),
        "open" => {
            let tmp = morph_step(src, true);
            morph_step(&tmp, false)
        }
        "close" => {
            let tmp = morph_step(src, false);
            morph_step(&tmp, true)
        }
        _ => morph_step(src, false), // dilate
    }
}

/// Periodic 1D Oriented Directional Motion Blur (`gaussian` or `box` kernel) on Scalar or Color maps.
pub fn dir_blur(
    src: &NodeBuf,
    angle_deg: f32,
    length: f32,
    samples: u32,
    kernel: &str,
) -> NodeBuf {
    let n = samples.clamp(3, 64) as usize;
    let len = length.clamp(0.001, 0.25);
    let rad = angle_deg.to_radians();
    let (sa, ca) = rad.sin_cos();
    let is_box = kernel.eq_ignore_ascii_case("box");

    let mut taps: Vec<(f32, f32, f32)> = Vec::with_capacity(n);
    let mut w_sum = 0.0f32;
    for k in 0..n {
        let t = (k as f32 / (n - 1) as f32) - 0.5;
        let wt = if is_box { 1.0 } else { (-4.5 * t * t).exp() };
        taps.push((ca * len * t, sa * len * t, wt));
        w_sum += wt;
    }
    let inv_wsum = 1.0 / w_sum.max(1e-6);

    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let u0 = x as f32 * inv_w;
                let v0 = y as f32 * inv_h;
                let mut acc = 0.0f32;
                for &(du, dv, wt) in &taps {
                    acc += s.sample_bilinear(u0 + du, v0 + dv) * wt;
                }
                (acc * inv_wsum).clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let u0 = x as f32 * inv_w;
                let v0 = y as f32 * inv_h;
                let mut acc = [0.0f32; 3];
                for &(du, dv, wt) in &taps {
                    let p = c.sample_bilinear(u0 + du, v0 + dv);
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                }
                [
                    (acc[0] * inv_wsum).clamp(0.0, 1.0),
                    (acc[1] * inv_wsum).clamp(0.0, 1.0),
                    (acc[2] * inv_wsum).clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Deliot & Heitz (2019) Hex-Tile Stochastic Seamless Tiling with variance-preserving blending.
/// Guarantees exact 4-way periodicity on [0, 1)^2 and breaks visible repetition on ANY photo or procedural texture!
pub fn stochastic_tile(
    src: &NodeBuf,
    scale: f32,
    rot_jitter: f32,
    blend: f32,
    seed: u32,
) -> NodeBuf {
    let px = (scale.round() as i32).clamp(2, 32);
    // Even vertical period ensures exact 4-way toroidal wrap of the staggered hex lattice!
    let py = (((px as f32 * 0.866_025_4).round() as i32).max(2) + 1) & !1;
    let rj = rot_jitter.clamp(0.0, 1.0);
    let p_exp = 1.0 + (1.0 - blend.clamp(0.05, 1.0)) * 3.0;
    let margin = (0.65 / px as f32).clamp(0.05, 0.38);
    let span = (1.0 - 2.0 * margin).max(0.1);

    let hex_uvs = |u: f32, v: f32| -> ([(f32, f32); 3], [f32; 3]) {
        let sx = u.rem_euclid(1.0) * px as f32;
        let sy = v.rem_euclid(1.0) * py as f32;
        let tx = sx - 0.5 * sy;
        let ty = sy;
        let ix = tx.floor() as i32;
        let iy = ty.floor() as i32;
        let fx = tx - ix as f32;
        let fy = ty - iy as f32;

        let (verts, raw_w) = if fx + fy <= 1.0 {
            ([(ix, iy), (ix + 1, iy), (ix, iy + 1)], [1.0 - fx - fy, fx, fy])
        } else {
            (
                [(ix + 1, iy + 1), (ix + 1, iy), (ix, iy + 1)],
                [fx + fy - 1.0, 1.0 - fy, 1.0 - fx],
            )
        };

        let w0 = raw_w[0].max(0.0).powf(p_exp);
        let w1 = raw_w[1].max(0.0).powf(p_exp);
        let w2 = raw_w[2].max(0.0).powf(p_exp);
        let wsum = (w0 + w1 + w2).max(1e-6);
        let weights = [w0 / wsum, w1 / wsum, w2 / wsum];

        let mut uvs = [(0.0f32, 0.0f32); 3];
        for k in 0..3 {
            let (vx, vy) = verts[k];
            // Exact toroidal lattice canonical wrapping:
            // shifting v -> v+1 shifts (vx, vy) -> (vx - py/2, vy + py)
            let q = vy.div_euclid(py);
            let jw = vy.rem_euclid(py);
            let iw = (vx + q * (py / 2)).rem_euclid(px);
            let h = crate::cpu::noise::hash2(iw, jw, seed);
            let h2 = crate::cpu::noise::hash_u32(h.wrapping_add(0x9e37_79b9));
            let h3 = crate::cpu::noise::hash_u32(h2.wrapping_add(0x85eb_ca6b));

            // Keep vertex origin inside safe interior [margin, 1-margin] so non-seamless source borders never appear!
            let ou = margin + crate::cpu::noise::hash_f32(h) * span;
            let ov = margin + crate::cpu::noise::hash_f32(h2) * span;
            let ang = (crate::cpu::noise::hash_f32(h3) - 0.5) * TAU * rj;
            let (sa, ca) = ang.sin_cos();

            // Local offset from vertex center in normalized tile space (continuous across torus seams!)
            let du = (sx - (vx as f32 + 0.5 * vy as f32)) / px as f32;
            let dv = (sy - vy as f32) / py as f32;
            let rdu = du * ca - dv * sa;
            let rdv = du * sa + dv * ca;
            uvs[k] = (
                (ou + rdu * 0.62).clamp(0.005, 0.995),
                (ov + rdv * 0.62).clamp(0.005, 0.995),
            );
        }
        (uvs, weights)
    };

    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let (uvs, w) = hex_uvs((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h);
                let c0 = s.sample_bilinear(uvs[0].0, uvs[0].1);
                let c1 = s.sample_bilinear(uvs[1].0, uvs[1].1);
                let c2 = s.sample_bilinear(uvs[2].0, uvs[2].1);
                let mu = (c0 + c1 + c2) * (1.0 / 3.0);
                let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-5);
                let val = mu + (w[0] * (c0 - mu) + w[1] * (c1 - mu) + w[2] * (c2 - mu)) / norm;
                val.clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let (uvs, w) = hex_uvs((x as f32 + 0.5) * inv_w, (y as f32 + 0.5) * inv_h);
                let c0 = c.sample_bilinear(uvs[0].0, uvs[0].1);
                let c1 = c.sample_bilinear(uvs[1].0, uvs[1].1);
                let c2 = c.sample_bilinear(uvs[2].0, uvs[2].1);
                let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-5);
                let mut out = [0.0f32; 4];
                for ch in 0..3 {
                    let mu = (c0[ch] + c1[ch] + c2[ch]) * (1.0 / 3.0);
                    let v = mu + (w[0] * (c0[ch] - mu) + w[1] * (c1[ch] - mu) + w[2] * (c2[ch] - mu)) / norm;
                    out[ch] = v.clamp(0.0, 1.0);
                }
                out[3] = 1.0;
                out
            }))
        }
    }
}

/// Substance-grade 2D Color Palette Lookup (`gradient_dynamic`):
/// Samples RGB colors from any 2D Color node `gradient` at `(src(x,y), v_pos)` for `axis=u`
/// or `(v_pos, src(x,y))` for `axis=v` using smooth bilinear wrap interpolation.
pub fn gradient_dynamic(src: &ScalarBuf, gradient: &ColorBuf, axis: &str, v_pos: f32) -> ColorBuf {
    let is_v = matches!(
        axis.to_ascii_lowercase().as_str(),
        "v" | "y" | "vertical"
    );
    let gw = gradient.width.max(1) as f32;
    let gh = gradient.height.max(1) as f32;
    let sc_x = (gw - 1.0) / gw;
    let sc_y = (gh - 1.0) / gh;

    parallel_rows_color(src.width, src.height, |x, y| {
        let t = src.data[(y * src.width + x) as usize].clamp(0.0, 1.0);
        let (u, v) = if is_v {
            (v_pos, t * sc_y)
        } else {
            (t * sc_x, v_pos)
        };
        let c = gradient.sample_bilinear(u, v);
        [
            c[0].clamp(0.0, 1.0),
            c[1].clamp(0.0, 1.0),
            c[2].clamp(0.0, 1.0),
            1.0,
        ]
    })
}

/// Posterize / Quantize + 4x4 Ordered Bayer Dithering + Smooth Step Transitions.
/// Works on both Scalar height/masks (terracing) and Color maps (stylized palette banding).
pub fn quantize(src: &NodeBuf, steps: u32, dither: f32, softness: f32) -> NodeBuf {
    const BAYER4: [f32; 16] = [
        0.0, 8.0, 2.0, 10.0,
        12.0, 4.0, 14.0, 6.0,
        3.0, 11.0, 1.0, 9.0,
        15.0, 7.0, 13.0, 5.0,
    ];
    let s = steps.clamp(2, 256) as f32;
    let n_m1 = (s - 1.0).max(1.0);
    let dith = dither.clamp(0.0, 1.0);
    let hw = 0.5 * softness.clamp(0.0, 1.0);

    let q_val = |v: f32, b: f32| -> f32 {
        let vd = (v + b * dith / s).clamp(0.0, 1.0);
        let p = (vd * s - 0.5).clamp(0.0, n_m1);
        let i = p.floor();
        let f = p - i;
        let blend_v = if hw < 1e-5 {
            if f >= 0.5 { 1.0 } else { 0.0 }
        } else {
            let t = ((f - (0.5 - hw)) / (2.0 * hw)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        ((i + blend_v) / n_m1).clamp(0.0, 1.0)
    };

    match src {
        NodeBuf::Scalar(buf) => NodeBuf::Scalar(parallel_rows_scalar(buf.width, buf.height, |x, y| {
            let b = (BAYER4[(((y & 3) << 2) | (x & 3)) as usize] + 0.5) / 16.0 - 0.5;
            q_val(buf.data[(y * buf.width + x) as usize], b)
        })),
        NodeBuf::Color(buf) => NodeBuf::Color(parallel_rows_color(buf.width, buf.height, |x, y| {
            let b = (BAYER4[(((y & 3) << 2) | (x & 3)) as usize] + 0.5) / 16.0 - 0.5;
            let p = buf.data[(y * buf.width + x) as usize];
            [q_val(p[0], b), q_val(p[1], b), q_val(p[2], b), 1.0]
        })),
    }
}

/// Exact O(N) periodic 2D Euclidean Distance Transform returning pixel distances to the nearest
/// `seed_mask == true` pixel on the torus. Returns `fallback_dist` everywhere if no seed exists.
fn edt_2d_periodic_px(w: u32, h: u32, seed_mask: &[bool], fallback_dist: f32) -> Vec<f32> {
    let wu = w as usize;
    let hu = h as usize;
    let n = wu * hu;
    if !seed_mask.iter().any(|&b| b) {
        return vec![fallback_dist; n];
    }
    const INF: f32 = 1e18;
    let mut g = vec![INF; n];
    for i in 0..n {
        if seed_mask[i] {
            g[i] = 0.0;
        }
    }

    // Horizontal pass
    let mut tmp = vec![0.0f32; n];
    for y in 0..hu {
        let row = y * wu;
        edt_1d_periodic(&g[row..row + wu], &mut tmp[row..row + wu]);
    }

    // Vertical pass
    let mut dist_px = vec![0.0f32; n];
    let mut col_in = vec![0.0f32; hu];
    let mut col_out = vec![0.0f32; hu];
    for x in 0..wu {
        for y in 0..hu {
            col_in[y] = tmp[y * wu + x];
        }
        edt_1d_periodic(&col_in, &mut col_out);
        for y in 0..hu {
            dist_px[y * wu + x] = col_out[y].max(0.0).sqrt();
        }
    }
    dist_px
}

/// Exact Torus-Periodic 2D Euclidean Distance Transform (`distance`, Felzenszwalb-Huttenlocher O(N)).
/// Modes:
/// - `outside` (default): `0` on foreground (`src >= threshold`), grows to `1` at `max_dist`.
/// - `inside`: `0` on background (`src < threshold`), grows to `1` at `max_dist` inside foreground.
/// - `signed`: `0.5` at boundary, `(0.5..=1.0]` inside foreground, `[0.0..0.5)` outside foreground.
pub fn distance_transform(src: &ScalarBuf, threshold: f32, max_dist: f32, mode: &str) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let thresh = threshold.clamp(0.001, 0.999);
    let max_d = (max_dist.clamp(0.002, 1.0) * w.max(h) as f32).max(1.0);
    let inv_max = 1.0 / max_d;

    let fg: Vec<bool> = src.data.iter().map(|&v| v >= thresh).collect();

    let data = match mode.to_ascii_lowercase().as_str() {
        "inside" | "in" => {
            let bg: Vec<bool> = fg.iter().map(|&b| !b).collect();
            let d_in = edt_2d_periodic_px(w, h, &bg, max_d);
            d_in.into_iter().map(|d| (d * inv_max).clamp(0.0, 1.0)).collect()
        }
        "signed" | "sdf" => {
            let bg: Vec<bool> = fg.iter().map(|&b| !b).collect();
            let d_out = edt_2d_periodic_px(w, h, &fg, max_d);
            let d_in = edt_2d_periodic_px(w, h, &bg, max_d);
            d_in.into_iter()
                .zip(d_out)
                .map(|(di, do_)| (0.5 + 0.5 * ((di - do_) * inv_max).clamp(-1.0, 1.0)).clamp(0.0, 1.0))
                .collect()
        }
        _ => {
            let d_out = edt_2d_periodic_px(w, h, &fg, max_d);
            d_out.into_iter().map(|d| (d * inv_max).clamp(0.0, 1.0)).collect()
        }
    };

    ScalarBuf {
        width: w,
        height: h,
        data,
    }
}

/// Periodic Perforated Plate / Halftone Dot Generator (`halftone`).
/// Snaps rotated grid basis to exact orthogonal integer lattice vectors `(kx, ky)` so any angle
/// tiles with 100% mathematical 4-way periodicity. Supports `circle`, `diamond`, and `line`.
#[allow(clippy::too_many_arguments)]
pub fn halftone(
    src: Option<&ScalarBuf>,
    width: u32,
    height: u32,
    cells: u32,
    shape: &str,
    angle_deg: f32,
    softness: f32,
    density: f32,
) -> ScalarBuf {
    let c_f = cells.clamp(2, 128) as f32;
    let (sa, ca) = angle_deg.to_radians().sin_cos();
    let mut kx = (c_f * ca).round() as i32;
    let ky = (c_f * sa).round() as i32;
    if kx == 0 && ky == 0 {
        kx = c_f as i32;
    }
    let kxf = kx as f32;
    let kyf = ky as f32;
    let soft = softness.clamp(0.005, 0.35);
    let dens = density.clamp(0.0, 1.0);
    let shape_id: u8 = match shape.to_ascii_lowercase().as_str() {
        "diamond" | "rhombus" => 1,
        "line" | "lines" | "stripe" | "stripes" => 2,
        _ => 0, // circle
    };
    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;

    parallel_rows_scalar(width, height, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let gx = u * kxf + v * kyf;
        let gy = -u * kyf + v * kxf;
        let lx = gx.rem_euclid(1.0) - 0.5;
        let ly = gy.rem_euclid(1.0) - 0.5;

        let val = src
            .map(|s| s.data[(y * width + x) as usize])
            .unwrap_or(dens)
            .clamp(0.0, 1.0);
        if val <= 1e-4 {
            return 0.0;
        }
        let d = match shape_id {
            1 => (lx.abs() + ly.abs()) - 0.52 * val.sqrt(),
            2 => ly.abs() - 0.48 * val,
            _ => (lx * lx + ly * ly).sqrt() - 0.48 * val.sqrt(),
        };
        let t = ((d + soft) / (2.0 * soft)).clamp(0.0, 1.0);
        let smooth_d = t * t * (3.0 - 2.0 * t);
        let gate = (val / 0.02).clamp(0.0, 1.0);
        ((1.0 - smooth_d) * gate).clamp(0.0, 1.0)
    })
}

/// Substance/Quixel industrial height-priority material blend (`height_blend`).
/// Competes `ma = ha + (1 - mask)` against `mb = hb + mask` across a contrast-sharpened
/// transition depth `depth = 0.005 + (1 - contrast) * 0.495`, allowing moss/snow/grime/rust
/// to settle physically into crevices before covering raised surfaces. Supports Scalar & Color.
pub fn height_blend(
    a: &NodeBuf,
    b: &NodeBuf,
    ha: &ScalarBuf,
    hb: &ScalarBuf,
    mask: Option<&ScalarBuf>,
    contrast: f32,
) -> NodeBuf {
    let w = ha.width;
    let h = ha.height;
    let depth = 0.005 + (1.0 - contrast.clamp(0.0, 1.0)) * 0.495;

    let weight_at = |idx: usize| -> f32 {
        let m = mask.map(|mb| mb.data[idx]).unwrap_or(0.5).clamp(0.0, 1.0);
        let ma = ha.data[idx].clamp(0.0, 1.0) + (1.0 - m);
        let mb = hb.data[idx].clamp(0.0, 1.0) + m;
        let top = ma.max(mb) - depth;
        let wa = (ma - top).max(0.0);
        let wb = (mb - top).max(0.0);
        (wb / (wa + wb).max(1e-6)).clamp(0.0, 1.0)
    };

    match (a, b) {
        (NodeBuf::Scalar(sa), NodeBuf::Scalar(sb)) => {
            NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
                let idx = (y * w + x) as usize;
                let t = weight_at(idx);
                (sa.data[idx] * (1.0 - t) + sb.data[idx] * t).clamp(0.0, 1.0)
            }))
        }
        _ => {
            let ca = a.as_color();
            let cb = b.as_color();
            NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
                let idx = (y * w + x) as usize;
                let t = weight_at(idx);
                let pa = ca.data[idx];
                let pb = cb.data[idx];
                [
                    (pa[0] * (1.0 - t) + pb[0] * t).clamp(0.0, 1.0),
                    (pa[1] * (1.0 - t) + pb[1] * t).clamp(0.0, 1.0),
                    (pa[2] * (1.0 - t) + pb[2] * t).clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Periodic 4-Quadrant Edge-Preserving Kuwahara Stylization Filter (`kuwahara`).
/// Evaluates mean and variance over 4 overlapping `(r+1)x(r+1)` torus-wrapping quadrants
/// and outputs the lowest-variance quadrant's mean — smoothing interior noise into painterly
/// brush plateaus while preserving crisp silhouette edges on both Scalar and Color maps.
pub fn kuwahara(src: &NodeBuf, radius: u32) -> NodeBuf {
    let r = radius.clamp(1, 8) as i32;
    let inv_n = 1.0 / ((r + 1) * (r + 1)) as f32;
    let bounds: [(i32, i32, i32, i32); 4] = [
        (-r, 0, -r, 0),
        (0, r, -r, 0),
        (-r, 0, 0, r),
        (0, r, 0, r),
    ];

    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
            let xi = x as i32;
            let yi = y as i32;
            let mut best_var = f32::INFINITY;
            let mut best_mean = 0.0f32;
            for &(x0, x1, y0, y1) in &bounds {
                let mut sum = 0.0f32;
                let mut sum2 = 0.0f32;
                for oy in y0..=y1 {
                    for ox in x0..=x1 {
                        let v = s.get_wrap(xi + ox, yi + oy);
                        sum += v;
                        sum2 += v * v;
                    }
                }
                let mean = sum * inv_n;
                let var = (sum2 * inv_n - mean * mean).max(0.0);
                if var < best_var - 1e-5 {
                    best_var = var;
                    best_mean = mean;
                }
            }
            best_mean.clamp(0.0, 1.0)
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
            let xi = x as i32;
            let yi = y as i32;
            let mut best_var = f32::INFINITY;
            let mut best_m = [0.0f32; 3];
            for &(x0, x1, y0, y1) in &bounds {
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut sr2 = 0.0f32;
                let mut sg2 = 0.0f32;
                let mut sb2 = 0.0f32;
                for oy in y0..=y1 {
                    for ox in x0..=x1 {
                        let p = c.get_wrap(xi + ox, yi + oy);
                        sr += p[0];
                        sg += p[1];
                        sb += p[2];
                        sr2 += p[0] * p[0];
                        sg2 += p[1] * p[1];
                        sb2 += p[2] * p[2];
                    }
                }
                let mr = sr * inv_n;
                let mg = sg * inv_n;
                let mb = sb * inv_n;
                let var = (sr2 * inv_n - mr * mr).max(0.0)
                    + (sg2 * inv_n - mg * mg).max(0.0)
                    + (sb2 * inv_n - mb * mb).max(0.0);
                if var < best_var - 1e-5 {
                    best_var = var;
                    best_m = [mr, mg, mb];
                }
            }
            [
                best_m[0].clamp(0.0, 1.0),
                best_m[1].clamp(0.0, 1.0),
                best_m[2].clamp(0.0, 1.0),
                1.0,
            ]
        })),
    }
}

/// Multi-Scale 4-Octave Isotropic Curvature Baker (`curvature_ms`):
/// Combines fine, medium, broad, and macro 8-tap isotropic ring Laplacians so `convex` edge-wear
/// and `concave` grime-cavity masks stay clean and alias-free from 512px to 4K/8K.
pub fn curvature_ms(src: &ScalarBuf, radius: f32, strength: f32, mode: &str) -> ScalarBuf {
    let w = src.width;
    let h = src.height;
    let base_px = (radius.clamp(0.002, 0.08) * w.max(h) as f32).max(1.0);
    let gain = strength.clamp(0.1, 10.0) * 3.2;
    let mode_id: u8 = match mode.to_ascii_lowercase().as_str() {
        "convex" | "edge_wear" | "ridge" => 1,
        "concave" | "cavity" | "valley" => 2,
        _ => 0, // both
    };

    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let scales: [(i32, i32, f32); 4] = [
        (
            (base_px * 0.5).round().max(1.0) as i32,
            (base_px * 0.5 * inv_s2).round().max(1.0) as i32,
            0.35,
        ),
        (
            base_px.round().max(1.0) as i32,
            (base_px * inv_s2).round().max(1.0) as i32,
            0.30,
        ),
        (
            (base_px * 2.2).round().max(2.0) as i32,
            (base_px * 2.2 * inv_s2).round().max(1.0) as i32,
            0.22,
        ),
        (
            (base_px * 4.5).round().max(4.0) as i32,
            (base_px * 4.5 * inv_s2).round().max(2.0) as i32,
            0.13,
        ),
    ];

    parallel_rows_scalar(w, h, |x, y| {
        let xi = x as i32;
        let yi = y as i32;
        let c = src.get_wrap(xi, yi);
        let mut lap = 0.0f32;
        for &(r, d, wt) in &scales {
            let avg = 0.125
                * (src.get_wrap(xi - r, yi)
                    + src.get_wrap(xi + r, yi)
                    + src.get_wrap(xi, yi - r)
                    + src.get_wrap(xi, yi + r)
                    + src.get_wrap(xi - d, yi - d)
                    + src.get_wrap(xi + d, yi - d)
                    + src.get_wrap(xi - d, yi + d)
                    + src.get_wrap(xi + d, yi + d));
            lap += (c - avg) * wt;
        }
        let v = lap * gain;
        match mode_id {
            1 => (v * 2.0).clamp(0.0, 1.0),
            2 => (-v * 2.0).clamp(0.0, 1.0),
            _ => (0.5 + v).clamp(0.0, 1.0),
        }
    })
}

/// Variance-Preserving Seamless Tiling Healer (`tile_heal`).
/// Eliminates visible 4-way boundary seams on arbitrary non-seamless inputs (photos or procedural maps)
/// while restoring transition-band contrast via Heitz-Neyret Variance-Preserving Blending
/// (`mu + sum(w_i * (c_i - mu)) / sqrt(sum(w_i^2))`).
/// Modes:
/// - `diamond` (default): 4-way half-period shifted partition-of-unity blend preserving the intact photo center
/// - `hex`: staggered toroidal hexagonal grid sampling breaking grid repetition
pub fn tile_heal(src: &NodeBuf, blend: f32, mode: &str, seed: u32) -> NodeBuf {
    let b = blend.clamp(0.05, 0.48);
    let is_hex = mode.eq_ignore_ascii_case("hex");

    // 1D odd-symmetric partition-of-unity window: w(0)=w(1)=0, w(0.5)=1, w(t)+w(t+0.5)==1 everywhere!
    let w1d = |t: f32| -> f32 {
        let d = (t.rem_euclid(1.0) - 0.5).abs();
        let lo = 0.25 - b * 0.5;
        let hi = 0.25 + b * 0.5;
        let x = ((hi - d) / (hi - lo).max(1e-5)).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };

    let hex_uvs = |u: f32, v: f32| -> ([(f32, f32); 3], [f32; 3]) {
        let px = 3i32;
        let py = 4i32;
        let p_exp = 1.0 + (1.0 - b * 2.0).clamp(0.0, 1.0) * 3.0;
        let sx = u.rem_euclid(1.0) * px as f32;
        let sy = v.rem_euclid(1.0) * py as f32;
        let tx = sx - 0.5 * sy;
        let ty = sy;
        let ix = tx.floor() as i32;
        let iy = ty.floor() as i32;
        let fx = tx - ix as f32;
        let fy = ty - iy as f32;

        let (verts, raw_w) = if fx + fy <= 1.0 {
            ([(ix, iy), (ix + 1, iy), (ix, iy + 1)], [1.0 - fx - fy, fx, fy])
        } else {
            (
                [(ix + 1, iy + 1), (ix + 1, iy), (ix, iy + 1)],
                [fx + fy - 1.0, 1.0 - fy, 1.0 - fx],
            )
        };
        let w0 = raw_w[0].max(0.0).powf(p_exp);
        let w1 = raw_w[1].max(0.0).powf(p_exp);
        let w2 = raw_w[2].max(0.0).powf(p_exp);
        let wsum = (w0 + w1 + w2).max(1e-6);
        let weights = [w0 / wsum, w1 / wsum, w2 / wsum];

        let mut uvs = [(0.0f32, 0.0f32); 3];
        for k in 0..3 {
            let (vx, vy) = verts[k];
            let q = vy.div_euclid(py);
            let jw = vy.rem_euclid(py);
            let iw = (vx + q * (py / 2)).rem_euclid(px);
            let h = crate::cpu::noise::hash2(iw, jw, seed);
            let h2 = crate::cpu::noise::hash_u32(h.wrapping_add(0x9e37_79b9));
            let ou = 0.22 + crate::cpu::noise::hash_f32(h) * 0.56;
            let ov = 0.22 + crate::cpu::noise::hash_f32(h2) * 0.56;
            let du = (sx - (vx as f32 + 0.5 * vy as f32)) / px as f32;
            let dv = (sy - vy as f32) / py as f32;
            uvs[k] = (
                (ou + du * 0.58).clamp(0.01, 0.99),
                (ov + dv * 0.58).clamp(0.01, 0.99),
            );
        }
        (uvs, weights)
    };

    match src {
        NodeBuf::Scalar(s) => {
            // Stratified 4x4 global mean (bit-exact match with WGSL!)
            let mut mu = 0.0f32;
            for j in 0..4 {
                for i in 0..4 {
                    mu += s.sample_bilinear((i as f32 + 0.5) * 0.25, (j as f32 + 0.5) * 0.25);
                }
            }
            mu *= 0.0625;
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;

            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let u = (x as f32 + 0.5) * inv_w;
                let v = (y as f32 + 0.5) * inv_h;
                if is_hex {
                    let (uvs, w) = hex_uvs(u, v);
                    let c0 = s.sample_bilinear(uvs[0].0, uvs[0].1);
                    let c1 = s.sample_bilinear(uvs[1].0, uvs[1].1);
                    let c2 = s.sample_bilinear(uvs[2].0, uvs[2].1);
                    let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-5);
                    let val = mu + (w[0] * (c0 - mu) + w[1] * (c1 - mu) + w[2] * (c2 - mu)) / norm;
                    val.clamp(0.0, 1.0)
                } else {
                    let wu = w1d(u);
                    let wv = w1d(v);
                    let wu1 = 1.0 - wu;
                    let wv1 = 1.0 - wv;
                    let w00 = wu * wv;
                    let w10 = wu1 * wv;
                    let w01 = wu * wv1;
                    let w11 = wu1 * wv1;
                    let u0 = x as f32 * inv_w;
                    let v0 = y as f32 * inv_h;
                    let c00 = s.sample_bilinear(u0, v0);
                    let c10 = s.sample_bilinear(u0 + 0.5, v0);
                    let c01 = s.sample_bilinear(u0, v0 + 0.5);
                    let c11 = s.sample_bilinear(u0 + 0.5, v0 + 0.5);
                    let norm = (w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11)
                        .sqrt()
                        .max(1e-5);
                    let val = mu
                        + (w00 * (c00 - mu)
                            + w10 * (c10 - mu)
                            + w01 * (c01 - mu)
                            + w11 * (c11 - mu))
                            / norm;
                    val.clamp(0.0, 1.0)
                }
            }))
        }
        NodeBuf::Color(c) => {
            let mut mu = [0.0f32; 3];
            for j in 0..4 {
                for i in 0..4 {
                    let p = c.sample_bilinear((i as f32 + 0.5) * 0.25, (j as f32 + 0.5) * 0.25);
                    mu[0] += p[0];
                    mu[1] += p[1];
                    mu[2] += p[2];
                }
            }
            mu[0] *= 0.0625;
            mu[1] *= 0.0625;
            mu[2] *= 0.0625;
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;

            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let u = (x as f32 + 0.5) * inv_w;
                let v = (y as f32 + 0.5) * inv_h;
                if is_hex {
                    let (uvs, w) = hex_uvs(u, v);
                    let c0 = c.sample_bilinear(uvs[0].0, uvs[0].1);
                    let c1 = c.sample_bilinear(uvs[1].0, uvs[1].1);
                    let c2 = c.sample_bilinear(uvs[2].0, uvs[2].1);
                    let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-5);
                    let mut out = [0.0f32; 4];
                    for ch in 0..3 {
                        let m = mu[ch];
                        out[ch] = (m
                            + (w[0] * (c0[ch] - m) + w[1] * (c1[ch] - m) + w[2] * (c2[ch] - m))
                                / norm)
                            .clamp(0.0, 1.0);
                    }
                    out[3] = 1.0;
                    out
                } else {
                    let wu = w1d(u);
                    let wv = w1d(v);
                    let wu1 = 1.0 - wu;
                    let wv1 = 1.0 - wv;
                    let w00 = wu * wv;
                    let w10 = wu1 * wv;
                    let w01 = wu * wv1;
                    let w11 = wu1 * wv1;
                    let u0 = x as f32 * inv_w;
                    let v0 = y as f32 * inv_h;
                    let c00 = c.sample_bilinear(u0, v0);
                    let c10 = c.sample_bilinear(u0 + 0.5, v0);
                    let c01 = c.sample_bilinear(u0, v0 + 0.5);
                    let c11 = c.sample_bilinear(u0 + 0.5, v0 + 0.5);
                    let norm = (w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11)
                        .sqrt()
                        .max(1e-5);
                    let mut out = [0.0f32; 4];
                    for ch in 0..3 {
                        let m = mu[ch];
                        out[ch] = (m
                            + (w00 * (c00[ch] - m)
                                + w10 * (c10[ch] - m)
                                + w01 * (c01[ch] - m)
                                + w11 * (c11[ch] - m))
                                / norm)
                            .clamp(0.0, 1.0);
                    }
                    out[3] = 1.0;
                    out
                }
            }))
        }
    }
}

/// 3-Way Filmic Color Balance (`color_balance`) with independent Shadows / Midtones / Highlights
/// RGB offsets weighted by smooth C¹ perceptual luminance bands and optional luminance preservation.
pub fn color_balance(
    src: &ColorBuf,
    shadow_rgb: [f32; 3],
    mid_rgb: [f32; 3],
    high_rgb: [f32; 3],
    preserve_luma: bool,
) -> ColorBuf {
    let sh = [
        shadow_rgb[0].clamp(-1.0, 1.0),
        shadow_rgb[1].clamp(-1.0, 1.0),
        shadow_rgb[2].clamp(-1.0, 1.0),
    ];
    let md = [
        mid_rgb[0].clamp(-1.0, 1.0),
        mid_rgb[1].clamp(-1.0, 1.0),
        mid_rgb[2].clamp(-1.0, 1.0),
    ];
    let hi = [
        high_rgb[0].clamp(-1.0, 1.0),
        high_rgb[1].clamp(-1.0, 1.0),
        high_rgb[2].clamp(-1.0, 1.0),
    ];
    parallel_rows_color(src.width, src.height, |x, y| {
        let p = src.data[(y * src.width + x) as usize];
        let r = p[0].clamp(0.0, 1.0);
        let g = p[1].clamp(0.0, 1.0);
        let b = p[2].clamp(0.0, 1.0);
        let l = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        let st = (1.0 - 2.0 * l).clamp(0.0, 1.0);
        let ws = st * st;
        let wm = 4.0 * l * (1.0 - l);
        let ht = (2.0 * l - 1.0).clamp(0.0, 1.0);
        let wh = ht * ht;

        let mut nr = (r + sh[0] * ws + md[0] * wm + hi[0] * wh).clamp(0.0, 1.0);
        let mut ng = (g + sh[1] * ws + md[1] * wm + hi[1] * wh).clamp(0.0, 1.0);
        let mut nb = (b + sh[2] * ws + md[2] * wm + hi[2] * wh).clamp(0.0, 1.0);

        if preserve_luma {
            let nl = 0.2126 * nr + 0.7152 * ng + 0.0722 * nb;
            if nl > 1e-4 {
                let sc = (l / nl).clamp(0.2, 5.0);
                nr = (nr * sc).clamp(0.0, 1.0);
                ng = (ng * sc).clamp(0.0, 1.0);
                nb = (nb * sc).clamp(0.0, 1.0);
            }
        }
        [nr, ng, nb, 1.0]
    })
}

/// Downhill + Gravity Semi-Lagrangian Flow Advection (`flow_warp`).
/// Advects `src` (Scalar or Color) along the torus-periodic downhill gradient of `guide`
/// combined with vertical `gravity`, accumulating multi-step streaks for rain stains,
/// rust drips below rivets, and lava/erosion flow trails.
pub fn flow_warp(
    src: &NodeBuf,
    guide: &ScalarBuf,
    strength: f32,
    steps: u32,
    gravity: f32,
) -> NodeBuf {
    let st = strength.clamp(0.0, 0.25);
    let n_steps = steps.clamp(1, 16);
    let grav = gravity.clamp(-2.0, 2.0);
    let step_len = st / n_steps as f32;
    let eps = 0.005f32;
    let inv_2eps = 1.0 / (2.0 * eps);

    let advect_step = |cu: &mut f32, cv: &mut f32| {
        let gx = (guide.sample_bilinear(*cu + eps, *cv) - guide.sample_bilinear(*cu - eps, *cv))
            * inv_2eps;
        let gy = (guide.sample_bilinear(*cu, *cv + eps) - guide.sample_bilinear(*cu, *cv - eps))
            * inv_2eps;
        let mut vx = gx;
        let mut vy = gy - grav;
        let mag = (vx * vx + vy * vy).sqrt();
        if mag > 1.0 {
            vx /= mag;
            vy /= mag;
        }
        *cu = (*cu + vx * step_len).rem_euclid(1.0);
        *cv = (*cv + vy * step_len).rem_euclid(1.0);
    };

    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let mut cu = x as f32 * inv_w;
                let mut cv = y as f32 * inv_h;
                let mut sum = s.sample_bilinear(cu, cv);
                let mut wsum = 1.0f32;
                let mut w_cur = 1.0f32;
                for _ in 0..n_steps {
                    advect_step(&mut cu, &mut cv);
                    w_cur *= 0.78;
                    sum += s.sample_bilinear(cu, cv) * w_cur;
                    wsum += w_cur;
                }
                (sum / wsum).clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let mut cu = x as f32 * inv_w;
                let mut cv = y as f32 * inv_h;
                let p0 = c.sample_bilinear(cu, cv);
                let mut sr = p0[0];
                let mut sg = p0[1];
                let mut sb = p0[2];
                let mut wsum = 1.0f32;
                let mut w_cur = 1.0f32;
                for _ in 0..n_steps {
                    advect_step(&mut cu, &mut cv);
                    w_cur *= 0.78;
                    let p = c.sample_bilinear(cu, cv);
                    sr += p[0] * w_cur;
                    sg += p[1] * w_cur;
                    sb += p[2] * w_cur;
                    wsum += w_cur;
                }
                [
                    (sr / wsum).clamp(0.0, 1.0),
                    (sg / wsum).clamp(0.0, 1.0),
                    (sb / wsum).clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Photo Delighting filter: removes uneven low-frequency cast shadows and specular hotspots
/// via two-scale high-pass illumination ratio while preserving global albedo brightness.
pub fn delight(src: &NodeBuf, radius: f32, strength: f32) -> NodeBuf {
    let r1 = radius.clamp(0.01, 0.08);
    let r2 = (r1 * 2.5).clamp(0.06, 0.1);
    let st = strength.clamp(0.0, 1.0);
    let luma = src.as_scalar();
    let l_blur = gaussian_blur(&luma, r1);
    let l_wide_1 = gaussian_blur(&l_blur, r2);
    let l_wide = gaussian_blur(&l_wide_1, r2);

    match src {
        NodeBuf::Scalar(s) => {
            let data = s
                .data
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let corr = ((l_wide.data[i] + 0.08) / (l_blur.data[i] + 0.08)).clamp(0.55, 1.85);
                    let scale = 1.0 + (corr - 1.0) * st;
                    (v * scale).clamp(0.0, 1.0)
                })
                .collect();
            NodeBuf::Scalar(ScalarBuf {
                width: s.width,
                height: s.height,
                data,
            })
        }
        NodeBuf::Color(c) => {
            let data = c
                .data
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let corr = ((l_wide.data[i] + 0.08) / (l_blur.data[i] + 0.08)).clamp(0.55, 1.85);
                    let scale = 1.0 + (corr - 1.0) * st;
                    [
                        (p[0] * scale).clamp(0.0, 1.0),
                        (p[1] * scale).clamp(0.0, 1.0),
                        (p[2] * scale).clamp(0.0, 1.0),
                        1.0,
                    ]
                })
                .collect();
            NodeBuf::Color(ColorBuf {
                width: c.width,
                height: c.height,
                data,
            })
        }
    }
}

/// Map a channel selector string (`r|g|b|luma|inv_r|inv_g|inv_b|inv_luma|zero|one`) to a
/// compact numeric code shared identically between CPU and WGSL GPU.
pub fn parse_channel_mix_mode(s: &str, default_code: u32) -> u32 {
    match s.trim().to_ascii_lowercase().as_str() {
        "r" | "red" => 0,
        "g" | "green" => 1,
        "b" | "blue" => 2,
        "luma" | "lum" | "y" | "gray" => 3,
        "inv_r" | "1-r" => 4,
        "inv_g" | "1-g" => 5,
        "inv_b" | "1-b" => 6,
        "inv_luma" | "inv_lum" => 7,
        "zero" | "0" => 8,
        "one" | "1" => 9,
        _ => default_code,
    }
}

#[inline]
fn pick_channel_mix(c: [f32; 4], mode: u32) -> f32 {
    let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    match mode {
        0 => c[0],
        1 => c[1],
        2 => c[2],
        3 => luma,
        4 => 1.0 - c[0],
        5 => 1.0 - c[1],
        6 => 1.0 - c[2],
        7 => 1.0 - luma,
        8 => 0.0,
        _ => 1.0,
    }
}

/// Color channel swizzle, luma extraction, per-channel inversion, and gain scaling (`channel_mix`).
pub fn channel_mix(
    src: &NodeBuf,
    r_mode: u32,
    g_mode: u32,
    b_mode: u32,
    gain_r: f32,
    gain_g: f32,
    gain_b: f32,
) -> ColorBuf {
    let gr = gain_r.clamp(0.0, 4.0);
    let gg = gain_g.clamp(0.0, 4.0);
    let gb = gain_b.clamp(0.0, 4.0);
    let (w, h) = match src {
        NodeBuf::Scalar(s) => (s.width, s.height),
        NodeBuf::Color(c) => (c.width, c.height),
    };
    parallel_rows_color(w, h, |x, y| {
        let p = match src {
            NodeBuf::Scalar(s) => {
                let v = s.data[(y * w + x) as usize];
                [v, v, v, 1.0]
            }
            NodeBuf::Color(c) => c.data[(y * w + x) as usize],
        };
        [
            (pick_channel_mix(p, r_mode) * gr).clamp(0.0, 1.0),
            (pick_channel_mix(p, g_mode) * gg).clamp(0.0, 1.0),
            (pick_channel_mix(p, b_mode) * gb).clamp(0.0, 1.0),
            1.0,
        ]
    })
}

/// Periodic sub-pixel chromatic dispersion / print misregistration (`chromatic_shift`):
/// Shifts R along `+(cos θ, sin θ) * offset`, B along `-(cos θ, sin θ) * offset`, and keeps G
/// centered via exact periodic bilinear sampling.
pub fn chromatic_shift(src: &NodeBuf, offset: f32, angle_deg: f32) -> ColorBuf {
    let off = offset.clamp(-0.25, 0.25);
    let rad = angle_deg.to_radians();
    let du = rad.cos() * off;
    let dv = rad.sin() * off;
    let (w, h) = match src {
        NodeBuf::Scalar(s) => (s.width, s.height),
        NodeBuf::Color(c) => (c.width, c.height),
    };
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    parallel_rows_color(w, h, |x, y| {
        let u = x as f32 * inv_w;
        let v = y as f32 * inv_h;
        match src {
            NodeBuf::Color(c) => {
                let cr = c.sample_bilinear(u + du, v + dv);
                let cg = c.sample_bilinear(u, v);
                let cb = c.sample_bilinear(u - du, v - dv);
                [
                    cr[0].clamp(0.0, 1.0),
                    cg[1].clamp(0.0, 1.0),
                    cb[2].clamp(0.0, 1.0),
                    1.0,
                ]
            }
            NodeBuf::Scalar(s) => [
                s.sample_bilinear(u + du, v + dv).clamp(0.0, 1.0),
                s.sample_bilinear(u, v).clamp(0.0, 1.0),
                s.sample_bilinear(u - du, v - dv).clamp(0.0, 1.0),
                1.0,
            ],
        }
    })
}

/// Seamless periodic toroidal vortex distortion (`swirl`) supporting both Scalar and Color buffers.
/// Uses a C1-smooth cubic falloff that reaches exact zero at `radius <= 0.5` so all 4 tile borders
/// remain strictly seamless.
pub fn swirl(
    src: &NodeBuf,
    strength: f32,
    radius: f32,
    cx: f32,
    cy: f32,
    tiles: u32,
) -> NodeBuf {
    let st = strength.clamp(-25.0, 25.0);
    let r = radius.clamp(0.02, 0.50);
    let tn = tiles.clamp(1, 8) as f32;
    let inv_tn = 1.0 / tn;
    let swirl_uv = |u: f32, v: f32| -> (f32, f32) {
        let lu = (u * tn - cx + 0.5).rem_euclid(1.0) - 0.5;
        let lv = (v * tn - cy + 0.5).rem_euclid(1.0) - 0.5;
        let d = (lu * lu + lv * lv).sqrt();
        if d < r {
            let q = (1.0 - d / r).clamp(0.0, 1.0);
            let w = q * q * (3.0 - 2.0 * q);
            let ang = st * w;
            let (s_a, c_a) = ang.sin_cos();
            let rlu = lu * c_a - lv * s_a;
            let rlv = lu * s_a + lv * c_a;
            (u + (rlu - lu) * inv_tn, v + (rlv - lv) * inv_tn)
        } else {
            (u, v)
        }
    };
    match src {
        NodeBuf::Scalar(s) => {
            let inv_w = 1.0 / s.width.max(1) as f32;
            let inv_h = 1.0 / s.height.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
                let (su, sv) = swirl_uv(x as f32 * inv_w, y as f32 * inv_h);
                s.sample_bilinear(su, sv).clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let inv_w = 1.0 / c.width.max(1) as f32;
            let inv_h = 1.0 / c.height.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
                let (su, sv) = swirl_uv(x as f32 * inv_w, y as f32 * inv_h);
                let p = c.sample_bilinear(su, sv);
                [
                    p[0].clamp(0.0, 1.0),
                    p[1].clamp(0.0, 1.0),
                    p[2].clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Directional bas-relief / embossing filter (`emboss`):
/// Evaluates symmetric periodic directional derivative along `(cos angle, sin angle)` and maps to
/// `[0, 1]` centered at `bias`.
pub fn emboss(src: &ScalarBuf, angle_deg: f32, strength: f32, bias: f32) -> ScalarBuf {
    let rad = angle_deg.to_radians();
    let inv_w = 1.0 / src.width.max(1) as f32;
    let inv_h = 1.0 / src.height.max(1) as f32;
    let du = rad.cos() * inv_w;
    let dv = rad.sin() * inv_h;
    let st = strength.clamp(0.0, 16.0) * 0.25;
    let b = bias.clamp(0.0, 1.0);
    parallel_rows_scalar(src.width, src.height, |x, y| {
        let u = x as f32 * inv_w;
        let v = y as f32 * inv_h;
        let hf = src.sample_bilinear(u + du, v + dv);
        let hb = src.sample_bilinear(u - du, v - dv);
        (b + (hf - hb) * st).clamp(0.0, 1.0)
    })
}

/// Slope Blur supporting both Scalar and Color inputs along the toroidal gradient of `slope`.
pub fn slope_blur_buf(
    src: &NodeBuf,
    slope: &ScalarBuf,
    intensity: f32,
    samples: u32,
    mode: &str,
) -> NodeBuf {
    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(slope_blur(s, slope, intensity, samples, mode)),
        NodeBuf::Color(c) => {
            let w = c.width;
            let h = c.height;
            let inv_w = 1.0 / w as f32;
            let inv_h = 1.0 / h as f32;
            let steps = samples.clamp(2, 32);
            let step_scale = intensity / steps as f32;
            let mode_code: u8 = match mode.to_ascii_lowercase().as_str() {
                "max" => 1,
                "blur" | "avg" => 2,
                _ => 0,
            };
            let w_f = w as f32;
            let h_f = h as f32;
            NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let mut cur_u = (x as f32 + 0.5) * inv_w;
                let mut cur_v = (y as f32 + 0.5) * inv_h;
                let p0 = c.get_wrap(xi, yi);
                let mut acc = [p0[0], p0[1], p0[2]];
                for _ in 0..steps {
                    let sx = (cur_u.rem_euclid(1.0) * w_f).floor() as i32;
                    let sy = (cur_v.rem_euclid(1.0) * h_f).floor() as i32;
                    let gx = slope.get_wrap(sx + 1, sy) - slope.get_wrap(sx - 1, sy);
                    let gy = slope.get_wrap(sx, sy + 1) - slope.get_wrap(sx, sy - 1);
                    cur_u += gx * step_scale * 10.0;
                    cur_v += gy * step_scale * 10.0;
                    let sv = c.sample_bilinear(cur_u, cur_v);
                    match mode_code {
                        0 => {
                            acc[0] = acc[0].min(sv[0]);
                            acc[1] = acc[1].min(sv[1]);
                            acc[2] = acc[2].min(sv[2]);
                        }
                        1 => {
                            acc[0] = acc[0].max(sv[0]);
                            acc[1] = acc[1].max(sv[1]);
                            acc[2] = acc[2].max(sv[2]);
                        }
                        _ => {
                            acc[0] += sv[0];
                            acc[1] += sv[1];
                            acc[2] += sv[2];
                        }
                    }
                }
                if mode_code == 2 {
                    let inv_n = 1.0 / (steps as f32 + 1.0);
                    [
                        (acc[0] * inv_n).clamp(0.0, 1.0),
                        (acc[1] * inv_n).clamp(0.0, 1.0),
                        (acc[2] * inv_n).clamp(0.0, 1.0),
                        1.0,
                    ]
                } else {
                    [
                        acc[0].clamp(0.0, 1.0),
                        acc[1].clamp(0.0, 1.0),
                        acc[2].clamp(0.0, 1.0),
                        1.0,
                    ]
                }
            }))
        }
    }
}

/// Mask-driven variable-radius isotropic Gaussian blur (`non_uniform_blur`):
/// Per-pixel radius `r_px = blur_map(x, y) * radius`. When `blur_map == 0`, returns exact original pixel.
pub fn non_uniform_blur(src: &NodeBuf, blur_map: &ScalarBuf, radius: f32) -> NodeBuf {
    let max_r = radius.clamp(0.0, 24.0);
    const RINGS: [f32; 3] = [0.35, 0.70, 1.00];
    let ring_w: [f32; 3] = [
        (-0.5 * (0.35_f32 / 0.52).powi(2)).exp(),
        (-0.5 * (0.70_f32 / 0.52).powi(2)).exp(),
        (-0.5 * (1.00_f32 / 0.52).powi(2)).exp(),
    ];
    let mut offsets = [(0.0_f32, 0.0_f32, 0.0_f32); 24];
    for r_idx in 0..3 {
        let rr = RINGS[r_idx];
        let wt = ring_w[r_idx];
        let base_a = r_idx as f32 * (std::f32::consts::PI / 12.0);
        for k in 0..8 {
            let ang = base_a + k as f32 * (std::f32::consts::TAU / 8.0);
            offsets[r_idx * 8 + k] = (ang.cos() * rr, ang.sin() * rr, wt);
        }
    }

    match src {
        NodeBuf::Scalar(s) => {
            let w = s.width;
            let h = s.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let r_px = blur_map.get_wrap(xi, yi).clamp(0.0, 1.0) * max_r;
                let center = s.get_wrap(xi, yi);
                if r_px <= 1e-4 {
                    return center.clamp(0.0, 1.0);
                }
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let rx = r_px * inv_w;
                let ry = r_px * inv_h;
                let mut acc = center;
                let mut wsum = 1.0_f32;
                for &(dx, dy, wt) in &offsets {
                    acc += s.sample_bilinear(u + dx * rx, v + dy * ry) * wt;
                    wsum += wt;
                }
                (acc / wsum).clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let w = c.width;
            let h = c.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let r_px = blur_map.get_wrap(xi, yi).clamp(0.0, 1.0) * max_r;
                let center = c.get_wrap(xi, yi);
                if r_px <= 1e-4 {
                    return [
                        center[0].clamp(0.0, 1.0),
                        center[1].clamp(0.0, 1.0),
                        center[2].clamp(0.0, 1.0),
                        1.0,
                    ];
                }
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let rx = r_px * inv_w;
                let ry = r_px * inv_h;
                let mut acc = [center[0], center[1], center[2]];
                let mut wsum = 1.0_f32;
                for &(dx, dy, wt) in &offsets {
                    let p = c.sample_bilinear(u + dx * rx, v + dy * ry);
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    wsum += wt;
                }
                let inv = 1.0 / wsum;
                [
                    (acc[0] * inv).clamp(0.0, 1.0),
                    (acc[1] * inv).clamp(0.0, 1.0),
                    (acc[2] * inv).clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Mask-driven variable-length oriented Gaussian blur (`non_uniform_dir_blur`):
/// Modulates directional streak blur length per pixel via `blur_map in [0, 1]`.
pub fn non_uniform_dir_blur(
    src: &NodeBuf,
    blur_map: &ScalarBuf,
    angle_deg: f32,
    length: f32,
    samples: u32,
) -> NodeBuf {
    let max_len = length.clamp(0.0, 0.25);
    let n = samples.clamp(3, 48);
    let rad = angle_deg.to_radians();
    let dir_u = rad.cos();
    let dir_v = rad.sin();
    let inv_nm1 = 1.0 / (n - 1) as f32;

    match src {
        NodeBuf::Scalar(s) => {
            let w = s.width;
            let h = s.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let eff_len = blur_map.get_wrap(xi, yi).clamp(0.0, 1.0) * max_len;
                if eff_len <= 1e-6 {
                    return s.get_wrap(xi, yi).clamp(0.0, 1.0);
                }
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let mut acc = 0.0_f32;
                let mut wsum = 0.0_f32;
                for i in 0..n {
                    let t = i as f32 * inv_nm1 * 2.0 - 1.0;
                    let wt = (-2.0 * t * t).exp();
                    acc += s.sample_bilinear(u + dir_u * eff_len * t, v + dir_v * eff_len * t) * wt;
                    wsum += wt;
                }
                (acc / wsum.max(1e-6)).clamp(0.0, 1.0)
            }))
        }
        NodeBuf::Color(c) => {
            let w = c.width;
            let h = c.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
                let xi = x as i32;
                let yi = y as i32;
                let eff_len = blur_map.get_wrap(xi, yi).clamp(0.0, 1.0) * max_len;
                if eff_len <= 1e-6 {
                    let p = c.get_wrap(xi, yi);
                    return [
                        p[0].clamp(0.0, 1.0),
                        p[1].clamp(0.0, 1.0),
                        p[2].clamp(0.0, 1.0),
                        1.0,
                    ];
                }
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for i in 0..n {
                    let t = i as f32 * inv_nm1 * 2.0 - 1.0;
                    let wt = (-2.0 * t * t).exp();
                    let p = c.sample_bilinear(u + dir_u * eff_len * t, v + dir_v * eff_len * t);
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    wsum += wt;
                }
                let inv = 1.0 / wsum.max(1e-6);
                [
                    (acc[0] * inv).clamp(0.0, 1.0),
                    (acc[1] * inv).clamp(0.0, 1.0),
                    (acc[2] * inv).clamp(0.0, 1.0),
                    1.0,
                ]
            }))
        }
    }
}

/// Threshold-gated unsharp mask (`unsharp_mask`):
/// Extracts high-frequency detail via 2-ring isotropic toroidal Gaussian low-pass subtraction and
/// boosts contrast only where `|detail| > threshold`, preserving flat/micro-noisy areas untouched.
pub fn unsharp_mask(src: &NodeBuf, radius: f32, amount: f32, threshold: f32) -> NodeBuf {
    let r_px = radius.clamp(0.0, 16.0);
    let amt = amount.clamp(0.0, 6.0);
    let thr = threshold.clamp(0.0, 0.5);
    if r_px <= 1e-4 || amt <= 1e-5 {
        return src.clone();
    }

    const RINGS: [f32; 2] = [0.5, 1.0];
    let ring_w: [f32; 2] = [
        (-0.5 * (0.5_f32 / 0.55).powi(2)).exp(),
        (-0.5 * (1.0_f32 / 0.55).powi(2)).exp(),
    ];
    let mut offsets = [(0.0_f32, 0.0_f32, 0.0_f32); 16];
    for r_idx in 0..2 {
        let rr = RINGS[r_idx];
        let wt = ring_w[r_idx];
        let base_a = r_idx as f32 * (std::f32::consts::PI / 8.0);
        for k in 0..8 {
            let ang = base_a + k as f32 * (std::f32::consts::TAU / 8.0);
            offsets[r_idx * 8 + k] = (ang.cos() * rr, ang.sin() * rr, wt);
        }
    }
    let wsum = 1.0 + 8.0 * (ring_w[0] + ring_w[1]);
    let inv_wsum = 1.0 / wsum;

    match src {
        NodeBuf::Scalar(s) => {
            let w = s.width;
            let h = s.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            let rx = r_px * inv_w;
            let ry = r_px * inv_h;
            NodeBuf::Scalar(parallel_rows_scalar(w, h, |x, y| {
                let c = s.get_wrap(x as i32, y as i32);
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let mut acc = c;
                for &(dx, dy, wt) in &offsets {
                    acc += s.sample_bilinear(u + dx * rx, v + dy * ry) * wt;
                }
                let diff = c - acc * inv_wsum;
                let mag = diff.abs();
                if mag <= thr {
                    c.clamp(0.0, 1.0)
                } else {
                    let excess = (mag - thr) / mag;
                    (c + diff * amt * excess).clamp(0.0, 1.0)
                }
            }))
        }
        NodeBuf::Color(c) => {
            let w = c.width;
            let h = c.height;
            let inv_w = 1.0 / w.max(1) as f32;
            let inv_h = 1.0 / h.max(1) as f32;
            let rx = r_px * inv_w;
            let ry = r_px * inv_h;
            NodeBuf::Color(parallel_rows_color(w, h, |x, y| {
                let p0 = c.get_wrap(x as i32, y as i32);
                let u = x as f32 * inv_w;
                let v = y as f32 * inv_h;
                let mut acc = [p0[0], p0[1], p0[2]];
                for &(dx, dy, wt) in &offsets {
                    let p = c.sample_bilinear(u + dx * rx, v + dy * ry);
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                }
                let d0 = p0[0] - acc[0] * inv_wsum;
                let d1 = p0[1] - acc[1] * inv_wsum;
                let d2 = p0[2] - acc[2] * inv_wsum;
                let mag = d0.abs().max(d1.abs()).max(d2.abs());
                if mag <= thr {
                    [
                        p0[0].clamp(0.0, 1.0),
                        p0[1].clamp(0.0, 1.0),
                        p0[2].clamp(0.0, 1.0),
                        1.0,
                    ]
                } else {
                    let g = amt * ((mag - thr) / mag);
                    [
                        (p0[0] + d0 * g).clamp(0.0, 1.0),
                        (p0[1] + d1 * g).clamp(0.0, 1.0),
                        (p0[2] + d2 * g).clamp(0.0, 1.0),
                        1.0,
                    ]
                }
            }))
        }
    }
}

/// Anti-aliased smooth stepped posterization (`posterize_smooth`):
/// Maps `[0, 1]` onto `levels` stepped bands with C1 Hermite transition width `softness`,
/// supporting both Scalar and Color buffers.
#[inline]
fn posterize_scalar_val(x: f32, levels: f32, softness: f32) -> f32 {
    let xc = x.clamp(0.0, 1.0);
    let nm1 = (levels.clamp(2.0, 64.0) - 1.0).max(1.0);
    let t = xc * nm1;
    if t >= nm1 {
        return 1.0;
    }
    let s = softness.clamp(0.0, 0.5);
    if s <= 1e-5 {
        return (t.round() / nm1).clamp(0.0, 1.0);
    }
    let k = t.floor();
    let f = t - k;
    let e0 = 0.5 - s;
    let e1 = 0.5 + s;
    let q = ((f - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    let blend = q * q * (3.0 - 2.0 * q);
    ((k + blend) / nm1).clamp(0.0, 1.0)
}

pub fn posterize_smooth(src: &NodeBuf, levels: f32, softness: f32) -> NodeBuf {
    let lv = levels.clamp(2.0, 64.0);
    let sf = softness.clamp(0.0, 0.5);
    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
            posterize_scalar_val(s.get_wrap(x as i32, y as i32), lv, sf)
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
            let p = c.get_wrap(x as i32, y as i32);
            [
                posterize_scalar_val(p[0], lv, sf),
                posterize_scalar_val(p[1], lv, sf),
                posterize_scalar_val(p[2], lv, sf),
                1.0,
            ]
        })),
    }
}

/// Multi-layer integer-lattice etched crosshatching (`crosshatch`):
/// Snaps each angular hatch layer onto an exact integer wave vector `(kx, ky)` so every angle is
/// 100% 4-way torus periodic. When `src` is provided, darker values progressively activate more layers.
pub fn crosshatch(
    src: Option<&ScalarBuf>,
    width: u32,
    height: u32,
    cells: f32,
    angle_deg: f32,
    layers: u32,
    line_width: f32,
) -> ScalarBuf {
    let w = src.map(|s| s.width).unwrap_or(width);
    let h = src.map(|s| s.height).unwrap_or(height);
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let c = cells.clamp(2.0, 128.0);
    let n_layers = layers.clamp(1, 4) as usize;
    let lw = line_width.clamp(0.03, 0.85);
    const LAYER_OFFSETS: [f32; 4] = [0.0, 90.0, 45.0, 135.0];

    let mut kv = [(1.0_f32, 0.0_f32); 4];
    for k in 0..n_layers {
        let rad = (angle_deg + LAYER_OFFSETS[k]).to_radians();
        let mut kx = (c * rad.cos()).round();
        let ky = (c * rad.sin()).round();
        if kx == 0.0 && ky == 0.0 {
            kx = 1.0;
        }
        kv[k] = (kx, ky);
    }

    parallel_rows_scalar(w, h, |x, y| {
        let u = (x as f32 + 0.5) * inv_w;
        let v = (y as f32 + 0.5) * inv_h;
        let val = src.map(|s| s.get_wrap(x as i32, y as i32).clamp(0.0, 1.0));
        let mut hatch = 0.0_f32;
        for (k, &(kx, ky)) in kv.iter().enumerate().take(n_layers) {
            let phase = (u * kx + v * ky).rem_euclid(1.0);
            let d = (phase - 0.5).abs() * 2.0;
            let e0 = (lw * 0.72).min(lw - 0.01).max(0.0);
            let q = ((d - e0) / (lw - e0).max(1e-4)).clamp(0.0, 1.0);
            let stroke = 1.0 - q * q * (3.0 - 2.0 * q);
            let act = if let Some(v_lum) = val {
                let thr = 1.0 - (k as f32 + 0.5) / (n_layers as f32 + 0.5);
                let tq = ((v_lum - (thr - 0.12)) / 0.24).clamp(0.0, 1.0);
                1.0 - tq * tq * (3.0 - 2.0 * tq)
            } else {
                1.0
            };
            let s_val = stroke * act;
            if s_val > hatch {
                hatch = s_val;
            }
        }
        let depth = if val.is_some() { 0.92 } else { 0.85 };
        (1.0 - hatch * depth).clamp(0.0, 1.0)
    })
}

/// Classic edge-preserving toroidal bilateral filter (`bilateral_blur`):
/// Weights neighbors by `exp(-d_spatial^2 / (2*sigma_s^2)) * exp(-d_range^2 / (2*sigma_r^2))`,
/// smoothing interior noise while preserving sharp high-contrast step edges on Scalar & Color buffers.
pub fn bilateral_blur(
    src: &NodeBuf,
    radius: u32,
    sigma_spatial: f32,
    sigma_range: f32,
) -> NodeBuf {
    let rad = radius.clamp(1, 6) as i32;
    let ss = sigma_spatial.clamp(0.25, 12.0);
    let sr = sigma_range.clamp(0.005, 2.0);
    let inv_2ss2 = 1.0 / (2.0 * ss * ss);
    let inv_2sr2 = 1.0 / (2.0 * sr * sr);

    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
            let xi = x as i32;
            let yi = y as i32;
            let c0 = s.get_wrap(xi, yi);
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let ws = (-((dx * dx + dy * dy) as f32) * inv_2ss2).exp();
                    let p = s.get_wrap(xi + dx, yi + dy);
                    let dr = p - c0;
                    let wr = (-(dr * dr) * inv_2sr2).exp();
                    let w = ws * wr;
                    acc += p * w;
                    wsum += w;
                }
            }
            (acc / wsum.max(1e-6)).clamp(0.0, 1.0)
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
            let xi = x as i32;
            let yi = y as i32;
            let c0 = c.get_wrap(xi, yi);
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let ws = (-((dx * dx + dy * dy) as f32) * inv_2ss2).exp();
                    let p = c.get_wrap(xi + dx, yi + dy);
                    let dr0 = p[0] - c0[0];
                    let dr1 = p[1] - c0[1];
                    let dr2 = p[2] - c0[2];
                    let dr2_avg = (dr0 * dr0 + dr1 * dr1 + dr2 * dr2) * (1.0 / 3.0);
                    let wr = (-dr2_avg * inv_2sr2).exp();
                    let w = ws * wr;
                    acc[0] += p[0] * w;
                    acc[1] += p[1] * w;
                    acc[2] += p[2] * w;
                    wsum += w;
                }
            }
            let inv = 1.0 / wsum.max(1e-6);
            [
                (acc[0] * inv).clamp(0.0, 1.0),
                (acc[1] * inv).clamp(0.0, 1.0),
                (acc[2] * inv).clamp(0.0, 1.0),
                1.0,
            ]
        })),
    }
}

/// Filmic ACES / Reinhard / Exposure tone mapping (`tonemap`):
/// Applies linear exposure scaling, smooth highlight roll-off (`aces`, `reinhard`, or `exposure`),
/// and pivot contrast around `0.5` on both Scalar and Color buffers.
#[inline]
fn tonemap_val(v: f32, mode_id: u32, exposure: f32, contrast: f32) -> f32 {
    let x = v.max(0.0) * exposure;
    let mapped = match mode_id {
        1 => x / (1.0 + x),
        2 => 1.0 - (-x).exp(),
        _ => (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
    };
    ((mapped.clamp(0.0, 1.0) - 0.5) * contrast + 0.5).clamp(0.0, 1.0)
}

pub fn tonemap(src: &NodeBuf, mode: &str, exposure: f32, contrast: f32) -> NodeBuf {
    let mode_id: u32 = match mode.to_ascii_lowercase().as_str() {
        "reinhard" => 1,
        "exposure" | "exp" => 2,
        _ => 0,
    };
    let exp_mul = exposure.clamp(0.05, 16.0);
    let con = contrast.clamp(0.1, 4.0);
    match src {
        NodeBuf::Scalar(s) => NodeBuf::Scalar(parallel_rows_scalar(s.width, s.height, |x, y| {
            tonemap_val(s.get_wrap(x as i32, y as i32), mode_id, exp_mul, con)
        })),
        NodeBuf::Color(c) => NodeBuf::Color(parallel_rows_color(c.width, c.height, |x, y| {
            let p = c.get_wrap(x as i32, y as i32);
            [
                tonemap_val(p[0], mode_id, exp_mul, con),
                tonemap_val(p[1], mode_id, exp_mul, con),
                tonemap_val(p[2], mode_id, exp_mul, con),
                1.0,
            ]
        })),
    }
}

/// Automatic dynamic-range normalization (`auto_levels`):
/// Stretches a Scalar or Color buffer's `[low_clip, high_clip]` quantile range cleanly onto
/// `[0.0, 1.0]` with full division-by-zero protection for flat/constant inputs.
pub fn auto_levels(src: &NodeBuf, low_clip: f32, high_clip: f32) -> NodeBuf {
    let lo_q = low_clip.clamp(0.0, 0.49);
    let hi_q = high_clip.clamp(0.51, 1.0);
    let exact_minmax = lo_q <= 1e-6 && hi_q >= 1.0 - 1e-6;

    let compute_bounds = |vals: &[f32]| -> (f32, f32) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in vals {
            if v.is_finite() {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
        }
        if !mn.is_finite() || !mx.is_finite() || (mx - mn) <= 1e-6 {
            return (mn, mx);
        }
        if exact_minmax {
            return (mn, mx);
        }
        const BINS: usize = 1024;
        let mut hist = [0u32; BINS];
        let inv_span = (BINS - 1) as f32 / (mx - mn);
        let mut total = 0u32;
        for &v in vals {
            if v.is_finite() {
                let b = (((v - mn) * inv_span).round() as usize).min(BINS - 1);
                hist[b] += 1;
                total += 1;
            }
        }
        if total == 0 {
            return (mn, mx);
        }
        let lo_target = (lo_q * total as f32).floor() as u32;
        let hi_target = ((hi_q * total as f32).ceil() as u32).max(1);
        let mut acc = 0u32;
        let mut lo_bin = 0usize;
        let mut hi_bin = BINS - 1;
        let mut got_lo = false;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if !got_lo && acc > lo_target {
                lo_bin = i;
                got_lo = true;
            }
            if acc >= hi_target {
                hi_bin = i;
                break;
            }
        }
        let lo_v = mn + (lo_bin as f32 / (BINS - 1) as f32) * (mx - mn);
        let hi_v = mn + (hi_bin as f32 / (BINS - 1) as f32) * (mx - mn);
        (lo_v, hi_v)
    };

    match src {
        NodeBuf::Scalar(s) => {
            let (lo, hi) = compute_bounds(&s.data);
            let span = hi - lo;
            let data = if !lo.is_finite() || !hi.is_finite() || span <= 1e-6 {
                s.data.iter().map(|&v| v.clamp(0.0, 1.0)).collect()
            } else {
                let inv = 1.0 / span;
                s.data.iter().map(|&v| ((v - lo) * inv).clamp(0.0, 1.0)).collect()
            };
            NodeBuf::Scalar(ScalarBuf {
                width: s.width,
                height: s.height,
                data,
            })
        }
        NodeBuf::Color(c) => {
            let mut rgb = Vec::with_capacity(c.data.len() * 3);
            for p in &c.data {
                rgb.push(p[0]);
                rgb.push(p[1]);
                rgb.push(p[2]);
            }
            let (lo, hi) = compute_bounds(&rgb);
            let span = hi - lo;
            let data = if !lo.is_finite() || !hi.is_finite() || span <= 1e-6 {
                c.data
                    .iter()
                    .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0), p[2].clamp(0.0, 1.0), 1.0])
                    .collect()
            } else {
                let inv = 1.0 / span;
                c.data
                    .iter()
                    .map(|p| {
                        [
                            ((p[0] - lo) * inv).clamp(0.0, 1.0),
                            ((p[1] - lo) * inv).clamp(0.0, 1.0),
                            ((p[2] - lo) * inv).clamp(0.0, 1.0),
                            1.0,
                        ]
                    })
                    .collect()
            };
            NodeBuf::Color(ColorBuf {
                width: c.width,
                height: c.height,
                data,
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

    #[test]
    fn test_torus_flood_fill_wraps_all_4_corners_into_single_seamless_island() {
        // Place ONE island split across all 4 corners (top-left, top-right, bottom-left, bottom-right)
        // plus ONE interior island in the center -> must detect EXACTLY 2 periodic islands!
        let (w, h) = (32u32, 32u32);
        let mut mask = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                let corner = (x < 5 || x >= w - 5) && (y < 5 || y >= h - 5);
                let center = (12..20).contains(&x) && (12..20).contains(&y);
                if corner || center {
                    mask.data[(y * w + x) as usize] = 1.0;
                }
            }
        }
        let field = build_flood_fill_field(&mask, 0.5, false);
        assert_eq!(field.islands.len(), 2, "4 wrapped corners must merge into 1 torus island + 1 center = 2");

        // All 4 corner pixels must receive the exact same random grayscale ID!
        let rand = flood_fill_random_from_field(&field, 0.2, 0.9, 42);
        let tl = rand.get_wrap(0, 0);
        let tr = rand.get_wrap(w as i32 - 1, 0);
        let bl = rand.get_wrap(0, h as i32 - 1);
        let br = rand.get_wrap(w as i32 - 1, h as i32 - 1);
        assert!((0.2..=0.9).contains(&tl));
        assert_eq!(tl, tr);
        assert_eq!(tl, bl);
        assert_eq!(tl, br);
        assert_eq!(rand.get_wrap(8, 8), 0.0); // background stays 0

        // Gradient across the wrapped corner island must vary smoothly without jump across x=0/x=W-1!
        let grad = flood_fill_gradient_from_field(&field, 0.0, 1.0, 0.1, 0.9, 7);
        let seam_diff = (grad.get_wrap(0, 0) - grad.get_wrap(w as i32 - 1, 0)).abs();
        assert!(seam_diff < 0.18, "wrapped island gradient jumped across x seam: {seam_diff}");
        assert!(grad.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        // Radial bbox on center island must peak near center (16, 16) and drop at perimeter (12, 12)
        let bbox = flood_fill_bbox_from_field(&field, "radial", false);
        assert!(bbox.get_wrap(16, 16) > 0.8);
        assert!(bbox.get_wrap(12, 12) < 0.3);
        let box_m = flood_fill_bbox_from_field(&field, "box", false);
        assert!(box_m.get_wrap(16, 16) > 0.8);
    }

    #[test]
    fn test_image_input_loads_and_resamples_png() {
        let tmp = std::env::temp_dir().join("rugor_unit_img_in.png");
        let pixels = vec![200u8, 100, 50, 200, 100, 50, 200, 100, 50, 200, 100, 50];
        let png = crate::export::png::encode_rgb8(2, 2, &pixels);
        std::fs::write(&tmp, png).unwrap();
        let path_str = tmp.to_string_lossy().to_string();

        let col = load_image_input(&path_str, "rgb", false, 16, 8).unwrap().as_color();
        assert_eq!((col.width, col.height), (16, 8));
        assert!(col.data[0][0] > col.data[0][1] && col.data[0][1] > col.data[0][2]);

        let lum = load_image_input(&path_str, "luma", true, 8, 8).unwrap().as_scalar();
        assert_eq!((lum.width, lum.height), (8, 8));
        assert!(lum.data[0] > 0.35 && lum.data[0] < 0.65);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_height_to_bent_normal_flat_wall_and_opengl_vs_directx() {
        // Flat plane -> bent normal must point straight up (0, 0, +1) -> [0.5, 0.5, 1.0]
        let flat = ScalarBuf::new(32, 32, 0.5);
        let bn_flat = height_to_bent_normal(&flat, 0.1, 12, 6, 1.2, 0.01, NormalFormat::OpenGl);
        let p0 = bn_flat.get_wrap(16, 16);
        assert!((p0[0] - 0.5).abs() < 1e-3 && (p0[1] - 0.5).abs() < 1e-3 && p0[2] > 0.99);

        // Tall wall on the right half (x >= 18): pixel at x=15 has wall to +X -> bent normal tilts LEFT (nx < 0 -> R < 0.5)
        let mut step = ScalarBuf::new(32, 32, 0.1);
        for y in 0..32 {
            for x in 18..28 {
                step.data[y * 32 + x] = 0.95;
            }
        }
        let bn_gl = height_to_bent_normal(&step, 0.25, 12, 8, 1.5, 0.01, NormalFormat::OpenGl);
        let bn_dx = height_to_bent_normal(&step, 0.25, 12, 8, 1.5, 0.01, NormalFormat::DirectX);
        let p_left = bn_gl.get_wrap(15, 16);
        assert!(p_left[0] < 0.45, "wall on +X must bend normal toward -X, got R={}", p_left[0]);
        // Unit length & exact Y mirror between OpenGL and DirectX
        for (a, b) in bn_gl.data.iter().zip(bn_dx.data.iter()) {
            let nx = a[0] * 2.0 - 1.0;
            let ny = a[1] * 2.0 - 1.0;
            let nz = a[2] * 2.0 - 1.0;
            assert!(((nx * nx + ny * ny + nz * nz).sqrt() - 1.0).abs() < 1e-3);
            assert!(nz > 0.1);
            assert!(((a[1] + b[1]) - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_multi_dir_warp_all_modes_scalar_and_color() {
        let sq = synthetic_square_buf(32, 32);
        let wm = crate::cpu::noise::run_parallel_scalar(32, 32, |_, _, u, v| {
            crate::cpu::noise::torus_simplex_2d(u, v, 4.0, 9)
        });
        let s_in = NodeBuf::Scalar(sq.clone());
        let c_in = NodeBuf::Color(sq.to_color());
        for mode in ["avg", "min", "max", "chain"] {
            let os = multi_dir_warp(&s_in, &wm, 0.04, 4, 15.0, mode).as_scalar();
            let oc = multi_dir_warp(&c_in, &wm, 0.04, 4, 15.0, mode).as_color();
            assert!(os.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            assert!(oc.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
        }
    }

    #[test]
    fn test_stochastic_tile_eliminates_seams_and_preserves_flat_color() {
        // 1. Flat constant input must stay identical (variance-preserving zero-drift)
        let flat_c = NodeBuf::Color(ColorBuf::new(32, 32, [0.42, 0.61, 0.28, 1.0]));
        let tiled_flat = stochastic_tile(&flat_c, 4.0, 0.5, 0.4, 11).as_color();
        for p in &tiled_flat.data {
            assert!((p[0] - 0.42).abs() < 1e-4 && (p[1] - 0.61).abs() < 1e-4 && (p[2] - 0.28).abs() < 1e-4);
        }

        // 2. Hard non-seamless linear gradient (massive jump at u=0/1 and v=0/1) -> becomes 4-way seamless!
        let (w, h) = (128u32, 128u32);
        let mut grad_s = ScalarBuf::new(w, h, 0.0);
        let mut grad_c = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let v = y as f32 / (h - 1) as f32;
                let idx = (y * w + x) as usize;
                grad_s.data[idx] = (0.15 + 0.7 * u).clamp(0.0, 1.0);
                grad_c.data[idx] = [0.2 + 0.65 * u, 0.2 + 0.65 * v, 0.4, 1.0];
            }
        }
        let ts = stochastic_tile(&NodeBuf::Scalar(grad_s), 4.0, 0.4, 0.55, 7).as_scalar();
        let tc = stochastic_tile(&NodeBuf::Color(grad_c), 4.0, 0.4, 0.55, 7).as_color();

        let seam_mse_s_x: f32 = (0..h)
            .map(|y| (ts.get_wrap(0, y as i32) - ts.get_wrap(w as i32 - 1, y as i32)).powi(2))
            .sum::<f32>()
            / h as f32;
        let seam_mse_s_y: f32 = (0..w)
            .map(|x| (ts.get_wrap(x as i32, 0) - ts.get_wrap(x as i32, h as i32 - 1)).powi(2))
            .sum::<f32>()
            / w as f32;
        assert!(seam_mse_s_x < 0.001, "scalar stochastic_tile X seam MSE too high: {seam_mse_s_x:.6}");
        assert!(seam_mse_s_y < 0.001, "scalar stochastic_tile Y seam MSE too high: {seam_mse_s_y:.6}");

        let seam_mse_c_x: f32 = (0..h)
            .map(|y| {
                let a = tc.get_wrap(0, y as i32);
                let b = tc.get_wrap(w as i32 - 1, y as i32);
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) / 3.0
            })
            .sum::<f32>()
            / h as f32;
        let seam_mse_c_y: f32 = (0..w)
            .map(|x| {
                let a = tc.get_wrap(x as i32, 0);
                let b = tc.get_wrap(x as i32, h as i32 - 1);
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) / 3.0
            })
            .sum::<f32>()
            / w as f32;
        assert!(seam_mse_c_x < 0.001, "color stochastic_tile X seam MSE too high: {seam_mse_c_x:.6}");
        assert!(seam_mse_c_y < 0.001, "color stochastic_tile Y seam MSE too high: {seam_mse_c_y:.6}");
    }

    #[test]
    fn test_delight_preserves_flat_and_lifts_cast_shadow() {
        let flat = NodeBuf::Color(ColorBuf::new(32, 32, [0.5, 0.4, 0.3, 1.0]));
        let dl_flat = delight(&flat, 0.05, 0.8).as_color();
        assert!((dl_flat.data[0][0] - 0.5).abs() < 1e-4);

        // Create a gray surface with a soft cast shadow dip in the center
        let (w, h) = (64u32, 64u32);
        let mut lit = ColorBuf::new(w, h, [0.55, 0.55, 0.55, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 32.0) / 10.0;
                let dy = (y as f32 - 32.0) / 10.0;
                let shadow = 1.0 - 0.55 * (-0.5 * (dx * dx + dy * dy)).exp();
                let v = 0.55 * shadow;
                lit.data[(y * w + x) as usize] = [v, v, v, 1.0];
            }
        }
        let orig_center = lit.get_wrap(32, 32)[0];
        let dl = delight(&NodeBuf::Color(lit), 0.06, 0.85).as_color();
        let new_center = dl.get_wrap(32, 32)[0];
        assert!(
            new_center > orig_center + 0.04,
            "delight should lift shadow dip: orig={orig_center:.4}, after={new_center:.4}"
        );
        assert!(dl.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
    }

    #[test]
    fn test_height_to_thickness_flat_ridge_pit_and_invert() {
        let flat = ScalarBuf::new(32, 32, 0.5);
        let th_flat = height_to_thickness(&flat, 0.08, 8, 6, 1.2, 0.01, false);
        assert!(th_flat.data.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        // Protruding narrow ridge peak on low slab -> peak must be thin (< 0.7), base remains thick (> 0.95)
        let mut ridge = ScalarBuf::new(64, 64, 0.1);
        for y in 29..35 {
            for x in 29..35 {
                ridge.data[y * 64 + x] = 0.95;
            }
        }
        let th = height_to_thickness(&ridge, 0.14, 10, 6, 1.6, 0.01, false);
        let th_inv = height_to_thickness(&ridge, 0.14, 10, 6, 1.6, 0.01, true);
        let peak_t = th.get_wrap(32, 32);
        let base_t = th.get_wrap(0, 0);
        assert!(peak_t < 0.72, "protruding ridge must be thin, got {peak_t}");
        assert!(base_t > 0.95, "flat base slab must stay thick, got {base_t}");
        assert!((th_inv.get_wrap(32, 32) - (1.0 - peak_t)).abs() < 1e-5);
    }

    #[test]
    fn test_normal_blend_rnm_udn_whiteout_unit_length_and_steep_detail() {
        // Steeply tilted base normal (nx=0.6, ny=0.0, nz=0.8) + detail tilt (nx=0.0, ny=0.6, nz=0.8)
        let base = ColorBuf::new(16, 16, [0.8, 0.5, 0.9, 1.0]);
        let flat_detail = ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]);
        let steep_detail = ColorBuf::new(16, 16, [0.5, 0.8, 0.9, 1.0]);

        for mode in ["rnm", "udn", "whiteout"] {
            // Flat detail must return base unchanged!
            let id_out = normal_blend(&base, &flat_detail, 1.0, mode);
            let p0 = id_out.data[0];
            assert!((p0[0] - 0.8).abs() < 1e-3 && (p0[1] - 0.5).abs() < 1e-3 && (p0[2] - 0.9).abs() < 1e-3);

            // Steep detail must remain unit-length, +Z, and preserve both X base & Y detail tilts!
            let out = normal_blend(&base, &steep_detail, 1.0, mode);
            for p in &out.data {
                let nx = p[0] * 2.0 - 1.0;
                let ny = p[1] * 2.0 - 1.0;
                let nz = p[2] * 2.0 - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                assert!((len - 1.0).abs() < 1e-4, "mode {mode} non-unit normal: {len}");
                assert!(nz > 0.05, "mode {mode} inverted Z: {nz}");
                assert!(nx > 0.35 && ny > 0.35, "mode {mode} lost steep tilt: ({nx}, {ny}, {nz})");
            }
        }
    }

    #[test]
    fn test_hsl_adjust_identity_hue_rotation_desat_and_bounds() {
        let sample = ColorBuf::new(8, 8, [0.8, 0.2, 0.2, 1.0]);
        // Identity: hue=0, sat=1, light=0, contrast=1, exposure=0
        let id = hsl_adjust(&sample, 0.0, 1.0, 0.0, 1.0, 0.0);
        assert!((id.data[0][0] - 0.8).abs() < 1e-4);
        assert!((id.data[0][1] - 0.2).abs() < 1e-4);
        assert!((id.data[0][2] - 0.2).abs() < 1e-4);

        // +120 deg rotates red -> green; +240 deg rotates red -> blue
        let g_rot = hsl_adjust(&sample, 120.0, 1.0, 0.0, 1.0, 0.0);
        assert!(g_rot.data[0][1] > 0.79 && g_rot.data[0][0] < 0.21 && g_rot.data[0][2] < 0.21);
        let b_rot = hsl_adjust(&sample, 240.0, 1.0, 0.0, 1.0, 0.0);
        assert!(b_rot.data[0][2] > 0.79 && b_rot.data[0][0] < 0.21 && b_rot.data[0][1] < 0.21);

        // Desaturation (sat=0) yields equal RGB grayscale equal to HSL lightness (0.5)
        let gray = hsl_adjust(&sample, 0.0, 0.0, 0.0, 1.0, 0.0);
        assert!((gray.data[0][0] - 0.5).abs() < 1e-4);
        assert!((gray.data[0][0] - gray.data[0][1]).abs() < 1e-5);
        assert!((gray.data[0][0] - gray.data[0][2]).abs() < 1e-5);

        // Contrast & Exposure stay strictly bounded in [0, 1]
        let hot = hsl_adjust(&sample, 30.0, 2.0, 0.3, 2.5, 2.0);
        assert!(hot.data.iter().all(|p| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]) && (0.0..=1.0).contains(&p[2])));
    }

    #[test]
    fn test_morphology_dilate_erode_open_close_and_periodic_wrap() {
        // 1. Dilate expands, Erode shrinks a centered 8x8 square
        let sq = synthetic_square_buf(32, 32); // 16x16 square in 32x32
        let sq_sum: f32 = sq.data.iter().sum();
        let dil = morphology(&NodeBuf::Scalar(sq.clone()), "dilate", 2, "disk").as_scalar();
        let ero = morphology(&NodeBuf::Scalar(sq.clone()), "erode", 2, "disk").as_scalar();
        let dil_sum: f32 = dil.data.iter().sum();
        let ero_sum: f32 = ero.data.iter().sum();
        assert!(dil_sum > sq_sum + 20.0, "dilate must expand mask: {dil_sum} vs {sq_sum}");
        assert!(ero_sum < sq_sum - 20.0, "erode must shrink mask: {ero_sum} vs {sq_sum}");

        // 2. Open removes isolated 1px white noise speckle while keeping main block
        let mut noisy = sq.clone();
        noisy.data[2 * 32 + 2] = 1.0; // isolated 1px white spike
        let opened = morphology(&NodeBuf::Scalar(noisy), "open", 1, "box").as_scalar();
        assert!(opened.get_wrap(2, 2) < 0.01, "open must remove 1px speckle");
        assert!(opened.get_wrap(16, 16) > 0.99, "open must keep interior block");

        // 3. Close fills isolated 1px black pinhole inside white block
        let mut pinhole = sq.clone();
        pinhole.data[16 * 32 + 16] = 0.0; // isolated 1px pinhole
        let closed = morphology(&NodeBuf::Scalar(pinhole), "close", 1, "box").as_scalar();
        assert!(closed.get_wrap(16, 16) > 0.99, "close must fill 1px pinhole");

        // 4. Periodic wrap: white pixel at x=0 dilates into x=31!
        let mut edge_dot = ScalarBuf::new(32, 32, 0.0);
        edge_dot.data[10 * 32] = 1.0;
        let wrap_dil = morphology(&NodeBuf::Scalar(edge_dot), "dilate", 2, "disk").as_scalar();
        assert!(wrap_dil.get_wrap(31, 10) > 0.99, "dilate must wrap across x=0/31 seam");
    }

    #[test]
    fn test_dir_blur_anisotropic_smoothing_preserves_perpendicular_edge() {
        // Horizontal band: rows 24..40 = 1.0, outside = 0.0 (sharp vertical edge at y=24, flat along X)
        // Plus vertical band: cols 24..40 = 1.0 (sharp horizontal edge at x=24)
        let mut h_band = ScalarBuf::new(64, 64, 0.0);
        let mut v_band = ScalarBuf::new(64, 64, 0.0);
        for y in 0..64 {
            for x in 0..64 {
                if (24..40).contains(&y) {
                    h_band.data[y * 64 + x] = 1.0;
                }
                if (24..40).contains(&x) {
                    v_band.data[y * 64 + x] = 1.0;
                }
            }
        }
        // Blur along X (angle=0): horizontal band stays razor sharp across Y (y=23->0.0, y=24->1.0)
        let hb_blur = dir_blur(&NodeBuf::Scalar(h_band), 0.0, 0.12, 17, "gaussian").as_scalar();
        assert!(hb_blur.get_wrap(32, 23) < 0.01 && hb_blur.get_wrap(32, 24) > 0.99);

        // Blur along X (angle=0): vertical band smears smoothly across x=24!
        let vb_blur = dir_blur(&NodeBuf::Scalar(v_band.clone()), 0.0, 0.12, 17, "box").as_scalar();
        assert!(vb_blur.get_wrap(24, 32) > 0.25 && vb_blur.get_wrap(24, 32) < 0.75);

        // Color dir_blur finite & bounded
        let c_blur = dir_blur(&NodeBuf::Color(v_band.to_color()), 45.0, 0.08, 12, "gaussian").as_color();
        assert!(c_blur.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
    }

    #[test]
    fn test_gradient_dynamic_horizontal_vertical_and_wrap() {
        // Horizontal ramp: Red (1,0,0) at x=0 -> Blue (0,0,1) at x=w-1; top half has G=0, bottom half has G=0.5
        let (w, h) = (32u32, 32u32);
        let mut pal = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let tx = x as f32 / (w - 1) as f32;
                let g = if y < h / 2 { 0.0 } else { 0.5 };
                pal.data[(y * w + x) as usize] = [1.0 - tx, g, tx, 1.0];
            }
        }
        // Scalar driver with known samples: 0.0, 0.5, 1.0
        let mut src = ScalarBuf::new(w, h, 0.5);
        src.data[0] = 0.0;
        src.data[1] = 0.5;
        src.data[2] = 1.0;

        let out_top = gradient_dynamic(&src, &pal, "u", 0.25);
        assert!((out_top.data[0][0] - 1.0).abs() < 1e-4 && out_top.data[0][2] < 1e-4);
        assert!((out_top.data[1][0] - 0.5).abs() < 1e-3 && (out_top.data[1][2] - 0.5).abs() < 1e-3);
        assert!(out_top.data[2][0] < 1e-4 && (out_top.data[2][2] - 1.0).abs() < 1e-4);
        assert!(out_top.data[1][1] < 1e-4, "top row v_pos=0.25 should have G=0");

        let out_bot = gradient_dynamic(&src, &pal, "u", 0.75);
        assert!((out_bot.data[1][1] - 0.5).abs() < 1e-3, "bottom row v_pos=0.75 should have G=0.5");

        // Vertical axis lookup: src=0 -> top (G=0), src=1 -> bottom (G=0.5)
        let out_v = gradient_dynamic(&src, &pal, "v", 0.0);
        assert!(out_v.data[0][1] < 1e-4 && (out_v.data[2][1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_quantize_steps_bayer_dither_and_softness_continuity() {
        let (w, h) = (64u32, 64u32);
        let mut ramp = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                ramp.data[(y * w + x) as usize] = x as f32 / (w - 1) as f32;
            }
        }
        // Hard 4-step quantize -> exactly 4 unique discrete levels {0, 1/3, 2/3, 1}
        let q4 = quantize(&NodeBuf::Scalar(ramp.clone()), 4, 0.0, 0.0).as_scalar();
        let mut uniq: Vec<i32> = q4.data.iter().map(|&v| (v * 1000.0).round() as i32).collect();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq, vec![0, 333, 667, 1000]);

        // Ordered Bayer dither stays strictly in [0, 1], keeps 0->0 and 1->1, and introduces 4x4 variation near boundary
        let qd = quantize(&NodeBuf::Scalar(ramp.clone()), 4, 1.0, 0.0).as_scalar();
        assert!(qd.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert_eq!(qd.get_wrap(0, 0), 0.0);
        assert_eq!(qd.get_wrap(63, 0), 1.0);
        let boundary_col: Vec<f32> = (0..4).map(|y| qd.get_wrap(16, y)).collect();
        let has_dither_spread = boundary_col.iter().any(|&v| v < 0.1) && boundary_col.iter().any(|&v| v > 0.25);
        assert!(has_dither_spread, "Bayer dither should alternate across step boundary: {boundary_col:?}");

        // Softness continuity: max step jump between adjacent ramp columns drops dramatically vs hard steps
        let qs = quantize(&NodeBuf::Scalar(ramp.clone()), 4, 0.0, 0.85).as_scalar();
        let max_jump_hard = (0..63).map(|x| (q4.get_wrap(x + 1, 0) - q4.get_wrap(x, 0)).abs()).fold(0.0f32, f32::max);
        let max_jump_soft = (0..63).map(|x| (qs.get_wrap(x + 1, 0) - qs.get_wrap(x, 0)).abs()).fold(0.0f32, f32::max);
        assert!(max_jump_soft < max_jump_hard * 0.35, "softness must smooth transitions: soft={max_jump_soft} vs hard={max_jump_hard}");
        // Strictly monotonic along increasing ramp
        for x in 0..63 {
            assert!(qs.get_wrap(x + 1, 0) + 1e-6 >= qs.get_wrap(x, 0));
        }
    }

    #[test]
    fn test_curvature_ms_both_convex_concave_peaks_and_valleys() {
        // Flat surface -> both=0.5, convex=0.0, concave=0.0
        let flat = ScalarBuf::new(32, 32, 0.5);
        assert!((curvature_ms(&flat, 0.02, 1.5, "both").data[0] - 0.5).abs() < 1e-5);
        assert!(curvature_ms(&flat, 0.02, 1.5, "convex").data[0] < 1e-5);
        assert!(curvature_ms(&flat, 0.02, 1.5, "concave").data[0] < 1e-5);

        // Surface with a bright protruding peak at (16, 16) and a recessed valley at (48, 48)
        let mut terrain = ScalarBuf::new(64, 64, 0.5);
        for y in 0..64i32 {
            for x in 0..64i32 {
                let dp = (((x - 16) * (x - 16) + (y - 16) * (y - 16)) as f32).sqrt();
                let dv = (((x - 48) * (x - 48) + (y - 48) * (y - 48)) as f32).sqrt();
                let peak = 0.45 * (-dp * dp / 14.0).exp();
                let pit = 0.45 * (-dv * dv / 14.0).exp();
                terrain.data[(y as usize) * 64 + x as usize] = (0.5 + peak - pit).clamp(0.0, 1.0);
            }
        }
        let both = curvature_ms(&terrain, 0.025, 2.0, "both");
        let conv = curvature_ms(&terrain, 0.025, 2.0, "convex");
        let conc = curvature_ms(&terrain, 0.025, 2.0, "concave");

        assert!(both.get_wrap(16, 16) > 0.70, "both must be > 0.5 on peak");
        assert!(both.get_wrap(48, 48) < 0.30, "both must be < 0.5 in valley");
        assert!(conv.get_wrap(16, 16) > 0.45 && conv.get_wrap(48, 48) < 0.01, "convex must isolate peak");
        assert!(conc.get_wrap(48, 48) > 0.45 && conc.get_wrap(16, 16) < 0.01, "concave must isolate valley");
    }

    #[test]
    fn test_kuwahara_preserves_sharp_edge_smooths_noise_and_wraps() {
        // Construct a half-bright / half-dark step edge at x=32 with interior high-frequency noise
        let (w, h) = (64u32, 64u32);
        let mut s = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                let base = if x < 32 { 0.2f32 } else { 0.8f32 };
                let jitter = if (x ^ y) & 1 == 0 { 0.08f32 } else { -0.08f32 };
                s.data[(y * w + x) as usize] = (base + jitter).clamp(0.0, 1.0);
            }
        }
        let k = kuwahara(&NodeBuf::Scalar(s.clone()), 3).as_scalar();
        assert!(k.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        // Sharp step edge across x=31 -> x=32 stays crisp (> 0.5 jump, unlike blur!)
        let edge_jump = (k.get_wrap(32, 16) - k.get_wrap(31, 16)).abs();
        assert!(edge_jump > 0.50, "kuwahara must preserve sharp edge jump, got {edge_jump}");

        // Interior noise variance drops dramatically vs input
        let mut in_var = 0.0f32;
        let mut out_var = 0.0f32;
        for y in 8..24 {
            for x in 8..24 {
                in_var += (s.get_wrap(x, y) - 0.2).powi(2);
                out_var += (k.get_wrap(x, y) - 0.2).powi(2);
            }
        }
        assert!(out_var < in_var * 0.12, "kuwahara must smooth interior noise: out={out_var} vs in={in_var}");

        // Periodic seam wrap: edge at x=0/63 also stays crisp!
        let wrap_jump = (k.get_wrap(63, 16) - k.get_wrap(0, 16)).abs();
        assert!(wrap_jump > 0.50, "kuwahara must preserve periodic wrap edge, got {wrap_jump}");

        // Color Kuwahara finite & bounded
        let kc = kuwahara(&NodeBuf::Color(s.to_color()), 3).as_color();
        assert!(kc.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
    }

    #[test]
    fn test_height_blend_crevice_priority_and_contrast_sharpness() {
        // Layer A = raised brick (ha=0.85) with recessed mortar crevice (ha=0.10)
        // Layer B = moss/grit (hb=0.50), uniform mask = 0.50
        let (w, h) = (16u32, 16u32);
        let a_col = NodeBuf::Color(ColorBuf::new(w, h, [0.8, 0.2, 0.2, 1.0]));
        let b_col = NodeBuf::Color(ColorBuf::new(w, h, [0.2, 0.7, 0.2, 1.0]));
        let mut ha = ScalarBuf::new(w, h, 0.85);
        for x in 0..w {
            ha.data[(8 * w + x) as usize] = 0.10; // recessed mortar row
        }
        let hb = ScalarBuf::new(w, h, 0.50);
        let mask = ScalarBuf::new(w, h, 0.50);

        // High contrast (0.95): crevice is 100% Layer B (moss), raised brick is 100% Layer A (brick)!
        let sharp = height_blend(&a_col, &b_col, &ha, &hb, Some(&mask), 0.95).as_color();
        let on_brick = sharp.get_wrap(4, 2);
        let in_mortar = sharp.get_wrap(4, 8);
        assert!(on_brick[0] > 0.79 && on_brick[1] < 0.21, "raised brick must stay pure A: {on_brick:?}");
        assert!(in_mortar[1] > 0.69 && in_mortar[0] < 0.21, "crevice must fill with pure B: {in_mortar:?}");

        // Contrast 0.0 (soft) produces intermediate blending vs contrast 1.0 (hard step)
        let mut ha_ramp = ScalarBuf::new(w, h, 0.0);
        for x in 0..w {
            ha_ramp.data[x as usize] = x as f32 / (w - 1) as f32;
        }
        let sa = NodeBuf::Scalar(ScalarBuf::new(w, h, 0.0));
        let sb = NodeBuf::Scalar(ScalarBuf::new(w, h, 1.0));
        let soft_s = height_blend(&sa, &sb, &ha_ramp, &hb, Some(&mask), 0.0).as_scalar();
        let hard_s = height_blend(&sa, &sb, &ha_ramp, &hb, Some(&mask), 1.0).as_scalar();
        let soft_mid = soft_s.get_wrap(7, 0);
        let hard_mid = hard_s.get_wrap(7, 0);
        assert!(soft_mid > 0.1 && soft_mid < 0.9, "soft contrast should blend smoothly: {soft_mid}");
        assert!(!(0.05..=0.95).contains(&hard_mid), "contrast=1.0 should snap sharply: {hard_mid}");
    }

    #[test]
    fn test_distance_exact_analytical_euclidean_torus_and_signed() {
        // Single seed pixel at (2, 2) on a 64x64 torus -> test exact analytical sqrt(dx^2 + dy^2)
        // including shortest cross-seam wrap! (e.g. pixel (62, 2) has wrap dx = 4, NOT 60!)
        let (w, h) = (64u32, 64u32);
        let mut dot = ScalarBuf::new(w, h, 0.0);
        dot.data[(2 * w + 2) as usize] = 1.0;

        let max_dist = 0.5; // 32 px
        let max_px = max_dist * 64.0;
        let d_out = distance_transform(&dot, 0.5, max_dist, "outside");

        // Exact analytical check across the entire 64x64 torus!
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let dx = (x - 2).abs().min(64 - (x - 2).abs()) as f32;
                let dy = (y - 2).abs().min(64 - (y - 2).abs()) as f32;
                let expected = ((dx * dx + dy * dy).sqrt() / max_px).clamp(0.0, 1.0);
                let got = d_out.get_wrap(x, y);
                assert!(
                    (got - expected).abs() < 1e-4,
                    "EDT mismatch at ({x},{y}): got={got} expected={expected}"
                );
            }
        }

        // Check `inside` and `signed` modes on a 16x16 centered square
        let sq = synthetic_square_buf(64, 64);
        let d_in = distance_transform(&sq, 0.5, 0.25, "inside");
        let d_sdf = distance_transform(&sq, 0.5, 0.25, "signed");
        assert_eq!(d_in.get_wrap(0, 0), 0.0);
        assert!(d_in.get_wrap(32, 32) > 0.9, "center of square must have high inside distance");
        assert!(d_sdf.get_wrap(32, 32) > 0.9, "signed interior > 0.5");
        assert!(d_sdf.get_wrap(0, 0) < 0.1, "signed exterior < 0.5");
    }

    #[test]
    fn test_halftone_monotonic_area_shapes_and_periodic_angles() {
        let (w, h) = (64u32, 64u32);
        for shape in ["circle", "diamond", "line"] {
            let mut prev_cov = -1.0f32;
            for &dens in &[0.0f32, 0.2, 0.5, 0.8, 1.0] {
                let src = ScalarBuf::new(w, h, dens);
                let out = halftone(Some(&src), w, h, 8, shape, 30.0, 0.03, dens);
                let cov: f32 = out.data.iter().sum::<f32>() / out.data.len() as f32;
                assert!(
                    cov > prev_cov,
                    "halftone {shape} coverage must increase monotonically: dens={dens} cov={cov} prev={prev_cov}"
                );
                prev_cov = cov;
            }
            // Standalone generator mode (src=None) at 45 deg stays finite and 100% periodic!
            let ht_gen = halftone(None, w, h, 8, shape, 45.0, 0.04, 0.45);
            assert!(ht_gen.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            let seam_x: f32 = (0..h as i32)
                .map(|y| (ht_gen.get_wrap(0, y) - ht_gen.get_wrap(63, y)).powi(2))
                .sum::<f32>()
                / h as f32;
            let int_x: f32 = (0..h as i32)
                .map(|y| (ht_gen.get_wrap(1, y) - ht_gen.get_wrap(0, y)).powi(2))
                .sum::<f32>()
                / h as f32;
            assert!(
                seam_x <= int_x * 1.15 + 1e-4,
                "halftone {shape} @45deg wrap seam exceeds interior step: seam={seam_x}, int={int_x}"
            );
        }
    }

    #[test]
    fn test_tile_heal_diamond_and_hex_seam_reduction_and_variance_preservation() {
        // 1. Construct a harsh non-seamless image with massive 0.0 -> 1.0 boundary jumps on X & Y
        let (w, h) = (64u32, 64u32);
        let mut ramp = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w - 1) as f32;
                let v = y as f32 / (h - 1) as f32;
                ramp.data[(y * w + x) as usize] = (0.65 * u + 0.35 * v).clamp(0.0, 1.0);
            }
        }
        let seam_jump = |buf: &ScalarBuf| -> f32 {
            let sx: f32 = (0..h as i32)
                .map(|y| (buf.get_wrap(0, y) - buf.get_wrap(w as i32 - 1, y)).abs())
                .sum::<f32>()
                / h as f32;
            let sy: f32 = (0..w as i32)
                .map(|x| (buf.get_wrap(x, 0) - buf.get_wrap(x, h as i32 - 1)).abs())
                .sum::<f32>()
                / w as f32;
            sx.max(sy)
        };
        let raw_jump = seam_jump(&ramp);
        assert!(raw_jump > 0.60, "test input must have harsh seam: {raw_jump}");

        for mode in ["diamond", "hex"] {
            let healed = tile_heal(&NodeBuf::Scalar(ramp.clone()), 0.25, mode, 42).as_scalar();
            let new_jump = seam_jump(&healed);
            assert!(
                new_jump < raw_jump * 0.15,
                "tile_heal({mode}) must reduce seam jump by >85%: raw={raw_jump:.4} -> healed={new_jump:.4}"
            );
        }

        // 2. Variance preservation in transition band vs naive linear cross-fade!
        let mut noisy = ScalarBuf::new(w, h, 0.5);
        for y in 0..h {
            for x in 0..w {
                let hval = crate::cpu::noise::hash_f32(crate::cpu::noise::hash2(x as i32, y as i32, 13));
                noisy.data[(y * w + x) as usize] = 0.25 + 0.50 * hval;
            }
        }
        let healed_d = tile_heal(&NodeBuf::Scalar(noisy.clone()), 0.30, "diamond", 42).as_scalar();
        // Measure variance at transition band x = 16 (u = 0.25, where wu = 0.5!)
        let mut var_healed = 0.0f32;
        let mut var_naive = 0.0f32;
        for y in 20..44 {
            let v_h = healed_d.get_wrap(16, y) - 0.5;
            var_healed += v_h * v_h;
            let v_n = 0.5 * (noisy.get_wrap(16, y) + noisy.get_wrap(48, y)) - 0.5;
            var_naive += v_n * v_n;
        }
        assert!(
            var_healed > var_naive * 1.45,
            "VPB transition band must preserve contrast over naive lerp: vpb={var_healed:.5} vs naive={var_naive:.5}"
        );
    }

    #[test]
    fn test_tile_heal_color_and_scalar_determinism() {
        let mut c = ColorBuf::new(32, 32, [0.5, 0.5, 0.5, 1.0]);
        for y in 0..32 {
            for x in 0..32 {
                c.data[y * 32 + x] = [x as f32 / 31.0, y as f32 / 31.0, 0.5, 1.0];
            }
        }
        for mode in ["diamond", "hex"] {
            let a = tile_heal(&NodeBuf::Color(c.clone()), 0.22, mode, 99).as_color();
            let b = tile_heal(&NodeBuf::Color(c.clone()), 0.22, mode, 99).as_color();
            assert_eq!(a.data, b.data);
            assert!(a.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
        }
    }

    #[test]
    fn test_color_balance_3way_shadows_midtones_highlights_and_bounds() {
        let mut img = ColorBuf::new(3, 1, [0.0, 0.0, 0.0, 1.0]);
        img.data[0] = [0.05, 0.05, 0.05, 1.0]; // deep shadow
        img.data[1] = [0.50, 0.50, 0.50, 1.0]; // pure midtone
        img.data[2] = [0.92, 0.92, 0.92, 1.0]; // highlight

        // Identity
        let id = color_balance(&img, [0.0; 3], [0.0; 3], [0.0; 3], false);
        for i in 0..3 {
            for ch in 0..3 {
                assert!((id.data[i][ch] - img.data[i][ch]).abs() < 1e-6);
            }
        }

        // Cool shadows (+B), warm midtones (+R), golden highlights (+R, +G, -B)
        let graded = color_balance(&img, [-0.02, 0.0, 0.20], [0.15, 0.02, -0.05], [0.12, 0.08, -0.15], false);
        assert!(graded.data[0][2] > graded.data[0][0] + 0.10, "shadow must cool toward blue: {:?}", graded.data[0]);
        assert!(graded.data[1][0] > graded.data[1][2] + 0.15, "midtone must warm toward red: {:?}", graded.data[1]);
        assert!(graded.data[2][0] > graded.data[2][2] + 0.12, "highlight must warm toward gold: {:?}", graded.data[2]);
        assert!(graded.data.iter().all(|p| p.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))));

        // Preserve luma keeps midtone luminance within 0.01 of original 0.5
        let pl = color_balance(&img, [0.0; 3], [0.25, -0.05, -0.10], [0.0; 3], true);
        let l_mid = 0.2126 * pl.data[1][0] + 0.7152 * pl.data[1][1] + 0.0722 * pl.data[1][2];
        assert!((l_mid - 0.50).abs() < 0.01, "preserve_luma midtone luma drifted: {l_mid}");
    }

    #[test]
    fn test_flow_warp_gravity_and_downhill_advection_direction() {
        let (w, h) = (64u32, 64u32);
        // Bright spot at (32, 20)
        let mut src = ScalarBuf::new(w, h, 0.0);
        for y in 18..=22 {
            for x in 30..=34 {
                src.data[(y * w + x) as usize] = 1.0;
            }
        }
        // 1. Flat guide + positive gravity=1.0 -> streaks DOWNWARD (+y: y=24 > y=16)
        let flat = ScalarBuf::new(w, h, 0.5);
        let drip = flow_warp(&NodeBuf::Scalar(src.clone()), &flat, 0.12, 6, 1.0).as_scalar();
        let below = drip.get_wrap(32, 25);
        let above = drip.get_wrap(32, 15);
        assert!(
            below > above + 0.25,
            "positive gravity must streak stain downward: below={below:.4} vs above={above:.4}"
        );

        // 2. Smooth periodic hill peaking at x=32 -> zero gravity pushes stain symmetrically downhill left/right
        let mut hill = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                hill.data[(y * w + x) as usize] = 0.5 + 0.5 * ((u - 0.5) * std::f32::consts::TAU).cos();
            }
        }
        let spread = flow_warp(&NodeBuf::Scalar(src), &hill, 0.10, 6, 0.0).as_scalar();
        assert!(spread.get_wrap(36, 20) > 0.15, "downhill flow must carry paint off hill crest");
        assert!(spread.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn test_edge_mask_step_width_invert_scalar_and_color() {
        let (w, h) = (64u32, 64u32);
        // Sharp scalar step square [16..48]
        let mut sq = ScalarBuf::new(w, h, 0.0);
        for y in 16..48 {
            for x in 16..48 {
                sq.data[(y * w + x) as usize] = 1.0;
            }
        }
        let e_thin = edge_mask(&NodeBuf::Scalar(sq.clone()), 1.0, 0.12, 0.05, false);
        let e_wide = edge_mask(&NodeBuf::Scalar(sq.clone()), 3.0, 0.12, 0.05, false);
        let e_inv = edge_mask(&NodeBuf::Scalar(sq), 1.0, 0.12, 0.05, true);

        // Edge hits border x=16, misses flat interior (32,32) and flat exterior (4,4)
        assert!(e_thin.get_wrap(16, 32) > 0.85, "edge_mask must trigger on step border");
        assert!(e_thin.get_wrap(32, 32) < 0.02, "flat interior must be 0");
        assert!(e_thin.get_wrap(4, 4) < 0.02, "flat exterior must be 0");
        assert!((e_thin.get_wrap(16, 32) + e_inv.get_wrap(16, 32) - 1.0).abs() < 1e-5, "invert must be exact 1-m");

        // Wider radius monotonically widens detected edge coverage
        let sum_thin: f32 = e_thin.data.iter().sum();
        let sum_wide: f32 = e_wide.data.iter().sum();
        assert!(sum_wide > sum_thin * 1.8, "wider width must thicken edge line: wide={sum_wide} vs thin={sum_thin}");

        // Color input (red vs green isoluminant split at x=32) must still trigger cleanly!
        let mut col = ColorBuf::new(w, h, [0.8, 0.2, 0.2, 1.0]);
        for y in 0..h {
            for x in 32..w {
                col.data[(y * w + x) as usize] = [0.2, 0.8, 0.2, 1.0];
            }
        }
        let e_col = edge_mask(&NodeBuf::Color(col), 1.5, 0.12, 0.05, false);
        assert!(e_col.get_wrap(32, 32) > 0.85, "color edge_mask must detect RGB boundary");
        assert!(e_col.get_wrap(16, 32) < 0.02, "flat color interior must be 0");
    }

    #[test]
    fn test_dust_accumulate_directional_flip_and_crevice_bias() {
        let (w, h) = (64u32, 64u32);
        // Smooth horizontal bar raised in middle (y in 20..44)
        let mut bar = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            let v = if (20..=44).contains(&y) {
                let d = ((y as f32 - 32.0).abs() / 12.0).clamp(0.0, 1.0);
                1.0 - d * d
            } else {
                0.0
            };
            for x in 0..w {
                bar.data[(y * w + x) as usize] = v;
            }
        }
        let top_dust = dust_accumulate(&bar, 90.0, 0.85, 2.0, 0.1);
        let bot_dust = dust_accumulate(&bar, 270.0, 0.85, 2.0, 0.1);

        // Top slope (y=23) gets heavy top-down dust (azimuth=90), low under-overhang dust (azimuth=270)
        assert!(
            top_dust.get_wrap(32, 23) > top_dust.get_wrap(32, 41) + 0.35,
            "azimuth=90 must accumulate on top slope vs bottom slope: top={} vs bot={}",
            top_dust.get_wrap(32, 23),
            top_dust.get_wrap(32, 41)
        );
        assert!(
            bot_dust.get_wrap(32, 41) > bot_dust.get_wrap(32, 23) + 0.35,
            "azimuth=270 must flip accumulation to bottom slope: bot={} vs top={}",
            bot_dust.get_wrap(32, 41),
            bot_dust.get_wrap(32, 23)
        );
    }

    #[test]
    fn test_channel_mix_swizzle_luma_invert_and_gain() {
        let src = NodeBuf::Color(ColorBuf::new(8, 8, [0.2, 0.5, 0.8, 1.0]));
        // Swizzle RGB -> BGR
        let bgr = channel_mix(
            &src,
            parse_channel_mix_mode("b", 0),
            parse_channel_mix_mode("g", 1),
            parse_channel_mix_mode("r", 2),
            1.0,
            1.0,
            1.0,
        );
        assert!((bgr.data[0][0] - 0.8).abs() < 1e-5);
        assert!((bgr.data[0][1] - 0.5).abs() < 1e-5);
        assert!((bgr.data[0][2] - 0.2).abs() < 1e-5);

        // Luma + inv_b + gain clamping
        let mix = channel_mix(
            &src,
            parse_channel_mix_mode("luma", 0),
            parse_channel_mix_mode("inv_b", 1),
            parse_channel_mix_mode("one", 2),
            1.0,
            2.0,
            0.5,
        );
        let expected_luma = 0.2126 * 0.2 + 0.7152 * 0.5 + 0.0722 * 0.8;
        assert!((mix.data[0][0] - expected_luma).abs() < 1e-5);
        assert!((mix.data[0][1] - 0.4).abs() < 1e-5);
        assert!((mix.data[0][2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_chromatic_shift_identity_and_symmetric_rb_split() {
        let (w, h) = (32u32, 32u32);
        let mut stripe = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 14..18 {
                stripe.data[(y * w + x) as usize] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let src = NodeBuf::Color(stripe.clone());
        // Zero offset must preserve pixels identically
        let id = chromatic_shift(&src, 0.0, 0.0);
        for i in 0..stripe.data.len() {
            assert!((id.data[i][0] - stripe.data[i][0]).abs() < 1e-5);
            assert!((id.data[i][1] - stripe.data[i][1]).abs() < 1e-5);
            assert!((id.data[i][2] - stripe.data[i][2]).abs() < 1e-5);
        }
        // Horizontal shift by 4/32 = 0.125: R samples u+0.125 (shifts stripe left to x=10..14),
        // B samples u-0.125 (shifts stripe right to x=18..22), G stays at x=14..18!
        let sh = chromatic_shift(&src, 0.125, 0.0);
        let left_px = sh.data[(16 * w + 11) as usize];
        let right_px = sh.data[(16 * w + 20) as usize];
        let mid_px = sh.data[(16 * w + 15) as usize];
        assert!(left_px[0] > 0.99 && left_px[1] < 0.01 && left_px[2] < 0.01, "expected pure R fringe: {left_px:?}");
        assert!(mid_px[1] > 0.99 && mid_px[0] < 0.01 && mid_px[2] < 0.01, "expected pure G core: {mid_px:?}");
        assert!(right_px[2] > 0.99 && right_px[0] < 0.01 && right_px[1] < 0.01, "expected pure B fringe: {right_px:?}");
    }

    #[test]
    fn test_swirl_identity_boundary_and_rotation() {
        let (w, h) = (32u32, 32u32);
        let mut grad = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                grad.data[(y * w + x) as usize] = x as f32 / (w - 1) as f32;
            }
        }
        let src = NodeBuf::Scalar(grad.clone());
        // Zero strength == exact identity
        let id = match swirl(&src, 0.0, 0.35, 0.5, 0.5, 1) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        for i in 0..grad.data.len() {
            assert!((id.data[i] - grad.data[i]).abs() < 1e-5);
        }
        // Outside radius=0.30 (e.g. corner (0,0), d = 0.707 > 0.30) must remain untouched; interior must deform
        let sw = match swirl(&src, 3.0, 0.30, 0.5, 0.5, 1) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        assert!((sw.data[0] - grad.data[0]).abs() < 1e-5, "corner outside radius must be untouched");
        let mut diff_center = 0.0f32;
        for y in 10..22 {
            for x in 10..22 {
                diff_center += (sw.data[(y * w + x) as usize] - grad.data[(y * w + x) as usize]).abs();
            }
        }
        assert!(diff_center > 10.0, "swirl must visibly twist interior: diff={diff_center}");
    }

    #[test]
    fn test_emboss_flat_step_and_180_flip() {
        let flat = ScalarBuf::new(32, 32, 0.4);
        let ef = emboss(&flat, 45.0, 2.5, 0.5);
        assert!(ef.data.iter().all(|&v| (v - 0.5).abs() < 1e-5), "flat emboss must equal bias");

        let mut step = ScalarBuf::new(32, 32, 0.0);
        for y in 0..32 {
            for x in 12..20 {
                step.data[(y * 32 + x) as usize] = 1.0;
            }
        }
        let e0 = emboss(&step, 0.0, 2.0, 0.5);
        let e180 = emboss(&step, 180.0, 2.0, 0.5);
        // Rising edge at x=12: angle=0 highlights (>0.7), angle=180 shadows (<0.3), mirror around 0.5!
        assert!(e0.get_wrap(12, 16) > 0.70, "rising edge highlight expected: {}", e0.get_wrap(12, 16));
        assert!(e180.get_wrap(12, 16) < 0.30, "180-deg flip shadow expected: {}", e180.get_wrap(12, 16));
        assert!(
            ((e0.get_wrap(12, 16) + e180.get_wrap(12, 16)) - 1.0).abs() < 1e-4,
            "emboss 0 vs 180 must be exact mirror around 0.5"
        );
    }

    #[test]
    fn test_non_uniform_blur_zero_map_identity_and_radius_monotonicity() {
        let (w, h) = (64u32, 64u32);
        let mut step = ScalarBuf::new(w, h, 0.0);
        let mut col = ColorBuf::new(w, h, [0.1, 0.2, 0.8, 1.0]);
        for y in 0..h {
            for x in (w / 2)..w {
                step.data[(y * w + x) as usize] = 1.0;
                col.data[(y * w + x) as usize] = [0.9, 0.6, 0.2, 1.0];
            }
        }
        let zero_map = ScalarBuf::new(w, h, 0.0);
        let full_map = ScalarBuf::new(w, h, 1.0);

        // 1. blur_map == 0 must be exact identity (< 1e-5) for both Scalar and Color
        let id_s = match non_uniform_blur(&NodeBuf::Scalar(step.clone()), &zero_map, 10.0) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let max_err_s = id_s
            .data
            .iter()
            .zip(step.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_s < 1e-5, "blur_map=0 scalar identity failed: {max_err_s}");

        let id_c = match non_uniform_blur(&NodeBuf::Color(col.clone()), &zero_map, 10.0) {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let max_err_c = id_c
            .data
            .iter()
            .zip(col.data.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_err_c < 1e-5, "blur_map=0 color identity failed: {max_err_c}");

        // 2. blur_map == 1: transition width across step edge strictly widens as radius increases
        let band_width = |r: f32| -> usize {
            let b = match non_uniform_blur(&NodeBuf::Scalar(step.clone()), &full_map, r) {
                NodeBuf::Scalar(s) => s,
                _ => unreachable!(),
            };
            (0..w)
                .filter(|&x| {
                    let v = b.get_wrap(x as i32, (h / 2) as i32);
                    v > 0.05 && v < 0.95
                })
                .count()
        };
        let w2 = band_width(2.0);
        let w6 = band_width(6.0);
        let w12 = band_width(12.0);
        assert!(
            w2 > 0 && w6 > w2 && w12 > w6,
            "transition band must widen strictly with radius: r2={w2}, r6={w6}, r12={w12}"
        );
    }

    #[test]
    fn test_non_uniform_blur_spatially_selective_mask() {
        let (w, h) = (64u32, 64u32);
        let mut checker = ScalarBuf::new(w, h, 0.0);
        let mut mask = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                checker.data[(y * w + x) as usize] = if ((x / 2) + (y / 2)) % 2 == 0 { 0.9 } else { 0.1 };
                // Top half unblurred (0.0), bottom half fully blurred (1.0)
                mask.data[(y * w + x) as usize] = if y < h / 2 { 0.0 } else { 1.0 };
            }
        }
        let out = match non_uniform_blur(&NodeBuf::Scalar(checker.clone()), &mask, 8.0) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        // Top half stays pixel-exact
        for y in 0..(h / 2) {
            for x in 0..w {
                assert!(
                    (out.get_wrap(x as i32, y as i32) - checker.get_wrap(x as i32, y as i32)).abs() < 1e-5
                );
            }
        }
        // Bottom half interior collapses near mean ~0.5
        let mut bot_sum = 0.0f32;
        for y in (h / 2 + 8)..(h - 8) {
            for x in 0..w {
                bot_sum += (out.get_wrap(x as i32, y as i32) - 0.5).abs();
            }
        }
        let bot_var = bot_sum / (((h / 2 - 16) * w) as f32);
        assert!(bot_var < 0.12, "masked bottom half must blur heavily: avg dev={bot_var}");
    }

    #[test]
    fn test_slope_blur_three_modes_strict_monotonicity_scalar_and_color() {
        let (w, h) = (48u32, 48u32);
        let src_s = synthetic_square_buf(w, h);
        let mut src_c = ColorBuf::new(w, h, [0.15, 0.25, 0.35, 1.0]);
        for i in 0..src_s.data.len() {
            if src_s.data[i] > 0.5 {
                src_c.data[i] = [0.85, 0.70, 0.55, 1.0];
            }
        }
        let guide = crate::cpu::noise::run_parallel_scalar(w, h, |_, _, u, v| {
            crate::cpu::noise::perlin_periodic_2d(u, v, 4, 4, 77)
        });

        let min_s = slope_blur(&src_s, &guide, 0.04, 6, "min");
        let blur_s = slope_blur(&src_s, &guide, 0.04, 6, "blur");
        let max_s = slope_blur(&src_s, &guide, 0.04, 6, "max");
        let mut spread_s = 0.0f32;
        for i in 0..src_s.data.len() {
            assert!(
                min_s.data[i] <= blur_s.data[i] + 1e-5 && blur_s.data[i] <= max_s.data[i] + 1e-5,
                "scalar slope_blur monotonicity violated at {i}: min={} blur={} max={}",
                min_s.data[i],
                blur_s.data[i],
                max_s.data[i]
            );
            spread_s = spread_s.max(max_s.data[i] - min_s.data[i]);
        }
        assert!(spread_s > 0.25, "scalar slope_blur must erode/dilate edges: spread={spread_s}");

        let min_c = match slope_blur_buf(&NodeBuf::Color(src_c.clone()), &guide, 0.04, 6, "min") {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let blur_c = match slope_blur_buf(&NodeBuf::Color(src_c.clone()), &guide, 0.04, 6, "blur") {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let max_c = match slope_blur_buf(&NodeBuf::Color(src_c), &guide, 0.04, 6, "max") {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let mut spread_c = 0.0f32;
        for i in 0..min_c.data.len() {
            for ch in 0..3 {
                assert!(
                    min_c.data[i][ch] <= blur_c.data[i][ch] + 1e-5
                        && blur_c.data[i][ch] <= max_c.data[i][ch] + 1e-5,
                    "color slope_blur monotonicity violated at {i}[{ch}]"
                );
                spread_c = spread_c.max(max_c.data[i][ch] - min_c.data[i][ch]);
            }
        }
        assert!(spread_c > 0.20, "color slope_blur must erode/dilate RGB edges: spread={spread_c}");
    }

    #[test]
    fn test_non_uniform_dir_blur_identity_and_anisotropy() {
        let (w, h) = (64u32, 64u32);
        let mut v_edge = ScalarBuf::new(w, h, 0.0);
        let mut h_edge = ScalarBuf::new(w, h, 0.0);
        for y in 0..h {
            for x in 0..w {
                if x >= w / 2 {
                    v_edge.data[(y * w + x) as usize] = 1.0;
                }
                if y >= h / 2 {
                    h_edge.data[(y * w + x) as usize] = 1.0;
                }
            }
        }
        let zero = ScalarBuf::new(w, h, 0.0);
        let one = ScalarBuf::new(w, h, 1.0);
        let id = match non_uniform_dir_blur(&NodeBuf::Scalar(v_edge.clone()), &zero, 0.0, 0.08, 12) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        assert!(
            id.data.iter().zip(v_edge.data.iter()).all(|(a, b)| (a - b).abs() < 1e-5),
            "blur_map=0 dir_blur must be exact identity"
        );
        // Horizontal blur (angle=0) softens vertical edge while preserving horizontal edge sharp
        let bv = match non_uniform_dir_blur(&NodeBuf::Scalar(v_edge), &one, 0.0, 0.08, 12) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let bh = match non_uniform_dir_blur(&NodeBuf::Scalar(h_edge.clone()), &one, 0.0, 0.08, 12) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let v_mid = (0..w).filter(|&x| { let v = bv.get_wrap(x as i32, 32); v > 0.05 && v < 0.95 }).count();
        let h_err: f32 = bh.data.iter().zip(h_edge.data.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(v_mid >= 4, "horizontal dir blur must spread vertical edge: v_mid={v_mid}");
        assert!(h_err < 1e-4, "horizontal dir blur must preserve horizontal edge: h_err={h_err}");
    }

    #[test]
    fn test_unsharp_mask_flat_identity_threshold_gating_and_contrast_monotonicity() {
        let (w, h) = (48u32, 48u32);
        // 1. Flat surface -> exact identity
        let flat = ScalarBuf::new(w, h, 0.42);
        let uf = match unsharp_mask(&NodeBuf::Scalar(flat.clone()), 3.0, 2.0, 0.01) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        assert!(uf.data.iter().all(|&v| (v - 0.42).abs() < 1e-5));

        // 2. Micro-noise below threshold -> untouched (threshold gating prevents noise amplification!)
        let mut micro = ScalarBuf::new(w, h, 0.5);
        for y in 0..h {
            for x in 0..w {
                micro.data[(y * w + x) as usize] = if (x + y) % 2 == 0 { 0.504 } else { 0.496 };
            }
        }
        let gated = match unsharp_mask(&NodeBuf::Scalar(micro.clone()), 2.0, 3.0, 0.02) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let max_micro_err = gated
            .data
            .iter()
            .zip(micro.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_micro_err < 1e-5, "threshold must suppress micro-noise amplification: {max_micro_err}");

        // 3. Step edge (0.3 -> 0.7): edge contrast strictly increases with amount on Scalar & Color!
        let mut step = ScalarBuf::new(w, h, 0.3);
        let mut step_c = ColorBuf::new(w, h, [0.3, 0.35, 0.4, 1.0]);
        for y in 0..h {
            for x in (w / 2)..w {
                step.data[(y * w + x) as usize] = 0.7;
                step_c.data[(y * w + x) as usize] = [0.7, 0.65, 0.6, 1.0];
            }
        }
        let edge_jump = |amt: f32| -> f32 {
            let s = match unsharp_mask(&NodeBuf::Scalar(step.clone()), 3.0, amt, 0.01) {
                NodeBuf::Scalar(v) => v,
                _ => unreachable!(),
            };
            s.get_wrap((w / 2) as i32, (h / 2) as i32) - s.get_wrap((w / 2 - 1) as i32, (h / 2) as i32)
        };
        let j0 = edge_jump(0.0);
        let j1 = edge_jump(1.0);
        let j2 = edge_jump(2.5);
        assert!(j1 > j0 + 0.05 && j2 > j1 + 0.05, "edge contrast must increase with amount: {j0} < {j1} < {j2}");

        let uc = match unsharp_mask(&NodeBuf::Color(step_c), 3.0, 1.5, 0.01) {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let cj = uc.get_wrap((w / 2) as i32, (h / 2) as i32)[0]
            - uc.get_wrap((w / 2 - 1) as i32, (h / 2) as i32)[0];
        assert!(cj > 0.50, "color unsharp_mask must boost RGB edge jump (>0.40): {cj}");
    }

    #[test]
    fn test_posterize_smooth_crisp_levels_soft_continuity_scalar_and_color() {
        let (w, h) = (128u32, 8u32);
        let mut ramp = ScalarBuf::new(w, h, 0.0);
        let mut ramp_c = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let v = x as f32 / (w - 1) as f32;
                ramp.data[(y * w + x) as usize] = v;
                ramp_c.data[(y * w + x) as usize] = [v, 1.0 - v, (v * 0.7).clamp(0.0, 1.0), 1.0];
            }
        }
        // Crisp softness=0 with levels=6 must snap strictly onto {0, 0.2, 0.4, 0.6, 0.8, 1.0}
        let crisp = match posterize_smooth(&NodeBuf::Scalar(ramp.clone()), 6.0, 0.0) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let mut unique = Vec::new();
        for &v in &crisp.data[..w as usize] {
            if !unique.iter().any(|&u: &f32| (u - v).abs() < 1e-4) {
                unique.push(v);
            }
        }
        assert_eq!(unique.len(), 6, "crisp posterize(levels=6) must yield exact 6 plateaus: {unique:?}");

        // Smooth softness=0.25 must be strictly non-decreasing with smaller max step jump than crisp!
        let smooth = match posterize_smooth(&NodeBuf::Scalar(ramp), 6.0, 0.25) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        let mut max_jump_crisp = 0.0f32;
        let mut max_jump_smooth = 0.0f32;
        for x in 1..w as usize {
            assert!(smooth.data[x] >= smooth.data[x - 1] - 1e-6, "smooth posterize must remain monotonic");
            max_jump_crisp = max_jump_crisp.max((crisp.data[x] - crisp.data[x - 1]).abs());
            max_jump_smooth = max_jump_smooth.max((smooth.data[x] - smooth.data[x - 1]).abs());
        }
        assert!(
            max_jump_smooth < max_jump_crisp * 0.5,
            "softness=0.25 must dramatically reduce step aliasing jump: smooth={max_jump_smooth} vs crisp={max_jump_crisp}"
        );

        let col_out = match posterize_smooth(&NodeBuf::Color(ramp_c), 5.0, 0.15) {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        assert!((col_out.data[0][0] - 0.0).abs() < 1e-5 && (col_out.data[0][1] - 1.0).abs() < 1e-5);
        assert!((col_out.data[(w - 1) as usize][0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_crosshatch_standalone_tonal_layers_and_arbitrary_angle_periodic() {
        // 1. Standalone mode: adding layers (1 -> 3) strictly increases ink coverage (lowers mean brightness)
        let l1 = crosshatch(None, 64, 64, 12.0, 37.0, 1, 0.25);
        let l3 = crosshatch(None, 64, 64, 12.0, 37.0, 3, 0.25);
        let m1: f32 = l1.data.iter().sum::<f32>() / l1.data.len() as f32;
        let m3: f32 = l3.data.iter().sum::<f32>() / l3.data.len() as f32;
        assert!(m3 < m1 - 0.05, "3-layer crosshatch must etch darker than 1-layer: m3={m3} vs m1={m1}");

        // 2. Tone-driven mode: bright input stays clean white (~1.0), dark input gets dense hatching
        let bright = ScalarBuf::new(64, 64, 0.98);
        let mid = ScalarBuf::new(64, 64, 0.50);
        let dark = ScalarBuf::new(64, 64, 0.05);
        let cb = crosshatch(Some(&bright), 64, 64, 14.0, 45.0, 3, 0.28);
        let cm = crosshatch(Some(&mid), 64, 64, 14.0, 45.0, 3, 0.28);
        let cd = crosshatch(Some(&dark), 64, 64, 14.0, 45.0, 3, 0.28);
        let mb: f32 = cb.data.iter().sum::<f32>() / cb.data.len() as f32;
        let mm: f32 = cm.data.iter().sum::<f32>() / cm.data.len() as f32;
        let md: f32 = cd.data.iter().sum::<f32>() / cd.data.len() as f32;
        assert!(mb > 0.99 && mm < mb - 0.05 && md < mm - 0.05, "tonal crosshatch monotonicity failed: {mb} > {mm} > {md}");
    }

    #[test]
    fn test_bilateral_blur_smooths_noise_preserves_sharp_edge_scalar_and_color() {
        let (w, h) = (48u32, 48u32);
        // Step edge (0.15 left, 0.85 right) + small +/-0.04 checkerboard interior noise
        let mut noisy = ScalarBuf::new(w, h, 0.0);
        let mut noisy_c = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let n = if (x + y) % 2 == 0 { 0.04 } else { -0.04 };
                let base = if x < w / 2 { 0.15 } else { 0.85 };
                noisy.data[(y * w + x) as usize] = base + n;
                noisy_c.data[(y * w + x) as usize] = [base + n, 1.0 - (base + n), 0.5 + n, 1.0];
            }
        }
        let bil = match bilateral_blur(&NodeBuf::Scalar(noisy.clone()), 3, 2.0, 0.12) {
            NodeBuf::Scalar(s) => s,
            _ => unreachable!(),
        };
        // 1. High-contrast step edge at x=23 -> x=24 must remain razor sharp (> 0.65 vs ~0.70 original)!
        let jump = bil.get_wrap(24, 24) - bil.get_wrap(23, 24);
        assert!(jump > 0.65, "bilateral_blur must preserve sharp step edge: jump={jump}");
        // 2. Interior noise on left half (x in 6..18) must collapse well below 0.015 (was 0.04)!
        let left_err: f32 = (6..18)
            .map(|x| (bil.get_wrap(x, 24) - 0.15).abs())
            .sum::<f32>()
            / 12.0;
        assert!(left_err < 0.015, "bilateral_blur must smooth interior noise: left_err={left_err}");

        let bil_c = match bilateral_blur(&NodeBuf::Color(noisy_c), 3, 2.0, 0.12) {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        let c_jump = bil_c.get_wrap(24, 24)[0] - bil_c.get_wrap(23, 24)[0];
        assert!(c_jump > 0.65, "color bilateral_blur must preserve sharp RGB edge: {c_jump}");
    }

    #[test]
    fn test_tonemap_all_modes_monotonic_bounded_and_exposure_responsive() {
        let (w, h) = (64u32, 4u32);
        let mut ramp = ScalarBuf::new(w, h, 0.0);
        let mut ramp_c = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let v = x as f32 / (w - 1) as f32;
                ramp.data[(y * w + x) as usize] = v;
                ramp_c.data[(y * w + x) as usize] = [v, v * 0.6, v * 0.3, 1.0];
            }
        }
        for mode in ["aces", "reinhard", "exposure"] {
            let lo = match tonemap(&NodeBuf::Scalar(ramp.clone()), mode, 0.6, 1.0) {
                NodeBuf::Scalar(s) => s,
                _ => unreachable!(),
            };
            let hi = match tonemap(&NodeBuf::Scalar(ramp.clone()), mode, 2.5, 1.0) {
                NodeBuf::Scalar(s) => s,
                _ => unreachable!(),
            };
            for x in 1..w as usize {
                assert!(hi.data[x].is_finite() && (0.0..=1.0).contains(&hi.data[x]));
                assert!(hi.data[x] >= hi.data[x - 1] - 1e-6, "tonemap({mode}) must be monotonic");
            }
            let mid = (w / 2) as usize;
            assert!(hi.data[mid] > lo.data[mid] + 0.15, "exposure must brighten tonemap({mode})");
            // Reinhard & exposure stay smoothly compressed below 1.0 even at x=1.0 * 2.5
            if mode != "aces" {
                assert!(hi.data[(w - 1) as usize] < 0.99, "soft highlight compression expected for {mode}");
            }
        }
        let tc = match tonemap(&NodeBuf::Color(ramp_c), "aces", 1.5, 1.1) {
            NodeBuf::Color(c) => c,
            _ => unreachable!(),
        };
        assert!(tc.data.iter().all(|p| p[0].is_finite() && (0.0..=1.0).contains(&p[0])));
    }

    #[test]
    fn test_auto_levels_scalar_color_clipping_and_flat_zero_div_safety() {
        // 1. Narrow scalar range [0.35..0.65] -> exact full [0.0..1.0] stretch
        let mut s = ScalarBuf::new(32, 32, 0.35);
        let denom = (s.data.len() - 1) as f32;
        for (i, v) in s.data.iter_mut().enumerate() {
            *v = 0.35 + 0.30 * (i as f32 / denom);
        }
        let stretched = match auto_levels(&NodeBuf::Scalar(s.clone()), 0.0, 1.0) {
            NodeBuf::Scalar(b) => b,
            _ => unreachable!(),
        };
        let (mn, mx, _, _) = stretched.min_max_mean_std();
        assert!(mn < 1e-5 && (mx - 1.0).abs() < 1e-5, "auto_levels must reach [0,1]: {mn}..{mx}");

        // 2. Quantile clipping clamps tails cleanly
        let clipped = match auto_levels(&NodeBuf::Scalar(s), 0.1, 0.9) {
            NodeBuf::Scalar(b) => b,
            _ => unreachable!(),
        };
        assert_eq!(clipped.data[0], 0.0);
        assert_eq!(clipped.data[clipped.data.len() - 1], 1.0);
        assert!(clipped.data[50] == 0.0 && clipped.data[clipped.data.len() - 50] == 1.0);

        // 3. Flat constant buffer -> zero division-by-zero safety (no NaN/Inf, preserves value)
        let flat = ScalarBuf::new(16, 16, 0.42);
        let flat_out = match auto_levels(&NodeBuf::Scalar(flat), 0.0, 1.0) {
            NodeBuf::Scalar(b) => b,
            _ => unreachable!(),
        };
        assert!(flat_out.data.iter().all(|&v| v.is_finite() && (v - 0.42).abs() < 1e-5));

        // 4. Color buffer preserves hue ratio while stretching dynamic range to [0, 1]
        let mut cb = ColorBuf::new(16, 16, [0.3, 0.4, 0.5, 1.0]);
        let c_denom = (cb.data.len() - 1) as f32;
        for (i, px) in cb.data.iter_mut().enumerate() {
            let t = i as f32 / c_denom;
            *px = [0.25 + 0.2 * t, 0.30 + 0.25 * t, 0.35 + 0.30 * t, 1.0];
        }
        let c_out = match auto_levels(&NodeBuf::Color(cb), 0.0, 1.0) {
            NodeBuf::Color(b) => b,
            _ => unreachable!(),
        };
        assert!(c_out.data[0][0] < 1e-5 && (c_out.data[c_out.data.len() - 1][2] - 1.0).abs() < 1e-5);
        assert!(c_out.data.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    }
}
