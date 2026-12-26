//! Substance-grade 100% seamless periodic procedural pattern generators:
//! - Tile Generator: brick, herringbone, hex, scales, grid (with rand_height, rand_rot, rand_scale, bevel, damage/chipping)
//! - Weave: plain, twill (carbon fiber 2/2), satin, basket (with sinusoidal arch & micro-fiber twist)
//! - Anisotropic Scratch: linear brushed, concentric lathe-turned, crosshatch
//! - Gradient: linear (seamless mirrored), radial, axial, saw, checker
//! - Shape SDF: circle, square, polygon, star, capsule, paraboloid, thorn

use crate::cpu::noise::{hash2, hash_f32, hash_u32, torus_simplex_2d};
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePattern {
    Brick,
    Herringbone,
    Hex,
    Scales,
    Grid,
}

impl TilePattern {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "herringbone" | "parquet" => TilePattern::Herringbone,
            "hex" | "hexagon" => TilePattern::Hex,
            "scales" | "shingles" | "fish_scales" => TilePattern::Scales,
            "grid" | "pavers" | "square" => TilePattern::Grid,
            _ => TilePattern::Brick,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileOutput {
    Height,
    Id,
    Mask,
}

impl TileOutput {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "id" | "cell_id" => TileOutput::Id,
            "mask" => TileOutput::Mask,
            _ => TileOutput::Height,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TileParams {
    pub pattern: TilePattern,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub mortar: f32,
    pub bevel: f32,
    pub offset: f32,
    pub rand_height: f32,
    pub rand_rot: f32,
    pub rand_scale: f32,
    pub damage: f32,
    pub out: TileOutput,
    pub seed: u32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn eval_tile_gen(u: f32, v: f32, p: &TileParams) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    match p.pattern {
        TilePattern::Brick | TilePattern::Grid => eval_brick_or_grid(uu, vv, p),
        TilePattern::Herringbone => eval_herringbone(uu, vv, p),
        TilePattern::Hex => eval_hex(uu, vv, p),
        TilePattern::Scales => eval_scales(uu, vv, p),
    }
}

fn finish_tile(
    u: f32,
    v: f32,
    edge_dist: f32,
    cell_hash: u32,
    p: &TileParams,
) -> f32 {
    let id_val = hash_f32(cell_hash);
    let mortar_h = p.mortar.clamp(0.002, 0.35) * 0.5;
    let bev = p.bevel.clamp(0.002, 0.45);

    // Optional procedural edge chipping/damage driven by high-frequency torus noise
    let chip = if p.damage > 1e-4 {
        let freq = (p.tiles_x.max(p.tiles_y) as f32 * 3.5).max(8.0);
        let n1 = torus_simplex_2d(u, v, freq, p.seed.wrapping_add(701));
        let n2 = torus_simplex_2d(u, v, freq * 2.3, p.seed.wrapping_add(1409));
        (n1 * 0.65 + n2 * 0.35 - 0.42).max(0.0) * p.damage * 0.28
    } else {
        0.0
    };

    let d = edge_dist - mortar_h - chip;
    let mask = if d > 0.0 { 1.0 } else { 0.0 };
    if p.out == TileOutput::Mask {
        return smoothstep(0.0, 0.015, d);
    }
    if p.out == TileOutput::Id {
        return if mask > 0.5 { id_val } else { 0.0 };
    }

    // Smooth beveled height + random per-tile height + subtle tile tilt
    let bevel_profile = smoothstep(0.0, bev, d);
    let h_rand = 1.0 - p.rand_height.clamp(0.0, 0.85) * hash_f32(hash_u32(cell_hash ^ 0x3c6e_f372));
    // Keep subtle mortar bed height (0.04..0.10) instead of hard 0 for realistic depth
    let mortar_floor = 0.06;
    (mortar_floor + (1.0 - mortar_floor) * bevel_profile * h_rand).clamp(0.0, 1.0)
}

fn eval_brick_or_grid(u: f32, v: f32, p: &TileParams) -> f32 {
    let tx = p.tiles_x.max(1) as i32;
    let mut ty = p.tiles_y.max(1) as i32;
    let stagger = if p.pattern == TilePattern::Grid {
        0.0
    } else {
        // Ensure exact vertical periodicity: if offset is ~0.5, force even row count
        if (p.offset - 0.5).abs() < 0.01 && ty % 2 != 0 {
            ty += 1;
        }
        p.offset
    };

    let gy = v * ty as f32;
    let row = gy.floor() as i32;
    let fy = gy - row as f32;
    let row_wrapped = row.rem_euclid(ty);

    let row_off = (row_wrapped as f32 * stagger).rem_euclid(1.0);
    let gx = (u * tx as f32 + row_off).rem_euclid(tx as f32);
    let col = gx.floor() as i32;
    let fx = gx - col as f32;
    let col_wrapped = col.rem_euclid(tx);

    let h = hash2(col_wrapped, row_wrapped, p.seed);
    let h2 = hash_u32(h.wrapping_add(0x9e37_79b9));
    let h3 = hash_u32(h2.wrapping_add(0x85eb_ca6b));

    // Local centered coordinates [-0.5, 0.5] with optional random micro-rotation & scale
    let mut lx = fx - 0.5;
    let mut ly = fy - 0.5;
    if p.rand_rot.abs() > 1e-4 {
        let ang = (hash_f32(h2) - 0.5) * p.rand_rot * 0.35;
        let (sa, ca) = ang.sin_cos();
        let rx = lx * ca - ly * sa;
        let ry = lx * sa + ly * ca;
        lx = rx;
        ly = ry;
    }
    let scale_j = 1.0 - p.rand_scale.clamp(0.0, 0.4) * hash_f32(h3);
    let half = 0.5 * scale_j;

    // Aspect-balanced mortar thickness so vertical & horizontal mortar widths match visually
    let aspect = (tx as f32 / ty as f32).clamp(0.2, 5.0);
    let dx = (half - lx.abs()) / aspect.sqrt();
    let dy = (half - ly.abs()) * aspect.sqrt();
    let edge_dist = dx.min(dy);

    // Subtle planar tilt per brick for natural masonry light catch
    let tilt = ((hash_f32(h2) - 0.5) * lx + (hash_f32(h3) - 0.5) * ly) * p.rand_height * 0.16;
    let base = finish_tile(u, v, edge_dist, h, p);
    if p.out == TileOutput::Height && edge_dist > p.mortar * 0.5 {
        (base + tilt).clamp(0.0, 1.0)
    } else {
        base
    }
}

/// Exact periodic interlocking 2:1 herringbone tiling on 4*N x 4*N toroidal unit lattice.
fn eval_herringbone(u: f32, v: f32, p: &TileParams) -> f32 {
    // Snap grid size to multiple of 4 for exact 4-way torus periodicity!
    let n = (p.tiles_x.max(4).div_ceil(4) * 4) as i32;
    let gx = u * n as f32;
    let gy = v * n as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32;
    let fy = gy - iy as f32;

    let k = (ix - iy).rem_euclid(4);
    let (ax, ay, lu, lv) = match k {
        0 => (ix, iy, fx * 0.5, fy),                // horiz left half
        1 => (ix - 1, iy, 0.5 + fx * 0.5, fy),      // horiz right half
        2 => (ix, iy - 1, 0.5 + fy * 0.5, fx),      // vert top half (length along y)
        _ => (ix, iy, fy * 0.5, fx),                // vert bottom half (length along y)
    };
    let awx = ax.rem_euclid(n);
    let awy = ay.rem_euclid(n);
    let h = hash2(awx, awy, p.seed);

    // lu in [0, 1] along brick length (2 units), lv in [0, 1] across brick width (1 unit)
    let dx = (0.5 - (lu - 0.5).abs()) * 2.0; // in unit-square scale
    let dy = 0.5 - (lv - 0.5).abs();
    let edge_dist = dx.min(dy);
    finish_tile(u, v, edge_dist, h, p)
}

/// Exact periodic regular hexagonal tiling (Voronoi edge-distance on staggered lattice = uniform 6-sided grout!).
fn eval_hex(u: f32, v: f32, p: &TileParams) -> f32 {
    let sx = p.tiles_x.max(2) as i32;
    let sy = p.tiles_y.max(2) as i32;
    // Aspect-normalized Euclidean coordinates so hexagons stay geometrically regular!
    let ratio = (sy as f32 / sx as f32).clamp(0.4, 3.0);
    let x = u * sx as f32;
    let y = v * sy as f32;

    // Staggered dual-lattice centers: (cx + 0.5, cy + 0.5) and (cx + 1.0, cy + 1.0)
    let ax = x.floor();
    let ay = y.floor();
    let dax = (x - (ax + 0.5)) * ratio;
    let day = y - (ay + 0.5);

    let bx = (x - 0.5).floor();
    let by = (y - 0.5).floor();
    let dbx = (x - (bx + 1.0)) * ratio;
    let dby = y - (by + 1.0);

    let (dx, dy, cx, cy) = if dax * dax + day * day < dbx * dbx + dby * dby {
        (
            dax / ratio,
            day,
            (ax as i32).rem_euclid(sx) * 2,
            (ay as i32).rem_euclid(sy) * 2,
        )
    } else {
        (
            dbx / ratio,
            dby,
            (bx as i32).rem_euclid(sx) * 2 + 1,
            (by as i32).rem_euclid(sy) * 2 + 1,
        )
    };

    // Exact Voronoi half-plane distance to all 6 hexagonal neighbors on staggered lattice:
    // Horizontal (+-1, 0), Vertical (0, +-1), Diagonal (+-0.5, +-0.5)
    let px = dx.abs();
    let py = dy.abs();
    let d_horiz = (0.5 - px) * ratio;
    let d_vert = 0.5 - py;
    let nx = 0.5 * ratio;
    let ny = 0.5;
    let n_len = (nx * nx + ny * ny).sqrt();
    let d_diag = (n_len * 0.5) - (px * ratio * nx + py * ny) / n_len;
    let edge_dist = d_horiz.min(d_vert).min(d_diag) / ratio.max(1.0);
    let h = hash2(cx, cy, p.seed);
    finish_tile(u, v, edge_dist, h, p)
}

/// Overlapping fish-scales / clay roof shingles (100% periodic).
fn eval_scales(u: f32, v: f32, p: &TileParams) -> f32 {
    let tx = p.tiles_x.max(2) as i32;
    let mut ty = p.tiles_y.max(2) as i32;
    if ty % 2 != 0 {
        ty += 1;
    }
    let gx = u * tx as f32;
    let gy = v * ty as f32;
    let base_row = gy.floor() as i32;

    let mut best_h = 0.0f32;
    let mut best_id = 0.0f32;
    let mut best_mask = 0.0f32;

    // Check current row and row above (upper scale overlaps lower scale!)
    for dr in 0..=1 {
        let row = base_row - dr;
        let row_w = row.rem_euclid(ty);
        let stagger = if row_w % 2 == 1 { 0.5 } else { 0.0 };
        let sx = gx + stagger;
        let col = sx.floor() as i32;
        let col_w = col.rem_euclid(tx);
        let lx = sx - col as f32 - 0.5;
        let ly = gy - row as f32; // [0, 2]

        // Scale arch centered at (0, 0.35), radius ~0.58
        let r = (lx * lx + (ly - 0.35) * (ly - 0.35)).sqrt();
        let edge_dist = 0.56 - r;
        if edge_dist > 0.0 {
            let h = hash2(col_w, row_w, p.seed);
            let h_val = finish_tile(u, v, edge_dist, h, &TileParams { out: TileOutput::Height, ..*p });
            // Slope downward toward the rounded tip for authentic shingle overlap
            let sloped = (h_val * (0.65 + 0.35 * (1.0 - (ly * 0.5).clamp(0.0, 1.0)))).clamp(0.0, 1.0);
            if dr == 1 || best_mask < 0.5 {
                // Upper row overlays when inside
                best_h = sloped;
                best_id = hash_f32(h);
                best_mask = smoothstep(0.0, 0.02, edge_dist);
            }
        }
    }

    match p.out {
        TileOutput::Height => best_h,
        TileOutput::Id => best_id,
        TileOutput::Mask => best_mask,
    }
}

// ---------- Weave (Carbon Fiber / Woven Fabric) ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeavePattern {
    Plain,
    Twill,
    Satin,
    Basket,
}

impl WeavePattern {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "plain" => WeavePattern::Plain,
            "satin" => WeavePattern::Satin,
            "basket" => WeavePattern::Basket,
            _ => WeavePattern::Twill, // 2/2 carbon fiber diagonal twill default
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_weave(
    u: f32,
    v: f32,
    pattern: WeavePattern,
    threads_x: u32,
    threads_y: u32,
    width: f32,
    arch: f32,
    twist: f32,
    gap: f32,
) -> f32 {
    let period: u32 = match pattern {
        WeavePattern::Plain => 2,
        WeavePattern::Twill | WeavePattern::Basket => 4,
        WeavePattern::Satin => 5,
    };
    let nx = (threads_x.max(period).div_ceil(period) * period) as f32;
    let ny = (threads_y.max(period).div_ceil(period) * period) as f32;

    let gx = u.rem_euclid(1.0) * nx;
    let gy = v.rem_euclid(1.0) * ny;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32; // [0, 1) across warp thread
    let fy = gy - iy as f32; // [0, 1) across weft thread

    // Determine whether warp (vertical) thread is over weft (horizontal) thread
    let warp_over = match pattern {
        WeavePattern::Plain => ((ix + iy) & 1) == 0,
        WeavePattern::Twill => ((ix + iy).rem_euclid(4)) < 2,
        WeavePattern::Basket => ((ix.div_euclid(2) + iy.div_euclid(2)) & 1) == 0,
        WeavePattern::Satin => ((ix + iy * 2).rem_euclid(5)) == 0,
    };

    let tw = (width.clamp(0.25, 0.98) * (1.0 - gap.clamp(0.0, 0.4))).clamp(0.2, 0.98);
    let half_w = tw * 0.5;

    // Cross-section rounded yarn profile
    let warp_dx = (fx - 0.5).abs() / half_w;
    let weft_dy = (fy - 0.5).abs() / half_w;
    let warp_prof = if warp_dx < 1.0 {
        (1.0 - warp_dx * warp_dx).sqrt()
    } else {
        0.0
    };
    let weft_prof = if weft_dy < 1.0 {
        (1.0 - weft_dy * weft_dy).sqrt()
    } else {
        0.0
    };

    // Sinusoidal arch height along yarn length as it weaves over/under
    let arch_amp = arch.clamp(0.05, 1.0);
    let warp_phase = match pattern {
        WeavePattern::Twill => ((ix + iy) as f32 + fy) * (PI * 0.5),
        _ => ((ix + iy) as f32 + fy) * PI,
    };
    let weft_phase = match pattern {
        WeavePattern::Twill => ((ix + iy) as f32 + fx) * (PI * 0.5),
        _ => ((ix + iy) as f32 + fx) * PI,
    };

    let warp_arch = 0.55 + 0.45 * arch_amp * (warp_phase.sin() * if warp_over { 1.0 } else { -1.0 }).abs();
    let weft_arch = 0.55 + 0.45 * arch_amp * (weft_phase.sin() * if !warp_over { 1.0 } else { -1.0 }).abs();

    // Fine carbon-fiber / fabric micro-filament striations along the yarn (exact TAU period = zero seam!)
    let twist_amp = twist.clamp(0.0, 0.4);
    let warp_fibers = 1.0 - twist_amp * 0.5 * (1.0 - (fx * TAU * 8.0 + fy * TAU).cos());
    let weft_fibers = 1.0 - twist_amp * 0.5 * (1.0 - (fy * TAU * 8.0 + fx * TAU).cos());

    let h_warp = warp_prof * warp_arch * warp_fibers * if warp_over { 1.0 } else { 0.42 };
    let h_weft = weft_prof * weft_arch * weft_fibers * if !warp_over { 1.0 } else { 0.42 };

    h_warp.max(h_weft).clamp(0.0, 1.0)
}

// ---------- Anisotropic Scratch (Brushed Metal / CNC Concentric Turning) ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchMode {
    Linear,
    Concentric,
    Crosshatch,
}

impl ScratchMode {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "concentric" | "radial" | "lathe" => ScratchMode::Concentric,
            "crosshatch" | "cross" => ScratchMode::Crosshatch,
            _ => ScratchMode::Linear,
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_aniso_scratch(
    u: f32,
    v: f32,
    mode: ScratchMode,
    scale: f32,
    angle_deg: f32,
    density: f32,
    length: f32,
    depth: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let sc = scale.max(4.0);
    let len = length.clamp(0.1, 1.0);
    let dep = depth.clamp(0.05, 1.0);
    let dens = density.clamp(0.1, 2.0);

    // Periodic anisotropic brush streak function along an integer-snapped direction or axis
    let brush_axis = |a: f32, b: f32, s: u32| -> f32 {
        // High-frequency perpendicular striations (scale * 12) + low-frequency parallel fade (scale / len)
        let f_perp = (sc * 6.0).round().max(8.0);
        let f_para = (sc * 0.35 / len).round().max(2.0);
        let n1 = torus_simplex_2d(a * 1.0, b * 1.0, f_para, s);
        // Combine 1D periodic high-frequency streak spectrum along b
        let ang_b = b * TAU;
        let streak_coarse = torus_simplex_2d(
            (a * f_para).rem_euclid(1.0),
            (b * f_perp * 0.25).rem_euclid(1.0),
            4.0,
            s.wrapping_add(131),
        );
        // Fine deterministic brushed grooves along b
        let idx = (b * f_perp * 4.0).floor() as i32;
        let f = (b * f_perp * 4.0) - idx as f32;
        let period = (f_perp * 4.0).round() as i32;
        let v0 = hash_f32(hash2(idx.rem_euclid(period), 0, s));
        let v1 = hash_f32(hash2((idx + 1).rem_euclid(period), 0, s));
        let fine = v0 + (v1 - v0) * f;
        let mod_para = 0.65 + 0.35 * (ang_b * 2.0 + n1 * TAU).sin().abs();
        (0.55 * fine + 0.35 * streak_coarse + 0.10 * mod_para).clamp(0.0, 1.0)
    };

    let raw = match mode {
        ScratchMode::Linear => {
            // Snap angle to nearest periodic rational slope (0, 90, 45, -45) for 100% seamlessness
            let q = ((angle_deg.rem_euclid(180.0) / 45.0).round() as i32) % 4;
            match q {
                0 => brush_axis(uu, vv, seed),
                1 => brush_axis((uu + vv).rem_euclid(1.0), (uu - vv).rem_euclid(1.0), seed),
                2 => brush_axis(vv, uu, seed),
                _ => brush_axis((uu - vv).rem_euclid(1.0), (uu + vv).rem_euclid(1.0), seed),
            }
        }
        ScratchMode::Crosshatch => {
            let a = brush_axis(uu, vv, seed);
            let b = brush_axis(vv, uu, seed.wrapping_add(4099));
            0.5 * (a + b)
        }
        ScratchMode::Concentric => {
            // Seamless tiled concentric CNC lathe pattern: periodic cosine-blended radial rings
            let cx = uu - 0.5;
            let cy = vv - 0.5;
            let r = (cx * cx + cy * cy).sqrt();
            // Periodic radial function using wrapped min-distance to 4 corners + center
            let r_tile = {
                let dx = (uu - 0.5).abs();
                let dy = (vv - 0.5).abs();
                (dx * dx + dy * dy).sqrt()
            };
            let rings = 0.5 + 0.5 * (r_tile * sc * TAU * 3.0).sin();
            let ring_var = torus_simplex_2d(uu, vv, sc * 0.5, seed);
            let groove = 0.5 + 0.5 * ((r * sc * TAU * 6.0 + ring_var * 2.0).sin());
            // Smooth boundary fade to periodic ring harmonic near tile edge so seam MSE == 0
            let edge_w = smoothstep(0.32, 0.5, (uu - 0.5).abs().max((vv - 0.5).abs()));
            let seamless_edge = 0.5 + 0.5 * ((uu * TAU * 4.0).cos() * (vv * TAU * 4.0).cos());
            let c = rings * 0.55 + groove * 0.35 + ring_var * 0.10;
            c * (1.0 - edge_w * 0.35) + seamless_edge * (edge_w * 0.35)
        }
    };

    // Add sparse deeper micro-scratches
    let micro = torus_simplex_2d(uu, vv, sc * 1.8, seed.wrapping_add(881));
    let deep_cut = if micro > (1.0 - 0.12 * dens).clamp(0.55, 0.96) {
        (1.0 - micro) * 3.0
    } else {
        1.0
    };

    let base = 0.5 + (raw - 0.5) * dep;
    (base * deep_cut.clamp(0.45, 1.0)).clamp(0.0, 1.0)
}

// ---------- Gradient & Parametric Shape SDF ----------

#[inline]
pub fn eval_gradient(u: f32, v: f32, mode: &str, scale: f32) -> f32 {
    let sc = scale.max(1.0).round();
    let uu = (u.rem_euclid(1.0) * sc).rem_euclid(1.0);
    let vv = (v.rem_euclid(1.0) * sc).rem_euclid(1.0);
    match mode.to_ascii_lowercase().as_str() {
        "radial" => {
            let dx = uu - 0.5;
            let dy = vv - 0.5;
            (1.0 - (dx * dx + dy * dy).sqrt() * 2.0).clamp(0.0, 1.0)
        }
        "axial" => 1.0 - (vv - 0.5).abs() * 2.0,
        "saw" => 0.5 - 0.5 * (uu * TAU).cos(), // seamless periodic wave
        "checker" => {
            let cx = (u.rem_euclid(1.0) * sc * 2.0).floor() as i32;
            let cy = (v.rem_euclid(1.0) * sc * 2.0).floor() as i32;
            if ((cx + cy) & 1) == 0 { 1.0 } else { 0.0 }
        }
        _ => {
            // Seamless mirrored linear gradient (triangle wave) so u=0 and u=1 match!
            1.0 - (uu - 0.5).abs() * 2.0
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_shape(
    u: f32,
    v: f32,
    kind: &str,
    sides: u32,
    repeat_x: u32,
    repeat_y: u32,
    radius: f32,
    roundness: f32,
    falloff: f32,
    rot_deg: f32,
) -> f32 {
    let rx = repeat_x.max(1) as f32;
    let ry = repeat_y.max(1) as f32;
    let lx = (u.rem_euclid(1.0) * rx).rem_euclid(1.0) - 0.5;
    let ly = (v.rem_euclid(1.0) * ry).rem_euclid(1.0) - 0.5;
    let rad = rot_deg.to_radians();
    let (sa, ca) = rad.sin_cos();
    let px = lx * ca - ly * sa;
    let py = lx * sa + ly * ca;

    let r = radius.clamp(0.05, 0.49);
    let sd = match kind.to_ascii_lowercase().as_str() {
        "square" | "box" => {
            let b = r - roundness.clamp(0.0, r * 0.9);
            let qx = px.abs() - b;
            let qy = py.abs() - b;
            let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
            let inn = qx.max(qy).min(0.0);
            out + inn - roundness.clamp(0.0, r * 0.9)
        }
        "polygon" => {
            let n = sides.clamp(3, 12) as f32;
            let an = PI / n;
            let ang = py.atan2(px);
            let sector = ((ang + PI) / (2.0 * an)).floor();
            let a = ang - (sector * 2.0 * an - PI + an);
            let dist = (px * px + py * py).sqrt();
            dist * a.cos() - r * an.cos()
        }
        "star" => {
            let n = sides.clamp(3, 12) as f32;
            let ang = py.atan2(px);
            let dist = (px * px + py * py).sqrt();
            let mod_r = r * (0.65 + 0.35 * (ang * n).cos());
            dist - mod_r
        }
        "capsule" => {
            let h = r * 0.5;
            let qy = py - py.clamp(-h, h);
            (px * px + qy * qy).sqrt() - r * 0.45
        }
        "paraboloid" => {
            let d = (px * px + py * py) / (r * r);
            return (1.0 - d).clamp(0.0, 1.0);
        }
        "thorn" => {
            let d = (px.abs().sqrt() + py.abs().sqrt()).powi(2) / (2.0 * r);
            return (1.0 - d).clamp(0.0, 1.0);
        }
        _ => (px * px + py * py).sqrt() - r, // circle
    };

    let fo = falloff.clamp(0.005, 0.45);
    1.0 - smoothstep(-fo * 0.25, fo, sd)
}
