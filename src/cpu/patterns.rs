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
    Twill31,
}

impl WeavePattern {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "plain" => WeavePattern::Plain,
            "satin" => WeavePattern::Satin,
            "basket" => WeavePattern::Basket,
            "twill_3_1" | "twill31" | "denim" | "3_1" => WeavePattern::Twill31,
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
        WeavePattern::Twill | WeavePattern::Twill31 | WeavePattern::Basket => 4,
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
        WeavePattern::Twill31 => ((ix + iy).rem_euclid(4)) < 3,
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
        WeavePattern::Twill | WeavePattern::Twill31 => ((ix + iy) as f32 + fy) * (PI * 0.5),
        _ => ((ix + iy) as f32 + fy) * PI,
    };
    let weft_phase = match pattern {
        WeavePattern::Twill | WeavePattern::Twill31 => ((ix + iy) as f32 + fx) * (PI * 0.5),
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

// ---------- Substance Splatter (Periodic Multi-Instance Tile/Decal Splatter) ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplatterPattern {
    Splat,
    Chip,
    Flake,
    Circle,
    Square,
    Diamond,
}

impl SplatterPattern {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "chip" | "chips" | "spall" => SplatterPattern::Chip,
            "flake" | "flakes" | "splinter" => SplatterPattern::Flake,
            "circle" | "dot" | "drop" => SplatterPattern::Circle,
            "square" | "box" | "tile" => SplatterPattern::Square,
            "diamond" | "shard" => SplatterPattern::Diamond,
            _ => SplatterPattern::Splat,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplatterBlend {
    Max,
    Add,
    Height,
}

impl SplatterBlend {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "add" => SplatterBlend::Add,
            "height" | "depth" | "overlap" => SplatterBlend::Height,
            _ => SplatterBlend::Max,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SplatterParams {
    pub pattern: SplatterPattern,
    pub count: u32,
    pub layers: u32,
    pub scale: f32,
    pub scale_var: f32,
    pub rot_var: f32,
    pub lum_var: f32,
    pub jitter: f32,
    pub density: f32,
    pub softness: f32,
    pub blend_mode: SplatterBlend,
    pub seed: u32,
}

/// 100% periodic multi-layer procedural splatter / flake / chip generator on the flat 2-torus.
#[inline]
pub fn eval_splatter(u: f32, v: f32, p: &SplatterParams) -> f32 {
    let n = p.count.clamp(2, 32) as i32;
    let num_layers = p.layers.clamp(1, 4);
    let base_scale = p.scale.clamp(0.05, 1.1);
    let sc_var = p.scale_var.clamp(0.0, 0.9);
    let rot_var = p.rot_var.clamp(0.0, 1.0);
    let lum_var = p.lum_var.clamp(0.0, 0.9);
    let jit = p.jitter.clamp(0.0, 1.0) * 0.9;
    let dens = p.density.clamp(0.05, 1.0);
    let soft = p.softness.clamp(0.01, 0.8);

    let mut acc = 0.0f32;
    let mut best_depth = -1.0f32;
    let mut best_val = 0.0f32;

    for lay in 0..num_layers {
        let lay_seed = p.seed.wrapping_add(lay.wrapping_mul(7919));
        let off_u = hash_f32(hash_u32(lay_seed ^ 0x243f_6a88));
        let off_v = hash_f32(hash_u32(lay_seed ^ 0x85a3_08d3));
        let gu = (u.rem_euclid(1.0) + off_u).rem_euclid(1.0) * n as f32;
        let gv = (v.rem_euclid(1.0) + off_v).rem_euclid(1.0) * n as f32;
        let cx = gu.floor() as i32;
        let cy = gv.floor() as i32;
        let fx = gu - cx as f32;
        let fy = gv - cy as f32;

        for oy in -1..=1 {
            for ox in -1..=1 {
                let nx = (cx + ox).rem_euclid(n);
                let ny = (cy + oy).rem_euclid(n);
                let h0 = hash2(nx, ny, lay_seed);
                if hash_f32(h0) > dens {
                    continue;
                }
                let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
                let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
                let h3 = hash_u32(h2.wrapping_add(0xc2b2_ae35));
                let h4 = hash_u32(h3.wrapping_add(0x27d4_eb2f));

                let jx = 0.5 + (hash_f32(h1) - 0.5) * jit;
                let jy = 0.5 + (hash_f32(h2) - 0.5) * jit;
                let dx = fx - (ox as f32 + jx);
                let dy = fy - (oy as f32 + jy);
                let sc = (base_scale * (1.0 - sc_var * hash_f32(h3))).max(0.02);
                let bound = sc * 1.65;
                if dx * dx + dy * dy > bound * bound {
                    continue;
                }

                let ang = hash_f32(h4) * TAU * rot_var;
                let (sa, ca) = ang.sin_cos();
                let inv_sc = 1.0 / sc;
                let lx = (dx * ca + dy * sa) * inv_sc;
                let ly = (-dx * sa + dy * ca) * inv_sc;

                let sd = match p.pattern {
                    SplatterPattern::Circle => (lx * lx + ly * ly).sqrt() - 1.0,
                    SplatterPattern::Square => lx.abs().max(ly.abs()) - 0.85,
                    SplatterPattern::Diamond => (lx.abs() + ly.abs()) - 1.0,
                    SplatterPattern::Flake => {
                        let ex = lx * 0.55;
                        let ey = ly * 1.85;
                        (ex * ex + ey * ey).sqrt() - 0.95
                    }
                    SplatterPattern::Chip => {
                        let ex = lx * (0.75 + 0.55 * hash_f32(h1));
                        let ey = ly * (0.75 + 0.55 * hash_f32(h2));
                        let sides = (4 + (h3 % 3)) as f32;
                        let an = PI / sides;
                        let a = ey.atan2(ex);
                        let sector = ((a + PI) / (2.0 * an)).floor();
                        let da = a - (sector * 2.0 * an - PI + an);
                        (ex * ex + ey * ey).sqrt() * da.cos() - 0.78 * an.cos()
                    }
                    SplatterPattern::Splat => {
                        let a = ly.atan2(lx);
                        let ph1 = hash_f32(h1) * TAU;
                        let ph2 = hash_f32(h2) * TAU;
                        let ph3 = hash_f32(h4) * TAU;
                        let r_mod = 0.76
                            + 0.22 * (a * 3.0 + ph1).cos()
                            + 0.16 * (a * 5.0 + ph2).sin()
                            + 0.10 * (a * 7.0 + ph3).cos();
                        (lx * lx + ly * ly).sqrt() - r_mod
                    }
                };

                let m = 1.0 - smoothstep(-soft, soft, sd);
                if m <= 1e-4 {
                    continue;
                }
                let lum = 1.0 - lum_var * hash_f32(hash_u32(h4 ^ 0x517c_c1b7));
                let val = (m * lum).clamp(0.0, 1.0);

                match p.blend_mode {
                    SplatterBlend::Max => {
                        if val > acc {
                            acc = val;
                        }
                    }
                    SplatterBlend::Add => {
                        acc = (acc + val).min(1.0);
                    }
                    SplatterBlend::Height => {
                        let depth = hash_f32(hash_u32(h0 ^ 0x1b87_3593)) + lay as f32 * 0.25;
                        if depth > best_depth && m > 0.08 {
                            best_depth = depth;
                            best_val = val;
                        }
                    }
                }
            }
        }
    }

    match p.blend_mode {
        SplatterBlend::Height => best_val,
        _ => acc,
    }
}

/// Periodic 2D Cubic Bézier / Catmull-Rom / Polyline SDF Stroke generator.
/// Evaluates shortest distance on the flat 2-torus across 3×3 wrapped offsets for 100% seamless tiling.
#[allow(clippy::too_many_arguments)]
pub fn eval_spline_stroke(
    u: f32,
    v: f32,
    points: &[(f32, f32)],
    width: f32,
    softness: f32,
    repeat: f32,
    closed: bool,
    polyline: bool,
) -> f32 {
    const DEFAULT_PTS: [(f32, f32); 4] = [(0.0, 0.5), (0.33, 0.72), (0.67, 0.28), (1.0, 0.5)];
    let pts: &[(f32, f32)] = if points.len() >= 2 {
        &points[..points.len().min(16)]
    } else {
        &DEFAULT_PTS
    };
    let n = pts.len();
    let rep = repeat.clamp(1.0, 32.0).round();
    let ux = (u.rem_euclid(1.0) * rep).rem_euclid(1.0);
    let vy = (v.rem_euclid(1.0) * rep).rem_euclid(1.0);

    #[inline(always)]
    fn seg_d2_torus(ux: f32, vy: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
        let abx = b.0 - a.0;
        let aby = b.1 - a.1;
        let ab_len2 = (abx * abx + aby * aby).max(1e-10);
        let mut best = f32::INFINITY;
        for oy in -1..=1 {
            let py = vy + oy as f32 - a.1;
            for ox in -1..=1 {
                let px = ux + ox as f32 - a.0;
                let t = ((px * abx + py * aby) / ab_len2).clamp(0.0, 1.0);
                let dx = px - abx * t;
                let dy = py - aby * t;
                let d2 = dx * dx + dy * dy;
                if d2 < best {
                    best = d2;
                }
            }
        }
        best
    }

    let mut min_d2 = f32::INFINITY;
    if polyline {
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let d2 = seg_d2_torus(ux, vy, a, b);
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
    } else if n == 4 && !closed {
        let (p0, p1, p2, p3) = (pts[0], pts[1], pts[2], pts[3]);
        let steps = 16usize;
        let mut prev = p0;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let it = 1.0 - t;
            let w0 = it * it * it;
            let w1 = 3.0 * it * it * t;
            let w2 = 3.0 * it * t * t;
            let w3 = t * t * t;
            let cur = (
                w0 * p0.0 + w1 * p1.0 + w2 * p2.0 + w3 * p3.0,
                w0 * p0.1 + w1 * p1.1 + w2 * p2.1 + w3 * p3.1,
            );
            let d2 = seg_d2_torus(ux, vy, prev, cur);
            if d2 < min_d2 {
                min_d2 = d2;
            }
            prev = cur;
        }
    } else {
        let segs = if closed { n } else { n - 1 };
        let steps = 8usize;
        let get_pt = |idx: isize| -> (f32, f32) {
            if closed {
                pts[idx.rem_euclid(n as isize) as usize]
            } else {
                pts[idx.clamp(0, n as isize - 1) as usize]
            }
        };
        for i in 0..segs {
            let ii = i as isize;
            let p0 = get_pt(ii - 1);
            let p1 = get_pt(ii);
            let p2 = get_pt(ii + 1);
            let p3 = get_pt(ii + 2);
            let mut prev = p1;
            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let t2 = t * t;
                let t3 = t2 * t;
                let cx = 0.5
                    * ((2.0 * p1.0)
                        + (-p0.0 + p2.0) * t
                        + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2
                        + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
                let cy = 0.5
                    * ((2.0 * p1.1)
                        + (-p0.1 + p2.1) * t
                        + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2
                        + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
                let cur = (cx, cy);
                let d2 = seg_d2_torus(ux, vy, prev, cur);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
                prev = cur;
            }
        }
    }

    let hw = width.clamp(0.002, 0.25) * 0.5;
    let sf = softness.clamp(0.001, 0.15);
    (1.0 - smoothstep(hw - sf, hw + sf, min_d2.sqrt())).clamp(0.0, 1.0)
}

/// Periodic 2D Gray-Scott Reaction-Diffusion PDE organic pattern generator.
/// Uses Karl Sims' 9-point isotropic toroidal Laplacian with strict [0, 1] stability clamping.
/// `step_px` scales with target resolution / `scale` so Turing coral/stripe wavelengths stay consistent from 128px to 4K!
pub fn eval_reaction_diffusion(
    width: u32,
    height: u32,
    feed: f32,
    kill: f32,
    iters: u32,
    scale: f32,
    seed: u32,
) -> crate::image::ScalarBuf {
    let w = width as usize;
    let h = height as usize;
    let n_px = w * h;
    let f = feed.clamp(0.01, 0.09);
    let k = kill.clamp(0.03, 0.075);
    let steps = iters.clamp(20, 600);
    let sc = scale.clamp(1.0, 16.0);
    let grid = (sc.round() as i32).clamp(2, 16);
    let step_px = ((width.max(height) as f32) / (sc * 32.0)).round().max(1.0) as i32;

    // Seed periodic chemical B droplets on a `grid x grid` toroidal lattice
    let mut cur_a = vec![1.0f32; n_px];
    let mut cur_b = vec![0.0f32; n_px];
    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;
    for y in 0..h {
        let v = (y as f32 + 0.5) * inv_h;
        let gv = v * grid as f32;
        let cy = gv.floor() as i32;
        let fy = gv - cy as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) * inv_w;
            let gu = u * grid as f32;
            let cx = gu.floor() as i32;
            let fx = gu - cx as f32;
            let mut seeded = false;
            for oy in -1..=1 {
                let ny = (cy + oy).rem_euclid(grid);
                for ox in -1..=1 {
                    let nx = (cx + ox).rem_euclid(grid);
                    let h0 = hash2(nx, ny, seed);
                    let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
                    let jx = 0.25 + 0.5 * hash_f32(h0);
                    let jy = 0.25 + 0.5 * hash_f32(h1);
                    let dx = fx - (ox as f32 + jx);
                    let dy = fy - (oy as f32 + jy);
                    if dx * dx + dy * dy < 0.055 {
                        seeded = true;
                    }
                }
            }
            if seeded {
                let idx = y * w + x;
                cur_a[idx] = 0.5;
                cur_b[idx] = 0.25 + 0.25 * hash_f32(hash2(x as i32, y as i32, seed.wrapping_add(7)));
            }
        }
    }

    let mut nxt_a = vec![0.0f32; n_px];
    let mut nxt_b = vec![0.0f32; n_px];
    let wi = width as i32;
    let hi = height as i32;

    for _ in 0..steps {
        let step_rows = |y0: usize, a_dst: &mut [f32], b_dst: &mut [f32], ca: &[f32], cb: &[f32]| {
            let rows = a_dst.len() / w;
            for ly in 0..rows {
                let y = (y0 + ly) as i32;
                let ym = (y - step_px).rem_euclid(hi) as usize * w;
                let yc = y as usize * w;
                let yp = (y + step_px).rem_euclid(hi) as usize * w;
                let row_off = ly * w;
                for x in 0..w {
                    let xi = x as i32;
                    let xm = (xi - step_px).rem_euclid(wi) as usize;
                    let xp = (xi + step_px).rem_euclid(wi) as usize;

                    let a = ca[yc + x];
                    let b = cb[yc + x];
                    let lap_a = -a
                        + 0.2 * (ca[yc + xm] + ca[yc + xp] + ca[ym + x] + ca[yp + x])
                        + 0.05 * (ca[ym + xm] + ca[ym + xp] + ca[yp + xm] + ca[yp + xp]);
                    let lap_b = -b
                        + 0.2 * (cb[yc + xm] + cb[yc + xp] + cb[ym + x] + cb[yp + x])
                        + 0.05 * (cb[ym + xm] + cb[ym + xp] + cb[yp + xm] + cb[yp + xp]);
                    let abb = a * b * b;
                    a_dst[row_off + x] = (a + (lap_a - abb + f * (1.0 - a))).clamp(0.0, 1.0);
                    b_dst[row_off + x] = (b + (0.5 * lap_b + abb - (k + f) * b)).clamp(0.0, 1.0);
                }
            }
        };

        #[cfg(target_arch = "wasm32")]
        {
            step_rows(0, &mut nxt_a, &mut nxt_b, &cur_a, &cur_b);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(h.max(1));
            let chunk_rows = h.div_ceil(threads);
            let ca_ref = &cur_a[..];
            let cb_ref = &cur_b[..];
            std::thread::scope(|scope| {
                for (ci, (sa, sb)) in nxt_a
                    .chunks_mut(chunk_rows * w)
                    .zip(nxt_b.chunks_mut(chunk_rows * w))
                    .enumerate()
                {
                    let y0 = ci * chunk_rows;
                    scope.spawn(move || step_rows(y0, sa, sb, ca_ref, cb_ref));
                }
            });
        }

        std::mem::swap(&mut cur_a, &mut nxt_a);
        std::mem::swap(&mut cur_b, &mut nxt_b);
    }

    let data: Vec<f32> = cur_b.into_iter().map(|b| (b * 2.5).clamp(0.0, 1.0)).collect();
    crate::image::ScalarBuf {
        width,
        height,
        data,
    }
}

/// Multi-scale torus-wrapping Voronoi-warped fracture network (`cracks`).
/// Uses Inigo Quilez exact perpendicular-bisector Voronoi edge distance, 4D torus simplex
/// domain warping for organic meandering branches, and tapered depth modulation.
/// Output in `[0, 1]`: `1.0` at crack crevice center, `0.0` on intact surface.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_cracks(
    u: f32,
    v: f32,
    scale: f32,
    width: f32,
    warp: f32,
    octaves: u32,
    taper: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let base_sc = (scale.round() as i32).clamp(2, 64);
    let w_base = width.clamp(0.005, 0.25);
    let warp_k = warp.clamp(0.0, 0.5);
    let octs = octaves.clamp(1, 4);
    let tap = taper.clamp(0.0, 1.0);

    let mut acc = 0.0f32;
    let mut amp = 1.0f32;
    let mut w_scale = 1.0f32;

    for o in 0..octs {
        let p = (base_sc << o).min(64);
        let pf = p as f32;
        let o_seed = seed.wrapping_add(o.wrapping_mul(1607));

        let (su, sv) = if warp_k > 1e-5 {
            let w_amp = warp_k * 0.22 / (1.0 + o as f32 * 0.45);
            let wx = torus_simplex_2d(uu, vv, pf * 1.5, o_seed.wrapping_add(911)) - 0.5;
            let wy = torus_simplex_2d(uu + 0.37, vv + 0.61, pf * 1.5, o_seed.wrapping_add(1733)) - 0.5;
            ((uu + wx * w_amp).rem_euclid(1.0), (vv + wy * w_amp).rem_euclid(1.0))
        } else {
            (uu, vv)
        };

        let gx = su * pf;
        let gy = sv * pf;
        let cx = gx.floor() as i32;
        let cy = gy.floor() as i32;
        let fx = gx - cx as f32;
        let fy = gy - cy as f32;

        // Pass 1: find closest cell feature point vector `mb`
        let mut best_d2 = f32::INFINITY;
        let mut mb_x = 0.0f32;
        let mut mb_y = 0.0f32;
        let mut best_ox = 0i32;
        let mut best_oy = 0i32;
        let mut pts = [(0.0f32, 0.0f32); 9];

        for oy in -1..=1 {
            for ox in -1..=1 {
                let nx = (cx + ox).rem_euclid(p);
                let ny = (cy + oy).rem_euclid(p);
                let h = hash2(nx, ny, o_seed);
                let h2 = hash_u32(h.wrapping_add(0x9e37_79b9));
                let rx = 0.5 + (hash_f32(h) - 0.5) * 0.88;
                let ry = 0.5 + (hash_f32(h2) - 0.5) * 0.88;
                let dx = ox as f32 + rx - fx;
                let dy = oy as f32 + ry - fy;
                let slot = ((oy + 1) * 3 + (ox + 1)) as usize;
                pts[slot] = (dx, dy);
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    mb_x = dx;
                    mb_y = dy;
                    best_ox = ox;
                    best_oy = oy;
                }
            }
        }

        // Pass 2: exact perpendicular distance to closest Voronoi cell bisector edge
        let mut edge_d = f32::INFINITY;
        for oy in -1..=1 {
            for ox in -1..=1 {
                if ox == best_ox && oy == best_oy {
                    continue;
                }
                let slot = ((oy + 1) * 3 + (ox + 1)) as usize;
                let (rx, ry) = pts[slot];
                let bx = rx - mb_x;
                let by = ry - mb_y;
                let blen = (bx * bx + by * by).sqrt();
                if blen > 1e-5 {
                    let mid_x = 0.5 * (mb_x + rx);
                    let mid_y = 0.5 * (mb_y + ry);
                    let dist = (mid_x * bx + mid_y * by) / blen;
                    if dist < edge_d {
                        edge_d = dist;
                    }
                }
            }
        }

        let taper_n = torus_simplex_2d(
            uu + 0.19,
            vv + 0.73,
            (pf * 0.75).max(1.0),
            o_seed.wrapping_add(2819),
        );
        let w_eff = (w_base * w_scale * (1.0 - tap * 0.72 * (1.0 - taper_n))).max(0.002);
        let raw_crack = 1.0 - smoothstep(0.0, w_eff, edge_d.max(0.0));
        let shaped = raw_crack.powf(1.0 + tap * 0.6);
        let contrib = shaped * amp;
        if contrib > acc {
            acc = contrib;
        }
        amp *= 0.65;
        w_scale *= 0.72;
    }

    acc.clamp(0.0, 1.0)
}

/// Periodic AAA Industrial Textile Weave Generator (`fabric_weave`).
/// Supports `plain`, `twill` (2/2), `twill_3_1` (3/1 denim), `satin`, and `basket`,
/// with rounded yarn cross-sections, sinusoidal crimp arch, spun twist striations,
/// and 4 output modes (`0=height`, `1=warp_mask`, `2=weft_mask`, `3=crevice`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_fabric_weave(
    u: f32,
    v: f32,
    pattern: WeavePattern,
    warp_count: u32,
    weft_count: u32,
    thread_width: f32,
    crimp: f32,
    twist: f32,
    gap: f32,
    out_mode: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let period: u32 = match pattern {
        WeavePattern::Plain => 2,
        WeavePattern::Satin => 5,
        _ => 4,
    };
    let nx = (warp_count.max(period).div_ceil(period) * period) as f32;
    let ny = (weft_count.max(period).div_ceil(period) * period) as f32;

    let gx = uu * nx;
    let gy = vv * ny;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32;
    let fy = gy - iy as f32;

    let warp_over = match pattern {
        WeavePattern::Plain => ((ix + iy) & 1) == 0,
        WeavePattern::Twill => (ix + iy).rem_euclid(4) < 2,
        WeavePattern::Twill31 => (ix + iy).rem_euclid(4) < 3,
        WeavePattern::Satin => (ix + iy * 2).rem_euclid(5) == 0,
        WeavePattern::Basket => ((ix.div_euclid(2) + iy.div_euclid(2)) & 1) == 0,
    };

    let tw = (thread_width.clamp(0.25, 0.98) * (1.0 - gap.clamp(0.0, 0.45))).clamp(0.2, 0.98);
    let hw = tw * 0.5;
    let wdx = (fx - 0.5).abs() / hw;
    let wdy = (fy - 0.5).abs() / hw;
    let wp = if wdx < 1.0 { (1.0 - wdx * wdx).sqrt() } else { 0.0 };
    let fp = if wdy < 1.0 { (1.0 - wdy * wdy).sqrt() } else { 0.0 };

    let crimp_k = crimp.clamp(0.05, 1.0);
    let fy_crest = ((fy - 0.5) * PI).cos().max(0.0);
    let fx_crest = ((fx - 0.5) * PI).cos().max(0.0);
    let wa = if warp_over {
        (1.0 - 0.48 * crimp_k) + 0.48 * crimp_k * fy_crest
    } else {
        (1.0 - 0.62 * crimp_k) + 0.22 * crimp_k * (1.0 - fy_crest)
    };
    let fa = if !warp_over {
        (1.0 - 0.48 * crimp_k) + 0.48 * crimp_k * fx_crest
    } else {
        (1.0 - 0.62 * crimp_k) + 0.22 * crimp_k * (1.0 - fx_crest)
    };

    let twist_k = twist.clamp(0.0, 0.4);
    let wf = 1.0 - twist_k * 0.45 * (1.0 - (fx * TAU * 6.0 + fy * TAU).cos());
    let ff = 1.0 - twist_k * 0.45 * (1.0 - (fy * TAU * 6.0 + fx * TAU).cos());

    let hw_v = wp * wa * wf * if warp_over { 1.0 } else { 0.38 };
    let hf_v = fp * fa * ff * if !warp_over { 1.0 } else { 0.38 };
    let height = hw_v.max(hf_v).clamp(0.0, 1.0);

    match out_mode {
        1 => {
            if hw_v > hf_v {
                smoothstep(0.0, 0.15, wp)
            } else {
                0.0
            }
        }
        2 => {
            if hf_v > hw_v {
                smoothstep(0.0, 0.15, fp)
            } else {
                0.0
            }
        }
        3 => (1.0 - height).clamp(0.0, 1.0),
        _ => height,
    }
}

/// Periodic Annual-Ring Wood Grain Generator (`wood_grain`).
/// Synthesizes 100% torus-periodic annual growth rings with asymmetric earlywood/latewood
/// pulse profiles, cathedral grain distortion, toroidal wood knots with swirling ring deflection,
/// and fine anisotropic longitudinal vessel fibers.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_wood_grain(
    u: f32,
    v: f32,
    rings: f32,
    distortion: f32,
    knots: u32,
    fiber_scale: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let ring_freq = rings.round().clamp(2.0, 64.0);
    let dist = distortion.clamp(0.0, 1.0);
    let n_knots = knots.min(8);
    let f_sc = fiber_scale.clamp(4.0, 96.0);

    let w1 = (torus_simplex_2d(uu, vv, 3.0, seed.wrapping_add(101)) - 0.5) * dist * 0.45;
    let w2 = (torus_simplex_2d(uu, vv, 7.0, seed.wrapping_add(211)) - 0.5) * dist * 0.14;
    let warp_u = w1 + w2;

    let mut knot_ring = 0.0f32;
    let mut knot_core = 0.0f32;
    for k in 0..n_knots {
        let h0 = hash2(k as i32 * 13 + 7, 19, seed.wrapping_add(977));
        let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
        let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
        let ku = hash_f32(h0);
        let kv = hash_f32(h1);
        let kr = 0.042 + 0.038 * hash_f32(h2);
        let du = (uu - ku + 0.5).rem_euclid(1.0) - 0.5;
        let dv = (vv - kv + 0.5).rem_euclid(1.0) - 0.5;
        let dv_s = dv * 0.48; // elongated along trunk grain (V)
        let d2 = du * du + dv_s * dv_s;
        let d = d2.sqrt();
        knot_ring += (-d2 / (kr * kr * 2.2)).exp() * 2.2;
        let core = 1.0 - smoothstep(kr * 0.15, kr * 1.15, d);
        if core > knot_core {
            knot_core = core;
        }
    }

    let phi = (uu + warp_u) * ring_freq + knot_ring;
    let theta = phi * TAU;
    let skewed = (0.5 + 0.5 * (theta + 0.65 * theta.sin()).sin()).clamp(0.0, 1.0);
    let ring = skewed.powf(2.2);

    // Anisotropic 4D torus simplex longitudinal wood fibers
    let au = uu * TAU;
    let av = vv * TAU;
    let ru = f_sc / TAU;
    let rv = (f_sc * 0.15).max(2.0) / TAU;
    let fibers = crate::cpu::noise::simplex_4d(
        au.cos() * ru,
        au.sin() * ru,
        av.cos() * rv,
        av.sin() * rv,
        seed.wrapping_add(509),
    );

    let val = (0.18 + 0.62 * ring + 0.20 * fibers) * (1.0 - 0.55 * knot_core)
        + 0.12 * knot_core * (1.0 - ring);
    val.clamp(0.0, 1.0)
}

/// Seamless Periodic Micro-Scratches / Brushed Wear Generator (`scratches`).
/// Scatters tapered linear or gently curved micro-scratches across a 2-layer periodic torus grid
/// with controlled density (`count`), length, line width, primary angle, directional jitter,
/// parabolic arc curvature, and deterministic seed.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_scratches(
    u: f32,
    v: f32,
    count: u32,
    length: f32,
    width: f32,
    angle_deg: f32,
    jitter: f32,
    curvature: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let cnt = count.clamp(4, 256);
    let grid = ((cnt as f32 * 0.5).sqrt().round() as i32).clamp(2, 16);
    let gf = grid as f32;
    let half_len = (length.clamp(0.02, 0.6) * 0.5 * gf).clamp(0.08, 1.10);
    let w_base = (width.clamp(0.0005, 0.04) * gf).max(0.004);
    let base_rad = angle_deg.to_radians();
    let jit = jitter.clamp(0.0, 1.0);
    let curv = curvature.clamp(0.0, 1.0);
    let dens = (cnt as f32 / (2.0 * gf * gf)).clamp(0.15, 1.0);

    let mut acc = 0.0f32;
    for lay in 0..2i32 {
        let lay_seed = seed.wrapping_add((lay as u32).wrapping_mul(2654_4357));
        let gx = (uu + lay as f32 * 0.371).rem_euclid(1.0) * gf;
        let gy = (vv + lay as f32 * 0.619).rem_euclid(1.0) * gf;
        let cx = gx.floor() as i32;
        let cy = gy.floor() as i32;
        let fx = gx - cx as f32;
        let fy = gy - cy as f32;

        for oy in -1..=1 {
            for ox in -1..=1 {
                let nx = (cx + ox).rem_euclid(grid);
                let ny = (cy + oy).rem_euclid(grid);
                let h0 = hash2(nx, ny, lay_seed);
                if hash_f32(h0) > dens {
                    continue;
                }
                let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
                let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
                let h3 = hash_u32(h2.wrapping_add(0xc2b2_ae35));
                let h4 = hash_u32(h3.wrapping_add(0x27d4_eb2f));
                let h5 = hash_u32(h4.wrapping_add(0x1656_67b1));

                let jx = 0.15 + hash_f32(h1) * 0.70;
                let jy = 0.15 + hash_f32(h2) * 0.70;
                let dx = fx - (ox as f32 + jx);
                let dy = fy - (oy as f32 + jy);
                let l_i = half_len * (0.60 + 0.40 * hash_f32(h5));
                let bound = l_i + w_base + 0.15;
                if dx * dx + dy * dy > bound * bound {
                    continue;
                }

                let ang = base_rad + (hash_f32(h3) - 0.5) * PI * jit;
                let (sa, ca) = ang.sin_cos();
                let lx = dx * ca + dy * sa;
                let ly = -dx * sa + dy * ca;

                let bend = (hash_f32(h4) - 0.5) * 2.0 * curv * 0.55;
                let s = (lx / l_i).clamp(-1.0, 1.0);
                let d_seg = if lx.abs() <= l_i {
                    (ly - bend * l_i * (s * s - 0.333_333_34)).abs()
                } else {
                    let ex = lx.abs() - l_i;
                    let ey = ly - bend * l_i * 0.666_666_7;
                    (ex * ex + ey * ey).sqrt()
                };

                let tip = (1.0 - s * s).max(0.0).sqrt();
                let w_eff = (w_base * (0.35 + 0.65 * tip)).max(0.002);
                let mask = 1.0 - smoothstep(0.0, w_eff, d_seg);
                let val = mask * (0.55 + 0.45 * hash_f32(h0 ^ 0x517c_c1b7)) * (0.25 + 0.75 * tip);
                if val > acc {
                    acc = val;
                }
            }
        }
    }

    acc.clamp(0.0, 1.0)
}

/// SIGGRAPH Periodic Anisotropic Band-Limited Gabor Noise (`gabor_noise`, Lagae et al. 2009).
/// Convolves sparse random impulses on a torus grid with a directional Gaussian-windowed cosine
/// kernel, analytically variance-normalized into `[0, 1]`. Ideal for sand ripples, brushed silk,
/// wind striations, and fine oriented fibers.
#[inline]
pub fn eval_gabor_noise(
    u: f32,
    v: f32,
    freq: f32,
    angle_deg: f32,
    anisotropy: f32,
    density: u32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let f0 = freq.clamp(2.0, 64.0);
    let aniso = anisotropy.clamp(0.0, 0.96);
    let imp = density.clamp(1, 8);
    let grid = (f0 * 0.5).round().clamp(3.0, 24.0) as i32;
    let gf = grid as f32;

    let ay = 0.85f32;
    let ax = ay * (1.0 + aniso * 2.8);
    let k_cell = (f0 / gf).clamp(1.0, 6.0);
    let (sa, ca) = angle_deg.to_radians().sin_cos();

    let gx = uu * gf;
    let gy = vv * gf;
    let cx = gx.floor() as i32;
    let cy = gy.floor() as i32;
    let fx = gx - cx as f32;
    let fy = gy - cy as f32;

    let mut acc = 0.0f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let nx = (cx + ox).rem_euclid(grid);
            let ny = (cy + oy).rem_euclid(grid);
            let cell_h = hash2(nx, ny, seed);
            for k in 0..imp {
                let h0 = hash_u32(cell_h.wrapping_add(k.wrapping_mul(0x9e37_79b9)));
                let h1 = hash_u32(h0.wrapping_add(0x85eb_ca6b));
                let h2 = hash_u32(h1.wrapping_add(0xc2b2_ae35));
                let dx = fx - (ox as f32 + hash_f32(h0));
                let dy = fy - (oy as f32 + hash_f32(h1));
                let lx = dx * ca + dy * sa;
                let ly = -dx * sa + dy * ca;
                let env_arg = PI * (lx * lx * ax * ax + ly * ly * ay * ay);
                if env_arg < 6.0 {
                    let ph = hash_f32(h2) * TAU;
                    acc += (-env_arg).exp() * (TAU * k_cell * lx + ph).cos();
                }
            }
        }
    }

    let rms = ((imp as f32) / (4.0 * ax * ay)).sqrt().max(1e-4);
    (0.5 + acc / (rms * 3.0)).clamp(0.0, 1.0)
}

/// Periodic Domain-Warped Marble Mineral Veins Generator (`marble_veins`).
/// Snaps primary vein orientation to an integer periodic lattice vector `(kx, ky)` and warps
/// with multi-octave 4D torus simplex & ridged turbulence, layering primary veins and fine
/// capillary branches with 100% 4-way periodicity at any angle.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_marble_veins(
    u: f32,
    v: f32,
    veins: f32,
    turbulence: f32,
    sharpness: f32,
    angle_deg: f32,
    octaves: u32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let vf = veins.clamp(1.0, 24.0);
    let turb_k = turbulence.clamp(0.0, 2.0);
    let sharp = sharpness.clamp(0.5, 16.0);
    let octs = octaves.clamp(1, 8);

    let (sa, ca) = angle_deg.to_radians().sin_cos();
    let mut kx = (vf * ca).round() as i32;
    let ky = (vf * sa).round() as i32;
    if kx == 0 && ky == 0 {
        kx = vf.round().max(1.0) as i32;
    }
    let kxf = kx as f32;
    let kyf = ky as f32;

    let turb1 = crate::cpu::noise::eval_fbm(
        uu,
        vv,
        crate::cpu::noise::FbmMode::Simplex,
        3.0,
        octs,
        2.0,
        0.55,
        0.0,
        seed,
    );
    let turb2 = crate::cpu::noise::eval_fbm(
        (uu + 0.37).rem_euclid(1.0),
        (vv + 0.61).rem_euclid(1.0),
        crate::cpu::noise::FbmMode::Ridged,
        6.0,
        octs.min(4),
        2.0,
        0.52,
        0.0,
        seed.wrapping_add(733),
    );

    let phi1 = (uu * kxf + vv * kyf) + (turb1 - 0.5) * turb_k * 2.6 + (turb2 - 0.5) * turb_k * 0.65;
    let v1 = (1.0 - (phi1 * PI).sin().abs()).clamp(0.0, 1.0).powf(sharp);

    let phi2 = (uu * kxf * 2.0 - vv * kyf + 0.25) + (turb2 - 0.5) * turb_k * 3.2;
    let v2 = (1.0 - (phi2 * PI).sin().abs())
        .clamp(0.0, 1.0)
        .powf((sharp * 1.45).clamp(1.0, 20.0));

    (v1 + 0.45 * v2 * (1.0 - 0.5 * v1)).clamp(0.0, 1.0)
}

/// Torus-Periodic Free-Position Shape Splatter (`shape_splatter`).
/// Scatters `count` (1..=256) randomly positioned, rotated, and scale-varied shapes
/// (`circle`, `square`, `diamond`, `pebble`) across the flat 2-torus with exact shortest-wrap
/// distance and `max`/`add` blending. Zero grid regularity, 100% seamless across all 4 edges.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_shape_splatter(
    u: f32,
    v: f32,
    count: u32,
    radius: f32,
    scale_var: f32,
    shape: &str,
    blend: &str,
    softness: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let n = count.clamp(1, 256);
    let base_r = radius.clamp(0.005, 0.35);
    let sc_var = scale_var.clamp(0.0, 0.85);
    let soft = softness.clamp(0.01, 0.9);
    let shape_id: u32 = match shape.to_ascii_lowercase().as_str() {
        "square" | "box" | "tile" => 1,
        "diamond" | "rhombus" => 2,
        "pebble" | "stone" | "rock" | "gravel" => 3,
        _ => 0, // circle
    };
    let is_add = blend.eq_ignore_ascii_case("add");

    let mut acc = 0.0f32;
    for i in 0..n {
        let h0 = hash_u32(
            i.wrapping_add(1)
                .wrapping_mul(747_796_405)
                .wrapping_add(seed.wrapping_mul(2_891_336_453))
                .wrapping_add(1),
        );
        let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
        let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
        let h3 = hash_u32(h2.wrapping_add(0xc2b2_ae35));
        let h4 = hash_u32(h3.wrapping_add(0x27d4_eb2f));

        let cx = hash_f32(h0);
        let cy = hash_f32(h1);
        let r = (base_r * (1.0 + (hash_f32(h2) * 2.0 - 1.0) * sc_var)).max(0.003);

        let mut dx = uu - cx;
        if dx > 0.5 {
            dx -= 1.0;
        } else if dx < -0.5 {
            dx += 1.0;
        }
        let mut dy = vv - cy;
        if dy > 0.5 {
            dy -= 1.0;
        } else if dy < -0.5 {
            dy += 1.0;
        }

        let bound = r * 1.5;
        if dx * dx + dy * dy > bound * bound {
            continue;
        }

        let ang = hash_f32(h3) * TAU;
        let (sa, ca) = ang.sin_cos();
        let inv_r = 1.0 / r;
        let lx = (dx * ca + dy * sa) * inv_r;
        let ly = (-dx * sa + dy * ca) * inv_r;

        let sd = match shape_id {
            1 => lx.abs().max(ly.abs()) - 0.85,
            2 => (lx.abs() + ly.abs()) - 1.0,
            3 => {
                let asp = 0.74 + 0.52 * hash_f32(h4);
                let ex = lx * asp;
                let ey = ly / asp;
                let a = ey.atan2(ex);
                let ph1 = hash_f32(h0 ^ 0x517c_c1b7) * TAU;
                let ph2 = hash_f32(h1 ^ 0x27d4_eb2f) * TAU;
                let r_peb = 0.88 + 0.08 * (a * 2.0 + ph1).cos() + 0.06 * (a * 3.0 + ph2).sin();
                (ex * ex + ey * ey).sqrt() - r_peb
            }
            _ => (lx * lx + ly * ly).sqrt() - 1.0,
        };

        let m = 1.0 - smoothstep(-soft, soft, sd);
        if m <= 1e-4 {
            continue;
        }
        let lum = 0.78 + 0.22 * hash_f32(h4 ^ 0x9e37_79b9);
        let val = (m * lum).clamp(0.0, 1.0);
        if is_add {
            acc = (acc + val).min(1.0);
        } else if val > acc {
            acc = val;
        }
    }
    acc.clamp(0.0, 1.0)
}

/// Seamless Periodic Overlapping Shingles / Scales / Roof Tiles Generator (`scales`).
/// Evaluates staggered rows on a 2-torus with exact relative top-over-bottom depth occlusion
/// (upper row overlaps lower row across all wrap boundaries, zero seam drift) and optional
/// per-scale deterministic random ID output (`out_id = true`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_scales_shingles(
    u: f32,
    v: f32,
    cols: u32,
    rows: u32,
    overlap: f32,
    bevel: f32,
    jitter: f32,
    out_id: bool,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let nx = cols.clamp(2, 64) as i32;
    // Force even row count so alternating half-column row stagger wraps 100% seamlessly!
    let ny = ((rows.clamp(2, 64) + 1) & !1) as i32;
    let ov = overlap.clamp(0.0, 0.8);
    let bev = bevel.clamp(0.02, 0.8);
    let jit = jitter.clamp(0.0, 0.45);

    let gx = uu * nx as f32;
    let gy = vv * ny as f32;
    let cx = gx.floor() as i32;
    let cy = gy.floor() as i32;

    let hw = 0.5 + ov * 0.22;
    let hh = 0.5 + ov * 0.85;

    let mut best_layer = -1e9f32;
    let mut best_h = 0.0f32;
    let mut best_id = 0.0f32;

    for oy in -2..=1 {
        let ry = cy + oy;
        let ry_w = ry.rem_euclid(ny);
        let row_off = if (ry_w & 1) != 0 { 0.5 } else { 0.0 };
        for ox in -1..=1 {
            let rx = cx + ox;
            let rx_w = rx.rem_euclid(nx);
            let h0 = hash2(rx_w, ry_w, seed);
            let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
            let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
            let h3 = hash_u32(h2.wrapping_add(0xc2b2_ae35));

            let jx = (hash_f32(h0) - 0.5) * jit;
            let jy = (hash_f32(h1) - 0.5) * jit * 0.65;
            let center_x = rx as f32 + 0.5 + row_off + jx;
            let center_y = ry as f32 + 0.5 + jy;

            let px = (gx - center_x) / hw;
            let py = (gy - center_y) / hh;

            // C1 continuous rounded-bottom shingle/scale SDF (arch below py=0, shank above)
            let sd = if py >= 0.0 {
                (px * px + py * py).sqrt() - 1.0
            } else {
                (px.abs() - 1.0).max(-py - 1.0)
            };

            if sd < 0.0 {
                // Relative row depth: upper rows (smaller oy) cleanly occlude lower rows everywhere on torus!
                let layer_z = -(oy as f32) + hash_f32(h3) * 0.05;
                if layer_z > best_layer {
                    best_layer = layer_z;
                    let bev_m = smoothstep(0.0, bev, -sd);
                    let tilt = 0.42 + 0.50 * ((py + 1.0) * 0.5).clamp(0.0, 1.0);
                    let rand_h = (hash_f32(h2) - 0.5) * 0.14;
                    best_h = ((tilt + rand_h) * (0.30 + 0.70 * bev_m)).clamp(0.0, 1.0);
                    best_id = hash_f32(hash_u32(h0 ^ 0x517c_c1b7));
                }
            }
        }
    }

    if out_id { best_id } else { best_h }
}

/// Precision CNC Machined Knurling Heightfield (`knurling` — `diamond` & `straight`).
/// Uses exact integer diagonal/axial periodic lattices so truncated pyramid peaks and crisp
/// machined V-grooves tile seamlessly across all 4 boundaries.
#[inline]
pub fn eval_knurling(
    u: f32,
    v: f32,
    cells_x: u32,
    cells_y: u32,
    mode: &str,
    flat_top: f32,
    bevel: f32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let nx = cells_x.clamp(2, 128) as f32;
    let ny = cells_y.clamp(2, 128) as f32;
    let is_straight = mode.eq_ignore_ascii_case("straight") || mode.eq_ignore_ascii_case("linear");
    let ft = flat_top.clamp(0.0, 0.85);
    let bev = bevel.clamp(0.05, 0.95);

    let d = if is_straight {
        let fx = (uu * nx).rem_euclid(1.0);
        (fx - 0.5).abs() * 2.0
    } else {
        let gx = (uu * nx + vv * ny).rem_euclid(1.0);
        let gy = (uu * nx - vv * ny).rem_euclid(1.0);
        let dx = (gx - 0.5).abs() * 2.0;
        let dy = (gy - 0.5).abs() * 2.0;
        dx.max(dy)
    };

    let p = ft;
    let slope = ((1.0 - p) * bev).max(1e-4);
    let raw = 1.0 - ((d - p) / slope).clamp(0.0, 1.0);
    let smooth = raw * raw * (3.0 - 2.0 * raw);
    (0.7 * raw + 0.3 * smooth).clamp(0.0, 1.0)
}

/// Periodic Multi-Octave Refractive Caustics Network (`caustics`).
/// Combines dual-phase toroidal Voronoi cell boundary ridges with optional 4D torus simplex
/// wave distortion to synthesize sharp luminous water/glass caustic filaments seamlessly.
#[inline]
pub fn eval_caustics(
    u: f32,
    v: f32,
    scale: f32,
    sharpness: f32,
    distortion: f32,
    octaves: u32,
    seed: u32,
) -> f32 {
    let uu0 = u.rem_euclid(1.0);
    let vv0 = v.rem_euclid(1.0);
    let base_sc = scale.clamp(2.0, 32.0).round();
    let sharp = sharpness.clamp(0.8, 16.0);
    let dist = distortion.clamp(0.0, 1.0);
    let octs = octaves.clamp(1, 4);

    let (uu, vv) = if dist > 1e-4 {
        let wx = crate::cpu::noise::torus_simplex_2d(uu0, vv0, 3.0, seed.wrapping_add(17)) - 0.5;
        let wy = crate::cpu::noise::torus_simplex_2d(
            (uu0 + 0.41).rem_euclid(1.0),
            (vv0 + 0.67).rem_euclid(1.0),
            3.0,
            seed.wrapping_add(53),
        ) - 0.5;
        (
            (uu0 + wx * dist * 0.08).rem_euclid(1.0),
            (vv0 + wy * dist * 0.08).rem_euclid(1.0),
        )
    } else {
        (uu0, vv0)
    };

    let vor_edge = |pu: f32, pv: f32, n: i32, s: u32| -> f32 {
        let gx = pu.rem_euclid(1.0) * n as f32;
        let gy = pv.rem_euclid(1.0) * n as f32;
        let cx = gx.floor() as i32;
        let cy = gy.floor() as i32;
        let fx = gx - cx as f32;
        let fy = gy - cy as f32;
        let mut f1 = 1e9f32;
        let mut f2 = 1e9f32;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let nx = (cx + ox).rem_euclid(n);
                let ny = (cy + oy).rem_euclid(n);
                let h0 = hash2(nx, ny, s);
                let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
                let px = ox as f32 + 0.1 + 0.8 * hash_f32(h0);
                let py = oy as f32 + 0.1 + 0.8 * hash_f32(h1);
                let d = ((px - fx) * (px - fx) + (py - fy) * (py - fy)).sqrt();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
        (f2 - f1).clamp(0.0, 1.0)
    };

    let mut sum = 0.0f32;
    let mut wsum = 0.0f32;
    let mut amp = 1.0f32;
    for o in 0..octs {
        let n = (base_sc * (1u32 << o) as f32).clamp(2.0, 64.0) as i32;
        let os = seed.wrapping_add(o.wrapping_mul(1009));
        let e1 = vor_edge(uu, vv, n, os);
        let e2 = vor_edge(
            (uu + 0.31).rem_euclid(1.0),
            (vv + 0.57).rem_euclid(1.0),
            n,
            os.wrapping_add(131),
        );
        let r1 = (1.0 - e1).powf(sharp);
        let r2 = (1.0 - e2).powf(sharp);
        let layer = (r1 + 0.55 * r2).min(1.0);
        sum += layer * amp;
        wsum += amp;
        amp *= 0.52;
    }
    (sum / wsum.max(1e-5)).clamp(0.0, 1.0)
}

/// Periodic Voronoi Crystal Facets / Hammered Metal Heightfield (`crystal_facets`).
/// Assigns each toroidal Voronoi cell a deterministic random base elevation and tilted linear
/// plane gradient `(gx, gy)`, producing crisp polyhedral crystal facets, hammered copper dimples,
/// and chiseled granite planes with 100% 4-way periodicity.
#[inline]
pub fn eval_crystal_facets(
    u: f32,
    v: f32,
    scale: f32,
    jitter: f32,
    tilt: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let n = scale.clamp(2.0, 64.0).round() as i32;
    let jit = jitter.clamp(0.0, 1.0);
    let tlt = tilt.clamp(0.0, 1.5);

    let gx = uu * n as f32;
    let gy = vv * n as f32;
    let cx = gx.floor() as i32;
    let cy = gy.floor() as i32;
    let fx = gx - cx as f32;
    let fy = gy - cy as f32;

    let mut best_d2 = 1e9f32;
    let mut best_dx = 0.0f32;
    let mut best_dy = 0.0f32;
    let mut best_h0 = 0u32;

    for oy in -1..=1 {
        for ox in -1..=1 {
            let nx = (cx + ox).rem_euclid(n);
            let ny = (cy + oy).rem_euclid(n);
            let h0 = hash2(nx, ny, seed);
            let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
            let px = ox as f32 + 0.5 + (hash_f32(h0) - 0.5) * jit;
            let py = oy as f32 + 0.5 + (hash_f32(h1) - 0.5) * jit;
            let dx = fx - px;
            let dy = fy - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_dx = dx;
                best_dy = dy;
                best_h0 = h0;
            }
        }
    }

    let h2 = hash_u32(best_h0.wrapping_add(0x85eb_ca6b));
    let h3 = hash_u32(h2.wrapping_add(0xc2b2_ae35));
    let h4 = hash_u32(h3.wrapping_add(0x27d4_eb2f));
    let base_h = 0.28 + 0.44 * hash_f32(h2);
    let ang = hash_f32(h3) * TAU;
    let slope = (0.3 + 0.7 * hash_f32(h4)) * tlt * 0.65;
    let (sa, ca) = ang.sin_cos();
    (base_h + (best_dx * ca + best_dy * sa) * slope).clamp(0.0, 1.0)
}

/// Seamless Periodic Herringbone Plank / Brick Layout Generator (`herringbone`).
/// Partitions the periodic integer grid `N = scale * 2 * ratio` into exact 50% horizontal
/// (`orient = 0.0`) and 50% vertical (`orient = 1.0`) `ratio:1` planks with uniform grout width,
/// smooth bevels, per-plank random IDs (`out = id`), and orientation mask (`out = orient`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_herringbone_op(
    u: f32,
    v: f32,
    scale: u32,
    ratio: u32,
    grout: f32,
    bevel: f32,
    out_mode: u32, // 0=height, 1=id, 2=orient
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let sc = scale.clamp(1, 16) as i32;
    let r = ratio.clamp(2, 6) as i32;
    let period = 2 * r;
    let grid = sc * period;

    let gx = uu * grid as f32;
    let gy = vv * grid as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32;
    let fy = gy - iy as f32;

    let m = (ix + iy).rem_euclid(period);
    let (px, py, d_edge, orient) = if m < r {
        let lx = m as f32 + fx;
        let d_long = lx.min(r as f32 - lx);
        let d_short = fy.min(1.0 - fy);
        ((ix - m).rem_euclid(grid), iy.rem_euclid(grid), d_short.min(d_long), 0.0f32)
    } else {
        let k = m - r;
        let ly = k as f32 + fy;
        let d_long = ly.min(r as f32 - ly);
        let d_short = fx.min(1.0 - fx);
        (ix.rem_euclid(grid), (iy - k).rem_euclid(grid), d_short.min(d_long), 1.0f32)
    };

    if out_mode == 2 {
        return orient;
    }
    let h0 = hash2(px, py, seed);
    if out_mode == 1 {
        return hash_f32(h0);
    }
    let g = grout.clamp(0.0, 0.35) * 0.5;
    let b = bevel.clamp(0.01, 0.45);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

/// Seamless periodic multi-source interference ripples (`ripple`):
/// Places `sources` (1..=12) deterministic wave origins on the unit torus and sums exponentially
/// attenuated, wrap-windowed cosine waves so water drops, zen sand rakes, and standing interference
/// rings tile seamlessly with zero boundary discontinuity.
pub fn eval_ripple(
    u: f32,
    v: f32,
    sources: u32,
    freq: f32,
    decay: f32,
    phase: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let n = sources.clamp(1, 12);
    let f = freq.clamp(1.0, 64.0);
    let dec = decay.clamp(0.0, 4.0);
    let mut acc = 0.0f32;
    for k in 0..n {
        let h0 = hash2(k as i32 * 17 + 3, 29, seed.wrapping_add(731));
        let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
        let su = hash_f32(h0);
        let sv = hash_f32(h1);
        let du = (uu - su + 0.5).rem_euclid(1.0) - 0.5;
        let dv = (vv - sv + 0.5).rem_euclid(1.0) - 0.5;
        let d = (du * du + dv * dv).sqrt();
        let win = 1.0 - smoothstep(0.38, 0.50, d);
        let env = (-d * dec * 4.0).exp() * win;
        acc += (d * f * TAU - phase).cos() * env;
    }
    let norm = (n as f32).sqrt().max(1.0);
    (0.5 + 0.5 * (acc / norm)).clamp(0.0, 1.0)
}

/// Seamless periodic impact craters / cast-iron pits (`crater`):
/// Scatters `count` (1..=128) multi-scale parabolic bowls with raised ejecta rims on the unit
/// torus around a `0.55` baseline height so bowls carve down toward `0` while rims crest toward `1`.
#[allow(clippy::too_many_arguments)]
pub fn eval_crater(
    u: f32,
    v: f32,
    count: u32,
    radius: f32,
    scale_var: f32,
    rim_height: f32,
    depth: f32,
    seed: u32,
) -> f32 {
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let n = count.clamp(1, 128);
    let rad = radius.clamp(0.01, 0.35);
    let sv = scale_var.clamp(0.0, 0.85);
    let rh = rim_height.clamp(0.0, 1.0);
    let dep = depth.clamp(0.05, 1.0);

    let mut acc = 0.0f32;
    for k in 0..n {
        let h0 = hash2(k as i32 * 23 + 11, 37, seed.wrapping_add(571));
        let h1 = hash_u32(h0.wrapping_add(0x9e37_79b9));
        let h2 = hash_u32(h1.wrapping_add(0x85eb_ca6b));
        let cu = hash_f32(h0);
        let cv = hash_f32(h1);
        let rk = (rad * (1.0 - sv * (0.5 - hash_f32(h2)) * 2.0)).clamp(0.008, 0.42);

        let du = (uu - cu + 0.5).rem_euclid(1.0) - 0.5;
        let dv = (vv - cv + 0.5).rem_euclid(1.0) - 0.5;
        let d = (du * du + dv * dv).sqrt();
        let t = d / rk;
        if t < 1.5 {
            let bowl = if t < 1.0 {
                -dep * 0.52 * (1.0 - t * t)
            } else {
                0.0
            };
            let ru = (t - 1.0) / 0.35;
            let rim = rh * 0.42 * (-ru * ru).exp() * (1.0 - smoothstep(1.15, 1.50, t));
            acc += bowl + rim;
        }
    }
    (0.55 + acc).clamp(0.0, 1.0)
}

/// Seamless periodic hexagonal honeycomb tile generator (`hex_tile`):
/// Uses an exact even-row staggered regular-hexagon lattice with Voronoi perpendicular bisector
/// edge distance, returning `out_mode = 0 (height)`, `1 (id)`, or `2 (dist: 0 on edge, 1 at center)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_hex_tile(
    u: f32,
    v: f32,
    scale: u32,
    grout: f32,
    bevel: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    const HEX_Y: f32 = 0.866_025_4;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let cols = scale.clamp(2, 64) as i32;
    let rows = ((((cols as f32 / HEX_Y).round() as i32).max(2) + 1) & !1).max(2);

    let px = uu * cols as f32;
    let py = vv * rows as f32;
    let rx = px.floor() as i32;
    let ry = py.floor() as i32;
    let sy = py * HEX_Y;

    let mut best_d2 = 1e9f32;
    let mut best_wx = 0i32;
    let mut best_wy = 0i32;
    let mut best_cx = 0.0f32;
    let mut best_cy = 0.0f32;

    for dy in -1..=1i32 {
        let cy_i = ry + dy;
        let wy = cy_i.rem_euclid(rows);
        let shift = if (wy & 1) == 1 { 0.5 } else { 0.0 };
        let hy = (cy_i as f32 + 0.5) * HEX_Y;
        for dx in -1..=1i32 {
            let cx_i = rx + dx;
            let hx = cx_i as f32 + shift + 0.5;
            let ddx = hx - px;
            let ddy = hy - sy;
            let d2 = ddx * ddx + ddy * ddy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_wx = cx_i.rem_euclid(cols);
                best_wy = wy;
                best_cx = hx;
                best_cy = hy;
            }
        }
    }

    let h0 = hash2(best_wx, best_wy, seed);
    if out_mode == 1 {
        return hash_f32(h0);
    }

    // Exact perpendicular distance to the 6 Voronoi bisector walls of the nearest regular hex
    let mut min_edge = 1e9f32;
    for dy in -1..=1i32 {
        let cy_i = ry + dy;
        let wy = cy_i.rem_euclid(rows);
        let shift = if (wy & 1) == 1 { 0.5 } else { 0.0 };
        let hy = (cy_i as f32 + 0.5) * HEX_Y;
        for dx in -1..=1i32 {
            let cx_i = rx + dx;
            let hx = cx_i as f32 + shift + 0.5;
            let bx = hx - best_cx;
            let by = hy - best_cy;
            let bl2 = bx * bx + by * by;
            if bl2 > 1e-4 {
                let bl = bl2.sqrt();
                let mx = 0.5 * (best_cx + hx) - px;
                let my = 0.5 * (best_cy + hy) - sy;
                let ed = (mx * bx + my * by) / bl;
                if ed < min_edge {
                    min_edge = ed;
                }
            }
        }
    }

    let norm_dist = (min_edge * 2.0).clamp(0.0, 1.0);
    if out_mode == 2 {
        return norm_dist;
    }
    let g = grout.clamp(0.0, 0.35);
    let b = bevel.clamp(0.01, 0.5);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.90 + 0.10 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

/// Seamless periodic equilateral triangular mosaic / geodesic armor (`tri_tile`):
/// Uses an exact even-row staggered equilateral triangle partition on `[0, 1)^2` with analytical
/// normalized incenter edge distance (`0.0` on all 3 edges, `1.0` at exact incenter), returning
/// `out_mode = 0 (height)`, `1 (id)`, or `2 (dist)`.
#[allow(clippy::too_many_arguments)]
pub fn eval_tri_tile(
    u: f32,
    v: f32,
    scale: u32,
    grout: f32,
    bevel: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    const TRI_Y: f32 = 0.866_025_4;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let cols = scale.clamp(2, 64) as i32;
    let rows = ((((cols as f32 / TRI_Y).round() as i32).max(2) + 1) & !1).max(2);

    let py = vv * rows as f32;
    let ry = py.floor() as i32;
    let wy = ry.rem_euclid(rows);
    let fy = py - ry as f32;

    let shift = if (wy & 1) == 1 { 0.5 } else { 0.0 };
    let px = uu * cols as f32 + shift;
    let rx = px.floor() as i32;
    let fx = px - rx as f32;

    let (wx, sub, lx, ly) = if fx < 0.5 * fy {
        ((rx - 1).rem_euclid(cols), 1i32, fx + 0.5, 1.0 - fy)
    } else if fx > 1.0 - 0.5 * fy {
        (rx.rem_euclid(cols), 1i32, fx - 0.5, 1.0 - fy)
    } else {
        (rx.rem_euclid(cols), 0i32, fx, fy)
    };

    let h0 = hash2(wx * 2 + sub, wy, seed);
    if out_mode == 1 {
        return hash_f32(h0);
    }

    let e0 = ly;
    let e1 = lx - 0.5 * ly;
    let e2 = 1.0 - lx - 0.5 * ly;
    let norm_dist = (3.0 * e0.min(e1).min(e2)).clamp(0.0, 1.0);
    if out_mode == 2 {
        return norm_dist;
    }

    let g = grout.clamp(0.0, 0.35);
    let b = bevel.clamp(0.01, 0.5);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

/// Seamless French mitered chevron parquet/tile layout (`chevron`):
/// Uses exact integer period `cols` (V-pairs) along U and `rows` along V so all 4 torus seams
/// wrap identically. Supports `out_mode`: `0 = height`, `1 = id`, `2 = side` (0.0 left / 1.0 right).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_chevron(
    u: f32,
    v: f32,
    cols: u32,
    rows: u32,
    slope: f32,
    grout: f32,
    bevel: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    let c = cols.clamp(1, 32) as i32;
    let r = rows.clamp(1, 64) as i32;
    let sl = slope.clamp(0.1, 4.0);
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);

    let gx = uu * (2 * c) as f32;
    let col_raw = gx.floor() as i32;
    let col = col_raw.rem_euclid(2 * c);
    let fx = gx - col_raw as f32;
    let side = (col & 1) as u32;

    if out_mode == 2 {
        return if side == 0 { 0.0 } else { 1.0 };
    }

    let tri_shift = if side == 0 {
        fx * sl
    } else {
        (1.0 - fx) * sl
    };
    let gy = vv * r as f32 + tri_shift;
    let row_raw = gy.floor() as i32;
    let row = row_raw.rem_euclid(r);
    let fy = gy - row_raw as f32;

    let h0 = hash2(col, row, seed.wrapping_add(0x27d4_eb2d));
    if out_mode == 1 {
        return hash_f32(h0);
    }

    let dx = fx.min(1.0 - fx) * 2.0;
    let dy = (fy.min(1.0 - fy) * 2.0) / (1.0 + sl * sl).sqrt().max(1.0);
    let d_edge = dx.min(dy).clamp(0.0, 1.0);
    let g = grout.clamp(0.0, 0.35);
    let b = bevel.clamp(0.01, 0.45);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

/// Industrial alternating orthogonal tread / diamond plate (`diamond_plate`):
/// Uses an even checkerboard cell count `sc` so alternating 0°/90° tread clusters wrap seamlessly
/// across all 4 torus seams. Supports `bars = 1 | 3 | 5` willow-leaf raised beveled lugs.
#[inline]
pub fn eval_diamond_plate(
    u: f32,
    v: f32,
    scale: u32,
    bars: u32,
    length: f32,
    width: f32,
    bevel: f32,
) -> f32 {
    let sc = ((scale.clamp(2, 32) / 2).max(1) * 2) as i32;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let gx = uu * sc as f32;
    let gy = vv * sc as f32;
    let cx = gx.floor() as i32;
    let cy = gy.floor() as i32;
    let mut lx = gx - cx as f32 - 0.5;
    let mut ly = gy - cy as f32 - 0.5;
    if ((cx + cy) & 1) != 0 {
        std::mem::swap(&mut lx, &mut ly);
    }

    let n_bars: i32 = match bars {
        0..=2 => 1,
        3 | 4 => 3,
        _ => 5,
    };
    let half_len = length.clamp(0.15, 0.92) * 0.5;
    let base_hw = width.clamp(0.05, 0.45) * 0.5;
    let pitch = if n_bars == 1 {
        0.0
    } else {
        0.72 / n_bars as f32
    };
    let hw = if n_bars == 1 {
        base_hw
    } else {
        (base_hw * 0.48).min(pitch * 0.42)
    };
    let bev = bevel.clamp(0.05, 0.95);
    let px = lx.abs();
    let ex = px / half_len.max(1e-4);

    let mut best_h = 0.0_f32;
    let half_span = 0.5 * (n_bars - 1) as f32;
    for i in 0..n_bars {
        let cy_bar = (i as f32 - half_span) * pitch;
        let py = (ly - cy_bar).abs();
        let ey = py / hw.max(1e-4);
        let d = (ex * ex + ey * ey + 0.65 * ex * ey).sqrt();
        if d < 1.0 {
            let h_bar = 1.0 - smoothstep(1.0 - bev, 1.0, d);
            if h_bar > best_h {
                best_h = h_bar;
            }
        }
    }
    (0.18 + 0.82 * best_h).clamp(0.0, 1.0)
}

/// Periodic leaded stained-glass mosaic (`stained_glass`):
/// Uses exact Voronoi perpendicular-bisector border distance across the flat 2-torus so lead
/// came strips keep uniform width at all cell angles. `out_mode`: `0 = height`, `1 = id`, `2 = lead`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_stained_glass(
    u: f32,
    v: f32,
    scale: u32,
    lead_width: f32,
    bevel: f32,
    jitter: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    let sc = scale.clamp(2, 64) as i32;
    let jit = jitter.clamp(0.0, 1.0);
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let gx = uu * sc as f32;
    let gy = vv * sc as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32;
    let fy = gy - iy as f32;

    let mut best_d2 = 1e9_f32;
    let mut best_rx = 0.0_f32;
    let mut best_ry = 0.0_f32;
    let mut best_cx = 0_i32;
    let mut best_cy = 0_i32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = (ix + dx).rem_euclid(sc);
            let cy = (iy + dy).rem_euclid(sc);
            let h = hash2(cx, cy, seed);
            let ox = 0.5 + (hash_f32(h) - 0.5) * jit;
            let oy = 0.5 + (hash_f32(hash_u32(h.wrapping_add(0x9e37_79b9))) - 0.5) * jit;
            let rx = dx as f32 + ox - fx;
            let ry = dy as f32 + oy - fy;
            let d2 = rx * rx + ry * ry;
            if d2 < best_d2 {
                best_d2 = d2;
                best_rx = rx;
                best_ry = ry;
                best_cx = cx;
                best_cy = cy;
            }
        }
    }

    let h0 = hash2(best_cx, best_cy, seed.wrapping_add(0x517c_c1b7));
    if out_mode == 1 {
        return hash_f32(h0);
    }

    let mut min_edge = 1e9_f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = (ix + dx).rem_euclid(sc);
            let cy = (iy + dy).rem_euclid(sc);
            if cx == best_cx && cy == best_cy {
                continue;
            }
            let h = hash2(cx, cy, seed);
            let ox = 0.5 + (hash_f32(h) - 0.5) * jit;
            let oy = 0.5 + (hash_f32(hash_u32(h.wrapping_add(0x9e37_79b9))) - 0.5) * jit;
            let rx = dx as f32 + ox - fx;
            let ry = dy as f32 + oy - fy;
            let bx = rx - best_rx;
            let by = ry - best_ry;
            let blen = (bx * bx + by * by).sqrt();
            if blen > 1e-5 {
                let mx = 0.5 * (best_rx + rx);
                let my = 0.5 * (best_ry + ry);
                let ed = (mx * bx + my * by) / blen;
                if ed < min_edge {
                    min_edge = ed;
                }
            }
        }
    }

    let lw = lead_width.clamp(0.005, 0.25);
    if out_mode == 2 {
        if min_edge >= lw {
            return 0.0;
        }
        let t = (min_edge.max(0.0) / lw).clamp(0.0, 1.0);
        return (1.0 - t * t).max(0.0).sqrt();
    }

    let bev = bevel.clamp(0.01, 0.45);
    let pane = smoothstep(lw, lw + bev, min_edge);
    let rand_h = 0.85 + 0.15 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (pane * rand_h).clamp(0.0, 1.0)
}

/// Industrial rivet & fastener array (`rivets`):
/// Generates seamless toroidal aircraft rivets & bolt heads (`dome`, `hex`, `slotted`, `phillips`)
/// with countersunk recess grooves and optional brick-row stagger.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_rivets(
    u: f32,
    v: f32,
    cols: u32,
    rows: u32,
    radius: f32,
    shape: u32,
    recess: f32,
    stagger: f32,
) -> f32 {
    let c = cols.clamp(1, 64) as i32;
    let r_raw = rows.clamp(1, 64) as i32;
    let stag = stagger.clamp(0.0, 1.0);
    let r_eff = if stag > 1e-4 {
        (r_raw / 2).max(1) * 2
    } else {
        r_raw
    };
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let gy = vv * r_eff as f32;
    let row = gy.floor() as i32;
    let fy = gy - row as f32 - 0.5;
    let shift = if (row & 1) != 0 { stag } else { 0.0 };
    let gx = (uu * c as f32 + shift).rem_euclid(c as f32);
    let col = gx.floor() as i32;
    let fx = gx - col as f32 - 0.5;

    let dist = (fx * fx + fy * fy).sqrt();
    let rad = radius.clamp(0.05, 0.44);
    let rec = recess.clamp(0.0, 0.20);
    let base = 0.42_f32;

    if shape == 1 {
        // Hex bolt head
        let ax = fx.abs();
        let ay = fy.abs();
        let hex_d = ax.max(0.5 * ax + 0.866_025_4 * ay) / (rad * 0.92);
        if hex_d < 1.0 {
            let h_hex = 1.0 - smoothstep(0.76, 1.0, hex_d);
            return (base + 0.54 * h_hex).clamp(0.0, 1.0);
        }
    } else if dist < rad {
        let t = (dist / rad).clamp(0.0, 1.0);
        let dome_h = (1.0 - t * t).max(0.0).sqrt();
        return match shape {
            2 => {
                // Slotted screw head
                let slot_m = (1.0 - smoothstep(rad * 0.12, rad * 0.19, fy.abs()))
                    * (1.0 - smoothstep(rad * 0.78, rad * 0.92, fx.abs()));
                (base + 0.52 * dome_h - 0.34 * slot_m).clamp(0.0, 1.0)
            }
            3 => {
                // Phillips cross-drive screw head
                let arm_h = (1.0 - smoothstep(rad * 0.11, rad * 0.17, fy.abs()))
                    * (1.0 - smoothstep(rad * 0.55, rad * 0.70, fx.abs()));
                let arm_v = (1.0 - smoothstep(rad * 0.11, rad * 0.17, fx.abs()))
                    * (1.0 - smoothstep(rad * 0.55, rad * 0.70, fy.abs()));
                let cross_m = arm_h.max(arm_v);
                (base + 0.52 * dome_h - 0.34 * cross_m).clamp(0.0, 1.0)
            }
            _ => (base + 0.56 * dome_h).clamp(0.0, 1.0),
        };
    }

    if rec > 1e-4 && dist >= rad && dist < rad + rec {
        let rt = (dist - rad) / rec;
        return (base - 0.16 * (std::f32::consts::PI * rt).sin()).clamp(0.0, 1.0);
    }
    base
}

/// Aerospace 2x2 twill carbon-fiber tow weave (`carbon_fiber`):
/// Period-aligned to `2 * twill` for exact 4-way torus periodicity.
/// `out_mode`: `0 = height`, `1 = orient` (exact 50/50 warp/weft mask), `2 = sheen`.
#[inline]
pub fn eval_carbon_fiber(
    u: f32,
    v: f32,
    scale: u32,
    twill: u32,
    gap: f32,
    fibers: u32,
    out_mode: u32,
) -> f32 {
    let tw = twill.clamp(1, 4) as i32;
    let period = 2 * tw;
    let sc = ((scale.clamp(2, 64) as i32 / period).max(1)) * period;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let gx = uu * sc as f32;
    let gy = vv * sc as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32;
    let fy = gy - iy as f32;

    let phase = (ix + iy).rem_euclid(period);
    let warp_top = phase < tw;
    if out_mode == 1 {
        return if warp_top { 1.0 } else { 0.0 };
    }

    let (across, bridge_t) = if warp_top {
        (fx, ((phase as f32 + fy) / tw as f32).clamp(0.0, 1.0))
    } else {
        (fy, (((phase - tw) as f32 + fx) / tw as f32).clamp(0.0, 1.0))
    };

    let g = gap.clamp(0.0, 0.25) * 0.5;
    let edge = across.min(1.0 - across);
    let cross_env = smoothstep(g, g + 0.14, edge);
    let arch = 0.72 + 0.28 * (std::f32::consts::PI * bridge_t).sin();
    let nf = fibers.clamp(2, 24) as f32;
    let micro = 0.5 + 0.5 * (TAU * across * nf).cos();

    if out_mode == 2 {
        let dir_gain = if warp_top { 0.92 } else { 0.44 };
        return (dir_gain * cross_env * arch * (0.85 + 0.15 * micro)).clamp(0.0, 1.0);
    }
    (cross_env * arch * (0.90 + 0.10 * micro)).clamp(0.0, 1.0)
}

#[inline]
fn seg_dist_2d(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let denom = abx * abx + aby * aby;
    let t = if denom > 1e-8 {
        ((apx * abx + apy * aby) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = apx - abx * t;
    let dy = apy - aby * t;
    (dx * dx + dy * dy).sqrt()
}

/// Seamless toroidal Manhattan / 45-degree chamfered PCB traces & via pads (`circuit_board`):
/// Uses shared canonical edge hashes between neighboring cells so traces connect seamlessly across
/// all internal and torus boundaries. `out_mode`: `0 = height`, `1 = traces`, `2 = pads`.
#[inline]
pub fn eval_circuit_board(
    u: f32,
    v: f32,
    cells: u32,
    trace_width: f32,
    pad_radius: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    let sc = cells.clamp(2, 48) as i32;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let gx = uu * sc as f32;
    let gy = vv * sc as f32;
    let cx = (gx.floor() as i32).rem_euclid(sc);
    let cy = (gy.floor() as i32).rem_euclid(sc);
    let fx = gx - gx.floor() - 0.5;
    let fy = gy - gy.floor() - 0.5;

    let h_edge = |x: i32, y: i32| -> bool {
        hash_f32(hash2(x.rem_euclid(sc), y.rem_euclid(sc), seed ^ 0x1357_9bdf)) < 0.56
    };
    let v_edge = |x: i32, y: i32| -> bool {
        hash_f32(hash2(x.rem_euclid(sc), y.rem_euclid(sc), seed ^ 0x2468_ace0)) < 0.56
    };

    let cr = h_edge(cx, cy);
    let cl = h_edge(cx - 1, cy);
    let ct = v_edge(cx, cy);
    let cb = v_edge(cx, cy - 1);
    let deg = u32::from(cr) + u32::from(cl) + u32::from(ct) + u32::from(cb);

    let mut d_trace = 1e9_f32;
    let is_l_bend = deg == 2 && ((cr || cl) && (ct || cb));
    if is_l_bend {
        let sx = if cr { 1.0_f32 } else { -1.0_f32 };
        let sy = if ct { 1.0_f32 } else { -1.0_f32 };
        let ch = 0.22_f32;
        d_trace = d_trace.min(seg_dist_2d(fx, fy, sx * ch, 0.0, sx * 0.5, 0.0));
        d_trace = d_trace.min(seg_dist_2d(fx, fy, 0.0, sy * ch, 0.0, sy * 0.5));
        d_trace = d_trace.min(seg_dist_2d(fx, fy, sx * ch, 0.0, 0.0, sy * ch));
    } else {
        if cr {
            d_trace = d_trace.min(seg_dist_2d(fx, fy, 0.0, 0.0, 0.5, 0.0));
        }
        if cl {
            d_trace = d_trace.min(seg_dist_2d(fx, fy, 0.0, 0.0, -0.5, 0.0));
        }
        if ct {
            d_trace = d_trace.min(seg_dist_2d(fx, fy, 0.0, 0.0, 0.0, 0.5));
        }
        if cb {
            d_trace = d_trace.min(seg_dist_2d(fx, fy, 0.0, 0.0, 0.0, -0.5));
        }
    }

    let tw = trace_width.clamp(0.04, 0.40) * 0.5;
    let trace_m = (1.0 - smoothstep(tw - 0.025, tw + 0.025, d_trace)).clamp(0.0, 1.0);
    if out_mode == 1 {
        return trace_m;
    }

    let has_pad = deg == 1
        || deg >= 3
        || (deg == 0 && hash_f32(hash2(cx, cy, seed ^ 0x9e37_79b9)) < 0.45);
    let r_c = (fx * fx + fy * fy).sqrt();
    let pr = pad_radius.clamp(0.08, 0.42);
    let hole_r = pr * 0.42;
    let (pad_ring, drill_hole) = if has_pad {
        let outer = 1.0 - smoothstep(pr - 0.025, pr + 0.025, r_c);
        let hole = 1.0 - smoothstep(hole_r - 0.02, hole_r + 0.02, r_c);
        ((outer * (1.0 - hole)).clamp(0.0, 1.0), hole)
    } else {
        (0.0, 0.0)
    };
    if out_mode == 2 {
        return pad_ring;
    }

    let h = 0.15 + (0.48 * trace_m).max(0.80 * pad_ring) - 0.12 * drill_hole;
    h.clamp(0.0, 1.0)
}

/// European 4-in-1 interlocked chainmail (`chainmail`):
/// Depth-sorts overlapping tilted metallic rings across adjacent even/odd rows for authentic
/// 3D over/under interlocking on the flat 2-torus. `out_mode`: `0 = height`, `1 = mask`.
#[inline]
pub fn eval_chainmail(
    u: f32,
    v: f32,
    cols: u32,
    rows: u32,
    wire: f32,
    tilt: f32,
    out_mode: u32,
) -> f32 {
    let c = cols.clamp(2, 48) as i32;
    let r = ((rows.clamp(2, 48) as i32 / 2).max(1)) * 2;
    let w_rad = wire.clamp(0.06, 0.30);
    let t_ang = tilt.clamp(0.05, 0.85);
    let major_r = 0.56_f32;

    let gx = u.rem_euclid(1.0) * c as f32;
    let gy = v.rem_euclid(1.0) * r as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;

    let mut best_z = 0.0_f32;
    let mut best_mask = 0.0_f32;

    for dy in -1..=1 {
        let cy = iy + dy;
        let row_odd = (cy & 1) != 0;
        let row_off = if row_odd { 0.5_f32 } else { 0.0_f32 };
        let sign = if row_odd { -1.0_f32 } else { 1.0_f32 };
        for dx in -1..=1 {
            let rx = (ix + dx) as f32 + row_off + 0.5;
            let ry = cy as f32 + 0.5;
            let lx = gx - rx;
            let ly = gy - ry;
            let d_ring = ((lx * lx + ly * ly).sqrt() - major_r).abs();
            if d_ring < w_rad {
                let m = 1.0 - smoothstep(w_rad * 0.72, w_rad, d_ring);
                if m > best_mask {
                    best_mask = m;
                }
                let q = (d_ring / w_rad).clamp(0.0, 1.0);
                let tube_z = (1.0 - q * q).max(0.0).sqrt();
                let z = (0.45 + 0.38 * tube_z + 0.25 * sign * ly * t_ang).clamp(0.05, 1.0);
                if z > best_z {
                    best_z = z;
                }
            }
        }
    }

    if out_mode == 1 {
        best_mask.clamp(0.0, 1.0)
    } else {
        best_z.clamp(0.0, 1.0)
    }
}

/// European peacock-tail / fan cobblestone paving (`fan_cobble`):
/// Overlapping brick-staggered semicircular fan arches with concentric radial stone rings and
/// exact even-row torus periodicity. `out_mode`: `0 = height`, `1 = id`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_fan_cobble(
    u: f32,
    v: f32,
    scale: u32,
    rings: u32,
    stones: u32,
    grout: f32,
    bevel: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    let sc = ((scale.clamp(2, 24) as i32 / 2).max(1)) * 2;
    let n_rings = rings.clamp(2, 8) as f32;
    let n_stones = stones.clamp(3, 16) as f32;
    let max_r = 1.14_f32;

    let gx = u.rem_euclid(1.0) * sc as f32;
    let gy = v.rem_euclid(1.0) * sc as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;

    let mut found = false;
    let mut best_cy = i32::MIN;
    let mut best_r = 1e9_f32;
    let mut win_cx = 0_i32;
    let mut win_cy = 0_i32;
    let mut win_lx = 0.0_f32;
    let mut win_ly = 0.0_f32;

    for dy in -1..=0 {
        let cy = iy + dy;
        let row_off = if (cy & 1) != 0 { 0.5_f32 } else { 0.0_f32 };
        for dx in -1..=1 {
            let cx = ix + dx;
            let fx = cx as f32 + row_off + 0.5;
            let fy = cy as f32;
            let lx = gx - fx;
            let ly = gy - fy;
            if ly < -0.02 {
                continue;
            }
            let r = (lx * lx + ly * ly).sqrt();
            if r <= max_r && (!found || cy > best_cy || (cy == best_cy && r < best_r)) {
                found = true;
                best_cy = cy;
                best_r = r;
                win_cx = cx.rem_euclid(sc);
                win_cy = cy.rem_euclid(sc);
                win_lx = lx;
                win_ly = ly;
            }
        }
    }

    let rn = (best_r / max_r).clamp(0.0, 0.9999) * n_rings;
    let ring_i = rn.floor() as i32;
    let fr = rn - ring_i as f32;
    let theta = win_lx.atan2(win_ly.max(1e-4));
    let n_arc = (n_stones * (0.45 + 0.55 * (ring_i as f32 + 0.5) / n_rings))
        .round()
        .max(2.0);
    let an = (theta / 1.15 + 0.5) * n_arc;
    let stone_i = an.floor() as i32;
    let fa = an - stone_i as f32;

    let h0 = hash2(
        win_cx.wrapping_mul(31).wrapping_add(ring_i.wrapping_mul(7)).wrapping_add(stone_i),
        win_cy.wrapping_mul(37).wrapping_add(ring_i.wrapping_mul(13)),
        seed,
    );
    if out_mode == 1 {
        return hash_f32(h0);
    }

    let d_edge = (fr.min(1.0 - fr) * 2.0).min(fa.min(1.0 - fa) * 2.0);
    let g = grout.clamp(0.0, 0.35);
    let b = bevel.clamp(0.01, 0.45);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.86 + 0.14 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

/// CNC concentric lathe spin / vinyl micro-grooves (`lathe_spin`):
/// Combines periodic concentric tool grooves, per-ring chatter variation, and symmetric
/// seam-continuous radial sunburst anisotropy `(lx^2 - ly^2) / (lx^2 + ly^2)`.
#[inline]
pub fn eval_lathe_spin(
    u: f32,
    v: f32,
    tiles: u32,
    rings: f32,
    noise: f32,
    radial: f32,
    seed: u32,
) -> f32 {
    let tn = tiles.clamp(1, 16) as f32;
    let n_rings = rings.clamp(4.0, 256.0);
    let n_amt = noise.clamp(0.0, 1.0);
    let r_amt = radial.clamp(0.0, 1.0);

    let lx = (u.rem_euclid(1.0) * tn).fract() - 0.5;
    let ly = (v.rem_euclid(1.0) * tn).fract() - 0.5;
    let d2 = lx * lx + ly * ly;
    let dist = d2.sqrt();

    let r_phase = dist * n_rings;
    let r_idx = r_phase.floor() as i32;
    let groove = 0.5 + 0.5 * (TAU * r_phase).cos();
    let ring_var = hash_f32(hash2(r_idx, 17, seed));
    let base = groove * (1.0 - n_amt * 0.6) + (groove * ring_var) * (n_amt * 0.6);
    let sunburst = 0.5 + 0.5 * ((lx * lx - ly * ly) / (d2 + 1e-4));
    (base * (1.0 - r_amt * 0.45) + sunburst * (r_amt * 0.45)).clamp(0.0, 1.0)
}

/// Chesterfield diamond-tufted leather upholstery (`tufted_leather`):
/// Uses exact rotated lattice coordinates `du = gx + gy`, `dv = gx - gy` (strictly periodic for
/// any integer `cols, rows`), sculpting plump pillow domes, pinched diagonal pleat creases, and
/// recessed tufted leather buttons at diamond corners.
#[inline]
pub fn eval_tufted_leather(
    u: f32,
    v: f32,
    cols: u32,
    rows: u32,
    puff: f32,
    crease: f32,
    button: f32,
) -> f32 {
    let c = cols.clamp(2, 32) as f32;
    let r = rows.clamp(2, 32) as f32;
    let pf = puff.clamp(0.1, 1.5);
    let cr = crease.clamp(0.0, 1.0);
    let btn_r = button.clamp(0.04, 0.30);

    let gx = u.rem_euclid(1.0) * c;
    let gy = v.rem_euclid(1.0) * r;
    let fu = (gx + gy).rem_euclid(1.0) - 0.5;
    let fv = (gx - gy).rem_euclid(1.0) - 0.5;

    let dome_base = ((std::f32::consts::PI * fu).cos() * (std::f32::consts::PI * fv).cos()).max(0.0);
    let dome_exp = (1.15 - 0.62 * pf).clamp(0.22, 1.2);
    let dome = dome_base.powf(dome_exp);

    let bx = 0.5 - fu.abs();
    let by = 0.5 - fv.abs();
    let d_crease = bx.min(by);
    let fold = (-d_crease * 18.0).exp() * cr * 0.40;
    let pinch = (d_crease * 36.0).sin() * (-d_crease * 14.0).exp() * cr * 0.05;

    let r_btn = (bx * bx + by * by).sqrt();
    let well_s = (btn_r * 1.85).max(0.05);
    let well = (-(r_btn / well_s).powi(2)).exp() * 0.34;
    let cushion = (0.18 + 0.80 * dome - fold + pinch - well).clamp(0.04, 1.0);

    let btn_m = 1.0 - smoothstep(btn_r * 0.80, btn_r, r_btn);
    let q = (r_btn / btn_r).clamp(0.0, 1.0);
    let cap = 0.24 + 0.44 * (1.0 - q * q).max(0.0).sqrt();
    (cushion * (1.0 - btn_m) + cap * btn_m).clamp(0.0, 1.0)
}

/// Periodic woven rattan / bamboo cane lattice (`rattan_weave`):
/// Snaps lattice count to a multiple of `2 * over` so sinusoidal over/under cane arches wrap
/// seamlessly across all 4 edges with rounded strip bevels and open inter-cane gaps.
#[inline]
pub fn eval_rattan_weave(u: f32, v: f32, scale: u32, strip: f32, bevel: f32, over: u32) -> f32 {
    let ov = over.clamp(1, 4) as i32;
    let period = 2 * ov;
    let n = ((scale.clamp(2, 64) as i32 / period).max(1)) * period;
    let half_w = 0.5 * strip.clamp(0.25, 0.95);
    let bev = bevel.clamp(0.02, 0.50);

    let gx = u.rem_euclid(1.0) * n as f32;
    let gy = v.rem_euclid(1.0) * n as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32 - 0.5;
    let fy = gy - iy as f32 - 0.5;

    let cane_profile = |dist: f32| -> f32 {
        let q = dist.abs() / half_w;
        if q >= 1.0 {
            return 0.0;
        }
        let edge = 1.0 - smoothstep(1.0 - bev, 1.0, q);
        let crown = (1.0 - 0.65 * q * q).max(0.0).sqrt();
        let rib = 0.95 + 0.05 * (q * 6.0 * std::f32::consts::PI).cos();
        edge * crown * rib
    };

    let t_warp = ((gy + ix as f32) / ov as f32) * std::f32::consts::PI;
    let t_weft = ((gx + iy as f32) / ov as f32) * std::f32::consts::PI;
    let h_warp = cane_profile(fx) * (0.62 + 0.38 * t_warp.sin());
    let h_weft = cane_profile(fy) * (0.62 - 0.38 * t_weft.sin());
    h_warp.max(h_weft).clamp(0.0, 1.0)
}

/// Moroccan / Moorish 8-pointed star & cross Zellige geometric mosaic (`zellige`):
/// Exact gap-free plane tessellation formed by union of 0-deg and 45-deg squares (`a = 0.5/sqrt(2)`)
/// paired with enclosed cruciform corner tiles. `out_mode`: `0 = height`, `1 = id`, `2 = mask` (`1` star, `0` cross).
#[inline]
pub fn eval_zellige(
    u: f32,
    v: f32,
    scale: u32,
    grout: f32,
    bevel: f32,
    out_mode: u32,
    seed: u32,
) -> f32 {
    let sc = scale.clamp(2, 32) as i32;
    let g = grout.clamp(0.0, 0.35);
    let b = bevel.clamp(0.01, 0.45);
    let a = 0.5 * std::f32::consts::FRAC_1_SQRT_2;

    let gx = u.rem_euclid(1.0) * sc as f32;
    let gy = v.rem_euclid(1.0) * sc as f32;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fx = gx - ix as f32 - 0.5;
    let fy = gy - iy as f32 - 0.5;

    let ax = fx.abs();
    let ay = fy.abs();
    let d_sq0 = ax.max(ay) - a;
    let d_sq45 = (ax + ay) * std::f32::consts::FRAC_1_SQRT_2 - a;
    let d_star = d_sq0.min(d_sq45);
    let is_star = d_star <= 0.0;

    if out_mode == 2 {
        return if is_star { 1.0 } else { 0.0 };
    }

    let h0 = if is_star {
        let wx = ix.rem_euclid(sc);
        let wy = iy.rem_euclid(sc);
        hash2(wx * 2, wy * 2, seed)
    } else {
        let cx = (ix + i32::from(fx >= 0.0)).rem_euclid(sc);
        let cy = (iy + i32::from(fy >= 0.0)).rem_euclid(sc);
        hash2(cx * 2 + 1, cy * 2 + 1, seed.wrapping_add(0x517c_c1b7))
    };

    if out_mode == 1 {
        return hash_f32(h0);
    }

    let norm_dist = (d_star.abs() / (0.5 - a)).clamp(0.0, 1.0);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
    (prof * rand_h).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tile_gen_all_patterns_and_outputs_periodic() {
        for pat in [
            TilePattern::Brick,
            TilePattern::Herringbone,
            TilePattern::Hex,
            TilePattern::Scales,
            TilePattern::Grid,
        ] {
            for out in [TileOutput::Height, TileOutput::Id, TileOutput::Mask] {
                let p = TileParams {
                    pattern: pat,
                    tiles_x: 6,
                    tiles_y: 8,
                    mortar: 0.05,
                    bevel: 0.06,
                    offset: 0.5,
                    rand_height: 0.25,
                    rand_rot: 0.05,
                    rand_scale: 0.05,
                    damage: 0.15,
                    out,
                    seed: 42,
                };
                for i in 0..16 {
                    let t = (i as f32 + 0.5) / 16.0;
                    let a = eval_tile_gen(0.0, t, &p);
                    let b = eval_tile_gen(1.0, t, &p);
                    let c = eval_tile_gen(t, 0.0, &p);
                    let d = eval_tile_gen(t, 1.0, &p);
                    assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                    assert!((a - b).abs() < 1e-4, "tile {pat:?}/{out:?} u seam: {a} vs {b}");
                    assert!((c - d).abs() < 1e-4, "tile {pat:?}/{out:?} v seam: {c} vs {d}");
                }
            }
        }
    }

    #[test]
    fn test_weave_all_patterns_periodic_and_bounded() {
        for pat in [
            WeavePattern::Plain,
            WeavePattern::Twill,
            WeavePattern::Satin,
            WeavePattern::Basket,
        ] {
            for i in 0..16 {
                let t = (i as f32 + 0.5) / 16.0;
                let a = eval_weave(0.0, t, pat, 12, 12, 0.85, 0.7, 0.2, 0.04);
                let b = eval_weave(1.0, t, pat, 12, 12, 0.85, 0.7, 0.2, 0.04);
                assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                assert!((a - b).abs() < 1e-5, "weave {pat:?} non-periodic");
            }
        }
    }

    #[test]
    fn test_aniso_scratch_all_modes_periodic() {
        for mode in [ScratchMode::Linear, ScratchMode::Concentric, ScratchMode::Crosshatch] {
            for i in 0..16 {
                let t = (i as f32 + 0.5) / 16.0;
                let a = eval_aniso_scratch(0.0, t, mode, 18.0, 45.0, 0.6, 0.7, 0.4, 7);
                let b = eval_aniso_scratch(1.0, t, mode, 18.0, 45.0, 0.6, 0.7, 0.4, 7);
                assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                assert!((a - b).abs() < 1e-5, "aniso {mode:?} non-periodic");
            }
        }
    }

    #[test]
    fn test_gradient_and_shape_all_variants_finite() {
        for mode in ["linear", "radial", "axial", "saw", "checker"] {
            let a = eval_gradient(0.0, 0.3, mode, 2.0);
            let b = eval_gradient(1.0, 0.3, mode, 2.0);
            assert!(a.is_finite() && (0.0..=1.0).contains(&a));
            assert!((a - b).abs() < 1e-5, "gradient {mode} non-periodic");
        }
        for kind in ["circle", "square", "polygon", "star", "capsule", "paraboloid", "thorn"] {
            let center = eval_shape(0.125, 0.125, kind, 5, 4, 4, 0.35, 0.05, 0.04, 15.0);
            let corner = eval_shape(0.0, 0.0, kind, 5, 4, 4, 0.35, 0.05, 0.04, 15.0);
            assert!(center.is_finite() && (0.0..=1.0).contains(&center));
            assert!(corner.is_finite() && (0.0..=1.0).contains(&corner));
            assert!(center > corner, "shape {kind} should be higher at cell center");
        }
    }

    #[test]
    fn test_splatter_all_patterns_and_blend_modes_periodic() {
        for pat in [
            SplatterPattern::Splat,
            SplatterPattern::Chip,
            SplatterPattern::Flake,
            SplatterPattern::Circle,
            SplatterPattern::Square,
            SplatterPattern::Diamond,
        ] {
            for blend_mode in [SplatterBlend::Max, SplatterBlend::Add, SplatterBlend::Height] {
                let p = SplatterParams {
                    pattern: pat,
                    count: 6,
                    layers: 2,
                    scale: 0.45,
                    scale_var: 0.4,
                    rot_var: 1.0,
                    lum_var: 0.3,
                    jitter: 0.85,
                    density: 0.9,
                    softness: 0.12,
                    blend_mode,
                    seed: 55,
                };
                let mut any_nonzero = false;
                for i in 0..20 {
                    let t = (i as f32 + 0.5) / 20.0;
                    let u0 = eval_splatter(0.0, t, &p);
                    let u1 = eval_splatter(1.0, t, &p);
                    let v0 = eval_splatter(t, 0.0, &p);
                    let v1 = eval_splatter(t, 1.0, &p);
                    assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                    assert!((u0 - u1).abs() < 1e-5, "splatter {pat:?}/{blend_mode:?} u seam");
                    assert!((v0 - v1).abs() < 1e-5, "splatter {pat:?}/{blend_mode:?} v seam");
                    if u0 > 0.1 || v0 > 0.1 {
                        any_nonzero = true;
                    }
                }
                assert!(any_nonzero, "splatter {pat:?}/{blend_mode:?} produced all zeros");
            }
        }
    }

    #[test]
    fn test_splatter_determinism_and_density_monotonicity() {
        let mk = |density: f32| SplatterParams {
            pattern: SplatterPattern::Circle,
            count: 8,
            layers: 2,
            scale: 0.4,
            scale_var: 0.2,
            rot_var: 0.5,
            lum_var: 0.1,
            jitter: 0.8,
            density,
            softness: 0.08,
            blend_mode: SplatterBlend::Max,
            seed: 123,
        };
        let low = mk(0.15);
        let high = mk(0.95);
        let mut sum_low = 0.0f32;
        let mut sum_high = 0.0f32;
        for y in 0..32 {
            for x in 0..32 {
                let u = (x as f32 + 0.5) / 32.0;
                let v = (y as f32 + 0.5) / 32.0;
                let a = eval_splatter(u, v, &low);
                assert_eq!(a, eval_splatter(u, v, &low));
                sum_low += a;
                sum_high += eval_splatter(u, v, &high);
            }
        }
        assert!(sum_high > sum_low * 2.0, "higher density must increase coverage");
    }

    #[test]
    fn test_spline_stroke_bezier_catmull_and_polyline_periodic() {
        let bez = [(0.0, 0.5), (0.33, 0.8), (0.67, 0.2), (1.0, 0.5)];
        let loop_pts = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8), (0.5, 0.5)];
        for &(pts, closed, poly) in &[
            (&bez[..], false, false),
            (&bez[..], false, true),
            (&loop_pts[..], true, false),
            (&loop_pts[..], true, true),
        ] {
            for i in 0..16 {
                let t = (i as f32 + 0.5) / 16.0;
                let a = eval_spline_stroke(0.0, t, pts, 0.04, 0.01, 2.0, closed, poly);
                let b = eval_spline_stroke(1.0, t, pts, 0.04, 0.01, 2.0, closed, poly);
                let c = eval_spline_stroke(t, 0.0, pts, 0.04, 0.01, 2.0, closed, poly);
                let d = eval_spline_stroke(t, 1.0, pts, 0.04, 0.01, 2.0, closed, poly);
                assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                assert!((a - b).abs() < 1e-5, "spline_stroke u seam mismatch: {a} vs {b}");
                assert!((c - d).abs() < 1e-5, "spline_stroke v seam mismatch: {c} vs {d}");
            }
        }
        // Directly on Bezier midpoint (0.5, 0.5) -> must hit stroke (~1.0), far away (0.5, 0.05) -> 0.0
        assert!(eval_spline_stroke(0.5, 0.5, &bez, 0.06, 0.01, 1.0, false, false) > 0.9);
        assert!(eval_spline_stroke(0.5, 0.05, &bez, 0.06, 0.01, 1.0, false, false) < 0.01);
    }

    #[test]
    fn test_reaction_diffusion_turing_contrast_stability_and_seamless() {
        let rd = eval_reaction_diffusion(64, 64, 0.037, 0.060, 180, 2.0, 42);
        assert!(rd.data.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let (mn, mx, _, std) = rd.min_max_mean_std();
        assert!(mx - mn > 0.4, "Turing pattern must develop strong contrast: min={mn}, max={mx}");
        assert!(std > 0.12, "Turing pattern std too flat: {std}");

        // Determinism
        let rd2 = eval_reaction_diffusion(64, 64, 0.037, 0.060, 180, 2.0, 42);
        assert_eq!(rd.data, rd2.data);

        // Seamless wrap continuity across x=0/63 and y=0/63
        let seam_x: f32 = (0..64)
            .map(|y| (rd.get_wrap(0, y) - rd.get_wrap(63, y)).powi(2))
            .sum::<f32>()
            / 64.0;
        let seam_y: f32 = (0..64)
            .map(|x| (rd.get_wrap(x, 0) - rd.get_wrap(x, 63)).powi(2))
            .sum::<f32>()
            / 64.0;
        assert!(seam_x < 0.04 && seam_y < 0.04, "RD wrap seam too high: x={seam_x}, y={seam_y}");
    }

    #[test]
    fn test_cracks_fracture_network_taper_warp_and_periodic() {
        let mut hits = 0usize;
        let mut intact = 0usize;
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_cracks(0.0, t, 6.0, 0.05, 0.18, 2, 0.5, 42);
            let u1 = eval_cracks(1.0, t, 6.0, 0.05, 0.18, 2, 0.5, 42);
            let v0 = eval_cracks(t, 0.0, 6.0, 0.05, 0.18, 2, 0.5, 42);
            let v1 = eval_cracks(t, 1.0, 6.0, 0.05, 0.18, 2, 0.5, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "cracks u seam mismatch: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "cracks v seam mismatch: {v0} vs {v1}");
        }
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                let c = eval_cracks(u, v, 6.0, 0.06, 0.15, 2, 0.4, 77);
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
                if c > 0.35 {
                    hits += 1;
                } else if c < 0.01 {
                    intact += 1;
                }
            }
        }
        assert!(hits > 150, "cracks should form visible fracture network: hits={hits}");
        assert!(intact > 1500, "cracks should leave intact regions between crevices: intact={intact}");
    }

    #[test]
    fn test_wood_grain_annual_rings_knots_and_periodic() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_wood_grain(0.0, t, 12.0, 0.35, 3, 28.0, 42);
            let u1 = eval_wood_grain(1.0, t, 12.0, 0.35, 3, 28.0, 42);
            let v0 = eval_wood_grain(t, 0.0, 12.0, 0.35, 3, 28.0, 42);
            let v1 = eval_wood_grain(t, 1.0, 12.0, 0.35, 3, 28.0, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "wood_grain u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "wood_grain v seam: {v0} vs {v1}");
        }
        let mut min_v = 1.0f32;
        let mut max_v = 0.0f32;
        let mut knot_diff = 0.0f32;
        for y in 0..48 {
            for x in 0..48 {
                let u = (x as f32 + 0.5) / 48.0;
                let v = (y as f32 + 0.5) / 48.0;
                let g0 = eval_wood_grain(u, v, 10.0, 0.3, 0, 24.0, 77);
                let g3 = eval_wood_grain(u, v, 10.0, 0.3, 3, 24.0, 77);
                assert_eq!(g3, eval_wood_grain(u, v, 10.0, 0.3, 3, 24.0, 77));
                min_v = min_v.min(g3);
                max_v = max_v.max(g3);
                knot_diff += (g0 - g3).abs();
            }
        }
        assert!(max_v - min_v > 0.5, "wood_grain must have strong ring contrast: {min_v}..{max_v}");
        assert!(knot_diff > 20.0, "knots must visibly perturb grain field: diff={knot_diff}");
    }

    #[test]
    fn test_weave_twill31_and_fabric_weave_all_patterns_and_outputs() {
        let pats = [
            WeavePattern::Plain,
            WeavePattern::Twill,
            WeavePattern::Twill31,
            WeavePattern::Satin,
            WeavePattern::Basket,
        ];
        let mut signatures: Vec<Vec<f32>> = Vec::new();
        for pat in pats {
            for out_mode in 0..=3 {
                for i in 0..16 {
                    let t = (i as f32 + 0.5) / 16.0;
                    let a = eval_fabric_weave(0.0, t, pat, 12, 12, 0.84, 0.68, 0.2, 0.05, out_mode);
                    let b = eval_fabric_weave(1.0, t, pat, 12, 12, 0.84, 0.68, 0.2, 0.05, out_mode);
                    let c = eval_fabric_weave(t, 0.0, pat, 12, 12, 0.84, 0.68, 0.2, 0.05, out_mode);
                    let d = eval_fabric_weave(t, 1.0, pat, 12, 12, 0.84, 0.68, 0.2, 0.05, out_mode);
                    assert!(a.is_finite() && (0.0..=1.0).contains(&a));
                    assert!((a - b).abs() < 1e-5 && (c - d).abs() < 1e-5);
                }
            }
            let mut sig = Vec::with_capacity(32 * 32);
            for y in 0..32 {
                for x in 0..32 {
                    let u = (x as f32 + 0.23) / 32.0;
                    let v = (y as f32 + 0.67) / 32.0;
                    sig.push(eval_fabric_weave(u, v, pat, 12, 12, 0.84, 0.68, 0.2, 0.05, 0));
                }
            }
            signatures.push(sig);
        }
        // Every pair of weave patterns must be numerically distinct!
        for i in 0..signatures.len() {
            for j in (i + 1)..signatures.len() {
                let diff: f32 = signatures[i]
                    .iter()
                    .zip(signatures[j].iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                assert!(diff > 15.0, "weave patterns {i} and {j} not distinct: diff={diff}");
            }
        }
    }

    #[test]
    fn test_scratches_periodic_density_angle_and_curvature() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_scratches(0.0, t, 32, 0.25, 0.006, 30.0, 0.4, 0.25, 42);
            let u1 = eval_scratches(1.0, t, 32, 0.25, 0.006, 30.0, 0.4, 0.25, 42);
            let v0 = eval_scratches(t, 0.0, 32, 0.25, 0.006, 30.0, 0.4, 0.25, 42);
            let v1 = eval_scratches(t, 1.0, 32, 0.25, 0.006, 30.0, 0.4, 0.25, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "scratches u seam mismatch: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "scratches v seam mismatch: {v0} vs {v1}");
        }
        let mut hits_lo = 0usize;
        let mut hits_hi = 0usize;
        let mut diff_curv = 0.0f32;
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                let a = eval_scratches(u, v, 10, 0.22, 0.008, 0.0, 0.1, 0.0, 99);
                let b = eval_scratches(u, v, 64, 0.22, 0.008, 0.0, 0.1, 0.0, 99);
                let c = eval_scratches(u, v, 64, 0.22, 0.008, 0.0, 0.1, 0.7, 99);
                if a > 0.15 { hits_lo += 1; }
                if b > 0.15 { hits_hi += 1; }
                diff_curv += (b - c).abs();
            }
        }
        assert!(hits_lo > 20, "scratches must generate visible streaks: hits_lo={hits_lo}");
        assert!(hits_hi > hits_lo, "higher count should raise coverage: hi={hits_hi} vs lo={hits_lo}");
        assert!(diff_curv > 10.0, "curvature must visibly bend scratches: diff_curv={diff_curv}");
    }

    #[test]
    fn test_gabor_noise_anisotropic_spectrum_and_periodic() {
        // Exact 4-way torus periodicity
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_gabor_noise(0.0, t, 14.0, 25.0, 0.85, 4, 42);
            let u1 = eval_gabor_noise(1.0, t, 14.0, 25.0, 0.85, 4, 42);
            let v0 = eval_gabor_noise(t, 0.0, 14.0, 25.0, 0.85, 4, 42);
            let v1 = eval_gabor_noise(t, 1.0, 14.0, 25.0, 0.85, 4, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "gabor u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "gabor v seam: {v0} vs {v1}");
        }

        // Directional spectrum anisotropy: angle=0 oscillates rapidly along X (grad_x >> grad_y),
        // while angle=90 oscillates rapidly along Y (grad_y >> grad_x)!
        let n = 64usize;
        let eval_grads = |angle: f32| -> (f32, f32) {
            let mut buf = vec![0.0f32; n * n];
            for y in 0..n {
                for x in 0..n {
                    buf[y * n + x] = eval_gabor_noise(
                        (x as f32 + 0.5) / n as f32,
                        (y as f32 + 0.5) / n as f32,
                        16.0,
                        angle,
                        0.9,
                        4,
                        77,
                    );
                }
            }
            let mut gx = 0.0f32;
            let mut gy = 0.0f32;
            for y in 0..n {
                for x in 0..n {
                    let c = buf[y * n + x];
                    gx += (buf[y * n + (x + 1) % n] - c).abs();
                    gy += (buf[((y + 1) % n) * n + x] - c).abs();
                }
            }
            (gx, gy)
        };
        let (gx0, gy0) = eval_grads(0.0);
        let (gx90, gy90) = eval_grads(90.0);
        assert!(gx0 > gy0 * 2.5, "angle=0 must have dominant X oscillation: gx={gx0}, gy={gy0}");
        assert!(gy90 > gx90 * 2.5, "angle=90 must have dominant Y oscillation: gx={gx90}, gy={gy90}");
    }

    #[test]
    fn test_marble_veins_periodic_sharpness_and_angle() {
        // Exact 4-way torus periodicity at arbitrary angle=35 deg
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_marble_veins(0.0, t, 4.0, 0.65, 3.0, 35.0, 4, 42);
            let u1 = eval_marble_veins(1.0, t, 4.0, 0.65, 3.0, 35.0, 4, 42);
            let v0 = eval_marble_veins(t, 0.0, 4.0, 0.65, 3.0, 35.0, 4, 42);
            let v1 = eval_marble_veins(t, 1.0, 4.0, 0.65, 3.0, 35.0, 4, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "marble_veins u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "marble_veins v seam: {v0} vs {v1}");
        }

        // Sharpness monotonicity (sharper veins -> lower average fill, crisp peak) & angle response
        let mut sum_soft = 0.0f32;
        let mut sum_sharp = 0.0f32;
        let mut max_sharp = 0.0f32;
        let mut angle_diff = 0.0f32;
        for y in 0..48 {
            for x in 0..48 {
                let u = (x as f32 + 0.5) / 48.0;
                let v = (y as f32 + 0.5) / 48.0;
                let a = eval_marble_veins(u, v, 4.0, 0.6, 1.5, 0.0, 4, 42);
                let b = eval_marble_veins(u, v, 4.0, 0.6, 8.0, 0.0, 4, 42);
                let c = eval_marble_veins(u, v, 4.0, 0.6, 3.0, 90.0, 4, 42);
                sum_soft += a;
                sum_sharp += b;
                max_sharp = max_sharp.max(b);
                angle_diff += (a - c).abs();
            }
        }
        assert!(sum_sharp < sum_soft * 0.55, "higher sharpness must narrow veins: {sum_sharp} vs {sum_soft}");
        assert!(max_sharp > 0.75, "sharp veins must preserve bright ridge peak: {max_sharp}");
        assert!(angle_diff > 100.0, "angle=0 vs 90 must rotate vein field: {angle_diff}");
    }

    #[test]
    fn test_shape_splatter_periodic_shapes_blend_and_count() {
        for shape in ["circle", "square", "diamond", "pebble"] {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_shape_splatter(0.0, t, 48, 0.06, 0.4, shape, "max", 0.15, 42);
                let u1 = eval_shape_splatter(1.0, t, 48, 0.06, 0.4, shape, "max", 0.15, 42);
                let v0 = eval_shape_splatter(t, 0.0, 48, 0.06, 0.4, shape, "max", 0.15, 42);
                let v1 = eval_shape_splatter(t, 1.0, 48, 0.06, 0.4, shape, "max", 0.15, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "shape_splatter({shape}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "shape_splatter({shape}) v seam: {v0} vs {v1}");
            }
        }
        // Higher count raises coverage; add blend >= max blend everywhere
        let mut cov_lo = 0.0f32;
        let mut cov_hi = 0.0f32;
        let mut sum_max = 0.0f32;
        let mut sum_add = 0.0f32;
        for y in 0..48 {
            for x in 0..48 {
                let u = (x as f32 + 0.5) / 48.0;
                let v = (y as f32 + 0.5) / 48.0;
                let a = eval_shape_splatter(u, v, 12, 0.06, 0.35, "pebble", "max", 0.15, 7);
                let b = eval_shape_splatter(u, v, 72, 0.06, 0.35, "pebble", "max", 0.15, 7);
                let c = eval_shape_splatter(u, v, 72, 0.06, 0.35, "pebble", "add", 0.15, 7);
                cov_lo += a;
                cov_hi += b;
                sum_max += b;
                sum_add += c;
                assert!(c + 1e-5 >= b, "add blend must be >= max blend: add={c}, max={b}");
            }
        }
        assert!(cov_hi > cov_lo * 2.0, "higher count must increase coverage: hi={cov_hi} vs lo={cov_lo}");
        assert!(sum_add > sum_max, "overlapping add blend must accumulate above max: add={sum_add} vs max={sum_max}");
    }

    #[test]
    fn test_scales_periodic_overlap_occlusion_and_id() {
        for out_id in [false, true] {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_scales_shingles(0.0, t, 8, 7, 0.35, 0.25, 0.1, out_id, 42);
                let u1 = eval_scales_shingles(1.0, t, 8, 7, 0.35, 0.25, 0.1, out_id, 42);
                let v0 = eval_scales_shingles(t, 0.0, 8, 7, 0.35, 0.25, 0.1, out_id, 42);
                let v1 = eval_scales_shingles(t, 1.0, 8, 7, 0.35, 0.25, 0.1, out_id, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "scales u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "scales v seam: {v0} vs {v1}");
            }
        }

        // Verify true top-over-bottom stepped depth drop at overlap lip (jitter=0, cols=4, rows=4)
        let proud_lip = eval_scales_shingles(0.5 / 4.0, 1.15 / 4.0, 4, 4, 0.35, 0.15, 0.0, false, 42);
        let tucked_below = eval_scales_shingles(0.5 / 4.0, 1.38 / 4.0, 4, 4, 0.35, 0.15, 0.0, false, 42);
        assert!(
            proud_lip > tucked_below + 0.15,
            "upper scale bottom lip must sit proudly above tucked lower scale: lip={proud_lip:.4} vs below={tucked_below:.4}"
        );
    }

    #[test]
    fn test_knurling_diamond_straight_flat_top_and_periodic() {
        for mode in ["diamond", "straight"] {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_knurling(0.0, t, 12, 12, mode, 0.2, 0.35);
                let u1 = eval_knurling(1.0, t, 12, 12, mode, 0.2, 0.35);
                let v0 = eval_knurling(t, 0.0, 12, 12, mode, 0.2, 0.35);
                let v1 = eval_knurling(t, 1.0, 12, 12, mode, 0.2, 0.35);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "knurling({mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "knurling({mode}) v seam: {v0} vs {v1}");
            }
        }
        // Straight mode is invariant along V; wider flat_top increases flat apex area
        let s_top = eval_knurling(0.25, 0.1, 8, 8, "straight", 0.2, 0.4);
        let s_bot = eval_knurling(0.25, 0.8, 8, 8, "straight", 0.2, 0.4);
        assert!((s_top - s_bot).abs() < 1e-5, "straight knurling must be Y-invariant");

        let mut peak_narrow = 0usize;
        let mut peak_wide = 0usize;
        for y in 0..48 {
            for x in 0..48 {
                let u = (x as f32 + 0.5) / 48.0;
                let v = (y as f32 + 0.5) / 48.0;
                if eval_knurling(u, v, 8, 8, "diamond", 0.05, 0.35) > 0.99 {
                    peak_narrow += 1;
                }
                if eval_knurling(u, v, 8, 8, "diamond", 0.55, 0.35) > 0.99 {
                    peak_wide += 1;
                }
            }
        }
        assert!(peak_wide > peak_narrow * 3, "higher flat_top must widen flat diamond plateau: wide={peak_wide} vs narrow={peak_narrow}");
    }

    #[test]
    fn test_caustics_periodic_sharpness_and_distortion() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_caustics(0.0, t, 6.0, 4.0, 0.35, 2, 42);
            let u1 = eval_caustics(1.0, t, 6.0, 4.0, 0.35, 2, 42);
            let v0 = eval_caustics(t, 0.0, 6.0, 4.0, 0.35, 2, 42);
            let v1 = eval_caustics(t, 1.0, 6.0, 4.0, 0.35, 2, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "caustics u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "caustics v seam: {v0} vs {v1}");
        }
        let mut sum_soft = 0.0f32;
        let mut sum_sharp = 0.0f32;
        let mut max_sharp = 0.0f32;
        for y in 0..48 {
            for x in 0..48 {
                let u = (x as f32 + 0.5) / 48.0;
                let v = (y as f32 + 0.5) / 48.0;
                let a = eval_caustics(u, v, 6.0, 1.5, 0.3, 2, 42);
                let b = eval_caustics(u, v, 6.0, 8.0, 0.3, 2, 42);
                sum_soft += a;
                sum_sharp += b;
                max_sharp = max_sharp.max(b);
            }
        }
        assert!(sum_sharp < sum_soft * 0.55, "higher sharpness must focus filaments narrower: {sum_sharp} vs {sum_soft}");
        assert!(max_sharp > 0.70, "caustic ridges must preserve luminous peaks: {max_sharp}");
    }

    #[test]
    fn test_crystal_facets_planar_gradient_tilt_and_periodic() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_crystal_facets(0.0, t, 8.0, 0.85, 0.6, 42);
            let u1 = eval_crystal_facets(1.0, t, 8.0, 0.85, 0.6, 42);
            let v0 = eval_crystal_facets(t, 0.0, 8.0, 0.85, 0.6, 42);
            let v1 = eval_crystal_facets(t, 1.0, 8.0, 0.85, 0.6, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "crystal_facets u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "crystal_facets v seam: {v0} vs {v1}");
        }
        // With jitter=0 and tilt=0.8, inside cell (0,0) center (0.5/4, 0.5/4), height is strictly planar:
        // second finite difference h(c-d) - 2*h(c) + h(c+d) == 0!
        let c = 0.5 / 4.0;
        let d = 0.02;
        let hm = eval_crystal_facets(c - d, c, 4.0, 0.0, 0.8, 17);
        let h0 = eval_crystal_facets(c, c, 4.0, 0.0, 0.8, 17);
        let hp = eval_crystal_facets(c + d, c, 4.0, 0.0, 0.8, 17);
        assert!(
            ((hm + hp) * 0.5 - h0).abs() < 1e-4,
            "interior of crystal facet must be strictly planar: {hm}, {h0}, {hp}"
        );
        // Increasing tilt must visibly tilt facets away from flat cell elevation
        let h_flat = eval_crystal_facets(c + d, c + d, 4.0, 0.0, 0.0, 17);
        let h_tilt = eval_crystal_facets(c + d, c + d, 4.0, 0.0, 1.0, 17);
        assert!((h_tilt - h_flat).abs() > 0.01, "tilt must incline crystal facet plane");
    }

    #[test]
    fn test_herringbone_three_outputs_periodic_and_50_50_orient() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_herringbone_op(0.0, t, 3, 3, 0.06, 0.12, out_mode, 42);
                let u1 = eval_herringbone_op(1.0, t, 3, 3, 0.06, 0.12, out_mode, 42);
                let v0 = eval_herringbone_op(t, 0.0, 3, 3, 0.06, 0.12, out_mode, 42);
                let v1 = eval_herringbone_op(t, 1.0, 3, 3, 0.06, 0.12, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "herringbone(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "herringbone(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        // Verify exact 50/50 horizontal vs vertical plank orientation ratio
        let n = 64usize;
        let mut vert = 0usize;
        for y in 0..n {
            for x in 0..n {
                let o = eval_herringbone_op(
                    (x as f32 + 0.5) / n as f32,
                    (y as f32 + 0.5) / n as f32,
                    2,
                    2,
                    0.06,
                    0.12,
                    2,
                    42,
                );
                if o > 0.5 {
                    vert += 1;
                }
            }
        }
        let frac = vert as f32 / (n * n) as f32;
        assert!(
            (frac - 0.5).abs() < 0.02,
            "herringbone orient must be ~50/50 horizontal/vertical: frac={frac:.4}"
        );
    }

    #[test]
    fn test_ripple_periodic_interference_and_phase() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_ripple(0.0, t, 5, 10.0, 0.4, 0.0, 42);
            let u1 = eval_ripple(1.0, t, 5, 10.0, 0.4, 0.0, 42);
            let v0 = eval_ripple(t, 0.0, 5, 10.0, 0.4, 0.0, 42);
            let v1 = eval_ripple(t, 1.0, 5, 10.0, 0.4, 0.0, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "ripple u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "ripple v seam: {v0} vs {v1}");
        }
        // Single source with phase=0 vs phase=PI must invert around 0.5 at its origin!
        let h0 = hash2(3, 29, 42u32.wrapping_add(731));
        let su = hash_f32(h0);
        let sv = hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
        let peak = eval_ripple(su, sv, 1, 8.0, 0.35, 0.0, 42);
        let trough = eval_ripple(su, sv, 1, 8.0, 0.35, std::f32::consts::PI, 42);
        assert!(peak > 0.99, "ripple origin peak expected ~1.0, got {peak}");
        assert!(trough < 0.01, "ripple origin PI-shifted expected ~0.0, got {trough}");
    }

    #[test]
    fn test_crater_bowl_rim_profile_and_periodic() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_crater(0.0, t, 20, 0.08, 0.4, 0.4, 0.8, 42);
            let u1 = eval_crater(1.0, t, 20, 0.08, 0.4, 0.4, 0.8, 42);
            let v0 = eval_crater(t, 0.0, 20, 0.08, 0.4, 0.4, 0.8, 42);
            let v1 = eval_crater(t, 1.0, 20, 0.08, 0.4, 0.4, 0.8, 42);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "crater u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "crater v seam: {v0} vs {v1}");
        }
        // Single crater with scale_var=0: center must be deeply recessed (<0.25), rim at d=r must rise (>0.65), far field == 0.55
        let h0 = hash2(11, 37, 42u32.wrapping_add(571));
        let cu = hash_f32(h0);
        let cv = hash_f32(hash_u32(h0.wrapping_add(0x9e37_79b9)));
        let r = 0.10f32;
        let center_h = eval_crater(cu, cv, 1, r, 0.0, 0.45, 0.80, 42);
        let rim_h = eval_crater(cu + r, cv, 1, r, 0.0, 0.45, 0.80, 42);
        let far_h = eval_crater(cu + 0.35, cv, 1, r, 0.0, 0.45, 0.80, 42);
        assert!(center_h < 0.25, "crater center should be depressed bowl: {center_h}");
        assert!(rim_h > 0.68, "crater ejecta rim should rise above baseline 0.55: {rim_h}");
        assert!((far_h - 0.55).abs() < 1e-4, "far ground should stay flat at 0.55: {far_h}");
    }

    #[test]
    fn test_hex_tile_three_outputs_periodic_and_center_dist() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_hex_tile(0.0, t, 6, 0.06, 0.14, out_mode, 42);
                let u1 = eval_hex_tile(1.0, t, 6, 0.06, 0.14, out_mode, 42);
                let v0 = eval_hex_tile(t, 0.0, 6, 0.06, 0.14, out_mode, 42);
                let v1 = eval_hex_tile(t, 1.0, 6, 0.06, 0.14, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "hex_tile(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "hex_tile(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        // Dist output must reach 1.0 at exact hex center and approach 0.0 at hex edges
        let center_d = eval_hex_tile(0.5 / 4.0, 0.5 / 6.0, 4, 0.06, 0.14, 2, 42);
        let edge_d = eval_hex_tile(1.0 / 4.0, 0.5 / 6.0, 4, 0.06, 0.14, 2, 42);
        assert!(center_d > 0.99, "hex_tile dist at exact center expected ~1.0, got {center_d}");
        assert!(edge_d < 0.02, "hex_tile dist on shared edge expected ~0.0, got {edge_d}");
    }

    #[test]
    fn test_tri_tile_three_outputs_periodic_and_incenter_dist() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_tri_tile(0.0, t, 6, 0.06, 0.14, out_mode, 42);
                let u1 = eval_tri_tile(1.0, t, 6, 0.06, 0.14, out_mode, 42);
                let v0 = eval_tri_tile(t, 0.0, 6, 0.06, 0.14, out_mode, 42);
                let v1 = eval_tri_tile(t, 1.0, 6, 0.06, 0.14, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "tri_tile(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "tri_tile(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        // Upward triangle incenter at (fx=0.5, fy=1/3) in row 0 -> dist == 1.0; base edge fy=0 -> dist == 0.0
        let incenter = eval_tri_tile(0.5 / 4.0, (1.0 / 3.0) / 6.0, 4, 0.06, 0.14, 2, 42);
        let edge = eval_tri_tile(0.5 / 4.0, 0.0, 4, 0.06, 0.14, 2, 42);
        assert!(incenter > 0.99, "tri_tile incenter dist expected ~1.0, got {incenter}");
        assert!(edge < 0.01, "tri_tile edge dist expected ~0.0, got {edge}");
    }

    #[test]
    fn test_chevron_three_outputs_periodic_and_exact_50_50_side() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_chevron(0.0, t, 4, 6, 1.0, 0.04, 0.12, out_mode, 42);
                let u1 = eval_chevron(1.0, t, 4, 6, 1.0, 0.04, 0.12, out_mode, 42);
                let v0 = eval_chevron(t, 0.0, 4, 6, 1.0, 0.04, 0.12, out_mode, 42);
                let v1 = eval_chevron(t, 1.0, 4, 6, 1.0, 0.04, 0.12, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "chevron(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "chevron(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        // Verify exact 50%/50% left/right side split on 64x64 grid
        let mut right_cnt = 0usize;
        let total = 64 * 64;
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                if eval_chevron(u, v, 4, 6, 1.0, 0.04, 0.12, 2, 42) > 0.5 {
                    right_cnt += 1;
                }
            }
        }
        assert_eq!(right_cnt * 2, total, "chevron side mask must be exact 50%/50%: {right_cnt}/{total}");
    }

    #[test]
    fn test_diamond_plate_1_3_5_bars_periodic_and_orthogonal_parity() {
        for bars in [1u32, 3, 5] {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_diamond_plate(0.0, t, 6, bars, 0.65, 0.22, 0.25);
                let u1 = eval_diamond_plate(1.0, t, 6, bars, 0.65, 0.22, 0.25);
                let v0 = eval_diamond_plate(t, 0.0, 6, bars, 0.65, 0.22, 0.25);
                let v1 = eval_diamond_plate(t, 1.0, 6, bars, 0.65, 0.22, 0.25);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "diamond_plate(bars={bars}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "diamond_plate(bars={bars}) v seam: {v0} vs {v1}");
            }
        }
        // Center of cell (0,0) must sit on a raised lug crest (~1.0); cell corner must be base plate (0.18)
        let crest = eval_diamond_plate(0.5 / 6.0, 0.5 / 6.0, 6, 5, 0.65, 0.22, 0.25);
        let base = eval_diamond_plate(0.0, 0.0, 6, 5, 0.65, 0.22, 0.25);
        assert!(crest > 0.95, "lug crest expected ~1.0, got {crest}");
        assert!((base - 0.18).abs() < 1e-4, "base plate expected 0.18, got {base}");
        // Single-bar cell (0,0) is horizontal; adjacent cell (1,0) is vertical (90 deg rotated)
        let c0_horiz = eval_diamond_plate((0.5 + 0.25) / 4.0, 0.5 / 4.0, 4, 1, 0.72, 0.20, 0.20);
        let c1_horiz = eval_diamond_plate((1.5 + 0.25) / 4.0, 0.5 / 4.0, 4, 1, 0.72, 0.20, 0.20);
        let c1_vert = eval_diamond_plate(1.5 / 4.0, (0.5 + 0.25) / 4.0, 4, 1, 0.72, 0.20, 0.20);
        assert!(c0_horiz > 0.5 && c1_vert > 0.5 && c1_horiz < 0.25, "adjacent cells must alternate 0/90 deg");
    }

    #[test]
    fn test_stained_glass_three_outputs_uniform_lead_and_periodic() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_stained_glass(0.0, t, 8, 0.05, 0.12, 0.85, out_mode, 42);
                let u1 = eval_stained_glass(1.0, t, 8, 0.05, 0.12, 0.85, out_mode, 42);
                let v0 = eval_stained_glass(t, 0.0, 8, 0.05, 0.12, 0.85, out_mode, 42);
                let v1 = eval_stained_glass(t, 1.0, 8, 0.05, 0.12, 0.85, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "stained_glass(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "stained_glass(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        // Lead and glass height must be geometric complements: where lead > 0.5, height == 0; where height > 0.5, lead == 0
        let mut lead_hits = 0usize;
        let mut pane_hits = 0usize;
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                let h = eval_stained_glass(u, v, 6, 0.06, 0.10, 0.8, 0, 42);
                let l = eval_stained_glass(u, v, 6, 0.06, 0.10, 0.8, 2, 42);
                if l > 0.5 {
                    assert!(h < 1e-4, "glass height must be 0 inside lead came: h={h}, l={l}");
                    lead_hits += 1;
                }
                if h > 0.5 {
                    assert!(l < 1e-4, "lead must be 0 inside glass pane interior: h={h}, l={l}");
                    pane_hits += 1;
                }
            }
        }
        assert!(lead_hits > 100 && pane_hits > 1000, "expected both lead ({lead_hits}) and panes ({pane_hits})");
    }

    #[test]
    fn test_rivets_all_four_shapes_recess_stagger_and_periodic() {
        for shape in 0..=3u32 {
            for stagger in [0.0f32, 0.5] {
                for i in 0..32 {
                    let t = (i as f32 + 0.5) / 32.0;
                    let u0 = eval_rivets(0.0, t, 6, 6, 0.22, shape, 0.10, stagger);
                    let u1 = eval_rivets(1.0, t, 6, 6, 0.22, shape, 0.10, stagger);
                    let v0 = eval_rivets(t, 0.0, 6, 6, 0.22, shape, 0.10, stagger);
                    let v1 = eval_rivets(t, 1.0, 6, 6, 0.22, shape, 0.10, stagger);
                    assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                    assert!((u0 - u1).abs() < 1e-5, "rivets(shape={shape}) u seam: {u0} vs {u1}");
                    assert!((v0 - v1).abs() < 1e-5, "rivets(shape={shape}) v seam: {v0} vs {v1}");
                }
            }
        }
        // Center of dome (0.5/4, 0.5/4) must peak ~0.98; slotted/phillips center must dip below dome; recess ring dips below base 0.42
        let dome_c = eval_rivets(0.5 / 4.0, 0.5 / 4.0, 4, 4, 0.22, 0, 0.12, 0.0);
        let slot_c = eval_rivets(0.5 / 4.0, 0.5 / 4.0, 4, 4, 0.22, 2, 0.12, 0.0);
        let phil_c = eval_rivets(0.5 / 4.0, 0.5 / 4.0, 4, 4, 0.22, 3, 0.12, 0.0);
        let recess_v = eval_rivets((0.5 + 0.28) / 4.0, 0.5 / 4.0, 4, 4, 0.22, 0, 0.12, 0.0);
        assert!(dome_c > 0.95, "dome peak expected ~0.98, got {dome_c}");
        assert!(slot_c < dome_c - 0.25 && phil_c < dome_c - 0.25, "screw drive slots must carve center");
        assert!(recess_v < 0.35, "countersunk recess ring must dip below base 0.42: {recess_v}");
    }

    #[test]
    fn test_carbon_fiber_three_outputs_periodic_and_exact_50_50_orient() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_carbon_fiber(0.0, t, 12, 2, 0.06, 6, out_mode);
                let u1 = eval_carbon_fiber(1.0, t, 12, 2, 0.06, 6, out_mode);
                let v0 = eval_carbon_fiber(t, 0.0, 12, 2, 0.06, 6, out_mode);
                let v1 = eval_carbon_fiber(t, 1.0, 12, 2, 0.06, 6, out_mode);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "carbon_fiber(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "carbon_fiber(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        let mut warp_cnt = 0usize;
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                if eval_carbon_fiber(u, v, 12, 2, 0.06, 6, 1) > 0.5 {
                    warp_cnt += 1;
                }
            }
        }
        assert_eq!(warp_cnt * 2, 64 * 64, "carbon_fiber orient must be exact 50/50 warp/weft");
    }

    #[test]
    fn test_circuit_board_three_outputs_periodic_traces_and_pads() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_circuit_board(0.0, t, 8, 0.18, 0.24, out_mode, 42);
                let u1 = eval_circuit_board(1.0, t, 8, 0.18, 0.24, out_mode, 42);
                let v0 = eval_circuit_board(t, 0.0, 8, 0.18, 0.24, out_mode, 42);
                let v1 = eval_circuit_board(t, 1.0, 8, 0.18, 0.24, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "circuit_board(out={out_mode}) u seam: {u0} vs {u1}");
                assert!((v0 - v1).abs() < 1e-5, "circuit_board(out={out_mode}) v seam: {v0} vs {v1}");
            }
        }
        let mut traces_sum = 0.0f32;
        let mut pads_sum = 0.0f32;
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                let v = (y as f32 + 0.5) / 64.0;
                traces_sum += eval_circuit_board(u, v, 8, 0.18, 0.24, 1, 42);
                pads_sum += eval_circuit_board(u, v, 8, 0.18, 0.24, 2, 42);
            }
        }
        assert!(traces_sum > 200.0 && pads_sum > 80.0, "expected active traces ({traces_sum}) & pads ({pads_sum})");
    }

    #[test]
    fn test_chainmail_fan_cobble_and_lathe_spin_periodic_and_profiles() {
        for out_mode in 0..=1u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let cm_u0 = eval_chainmail(0.0, t, 8, 8, 0.18, 0.35, out_mode);
                let cm_u1 = eval_chainmail(1.0, t, 8, 8, 0.18, 0.35, out_mode);
                let cm_v0 = eval_chainmail(t, 0.0, 8, 8, 0.18, 0.35, out_mode);
                let cm_v1 = eval_chainmail(t, 1.0, 8, 8, 0.18, 0.35, out_mode);
                assert!((cm_u0 - cm_u1).abs() < 1e-5 && (cm_v0 - cm_v1).abs() < 1e-5);

                let fc_u0 = eval_fan_cobble(0.0, t, 4, 4, 7, 0.06, 0.12, out_mode, 42);
                let fc_u1 = eval_fan_cobble(1.0, t, 4, 4, 7, 0.06, 0.12, out_mode, 42);
                let fc_v0 = eval_fan_cobble(t, 0.0, 4, 4, 7, 0.06, 0.12, out_mode, 42);
                let fc_v1 = eval_fan_cobble(t, 1.0, 4, 4, 7, 0.06, 0.12, out_mode, 42);
                assert!((fc_u0 - fc_u1).abs() < 1e-5 && (fc_v0 - fc_v1).abs() < 1e-5);
            }
        }
        // Lathe spin seamlessness & non-trivial concentric contrast
        let mut ls_min = 1.0f32;
        let mut ls_max = 0.0f32;
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_lathe_spin(0.0, t, 2, 48.0, 0.3, 0.2, 42);
            let u1 = eval_lathe_spin(1.0, t, 2, 48.0, 0.3, 0.2, 42);
            let v0 = eval_lathe_spin(t, 0.0, 2, 48.0, 0.3, 0.2, 42);
            let v1 = eval_lathe_spin(t, 1.0, 2, 48.0, 0.3, 0.2, 42);
            assert!((u0 - u1).abs() < 1e-5 && (v0 - v1).abs() < 1e-5);
            ls_min = ls_min.min(u0);
            ls_max = ls_max.max(u0);
        }
        assert!(ls_max - ls_min > 0.35, "lathe_spin must produce strong groove contrast");
    }

    #[test]
    fn test_tufted_leather_periodic_cushion_crease_and_button() {
        for i in 0..32 {
            let t = (i as f32 + 0.5) / 32.0;
            let u0 = eval_tufted_leather(0.0, t, 5, 6, 0.8, 0.35, 0.14);
            let u1 = eval_tufted_leather(1.0, t, 5, 6, 0.8, 0.35, 0.14);
            let v0 = eval_tufted_leather(t, 0.0, 5, 6, 0.8, 0.35, 0.14);
            let v1 = eval_tufted_leather(t, 1.0, 5, 6, 0.8, 0.35, 0.14);
            assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
            assert!((u0 - u1).abs() < 1e-5, "tufted_leather u seam: {u0} vs {u1}");
            assert!((v0 - v1).abs() < 1e-5, "tufted_leather v seam: {v0} vs {v1}");
        }
        // Cushion center (du=0.5, dv=0.5 -> u=0.5/c, v=0) must be taller than crease & button well
        let cushion_peak = eval_tufted_leather(0.5 / 4.0, 0.0, 4, 4, 0.85, 0.35, 0.14);
        let button_cap = eval_tufted_leather(0.0, 0.0, 4, 4, 0.85, 0.35, 0.14);
        let button_well = eval_tufted_leather(0.04, 0.0, 4, 4, 0.85, 0.35, 0.14);
        assert!(cushion_peak > 0.90, "cushion peak should be plump: {cushion_peak}");
        assert!(button_cap > button_well + 0.15, "button cap ({button_cap}) must sit above recessed well ({button_well})");
    }

    #[test]
    fn test_rattan_weave_periodic_over_under_and_strip_gaps() {
        for over in 1..=3u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_rattan_weave(0.0, t, 8, 0.65, 0.2, over);
                let u1 = eval_rattan_weave(1.0, t, 8, 0.65, 0.2, over);
                let v0 = eval_rattan_weave(t, 0.0, 8, 0.65, 0.2, over);
                let v1 = eval_rattan_weave(t, 1.0, 8, 0.65, 0.2, over);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "rattan_weave(over={over}) u seam");
                assert!((v0 - v1).abs() < 1e-5, "rattan_weave(over={over}) v seam");
            }
        }
        // Narrower strip leaves open weave air gaps (height == 0.0) while canes peak > 0.85
        let mut zeros = 0usize;
        let mut peaks = 0usize;
        for y in 0..64 {
            for x in 0..64 {
                let h = eval_rattan_weave((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0, 8, 0.62, 0.2, 2);
                if h < 1e-4 {
                    zeros += 1;
                } else if h > 0.85 {
                    peaks += 1;
                }
            }
        }
        assert!(zeros > 200 && peaks > 200, "rattan_weave needs both open weave gaps ({zeros}) and arched peaks ({peaks})");
    }

    #[test]
    fn test_zellige_periodic_star_cross_mask_id_and_height() {
        for out_mode in 0..=2u32 {
            for i in 0..32 {
                let t = (i as f32 + 0.5) / 32.0;
                let u0 = eval_zellige(0.0, t, 4, 0.05, 0.12, out_mode, 42);
                let u1 = eval_zellige(1.0, t, 4, 0.05, 0.12, out_mode, 42);
                let v0 = eval_zellige(t, 0.0, 4, 0.05, 0.12, out_mode, 42);
                let v1 = eval_zellige(t, 1.0, 4, 0.05, 0.12, out_mode, 42);
                assert!(u0.is_finite() && (0.0..=1.0).contains(&u0));
                assert!((u0 - u1).abs() < 1e-5, "zellige(out={out_mode}) u seam");
                assert!((v0 - v1).abs() < 1e-5, "zellige(out={out_mode}) v seam");
            }
        }
        // Verify star/cross mask coverage (~58% stars, ~42% crosses) and cross corner ID consistency
        let mut stars = 0usize;
        let total = 64 * 64;
        for y in 0..64 {
            for x in 0..64 {
                let m = eval_zellige((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0, 4, 0.05, 0.12, 2, 42);
                if m > 0.5 {
                    stars += 1;
                }
            }
        }
        let ratio = stars as f32 / total as f32;
        assert!((0.48..=0.68).contains(&ratio), "zellige star/cross balance out of range: {ratio:.3}");
        // Cross centered at corner (0.25, 0.25) for scale=4 must share identical ID across all 4 quadrants!
        let id_ne = eval_zellige(0.25 + 0.01, 0.25 + 0.01, 4, 0.05, 0.12, 1, 42);
        let id_nw = eval_zellige(0.25 - 0.01, 0.25 + 0.01, 4, 0.05, 0.12, 1, 42);
        let id_se = eval_zellige(0.25 + 0.01, 0.25 - 0.01, 4, 0.05, 0.12, 1, 42);
        let id_sw = eval_zellige(0.25 - 0.01, 0.25 - 0.01, 4, 0.05, 0.12, 1, 42);
        assert_eq!(id_ne, id_nw);
        assert_eq!(id_ne, id_se);
        assert_eq!(id_ne, id_sw);
    }
}
