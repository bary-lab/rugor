// Rugor unified WGSL compute shader library — 100% seamless periodic 4K PBR synthesis.
// All Color buffers are packed f16 RGBA in vec2<u32> (8 bytes/px = 128 MB at 4096x4096).
// All Scalar buffers are f32 (4 bytes/px = 64 MB at 4096x4096).

struct Params {
    dims: vec4<u32>,             // x=width, y=height, z=seed, w=mode
    u_extra: vec4<u32>,          // x=p0u, y=p1u, z=p2u, w=count
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    stops: array<vec4<f32>, 16>, // color_ramp: (r,g,b,pos) or curve: (x,y,0,0)
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> in_s0: array<f32>;
@group(0) @binding(2) var<storage, read> in_s1: array<f32>;
@group(0) @binding(3) var<storage, read> in_s2: array<f32>;
@group(0) @binding(4) var<storage, read> in_c0: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> in_c1: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> out_s: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_c: array<vec2<u32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn pack_rgba(c: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn unpack_rgba(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn rem_i32(a: i32, m: i32) -> i32 {
    let r = a % m;
    return select(r, r + m, r < 0);
}

fn fract1(x: f32) -> f32 {
    return x - floor(x);
}

fn idx_wrap(x: i32, y: i32) -> u32 {
    let w = i32(P.dims.x);
    let h = i32(P.dims.y);
    return u32(rem_i32(y, h)) * P.dims.x + u32(rem_i32(x, w));
}

fn s0_wrap(x: i32, y: i32) -> f32 {
    return in_s0[idx_wrap(x, y)];
}

fn s1_wrap(x: i32, y: i32) -> f32 {
    return in_s1[idx_wrap(x, y)];
}

fn s0_bilerp(u: f32, v: f32) -> f32 {
    let fx = fract1(u) * f32(P.dims.x);
    let fy = fract1(v) * f32(P.dims.y);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = mix(s0_wrap(x0, y0), s0_wrap(x0 + 1, y0), tx);
    let b = mix(s0_wrap(x0, y0 + 1), s0_wrap(x0 + 1, y0 + 1), tx);
    return mix(a, b, ty);
}

fn s1_bilerp(u: f32, v: f32) -> f32 {
    let fx = fract1(u) * f32(P.dims.x);
    let fy = fract1(v) * f32(P.dims.y);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = mix(s1_wrap(x0, y0), s1_wrap(x0 + 1, y0), tx);
    let b = mix(s1_wrap(x0, y0 + 1), s1_wrap(x0 + 1, y0 + 1), tx);
    return mix(a, b, ty);
}

fn c0_bilerp(u: f32, v: f32) -> vec4<f32> {
    let fx = fract1(u) * f32(P.dims.x);
    let fy = fract1(v) * f32(P.dims.y);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = mix(unpack_rgba(in_c0[idx_wrap(x0, y0)]), unpack_rgba(in_c0[idx_wrap(x0 + 1, y0)]), tx);
    let b = mix(unpack_rgba(in_c0[idx_wrap(x0, y0 + 1)]), unpack_rgba(in_c0[idx_wrap(x0 + 1, y0 + 1)]), tx);
    return mix(a, b, ty);
}

// ---------- Deterministic Hashes & Noise ----------

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    var h = bitcast<u32>(x) * 374761393u + bitcast<u32>(y) * 668265263u;
    h = h ^ (seed * 1442695041u);
    return hash_u32(h);
}

fn hash4(x: i32, y: i32, z: i32, w: i32, seed: u32) -> u32 {
    var h = bitcast<u32>(x) * 374761393u
          + bitcast<u32>(y) * 668265263u
          + bitcast<u32>(z) * 2147483647u
          + bitcast<u32>(w) * 1274126177u;
    h = h ^ (seed * 1442695041u);
    return hash_u32(h);
}

fn hash_f32(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32, dx: f32, dy: f32) -> f32 {
    switch (h & 7u) {
        case 0u: { return dx + dy; }
        case 1u: { return -dx + dy; }
        case 2u: { return dx - dy; }
        case 3u: { return -dx - dy; }
        case 4u: { return dx * 1.4142135; }
        case 5u: { return -dx * 1.4142135; }
        case 6u: { return dy * 1.4142135; }
        default: { return -dy * 1.4142135; }
    }
}

fn perlin_periodic(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let x = fract1(u) * f32(px);
    let y = fract1(v) * f32(py);
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let ux = fade(fx);
    let uy = fade(fy);
    let gx0 = rem_i32(x0, px);
    let gy0 = rem_i32(y0, py);
    let gx1 = (gx0 + 1) % px;
    let gy1 = (gy0 + 1) % py;
    let n00 = grad2(hash2(gx0, gy0, seed), fx, fy);
    let n10 = grad2(hash2(gx1, gy0, seed), fx - 1.0, fy);
    let n01 = grad2(hash2(gx0, gy1, seed), fx, fy - 1.0);
    let n11 = grad2(hash2(gx1, gy1, seed), fx - 1.0, fy - 1.0);
    return clamp(mix(mix(n00, n10, ux), mix(n01, n11, ux), uy) * 0.5 + 0.5, 0.0, 1.0);
}

fn grad4(h: u32, x: f32, y: f32, z: f32, w: f32) -> f32 {
    let idx = h & 31u;
    let s0 = select(-1.0, 1.0, (idx & 1u) == 0u);
    let s1 = select(-1.0, 1.0, (idx & 2u) == 0u);
    let s2 = select(-1.0, 1.0, (idx & 4u) == 0u);
    switch ((idx >> 3u) & 3u) {
        case 0u: { return s0 * x + s1 * y + s2 * z; }
        case 1u: { return s0 * x + s1 * y + s2 * w; }
        case 2u: { return s0 * x + s1 * z + s2 * w; }
        default: { return s0 * y + s1 * z + s2 * w; }
    }
}

fn simplex4_contrib(cx: i32, cy: i32, cz: i32, cw: i32, dx: f32, dy: f32, dz: f32, dw: f32, seed: u32) -> f32 {
    let t = 0.6 - dx * dx - dy * dy - dz * dz - dw * dw;
    if (t <= 0.0) { return 0.0; }
    let t2 = t * t;
    return t2 * t2 * grad4(hash4(cx, cy, cz, cw, seed), dx, dy, dz, dw);
}

fn simplex_4d(x: f32, y: f32, z: f32, w: f32, seed: u32) -> f32 {
    let F4 = 0.309017;
    let G4 = 0.1381966;
    let s = (x + y + z + w) * F4;
    let i = i32(floor(x + s));
    let j = i32(floor(y + s));
    let k = i32(floor(z + s));
    let l = i32(floor(w + s));
    let t = f32(i + j + k + l) * G4;
    let x0 = x - (f32(i) - t);
    let y0 = y - (f32(j) - t);
    let z0 = z - (f32(k) - t);
    let w0 = w - (f32(l) - t);

    var rx = 0i; var ry = 0i; var rz = 0i; var rw = 0i;
    if (x0 > y0) { rx += 1; } else { ry += 1; }
    if (x0 > z0) { rx += 1; } else { rz += 1; }
    if (x0 > w0) { rx += 1; } else { rw += 1; }
    if (y0 > z0) { ry += 1; } else { rz += 1; }
    if (y0 > w0) { ry += 1; } else { rw += 1; }
    if (z0 > w0) { rz += 1; } else { rw += 1; }

    let i1 = select(0, 1, rx >= 3); let j1 = select(0, 1, ry >= 3);
    let k1 = select(0, 1, rz >= 3); let l1 = select(0, 1, rw >= 3);
    let i2 = select(0, 1, rx >= 2); let j2 = select(0, 1, ry >= 2);
    let k2 = select(0, 1, rz >= 2); let l2 = select(0, 1, rw >= 2);
    let i3 = select(0, 1, rx >= 1); let j3 = select(0, 1, ry >= 1);
    let k3 = select(0, 1, rz >= 1); let l3 = select(0, 1, rw >= 1);

    let n0 = simplex4_contrib(i, j, k, l, x0, y0, z0, w0, seed);
    let n1 = simplex4_contrib(i + i1, j + j1, k + k1, l + l1, x0 - f32(i1) + G4, y0 - f32(j1) + G4, z0 - f32(k1) + G4, w0 - f32(l1) + G4, seed);
    let n2 = simplex4_contrib(i + i2, j + j2, k + k2, l + l2, x0 - f32(i2) + 2.0 * G4, y0 - f32(j2) + 2.0 * G4, z0 - f32(k2) + 2.0 * G4, w0 - f32(l2) + 2.0 * G4, seed);
    let n3 = simplex4_contrib(i + i3, j + j3, k + k3, l + l3, x0 - f32(i3) + 3.0 * G4, y0 - f32(j3) + 3.0 * G4, z0 - f32(k3) + 3.0 * G4, w0 - f32(l3) + 3.0 * G4, seed);
    let n4 = simplex4_contrib(i + 1, j + 1, k + 1, l + 1, x0 - 1.0 + 4.0 * G4, y0 - 1.0 + 4.0 * G4, z0 - 1.0 + 4.0 * G4, w0 - 1.0 + 4.0 * G4, seed);
    return clamp(27.0 * (n0 + n1 + n2 + n3 + n4) * 0.5 + 0.5, 0.0, 1.0);
}

fn torus_simplex(u: f32, v: f32, scale: f32, seed: u32) -> f32 {
    let r = max(scale, 0.25) / TAU;
    let au = fract1(u) * TAU;
    let av = fract1(v) * TAU;
    return simplex_4d(cos(au) * r, sin(au) * r, cos(av) * r, sin(av) * r, seed);
}

fn eval_fbm_wgsl(u: f32, v: f32, mode: u32, scale: f32, octaves: u32, lac: f32, gain: f32, warp: f32, seed: u32) -> f32 {
    var su = u;
    var sv = v;
    if (abs(warp) > 1e-5) {
        let wx = torus_simplex(u, v, scale * 0.5, seed + 911u) - 0.5;
        let wy = torus_simplex(u + 0.37, v + 0.61, scale * 0.5, seed + 1733u) - 0.5;
        su += wx * warp;
        sv += wy * warp;
    }
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    var freq = max(scale, 1.0);
    let octs = clamp(octaves, 1u, 10u);
    for (var o = 0u; o < octs; o = o + 1u) {
        let os = seed + o * 1013u;
        var raw = 0.5;
        if (mode == 0u) {
            let p = max(i32(round(freq)), 1);
            raw = perlin_periodic(su, sv, p, p, os);
        } else if (mode == 2u) {
            let n = torus_simplex(su, sv, freq, os);
            let r = 1.0 - abs(2.0 * n - 1.0);
            raw = r * r;
        } else if (mode == 3u) {
            let n = torus_simplex(su, sv, freq, os);
            raw = abs(2.0 * n - 1.0);
        } else {
            raw = torus_simplex(su, sv, freq, os);
        }
        sum += raw * amp;
        norm += amp;
        amp *= clamp(gain, 0.1, 0.9);
        freq *= select(clamp(lac, 1.2, 4.0), max(round(lac), 2.0), mode == 0u);
    }
    return clamp(sum / max(norm, 1e-6), 0.0, 1.0);
}

// ---------- Compute Entry Points ----------

@compute @workgroup_size(16, 16)
fn op_constant(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    out_s[gid.y * P.dims.x + gid.x] = clamp(P.p0.x, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    out_c[gid.y * P.dims.x + gid.x] = pack_rgba(vec4<f32>(P.p0.xyz, 1.0));
}

@compute @workgroup_size(16, 16)
fn op_perlin(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let p = max(i32(round(P.p0.x)), 1);
    out_s[gid.y * P.dims.x + gid.x] = perlin_periodic(u, v, p, p, P.dims.z);
}

@compute @workgroup_size(16, 16)
fn op_simplex(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    out_s[gid.y * P.dims.x + gid.x] = torus_simplex(u, v, P.p0.x, P.dims.z);
}

@compute @workgroup_size(16, 16)
fn op_fbm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    out_s[gid.y * P.dims.x + gid.x] = eval_fbm_wgsl(u, v, P.dims.w, P.p0.x, P.u_extra.x, P.p0.y, P.p0.z, P.p0.w, P.dims.z);
}

@compute @workgroup_size(16, 16)
fn op_voronoi(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let px = max(i32(round(P.p0.x)), 1);
    let py = max(i32(round(P.p0.y)), 1);
    let jit = clamp(P.p0.z, 0.0, 1.0);
    let mode = P.dims.w;
    let metric = P.u_extra.y;

    let x = fract1(u) * f32(px);
    let y = fract1(v) * f32(py);
    let cx = i32(floor(x));
    let cy = i32(floor(y));
    let fx = x - f32(cx);
    let fy = y - f32(cy);

    var d1 = 1e9;
    var d2 = 1e9;
    var best_id = 0.0;
    var smooth_acc = 0.0;

    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let nx = rem_i32(cx + ox, px);
            let ny = rem_i32(cy + oy, py);
            let h = hash2(nx, ny, P.dims.z);
            let h2 = hash_u32(h + 0x9e3779b9u);
            let rx = 0.5 + (hash_f32(h) - 0.5) * jit;
            let ry = 0.5 + (hash_f32(h2) - 0.5) * jit;
            let dx = f32(ox) + rx - fx;
            let dy = f32(oy) + ry - fy;
            var dist = sqrt(dx * dx + dy * dy);
            if (metric == 1u) { dist = abs(dx) + abs(dy); }
            else if (metric == 2u) { dist = max(abs(dx), abs(dy)); }
            if (mode == 4u) { smooth_acc += exp(-14.0 * dist); }
            if (dist < d1) {
                d2 = d1;
                d1 = dist;
                best_id = hash_f32(hash_u32(h ^ 0x517cc1b7u));
            } else if (dist < d2) {
                d2 = dist;
            }
        }
    }

    var res = clamp(d1, 0.0, 1.0);
    if (mode == 1u) { res = clamp(d2 * 0.7, 0.0, 1.0); }
    else if (mode == 2u) { res = clamp(d2 - d1, 0.0, 1.0); }
    else if (mode == 3u) { res = best_id; }
    else if (mode == 4u) { res = clamp(-log(max(smooth_acc, 1e-12)) / 14.0, 0.0, 1.0); }
    out_s[gid.y * P.dims.x + gid.x] = res;
}

fn finish_tile_wgsl(u: f32, v: f32, edge_dist: f32, cell_hash: u32, out_mode: u32) -> f32 {
    let mortar_h = clamp(P.p0.x, 0.002, 0.35) * 0.5;
    let bev = clamp(P.p0.y, 0.002, 0.45);
    let rand_h = clamp(P.p0.w, 0.0, 0.85);
    let damage = P.p1.z;
    var chip = 0.0;
    if (damage > 1e-4) {
        let freq = max(f32(max(P.u_extra.x, P.u_extra.y)) * 3.5, 8.0);
        let n1 = torus_simplex(u, v, freq, P.dims.z + 701u);
        let n2 = torus_simplex(u, v, freq * 2.3, P.dims.z + 1409u);
        chip = max(n1 * 0.65 + n2 * 0.35 - 0.42, 0.0) * damage * 0.28;
    }
    let d = edge_dist - mortar_h - chip;
    if (out_mode == 2u) { return smoothstep(0.0, 0.015, d); }
    if (out_mode == 1u) { return select(0.0, hash_f32(cell_hash), d > 0.0); }
    let bp = smoothstep(0.0, bev, d);
    let hr = 1.0 - rand_h * hash_f32(hash_u32(cell_hash ^ 0x3c6ef372u));
    return clamp(0.06 + 0.94 * bp * hr, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_tile_gen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let pat = P.dims.w;
    let tx_u = max(P.u_extra.x, 1u);
    let ty_u = max(P.u_extra.y, 1u);
    let out_mode = P.u_extra.z;
    var val = 0.0;

    if (pat == 0u || pat == 4u) {
        // Brick or Grid
        let tx = i32(tx_u);
        var ty = i32(ty_u);
        var stag = 0.0;
        if (pat == 0u) {
            if (abs(P.p0.z - 0.5) < 0.01 && (ty % 2) != 0) { ty += 1; }
            stag = P.p0.z;
        }
        let gy = v * f32(ty);
        let row = i32(floor(gy));
        let fy = gy - f32(row);
        let rw = rem_i32(row, ty);
        let roff = fract1(f32(rw) * stag);
        let gx = fract1((u * f32(tx) + roff) / f32(tx)) * f32(tx);
        let col = i32(floor(gx));
        let fx = gx - f32(col);
        let cw = rem_i32(col, tx);
        let h = hash2(cw, rw, P.dims.z);
        let h2 = hash_u32(h + 0x9e3779b9u);
        let h3 = hash_u32(h2 + 0x85ebca6bu);
        var lx = fx - 0.5;
        var ly = fy - 0.5;
        if (abs(P.p1.x) > 1e-4) {
            let ang = (hash_f32(h2) - 0.5) * P.p1.x * 0.35;
            let ca = cos(ang); let sa = sin(ang);
            let rx = lx * ca - ly * sa;
            ly = lx * sa + ly * ca;
            lx = rx;
        }
        let half_sz = 0.5 * (1.0 - clamp(P.p1.y, 0.0, 0.4) * hash_f32(h3));
        let aspect = clamp(f32(tx) / f32(ty), 0.2, 5.0);
        let sq = sqrt(aspect);
        let edge_d = min((half_sz - abs(lx)) / sq, (half_sz - abs(ly)) * sq);
        let base = finish_tile_wgsl(u, v, edge_d, h, out_mode);
        let tilt = ((hash_f32(h2) - 0.5) * lx + (hash_f32(h3) - 0.5) * ly) * P.p0.w * 0.16;
        val = select(base, clamp(base + tilt, 0.0, 1.0), out_mode == 0u && edge_d > P.p0.x * 0.5);
    } else if (pat == 1u) {
        // Herringbone
        let n = i32(((max(tx_u, 4u) + 3u) / 4u) * 4u);
        let gx = u * f32(n);
        let gy = v * f32(n);
        let ix = i32(floor(gx));
        let iy = i32(floor(gy));
        let fx = gx - f32(ix);
        let fy = gy - f32(iy);
        let k = rem_i32(ix - iy, 4);
        var ax = ix; var ay = iy; var lu = fx * 0.5; var lv = fy;
        if (k == 1) { ax = ix - 1; lu = 0.5 + fx * 0.5; }
        else if (k == 2) { ay = iy - 1; lu = 0.5 + fy * 0.5; lv = fx; }
        else if (k == 3) { lu = fy * 0.5; lv = fx; }
        let h = hash2(rem_i32(ax, n), rem_i32(ay, n), P.dims.z);
        let edge_d = min((0.5 - abs(lu - 0.5)) * 2.0, 0.5 - abs(lv - 0.5));
        val = finish_tile_wgsl(u, v, edge_d, h, out_mode);
    } else if (pat == 2u) {
        // Hex (exact Voronoi half-plane edge distance on staggered dual lattice)
        let sx = i32(max(tx_u, 2u));
        let sy = i32(max(ty_u, 2u));
        let ratio = clamp(f32(sy) / f32(sx), 0.4, 3.0);
        let x = u * f32(sx);
        let y = v * f32(sy);
        let ax = floor(x); let ay = floor(y);
        let dax = (x - (ax + 0.5)) * ratio; let day = y - (ay + 0.5);
        let bx = floor(x - 0.5); let by = floor(y - 0.5);
        let dbx = (x - (bx + 1.0)) * ratio; let dby = y - (by + 1.0);
        var dx = dax / ratio; var dy = day;
        var cx = rem_i32(i32(ax), sx) * 2;
        var cy = rem_i32(i32(ay), sy) * 2;
        if (dbx * dbx + dby * dby < dax * dax + day * day) {
            dx = dbx / ratio; dy = dby;
            cx = rem_i32(i32(bx), sx) * 2 + 1;
            cy = rem_i32(i32(by), sy) * 2 + 1;
        }
        let px = abs(dx);
        let py = abs(dy);
        let d_horiz = (0.5 - px) * ratio;
        let d_vert = 0.5 - py;
        let nx = 0.5 * ratio;
        let ny = 0.5;
        let n_len = sqrt(nx * nx + ny * ny);
        let d_diag = (n_len * 0.5) - (px * ratio * nx + py * ny) / n_len;
        let edge_d = min(min(d_horiz, d_vert), d_diag) / max(ratio, 1.0);
        let h = hash2(cx, cy, P.dims.z);
        val = finish_tile_wgsl(u, v, edge_d, h, out_mode);
    } else {
        // Scales
        let tx = i32(max(tx_u, 2u));
        var ty = i32(max(ty_u, 2u));
        if ((ty % 2) != 0) { ty += 1; }
        let gx = u * f32(tx);
        let gy = v * f32(ty);
        let brow = i32(floor(gy));
        var bh = 0.0; var bid = 0.0; var bmask = 0.0;
        for (var dr = 0; dr <= 1; dr = dr + 1) {
            let row = brow - dr;
            let rw = rem_i32(row, ty);
            let stag = select(0.0, 0.5, (rw % 2) == 1);
            let sx = gx + stag;
            let col = i32(floor(sx));
            let cw = rem_i32(col, tx);
            let lx = sx - f32(col) - 0.5;
            let ly = gy - f32(row);
            let ed = 0.56 - sqrt(lx * lx + (ly - 0.35) * (ly - 0.35));
            if (ed > 0.0) {
                let h = hash2(cw, rw, P.dims.z);
                let hv = finish_tile_wgsl(u, v, ed, h, 0u);
                let sl = clamp(hv * (0.65 + 0.35 * (1.0 - clamp(ly * 0.5, 0.0, 1.0))), 0.0, 1.0);
                if (dr == 1 || bmask < 0.5) {
                    bh = sl;
                    bid = hash_f32(h);
                    bmask = smoothstep(0.0, 0.02, ed);
                }
            }
        }
        val = select(select(bh, bid, out_mode == 1u), bmask, out_mode == 2u);
    }
    out_s[gid.y * P.dims.x + gid.x] = val;
}

@compute @workgroup_size(16, 16)
fn op_weave(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let pat = P.dims.w;
    var period = 4u;
    if (pat == 0u) { period = 2u; } else if (pat == 2u) { period = 5u; }
    let nx = f32(((max(P.u_extra.x, period) + period - 1u) / period) * period);
    let ny = f32(((max(P.u_extra.y, period) + period - 1u) / period) * period);
    let gx = u * nx;
    let gy = v * ny;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);
    var warp_over = false;
    if (pat == 0u) { warp_over = ((ix + iy) & 1) == 0; }
    else if (pat == 1u) { warp_over = rem_i32(ix + iy, 4) < 2; }
    else if (pat == 2u) { warp_over = rem_i32(ix + iy * 2, 5) == 0; }
    else if (pat == 4u) { warp_over = rem_i32(ix + iy, 4) < 3; }
    else { warp_over = (((ix / 2) + (iy / 2)) & 1) == 0; }

    let tw = clamp(clamp(P.p0.x, 0.25, 0.98) * (1.0 - clamp(P.p0.w, 0.0, 0.4)), 0.2, 0.98);
    let hw = tw * 0.5;
    let wdx = abs(fx - 0.5) / hw;
    let wdy = abs(fy - 0.5) / hw;
    let wp = select(0.0, sqrt(max(1.0 - wdx * wdx, 0.0)), wdx < 1.0);
    let fp = select(0.0, sqrt(max(1.0 - wdy * wdy, 0.0)), wdy < 1.0);
    let arch = clamp(P.p0.y, 0.05, 1.0);
    let twist = clamp(P.p0.z, 0.0, 0.4);
    let pm = select(PI, PI * 0.5, pat == 1u || pat == 4u);
    let wa = 0.55 + 0.45 * arch * abs(sin((f32(ix + iy) + fy) * pm));
    let fa = 0.55 + 0.45 * arch * abs(sin((f32(ix + iy) + fx) * pm));
    let wf = 1.0 - twist * 0.5 * (1.0 - cos(fx * TAU * 8.0 + fy * TAU));
    let ff = 1.0 - twist * 0.5 * (1.0 - cos(fy * TAU * 8.0 + fx * TAU));
    let hw_v = wp * wa * wf * select(0.42, 1.0, warp_over);
    let hf_v = fp * fa * ff * select(1.0, 0.42, warp_over);
    out_s[gid.y * P.dims.x + gid.x] = clamp(max(hw_v, hf_v), 0.0, 1.0);
}

fn brush_axis_wgsl(a: f32, b: f32, sc: f32, len: f32, seed: u32) -> f32 {
    let f_perp = max(round(sc * 6.0), 8.0);
    let f_para = max(round(sc * 0.35 / len), 2.0);
    let n1 = torus_simplex(a, b, f_para, seed);
    let streak = torus_simplex(fract1(a * f_para), fract1(b * f_perp * 0.25), 4.0, seed + 131u);
    let bp = b * f_perp * 4.0;
    let idx = i32(floor(bp));
    let f = bp - f32(idx);
    let period = i32(round(f_perp * 4.0));
    let v0 = hash_f32(hash2(rem_i32(idx, period), 0, seed));
    let v1 = hash_f32(hash2(rem_i32(idx + 1, period), 0, seed));
    let fine = mix(v0, v1, f);
    let mp = 0.65 + 0.35 * abs(sin(b * TAU * 2.0 + n1 * TAU));
    return clamp(0.55 * fine + 0.35 * streak + 0.10 * mp, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_aniso_scratch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let mode = P.dims.w;
    let sc = max(P.p0.x, 4.0);
    let ang = P.p0.y;
    let dens = clamp(P.p0.z, 0.1, 2.0);
    let len = clamp(P.p0.w, 0.1, 1.0);
    let dep = clamp(P.p1.x, 0.05, 1.0);

    var raw = 0.5;
    if (mode == 0u) {
        let q = rem_i32(i32(round(fract1(ang / 180.0) * 4.0)), 4);
        if (q == 0) { raw = brush_axis_wgsl(u, v, sc, len, P.dims.z); }
        else if (q == 1) { raw = brush_axis_wgsl(fract1(u + v), fract1(u - v), sc, len, P.dims.z); }
        else if (q == 2) { raw = brush_axis_wgsl(v, u, sc, len, P.dims.z); }
        else { raw = brush_axis_wgsl(fract1(u - v), fract1(u + v), sc, len, P.dims.z); }
    } else if (mode == 2u) {
        raw = 0.5 * (brush_axis_wgsl(u, v, sc, len, P.dims.z) + brush_axis_wgsl(v, u, sc, len, P.dims.z + 4099u));
    } else {
        let dx = abs(u - 0.5);
        let dy = abs(v - 0.5);
        let r = sqrt(dx * dx + dy * dy);
        let rings = 0.5 + 0.5 * sin(r * sc * TAU * 3.0);
        let rvar = torus_simplex(u, v, sc * 0.5, P.dims.z);
        let groove = 0.5 + 0.5 * sin(r * sc * TAU * 6.0 + rvar * 2.0);
        let ew = smoothstep(0.32, 0.5, max(dx, dy));
        let se = 0.5 + 0.5 * (cos(u * TAU * 4.0) * cos(v * TAU * 4.0));
        raw = mix(rings * 0.55 + groove * 0.35 + rvar * 0.10, se, ew * 0.35);
    }
    let micro = torus_simplex(u, v, sc * 1.8, P.dims.z + 881u);
    let thr = clamp(1.0 - 0.12 * dens, 0.55, 0.96);
    let cut = select(1.0, clamp((1.0 - micro) * 3.0, 0.45, 1.0), micro > thr);
    out_s[gid.y * P.dims.x + gid.x] = clamp((0.5 + (raw - 0.5) * dep) * cut, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let sc = max(round(P.p0.x), 1.0);
    let uu = fract1(u * sc);
    let vv = fract1(v * sc);
    var res = 1.0 - abs(uu - 0.5) * 2.0;
    if (P.dims.w == 1u) { res = clamp(1.0 - length(vec2<f32>(uu - 0.5, vv - 0.5)) * 2.0, 0.0, 1.0); }
    else if (P.dims.w == 2u) { res = 1.0 - abs(vv - 0.5) * 2.0; }
    else if (P.dims.w == 3u) { res = 0.5 - 0.5 * cos(uu * TAU); }
    else if (P.dims.w == 4u) {
        let cx = i32(floor(u * sc * 2.0));
        let cy = i32(floor(v * sc * 2.0));
        res = select(0.0, 1.0, ((cx + cy) & 1) == 0);
    }
    out_s[gid.y * P.dims.x + gid.x] = res;
}

@compute @workgroup_size(16, 16)
fn op_shape(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let lx = fract1(u * f32(max(P.u_extra.x, 1u))) - 0.5;
    let ly = fract1(v * f32(max(P.u_extra.y, 1u))) - 0.5;
    let rad = P.p0.w * (PI / 180.0);
    let px = lx * cos(rad) - ly * sin(rad);
    let py = lx * sin(rad) + ly * cos(rad);
    let r = clamp(P.p0.x, 0.05, 0.49);
    let roundness = clamp(P.p0.y, 0.0, r * 0.9);
    let fo = clamp(P.p0.z, 0.005, 0.45);
    let kind = P.dims.w;
    var sd = sqrt(px * px + py * py) - r;
    if (kind == 1u) {
        let b = r - roundness;
        let q = abs(vec2<f32>(px, py)) - vec2<f32>(b, b);
        sd = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - roundness;
    } else if (kind == 2u) {
        let n = f32(clamp(P.u_extra.z, 3u, 12u));
        let an = PI / n;
        let ang = atan2(py, px);
        let a = ang - (floor((ang + PI) / (2.0 * an)) * 2.0 * an - PI + an);
        sd = sqrt(px * px + py * py) * cos(a) - r * cos(an);
    } else if (kind == 3u) {
        let n = f32(clamp(P.u_extra.z, 3u, 12u));
        sd = sqrt(px * px + py * py) - r * (0.65 + 0.35 * cos(atan2(py, px) * n));
    } else if (kind == 4u) {
        let h = r * 0.5;
        let qy = py - clamp(py, -h, h);
        sd = sqrt(px * px + qy * qy) - r * 0.45;
    } else if (kind == 5u) {
        out_s[gid.y * P.dims.x + gid.x] = clamp(1.0 - (px * px + py * py) / (r * r), 0.0, 1.0);
        return;
    } else if (kind == 6u) {
        let s = sqrt(abs(px)) + sqrt(abs(py));
        out_s[gid.y * P.dims.x + gid.x] = clamp(1.0 - (s * s) / (2.0 * r), 0.0, 1.0);
        return;
    }
    out_s[gid.y * P.dims.x + gid.x] = 1.0 - smoothstep(-fo * 0.25, fo, sd);
}

// ---------- Filters & Physical Erosion ----------

@compute @workgroup_size(16, 16)
fn op_dir_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let m = in_s1[idx] - 0.5;
    let rad = P.p0.y * (PI / 180.0);
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x) + cos(rad) * P.p0.x * m;
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y) + sin(rad) * P.p0.x * m;
    if (P.dims.w == 1u) {
        out_c[idx] = pack_rgba(c0_bilerp(u, v));
    } else {
        out_s[idx] = s0_bilerp(u, v);
    }
}

@compute @workgroup_size(16, 16)
fn op_slope_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let w_f = f32(P.dims.x);
    let h_f = f32(P.dims.y);
    let inv_w = 1.0 / w_f;
    let inv_h = 1.0 / h_f;
    let steps = clamp(P.u_extra.x, 2u, 32u);
    let step_scale = (P.p0.x / f32(steps)) * 10.0;
    let mode = P.dims.w;
    var cur_u = (f32(gid.x) + 0.5) * inv_w;
    var cur_v = (f32(gid.y) + 0.5) * inv_h;
    var acc = in_s0[gid.y * P.dims.x + gid.x];

    for (var s = 0u; s < steps; s = s + 1u) {
        let sx = i32(floor(fract1(cur_u) * w_f));
        let sy = i32(floor(fract1(cur_v) * h_f));
        let gx = s1_wrap(sx + 1, sy) - s1_wrap(sx - 1, sy);
        let gy = s1_wrap(sx, sy + 1) - s1_wrap(sx, sy - 1);
        cur_u += gx * step_scale;
        cur_v += gy * step_scale;
        let sv = s0_bilerp(cur_u, cur_v);
        if (mode == 0u) { acc = min(acc, sv); }
        else if (mode == 1u) { acc = max(acc, sv); }
        else { acc += sv; }
    }
    if (mode == 2u) { acc /= f32(steps + 1u); }
    out_s[gid.y * P.dims.x + gid.x] = clamp(acc, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_histogram_scan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let pos = clamp(P.p0.x, 0.0, 1.0);
    let con = clamp(P.p0.y, 0.0, 0.999);
    let hw = max(1.0 - con, 0.001) * 0.5;
    var v = clamp((in_s0[idx] - (pos - hw)) / max(2.0 * hw, 1e-5), 0.0, 1.0);
    if (P.dims.w != 0u) { v = 1.0 - v; }
    out_s[idx] = v;
}

@compute @workgroup_size(16, 16)
fn op_histogram_range(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let r = clamp(P.p0.x, 0.0, 1.0);
    let p = clamp(P.p0.y, 0.0, 1.0);
    let lo = clamp(p - r * 0.5, 0.0, 1.0);
    let hi = clamp(p + r * 0.5, 0.0, 1.0);
    out_s[idx] = clamp(mix(lo, hi, clamp(in_s0[idx], 0.0, 1.0)), 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_levels(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let t = clamp((in_s0[idx] - P.p0.x) / max(P.p0.y - P.p0.x, 1e-5), 0.0, 1.0);
    let g = pow(t, 1.0 / clamp(P.p0.z, 0.05, 10.0));
    out_s[idx] = clamp(mix(P.p0.w, P.p1.x, g), 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_curve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let x = clamp(in_s0[idx], 0.0, 1.0);
    let n = clamp(P.u_extra.w, 2u, 16u);
    var seg = 0u;
    for (var i = 0u; i < n - 1u; i = i + 1u) {
        if (P.stops[i + 1u].x >= x) { seg = i; break; }
        seg = i;
    }
    let x0 = P.stops[seg].x; let y0 = P.stops[seg].y;
    let x1 = P.stops[seg + 1u].x; let y1 = P.stops[seg + 1u].y;
    let h = max(x1 - x0, 1e-6);
    let t = clamp((x - x0) / h, 0.0, 1.0);
    let t2 = t * t; let t3 = t2 * t;
    let m0 = select((y1 - P.stops[seg - 1u].y) / max(x1 - P.stops[seg - 1u].x, 1e-6), (y1 - y0) / h, seg == 0u);
    let m1 = select((P.stops[seg + 2u].y - y0) / max(P.stops[seg + 2u].x - x0, 1e-6), (y1 - y0) / h, seg + 2u >= n);
    let v = (2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (t3 - 2.0 * t2 + t) * h * m0 + (-2.0 * t3 + 3.0 * t2) * y1 + (t3 - t2) * h * m1;
    out_s[idx] = clamp(v, 0.0, 1.0);
}

// ---------- Periodic Jump Flooding Algorithm (JFA) for exact 2D Euclidean Bevel ----------

@compute @workgroup_size(16, 16)
fn op_jfa_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    if (in_s0[idx] <= 0.5) {
        out_c[idx] = vec2<u32>(gid.x, gid.y);
    } else {
        out_c[idx] = vec2<u32>(0xffffffffu, 0xffffffffu);
    }
}

@compute @workgroup_size(16, 16)
fn op_jfa_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let step_i = i32(P.u_extra.x);
    let w = i32(P.dims.x);
    let h = i32(P.dims.y);
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    var best = vec2<u32>(0xffffffffu, 0xffffffffu);
    var best_d2 = 1e30;

    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let s = in_c0[idx_wrap(xi + ox * step_i, yi + oy * step_i)];
            if (s.x != 0xffffffffu) {
                var dx = abs(f32(xi) - f32(s.x));
                var dy = abs(f32(yi) - f32(s.y));
                dx = min(dx, f32(w) - dx);
                dy = min(dy, f32(h) - dy);
                let d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = s;
                }
            }
        }
    }
    out_c[gid.y * P.dims.x + gid.x] = best;
}

@compute @workgroup_size(16, 16)
fn op_jfa_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let s = in_c0[idx];
    let max_d = max(clamp(P.p0.x, 0.002, 0.25) * f32(max(P.dims.x, P.dims.y)), 1.0);
    var t = 1.0;
    if (s.x != 0xffffffffu) {
        var dx = abs(f32(gid.x) - f32(s.x));
        var dy = abs(f32(gid.y) - f32(s.y));
        dx = min(dx, f32(P.dims.x) - dx);
        dy = min(dy, f32(P.dims.y) - dy);
        t = clamp(sqrt(dx * dx + dy * dy) / max_d, 0.0, 1.0);
    }
    var outv = t;
    if (P.dims.w == 1u) { outv = sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0)); }
    else if (P.dims.w == 2u) { outv = floor(t * 4.0) / 4.0; }
    out_s[idx] = outv;
}

// ---------- Separable Periodic Gaussian Blur ----------

@compute @workgroup_size(16, 16)
fn op_blur_sep(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let sigma = max(clamp(P.p0.x, 0.0005, 0.1) * f32(max(P.dims.x, P.dims.y)), 0.5);
    let r_full = min(i32(ceil(sigma * 2.5)), 24);
    let stride = select(1, 2, r_full > 12);
    let r = r_full / stride;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let horiz = P.dims.w == 0u;
    var acc = 0.0;
    var wsum = 0.0;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    for (var k = -r; k <= r; k = k + 1) {
        let off = k * stride;
        let wt = exp(-f32(off * off) * inv_2s2);
        let sx = select(xi, xi + off, horiz);
        let sy = select(yi + off, yi, horiz);
        acc += s0_wrap(sx, sy) * wt;
        wsum += wt;
    }
    out_s[gid.y * P.dims.x + gid.x] = acc / max(wsum, 1e-6);
}

// ---------- PBR Derivations: Normal, HBAO, Curvature, Weathering ----------

@compute @workgroup_size(16, 16)
fn op_height_to_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let tl = s0_wrap(xi - 1, yi - 1); let t = s0_wrap(xi, yi - 1); let tr = s0_wrap(xi + 1, yi - 1);
    let l  = s0_wrap(xi - 1, yi);                                  let r  = s0_wrap(xi + 1, yi);
    let bl = s0_wrap(xi - 1, yi + 1); let b = s0_wrap(xi, yi + 1); let br = s0_wrap(xi + 1, yi + 1);
    var dx = (tr + 2.0 * r + br - tl - 2.0 * l - bl) * 0.25;
    var dy = (bl + 2.0 * b + br - tl - 2.0 * t - tr) * 0.25;
    if (P.dims.w == 1u) {
        dx = (3.0 * tr + 10.0 * r + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (1.0 / 16.0);
        dy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * t - 3.0 * tr) * (1.0 / 16.0);
    }
    let res_scale = max(sqrt(f32(max(P.dims.x, P.dims.y)) / 1024.0), 0.5);
    let st = clamp(P.p0.x, 0.01, 40.0) * res_scale;
    let y_sign = P.p0.y; // +1.0 OpenGL, -1.0 DirectX
    let n = normalize(vec3<f32>(-dx * st, dy * st * y_sign, 1.0));
    out_c[gid.y * P.dims.x + gid.x] = pack_rgba(vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0));
}

@compute @workgroup_size(16, 16)
fn op_height_to_ao(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let h0 = in_s0[idx];
    let dirs = clamp(P.u_extra.x, 4u, 24u);
    let steps = clamp(P.u_extra.y, 3u, 16u);
    let rad_px = max(clamp(P.p0.x, 0.004, 0.15) * f32(max(P.dims.x, P.dims.y)), 2.0);
    let str_k = clamp(P.p0.y, 0.1, 4.0);
    let bias = clamp(P.p0.z, 0.0, 0.25);
    let h_scale = rad_px * 0.28;

    var occ_sum = 0.0;
    for (var d = 0u; d < dirs; d = d + 1u) {
        let ang = (f32(d) / f32(dirs)) * TAU;
        let dx = cos(ang);
        let dy = sin(ang);
        var max_sin = 0.0;
        for (var s = 1u; s <= steps; s = s + 1u) {
            let tf = f32(s) / f32(steps);
            let r = max(tf * tf * rad_px, 1.0);
            let sx = i32(round(f32(gid.x) + dx * r));
            let sy = i32(round(f32(gid.y) + dy * r));
            let dh = (s0_wrap(sx, sy) - h0) * h_scale - bias;
            if (dh > 0.0) {
                let se = (dh / sqrt(dh * dh + r * r)) * (1.0 - clamp(r / (rad_px * 1.15), 0.0, 1.0) * 0.45);
                max_sin = max(max_sin, se);
            }
        }
        occ_sum += max_sin;
    }
    out_s[idx] = clamp(1.0 - (occ_sum / f32(dirs)) * str_k, 0.08, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_curvature(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let r1 = max(i32(round(clamp(P.p0.x, 0.001, 0.08) * f32(max(P.dims.x, P.dims.y)))), 1);
    let r2 = max(r1 * 2, 2);
    let gain = clamp(P.p0.y, 0.1, 10.0) * 3.0;
    let c = s0_wrap(xi, yi);
    let avg1 = 0.25 * (s0_wrap(xi - r1, yi) + s0_wrap(xi + r1, yi) + s0_wrap(xi, yi - r1) + s0_wrap(xi, yi + r1));
    let avg2 = 0.25 * (s0_wrap(xi - r2, yi - r2) + s0_wrap(xi + r2, yi - r2) + s0_wrap(xi - r2, yi + r2) + s0_wrap(xi + r2, yi + r2));
    let lap = ((c - avg1) * 0.65 + (c - avg2) * 0.35) * gain;
    var res = clamp(0.5 + lap, 0.0, 1.0);
    if (P.dims.w == 1u) { res = clamp(lap * 1.8, 0.0, 1.0); }
    else if (P.dims.w == 2u) { res = clamp(-lap * 1.8, 0.0, 1.0); }
    out_s[gid.y * P.dims.x + gid.x] = res;
}

@compute @workgroup_size(16, 16)
fn op_weathering(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let hv = in_s0[idx];
    let aov = in_s1[idx];
    let cv = in_s2[idx];
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let amt = clamp(P.p0.x, 0.0, 1.0);
    var res = 0.0;
    if (P.dims.w == 0u) {
        let n = eval_fbm_wgsl(u, v, 1u, 9.0, 4u, 2.0, 0.55, 0.06, P.dims.z);
        let score = ((1.0 - aov) * 0.55 + (1.0 - hv) * 0.45) * 0.72 + n * 0.42 - max(cv - 0.5, 0.0) * 0.35;
        res = clamp((score - (1.05 - amt * 0.85)) * 6.0, 0.0, 1.0);
    } else if (P.dims.w == 1u) {
        let au = u * TAU;
        let av = v * TAU;
        let ru = 12.0 / TAU;
        let rv = 3.0 / TAU;
        let s1 = simplex_4d(cos(au) * ru, sin(au) * ru, cos(av) * rv, sin(av) * rv, P.dims.z);
        let s2 = simplex_4d(cos(au) * ru * 2.0, sin(au) * ru * 2.0, cos(av) * rv * 2.0, sin(av) * rv * 2.0, P.dims.z + 1013u);
        let streak = s1 * 0.65 + s2 * 0.35;
        let rust_patch = eval_fbm_wgsl(u, v, 1u, 5.0, 4u, 2.0, 0.5, 0.0, P.dims.z + 37u);
        let cavity = max(0.5 - cv, 0.0) * 1.4 + (1.0 - aov) * 0.75;
        res = clamp((cavity * 0.65 + streak * 0.35 + rust_patch * 0.35 - (1.08 - amt * 0.90)) * 5.0, 0.0, 1.0);
    } else if (P.dims.w == 2u) {
        res = clamp((amt * 0.65 - hv) * 18.0, 0.0, 1.0);
    } else {
        let n = eval_fbm_wgsl(u, v, 1u, 11.0, 3u, 2.0, 0.5, 0.0, P.dims.z);
        res = clamp(((1.0 - aov) * 0.6 + (1.0 - hv) * 0.4 + n * 0.25 - (1.0 - amt * 0.75)) * 4.0, 0.0, 1.0);
    }
    out_s[idx] = res;
}

// ---------- Blend, Color Ramp, Transform, Math, Audit Fixes ----------

fn blend_ch(va: f32, vb: f32, m: u32) -> f32 {
    switch (m) {
        case 1u: { return clamp(va + vb, 0.0, 1.0); }
        case 2u: { return clamp(va - vb, 0.0, 1.0); }
        case 3u: { return clamp(va * vb, 0.0, 1.0); }
        case 4u: { return clamp(1.0 - (1.0 - va) * (1.0 - vb), 0.0, 1.0); }
        case 5u: { return clamp(select(1.0 - 2.0 * (1.0 - va) * (1.0 - vb), 2.0 * va * vb, va < 0.5), 0.0, 1.0); }
        case 6u: { return min(va, vb); }
        case 7u: { return max(va, vb); }
        case 8u: { return clamp((1.0 - 2.0 * vb) * va * va + 2.0 * vb * va, 0.0, 1.0); }
        default: { return vb; }
    }
}

@compute @workgroup_size(16, 16)
fn op_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let mode = P.dims.w;
    let is_color = P.u_extra.x != 0u;
    let has_mask = P.u_extra.y != 0u;
    let a_is_col = (P.u_extra.z & 1u) != 0u;
    let b_is_col = (P.u_extra.z & 2u) != 0u;
    let op = clamp(P.p0.x, 0.0, 1.0);
    let c_sharp = clamp(P.p0.y, 0.05, 1.0);
    let mv = select(1.0, in_s2[idx], has_mask);

    if (is_color) {
        let pa = select(vec4<f32>(vec3<f32>(in_s0[idx]), 1.0), unpack_rgba(in_c0[idx]), a_is_col);
        let pb = select(vec4<f32>(vec3<f32>(in_s1[idx]), 1.0), unpack_rgba(in_c1[idx]), b_is_col);
        var t = mv * op;
        if (mode == 9u) {
            let ha = dot(pa.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
            let hb = dot(pb.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
            let hm = select(0.5, mv, has_mask);
            t = clamp(((hb + hm) - (ha + (1.0 - hm))) / c_sharp * 0.5 + 0.5, 0.0, 1.0) * op;
        }
        let blended_rgb = select(vec3<f32>(blend_ch(pa.x, pb.x, mode), blend_ch(pa.y, pb.y, mode), blend_ch(pa.z, pb.z, mode)), pb.xyz, mode == 9u);
        out_c[idx] = pack_rgba(vec4<f32>(mix(pa.xyz, blended_rgb, t), 1.0));
    } else {
        let va = in_s0[idx];
        let vb = in_s1[idx];
        if (mode == 9u) {
            let hm = select(0.5, mv, has_mask);
            let t = clamp(((vb + hm) - (va + (1.0 - hm))) / c_sharp * 0.5 + 0.5, 0.0, 1.0) * op;
            out_s[idx] = mix(va, vb, t);
        } else {
            out_s[idx] = mix(va, blend_ch(va, vb, mode), mv * op);
        }
    }
}

@compute @workgroup_size(16, 16)
fn op_color_ramp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let t = clamp(in_s0[idx], 0.0, 1.0);
    let n = clamp(P.u_extra.w, 1u, 16u);
    var rgb = P.stops[0u].xyz;
    if (t >= P.stops[n - 1u].w) {
        rgb = P.stops[n - 1u].xyz;
    } else if (t > P.stops[0u].w) {
        for (var i = 0u; i < n - 1u; i = i + 1u) {
            let p0 = P.stops[i].w;
            let p1 = P.stops[i + 1u].w;
            if (t >= p0 && t <= p1) {
                let f = clamp((t - p0) / max(p1 - p0, 1e-6), 0.0, 1.0);
                rgb = mix(P.stops[i].xyz, P.stops[i + 1u].xyz, f);
                break;
            }
        }
    }
    out_c[idx] = pack_rgba(vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

@compute @workgroup_size(16, 16)
fn op_transform(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u0 = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v0 = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let r90 = P.u_extra.x & 3u;
    var ru = u0; var rv = v0;
    if (r90 == 1u) { ru = 1.0 - v0; rv = u0; }
    else if (r90 == 2u) { ru = 1.0 - u0; rv = 1.0 - v0; }
    else if (r90 == 3u) { ru = v0; rv = 1.0 - u0; }
    let u = fract1(ru * max(round(P.p0.z), 1.0) + P.p0.x);
    let v = fract1(rv * max(round(P.p0.w), 1.0) + P.p0.y);
    if (P.dims.w == 1u) { out_c[idx] = pack_rgba(c0_bilerp(u, v)); }
    else { out_s[idx] = s0_bilerp(u, v); }
}

@compute @workgroup_size(16, 16)
fn op_invert(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    if (P.dims.w == 1u) {
        let c = unpack_rgba(in_c0[idx]);
        out_c[idx] = pack_rgba(vec4<f32>(vec3<f32>(1.0) - c.xyz, c.w));
    } else {
        out_s[idx] = clamp(1.0 - in_s0[idx], 0.0, 1.0);
    }
}

@compute @workgroup_size(16, 16)
fn op_math(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let va = in_s0[idx];
    let vb = select(P.p0.x, in_s1[idx], P.u_extra.x != 0u);
    var res = va;
    switch (P.dims.w) {
        case 0u: { res = va + vb; }
        case 1u: { res = va - vb; }
        case 2u: { res = va * vb; }
        case 3u: { res = va / max(vb, 1e-5); }
        case 4u: { res = pow(max(va, 0.0), vb); }
        case 5u: { res = min(va, vb); }
        case 6u: { res = max(va, vb); }
        case 7u: { res = abs(va - 0.5) * 2.0; }
        case 8u: { res = clamp(va, P.p0.y, P.p0.z); }
        case 9u: { res = smoothstep(P.p0.y, P.p0.z, va); }
        default: { res = va; }
    }
    out_s[idx] = clamp(res, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_pbr_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let p = unpack_rgba(in_c0[idx]);
    let m = select(0.0, in_s0[idx], P.u_extra.x != 0u);
    let lo = select(max(P.p0.x, 0.025), max(0.50, P.p0.x), m >= 0.5);
    let hi = select(min(P.p0.y, 0.86), min(0.98, max(P.p0.y, 0.98)), m >= 0.5);
    let luma = max(dot(p.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-6);
    var rgb = p.xyz;
    if (luma < lo) {
        rgb = select(clamp(p.xyz * (lo / luma), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(lo), luma < 0.002);
    } else if (luma > hi) {
        rgb = p.xyz * (hi / luma);
    }
    out_c[idx] = pack_rgba(vec4<f32>(rgb, 1.0));
}

@compute @workgroup_size(16, 16)
fn op_normal_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let p = unpack_rgba(in_c0[idx]);
    let nx = p.x * 2.0 - 1.0;
    let ny = p.y * 2.0 - 1.0;
    let nz = max(p.z * 2.0 - 1.0, clamp(P.p0.x, 0.1, 0.95));
    let n = normalize(vec3<f32>(nx, ny, nz));
    out_c[idx] = pack_rgba(vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0));
}

@compute @workgroup_size(16, 16)
fn op_seam_fix(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let w = P.dims.x;
    let h = P.dims.y;
    let bx = clamp(u32(round(f32(w) * clamp(P.p0.x, 0.01, 0.25))), 2u, w / 4u);
    let by = clamp(u32(round(f32(h) * clamp(P.p0.x, 0.01, 0.25))), 2u, h / 4u);
    let dx = min(gid.x, w - 1u - gid.x);
    let dy = min(gid.y, h - 1u - gid.y);
    let tx = select(1.0, 0.5 * (1.0 - cos(f32(dx) / f32(bx) * PI)), dx < bx);
    let ty = select(1.0, 0.5 * (1.0 - cos(f32(dy) / f32(by) * PI)), dy < by);
    let ox = w - 1u - gid.x;
    let oy = h - 1u - gid.y;
    if (P.dims.w == 1u) {
        let a = unpack_rgba(in_c0[idx]);
        let b = unpack_rgba(in_c0[gid.y * w + ox]);
        let mx = mix(0.5 * (a + b), a, tx);
        let c = unpack_rgba(in_c0[oy * w + gid.x]);
        let d = unpack_rgba(in_c0[oy * w + ox]);
        let m2 = mix(0.5 * (c + d), c, tx);
        out_c[idx] = pack_rgba(mix(0.5 * (mx + m2), mx, ty));
    } else {
        let a = in_s0[idx];
        let b = in_s0[gid.y * w + ox];
        let mx = mix(0.5 * (a + b), a, tx);
        let c = in_s0[oy * w + gid.x];
        let d = in_s0[oy * w + ox];
        let m2 = mix(0.5 * (c + d), c, tx);
        out_s[idx] = mix(0.5 * (mx + m2), mx, ty);
    }
}

@compute @workgroup_size(16, 16)
fn op_scalar_to_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let v = in_s0[idx];
    out_c[idx] = pack_rgba(vec4<f32>(v, v, v, 1.0));
}

@compute @workgroup_size(16, 16)
fn op_color_to_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let c = unpack_rgba(in_c0[idx]);
    out_s[idx] = dot(c.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Pack roughness(R), metallic(G), ao(B), height(A) into one compact vec2<u32> f16 buffer for fast 4K readback!
@compute @workgroup_size(16, 16)
fn op_pack_rmah(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    // in_s0 = roughness, in_s1 = metallic, in_s2 = ao
    out_c[idx] = pack_rgba(vec4<f32>(in_s0[idx], in_s1[idx], in_s2[idx], 1.0));
}

// ---------- Substance Splatter (Periodic Multi-Instance Tile/Decal Splatter) ----------

@compute @workgroup_size(16, 16)
fn op_splatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let pat = P.dims.w;
    let n = i32(clamp(P.u_extra.x, 2u, 32u));
    let num_layers = clamp(P.u_extra.y, 1u, 4u);
    let blend_m = P.u_extra.z;
    let base_scale = clamp(P.p0.x, 0.05, 1.1);
    let sc_var = clamp(P.p0.y, 0.0, 0.9);
    let rot_var = clamp(P.p0.z, 0.0, 1.0);
    let lum_var = clamp(P.p0.w, 0.0, 0.9);
    let jit = clamp(P.p1.x, 0.0, 1.0) * 0.9;
    let dens = clamp(P.p1.y, 0.05, 1.0);
    let soft = clamp(P.p1.z, 0.01, 0.8);

    var acc = 0.0;
    var best_depth = -1.0;
    var best_val = 0.0;

    for (var lay = 0u; lay < num_layers; lay = lay + 1u) {
        let lay_seed = P.dims.z + lay * 7919u;
        let off_u = hash_f32(hash_u32(lay_seed ^ 0x243f6a88u));
        let off_v = hash_f32(hash_u32(lay_seed ^ 0x85a308d3u));
        let gu = fract1(fract1(u) + off_u) * f32(n);
        let gv = fract1(fract1(v) + off_v) * f32(n);
        let cx = i32(floor(gu));
        let cy = i32(floor(gv));
        let fx = gu - f32(cx);
        let fy = gv - f32(cy);

        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                let nx = rem_i32(cx + ox, n);
                let ny = rem_i32(cy + oy, n);
                let h0 = hash2(nx, ny, lay_seed);
                if (hash_f32(h0) > dens) { continue; }
                let h1 = hash_u32(h0 + 0x9e3779b9u);
                let h2 = hash_u32(h1 + 0x85ebca6bu);
                let h3 = hash_u32(h2 + 0xc2b2ae35u);
                let h4 = hash_u32(h3 + 0x27d4eb2fu);

                let jx = 0.5 + (hash_f32(h1) - 0.5) * jit;
                let jy = 0.5 + (hash_f32(h2) - 0.5) * jit;
                let dx = fx - (f32(ox) + jx);
                let dy = fy - (f32(oy) + jy);
                let sc = max(base_scale * (1.0 - sc_var * hash_f32(h3)), 0.02);
                let bound = sc * 1.65;
                if (dx * dx + dy * dy > bound * bound) { continue; }

                let ang = hash_f32(h4) * TAU * rot_var;
                let ca = cos(ang);
                let sa = sin(ang);
                let inv_sc = 1.0 / sc;
                let lx = (dx * ca + dy * sa) * inv_sc;
                let ly = (-dx * sa + dy * ca) * inv_sc;

                var sd = sqrt(lx * lx + ly * ly) - 1.0;
                if (pat == 1u) {
                    // Chip: anisotropic randomly-faceted 4..6-sided polygon flake
                    let ex = lx * (0.75 + 0.55 * hash_f32(h1));
                    let ey = ly * (0.75 + 0.55 * hash_f32(h2));
                    let sides = f32(4u + (h3 % 3u));
                    let an = PI / sides;
                    let a = atan2(ey, ex);
                    let da = a - (floor((a + PI) / (2.0 * an)) * 2.0 * an - PI + an);
                    sd = sqrt(ex * ex + ey * ey) * cos(da) - 0.78 * cos(an);
                } else if (pat == 2u) {
                    // Flake
                    let ex = lx * 0.55;
                    let ey = ly * 1.85;
                    sd = sqrt(ex * ex + ey * ey) - 0.95;
                } else if (pat == 3u) {
                    // Circle
                    sd = sqrt(lx * lx + ly * ly) - 1.0;
                } else if (pat == 4u) {
                    // Square
                    sd = max(abs(lx), abs(ly)) - 0.85;
                } else if (pat == 5u) {
                    // Diamond
                    sd = (abs(lx) + abs(ly)) - 1.0;
                } else {
                    // Splat (default 0)
                    let a = atan2(ly, lx);
                    let ph1 = hash_f32(h1) * TAU;
                    let ph2 = hash_f32(h2) * TAU;
                    let ph3 = hash_f32(h4) * TAU;
                    let r_mod = 0.76 + 0.22 * cos(a * 3.0 + ph1) + 0.16 * sin(a * 5.0 + ph2) + 0.10 * cos(a * 7.0 + ph3);
                    sd = sqrt(lx * lx + ly * ly) - r_mod;
                }

                let m_val = 1.0 - smoothstep(-soft, soft, sd);
                if (m_val <= 1e-4) { continue; }
                let lum = 1.0 - lum_var * hash_f32(hash_u32(h4 ^ 0x517cc1b7u));
                let val = clamp(m_val * lum, 0.0, 1.0);

                if (blend_m == 1u) {
                    acc = min(acc + val, 1.0);
                } else if (blend_m == 2u) {
                    let depth = hash_f32(hash_u32(h0 ^ 0x1b873593u)) + f32(lay) * 0.25;
                    if (depth > best_depth && m_val > 0.08) {
                        best_depth = depth;
                        best_val = val;
                    }
                } else {
                    acc = max(acc, val);
                }
            }
        }
    }

    out_s[gid.y * P.dims.x + gid.x] = select(acc, best_val, blend_m == 2u);
}

// ---------- Substance Edge Detect (Sobel / Laplacian / Morphological Outline) ----------

@compute @workgroup_size(16, 16)
fn op_edge_detect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let r = max(i32(round(clamp(P.p0.x, 0.001, 0.05) * f32(max(P.dims.x, P.dims.y)))), 1);
    let gain = clamp(P.p0.y, 0.1, 20.0);
    let rnd = clamp(P.p0.z, 0.0, 1.0);
    let gamma_v = 0.35 + rnd * 1.3;

    let tl = s0_wrap(xi - r, yi - r); let t = s0_wrap(xi, yi - r); let tr = s0_wrap(xi + r, yi - r);
    let l  = s0_wrap(xi - r, yi);     let c = s0_wrap(xi, yi);     let ri = s0_wrap(xi + r, yi);
    let bl = s0_wrap(xi - r, yi + r); let b = s0_wrap(xi, yi + r); let br = s0_wrap(xi + r, yi + r);

    var raw_e = 0.0;
    if (P.dims.w == 1u) {
        let avg = (tl + t + tr + l + ri + bl + b + br) * 0.125;
        raw_e = abs(c - avg) * 2.4 * gain;
    } else if (P.dims.w == 2u) {
        let hi_v = max(max(max(tl, t), max(tr, l)), max(max(c, ri), max(max(bl, b), br)));
        let lo_v = min(min(min(tl, t), min(tr, l)), min(min(c, ri), min(min(bl, b), br)));
        raw_e = (hi_v - lo_v) * gain;
    } else {
        let gx = (tr + 2.0 * ri + br - tl - 2.0 * l - bl) * 0.25;
        let gy = (bl + 2.0 * b + br - tl - 2.0 * t - tr) * 0.25;
        raw_e = sqrt(gx * gx + gy * gy) * gain;
    }
    out_s[gid.y * P.dims.x + gid.x] = clamp(pow(clamp(raw_e, 0.0, 1.0), gamma_v), 0.0, 1.0);
}

// ---------- Multi-Directional Horizon Bent Normal Baker ----------

@compute @workgroup_size(16, 16)
fn op_height_to_bent_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let h0 = in_s0[idx];
    let dirs = clamp(P.u_extra.x, 4u, 24u);
    let steps = clamp(P.u_extra.y, 3u, 16u);
    let rad_px = max(clamp(P.p0.x, 0.004, 0.15) * f32(max(P.dims.x, P.dims.y)), 2.0);
    let str_k = clamp(P.p0.y, 0.1, 4.0);
    let bias = clamp(P.p0.z, 0.0, 0.25);
    let y_sign = P.p0.w; // +1.0 OpenGL, -1.0 DirectX
    let h_scale = rad_px * 0.28;

    var bx = 0.0;
    var by = 0.0;
    var bz = 0.0;
    for (var d = 0u; d < dirs; d = d + 1u) {
        let ang = (f32(d) / f32(dirs)) * TAU;
        let dx = cos(ang);
        let dy = sin(ang);
        var max_sin = 0.0;
        for (var s = 1u; s <= steps; s = s + 1u) {
            let tf = f32(s) / f32(steps);
            let r = max(tf * tf * rad_px, 1.0);
            let sx = i32(round(f32(gid.x) + dx * r));
            let sy = i32(round(f32(gid.y) + dy * r));
            let dh = (s0_wrap(sx, sy) - h0) * h_scale - bias;
            if (dh > 0.0) {
                let se = min((dh / sqrt(dh * dh + r * r)) * (1.0 - clamp(r / (rad_px * 1.15), 0.0, 1.0) * 0.45), 0.99);
                max_sin = max(max_sin, se);
            }
        }
        let alpha = asin(max_sin);
        let phi_mid = 0.5 * (alpha + PI * 0.5);
        let w_open = max(1.0 - max_sin, 0.02);
        let c_phi = cos(phi_mid);
        let s_phi = sin(phi_mid);
        bx += dx * c_phi * w_open * str_k;
        by += dy * c_phi * w_open * str_k;
        bz += s_phi * w_open;
    }

    let n = normalize(vec3<f32>(bx, -by * y_sign, max(bz, 0.15 * f32(dirs))));
    out_c[idx] = pack_rgba(vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0));
}

// ---------- Substance Multi-Directional Warp (avg / min / max / chain) ----------

@compute @workgroup_size(16, 16)
fn op_multi_dir_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u0 = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v0 = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let is_col = P.dims.w == 1u;
    let dirs = clamp(P.u_extra.x, 2u, 8u);
    let mode_m = P.u_extra.y;
    let inten = P.p0.x;
    let base_rad = P.p0.y * (PI / 180.0);

    if (mode_m == 3u) {
        var cu = u0;
        var cv = v0;
        let step_k = 1.0 / f32(dirs);
        for (var k = 0u; k < dirs; k = k + 1u) {
            let a = base_rad + (f32(k) / f32(dirs)) * TAU;
            let m_w = s1_bilerp(cu, cv) - 0.5;
            cu += cos(a) * inten * m_w * step_k;
            cv += sin(a) * inten * m_w * step_k;
        }
        if (is_col) {
            out_c[idx] = pack_rgba(c0_bilerp(cu, cv));
        } else {
            out_s[idx] = clamp(s0_bilerp(cu, cv), 0.0, 1.0);
        }
        return;
    }

    let m = in_s1[idx] - 0.5;
    if (is_col) {
        var acc = vec3<f32>(0.0);
        if (mode_m == 1u) { acc = vec3<f32>(1e9); }
        else if (mode_m == 2u) { acc = vec3<f32>(-1e9); }
        for (var k = 0u; k < dirs; k = k + 1u) {
            let a = base_rad + (f32(k) / f32(dirs)) * TAU;
            let cv = c0_bilerp(u0 + cos(a) * inten * m, v0 + sin(a) * inten * m).xyz;
            if (mode_m == 1u) { acc = min(acc, cv); }
            else if (mode_m == 2u) { acc = max(acc, cv); }
            else { acc += cv; }
        }
        if (mode_m == 0u) { acc /= f32(dirs); }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        var acc_s = 0.0;
        if (mode_m == 1u) { acc_s = 1e9; }
        else if (mode_m == 2u) { acc_s = -1e9; }
        for (var k = 0u; k < dirs; k = k + 1u) {
            let a = base_rad + (f32(k) / f32(dirs)) * TAU;
            let sv = s0_bilerp(u0 + cos(a) * inten * m, v0 + sin(a) * inten * m);
            if (mode_m == 1u) { acc_s = min(acc_s, sv); }
            else if (mode_m == 2u) { acc_s = max(acc_s, sv); }
            else { acc_s += sv; }
        }
        if (mode_m == 0u) { acc_s /= f32(dirs); }
        out_s[idx] = clamp(acc_s, 0.0, 1.0);
    }
}

// ---------- Deliot & Heitz (2019) Hex-Tile Stochastic Seamless Tiling ----------

fn div_euclid_i32(a: i32, m: i32) -> i32 {
    let r = rem_i32(a, m);
    return (a - r) / m;
}

@compute @workgroup_size(16, 16)
fn op_stochastic_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let is_col = P.dims.w == 1u;
    let px = max(i32(P.u_extra.x), 2);
    let py = max(i32(P.u_extra.y), 2);
    let rj = P.p0.x;
    let p_exp = P.p0.y;
    let margin = P.p0.z;
    let span = P.p0.w;
    let seed = P.dims.z;

    let sx = fract1(u) * f32(px);
    let sy = fract1(v) * f32(py);
    let tx = sx - 0.5 * sy;
    let ty = sy;
    let ix = i32(floor(tx));
    let iy = i32(floor(ty));
    let fx = tx - f32(ix);
    let fy = ty - f32(iy);

    var vx0 = ix; var vy0 = iy;
    var vx1 = ix + 1; var vy1 = iy;
    var vx2 = ix; var vy2 = iy + 1;
    var rw0 = 1.0 - fx - fy;
    var rw1 = fx;
    var rw2 = fy;
    if (fx + fy > 1.0) {
        vx0 = ix + 1; vy0 = iy + 1;
        rw0 = fx + fy - 1.0;
        rw1 = 1.0 - fy;
        rw2 = 1.0 - fx;
    }

    let w0r = pow(max(rw0, 0.0), p_exp);
    let w1r = pow(max(rw1, 0.0), p_exp);
    let w2r = pow(max(rw2, 0.0), p_exp);
    let wsum = max(w0r + w1r + w2r, 1e-6);
    let w0 = w0r / wsum;
    let w1 = w1r / wsum;
    let w2 = w2r / wsum;
    let norm = max(sqrt(w0 * w0 + w1 * w1 + w2 * w2), 1e-5);

    var uvs = array<vec2<f32>, 3>();
    let vs = array<vec2<i32>, 3>(vec2<i32>(vx0, vy0), vec2<i32>(vx1, vy1), vec2<i32>(vx2, vy2));
    for (var k = 0; k < 3; k = k + 1) {
        let vx = vs[k].x;
        let vy = vs[k].y;
        let q = div_euclid_i32(vy, py);
        let jw = rem_i32(vy, py);
        let iw = rem_i32(vx + q * (py / 2), px);
        let h = hash2(iw, jw, seed);
        let h2 = hash_u32(h + 0x9e3779b9u);
        let h3 = hash_u32(h2 + 0x85ebca6bu);

        let ou = margin + hash_f32(h) * span;
        let ov = margin + hash_f32(h2) * span;
        let ang = (hash_f32(h3) - 0.5) * TAU * rj;
        let sa = sin(ang);
        let ca = cos(ang);

        let du = (sx - (f32(vx) + 0.5 * f32(vy))) / f32(px);
        let dv = (sy - f32(vy)) / f32(py);
        let rdu = du * ca - dv * sa;
        let rdv = du * sa + dv * ca;
        uvs[k] = vec2<f32>(
            clamp(ou + rdu * 0.62, 0.005, 0.995),
            clamp(ov + rdv * 0.62, 0.005, 0.995)
        );
    }

    if (is_col) {
        let c0 = c0_bilerp(uvs[0].x, uvs[0].y).xyz;
        let c1 = c0_bilerp(uvs[1].x, uvs[1].y).xyz;
        let c2 = c0_bilerp(uvs[2].x, uvs[2].y).xyz;
        let mu = (c0 + c1 + c2) * (1.0 / 3.0);
        let blended = mu + (w0 * (c0 - mu) + w1 * (c1 - mu) + w2 * (c2 - mu)) / norm;
        out_c[idx] = pack_rgba(vec4<f32>(clamp(blended, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        let c0 = s0_bilerp(uvs[0].x, uvs[0].y);
        let c1 = s0_bilerp(uvs[1].x, uvs[1].y);
        let c2 = s0_bilerp(uvs[2].x, uvs[2].y);
        let mu = (c0 + c1 + c2) * (1.0 / 3.0);
        let blended = mu + (w0 * (c0 - mu) + w1 * (c1 - mu) + w2 * (c2 - mu)) / norm;
        out_s[idx] = clamp(blended, 0.0, 1.0);
    }
}

// ---------- Photo Delighting (Two-Scale Illumination Normalization) ----------

@compute @workgroup_size(16, 16)
fn op_delight_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let corr = clamp((in_s2[idx] + 0.08) / (in_s1[idx] + 0.08), 0.55, 1.85);
    let sc = 1.0 + (corr - 1.0) * clamp(P.p0.x, 0.0, 1.0);
    if (P.dims.w == 1u) {
        let p = unpack_rgba(in_c0[idx]);
        out_c[idx] = pack_rgba(vec4<f32>(clamp(p.xyz * sc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        out_s[idx] = clamp(in_s0[idx] * sc, 0.0, 1.0);
    }
}

// ---------- Periodic 2D Cubic Bezier / Catmull-Rom / Polyline SDF Stroke ----------

fn seg_d2_torus(ux: f32, vy: f32, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let ab_len2 = max(dot(ab, ab), 1e-10);
    var best = 1e9;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        let py = vy + f32(oy) - a.y;
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let px = ux + f32(ox) - a.x;
            let t = clamp((px * ab.x + py * ab.y) / ab_len2, 0.0, 1.0);
            let dx = px - ab.x * t;
            let dy = py - ab.y * t;
            let d2 = dx * dx + dy * dy;
            if (d2 < best) { best = d2; }
        }
    }
    return best;
}

fn spline_pt(idx: i32, n: i32, closed: bool) -> vec2<f32> {
    var k = idx;
    if (closed) {
        k = rem_i32(idx, n);
    } else {
        k = clamp(idx, 0, n - 1);
    }
    return P.stops[u32(k)].xy;
}

@compute @workgroup_size(16, 16)
fn op_spline_stroke(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let n = clamp(i32(P.u_extra.x), 2, 16);
    let closed = P.u_extra.y != 0u;
    let poly = P.u_extra.z != 0u;
    let rep = round(clamp(P.p0.z, 1.0, 32.0));
    let ux = fract1(fract1(u) * rep);
    let vy = fract1(fract1(v) * rep);

    var min_d2 = 1e9;
    if (poly) {
        let segs = select(n - 1, n, closed);
        for (var i = 0; i < segs; i = i + 1) {
            let a = P.stops[u32(i)].xy;
            let b = P.stops[u32((i + 1) % n)].xy;
            min_d2 = min(min_d2, seg_d2_torus(ux, vy, a, b));
        }
    } else if (n == 4 && !closed) {
        let p0 = P.stops[0].xy;
        let p1 = P.stops[1].xy;
        let p2 = P.stops[2].xy;
        let p3 = P.stops[3].xy;
        var prev = p0;
        for (var s = 1; s <= 16; s = s + 1) {
            let t = f32(s) / 16.0;
            let it = 1.0 - t;
            let cur = (it * it * it) * p0
                + (3.0 * it * it * t) * p1
                + (3.0 * it * t * t) * p2
                + (t * t * t) * p3;
            min_d2 = min(min_d2, seg_d2_torus(ux, vy, prev, cur));
            prev = cur;
        }
    } else {
        let segs = select(n - 1, n, closed);
        for (var i = 0; i < segs; i = i + 1) {
            let p0 = spline_pt(i - 1, n, closed);
            let p1 = spline_pt(i, n, closed);
            let p2 = spline_pt(i + 1, n, closed);
            let p3 = spline_pt(i + 2, n, closed);
            var prev = p1;
            for (var s = 1; s <= 8; s = s + 1) {
                let t = f32(s) / 8.0;
                let t2 = t * t;
                let t3 = t2 * t;
                let cur = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                );
                min_d2 = min(min_d2, seg_d2_torus(ux, vy, prev, cur));
                prev = cur;
            }
        }
    }

    let hw = clamp(P.p0.x, 0.002, 0.25) * 0.5;
    let sf = clamp(P.p0.y, 0.001, 0.15);
    out_s[idx] = clamp(1.0 - smoothstep(hw - sf, hw + sf, sqrt(min_d2)), 0.0, 1.0);
}

// ---------- Multi-Directional Inverted-Height Subsurface Thickness Baker ----------

@compute @workgroup_size(16, 16)
fn op_height_to_thickness(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let h0 = in_s0[idx];
    let dirs = clamp(P.u_extra.x, 4u, 24u);
    let steps = clamp(P.u_extra.y, 3u, 16u);
    let inv_flag = P.u_extra.z != 0u;
    let rad_px = max(clamp(P.p0.x, 0.004, 0.15) * f32(max(P.dims.x, P.dims.y)), 2.0);
    let str_k = clamp(P.p0.y, 0.1, 4.0);
    let bias = clamp(P.p0.z, 0.0, 0.25);
    let h_scale = rad_px * 0.28;

    var thin_sum = 0.0;
    for (var d = 0u; d < dirs; d = d + 1u) {
        let ang = (f32(d) / f32(dirs)) * TAU;
        let dx = cos(ang);
        let dy = sin(ang);
        var max_sin = 0.0;
        for (var s = 1u; s <= steps; s = s + 1u) {
            let tf = f32(s) / f32(steps);
            let r = max(tf * tf * rad_px, 1.0);
            let sx = i32(round(f32(gid.x) + dx * r));
            let sy = i32(round(f32(gid.y) + dy * r));
            let dh = (h0 - s0_wrap(sx, sy)) * h_scale - bias;
            if (dh > 0.0) {
                let se = (dh / sqrt(dh * dh + r * r)) * (1.0 - clamp(r / (rad_px * 1.15), 0.0, 1.0) * 0.45);
                max_sin = max(max_sin, se);
            }
        }
        thin_sum += max_sin;
    }
    let thick = clamp(1.0 - (thin_sum / f32(dirs)) * str_k, 0.04, 1.0);
    out_s[idx] = select(thick, clamp(1.0 - thick, 0.0, 1.0), inv_flag);
}

// ---------- Reoriented Normal Mapping (RNM / UDN / Whiteout) ----------

@compute @workgroup_size(16, 16)
fn op_normal_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let pb = unpack_rgba(in_c0[idx]).xyz;
    let pd = unpack_rgba(in_c1[idx]).xyz;
    let st = clamp(P.p0.x, 0.0, 4.0);
    let mode = P.dims.w;

    let n1 = normalize(vec3<f32>(pb.x * 2.0 - 1.0, pb.y * 2.0 - 1.0, max(pb.z * 2.0 - 1.0, 0.05)));
    let d = normalize(vec3<f32>((pd.x * 2.0 - 1.0) * st, (pd.y * 2.0 - 1.0) * st, max(pd.z * 2.0 - 1.0, 0.05)));

    var r = vec3<f32>(0.0, 0.0, 1.0);
    if (mode == 1u) {
        r = vec3<f32>(n1.x + d.x, n1.y + d.y, max(n1.z, 0.10));
    } else if (mode == 2u) {
        r = vec3<f32>(n1.x + d.x, n1.y + d.y, max(n1.z * d.z, 0.10));
    } else {
        let t = vec3<f32>(n1.x, n1.y, n1.z + 1.0);
        let u = vec3<f32>(-d.x, -d.y, d.z);
        let k = dot(t, u) / max(t.z, 1e-4);
        let raw_r = t * k - u;
        r = vec3<f32>(raw_r.x, raw_r.y, max(raw_r.z, 0.10));
    }
    let xy_len = length(r.xy);
    r.z = max(r.z, max(xy_len * 0.10, 0.10));
    let rn = normalize(r);
    out_c[idx] = pack_rgba(vec4<f32>(clamp(rn * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---------- Exact RGB <-> HSL Color Grading (Hue / Sat / Light / Contrast / Exposure) ----------

@compute @workgroup_size(16, 16)
fn op_hsl_adjust(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let p = clamp(unpack_rgba(in_c0[idx]).xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let h_shift = P.p0.x / 360.0;
    let s_mul = clamp(P.p0.y, 0.0, 3.0);
    let l_off = clamp(P.p0.z, -1.0, 1.0);
    let con = clamp(P.p0.w, 0.0, 4.0);
    let exp_mul = pow(2.0, clamp(P.p1.x, -4.0, 4.0));

    let max_c = max(p.x, max(p.y, p.z));
    let min_c = min(p.x, min(p.y, p.z));
    let d = max_c - min_c;
    let l = 0.5 * (max_c + min_c);

    var s = 0.0;
    var h = 0.0;
    if (d >= 1e-6) {
        s = clamp(d / max(1.0 - abs(2.0 * l - 1.0), 1e-6), 0.0, 1.0);
        if (abs(max_c - p.x) < 1e-6) {
            let raw_h = (p.y - p.z) / d;
            h = (raw_h - 6.0 * floor(raw_h / 6.0)) / 6.0;
        } else if (abs(max_c - p.y) < 1e-6) {
            h = ((p.z - p.x) / d + 2.0) / 6.0;
        } else {
            h = ((p.x - p.y) / d + 4.0) / 6.0;
        }
    }

    let h2 = fract1(h + h_shift);
    let s2 = clamp(s * s_mul, 0.0, 1.0);
    let l2 = clamp(l + l_off, 0.0, 1.0);

    let c = (1.0 - abs(2.0 * l2 - 1.0)) * s2;
    let hp = h2 * 6.0;
    let hp_mod2 = hp - 2.0 * floor(hp / 2.0);
    let xv = c * (1.0 - abs(hp_mod2 - 1.0));
    let m = l2 - 0.5 * c;

    var rgb1 = vec3<f32>(c, 0.0, xv);
    if (hp < 1.0) { rgb1 = vec3<f32>(c, xv, 0.0); }
    else if (hp < 2.0) { rgb1 = vec3<f32>(xv, c, 0.0); }
    else if (hp < 3.0) { rgb1 = vec3<f32>(0.0, c, xv); }
    else if (hp < 4.0) { rgb1 = vec3<f32>(0.0, xv, c); }
    else if (hp < 5.0) { rgb1 = vec3<f32>(xv, 0.0, c); }

    let graded = clamp(((rgb1 + vec3<f32>(m) - vec3<f32>(0.5)) * con + vec3<f32>(0.5)) * exp_mul, vec3<f32>(0.0), vec3<f32>(1.0));
    out_c[idx] = pack_rgba(vec4<f32>(graded, 1.0));
}

// ---------- Periodic 2D Morphological Filter (Dilate / Erode pass; Open & Close compose 2 passes) ----------

@compute @workgroup_size(16, 16)
fn op_morph_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let r = clamp(i32(P.u_extra.x), 1, 8);
    let r2 = r * r;
    let is_erode = P.u_extra.y != 0u;
    let is_disk = P.u_extra.z == 0u;
    let is_col = P.dims.w == 1u;

    if (is_col) {
        var acc = select(vec3<f32>(-1e9), vec3<f32>(1e9), is_erode);
        for (var oy = -r; oy <= r; oy = oy + 1) {
            for (var ox = -r; ox <= r; ox = ox + 1) {
                if (is_disk && ox * ox + oy * oy > r2) { continue; }
                let sx = u32(rem_i32(xi + ox, i32(P.dims.x)));
                let sy = u32(rem_i32(yi + oy, i32(P.dims.y)));
                let p = unpack_rgba(in_c0[sy * P.dims.x + sx]).xyz;
                acc = select(max(acc, p), min(acc, p), is_erode);
            }
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        var acc = select(-1e9, 1e9, is_erode);
        for (var oy = -r; oy <= r; oy = oy + 1) {
            for (var ox = -r; ox <= r; ox = ox + 1) {
                if (is_disk && ox * ox + oy * oy > r2) { continue; }
                let v = s0_wrap(xi + ox, yi + oy);
                acc = select(max(acc, v), min(acc, v), is_erode);
            }
        }
        out_s[idx] = clamp(acc, 0.0, 1.0);
    }
}

// ---------- Periodic 1D Oriented Directional Motion Blur ----------

@compute @workgroup_size(16, 16)
fn op_dir_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u0 = f32(gid.x) / f32(P.dims.x);
    let v0 = f32(gid.y) / f32(P.dims.y);
    let n = clamp(P.u_extra.x, 3u, 64u);
    let is_box = P.u_extra.y != 0u;
    let is_col = P.dims.w == 1u;
    let rad = P.p0.x * (PI / 180.0);
    let len = clamp(P.p0.y, 0.001, 0.25);
    let dx = cos(rad) * len;
    let dy = sin(rad) * len;

    var w_sum = 0.0;
    if (is_col) {
        var acc = vec3<f32>(0.0);
        for (var k = 0u; k < n; k = k + 1u) {
            let t = (f32(k) / f32(n - 1u)) - 0.5;
            let wt = select(exp(-4.5 * t * t), 1.0, is_box);
            acc += c0_bilerp(u0 + dx * t, v0 + dy * t).xyz * wt;
            w_sum += wt;
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc / max(w_sum, 1e-6), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        var acc_s = 0.0;
        for (var k = 0u; k < n; k = k + 1u) {
            let t = (f32(k) / f32(n - 1u)) - 0.5;
            let wt = select(exp(-4.5 * t * t), 1.0, is_box);
            acc_s += s0_bilerp(u0 + dx * t, v0 + dy * t) * wt;
            w_sum += wt;
        }
        out_s[idx] = clamp(acc_s / max(w_sum, 1e-6), 0.0, 1.0);
    }
}

// ---------- Periodic 2D Gray-Scott Reaction-Diffusion PDE (exact f32x2 in vec2<u32>) ----------

@compute @workgroup_size(16, 16)
fn op_rd_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let grid = clamp(i32(P.u_extra.x), 2, 16);
    let seed = P.dims.z;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gu = u * f32(grid);
    let gv = v * f32(grid);
    let cx = i32(floor(gu));
    let cy = i32(floor(gv));
    let fx = gu - f32(cx);
    let fy = gv - f32(cy);

    var seeded = false;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        let ny = rem_i32(cy + oy, grid);
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let nx = rem_i32(cx + ox, grid);
            let h0 = hash2(nx, ny, seed);
            let h1 = hash_u32(h0 + 0x9e3779b9u);
            let jx = 0.25 + 0.5 * hash_f32(h0);
            let jy = 0.25 + 0.5 * hash_f32(h1);
            let dx = fx - (f32(ox) + jx);
            let dy = fy - (f32(oy) + jy);
            if (dx * dx + dy * dy < 0.055) { seeded = true; }
        }
    }
    var a = 1.0;
    var b = 0.0;
    if (seeded) {
        a = 0.5;
        b = 0.25 + 0.25 * hash_f32(hash2(i32(gid.x), i32(gid.y), seed + 7u));
    }
    out_c[idx] = vec2<u32>(bitcast<u32>(a), bitcast<u32>(b));
}

fn rd_read(xi: i32, yi: i32) -> vec2<f32> {
    let sx = u32(rem_i32(xi, i32(P.dims.x)));
    let sy = u32(rem_i32(yi, i32(P.dims.y)));
    let raw = in_c0[sy * P.dims.x + sx];
    return vec2<f32>(bitcast<f32>(raw.x), bitcast<f32>(raw.y));
}

@compute @workgroup_size(16, 16)
fn op_rd_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let st = max(i32(P.u_extra.x), 1);
    let f = clamp(P.p0.x, 0.01, 0.09);
    let k = clamp(P.p0.y, 0.03, 0.075);

    let c = rd_read(xi, yi);
    let ortho = rd_read(xi - st, yi) + rd_read(xi + st, yi) + rd_read(xi, yi - st) + rd_read(xi, yi + st);
    let diag = rd_read(xi - st, yi - st) + rd_read(xi + st, yi - st) + rd_read(xi - st, yi + st) + rd_read(xi + st, yi + st);
    let lap = -c + 0.2 * ortho + 0.05 * diag;

    let abb = c.x * c.y * c.y;
    let a_n = clamp(c.x + (lap.x - abb + f * (1.0 - c.x)), 0.0, 1.0);
    let b_n = clamp(c.y + (0.5 * lap.y + abb - (k + f) * c.y), 0.0, 1.0);
    out_c[idx] = vec2<u32>(bitcast<u32>(a_n), bitcast<u32>(b_n));
}

@compute @workgroup_size(16, 16)
fn op_rd_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let b = bitcast<f32>(in_c0[idx].y);
    out_s[idx] = clamp(b * 2.5, 0.0, 1.0);
}

// ---------- Substance-Grade 2D Color Palette Lookup (gradient_dynamic) ----------

@compute @workgroup_size(16, 16)
fn op_gradient_dynamic(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let t = clamp(in_s0[idx], 0.0, 1.0);
    let v_pos = P.p0.x;
    var uv: vec2<f32>;
    if (P.dims.w == 1u) {
        let sc_y = f32(max(P.dims.y, 1u) - 1u) / f32(max(P.dims.y, 1u));
        uv = vec2<f32>(v_pos, t * sc_y);
    } else {
        let sc_x = f32(max(P.dims.x, 1u) - 1u) / f32(max(P.dims.x, 1u));
        uv = vec2<f32>(t * sc_x, v_pos);
    }
    let c = c0_bilerp(uv.x, uv.y);
    out_c[idx] = pack_rgba(vec4<f32>(clamp(c.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---------- Posterize / Quantize + 4x4 Ordered Bayer Dither ----------

fn bayer4(x: u32, y: u32) -> f32 {
    let idx = ((y & 3u) << 2u) | (x & 3u);
    var m: f32 = 0.0;
    switch (idx) {
        case 0u: { m = 0.0; }
        case 1u: { m = 8.0; }
        case 2u: { m = 2.0; }
        case 3u: { m = 10.0; }
        case 4u: { m = 12.0; }
        case 5u: { m = 4.0; }
        case 6u: { m = 14.0; }
        case 7u: { m = 6.0; }
        case 8u: { m = 3.0; }
        case 9u: { m = 11.0; }
        case 10u: { m = 1.0; }
        case 11u: { m = 9.0; }
        case 12u: { m = 15.0; }
        case 13u: { m = 7.0; }
        case 14u: { m = 13.0; }
        default: { m = 5.0; }
    }
    return (m + 0.5) / 16.0 - 0.5;
}

fn quantize_val(v: f32, s: f32, dith: f32, hw: f32, b: f32) -> f32 {
    let n_m1 = max(s - 1.0, 1.0);
    let vd = clamp(v + b * dith / s, 0.0, 1.0);
    let p = clamp(vd * s - 0.5, 0.0, n_m1);
    let i = floor(p);
    let f = p - i;
    var blend_v: f32;
    if (hw < 1e-5) {
        blend_v = select(0.0, 1.0, f >= 0.5);
    } else {
        blend_v = smoothstep(0.5 - hw, 0.5 + hw, f);
    }
    return clamp((i + blend_v) / n_m1, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_quantize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let s = f32(clamp(P.u_extra.x, 2u, 256u));
    let dith = clamp(P.p0.x, 0.0, 1.0);
    let hw = 0.5 * clamp(P.p0.y, 0.0, 1.0);
    let b = bayer4(gid.x, gid.y);
    if (P.dims.w == 1u) {
        let c = unpack_rgba(in_c0[idx]);
        let r = quantize_val(c.x, s, dith, hw, b);
        let g = quantize_val(c.y, s, dith, hw, b);
        let bl = quantize_val(c.z, s, dith, hw, b);
        out_c[idx] = pack_rgba(vec4<f32>(r, g, bl, 1.0));
    } else {
        out_s[idx] = quantize_val(in_s0[idx], s, dith, hw, b);
    }
}

// ---------- Multi-Scale Voronoi-Warped Fracture Network (cracks) ----------

@compute @workgroup_size(16, 16)
fn op_cracks(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let base_sc = clamp(i32(round(P.p0.x)), 2, 64);
    let w_base = clamp(P.p0.y, 0.005, 0.25);
    let warp_k = clamp(P.p0.z, 0.0, 0.5);
    let tap = clamp(P.p0.w, 0.0, 1.0);
    let octs = clamp(P.u_extra.x, 1u, 4u);

    var acc = 0.0;
    var amp = 1.0;
    var w_scale = 1.0;

    for (var o = 0u; o < octs; o = o + 1u) {
        let p = min(base_sc << o, 64);
        let pf = f32(p);
        let o_seed = P.dims.z + o * 1607u;

        var su = fract1(u);
        var sv = fract1(v);
        if (warp_k > 1e-5) {
            let w_amp = warp_k * 0.22 / (1.0 + f32(o) * 0.45);
            let wx = torus_simplex(u, v, pf * 1.5, o_seed + 911u) - 0.5;
            let wy = torus_simplex(u + 0.37, v + 0.61, pf * 1.5, o_seed + 1733u) - 0.5;
            su = fract1(u + wx * w_amp);
            sv = fract1(v + wy * w_amp);
        }

        let gx = su * pf;
        let gy = sv * pf;
        let cx = i32(floor(gx));
        let cy = i32(floor(gy));
        let fx = gx - f32(cx);
        let fy = gy - f32(cy);

        var pts: array<vec2<f32>, 9>;
        var best_d2 = 1e9;
        var mb = vec2<f32>(0.0, 0.0);
        var best_slot = 0;

        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                let nx = rem_i32(cx + ox, p);
                let ny = rem_i32(cy + oy, p);
                let h = hash2(nx, ny, o_seed);
                let h2 = hash_u32(h + 0x9e3779b9u);
                let rx = 0.5 + (hash_f32(h) - 0.5) * 0.88;
                let ry = 0.5 + (hash_f32(h2) - 0.5) * 0.88;
                let dvec = vec2<f32>(f32(ox) + rx - fx, f32(oy) + ry - fy);
                let slot = (oy + 1) * 3 + (ox + 1);
                pts[slot] = dvec;
                let d2 = dot(dvec, dvec);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    mb = dvec;
                    best_slot = slot;
                }
            }
        }

        var edge_d = 1e9;
        for (var s = 0; s < 9; s = s + 1) {
            if (s == best_slot) { continue; }
            let rv = pts[s];
            let bv = rv - mb;
            let blen = length(bv);
            if (blen > 1e-5) {
                let dist = dot(0.5 * (mb + rv), bv) / blen;
                edge_d = min(edge_d, dist);
            }
        }

        let taper_n = torus_simplex(u + 0.19, v + 0.73, max(pf * 0.75, 1.0), o_seed + 2819u);
        let w_eff = max(w_base * w_scale * (1.0 - tap * 0.72 * (1.0 - taper_n)), 0.002);
        let raw_crack = 1.0 - smoothstep(0.0, w_eff, max(edge_d, 0.0));
        let shaped = pow(max(raw_crack, 0.0), 1.0 + tap * 0.6);
        acc = max(acc, shaped * amp);
        amp *= 0.65;
        w_scale *= 0.72;
    }

    out_s[gid.y * P.dims.x + gid.x] = clamp(acc, 0.0, 1.0);
}

// ---------- Multi-Scale 4-Octave Isotropic Curvature Baker (curvature_ms) ----------

fn ring_avg8(xi: i32, yi: i32, r: i32, d: i32) -> f32 {
    return 0.125 * (
        s0_wrap(xi - r, yi) + s0_wrap(xi + r, yi) +
        s0_wrap(xi, yi - r) + s0_wrap(xi, yi + r) +
        s0_wrap(xi - d, yi - d) + s0_wrap(xi + d, yi - d) +
        s0_wrap(xi - d, yi + d) + s0_wrap(xi + d, yi + d)
    );
}

@compute @workgroup_size(16, 16)
fn op_curvature_ms(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let base_px = max(clamp(P.p0.x, 0.002, 0.08) * f32(max(P.dims.x, P.dims.y)), 1.0);
    let gain = clamp(P.p0.y, 0.1, 10.0) * 3.2;
    let c = s0_wrap(xi, yi);

    let r0 = max(i32(round(base_px * 0.5)), 1);
    let d0 = max(i32(round(base_px * 0.5 * 0.7071068)), 1);
    let r1 = max(i32(round(base_px)), 1);
    let d1 = max(i32(round(base_px * 0.7071068)), 1);
    let r2 = max(i32(round(base_px * 2.2)), 2);
    let d2 = max(i32(round(base_px * 2.2 * 0.7071068)), 1);
    let r3 = max(i32(round(base_px * 4.5)), 4);
    let d3 = max(i32(round(base_px * 4.5 * 0.7071068)), 2);

    let lap = (
        (c - ring_avg8(xi, yi, r0, d0)) * 0.35 +
        (c - ring_avg8(xi, yi, r1, d1)) * 0.30 +
        (c - ring_avg8(xi, yi, r2, d2)) * 0.22 +
        (c - ring_avg8(xi, yi, r3, d3)) * 0.13
    ) * gain;

    var res = clamp(0.5 + lap, 0.0, 1.0);
    if (P.dims.w == 1u) { res = clamp(lap * 2.0, 0.0, 1.0); }
    else if (P.dims.w == 2u) { res = clamp(-lap * 2.0, 0.0, 1.0); }
    out_s[gid.y * P.dims.x + gid.x] = res;
}

// ---------- Periodic 4-Quadrant Edge-Preserving Kuwahara Stylization (kuwahara) ----------

@compute @workgroup_size(16, 16)
fn op_kuwahara(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let r = clamp(i32(P.u_extra.x), 1, 8);
    let inv_n = 1.0 / f32((r + 1) * (r + 1));

    var x0s = array<i32, 4>(-r, 0, -r, 0);
    var x1s = array<i32, 4>(0, r, 0, r);
    var y0s = array<i32, 4>(-r, -r, 0, 0);
    var y1s = array<i32, 4>(0, 0, r, r);

    if (P.dims.w == 1u) {
        var best_var = 1e9;
        var best_m = vec3<f32>(0.0);
        for (var q = 0; q < 4; q = q + 1) {
            var s = vec3<f32>(0.0);
            var s2 = vec3<f32>(0.0);
            for (var oy = y0s[q]; oy <= y1s[q]; oy = oy + 1) {
                for (var ox = x0s[q]; ox <= x1s[q]; ox = ox + 1) {
                    let p = unpack_rgba(in_c0[idx_wrap(xi + ox, yi + oy)]).xyz;
                    s += p;
                    s2 += p * p;
                }
            }
            let m = s * inv_n;
            let v3 = max(s2 * inv_n - m * m, vec3<f32>(0.0));
            let v = v3.x + v3.y + v3.z;
            if (v < best_var - 1e-5) {
                best_var = v;
                best_m = m;
            }
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(best_m, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        var best_var = 1e9;
        var best_m = 0.0;
        for (var q = 0; q < 4; q = q + 1) {
            var s = 0.0;
            var s2 = 0.0;
            for (var oy = y0s[q]; oy <= y1s[q]; oy = oy + 1) {
                for (var ox = x0s[q]; ox <= x1s[q]; ox = ox + 1) {
                    let v = s0_wrap(xi + ox, yi + oy);
                    s += v;
                    s2 += v * v;
                }
            }
            let m = s * inv_n;
            let v = max(s2 * inv_n - m * m, 0.0);
            if (v < best_var - 1e-5) {
                best_var = v;
                best_m = m;
            }
        }
        out_s[idx] = clamp(best_m, 0.0, 1.0);
    }
}

// ---------- Periodic Annual-Ring Wood Grain Generator (wood_grain) ----------

@compute @workgroup_size(16, 16)
fn op_wood_grain(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let ring_freq = clamp(round(P.p0.x), 2.0, 64.0);
    let dist = clamp(P.p0.y, 0.0, 1.0);
    let f_sc = clamp(P.p0.z, 4.0, 96.0);
    let n_knots = min(P.u_extra.x, 8u);

    let w1 = (torus_simplex(uu, vv, 3.0, P.dims.z + 101u) - 0.5) * dist * 0.45;
    let w2 = (torus_simplex(uu, vv, 7.0, P.dims.z + 211u) - 0.5) * dist * 0.14;
    let warp_u = w1 + w2;

    var knot_ring = 0.0;
    var knot_core = 0.0;
    for (var k = 0u; k < n_knots; k = k + 1u) {
        let h0 = hash2(i32(k) * 13 + 7, 19, P.dims.z + 977u);
        let h1 = hash_u32(h0 + 0x9e3779b9u);
        let h2 = hash_u32(h1 + 0x85ebca6bu);
        let ku = hash_f32(h0);
        let kv = hash_f32(h1);
        let kr = 0.042 + 0.038 * hash_f32(h2);
        let du = fract1(uu - ku + 0.5) - 0.5;
        let dv = fract1(vv - kv + 0.5) - 0.5;
        let dv_s = dv * 0.48;
        let d2 = du * du + dv_s * dv_s;
        let d = sqrt(d2);
        knot_ring += exp(-d2 / (kr * kr * 2.2)) * 2.2;
        knot_core = max(knot_core, 1.0 - smoothstep(kr * 0.15, kr * 1.15, d));
    }

    let phi = (uu + warp_u) * ring_freq + knot_ring;
    let theta = phi * TAU;
    let skewed = clamp(0.5 + 0.5 * sin(theta + 0.65 * sin(theta)), 0.0, 1.0);
    let ring = pow(skewed, 2.2);

    let au = uu * TAU;
    let av = vv * TAU;
    let ru = f_sc / TAU;
    let rv = max(f_sc * 0.15, 2.0) / TAU;
    let fibers = simplex_4d(cos(au) * ru, sin(au) * ru, cos(av) * rv, sin(av) * rv, P.dims.z + 509u);

    let val = (0.18 + 0.62 * ring + 0.20 * fibers) * (1.0 - 0.55 * knot_core)
            + 0.12 * knot_core * (1.0 - ring);
    out_s[gid.y * P.dims.x + gid.x] = clamp(val, 0.0, 1.0);
}

// ---------- Periodic Industrial Textile Weave Generator (fabric_weave) ----------

@compute @workgroup_size(16, 16)
fn op_fabric_weave(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let pat = P.dims.w;
    var period = 4u;
    if (pat == 0u) { period = 2u; } else if (pat == 2u) { period = 5u; }
    let nx = f32(((max(P.u_extra.x, period) + period - 1u) / period) * period);
    let ny = f32(((max(P.u_extra.y, period) + period - 1u) / period) * period);
    let out_m = P.u_extra.z;

    let gx = uu * nx;
    let gy = vv * ny;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);

    var warp_over = false;
    if (pat == 0u) { warp_over = ((ix + iy) & 1) == 0; }
    else if (pat == 1u) { warp_over = rem_i32(ix + iy, 4) < 2; }
    else if (pat == 2u) { warp_over = rem_i32(ix + iy * 2, 5) == 0; }
    else if (pat == 4u) { warp_over = rem_i32(ix + iy, 4) < 3; }
    else { warp_over = (((ix / 2) + (iy / 2)) & 1) == 0; }

    let tw = clamp(clamp(P.p0.x, 0.25, 0.98) * (1.0 - clamp(P.p0.w, 0.0, 0.45)), 0.2, 0.98);
    let hw = tw * 0.5;
    let wdx = abs(fx - 0.5) / hw;
    let wdy = abs(fy - 0.5) / hw;
    let wp = select(0.0, sqrt(max(1.0 - wdx * wdx, 0.0)), wdx < 1.0);
    let fp = select(0.0, sqrt(max(1.0 - wdy * wdy, 0.0)), wdy < 1.0);

    let crimp_k = clamp(P.p0.y, 0.05, 1.0);
    let fy_crest = max(cos((fy - 0.5) * PI), 0.0);
    let fx_crest = max(cos((fx - 0.5) * PI), 0.0);
    let wa = select((1.0 - 0.62 * crimp_k) + 0.22 * crimp_k * (1.0 - fy_crest),
                    (1.0 - 0.48 * crimp_k) + 0.48 * crimp_k * fy_crest, warp_over);
    let fa = select((1.0 - 0.62 * crimp_k) + 0.22 * crimp_k * (1.0 - fx_crest),
                    (1.0 - 0.48 * crimp_k) + 0.48 * crimp_k * fx_crest, !warp_over);

    let twist_k = clamp(P.p0.z, 0.0, 0.4);
    let wf = 1.0 - twist_k * 0.45 * (1.0 - cos(fx * TAU * 6.0 + fy * TAU));
    let ff = 1.0 - twist_k * 0.45 * (1.0 - cos(fy * TAU * 6.0 + fx * TAU));

    let hw_v = wp * wa * wf * select(0.38, 1.0, warp_over);
    let hf_v = fp * fa * ff * select(1.0, 0.38, warp_over);
    let height = clamp(max(hw_v, hf_v), 0.0, 1.0);

    var res = height;
    if (out_m == 1u) {
        res = select(0.0, smoothstep(0.0, 0.15, wp), hw_v > hf_v);
    } else if (out_m == 2u) {
        res = select(0.0, smoothstep(0.0, 0.15, fp), hf_v > hw_v);
    } else if (out_m == 3u) {
        res = clamp(1.0 - height, 0.0, 1.0);
    }
    out_s[gid.y * P.dims.x + gid.x] = res;
}

// ---------- Substance/Quixel Physical Height-Priority Blend Mask (height_blend) ----------

@compute @workgroup_size(16, 16)
fn op_height_blend_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let ha = clamp(in_s0[idx], 0.0, 1.0);
    let hb = clamp(in_s1[idx], 0.0, 1.0);
    let m = select(0.5, clamp(in_s2[idx], 0.0, 1.0), P.u_extra.x == 1u);
    let depth = 0.005 + (1.0 - clamp(P.p0.x, 0.0, 1.0)) * 0.495;
    let ma = ha + (1.0 - m);
    let mb = hb + m;
    let top = max(ma, mb) - depth;
    let wa = max(ma - top, 0.0);
    let wb = max(mb - top, 0.0);
    out_s[idx] = clamp(wb / max(wa + wb, 1e-6), 0.0, 1.0);
}

// ---------- Seamless Periodic Micro-Scratches / Brushed Wear (scratches) ----------

@compute @workgroup_size(16, 16)
fn op_scratches(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let cnt = clamp(P.u_extra.x, 4u, 256u);
    let grid = clamp(i32(round(sqrt(f32(cnt) * 0.5))), 2, 16);
    let gf = f32(grid);
    let half_len = clamp(clamp(P.p0.x, 0.02, 0.6) * 0.5 * gf, 0.08, 1.10);
    let w_base = max(clamp(P.p0.y, 0.0005, 0.04) * gf, 0.004);
    let base_rad = P.p0.z * (PI / 180.0);
    let jit = clamp(P.p0.w, 0.0, 1.0);
    let curv = clamp(P.p1.x, 0.0, 1.0);
    let dens = clamp(f32(cnt) / (2.0 * gf * gf), 0.15, 1.0);

    var acc = 0.0;
    for (var lay = 0; lay < 2; lay = lay + 1) {
        let lay_seed = P.dims.z + u32(lay) * 26544357u;
        let gx = fract1(uu + f32(lay) * 0.371) * gf;
        let gy = fract1(vv + f32(lay) * 0.619) * gf;
        let cx = i32(floor(gx));
        let cy = i32(floor(gy));
        let fx = gx - f32(cx);
        let fy = gy - f32(cy);

        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                let nx = rem_i32(cx + ox, grid);
                let ny = rem_i32(cy + oy, grid);
                let h0 = hash2(nx, ny, lay_seed);
                if (hash_f32(h0) > dens) { continue; }
                let h1 = hash_u32(h0 + 0x9e3779b9u);
                let h2 = hash_u32(h1 + 0x85ebca6bu);
                let h3 = hash_u32(h2 + 0xc2b2ae35u);
                let h4 = hash_u32(h3 + 0x27d4eb2fu);
                let h5 = hash_u32(h4 + 0x165667b1u);

                let jx = 0.15 + hash_f32(h1) * 0.70;
                let jy = 0.15 + hash_f32(h2) * 0.70;
                let dx = fx - (f32(ox) + jx);
                let dy = fy - (f32(oy) + jy);
                let l_i = half_len * (0.60 + 0.40 * hash_f32(h5));
                let bound = l_i + w_base + 0.15;
                if (dx * dx + dy * dy > bound * bound) { continue; }

                let ang = base_rad + (hash_f32(h3) - 0.5) * PI * jit;
                let sa = sin(ang);
                let ca = cos(ang);
                let lx = dx * ca + dy * sa;
                let ly = -dx * sa + dy * ca;

                let bend = (hash_f32(h4) - 0.5) * 2.0 * curv * 0.55;
                let s = clamp(lx / l_i, -1.0, 1.0);
                var d_seg: f32;
                if (abs(lx) <= l_i) {
                    d_seg = abs(ly - bend * l_i * (s * s - 0.33333334));
                } else {
                    let ex = abs(lx) - l_i;
                    let ey = ly - bend * l_i * 0.6666667;
                    d_seg = sqrt(ex * ex + ey * ey);
                }

                let tip = sqrt(max(1.0 - s * s, 0.0));
                let w_eff = max(w_base * (0.35 + 0.65 * tip), 0.002);
                let mask = 1.0 - smoothstep(0.0, w_eff, d_seg);
                let val = mask * (0.55 + 0.45 * hash_f32(h0 ^ 0x517cc1b7u)) * (0.25 + 0.75 * tip);
                acc = max(acc, val);
            }
        }
    }

    out_s[gid.y * P.dims.x + gid.x] = clamp(acc, 0.0, 1.0);
}

// ---------- SIGGRAPH Periodic Anisotropic Gabor Noise (gabor_noise) ----------

@compute @workgroup_size(16, 16)
fn op_gabor_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let f0 = clamp(P.p0.x, 2.0, 64.0);
    let ang = P.p0.y * (PI / 180.0);
    let aniso = clamp(P.p0.z, 0.0, 0.96);
    let imp = clamp(P.u_extra.x, 1u, 8u);
    let grid = clamp(i32(round(f0 * 0.5)), 3, 24);
    let gf = f32(grid);

    let ay = 0.85;
    let ax = ay * (1.0 + aniso * 2.8);
    let k_cell = clamp(f0 / gf, 1.0, 6.0);
    let sa = sin(ang);
    let ca = cos(ang);

    let gx = uu * gf;
    let gy = vv * gf;
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    let fx = gx - f32(cx);
    let fy = gy - f32(cy);

    var acc = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let nx = rem_i32(cx + ox, grid);
            let ny = rem_i32(cy + oy, grid);
            let cell_h = hash2(nx, ny, P.dims.z);
            for (var k = 0u; k < imp; k = k + 1u) {
                let h0 = hash_u32(cell_h + k * 0x9e3779b9u);
                let h1 = hash_u32(h0 + 0x85ebca6bu);
                let h2 = hash_u32(h1 + 0xc2b2ae35u);
                let dx = fx - (f32(ox) + hash_f32(h0));
                let dy = fy - (f32(oy) + hash_f32(h1));
                let lx = dx * ca + dy * sa;
                let ly = -dx * sa + dy * ca;
                let env_arg = PI * (lx * lx * ax * ax + ly * ly * ay * ay);
                if (env_arg < 6.0) {
                    let ph = hash_f32(h2) * TAU;
                    acc += exp(-env_arg) * cos(TAU * k_cell * lx + ph);
                }
            }
        }
    }

    let rms = max(sqrt(f32(imp) / (4.0 * ax * ay)), 1e-4);
    out_s[gid.y * P.dims.x + gid.x] = clamp(0.5 + acc / (rms * 3.0), 0.0, 1.0);
}

// ---------- Exact Torus-Periodic 2D Euclidean Distance Transform via JFA (distance) ----------

@compute @workgroup_size(16, 16)
fn op_dist_jfa_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let thresh = clamp(P.p0.x, 0.001, 0.999);
    let is_fg = in_s0[idx] >= thresh;
    let is_seed = select(is_fg, !is_fg, P.u_extra.x == 1u);
    if (is_seed) {
        out_c[idx] = vec2<u32>(gid.x, gid.y);
    } else {
        out_c[idx] = vec2<u32>(0xffffffffu, 0xffffffffu);
    }
}

fn jfa_dist_px(gid: vec2<u32>, seed_px: vec2<u32>, fallback_d: f32) -> f32 {
    if (seed_px.x == 0xffffffffu) { return fallback_d; }
    var dx = abs(f32(gid.x) - f32(seed_px.x));
    var dy = abs(f32(gid.y) - f32(seed_px.y));
    dx = min(dx, f32(P.dims.x) - dx);
    dy = min(dy, f32(P.dims.y) - dy);
    return sqrt(dx * dx + dy * dy);
}

@compute @workgroup_size(16, 16)
fn op_dist_jfa_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let max_d = max(clamp(P.p0.x, 0.002, 1.0) * f32(max(P.dims.x, P.dims.y)), 1.0);
    let inv_max = 1.0 / max_d;
    if (P.dims.w == 2u) {
        let d_out = jfa_dist_px(gid.xy, in_c0[idx], max_d);
        let d_in = jfa_dist_px(gid.xy, in_c1[idx], max_d);
        out_s[idx] = clamp(0.5 + 0.5 * clamp((d_in - d_out) * inv_max, -1.0, 1.0), 0.0, 1.0);
    } else {
        let d = jfa_dist_px(gid.xy, in_c0[idx], max_d);
        out_s[idx] = clamp(d * inv_max, 0.0, 1.0);
    }
}

// ---------- Periodic Perforated Plate / Halftone Dot Generator (halftone) ----------

@compute @workgroup_size(16, 16)
fn op_halftone(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let kxf = P.p0.x;
    let kyf = P.p0.y;
    let soft = clamp(P.p0.z, 0.005, 0.35);
    let dens = clamp(P.p0.w, 0.0, 1.0);
    let gx = u * kxf + v * kyf;
    let gy = -u * kyf + v * kxf;
    let lx = fract1(gx) - 0.5;
    let ly = fract1(gy) - 0.5;

    let val = clamp(select(dens, in_s0[idx], P.u_extra.x == 1u), 0.0, 1.0);
    if (val <= 1e-4) {
        out_s[idx] = 0.0;
        return;
    }
    var d: f32;
    if (P.dims.w == 1u) {
        d = (abs(lx) + abs(ly)) - 0.52 * sqrt(val);
    } else if (P.dims.w == 2u) {
        d = abs(ly) - 0.48 * val;
    } else {
        d = sqrt(lx * lx + ly * ly) - 0.48 * sqrt(val);
    }
    let smooth_d = smoothstep(-soft, soft, d);
    let gate = clamp(val / 0.02, 0.0, 1.0);
    out_s[idx] = clamp((1.0 - smooth_d) * gate, 0.0, 1.0);
}

// ---------- Variance-Preserving Seamless Tiling Healer (tile_heal) ----------

fn heal_w1d(t: f32, b: f32) -> f32 {
    let d = abs(fract1(t) - 0.5);
    let lo = 0.25 - b * 0.5;
    let hi = 0.25 + b * 0.5;
    let x = clamp((hi - d) / max(hi - lo, 1e-5), 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

@compute @workgroup_size(16, 16)
fn op_tile_heal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let b = clamp(P.p0.x, 0.05, 0.48);
    let is_hex = P.u_extra.x == 1u;
    let is_col = P.dims.w == 1u;

    if (is_hex) {
        let px = 3;
        let py = 4;
        let p_exp = 1.0 + clamp(1.0 - b * 2.0, 0.0, 1.0) * 3.0;
        let sx = fract1(u) * f32(px);
        let sy = fract1(v) * f32(py);
        let tx = sx - 0.5 * sy;
        let ty = sy;
        let ix = i32(floor(tx));
        let iy = i32(floor(ty));
        let fx = tx - f32(ix);
        let fy = ty - f32(iy);

        var vx: array<i32, 3>;
        var vy: array<i32, 3>;
        var rw: array<f32, 3>;
        if (fx + fy <= 1.0) {
            vx = array<i32, 3>(ix, ix + 1, ix);
            vy = array<i32, 3>(iy, iy, iy + 1);
            rw = array<f32, 3>(1.0 - fx - fy, fx, fy);
        } else {
            vx = array<i32, 3>(ix + 1, ix + 1, ix);
            vy = array<i32, 3>(iy + 1, iy, iy + 1);
            rw = array<f32, 3>(fx + fy - 1.0, 1.0 - fy, 1.0 - fx);
        }
        let w0 = pow(max(rw[0], 0.0), p_exp);
        let w1 = pow(max(rw[1], 0.0), p_exp);
        let w2 = pow(max(rw[2], 0.0), p_exp);
        let wsum = max(w0 + w1 + w2, 1e-6);
        let wt = vec3<f32>(w0 / wsum, w1 / wsum, w2 / wsum);

        var uvs: array<vec2<f32>, 3>;
        for (var k = 0; k < 3; k = k + 1) {
            let vxk = vx[k];
            let vyk = vy[k];
            let jw = rem_i32(vyk, py);
            let q = (vyk - jw) / py;
            let iw = rem_i32(vxk + q * (py / 2), px);
            let h = hash2(iw, jw, P.dims.z);
            let h2 = hash_u32(h + 0x9e3779b9u);
            let ou = 0.22 + hash_f32(h) * 0.56;
            let ov = 0.22 + hash_f32(h2) * 0.56;
            let du = (sx - (f32(vxk) + 0.5 * f32(vyk))) / f32(px);
            let dv = (sy - f32(vyk)) / f32(py);
            uvs[k] = vec2<f32>(clamp(ou + du * 0.58, 0.01, 0.99), clamp(ov + dv * 0.58, 0.01, 0.99));
        }
        let norm = max(sqrt(dot(wt, wt)), 1e-5);

        if (is_col) {
            var mu = vec3<f32>(0.0);
            for (var j = 0; j < 4; j = j + 1) {
                for (var i = 0; i < 4; i = i + 1) {
                    mu += c0_bilerp((f32(i) + 0.5) * 0.25, (f32(j) + 0.5) * 0.25).xyz;
                }
            }
            mu *= 0.0625;
            let c0 = c0_bilerp(uvs[0].x, uvs[0].y).xyz;
            let c1 = c0_bilerp(uvs[1].x, uvs[1].y).xyz;
            let c2 = c0_bilerp(uvs[2].x, uvs[2].y).xyz;
            let res = clamp(mu + (wt.x * (c0 - mu) + wt.y * (c1 - mu) + wt.z * (c2 - mu)) / norm, vec3<f32>(0.0), vec3<f32>(1.0));
            out_c[idx] = pack_rgba(vec4<f32>(res, 1.0));
        } else {
            var mu = 0.0;
            for (var j = 0; j < 4; j = j + 1) {
                for (var i = 0; i < 4; i = i + 1) {
                    mu += s0_bilerp((f32(i) + 0.5) * 0.25, (f32(j) + 0.5) * 0.25);
                }
            }
            mu *= 0.0625;
            let c0 = s0_bilerp(uvs[0].x, uvs[0].y);
            let c1 = s0_bilerp(uvs[1].x, uvs[1].y);
            let c2 = s0_bilerp(uvs[2].x, uvs[2].y);
            out_s[idx] = clamp(mu + (wt.x * (c0 - mu) + wt.y * (c1 - mu) + wt.z * (c2 - mu)) / norm, 0.0, 1.0);
        }
        return;
    }

    // Diamond mode: 4-way half-period shifted partition-of-unity variance-preserving blend
    let wu = heal_w1d(u, b);
    let wv = heal_w1d(v, b);
    let wu1 = 1.0 - wu;
    let wv1 = 1.0 - wv;
    let w00 = wu * wv;
    let w10 = wu1 * wv;
    let w01 = wu * wv1;
    let w11 = wu1 * wv1;
    let norm = max(sqrt(w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11), 1e-5);

    let u0 = f32(gid.x) / f32(P.dims.x);
    let v0 = f32(gid.y) / f32(P.dims.y);
    if (is_col) {
        var mu = vec3<f32>(0.0);
        for (var j = 0; j < 4; j = j + 1) {
            for (var i = 0; i < 4; i = i + 1) {
                mu += c0_bilerp((f32(i) + 0.5) * 0.25, (f32(j) + 0.5) * 0.25).xyz;
            }
        }
        mu *= 0.0625;
        let c00 = c0_bilerp(u0, v0).xyz;
        let c10 = c0_bilerp(u0 + 0.5, v0).xyz;
        let c01 = c0_bilerp(u0, v0 + 0.5).xyz;
        let c11 = c0_bilerp(u0 + 0.5, v0 + 0.5).xyz;
        let res = clamp(mu + (w00 * (c00 - mu) + w10 * (c10 - mu) + w01 * (c01 - mu) + w11 * (c11 - mu)) / norm, vec3<f32>(0.0), vec3<f32>(1.0));
        out_c[idx] = pack_rgba(vec4<f32>(res, 1.0));
    } else {
        var mu = 0.0;
        for (var j = 0; j < 4; j = j + 1) {
            for (var i = 0; i < 4; i = i + 1) {
                mu += s0_bilerp((f32(i) + 0.5) * 0.25, (f32(j) + 0.5) * 0.25);
            }
        }
        mu *= 0.0625;
        let c00 = s0_bilerp(u0, v0);
        let c10 = s0_bilerp(u0 + 0.5, v0);
        let c01 = s0_bilerp(u0, v0 + 0.5);
        let c11 = s0_bilerp(u0 + 0.5, v0 + 0.5);
        out_s[idx] = clamp(mu + (w00 * (c00 - mu) + w10 * (c10 - mu) + w01 * (c01 - mu) + w11 * (c11 - mu)) / norm, 0.0, 1.0);
    }
}

// ---------- Periodic Domain-Warped Marble Mineral Veins (marble_veins) ----------

@compute @workgroup_size(16, 16)
fn op_marble_veins(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let kxf = P.p0.x;
    let kyf = P.p0.y;
    let turb_k = clamp(P.p0.z, 0.0, 2.0);
    let sharp = clamp(P.p0.w, 0.5, 16.0);
    let octs = clamp(P.u_extra.x, 1u, 8u);

    let turb1 = eval_fbm_wgsl(uu, vv, 1u, 3.0, octs, 2.0, 0.55, 0.0, P.dims.z);
    let turb2 = eval_fbm_wgsl(fract1(uu + 0.37), fract1(vv + 0.61), 2u, 6.0, min(octs, 4u), 2.0, 0.52, 0.0, P.dims.z + 733u);

    let phi1 = (uu * kxf + vv * kyf) + (turb1 - 0.5) * turb_k * 2.6 + (turb2 - 0.5) * turb_k * 0.65;
    let v1 = pow(clamp(1.0 - abs(sin(phi1 * PI)), 0.0, 1.0), sharp);

    let phi2 = (uu * kxf * 2.0 - vv * kyf + 0.25) + (turb2 - 0.5) * turb_k * 3.2;
    let v2 = pow(clamp(1.0 - abs(sin(phi2 * PI)), 0.0, 1.0), clamp(sharp * 1.45, 1.0, 20.0));

    out_s[gid.y * P.dims.x + gid.x] = clamp(v1 + 0.45 * v2 * (1.0 - 0.5 * v1), 0.0, 1.0);
}

// ---------- Torus-Periodic Free-Position Shape Splatter (shape_splatter) ----------

@compute @workgroup_size(16, 16)
fn op_shape_splatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let n = clamp(P.u_extra.x, 1u, 256u);
    let shape_id = P.u_extra.y;
    let is_add = P.u_extra.z == 1u;
    let base_r = clamp(P.p0.x, 0.005, 0.35);
    let sc_var = clamp(P.p0.y, 0.0, 0.85);
    let soft = clamp(P.p0.z, 0.01, 0.9);
    let seed = P.dims.z;

    var acc = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let h0 = hash_u32((i + 1u) * 747796405u + seed * 2891336453u + 1u);
        let h1 = hash_u32(h0 + 0x9e3779b9u);
        let h2 = hash_u32(h1 + 0x85ebca6bu);
        let h3 = hash_u32(h2 + 0xc2b2ae35u);
        let h4 = hash_u32(h3 + 0x27d4eb2fu);

        let cx = hash_f32(h0);
        let cy = hash_f32(h1);
        let r = max(base_r * (1.0 + (hash_f32(h2) * 2.0 - 1.0) * sc_var), 0.003);

        var dx = uu - cx;
        if (dx > 0.5) { dx -= 1.0; } else if (dx < -0.5) { dx += 1.0; }
        var dy = vv - cy;
        if (dy > 0.5) { dy -= 1.0; } else if (dy < -0.5) { dy += 1.0; }

        let bound = r * 1.5;
        if (dx * dx + dy * dy > bound * bound) { continue; }

        let ang = hash_f32(h3) * TAU;
        let sa = sin(ang);
        let ca = cos(ang);
        let inv_r = 1.0 / r;
        let lx = (dx * ca + dy * sa) * inv_r;
        let ly = (-dx * sa + dy * ca) * inv_r;

        var sd = 0.0;
        if (shape_id == 1u) {
            sd = max(abs(lx), abs(ly)) - 0.85;
        } else if (shape_id == 2u) {
            sd = (abs(lx) + abs(ly)) - 1.0;
        } else if (shape_id == 3u) {
            let asp = 0.74 + 0.52 * hash_f32(h4);
            let ex = lx * asp;
            let ey = ly / asp;
            let a = atan2(ey, ex);
            let ph1 = hash_f32(h0 ^ 0x517cc1b7u) * TAU;
            let ph2 = hash_f32(h1 ^ 0x27d4eb2fu) * TAU;
            let r_peb = 0.88 + 0.08 * cos(a * 2.0 + ph1) + 0.06 * sin(a * 3.0 + ph2);
            sd = sqrt(ex * ex + ey * ey) - r_peb;
        } else {
            sd = sqrt(lx * lx + ly * ly) - 1.0;
        }

        let m = 1.0 - smoothstep(-soft, soft, sd);
        if (m <= 1e-4) { continue; }
        let lum = 0.78 + 0.22 * hash_f32(h4 ^ 0x9e3779b9u);
        let val = clamp(m * lum, 0.0, 1.0);
        if (is_add) {
            acc = min(acc + val, 1.0);
        } else if (val > acc) {
            acc = val;
        }
    }
    out_s[gid.y * P.dims.x + gid.x] = clamp(acc, 0.0, 1.0);
}

// ---------- 3-Way Shadows / Midtones / Highlights Color Balance (color_balance) ----------

@compute @workgroup_size(16, 16)
fn op_color_balance(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let p = clamp(unpack_rgba(in_c0[idx]).xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let l = clamp(0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z, 0.0, 1.0);
    let st = clamp(1.0 - 2.0 * l, 0.0, 1.0);
    let ws = st * st;
    let wm = 4.0 * l * (1.0 - l);
    let ht = clamp(2.0 * l - 1.0, 0.0, 1.0);
    let wh = ht * ht;

    let sh = clamp(P.p0.xyz, vec3<f32>(-1.0), vec3<f32>(1.0));
    let md = clamp(P.p1.xyz, vec3<f32>(-1.0), vec3<f32>(1.0));
    let hi = clamp(P.p2.xyz, vec3<f32>(-1.0), vec3<f32>(1.0));

    var res = clamp(p + sh * ws + md * wm + hi * wh, vec3<f32>(0.0), vec3<f32>(1.0));
    if (P.p0.w > 0.5) {
        let nl = 0.2126 * res.x + 0.7152 * res.y + 0.0722 * res.z;
        if (nl > 1e-4) {
            let sc = clamp(l / nl, 0.2, 5.0);
            res = clamp(res * sc, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }
    out_c[idx] = pack_rgba(vec4<f32>(res, 1.0));
}

// ---------- Downhill + Gravity Semi-Lagrangian Flow Advection (flow_warp) ----------

@compute @workgroup_size(16, 16)
fn op_flow_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let is_col = P.dims.w == 1u;
    let st = clamp(P.p0.x, 0.0, 0.25);
    let grav = clamp(P.p0.y, -2.0, 2.0);
    let n_steps = clamp(P.u_extra.x, 1u, 16u);
    let step_len = st / f32(n_steps);
    let eps = 0.005;
    let inv_2eps = 1.0 / (2.0 * eps);

    var cu = f32(gid.x) / f32(P.dims.x);
    var cv = f32(gid.y) / f32(P.dims.y);
    var wsum = 1.0;
    var w_cur = 1.0;

    if (is_col) {
        var acc = c0_bilerp(cu, cv).xyz;
        for (var s = 0u; s < n_steps; s = s + 1u) {
            let gx = (s1_bilerp(cu + eps, cv) - s1_bilerp(cu - eps, cv)) * inv_2eps;
            let gy = (s1_bilerp(cu, cv + eps) - s1_bilerp(cu, cv - eps)) * inv_2eps;
            var vx = gx;
            var vy = gy - grav;
            let mag = sqrt(vx * vx + vy * vy);
            if (mag > 1.0) { vx /= mag; vy /= mag; }
            cu = fract1(cu + vx * step_len);
            cv = fract1(cv + vy * step_len);
            w_cur *= 0.78;
            acc += c0_bilerp(cu, cv).xyz * w_cur;
            wsum += w_cur;
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc / wsum, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        var acc = s0_bilerp(cu, cv);
        for (var s = 0u; s < n_steps; s = s + 1u) {
            let gx = (s1_bilerp(cu + eps, cv) - s1_bilerp(cu - eps, cv)) * inv_2eps;
            let gy = (s1_bilerp(cu, cv + eps) - s1_bilerp(cu, cv - eps)) * inv_2eps;
            var vx = gx;
            var vy = gy - grav;
            let mag = sqrt(vx * vx + vy * vy);
            if (mag > 1.0) { vx /= mag; vy /= mag; }
            cu = fract1(cu + vx * step_len);
            cv = fract1(cv + vy * step_len);
            w_cur *= 0.78;
            acc += s0_bilerp(cu, cv) * w_cur;
            wsum += w_cur;
        }
        out_s[idx] = clamp(acc / wsum, 0.0, 1.0);
    }
}

// ---------- Seamless Periodic Overlapping Shingles / Scales Generator (scales) ----------

@compute @workgroup_size(16, 16)
fn op_scales(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let nx = i32(clamp(P.u_extra.x, 2u, 64u));
    let ny = i32((clamp(P.u_extra.y, 2u, 64u) + 1u) & (~1u));
    let out_id = P.u_extra.z == 1u;
    let ov = clamp(P.p0.x, 0.0, 0.8);
    let bev = clamp(P.p0.y, 0.02, 0.8);
    let jit = clamp(P.p0.z, 0.0, 0.45);
    let seed = P.dims.z;

    let gx = uu * f32(nx);
    let gy = vv * f32(ny);
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    let hw = 0.5 + ov * 0.22;
    let hh = 0.5 + ov * 0.85;

    var best_layer = -1e9;
    var best_h = 0.0;
    var best_id = 0.0;

    for (var oy = -2; oy <= 1; oy = oy + 1) {
        let ry = cy + oy;
        let ry_w = rem_i32(ry, ny);
        let row_off = select(0.0, 0.5, (ry_w & 1) != 0);
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let rx = cx + ox;
            let rx_w = rem_i32(rx, nx);
            let h0 = hash2(rx_w, ry_w, seed);
            let h1 = hash_u32(h0 + 0x9e3779b9u);
            let h2 = hash_u32(h1 + 0x85ebca6bu);
            let h3 = hash_u32(h2 + 0xc2b2ae35u);

            let jx = (hash_f32(h0) - 0.5) * jit;
            let jy = (hash_f32(h1) - 0.5) * jit * 0.65;
            let center_x = f32(rx) + 0.5 + row_off + jx;
            let center_y = f32(ry) + 0.5 + jy;

            let px = (gx - center_x) / hw;
            let py = (gy - center_y) / hh;

            var sd = 0.0;
            if (py >= 0.0) {
                sd = sqrt(px * px + py * py) - 1.0;
            } else {
                sd = max(abs(px) - 1.0, -py - 1.0);
            }

            if (sd < 0.0) {
                let layer_z = -f32(oy) + hash_f32(h3) * 0.05;
                if (layer_z > best_layer) {
                    best_layer = layer_z;
                    let bev_m = smoothstep(0.0, bev, -sd);
                    let tilt = 0.42 + 0.50 * clamp((py + 1.0) * 0.5, 0.0, 1.0);
                    let rand_h = (hash_f32(h2) - 0.5) * 0.14;
                    best_h = clamp((tilt + rand_h) * (0.30 + 0.70 * bev_m), 0.0, 1.0);
                    best_id = hash_f32(hash_u32(h0 ^ 0x517cc1b7u));
                }
            }
        }
    }

    out_s[gid.y * P.dims.x + gid.x] = select(best_h, best_id, out_id);
}

// ---------- CNC Precision Machined Knurling (knurling) ----------

@compute @workgroup_size(16, 16)
fn op_knurling(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let nx = f32(clamp(P.u_extra.x, 2u, 128u));
    let ny = f32(clamp(P.u_extra.y, 2u, 128u));
    let is_straight = P.u_extra.z == 1u;
    let ft = clamp(P.p0.x, 0.0, 0.85);
    let bev = clamp(P.p0.y, 0.05, 0.95);

    var d = 0.0;
    if (is_straight) {
        let fx = fract1(uu * nx);
        d = abs(fx - 0.5) * 2.0;
    } else {
        let gx = fract1(uu * nx + vv * ny);
        let gy = fract1(uu * nx - vv * ny);
        d = max(abs(gx - 0.5) * 2.0, abs(gy - 0.5) * 2.0);
    }

    let p = ft;
    let slope = max((1.0 - p) * bev, 1e-4);
    let raw = 1.0 - clamp((d - p) / slope, 0.0, 1.0);
    let sm_val = raw * raw * (3.0 - 2.0 * raw);
    out_s[gid.y * P.dims.x + gid.x] = clamp(0.7 * raw + 0.3 * sm_val, 0.0, 1.0);
}

// ---------- Periodic Refractive Caustics Network (caustics) ----------

fn caustics_vor_edge(pu: f32, pv: f32, n: i32, s: u32) -> f32 {
    let gx = fract1(pu) * f32(n);
    let gy = fract1(pv) * f32(n);
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    let fx = gx - f32(cx);
    let fy = gy - f32(cy);
    var f1 = 1e9;
    var f2 = 1e9;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let nx = rem_i32(cx + ox, n);
            let ny = rem_i32(cy + oy, n);
            let h0 = hash2(nx, ny, s);
            let h1 = hash_u32(h0 + 0x9e3779b9u);
            let px = f32(ox) + 0.1 + 0.8 * hash_f32(h0);
            let py = f32(oy) + 0.1 + 0.8 * hash_f32(h1);
            let d = sqrt((px - fx) * (px - fx) + (py - fy) * (py - fy));
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return clamp(f2 - f1, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_caustics(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu0 = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv0 = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let base_sc = round(clamp(P.p0.x, 2.0, 32.0));
    let sharp = clamp(P.p0.y, 0.8, 16.0);
    let dist = clamp(P.p0.z, 0.0, 1.0);
    let octs = clamp(P.u_extra.x, 1u, 4u);
    let seed = P.dims.z;

    var uu = uu0;
    var vv = vv0;
    if (dist > 1e-4) {
        let wx = torus_simplex(uu0, vv0, 3.0, seed + 17u) - 0.5;
        let wy = torus_simplex(fract1(uu0 + 0.41), fract1(vv0 + 0.67), 3.0, seed + 53u) - 0.5;
        uu = fract1(uu0 + wx * dist * 0.08);
        vv = fract1(vv0 + wy * dist * 0.08);
    }

    var sum = 0.0;
    var wsum = 0.0;
    var amp = 1.0;
    for (var o = 0u; o < octs; o = o + 1u) {
        let n = i32(clamp(base_sc * f32(1u << o), 2.0, 64.0));
        let os = seed + o * 1009u;
        let e1 = caustics_vor_edge(uu, vv, n, os);
        let e2 = caustics_vor_edge(fract1(uu + 0.31), fract1(vv + 0.57), n, os + 131u);
        let r1 = pow(1.0 - e1, sharp);
        let r2 = pow(1.0 - e2, sharp);
        let layer = min(r1 + 0.55 * r2, 1.0);
        sum += layer * amp;
        wsum += amp;
        amp *= 0.52;
    }
    out_s[gid.y * P.dims.x + gid.x] = clamp(sum / max(wsum, 1e-5), 0.0, 1.0);
}

// ---------- Periodic Voronoi Crystal Facets / Hammered Metal (crystal_facets) ----------

@compute @workgroup_size(16, 16)
fn op_crystal_facets(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let n = i32(round(clamp(P.p0.x, 2.0, 64.0)));
    let jit = clamp(P.p0.y, 0.0, 1.0);
    let tlt = clamp(P.p0.z, 0.0, 1.5);
    let seed = P.dims.z;

    let gx = uu * f32(n);
    let gy = vv * f32(n);
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    let fx = gx - f32(cx);
    let fy = gy - f32(cy);

    var best_d2 = 1e9;
    var best_dx = 0.0;
    var best_dy = 0.0;
    var best_h0 = 0u;

    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let nx = rem_i32(cx + ox, n);
            let ny = rem_i32(cy + oy, n);
            let h0 = hash2(nx, ny, seed);
            let h1 = hash_u32(h0 + 0x9e3779b9u);
            let px = f32(ox) + 0.5 + (hash_f32(h0) - 0.5) * jit;
            let py = f32(oy) + 0.5 + (hash_f32(h1) - 0.5) * jit;
            let dx = fx - px;
            let dy = fy - py;
            let d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_dx = dx;
                best_dy = dy;
                best_h0 = h0;
            }
        }
    }

    let h2 = hash_u32(best_h0 + 0x85ebca6bu);
    let h3 = hash_u32(h2 + 0xc2b2ae35u);
    let h4 = hash_u32(h3 + 0x27d4eb2fu);
    let base_h = 0.28 + 0.44 * hash_f32(h2);
    let ang = hash_f32(h3) * TAU;
    let slope = (0.3 + 0.7 * hash_f32(h4)) * tlt * 0.65;
    out_s[gid.y * P.dims.x + gid.x] = clamp(base_h + (best_dx * cos(ang) + best_dy * sin(ang)) * slope, 0.0, 1.0);
}

// ---------- Controllable-Width Scharr Edge / Seam Mask (edge_mask) ----------

@compute @workgroup_size(16, 16)
fn op_edge_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let is_col = P.dims.w == 1u;
    let inv = P.u_extra.x == 1u;
    let r_px = clamp(P.p0.x, 0.5, 8.0);
    let thr = clamp(P.p0.y, 0.001, 0.99);
    let soft = clamp(P.p0.z, 0.002, 0.5);
    let lo = max(thr - soft * 0.5, 0.0);
    let hi = min(lo + max(soft, 1e-4), 1.0);
    let inv_span = 1.0 / max(hi - lo, 1e-5);

    let inv_w = 1.0 / f32(P.dims.x);
    let inv_h = 1.0 / f32(P.dims.y);
    let u = f32(gid.x) * inv_w;
    let v = f32(gid.y) * inv_h;
    let du = r_px * inv_w;
    let dv = r_px * inv_h;

    var mag = 0.0;
    if (is_col) {
        let tl = c0_bilerp(u - du, v - dv).xyz;
        let t = c0_bilerp(u, v - dv).xyz;
        let tr = c0_bilerp(u + du, v - dv).xyz;
        let l = c0_bilerp(u - du, v).xyz;
        let ri = c0_bilerp(u + du, v).xyz;
        let bl = c0_bilerp(u - du, v + dv).xyz;
        let b = c0_bilerp(u, v + dv).xyz;
        let br = c0_bilerp(u + du, v + dv).xyz;
        let gx = (3.0 * tr + 10.0 * ri + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (1.0 / 32.0);
        let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * t - 3.0 * tr) * (1.0 / 32.0);
        mag = sqrt(dot(gx, gx) + dot(gy, gy));
    } else {
        let tl = s0_bilerp(u - du, v - dv);
        let t = s0_bilerp(u, v - dv);
        let tr = s0_bilerp(u + du, v - dv);
        let l = s0_bilerp(u - du, v);
        let ri = s0_bilerp(u + du, v);
        let bl = s0_bilerp(u - du, v + dv);
        let b = s0_bilerp(u, v + dv);
        let br = s0_bilerp(u + du, v + dv);
        let gx = (3.0 * tr + 10.0 * ri + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (1.0 / 32.0);
        let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * t - 3.0 * tr) * (1.0 / 32.0);
        mag = sqrt(gx * gx + gy * gy);
    }

    let tt = clamp((mag - lo) * inv_span, 0.0, 1.0);
    let m = tt * tt * (3.0 - 2.0 * tt);
    out_s[idx] = select(m, 1.0 - m, inv);
}

// ---------- Seamless Periodic Herringbone Plank / Brick Layout (herringbone) ----------

@compute @workgroup_size(16, 16)
fn op_herringbone(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let sc = i32(clamp(P.u_extra.x, 1u, 16u));
    let r = i32(clamp(P.u_extra.y, 2u, 6u));
    let out_mode = P.u_extra.z;
    let period = 2 * r;
    let grid = sc * period;

    let gx = uu * f32(grid);
    let gy = vv * f32(grid);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);

    let m = rem_i32(ix + iy, period);
    var px = 0;
    var py = 0;
    var d_edge = 0.0;
    var orient = 0.0;
    if (m < r) {
        let lx = f32(m) + fx;
        let d_long = min(lx, f32(r) - lx);
        let d_short = min(fy, 1.0 - fy);
        px = rem_i32(ix - m, grid);
        py = rem_i32(iy, grid);
        d_edge = min(d_short, d_long);
        orient = 0.0;
    } else {
        let k = m - r;
        let ly = f32(k) + fy;
        let d_long = min(ly, f32(r) - ly);
        let d_short = min(fx, 1.0 - fx);
        px = rem_i32(ix, grid);
        py = rem_i32(iy - k, grid);
        d_edge = min(d_short, d_long);
        orient = 1.0;
    }

    let idx = gid.y * P.dims.x + gid.x;
    if (out_mode == 2u) {
        out_s[idx] = orient;
        return;
    }
    let h0 = hash2(px, py, P.dims.z);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }
    let g = clamp(P.p0.x, 0.0, 0.35) * 0.5;
    let b = clamp(P.p0.y, 0.01, 0.45);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}

// ---------- Directional Normal + Crevice Dust / Snow / Moss Mask (dust_accumulate) ----------

@compute @workgroup_size(16, 16)
fn op_dust_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let az = P.p0.x * (PI / 180.0);
    let t = clamp(P.p0.y, 0.0, 1.0);
    let dx = cos(az) * t;
    let dy = -sin(az) * t;
    let dz = sqrt(max(1.0 - t * t, 0.0));
    let con = clamp(P.p0.z, 0.2, 8.0);
    let cb = clamp(P.p0.w, 0.0, 1.0);
    let max_dim = max(P.dims.x, P.dims.y);
    let st = 6.0 * max(sqrt(f32(max_dim) / 512.0), 0.5);
    let r = clamp(i32(max_dim) / 64, 1, 8);

    let tl = s0_wrap(xi - 1, yi - 1);
    let top = s0_wrap(xi, yi - 1);
    let tr = s0_wrap(xi + 1, yi - 1);
    let l = s0_wrap(xi - 1, yi);
    let c = s0_wrap(xi, yi);
    let ri = s0_wrap(xi + 1, yi);
    let bl = s0_wrap(xi - 1, yi + 1);
    let b = s0_wrap(xi, yi + 1);
    let br = s0_wrap(xi + 1, yi + 1);

    let gx = (3.0 * tr + 10.0 * ri + 3.0 * br - 3.0 * tl - 10.0 * l - 3.0 * bl) * (st / 32.0);
    let gy = (3.0 * bl + 10.0 * b + 3.0 * br - 3.0 * tl - 10.0 * top - 3.0 * tr) * (st / 32.0);
    let inv_len = 1.0 / sqrt(gx * gx + gy * gy + 1.0);
    let align = clamp((-gx * dx - gy * dy + dz) * inv_len, 0.0, 1.0);

    let avg = 0.125 * (
        s0_wrap(xi - r, yi) + s0_wrap(xi + r, yi) +
        s0_wrap(xi, yi - r) + s0_wrap(xi, yi + r) +
        s0_wrap(xi - r, yi - r) + s0_wrap(xi + r, yi - r) +
        s0_wrap(xi - r, yi + r) + s0_wrap(xi + r, yi + r)
    );
    let crevice = clamp((avg - c) * 4.0 + 0.5, 0.0, 1.0);
    let raw = align * (1.0 - cb * 0.45) + crevice * (cb * 0.55);
    out_s[gid.y * P.dims.x + gid.x] = clamp((raw - 0.5) * con + 0.5, 0.0, 1.0);
}

// ---------- Multi-Source Toroidal Interference Ripples (ripple) ----------

@compute @workgroup_size(16, 16)
fn op_ripple(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let n = clamp(P.u_extra.x, 1u, 12u);
    let freq = clamp(P.p0.x, 1.0, 64.0);
    let dec = clamp(P.p0.y, 0.0, 4.0);
    let phase = P.p0.z;

    var acc = 0.0;
    for (var k = 0u; k < n; k = k + 1u) {
        let h0 = hash2(i32(k) * 17 + 3, 29, P.dims.z + 731u);
        let h1 = hash_u32(h0 + 0x9e3779b9u);
        let su = hash_f32(h0);
        let sv = hash_f32(h1);
        let du = fract1(uu - su + 0.5) - 0.5;
        let dv = fract1(vv - sv + 0.5) - 0.5;
        let d = sqrt(du * du + dv * dv);
        let win = 1.0 - smoothstep(0.38, 0.50, d);
        let env = exp(-d * dec * 4.0) * win;
        acc += cos(d * freq * TAU - phase) * env;
    }
    let norm = max(sqrt(f32(n)), 1.0);
    out_s[gid.y * P.dims.x + gid.x] = clamp(0.5 + 0.5 * (acc / norm), 0.0, 1.0);
}

// ---------- Color Channel Swizzle / Extract / Invert / Gain (channel_mix) ----------

fn pick_channel_mix_wgsl(c: vec4<f32>, mode: u32) -> f32 {
    let luma = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    switch (mode) {
        case 0u: { return c.x; }
        case 1u: { return c.y; }
        case 2u: { return c.z; }
        case 3u: { return luma; }
        case 4u: { return 1.0 - c.x; }
        case 5u: { return 1.0 - c.y; }
        case 6u: { return 1.0 - c.z; }
        case 7u: { return 1.0 - luma; }
        case 8u: { return 0.0; }
        default: { return 1.0; }
    }
}

@compute @workgroup_size(16, 16)
fn op_channel_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    var p = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (P.dims.w == 1u) {
        p = unpack_rgba(in_c0[idx]);
    } else {
        let v = in_s0[idx];
        p = vec4<f32>(v, v, v, 1.0);
    }
    let gr = clamp(P.p0.x, 0.0, 4.0);
    let gg = clamp(P.p0.y, 0.0, 4.0);
    let gb = clamp(P.p0.z, 0.0, 4.0);
    let ro = clamp(pick_channel_mix_wgsl(p, P.u_extra.x) * gr, 0.0, 1.0);
    let go = clamp(pick_channel_mix_wgsl(p, P.u_extra.y) * gg, 0.0, 1.0);
    let bo = clamp(pick_channel_mix_wgsl(p, P.u_extra.z) * gb, 0.0, 1.0);
    out_c[idx] = pack_rgba(vec4<f32>(ro, go, bo, 1.0));
}

// ---------- Toroidal Impact Craters / Cast-Iron Pits (crater) ----------

@compute @workgroup_size(16, 16)
fn op_crater(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let n = clamp(P.u_extra.x, 1u, 128u);
    let rad = clamp(P.p0.x, 0.01, 0.35);
    let sv = clamp(P.p0.y, 0.0, 0.85);
    let rh = clamp(P.p0.z, 0.0, 1.0);
    let dep = clamp(P.p0.w, 0.05, 1.0);

    var acc = 0.0;
    for (var k = 0u; k < n; k = k + 1u) {
        let h0 = hash2(i32(k) * 23 + 11, 37, P.dims.z + 571u);
        let h1 = hash_u32(h0 + 0x9e3779b9u);
        let h2 = hash_u32(h1 + 0x85ebca6bu);
        let cu = hash_f32(h0);
        let cv = hash_f32(h1);
        let rk = clamp(rad * (1.0 - sv * (0.5 - hash_f32(h2)) * 2.0), 0.008, 0.42);
        let du = fract1(uu - cu + 0.5) - 0.5;
        let dv = fract1(vv - cv + 0.5) - 0.5;
        let d = sqrt(du * du + dv * dv);
        let t = d / rk;
        if (t < 1.5) {
            let bowl = select(0.0, -dep * 0.52 * (1.0 - t * t), t < 1.0);
            let ru = (t - 1.0) / 0.35;
            let rim = rh * 0.42 * exp(-ru * ru) * (1.0 - smoothstep(1.15, 1.50, t));
            acc += bowl + rim;
        }
    }
    out_s[gid.y * P.dims.x + gid.x] = clamp(0.55 + acc, 0.0, 1.0);
}

// ---------- Exact Periodic Hexagonal Honeycomb Tiles (hex_tile) ----------

@compute @workgroup_size(16, 16)
fn op_hex_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let hex_y = 0.8660254;
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let cols = i32(clamp(P.u_extra.x, 2u, 64u));
    let raw_r = max(i32(round(f32(cols) / hex_y)), 2);
    let rows = max((raw_r + 1) & (~1), 2);
    let out_mode = P.u_extra.y;

    let px = uu * f32(cols);
    let py = vv * f32(rows);
    let rx = i32(floor(px));
    let ry = i32(floor(py));
    let sy = py * hex_y;

    var best_d2 = 1e9;
    var best_wx = 0;
    var best_wy = 0;
    var best_cx = 0.0;
    var best_cy = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let cy_i = ry + dy;
        let wy = rem_i32(cy_i, rows);
        let shift = select(0.0, 0.5, (wy & 1) == 1);
        let hy = (f32(cy_i) + 0.5) * hex_y;
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx_i = rx + dx;
            let hx = f32(cx_i) + shift + 0.5;
            let ddx = hx - px;
            let ddy = hy - sy;
            let d2 = ddx * ddx + ddy * ddy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_wx = rem_i32(cx_i, cols);
                best_wy = wy;
                best_cx = hx;
                best_cy = hy;
            }
        }
    }

    let idx = gid.y * P.dims.x + gid.x;
    let h0 = hash2(best_wx, best_wy, P.dims.z);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }

    var min_edge = 1e9;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let cy_i = ry + dy;
        let wy = rem_i32(cy_i, rows);
        let shift = select(0.0, 0.5, (wy & 1) == 1);
        let hy = (f32(cy_i) + 0.5) * hex_y;
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx_i = rx + dx;
            let hx = f32(cx_i) + shift + 0.5;
            let bx = hx - best_cx;
            let by = hy - best_cy;
            let bl2 = bx * bx + by * by;
            if (bl2 > 1e-4) {
                let bl = sqrt(bl2);
                let mx = 0.5 * (best_cx + hx) - px;
                let my = 0.5 * (best_cy + hy) - sy;
                let ed = (mx * bx + my * by) / bl;
                if (ed < min_edge) {
                    min_edge = ed;
                }
            }
        }
    }

    let norm_dist = clamp(min_edge * 2.0, 0.0, 1.0);
    if (out_mode == 2u) {
        out_s[idx] = norm_dist;
        return;
    }
    let g = clamp(P.p0.x, 0.0, 0.35);
    let b = clamp(P.p0.y, 0.01, 0.5);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.90 + 0.10 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}

// ---------- Exact Periodic Equilateral Triangular Mosaic (tri_tile) ----------

@compute @workgroup_size(16, 16)
fn op_tri_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let tri_y = 0.8660254;
    let uu = fract1((f32(gid.x) + 0.5) / f32(P.dims.x));
    let vv = fract1((f32(gid.y) + 0.5) / f32(P.dims.y));
    let cols = i32(clamp(P.u_extra.x, 2u, 64u));
    let raw_r = max(i32(round(f32(cols) / tri_y)), 2);
    let rows = max((raw_r + 1) & (~1), 2);
    let out_mode = P.u_extra.y;

    let py = vv * f32(rows);
    let ry = i32(floor(py));
    let wy = rem_i32(ry, rows);
    let fy = py - f32(ry);

    let shift = select(0.0, 0.5, (wy & 1) == 1);
    let px = uu * f32(cols) + shift;
    let rx = i32(floor(px));
    let fx = px - f32(rx);

    var wx = rem_i32(rx, cols);
    var sub = 0;
    var lx = fx;
    var ly = fy;
    if (fx < 0.5 * fy) {
        wx = rem_i32(rx - 1, cols);
        sub = 1;
        lx = fx + 0.5;
        ly = 1.0 - fy;
    } else if (fx > 1.0 - 0.5 * fy) {
        wx = rem_i32(rx, cols);
        sub = 1;
        lx = fx - 0.5;
        ly = 1.0 - fy;
    }

    let idx = gid.y * P.dims.x + gid.x;
    let h0 = hash2(wx * 2 + sub, wy, P.dims.z);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }

    let e0 = ly;
    let e1 = lx - 0.5 * ly;
    let e2 = 1.0 - lx - 0.5 * ly;
    let norm_dist = clamp(3.0 * min(e0, min(e1, e2)), 0.0, 1.0);
    if (out_mode == 2u) {
        out_s[idx] = norm_dist;
        return;
    }

    let g = clamp(P.p0.x, 0.0, 0.35);
    let b = clamp(P.p0.y, 0.01, 0.5);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}

// ---------- Periodic Sub-Pixel Chromatic Dispersion Shift (chromatic_shift) ----------

@compute @workgroup_size(16, 16)
fn op_chromatic_shift(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = f32(gid.x) / f32(P.dims.x);
    let v = f32(gid.y) / f32(P.dims.y);
    let off = clamp(P.p0.x, -0.25, 0.25);
    let rad = P.p0.y * (PI / 180.0);
    let du = cos(rad) * off;
    let dv = sin(rad) * off;
    let idx = gid.y * P.dims.x + gid.x;
    if (P.dims.w == 1u) {
        let cr = c0_bilerp(u + du, v + dv).x;
        let cg = c0_bilerp(u, v).y;
        let cb = c0_bilerp(u - du, v - dv).z;
        out_c[idx] = pack_rgba(vec4<f32>(clamp(cr, 0.0, 1.0), clamp(cg, 0.0, 1.0), clamp(cb, 0.0, 1.0), 1.0));
    } else {
        let cr = s0_bilerp(u + du, v + dv);
        let cg = s0_bilerp(u, v);
        let cb = s0_bilerp(u - du, v - dv);
        out_c[idx] = pack_rgba(vec4<f32>(clamp(cr, 0.0, 1.0), clamp(cg, 0.0, 1.0), clamp(cb, 0.0, 1.0), 1.0));
    }
}

// ---------- Seamless Periodic Toroidal Vortex Distortion (swirl) ----------

@compute @workgroup_size(16, 16)
fn op_swirl(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let u = f32(gid.x) / f32(P.dims.x);
    let v = f32(gid.y) / f32(P.dims.y);
    let st = clamp(P.p0.x, -25.0, 25.0);
    let r = clamp(P.p0.y, 0.02, 0.50);
    let cx = P.p0.z;
    let cy = P.p0.w;
    let tn = f32(clamp(P.u_extra.x, 1u, 8u));
    let inv_tn = 1.0 / tn;

    let lu = fract1(u * tn - cx + 0.5) - 0.5;
    let lv = fract1(v * tn - cy + 0.5) - 0.5;
    let d = sqrt(lu * lu + lv * lv);
    var su = u;
    var sv = v;
    if (d < r) {
        let q = clamp(1.0 - d / r, 0.0, 1.0);
        let w = q * q * (3.0 - 2.0 * q);
        let ang = st * w;
        let sa = sin(ang);
        let ca = cos(ang);
        let rlu = lu * ca - lv * sa;
        let rlv = lu * sa + lv * ca;
        su = u + (rlu - lu) * inv_tn;
        sv = v + (rlv - lv) * inv_tn;
    }

    let idx = gid.y * P.dims.x + gid.x;
    if (P.dims.w == 1u) {
        let p = c0_bilerp(su, sv);
        out_c[idx] = pack_rgba(vec4<f32>(clamp(p.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        out_s[idx] = clamp(s0_bilerp(su, sv), 0.0, 1.0);
    }
}

// ---------- Directional Bas-Relief / Embossing Filter (emboss) ----------

@compute @workgroup_size(16, 16)
fn op_emboss(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let inv_w = 1.0 / f32(P.dims.x);
    let inv_h = 1.0 / f32(P.dims.y);
    let u = f32(gid.x) * inv_w;
    let v = f32(gid.y) * inv_h;
    let rad = P.p0.x * (PI / 180.0);
    let du = cos(rad) * inv_w;
    let dv = sin(rad) * inv_h;
    let st = clamp(P.p0.y, 0.0, 16.0) * 0.25;
    let b = clamp(P.p0.z, 0.0, 1.0);
    let hf = s0_bilerp(u + du, v + dv);
    let hb = s0_bilerp(u - du, v - dv);
    out_s[gid.y * P.dims.x + gid.x] = clamp(b + (hf - hb) * st, 0.0, 1.0);
}

// ---------- Color Slope Blur (slope_blur Color path) ----------

@compute @workgroup_size(16, 16)
fn op_slope_blur_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let w_f = f32(P.dims.x);
    let h_f = f32(P.dims.y);
    let inv_w = 1.0 / w_f;
    let inv_h = 1.0 / h_f;
    let steps = clamp(P.u_extra.x, 2u, 32u);
    let step_scale = (P.p0.x / f32(steps)) * 10.0;
    let mode = P.dims.w;
    var cur_u = (f32(gid.x) + 0.5) * inv_w;
    var cur_v = (f32(gid.y) + 0.5) * inv_h;
    let idx = gid.y * P.dims.x + gid.x;
    var acc = unpack_rgba(in_c0[idx]).xyz;

    for (var s = 0u; s < steps; s = s + 1u) {
        let sx = i32(floor(fract1(cur_u) * w_f));
        let sy = i32(floor(fract1(cur_v) * h_f));
        let gx = s1_wrap(sx + 1, sy) - s1_wrap(sx - 1, sy);
        let gy = s1_wrap(sx, sy + 1) - s1_wrap(sx, sy - 1);
        cur_u += gx * step_scale;
        cur_v += gy * step_scale;
        let sv = c0_bilerp(cur_u, cur_v).xyz;
        if (mode == 0u) { acc = min(acc, sv); }
        else if (mode == 1u) { acc = max(acc, sv); }
        else { acc += sv; }
    }
    if (mode == 2u) { acc /= f32(steps + 1u); }
    out_c[idx] = pack_rgba(vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// ---------- Mask-Driven Variable-Radius Isotropic Blur (non_uniform_blur) ----------

@compute @workgroup_size(16, 16)
fn op_non_uniform_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let max_r = clamp(P.p0.x, 0.0, 24.0);
    let r_px = clamp(in_s1[idx], 0.0, 1.0) * max_r;
    let inv_w = 1.0 / f32(P.dims.x);
    let inv_h = 1.0 / f32(P.dims.y);
    let u = f32(gid.x) * inv_w;
    let v = f32(gid.y) * inv_h;
    let rx = r_px * inv_w;
    let ry = r_px * inv_h;

    if (P.dims.w == 1u) {
        let center = unpack_rgba(in_c0[idx]).xyz;
        if (r_px <= 1e-4) {
            out_c[idx] = pack_rgba(vec4<f32>(clamp(center, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
            return;
        }
        var acc = center;
        var wsum = 1.0;
        for (var r_idx = 0u; r_idx < 3u; r_idx = r_idx + 1u) {
            var rr = 0.35;
            if (r_idx == 1u) { rr = 0.70; } else if (r_idx == 2u) { rr = 1.00; }
            let t = rr / 0.52;
            let wt = exp(-0.5 * t * t);
            let base_a = f32(r_idx) * (PI / 12.0);
            for (var k = 0u; k < 8u; k = k + 1u) {
                let ang = base_a + f32(k) * (TAU / 8.0);
                let du = cos(ang) * rr * rx;
                let dv = sin(ang) * rr * ry;
                acc += c0_bilerp(u + du, v + dv).xyz * wt;
                wsum += wt;
            }
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc / wsum, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        let center = in_s0[idx];
        if (r_px <= 1e-4) {
            out_s[idx] = clamp(center, 0.0, 1.0);
            return;
        }
        var acc = center;
        var wsum = 1.0;
        for (var r_idx = 0u; r_idx < 3u; r_idx = r_idx + 1u) {
            var rr = 0.35;
            if (r_idx == 1u) { rr = 0.70; } else if (r_idx == 2u) { rr = 1.00; }
            let t = rr / 0.52;
            let wt = exp(-0.5 * t * t);
            let base_a = f32(r_idx) * (PI / 12.0);
            for (var k = 0u; k < 8u; k = k + 1u) {
                let ang = base_a + f32(k) * (TAU / 8.0);
                let du = cos(ang) * rr * rx;
                let dv = sin(ang) * rr * ry;
                acc += s0_bilerp(u + du, v + dv) * wt;
                wsum += wt;
            }
        }
        out_s[idx] = clamp(acc / wsum, 0.0, 1.0);
    }
}

// ---------- Mask-Driven Variable-Length Directional Blur (non_uniform_dir_blur) ----------

@compute @workgroup_size(16, 16)
fn op_non_uniform_dir_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let rad = P.p0.x * (PI / 180.0);
    let dir_u = cos(rad);
    let dir_v = sin(rad);
    let eff_len = clamp(in_s1[idx], 0.0, 1.0) * clamp(P.p0.y, 0.0, 0.25);
    let n = clamp(P.u_extra.x, 3u, 48u);
    let inv_nm1 = 1.0 / f32(n - 1u);
    let u = f32(gid.x) / f32(P.dims.x);
    let v = f32(gid.y) / f32(P.dims.y);

    if (P.dims.w == 1u) {
        if (eff_len <= 1e-6) {
            let p = unpack_rgba(in_c0[idx]).xyz;
            out_c[idx] = pack_rgba(vec4<f32>(clamp(p, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
            return;
        }
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let t = f32(i) * inv_nm1 * 2.0 - 1.0;
            let wt = exp(-2.0 * t * t);
            acc += c0_bilerp(u + dir_u * eff_len * t, v + dir_v * eff_len * t).xyz * wt;
            wsum += wt;
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc / max(wsum, 1e-6), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        if (eff_len <= 1e-6) {
            out_s[idx] = clamp(in_s0[idx], 0.0, 1.0);
            return;
        }
        var acc = 0.0;
        var wsum = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let t = f32(i) * inv_nm1 * 2.0 - 1.0;
            let wt = exp(-2.0 * t * t);
            acc += s0_bilerp(u + dir_u * eff_len * t, v + dir_v * eff_len * t) * wt;
            wsum += wt;
        }
        out_s[idx] = clamp(acc / max(wsum, 1e-6), 0.0, 1.0);
    }
}

// ---------- Seamless French Chevron Parquet / Tile Generator (chevron) ----------

@compute @workgroup_size(16, 16)
fn op_chevron(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let c = i32(clamp(P.u_extra.x, 1u, 32u));
    let r = i32(clamp(P.u_extra.y, 1u, 64u));
    let out_mode = P.u_extra.z;
    let sl = clamp(P.p0.x, 0.1, 4.0);
    let g = clamp(P.p0.y, 0.0, 0.35);
    let b = clamp(P.p0.z, 0.01, 0.45);
    let seed = P.dims.z;

    let gx = uu * f32(2 * c);
    let col_raw = i32(floor(gx));
    let col = ((col_raw % (2 * c)) + (2 * c)) % (2 * c);
    let fx = gx - f32(col_raw);
    let side = u32(col & 1);
    if (out_mode == 2u) {
        out_s[idx] = select(0.0, 1.0, side != 0u);
        return;
    }

    let tri_shift = select((1.0 - fx) * sl, fx * sl, side == 0u);
    let gy = vv * f32(r) + tri_shift;
    let row_raw = i32(floor(gy));
    let row = ((row_raw % r) + r) % r;
    let fy = gy - f32(row_raw);

    let h0 = hash2(col, row, seed + 0x27d4eb2du);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }

    let dx = min(fx, 1.0 - fx) * 2.0;
    let dy = (min(fy, 1.0 - fy) * 2.0) / max(sqrt(1.0 + sl * sl), 1.0);
    let d_edge = clamp(min(dx, dy), 0.0, 1.0);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}

// ---------- Threshold-Gated Unsharp Mask (unsharp_mask) ----------

@compute @workgroup_size(16, 16)
fn op_unsharp_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let r_px = clamp(P.p0.x, 0.0, 16.0);
    let amt = clamp(P.p0.y, 0.0, 6.0);
    let thr = clamp(P.p0.z, 0.0, 0.5);
    let inv_w = 1.0 / f32(P.dims.x);
    let inv_h = 1.0 / f32(P.dims.y);
    let u = f32(gid.x) * inv_w;
    let v = f32(gid.y) * inv_h;
    let rx = r_px * inv_w;
    let ry = r_px * inv_h;
    let w0 = exp(-0.5 * (0.5 / 0.55) * (0.5 / 0.55));
    let w1 = exp(-0.5 * (1.0 / 0.55) * (1.0 / 0.55));
    let inv_wsum = 1.0 / (1.0 + 8.0 * (w0 + w1));

    if (P.dims.w == 1u) {
        let p0 = unpack_rgba(in_c0[idx]).xyz;
        if (r_px <= 1e-4 || amt <= 1e-5) {
            out_c[idx] = pack_rgba(vec4<f32>(clamp(p0, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
            return;
        }
        var acc = p0;
        for (var r_idx = 0u; r_idx < 2u; r_idx = r_idx + 1u) {
            let rr = select(1.0, 0.5, r_idx == 0u);
            let wt = select(w1, w0, r_idx == 0u);
            let base_a = f32(r_idx) * (PI / 8.0);
            for (var k = 0u; k < 8u; k = k + 1u) {
                let ang = base_a + f32(k) * (TAU / 8.0);
                acc += c0_bilerp(u + cos(ang) * rr * rx, v + sin(ang) * rr * ry).xyz * wt;
            }
        }
        let d = p0 - acc * inv_wsum;
        let mag = max(abs(d.x), max(abs(d.y), abs(d.z)));
        var res = p0;
        if (mag > thr) {
            let g = amt * ((mag - thr) / mag);
            res = p0 + d * g;
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(res, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        let c = in_s0[idx];
        if (r_px <= 1e-4 || amt <= 1e-5) {
            out_s[idx] = clamp(c, 0.0, 1.0);
            return;
        }
        var acc = c;
        for (var r_idx = 0u; r_idx < 2u; r_idx = r_idx + 1u) {
            let rr = select(1.0, 0.5, r_idx == 0u);
            let wt = select(w1, w0, r_idx == 0u);
            let base_a = f32(r_idx) * (PI / 8.0);
            for (var k = 0u; k < 8u; k = k + 1u) {
                let ang = base_a + f32(k) * (TAU / 8.0);
                acc += s0_bilerp(u + cos(ang) * rr * rx, v + sin(ang) * rr * ry) * wt;
            }
        }
        let diff = c - acc * inv_wsum;
        let mag = abs(diff);
        var res = c;
        if (mag > thr) {
            let excess = (mag - thr) / mag;
            res = c + diff * amt * excess;
        }
        out_s[idx] = clamp(res, 0.0, 1.0);
    }
}

// ---------- Industrial Alternating Tread / Diamond Plate (diamond_plate) ----------

@compute @workgroup_size(16, 16)
fn op_diamond_plate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let sc = i32(max(clamp(P.u_extra.x, 2u, 32u) / 2u, 1u) * 2u);
    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gx = uu * f32(sc);
    let gy = vv * f32(sc);
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    var lx = gx - f32(cx) - 0.5;
    var ly = gy - f32(cy) - 0.5;
    if (((cx + cy) & 1) != 0) {
        let tmp = lx;
        lx = ly;
        ly = tmp;
    }

    var n_bars = 5;
    if (P.u_extra.y <= 2u) { n_bars = 1; }
    else if (P.u_extra.y <= 4u) { n_bars = 3; }

    let half_len = clamp(P.p0.x, 0.15, 0.92) * 0.5;
    let base_hw = clamp(P.p0.y, 0.05, 0.45) * 0.5;
    let pitch = select(0.72 / f32(n_bars), 0.0, n_bars == 1);
    let hw = select(min(base_hw * 0.48, pitch * 0.42), base_hw, n_bars == 1);
    let bev = clamp(P.p0.z, 0.05, 0.95);
    let ex = abs(lx) / max(half_len, 1e-4);

    var best_h = 0.0;
    let half_span = 0.5 * f32(n_bars - 1);
    for (var i = 0; i < n_bars; i = i + 1) {
        let cy_bar = (f32(i) - half_span) * pitch;
        let ey = abs(ly - cy_bar) / max(hw, 1e-4);
        let d = sqrt(ex * ex + ey * ey + 0.65 * ex * ey);
        if (d < 1.0) {
            best_h = max(best_h, 1.0 - smoothstep(1.0 - bev, 1.0, d));
        }
    }
    out_s[idx] = clamp(0.18 + 0.82 * best_h, 0.0, 1.0);
}

// ---------- Anti-Aliased Smooth Posterize (posterize_smooth) ----------

fn posterize_ch(x: f32, lv: f32, sf: f32) -> f32 {
    let xc = clamp(x, 0.0, 1.0);
    let nm1 = max(lv - 1.0, 1.0);
    let t = xc * nm1;
    if (t >= nm1) { return 1.0; }
    if (sf <= 1e-5) { return clamp(round(t) / nm1, 0.0, 1.0); }
    let k = floor(t);
    let f = t - k;
    let e0 = 0.5 - sf;
    let e1 = 0.5 + sf;
    let q = clamp((f - e0) / max(e1 - e0, 1e-6), 0.0, 1.0);
    let blend = q * q * (3.0 - 2.0 * q);
    return clamp((k + blend) / nm1, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_posterize_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let lv = clamp(P.p0.x, 2.0, 64.0);
    let sf = clamp(P.p0.y, 0.0, 0.5);
    if (P.dims.w == 1u) {
        let p = unpack_rgba(in_c0[idx]).xyz;
        out_c[idx] = pack_rgba(vec4<f32>(
            posterize_ch(p.x, lv, sf),
            posterize_ch(p.y, lv, sf),
            posterize_ch(p.z, lv, sf),
            1.0
        ));
    } else {
        out_s[idx] = posterize_ch(in_s0[idx], lv, sf);
    }
}

// ---------- Periodic Leaded Stained Glass Mosaic (stained_glass) ----------

@compute @workgroup_size(16, 16)
fn op_stained_glass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let sc = i32(clamp(P.u_extra.x, 2u, 64u));
    let out_mode = P.u_extra.y;
    let lw = clamp(P.p0.x, 0.005, 0.25);
    let bev = clamp(P.p0.y, 0.01, 0.45);
    let jit = clamp(P.p0.z, 0.0, 1.0);
    let seed = P.dims.z;

    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gx = uu * f32(sc);
    let gy = vv * f32(sc);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);

    var best_d2 = 1e9;
    var best_r = vec2<f32>(0.0);
    var best_cx = 0;
    var best_cy = 0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx = ((ix + dx) % sc + sc) % sc;
            let cy = ((iy + dy) % sc + sc) % sc;
            let h = hash2(cx, cy, seed);
            let ox = 0.5 + (hash_f32(h) - 0.5) * jit;
            let oy = 0.5 + (hash_f32(hash_u32(h + 0x9e3779b9u)) - 0.5) * jit;
            let r = vec2<f32>(f32(dx) + ox - fx, f32(dy) + oy - fy);
            let d2 = dot(r, r);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_r = r;
                best_cx = cx;
                best_cy = cy;
            }
        }
    }

    let h0 = hash2(best_cx, best_cy, seed + 0x517cc1b7u);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }

    var min_edge = 1e9;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx = ((ix + dx) % sc + sc) % sc;
            let cy = ((iy + dy) % sc + sc) % sc;
            if (cx == best_cx && cy == best_cy) { continue; }
            let h = hash2(cx, cy, seed);
            let ox = 0.5 + (hash_f32(h) - 0.5) * jit;
            let oy = 0.5 + (hash_f32(hash_u32(h + 0x9e3779b9u)) - 0.5) * jit;
            let r = vec2<f32>(f32(dx) + ox - fx, f32(dy) + oy - fy);
            let b = r - best_r;
            let blen = length(b);
            if (blen > 1e-5) {
                let ed = dot(0.5 * (best_r + r), b) / blen;
                min_edge = min(min_edge, ed);
            }
        }
    }

    if (out_mode == 2u) {
        if (min_edge >= lw) {
            out_s[idx] = 0.0;
        } else {
            let t = clamp(max(min_edge, 0.0) / lw, 0.0, 1.0);
            out_s[idx] = sqrt(max(1.0 - t * t, 0.0));
        }
        return;
    }

    let pane = smoothstep(lw, lw + bev, min_edge);
    let rand_h = 0.85 + 0.15 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(pane * rand_h, 0.0, 1.0);
}

// ---------- Integer-Lattice Etched Crosshatch (crosshatch) ----------

@compute @workgroup_size(16, 16)
fn op_crosshatch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let u = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let v = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let c = clamp(P.p0.x, 2.0, 128.0);
    let ang0 = P.p0.y;
    let lw = clamp(P.p0.z, 0.03, 0.85);
    let n_layers = clamp(P.u_extra.x, 1u, 4u);
    let has_src = P.dims.w != 0u;
    let v_lum = select(0.0, clamp(in_s0[idx], 0.0, 1.0), has_src);

    var hatch = 0.0;
    let e0 = max(min(lw * 0.72, lw - 0.01), 0.0);
    for (var k = 0u; k < n_layers; k = k + 1u) {
        var off = 0.0;
        if (k == 1u) { off = 90.0; }
        else if (k == 2u) { off = 45.0; }
        else if (k == 3u) { off = 135.0; }
        let rad = (ang0 + off) * (PI / 180.0);
        var kx = round(c * cos(rad));
        var ky = round(c * sin(rad));
        if (kx == 0.0 && ky == 0.0) { kx = 1.0; }
        let phase = fract1(u * kx + v * ky);
        let d = abs(phase - 0.5) * 2.0;
        let q = clamp((d - e0) / max(lw - e0, 1e-4), 0.0, 1.0);
        let stroke = 1.0 - q * q * (3.0 - 2.0 * q);
        var act = 1.0;
        if (has_src) {
            let thr = 1.0 - (f32(k) + 0.5) / (f32(n_layers) + 0.5);
            let tq = clamp((v_lum - (thr - 0.12)) / 0.24, 0.0, 1.0);
            act = 1.0 - tq * tq * (3.0 - 2.0 * tq);
        }
        hatch = max(hatch, stroke * act);
    }
    let depth = select(0.85, 0.92, has_src);
    out_s[idx] = clamp(1.0 - hatch * depth, 0.0, 1.0);
}

// ---------- Industrial Rivets & Fastener Array (rivets) ----------

@compute @workgroup_size(16, 16)
fn op_rivets(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let c = i32(clamp(P.u_extra.x, 1u, 64u));
    let r_raw = i32(clamp(P.u_extra.y, 1u, 64u));
    let shape = P.u_extra.z;
    let rad = clamp(P.p0.x, 0.05, 0.44);
    let rec = clamp(P.p0.y, 0.0, 0.20);
    let stag = clamp(P.p0.z, 0.0, 1.0);
    let r_eff = select(r_raw, max(r_raw / 2, 1) * 2, stag > 1e-4);

    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gy = vv * f32(r_eff);
    let row = i32(floor(gy));
    let fy = gy - f32(row) - 0.5;
    let shift = select(0.0, stag, (row & 1) != 0);
    let gx = fract1((uu * f32(c) + shift) / f32(c)) * f32(c);
    let col = i32(floor(gx));
    let fx = gx - f32(col) - 0.5;

    let dist = sqrt(fx * fx + fy * fy);
    let base = 0.42;

    if (shape == 1u) {
        let ax = abs(fx);
        let ay = abs(fy);
        let hex_d = max(ax, 0.5 * ax + 0.8660254 * ay) / (rad * 0.92);
        if (hex_d < 1.0) {
            let h_hex = 1.0 - smoothstep(0.76, 1.0, hex_d);
            out_s[idx] = clamp(base + 0.54 * h_hex, 0.0, 1.0);
            return;
        }
    } else if (dist < rad) {
        let t = clamp(dist / rad, 0.0, 1.0);
        let dome_h = sqrt(max(1.0 - t * t, 0.0));
        if (shape == 2u) {
            let slot_m = (1.0 - smoothstep(rad * 0.12, rad * 0.19, abs(fy)))
                * (1.0 - smoothstep(rad * 0.78, rad * 0.92, abs(fx)));
            out_s[idx] = clamp(base + 0.52 * dome_h - 0.34 * slot_m, 0.0, 1.0);
            return;
        } else if (shape == 3u) {
            let arm_h = (1.0 - smoothstep(rad * 0.11, rad * 0.17, abs(fy)))
                * (1.0 - smoothstep(rad * 0.55, rad * 0.70, abs(fx)));
            let arm_v = (1.0 - smoothstep(rad * 0.11, rad * 0.17, abs(fx)))
                * (1.0 - smoothstep(rad * 0.55, rad * 0.70, abs(fy)));
            out_s[idx] = clamp(base + 0.52 * dome_h - 0.34 * max(arm_h, arm_v), 0.0, 1.0);
            return;
        } else {
            out_s[idx] = clamp(base + 0.56 * dome_h, 0.0, 1.0);
            return;
        }
    }

    if (rec > 1e-4 && dist >= rad && dist < rad + rec) {
        let rt = (dist - rad) / rec;
        out_s[idx] = clamp(base - 0.16 * sin(PI * rt), 0.0, 1.0);
        return;
    }
    out_s[idx] = base;
}

// ---------- Edge-Preserving Toroidal Bilateral Filter (bilateral_blur) ----------

@compute @workgroup_size(16, 16)
fn op_bilateral_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let rad = i32(clamp(P.u_extra.x, 1u, 6u));
    let ss = clamp(P.p0.x, 0.25, 12.0);
    let sr = clamp(P.p0.y, 0.005, 2.0);
    let inv_2ss2 = 1.0 / (2.0 * ss * ss);
    let inv_2sr2 = 1.0 / (2.0 * sr * sr);
    let w_i = i32(P.dims.x);
    let h_i = i32(P.dims.y);

    if (P.dims.w == 1u) {
        let c0 = unpack_rgba(in_c0[idx]).xyz;
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var dy = -rad; dy <= rad; dy = dy + 1) {
            let wy = ((yi + dy) % h_i + h_i) % h_i;
            for (var dx = -rad; dx <= rad; dx = dx + 1) {
                let wx = ((xi + dx) % w_i + w_i) % w_i;
                let ws = exp(-f32(dx * dx + dy * dy) * inv_2ss2);
                let p = unpack_rgba(in_c0[u32(wy) * P.dims.x + u32(wx)]).xyz;
                let d = p - c0;
                let dr2 = dot(d, d) * (1.0 / 3.0);
                let w = ws * exp(-dr2 * inv_2sr2);
                acc += p * w;
                wsum += w;
            }
        }
        out_c[idx] = pack_rgba(vec4<f32>(clamp(acc / max(wsum, 1e-6), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    } else {
        let c0 = in_s0[idx];
        var acc = 0.0;
        var wsum = 0.0;
        for (var dy = -rad; dy <= rad; dy = dy + 1) {
            for (var dx = -rad; dx <= rad; dx = dx + 1) {
                let ws = exp(-f32(dx * dx + dy * dy) * inv_2ss2);
                let p = s0_wrap(xi + dx, yi + dy);
                let dr = p - c0;
                let w = ws * exp(-(dr * dr) * inv_2sr2);
                acc += p * w;
                wsum += w;
            }
        }
        out_s[idx] = clamp(acc / max(wsum, 1e-6), 0.0, 1.0);
    }
}

// ---------- Aerospace 2x2 Twill Carbon Fiber Weave (carbon_fiber) ----------

@compute @workgroup_size(16, 16)
fn op_carbon_fiber(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let tw = i32(clamp(P.u_extra.y, 1u, 4u));
    let period = 2 * tw;
    let sc = max(i32(clamp(P.u_extra.x, 2u, 64u)) / period, 1) * period;
    let out_mode = P.u_extra.z;
    let g = clamp(P.p0.x, 0.0, 0.25) * 0.5;
    let nf = clamp(P.p0.y, 2.0, 24.0);

    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gx = uu * f32(sc);
    let gy = vv * f32(sc);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix);
    let fy = gy - f32(iy);

    let phase = ((ix + iy) % period + period) % period;
    let warp_top = phase < tw;
    if (out_mode == 1u) {
        out_s[idx] = select(0.0, 1.0, warp_top);
        return;
    }

    let across = select(fy, fx, warp_top);
    let bridge_t = clamp(
        select((f32(phase - tw) + fx) / f32(tw), (f32(phase) + fy) / f32(tw), warp_top),
        0.0,
        1.0
    );
    let edge = min(across, 1.0 - across);
    let cross_env = smoothstep(g, g + 0.14, edge);
    let arch = 0.72 + 0.28 * sin(PI * bridge_t);
    let micro = 0.5 + 0.5 * cos(TAU * across * nf);

    if (out_mode == 2u) {
        let dir_gain = select(0.44, 0.92, warp_top);
        out_s[idx] = clamp(dir_gain * cross_env * arch * (0.85 + 0.15 * micro), 0.0, 1.0);
        return;
    }
    out_s[idx] = clamp(cross_env * arch * (0.90 + 0.10 * micro), 0.0, 1.0);
}

// ---------- Toroidal Manhattan/45-deg PCB Traces & Via Pads (circuit_board) ----------

fn pcb_seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let ap = p - a;
    let d2 = dot(ab, ab);
    let t = select(0.0, clamp(dot(ap, ab) / d2, 0.0, 1.0), d2 > 1e-8);
    return length(ap - ab * t);
}

@compute @workgroup_size(16, 16)
fn op_circuit_board(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let sc = i32(clamp(P.u_extra.x, 2u, 48u));
    let out_mode = P.u_extra.y;
    let tw = clamp(P.p0.x, 0.04, 0.40) * 0.5;
    let pr = clamp(P.p0.y, 0.08, 0.42);
    let seed = P.dims.z;

    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let gx = uu * f32(sc);
    let gy = vv * f32(sc);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let cx = ((ix % sc) + sc) % sc;
    let cy = ((iy % sc) + sc) % sc;
    let p = vec2<f32>(gx - f32(ix) - 0.5, gy - f32(iy) - 0.5);

    let cxm = ((cx - 1) % sc + sc) % sc;
    let cym = ((cy - 1) % sc + sc) % sc;
    let cr = hash_f32(hash2(cx, cy, seed ^ 0x13579bdfu)) < 0.56;
    let cl = hash_f32(hash2(cxm, cy, seed ^ 0x13579bdfu)) < 0.56;
    let ct = hash_f32(hash2(cx, cy, seed ^ 0x2468ace0u)) < 0.56;
    let cb = hash_f32(hash2(cx, cym, seed ^ 0x2468ace0u)) < 0.56;
    let deg = u32(cr) + u32(cl) + u32(ct) + u32(cb);

    var d_trace = 1e9;
    let is_l = (deg == 2u) && ((cr || cl) && (ct || cb));
    if (is_l) {
        let sx = select(-1.0, 1.0, cr);
        let sy = select(-1.0, 1.0, ct);
        let ch = 0.22;
        d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(sx * ch, 0.0), vec2<f32>(sx * 0.5, 0.0)));
        d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(0.0, sy * ch), vec2<f32>(0.0, sy * 0.5)));
        d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(sx * ch, 0.0), vec2<f32>(0.0, sy * ch)));
    } else {
        if (cr) { d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(0.0), vec2<f32>(0.5, 0.0))); }
        if (cl) { d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(0.0), vec2<f32>(-0.5, 0.0))); }
        if (ct) { d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(0.0), vec2<f32>(0.0, 0.5))); }
        if (cb) { d_trace = min(d_trace, pcb_seg_dist(p, vec2<f32>(0.0), vec2<f32>(0.0, -0.5))); }
    }

    let trace_m = clamp(1.0 - smoothstep(tw - 0.025, tw + 0.025, d_trace), 0.0, 1.0);
    if (out_mode == 1u) {
        out_s[idx] = trace_m;
        return;
    }

    let has_pad = (deg == 1u) || (deg >= 3u)
        || ((deg == 0u) && (hash_f32(hash2(cx, cy, seed ^ 0x9e3779b9u)) < 0.45));
    let r_c = length(p);
    let hole_r = pr * 0.42;
    var pad_ring = 0.0;
    var drill_hole = 0.0;
    if (has_pad) {
        let outer = 1.0 - smoothstep(pr - 0.025, pr + 0.025, r_c);
        drill_hole = 1.0 - smoothstep(hole_r - 0.02, hole_r + 0.02, r_c);
        pad_ring = clamp(outer * (1.0 - drill_hole), 0.0, 1.0);
    }
    if (out_mode == 2u) {
        out_s[idx] = pad_ring;
        return;
    }
    out_s[idx] = clamp(0.15 + max(0.48 * trace_m, 0.80 * pad_ring) - 0.12 * drill_hole, 0.0, 1.0);
}

// ---------- Filmic ACES / Reinhard / Exposure Tonemap (tonemap) ----------

fn tm_ch(v: f32, mode_id: u32, exp_mul: f32, con: f32) -> f32 {
    let x = max(v, 0.0) * exp_mul;
    var m = 0.0;
    if (mode_id == 1u) {
        m = x / (1.0 + x);
    } else if (mode_id == 2u) {
        m = 1.0 - exp(-x);
    } else {
        m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    }
    return clamp((clamp(m, 0.0, 1.0) - 0.5) * con + 0.5, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn op_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let mode_id = P.u_extra.x;
    let exp_mul = clamp(P.p0.x, 0.05, 16.0);
    let con = clamp(P.p0.y, 0.1, 4.0);
    if (P.dims.w == 1u) {
        let p = unpack_rgba(in_c0[idx]).xyz;
        out_c[idx] = pack_rgba(vec4<f32>(
            tm_ch(p.x, mode_id, exp_mul, con),
            tm_ch(p.y, mode_id, exp_mul, con),
            tm_ch(p.z, mode_id, exp_mul, con),
            1.0
        ));
    } else {
        out_s[idx] = tm_ch(in_s0[idx], mode_id, exp_mul, con);
    }
}

// ---------- European 4-in-1 Interlocked Chainmail (chainmail) ----------

@compute @workgroup_size(16, 16)
fn op_chainmail(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let c = i32(clamp(P.u_extra.x, 2u, 48u));
    let r = max(i32(clamp(P.u_extra.y, 2u, 48u)) / 2, 1) * 2;
    let out_mode = P.u_extra.z;
    let w_rad = clamp(P.p0.x, 0.06, 0.30);
    let t_ang = clamp(P.p0.y, 0.05, 0.85);
    let major_r = 0.56;

    let gx = ((f32(gid.x) + 0.5) / f32(P.dims.x)) * f32(c);
    let gy = ((f32(gid.y) + 0.5) / f32(P.dims.y)) * f32(r);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));

    var best_z = 0.0;
    var best_mask = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let cy = iy + dy;
        let odd = (cy & 1) != 0;
        let row_off = select(0.0, 0.5, odd);
        let sign = select(1.0, -1.0, odd);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let rx = f32(ix + dx) + row_off + 0.5;
            let ry = f32(cy) + 0.5;
            let lx = gx - rx;
            let ly = gy - ry;
            let d_ring = abs(sqrt(lx * lx + ly * ly) - major_r);
            if (d_ring < w_rad) {
                best_mask = max(best_mask, 1.0 - smoothstep(w_rad * 0.72, w_rad, d_ring));
                let q = clamp(d_ring / w_rad, 0.0, 1.0);
                let tube_z = sqrt(max(1.0 - q * q, 0.0));
                let z = clamp(0.45 + 0.38 * tube_z + 0.25 * sign * ly * t_ang, 0.05, 1.0);
                best_z = max(best_z, z);
            }
        }
    }
    out_s[idx] = clamp(select(best_z, best_mask, out_mode == 1u), 0.0, 1.0);
}

// ---------- European Fan / Peacock-Tail Cobblestone (fan_cobble) ----------

@compute @workgroup_size(16, 16)
fn op_fan_cobble(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let sc = max(i32(clamp(P.u_extra.x, 2u, 24u)) / 2, 1) * 2;
    let n_rings = f32(clamp(P.u_extra.y, 2u, 8u));
    let n_stones = f32(clamp(P.u_extra.z, 3u, 16u));
    let out_mode = P.dims.w;
    let g = clamp(P.p0.x, 0.0, 0.35);
    let b = clamp(P.p0.y, 0.01, 0.45);
    let seed = P.dims.z;
    let max_r = 1.14;

    let gx = ((f32(gid.x) + 0.5) / f32(P.dims.x)) * f32(sc);
    let gy = ((f32(gid.y) + 0.5) / f32(P.dims.y)) * f32(sc);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));

    var found = false;
    var best_cy = -1000000;
    var best_r = 1e9;
    var win_cx = 0;
    var win_cy = 0;
    var win_lx = 0.0;
    var win_ly = 0.0;

    for (var dy = -1; dy <= 0; dy = dy + 1) {
        let cy = iy + dy;
        let row_off = select(0.0, 0.5, (cy & 1) != 0);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cx = ix + dx;
            let lx = gx - (f32(cx) + row_off + 0.5);
            let ly = gy - f32(cy);
            if (ly < -0.02) { continue; }
            let r = sqrt(lx * lx + ly * ly);
            if (r <= max_r && (!found || cy > best_cy || (cy == best_cy && r < best_r))) {
                found = true;
                best_cy = cy;
                best_r = r;
                win_cx = ((cx % sc) + sc) % sc;
                win_cy = ((cy % sc) + sc) % sc;
                win_lx = lx;
                win_ly = ly;
            }
        }
    }

    let rn = clamp(best_r / max_r, 0.0, 0.9999) * n_rings;
    let ring_i = i32(floor(rn));
    let fr = rn - f32(ring_i);
    let theta = atan2(win_lx, max(win_ly, 1e-4));
    let n_arc = max(round(n_stones * (0.45 + 0.55 * (f32(ring_i) + 0.5) / n_rings)), 2.0);
    let an = (theta / 1.15 + 0.5) * n_arc;
    let stone_i = i32(floor(an));
    let fa = an - f32(stone_i);

    let h0 = hash2(win_cx * 31 + ring_i * 7 + stone_i, win_cy * 37 + ring_i * 13, seed);
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }
    let d_edge = min(min(fr, 1.0 - fr) * 2.0, min(fa, 1.0 - fa) * 2.0);
    let prof = smoothstep(g, g + b, d_edge);
    let rand_h = 0.86 + 0.14 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}

// ---------- CNC Concentric Lathe Spin / Vinyl Grooves (lathe_spin) ----------

@compute @workgroup_size(16, 16)
fn op_lathe_spin(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let tn = f32(clamp(P.u_extra.x, 1u, 16u));
    let n_rings = clamp(P.p0.x, 4.0, 256.0);
    let n_amt = clamp(P.p0.y, 0.0, 1.0);
    let r_amt = clamp(P.p0.z, 0.0, 1.0);
    let seed = P.dims.z;

    let uu = (f32(gid.x) + 0.5) / f32(P.dims.x);
    let vv = (f32(gid.y) + 0.5) / f32(P.dims.y);
    let lx = fract1(uu * tn) - 0.5;
    let ly = fract1(vv * tn) - 0.5;
    let d2 = lx * lx + ly * ly;
    let dist = sqrt(d2);

    let r_phase = dist * n_rings;
    let r_idx = i32(floor(r_phase));
    let groove = 0.5 + 0.5 * cos(TAU * r_phase);
    let ring_var = hash_f32(hash2(r_idx, 17, seed));
    let base = groove * (1.0 - n_amt * 0.6) + (groove * ring_var) * (n_amt * 0.6);
    let sunburst = 0.5 + 0.5 * ((lx * lx - ly * ly) / (d2 + 1e-4));
    out_s[idx] = clamp(base * (1.0 - r_amt * 0.45) + sunburst * (r_amt * 0.45), 0.0, 1.0);
}

// ---------- Chesterfield Diamond-Tufted Leather (tufted_leather) ----------

@compute @workgroup_size(16, 16)
fn op_tufted_leather(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let c = f32(clamp(P.u_extra.x, 2u, 32u));
    let r = f32(clamp(P.u_extra.y, 2u, 32u));
    let pf = clamp(P.p0.x, 0.1, 1.5);
    let cr = clamp(P.p0.y, 0.0, 1.0);
    let btn_r = clamp(P.p0.z, 0.04, 0.30);

    let gx = ((f32(gid.x) + 0.5) / f32(P.dims.x)) * c;
    let gy = ((f32(gid.y) + 0.5) / f32(P.dims.y)) * r;
    let fu = fract1(gx + gy) - 0.5;
    let fv = fract1(gx - gy) - 0.5;

    let dome_base = max(cos(PI * fu) * cos(PI * fv), 0.0);
    let dome_exp = clamp(1.15 - 0.62 * pf, 0.22, 1.2);
    let dome = pow(dome_base, dome_exp);

    let bx = 0.5 - abs(fu);
    let by = 0.5 - abs(fv);
    let d_crease = min(bx, by);
    let fold = exp(-d_crease * 18.0) * cr * 0.40;
    let pinch = sin(d_crease * 36.0) * exp(-d_crease * 14.0) * cr * 0.05;

    let r_btn = sqrt(bx * bx + by * by);
    let well_s = max(btn_r * 1.85, 0.05);
    let well = exp(-(r_btn / well_s) * (r_btn / well_s)) * 0.34;
    let cushion = clamp(0.18 + 0.80 * dome - fold + pinch - well, 0.04, 1.0);

    let btn_m = 1.0 - smoothstep(btn_r * 0.80, btn_r, r_btn);
    let q = clamp(r_btn / btn_r, 0.0, 1.0);
    let cap = 0.24 + 0.44 * sqrt(max(1.0 - q * q, 0.0));
    out_s[idx] = clamp(cushion * (1.0 - btn_m) + cap * btn_m, 0.0, 1.0);
}

// ---------- Periodic Woven Rattan / Bamboo Cane Lattice (rattan_weave) ----------

fn rattan_cane_prof(dist: f32, half_w: f32, bev: f32) -> f32 {
    let q = abs(dist) / half_w;
    if (q >= 1.0) { return 0.0; }
    let edge = 1.0 - smoothstep(1.0 - bev, 1.0, q);
    let crown = sqrt(max(1.0 - 0.65 * q * q, 0.0));
    let rib = 0.95 + 0.05 * cos(q * 6.0 * PI);
    return edge * crown * rib;
}

@compute @workgroup_size(16, 16)
fn op_rattan_weave(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let ov = i32(clamp(P.u_extra.y, 1u, 4u));
    let period = 2 * ov;
    let n = max(i32(clamp(P.u_extra.x, 2u, 64u)) / period, 1) * period;
    let half_w = 0.5 * clamp(P.p0.x, 0.25, 0.95);
    let bev = clamp(P.p0.y, 0.02, 0.50);

    let gx = ((f32(gid.x) + 0.5) / f32(P.dims.x)) * f32(n);
    let gy = ((f32(gid.y) + 0.5) / f32(P.dims.y)) * f32(n);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix) - 0.5;
    let fy = gy - f32(iy) - 0.5;

    let t_warp = ((gy + f32(ix)) / f32(ov)) * PI;
    let t_weft = ((gx + f32(iy)) / f32(ov)) * PI;
    let h_warp = rattan_cane_prof(fx, half_w, bev) * (0.62 + 0.38 * sin(t_warp));
    let h_weft = rattan_cane_prof(fy, half_w, bev) * (0.62 - 0.38 * sin(t_weft));
    out_s[idx] = clamp(max(h_warp, h_weft), 0.0, 1.0);
}

// ---------- Moroccan 8-Pointed Star & Cross Zellige Mosaic (zellige) ----------

@compute @workgroup_size(16, 16)
fn op_zellige(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.dims.x || gid.y >= P.dims.y) { return; }
    let idx = gid.y * P.dims.x + gid.x;
    let sc = i32(clamp(P.u_extra.x, 2u, 32u));
    let out_mode = P.u_extra.y;
    let g = clamp(P.p0.x, 0.0, 0.35);
    let b = clamp(P.p0.y, 0.01, 0.45);
    let seed = P.dims.z;
    let inv_sq2 = 0.70710678;
    let a = 0.5 * inv_sq2;

    let gx = ((f32(gid.x) + 0.5) / f32(P.dims.x)) * f32(sc);
    let gy = ((f32(gid.y) + 0.5) / f32(P.dims.y)) * f32(sc);
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let fx = gx - f32(ix) - 0.5;
    let fy = gy - f32(iy) - 0.5;

    let ax = abs(fx);
    let ay = abs(fy);
    let d_sq0 = max(ax, ay) - a;
    let d_sq45 = (ax + ay) * inv_sq2 - a;
    let d_star = min(d_sq0, d_sq45);
    let is_star = d_star <= 0.0;

    if (out_mode == 2u) {
        out_s[idx] = select(0.0, 1.0, is_star);
        return;
    }

    var h0: u32 = 0u;
    if (is_star) {
        let wx = ((ix % sc) + sc) % sc;
        let wy = ((iy % sc) + sc) % sc;
        h0 = hash2(wx * 2, wy * 2, seed);
    } else {
        let cx = ((ix + select(0, 1, fx >= 0.0)) % sc + sc) % sc;
        let cy = ((iy + select(0, 1, fy >= 0.0)) % sc + sc) % sc;
        h0 = hash2(cx * 2 + 1, cy * 2 + 1, seed + 0x517cc1b7u);
    }
    if (out_mode == 1u) {
        out_s[idx] = hash_f32(h0);
        return;
    }

    let norm_dist = clamp(abs(d_star) / (0.5 - a), 0.0, 1.0);
    let prof = smoothstep(g, g + b, norm_dist);
    let rand_h = 0.88 + 0.12 * hash_f32(hash_u32(h0 + 0x9e3779b9u));
    out_s[idx] = clamp(prof * rand_h, 0.0, 1.0);
}
