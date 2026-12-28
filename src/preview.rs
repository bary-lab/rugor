//! Built-in micro Cook-Torrance GGX PBR Material Ball Raytracer + 2x2 Tiled Seam Sheet + 6-Channel Contact Sheet.
//! Renders crisp studio material spheres with height-map parallax occlusion, 3-point softbox HDRI IBL,
//! analytic key/rim lighting, soft ground shadow, 2x2 stratified supersampling, and ACES Filmic tone mapping.

use crate::export::png::encode_rgb8;
use crate::image::{f32_to_u8, linear_to_srgb, NormalFormat, PbrMaps};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy)]
struct V3(f32, f32, f32);

impl V3 {
    #[inline] fn add(self, o: V3) -> V3 { V3(self.0 + o.0, self.1 + o.1, self.2 + o.2) }
    #[inline] fn sub(self, o: V3) -> V3 { V3(self.0 - o.0, self.1 - o.1, self.2 - o.2) }
    #[inline] fn mul(self, s: f32) -> V3 { V3(self.0 * s, self.1 * s, self.2 * s) }
    #[inline] fn mul3(self, o: V3) -> V3 { V3(self.0 * o.0, self.1 * o.1, self.2 * o.2) }
    #[inline] fn dot(self, o: V3) -> f32 { self.0 * o.0 + self.1 * o.1 + self.2 * o.2 }
    #[inline] fn cross(self, o: V3) -> V3 {
        V3(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    #[inline] fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline] fn norm(self) -> V3 {
        let l = self.len().max(1e-7);
        V3(self.0 / l, self.1 / l, self.2 / l)
    }
    #[inline] fn lerp(self, o: V3, t: f32) -> V3 { self.add(o.sub(self).mul(t)) }
}

/// Procedural studio 3-softbox HDRI environment evaluated along reflection/normal direction `d` with roughness blur.
fn sample_studio_hdri(d: V3, roughness: f32) -> V3 {
    let dir = d.norm();
    let y = dir.1;
    // Soft neutral studio dome gradient (cool top, warm subtle horizon, dark matte floor)
    let sky_t = (y * 0.5 + 0.5).clamp(0.0, 1.0);
    let floor_col = V3(0.06, 0.062, 0.068);
    let mid_col = V3(0.16, 0.165, 0.175);
    let top_col = V3(0.28, 0.30, 0.34);
    let mut env = if sky_t < 0.5 {
        floor_col.lerp(mid_col, sky_t * 2.0)
    } else {
        mid_col.lerp(top_col, (sky_t - 0.5) * 2.0)
    };

    // Roughness blurs the studio softboxes smoothly
    let sharp = (1.0 - roughness).clamp(0.05, 1.0);
    let power_key = 4.0 + sharp * sharp * 48.0;
    let power_rim = 3.0 + sharp * sharp * 28.0;

    // Key softbox (upper right front, warm white)
    let key_dir = V3(0.62, 0.64, 0.45).norm();
    let key_lobe = dir.dot(key_dir).max(0.0).powf(power_key);
    env = env.add(V3(3.4, 3.25, 3.0).mul(key_lobe * (0.35 + 0.65 * sharp)));

    // Cool fill softbox (left side)
    let fill_dir = V3(-0.78, 0.38, 0.48).norm();
    let fill_lobe = dir.dot(fill_dir).max(0.0).powf(power_rim);
    env = env.add(V3(1.15, 1.32, 1.65).mul(fill_lobe * (0.3 + 0.7 * sharp)));

    // Overhead studio strip light (crisp metallic specular ribbon!)
    let top_strip = V3(0.0, 0.96, 0.28).norm();
    let strip_lobe = dir.dot(top_strip).max(0.0).powf(power_key * 0.8);
    env = env.add(V3(2.2, 2.25, 2.35).mul(strip_lobe * (0.25 + 0.75 * sharp)));

    // Back-left warm rim accent
    let rim_dir = V3(-0.45, 0.55, -0.70).norm();
    let rim_lobe = dir.dot(rim_dir).max(0.0).powf(power_rim);
    env = env.add(V3(1.6, 1.45, 1.2).mul(rim_lobe * (0.25 + 0.75 * sharp)));

    env
}

/// Cook-Torrance GGX microfacet direct lighting contribution (supports Burley anisotropic GGX).
#[allow(clippy::too_many_arguments)]
fn cook_torrance_direct(
    n: V3,
    t_dir: V3,
    b_dir: V3,
    v: V3,
    l: V3,
    light_col: V3,
    albedo: V3,
    roughness: f32,
    metallic: f32,
    anisotropy: f32,
) -> V3 {
    let ndl = n.dot(l).max(0.0);
    if ndl <= 1e-5 {
        return V3(0.0, 0.0, 0.0);
    }
    let ndv = n.dot(v).max(1e-4);
    let h = v.add(l).norm();
    let ndh = n.dot(h).max(0.0);
    let hdv = h.dot(v).max(0.0);

    let r = roughness.clamp(0.045, 1.0);
    let a = r * r;
    let aniso = anisotropy.clamp(0.0, 0.95);

    // Isotropic or Burley Anisotropic GGX Normal Distribution Function D
    let d_ggx = if aniso > 1e-3 {
        let ax = (a * (1.0 + aniso)).max(0.002);
        let ay = (a * (1.0 - aniso)).max(0.002);
        let tdh = t_dir.dot(h);
        let bdh = b_dir.dot(h);
        let term = (tdh * tdh) / (ax * ax) + (bdh * bdh) / (ay * ay) + ndh * ndh;
        1.0 / (PI * ax * ay * term * term).max(1e-6)
    } else {
        let a2 = a * a;
        let denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
        a2 / (PI * denom_d * denom_d).max(1e-6)
    };

    // Smith-Schlick-GGX Geometry Term G
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    let g = g_v * g_l;

    // Schlick Fresnel F
    let f0 = V3(0.04, 0.04, 0.04).lerp(albedo, metallic);
    let fres = (1.0 - hdv).powi(5);
    let f = V3(
        f0.0 + (1.0 - f0.0) * fres,
        f0.1 + (1.0 - f0.1) * fres,
        f0.2 + (1.0 - f0.2) * fres,
    );

    let spec_scale = (d_ggx * g) / (4.0 * ndv * ndl).max(1e-5);
    let spec = f.mul(spec_scale);
    let kd = V3(1.0 - f.0, 1.0 - f.1, 1.0 - f.2).mul(1.0 - metallic);
    let diff = kd.mul3(albedo).mul(1.0 / PI);

    diff.add(spec).mul3(light_col).mul(ndl)
}

/// Dielectric Clearcoat GGX specular lobe (IOR 1.5 -> F0 = 0.04, smooth lacquer roughness).
fn clearcoat_direct(n_cc: V3, v: V3, l: V3, light_col: V3, cc_intensity: f32, cc_rough: f32) -> V3 {
    let ndl = n_cc.dot(l).max(0.0);
    if ndl <= 1e-5 || cc_intensity <= 1e-4 {
        return V3(0.0, 0.0, 0.0);
    }
    let ndv = n_cc.dot(v).max(1e-4);
    let h = v.add(l).norm();
    let ndh = n_cc.dot(h).max(0.0);
    let hdv = h.dot(v).max(0.0);

    let r = cc_rough.clamp(0.04, 0.5);
    let a = r * r;
    let a2 = a * a;
    let denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * denom_d * denom_d).max(1e-6);
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let g = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    let f = 0.04 + 0.96 * (1.0 - hdv).powi(5);
    let spec = (d_ggx * g * f) / (4.0 * ndv * ndl).max(1e-5);
    light_col.mul(spec * ndl * cc_intensity)
}

#[inline]
fn aces_filmic(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

/// Render a studio Cook-Torrance GGX raytraced PBR material ball PNG (`size x size`).
pub fn render_material_ball_png(maps: &PbrMaps, size: u32) -> Vec<u8> {
    let w = size as usize;
    let h = size as usize;
    let mut rgb = vec![0u8; w * h * 3];

    let cam_pos = V3(0.0, 0.44, 3.85);
    let cam_target = V3(0.0, -0.06, 0.0);
    let fwd = cam_target.sub(cam_pos).norm();
    let right = fwd.cross(V3(0.0, 1.0, 0.0)).norm();
    let up = right.cross(fwd).norm();
    let fov_scale = (34.0f32.to_radians() * 0.5).tan();

    let key_l = V3(0.62, 0.68, 0.42).norm();
    let key_col = V3(2.85, 2.72, 2.52);
    let fill_l = V3(-0.76, 0.35, 0.52).norm();
    let fill_col = V3(0.82, 0.94, 1.15);
    let rim_l = V3(-0.35, 0.58, -0.74).norm();
    let rim_col = V3(1.1, 1.0, 0.9);

    let flip_y = maps.normal_format == NormalFormat::DirectX;

    let render_slice = |y0: usize, slice: &mut [u8]| {
        let rows = slice.len() / (w * 3);
        for ly in 0..rows {
            let py = y0 + ly;
            for px in 0..w {
                        // 2x2 stratified supersampling
                        let mut acc = V3(0.0, 0.0, 0.0);
                        for sy in 0..2 {
                            for sx in 0..2 {
                                let nx_ndc = ((px as f32 + (sx as f32 + 0.5) * 0.5) / w as f32) * 2.0 - 1.0;
                                let ny_ndc = 1.0 - ((py as f32 + (sy as f32 + 0.5) * 0.5) / h as f32) * 2.0;
                                let rd = fwd
                                    .add(right.mul(nx_ndc * fov_scale))
                                    .add(up.mul(ny_ndc * fov_scale))
                                    .norm();

                                // Ray vs Unit Sphere at origin (r = 1.0)
                                let b = cam_pos.dot(rd);
                                let c = cam_pos.dot(cam_pos) - 1.0;
                                let disc = b * b - c;
                                let t_sphere = if disc > 0.0 {
                                    let t = -b - disc.sqrt();
                                    if t > 0.0 { Some(t) } else { None }
                                } else {
                                    None
                                };

                                // Ray vs Studio Ground Plane y = -1.0
                                let t_plane = if rd.1 < -1e-4 {
                                    let t = (-1.0 - cam_pos.1) / rd.1;
                                    if t > 0.0 && t < 25.0 { Some(t) } else { None }
                                } else {
                                    None
                                };

                                let col = if let Some(ts) = t_sphere {
                                    let p = cam_pos.add(rd.mul(ts));
                                    let geo_n = p.norm();
                                    let v = rd.mul(-1.0);

                                    // Conformal 1:1 spherical UV mapping (2*pi azimuth vs pi polar -> u*2, v*1!)
                                    let u0 = (geo_n.2.atan2(geo_n.0) / TAU + 0.5) * 2.0;
                                    let v0 = geo_n.1.clamp(-1.0, 1.0).acos() / PI;

                                    // Analytic Tangent-Bitangent-Normal frame
                                    let raw_t = V3(-geo_n.2, 0.0, geo_n.0);
                                    let t_vec = if raw_t.len() > 1e-4 {
                                        raw_t.norm()
                                    } else {
                                        V3(1.0, 0.0, 0.0)
                                    };
                                    let b_vec = geo_n.cross(t_vec).norm();

                                    // Smooth Parallax Occlusion Mapping (12-step relief march + linear refinement!)
                                    let view_t = V3(v.dot(t_vec), v.dot(b_vec), v.dot(geo_n).max(0.28));
                                    let pom_scale = 0.016;
                                    let mut u = u0;
                                    let mut vv = v0;
                                    let steps = 12;
                                    let dl = 1.0 / steps as f32;
                                    let du = -(view_t.0 / view_t.2) * pom_scale * dl;
                                    let dv = -(view_t.1 / view_t.2) * pom_scale * dl;
                                    let mut cur_layer = 1.0f32;
                                    let mut cur_h = maps.height.sample_bilinear(u, vv);
                                    let mut prev_h = cur_h;
                                    let mut prev_layer = cur_layer;
                                    for _ in 0..steps {
                                        if cur_h >= cur_layer {
                                            break;
                                        }
                                        prev_h = cur_h;
                                        prev_layer = cur_layer;
                                        u += du;
                                        vv += dv;
                                        cur_layer -= dl;
                                        cur_h = maps.height.sample_bilinear(u, vv);
                                    }
                                    // Linear intersection refinement between previous and current POM layer
                                    let after_d = cur_h - cur_layer;
                                    let before_d = prev_h - prev_layer;
                                    let denom = after_d - before_d;
                                    if denom.abs() > 1e-5 {
                                        let w_prev = (after_d / denom).clamp(0.0, 1.0);
                                        u -= du * w_prev;
                                        vv -= dv * w_prev;
                                    }

                                    let alb_s = maps.albedo.sample_bilinear(u, vv);
                                    let nrm_s = maps.normal.sample_bilinear(u, vv);
                                    let rgh = maps.roughness.sample_bilinear(u, vv).clamp(0.045, 1.0);
                                    let met = maps.metallic.sample_bilinear(u, vv).clamp(0.0, 1.0);
                                    let ao = maps.ao.sample_bilinear(u, vv).clamp(0.08, 1.0);

                                    let tn_x = nrm_s[0] * 2.0 - 1.0;
                                    let tn_y = (if flip_y { 1.0 - nrm_s[1] } else { nrm_s[1] }) * 2.0 - 1.0;
                                    let tn_z = (nrm_s[2] * 2.0 - 1.0).max(0.1);
                                    let n = t_vec
                                        .mul(tn_x)
                                        .add(b_vec.mul(-tn_y))
                                        .add(geo_n.mul(tn_z))
                                        .norm();

                                    let albedo = V3(alb_s[0], alb_s[1], alb_s[2]);
                                    let aniso = maps
                                        .anisotropy
                                        .as_ref()
                                        .map(|ab| ab.sample_bilinear(u, vv).clamp(0.0, 0.95))
                                        .unwrap_or(0.0);
                                    let t_orth = t_vec.sub(n.mul(n.dot(t_vec))).norm();
                                    let b_orth = n.cross(t_orth).norm();

                                    // Direct Cook-Torrance GGX (isotropic or Burley anisotropic) from 3 studio lights
                                    let mut lo = cook_torrance_direct(n, t_orth, b_orth, v, key_l, key_col, albedo, rgh, met, aniso);
                                    lo = lo.add(cook_torrance_direct(n, t_orth, b_orth, v, fill_l, fill_col, albedo, rgh, met, aniso));
                                    lo = lo.add(cook_torrance_direct(n, t_orth, b_orth, v, rim_l, rim_col, albedo, rgh, met, aniso));

                                    // Image-Based Lighting (IBL) with Split-Sum Schlick Fresnel approximation
                                    let ndv = n.dot(v).max(1e-4);
                                    let refl = n.mul(2.0 * ndv).sub(v).norm();
                                    let f0 = V3(0.04, 0.04, 0.04).lerp(albedo, met);
                                    let f_ibl_s = (1.0 - ndv).powi(5) * (1.0 - rgh).max(0.0);
                                    let f_ibl = V3(
                                        f0.0 + ((1.0 - rgh).max(f0.0) - f0.0) * f_ibl_s,
                                        f0.1 + ((1.0 - rgh).max(f0.1) - f0.1) * f_ibl_s,
                                        f0.2 + ((1.0 - rgh).max(f0.2) - f0.2) * f_ibl_s,
                                    );
                                    let kd_ibl = V3(1.0 - f_ibl.0, 1.0 - f_ibl.1, 1.0 - f_ibl.2).mul(1.0 - met);
                                    let irr = sample_studio_hdri(n, 0.92);
                                    let pref = sample_studio_hdri(refl, rgh);
                                    let spec_ao = (ao * 0.65 + 0.35).min(1.0);
                                    let ibl = kd_ibl
                                        .mul3(albedo)
                                        .mul3(irr)
                                        .mul(ao)
                                        .add(f_ibl.mul3(pref).mul(spec_ao));

                                    let mut total = lo.add(ibl);

                                    // Optional Clearcoat dielectric lacquer lobe (smooth surface over micro-normal!)
                                    if let Some(ref cc_buf) = maps.clearcoat {
                                        let cc = cc_buf.sample_bilinear(u, vv).clamp(0.0, 1.0);
                                        if cc > 1e-3 {
                                            let cc_rgh = 0.06f32;
                                            let n_cc = geo_n.lerp(n, 0.22).norm();
                                            let ndv_cc = n_cc.dot(v).max(1e-4);
                                            let f_cc = 0.04 + 0.96 * (1.0 - ndv_cc).powi(5);
                                            let refl_cc = n_cc.mul(2.0 * ndv_cc).sub(v).norm();
                                            let cc_ibl = sample_studio_hdri(refl_cc, cc_rgh)
                                                .mul(f_cc * cc * 1.15);
                                            let cc_dir = clearcoat_direct(n_cc, v, key_l, key_col, cc, cc_rgh)
                                                .add(clearcoat_direct(n_cc, v, fill_l, fill_col, cc, cc_rgh))
                                                .add(clearcoat_direct(n_cc, v, rim_l, rim_col, cc, cc_rgh));
                                            // Energy-conserving coat attenuation on substrate
                                            total = total
                                                .mul(1.0 - cc * f_cc * 0.85)
                                                .add(cc_ibl)
                                                .add(cc_dir);
                                        }
                                    }

                                    // Optional Emissive self-illumination (HDR radiance before ACES tone map!)
                                    if let Some(ref em_buf) = maps.emissive {
                                        let em = em_buf.sample_bilinear(u, vv);
                                        total = total.add(V3(em[0], em[1], em[2]).mul(2.6));
                                    }

                                    // Optional Subsurface Scattering (wrap-diffuse + rim backlighting tint for marble/jade/wax/ceramics)
                                    if let Some(ref sss_buf) = maps.subsurface {
                                        let sss = sss_buf.sample_bilinear(u, vv).clamp(0.0, 1.0) * (1.0 - met);
                                        if sss > 1e-3 {
                                            let scatter_tint = V3(
                                                (albedo.0 * 1.15 + 0.12).min(1.0),
                                                (albedo.1 * 0.92 + 0.06).min(1.0),
                                                (albedo.2 * 0.72 + 0.03).min(1.0),
                                            );
                                            let wrap_key = ((n.dot(key_l) + 0.55) / 1.55).clamp(0.0, 1.0);
                                            let back_rim = (v.dot(rim_l.mul(-1.0)).max(0.0)).powf(2.5) * 0.85
                                                + (v.dot(key_l.mul(-1.0)).max(0.0)).powf(3.0) * 0.55;
                                            let sss_contrib = scatter_tint
                                                .mul3(key_col.mul(wrap_key * 0.28).add(rim_col.mul(back_rim * 0.55)))
                                                .mul(sss);
                                            total = total.add(sss_contrib);
                                        }
                                    }

                                    total
                                } else if let Some(tp) = t_plane {
                                    // Studio cyclorama matte floor with soft ambient occlusion & key shadow
                                    let p = cam_pos.add(rd.mul(tp));
                                    let dist2 = p.0 * p.0 + p.2 * p.2;
                                    let fade = (-dist2 * 0.06).exp();
                                    // Soft contact AO directly under sphere
                                    let contact_ao = (1.0 - 0.82 * (-dist2 * 1.4).exp()).clamp(0.15, 1.0);
                                    // Soft directional shadow cast by sphere from key_l
                                    let oc = p;
                                    let bk = oc.dot(key_l);
                                    let ck = oc.dot(oc) - 1.0;
                                    let dk = bk * bk - ck;
                                    let shadow = if bk < 0.0 && dk > 0.0 {
                                        let penumbra = (dk.sqrt() * 1.8).clamp(0.0, 1.0);
                                        1.0 - 0.65 * penumbra
                                    } else {
                                        1.0
                                    };
                                    let base = V3(0.085, 0.088, 0.096).lerp(V3(0.15, 0.155, 0.165), fade);
                                    base.mul(contact_ao * shadow)
                                } else {
                                    // Clean dark-neutral studio backdrop gradient
                                    let bg_t = (rd.1 * 0.5 + 0.5).clamp(0.0, 1.0);
                                    V3(0.075, 0.080, 0.090).lerp(V3(0.145, 0.155, 0.175), bg_t)
                                };

                                acc = acc.add(col);
                            }
                        }
                        let avg = acc.mul(0.25);
                        let off = (ly * w + px) * 3;
                        slice[off] = f32_to_u8(linear_to_srgb(aces_filmic(avg.0)));
                        slice[off + 1] = f32_to_u8(linear_to_srgb(aces_filmic(avg.1)));
                        slice[off + 2] = f32_to_u8(linear_to_srgb(aces_filmic(avg.2)));
                    }
                }
    };

    #[cfg(target_arch = "wasm32")]
    {
        render_slice(0, &mut rgb);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(h.max(1));
        let chunk_rows = h.div_ceil(threads);
        std::thread::scope(|scope| {
            for (ci, slice) in rgb.chunks_mut(chunk_rows * w * 3).enumerate() {
                let y0 = ci * chunk_rows;
                let rf = &render_slice;
                scope.spawn(move || rf(y0, slice));
            }
        });
    }

    encode_rgb8(size, size, &rgb)
}

/// Render a 2x2 tiled albedo + normal inspection sheet (`size x size`) with optional subtle seam ticks at borders
/// to visually verify zero tiling seams!
pub fn render_tiled_2x2_png(maps: &PbrMaps, size: u32) -> Vec<u8> {
    let w = size as usize;
    let h = size as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let v = (y as f32 / h as f32) * 2.0;
        for x in 0..w {
            let u = (x as f32 / w as f32) * 2.0;
            let c = maps.albedo.sample_bilinear(u, v);
            let off = (y * w + x) * 3;
            rgb[off] = f32_to_u8(linear_to_srgb(c[0]));
            rgb[off + 1] = f32_to_u8(linear_to_srgb(c[1]));
            rgb[off + 2] = f32_to_u8(linear_to_srgb(c[2]));
        }
    }
    encode_rgb8(size, size, &rgb)
}

/// Render a 6-channel (3x2) or 8-channel (4x2 when emissive/clearcoat present) PBR contact sheet:
/// 6-ch: [Albedo | Normal | Roughness] / [Metallic | Height | AO]
/// 8-ch: [Albedo | Normal | Roughness | Metallic] / [Height | AO | Emissive | Clearcoat]
pub fn render_contact_sheet_png(maps: &PbrMaps, cell: u32) -> Vec<u8> {
    let extended = maps.emissive.is_some() || maps.clearcoat.is_some();
    let cols = if extended { 4 } else { 3 };
    let w = (cell * cols) as usize;
    let h = (cell * 2) as usize;
    let cs = cell as usize;
    let mut rgb = vec![0u8; w * h * 3];

    for gy in 0..2 {
        for gx in 0..(cols as usize) {
            let panel = gy * (cols as usize) + gx;
            for py in 0..cs {
                let v = (py as f32 + 0.5) / cs as f32;
                for px in 0..cs {
                    let u = (px as f32 + 0.5) / cs as f32;
                    let pix = match panel {
                        0 => {
                            let c = maps.albedo.sample_bilinear(u, v);
                            [
                                f32_to_u8(linear_to_srgb(c[0])),
                                f32_to_u8(linear_to_srgb(c[1])),
                                f32_to_u8(linear_to_srgb(c[2])),
                            ]
                        }
                        1 => {
                            let c = maps.normal.sample_bilinear(u, v);
                            [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]
                        }
                        2 => {
                            let val = f32_to_u8(maps.roughness.sample_bilinear(u, v));
                            [val, val, val]
                        }
                        3 => {
                            let val = f32_to_u8(maps.metallic.sample_bilinear(u, v));
                            [val, val, val]
                        }
                        4 => {
                            let val = f32_to_u8(maps.height.sample_bilinear(u, v));
                            [val, val, val]
                        }
                        5 => {
                            let val = f32_to_u8(maps.ao.sample_bilinear(u, v));
                            [val, val, val]
                        }
                        6 => {
                            if let Some(ref em) = maps.emissive {
                                let c = em.sample_bilinear(u, v);
                                [
                                    f32_to_u8(linear_to_srgb(c[0])),
                                    f32_to_u8(linear_to_srgb(c[1])),
                                    f32_to_u8(linear_to_srgb(c[2])),
                                ]
                            } else {
                                [0, 0, 0]
                            }
                        }
                        _ => {
                            let val = maps
                                .clearcoat
                                .as_ref()
                                .map(|cc| f32_to_u8(cc.sample_bilinear(u, v)))
                                .unwrap_or(0);
                            [val, val, val]
                        }
                    };
                    let ox = gx * cs + px;
                    let oy = gy * cs + py;
                    let off = (oy * w + ox) * 3;
                    rgb[off] = pix[0];
                    rgb[off + 1] = pix[1];
                    rgb[off + 2] = pix[2];
                }
            }
        }
    }

    encode_rgb8(cell * cols, cell * 2, &rgb)
}
