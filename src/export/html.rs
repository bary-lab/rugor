//! Zero-CDN single-file interactive HTML5 WebGL2 PBR Material Inspector (`--html` -> `*_viewer.html`).
//! The HTML/WebGL2 template lives in `src/export/html_template.html`, is losslessly zlib-9 compressed
//! at build time into `$OUT_DIR/html_template.zlib` (with canonical LF normalization across OSes),
//! and lazily inflated once with zero `unsafe` and zero panics.

use crate::export::png::{encode_gray8, encode_rgb8};
use crate::image::{f32_to_u8, linear_to_srgb, ColorBuf, NormalFormat, PbrMaps};
use std::sync::OnceLock;

const HTML_TEMPLATE_ZLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/html_template.zlib"));

fn html_template_str() -> &'static str {
    static CACHE: OnceLock<&'static str> = OnceLock::new();
    CACHE.get_or_init(|| crate::inflate_static_text_zlib(HTML_TEMPLATE_ZLIB))
}

pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn downsample_dims(w: u32, h: u32, max_dim: u32) -> (u32, u32) {
    let m = w.max(h).max(1);
    if m <= max_dim {
        (w, h)
    } else {
        let sc = max_dim as f64 / m as f64;
        (
            ((w as f64 * sc).round() as u32).max(1),
            ((h as f64 * sc).round() as u32).max(1),
        )
    }
}

enum UriSrc<'a> {
    Srgb(&'a ColorBuf),
    Normal(&'a ColorBuf, bool),
    Gray(&'a [f32]),
    Orm(&'a PbrMaps),
    SolidRgb([u8; 3]),
    SolidGray(u8),
}

fn encode_data_uri(src_w: u32, src_h: u32, max_dim: u32, src: UriSrc<'_>) -> String {
    let (ow, oh) = downsample_dims(src_w, src_h, max_dim);
    let bytes = match src {
        UriSrc::Gray(data) => {
            let mut buf = Vec::with_capacity((ow as usize) * (oh as usize));
            for y in 0..oh {
                let sy = ((y as u64 * src_h as u64) / oh as u64) as usize;
                for x in 0..ow {
                    let sx = ((x as u64 * src_w as u64) / ow as u64) as usize;
                    buf.push(f32_to_u8(data[sy * src_w as usize + sx]));
                }
            }
            encode_gray8(ow, oh, &buf)
        }
        UriSrc::SolidGray(v) => encode_gray8(ow, oh, &vec![v; (ow * oh) as usize]),
        other => {
            let mut buf = Vec::with_capacity((ow as usize) * (oh as usize) * 3);
            for y in 0..oh {
                let sy = ((y as u64 * src_h as u64) / oh as u64) as usize;
                for x in 0..ow {
                    let sx = ((x as u64 * src_w as u64) / ow as u64) as usize;
                    let i = sy * src_w as usize + sx;
                    let px = match other {
                        UriSrc::Srgb(c) => {
                            let p = c.data[i];
                            [
                                f32_to_u8(linear_to_srgb(p[0])),
                                f32_to_u8(linear_to_srgb(p[1])),
                                f32_to_u8(linear_to_srgb(p[2])),
                            ]
                        }
                        UriSrc::Normal(c, flip_y) => {
                            let p = c.data[i];
                            let g = if flip_y { 1.0 - p[1] } else { p[1] };
                            [f32_to_u8(p[0]), f32_to_u8(g), f32_to_u8(p[2])]
                        }
                        UriSrc::Orm(m) => [
                            f32_to_u8(m.ao.data[i]),
                            f32_to_u8(m.roughness.data[i]),
                            f32_to_u8(m.metallic.data[i]),
                        ],
                        UriSrc::SolidRgb(rgb) => rgb,
                        _ => [0, 0, 0],
                    };
                    buf.extend_from_slice(&px);
                }
            }
            encode_rgb8(ow, oh, &buf)
        }
    };
    format!("data:image/png;base64,{}", base64_encode(&bytes))
}

/// Generate a completely self-contained zero-CDN HTML5 interactive PBR material viewer.
pub fn encode_html_viewer(maps: &PbrMaps, max_tex_res: u32) -> String {
    let w = maps.width;
    let h = maps.height_px;
    let flip_y = maps.normal_format == NormalFormat::DirectX;

    let alb_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Srgb(&maps.albedo));
    let nrm_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Normal(&maps.normal, flip_y));
    let rgh_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.roughness.data));
    let met_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.metallic.data));
    let hgt_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.height.data));
    let ao_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&maps.ao.data));
    let orm_uri = encode_data_uri(w, h, max_tex_res, UriSrc::Orm(maps));
    let emi_uri = maps
        .emissive
        .as_ref()
        .map(|em| encode_data_uri(w, h, max_tex_res, UriSrc::Srgb(em)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidRgb([0, 0, 0])));
    let cc_uri = maps
        .clearcoat
        .as_ref()
        .map(|cc| encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&cc.data)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidGray(0)));
    let op_uri = maps
        .opacity
        .as_ref()
        .map(|op| encode_data_uri(w, h, max_tex_res, UriSrc::Gray(&op.data)))
        .unwrap_or_else(|| encode_data_uri(2, 2, 2, UriSrc::SolidGray(255)));

    let title = html_escape(&maps.name);
    let backend = html_escape(&maps.backend);
    let w_s = w.to_string();
    let h_s = h.to_string();
    let has_em = if maps.emissive.is_some() { "true" } else { "false" };
    let has_cc = if maps.clearcoat.is_some() { "true" } else { "false" };
    let has_op = if maps.opacity.is_some() { "true" } else { "false" };
    let has_op_i = if maps.opacity.is_some() { "1" } else { "0" };
    let main_bg = if maps.opacity.is_some() {
        "repeating-conic-gradient(#1f2630 0% 25%,#12171e 0% 50%) 50%/24px 24px"
    } else {
        "radial-gradient(circle at 50% 45%,#1d2430,#0b0e13)"
    };

    let replacements: [(&str, &str); 21] = [
        ("__TITLE__", &title),
        ("__VER__", env!("CARGO_PKG_VERSION")),
        ("__MAIN_BG__", main_bg),
        ("__W__", &w_s),
        ("__H__", &h_s),
        ("__NF__", maps.normal_format.as_str()),
        ("__BACKEND__", &backend),
        ("__ALB_URI__", &alb_uri),
        ("__NRM_URI__", &nrm_uri),
        ("__RGH_URI__", &rgh_uri),
        ("__MET_URI__", &met_uri),
        ("__HGT_URI__", &hgt_uri),
        ("__AO_URI__", &ao_uri),
        ("__ORM_URI__", &orm_uri),
        ("__EMI_URI__", &emi_uri),
        ("__CC_URI__", &cc_uri),
        ("__OP_URI__", &op_uri),
        ("__HAS_EM__", has_em),
        ("__HAS_CC__", has_cc),
        ("__HAS_OP__", has_op),
        ("__HAS_OP_I__", has_op_i),
    ];

    let mut out = html_template_str().to_string();
    for (pat, val) in replacements {
        out = out.replace(pat, val);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, ScalarBuf};

    #[test]
    fn test_base64_and_html_viewer_offline_zero_cdn() {
        assert_eq!(base64_encode(b"rugor"), "cnVnb3I=");
        let maps = PbrMaps {
            name: "html_test".to_string(),
            width: 32,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(32, 16, [0.4, 0.5, 0.6, 1.0]),
            normal: ColorBuf::new(32, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(32, 16, 0.4),
            metallic: ScalarBuf::new(32, 16, 0.1),
            height: ScalarBuf::new(32, 16, 0.5),
            ao: ScalarBuf::new(32, 16, 0.9),
            emissive: Some(ColorBuf::new(32, 16, [0.0, 0.5, 0.8, 1.0])),
            clearcoat: Some(ScalarBuf::new(32, 16, 0.8)),
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 64);
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("data:image/png;base64,"));
        assert!(html.contains("HAS_EM=true,HAS_CC=true"));
        assert!(!html.contains("https://"), "HTML inspector must be zero-CDN offline");
        assert!(!html.contains("http://"), "HTML inspector must be zero-CDN offline");
    }

    #[test]
    fn test_html_viewer_split_wipe_three_envs_and_1x2x3x_tiling() {
        let maps = PbrMaps {
            name: "inspector_v1439".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.5, 0.4, 0.3, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.45),
            metallic: ScalarBuf::new(16, 16, 0.0),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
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
        let html = encode_html_viewer(&maps, 32);
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(html.contains("Split-Wipe"));
        assert!(html.contains("id=\"sw\""));
        assert!(html.contains("id=\"sw-ch\""));
        assert!(html.contains("id=\"wipe-line\""));
        assert!(html.contains("u_sw_pos"));
        assert!(html.contains("Studio") && html.contains("Outdoor") && html.contains("Warm"));
        assert!(html.contains("setEnv(0)") && html.contains("setEnv(1)") && html.contains("setEnv(2)"));
        assert!(html.contains("u_env"));
        assert!(html.contains("setTile(1)") && html.contains("setTile(2)") && html.contains("setTile(3)") && html.contains("setTile(4)"));
    }

    #[test]
    fn test_html_viewer_opacity_alpha_test_discard_double_sided_and_checkerboard() {
        let maps = PbrMaps {
            name: "cutout_grille_viewer".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.6, 0.6, 0.65, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.3),
            metallic: ScalarBuf::new(16, 16, 0.9),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: Some(ScalarBuf::new(16, 16, 0.4)),
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };
        let html = encode_html_viewer(&maps, 32);
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(html.contains("HAS_OP=true"));
        assert!(html.contains("repeating-conic-gradient"));
        assert!(html.contains("if(u_has_op==1&&op<0.5)discard;"));
        assert!(html.contains("gl_FrontFacing"));
        assert!(html.contains("id=\"c-9\""));
        assert!(html.contains("value=\"9\">Right: Opacity"));
    }

    #[test]
    fn test_html_viewer_four_ibl_environments_and_4x_tiling_slider() {
        let maps = PbrMaps {
            name: "ibl_env_viewer".to_string(),
            width: 16,
            height_px: 16,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(16, 16, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(16, 16, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(16, 16, 0.3),
            metallic: ScalarBuf::new(16, 16, 0.1),
            height: ScalarBuf::new(16, 16, 0.5),
            ao: ScalarBuf::new(16, 16, 0.9),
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
        let html = encode_html_viewer(&maps, 32);
        for env_lbl in ["Studio", "Warm Sunset", "Cool Overcast", "Dramatic Rim"] {
            assert!(html.contains(env_lbl), "missing IBL environment '{env_lbl}'");
        }
        assert!(html.contains("setEnv(0)") && html.contains("setEnv(1)") && html.contains("setEnv(2)") && html.contains("setEnv(3)"));
        assert!(html.contains("id=\"tile-sl\"") && html.contains("max=\"4\"") && html.contains("setTile(4)"));
    }

    #[test]
    fn test_html_viewer_opaque_material_sets_has_op_false() {
        let maps = PbrMaps {
            name: "solid_mat".to_string(),
            width: 8,
            height_px: 8,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(8, 8, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(8, 8, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(8, 8, 0.4),
            metallic: ScalarBuf::new(8, 8, 0.0),
            height: ScalarBuf::new(8, 8, 0.5),
            ao: ScalarBuf::new(8, 8, 0.9),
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
        let html = encode_html_viewer(&maps, 16);
        assert!(html.contains("HAS_OP=false"));
        assert!(!html.contains("repeating-conic-gradient"));
    }

    #[test]
    fn test_html_template_zlib_byte_integrity_and_crlf_free() {
        let tmpl = html_template_str();
        assert!(tmpl.starts_with("<!DOCTYPE html>\n"));
        assert!(tmpl.trim_end().ends_with("</html>"));
        assert!(!tmpl.contains('\r'), "compressed html_template.zlib must be canonical LF");
        assert!(!tmpl.contains("http://") && !tmpl.contains("https://"));
        assert_eq!(
            tmpl.trim_end(),
            include_str!("html_template.html").replace("\r\n", "\n").trim_end()
        );
    }
}
