//! Unified industrial 6-to-8-channel PBR exporter:
//! - 8/16-bit PNG, OpenEXR float32, multi-engine packed textures (`unreal` ORM / `unity` HDRP MaskMap / `godot` ORM+OpenGL normal)
//! - Khronos glTF 2.0 `.glb`, zero-CDN interactive HTML5 PBR inspector (`*_viewer.html`), and `manifest.json`.

pub mod engine;
pub mod exr;
pub mod glb;
pub mod html;
pub mod mtlx;
pub mod obj;
pub mod png;
pub mod stl;
pub mod usd;

pub use engine::EngineTargets;

use crate::image::{f32_to_u16, f32_to_u8, linear_to_srgb, ColorBuf, NormalFormat, PbrMaps};
use crate::json::JsonValue;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// Single channel-packed texture format for real-time game engines (pure in-memory, `wasm32`-ready).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackFormat {
    /// glTF 2.0 / Unreal Engine ORM (RGB: R=AO, G=Roughness, B=Metallic)
    Orm,
    /// DCC / UE RMA variant (RGB: R=Roughness, G=Metallic, B=AO)
    Rma,
    /// Unity URP/HDRP MaskMap (RGBA: R=Metallic, G=AO, B=Height/Detail, A=Smoothness = 1-Roughness)
    Unity,
}

impl PackFormat {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "orm" | "unreal" | "ue" | "ue5" => Ok(PackFormat::Orm),
            "rma" => Ok(PackFormat::Rma),
            "unity" | "hdrp" | "urp" | "maskmap" => Ok(PackFormat::Unity),
            other => Err(format!(
                "unknown pack format '{other}' (expected orm|rma|unity)"
            )),
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            PackFormat::Orm => "packed_orm.png",
            PackFormat::Rma => "packed_rma.png",
            PackFormat::Unity => "packed_maskmap.png",
        }
    }
}

/// Encode glTF 2.0 / Unreal Engine ORM PNG in memory: `R=AO, G=Roughness, B=Metallic`.
pub fn encode_packed_orm_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(f32_to_u8(maps.ao.data[i]));
        rgb.push(f32_to_u8(maps.roughness.data[i]));
        rgb.push(f32_to_u8(maps.metallic.data[i]));
    }
    png::encode_rgb8(maps.width, maps.height_px, &rgb)
}

/// Encode DCC / UE RMA PNG in memory: `R=Roughness, G=Metallic, B=AO`.
pub fn encode_packed_rma_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(f32_to_u8(maps.roughness.data[i]));
        rgb.push(f32_to_u8(maps.metallic.data[i]));
        rgb.push(f32_to_u8(maps.ao.data[i]));
    }
    png::encode_rgb8(maps.width, maps.height_px, &rgb)
}

/// Encode Unity URP/HDRP MaskMap RGBA PNG in memory:
/// `R=Metallic, G=AO, B=Height/Detail, A=Smoothness (1.0 - Roughness)`.
pub fn encode_packed_unity_maskmap_png(maps: &PbrMaps) -> Vec<u8> {
    let n = (maps.width as usize) * (maps.height_px as usize);
    let mut rgba = Vec::with_capacity(n * 4);
    for i in 0..n {
        rgba.push(f32_to_u8(maps.metallic.data[i]));
        rgba.push(f32_to_u8(maps.ao.data[i]));
        rgba.push(f32_to_u8(maps.height.data[i]));
        rgba.push(f32_to_u8(1.0 - maps.roughness.data[i]));
    }
    png::encode_rgba8(maps.width, maps.height_px, &rgba)
}

/// Encode an exact 2x2 periodic albedo seamlessness QA image (`tile_2x2.png`) in memory.
/// Each quadrant `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)` is pixel-for-pixel identical (downsampled
/// cleanly to `<= 512` per tile if the source exceeds 512px so 4K/8K QA exports stay snappy).
pub fn encode_tile_check_2x2_png(maps: &PbrMaps) -> Vec<u8> {
    let tw = maps.width.clamp(1, 512) as usize;
    let th = maps.height_px.clamp(1, 512) as usize;
    let mut tile_rgb = vec![0u8; tw * th * 3];
    let exact = tw == maps.width as usize && th == maps.height_px as usize;
    for y in 0..th {
        let v = y as f32 / th as f32;
        for x in 0..tw {
            let p = if exact {
                maps.albedo.data[y * tw + x]
            } else {
                maps.albedo.sample_bilinear(x as f32 / tw as f32, v)
            };
            let off = (y * tw + x) * 3;
            tile_rgb[off] = f32_to_u8(linear_to_srgb(p[0]));
            tile_rgb[off + 1] = f32_to_u8(linear_to_srgb(p[1]));
            tile_rgb[off + 2] = f32_to_u8(linear_to_srgb(p[2]));
        }
    }
    let out_w = tw * 2;
    let out_h = th * 2;
    let mut out = vec![0u8; out_w * out_h * 3];
    for qy in 0..2 {
        for qx in 0..2 {
            for y in 0..th {
                let src_row = &tile_rgb[(y * tw * 3)..((y + 1) * tw * 3)];
                let dy = qy * th + y;
                let dst_start = (dy * out_w + qx * tw) * 3;
                out[dst_start..dst_start + tw * 3].copy_from_slice(src_row);
            }
        }
    }
    png::encode_rgb8(out_w as u32, out_h as u32, &out)
}

/// Encode a clean 2x3 PBR contact sheet (`contact_sheet.png`) with 2px dark divider lines:
/// Row 0: `[Albedo (sRGB) | Normal (RGB) | Roughness (Gray)]`
/// Row 1: `[Metallic (Gray) | AO (Gray) | Height (Gray)]`
pub fn encode_contact_sheet_png(maps: &PbrMaps, cell: u32) -> Vec<u8> {
    let cs = cell.clamp(32, 512) as usize;
    let gap = 2usize;
    let out_w = cs * 3 + gap * 2;
    let out_h = cs * 2 + gap;
    // Crisp dark charcoal divider background (#1c1f24)
    let mut rgb = vec![0u8; out_w * out_h * 3];
    for px in rgb.chunks_exact_mut(3) {
        px[0] = 0x1c;
        px[1] = 0x1f;
        px[2] = 0x24;
    }

    let exact = cs == maps.width as usize && cs == maps.height_px as usize;
    for row in 0..2 {
        for col in 0..3 {
            let panel = row * 3 + col;
            let ox = col * (cs + gap);
            let oy = row * (cs + gap);
            for y in 0..cs {
                let v = y as f32 / cs as f32;
                for x in 0..cs {
                    let u = x as f32 / cs as f32;
                    let idx = y * cs + x;
                    let pix: [u8; 3] = match panel {
                        0 => {
                            let c = if exact { maps.albedo.data[idx] } else { maps.albedo.sample_bilinear(u, v) };
                            [
                                f32_to_u8(linear_to_srgb(c[0])),
                                f32_to_u8(linear_to_srgb(c[1])),
                                f32_to_u8(linear_to_srgb(c[2])),
                            ]
                        }
                        1 => {
                            let c = if exact { maps.normal.data[idx] } else { maps.normal.sample_bilinear(u, v) };
                            [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]
                        }
                        2 => {
                            let val = f32_to_u8(if exact { maps.roughness.data[idx] } else { maps.roughness.sample_bilinear(u, v) });
                            [val, val, val]
                        }
                        3 => {
                            let val = f32_to_u8(if exact { maps.metallic.data[idx] } else { maps.metallic.sample_bilinear(u, v) });
                            [val, val, val]
                        }
                        4 => {
                            let val = f32_to_u8(if exact { maps.ao.data[idx] } else { maps.ao.sample_bilinear(u, v) });
                            [val, val, val]
                        }
                        _ => {
                            let val = f32_to_u8(if exact { maps.height.data[idx] } else { maps.height.sample_bilinear(u, v) });
                            [val, val, val]
                        }
                    };
                    let off = ((oy + y) * out_w + (ox + x)) * 3;
                    rgb[off] = pix[0];
                    rgb[off + 1] = pix[1];
                    rgb[off + 2] = pix[2];
                }
            }
        }
    }
    png::encode_rgb8(out_w as u32, out_h as u32, &rgb)
}

/// Encode a tangent-space normal buffer as 8-bit or 16-bit RGB PNG with exact discrete Green-channel
/// inversion (`255 - g` / `65535 - g`) when `flip_green` is true (OpenGL `+Y` <-> DirectX `-Y`).
pub fn encode_normal_buf_png(buf: &ColorBuf, flip_green: bool, normal_16bit: bool) -> Vec<u8> {
    let n = (buf.width as usize) * (buf.height as usize);
    if normal_16bit {
        let mut rgb16 = Vec::with_capacity(n * 3);
        for p in &buf.data {
            let g_raw = f32_to_u16(p[1]);
            let g = if flip_green { 65535u16 - g_raw } else { g_raw };
            rgb16.push(f32_to_u16(p[0]));
            rgb16.push(g);
            rgb16.push(f32_to_u16(p[2]));
        }
        png::encode_rgb16(buf.width, buf.height, &rgb16)
    } else {
        let mut rgb = Vec::with_capacity(n * 3);
        for p in &buf.data {
            let g_raw = f32_to_u8(p[1]);
            let g = if flip_green { 255u8 - g_raw } else { g_raw };
            rgb.push(f32_to_u8(p[0]));
            rgb.push(g);
            rgb.push(f32_to_u8(p[2]));
        }
        png::encode_rgb8(buf.width, buf.height, &rgb)
    }
}

/// Encode `maps.normal` as 8-bit or 16-bit RGB PNG converted to `target_format` (`OpenGl` `+Y` or `DirectX` `-Y`).
pub fn encode_normal_png(
    maps: &PbrMaps,
    target_format: NormalFormat,
    normal_16bit: bool,
) -> Vec<u8> {
    let flip = target_format != maps.normal_format;
    encode_normal_buf_png(&maps.normal, flip, normal_16bit)
}

/// Encode any real-time engine channel-packed PNG in memory.
pub fn encode_packed_png(maps: &PbrMaps, format: PackFormat) -> Vec<u8> {
    match format {
        PackFormat::Orm => encode_packed_orm_png(maps),
        PackFormat::Rma => encode_packed_rma_png(maps),
        PackFormat::Unity => encode_packed_unity_maskmap_png(maps),
    }
}

#[derive(Debug, Clone, Copy)]
enum PackChannelSrc {
    Zero,
    One,
    Ao,
    Roughness,
    Metallic,
    Height,
    Opacity,
    Clearcoat,
    Anisotropy,
    Subsurface,
    Albedo(usize),
    Normal(usize),
    Emissive(usize),
}

#[derive(Debug, Clone, Copy)]
struct PackTerm {
    src: PackChannelSrc,
    invert: bool,
}

impl PackTerm {
    fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let (invert, inner) = if let Some(rest) = s.strip_prefix("1-") {
            (true, rest.trim())
        } else if let Some(rest) = s.strip_prefix("1 -") {
            (true, rest.trim())
        } else {
            (false, s)
        };
        if inner.is_empty() {
            return Err(format!("missing channel source in expression '{raw}'"));
        }
        let src = match inner.to_ascii_lowercase().as_str() {
            "0" | "0.0" => PackChannelSrc::Zero,
            "1" | "1.0" => PackChannelSrc::One,
            "ao" | "occlusion" => PackChannelSrc::Ao,
            "roughness" | "rough" => PackChannelSrc::Roughness,
            "metallic" | "metalness" | "metal" => PackChannelSrc::Metallic,
            "height" | "disp" | "displacement" => PackChannelSrc::Height,
            "opacity" | "alpha" => PackChannelSrc::Opacity,
            "clearcoat" | "coat" => PackChannelSrc::Clearcoat,
            "anisotropy" | "aniso" => PackChannelSrc::Anisotropy,
            "subsurface" | "sss" | "thickness" => PackChannelSrc::Subsurface,
            "albedo.r" => PackChannelSrc::Albedo(0),
            "albedo.g" => PackChannelSrc::Albedo(1),
            "albedo.b" => PackChannelSrc::Albedo(2),
            "normal.x" => PackChannelSrc::Normal(0),
            "normal.y" => PackChannelSrc::Normal(1),
            "normal.z" => PackChannelSrc::Normal(2),
            "emissive.r" => PackChannelSrc::Emissive(0),
            "emissive.g" => PackChannelSrc::Emissive(1),
            "emissive.b" => PackChannelSrc::Emissive(2),
            other => {
                return Err(format!(
                    "unknown pack channel '{other}' in '{raw}' (expected ao|roughness|metallic|height|opacity|clearcoat|anisotropy|subsurface|albedo.r|g|b|normal.x|y|z|emissive.r|g|b|0|1)"
                ));
            }
        };
        Ok(Self { src, invert })
    }

    #[inline]
    fn sample(self, maps: &PbrMaps, i: usize) -> u8 {
        let v = match self.src {
            PackChannelSrc::Zero => 0.0,
            PackChannelSrc::One => 1.0,
            PackChannelSrc::Ao => maps.ao.data[i],
            PackChannelSrc::Roughness => maps.roughness.data[i],
            PackChannelSrc::Metallic => maps.metallic.data[i],
            PackChannelSrc::Height => maps.height.data[i],
            PackChannelSrc::Opacity => maps.opacity.as_ref().map_or(1.0, |b| b.data[i]),
            PackChannelSrc::Clearcoat => maps.clearcoat.as_ref().map_or(0.0, |b| b.data[i]),
            PackChannelSrc::Anisotropy => maps.anisotropy.as_ref().map_or(0.0, |b| b.data[i]),
            PackChannelSrc::Subsurface => maps.subsurface.as_ref().map_or(0.0, |b| b.data[i]),
            PackChannelSrc::Albedo(c) => linear_to_srgb(maps.albedo.data[i][c]),
            PackChannelSrc::Normal(c) => maps.normal.data[i][c],
            PackChannelSrc::Emissive(c) => maps
                .emissive
                .as_ref()
                .map_or(0.0, |b| linear_to_srgb(b.data[i][c])),
        };
        f32_to_u8(if self.invert { 1.0 - v } else { v })
    }
}

/// Parse a custom 3- or 4-channel packing expression (e.g. `"R=ao,G=roughness,B=metallic,A=opacity"`
/// or `"R=metallic,G=ao,B=height,A=1-roughness"`) and encode as RGB8 (3-channel) or RGBA8 (4-channel)
/// PNG bytes in memory. Returns `(png_bytes, is_rgba)`.
#[inline(never)]
pub fn encode_packed_expr_png(maps: &PbrMaps, expr: &str) -> Result<(Vec<u8>, bool), String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err("empty --pack-expr (expected e.g. R=ao,G=roughness,B=metallic[,A=opacity])".to_string());
    }
    let mut slots: [Option<PackTerm>; 4] = [None; 4];
    for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (lhs, rhs) = part.split_once('=').ok_or_else(|| {
            format!("invalid --pack-expr clause '{part}' (expected <R|G|B|A>=<channel>)")
        })?;
        let idx = match lhs.trim().to_ascii_uppercase().as_str() {
            "R" => 0,
            "G" => 1,
            "B" => 2,
            "A" => 3,
            other => {
                return Err(format!(
                    "unknown target channel '{other}' in --pack-expr (expected R, G, B, or A)"
                ));
            }
        };
        if slots[idx].is_some() {
            return Err(format!("duplicate target channel '{}' in --pack-expr", lhs.trim()));
        }
        slots[idx] = Some(PackTerm::parse(rhs)?);
    }
    let r = slots[0].ok_or("missing R channel in --pack-expr")?;
    let g = slots[1].ok_or("missing G channel in --pack-expr")?;
    let b = slots[2].ok_or("missing B channel in --pack-expr")?;
    let n = (maps.width as usize) * (maps.height_px as usize);

    if let Some(a) = slots[3] {
        let mut rgba = Vec::with_capacity(n * 4);
        for i in 0..n {
            rgba.push(r.sample(maps, i));
            rgba.push(g.sample(maps, i));
            rgba.push(b.sample(maps, i));
            rgba.push(a.sample(maps, i));
        }
        Ok((png::encode_rgba8(maps.width, maps.height_px, &rgba), true))
    } else {
        let mut rgb = Vec::with_capacity(n * 3);
        for i in 0..n {
            rgb.push(r.sample(maps, i));
            rgb.push(g.sample(maps, i));
            rgb.push(b.sample(maps, i));
        }
        Ok((png::encode_rgb8(maps.width, maps.height_px, &rgb), false))
    }
}

/// One evaluated variant inside a Look-Dev parameter sweep.
#[derive(Debug, Clone)]
pub struct SweepEntry {
    pub value: String,
    pub score: u32,
    pub passed: bool,
    pub roughness_mean: f32,
    pub albedo_luma_mean: f32,
    pub seam_mse_max: f64,
    pub compute_ms: f64,
}

/// Complete Look-Dev parameter sweep result: stitched horizontal sRGB albedo comparison strip
/// (`strip_png`) + per-variant PBR audit & physical summary metrics.
#[derive(Debug, Clone)]
pub struct SweepResult {
    pub material: String,
    pub param: String,
    pub tile_res: u32,
    pub strip_width: u32,
    pub strip_height: u32,
    pub entries: Vec<SweepEntry>,
    pub strip_png: Vec<u8>,
}

impl SweepResult {
    pub fn to_json(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .entries
            .iter()
            .map(|e| {
                JsonValue::obj(vec![
                    ("value", JsonValue::s(&e.value)),
                    ("score", JsonValue::u(e.score as usize)),
                    ("passed", JsonValue::b(e.passed)),
                    (
                        "roughness_mean",
                        JsonValue::n((e.roughness_mean as f64 * 10000.0).round() / 10000.0),
                    ),
                    (
                        "albedo_luma_mean",
                        JsonValue::n((e.albedo_luma_mean as f64 * 10000.0).round() / 10000.0),
                    ),
                    (
                        "seam_mse_max",
                        JsonValue::n((e.seam_mse_max * 1_000_000.0).round() / 1_000_000.0),
                    ),
                    (
                        "compute_ms",
                        JsonValue::n((e.compute_ms * 100.0).round() / 100.0),
                    ),
                ])
            })
            .collect();
        JsonValue::obj(vec![
            ("material", JsonValue::s(&self.material)),
            ("param", JsonValue::s(&self.param)),
            ("tile_res", JsonValue::u(self.tile_res as usize)),
            ("strip_width", JsonValue::u(self.strip_width as usize)),
            ("strip_height", JsonValue::u(self.strip_height as usize)),
            ("variants", JsonValue::arr(items)),
        ])
    }
}

/// Parse `<node.key>=<v1>,<v2>,...` (e.g. `bricks.damage=0.05,0.25,0.45`) into `(key, values)`.
pub fn parse_param_sweep_spec(spec: &str) -> Result<(String, Vec<String>), String> {
    let (k, raw_vals) = spec
        .split_once('=')
        .ok_or_else(|| format!("--param expects <node.key=v1,v2,...>, got '{spec}'"))?;
    let key = k.trim();
    if key.is_empty() {
        return Err("empty parameter key in --param".to_string());
    }
    let vals: Vec<String> = raw_vals
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if vals.is_empty() {
        return Err(format!("--param '{spec}' requires at least 1 value"));
    }
    if vals.len() > 16 {
        return Err(format!("--param supports at most 16 values (got {})", vals.len()));
    }
    Ok((key.to_string(), vals))
}

/// Evaluate a material graph across `values` for parameter `param_key` (`node.param` or `seed`),
/// stitching all resulting sRGB albedo tiles horizontally with `2px` charcoal dividers (`#1c1f24`).
pub fn run_param_sweep(
    base_graph: &crate::dsl::MaterialGraph,
    param_key: &str,
    values: &[String],
    res: u32,
    backend: crate::EvalBackend,
) -> Result<SweepResult, String> {
    if values.is_empty() {
        return Err("parameter sweep requires at least 1 value".to_string());
    }
    let tile = res.clamp(64, 1024);
    let gap: usize = 2;
    let count = values.len();
    let strip_w = (tile as usize) * count + gap * count.saturating_sub(1);
    let strip_h = tile as usize;
    let mut rgb = vec![0u8; strip_w * strip_h * 3];
    for px in rgb.chunks_exact_mut(3) {
        px[0] = 28;
        px[1] = 31;
        px[2] = 36;
    }

    let mut entries = Vec::with_capacity(count);
    for (idx, val) in values.iter().enumerate() {
        let mut g = base_graph.clone();
        g.apply_patch(param_key, val)?;
        let maps = crate::evaluate(&g, Some(tile), backend)?;
        let audit = crate::audit::audit_pbr_maps(&maps);

        let n = maps.roughness.data.len().max(1) as f32;
        let r_mean = maps.roughness.data.iter().copied().sum::<f32>() / n;
        let l_mean = maps
            .albedo
            .data
            .iter()
            .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
            .sum::<f32>()
            / n;

        let ox = idx * ((tile as usize) + gap);
        let tw = tile as usize;
        for y in 0..tw {
            for x in 0..tw {
                let c = maps.albedo.data[y * tw + x];
                let off = (y * strip_w + (ox + x)) * 3;
                rgb[off] = f32_to_u8(linear_to_srgb(c[0]));
                rgb[off + 1] = f32_to_u8(linear_to_srgb(c[1]));
                rgb[off + 2] = f32_to_u8(linear_to_srgb(c[2]));
            }
        }

        entries.push(SweepEntry {
            value: val.clone(),
            score: audit.score,
            passed: audit.passed,
            roughness_mean: r_mean,
            albedo_luma_mean: l_mean,
            seam_mse_max: audit.seam_mse_max,
            compute_ms: maps.compute_ms,
        });
    }

    let strip_png = png::encode_rgb8(strip_w as u32, strip_h as u32, &rgb);
    Ok(SweepResult {
        material: base_graph.name.clone(),
        param: param_key.to_string(),
        tile_res: tile,
        strip_width: strip_w as u32,
        strip_height: strip_h as u32,
        entries,
        strip_png,
    })
}

const PACK_BIT_ORM: u8 = 1 << 0;
const PACK_BIT_RMA: u8 = 1 << 1;
const PACK_BIT_UNITY: u8 = 1 << 2;
const PACK_BIT_GODOT_GL: u8 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackTarget {
    /// Unreal Engine / glTF ORM (RGB: R=AO, G=Roughness, B=Metallic)
    Unreal,
    /// DCC / UE RMA (RGB: R=Roughness, G=Metallic, B=AO)
    Rma,
    /// Unity HDRP/URP MaskMap (RGBA: R=Metallic, G=AO, B=Detail/Height, A=Smoothness = 1-Roughness)
    Unity,
    /// Godot 4 (ORM + guaranteed OpenGL +Y normal map)
    Godot,
    /// Export ORM + RMA + Unity MaskMap
    All,
    /// Comma-separated combination bitmask (e.g. `orm,rma`, `orm,unity`, `orm,rma,unity`)
    Custom(u8),
}

impl PackTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            PackTarget::Unreal => "unreal",
            PackTarget::Rma => "rma",
            PackTarget::Unity => "unity",
            PackTarget::Godot => "godot",
            PackTarget::All => "all",
            PackTarget::Custom(_) => "custom",
        }
    }

    pub fn want_orm(self) -> bool {
        match self {
            PackTarget::Unreal | PackTarget::Godot | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_ORM) != 0,
            _ => false,
        }
    }

    pub fn want_rma(self) -> bool {
        match self {
            PackTarget::Rma | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_RMA) != 0,
            _ => false,
        }
    }

    pub fn want_unity(self) -> bool {
        match self {
            PackTarget::Unity | PackTarget::All => true,
            PackTarget::Custom(b) => (b & PACK_BIT_UNITY) != 0,
            _ => false,
        }
    }

    pub fn want_godot_gl_normal(self) -> bool {
        match self {
            PackTarget::Godot => true,
            PackTarget::Custom(b) => (b & PACK_BIT_GODOT_GL) != 0,
            _ => false,
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("empty --pack specification (expected orm|rma|unity|unreal|godot|all)".to_string());
        }
        if parts.len() == 1 {
            return match parts[0].to_ascii_lowercase().as_str() {
                "unreal" | "ue" | "ue5" | "orm" => Ok(PackTarget::Unreal),
                "rma" => Ok(PackTarget::Rma),
                "unity" | "hdrp" | "urp" | "maskmap" => Ok(PackTarget::Unity),
                "godot" | "godot4" => Ok(PackTarget::Godot),
                "all" | "both" => Ok(PackTarget::All),
                other => Err(format!(
                    "unknown --pack target '{other}' (expected orm|rma|unity|unreal|godot|all)"
                )),
            };
        }
        let mut bits = 0u8;
        for part in parts {
            match part.to_ascii_lowercase().as_str() {
                "unreal" | "ue" | "ue5" | "orm" => bits |= PACK_BIT_ORM,
                "rma" => bits |= PACK_BIT_RMA,
                "unity" | "hdrp" | "urp" | "maskmap" => bits |= PACK_BIT_UNITY,
                "godot" | "godot4" => bits |= PACK_BIT_ORM | PACK_BIT_GODOT_GL,
                "all" | "both" => bits |= PACK_BIT_ORM | PACK_BIT_RMA | PACK_BIT_UNITY,
                other => {
                    return Err(format!(
                        "unknown --pack target '{other}' in '{s}' (expected orm|rma|unity|unreal|godot|all)"
                    ));
                }
            }
        }
        Ok(PackTarget::Custom(bits))
    }
}

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub png: bool,
    pub exr: bool,
    pub orm: bool,
    pub pack: PackTarget,
    pub glb: bool,
    pub glb_max_res: u32,
    pub html: bool,
    pub mtlx: bool,
    pub usd: bool,
    pub normal_16bit: bool,
    pub normal_format: Option<NormalFormat>,
    pub mipmaps: bool,
    pub tile_check: bool,
    pub contact_sheet: bool,
    pub obj: bool,
    pub mesh_res: u32,
    pub disp_scale: f32,
    pub stl: bool,
    pub size_mm: f32,
    pub disp_mm: f32,
    pub base_mm: f32,
    pub engine: EngineTargets,
    pub pack_expr: Option<String>,
    pub lods: Vec<u32>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            png: true,
            exr: false,
            orm: true,
            pack: PackTarget::Unreal,
            glb: true,
            glb_max_res: 1024,
            html: false,
            mtlx: false,
            usd: false,
            normal_16bit: false,
            normal_format: None,
            mipmaps: false,
            tile_check: false,
            contact_sheet: false,
            obj: false,
            mesh_res: 64,
            disp_scale: 0.08,
            stl: false,
            size_mm: 50.0,
            disp_mm: 3.0,
            base_mm: 2.0,
            engine: EngineTargets::NONE,
            pack_expr: None,
            lods: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportSummary {
    pub files: Vec<PathBuf>,
    pub export_ms: f64,
}

/// Export all requested PBR channels in parallel across CPU threads!
#[cfg(target_arch = "wasm32")]
pub fn export_pbr_maps(
    _maps: &PbrMaps,
    _out_dir: &Path,
    _opts: &ExportOptions,
) -> Result<ExportSummary, String> {
    Err("filesystem export_pbr_maps is unavailable on wasm32; use in-memory encoders (png/exr/glb/html/mtlx/usd)".to_string())
}

/// Export all requested PBR channels in parallel across CPU threads!
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn write_file_rec(files: &mut Vec<PathBuf>, p: PathBuf, bytes: &[u8]) -> Result<(), String> {
    fs::write(&p, bytes).map_err(|e| format!("write {} failed: {e}", p.display()))?;
    files.push(p);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn write_mip_or_lod_maps(
    dir: &Path,
    name_prefix: &str,
    mip: &crate::mipmap::MipLevel,
    flip_normal_y: bool,
    normal_16bit: bool,
    files: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mw = mip.width;
    let mh = mip.height;
    let mn = (mw as usize) * (mh as usize);
    let alb_png = if let Some(ref op) = mip.opacity {
        let mut rgba = Vec::with_capacity(mn * 4);
        for (p, &a) in mip.albedo.data.iter().zip(op.data.iter()) {
            rgba.push(f32_to_u8(linear_to_srgb(p[0])));
            rgba.push(f32_to_u8(linear_to_srgb(p[1])));
            rgba.push(f32_to_u8(linear_to_srgb(p[2])));
            rgba.push(f32_to_u8(a));
        }
        png::encode_rgba8(mw, mh, &rgba)
    } else {
        let mut rgb = Vec::with_capacity(mn * 3);
        for p in &mip.albedo.data {
            rgb.push(f32_to_u8(linear_to_srgb(p[0])));
            rgb.push(f32_to_u8(linear_to_srgb(p[1])));
            rgb.push(f32_to_u8(linear_to_srgb(p[2])));
        }
        png::encode_rgb8(mw, mh, &rgb)
    };
    let nrm_png = encode_normal_buf_png(&mip.normal, flip_normal_y, normal_16bit);
    let rgh_png = png::encode_gray8(mw, mh, &mip.roughness.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>());
    let met_png = png::encode_gray8(mw, mh, &mip.metallic.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>());
    let hgt_png = png::encode_gray16(mw, mh, &mip.height_map.data.iter().map(|&v| f32_to_u16(v)).collect::<Vec<u16>>());
    let ao_png = png::encode_gray8(mw, mh, &mip.ao.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>());

    for (ch, bytes) in [
        ("albedo", alb_png),
        ("normal", nrm_png),
        ("roughness", rgh_png),
        ("metallic", met_png),
        ("height", hgt_png),
        ("ao", ao_png),
    ] {
        write_file_rec(files, dir.join(format!("{name_prefix}_{ch}.png")), &bytes)?;
    }
    if let Some(ref op) = mip.opacity {
        let op_png = png::encode_gray8(mw, mh, &op.data.iter().map(|&v| f32_to_u8(v)).collect::<Vec<u8>>());
        write_file_rec(files, dir.join(format!("{name_prefix}_opacity.png")), &op_png)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn export_pbr_maps(
    maps: &PbrMaps,
    out_dir: &Path,
    opts: &ExportOptions,
) -> Result<ExportSummary, String> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

    let w = maps.width;
    let h = maps.height_px;
    let n = (w as usize) * (h as usize);
    let prefix = sanitize_name(&maps.name);

    let mut files: Vec<PathBuf> = Vec::new();

    let out_normal_fmt = opts.normal_format.unwrap_or(maps.normal_format);
    let flip_normal_y = out_normal_fmt != maps.normal_format;

    enum EncodeTask<'a> {
        Srgb(&'a ColorBuf),
        SrgbAlpha(&'a ColorBuf, &'a [f32]),
        Gray8(&'a [f32]),
        Gray16(&'a [f32]),
        Normal(NormalFormat),
        NormalBuf(&'a ColorBuf),
        Orm,
        Rma,
        Unity,
        ExrRgb(&'a [[f32; 4]], bool),
        ExrScalar(&'a [f32]),
    }

    let exec_task = |task: EncodeTask<'_>| -> Vec<u8> {
        match task {
            EncodeTask::Srgb(buf) => {
                let mut rgb = Vec::with_capacity(n * 3);
                for p in &buf.data {
                    rgb.push(f32_to_u8(linear_to_srgb(p[0])));
                    rgb.push(f32_to_u8(linear_to_srgb(p[1])));
                    rgb.push(f32_to_u8(linear_to_srgb(p[2])));
                }
                png::encode_rgb8(w, h, &rgb)
            }
            EncodeTask::SrgbAlpha(buf, alpha) => {
                let mut rgba = Vec::with_capacity(n * 4);
                for (p, &a) in buf.data.iter().zip(alpha.iter()) {
                    rgba.push(f32_to_u8(linear_to_srgb(p[0])));
                    rgba.push(f32_to_u8(linear_to_srgb(p[1])));
                    rgba.push(f32_to_u8(linear_to_srgb(p[2])));
                    rgba.push(f32_to_u8(a));
                }
                png::encode_rgba8(w, h, &rgba)
            }
            EncodeTask::Gray8(data) => {
                let gray: Vec<u8> = data.iter().map(|&v| f32_to_u8(v)).collect();
                png::encode_gray8(w, h, &gray)
            }
            EncodeTask::Gray16(data) => {
                let g16: Vec<u16> = data.iter().map(|&v| f32_to_u16(v)).collect();
                png::encode_gray16(w, h, &g16)
            }
            EncodeTask::Normal(fmt) => encode_normal_png(maps, fmt, opts.normal_16bit),
            EncodeTask::NormalBuf(buf) => {
                encode_normal_buf_png(buf, flip_normal_y, opts.normal_16bit)
            }
            EncodeTask::Orm => encode_packed_orm_png(maps),
            EncodeTask::Rma => encode_packed_rma_png(maps),
            EncodeTask::Unity => encode_packed_unity_maskmap_png(maps),
            EncodeTask::ExrRgb(data, flip) => {
                if flip {
                    let flipped: Vec<[f32; 4]> = data
                        .iter()
                        .map(|p| [p[0], (1.0 - p[1]).clamp(0.0, 1.0), p[2], p[3]])
                        .collect();
                    exr::encode_exr_rgb_f32(w, h, &flipped)
                } else {
                    exr::encode_exr_rgb_f32(w, h, data)
                }
            }
            EncodeTask::ExrScalar(data) => exr::encode_exr_scalar_f32(w, h, data),
        }
    };

    let run_jobs = |jobs: Vec<(Vec<PathBuf>, EncodeTask<'_>)>,
                    out_files: &mut Vec<PathBuf>|
     -> Result<(), String> {
        let encoded: Vec<(Vec<PathBuf>, Vec<u8>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(jobs.len());
            for (paths, task) in jobs {
                handles.push((paths, s.spawn(move || exec_task(task))));
            }
            let mut res = Vec::with_capacity(handles.len());
            for (paths, h) in handles {
                let bytes = h
                    .join()
                    .map_err(|_| "encoder worker thread panicked".to_string())?;
                res.push((paths, bytes));
            }
            Ok::<_, String>(res)
        })?;
        for (paths, bytes) in encoded {
            for p in paths {
                fs::write(&p, &bytes)
                    .map_err(|e| format!("write {} failed: {e}", p.display()))?;
                out_files.push(p);
            }
        }
        Ok(())
    };

    let mk_job = |suffix: &str, task| (vec![out_dir.join(format!("{prefix}_{suffix}"))], task);

    if opts.png {
        let want_orm = opts.orm && opts.pack.want_orm();
        let want_rma = opts.orm && opts.pack.want_rma();
        let want_unity_mask = opts.orm && opts.pack.want_unity();
        let want_godot_gl_nrm = opts.pack.want_godot_gl_normal();

        let alb_task = match maps.opacity {
            Some(ref op) => EncodeTask::SrgbAlpha(&maps.albedo, &op.data),
            None => EncodeTask::Srgb(&maps.albedo),
        };
        let mut jobs: Vec<(Vec<PathBuf>, EncodeTask<'_>)> = vec![
            mk_job("albedo.png", alb_task),
            mk_job("normal.png", EncodeTask::Normal(out_normal_fmt)),
            mk_job("roughness.png", EncodeTask::Gray8(&maps.roughness.data)),
            mk_job("metallic.png", EncodeTask::Gray8(&maps.metallic.data)),
            mk_job("height.png", EncodeTask::Gray16(&maps.height.data)),
            mk_job("ao.png", EncodeTask::Gray8(&maps.ao.data)),
        ];
        if want_orm {
            jobs.push((
                vec![out_dir.join(format!("{prefix}_orm.png")), out_dir.join("packed_orm.png")],
                EncodeTask::Orm,
            ));
        }
        if want_rma {
            jobs.push((
                vec![out_dir.join(format!("{prefix}_rma.png")), out_dir.join("packed_rma.png")],
                EncodeTask::Rma,
            ));
        }
        if want_unity_mask {
            jobs.push((
                vec![out_dir.join(format!("{prefix}_maskmap.png")), out_dir.join("packed_maskmap.png")],
                EncodeTask::Unity,
            ));
        }
        if want_godot_gl_nrm {
            jobs.push(mk_job("normal_gl.png", EncodeTask::Normal(NormalFormat::OpenGl)));
        }
        if let Some(ref em) = maps.emissive {
            jobs.push(mk_job("emissive.png", EncodeTask::Srgb(em)));
        }
        if let Some(ref cc) = maps.clearcoat {
            jobs.push(mk_job("clearcoat.png", EncodeTask::Gray8(&cc.data)));
        }
        if let Some(ref bn) = maps.bent_normal {
            jobs.push(mk_job("bent_normal.png", EncodeTask::NormalBuf(bn)));
        }
        if let Some(ref an) = maps.anisotropy {
            jobs.push(mk_job("anisotropy.png", EncodeTask::Gray8(&an.data)));
        }
        if let Some(ref sss) = maps.subsurface {
            jobs.push(mk_job("subsurface.png", EncodeTask::Gray8(&sss.data)));
        }
        if let Some(ref op) = maps.opacity {
            jobs.push(mk_job("opacity.png", EncodeTask::Gray8(&op.data)));
        }
        run_jobs(jobs, &mut files)?;
    }

    if opts.exr {
        let mut jobs: Vec<(Vec<PathBuf>, EncodeTask<'_>)> = vec![
            mk_job("albedo.exr", EncodeTask::ExrRgb(&maps.albedo.data, false)),
            mk_job("normal.exr", EncodeTask::ExrRgb(&maps.normal.data, flip_normal_y)),
            mk_job("height.exr", EncodeTask::ExrScalar(&maps.height.data)),
            mk_job("roughness.exr", EncodeTask::ExrScalar(&maps.roughness.data)),
            mk_job("metallic.exr", EncodeTask::ExrScalar(&maps.metallic.data)),
            mk_job("ao.exr", EncodeTask::ExrScalar(&maps.ao.data)),
        ];
        if let Some(ref em) = maps.emissive {
            jobs.push(mk_job("emissive.exr", EncodeTask::ExrRgb(&em.data, false)));
        }
        if let Some(ref cc) = maps.clearcoat {
            jobs.push(mk_job("clearcoat.exr", EncodeTask::ExrScalar(&cc.data)));
        }
        if let Some(ref bn) = maps.bent_normal {
            jobs.push(mk_job("bent_normal.exr", EncodeTask::ExrRgb(&bn.data, false)));
        }
        if let Some(ref an) = maps.anisotropy {
            jobs.push(mk_job("anisotropy.exr", EncodeTask::ExrScalar(&an.data)));
        }
        if let Some(ref sss) = maps.subsurface {
            jobs.push(mk_job("subsurface.exr", EncodeTask::ExrScalar(&sss.data)));
        }
        if let Some(ref op) = maps.opacity {
            jobs.push(mk_job("opacity.exr", EncodeTask::ExrScalar(&op.data)));
        }
        run_jobs(jobs, &mut files)?;
    }

    if let Some(ref expr) = opts.pack_expr {
        let (packed_bytes, _) = encode_packed_expr_png(maps, expr)?;
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_packed.png")), &packed_bytes)?;
    }

    if opts.glb {
        let bytes = glb::encode_glb_material_sphere(maps, opts.glb_max_res);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_sphere.glb")), &bytes)?;
    }
    if opts.html {
        let s = html::encode_html_viewer(maps, opts.glb_max_res.min(512));
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_viewer.html")), s.as_bytes())?;
    }
    if opts.mtlx {
        let ext = if opts.exr && !opts.png { "exr" } else { "png" };
        let s = mtlx::encode_mtlx(maps, ext);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}.mtlx")), s.as_bytes())?;
    }
    if opts.usd {
        let ext = if opts.exr && !opts.png { "exr" } else { "png" };
        let s = usd::encode_usda(maps, ext);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}.usda")), s.as_bytes())?;
    }
    if opts.obj {
        let s = obj::export_displaced_obj(maps, opts.mesh_res, opts.disp_scale);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_relief.obj")), s.as_bytes())?;
    }
    if opts.stl {
        let bytes = stl::export_displaced_stl(maps, opts.mesh_res, opts.size_mm, opts.disp_mm, opts.base_mm);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_relief.stl")), &bytes)?;
    }
    if opts.engine.has_godot() {
        let s = engine::encode_godot_tres(maps);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_godot.tres")), s.as_bytes())?;
    }
    if opts.engine.has_unity() {
        let s = engine::encode_unity_mat(maps);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_unity.mat")), s.as_bytes())?;
    }
    if opts.engine.has_threejs() {
        let s = engine::encode_threejs_mjs(maps);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_threejs.mjs")), s.as_bytes())?;
    }
    if opts.engine.has_unreal() {
        let s = engine::encode_unreal_py(maps);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_unreal.py")), s.as_bytes())?;
    }
    if opts.engine.has_blender() {
        let s = engine::encode_blender_py(maps);
        write_file_rec(&mut files, out_dir.join(format!("{prefix}_blender.py")), s.as_bytes())?;
    }

    let cached_chain = if opts.mipmaps || !opts.lods.is_empty() {
        Some(crate::mipmap::generate_pbr_mipmaps(maps, None))
    } else {
        None
    };

    if opts.mipmaps
        && let Some(ref chain) = cached_chain
    {
        let mip_dir = out_dir.join("mipmaps");
        fs::create_dir_all(&mip_dir).map_err(|e| format!("create mipmaps dir failed: {e}"))?;
        for mip in chain {
            write_mip_or_lod_maps(
                &mip_dir,
                &format!("mip{}", mip.level),
                mip,
                flip_normal_y,
                opts.normal_16bit,
                &mut files,
            )?;
        }
    }

    if !opts.lods.is_empty()
        && let Some(ref chain) = cached_chain
    {
        for &sz in &opts.lods {
            if let Some(lod) = crate::mipmap::generate_pbr_lod_from_chain(chain, sz) {
                let lod_dir = out_dir.join(format!("lod_{sz}"));
                fs::create_dir_all(&lod_dir)
                    .map_err(|e| format!("create lod_{sz} dir failed: {e}"))?;
                write_mip_or_lod_maps(
                    &lod_dir,
                    &prefix,
                    &lod,
                    flip_normal_y,
                    opts.normal_16bit,
                    &mut files,
                )?;
            }
        }
    }

    if opts.tile_check {
        let p = out_dir.join("tile_2x2.png");
        fs::write(&p, encode_tile_check_2x2_png(maps))
            .map_err(|e| format!("write tile_2x2.png failed: {e}"))?;
        files.push(p);
    }

    if opts.contact_sheet {
        let cell = maps.width.min(maps.height_px).clamp(64, 256);
        let p = out_dir.join("contact_sheet.png");
        fs::write(&p, encode_contact_sheet_png(maps, cell))
            .map_err(|e| format!("write contact_sheet.png failed: {e}"))?;
        files.push(p);
    }

    // Write manifest.json
    let manifest = JsonValue::obj(vec![
        ("material", JsonValue::s(maps.name.clone())),
        ("width", JsonValue::u(w as usize)),
        ("height", JsonValue::u(h as usize)),
        ("normal_format", JsonValue::s(out_normal_fmt.as_str())),
        ("normal_16bit", JsonValue::b(opts.normal_16bit)),
        ("pack_target", JsonValue::s(opts.pack.as_str())),
        ("has_emissive", JsonValue::b(maps.emissive.is_some())),
        ("has_clearcoat", JsonValue::b(maps.clearcoat.is_some())),
        ("has_bent_normal", JsonValue::b(maps.bent_normal.is_some())),
        ("has_anisotropy", JsonValue::b(maps.anisotropy.is_some())),
        ("has_subsurface", JsonValue::b(maps.subsurface.is_some())),
        ("has_opacity", JsonValue::b(maps.opacity.is_some())),
        ("backend", JsonValue::s(maps.backend.clone())),
        ("compute_ms", JsonValue::n((maps.compute_ms * 100.0).round() / 100.0)),
        (
            "files",
            JsonValue::arr(
                files
                    .iter()
                    .map(|p| JsonValue::s(p.file_name().unwrap_or_default().to_string_lossy().to_string()))
                    .collect(),
            ),
        ),
    ]);
    let mp = out_dir.join(format!("{prefix}_manifest.json"));
    fs::write(&mp, manifest.to_json_pretty())
        .map_err(|e| format!("write manifest failed: {e}"))?;
    files.push(mp);

    Ok(ExportSummary {
        files,
        export_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// One material record produced by studio batch CI building (`rugor batch`).
#[derive(Debug, Clone)]
pub struct BatchEntry {
    pub file: String,
    pub stem: String,
    pub material: String,
    pub ok: bool,
    pub passed: bool,
    pub score: u32,
    pub compute_ms: f64,
    pub export_ms: f64,
    pub total_ms: f64,
    pub files: Vec<String>,
    pub error: Option<String>,
}

/// Directory-wide studio batch build catalog (`catalog.json`).
#[derive(Debug, Clone)]
pub struct BatchCatalog {
    pub input_dir: String,
    pub out_dir: String,
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub passed_audit: usize,
    pub total_ms: f64,
    pub materials: Vec<BatchEntry>,
}

impl BatchCatalog {
    pub fn to_json(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .materials
            .iter()
            .map(|m| {
                let mut fields = vec![
                    ("file", JsonValue::s(&m.file)),
                    ("stem", JsonValue::s(&m.stem)),
                    ("material", JsonValue::s(&m.material)),
                    ("ok", JsonValue::b(m.ok)),
                    ("passed", JsonValue::b(m.passed)),
                    ("score", JsonValue::u(m.score as usize)),
                    (
                        "compute_ms",
                        JsonValue::n((m.compute_ms * 100.0).round() / 100.0),
                    ),
                    (
                        "export_ms",
                        JsonValue::n((m.export_ms * 100.0).round() / 100.0),
                    ),
                    (
                        "total_ms",
                        JsonValue::n((m.total_ms * 100.0).round() / 100.0),
                    ),
                    (
                        "files",
                        JsonValue::arr(m.files.iter().map(JsonValue::s).collect()),
                    ),
                ];
                if let Some(ref err) = m.error {
                    fields.push(("error", JsonValue::s(err)));
                }
                JsonValue::obj(fields)
            })
            .collect();
        JsonValue::obj(vec![
            ("input_dir", JsonValue::s(&self.input_dir)),
            ("out_dir", JsonValue::s(&self.out_dir)),
            ("total", JsonValue::u(self.total)),
            ("succeeded", JsonValue::u(self.succeeded)),
            ("failed", JsonValue::u(self.failed)),
            ("passed_audit", JsonValue::u(self.passed_audit)),
            (
                "total_ms",
                JsonValue::n((self.total_ms * 100.0).round() / 100.0),
            ),
            ("materials", JsonValue::arr(items)),
        ])
    }
}

/// Studio CI batch builder: scans `input_dir/*.rgm` in deterministic lexicographical order,
/// synthesizes & audits every material into `out_dir/<stem>/`, and writes `out_dir/catalog.json`.
/// Individual syntax/eval failures are captured cleanly inside `BatchCatalog` without panicking.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_batch_dir(
    input_dir: &Path,
    out_dir: &Path,
    res_override: Option<u32>,
    backend: crate::EvalBackend,
    opts: &ExportOptions,
) -> Result<BatchCatalog, String> {
    let t_all = Instant::now();
    let entries = fs::read_dir(input_dir)
        .map_err(|e| format!("read input directory '{}' failed: {e}", input_dir.display()))?;
    let mut rgm_files: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read directory entry failed: {e}"))?;
        let p = entry.path();
        if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rgm"))
        {
            rgm_files.push(p);
        }
    }
    crate::compact_sort_by(&mut rgm_files, |a, b| a.file_name().cmp(&b.file_name()));
    if rgm_files.is_empty() {
        return Err(format!("no .rgm files found in '{}'", input_dir.display()));
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create output directory '{}' failed: {e}", out_dir.display()))?;

    let mut materials = Vec::with_capacity(rgm_files.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut passed_audit = 0usize;

    for path in &rgm_files {
        let t_one = Instant::now();
        let file = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "material.rgm".to_string());
        let stem = sanitize_name(
            &path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "material".to_string()),
        );
        let mat_dir = out_dir.join(&stem);

        struct BatchOk {
            material: String,
            passed: bool,
            score: u32,
            compute_ms: f64,
            export_ms: f64,
            files: Vec<String>,
        }

        let outcome: Result<BatchOk, String> = (|| {
            let src = fs::read_to_string(path)
                .map_err(|e| format!("read '{}' failed: {e}", path.display()))?;
            let graph = crate::dsl::parse_rgm(&src)?;
            let maps = crate::evaluate(&graph, res_override, backend)?;
            let audit = crate::audit::audit_pbr_maps(&maps);
            let exp = export_pbr_maps(&maps, &mat_dir, opts)?;
            let rel_files: Vec<String> = exp
                .files
                .iter()
                .map(|p| {
                    p.strip_prefix(out_dir)
                        .unwrap_or(p)
                        .to_string_lossy()
                        .replace('\\', "/")
                })
                .collect();
            Ok(BatchOk {
                material: maps.name,
                passed: audit.passed,
                score: audit.score,
                compute_ms: maps.compute_ms,
                export_ms: exp.export_ms,
                files: rel_files,
            })
        })();

        match outcome {
            Ok(b) => {
                succeeded += 1;
                if b.passed {
                    passed_audit += 1;
                }
                materials.push(BatchEntry {
                    file,
                    stem,
                    material: b.material,
                    ok: true,
                    passed: b.passed,
                    score: b.score,
                    compute_ms: b.compute_ms,
                    export_ms: b.export_ms,
                    total_ms: t_one.elapsed().as_secs_f64() * 1000.0,
                    files: b.files,
                    error: None,
                });
            }
            Err(err) => {
                failed += 1;
                materials.push(BatchEntry {
                    file,
                    stem: stem.clone(),
                    material: stem,
                    ok: false,
                    passed: false,
                    score: 0,
                    compute_ms: 0.0,
                    export_ms: 0.0,
                    total_ms: t_one.elapsed().as_secs_f64() * 1000.0,
                    files: Vec::new(),
                    error: Some(err),
                });
            }
        }
    }

    let catalog = BatchCatalog {
        input_dir: input_dir.to_string_lossy().replace('\\', "/"),
        out_dir: out_dir.to_string_lossy().replace('\\', "/"),
        total: rgm_files.len(),
        succeeded,
        failed,
        passed_audit,
        total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        materials,
    };
    let cat_path = out_dir.join("catalog.json");
    fs::write(&cat_path, catalog.to_json().to_json_pretty())
        .map_err(|e| format!("write '{}' failed: {e}", cat_path.display()))?;
    Ok(catalog)
}

pub fn sanitize_name(name: &str) -> String {
    let mut s = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            s.push(ch);
        } else {
            s.push('_');
        }
    }
    if s.is_empty() {
        "material".to_string()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, NormalFormat, ScalarBuf};

    #[test]
    fn test_pack_target_single_and_comma_multi_parse() {
        let orm = PackTarget::from_str_name("orm").unwrap();
        assert!(orm.want_orm() && !orm.want_rma() && !orm.want_unity());
        let rma = PackTarget::from_str_name("rma").unwrap();
        assert!(!rma.want_orm() && rma.want_rma() && !rma.want_unity());
        let unity = PackTarget::from_str_name("unity").unwrap();
        assert!(!unity.want_orm() && !unity.want_rma() && unity.want_unity());

        let multi = PackTarget::from_str_name("orm,rma,unity").unwrap();
        assert!(multi.want_orm() && multi.want_rma() && multi.want_unity());
        let pair = PackTarget::from_str_name("rma,unity").unwrap();
        assert!(!pair.want_orm() && pair.want_rma() && pair.want_unity());
        assert!(PackTarget::from_str_name("invalid_pack").is_err());
        assert!(PackTarget::from_str_name("orm,bad").is_err());
    }

    #[test]
    fn test_packed_orm_rma_unity_maskmap_exact_per_pixel_channels() {
        let (w, h) = (4u32, 2u32);
        let n = (w * h) as usize;
        let mut ao = ScalarBuf::new(w, h, 0.0);
        let mut rough = ScalarBuf::new(w, h, 0.0);
        let mut metal = ScalarBuf::new(w, h, 0.0);
        let mut height = ScalarBuf::new(w, h, 0.0);
        for i in 0..n {
            ao.data[i] = (i as f32 + 1.0) / 10.0;
            rough.data[i] = 0.15 + (i as f32) * 0.10;
            metal.data[i] = if i % 2 == 0 { 0.0 } else { 0.92 };
            height.data[i] = 0.05 + (i as f32) * 0.12;
        }
        let maps = PbrMaps {
            name: "pack_exact".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: rough.clone(),
            metallic: metal.clone(),
            height: height.clone(),
            ao: ao.clone(),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };

        // 1. ORM: R=AO, G=Roughness, B=Metallic
        let dec_orm = png::decode_png(&encode_packed_png(&maps, PackFormat::Orm)).unwrap();
        assert_eq!((dec_orm.width, dec_orm.height), (w, h));
        for i in 0..n {
            let px = dec_orm.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(ao.data[i]), "ORM R!=AO at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(rough.data[i]), "ORM G!=Rough at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(metal.data[i]), "ORM B!=Metal at {i}");
        }

        // 2. RMA: R=Roughness, G=Metallic, B=AO
        let dec_rma = png::decode_png(&encode_packed_png(&maps, PackFormat::Rma)).unwrap();
        for i in 0..n {
            let px = dec_rma.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(rough.data[i]), "RMA R!=Rough at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(metal.data[i]), "RMA G!=Metal at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(ao.data[i]), "RMA B!=AO at {i}");
        }

        // 3. Unity MaskMap: R=Metallic, G=AO, B=Height, A=Smoothness (1.0 - Roughness)
        let dec_u = png::decode_png(&encode_packed_png(&maps, PackFormat::Unity)).unwrap();
        for i in 0..n {
            let px = dec_u.rgba[i];
            assert_eq!(f32_to_u8(px[0]), f32_to_u8(metal.data[i]), "Unity R!=Metal at {i}");
            assert_eq!(f32_to_u8(px[1]), f32_to_u8(ao.data[i]), "Unity G!=AO at {i}");
            assert_eq!(f32_to_u8(px[2]), f32_to_u8(height.data[i]), "Unity B!=Height at {i}");
            assert_eq!(
                f32_to_u8(px[3]),
                f32_to_u8(1.0 - rough.data[i]),
                "Unity A!=Smoothness(1-Rough) at {i}"
            );
        }
    }

    #[test]
    fn test_normal_format_gl_vs_dx_exact_8bit_and_16bit_inversion() {
        let (w, h) = (4u32, 2u32);
        let n = (w * h) as usize;
        let mut nrm = ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]);
        for (i, px) in nrm.data.iter_mut().enumerate().take(n) {
            let nx = 0.2 + (i as f32) * 0.08;
            let ny = 0.1 + (i as f32) * 0.11;
            let nz = 0.85 + (i as f32) * 0.015;
            *px = [nx, ny, nz, 1.0];
        }
        let maps = PbrMaps {
            name: "nrm_fmt_test".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.5, 0.5, 0.5, 1.0]),
            normal: nrm,
            roughness: ScalarBuf::new(w, h, 0.5),
            metallic: ScalarBuf::new(w, h, 0.0),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 1.0),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };

        // 8-bit exact G_dx == 255 - G_gl, R & B unchanged!
        let gl8 = png::decode_png(&encode_normal_png(&maps, NormalFormat::OpenGl, false)).unwrap();
        let dx8 = png::decode_png(&encode_normal_png(&maps, NormalFormat::DirectX, false)).unwrap();
        for i in 0..n {
            let (rg, gg, bg) = (
                (gl8.rgba[i][0] * 255.0).round() as u32,
                (gl8.rgba[i][1] * 255.0).round() as u32,
                (gl8.rgba[i][2] * 255.0).round() as u32,
            );
            let (rd, gd, bd) = (
                (dx8.rgba[i][0] * 255.0).round() as u32,
                (dx8.rgba[i][1] * 255.0).round() as u32,
                (dx8.rgba[i][2] * 255.0).round() as u32,
            );
            assert_eq!(rd, rg, "8-bit R changed at {i}");
            assert_eq!(bd, bg, "8-bit B changed at {i}");
            assert_eq!(gd, 255 - gg, "8-bit G_dx != 255 - G_gl at {i}: {gd} vs {}", 255 - gg);
        }

        // 16-bit exact G_dx == 65535 - G_gl, R & B unchanged!
        let gl16 = png::decode_png(&encode_normal_png(&maps, NormalFormat::OpenGl, true)).unwrap();
        let dx16 = png::decode_png(&encode_normal_png(&maps, NormalFormat::DirectX, true)).unwrap();
        for i in 0..n {
            let (rg, gg, bg) = (
                (gl16.rgba[i][0] * 65535.0).round() as u32,
                (gl16.rgba[i][1] * 65535.0).round() as u32,
                (gl16.rgba[i][2] * 65535.0).round() as u32,
            );
            let (rd, gd, bd) = (
                (dx16.rgba[i][0] * 65535.0).round() as u32,
                (dx16.rgba[i][1] * 65535.0).round() as u32,
                (dx16.rgba[i][2] * 65535.0).round() as u32,
            );
            assert_eq!(rd, rg, "16-bit R changed at {i}");
            assert_eq!(bd, bg, "16-bit B changed at {i}");
            assert_eq!(gd, 65535 - gg, "16-bit G_dx != 65535 - G_gl at {i}: {gd} vs {}", 65535 - gg);
        }
    }

    #[test]
    fn test_tile_check_2x2_exact_quadrants_and_contact_sheet_panels() {
        let (w, h) = (32u32, 32u32);
        let mut alb = ColorBuf::new(w, h, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..h {
            for x in 0..w {
                alb.data[(y * w + x) as usize] = [
                    x as f32 / 31.0,
                    y as f32 / 31.0,
                    0.25,
                    1.0,
                ];
            }
        }
        let maps = PbrMaps {
            name: "qa_sheet_test".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: alb,
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.30),
            metallic: ScalarBuf::new(w, h, 0.80),
            height: ScalarBuf::new(w, h, 0.65),
            ao: ScalarBuf::new(w, h, 0.90),
            emissive: None,
            clearcoat: None,
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 0.1,
            kernel_ms: 0.1,
        };

        // 1. tile_2x2.png: exact 64x64 with all 4 quadrants bit-identical pixel-for-pixel!
        let t_dec = png::decode_png(&encode_tile_check_2x2_png(&maps)).unwrap();
        assert_eq!((t_dec.width, t_dec.height), (64, 64));
        for y in 0..32usize {
            for x in 0..32usize {
                let p00 = t_dec.rgba[y * 64 + x];
                let p10 = t_dec.rgba[y * 64 + (x + 32)];
                let p01 = t_dec.rgba[(y + 32) * 64 + x];
                let p11 = t_dec.rgba[(y + 32) * 64 + (x + 32)];
                assert_eq!(p00, p10, "tile_2x2 Q00 != Q10 at ({x},{y})");
                assert_eq!(p00, p01, "tile_2x2 Q00 != Q01 at ({x},{y})");
                assert_eq!(p00, p11, "tile_2x2 Q00 != Q11 at ({x},{y})");
            }
        }

        // 2. contact_sheet.png (cell=32, gap=2 -> 100x66): verify all 6 panels + dark divider
        let cs_dec = png::decode_png(&encode_contact_sheet_png(&maps, 32)).unwrap();
        assert_eq!((cs_dec.width, cs_dec.height), (100, 66));
        let px_at = |x: usize, y: usize| cs_dec.rgba[y * 100 + x];
        // Divider pixel at x=32, y=10 is dark charcoal (#1c1f24)
        assert!(px_at(32, 10)[0] < 0.15 && px_at(32, 10)[2] < 0.18);
        // Panel 1 (Normal @ col=1, row=0 -> x=34+16, y=16): blue Z=1.0
        assert!(px_at(50, 16)[2] > 0.98);
        // Panel 2 (Roughness @ col=2, row=0 -> x=68+16, y=16): ~0.30
        assert!((px_at(84, 16)[0] - 0.30).abs() < 0.02);
        // Panel 3 (Metallic @ col=0, row=1 -> x=16, y=34+16): ~0.80
        assert!((px_at(16, 50)[0] - 0.80).abs() < 0.02);
        // Panel 4 (AO @ col=1, row=1 -> x=50, y=50): ~0.90
        assert!((px_at(50, 50)[0] - 0.90).abs() < 0.02);
        // Panel 5 (Height @ col=2, row=1 -> x=84, y=50): ~0.65
        assert!((px_at(84, 50)[0] - 0.65).abs() < 0.02);
    }

    #[test]
    fn test_param_sweep_strip_dimensions_and_metrics() {
        let (key, vals) = parse_param_sweep_spec("bricks.damage=0.05, 0.25, 0.45").unwrap();
        assert_eq!(key, "bricks.damage");
        assert_eq!(vals, vec!["0.05", "0.25", "0.45"]);
        assert!(parse_param_sweep_spec("missing_equals").is_err());
        assert!(parse_param_sweep_spec("a.b=").is_err());

        let dsl = crate::presets::find_preset("weathered_brick").unwrap().dsl;
        let g = crate::dsl::parse_rgm(dsl).unwrap();
        let sw = run_param_sweep(&g, &key, &vals, 64, crate::EvalBackend::Cpu).unwrap();
        assert_eq!(sw.tile_res, 64);
        assert_eq!((sw.strip_width, sw.strip_height), (64 * 3 + 4, 64));
        assert_eq!(sw.entries.len(), 3);
        for e in &sw.entries {
            assert_eq!(e.score, 100);
            assert!(e.roughness_mean > 0.1 && e.roughness_mean < 0.99);
            assert!(e.albedo_luma_mean > 0.02 && e.albedo_luma_mean < 0.95);
        }
        let dec = png::decode_png(&sw.strip_png).unwrap();
        assert_eq!((dec.width, dec.height), (196, 64));
        // Divider between tile 0 and tile 1 at x=64 is dark charcoal (#1c1f24)
        let div = dec.rgba[10 * 196 + 64];
        assert!(div[0] < 0.15 && div[2] < 0.18);
        let j = sw.to_json();
        assert_eq!(j.get("variants").unwrap().as_array().unwrap().len(), 3);
    }

    #[test]
    fn test_run_batch_dir_catalog_and_partial_failure_handling() {
        let base = std::env::temp_dir().join(format!("rugor_batch_unit_{}", std::process::id()));
        let in_dir = base.join("in");
        let out_dir = base.join("out");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&in_dir).unwrap();

        let dsl1 = crate::presets::find_preset("brushed_titanium").unwrap().dsl;
        fs::write(in_dir.join("01_titanium.rgm"), dsl1).unwrap();
        fs::write(in_dir.join("02_broken.rgm"), "material \"bad\" { broken syntax {{{").unwrap();

        let opts = ExportOptions {
            glb: false,
            ..ExportOptions::default()
        };
        let cat = run_batch_dir(&in_dir, &out_dir, Some(64), crate::EvalBackend::Cpu, &opts).unwrap();
        assert_eq!(cat.total, 2);
        assert_eq!(cat.succeeded, 1);
        assert_eq!(cat.failed, 1);
        assert_eq!(cat.passed_audit, 1);
        assert_eq!(cat.materials[0].stem, "01_titanium");
        assert!(cat.materials[0].ok && cat.materials[0].score == 100);
        assert_eq!(cat.materials[1].stem, "02_broken");
        assert!(!cat.materials[1].ok && cat.materials[1].error.is_some());
        assert!(out_dir.join("catalog.json").exists());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_pack_expr_3ch_4ch_invert_constants_and_pixel_exact_channels() {
        let mut m = PbrMaps {
            name: "pack_expr_test".to_string(),
            width: 4,
            height_px: 4,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(4, 4, [0.214, 0.5, 0.8, 1.0]),
            normal: ColorBuf::new(4, 4, [0.25, 0.75, 1.0, 1.0]),
            roughness: crate::image::ScalarBuf::new(4, 4, 0.30),
            metallic: crate::image::ScalarBuf::new(4, 4, 0.80),
            height: crate::image::ScalarBuf::new(4, 4, 0.60),
            ao: crate::image::ScalarBuf::new(4, 4, 0.90),
            emissive: None,
            clearcoat: Some(crate::image::ScalarBuf::new(4, 4, 0.40)),
            bent_normal: None,
            anisotropy: Some(crate::image::ScalarBuf::new(4, 4, 0.50)),
            subsurface: Some(crate::image::ScalarBuf::new(4, 4, 0.20)),
            opacity: Some(crate::image::ScalarBuf::new(4, 4, 0.70)),
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        };

        // 4-channel RGBA with inversion: R=metallic(0.8), G=ao(0.9), B=height(0.6), A=1-roughness(0.7)
        let (png4, is_rgba) =
            encode_packed_expr_png(&m, "R=metallic, G=ao, B=height, A=1-roughness").unwrap();
        assert!(is_rgba);
        let d4 = png::decode_png(&png4).unwrap();
        let px = d4.rgba[0];
        assert!((px[0] - 0.80).abs() < 0.01);
        assert!((px[1] - 0.90).abs() < 0.01);
        assert!((px[2] - 0.60).abs() < 0.01);
        assert!((px[3] - 0.70).abs() < 0.01);

        // 3-channel RGB with constants & extended channels: R=clearcoat(0.4), G=0, B=1
        let (png3, is_rgba3) = encode_packed_expr_png(&m, "R=clearcoat,G=0,B=1").unwrap();
        assert!(!is_rgba3);
        let d3 = png::decode_png(&png3).unwrap();
        assert!((d3.rgba[0][0] - 0.40).abs() < 0.01);
        assert_eq!(d3.rgba[0][1], 0.0);
        assert_eq!(d3.rgba[0][2], 1.0);

        // Vector components + opacity default when None
        m.opacity = None;
        let (png_vec, _) =
            encode_packed_expr_png(&m, "R=normal.x,G=anisotropy,B=subsurface,A=opacity").unwrap();
        let dv = png::decode_png(&png_vec).unwrap();
        assert!((dv.rgba[0][0] - 0.25).abs() < 0.01);
        assert!((dv.rgba[0][1] - 0.50).abs() < 0.01);
        assert!((dv.rgba[0][2] - 0.20).abs() < 0.01);
        assert_eq!(dv.rgba[0][3], 1.0, "missing opacity defaults to 1.0");
    }

    #[test]
    fn test_pack_expr_invalid_syntax_and_unknown_channel_errors() {
        let m = PbrMaps {
            name: "err_test".to_string(),
            width: 4,
            height_px: 4,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(4, 4, [0.5, 0.5, 0.5, 1.0]),
            normal: ColorBuf::new(4, 4, [0.5, 0.5, 1.0, 1.0]),
            roughness: crate::image::ScalarBuf::new(4, 4, 0.5),
            metallic: crate::image::ScalarBuf::new(4, 4, 0.0),
            height: crate::image::ScalarBuf::new(4, 4, 0.5),
            ao: crate::image::ScalarBuf::new(4, 4, 1.0),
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
        assert!(encode_packed_expr_png(&m, "").is_err());
        assert!(encode_packed_expr_png(&m, "R=ao,G=roughness").is_err()); // missing B
        assert!(encode_packed_expr_png(&m, "R=ao,G=roughness,B=bogus_ch").is_err());
        assert!(encode_packed_expr_png(&m, "R=ao,R=metallic,G=ao,B=height").is_err()); // duplicate R
        assert!(encode_packed_expr_png(&m, "X=ao,G=roughness,B=height").is_err()); // invalid target X
        assert!(encode_packed_expr_png(&m, "R=ao,G,B=height").is_err()); // missing '='
    }
}
