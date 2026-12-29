//! Khronos glTF 2.0 binary (`.glb`) PBR Material Sphere exporter.
//! - Generates a smooth UV-mapped shader sphere with analytic POSITION, NORMAL, TEXCOORD_0, and MikkTSpace-compatible TANGENT (+1 handedness).
//! - Embeds PNG textures: `baseColorTexture` (sRGB), `normalTexture` (OpenGL +Y), and shared `ORM` texture (`occlusionTexture` R + `metallicRoughnessTexture` G/B).
//! - Strictly Khronos glTF 2.0 conformant (4-byte chunk alignment, exact accessor min/max, REPEAT sampler), verified directly with Blender and `bary`.

use crate::export::png::{encode_rgb8, encode_rgba8};
use crate::image::{f32_to_u8, linear_to_srgb, NormalFormat, PbrMaps};
use crate::json::JsonValue;
use std::f32::consts::{PI, TAU};

fn downsample_rgb8(
    src_w: u32,
    src_h: u32,
    target: u32,
    fetch: impl Fn(usize) -> [u8; 3],
) -> (u32, u32, Vec<u8>) {
    // Preserve non-square aspect ratio while capping max dimension to `target`
    let max_dim = src_w.max(src_h).max(1);
    let (out_w, out_h) = if max_dim > target {
        let scale = target as f64 / max_dim as f64;
        (
            ((src_w as f64 * scale).round() as u32).max(1),
            ((src_h as f64 * scale).round() as u32).max(1),
        )
    } else {
        (src_w, src_h)
    };
    let mut out = Vec::with_capacity((out_w as usize) * (out_h as usize) * 3);
    for y in 0..out_h {
        let sy = ((y as u64 * src_h as u64) / out_h as u64) as usize;
        for x in 0..out_w {
            let sx = ((x as u64 * src_w as u64) / out_w as u64) as usize;
            let rgb = fetch(sy * src_w as usize + sx);
            out.extend_from_slice(&rgb);
        }
    }
    (out_w, out_h, out)
}

#[inline(never)]
pub fn encode_glb_material_sphere(maps: &PbrMaps, max_tex_res: u32) -> Vec<u8> {
    // 1. Build UV-mapped sphere geometry (64 lon x 32 lat segments) with UVs tiled 2x1 so seamlessness shines!
    let seg_u = 64u32;
    let seg_v = 32u32;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut tangents: Vec<[f32; 4]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for iv in 0..=seg_v {
        let vf = iv as f32 / seg_v as f32;
        let theta = vf * PI; // 0 (north pole) .. PI (south pole)
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        for iu in 0..=seg_u {
            let uf = iu as f32 / seg_u as f32;
            let phi = uf * TAU;
            let sin_p = phi.sin();
            let cos_p = phi.cos();

            let nx = sin_t * cos_p;
            let ny = cos_t;
            let nz = sin_t * sin_p;

            // Analytic tangent along +u (dP/dphi normalized)
            let tx = -sin_p;
            let ty = 0.0f32;
            let tz = cos_p;

            positions.push([nx, ny, nz]);
            normals.push([nx, ny, nz]);
            tangents.push([tx, ty, tz, 1.0]);
            uvs.push([uf * 2.0, vf]);
        }
    }

    let ring = seg_u + 1;
    for iv in 0..seg_v {
        for iu in 0..seg_u {
            let a = iv * ring + iu;
            let b = (iv + 1) * ring + iu;
            let c = (iv + 1) * ring + (iu + 1);
            let d = iv * ring + (iu + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    // 2. Encode embedded PNG textures (baseColor sRGB or sRGB+Alpha when opacity present, normal OpenGL +Y, ORM)
    let (tw, th, alb_png) = if let Some(ref op) = maps.opacity {
        let max_dim = maps.width.max(maps.height_px).max(1);
        let (out_w, out_h) = if max_dim > max_tex_res {
            let scale = max_tex_res as f64 / max_dim as f64;
            (
                ((maps.width as f64 * scale).round() as u32).max(1),
                ((maps.height_px as f64 * scale).round() as u32).max(1),
            )
        } else {
            (maps.width, maps.height_px)
        };
        let mut rgba = Vec::with_capacity((out_w as usize) * (out_h as usize) * 4);
        for y in 0..out_h {
            let sy = ((y as u64 * maps.height_px as u64) / out_h as u64) as usize;
            for x in 0..out_w {
                let sx = ((x as u64 * maps.width as u64) / out_w as u64) as usize;
                let idx = sy * maps.width as usize + sx;
                let c = maps.albedo.data[idx];
                rgba.push(f32_to_u8(linear_to_srgb(c[0])));
                rgba.push(f32_to_u8(linear_to_srgb(c[1])));
                rgba.push(f32_to_u8(linear_to_srgb(c[2])));
                rgba.push(f32_to_u8(op.data[idx]));
            }
        }
        (out_w, out_h, encode_rgba8(out_w, out_h, &rgba))
    } else {
        let (out_w, out_h, alb_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
            let c = maps.albedo.data[i];
            [
                f32_to_u8(linear_to_srgb(c[0])),
                f32_to_u8(linear_to_srgb(c[1])),
                f32_to_u8(linear_to_srgb(c[2])),
            ]
        });
        (out_w, out_h, encode_rgb8(out_w, out_h, &alb_rgb))
    };

    // glTF 2.0 mandates OpenGL (+Y) normal convention — flip G automatically if material was authored DirectX!
    let flip_y = maps.normal_format == NormalFormat::DirectX;
    let (_, _, nrm_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
        let c = maps.normal.data[i];
        let g = if flip_y { 1.0 - c[1] } else { c[1] };
        [f32_to_u8(c[0]), f32_to_u8(g), f32_to_u8(c[2])]
    });
    let nrm_png = encode_rgb8(tw, th, &nrm_rgb);

    let (_, _, orm_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
        [
            f32_to_u8(maps.ao.data[i]),
            f32_to_u8(maps.roughness.data[i]),
            f32_to_u8(maps.metallic.data[i]),
        ]
    });
    let orm_png = encode_rgb8(tw, th, &orm_rgb);

    let emi_png = maps.emissive.as_ref().map(|em| {
        let (_, _, emi_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
            let c = em.data[i];
            [
                f32_to_u8(linear_to_srgb(c[0])),
                f32_to_u8(linear_to_srgb(c[1])),
                f32_to_u8(linear_to_srgb(c[2])),
            ]
        });
        encode_rgb8(tw, th, &emi_rgb)
    });

    let cc_png = maps.clearcoat.as_ref().map(|cc| {
        // KHR_materials_clearcoat reads clearcoat intensity from the R channel of clearcoatTexture
        let (_, _, cc_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
            let v = f32_to_u8(cc.data[i]);
            [v, v, v]
        });
        encode_rgb8(tw, th, &cc_rgb)
    });

    let aniso_png = maps.anisotropy.as_ref().map(|an| {
        // KHR_materials_anisotropy: R=cos(0)=1.0(255), G=sin(0)=0.5(128), B=anisotropy strength
        let (_, _, an_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
            [255u8, 128u8, f32_to_u8(an.data[i])]
        });
        encode_rgb8(tw, th, &an_rgb)
    });

    // 3. Assemble binary buffer (4-byte aligned slices)
    let mut bin: Vec<u8> = Vec::new();

    let push_aligned = |bin: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        (off, bytes.len())
    };

    let idx_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let pos_bytes: Vec<u8> = positions
        .iter()
        .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let nrm_bytes: Vec<u8> = normals
        .iter()
        .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let tan_bytes: Vec<u8> = tangents
        .iter()
        .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let uv_bytes: Vec<u8> = uvs
        .iter()
        .flat_map(|p| p.iter().flat_map(|f| f.to_le_bytes()))
        .collect();

    let (off_idx, len_idx) = push_aligned(&mut bin, &idx_bytes); // bv 0
    let (off_pos, len_pos) = push_aligned(&mut bin, &pos_bytes); // bv 1
    let (off_nrm, len_nrm) = push_aligned(&mut bin, &nrm_bytes); // bv 2
    let (off_tan, len_tan) = push_aligned(&mut bin, &tan_bytes); // bv 3
    let (off_uv, len_uv) = push_aligned(&mut bin, &uv_bytes); // bv 4
    let (off_alb, len_alb) = push_aligned(&mut bin, &alb_png); // bv 5
    let (off_nrm_img, len_nrm_img) = push_aligned(&mut bin, &nrm_png); // bv 6
    let (off_orm, len_orm) = push_aligned(&mut bin, &orm_png); // bv 7

    let bv = |off: usize, len: usize, target: Option<i64>| -> JsonValue {
        let mut entries = vec![
            ("buffer", JsonValue::i(0)),
            ("byteOffset", JsonValue::u(off)),
            ("byteLength", JsonValue::u(len)),
        ];
        if let Some(t) = target {
            entries.push(("target", JsonValue::i(t)));
        }
        JsonValue::obj(entries)
    };

    let mut buffer_views = vec![
        bv(off_idx, len_idx, Some(34963)), // ELEMENT_ARRAY_BUFFER
        bv(off_pos, len_pos, Some(34962)), // ARRAY_BUFFER
        bv(off_nrm, len_nrm, Some(34962)),
        bv(off_tan, len_tan, Some(34962)),
        bv(off_uv, len_uv, Some(34962)),
        bv(off_alb, len_alb, None),
        bv(off_nrm_img, len_nrm_img, None),
        bv(off_orm, len_orm, None),
    ];

    let mut images = vec![
        JsonValue::obj(vec![
            ("name", JsonValue::s("albedo")),
            ("bufferView", JsonValue::i(5)),
            ("mimeType", JsonValue::s("image/png")),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::s("normal")),
            ("bufferView", JsonValue::i(6)),
            ("mimeType", JsonValue::s("image/png")),
        ]),
        JsonValue::obj(vec![
            ("name", JsonValue::s("orm")),
            ("bufferView", JsonValue::i(7)),
            ("mimeType", JsonValue::s("image/png")),
        ]),
    ];

    let mut textures = vec![
        JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(0))]),
        JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(1))]),
        JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(2))]),
    ];

    let mut emi_tex_idx: Option<i64> = None;
    if let Some(ref bytes) = emi_png {
        let (off, len) = push_aligned(&mut bin, bytes);
        let bv_idx = buffer_views.len() as i64;
        buffer_views.push(bv(off, len, None));
        let img_idx = images.len() as i64;
        images.push(JsonValue::obj(vec![
            ("name", JsonValue::s("emissive")),
            ("bufferView", JsonValue::i(bv_idx)),
            ("mimeType", JsonValue::s("image/png")),
        ]));
        let tex_idx = textures.len() as i64;
        textures.push(JsonValue::obj(vec![
            ("sampler", JsonValue::i(0)),
            ("source", JsonValue::i(img_idx)),
        ]));
        emi_tex_idx = Some(tex_idx);
    }

    let mut cc_tex_idx: Option<i64> = None;
    if let Some(ref bytes) = cc_png {
        let (off, len) = push_aligned(&mut bin, bytes);
        let bv_idx = buffer_views.len() as i64;
        buffer_views.push(bv(off, len, None));
        let img_idx = images.len() as i64;
        images.push(JsonValue::obj(vec![
            ("name", JsonValue::s("clearcoat")),
            ("bufferView", JsonValue::i(bv_idx)),
            ("mimeType", JsonValue::s("image/png")),
        ]));
        let tex_idx = textures.len() as i64;
        textures.push(JsonValue::obj(vec![
            ("sampler", JsonValue::i(0)),
            ("source", JsonValue::i(img_idx)),
        ]));
        cc_tex_idx = Some(tex_idx);
    }

    let mut aniso_tex_idx: Option<i64> = None;
    if let Some(ref bytes) = aniso_png {
        let (off, len) = push_aligned(&mut bin, bytes);
        let bv_idx = buffer_views.len() as i64;
        buffer_views.push(bv(off, len, None));
        let img_idx = images.len() as i64;
        images.push(JsonValue::obj(vec![
            ("name", JsonValue::s("anisotropy")),
            ("bufferView", JsonValue::i(bv_idx)),
            ("mimeType", JsonValue::s("image/png")),
        ]));
        let tex_idx = textures.len() as i64;
        textures.push(JsonValue::obj(vec![
            ("sampler", JsonValue::i(0)),
            ("source", JsonValue::i(img_idx)),
        ]));
        aniso_tex_idx = Some(tex_idx);
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let vtx_count = positions.len();
    let idx_count = indices.len();

    let mut mat_entries = vec![
        ("name", JsonValue::s(maps.name.clone())),
        (
            "pbrMetallicRoughness",
            JsonValue::obj(vec![
                (
                    "baseColorTexture",
                    JsonValue::obj(vec![("index", JsonValue::i(0))]),
                ),
                (
                    "metallicRoughnessTexture",
                    JsonValue::obj(vec![("index", JsonValue::i(2))]),
                ),
                ("metallicFactor", JsonValue::n(1.0)),
                ("roughnessFactor", JsonValue::n(1.0)),
            ]),
        ),
        (
            "normalTexture",
            JsonValue::obj(vec![("index", JsonValue::i(1)), ("scale", JsonValue::n(1.0))]),
        ),
        (
            "occlusionTexture",
            JsonValue::obj(vec![
                ("index", JsonValue::i(2)),
                ("strength", JsonValue::n(1.0)),
            ]),
        ),
    ];

    if maps.opacity.is_some() {
        mat_entries.push(("alphaMode", JsonValue::s("MASK")));
        mat_entries.push(("alphaCutoff", JsonValue::n(0.5)));
        mat_entries.push(("doubleSided", JsonValue::b(true)));
    }

    if let Some(ti) = emi_tex_idx {
        mat_entries.push((
            "emissiveTexture",
            JsonValue::obj(vec![("index", JsonValue::i(ti))]),
        ));
        mat_entries.push((
            "emissiveFactor",
            JsonValue::arr(vec![JsonValue::n(1.0), JsonValue::n(1.0), JsonValue::n(1.0)]),
        ));
    }

    let mut extensions_used: Vec<JsonValue> = Vec::new();
    let mut mat_extensions: Vec<(&str, JsonValue)> = Vec::new();
    if let Some(ti) = cc_tex_idx {
        extensions_used.push(JsonValue::s("KHR_materials_clearcoat"));
        mat_extensions.push((
            "KHR_materials_clearcoat",
            JsonValue::obj(vec![
                ("clearcoatFactor", JsonValue::n(1.0)),
                ("clearcoatRoughnessFactor", JsonValue::n(0.08)),
                (
                    "clearcoatTexture",
                    JsonValue::obj(vec![("index", JsonValue::i(ti))]),
                ),
            ]),
        ));
    }
    if let Some(ti) = aniso_tex_idx {
        extensions_used.push(JsonValue::s("KHR_materials_anisotropy"));
        mat_extensions.push((
            "KHR_materials_anisotropy",
            JsonValue::obj(vec![
                ("anisotropyStrength", JsonValue::n(1.0)),
                (
                    "anisotropyTexture",
                    JsonValue::obj(vec![("index", JsonValue::i(ti))]),
                ),
            ]),
        ));
    }
    if !mat_extensions.is_empty() {
        mat_entries.push(("extensions", JsonValue::obj(mat_extensions)));
    }

    let mut root_entries = vec![
        (
            "asset",
            JsonValue::obj(vec![
                ("version", JsonValue::s("2.0")),
                (
                    "generator",
                    JsonValue::s(format!("rugor {}", env!("CARGO_PKG_VERSION"))),
                ),
            ]),
        ),
        ("scene", JsonValue::i(0)),
        (
            "scenes",
            JsonValue::arr(vec![JsonValue::obj(vec![(
                "nodes",
                JsonValue::arr(vec![JsonValue::i(0)]),
            )])]),
        ),
        (
            "nodes",
            JsonValue::arr(vec![JsonValue::obj(vec![
                ("name", JsonValue::s(format!("{}_sphere", maps.name))),
                ("mesh", JsonValue::i(0)),
            ])]),
        ),
        (
            "meshes",
            JsonValue::arr(vec![JsonValue::obj(vec![
                ("name", JsonValue::s("MaterialSphere")),
                (
                    "primitives",
                    JsonValue::arr(vec![JsonValue::obj(vec![
                        (
                            "attributes",
                            JsonValue::obj(vec![
                                ("POSITION", JsonValue::i(1)),
                                ("NORMAL", JsonValue::i(2)),
                                ("TANGENT", JsonValue::i(3)),
                                ("TEXCOORD_0", JsonValue::i(4)),
                            ]),
                        ),
                        ("indices", JsonValue::i(0)),
                        ("material", JsonValue::i(0)),
                    ])]),
                ),
            ])]),
        ),
        ("materials", JsonValue::arr(vec![JsonValue::obj(mat_entries)])),
        (
            "samplers",
            JsonValue::arr(vec![JsonValue::obj(vec![
                ("magFilter", JsonValue::i(9729)), // LINEAR
                ("minFilter", JsonValue::i(9987)), // LINEAR_MIPMAP_LINEAR
                ("wrapS", JsonValue::i(10497)),    // REPEAT
                ("wrapT", JsonValue::i(10497)),    // REPEAT
            ])]),
        ),
        ("textures", JsonValue::arr(textures)),
        ("images", JsonValue::arr(images)),
        (
            "accessors",
            JsonValue::arr(vec![
                JsonValue::obj(vec![
                    ("bufferView", JsonValue::i(0)),
                    ("componentType", JsonValue::i(5125)), // UNSIGNED_INT
                    ("count", JsonValue::u(idx_count)),
                    ("type", JsonValue::s("SCALAR")),
                ]),
                JsonValue::obj(vec![
                    ("bufferView", JsonValue::i(1)),
                    ("componentType", JsonValue::i(5126)), // FLOAT
                    ("count", JsonValue::u(vtx_count)),
                    ("type", JsonValue::s("VEC3")),
                    ("min", JsonValue::arr(vec![JsonValue::n(-1.0), JsonValue::n(-1.0), JsonValue::n(-1.0)])),
                    ("max", JsonValue::arr(vec![JsonValue::n(1.0), JsonValue::n(1.0), JsonValue::n(1.0)])),
                ]),
                JsonValue::obj(vec![
                    ("bufferView", JsonValue::i(2)),
                    ("componentType", JsonValue::i(5126)),
                    ("count", JsonValue::u(vtx_count)),
                    ("type", JsonValue::s("VEC3")),
                ]),
                JsonValue::obj(vec![
                    ("bufferView", JsonValue::i(3)),
                    ("componentType", JsonValue::i(5126)),
                    ("count", JsonValue::u(vtx_count)),
                    ("type", JsonValue::s("VEC4")),
                ]),
                JsonValue::obj(vec![
                    ("bufferView", JsonValue::i(4)),
                    ("componentType", JsonValue::i(5126)),
                    ("count", JsonValue::u(vtx_count)),
                    ("type", JsonValue::s("VEC2")),
                ]),
            ]),
        ),
        ("bufferViews", JsonValue::arr(buffer_views)),
        (
            "buffers",
            JsonValue::arr(vec![JsonValue::obj(vec![(
                "byteLength",
                JsonValue::u(bin.len()),
            )])]),
        ),
    ];
    if !extensions_used.is_empty() {
        root_entries.push(("extensionsUsed", JsonValue::arr(extensions_used)));
    }

    let gltf = JsonValue::obj(root_entries);

    let mut json_bytes = gltf.to_json_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' '); // glTF JSON chunk pads with spaces (0x20)
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());

    // JSON chunk (0x4E4F534A)
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    // BIN chunk (0x004E4942)
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    glb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, ScalarBuf};
    use crate::json::parse_json;

    fn sample_maps(with_ext: bool, nf: NormalFormat, w: u32, h: u32) -> PbrMaps {
        PbrMaps {
            name: "glb_test".to_string(),
            width: w,
            height_px: h,
            normal_format: nf,
            albedo: ColorBuf::new(w, h, [0.5, 0.4, 0.3, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.25, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.4),
            metallic: ScalarBuf::new(w, h, 0.1),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 0.9),
            emissive: with_ext.then(|| ColorBuf::new(w, h, [0.0, 0.8, 1.0, 1.0])),
            clearcoat: with_ext.then(|| ScalarBuf::new(w, h, 0.9)),
            bent_normal: None,
            anisotropy: None,
            subsurface: None,
            opacity: None,
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        }
    }

    fn parse_glb_json(glb: &[u8]) -> JsonValue {
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
        let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(total_len, glb.len());
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(json_len % 4, 0);
        assert_eq!(&glb[16..20], b"JSON");
        let bin_off = 20 + json_len;
        let bin_len = u32::from_le_bytes(glb[bin_off..bin_off + 4].try_into().unwrap()) as usize;
        assert_eq!(bin_len % 4, 0);
        assert_eq!(&glb[bin_off + 4..bin_off + 8], b"BIN\0");
        assert_eq!(bin_off + 8 + bin_len, glb.len());
        let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
        parse_json(json_str.trim()).unwrap()
    }

    #[test]
    fn test_glb_standard_6ch_structure_and_version() {
        let glb = encode_glb_material_sphere(&sample_maps(false, NormalFormat::OpenGl, 32, 32), 32);
        let doc = parse_glb_json(&glb);
        assert_eq!(doc.get("asset").unwrap().get("version").unwrap().as_str(), Some("2.0"));
        assert!(doc
            .get("asset")
            .unwrap()
            .get("generator")
            .unwrap()
            .as_str()
            .unwrap()
            .contains(env!("CARGO_PKG_VERSION")));
        assert_eq!(doc.get("images").unwrap().as_array().unwrap().len(), 3);
        assert!(doc.get("extensionsUsed").is_none());
    }

    #[test]
    fn test_glb_extended_emissive_and_khr_materials_clearcoat() {
        let glb = encode_glb_material_sphere(&sample_maps(true, NormalFormat::DirectX, 64, 32), 64);
        let doc = parse_glb_json(&glb);
        assert_eq!(doc.get("images").unwrap().as_array().unwrap().len(), 5);
        assert_eq!(doc.get("textures").unwrap().as_array().unwrap().len(), 5);
        let exts = doc.get("extensionsUsed").unwrap().as_array().unwrap();
        assert_eq!(exts[0].as_str(), Some("KHR_materials_clearcoat"));
        let mat = &doc.get("materials").unwrap().as_array().unwrap()[0];
        assert!(mat.get("emissiveTexture").is_some());
        assert!(mat.get("emissiveFactor").is_some());
        let cc = mat
            .get("extensions")
            .unwrap()
            .get("KHR_materials_clearcoat")
            .unwrap();
        assert_eq!(cc.get("clearcoatFactor").unwrap().as_f64(), Some(1.0));
        assert!(cc.get("clearcoatTexture").is_some());
    }

    #[test]
    fn test_glb_downsample_preserves_non_square_aspect() {
        let (ow, oh, buf) = downsample_rgb8(256, 128, 64, |_| [10, 20, 30]);
        assert_eq!((ow, oh), (64, 32));
        assert_eq!(buf.len(), 64 * 32 * 3);
    }

    #[test]
    fn test_glb_binary_png_payloads_alignment_and_anisotropy_extension() {
        let mut m = sample_maps(true, NormalFormat::OpenGl, 32, 32);
        m.anisotropy = Some(ScalarBuf::new(32, 32, 0.72));
        let glb = encode_glb_material_sphere(&m, 32);
        let doc = parse_glb_json(&glb);

        // Verify extensionsUsed contains both KHR_materials_clearcoat & KHR_materials_anisotropy
        let exts = doc.get("extensionsUsed").unwrap().as_array().unwrap();
        let names: Vec<&str> = exts.iter().filter_map(|v| v.as_str()).collect();
        assert!(names.contains(&"KHR_materials_clearcoat"));
        assert!(names.contains(&"KHR_materials_anisotropy"));

        let mat = &doc.get("materials").unwrap().as_array().unwrap()[0];
        assert!(mat.get("emissiveTexture").is_some());
        assert_eq!(
            mat.get("emissiveFactor").unwrap().as_array().unwrap().len(),
            3
        );
        let cc = mat.get("extensions").unwrap().get("KHR_materials_clearcoat").unwrap();
        assert_eq!(cc.get("clearcoatRoughnessFactor").unwrap().as_f64(), Some(0.08));
        assert!(mat.get("extensions").unwrap().get("KHR_materials_anisotropy").is_some());

        // Decode EVERY embedded PNG image directly out of the GLB BIN chunk and verify 4-byte alignment!
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let bin_start = 20 + json_len + 8;
        let bvs = doc.get("bufferViews").unwrap().as_array().unwrap();
        let imgs = doc.get("images").unwrap().as_array().unwrap();
        assert_eq!(imgs.len(), 6); // albedo, normal, orm, emissive, clearcoat, anisotropy
        for img in imgs {
            let bv_idx = img.get("bufferView").unwrap().as_u64().unwrap() as usize;
            let off = bvs[bv_idx].get("byteOffset").unwrap().as_u64().unwrap() as usize;
            let len = bvs[bv_idx].get("byteLength").unwrap().as_u64().unwrap() as usize;
            assert_eq!(off % 4, 0, "GLB bufferView {bv_idx} not 4-byte aligned");
            let png_slice = &glb[bin_start + off..bin_start + off + len];
            let dec = crate::export::png::decode_png(png_slice).expect("valid embedded PNG in GLB");
            assert_eq!((dec.width, dec.height), (32, 32));
        }
    }

    #[test]
    fn test_glb_opacity_channel_sets_alpha_mode_mask_and_rgba_basecolor() {
        let mut m = sample_maps(false, NormalFormat::OpenGl, 16, 16);
        let mut op = ScalarBuf::new(16, 16, 1.0);
        for y in 0..16usize {
            for x in 0..8usize {
                op.data[y * 16 + x] = 0.0; // left half transparent hole
            }
        }
        m.opacity = Some(op);
        let glb = encode_glb_material_sphere(&m, 16);
        let doc = parse_glb_json(&glb);
        let mat = &doc.get("materials").unwrap().as_array().unwrap()[0];
        assert_eq!(mat.get("alphaMode").unwrap().as_str(), Some("MASK"));
        assert_eq!(mat.get("alphaCutoff").unwrap().as_f64(), Some(0.5));
        assert_eq!(mat.get("doubleSided").unwrap().as_bool(), Some(true));

        // Decode embedded baseColorTexture PNG and check exact alpha = 0 on left, 1 on right
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let bin_start = 20 + json_len + 8;
        let bv = &doc.get("bufferViews").unwrap().as_array().unwrap()[5];
        let off = bv.get("byteOffset").unwrap().as_u64().unwrap() as usize;
        let len = bv.get("byteLength").unwrap().as_u64().unwrap() as usize;
        let dec = crate::export::png::decode_png(&glb[bin_start + off..bin_start + off + len]).unwrap();
        assert_eq!(dec.rgba[0][3], 0.0, "hole pixel must have alpha == 0.0");
        assert_eq!(dec.rgba[15][3], 1.0, "solid pixel must have alpha == 1.0");
    }
}
