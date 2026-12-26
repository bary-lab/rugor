//! Khronos glTF 2.0 binary (`.glb`) PBR Material Sphere exporter.
//! - Generates a smooth UV-mapped shader sphere with analytic POSITION, NORMAL, TEXCOORD_0, and MikkTSpace-compatible TANGENT (+1 handedness).
//! - Embeds PNG textures: `baseColorTexture` (sRGB), `normalTexture` (OpenGL +Y), and shared `ORM` texture (`occlusionTexture` R + `metallicRoughnessTexture` G/B).
//! - Strictly Khronos glTF 2.0 conformant (4-byte chunk alignment, exact accessor min/max, REPEAT sampler), verified directly with Blender and `bary`.

use crate::export::png::encode_rgb8;
use crate::image::{f32_to_u8, linear_to_srgb, NormalFormat, PbrMaps};
use crate::json::JsonValue;
use std::f32::consts::{PI, TAU};

fn downsample_rgb8(
    src_w: u32,
    src_h: u32,
    target: u32,
    fetch: impl Fn(usize) -> [u8; 3],
) -> (u32, u32, Vec<u8>) {
    let out_w = src_w.min(target);
    let out_h = src_h.min(target);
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

    // 2. Encode embedded PNG textures (baseColor sRGB, normal OpenGL +Y, ORM)
    let (tw, th, alb_rgb) = downsample_rgb8(maps.width, maps.height_px, max_tex_res, |i| {
        let c = maps.albedo.data[i];
        [
            f32_to_u8(linear_to_srgb(c[0])),
            f32_to_u8(linear_to_srgb(c[1])),
            f32_to_u8(linear_to_srgb(c[2])),
        ]
    });
    let alb_png = encode_rgb8(tw, th, &alb_rgb);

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

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let vtx_count = positions.len();
    let idx_count = indices.len();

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

    let gltf = JsonValue::obj(vec![
        (
            "asset",
            JsonValue::obj(vec![
                ("version", JsonValue::s("2.0")),
                ("generator", JsonValue::s("rugor 0.1.0")),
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
        (
            "materials",
            JsonValue::arr(vec![JsonValue::obj(vec![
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
            ])]),
        ),
        (
            "samplers",
            JsonValue::arr(vec![JsonValue::obj(vec![
                ("magFilter", JsonValue::i(9729)), // LINEAR
                ("minFilter", JsonValue::i(9987)), // LINEAR_MIPMAP_LINEAR
                ("wrapS", JsonValue::i(10497)),    // REPEAT
                ("wrapT", JsonValue::i(10497)),    // REPEAT
            ])]),
        ),
        (
            "textures",
            JsonValue::arr(vec![
                JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(0))]),
                JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(1))]),
                JsonValue::obj(vec![("sampler", JsonValue::i(0)), ("source", JsonValue::i(2))]),
            ]),
        ),
        (
            "images",
            JsonValue::arr(vec![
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
            ]),
        ),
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
        (
            "bufferViews",
            JsonValue::arr(vec![
                bv(off_idx, len_idx, Some(34963)), // ELEMENT_ARRAY_BUFFER
                bv(off_pos, len_pos, Some(34962)), // ARRAY_BUFFER
                bv(off_nrm, len_nrm, Some(34962)),
                bv(off_tan, len_tan, Some(34962)),
                bv(off_uv, len_uv, Some(34962)),
                bv(off_alb, len_alb, None),
                bv(off_nrm_img, len_nrm_img, None),
                bv(off_orm, len_orm, None),
            ]),
        ),
        (
            "buffers",
            JsonValue::arr(vec![JsonValue::obj(vec![(
                "byteLength",
                JsonValue::u(bin.len()),
            )])]),
        ),
    ]);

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
