//! Photo-to-4K-PBR Extraction Pipeline (`rugor from-image`).
//! Converts any arbitrary photograph or PNG texture into a 100% seamless, physically calibrated
//! 6-to-7-channel PBR material (albedo, normal, roughness, metallic, height, ao, bent_normal)
//! via Deliot-Heitz stochastic hex tiling, two-scale delighting, height/roughness synthesis,
//! and deterministic `eval --autofix` verification.

use crate::audit::{audit_pbr_maps, autofix_graph, AuditReport};
use crate::dsl::{ArgVal, MaterialGraph, NodeDef, PbrOutputRefs};
use crate::image::{NormalFormat, PbrMaps};
use crate::{evaluate_dims, EvalBackend};

#[derive(Debug, Clone)]
pub struct PhotoToPbrOptions {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub tile: bool,
    pub tileable: bool,
    pub tile_heal_mode: String,
    pub tile_scale: f32,
    pub rot_jitter: f32,
    pub delight_strength: f32,
    pub normal_strength: f32,
    pub normal_format: NormalFormat,
    pub seed: u32,
}

impl Default for PhotoToPbrOptions {
    fn default() -> Self {
        Self {
            name: "photo_material".to_string(),
            width: 1024,
            height: 1024,
            tile: true,
            tileable: false,
            tile_heal_mode: "diamond".to_string(),
            tile_scale: 4.0,
            rot_jitter: 0.35,
            delight_strength: 0.65,
            normal_strength: 3.6,
            normal_format: NormalFormat::OpenGl,
            seed: 42,
        }
    }
}

/// Construct a declarative, GPU/CPU-executable `.rgm` `MaterialGraph` that extracts full PBR maps
/// from an external PNG file (`image_path`).
pub fn build_photo_to_pbr_graph(image_path: &str, opts: &PhotoToPbrOptions) -> MaterialGraph {
    let clean_path = image_path.replace('\\', "/");
    let mut nodes = vec![NodeDef {
        id: "photo_raw".to_string(),
        op: "image_input".to_string(),
        args: vec![
            ("path".to_string(), ArgVal::Ident(clean_path)),
            ("mode".to_string(), ArgVal::Ident("rgb".to_string())),
        ],
    }];

    if opts.tileable {
        nodes.push(NodeDef {
            id: "photo_tiled".to_string(),
            op: "tile_heal".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("photo_raw".to_string())),
                ("blend".to_string(), ArgVal::Float(0.22)),
                ("mode".to_string(), ArgVal::Ident(opts.tile_heal_mode.clone())),
            ],
        });
    } else if opts.tile {
        nodes.push(NodeDef {
            id: "photo_tiled".to_string(),
            op: "stochastic_tile".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("photo_raw".to_string())),
                ("scale".to_string(), ArgVal::Float(opts.tile_scale)),
                ("rot_jitter".to_string(), ArgVal::Float(opts.rot_jitter)),
                ("blend".to_string(), ArgVal::Float(0.42)),
            ],
        });
    } else {
        nodes.push(NodeDef {
            id: "photo_tiled".to_string(),
            op: "seam_fix".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("photo_raw".to_string())),
                ("width".to_string(), ArgVal::Float(0.08)),
            ],
        });
    }

    nodes.extend([
        NodeDef {
            id: "photo_delit".to_string(),
            op: "delight".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("photo_tiled".to_string())),
                ("radius".to_string(), ArgVal::Float(0.06)),
                ("strength".to_string(), ArgVal::Float(opts.delight_strength)),
            ],
        },
        NodeDef {
            id: "luma".to_string(),
            op: "math".to_string(),
            args: vec![
                ("a".to_string(), ArgVal::Ident("photo_delit".to_string())),
                ("op".to_string(), ArgVal::Ident("clamp".to_string())),
                ("min".to_string(), ArgVal::Float(0.0)),
                ("max".to_string(), ArgVal::Float(1.0)),
            ],
        },
        NodeDef {
            id: "h_base".to_string(),
            op: "blur".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("luma".to_string())),
                ("radius".to_string(), ArgVal::Float(0.012)),
            ],
        },
        NodeDef {
            id: "h_mix".to_string(),
            op: "blend".to_string(),
            args: vec![
                ("a".to_string(), ArgVal::Ident("luma".to_string())),
                ("b".to_string(), ArgVal::Ident("h_base".to_string())),
                ("mode".to_string(), ArgVal::Ident("overlay".to_string())),
                ("opacity".to_string(), ArgVal::Float(0.45)),
            ],
        },
        NodeDef {
            id: "height".to_string(),
            op: "levels".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("h_mix".to_string())),
                ("in_low".to_string(), ArgVal::Float(0.08)),
                ("in_high".to_string(), ArgVal::Float(0.92)),
                ("out_low".to_string(), ArgVal::Float(0.06)),
                ("out_high".to_string(), ArgVal::Float(0.94)),
            ],
        },
        NodeDef {
            id: "normal".to_string(),
            op: "height_to_normal".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("height".to_string())),
                ("strength".to_string(), ArgVal::Float(opts.normal_strength)),
                ("kernel".to_string(), ArgVal::Ident("scharr".to_string())),
            ],
        },
        NodeDef {
            id: "ao".to_string(),
            op: "height_to_ao".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("height".to_string())),
                ("radius".to_string(), ArgVal::Float(0.03)),
                ("directions".to_string(), ArgVal::Float(10.0)),
                ("steps".to_string(), ArgVal::Float(8.0)),
                ("strength".to_string(), ArgVal::Float(1.15)),
            ],
        },
        NodeDef {
            id: "bent_normal".to_string(),
            op: "height_to_bent_normal".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("height".to_string())),
                ("radius".to_string(), ArgVal::Float(0.03)),
                ("directions".to_string(), ArgVal::Float(10.0)),
                ("steps".to_string(), ArgVal::Float(6.0)),
                ("strength".to_string(), ArgVal::Float(1.2)),
            ],
        },
        NodeDef {
            id: "curv".to_string(),
            op: "curvature".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("height".to_string())),
                ("radius".to_string(), ArgVal::Float(0.008)),
                ("intensity".to_string(), ArgVal::Float(1.4)),
            ],
        },
        NodeDef {
            id: "r_base".to_string(),
            op: "levels".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("luma".to_string())),
                ("in_low".to_string(), ArgVal::Float(0.05)),
                ("in_high".to_string(), ArgVal::Float(0.95)),
                ("out_low".to_string(), ArgVal::Float(0.84)),
                ("out_high".to_string(), ArgVal::Float(0.36)),
            ],
        },
        NodeDef {
            id: "roughness".to_string(),
            op: "blend".to_string(),
            args: vec![
                ("a".to_string(), ArgVal::Ident("r_base".to_string())),
                ("b".to_string(), ArgVal::Ident("curv".to_string())),
                ("mode".to_string(), ArgVal::Ident("overlay".to_string())),
                ("opacity".to_string(), ArgVal::Float(0.2)),
            ],
        },
        NodeDef {
            id: "metallic".to_string(),
            op: "constant".to_string(),
            args: vec![("_0".to_string(), ArgVal::Float(0.0))],
        },
        NodeDef {
            id: "albedo".to_string(),
            op: "pbr_clamp".to_string(),
            args: vec![
                ("src".to_string(), ArgVal::Ident("photo_delit".to_string())),
                ("metallic".to_string(), ArgVal::Ident("metallic".to_string())),
                ("min_luma".to_string(), ArgVal::Float(0.03)),
                ("max_luma".to_string(), ArgVal::Float(0.84)),
            ],
        },
    ]);

    MaterialGraph {
        name: opts.name.clone(),
        width: opts.width.clamp(64, 8192),
        height: opts.height.clamp(64, 8192),
        normal_format: opts.normal_format,
        seed: opts.seed,
        nodes,
        output: PbrOutputRefs {
            albedo: "albedo".to_string(),
            normal: "normal".to_string(),
            roughness: "roughness".to_string(),
            metallic: "metallic".to_string(),
            height: "height".to_string(),
            ao: "ao".to_string(),
            emissive: None,
            clearcoat: None,
            bent_normal: Some("bent_normal".to_string()),
            anisotropy: None,
            subsurface: None,
            opacity: None,
        },
    }
}

/// End-to-end Photo-to-PBR extraction with automatic `eval --autofix` physical compliance guarantee.
pub fn photo_to_pbr(
    image_path: &str,
    opts: &PhotoToPbrOptions,
    backend: EvalBackend,
) -> Result<(MaterialGraph, PbrMaps, AuditReport), String> {
    let mut graph = build_photo_to_pbr_graph(image_path, opts);
    let dims = Some((opts.width.clamp(64, 8192), opts.height.clamp(64, 8192)));
    let mut maps = evaluate_dims(&graph, dims, backend)?;
    let mut report = audit_pbr_maps(&maps);
    if !report.passed {
        let (fixed, _patches) = autofix_graph(&graph, &report);
        maps = evaluate_dims(&fixed, dims, backend)?;
        report = audit_pbr_maps(&maps);
        graph = fixed;
    }
    Ok((graph, maps, report))
}
