//! Native Out-of-the-Box Game & Web Engine Material Exporters (`--engine godot|unity|threejs|all`).
//! Zero external dependencies: emits drop-in Godot 4 `StandardMaterial3D` (`.tres`),
//! Unity URP/HDRP Lit Material (`.mat` YAML), and Three.js `MeshPhysicalMaterial` (`.mjs`) assets.

use crate::export::sanitize_name;
use crate::image::PbrMaps;
use std::fmt::Write as _;

pub const ENGINE_BIT_GODOT: u8 = 1;
pub const ENGINE_BIT_UNITY: u8 = 2;
pub const ENGINE_BIT_THREEJS: u8 = 4;

/// Bitmask of requested native engine material file exports (`--engine godot|unity|threejs|all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineTargets {
    pub bits: u8,
}

impl EngineTargets {
    pub const NONE: Self = Self { bits: 0 };

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        let mut bits = 0u8;
        let parts: Vec<&str> = s.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            return Err("empty --engine target (expected godot|unity|threejs|all)".to_string());
        }
        for part in parts {
            match part.to_ascii_lowercase().as_str() {
                "godot" | "godot4" | "tres" => bits |= ENGINE_BIT_GODOT,
                "unity" | "urp" | "hdrp" | "mat" => bits |= ENGINE_BIT_UNITY,
                "threejs" | "three" | "mjs" | "web" => bits |= ENGINE_BIT_THREEJS,
                "all" => bits |= ENGINE_BIT_GODOT | ENGINE_BIT_UNITY | ENGINE_BIT_THREEJS,
                other => {
                    return Err(format!(
                        "unknown --engine target '{other}' (expected godot|unity|threejs|all)"
                    ));
                }
            }
        }
        Ok(Self { bits })
    }

    pub fn is_empty(self) -> bool {
        self.bits == 0
    }
    pub fn has_godot(self) -> bool {
        (self.bits & ENGINE_BIT_GODOT) != 0
    }
    pub fn has_unity(self) -> bool {
        (self.bits & ENGINE_BIT_UNITY) != 0
    }
    pub fn has_threejs(self) -> bool {
        (self.bits & ENGINE_BIT_THREEJS) != 0
    }
}

/// Deterministic 32-hex-char Unity-compatible GUID derived from an asset filename (zero dependencies).
fn det_guid_hex(key: &str) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in key.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= (b as u64).wrapping_add(0x9e);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h1:016x}{h2:016x}")
}

/// Encode a drop-in Godot 4 `StandardMaterial3D` `.tres` resource binding all active PBR maps.
pub fn encode_godot_tres(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut exts: Vec<(String, &'static str)> = vec![
        (format!("{p}_albedo.png"), "albedo"),
        (format!("{p}_normal.png"), "normal"),
        (format!("{p}_roughness.png"), "roughness"),
        (format!("{p}_metallic.png"), "metallic"),
        (format!("{p}_ao.png"), "ao"),
        (format!("{p}_height.png"), "height"),
    ];
    if maps.emissive.is_some() {
        exts.push((format!("{p}_emissive.png"), "emissive"));
    }
    if maps.clearcoat.is_some() {
        exts.push((format!("{p}_clearcoat.png"), "clearcoat"));
    }
    if maps.anisotropy.is_some() {
        exts.push((format!("{p}_anisotropy.png"), "anisotropy"));
    }
    if maps.subsurface.is_some() {
        exts.push((format!("{p}_subsurface.png"), "subsurface"));
    }

    let load_steps = exts.len() + 1;
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "[gd_resource type=\"StandardMaterial3D\" load_steps={load_steps} format=3]\n"
    );
    for (idx, (file, _)) in exts.iter().enumerate() {
        let id = idx + 1;
        let _ = writeln!(
            out,
            "[ext_resource type=\"Texture2D\" path=\"res://{file}\" id=\"{id}\"]"
        );
    }
    let find_id = |role: &str| -> Option<usize> {
        exts.iter().position(|(_, r)| *r == role).map(|i| i + 1)
    };

    let _ = writeln!(out, "\n[resource]");
    let _ = writeln!(out, "resource_name = \"{p}\"");
    if let Some(id) = find_id("albedo") {
        let _ = writeln!(out, "albedo_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("metallic") {
        let _ = writeln!(out, "metallic = 1.0");
        let _ = writeln!(out, "metallic_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("roughness") {
        let _ = writeln!(out, "roughness_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("normal") {
        let _ = writeln!(out, "normal_enabled = true");
        let _ = writeln!(out, "normal_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("ao") {
        let _ = writeln!(out, "ao_enabled = true");
        let _ = writeln!(out, "ao_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("height") {
        let _ = writeln!(out, "heightmap_enabled = true");
        let _ = writeln!(out, "heightmap_scale = 5.0");
        let _ = writeln!(out, "heightmap_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("emissive") {
        let _ = writeln!(out, "emission_enabled = true");
        let _ = writeln!(out, "emission = Color(1, 1, 1, 1)");
        let _ = writeln!(out, "emission_texture = ExtResource(\"{id}\")");
    }
    if let Some(id) = find_id("clearcoat") {
        let _ = writeln!(out, "clearcoat_enabled = true");
        let _ = writeln!(out, "clearcoat = 1.0");
        let _ = writeln!(out, "clearcoat_roughness = 0.08");
        let _ = writeln!(out, "clearcoat_texture = ExtResource(\"{id}\")");
    }
    if find_id("anisotropy").is_some() {
        let _ = writeln!(out, "anisotropy_enabled = true");
        let _ = writeln!(out, "anisotropy = 0.7");
    }
    if let Some(id) = find_id("subsurface") {
        let _ = writeln!(out, "subsurf_scatter_enabled = true");
        let _ = writeln!(out, "subsurf_scatter_strength = 0.35");
        let _ = writeln!(out, "subsurf_scatter_texture = ExtResource(\"{id}\")");
    }
    out
}

/// Encode a Unity URP/HDRP Lit `.mat` YAML material binding `_BaseMap`, `_BumpMap`, `_MaskMap`
/// (paired with `--pack unity`), `_ParallaxMap`, and optional `_EmissionMap`/`_ClearCoatMap`.
pub fn encode_unity_mat(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1400);
    let _ = writeln!(out, "%YAML 1.1");
    let _ = writeln!(out, "%TAG !u! tag:unity3d.com,2011:");
    let _ = writeln!(out, "--- !u!21 &2100000");
    let _ = writeln!(out, "Material:");
    let _ = writeln!(out, "  serializedVersion: 8");
    let _ = writeln!(out, "  m_ObjectHideFlags: 0");
    let _ = writeln!(out, "  m_Name: {p}");
    let _ = writeln!(
        out,
        "  m_Shader: {{fileID: 4800000, guid: 933532a4fcc9baf4fa0491de14d08ed7, type: 3}}"
    );
    let _ = writeln!(out, "  m_ValidKeywords:");
    let _ = writeln!(out, "  - _NORMALMAP");
    let _ = writeln!(out, "  - _MASKMAP");
    let _ = writeln!(out, "  - _PARALLAXMAP");
    if maps.emissive.is_some() {
        let _ = writeln!(out, "  - _EMISSION");
    }
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "  - _CLEARCOAT");
    }
    let _ = writeln!(out, "  m_SavedProperties:");
    let _ = writeln!(out, "    serializedVersion: 3");
    let _ = writeln!(out, "    m_TexEnvs:");

    let mut write_tex = |prop: &str, file: &str| {
        let g = det_guid_hex(file);
        let _ = writeln!(out, "    - {prop}: # {file}");
        let _ = writeln!(out, "        m_Texture: {{fileID: 2800000, guid: {g}, type: 3}}");
        let _ = writeln!(out, "        m_Scale: {{x: 1, y: 1}}");
        let _ = writeln!(out, "        m_Offset: {{x: 0, y: 0}}");
    };
    write_tex("_BaseMap", &format!("{p}_albedo.png"));
    write_tex("_BumpMap", &format!("{p}_normal.png"));
    write_tex("_MaskMap", "packed_maskmap.png");
    write_tex("_ParallaxMap", &format!("{p}_height.png"));
    if maps.emissive.is_some() {
        write_tex("_EmissionMap", &format!("{p}_emissive.png"));
    }
    if maps.clearcoat.is_some() {
        write_tex("_ClearCoatMap", &format!("{p}_clearcoat.png"));
    }
    if maps.subsurface.is_some() {
        write_tex("_ThicknessMap", &format!("{p}_subsurface.png"));
    }

    let _ = writeln!(out, "    m_Floats:");
    let _ = writeln!(out, "    - _BumpScale: 1");
    let _ = writeln!(out, "    - _Metallic: 1");
    let _ = writeln!(out, "    - _Smoothness: 1");
    let _ = writeln!(out, "    - _OcclusionStrength: 1");
    let _ = writeln!(out, "    - _Parallax: 0.04");
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "    - _ClearCoat: 1");
        let _ = writeln!(out, "    - _ClearCoatMask: 1");
        let _ = writeln!(out, "    - _ClearCoatSmoothness: 0.92");
    }
    let _ = writeln!(out, "    m_Colors:");
    let _ = writeln!(out, "    - _BaseColor: {{r: 1, g: 1, b: 1, a: 1}}");
    if maps.emissive.is_some() {
        let _ = writeln!(out, "    - _EmissionColor: {{r: 1, g: 1, b: 1, a: 1}}");
    }
    out
}

/// Encode a modern Three.js `MeshPhysicalMaterial` ES module (`.mjs`) ready to `import`.
pub fn encode_threejs_mjs(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1100);
    let _ = writeln!(
        out,
        "// Auto-generated by Rugor {} — Three.js MeshPhysicalMaterial ES Module",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "import * as THREE from 'three';\n");
    let _ = writeln!(
        out,
        "export function createMaterial(baseUrl = './', loader = new THREE.TextureLoader()) {{"
    );
    let _ = writeln!(out, "  const loadTex = (file, srgb = false) => {{");
    let _ = writeln!(out, "    const t = loader.load(baseUrl + file);");
    let _ = writeln!(out, "    t.wrapS = THREE.RepeatWrapping;");
    let _ = writeln!(out, "    t.wrapT = THREE.RepeatWrapping;");
    let _ = writeln!(
        out,
        "    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;"
    );
    let _ = writeln!(out, "    return t;");
    let _ = writeln!(out, "  }};");
    let _ = writeln!(out, "  return new THREE.MeshPhysicalMaterial({{");
    let _ = writeln!(out, "    name: '{p}',");
    let _ = writeln!(out, "    map: loadTex('{p}_albedo.png', true),");
    let _ = writeln!(out, "    normalMap: loadTex('{p}_normal.png'),");
    let _ = writeln!(out, "    roughnessMap: loadTex('{p}_roughness.png'),");
    let _ = writeln!(out, "    metalnessMap: loadTex('{p}_metallic.png'),");
    let _ = writeln!(out, "    aoMap: loadTex('{p}_ao.png'),");
    let _ = writeln!(out, "    displacementMap: loadTex('{p}_height.png'),");
    let _ = writeln!(out, "    displacementScale: 0.05,");
    let _ = writeln!(out, "    roughness: 1.0,");
    let _ = writeln!(out, "    metalness: 1.0,");
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "    clearcoat: 1.0,");
        let _ = writeln!(out, "    clearcoatRoughness: 0.08,");
        let _ = writeln!(out, "    clearcoatMap: loadTex('{p}_clearcoat.png'),");
    }
    if maps.emissive.is_some() {
        let _ = writeln!(out, "    emissive: new THREE.Color(0xffffff),");
        let _ = writeln!(out, "    emissiveMap: loadTex('{p}_emissive.png', true),");
    }
    if maps.anisotropy.is_some() {
        let _ = writeln!(out, "    anisotropy: 0.7,");
        let _ = writeln!(out, "    anisotropyMap: loadTex('{p}_anisotropy.png'),");
    }
    if maps.subsurface.is_some() {
        let _ = writeln!(out, "    thickness: 0.35,");
        let _ = writeln!(out, "    thicknessMap: loadTex('{p}_subsurface.png'),");
    }
    let _ = writeln!(out, "  }});");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "export default createMaterial;");
    out
}

/// Dispatch single-engine material source export (`godot` | `unity` | `threejs`) in memory.
pub fn export_engine_material_str(maps: &PbrMaps, engine: &str) -> Result<String, String> {
    match engine.trim().to_ascii_lowercase().as_str() {
        "godot" | "godot4" | "tres" => Ok(encode_godot_tres(maps)),
        "unity" | "urp" | "hdrp" | "mat" => Ok(encode_unity_mat(maps)),
        "threejs" | "three" | "mjs" | "web" => Ok(encode_threejs_mjs(maps)),
        other => Err(format!(
            "unknown engine '{other}' (expected godot|unity|threejs)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ColorBuf, NormalFormat, ScalarBuf};

    fn full_maps() -> PbrMaps {
        let (w, h) = (16, 16);
        PbrMaps {
            name: "aurora_glaze".to_string(),
            width: w,
            height_px: h,
            normal_format: NormalFormat::OpenGl,
            albedo: ColorBuf::new(w, h, [0.4, 0.5, 0.6, 1.0]),
            normal: ColorBuf::new(w, h, [0.5, 0.5, 1.0, 1.0]),
            roughness: ScalarBuf::new(w, h, 0.3),
            metallic: ScalarBuf::new(w, h, 0.1),
            height: ScalarBuf::new(w, h, 0.5),
            ao: ScalarBuf::new(w, h, 0.95),
            emissive: Some(ColorBuf::new(w, h, [0.2, 0.6, 0.9, 1.0])),
            clearcoat: Some(ScalarBuf::new(w, h, 0.85)),
            bent_normal: None,
            anisotropy: Some(ScalarBuf::new(w, h, 0.6)),
            subsurface: Some(ScalarBuf::new(w, h, 0.4)),
            backend: "cpu-simd".to_string(),
            compute_ms: 1.0,
            kernel_ms: 1.0,
        }
    }

    #[test]
    fn test_engine_godot_tres_core_and_extended_channels() {
        let tres = encode_godot_tres(&full_maps());
        assert!(tres.starts_with("[gd_resource type=\"StandardMaterial3D\""));
        assert!(tres.contains("format=3]"));
        assert!(tres.contains("path=\"res://aurora_glaze_albedo.png\""));
        assert!(tres.contains("normal_enabled = true"));
        assert!(tres.contains("ao_enabled = true"));
        assert!(tres.contains("heightmap_enabled = true"));
        assert!(tres.contains("emission_enabled = true"));
        assert!(tres.contains("clearcoat_enabled = true"));
        assert!(tres.contains("anisotropy_enabled = true"));
        assert!(tres.contains("subsurf_scatter_enabled = true"));
    }

    #[test]
    fn test_engine_unity_mat_yaml_core_and_extended_channels() {
        let m1 = encode_unity_mat(&full_maps());
        let m2 = encode_unity_mat(&full_maps());
        assert_eq!(m1, m2, "Unity .mat GUIDs must be deterministic");
        assert!(m1.starts_with("%YAML 1.1\n"));
        assert!(m1.contains("Material:\n"));
        assert!(m1.contains("- _BaseMap: # aurora_glaze_albedo.png"));
        assert!(m1.contains("- _BumpMap: # aurora_glaze_normal.png"));
        assert!(m1.contains("- _MaskMap: # packed_maskmap.png"));
        assert!(m1.contains("- _ParallaxMap: # aurora_glaze_height.png"));
        assert!(m1.contains("- _EmissionMap: # aurora_glaze_emissive.png"));
        assert!(m1.contains("- _ClearCoatMap: # aurora_glaze_clearcoat.png"));
        assert!(m1.contains("- _ThicknessMap: # aurora_glaze_subsurface.png"));
    }

    #[test]
    fn test_engine_threejs_mjs_module_core_and_extended_channels() {
        let js = encode_threejs_mjs(&full_maps());
        assert!(js.contains("import * as THREE from 'three';"));
        assert!(js.contains("new THREE.MeshPhysicalMaterial({"));
        assert!(js.contains("THREE.SRGBColorSpace"));
        assert!(js.contains("THREE.NoColorSpace"));
        assert!(js.contains("map: loadTex('aurora_glaze_albedo.png', true)"));
        assert!(js.contains("clearcoatMap: loadTex('aurora_glaze_clearcoat.png')"));
        assert!(js.contains("emissiveMap: loadTex('aurora_glaze_emissive.png', true)"));
        assert!(js.contains("anisotropyMap: loadTex('aurora_glaze_anisotropy.png')"));
        assert!(js.contains("thicknessMap: loadTex('aurora_glaze_subsurface.png')"));
    }

    #[test]
    fn test_engine_targets_parser_single_csv_all_and_invalid() {
        let g = EngineTargets::from_str_name("godot").unwrap();
        assert!(g.has_godot() && !g.has_unity() && !g.has_threejs());
        let combo = EngineTargets::from_str_name("unity, threejs").unwrap();
        assert!(!combo.has_godot() && combo.has_unity() && combo.has_threejs());
        let all = EngineTargets::from_str_name("all").unwrap();
        assert!(all.has_godot() && all.has_unity() && all.has_threejs());
        assert!(EngineTargets::from_str_name("bogus_engine").is_err());
        assert!(export_engine_material_str(&full_maps(), "bogus").is_err());
    }
}
