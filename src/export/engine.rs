//! Native Out-of-the-Box Game & Web Engine Material Exporters (`--engine godot|unity|threejs|all`).
//! Zero external dependencies: emits drop-in Godot 4 `StandardMaterial3D` (`.tres`),
//! Unity URP/HDRP Lit Material (`.mat` YAML), and Three.js `MeshPhysicalMaterial` (`.mjs`) assets.

use crate::export::sanitize_name;
use crate::image::PbrMaps;
use std::fmt::Write as _;

pub const ENGINE_BIT_GODOT: u8 = 1;
pub const ENGINE_BIT_UNITY: u8 = 2;
pub const ENGINE_BIT_THREEJS: u8 = 4;
pub const ENGINE_BIT_UNREAL: u8 = 8;
pub const ENGINE_BIT_BLENDER: u8 = 16;

/// Bitmask of requested native engine material file exports
/// (`--engine godot|unity|threejs|unreal|blender|all`).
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
            return Err(
                "empty --engine target (expected godot|unity|threejs|unreal|blender|all)".to_string(),
            );
        }
        for part in parts {
            match part.to_ascii_lowercase().as_str() {
                "godot" | "godot4" | "tres" => bits |= ENGINE_BIT_GODOT,
                "unity" | "urp" | "hdrp" | "mat" => bits |= ENGINE_BIT_UNITY,
                "threejs" | "three" | "mjs" | "web" => bits |= ENGINE_BIT_THREEJS,
                "unreal" | "ue" | "ue5" => bits |= ENGINE_BIT_UNREAL,
                "blender" | "blender4" | "bpy" => bits |= ENGINE_BIT_BLENDER,
                "all" => {
                    bits |= ENGINE_BIT_GODOT
                        | ENGINE_BIT_UNITY
                        | ENGINE_BIT_THREEJS
                        | ENGINE_BIT_UNREAL
                        | ENGINE_BIT_BLENDER
                }
                other => {
                    return Err(format!(
                        "unknown --engine target '{other}' (expected godot|unity|threejs|unreal|blender|all)"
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
    pub fn has_unreal(self) -> bool {
        (self.bits & ENGINE_BIT_UNREAL) != 0
    }
    pub fn has_blender(self) -> bool {
        (self.bits & ENGINE_BIT_BLENDER) != 0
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
#[inline(never)]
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
    if maps.opacity.is_some() {
        let _ = writeln!(out, "transparency = 2");
        let _ = writeln!(out, "alpha_scissor_threshold = 0.5");
        let _ = writeln!(out, "cull_mode = 2");
    }
    out
}

/// Encode a Unity URP/HDRP Lit `.mat` YAML material binding `_BaseMap`, `_BumpMap`, `_MaskMap`
/// (paired with `--pack unity`), `_ParallaxMap`, and optional `_EmissionMap`/`_ClearCoatMap`.
#[inline(never)]
pub fn encode_unity_mat(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1400);
    out.push_str("%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!21 &2100000\nMaterial:\n  serializedVersion: 8\n  m_ObjectHideFlags: 0\n  m_Name: ");
    out.push_str(&p);
    out.push_str("\n  m_Shader: {fileID: 4800000, guid: 933532a4fcc9baf4fa0491de14d08ed7, type: 3}\n  m_ValidKeywords:\n  - _NORMALMAP\n  - _MASKMAP\n  - _PARALLAXMAP\n");
    if maps.emissive.is_some() {
        out.push_str("  - _EMISSION\n");
    }
    if maps.clearcoat.is_some() {
        out.push_str("  - _CLEARCOAT\n");
    }
    if maps.opacity.is_some() {
        out.push_str("  - _ALPHATEST_ON\n");
    }
    out.push_str("  m_SavedProperties:\n    serializedVersion: 3\n    m_TexEnvs:\n");

    let mut write_tex = |prop: &str, file: &str| {
        let g = det_guid_hex(file);
        let _ = writeln!(out, "    - {prop}: # {file}\n        m_Texture: {{fileID: 2800000, guid: {g}, type: 3}}\n        m_Scale: {{x: 1, y: 1}}\n        m_Offset: {{x: 0, y: 0}}");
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

    out.push_str("    m_Floats:\n    - _BumpScale: 1\n    - _Metallic: 1\n    - _Smoothness: 1\n    - _OcclusionStrength: 1\n    - _Parallax: 0.04\n");
    if maps.clearcoat.is_some() {
        out.push_str("    - _ClearCoat: 1\n    - _ClearCoatMask: 1\n    - _ClearCoatSmoothness: 0.92\n");
    }
    if maps.opacity.is_some() {
        out.push_str("    - _AlphaClip: 1\n    - _Cutoff: 0.5\n");
    }
    out.push_str("    m_Colors:\n    - _BaseColor: {r: 1, g: 1, b: 1, a: 1}\n");
    if maps.emissive.is_some() {
        out.push_str("    - _EmissionColor: {r: 1, g: 1, b: 1, a: 1}\n");
    }
    out
}

/// Encode a modern Three.js `MeshPhysicalMaterial` ES module (`.mjs`) ready to `import`.
#[inline(never)]
pub fn encode_threejs_mjs(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1100);
    let _ = write!(
        out,
        "// Auto-generated by Rugor {} — Three.js MeshPhysicalMaterial ES Module\n\
import * as THREE from 'three';\n\n\
export function createMaterial(baseUrl = './', loader = new THREE.TextureLoader()) {{\n\
  const loadTex = (file, srgb = false) => {{\n\
    const t = loader.load(baseUrl + file);\n\
    t.wrapS = THREE.RepeatWrapping;\n\
    t.wrapT = THREE.RepeatWrapping;\n\
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;\n\
    return t;\n\
  }};\n\
  return new THREE.MeshPhysicalMaterial({{\n\
    name: '{p}',\n\
    map: loadTex('{p}_albedo.png', true),\n\
    normalMap: loadTex('{p}_normal.png'),\n\
    roughnessMap: loadTex('{p}_roughness.png'),\n\
    metalnessMap: loadTex('{p}_metallic.png'),\n\
    aoMap: loadTex('{p}_ao.png'),\n\
    displacementMap: loadTex('{p}_height.png'),\n\
    displacementScale: 0.05,\n\
    roughness: 1.0,\n\
    metalness: 1.0,\n",
        env!("CARGO_PKG_VERSION")
    );
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "    clearcoat: 1.0,\n    clearcoatRoughness: 0.08,\n    clearcoatMap: loadTex('{p}_clearcoat.png'),");
    }
    if maps.emissive.is_some() {
        let _ = writeln!(out, "    emissive: new THREE.Color(0xffffff),\n    emissiveMap: loadTex('{p}_emissive.png', true),");
    }
    if maps.anisotropy.is_some() {
        let _ = writeln!(out, "    anisotropy: 0.7,\n    anisotropyMap: loadTex('{p}_anisotropy.png'),");
    }
    if maps.subsurface.is_some() {
        let _ = writeln!(out, "    thickness: 0.35,\n    thicknessMap: loadTex('{p}_subsurface.png'),");
    }
    if maps.opacity.is_some() {
        let _ = writeln!(out, "    alphaMap: loadTex('{p}_opacity.png'),\n    alphaTest: 0.5,\n    side: THREE.DoubleSide,");
    }
    out.push_str("  });\n}\nexport default createMaterial;\n");
    out
}

/// Encode an Unreal Engine 5 Editor Python import script (`<prefix>_unreal.py`) that imports all
/// PBR textures (sRGB Albedo, DX Normal `TC_NORMALMAP`, packed ORM, Height, plus optional
/// Emissive/Clearcoat/Anisotropy/Subsurface/OpacityMask) and wires a `MaterialInstanceConstant`.
#[inline(never)]
pub fn encode_unreal_py(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1800);
    let _ = write!(
        out,
        "# Auto-generated by Rugor {} — Unreal Engine 5 Editor Python PBR Importer\n\
import os\nimport unreal\n\n\
DEST_PATH = '/Game/Materials/{p}'\n\
SRC_DIR = os.path.dirname(os.path.abspath(__file__))\n\
PARENT_MAT = '/Game/Materials/M_RugorMaster'\n\n\
def import_tex(filename, srgb=False, normal=False):\n\
    task = unreal.AssetImportTask()\n\
    task.filename = os.path.join(SRC_DIR, filename)\n\
    task.destination_path = DEST_PATH\n\
    task.automated = True\n\
    task.replace_existing = True\n\
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])\n\
    if not task.imported_object_paths:\n\
        return None\n\
    tex = unreal.load_asset(task.imported_object_paths[0])\n\
    tex.srgb = srgb\n\
    if normal:\n\
        tex.compression_settings = unreal.TextureCompressionSettings.TC_NORMALMAP\n\
    unreal.EditorAssetLibrary.save_loaded_asset(tex)\n\
    return tex\n\n\
def build_material():\n\
    tools = unreal.AssetToolsHelpers.get_asset_tools()\n\
    mi = tools.create_asset('MI_{p}', DEST_PATH, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())\n\
    parent = unreal.load_asset(PARENT_MAT)\n\
    if parent:\n\
        unreal.MaterialEditingLibrary.set_material_instance_parent(mi, parent)\n\
    bindings = [\n\
        ('BaseColor', '{p}_albedo.png', True, False),\n\
        ('Normal', '{p}_normal.png', False, True),\n\
        ('ORM', 'packed_orm.png', False, False),\n\
        ('Height', '{p}_height.png', False, False),\n",
        env!("CARGO_PKG_VERSION")
    );
    if maps.emissive.is_some() {
        let _ = writeln!(out, "        ('Emissive', '{p}_emissive.png', True, False),");
    }
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "        ('ClearCoat', '{p}_clearcoat.png', False, False),");
    }
    if maps.anisotropy.is_some() {
        let _ = writeln!(out, "        ('Anisotropy', '{p}_anisotropy.png', False, False),");
    }
    if maps.subsurface.is_some() {
        let _ = writeln!(out, "        ('Subsurface', '{p}_subsurface.png', False, False),");
    }
    if maps.opacity.is_some() {
        let _ = writeln!(out, "        ('OpacityMask', '{p}_opacity.png', False, False),");
    }
    out.push_str(
        "    ]\n    for param, fname, srgb, is_nrm in bindings:\n\
        tex = import_tex(fname, srgb=srgb, normal=is_nrm)\n\
        if tex:\n\
            unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(mi, param, tex)\n",
    );
    if maps.opacity.is_some() {
        out.push_str(
            "    mi.base_property_overrides.override_blend_mode = True\n\
    mi.base_property_overrides.blend_mode = unreal.BlendMode.BLEND_MASKED\n\
    mi.base_property_overrides.override_two_sided = True\n\
    mi.base_property_overrides.two_sided = True\n",
        );
    }
    out.push_str("    unreal.EditorAssetLibrary.save_loaded_asset(mi)\n    return mi\n\nif __name__ == '__main__':\n    build_material()\n");
    out
}

/// Encode a Blender 4.x `bpy` Python script (`<prefix>_blender.py`) constructing a complete
/// `Principled BSDF` node graph covering all active core and extended PBR sockets (including
/// `Coat Weight`, `Subsurface Weight`, `Anisotropic`, `Emission Color`, `Alpha`, and `Displacement`).
#[inline(never)]
pub fn encode_blender_py(maps: &PbrMaps) -> String {
    let p = sanitize_name(&maps.name);
    let mut out = String::with_capacity(1900);
    let _ = write!(
        out,
        "# Auto-generated by Rugor {} — Blender 4.x Principled BSDF Node Builder\n\
import os\nimport bpy\n\n\
def build_material(base_dir=None):\n\
    base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))\n\
    mat = bpy.data.materials.new(name='{p}')\n\
    mat.use_nodes = True\n\
    nt = mat.node_tree\n\
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')\n\
    out_node = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')\n\
    def add_img(fname, colorspace, loc):\n\
        n = nt.nodes.new('ShaderNodeTexImage')\n\
        n.image = bpy.data.images.load(os.path.join(base_dir, fname), check_existing=True)\n\
        n.image.colorspace_settings.name = colorspace\n\
        n.location = loc\n\
        return n\n\
    alb = add_img('{p}_albedo.png', 'sRGB', (-600, 300))\n\
    nt.links.new(alb.outputs['Color'], bsdf.inputs['Base Color'])\n\
    met = add_img('{p}_metallic.png', 'Non-Color', (-600, 60))\n\
    nt.links.new(met.outputs['Color'], bsdf.inputs['Metallic'])\n\
    rgh = add_img('{p}_roughness.png', 'Non-Color', (-600, -180))\n\
    nt.links.new(rgh.outputs['Color'], bsdf.inputs['Roughness'])\n\
    nrm_tex = add_img('{p}_normal.png', 'Non-Color', (-780, -440))\n\
    nrm_map = nt.nodes.new('ShaderNodeNormalMap')\n\
    nrm_map.location = (-400, -440)\n\
    nt.links.new(nrm_tex.outputs['Color'], nrm_map.inputs['Color'])\n\
    nt.links.new(nrm_map.outputs['Normal'], bsdf.inputs['Normal'])\n\
    hgt = add_img('{p}_height.png', 'Non-Color', (-780, -700))\n\
    disp = nt.nodes.new('ShaderNodeDisplacement')\n\
    disp.inputs['Scale'].default_value = 0.05\n\
    disp.location = (-200, -700)\n\
    nt.links.new(hgt.outputs['Color'], disp.inputs['Height'])\n\
    nt.links.new(disp.outputs['Displacement'], out_node.inputs['Displacement'])\n",
        env!("CARGO_PKG_VERSION")
    );
    if maps.clearcoat.is_some() {
        let _ = writeln!(out, "    cc = add_img('{p}_clearcoat.png', 'Non-Color', (-600, 540))\n    nt.links.new(cc.outputs['Color'], bsdf.inputs['Coat Weight'])\n    bsdf.inputs['Coat Roughness'].default_value = 0.08");
    }
    if maps.subsurface.is_some() {
        let _ = writeln!(out, "    sss = add_img('{p}_subsurface.png', 'Non-Color', (-600, 760))\n    nt.links.new(sss.outputs['Color'], bsdf.inputs['Subsurface Weight'])");
    }
    if maps.anisotropy.is_some() {
        let _ = writeln!(out, "    an = add_img('{p}_anisotropy.png', 'Non-Color', (-600, 980))\n    nt.links.new(an.outputs['Color'], bsdf.inputs['Anisotropic'])");
    }
    if maps.emissive.is_some() {
        let _ = writeln!(out, "    em = add_img('{p}_emissive.png', 'sRGB', (-600, 1200))\n    nt.links.new(em.outputs['Color'], bsdf.inputs['Emission Color'])\n    bsdf.inputs['Emission Strength'].default_value = 1.0");
    }
    if maps.opacity.is_some() {
        let _ = writeln!(out, "    op = add_img('{p}_opacity.png', 'Non-Color', (-600, -960))\n    nt.links.new(op.outputs['Color'], bsdf.inputs['Alpha'])\n    mat.blend_method = 'CLIP'\n    mat.alpha_threshold = 0.5");
    }
    out.push_str("    return mat\n\nif __name__ == '__main__':\n    build_material()\n");
    out
}

/// Dispatch single-engine material source export (`godot` | `unity` | `threejs` | `unreal` | `blender`).
pub fn export_engine_material_str(maps: &PbrMaps, engine: &str) -> Result<String, String> {
    match engine.trim().to_ascii_lowercase().as_str() {
        "godot" | "godot4" | "tres" => Ok(encode_godot_tres(maps)),
        "unity" | "urp" | "hdrp" | "mat" => Ok(encode_unity_mat(maps)),
        "threejs" | "three" | "mjs" | "web" => Ok(encode_threejs_mjs(maps)),
        "unreal" | "ue" | "ue5" => Ok(encode_unreal_py(maps)),
        "blender" | "blender4" | "bpy" => Ok(encode_blender_py(maps)),
        other => Err(format!(
            "unknown engine '{other}' (expected godot|unity|threejs|unreal|blender)"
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
            opacity: Some(ScalarBuf::new(w, h, 0.8)),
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
        assert!(tres.contains("transparency = 2"));
        assert!(tres.contains("alpha_scissor_threshold = 0.5"));
    }

    #[test]
    fn test_engine_unity_mat_yaml_core_and_extended_channels() {
        let m1 = encode_unity_mat(&full_maps());
        let m2 = encode_unity_mat(&full_maps());
        assert_eq!(m1, m2, "Unity .mat GUIDs must be deterministic");
        assert!(m1.starts_with("%YAML 1.1\n"));
        assert!(m1.contains("Material:\n"));
        assert!(m1.contains("- _ALPHATEST_ON"));
        assert!(m1.contains("- _AlphaClip: 1"));
        assert!(m1.contains("- _Cutoff: 0.5"));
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
        assert!(js.contains("alphaMap: loadTex('aurora_glaze_opacity.png')"));
        assert!(js.contains("alphaTest: 0.5"));
    }

    #[test]
    fn test_engine_unreal_ue5_python_script_core_and_opacity() {
        let py = encode_unreal_py(&full_maps());
        assert!(py.contains("import unreal"));
        assert!(py.contains("AssetImportTask"));
        assert!(py.contains("TC_NORMALMAP"));
        assert!(py.contains("MaterialInstanceConstant"));
        assert!(py.contains("('ORM', 'packed_orm.png'"));
        assert!(py.contains("('OpacityMask', 'aurora_glaze_opacity.png'"));
        assert!(py.contains("BLEND_MASKED"));
        assert!(py.contains("('ClearCoat', 'aurora_glaze_clearcoat.png'"));
        assert!(py.contains("('Subsurface', 'aurora_glaze_subsurface.png'"));
    }

    #[test]
    fn test_engine_blender4_principled_bsdf_python_script_all_sockets() {
        let py = encode_blender_py(&full_maps());
        assert!(py.contains("import bpy"));
        assert!(py.contains("BSDF_PRINCIPLED"));
        assert!(py.contains("bsdf.inputs['Base Color']"));
        assert!(py.contains("bsdf.inputs['Metallic']"));
        assert!(py.contains("bsdf.inputs['Roughness']"));
        assert!(py.contains("ShaderNodeNormalMap"));
        assert!(py.contains("bsdf.inputs['Coat Weight']"));
        assert!(py.contains("bsdf.inputs['Subsurface Weight']"));
        assert!(py.contains("bsdf.inputs['Anisotropic']"));
        assert!(py.contains("bsdf.inputs['Emission Color']"));
        assert!(py.contains("bsdf.inputs['Alpha']"));
        assert!(py.contains("mat.blend_method = 'CLIP'"));
        assert!(py.contains("ShaderNodeDisplacement"));
    }

    #[test]
    fn test_engine_targets_parser_single_csv_all_and_invalid() {
        let g = EngineTargets::from_str_name("godot").unwrap();
        assert!(g.has_godot() && !g.has_unity() && !g.has_threejs() && !g.has_unreal() && !g.has_blender());
        let combo = EngineTargets::from_str_name("unreal, blender").unwrap();
        assert!(combo.has_unreal() && combo.has_blender() && !combo.has_godot());
        let all = EngineTargets::from_str_name("all").unwrap();
        assert!(all.has_godot() && all.has_unity() && all.has_threejs() && all.has_unreal() && all.has_blender());
        assert!(EngineTargets::from_str_name("bogus_engine").is_err());
        assert!(export_engine_material_str(&full_maps(), "bogus").is_err());
    }
}
