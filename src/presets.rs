//! Built-in AAA PBR Material Presets (40 production presets, compact `.rgm` DSL < 650 tokens each).
//! Stored as human-readable UTF-8 in `src/presets_data.txt`, losslessly zlib-compressed at build
//! time into `$OUT_DIR/presets.zlib` (~56 KB binary savings across both `lite` and `gpu` tiers),
//! and lazily inflated once on first access with zero `unsafe` and zero panics.

use std::ops::Deref;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct PresetInfo {
    pub id: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub dsl: &'static str,
}

const PRESETS_ZLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/presets.zlib"));

fn all_presets() -> &'static [PresetInfo] {
    static CACHE: OnceLock<Vec<PresetInfo>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let Ok(bytes) = miniz_oxide::inflate::decompress_to_vec_zlib(PRESETS_ZLIB) else {
                return Vec::new();
            };
            let Ok(text) = String::from_utf8(bytes) else {
                return Vec::new();
            };
            let leaked: &'static str = Box::leak(text.into_boxed_str());
            let mut out = Vec::with_capacity(40);
            for block in leaked.split("=== PRESET ") {
                if block.is_empty() {
                    continue;
                }
                let Some((header, rest)) = block.split_once(" ===\n") else {
                    continue;
                };
                let Some((id, category)) = header.split_once(" | ") else {
                    continue;
                };
                let Some((summary, dsl_raw)) = rest.split_once("\n---\n") else {
                    continue;
                };
                let dsl = dsl_raw.strip_suffix('\n').unwrap_or(dsl_raw);
                out.push(PresetInfo {
                    id,
                    category,
                    summary,
                    dsl,
                });
            }
            out
        })
        .as_slice()
}

/// Zero-sized catalog handle preserving 100% source compatibility with `&[PresetInfo]`
/// (`PRESETS.len()`, `PRESETS[i]`, `PRESETS.iter()`, `for p in PRESETS`, `for p in &PRESETS`).
#[derive(Debug, Clone, Copy)]
pub struct PresetCatalog;

impl PresetCatalog {
    #[inline]
    pub fn as_slice(&self) -> &'static [PresetInfo] {
        all_presets()
    }

    #[inline]
    pub fn len(&self) -> usize {
        all_presets().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        all_presets().is_empty()
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'static, PresetInfo> {
        all_presets().iter()
    }
}

impl Deref for PresetCatalog {
    type Target = [PresetInfo];

    #[inline]
    fn deref(&self) -> &Self::Target {
        all_presets()
    }
}

impl IntoIterator for PresetCatalog {
    type Item = &'static PresetInfo;
    type IntoIter = std::slice::Iter<'static, PresetInfo>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        all_presets().iter()
    }
}

impl IntoIterator for &PresetCatalog {
    type Item = &'static PresetInfo;
    type IntoIter = std::slice::Iter<'static, PresetInfo>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        all_presets().iter()
    }
}

pub const PRESETS: PresetCatalog = PresetCatalog;

pub fn find_preset(name: &str) -> Option<&'static PresetInfo> {
    let q = name.trim().to_ascii_lowercase();
    PRESETS
        .iter()
        .find(|p| p.id == q || p.id.replace('_', "-") == q)
}
