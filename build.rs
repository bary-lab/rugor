//! Build-time lossless zlib-9 compression for Rugor's large human-readable static assets:
//! - `src/presets_data.txt` (42 built-in AAA PBR presets) -> `$OUT_DIR/presets.zlib`
//! - `src/op_specs_data.txt` (100 periodic procedural op specs) -> `$OUT_DIR/op_specs.zlib`
//! - `src/export/html_template.html` (zero-CDN WebGL2 PBR inspector) -> `$OUT_DIR/html_template.zlib`
//!
//! Normalizes Windows `\r\n` checkouts to canonical `\n` before compression so binary artifacts
//! are 100% deterministic and byte-identical across macOS, Linux, and Windows.

use std::env;
use std::fs;
use std::path::Path;

fn compress_text_asset(src_path: &str, out_dir: &Path, dst_name: &str) {
    println!("cargo:rerun-if-changed={src_path}");
    let raw = fs::read_to_string(src_path).expect("read static text asset");
    let normalized = raw.replace("\r\n", "\n");
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(normalized.as_bytes(), 9);
    fs::write(out_dir.join(dst_name), compressed).expect("write compressed asset");
}

fn main() {
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out = Path::new(&out_dir);
    compress_text_asset("src/presets_data.txt", out, "presets.zlib");
    compress_text_asset("src/op_specs_data.txt", out, "op_specs.zlib");
    compress_text_asset("src/export/html_template.html", out, "html_template.zlib");
    compress_text_asset("src/mcp_spec.txt", out, "mcp_spec.zlib");
    compress_text_asset("src/help_text.txt", out, "help_text.zlib");
}
