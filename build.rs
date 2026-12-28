//! Build-time lossless zlib compression for the built-in 40-preset `.rgm` catalog (`src/presets_data.txt`).
//! Compresses ~71.6 KB of plain UTF-8 preset graphs down to ~15.5 KB while keeping `src/presets_data.txt`
//! 100% human-readable and diff-friendly in git.

use std::env;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=src/presets_data.txt");
    let raw = fs::read_to_string("src/presets_data.txt").expect("read src/presets_data.txt");
    // Normalize Windows CRLF checkouts to canonical LF so presets.zlib is byte-identical on all OSes.
    let normalized = raw.replace("\r\n", "\n");
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(normalized.as_bytes(), 9);
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let dst = Path::new(&out_dir).join("presets.zlib");
    fs::write(dst, compressed).expect("write presets.zlib");
}
