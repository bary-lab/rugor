//! Pure-Rust minimal PNG encoder supporting 8-bit RGB, 8-bit RGBA, 8-bit Grayscale, and 16-bit Grayscale.
//! Uses `miniz_oxide` (fast deflate) with Sub scanline filtering for compact output and zero `image` crate bloat.

use miniz_oxide::deflate::compress_to_vec_zlib;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png_core(width: u32, height: u32, bit_depth: u8, color_type: u8, raw_rows: &[u8]) -> Vec<u8> {
    let compressed = compress_to_vec_zlib(raw_rows, 4);
    let mut out = Vec::with_capacity(compressed.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0; // compression deflate
    ihdr[11] = 0; // filter adaptive
    ihdr[12] = 0; // non-interlaced
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &compressed);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

/// Encode 8-bit RGB (3 bytes/px) into PNG bytes with Sub filter.
pub fn encode_rgb8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize * 3;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for y in 0..height as usize {
        let row = &pixels[y * stride..(y + 1) * stride];
        raw.push(1); // Filter type 1: Sub
        for i in 0..stride {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 2, &raw)
}

/// Encode 8-bit RGBA (4 bytes/px) into PNG bytes with Sub filter.
pub fn encode_rgba8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize * 4;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for y in 0..height as usize {
        let row = &pixels[y * stride..(y + 1) * stride];
        raw.push(1);
        for i in 0..stride {
            let left = if i >= 4 { row[i - 4] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 6, &raw)
}

/// Encode 8-bit Grayscale (1 byte/px) into PNG bytes.
pub fn encode_gray8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for y in 0..height as usize {
        let row = &pixels[y * stride..(y + 1) * stride];
        raw.push(1);
        for i in 0..stride {
            let left = if i >= 1 { row[i - 1] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 0, &raw)
}

/// Encode 16-bit Grayscale (big-endian u16 per pixel) for stair-step-free height/displacement maps!
pub fn encode_gray16(width: u32, height: u32, pixels: &[u16]) -> Vec<u8> {
    let w = width as usize;
    let mut raw = Vec::with_capacity((w * 2 + 1) * height as usize);
    for y in 0..height as usize {
        let row = &pixels[y * w..(y + 1) * w];
        raw.push(0); // None filter (cleanest for high-entropy 16-bit displacement)
        for &v in row {
            raw.extend_from_slice(&v.to_be_bytes());
        }
    }
    encode_png_core(width, height, 16, 0, &raw)
}
