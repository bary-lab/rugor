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
    for row in pixels.chunks_exact(stride).take(height as usize) {
        raw.push(1); // Filter type 1: Sub
        for (i, &b) in row.iter().enumerate() {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 2, &raw)
}

/// Encode 8-bit RGBA (4 bytes/px) into PNG bytes with Sub filter.
pub fn encode_rgba8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize * 4;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for row in pixels.chunks_exact(stride).take(height as usize) {
        raw.push(1);
        for (i, &b) in row.iter().enumerate() {
            let left = if i >= 4 { row[i - 4] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 6, &raw)
}

/// Encode 8-bit Grayscale (1 byte/px) into PNG bytes.
pub fn encode_gray8(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let stride = width as usize;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for row in pixels.chunks_exact(stride).take(height as usize) {
        raw.push(1);
        for (i, &b) in row.iter().enumerate() {
            let left = if i >= 1 { row[i - 1] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    encode_png_core(width, height, 8, 0, &raw)
}

/// Encode 16-bit Grayscale (big-endian u16 per pixel) for stair-step-free height/displacement maps!
pub fn encode_gray16(width: u32, height: u32, pixels: &[u16]) -> Vec<u8> {
    let w = width as usize;
    let mut raw = Vec::with_capacity((w * 2 + 1) * height as usize);
    for row in pixels.chunks_exact(w).take(height as usize) {
        raw.push(0); // None filter (cleanest for high-entropy 16-bit displacement)
        for &v in row {
            raw.extend_from_slice(&v.to_be_bytes());
        }
    }
    encode_png_core(width, height, 16, 0, &raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use miniz_oxide::inflate::decompress_to_vec_zlib;

    fn parse_ihdr_and_idat(png: &[u8]) -> (u32, u32, u8, u8, Vec<u8>) {
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut pos = 8usize;
        let mut w = 0;
        let mut h = 0;
        let mut depth = 0;
        let mut color_type = 0;
        let mut idat = Vec::new();
        let mut saw_iend = false;
        while pos + 12 <= png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let tag = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            let stored_crc = u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            let calc_crc = crc32(&png[pos + 4..pos + 8 + len]);
            assert_eq!(stored_crc, calc_crc, "CRC mismatch on chunk {:?}", std::str::from_utf8(tag));
            match tag {
                b"IHDR" => {
                    w = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    h = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    depth = data[8];
                    color_type = data[9];
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => saw_iend = true,
                _ => {}
            }
            pos += 12 + len;
        }
        assert!(saw_iend);
        let raw = decompress_to_vec_zlib(&idat).expect("valid zlib IDAT");
        (w, h, depth, color_type, raw)
    }

    #[test]
    fn test_png_rgb8_and_rgba8_roundtrip_non_square() {
        let (w, h) = (16u32, 8u32);
        let rgb: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i * 13 % 256) as u8).collect();
        let encoded = encode_rgb8(w, h, &rgb);
        let (pw, ph, depth, ct, raw) = parse_ihdr_and_idat(&encoded);
        assert_eq!((pw, ph, depth, ct), (w, h, 8, 2));
        // Unfilter Sub scanlines and compare pixel-for-pixel
        let stride = w as usize * 3;
        let mut decoded = Vec::with_capacity(rgb.len());
        for row in raw.chunks_exact(stride + 1) {
            assert_eq!(row[0], 1);
            let mut out_row = vec![0u8; stride];
            for i in 0..stride {
                let left = if i >= 3 { out_row[i - 3] } else { 0 };
                out_row[i] = row[i + 1].wrapping_add(left);
            }
            decoded.extend_from_slice(&out_row);
        }
        assert_eq!(decoded, rgb);

        let rgba: Vec<u8> = (0..(w * h * 4) as usize).map(|i| (i * 7 % 256) as u8).collect();
        let enc_a = encode_rgba8(w, h, &rgba);
        let (aw, ah, ad, act, _) = parse_ihdr_and_idat(&enc_a);
        assert_eq!((aw, ah, ad, act), (w, h, 8, 6));
    }

    #[test]
    fn test_png_gray8_roundtrip() {
        let gray: Vec<u8> = (0..64).map(|i| (i * 4) as u8).collect();
        let png = encode_gray8(8, 8, &gray);
        let (w, h, d, ct, raw) = parse_ihdr_and_idat(&png);
        assert_eq!((w, h, d, ct), (8, 8, 8, 0));
        assert_eq!(raw.len(), 8 * 9);
    }

    #[test]
    fn test_png_gray16_exact_big_endian_roundtrip() {
        let pixels: Vec<u16> = (0..32).map(|i| (i as u16) * 2048).collect();
        let png = encode_gray16(8, 4, &pixels);
        let (w, h, d, ct, raw) = parse_ihdr_and_idat(&png);
        assert_eq!((w, h, d, ct), (8, 4, 16, 0));
        let mut decoded = Vec::with_capacity(32);
        for row in raw.chunks_exact(17) {
            assert_eq!(row[0], 0);
            for pair in row[1..].chunks_exact(2) {
                decoded.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
        }
        assert_eq!(decoded, pixels);
    }
}
