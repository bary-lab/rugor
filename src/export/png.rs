//! Pure-Rust minimal PNG encoder supporting 8-bit RGB, 8-bit RGBA, 8-bit Grayscale, and 16-bit Grayscale.
//! Uses `miniz_oxide` (fast deflate) with Sub scanline filtering for compact output and zero `image` crate bloat.

use miniz_oxide::deflate::compress_to_vec_zlib;
use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;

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

/// Encode 16-bit RGB (3 big-endian u16 channels per pixel) for banding-free tangent-space normal maps!
pub fn encode_rgb16(width: u32, height: u32, pixels: &[u16]) -> Vec<u8> {
    let stride = width as usize * 3;
    let mut raw = Vec::with_capacity((stride * 2 + 1) * height as usize);
    for row in pixels.chunks_exact(stride).take(height as usize) {
        raw.push(0); // None filter for high-entropy 16-bit RGB normals
        for &v in row {
            raw.extend_from_slice(&v.to_be_bytes());
        }
    }
    encode_png_core(width, height, 16, 2, &raw)
}

/// Decoded PNG image with normalized [0, 1] RGBA f32 samples (raw channel values; apply sRGB->linear as needed).
#[derive(Debug, Clone)]
pub struct DecodedPng {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: u8,
    /// RGBA pixels normalized to [0.0, 1.0] (not sRGB-decoded).
    pub rgba: Vec<[f32; 4]>,
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Pure-Rust PNG decoder supporting 8-bit and 16-bit Grayscale (0), RGB (2), GrayAlpha (4), and RGBA (6),
/// all 5 PNG scanline filters (None, Sub, Up, Average, Paeth), and chunk CRC32 verification.
pub fn decode_png(bytes: &[u8]) -> Result<DecodedPng, String> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 33 || bytes[0..8] != SIG {
        return Err("invalid PNG signature".to_string());
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut idat = Vec::new();

    let read_u32_be = |slice: &[u8]| -> Result<u32, String> {
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| "truncated 4-byte integer in PNG".to_string())?;
        Ok(u32::from_be_bytes(arr))
    };

    while pos + 12 <= bytes.len() {
        let len = read_u32_be(&bytes[pos..pos + 4])? as usize;
        let end_data = pos
            .checked_add(8)
            .and_then(|v| v.checked_add(len))
            .ok_or("PNG chunk length overflow")?;
        if end_data + 4 > bytes.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let tag = &bytes[pos + 4..pos + 8];
        let data = &bytes[pos + 8..end_data];
        let stored_crc = read_u32_be(&bytes[end_data..end_data + 4])?;
        let calc_crc = crc32(&bytes[pos + 4..end_data]);
        if stored_crc != calc_crc {
            return Err(format!(
                "PNG CRC mismatch in chunk {:?}",
                std::str::from_utf8(tag).unwrap_or("????")
            ));
        }

        match tag {
            b"IHDR" => {
                if data.len() != 13 {
                    return Err("invalid IHDR length".to_string());
                }
                width = read_u32_be(&data[0..4])?;
                height = read_u32_be(&data[4..8])?;
                bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter_method = data[11];
                let interlace = data[12];
                if width == 0 || height == 0 || width > 8192 || height > 8192 {
                    return Err(format!("unsupported PNG dimensions {width}x{height} (max 8192x8192)"));
                }
                if (width as u64) * (height as u64) > 67_108_864 {
                    return Err(format!("PNG pixel count exceeds 64M limit ({width}x{height})"));
                }
                if !matches!(bit_depth, 8 | 16) {
                    return Err(format!("unsupported PNG bit depth {bit_depth} (expected 8 or 16)"));
                }
                if !matches!(color_type, 0 | 2 | 4 | 6) {
                    return Err(format!(
                        "unsupported PNG color type {color_type} (expected Gray/RGB/GrayAlpha/RGBA)"
                    ));
                }
                if compression != 0 || filter_method != 0 {
                    return Err("unsupported PNG compression/filter method".to_string());
                }
                if interlace != 0 {
                    return Err("interlaced PNG is not supported".to_string());
                }
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos = end_data + 4;
    }

    if !saw_ihdr || !saw_iend {
        return Err("incomplete PNG (missing IHDR or IEND)".to_string());
    }

    let channels: usize = match color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let bytes_per_sample = (bit_depth / 8) as usize;
    let bpp = channels * bytes_per_sample;
    let stride = (width as usize) * bpp;
    let expected_raw = (stride + 1)
        .checked_mul(height as usize)
        .ok_or("PNG scanline buffer size overflow")?;

    let max_inflate = expected_raw.saturating_add(65536);
    let raw = decompress_to_vec_zlib_with_limit(&idat, max_inflate)
        .map_err(|e| format!("PNG zlib inflate failed: {e:?}"))?;
    if raw.len() < expected_raw {
        return Err(format!(
            "PNG decompressed data too short ({} < {})",
            raw.len(),
            expected_raw
        ));
    }

    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    let mut rgba = Vec::with_capacity((width as usize) * (height as usize));

    for y in 0..(height as usize) {
        let row_start = y * (stride + 1);
        let filter = raw[row_start];
        let src = &raw[row_start + 1..row_start + 1 + stride];

        match filter {
            0 => cur_row.copy_from_slice(src),
            1 => {
                for (i, &s) in src.iter().enumerate() {
                    let left = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    cur_row[i] = s.wrapping_add(left);
                }
            }
            2 => {
                for ((dst, &s), &up) in cur_row.iter_mut().zip(src.iter()).zip(prev_row.iter()) {
                    *dst = s.wrapping_add(up);
                }
            }
            3 => {
                for (i, (&s, &up_b)) in src.iter().zip(prev_row.iter()).enumerate() {
                    let left = if i >= bpp { cur_row[i - bpp] as u16 } else { 0 };
                    let up = up_b as u16;
                    cur_row[i] = s.wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for (i, (&s, &up)) in src.iter().zip(prev_row.iter()).enumerate() {
                    let left = if i >= bpp { cur_row[i - bpp] } else { 0 };
                    let up_left = if i >= bpp { prev_row[i - bpp] } else { 0 };
                    cur_row[i] = s.wrapping_add(paeth_predictor(left, up, up_left));
                }
            }
            other => return Err(format!("invalid PNG scanline filter type {other} at row {y}")),
        }

        if bit_depth == 8 {
            let inv = 1.0 / 255.0;
            for px in cur_row.chunks_exact(bpp) {
                let p = match color_type {
                    0 => {
                        let g = px[0] as f32 * inv;
                        [g, g, g, 1.0]
                    }
                    2 => [px[0] as f32 * inv, px[1] as f32 * inv, px[2] as f32 * inv, 1.0],
                    4 => {
                        let g = px[0] as f32 * inv;
                        [g, g, g, px[1] as f32 * inv]
                    }
                    _ => [
                        px[0] as f32 * inv,
                        px[1] as f32 * inv,
                        px[2] as f32 * inv,
                        px[3] as f32 * inv,
                    ],
                };
                rgba.push(p);
            }
        } else {
            let inv = 1.0 / 65535.0;
            let read_u16 = |b: &[u8], off: usize| -> f32 {
                u16::from_be_bytes([b[off], b[off + 1]]) as f32 * inv
            };
            for px in cur_row.chunks_exact(bpp) {
                let p = match color_type {
                    0 => {
                        let g = read_u16(px, 0);
                        [g, g, g, 1.0]
                    }
                    2 => [read_u16(px, 0), read_u16(px, 2), read_u16(px, 4), 1.0],
                    4 => {
                        let g = read_u16(px, 0);
                        [g, g, g, read_u16(px, 2)]
                    }
                    _ => [
                        read_u16(px, 0),
                        read_u16(px, 2),
                        read_u16(px, 4),
                        read_u16(px, 6),
                    ],
                };
                rgba.push(p);
            }
        }

        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    Ok(DecodedPng {
        width,
        height,
        bit_depth,
        color_type,
        rgba,
    })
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

    #[test]
    fn test_decode_png_all_5_filters_and_bit_depths() {
        // 1. Roundtrip our own encoders (Sub & None filters, 8-bit RGB/RGBA/Gray, 16-bit Gray)
        let rgb: Vec<u8> = (0..16 * 8 * 3).map(|i| ((i * 37) % 256) as u8).collect();
        let dec_rgb = decode_png(&encode_rgb8(16, 8, &rgb)).unwrap();
        assert_eq!((dec_rgb.width, dec_rgb.height, dec_rgb.bit_depth, dec_rgb.color_type), (16, 8, 8, 2));
        assert!((dec_rgb.rgba[0][0] - rgb[0] as f32 / 255.0).abs() < 1e-4);
        assert!((dec_rgb.rgba[17][2] - rgb[17 * 3 + 2] as f32 / 255.0).abs() < 1e-4);

        let rgba: Vec<u8> = (0..8 * 8 * 4).map(|i| ((i * 19) % 256) as u8).collect();
        let dec_rgba = decode_png(&encode_rgba8(8, 8, &rgba)).unwrap();
        assert!((dec_rgba.rgba[5][3] - rgba[5 * 4 + 3] as f32 / 255.0).abs() < 1e-4);

        let g16: Vec<u16> = (0..32).map(|i| i as u16 * 2000).collect();
        let dec_g16 = decode_png(&encode_gray16(8, 4, &g16)).unwrap();
        assert_eq!(dec_g16.bit_depth, 16);
        assert!((dec_g16.rgba[10][0] - g16[10] as f32 / 65535.0).abs() < 1e-5);

        // 2. Synthesize a 5-row RGB8 PNG exercising ALL 5 scanline filters: 0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth
        let (w, h) = (6u32, 5u32);
        let stride = w as usize * 3;
        let expected: Vec<u8> = (0..(h as usize * stride))
            .map(|i| ((i * 29 + 11) % 256) as u8)
            .collect();
        let mut raw = Vec::new();
        let mut prev = vec![0u8; stride];
        for y in 0..h as usize {
            let row = &expected[y * stride..(y + 1) * stride];
            let ftype = y as u8; // 0, 1, 2, 3, 4
            raw.push(ftype);
            for i in 0..stride {
                let left = if i >= 3 { row[i - 3] } else { 0 };
                let up = prev[i];
                let up_left = if i >= 3 { prev[i - 3] } else { 0 };
                let enc = match ftype {
                    0 => row[i],
                    1 => row[i].wrapping_sub(left),
                    2 => row[i].wrapping_sub(up),
                    3 => row[i].wrapping_sub(((left as u16 + up as u16) >> 1) as u8),
                    _ => row[i].wrapping_sub(paeth_predictor(left, up, up_left)),
                };
                raw.push(enc);
            }
            prev.copy_from_slice(row);
        }
        let png_all5 = encode_png_core(w, h, 8, 2, &raw);
        let dec5 = decode_png(&png_all5).unwrap();
        for (px_idx, px) in dec5.rgba.iter().enumerate() {
            for ch in 0..3 {
                let got = (px[ch] * 255.0).round() as u8;
                assert_eq!(got, expected[px_idx * 3 + ch], "mismatch at px {px_idx} ch {ch}");
            }
        }
    }

    #[test]
    fn test_decode_png_rejects_corrupt_and_crc_mismatch() {
        assert!(decode_png(b"not a png").is_err());
        let valid = encode_gray8(4, 4, &[128u8; 16]);
        // Every truncated prefix must fail cleanly without panicking
        for cut in [0, 7, 8, 12, 20, 32, valid.len() - 1] {
            assert!(decode_png(&valid[..cut]).is_err(), "truncation at {cut} should err");
        }
        // Corrupt a byte inside IDAT to trigger CRC failure
        let mut bad_crc = valid.clone();
        let idx = bad_crc.len() - 16;
        bad_crc[idx] ^= 0xff;
        assert!(decode_png(&bad_crc).unwrap_err().contains("CRC"));

        // Huge IHDR dimensions DoS guard (16000x16000 > 8192x8192 limit)
        let mut dos = Vec::new();
        dos.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&16000u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&16000u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 2;
        push_chunk(&mut dos, b"IHDR", &ihdr);
        push_chunk(&mut dos, b"IEND", &[]);
        assert!(decode_png(&dos).unwrap_err().contains("unsupported PNG dimensions"));

        // Invalid scanline filter byte (filter=9)
        let bad_filter = encode_png_core(2, 2, 8, 0, &[9, 0, 0, 0, 0, 0]);
        assert!(decode_png(&bad_filter).unwrap_err().contains("invalid PNG scanline filter"));
    }

    #[test]
    fn test_png_rgb16_normal_quantization_accuracy_roundtrip() {
        let (w, h) = (16u32, 8u32);
        let mut src_f32 = Vec::with_capacity((w * h) as usize);
        let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
        for i in 0..(w * h) as usize {
            let t = i as f32 / (w * h - 1) as f32;
            let nx = (t - 0.5) * 0.4;
            let ny = (t * 3.7).sin() * 0.25;
            let nz = (1.0 - nx * nx - ny * ny).max(0.01).sqrt();
            let enc = [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5];
            src_f32.push(enc);
            for c in enc {
                rgb16.push((c.clamp(0.0, 1.0) * 65535.0).round() as u16);
            }
        }
        let png = encode_rgb16(w, h, &rgb16);
        assert_eq!(png[24], 16, "must be 16-bit PNG");
        assert_eq!(png[25], 2, "must be RGB color type 2");
        let dec = decode_png(&png).expect("decode rgb16");
        assert_eq!((dec.width, dec.height, dec.bit_depth, dec.color_type), (w, h, 16, 2));
        let max_err = src_f32
            .iter()
            .zip(dec.rgba.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "16-bit normal quantization error must be < 1e-4, got {max_err:.6}");
    }
}
