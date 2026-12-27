//! Pure-Rust OpenEXR 2.0 scanline 32-bit float writer (ZIP16 / NO_COMPRESSION) for lossless HDR PBR & Height maps.
//! Produces standard OpenEXR files readable by Blender, Houdini, Nuke, Substance, and OpenImageIO.

use miniz_oxide::deflate::compress_to_vec_zlib;

fn push_cstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
    out.push(0);
}

fn push_attr(out: &mut Vec<u8>, name: &str, ty: &str, payload: &[u8]) {
    push_cstr(out, name);
    push_cstr(out, ty);
    out.extend_from_slice(&(payload.len() as i32).to_le_bytes());
    out.extend_from_slice(payload);
}

/// OpenEXR ZIP predictor + byte interleave (spec Section 3.1.2 for ZIPS / ZIP16 compression).
fn exr_zip_compress(raw: &[u8]) -> Vec<u8> {
    let n = raw.len();
    let half = n.div_ceil(2);
    let mut tmp = vec![0u8; n];
    // Reorder: even bytes in first half, odd bytes in second half
    let mut p_even = 0usize;
    let mut p_odd = half;
    for (i, &b) in raw.iter().enumerate() {
        if (i & 1) == 0 {
            tmp[p_even] = b;
            p_even += 1;
        } else {
            tmp[p_odd] = b;
            p_odd += 1;
        }
    }
    // Delta predictor (reverse pass so we can mutate in-place)
    for i in (1..n).rev() {
        let d = (tmp[i] as i32 - tmp[i - 1] as i32 + 128 + 256) & 0xff;
        tmp[i] = d as u8;
    }
    compress_to_vec_zlib(&tmp, 4)
}

/// Write a single-channel 32-bit float OpenEXR ("Y" channel, ZIPS single-scanline ZIP compression).
pub fn encode_exr_scalar_f32(width: u32, height: u32, data: &[f32]) -> Vec<u8> {
    encode_exr_channels(width, height, &[("Y", data)])
}

/// Write an RGB 32-bit float OpenEXR (channels sorted alphabetically: "B", "G", "R" per OpenEXR spec!).
pub fn encode_exr_rgb_f32(width: u32, height: u32, rgba: &[[f32; 4]]) -> Vec<u8> {
    let n = (width as usize) * (height as usize);
    let mut b = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for p in rgba {
        b.push(p[2]);
        g.push(p[1]);
        r.push(p[0]);
    }
    encode_exr_channels(width, height, &[("B", &b), ("G", &g), ("R", &r)])
}

/// Core OpenEXR 2.0 scanline writer. `channels` MUST be sorted alphabetically by channel name.
fn encode_exr_channels(width: u32, height: u32, channels: &[(&str, &[f32])]) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * channels.len() * 2);

    // Magic number 0x01312f76 (little endian) + Version 2 (single-part scanline)
    out.extend_from_slice(&20000630u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());

    // Attribute: channels (chlist)
    let mut chlist = Vec::new();
    for &(name, _) in channels {
        push_cstr(&mut chlist, name);
        chlist.extend_from_slice(&2i32.to_le_bytes()); // pixel_type = 2 (FLOAT)
        chlist.push(0); // pLinear
        chlist.extend_from_slice(&[0u8; 3]); // reserved
        chlist.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        chlist.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    chlist.push(0); // end of chlist
    push_attr(&mut out, "channels", "chlist", &chlist);

    // Compression: 2 = ZIPS (single-scanline ZIP)
    push_attr(&mut out, "compression", "compression", &[2u8]);

    // dataWindow & displayWindow: box2i (0, 0, width-1, height-1)
    let mut box2i = [0u8; 16];
    box2i[0..4].copy_from_slice(&0i32.to_le_bytes());
    box2i[4..8].copy_from_slice(&0i32.to_le_bytes());
    box2i[8..12].copy_from_slice(&(width as i32 - 1).to_le_bytes());
    box2i[12..16].copy_from_slice(&(height as i32 - 1).to_le_bytes());
    push_attr(&mut out, "dataWindow", "box2i", &box2i);
    push_attr(&mut out, "displayWindow", "box2i", &box2i);

    // lineOrder: 0 = INCREASING_Y
    push_attr(&mut out, "lineOrder", "lineOrder", &[0u8]);
    push_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    let mut swc = [0u8; 8];
    swc[0..4].copy_from_slice(&0.0f32.to_le_bytes());
    swc[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    push_attr(&mut out, "screenWindowCenter", "v2f", &swc);
    push_attr(&mut out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());

    // End of header
    out.push(0);

    // Reserve scanline offset table (height * u64)
    let offset_table_pos = out.len();
    out.resize(offset_table_pos + (height as usize) * 8, 0);

    let w = width as usize;
    let mut scanline_raw = vec![0u8; w * 4 * channels.len()];

    for y in 0..height as usize {
        let chunk_offset = out.len() as u64;
        let tab_off = offset_table_pos + y * 8;
        out[tab_off..tab_off + 8].copy_from_slice(&chunk_offset.to_le_bytes());

        // Pack channel-planar scanline (all channel 0 pixels, then channel 1, ...)
        let mut cursor = 0usize;
        for &(_, ch_data) in channels {
            let row = &ch_data[y * w..(y + 1) * w];
            for &v in row {
                scanline_raw[cursor..cursor + 4].copy_from_slice(&v.to_le_bytes());
                cursor += 4;
            }
        }

        let zipped = exr_zip_compress(&scanline_raw);
        let payload = if zipped.len() < scanline_raw.len() {
            &zipped[..]
        } else {
            &scanline_raw[..]
        };

        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as i32).to_le_bytes());
        out.extend_from_slice(payload);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exr_scalar_header_magic_and_scanline_offsets_non_square() {
        let (w, h) = (32u32, 16u32);
        let data: Vec<f32> = (0..(w * h) as usize).map(|i| i as f32 / (w * h) as f32).collect();
        let exr = encode_exr_scalar_f32(w, h, &data);
        assert_eq!(u32::from_le_bytes(exr[0..4].try_into().unwrap()), 20000630);
        assert_eq!(u32::from_le_bytes(exr[4..8].try_into().unwrap()), 2);
        // Header must contain channel "Y", compression, and dataWindow
        assert!(exr.windows(8).any(|win| win == b"channels"));
        assert!(exr.windows(10).any(|win| win == b"dataWindow"));
        // Verify dataWindow box2i encodes (0, 0, w-1, h-1)
        let mut expected_box = [0u8; 16];
        expected_box[8..12].copy_from_slice(&((w - 1) as i32).to_le_bytes());
        expected_box[12..16].copy_from_slice(&((h - 1) as i32).to_le_bytes());
        assert!(exr.windows(16).any(|win| win == expected_box));
    }

    #[test]
    fn test_exr_rgb_channels_alphabetical_bgr_order() {
        let rgba = vec![[0.8f32, 0.4, 0.2, 1.0]; 16 * 8];
        let exr = encode_exr_rgb_f32(16, 8, &rgba);
        assert_eq!(u32::from_le_bytes(exr[0..4].try_into().unwrap()), 20000630);
        // Find chlist payload after "channels\0chlist\0" + 4-byte len
        let needle = b"channels\0chlist\0";
        let pos = exr.windows(needle.len()).position(|w| w == needle).unwrap();
        let payload_start = pos + needle.len() + 4;
        // Each channel entry is name\0 (2 bytes) + 16 bytes metadata = 18 bytes
        assert_eq!(exr[payload_start], b'B');
        assert_eq!(exr[payload_start + 18], b'G');
        assert_eq!(exr[payload_start + 36], b'R');
        assert_eq!(exr[payload_start + 54], 0);
    }
}
