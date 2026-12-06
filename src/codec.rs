//! Base64 decoder and minimal PNG/JPEG image codec built on `miniz_oxide` and `zune-jpeg`.

use std::fs;

use miniz_oxide::deflate::compress_to_vec_zlib;
use miniz_oxide::inflate::decompress_to_vec_zlib;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::JpegDecoder;

/// Decoded RGBA8 image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Default 16-color Pyxel palette (RGB24).
pub const PYXEL_PALETTE: [[u8; 3]; 16] = [
    [0x00, 0x00, 0x00],
    [0x2b, 0x33, 0x5f],
    [0x7e, 0x20, 0x72],
    [0x19, 0x95, 0x9c],
    [0x8b, 0x48, 0x52],
    [0x39, 0x5c, 0x98],
    [0xa9, 0xc1, 0xff],
    [0xee, 0xee, 0xee],
    [0xd4, 0x18, 0x6c],
    [0xd3, 0x84, 0x41],
    [0xe9, 0xc3, 0x5b],
    [0x70, 0xc6, 0xa9],
    [0x76, 0x96, 0xde],
    [0xa3, 0xa3, 0xa3],
    [0xff, 0x97, 0x98],
    [0xed, 0xc7, 0xb0],
];

/// Converts an sRGB8 channel (`0..=255`) to linear color space (`0.0..=1.0`).
pub fn srgb8_to_linear(c: u8) -> f32 {
    let s = (c as f32) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Maps an RGB24 color to the nearest entry in `PYXEL_PALETTE`.
pub fn quantize_rgb_pyxel(rgb: [u8; 3]) -> [u8; 3] {
    let mut best = PYXEL_PALETTE[0];
    let mut best_dist = u32::MAX;
    for c in PYXEL_PALETTE {
        let dr = rgb[0] as i32 - c[0] as i32;
        let dg = rgb[1] as i32 - c[1] as i32;
        let db = rgb[2] as i32 - c[2] as i32;
        let d = (dr * dr + dg * dg + db * db) as u32;
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

/// Quantizes all non-masked (`alpha >= 13`) pixels in `img` to `PYXEL_PALETTE`.
pub fn quantize_rgba_image_pyxel(img: &mut RgbaImage) {
    for px in img.pixels.chunks_exact_mut(4) {
        if px[3] >= 13 {
            let q = quantize_rgb_pyxel([px[0], px[1], px[2]]);
            px[0] = q[0];
            px[1] = q[1];
            px[2] = q[2];
        }
    }
}

/// Encodes bytes into standard Base64 with `=` padding.
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Decodes standard Base64 (ignoring ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Decodes a non-interlaced PNG into RGBA8 pixels.
pub fn decode_png(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIG {
        return Err("invalid PNG signature".to_string());
    }

    let mut pos = 8;
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut bit_depth: u8 = 0;
    let mut color_type: u8 = 0;
    let mut has_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let chunk = &bytes[data_start..data_end];
        pos = data_end + 4;

        match kind {
            b"IHDR" => {
                if chunk.len() < 13 {
                    return Err("invalid IHDR length".to_string());
                }
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                bit_depth = chunk[8];
                color_type = chunk[9];
                let interlace = chunk[12];
                if width == 0 || height == 0 {
                    return Err("PNG dimensions must be positive".to_string());
                }
                if interlace != 0 {
                    return Err("interlaced PNG is not supported".to_string());
                }
                has_ihdr = true;
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => {
                trns = chunk.to_vec();
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
    }

    if !has_ihdr {
        return Err("missing IHDR chunk".to_string());
    }

    let raw = decompress_to_vec_zlib(&idat).map_err(|e| format!("PNG inflate failed: {e:?}"))?;

    let channels: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("unsupported PNG color type: {color_type}")),
    };
    if !matches!(bit_depth, 1 | 2 | 4 | 8) {
        return Err(format!("unsupported PNG bit depth: {bit_depth}"));
    }
    if color_type != 3 && bit_depth != 8 && color_type != 0 {
        return Err(format!(
            "unsupported bit depth {bit_depth} for color type {color_type}"
        ));
    }

    let bits_per_row = (width as usize) * channels * (bit_depth as usize);
    let row_bytes = bits_per_row.div_ceil(8);
    let bpp = ((channels * bit_depth as usize).div_ceil(8)).max(1);
    let expected_raw = (row_bytes + 1) * (height as usize);
    if raw.len() < expected_raw {
        return Err("decompressed PNG data shorter than expected".to_string());
    }

    let mut prev = vec![0u8; row_bytes];
    let mut curr = vec![0u8; row_bytes];
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];

    for y in 0..height as usize {
        let row_start = y * (row_bytes + 1);
        let filter = raw[row_start];
        let src = &raw[row_start + 1..row_start + 1 + row_bytes];

        for i in 0..row_bytes {
            let a = if i >= bpp { curr[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            curr[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src[i].wrapping_add(paeth(a, b, c)),
                _ => return Err(format!("unsupported PNG filter type: {filter}")),
            };
        }

        let dst_row = &mut rgba[y * (width as usize) * 4..(y + 1) * (width as usize) * 4];
        match (color_type, bit_depth) {
            (6, 8) => dst_row.copy_from_slice(&curr[..width as usize * 4]),
            (2, 8) => {
                for x in 0..width as usize {
                    dst_row[x * 4] = curr[x * 3];
                    dst_row[x * 4 + 1] = curr[x * 3 + 1];
                    dst_row[x * 4 + 2] = curr[x * 3 + 2];
                    dst_row[x * 4 + 3] = 255;
                }
            }
            (4, 8) => {
                for x in 0..width as usize {
                    let g = curr[x * 2];
                    dst_row[x * 4] = g;
                    dst_row[x * 4 + 1] = g;
                    dst_row[x * 4 + 2] = g;
                    dst_row[x * 4 + 3] = curr[x * 2 + 1];
                }
            }
            (0, 8) => {
                for x in 0..width as usize {
                    let g = curr[x];
                    dst_row[x * 4] = g;
                    dst_row[x * 4 + 1] = g;
                    dst_row[x * 4 + 2] = g;
                    dst_row[x * 4 + 3] = 255;
                }
            }
            (0, d) => {
                let max_val = (1u32 << d) - 1;
                for x in 0..width as usize {
                    let idx = unpack_sub_byte(&curr, x, d);
                    let g = ((idx as u32 * 255) / max_val) as u8;
                    dst_row[x * 4] = g;
                    dst_row[x * 4 + 1] = g;
                    dst_row[x * 4 + 2] = g;
                    dst_row[x * 4 + 3] = 255;
                }
            }
            (3, d) => {
                for x in 0..width as usize {
                    let idx = unpack_sub_byte(&curr, x, d) as usize;
                    let rgb = palette
                        .get(idx)
                        .copied()
                        .ok_or_else(|| "PNG palette index out of range".to_string())?;
                    let a = trns.get(idx).copied().unwrap_or(255);
                    dst_row[x * 4] = rgb[0];
                    dst_row[x * 4 + 1] = rgb[1];
                    dst_row[x * 4 + 2] = rgb[2];
                    dst_row[x * 4 + 3] = a;
                }
            }
            _ => unreachable!(),
        }

        prev.copy_from_slice(&curr);
    }

    Ok(RgbaImage {
        width,
        height,
        pixels: rgba,
    })
}

fn unpack_sub_byte(row: &[u8], x: usize, bit_depth: u8) -> u8 {
    match bit_depth {
        8 => row[x],
        4 => (row[x / 2] >> (4 * (1 - (x % 2)))) & 0x0f,
        2 => (row[x / 4] >> (2 * (3 - (x % 4)))) & 0x03,
        1 => (row[x / 8] >> (7 - (x % 8))) & 0x01,
        _ => 0,
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Encodes an RGBA8 buffer into an 8-bit RGBA PNG byte vector.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "PNG dimensions overflow".to_string())?;
    if rgba.len() != expected {
        return Err("RGBA buffer length does not match PNG dimensions".to_string());
    }

    let stride = (width as usize) * 4;
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter type None
        raw.extend_from_slice(&rgba[y * stride..(y + 1) * stride]);
    }
    let compressed = compress_to_vec_zlib(&raw, 6);

    let mut out = Vec::with_capacity(64 + compressed.len());
    out.extend_from_slice(&PNG_SIG);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);

    Ok(out)
}

/// Decodes a JPEG byte slice into RGBA8 pixels.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbaImage, String> {
    let mut decoder = JpegDecoder::new(ZCursor::new(bytes));
    let decoded = decoder
        .decode()
        .map_err(|e| format!("JPEG decode failed: {e:?}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "JPEG decoder missing image info".to_string())?;
    let width = info.width as u32;
    let height = info.height as u32;
    if width == 0 || height == 0 {
        return Err("JPEG dimensions must be positive".to_string());
    }
    let pixel_count = (width as usize) * (height as usize);
    let cs = decoder.output_colorspace().unwrap_or(ColorSpace::RGB);

    let pixels = match cs {
        ColorSpace::RGBA => {
            if decoded.len() < pixel_count * 4 {
                return Err("decoded JPEG RGBA buffer shorter than expected".to_string());
            }
            decoded[..pixel_count * 4].to_vec()
        }
        ColorSpace::RGB => {
            if decoded.len() < pixel_count * 3 {
                return Err("decoded JPEG RGB buffer shorter than expected".to_string());
            }
            let mut rgba = Vec::with_capacity(pixel_count * 4);
            for rgb in decoded[..pixel_count * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            rgba
        }
        ColorSpace::Luma => {
            if decoded.len() < pixel_count {
                return Err("decoded JPEG Luma buffer shorter than expected".to_string());
            }
            let mut rgba = Vec::with_capacity(pixel_count * 4);
            for &y in &decoded[..pixel_count] {
                rgba.extend_from_slice(&[y, y, y, 255]);
            }
            rgba
        }
        ColorSpace::LumaA => {
            if decoded.len() < pixel_count * 2 {
                return Err("decoded JPEG LumaA buffer shorter than expected".to_string());
            }
            let mut rgba = Vec::with_capacity(pixel_count * 4);
            for ya in decoded[..pixel_count * 2].chunks_exact(2) {
                rgba.extend_from_slice(&[ya[0], ya[0], ya[0], ya[1]]);
            }
            rgba
        }
        other => {
            return Err(format!("unsupported JPEG output colorspace: {other:?}"));
        }
    };

    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// Auto-detects PNG or JPEG format from magic bytes and decodes into RGBA8 pixels.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.len() >= 8 && bytes[..8] == PNG_SIG {
        decode_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg(bytes)
    } else {
        Err("unsupported image format (expected PNG or JPEG)".to_string())
    }
}

/// Reads and decodes a PNG or JPEG file from disk into RGBA8 pixels.
pub fn decode_image_file(path: &str) -> Result<RgbaImage, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read image '{path}': {e}"))?;
    decode_image_bytes(&bytes)
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32_two(kind, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_two(a: &[u8], b: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in a.iter().chain(b.iter()) {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_and_png_roundtrip() {
        let decoded = decode_base64("SGVsbG8gd29ybGQ=").unwrap();
        assert_eq!(decoded, b"Hello world");

        let pixels = vec![
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 255, 255, 0, 0,
        ];
        let png = encode_png(2, 2, &pixels).unwrap();
        let img = decode_png(&png).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.pixels, pixels);

        let b64 = encode_base64(b"hakobench");
        assert_eq!(decode_base64(&b64).unwrap(), b"hakobench");
        assert_eq!(quantize_rgb_pyxel([237, 239, 238]), [0xee, 0xee, 0xee]);
    }
}
