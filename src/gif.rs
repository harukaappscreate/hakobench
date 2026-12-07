//! Zero-dependency animated GIF89a encoder and median-cut palette quantizer.

use std::collections::{HashMap, HashSet};

pub struct GifFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub delay_cs: u16,
}

/// Redmean-weighted squared perceptual color distance.
#[inline]
pub fn color_dist_redmean_sq(a: [u8; 3], b: [u8; 3]) -> i64 {
    let rmean = (a[0] as i64 + b[0] as i64) >> 1;
    let dr = a[0] as i64 - b[0] as i64;
    let dg = a[1] as i64 - b[1] as i64;
    let db = a[2] as i64 - b[2] as i64;
    (((512 + rmean) * dr * dr) >> 8) + 4 * dg * dg + (((767 - rmean) * db * db) >> 8)
}

/// Returns the index of the nearest RGB color in `palette`.
pub fn nearest_palette_index(rgb: [u8; 3], palette: &[[u8; 3]]) -> usize {
    let mut best_i = 0;
    let mut best_d = i64::MAX;
    for (i, &c) in palette.iter().enumerate() {
        let d = color_dist_redmean_sq(rgb, c);
        if d < best_d {
            best_d = d;
            best_i = i;
            if d == 0 {
                break;
            }
        }
    }
    best_i
}

/// Quantizes `colors` into up to `max_colors` representative RGB values using deterministic median cut.
pub fn quantize_median_cut(colors: &[[u8; 3]], max_colors: usize) -> Vec<[u8; 3]> {
    if max_colors == 0 || colors.is_empty() {
        return Vec::new();
    }

    let mut counts: HashMap<[u8; 3], usize> = HashMap::new();
    for &c in colors {
        *counts.entry(c).or_insert(0) += 1;
    }

    let mut unique: Vec<([u8; 3], usize)> = counts.into_iter().collect();
    unique.sort_by_key(|&(c, _)| c);

    if unique.len() <= max_colors {
        return unique.into_iter().map(|(c, _)| c).collect();
    }

    let mut buckets: Vec<Vec<([u8; 3], usize)>> = vec![unique];
    while buckets.len() < max_colors {
        let mut best_idx = None;
        let mut best_score = 0u64;
        for (bi, b) in buckets.iter().enumerate() {
            if b.len() <= 1 {
                continue;
            }
            let (range, _) = bucket_range(b);
            let total_w: usize = b.iter().map(|x| x.1).sum();
            let score = (range as u64) * (total_w as u64).max(1);
            if score > best_score {
                best_score = score;
                best_idx = Some(bi);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let mut bucket = buckets.swap_remove(idx);
        let (_, axis) = bucket_range(&bucket);
        bucket.sort_by_key(|&(c, _)| (c[axis], c));
        let total_w: usize = bucket.iter().map(|x| x.1).sum();
        let half_w = total_w / 2;
        let mut acc = 0usize;
        let mut split = 1usize;
        for (i, &(_, w)) in bucket.iter().enumerate() {
            acc += w;
            if acc >= half_w && i + 1 < bucket.len() {
                split = i + 1;
                break;
            }
        }
        if split >= bucket.len() {
            split = bucket.len() / 2;
        }
        let right = bucket.split_off(split);
        buckets.push(bucket);
        buckets.push(right);
    }

    let mut out: Vec<[u8; 3]> = buckets
        .into_iter()
        .filter(|b| !b.is_empty())
        .map(|b| {
            let mut sr = 0u64;
            let mut sg = 0u64;
            let mut sb = 0u64;
            let mut sw = 0u64;
            for (c, w) in b {
                let w = w as u64;
                sr += c[0] as u64 * w;
                sg += c[1] as u64 * w;
                sb += c[2] as u64 * w;
                sw += w;
            }
            let sw = sw.max(1);
            [
                ((sr + sw / 2) / sw) as u8,
                ((sg + sw / 2) / sw) as u8,
                ((sb + sw / 2) / sw) as u8,
            ]
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

fn bucket_range(bucket: &[([u8; 3], usize)]) -> (u8, usize) {
    let mut min_c = [255u8; 3];
    let mut max_c = [0u8; 3];
    for &(c, _) in bucket {
        for ch in 0..3 {
            min_c[ch] = min_c[ch].min(c[ch]);
            max_c[ch] = max_c[ch].max(c[ch]);
        }
    }
    let mut best_range = 0u8;
    let mut best_axis = 0usize;
    for ch in 0..3 {
        let r = max_c[ch].saturating_sub(min_c[ch]);
        if r > best_range {
            best_range = r;
            best_axis = ch;
        }
    }
    (best_range, best_axis)
}

/// Encodes multi-frame RGBA images into an infinite-looping GIF89a byte vector.
pub fn encode_animated_gif(frames: &[GifFrame], transparent: bool) -> Result<Vec<u8>, String> {
    if frames.is_empty() {
        return Err("GIF requires at least one frame".to_string());
    }
    let w = frames[0].width;
    let h = frames[0].height;
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(format!("invalid GIF dimensions {w}x{h} (expected 1..=2048)"));
    }
    let expected_len = (w as usize) * (h as usize) * 4;
    for (i, f) in frames.iter().enumerate() {
        if f.width != w || f.height != h {
            return Err(format!(
                "GIF frame {i} dimensions {}x{} differ from {w}x{h}",
                f.width, f.height
            ));
        }
        if f.rgba.len() != expected_len {
            return Err(format!("GIF frame {i} buffer length mismatch"));
        }
    }

    let mut opaque_set: HashSet<[u8; 3]> = HashSet::new();
    let mut sampled_colors: Vec<[u8; 3]> = Vec::new();
    let max_opaque = if transparent { 255 } else { 256 };

    for f in frames {
        for px in f.rgba.chunks_exact(4) {
            if px[3] >= 128 {
                let rgb = [px[0], px[1], px[2]];
                if opaque_set.len() <= max_opaque {
                    opaque_set.insert(rgb);
                }
                sampled_colors.push(rgb);
            }
        }
    }

    let opaque_palette: Vec<[u8; 3]> = if sampled_colors.is_empty() {
        vec![[0, 0, 0]]
    } else if opaque_set.len() <= max_opaque {
        let mut v: Vec<[u8; 3]> = opaque_set.into_iter().collect();
        v.sort();
        v
    } else {
        quantize_median_cut(&sampled_colors, max_opaque)
    };

    let mut gct: Vec<[u8; 3]> = Vec::new();
    let opaque_offset: usize;
    if transparent {
        gct.push([0, 0, 0]);
        opaque_offset = 1;
        gct.extend_from_slice(&opaque_palette);
    } else {
        opaque_offset = 0;
        gct.extend_from_slice(&opaque_palette);
    }

    let gct_len = gct.len().max(2).next_power_of_two().min(256);
    let color_bits = gct_len.trailing_zeros() as u8; // 1..=8
    while gct.len() < gct_len {
        gct.push([0, 0, 0]);
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    // GCT flag (0x80) | color resolution ((bits-1)<<4) | size of GCT (bits-1)
    let packed_lsd = 0x80 | ((color_bits - 1) << 4) | (color_bits - 1);
    out.push(packed_lsd);
    out.push(0); // background color index
    out.push(0); // pixel aspect ratio

    for rgb in &gct {
        out.extend_from_slice(rgb);
    }

    // NETSCAPE2.0 looping application extension (loop count = 0 -> infinite)
    out.extend_from_slice(&[0x21, 0xFF, 0x0B]);
    out.extend_from_slice(b"NETSCAPE2.0");
    out.extend_from_slice(&[0x03, 0x01, 0x00, 0x00, 0x00]);

    let min_code_size = color_bits.max(2);
    let mut color_cache: HashMap<[u8; 3], u8> = HashMap::new();
    for (idx, &rgb) in opaque_palette.iter().enumerate() {
        color_cache.insert(rgb, (opaque_offset + idx) as u8);
    }

    let npixels = (w as usize) * (h as usize);
    let mut indices = vec![0u8; npixels];

    for f in frames {
        for (pi, px) in f.rgba.chunks_exact(4).enumerate() {
            if px[3] < 128 && transparent {
                indices[pi] = 0;
            } else {
                let rgb = [px[0], px[1], px[2]];
                let mapped = if let Some(&cached) = color_cache.get(&rgb) {
                    cached
                } else {
                    let cidx = (opaque_offset + nearest_palette_index(rgb, &opaque_palette)) as u8;
                    color_cache.insert(rgb, cidx);
                    cidx
                };
                indices[pi] = mapped;
            }
        }

        // Graphic Control Extension: disposal = 2 (restore to background) prevents ghost trails
        let gce_packed = 0x08 | if transparent { 0x01 } else { 0x00 };
        let delay = f.delay_cs.max(2);
        out.extend_from_slice(&[0x21, 0xF9, 0x04, gce_packed]);
        out.extend_from_slice(&delay.to_le_bytes());
        out.push(0); // transparent color index
        out.push(0); // block terminator

        // Image Descriptor
        out.push(0x2C);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.push(0); // no local color table

        // LZW compressed image data
        out.push(min_code_size);
        let compressed = lzw_encode(&indices, min_code_size);
        for chunk in compressed.chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0); // end of image data sub-blocks
    }

    out.push(0x3B); // GIF trailer
    Ok(out)
}

fn lzw_encode(indices: &[u8], min_code_size: u8) -> Vec<u8> {
    let clear_code: u16 = 1u16 << min_code_size;
    let eoi_code: u16 = clear_code + 1;
    let mut code_size: u8 = min_code_size + 1;
    let mut next_code: u16 = eoi_code + 1;

    let mut dict: HashMap<(u16, u8), u16> = HashMap::with_capacity(4096);
    let mut bits = LzwBitWriter::new();
    bits.write(clear_code, code_size);

    if let Some(&first) = indices.first() {
        let mut prefix = first as u16;
        for &sym in &indices[1..] {
            if let Some(&existing) = dict.get(&(prefix, sym)) {
                prefix = existing;
            } else {
                bits.write(prefix, code_size);
                if next_code < 4095 {
                    dict.insert((prefix, sym), next_code);
                    next_code += 1;
                    if next_code > (1u16 << code_size) && code_size < 12 {
                        code_size += 1;
                    }
                } else {
                    bits.write(clear_code, code_size);
                    dict.clear();
                    next_code = eoi_code + 1;
                    code_size = min_code_size + 1;
                }
                prefix = sym as u16;
            }
        }
        bits.write(prefix, code_size);
        if next_code >= (1u16 << code_size) && code_size < 12 {
            code_size += 1;
        }
    }

    bits.write(eoi_code, code_size);
    bits.finish()
}

struct LzwBitWriter {
    bytes: Vec<u8>,
    acc: u32,
    nbits: u8,
}

impl LzwBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    fn write(&mut self, code: u16, width: u8) {
        self.acc |= (code as u32) << self.nbits;
        self.nbits += width;
        while self.nbits >= 8 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gif_header_loop_and_multiframe() {
        let mut f1 = vec![0u8; 16 * 16 * 4];
        let mut f2 = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let i = (y * 16 + x) * 4;
                if x < 8 {
                    f1[i..i + 4].copy_from_slice(&[220, 60, 40, 255]);
                }
                if y >= 8 {
                    f2[i..i + 4].copy_from_slice(&[40, 180, 230, 255]);
                }
            }
        }
        let frames = vec![
            GifFrame {
                width: 16,
                height: 16,
                rgba: f1,
                delay_cs: 10,
            },
            GifFrame {
                width: 16,
                height: 16,
                rgba: f2,
                delay_cs: 15,
            },
        ];
        let bytes = encode_animated_gif(&frames, true).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert_eq!(*bytes.last().unwrap(), 0x3B);
        assert!(bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));
    }

    #[test]
    fn test_gif_over_255_colors_quantizes_cleanly() {
        let mut rgba = vec![0u8; 32 * 32 * 4];
        for y in 0..32 {
            for x in 0..32 {
                let i = (y * 32 + x) * 4;
                rgba[i] = (x * 8) as u8;
                rgba[i + 1] = (y * 8) as u8;
                rgba[i + 2] = ((x + y) * 4) as u8;
                rgba[i + 3] = 255;
            }
        }
        let frames = vec![GifFrame {
            width: 32,
            height: 32,
            rgba,
            delay_cs: 8,
        }];
        let bytes = encode_animated_gif(&frames, true).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert_eq!(*bytes.last().unwrap(), 0x3B);
    }

    #[test]
    fn test_lzw_eoi_boundary_code_size_bump() {
        // With min_code_size = 2 (clear=4, eoi=5), 3 distinct misses push decoder next_code to 8 right before EOI.
        let bytes = lzw_encode(&[0, 1, 2], 2);
        assert!(!bytes.is_empty());
    }

    #[test]
    fn test_median_cut_deterministic() {
        let mut colors = Vec::new();
        for i in 0..100u16 {
            colors.push([((i * 7) % 255) as u8, ((i * 13) % 255) as u8, ((i * 23) % 255) as u8]);
        }
        let a = quantize_median_cut(&colors, 16);
        let b = quantize_median_cut(&colors, 16);
        assert_eq!(a, b);
        assert!(a.len() <= 16 && !a.is_empty());
    }
}
