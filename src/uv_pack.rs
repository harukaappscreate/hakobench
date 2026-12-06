//! Automatic Box UV shelf-packer and RGBA8 texture atlas generator.

use crate::codec::{encode_png, quantize_rgb_pyxel, RgbaImage};
use crate::model::Texture;

/// Paint specification for a single cube face.
#[derive(Debug, Clone)]
pub struct FacePaint {
    pub width: u32,
    pub height: u32,
    pub fill: [u8; 4],
    pub pixels: Vec<(u32, u32, [u8; 4])>,
}

/// Packed rectangle in atlas pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Packs all face rectangles into the smallest power-of-two square atlas (with 1px padding)
/// and renders them into an RGBA8 texture.
pub fn pack_and_render_atlas(
    faces: &[FacePaint],
    preset_pyxel: bool,
) -> Result<(Texture, Vec<PackedRect>), String> {
    if faces.is_empty() {
        let pixels = vec![238, 238, 238, 255].repeat(16 * 16);
        let png_bytes = encode_png(16, 16, &pixels)?;
        return Ok((
            Texture {
                name: "atlas.png".to_string(),
                width: 16,
                height: 16,
                uv_width: 16.0,
                uv_height: 16.0,
                png_bytes,
                rgba: RgbaImage {
                    width: 16,
                    height: 16,
                    pixels,
                },
                linear_filter: false,
            },
            Vec::new(),
        ));
    }

    let mut order: Vec<usize> = (0..faces.len()).collect();
    order.sort_by(|&a, &b| {
        faces[b]
            .height
            .cmp(&faces[a].height)
            .then_with(|| faces[b].width.cmp(&faces[a].width))
            .then_with(|| a.cmp(&b))
    });

    let mut chosen_size: Option<(u32, Vec<PackedRect>)> = None;
    for &size in &[16u32, 32, 64, 128, 256, 512, 1024] {
        if let Some(rects) = try_shelf_pack(faces, &order, size) {
            chosen_size = Some((size, rects));
            break;
        }
    }

    let (size, rects) = chosen_size.ok_or_else(|| {
        "auto UV packing failed: faces exceed 1024x1024 atlas capacity".to_string()
    })?;

    let mut canvas = vec![0u8; (size as usize) * (size as usize) * 4];
    for (face, rect) in faces.iter().zip(rects.iter()) {
        let fill = maybe_quantize(face.fill, preset_pyxel);
        for dy in 0..rect.h {
            for dx in 0..rect.w {
                set_px(&mut canvas, size, rect.x + dx, rect.y + dy, fill);
            }
        }
        for &(px, py, col) in &face.pixels {
            if px < rect.w && py < rect.h {
                let qcol = maybe_quantize(col, preset_pyxel);
                set_px(&mut canvas, size, rect.x + px, rect.y + py, qcol);
            }
        }
    }

    let png_bytes = encode_png(size, size, &canvas)?;
    Ok((
        Texture {
            name: "atlas.png".to_string(),
            width: size,
            height: size,
            uv_width: size as f64,
            uv_height: size as f64,
            png_bytes,
            rgba: RgbaImage {
                width: size,
                height: size,
                pixels: canvas,
            },
            linear_filter: false,
        },
        rects,
    ))
}

fn try_shelf_pack(faces: &[FacePaint], order: &[usize], size: u32) -> Option<Vec<PackedRect>> {
    let mut rects = vec![
        PackedRect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        };
        faces.len()
    ];

    let mut cur_x: u32 = 1;
    let mut cur_y: u32 = 1;
    let mut row_h: u32 = 0;

    for &idx in order {
        let w = faces[idx].width.max(1);
        let h = faces[idx].height.max(1);
        if w + 2 > size || h + 2 > size {
            return None;
        }
        if cur_x + w + 1 > size {
            cur_x = 1;
            cur_y = cur_y.checked_add(row_h + 1)?;
            row_h = 0;
        }
        if cur_y + h + 1 > size {
            return None;
        }
        rects[idx] = PackedRect {
            x: cur_x,
            y: cur_y,
            w,
            h,
        };
        cur_x += w + 1;
        row_h = row_h.max(h);
    }
    Some(rects)
}

fn maybe_quantize(rgba: [u8; 4], preset_pyxel: bool) -> [u8; 4] {
    if !preset_pyxel || rgba[3] < 13 {
        return rgba;
    }
    let q = quantize_rgb_pyxel([rgba[0], rgba[1], rgba[2]]);
    [q[0], q[1], q[2], rgba[3]]
}

fn set_px(canvas: &mut [u8], stride: u32, x: u32, y: u32, col: [u8; 4]) {
    let idx = ((y * stride + x) * 4) as usize;
    canvas[idx..idx + 4].copy_from_slice(&col);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uv_pack_no_overlap_and_padding() {
        let mut faces = Vec::new();
        for i in 0..36 {
            let w = 2 + (i % 7) as u32;
            let h = 3 + ((i * 3) % 8) as u32;
            faces.push(FacePaint {
                width: w,
                height: h,
                fill: [100, 140, 200, 255],
                pixels: vec![(0, 0, [255, 255, 255, 255])],
            });
        }
        let (tex, rects) = pack_and_render_atlas(&faces, true).unwrap();
        assert!(tex.width.is_power_of_two());
        assert_eq!(tex.width, tex.height);
        assert_eq!(rects.len(), 36);

        // Verify 1px padding between any two rects (i.e., expanded by 1px on right/bottom still disjoint).
        for i in 0..rects.len() {
            let a = rects[i];
            assert!(a.x >= 1 && a.y >= 1);
            assert!(a.x + a.w < tex.width && a.y + a.h < tex.height);
            for b in &rects[i + 1..] {
                let overlap_x = a.x < b.x + b.w + 1 && b.x < a.x + a.w + 1;
                let overlap_y = a.y < b.y + b.h + 1 && b.y < a.y + a.h + 1;
                assert!(!(overlap_x && overlap_y), "rects overlap or lack 1px pad: {a:?} vs {b:?}");
            }
        }
    }
}
