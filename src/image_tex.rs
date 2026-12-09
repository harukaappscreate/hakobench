//! Image files painted onto plain-cube faces (`"image": "sign.png"` or `{ "file", "rect" }`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::Value;

use crate::codec::{decode_image_file, quantize_rgb_pyxel, RgbaImage};
use crate::uv_pack::FacePaint;

/// By default the longer side of an image face is scaled down to at most this many pixels.
pub const IMAGE_MAX_PX: u32 = 256;
/// Range allowed for `"max_px"` (per image).
pub const IMAGE_MAX_PX_RANGE: (u32, u32) = (16, 1024);

/// Where image paths are looked up (the JSON file's folder) and images already read.
pub struct ImageCtx {
    base: PathBuf,
    cache: RefCell<HashMap<PathBuf, Rc<RgbaImage>>>,
}

impl ImageCtx {
    pub fn new(base: Option<&Path>) -> Self {
        let base = match base {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        Self {
            base,
            cache: RefCell::new(HashMap::new()),
        }
    }

    fn load(&self, owner: &str, file: &str) -> Result<Rc<RgbaImage>, String> {
        let path = if Path::new(file).is_absolute() {
            PathBuf::from(file)
        } else {
            self.base.join(file)
        };
        if let Some(img) = self.cache.borrow().get(&path) {
            return Ok(img.clone());
        }
        if !path.is_file() {
            return Err(format!(
                "'{owner}' image '{file}' was not found at '{}' (image paths are relative to the JSON file's folder)",
                path.display()
            ));
        }
        let img = decode_image_file(&path.to_string_lossy())
            .map_err(|e| format!("'{owner}' image '{file}' could not be read: {e} (use PNG or JPEG)"))?;
        if img.width == 0 || img.height == 0 {
            return Err(format!("'{owner}' image '{file}' is empty"));
        }
        let img = Rc::new(img);
        self.cache.borrow_mut().insert(path, img.clone());
        Ok(img)
    }
}

/// Reads an `image` value and returns the face paint: the picked rectangle of the image,
/// scaled down so the longer side is at most `max_px` (default `IMAGE_MAX_PX`), drawn over `fill`
/// (transparent pixels show `fill`).
pub fn image_paint(
    owner: &str,
    v: &Value,
    fill: [u8; 4],
    preset_pyxel: bool,
    ctx: &ImageCtx,
) -> Result<FacePaint, String> {
    let (file, rect, max_px) = match v {
        Value::String(s) => (s.as_str(), None, IMAGE_MAX_PX),
        Value::Object(obj) => {
            for key in obj.keys() {
                if key != "file" && key != "rect" && key != "max_px" {
                    return Err(format!(
                        "'{owner}' image has unknown key '{key}' (expected file, rect, max_px)"
                    ));
                }
            }
            let file = obj.get("file").and_then(|f| f.as_str()).ok_or_else(|| {
                format!("'{owner}' image needs \"file\": \"name.png\"")
            })?;
            let rect = match obj.get("rect") {
                None => None,
                Some(r) => {
                    let arr = r.as_array().filter(|a| a.len() == 4).ok_or_else(|| {
                        format!("'{owner}' image rect must be [x, y, w, h] in image pixels")
                    })?;
                    let mut out = [0u32; 4];
                    for (i, n) in arr.iter().enumerate() {
                        out[i] = n.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
                            format!("'{owner}' image rect must be [x, y, w, h] with whole numbers >= 0")
                        })?;
                    }
                    Some(out)
                }
            };
            let max_px = match obj.get("max_px") {
                None => IMAGE_MAX_PX,
                Some(m) => {
                    let (lo, hi) = IMAGE_MAX_PX_RANGE;
                    m.as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .filter(|n| (lo..=hi).contains(n))
                        .ok_or_else(|| {
                            format!("'{owner}' image max_px must be a whole number from {lo} to {hi} (default {IMAGE_MAX_PX})")
                        })?
                }
            };
            (file, rect, max_px)
        }
        _ => {
            return Err(format!(
                "'{owner}' image must be a file name or {{ \"file\": ..., \"rect\": [x, y, w, h] }}"
            ))
        }
    };
    if file.trim().is_empty() {
        return Err(format!("'{owner}' image file name is empty"));
    }

    let img = ctx.load(owner, file)?;
    let [rx, ry, rw, rh] = rect.unwrap_or([0, 0, img.width, img.height]);
    if rw == 0 || rh == 0 || rx.saturating_add(rw) > img.width || ry.saturating_add(rh) > img.height {
        return Err(format!(
            "'{owner}' image rect [{rx}, {ry}, {rw}, {rh}] is outside '{file}' ({}x{} px)",
            img.width, img.height
        ));
    }

    let scale = (max_px as f64 / rw.max(rh) as f64).min(1.0);
    let tw = ((rw as f64 * scale).round() as u32).max(1);
    let th = ((rh as f64 * scale).round() as u32).max(1);

    let mut pixels = Vec::with_capacity((tw * th) as usize);
    for ty in 0..th {
        let sy0 = ry + (ty as u64 * rh as u64 / th as u64) as u32;
        let sy1 = (ry + ((ty as u64 + 1) * rh as u64 / th as u64) as u32).max(sy0 + 1);
        for tx in 0..tw {
            let sx0 = rx + (tx as u64 * rw as u64 / tw as u64) as u32;
            let sx1 = (rx + ((tx as u64 + 1) * rw as u64 / tw as u64) as u32).max(sx0 + 1);
            // Box filter with premultiplied alpha.
            let mut acc = [0.0f64; 4];
            let mut n = 0.0;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = ((sy * img.width + sx) * 4) as usize;
                    let a = img.pixels[i + 3] as f64 / 255.0;
                    acc[0] += img.pixels[i] as f64 * a;
                    acc[1] += img.pixels[i + 1] as f64 * a;
                    acc[2] += img.pixels[i + 2] as f64 * a;
                    acc[3] += a;
                    n += 1.0;
                }
            }
            let a = acc[3] / n;
            // Draw over the face's fill color.
            let fa = fill[3] as f64 / 255.0;
            let mut c = [0u8; 4];
            for k in 0..3 {
                let v = acc[k] / n + fill[k] as f64 * (1.0 - a);
                c[k] = v.round().clamp(0.0, 255.0) as u8;
            }
            c[3] = ((a + fa * (1.0 - a)) * 255.0).round().clamp(0.0, 255.0) as u8;
            if preset_pyxel {
                let q = quantize_rgb_pyxel([c[0], c[1], c[2]]);
                c = [q[0], q[1], q[2], c[3]];
            }
            pixels.push((tx, ty, c));
        }
    }

    Ok(FacePaint {
        width: tw,
        height: th,
        fill,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::encode_png;
    use serde_json::json;

    fn write_png(dir: &Path, name: &str, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) {
        let mut buf = Vec::new();
        for y in 0..h {
            for x in 0..w {
                buf.extend_from_slice(&f(x, y));
            }
        }
        std::fs::write(dir.join(name), encode_png(w, h, &buf).unwrap()).unwrap();
    }

    #[test]
    fn test_image_paint_rect_scale_and_errors() {
        let dir = std::env::temp_dir().join(format!("hb_img_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Left half red, right half transparent.
        write_png(&dir, "a.png", 8, 4, |x, _| if x < 4 { [255, 0, 0, 255] } else { [0, 0, 0, 0] });
        write_png(&dir, "big.png", 1000, 500, |_, _| [0, 0, 255, 255]);
        let ctx = ImageCtx::new(Some(&dir));
        let fill = [0, 255, 0, 255];

        let p = image_paint("s.south", &json!("a.png"), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (8, 4));
        assert_eq!(p.pixels[0].2, [255, 0, 0, 255]);
        assert_eq!(p.pixels[7].2, [0, 255, 0, 255], "transparent pixels show fill");

        let p = image_paint("s.south", &json!({"file": "a.png", "rect": [4, 0, 4, 4]}), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (4, 4));
        assert!(p.pixels.iter().all(|&(_, _, c)| c == [0, 255, 0, 255]));

        let p = image_paint("s.south", &json!("big.png"), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (IMAGE_MAX_PX, IMAGE_MAX_PX / 2));
        let p = image_paint("s.south", &json!({"file": "big.png", "max_px": 1024}), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (1000, 500), "smaller than max_px: kept as is");
        let p = image_paint("s.south", &json!({"file": "big.png", "max_px": 512}), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (512, 256));
        let p = image_paint("s.south", &json!({"file": "a.png", "max_px": 16}), fill, false, &ctx).unwrap();
        assert_eq!((p.width, p.height), (8, 4), "never scaled up");
        for bad in [json!(2048), json!(8), json!(300.5), json!("512")] {
            let e = image_paint("s.south", &json!({"file": "big.png", "max_px": bad}), fill, false, &ctx).unwrap_err();
            assert!(e.contains("from 16 to 1024"), "{e}");
        }

        let e = image_paint("s.south", &json!("missing.png"), fill, false, &ctx).unwrap_err();
        assert!(e.contains("not found") && e.contains("relative to the JSON"), "{e}");
        let e = image_paint("s.south", &json!({"file": "a.png", "rect": [6, 0, 4, 4]}), fill, false, &ctx).unwrap_err();
        assert!(e.contains("8x4 px"), "{e}");
        let e = image_paint("s.south", &json!({"file": "a.png", "uv": [0, 0, 1, 1]}), fill, false, &ctx).unwrap_err();
        assert!(e.contains("unknown key 'uv'"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
