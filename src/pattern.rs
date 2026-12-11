//! `pattern`: brick / tile / plank / stripe / noise textures for plain cube faces,
//! written in JSON (no image files). Deterministic: the same seed gives the same pixels.

use serde_json::Value;

use crate::uv_pack::FacePaint;

/// Largest pattern face, in pixels per side.
const MAX_PATTERN_PX: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Brick,
    Tile,
    Plank,
    Stripe,
    Noise,
}

#[derive(Debug, Clone)]
pub struct PatternSpec {
    kind: Kind,
    colors: Vec<[u8; 4]>,
    cell: [f64; 2],
    pub res: u32,
    seed: u64,
    horizontal: bool,
    amount: f64,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash3(seed: u64, a: u64, b: u64) -> u64 {
    mix(mix(mix(seed) ^ a.wrapping_mul(0x1000_0000_01B3)) ^ b)
}

/// Reads a pattern object. `resolve` turns a palette key or `#rrggbb` into a color.
pub fn parse_pattern(
    owner: &str,
    v: &Value,
    resolve: &dyn Fn(&str) -> Result<[u8; 4], String>,
) -> Result<PatternSpec, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| format!("'{owner}' pattern must be an object like {{\"type\": \"brick\", \"colors\": [..]}}"))?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "type" | "colors" | "cell" | "res" | "seed" | "dir" | "amount") {
            return Err(format!(
                "'{owner}' pattern has unknown key '{key}' (expected type, colors, cell, res, seed, dir, amount)"
            ));
        }
    }
    let kind = match obj.get("type").and_then(|t| t.as_str()) {
        Some("brick") => Kind::Brick,
        Some("tile") => Kind::Tile,
        Some("plank") => Kind::Plank,
        Some("stripe") => Kind::Stripe,
        Some("noise") => Kind::Noise,
        other => {
            return Err(format!(
                "'{owner}' pattern type {:?} is unknown (expected brick|tile|plank|stripe|noise)",
                other.unwrap_or("(missing)")
            ))
        }
    };
    let colors: Vec<[u8; 4]> = obj
        .get("colors")
        .and_then(|c| c.as_array())
        .ok_or_else(|| format!("'{owner}' pattern needs 'colors': [..]"))?
        .iter()
        .map(|c| {
            c.as_str()
                .ok_or_else(|| format!("'{owner}' pattern colors must be strings"))
                .and_then(resolve)
        })
        .collect::<Result<_, _>>()?;
    if colors.len() < 2 {
        return Err(format!(
            "'{owner}' pattern needs at least 2 colors ({})",
            match kind {
                Kind::Brick => "mortar, brick...",
                Kind::Tile => "grout, tile...",
                Kind::Plank => "seam, wood...",
                Kind::Stripe => "stripe colors in order",
                Kind::Noise => "base, speckles...",
            }
        ));
    }
    let default_cell = match kind {
        Kind::Brick => [4.0, 2.0],
        Kind::Tile => [4.0, 4.0],
        Kind::Plank => [16.0, 2.0],
        Kind::Stripe => [2.0, 2.0],
        Kind::Noise => [1.0, 1.0],
    };
    let cell = match obj.get("cell") {
        None => default_cell,
        Some(c) => {
            let arr: Vec<f64> = c
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            match arr.as_slice() {
                [w] => [*w, *w],
                [w, h] => [*w, *h],
                _ => return Err(format!("'{owner}' pattern 'cell' must be [w] or [w, h] in units")),
            }
        }
    };
    if !(cell[0] > 0.0 && cell[1] > 0.0 && cell[0].is_finite() && cell[1].is_finite()) {
        return Err(format!("'{owner}' pattern 'cell' must be positive"));
    }
    let res = obj.get("res").map(|r| r.as_u64().unwrap_or(0)).unwrap_or(2);
    if !(1..=8).contains(&res) {
        return Err(format!("'{owner}' pattern 'res' must be 1..8 pixels per unit"));
    }
    let horizontal = match obj.get("dir").and_then(|d| d.as_str()) {
        None | Some("vertical") => false,
        Some("horizontal") => true,
        Some(other) => {
            return Err(format!(
                "'{owner}' pattern dir '{other}' is unknown (expected vertical|horizontal)"
            ))
        }
    };
    let amount = obj.get("amount").and_then(|a| a.as_f64()).unwrap_or(0.3);
    if !(0.0..=1.0).contains(&amount) {
        return Err(format!("'{owner}' pattern 'amount' must be 0..1"));
    }
    Ok(PatternSpec {
        kind,
        colors,
        cell,
        res: res as u32,
        seed: obj.get("seed").and_then(|s| s.as_u64()).unwrap_or(1),
        horizontal,
        amount,
    })
}

/// Paints the pattern on a face that is `w_units` x `h_units` big. `salt` varies the
/// random choices per face.
pub fn render_pattern(
    owner: &str,
    spec: &PatternSpec,
    w_units: u32,
    h_units: u32,
    salt: u64,
) -> Result<FacePaint, String> {
    let w = w_units.max(1) * spec.res;
    let h = h_units.max(1) * spec.res;
    if w > MAX_PATTERN_PX || h > MAX_PATTERN_PX {
        return Err(format!(
            "'{owner}' pattern face would be {w}x{h} px (max {MAX_PATTERN_PX}); lower 'res' or split the part"
        ));
    }
    let px = |units: f64| ((units * spec.res as f64).round() as u32).max(2);
    let (cw, ch) = (px(spec.cell[0]), px(spec.cell[1]));
    let seed = spec.seed ^ salt.wrapping_mul(0x5851_F42D_4C95_7F2D);
    let lines = spec.colors[0];
    let fills = &spec.colors[1..];
    let pick = |a: u64, b: u64| fills[(hash3(seed, a, b) % fills.len() as u64) as usize];

    let fill = match spec.kind {
        Kind::Brick | Kind::Tile | Kind::Plank => spec.colors[1],
        Kind::Stripe | Kind::Noise => spec.colors[0],
    };
    let mut pixels = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let c = match spec.kind {
                Kind::Brick => {
                    let row = y / ch;
                    let xo = x + (row % 2) * (cw / 2);
                    if y % ch == ch - 1 || xo % cw == cw - 1 {
                        lines
                    } else {
                        pick(row as u64, (xo / cw) as u64)
                    }
                }
                Kind::Tile => {
                    let (col, row) = (x / cw, y / ch);
                    if x % cw == cw - 1 || y % ch == ch - 1 {
                        lines
                    } else {
                        fills[((col + row) as usize) % fills.len()]
                    }
                }
                Kind::Plank => {
                    let row = y / ch;
                    let xo = x + (hash3(seed, 0xB0A2D, row as u64) % cw as u64) as u32;
                    if y % ch == ch - 1 || xo % cw == cw - 1 {
                        lines
                    } else {
                        pick(row as u64, (xo / cw) as u64)
                    }
                }
                Kind::Stripe => {
                    let t = if spec.horizontal { y } else { x };
                    spec.colors[((t / cw) as usize) % spec.colors.len()]
                }
                Kind::Noise => {
                    let r = hash3(seed, x as u64, y as u64);
                    let u = (r >> 11) as f64 / (1u64 << 53) as f64;
                    if u < spec.amount {
                        spec.colors[1 + (r % (spec.colors.len() as u64 - 1)) as usize]
                    } else {
                        spec.colors[0]
                    }
                }
            };
            if c != fill {
                pixels.push((x, y, c));
            }
        }
    }
    Ok(FacePaint {
        width: w,
        height: h,
        fill,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hex(s: &str) -> Result<[u8; 4], String> {
        let v = u32::from_str_radix(s.trim_start_matches('#'), 16).map_err(|e| e.to_string())?;
        Ok([(v >> 16) as u8, (v >> 8) as u8, v as u8, 255])
    }

    fn color_at(f: &FacePaint, x: u32, y: u32) -> [u8; 4] {
        f.pixels
            .iter()
            .find(|p| p.0 == x && p.1 == y)
            .map(|p| p.2)
            .unwrap_or(f.fill)
    }

    #[test]
    fn test_brick_rows_are_offset_and_mortar_lines_exist() {
        let spec = parse_pattern(
            "wall",
            &json!({"type": "brick", "colors": ["#dddddd", "#aa4433"], "cell": [4, 2], "res": 2}),
            &hex,
        )
        .unwrap();
        let f = render_pattern("wall", &spec, 16, 8, 0).unwrap();
        assert_eq!((f.width, f.height), (32, 16));
        let mortar = [0xdd, 0xdd, 0xdd, 255];
        assert_eq!(color_at(&f, 0, 3), mortar, "bottom of first row is mortar");
        assert_eq!(color_at(&f, 7, 0), mortar, "vertical joint in row 0");
        assert_ne!(color_at(&f, 7, 4), mortar, "row 1 is shifted by half a brick");
        assert_eq!(color_at(&f, 3, 4), mortar);
    }

    #[test]
    fn test_patterns_are_deterministic_and_validated() {
        for t in ["brick", "tile", "plank", "stripe", "noise"] {
            let spec = parse_pattern(
                "p",
                &json!({"type": t, "colors": ["#111111", "#eeeeee", "#888888"], "seed": 9}),
                &hex,
            )
            .unwrap();
            let a = render_pattern("p", &spec, 10, 6, 3).unwrap();
            let b = render_pattern("p", &spec, 10, 6, 3).unwrap();
            assert_eq!(a.pixels, b.pixels, "{t}");
            assert!(!a.pixels.is_empty(), "{t} draws something");
        }
        let err = |v: serde_json::Value| parse_pattern("p", &v, &hex).unwrap_err();
        assert!(err(json!({"type": "marble", "colors": ["#000000", "#ffffff"]})).contains("unknown"));
        assert!(err(json!({"type": "brick", "colors": ["#000000"]})).contains("at least 2"));
        assert!(err(json!({"type": "brick", "colors": ["#000000", "#ffffff"], "res": 9})).contains("1..8"));
        assert!(err(json!({"type": "brick", "colors": ["#000000", "#ffffff"], "size": 3})).contains("unknown key"));
        let spec = parse_pattern("p", &json!({"type": "noise", "colors": ["#000000", "#ffffff"], "res": 8}), &hex).unwrap();
        assert!(render_pattern("p", &spec, 400, 4, 0).unwrap_err().contains("max 2048"));
    }
}
