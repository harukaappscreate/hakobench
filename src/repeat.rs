//! `repeat`: copies one part in a line, a grid, a circle, or scattered over an area.
//!
//! Every copy is the original placement moved by one rigid transform (a turn around the
//! vertical axis, then a shift). Parts that share the same `repeat` (same step, center,
//! seed, ...) get the same transforms, so a pole made of several parts stays in one piece.

use serde::{Deserialize, Serialize};

use crate::math::{euler_deg_zyx_to_quat, Quat, Vec3};

/// Most copies one `repeat` may make.
pub const MAX_REPEAT_COPIES: usize = 1000;

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct AiRepeat {
    /// Line: number of copies (including the original).
    pub count: Option<u32>,
    /// Line / grid: shift between neighboring copies.
    pub step: Option<[f64; 3]>,
    /// Grid: `[nx, nz]` or `[nx, ny, nz]` copies along X (and Y) and Z.
    pub grid: Option<Vec<u32>>,
    /// Circle: number of copies around `center` (turning around the vertical axis).
    pub circle: Option<u32>,
    pub center: Option<[f64; 3]>,
    /// Circle: total angle in degrees (default 360 = full ring; less makes an arc with both ends).
    pub arc: Option<f64>,
    /// Scatter: number of copies placed at random inside `area`.
    pub scatter: Option<u32>,
    /// Scatter: `[[x0, z0], [x1, z1]]`.
    pub area: Option<[[f64; 2]; 2]>,
    pub seed: Option<u64>,
    /// Scatter: minimum distance between copies (XZ).
    pub min_gap: Option<f64>,
    /// Scatter: turn each copy by a random angle around the vertical axis.
    pub random_turn: Option<bool>,
    /// Scatter: the point of the original that is moved onto each random spot (default [0,0,0]).
    pub origin: Option<[f64; 3]>,
}

/// One copy: rotate by `turn_deg` around the vertical axis through `about`, then shift by `shift`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepeatXform {
    pub turn_deg: f64,
    pub about: [f64; 3],
    pub shift: [f64; 3],
}

impl RepeatXform {
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let (s, c) = self.turn_deg.to_radians().sin_cos();
        let dx = p[0] - self.about[0];
        let dz = p[2] - self.about[2];
        // Same handedness as the rest of hakobench: a positive Y turn is quat about +Y.
        let rx = c * dx + s * dz;
        let rz = -s * dx + c * dz;
        [
            self.about[0] + rx + self.shift[0],
            p[1] + self.shift[1],
            self.about[2] + rz + self.shift[2],
        ]
    }

    /// Composes the turn with a part's own `rot` (degrees, intrinsic ZYX).
    pub fn turn_rot(&self, rot: [f64; 3]) -> [f64; 3] {
        if self.turn_deg == 0.0 {
            return rot;
        }
        if rot[0] == 0.0 && rot[2] == 0.0 {
            return [0.0, wrap_deg(rot[1] + self.turn_deg), 0.0];
        }
        let q_turn = euler_deg_zyx_to_quat(0.0, self.turn_deg, 0.0);
        let q = q_turn.mul(euler_deg_zyx_to_quat(rot[0], rot[1], rot[2])).normalize();
        quat_to_euler_deg_zyx(q)
    }
}

fn wrap_deg(a: f64) -> f64 {
    let mut a = a % 360.0;
    if a > 180.0 {
        a -= 360.0;
    } else if a <= -180.0 {
        a += 360.0;
    }
    a
}

/// Inverse of `euler_deg_zyx_to_quat` (`q = qz * qy * qx`).
pub fn quat_to_euler_deg_zyx(q: Quat) -> [f64; 3] {
    let (x, y, z, w) = (q.x, q.y, q.z, q.w);
    let rx = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let ry = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let rz = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

/// Small deterministic generator (SplitMix64) so a seed always gives the same scatter.
struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Result of planning a repeat: the transforms, plus a note when fewer copies fit than asked.
pub struct RepeatPlan {
    pub xforms: Vec<RepeatXform>,
    pub short_note: Option<String>,
}

pub fn plan_repeat(part_name: &str, r: &AiRepeat) -> Result<RepeatPlan, String> {
    let modes = [r.count.is_some(), r.grid.is_some(), r.circle.is_some(), r.scatter.is_some()]
        .iter()
        .filter(|m| **m)
        .count();
    if modes != 1 {
        return Err(format!(
            "part '{part_name}' repeat needs exactly one of 'count' (line), 'grid', 'circle' or 'scatter'"
        ));
    }
    let too_many = |n: usize| -> Result<(), String> {
        if n == 0 {
            return Err(format!("part '{part_name}' repeat makes 0 copies"));
        }
        if n > MAX_REPEAT_COPIES {
            return Err(format!(
                "part '{part_name}' repeat makes {n} copies (max {MAX_REPEAT_COPIES}); split it into several parts"
            ));
        }
        Ok(())
    };
    let no_turn = |shift: [f64; 3]| RepeatXform {
        turn_deg: 0.0,
        about: [0.0; 3],
        shift,
    };

    if let Some(n) = r.count {
        let step = r
            .step
            .ok_or_else(|| format!("part '{part_name}' repeat 'count' needs 'step': [dx, dy, dz]"))?;
        too_many(n as usize)?;
        let xforms = (0..n)
            .map(|k| {
                let k = k as f64;
                no_turn([step[0] * k, step[1] * k, step[2] * k])
            })
            .collect();
        return Ok(RepeatPlan {
            xforms,
            short_note: None,
        });
    }

    if let Some(ref g) = r.grid {
        let step = r
            .step
            .ok_or_else(|| format!("part '{part_name}' repeat 'grid' needs 'step': [dx, dy, dz]"))?;
        let (nx, ny, nz) = match g.as_slice() {
            [nx, nz] => (*nx, 1, *nz),
            [nx, ny, nz] => (*nx, *ny, *nz),
            _ => {
                return Err(format!(
                    "part '{part_name}' repeat 'grid' must be [nx, nz] or [nx, ny, nz]"
                ))
            }
        };
        too_many(nx as usize * ny as usize * nz as usize)?;
        let mut xforms = Vec::new();
        for iy in 0..ny {
            for iz in 0..nz {
                for ix in 0..nx {
                    xforms.push(no_turn([
                        step[0] * ix as f64,
                        step[1] * iy as f64,
                        step[2] * iz as f64,
                    ]));
                }
            }
        }
        return Ok(RepeatPlan {
            xforms,
            short_note: None,
        });
    }

    if let Some(n) = r.circle {
        too_many(n as usize)?;
        let arc = r.arc.unwrap_or(360.0);
        if !(arc.is_finite() && arc > 0.0 && arc <= 360.0) {
            return Err(format!("part '{part_name}' repeat 'arc' must be in (0, 360] degrees"));
        }
        let center = r.center.unwrap_or([0.0; 3]);
        let step_deg = if (arc - 360.0).abs() < 1e-9 || n <= 1 {
            arc / n as f64
        } else {
            arc / (n - 1) as f64
        };
        let xforms = (0..n)
            .map(|k| RepeatXform {
                turn_deg: step_deg * k as f64,
                about: center,
                shift: [0.0; 3],
            })
            .collect();
        return Ok(RepeatPlan {
            xforms,
            short_note: None,
        });
    }

    let n = r.scatter.unwrap_or(0) as usize;
    too_many(n)?;
    let [[ax0, az0], [ax1, az1]] = r.area.ok_or_else(|| {
        format!("part '{part_name}' repeat 'scatter' needs 'area': [[x0, z0], [x1, z1]]")
    })?;
    let (x0, x1) = (ax0.min(ax1), ax0.max(ax1));
    let (z0, z1) = (az0.min(az1), az0.max(az1));
    let gap = r.min_gap.unwrap_or(0.0).max(0.0);
    let origin = r.origin.unwrap_or([0.0; 3]);
    let mut rng = SplitMix(r.seed.unwrap_or(1));
    let mut spots: Vec<[f64; 2]> = Vec::with_capacity(n);
    let mut xforms = Vec::with_capacity(n);
    let mut attempts = 0usize;
    while spots.len() < n && attempts < n * 200 {
        attempts += 1;
        let x = x0 + (x1 - x0) * rng.next_f64();
        let z = z0 + (z1 - z0) * rng.next_f64();
        let turn = if r.random_turn.unwrap_or(false) {
            360.0 * rng.next_f64()
        } else {
            0.0
        };
        if gap > 0.0
            && spots
                .iter()
                .any(|s| (s[0] - x).powi(2) + (s[1] - z).powi(2) < gap * gap)
        {
            continue;
        }
        spots.push([x, z]);
        xforms.push(RepeatXform {
            turn_deg: turn,
            about: origin,
            shift: [x - origin[0], 0.0, z - origin[2]],
        });
    }
    let short_note = (spots.len() < n).then(|| {
        format!(
            "repeat 'scatter' on '{part_name}' placed {} of {n} copies; 'min_gap' {gap} is too large for the area",
            spots.len()
        )
    });
    Ok(RepeatPlan { xforms, short_note })
}

/// Rotates a direction the same way `RepeatXform::apply` turns points (used by tests).
#[allow(dead_code)]
pub fn turn_dir(turn_deg: f64, d: Vec3) -> Vec3 {
    let (s, c) = turn_deg.to_radians().sin_cos();
    Vec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_turn_matches_quaternion_rotation() {
        // Turning a point with RepeatXform must agree with rotating it by the rot-y quaternion.
        let x = RepeatXform {
            turn_deg: 30.0,
            about: [0.0; 3],
            shift: [0.0; 3],
        };
        let p = x.apply([10.0, 2.0, 0.0]);
        let q = euler_deg_zyx_to_quat(0.0, 30.0, 0.0);
        let m = crate::math::Mat4::from_trs(Vec3::ZERO, q, Vec3::new(1.0, 1.0, 1.0));
        let r = m.transform_point(Vec3::new(10.0, 2.0, 0.0));
        assert!((p[0] - r.x).abs() < 1e-9 && (p[2] - r.z).abs() < 1e-9, "{p:?} vs {r:?}");
    }

    #[test]
    fn test_euler_roundtrip() {
        for rot in [[10.0, 20.0, 30.0], [-45.0, 80.0, 5.0], [0.0, 0.0, 90.0]] {
            let q = euler_deg_zyx_to_quat(rot[0], rot[1], rot[2]);
            let back = quat_to_euler_deg_zyx(q);
            for i in 0..3 {
                assert!((back[i] - rot[i]).abs() < 1e-6, "{rot:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn test_scatter_is_deterministic_and_respects_gap() {
        let r = AiRepeat {
            scatter: Some(20),
            area: Some([[0.0, 0.0], [100.0, 100.0]]),
            seed: Some(7),
            min_gap: Some(8.0),
            ..Default::default()
        };
        let a = plan_repeat("p", &r).unwrap();
        let b = plan_repeat("p", &r).unwrap();
        assert_eq!(a.xforms, b.xforms);
        assert_eq!(a.xforms.len(), 20);
        for (i, x) in a.xforms.iter().enumerate() {
            for y in &a.xforms[i + 1..] {
                let d = ((x.shift[0] - y.shift[0]).powi(2) + (x.shift[2] - y.shift[2]).powi(2)).sqrt();
                assert!(d >= 8.0);
            }
        }
        let crowded = AiRepeat {
            min_gap: Some(60.0),
            ..r
        };
        assert!(plan_repeat("p", &crowded).unwrap().short_note.is_some());
    }
}
