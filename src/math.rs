//! 3D math primitives (`f64` precision for export, with helpers for quaternions, matrices, and splines).

/// 3D vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub const fn from_array(a: [f64; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-12 {
            self.scale(1.0 / len)
        } else {
            Self::ZERO
        }
    }
}

/// Unit quaternion `[x, y, z, w]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    pub fn mul(self, b: Self) -> Self {
        Self {
            x: self.w * b.x + self.x * b.w + self.y * b.z - self.z * b.y,
            y: self.w * b.y - self.x * b.z + self.y * b.w + self.z * b.x,
            z: self.w * b.z + self.x * b.y - self.y * b.x + self.z * b.w,
            w: self.w * b.w - self.x * b.x - self.y * b.y - self.z * b.z,
        }
    }

    pub fn dot(self, b: Self) -> f64 {
        self.x * b.x + self.y * b.y + self.z * b.z + self.w * b.w
    }

    pub fn negate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }

    pub fn normalize(self) -> Self {
        let len = self.dot(self).sqrt();
        if len > 1e-12 {
            Self::new(self.x / len, self.y / len, self.z / len, self.w / len)
        } else {
            Self::IDENTITY
        }
    }
}

/// Converts intrinsic ZYX Euler angles in degrees (`q = qz(rz) * qy(ry) * qx(rx)`) to a unit quaternion.
pub fn euler_deg_zyx_to_quat(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Quat {
    let hx = rx_deg.to_radians() * 0.5;
    let hy = ry_deg.to_radians() * 0.5;
    let hz = rz_deg.to_radians() * 0.5;
    let qx = Quat::new(hx.sin(), 0.0, 0.0, hx.cos());
    let qy = Quat::new(0.0, hy.sin(), 0.0, hy.cos());
    let qz = Quat::new(0.0, 0.0, hz.sin(), hz.cos());
    qz.mul(qy).mul(qx).normalize()
}

/// 4x4 column-major matrix (`m[col * 4 + row]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub m: [f64; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };

    pub fn from_trs(t: Vec3, q: Quat, s: Vec3) -> Self {
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Self {
            m: [
                (1.0 - (yy + zz)) * s.x,
                (xy + wz) * s.x,
                (xz - wy) * s.x,
                0.0,
                (xy - wz) * s.y,
                (1.0 - (xx + zz)) * s.y,
                (yz + wx) * s.y,
                0.0,
                (xz + wy) * s.z,
                (yz - wx) * s.z,
                (1.0 - (xx + yy)) * s.z,
                0.0,
                t.x,
                t.y,
                t.z,
                1.0,
            ],
        }
    }

    pub fn mul(self, b: Self) -> Self {
        let mut out = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                out[col * 4 + row] = self.m[row] * b.m[col * 4]
                    + self.m[4 + row] * b.m[col * 4 + 1]
                    + self.m[8 + row] * b.m[col * 4 + 2]
                    + self.m[12 + row] * b.m[col * 4 + 3];
            }
        }
        Self { m: out }
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12],
            self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13],
            self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14],
        )
    }

    pub fn transform_dir(self, d: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * d.x + self.m[4] * d.y + self.m[8] * d.z,
            self.m[1] * d.x + self.m[5] * d.y + self.m[9] * d.z,
            self.m[2] * d.x + self.m[6] * d.y + self.m[10] * d.z,
        )
    }

    /// Right-handed camera basis looking from `eye` toward `target` (camera forward is `-Z`).
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize(); // view forward
        let s = f.cross(up).normalize(); // right
        let u = s.cross(f); // camera up
        Self {
            m: [
                s.x,
                u.x,
                -f.x,
                0.0,
                s.y,
                u.y,
                -f.y,
                0.0,
                s.z,
                u.z,
                -f.z,
                0.0,
                -s.dot(eye),
                -u.dot(eye),
                f.dot(eye),
                1.0,
            ],
        }
    }
}

/// Evaluates uniform Catmull-Rom spline segment between `p1` (`u=0`) and `p2` (`u=1`).
pub fn catmull_rom_uniform(p0: f64, p1: f64, p2: f64, p3: f64, u: f64) -> f64 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euler_zyx() {
        let q = euler_deg_zyx_to_quat(0.0, 0.0, 10.0);
        assert!((q.z - 5.0_f64.to_radians().sin()).abs() < 1e-12);
        assert!((q.w - 5.0_f64.to_radians().cos()).abs() < 1e-12);

        // Composition check: q_rest([0,0,10]) * q_anim([0,32.5,0])
        let q_rest = euler_deg_zyx_to_quat(0.0, 0.0, 10.0);
        let q_anim = euler_deg_zyx_to_quat(0.0, 32.5, 0.0);
        let q_tot = q_rest.mul(q_anim);
        assert!((q_tot.x - (-0.024389)).abs() < 1e-5);
        assert!((q_tot.y - 0.278764).abs() < 1e-5);
        assert!((q_tot.z - 0.083674).abs() < 1e-5);
        assert!((q_tot.w - 0.956397).abs() < 1e-5);
    }

    #[test]
    fn test_catmull_rom() {
        let u = 1.0 / 24.0;
        let val = catmull_rom_uniform(1.1, 1.0, 1.1, 1.0, u);
        assert!((val - 1.000506).abs() < 1e-6);
    }
}
