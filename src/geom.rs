//! Procedural low-poly geometry generators (in Blockbench units) with flat/smooth normals and X-mirroring.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use crate::math::{catmull_rom_uniform, Vec3};

/// Raw indexed triangle mesh in Blockbench units (`16 units = 1.0 m`).
#[derive(Debug, Clone)]
pub struct RawMesh {
    pub verts: Vec<[f64; 3]>,
    pub tris: Vec<[u32; 3]>,
}

impl RawMesh {
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        if self.verts.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for v in &self.verts {
            for k in 0..3 {
                mn[k] = mn[k].min(v[k]);
                mx[k] = mx[k].max(v[k]);
            }
        }
        (mn, mx)
    }

    pub fn translate(&mut self, delta: [f64; 3]) {
        for v in &mut self.verts {
            v[0] += delta[0];
            v[1] += delta[1];
            v[2] += delta[2];
        }
    }

    /// Scales vertices non-uniformly around the mesh AABB center (requires positive factors).
    pub fn scale_centered(&mut self, s: [f64; 3]) {
        let (mn, mx) = self.bounds();
        let c = [
            (mn[0] + mx[0]) * 0.5,
            (mn[1] + mx[1]) * 0.5,
            (mn[2] + mx[2]) * 0.5,
        ];
        for v in &mut self.verts {
            v[0] = c[0] + (v[0] - c[0]) * s[0];
            v[1] = c[1] + (v[1] - c[1]) * s[1];
            v[2] = c[2] + (v[2] - c[2]) * s[2];
        }
    }
}

/// Converts a `RawMesh` (in Blockbench units) into local-meter `(positions, normals, indices)`
/// relative to `origin`, with either flat faceted normals or area-weighted smooth normals.
pub fn finalize_mesh(
    raw: &RawMesh,
    origin: [f64; 3],
    smooth: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    if !smooth {
        let mut pos = Vec::with_capacity(raw.tris.len() * 3);
        let mut nrm = Vec::with_capacity(raw.tris.len() * 3);
        let mut idx = Vec::with_capacity(raw.tris.len() * 3);

        for &[a, b, c] in &raw.tris {
            let va = Vec3::from_array(raw.verts[a as usize]);
            let vb = Vec3::from_array(raw.verts[b as usize]);
            let vc = Vec3::from_array(raw.verts[c as usize]);
            let fnrm = vb.sub(va).cross(vc.sub(va)).normalize();
            let nf = [fnrm.x as f32, fnrm.y as f32, fnrm.z as f32];
            for v in [va, vb, vc] {
                idx.push(pos.len() as u32);
                pos.push([
                    ((v.x - origin[0]) / 16.0) as f32,
                    ((v.y - origin[1]) / 16.0) as f32,
                    ((v.z - origin[2]) / 16.0) as f32,
                ]);
                nrm.push(nf);
            }
        }
        return (pos, nrm, idx);
    }

    let mut acc = vec![Vec3::ZERO; raw.verts.len()];
    for &[a, b, c] in &raw.tris {
        let va = Vec3::from_array(raw.verts[a as usize]);
        let vb = Vec3::from_array(raw.verts[b as usize]);
        let vc = Vec3::from_array(raw.verts[c as usize]);
        // Area-weighted face normal (2x area)
        let wn = vb.sub(va).cross(vc.sub(va));
        acc[a as usize] = acc[a as usize].add(wn);
        acc[b as usize] = acc[b as usize].add(wn);
        acc[c as usize] = acc[c as usize].add(wn);
    }

    let pos = raw
        .verts
        .iter()
        .map(|v| {
            [
                ((v[0] - origin[0]) / 16.0) as f32,
                ((v[1] - origin[1]) / 16.0) as f32,
                ((v[2] - origin[2]) / 16.0) as f32,
            ]
        })
        .collect();
    let nrm = acc
        .into_iter()
        .map(|n| {
            let u = n.normalize();
            if u.length() < 1e-8 {
                [0.0, 1.0, 0.0]
            } else {
                [u.x as f32, u.y as f32, u.z as f32]
            }
        })
        .collect();
    let mut idx = Vec::with_capacity(raw.tris.len() * 3);
    for &[a, b, c] in &raw.tris {
        idx.push(a);
        idx.push(b);
        idx.push(c);
    }
    (pos, nrm, idx)
}

/// Mirrors finalized local-space mesh geometry across X (`x -> -x`) and reverses triangle winding.
pub fn mirror_mesh_x(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let m_pos = positions.iter().map(|p| [-p[0], p[1], p[2]]).collect();
    let m_nrm = normals.iter().map(|n| [-n[0], n[1], n[2]]).collect();
    let mut m_idx = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        m_idx.push(tri[0]);
        m_idx.push(tri[2]);
        m_idx.push(tri[1]);
    }
    (m_pos, m_nrm, m_idx)
}

/// 1. Rounded / beveled box `[from .. to]`.
pub fn gen_bevel_box(from: [f64; 3], to: [f64; 3], bevel: f64, seg: u32) -> RawMesh {
    let sx = (to[0] - from[0]).abs();
    let sy = (to[1] - from[1]).abs();
    let sz = (to[2] - from[2]).abs();
    let min_dim = sx.min(sy).min(sz);
    let b = bevel.max(0.0).min(min_dim * 0.48);
    if b <= 1e-5 {
        return gen_plain_box(from, to);
    }

    let s = seg.clamp(1, 8) as usize;
    let steps = s * 2 + 1;
    let inner_min = [from[0] + b, from[1] + b, from[2] + b];
    let inner_max = [to[0] - b, to[1] - b, to[2] - b];

    // Map 1D grid index `k in 0..=steps` onto [-b .. 0] on low side and [0 .. +b] on high side.
    let mut axis_offsets = Vec::with_capacity(steps + 1);
    for k in 0..=s {
        let ang = (PI * 0.5) * (k as f64 / s as f64);
        // goes from -1.0 to 0.0
        axis_offsets.push((false, -ang.cos() * b));
    }
    for k in 0..=s {
        let ang = (PI * 0.5) * (k as f64 / s as f64);
        axis_offsets.push((true, ang.sin() * b));
    }
    let _ = axis_offsets;

    // Simpler exact rounded-box parameterization:
    // On each of 6 faces, sample `(u_idx, v_idx)` in `0..=steps`:
    // low half `0..=s` maps to `min + (1 - cos(t))*b`? Wait: clamp-to-inner-box on a subdivided
    // box `[from .. to]` with non-uniform corner clustering produces exact spherical corners!
    let mut coords_x = Vec::with_capacity(steps + 1);
    let mut coords_y = Vec::with_capacity(steps + 1);
    let mut coords_z = Vec::with_capacity(steps + 1);
    for (out, (lo, hi)) in [
        (&mut coords_x, (from[0], to[0])),
        (&mut coords_y, (from[1], to[1])),
        (&mut coords_z, (from[2], to[2])),
    ] {
        for i in 0..=s {
            let t = i as f64 / s as f64;
            out.push(lo + b * t);
        }
        for i in 0..=s {
            let t = i as f64 / s as f64;
            out.push((hi - b) + b * t);
        }
    }

    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut weld: HashMap<(i64, i64, i64), u32> = HashMap::new();

    let mut push_vert = |p: [f64; 3]| -> u32 {
        // Project p onto inner box and push outward along corner normal by b
        let cl = [
            p[0].clamp(inner_min[0], inner_max[0]),
            p[1].clamp(inner_min[1], inner_max[1]),
            p[2].clamp(inner_min[2], inner_max[2]),
        ];
        let dv = Vec3::new(p[0] - cl[0], p[1] - cl[1], p[2] - cl[2]);
        let len = dv.length();
        let final_p = if len > 1e-9 {
            let d = dv.scale(b / len);
            [cl[0] + d.x, cl[1] + d.y, cl[2] + d.z]
        } else {
            p
        };
        let key = (
            (final_p[0] * 10000.0).round() as i64,
            (final_p[1] * 10000.0).round() as i64,
            (final_p[2] * 10000.0).round() as i64,
        );
        if let Some(&id) = weld.get(&key) {
            return id;
        }
        let id = verts.len() as u32;
        verts.push(final_p);
        weld.insert(key, id);
        id
    };

    // 6 faces with (u_dir x v_dir == outward normal):
    // +X: u=+Y, v=+Z -> cross(Y, Z) = +X
    // -X: u=+Z, v=+Y -> cross(Z, Y) = -X
    // +Y: u=+Z, v=+X -> cross(Z, X) = +Y
    // -Y: u=+X, v=+Z -> cross(X, Z) = -Y
    // +Z: u=+X, v=+Y -> cross(X, Y) = +Z
    // -Z: u=+Y, v=+X -> cross(Y, X) = -Z
    let n = steps + 1;
    let face_builders: Vec<Box<dyn Fn(usize, usize) -> [f64; 3]>> = vec![
        Box::new(|u, v| [to[0], coords_y[u], coords_z[v]]),
        Box::new(|u, v| [from[0], coords_y[v], coords_z[u]]),
        Box::new(|u, v| [coords_x[v], to[1], coords_z[u]]),
        Box::new(|u, v| [coords_x[u], from[1], coords_z[v]]),
        Box::new(|u, v| [coords_x[u], coords_y[v], to[2]]),
        Box::new(|u, v| [coords_x[v], coords_y[u], from[2]]),
    ];

    for f in face_builders {
        let mut grid = vec![0u32; n * n];
        for iu in 0..n {
            for iv in 0..n {
                grid[iu * n + iv] = push_vert(f(iu, iv));
            }
        }
        for iu in 0..steps {
            for iv in 0..steps {
                let a = grid[iu * n + iv];
                let b_idx = grid[(iu + 1) * n + iv];
                let c = grid[(iu + 1) * n + (iv + 1)];
                let d = grid[iu * n + (iv + 1)];
                if a != b_idx && b_idx != c && a != c {
                    tris.push([a, b_idx, c]);
                }
                if a != c && c != d && a != d {
                    tris.push([a, c, d]);
                }
            }
        }
    }

    RawMesh { verts, tris }
}

fn gen_plain_box(from: [f64; 3], to: [f64; 3]) -> RawMesh {
    let [x1, y1, z1] = from;
    let [x2, y2, z2] = to;
    let verts = vec![
        [x1, y1, z1], // 0
        [x2, y1, z1], // 1
        [x2, y2, z1], // 2
        [x1, y2, z1], // 3
        [x1, y1, z2], // 4
        [x2, y1, z2], // 5
        [x2, y2, z2], // 6
        [x1, y2, z2], // 7
    ];
    let tris = vec![
        [1, 2, 6], [1, 6, 5], // +X
        [0, 4, 7], [0, 7, 3], // -X
        [3, 7, 6], [3, 6, 2], // +Y
        [0, 1, 5], [0, 5, 4], // -Y
        [4, 5, 6], [4, 6, 7], // +Z
        [0, 3, 2], [0, 2, 1], // -Z
    ];
    RawMesh { verts, tris }
}

/// 2. Cylinder / Cone (`r_top == 0` for cone), centered at `bottom_center` extending `+Y` by `h`.
pub fn gen_cylinder(
    bottom_center: [f64; 3],
    r_bottom: f64,
    r_top: f64,
    h: f64,
    seg: u32,
) -> RawMesh {
    let seg = seg.max(3) as usize;
    let rb = r_bottom.max(0.0);
    let rt = r_top.max(0.0);
    let [cx, cy, cz] = bottom_center;

    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // Side ring vertices: two rings so caps keep sharp creases when smooth=true.
    let bot_start = verts.len() as u32;
    for i in 0..seg {
        let th = TAU * (i as f64) / (seg as f64);
        verts.push([cx + rb * th.cos(), cy, cz + rb * th.sin()]);
    }
    let top_start = verts.len() as u32;
    for i in 0..seg {
        let th = TAU * (i as f64) / (seg as f64);
        verts.push([cx + rt * th.cos(), cy + h, cz + rt * th.sin()]);
    }

    for i in 0..seg {
        let next = (i + 1) % seg;
        let b0 = bot_start + i as u32;
        let b1 = bot_start + next as u32;
        let t0 = top_start + i as u32;
        let t1 = top_start + next as u32;
        if rt > 1e-6 && rb > 1e-6 {
            tris.push([b0, t0, t1]);
            tris.push([b0, t1, b1]);
        } else if rt <= 1e-6 && rb > 1e-6 {
            tris.push([b0, t0, b1]);
        } else if rb <= 1e-6 && rt > 1e-6 {
            tris.push([b0, t0, t1]);
        }
    }

    // Bottom cap (-Y)
    if rb > 1e-6 {
        let cap_ring = verts.len() as u32;
        for i in 0..seg {
            let th = TAU * (i as f64) / (seg as f64);
            verts.push([cx + rb * th.cos(), cy, cz + rb * th.sin()]);
        }
        let center_idx = verts.len() as u32;
        verts.push([cx, cy, cz]);
        for i in 0..seg {
            let next = (i + 1) % seg;
            tris.push([center_idx, cap_ring + i as u32, cap_ring + next as u32]);
        }
    }

    // Top cap (+Y)
    if rt > 1e-6 {
        let cap_ring = verts.len() as u32;
        for i in 0..seg {
            let th = TAU * (i as f64) / (seg as f64);
            verts.push([cx + rt * th.cos(), cy + h, cz + rt * th.sin()]);
        }
        let center_idx = verts.len() as u32;
        verts.push([cx, cy + h, cz]);
        for i in 0..seg {
            let next = (i + 1) % seg;
            tris.push([center_idx, cap_ring + next as u32, cap_ring + i as u32]);
        }
    }

    RawMesh { verts, tris }
}

/// 3. UV Sphere / Ellipsoid centered at `center` with semi-axes `radii`.
pub fn gen_sphere(center: [f64; 3], radii: [f64; 3], seg: u32, rings: u32) -> RawMesh {
    let seg = seg.max(4) as usize;
    let rings = rings.max(3) as usize;
    let [cx, cy, cz] = center;
    let [rx, ry, rz] = radii;

    let mut verts = Vec::new();
    let mut tris = Vec::new();

    let bot_idx = 0u32;
    verts.push([cx, cy - ry, cz]);

    for r in 1..rings {
        let phi = PI * (r as f64) / (rings as f64); // 0=bottom .. pi=top
        let sp = phi.sin();
        let cp = -phi.cos();
        for i in 0..seg {
            let th = TAU * (i as f64) / (seg as f64);
            verts.push([cx + rx * sp * th.cos(), cy + ry * cp, cz + rz * sp * th.sin()]);
        }
    }

    let top_idx = verts.len() as u32;
    verts.push([cx, cy + ry, cz]);

    // Bottom fan
    for i in 0..seg {
        let next = (i + 1) % seg;
        tris.push([bot_idx, 1 + i as u32, 1 + next as u32]);
    }
    // Middle bands
    for r in 0..(rings - 2) {
        let r0 = 1 + r * seg;
        let r1 = 1 + (r + 1) * seg;
        for i in 0..seg {
            let next = (i + 1) % seg;
            let a = (r0 + i) as u32;
            let b = (r0 + next) as u32;
            let c = (r1 + i) as u32;
            let d = (r1 + next) as u32;
            tris.push([a, c, d]);
            tris.push([a, d, b]);
        }
    }
    // Top fan
    let last_ring = 1 + (rings - 2) * seg;
    for i in 0..seg {
        let next = (i + 1) % seg;
        tris.push([top_idx, (last_ring + next) as u32, (last_ring + i) as u32]);
    }

    RawMesh { verts, tris }
}

/// 4. Capsule with radius `r`, total height `h` (`>= 2*r`), bottom at `bottom_center`.
pub fn gen_capsule(bottom_center: [f64; 3], r: f64, h: f64, seg: u32, rings: u32) -> RawMesh {
    let r = r.max(0.05);
    let h = h.max(r * 2.0);
    let hemi = rings.max(2) as usize;
    let cyl_h = h - 2.0 * r;

    let mut profile: Vec<[f64; 2]> = Vec::new();
    // Bottom hemisphere: angle from -pi/2 to 0
    for i in 0..=hemi {
        let a = -PI * 0.5 + (PI * 0.5) * (i as f64 / hemi as f64);
        profile.push([r * a.cos(), r + r * a.sin()]);
    }
    // Top hemisphere: angle from 0 to +pi/2 shifted by cyl_h
    for i in 0..=hemi {
        let a = (PI * 0.5) * (i as f64 / hemi as f64);
        let y = r + cyl_h + r * a.sin();
        if cyl_h < 1e-6 && i == 0 {
            continue;
        }
        profile.push([r * a.cos(), y]);
    }
    gen_lathe(bottom_center, &profile, seg)
}

/// 5. Torus in XZ plane centered at `center`.
pub fn gen_torus(
    center: [f64; 3],
    r_major: f64,
    r_minor: f64,
    seg: u32,
    tube_seg: u32,
) -> RawMesh {
    let seg = seg.max(4) as usize;
    let tseg = tube_seg.max(4) as usize;
    let [cx, cy, cz] = center;

    let mut verts = Vec::with_capacity(seg * tseg);
    let mut tris = Vec::with_capacity(seg * tseg * 2);

    for i in 0..seg {
        let th = TAU * (i as f64) / (seg as f64);
        let ct = th.cos();
        let st = th.sin();
        for j in 0..tseg {
            let ph = TAU * (j as f64) / (tseg as f64);
            let ring_r = r_major + r_minor * ph.cos();
            let y = r_minor * ph.sin();
            verts.push([cx + ring_r * ct, cy + y, cz + ring_r * st]);
        }
    }

    for i in 0..seg {
        let ni = (i + 1) % seg;
        for j in 0..tseg {
            let nj = (j + 1) % tseg;
            let a = (i * tseg + j) as u32;
            let b = (i * tseg + nj) as u32;
            let c = (ni * tseg + nj) as u32;
            let d = (ni * tseg + j) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    RawMesh { verts, tris }
}

/// 6. Lathe (surface of revolution around `+Y`) from profile `[[r, y], ...]` (bottom-to-top).
pub fn gen_lathe(bottom_center: [f64; 3], profile: &[[f64; 2]], seg: u32) -> RawMesh {
    let seg = seg.max(3) as usize;
    let [cx, cy, cz] = bottom_center;
    if profile.len() < 2 {
        return RawMesh {
            verts: Vec::new(),
            tris: Vec::new(),
        };
    }

    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // Build side surface rings (for r > 0) or pole vertices (for r <= 1e-6).
    enum Ring {
        Pole(u32),
        Circle(u32),
    }

    let mut rings: Vec<Ring> = Vec::with_capacity(profile.len());
    for &[r, y] in profile {
        let rr = r.max(0.0);
        if rr <= 1e-6 {
            let idx = verts.len() as u32;
            verts.push([cx, cy + y, cz]);
            rings.push(Ring::Pole(idx));
        } else {
            let start = verts.len() as u32;
            for i in 0..seg {
                let th = TAU * (i as f64) / (seg as f64);
                verts.push([cx + rr * th.cos(), cy + y, cz + rr * th.sin()]);
            }
            rings.push(Ring::Circle(start));
        }
    }

    for w in 0..(rings.len() - 1) {
        match (&rings[w], &rings[w + 1]) {
            (&Ring::Pole(p), &Ring::Circle(c)) => {
                for i in 0..seg {
                    let next = (i + 1) % seg;
                    tris.push([p, c + i as u32, c + next as u32]);
                }
            }
            (&Ring::Circle(c), &Ring::Pole(p)) => {
                for i in 0..seg {
                    let next = (i + 1) % seg;
                    tris.push([p, c + next as u32, c + i as u32]);
                }
            }
            (&Ring::Circle(c0), &Ring::Circle(c1)) => {
                for i in 0..seg {
                    let next = (i + 1) % seg;
                    let a = c0 + i as u32;
                    let b = c0 + next as u32;
                    let d = c1 + i as u32;
                    let e = c1 + next as u32;
                    tris.push([a, d, e]);
                    tris.push([a, e, b]);
                }
            }
            (&Ring::Pole(_), &Ring::Pole(_)) => {}
        }
    }

    // Separate flat caps if bottom/top radius > 0
    let [r0, y0] = profile[0];
    if r0 > 1e-6 {
        let ring_s = verts.len() as u32;
        for i in 0..seg {
            let th = TAU * (i as f64) / (seg as f64);
            verts.push([cx + r0 * th.cos(), cy + y0, cz + r0 * th.sin()]);
        }
        let ctr = verts.len() as u32;
        verts.push([cx, cy + y0, cz]);
        for i in 0..seg {
            let next = (i + 1) % seg;
            tris.push([ctr, ring_s + i as u32, ring_s + next as u32]);
        }
    }
    let [rl, yl] = profile[profile.len() - 1];
    if rl > 1e-6 {
        let ring_s = verts.len() as u32;
        for i in 0..seg {
            let th = TAU * (i as f64) / (seg as f64);
            verts.push([cx + rl * th.cos(), cy + yl, cz + rl * th.sin()]);
        }
        let ctr = verts.len() as u32;
        verts.push([cx, cy + yl, cz]);
        for i in 0..seg {
            let next = (i + 1) % seg;
            tris.push([ctr, ring_s + next as u32, ring_s + i as u32]);
        }
    }

    RawMesh { verts, tris }
}

/// 7. Tube along polyline `points` using Bishop parallel-transport frames.
pub fn gen_tube(points: &[[f64; 3]], radii: &[f64], seg: u32, caps: bool) -> RawMesh {
    let seg = seg.max(3) as usize;
    if points.len() < 2 {
        return RawMesh {
            verts: Vec::new(),
            tris: Vec::new(),
        };
    }

    let pts: Vec<Vec3> = points.iter().map(|&p| Vec3::from_array(p)).collect();
    let n_pts = pts.len();
    let rads: Vec<f64> = (0..n_pts)
        .map(|i| {
            if radii.is_empty() {
                1.0
            } else if i < radii.len() {
                radii[i].max(0.02)
            } else {
                radii[radii.len() - 1].max(0.02)
            }
        })
        .collect();

    // Compute smooth tangents at each point
    let mut tangents = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = if i == 0 {
            pts[1].sub(pts[0])
        } else if i == n_pts - 1 {
            pts[n_pts - 1].sub(pts[n_pts - 2])
        } else {
            let t0 = pts[i].sub(pts[i - 1]).normalize();
            let t1 = pts[i + 1].sub(pts[i]).normalize();
            let avg = t0.add(t1);
            if avg.length() < 1e-6 {
                t0
            } else {
                avg
            }
        };
        let tn = t.normalize();
        tangents.push(if tn.length() < 1e-6 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            tn
        });
    }

    // Initial orthonormal frame (N, B, T) with N x B = T
    let t0 = tangents[0];
    let ref_up = if t0.y.abs() < 0.9 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let mut cur_n = ref_up.cross(t0).normalize();
    let mut cur_b = t0.cross(cur_n).normalize();

    let mut frames = Vec::with_capacity(n_pts);
    frames.push((cur_n, cur_b, t0));

    for &ti in &tangents[1..] {
        // Project previous normal orthogonal to new tangent
        let proj = cur_n.sub(ti.scale(cur_n.dot(ti)));
        if proj.length() > 1e-6 {
            cur_n = proj.normalize();
        } else {
            let alt = if ti.y.abs() < 0.9 {
                Vec3::new(0.0, 1.0, 0.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            cur_n = alt.cross(ti).normalize();
        }
        cur_b = ti.cross(cur_n).normalize();
        frames.push((cur_n, cur_b, ti));
    }

    let mut verts = Vec::new();
    let mut tris = Vec::new();

    for i in 0..n_pts {
        let p = pts[i];
        let r = rads[i];
        let (n, b, _) = frames[i];
        for j in 0..seg {
            let ph = TAU * (j as f64) / (seg as f64);
            let offset = n.scale(r * ph.cos()).add(b.scale(r * ph.sin()));
            let v = p.add(offset);
            verts.push([v.x, v.y, v.z]);
        }
    }

    for i in 0..(n_pts - 1) {
        let r0 = i * seg;
        let r1 = (i + 1) * seg;
        for j in 0..seg {
            let nj = (j + 1) % seg;
            let a = (r0 + j) as u32;
            let b = (r0 + nj) as u32;
            let c = (r1 + nj) as u32;
            let d = (r1 + j) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    if caps {
        // Start cap (-T)
        let s_ring = verts.len() as u32;
        for j in 0..seg {
            verts.push(verts[j]);
        }
        let s_ctr = verts.len() as u32;
        verts.push(points[0]);
        for j in 0..seg {
            let nj = (j + 1) % seg;
            tris.push([s_ctr, s_ring + nj as u32, s_ring + j as u32]);
        }

        // End cap (+T)
        let last_base = (n_pts - 1) * seg;
        let e_ring = verts.len() as u32;
        for j in 0..seg {
            verts.push(verts[last_base + j]);
        }
        let e_ctr = verts.len() as u32;
        verts.push(points[n_pts - 1]);
        for j in 0..seg {
            let nj = (j + 1) % seg;
            tris.push([e_ctr, e_ring + j as u32, e_ring + nj as u32]);
        }
    }

    RawMesh { verts, tris }
}

/// Cross-section profile for `gen_strand`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrandCross {
    Crescent,
    Diamond,
}

/// 8. Flat tapered crescent/diamond strand along `points` with optional Catmull-Rom subdivision.
#[allow(clippy::too_many_arguments)]
pub fn gen_strand(
    points: &[[f64; 3]],
    widths: &[f64],
    thicknesses: &[f64],
    twists_deg: &[f64],
    orient_center: Option<[f64; 3]>,
    cross: StrandCross,
    subdiv: u32,
    caps: bool,
) -> RawMesh {
    if points.len() < 2 {
        return RawMesh {
            verts: Vec::new(),
            tris: Vec::new(),
        };
    }

    let n_ctrl = points.len();
    let sample_val = |arr: &[f64], default_v: f64, i: usize| -> f64 {
        if arr.is_empty() {
            default_v
        } else if i < arr.len() {
            arr[i]
        } else {
            arr[arr.len() - 1]
        }
    };

    let ctrl_pts: Vec<Vec3> = points.iter().map(|&p| Vec3::from_array(p)).collect();
    let ctrl_w: Vec<f64> = (0..n_ctrl).map(|i| sample_val(widths, 1.0, i).max(0.0)).collect();
    let ctrl_t: Vec<f64> = (0..n_ctrl)
        .map(|i| sample_val(thicknesses, ctrl_w[i] * 0.42, i).max(0.0))
        .collect();
    let ctrl_tw: Vec<f64> = (0..n_ctrl).map(|i| sample_val(twists_deg, 0.0, i)).collect();

    let sub = if n_ctrl >= 3 { subdiv.clamp(1, 4) as usize } else { 1 };
    let mut pts = Vec::new();
    let mut ws = Vec::new();
    let mut ts = Vec::new();
    let mut tws = Vec::new();

    if sub <= 1 {
        pts = ctrl_pts;
        ws = ctrl_w;
        ts = ctrl_t;
        tws = ctrl_tw;
    } else {
        for seg_i in 0..(n_ctrl - 1) {
            let i0 = seg_i.saturating_sub(1);
            let i1 = seg_i;
            let i2 = seg_i + 1;
            let i3 = (seg_i + 2).min(n_ctrl - 1);
            let steps = if seg_i + 2 == n_ctrl { sub + 1 } else { sub };
            for s in 0..steps {
                let u = s as f64 / sub as f64;
                pts.push(Vec3::new(
                    catmull_rom_uniform(ctrl_pts[i0].x, ctrl_pts[i1].x, ctrl_pts[i2].x, ctrl_pts[i3].x, u),
                    catmull_rom_uniform(ctrl_pts[i0].y, ctrl_pts[i1].y, ctrl_pts[i2].y, ctrl_pts[i3].y, u),
                    catmull_rom_uniform(ctrl_pts[i0].z, ctrl_pts[i1].z, ctrl_pts[i2].z, ctrl_pts[i3].z, u),
                ));
                ws.push(ctrl_w[i1] * (1.0 - u) + ctrl_w[i2] * u);
                ts.push(ctrl_t[i1] * (1.0 - u) + ctrl_t[i2] * u);
                tws.push(ctrl_tw[i1] * (1.0 - u) + ctrl_tw[i2] * u);
            }
        }
    }

    let n_pts = pts.len();
    let mut tangents = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = if i == 0 {
            pts[1].sub(pts[0])
        } else if i + 1 == n_pts {
            pts[n_pts - 1].sub(pts[n_pts - 2])
        } else {
            let t0 = pts[i].sub(pts[i - 1]).normalize();
            let t1 = pts[i + 1].sub(pts[i]).normalize();
            let avg = t0.add(t1);
            if avg.length() < 1e-6 { t0 } else { avg }
        };
        let tn = t.normalize();
        tangents.push(if tn.length() < 1e-6 {
            Vec3::new(0.0, -1.0, 0.0)
        } else {
            tn
        });
    }

    let mut frames: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(n_pts);
    let mut prev_out = Vec3::ZERO;
    let mut cur_n = {
        let t0 = tangents[0];
        let ref_up = if t0.y.abs() < 0.9 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        ref_up.cross(t0).normalize()
    };

    for i in 0..n_pts {
        let t_vec = tangents[i];
        let (mut side, mut out) = if let Some(oc) = orient_center {
            let center = Vec3::from_array(oc);
            let raw_out = pts[i].sub(center);
            let ortho = raw_out.sub(t_vec.scale(raw_out.dot(t_vec)));
            let o = if ortho.length() > 1e-5 {
                ortho.normalize()
            } else if prev_out.length() > 1e-5 {
                let p = prev_out.sub(t_vec.scale(prev_out.dot(t_vec)));
                if p.length() > 1e-5 { p.normalize() } else { Vec3::new(0.0, 0.0, -1.0) }
            } else {
                let alt = if t_vec.z.abs() < 0.9 {
                    Vec3::new(0.0, 0.0, 1.0)
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                };
                alt.sub(t_vec.scale(alt.dot(t_vec))).normalize()
            };
            prev_out = o;
            let s = o.cross(t_vec).normalize();
            (s, o)
        } else {
            if i > 0 {
                let proj = cur_n.sub(t_vec.scale(cur_n.dot(t_vec)));
                if proj.length() > 1e-6 {
                    cur_n = proj.normalize();
                } else {
                    let alt = if t_vec.y.abs() < 0.9 {
                        Vec3::new(0.0, 1.0, 0.0)
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    };
                    cur_n = alt.cross(t_vec).normalize();
                }
            }
            let b = t_vec.cross(cur_n).normalize();
            (cur_n, b)
        };

        let tw_rad = tws[i].to_radians();
        if tw_rad.abs() > 1e-6 {
            let c = tw_rad.cos();
            let s = tw_rad.sin();
            let ns = side.scale(c).add(out.scale(s)).normalize();
            let no = out.scale(c).sub(side.scale(s)).normalize();
            side = ns;
            out = no;
        }
        frames.push((side, out, t_vec));
    }

    const K: usize = 6;
    let arch = match cross {
        StrandCross::Crescent => 0.28,
        StrandCross::Diamond => 0.0,
    };

    enum StrandRing {
        Pole(u32),
        Loop(u32),
    }

    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut rings = Vec::with_capacity(n_pts);

    for i in 0..n_pts {
        let p = pts[i];
        let hw = ws[i] * 0.5;
        let ht = ts[i] * 0.5;
        if hw <= 1e-4 || ht <= 1e-4 {
            let idx = verts.len() as u32;
            verts.push([p.x, p.y, p.z]);
            rings.push(StrandRing::Pole(idx));
        } else {
            let (side, out, _) = frames[i];
            let profile_2d = [
                (hw, -arch * ht),
                (0.48 * hw, 0.78 * ht),
                (0.0, ht),
                (-0.48 * hw, 0.78 * ht),
                (-hw, -arch * ht),
                (0.0, -0.45 * ht),
            ];
            let start = verts.len() as u32;
            for &(sx, sy) in &profile_2d {
                let v = p.add(side.scale(sx)).add(out.scale(sy));
                verts.push([v.x, v.y, v.z]);
            }
            rings.push(StrandRing::Loop(start));
        }
    }

    for i in 0..(n_pts - 1) {
        match (&rings[i], &rings[i + 1]) {
            (&StrandRing::Loop(r0), &StrandRing::Loop(r1)) => {
                for j in 0..K {
                    let nj = (j + 1) % K;
                    let a = r0 + j as u32;
                    let b = r0 + nj as u32;
                    let c = r1 + nj as u32;
                    let d = r1 + j as u32;
                    tris.push([a, b, c]);
                    tris.push([a, c, d]);
                }
            }
            (&StrandRing::Loop(r0), &StrandRing::Pole(tip)) => {
                for j in 0..K {
                    let nj = (j + 1) % K;
                    tris.push([r0 + j as u32, r0 + nj as u32, tip]);
                }
            }
            (&StrandRing::Pole(root), &StrandRing::Loop(r1)) => {
                for j in 0..K {
                    let nj = (j + 1) % K;
                    tris.push([root, r1 + nj as u32, r1 + j as u32]);
                }
            }
            (&StrandRing::Pole(_), &StrandRing::Pole(_)) => {}
        }
    }

    if caps {
        if let StrandRing::Loop(r0) = rings[0] {
            let s_ring = verts.len() as u32;
            for j in 0..K {
                verts.push(verts[(r0 as usize) + j]);
            }
            let s_ctr = verts.len() as u32;
            verts.push([pts[0].x, pts[0].y, pts[0].z]);
            for j in 0..K {
                let nj = (j + 1) % K;
                tris.push([s_ctr, s_ring + nj as u32, s_ring + j as u32]);
            }
        }
        if let StrandRing::Loop(rl) = rings[n_pts - 1] {
            let e_ring = verts.len() as u32;
            for j in 0..K {
                verts.push(verts[(rl as usize) + j]);
            }
            let e_ctr = verts.len() as u32;
            let pl = pts[n_pts - 1];
            verts.push([pl.x, pl.y, pl.z]);
            for j in 0..K {
                let nj = (j + 1) % K;
                tris.push([e_ctr, e_ring + j as u32, e_ring + nj as u32]);
            }
        }
    }

    RawMesh { verts, tris }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_volume(raw: &RawMesh) -> f64 {
        let mut vol = 0.0;
        for &[a, b, c] in &raw.tris {
            let va = Vec3::from_array(raw.verts[a as usize]);
            let vb = Vec3::from_array(raw.verts[b as usize]);
            let vc = Vec3::from_array(raw.verts[c as usize]);
            vol += va.dot(vb.cross(vc)) / 6.0;
        }
        vol
    }

    fn assert_valid_closed(raw: &RawMesh, name: &str) {
        assert!(!raw.verts.is_empty(), "{name} verts empty");
        assert!(!raw.tris.is_empty(), "{name} tris empty");
        for &[a, b, c] in &raw.tris {
            assert!((a as usize) < raw.verts.len(), "{name} idx a OOB");
            assert!((b as usize) < raw.verts.len(), "{name} idx b OOB");
            assert!((c as usize) < raw.verts.len(), "{name} idx c OOB");
        }
        let vol = signed_volume(raw);
        assert!(vol > 1e-3, "{name} expected positive outward volume, got {vol}");
    }

    #[test]
    fn test_all_seven_primitives_outward_winding() {
        assert_valid_closed(&gen_bevel_box([-4.0, 0.0, -4.0], [4.0, 4.0, 4.0], 0.8, 2), "bevel_box");
        assert_valid_closed(&gen_cylinder([0.0, 0.0, 0.0], 3.0, 2.0, 6.0, 12), "cylinder");
        assert_valid_closed(&gen_cylinder([0.0, 0.0, 0.0], 3.0, 0.0, 6.0, 10), "cone");
        assert_valid_closed(&gen_sphere([0.0, 3.0, 0.0], [3.0, 2.5, 3.0], 12, 8), "sphere");
        assert_valid_closed(&gen_capsule([0.0, 0.0, 0.0], 1.5, 6.0, 10, 4), "capsule");
        assert_valid_closed(&gen_torus([0.0, 2.0, 0.0], 4.0, 1.0, 14, 8), "torus");
        assert_valid_closed(
            &gen_lathe([0.0, 0.0, 0.0], &[[4.0, 0.0], [3.5, 4.0], [2.5, 7.0], [0.0, 8.0]], 12),
            "lathe",
        );
        assert_valid_closed(
            &gen_tube(&[[0.0, 0.0, 0.0], [0.0, 4.0, 1.0], [1.5, 6.0, 2.0]], &[2.0, 1.5, 0.6], 8, true),
            "tube",
        );
    }

    #[test]
    fn test_strand_outward_winding_and_tip() {
        let crescent = gen_strand(
            &[[0.0, 4.0, -2.0], [0.2, 2.0, -2.3], [0.4, 0.0, -2.1], [0.2, -1.5, -1.6]],
            &[1.0, 1.2, 0.7, 0.0],
            &[0.45, 0.5, 0.3, 0.0],
            &[0.0, 5.0, 10.0, 0.0],
            Some([0.0, 1.5, 0.0]),
            StrandCross::Crescent,
            2,
            true,
        );
        assert_valid_closed(&crescent, "strand_crescent");

        let diamond = gen_strand(
            &[[0.0, 0.0, 0.0], [0.5, 3.0, 0.5], [1.0, 6.0, 0.0]],
            &[1.4, 1.1, 0.8],
            &[0.6, 0.5, 0.35],
            &[],
            None,
            StrandCross::Diamond,
            2,
            true,
        );
        assert_valid_closed(&diamond, "strand_diamond");
    }

    #[test]
    fn test_finalize_and_mirror_mesh_x() {
        let raw = gen_capsule([2.0, 0.0, 0.0], 1.2, 5.0, 10, 4);
        let (p, n, idx) = finalize_mesh(&raw, [2.0, 5.0, 0.0], true);
        let (mp, mn, midx) = mirror_mesh_x(&p, &n, &idx);
        assert_eq!(mp.len(), p.len());
        assert_eq!(mn.len(), n.len());
        assert_eq!(midx.len(), idx.len());
        // Verify mirrored signed volume is still positive after winding flip
        let mut vol = 0.0_f64;
        for tri in midx.chunks_exact(3) {
            let va = Vec3::new(mp[tri[0] as usize][0] as f64, mp[tri[0] as usize][1] as f64, mp[tri[0] as usize][2] as f64);
            let vb = Vec3::new(mp[tri[1] as usize][0] as f64, mp[tri[1] as usize][1] as f64, mp[tri[1] as usize][2] as f64);
            let vc = Vec3::new(mp[tri[2] as usize][0] as f64, mp[tri[2] as usize][1] as f64, mp[tri[2] as usize][2] as f64);
            vol += va.dot(vb.cross(vc)) / 6.0;
        }
        assert!(vol > 0.0, "mirrored mesh should retain positive signed volume, got {vol}");
    }
}

/// Most points an `extrude` profile may have.
pub const MAX_EXTRUDE_POINTS: usize = 256;

fn cross2(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn segments_cross(p1: [f64; 2], p2: [f64; 2], q1: [f64; 2], q2: [f64; 2]) -> bool {
    let d1 = cross2(q1, q2, p1);
    let d2 = cross2(q1, q2, p2);
    let d3 = cross2(p1, p2, q1);
    let d4 = cross2(p1, p2, q2);
    ((d1 > 1e-12 && d2 < -1e-12) || (d1 < -1e-12 && d2 > 1e-12))
        && ((d3 > 1e-12 && d4 < -1e-12) || (d3 < -1e-12 && d4 > 1e-12))
}

/// Ear-clipping triangulation of a simple counter-clockwise polygon.
fn ear_clip(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    let mut tris = Vec::with_capacity(pts.len().saturating_sub(2));
    while idx.len() > 3 {
        let n = idx.len();
        let mut clipped = false;
        for i in 0..n {
            let (ia, ib, ic) = (idx[(i + n - 1) % n], idx[i], idx[(i + 1) % n]);
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            if cross2(a, b, c) <= 1e-12 {
                continue; // reflex or flat corner
            }
            let inside = idx.iter().any(|&j| {
                if j == ia || j == ib || j == ic {
                    return false;
                }
                let p = pts[j];
                cross2(a, b, p) >= -1e-12 && cross2(b, c, p) >= -1e-12 && cross2(c, a, p) >= -1e-12
            });
            if inside {
                continue;
            }
            tris.push([ia, ib, ic]);
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            // Only flat corners are left (collinear points): drop the flattest one.
            let n = idx.len();
            let flat = (0..n)
                .min_by(|&x, &y| {
                    let ax = cross2(pts[idx[(x + n - 1) % n]], pts[idx[x]], pts[idx[(x + 1) % n]]).abs();
                    let ay = cross2(pts[idx[(y + n - 1) % n]], pts[idx[y]], pts[idx[(y + 1) % n]]).abs();
                    ax.total_cmp(&ay)
                })
                .unwrap_or(0);
            idx.remove(flat);
        }
    }
    if idx.len() == 3 && cross2(pts[idx[0]], pts[idx[1]], pts[idx[2]]).abs() > 1e-12 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

/// Extrudes a flat outline into a solid (roof gables, stairs, L-shaped walls, signs).
///
/// `profile` points are `[a, b]` in the plane across `axis`: `z` → `(x, y)`, `x` → `(z, y)`,
/// `y` → `(x, z)`. They are relative to `pos`; the solid runs from `pos` for `depth` along +axis.
pub fn gen_extrude(
    pos: [f64; 3],
    profile: &[[f64; 2]],
    depth: f64,
    axis: char,
) -> Result<RawMesh, String> {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(profile.len());
    for &p in profile {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err("profile has a non-finite number".to_string());
        }
        if pts.last().is_some_and(|q: &[f64; 2]| (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9) {
            continue;
        }
        pts.push(p);
    }
    if pts.len() > 1 {
        let (f, l) = (pts[0], pts[pts.len() - 1]);
        if (f[0] - l[0]).abs() < 1e-9 && (f[1] - l[1]).abs() < 1e-9 {
            pts.pop();
        }
    }
    if pts.len() < 3 {
        return Err("profile needs at least 3 different points".to_string());
    }
    if pts.len() > MAX_EXTRUDE_POINTS {
        return Err(format!("profile has {} points (max {MAX_EXTRUDE_POINTS})", pts.len()));
    }
    if !(depth.is_finite() && depth > 0.0) {
        return Err("'depth' must be a positive number".to_string());
    }
    let n = pts.len();
    for i in 0..n {
        for j in (i + 1)..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if segments_cross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]) {
                return Err(format!(
                    "profile edges {i}-{} and {j}-{} cross; the outline must not cross itself",
                    (i + 1) % n,
                    (j + 1) % n
                ));
            }
        }
    }
    let area2: f64 = (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    if area2.abs() < 1e-9 {
        return Err("profile has no area (all points on one line)".to_string());
    }
    if area2 < 0.0 {
        pts.reverse();
    }

    let place = |p: [f64; 2], t: f64| -> [f64; 3] {
        match axis {
            'x' => [pos[0] + t, pos[1] + p[1], pos[2] + p[0]],
            'y' => [pos[0] + p[0], pos[1] + t, pos[2] + p[1]],
            _ => [pos[0] + p[0], pos[1] + p[1], pos[2] + t],
        }
    };
    let mut verts = Vec::with_capacity(n * 2);
    for &p in &pts {
        verts.push(place(p, 0.0));
    }
    for &p in &pts {
        verts.push(place(p, depth));
    }
    let n32 = n as u32;
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for [a, b, c] in ear_clip(&pts) {
        let (a, b, c) = (a as u32, b as u32, c as u32);
        tris.push([a, c, b]);
        tris.push([a + n32, b + n32, c + n32]);
    }
    for i in 0..n32 {
        let j = (i + 1) % n32;
        tris.push([i, j, j + n32]);
        tris.push([i, j + n32, i + n32]);
    }

    // Make every face point outward whatever the axis handedness.
    let vol: f64 = tris
        .iter()
        .map(|&[a, b, c]| {
            let (pa, pb, pc) = (verts[a as usize], verts[b as usize], verts[c as usize]);
            pa[0] * (pb[1] * pc[2] - pb[2] * pc[1]) - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0])
        })
        .sum();
    if vol < 0.0 {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    Ok(RawMesh { verts, tris })
}

#[cfg(test)]
mod extrude_tests {
    use super::*;

    fn volume(m: &RawMesh) -> f64 {
        m.tris
            .iter()
            .map(|&[a, b, c]| {
                let (pa, pb, pc) = (m.verts[a as usize], m.verts[b as usize], m.verts[c as usize]);
                (pa[0] * (pb[1] * pc[2] - pb[2] * pc[1]) - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                    + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0]))
                    / 6.0
            })
            .sum()
    }

    #[test]
    fn test_extrude_gable_stairs_and_axes() {
        // Gable roof: triangle 16 wide, 6 tall, 20 deep -> volume 960.
        let roof = gen_extrude([0.0; 3], &[[-8.0, 0.0], [8.0, 0.0], [0.0, 6.0]], 20.0, 'z').unwrap();
        assert!((volume(&roof) - 960.0).abs() < 1e-6);
        // Clockwise input and other axes give the same outward solid.
        for axis in ['x', 'y', 'z'] {
            let m = gen_extrude([1.0, 2.0, 3.0], &[[0.0, 6.0], [8.0, 0.0], [-8.0, 0.0]], 20.0, axis).unwrap();
            assert!((volume(&m) - 960.0).abs() < 1e-6, "axis {axis}");
        }
        // Concave stairs (3 steps of 4x2): area 4*2 + 4*4 + 4*6 = 48, depth 10 -> 480.
        let stairs = [
            [0.0, 0.0], [12.0, 0.0], [12.0, 6.0], [8.0, 6.0], [8.0, 4.0], [4.0, 4.0], [4.0, 2.0], [0.0, 2.0],
        ];
        let m = gen_extrude([0.0; 3], &stairs, 10.0, 'x').unwrap();
        assert!((volume(&m) - 480.0).abs() < 1e-6, "{}", volume(&m));
        assert_eq!(m.tris.len(), 2 * 6 + 2 * 8);
    }

    #[test]
    fn test_extrude_rejects_bad_profiles() {
        assert!(gen_extrude([0.0; 3], &[[0.0, 0.0], [1.0, 1.0]], 2.0, 'z').is_err());
        assert!(gen_extrude([0.0; 3], &[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], 2.0, 'z').unwrap_err().contains("no area"));
        let bow = [[0.0, 0.0], [4.0, 4.0], [4.0, 0.0], [0.0, 4.0]];
        assert!(gen_extrude([0.0; 3], &bow, 2.0, 'z').unwrap_err().contains("cross"));
        assert!(gen_extrude([0.0; 3], &[[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]], 0.0, 'z').is_err());
    }
}
