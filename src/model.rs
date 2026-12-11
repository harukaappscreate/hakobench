//! Shared intermediate scene representation (IR) for models, cubes, procedural meshes, and animations.

use crate::codec::RgbaImage;
use crate::math::{catmull_rom_uniform, euler_deg_zyx_to_quat, Mat4, Quat, Vec3};

/// Six canonical box faces matching Blockbench face keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceDir {
    East = 0,  // +X
    West = 1,  // -X
    Up = 2,    // +Y
    Down = 3,  // -Y
    South = 4, // +Z
    North = 5, // -Z
}

impl FaceDir {
    pub const ALL: [Self; 6] = [
        Self::East,
        Self::West,
        Self::Up,
        Self::Down,
        Self::South,
        Self::North,
    ];

    pub const fn normal(self) -> [f64; 3] {
        match self {
            Self::East => [1.0, 0.0, 0.0],
            Self::West => [-1.0, 0.0, 0.0],
            Self::Up => [0.0, 1.0, 0.0],
            Self::Down => [0.0, -1.0, 0.0],
            Self::South => [0.0, 0.0, 1.0],
            Self::North => [0.0, 0.0, -1.0],
        }
    }

    /// Returns the 4 local-space corners `[TL, TR, BL, BR]` in glTF meters.
    pub fn corners(self, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64) -> [[f64; 3]; 4] {
        match self {
            Self::East => [[x2, y2, z2], [x2, y2, z1], [x2, y1, z2], [x2, y1, z1]],
            Self::West => [[x1, y2, z1], [x1, y2, z2], [x1, y1, z1], [x1, y1, z2]],
            Self::Up => [[x1, y2, z1], [x2, y2, z1], [x1, y2, z2], [x2, y2, z2]],
            Self::Down => [[x1, y1, z2], [x2, y1, z2], [x1, y1, z1], [x2, y1, z1]],
            Self::South => [[x1, y2, z2], [x2, y2, z2], [x1, y1, z2], [x2, y1, z2]],
            Self::North => [[x2, y2, z1], [x1, y2, z1], [x2, y1, z1], [x1, y1, z1]],
        }
    }
}

/// UV mapping for a single cube face.
#[derive(Debug, Clone, Copy)]
pub struct Face {
    pub uv: [f64; 4],
    pub texture: usize,
    pub rotation: u16,
}

impl Face {
    /// Computes normalized UV coordinates `[TL, TR, BL, BR]` accounting for face UV rotation.
    pub fn normalized_uv_corners(self, uv_w: f64, uv_h: f64) -> [[f64; 2]; 4] {
        let [u1, v1, u2, v2] = self.uv;
        let base = [[u1, v1], [u2, v1], [u1, v2], [u2, v2]];
        let rot = match self.rotation % 360 {
            90 => [base[2], base[0], base[3], base[1]],
            180 => [base[3], base[2], base[1], base[0]],
            270 => [base[1], base[3], base[0], base[2]],
            _ => base,
        };
        [
            [rot[0][0] / uv_w, rot[0][1] / uv_h],
            [rot[1][0] / uv_w, rot[1][1] / uv_h],
            [rot[2][0] / uv_w, rot[2][1] / uv_h],
            [rot[3][0] / uv_w, rot[3][1] / uv_h],
        ]
    }
}

/// Hierarchical bone group in Blockbench units (16 units = 1.0 m).
#[derive(Debug, Clone)]
pub struct Group {
    pub name: String,
    pub parent: Option<usize>,
    pub origin: [f64; 3],
    pub rotation: [f64; 3],
}

/// Axis-aligned / locally rotated box primitive in Blockbench units.
#[derive(Debug, Clone)]
pub struct Cube {
    pub name: String,
    pub parent_group: Option<usize>,
    pub from: [f64; 3],
    pub to: [f64; 3],
    pub origin: [f64; 3],
    pub rotation: [f64; 3],
    pub inflate: f64,
    pub faces: [Option<Face>; 6],
    pub palette_key: Option<String>,
    /// The part color's PBR settings when they differ from a plain matte color
    /// (metallic, roughness or emissive set in the palette). `None` = matte atlas material.
    pub pbr: Option<MaterialSpec>,
}

impl Cube {
    pub fn has_visible_faces(&self) -> bool {
        self.faces.iter().any(|f| f.is_some())
    }

    /// Local bounds in glTF meters relative to `self.origin`.
    pub fn local_bounds_m(&self) -> ([f64; 3], [f64; 3]) {
        let min = [
            (self.from[0] - self.inflate - self.origin[0]) / 16.0,
            (self.from[1] - self.inflate - self.origin[1]) / 16.0,
            (self.from[2] - self.inflate - self.origin[2]) / 16.0,
        ];
        let max = [
            (self.to[0] + self.inflate - self.origin[0]) / 16.0,
            (self.to[1] + self.inflate - self.origin[1]) / 16.0,
            (self.to[2] + self.inflate - self.origin[2]) / 16.0,
        ];
        (min, max)
    }
}

/// Simple PBR material specification for procedural low-poly mesh parts.
#[derive(Debug, Clone)]
pub struct MaterialSpec {
    pub name: String,
    pub color: [u8; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [u8; 3],
    pub emissive_strength: f32,
}

impl MaterialSpec {
    /// True when the palette entry asks for more than a plain matte color:
    /// metallic above 0, a roughness other than the default 0.85, or a glow.
    pub fn has_pbr(&self) -> bool {
        self.metallic > 0.0
            || (self.roughness - 0.85).abs() > 1e-4
            || (self.emissive_strength > 0.0 && self.emissive != [0, 0, 0])
    }
}

/// Procedural low-poly triangle mesh part (local meters relative to `origin`).
#[derive(Debug, Clone)]
pub struct MeshPart {
    pub name: String,
    pub parent_group: Option<usize>,
    pub origin: [f64; 3],
    pub rotation: [f64; 3],
    pub material: usize,
    #[allow(dead_code)]
    pub smooth: bool,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub texture: Option<usize>,
}

/// Embedded texture asset.
#[derive(Debug, Clone)]
pub struct Texture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub uv_width: f64,
    pub uv_height: f64,
    pub png_bytes: Vec<u8>,
    pub rgba: RgbaImage,
    pub linear_filter: bool,
}

/// Animation playback behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimLoop {
    Loop,
    Once,
    Hold,
}

/// Animated transform channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimChannel {
    Position,
    Rotation,
    Scale,
}

/// Keyframe interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimInterp {
    Linear,
    CatmullRom,
    Step,
}

/// Single keyframe in Blockbench units (pos in 1/16 m, rot in degrees, scale unitless).
#[derive(Debug, Clone, Copy)]
pub struct Keyframe {
    pub time: f64,
    pub value: [f64; 3],
    pub interp: AnimInterp,
}

/// Single group/channel track.
#[derive(Debug, Clone)]
pub struct AnimTrack {
    pub group_index: usize,
    pub channel: AnimChannel,
    pub keyframes: Vec<Keyframe>,
}

/// Named animation clip.
#[derive(Debug, Clone)]
pub struct Animation {
    pub name: String,
    pub loop_mode: AnimLoop,
    pub length: f64,
    pub snapping: f64,
    pub tracks: Vec<AnimTrack>,
}

/// Visibility checklist for Zero-Vision verification.
#[derive(Debug, Clone, Default)]
pub struct ExpectVisible {
    pub front: Vec<String>,
    pub any: Vec<String>,
}

/// A problem noticed while reading the input that `lint` should report as a warning
/// (for example, settings that are silently ignored).
#[derive(Debug, Clone, Default)]
pub struct InputNote {
    pub code: String,
    pub message: String,
    pub hint: String,
}

/// Complete scene model.
#[derive(Debug, Clone)]
pub struct Model {
    pub name: String,
    pub resolution: [u32; 2],
    pub groups: Vec<Group>,
    pub cubes: Vec<Cube>,
    pub meshes: Vec<MeshPart>,
    pub materials: Vec<MaterialSpec>,
    pub textures: Vec<Texture>,
    pub animations: Vec<Animation>,
    pub expect_visible: ExpectVisible,
    /// Input-time notes surfaced by `lint` as warnings.
    pub input_notes: Vec<InputNote>,
    /// Who made the model (`author` key); written to the GLB `asset.copyright`.
    pub author: Option<String>,
    /// License of the model (`license` key, e.g. "CC0-1.0"); written to the GLB `asset.copyright`.
    pub license: Option<String>,
}

impl Model {
    /// Returns the rest-pose `(translation_m, rotation_quat, scale)` for a group.
    pub fn group_rest_trs(&self, group_idx: usize) -> (Vec3, Quat, Vec3) {
        let g = &self.groups[group_idx];
        let parent_origin = g
            .parent
            .map(|p| self.groups[p].origin)
            .unwrap_or([0.0, 0.0, 0.0]);
        let t = Vec3::new(
            (g.origin[0] - parent_origin[0]) / 16.0,
            (g.origin[1] - parent_origin[1]) / 16.0,
            (g.origin[2] - parent_origin[2]) / 16.0,
        );
        let q = euler_deg_zyx_to_quat(g.rotation[0], g.rotation[1], g.rotation[2]);
        (t, q, Vec3::ONE)
    }

    fn part_rest_trs(&self, parent_group: Option<usize>, origin: [f64; 3], rotation: [f64; 3]) -> (Vec3, Quat, Vec3) {
        let parent_origin = parent_group
            .map(|p| self.groups[p].origin)
            .unwrap_or([0.0, 0.0, 0.0]);
        let t = Vec3::new(
            (origin[0] - parent_origin[0]) / 16.0,
            (origin[1] - parent_origin[1]) / 16.0,
            (origin[2] - parent_origin[2]) / 16.0,
        );
        let q = euler_deg_zyx_to_quat(rotation[0], rotation[1], rotation[2]);
        (t, q, Vec3::ONE)
    }

    /// Returns the rest-pose `(translation_m, rotation_quat, scale)` for a cube.
    pub fn cube_rest_trs(&self, cube_idx: usize) -> (Vec3, Quat, Vec3) {
        let c = &self.cubes[cube_idx];
        self.part_rest_trs(c.parent_group, c.origin, c.rotation)
    }

    /// Returns the rest-pose `(translation_m, rotation_quat, scale)` for a procedural mesh part.
    pub fn mesh_rest_trs(&self, mesh_idx: usize) -> (Vec3, Quat, Vec3) {
        let m = &self.meshes[mesh_idx];
        self.part_rest_trs(m.parent_group, m.origin, m.rotation)
    }

    /// Evaluates an animation at `time` (seconds), returning per-group local TRS in glTF meters.
    pub fn evaluate_animation(&self, anim_idx: usize, time: f64) -> Vec<(Vec3, Quat, Vec3)> {
        let mut trs: Vec<(Vec3, Quat, Vec3)> = (0..self.groups.len())
            .map(|i| self.group_rest_trs(i))
            .collect();

        let anim = &self.animations[anim_idx];
        let t = if anim.loop_mode == AnimLoop::Loop && anim.length > 1e-6 {
            time.rem_euclid(anim.length)
        } else {
            time.clamp(0.0, anim.length.max(0.0))
        };

        for track in &anim.tracks {
            if track.keyframes.is_empty() {
                continue;
            }
            let val = eval_track_value(&track.keyframes, anim.loop_mode, anim.length, t);
            let (base_t, base_q, _) = self.group_rest_trs(track.group_index);
            match track.channel {
                AnimChannel::Position => {
                    trs[track.group_index].0 =
                        base_t.add(Vec3::new(val[0] / 16.0, val[1] / 16.0, val[2] / 16.0));
                }
                AnimChannel::Rotation => {
                    let q_anim = euler_deg_zyx_to_quat(val[0], val[1], val[2]);
                    trs[track.group_index].1 = base_q.mul(q_anim).normalize();
                }
                AnimChannel::Scale => {
                    trs[track.group_index].2 = Vec3::from_array(val);
                }
            }
        }
        trs
    }

    /// Computes world-space `Mat4` for every group, cube, and procedural mesh part.
    pub fn compute_world_transforms(
        &self,
        group_trs_override: Option<&[(Vec3, Quat, Vec3)]>,
    ) -> (Vec<Mat4>, Vec<Mat4>, Vec<Mat4>) {
        let mut group_world = vec![Mat4::IDENTITY; self.groups.len()];
        let mut done = vec![false; self.groups.len()];

        fn resolve_group(
            idx: usize,
            model: &Model,
            overrides: Option<&[(Vec3, Quat, Vec3)]>,
            world: &mut [Mat4],
            done: &mut [bool],
        ) -> Mat4 {
            if done[idx] {
                return world[idx];
            }
            let (t, q, s) = overrides
                .map(|ov| ov[idx])
                .unwrap_or_else(|| model.group_rest_trs(idx));
            let local = Mat4::from_trs(t, q, s);
            let mat = match model.groups[idx].parent {
                Some(p) => resolve_group(p, model, overrides, world, done).mul(local),
                None => local,
            };
            world[idx] = mat;
            done[idx] = true;
            mat
        }

        for i in 0..self.groups.len() {
            resolve_group(i, self, group_trs_override, &mut group_world, &mut done);
        }

        let cube_world = (0..self.cubes.len())
            .map(|ci| {
                let (t, q, s) = self.cube_rest_trs(ci);
                let local = Mat4::from_trs(t, q, s);
                match self.cubes[ci].parent_group {
                    Some(g) => group_world[g].mul(local),
                    None => local,
                }
            })
            .collect();

        let mesh_world = (0..self.meshes.len())
            .map(|mi| {
                let (t, q, s) = self.mesh_rest_trs(mi);
                let local = Mat4::from_trs(t, q, s);
                match self.meshes[mi].parent_group {
                    Some(g) => group_world[g].mul(local),
                    None => local,
                }
            })
            .collect();

        (group_world, cube_world, mesh_world)
    }
}

/// Evaluates a sorted, deduplicated keyframe slice at `t` in raw Blockbench channel units.
pub fn eval_track_value(
    kfs: &[Keyframe],
    loop_mode: AnimLoop,
    anim_length: f64,
    t: f64,
) -> [f64; 3] {
    let n = kfs.len();
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 || t <= kfs[0].time {
        return kfs[0].value;
    }
    if t >= kfs[n - 1].time {
        return kfs[n - 1].value;
    }

    let mut idx = 0;
    for i in 0..n - 1 {
        if t >= kfs[i].time && t <= kfs[i + 1].time {
            idx = i;
            break;
        }
    }

    let k1 = &kfs[idx];
    let k2 = &kfs[idx + 1];
    let span = k2.time - k1.time;
    if span <= 1e-9 {
        return k2.value;
    }
    let u = ((t - k1.time) / span).clamp(0.0, 1.0);

    if k1.interp == AnimInterp::CatmullRom || k2.interp == AnimInterp::CatmullRom {
        let closed_loop = loop_mode == AnimLoop::Loop
            && n >= 3
            && kfs[0].time.abs() < 1e-5
            && (kfs[n - 1].time - anim_length).abs() < 1e-4
            && approx_vec3(kfs[0].value, kfs[n - 1].value);

        let p0 = if idx > 0 {
            kfs[idx - 1].value
        } else if closed_loop {
            kfs[n - 2].value
        } else if loop_mode == AnimLoop::Loop {
            kfs[n - 1].value
        } else {
            kfs[0].value
        };

        let p3 = if idx + 2 < n {
            kfs[idx + 2].value
        } else if closed_loop {
            kfs[1].value
        } else if loop_mode == AnimLoop::Loop {
            kfs[0].value
        } else {
            kfs[n - 1].value
        };

        [
            catmull_rom_uniform(p0[0], k1.value[0], k2.value[0], p3[0], u),
            catmull_rom_uniform(p0[1], k1.value[1], k2.value[1], p3[1], u),
            catmull_rom_uniform(p0[2], k1.value[2], k2.value[2], p3[2], u),
        ]
    } else if k1.interp == AnimInterp::Step {
        k1.value
    } else {
        [
            k1.value[0] + (k2.value[0] - k1.value[0]) * u,
            k1.value[1] + (k2.value[1] - k1.value[1]) * u,
            k1.value[2] + (k2.value[2] - k1.value[2]) * u,
        ]
    }
}

fn approx_vec3(a: [f64; 3], b: [f64; 3]) -> bool {
    (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5 && (a[2] - b[2]).abs() < 1e-5
}
