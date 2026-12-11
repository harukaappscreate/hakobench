//! Zero-GPU CPU orthographic multi-view & animation strip rasterizer with smooth/flat PBR shading.

use std::collections::{HashMap, HashSet};

use crate::codec::encode_png;
use crate::math::{Mat4, Vec3};
use crate::model::{AnimLoop, FaceDir, Model};

pub const DIAG_VIEW_LABELS: [&str; 6] = ["ISO", "FRONT", "BACK", "RIGHT", "LEFT", "TOP"];

/// Per-part visibility & occlusion statistics across 6 orthographic views.
#[derive(Debug, Clone)]
pub struct PartVisEntry {
    #[allow(dead_code)]
    pub part_id: u32,
    pub name: String,
    #[allow(dead_code)]
    pub palette_key: Option<String>,
    #[allow(dead_code)]
    pub base_rgb: [u8; 3],
    pub view_px: [u32; 6],
    pub solo_px: [u32; 6],
    pub front_occluder: Option<String>,
    pub overall_occluder: Option<String>,
    pub total_px: u32,
    pub total_solo_px: u32,
}

/// Screen-space adjacency and perceptual color contrast between two distinct parts.
#[derive(Debug, Clone)]
pub struct AdjacentPairStats {
    pub part_a: String,
    pub part_b: String,
    pub palette_a: Option<String>,
    pub palette_b: Option<String>,
    pub border_px: u32,
    #[allow(dead_code)]
    pub rgb_a: [u8; 3],
    #[allow(dead_code)]
    pub rgb_b: [u8; 3],
    pub color_dist: f64,
}

/// Zero-Vision 6-view raster diagnostic output.
#[derive(Debug, Clone)]
pub struct VisualDiag {
    #[allow(dead_code)]
    pub resolution: u32,
    pub parts: Vec<PartVisEntry>,
    pub adjacent_pairs: Vec<AdjacentPairStats>,
    pub front_aspect_wh: f64,
    pub front_symmetry_x: f64,
    pub front_fill_ratio: f64,
}

/// Outline rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlineMode {
    Auto,
    On,
    Off,
}

/// Options for multi-view studio PNG rendering.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub size: u32,
    pub views: u8,
    pub anim: Option<String>,
    pub time: f64,
    pub show_bones: bool,
    pub outline: OutlineMode,
    /// Sun light with cast shadows and a ground plane (preview only; GLB is unchanged).
    pub lit: bool,
}

/// Clean orthographic view with exact foreground mask and transparent background for media matching.
#[derive(Debug, Clone)]
pub struct MatchRenderView {
    pub label: String,
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub mask: Vec<bool>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            size: 512,
            views: 4,
            anim: None,
            time: 0.0,
            show_bones: false,
            outline: OutlineMode::Auto,
            lit: false,
        }
    }
}

pub(crate) enum TriSource {
    Tex(Option<usize>),
    Mat(usize),
}

pub(crate) struct Tri {
    pub(crate) p: [Vec3; 3],
    pub(crate) n: [Vec3; 3],
    pub(crate) uv: [[f64; 2]; 3],
    pub(crate) source: TriSource,
    pub(crate) double_sided: bool,
    pub(crate) part_id: u32,
}

struct ViewSpec {
    label: &'static str,
    dir: Vec3,
    up: Vec3,
}

/// Renders 4-view or 6-view studio PNG bytes for `model`.
pub fn render_views_png(model: &Model, opts: &RenderOptions) -> Result<Vec<u8>, String> {
    if opts.views == VIEWS_REF {
        if opts.anim.is_some() {
            return Err(
                "--views ref renders the rest pose that `project`/`match` use; remove --anim/--time".to_string(),
            );
        }
        return render_reference_sheet_png(model, opts.size);
    }
    let group_trs = if let Some(anim_name) = &opts.anim {
        let idx = model
            .animations
            .iter()
            .position(|a| a.name == *anim_name)
            .ok_or_else(|| format!("animation '{anim_name}' not found"))?;
        Some(model.evaluate_animation(idx, opts.time))
    } else {
        None
    };

    let (group_worlds, cube_worlds, mesh_worlds) =
        model.compute_world_transforms(group_trs.as_deref());
    let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
    let (center, radius) = compute_bounds(&tris);
    let lit_scene = opts.lit.then(|| LitScene::build(&tris, center, radius));

    let view_specs: Vec<ViewSpec> = if opts.views == 6 {
        diag_view_specs().into_iter().collect()
    } else {
        vec![
            ViewSpec {
                label: "ISO",
                dir: Vec3::new(0.65, 0.45, -0.75).normalize(),
                up: Vec3::new(0.0, 1.0, 0.0),
            },
            ViewSpec {
                label: "FRONT",
                dir: Vec3::new(0.0, 0.0, -1.0),
                up: Vec3::new(0.0, 1.0, 0.0),
            },
            ViewSpec {
                label: "SIDE",
                dir: Vec3::new(1.0, 0.0, 0.0),
                up: Vec3::new(0.0, 1.0, 0.0),
            },
            ViewSpec {
                label: "TOP",
                dir: Vec3::new(0.0, 1.0, 0.0),
                up: Vec3::new(0.0, 0.0, 1.0),
            },
        ]
    };

    let cols: u32 = if opts.views == 6 { 3 } else { 2 };
    let rows: u32 = 2;
    let tile = (opts.size / cols).max(48);
    let img_w = tile * cols;
    let img_h = tile * rows;
    let mut canvas = vec![0u8; (img_w as usize) * (img_h as usize) * 4];

    for (vi, spec) in view_specs.iter().enumerate() {
        let col = (vi as u32) % cols;
        let row = (vi as u32) / cols;
        let tile_buf = render_single_view(
            model,
            &tris,
            &group_worlds,
            center,
            radius,
            spec.dir,
            spec.up,
            spec.label,
            opts.show_bones,
            opts.outline,
            tile as usize,
            tile as usize,
            lit_scene.as_ref(),
        );
        blit_tile(
            &mut canvas,
            img_w as usize,
            &tile_buf,
            (col * tile) as usize,
            (row * tile) as usize,
            tile as usize,
            tile as usize,
        );
    }

    for c in 1..cols {
        let x = (c * tile) as usize;
        for y in 0..img_h as usize {
            set_pixel(&mut canvas, img_w as usize, x, y, [154, 167, 184, 255]);
        }
    }
    for r in 1..rows {
        let y = (r * tile) as usize;
        for x in 0..img_w as usize {
            set_pixel(&mut canvas, img_w as usize, x, y, [154, 167, 184, 255]);
        }
    }

    encode_png(img_w, img_h, &canvas)
}

/// Renders one unlabeled ISO view (the catalog preview of `pack`) as RGBA pixels.
pub fn render_preview_rgba(model: &Model, size: u32, lit: bool, outline: OutlineMode) -> Vec<u8> {
    let (group_worlds, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
    let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
    let (center, radius) = compute_bounds(&tris);
    let lit_scene = lit.then(|| LitScene::build(&tris, center, radius));
    render_single_view(
        model,
        &tris,
        &group_worlds,
        center,
        radius,
        Vec3::new(0.65, 0.45, -0.75).normalize(),
        Vec3::new(0.0, 1.0, 0.0),
        "",
        false,
        outline,
        size as usize,
        size as usize,
        lit_scene.as_ref(),
    )
}

/// Draws `text` in the small built-in capital font (2x scale, 8 px per character).
pub fn draw_caption(buf: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &str) {
    draw_label(buf, w, h, x0, y0, text);
}

/// Renders an animation filmstrip PNG (`frames` horizontal ISO tiles with shared framing).
pub fn render_anim_strip_png(
    model: &Model,
    anim_name: &str,
    frames: u32,
    size: u32,
    show_bones: bool,
    outline: OutlineMode,
) -> Result<Vec<u8>, String> {
    if frames == 0 {
        return Err("strip frames must be >= 1".to_string());
    }
    let anim_idx = model
        .animations
        .iter()
        .position(|a| a.name == anim_name)
        .ok_or_else(|| format!("animation '{anim_name}' not found"))?;
    let anim = &model.animations[anim_idx];

    let mut frame_data: Vec<(Vec<Mat4>, Vec<Tri>)> = Vec::with_capacity(frames as usize);
    let mut all_points: Vec<Vec3> = Vec::new();
    for k in 0..frames {
        let t = if frames == 1 || anim.length <= 1e-6 {
            0.0
        } else if anim.loop_mode == AnimLoop::Loop {
            anim.length * (k as f64) / (frames as f64)
        } else {
            anim.length * (k as f64) / ((frames - 1) as f64)
        };
        let trs = model.evaluate_animation(anim_idx, t);
        let (group_worlds, cube_worlds, mesh_worlds) =
            model.compute_world_transforms(Some(&trs));
        let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
        for tri in &tris {
            all_points.extend_from_slice(&tri.p);
        }
        frame_data.push((group_worlds, tris));
    }

    let (center, radius) = compute_bounds_points(&all_points);
    let tile = (size / 2).max(64);
    let img_w = tile * frames;
    let img_h = tile;
    let mut canvas = vec![0u8; (img_w as usize) * (img_h as usize) * 4];

    let dir = Vec3::new(0.65, 0.45, -0.75).normalize();
    let up = Vec3::new(0.0, 1.0, 0.0);

    for (fi, (group_worlds, tris)) in frame_data.iter().enumerate() {
        let label = format!("F{}/{}", fi + 1, frames);
        let tile_buf = render_single_view(
            model,
            tris,
            group_worlds,
            center,
            radius,
            dir,
            up,
            &label,
            show_bones,
            outline,
            tile as usize,
            tile as usize,
            None,
        );
        blit_tile(
            &mut canvas,
            img_w as usize,
            &tile_buf,
            fi * (tile as usize),
            0,
            tile as usize,
            tile as usize,
        );
    }

    for c in 1..frames {
        let x = (c * tile) as usize;
        for y in 0..img_h as usize {
            set_pixel(&mut canvas, img_w as usize, x, y, [154, 167, 184, 255]);
        }
    }

    encode_png(img_w, img_h, &canvas)
}

/// `RenderOptions::views` value for the `--views ref` reference sheet.
pub const VIEWS_REF: u8 = 2;
/// Background of `--views ref` sheets (same flat light gray as `prompts/turnaround_4view.txt`).
pub const REF_SHEET_BG: [u8; 3] = [0xE6, 0xE6, 0xE6];

/// Parses a `--views` value: `4`, `6`, or `ref`.
pub fn parse_views_arg(val: &str) -> Result<u8, String> {
    match val {
        "4" => Ok(4),
        "6" => Ok(6),
        "ref" => Ok(VIEWS_REF),
        _ => Err(format!("invalid --views '{val}' (expected 4, 6 or ref)")),
    }
}

/// Renders the 2x2 reference sheet that `project` / `match` read:
/// TL=FRONT, TR=BACK, BL=RIGHT, BR=LEFT, rest pose, one shared scale,
/// flat light-gray background, no labels, outlines or grid lines.
pub fn render_reference_sheet_png(model: &Model, size: u32) -> Result<Vec<u8>, String> {
    let views = render_cardinal_match_views(model, (size / 2).max(64));
    let tile = views[0].width;
    let img_w = tile * 2;
    let mut canvas = vec![0u8; img_w * img_w * 4];
    for px in canvas.chunks_exact_mut(4) {
        px[..3].copy_from_slice(&REF_SHEET_BG);
        px[3] = 255;
    }
    for (vi, v) in views.iter().enumerate() {
        let (ox, oy) = ((vi % 2) * tile, (vi / 2) * tile);
        for y in 0..v.height {
            for x in 0..v.width {
                let si = (y * v.width + x) * 4;
                let a = v.rgba[si + 3] as u32;
                if a == 0 {
                    continue;
                }
                let di = ((oy + y) * img_w + ox + x) * 4;
                for c in 0..3 {
                    let fg = v.rgba[si + c] as u32;
                    let bg = canvas[di + c] as u32;
                    canvas[di + c] = ((fg * a + bg * (255 - a) + 127) / 255) as u8;
                }
            }
        }
    }
    encode_png(img_w as u32, img_w as u32, &canvas)
}

/// Renders the 4 cardinal orthographic views (`FRONT`, `BACK`, `RIGHT`, `LEFT`) with
/// transparent background (`alpha = 0`), no outlines, and no text overlays.
pub fn render_cardinal_match_views(model: &Model, tile_size: u32) -> [MatchRenderView; 4] {
    let size = tile_size.max(64) as usize;
    let (group_worlds, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
    let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
    let (center, radius) = compute_bounds(&tris);

    let specs = [
        ("FRONT", Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0)),
        ("BACK", Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0)),
        ("RIGHT", Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
        ("LEFT", Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
    ];

    specs.map(|(label, dir, up)| {
        let (rgba, _z_buf, id_buf) =
            rasterize_view(model, &tris, &group_worlds, center, radius, dir, up, size, size, true, None);
        let mask = id_buf.into_iter().map(|id| id != 0).collect();
        MatchRenderView {
            label: label.to_string(),
            width: size,
            height: size,
            rgba,
            mask,
        }
    })
}

pub(crate) fn collect_triangles(model: &Model, cube_worlds: &[Mat4], mesh_worlds: &[Mat4]) -> Vec<Tri> {
    let mut tris = Vec::new();
    let mut next_part_id: u32 = 1;

    for (ci, cube) in model.cubes.iter().enumerate() {
        if !cube.has_visible_faces() {
            continue;
        }
        let pid = next_part_id;
        next_part_id += 1;
        let world = cube_worlds[ci];
        let (min_m, max_m) = cube.local_bounds_m();
        let [x1, y1, z1] = min_m;
        let [x2, y2, z2] = max_m;

        for dir in FaceDir::ALL {
            let Some(face) = cube.faces[dir as usize] else {
                continue;
            };
            let (uv_w, uv_h) = model
                .textures
                .get(face.texture)
                .map(|t| (t.uv_width, t.uv_height))
                .unwrap_or((model.resolution[0] as f64, model.resolution[1] as f64));
            let corners = dir.corners(x1, y1, z1, x2, y2, z2);
            let uv_corners = face.normalized_uv_corners(uv_w, uv_h);

            let wp: [Vec3; 4] = [
                world.transform_point(Vec3::from_array(corners[0])),
                world.transform_point(Vec3::from_array(corners[1])),
                world.transform_point(Vec3::from_array(corners[2])),
                world.transform_point(Vec3::from_array(corners[3])),
            ];
            let local_n = Vec3::from_array(dir.normal());
            let wn = world.transform_dir(local_n).normalize();
            let tex_idx = if face.texture < model.textures.len() {
                Some(face.texture)
            } else {
                None
            };

            for &(i0, i1, i2) in &[(0usize, 2usize, 1usize), (2, 3, 1)] {
                let geom_n = wp[i1].sub(wp[i0]).cross(wp[i2].sub(wp[i0])).normalize();
                let normal = if geom_n.length() > 1e-6 { geom_n } else { wn };
                tris.push(Tri {
                    p: [wp[i0], wp[i1], wp[i2]],
                    n: [normal, normal, normal],
                    uv: [uv_corners[i0], uv_corners[i1], uv_corners[i2]],
                    source: TriSource::Tex(tex_idx),
                    double_sided: true,
                    part_id: pid,
                });
            }
        }
    }

    for (mi, mp) in model.meshes.iter().enumerate() {
        let pid = next_part_id;
        next_part_id += 1;
        let world = mesh_worlds[mi];
        let wp: Vec<Vec3> = mp
            .positions
            .iter()
            .map(|p| world.transform_point(Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64)))
            .collect();
        let wn: Vec<Vec3> = mp
            .normals
            .iter()
            .map(|n| world.transform_dir(Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64)).normalize())
            .collect();

        let textured = match (&mp.uvs, mp.texture) {
            (Some(uvs), Some(ti)) if uvs.len() == mp.positions.len() && ti < model.textures.len() => {
                Some((uvs, ti))
            }
            _ => None,
        };

        for tri in mp.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if let Some((uvs, ti)) = textured {
                tris.push(Tri {
                    p: [wp[i0], wp[i1], wp[i2]],
                    n: [wn[i0], wn[i1], wn[i2]],
                    uv: [
                        [uvs[i0][0] as f64, uvs[i0][1] as f64],
                        [uvs[i1][0] as f64, uvs[i1][1] as f64],
                        [uvs[i2][0] as f64, uvs[i2][1] as f64],
                    ],
                    source: TriSource::Tex(Some(ti)),
                    double_sided: false,
                    part_id: pid,
                });
            } else {
                tris.push(Tri {
                    p: [wp[i0], wp[i1], wp[i2]],
                    n: [wn[i0], wn[i1], wn[i2]],
                    uv: [[0.0, 0.0]; 3],
                    source: TriSource::Mat(mp.material),
                    double_sided: false,
                    part_id: pid,
                });
            }
        }
    }

    tris
}

fn compute_bounds(tris: &[Tri]) -> (Vec3, f64) {
    let mut pts = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        pts.extend_from_slice(&t.p);
    }
    compute_bounds_points(&pts)
}

fn compute_bounds_points(pts: &[Vec3]) -> (Vec3, f64) {
    if pts.is_empty() {
        return (Vec3::ZERO, 0.5);
    }
    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in pts {
        bmin.x = bmin.x.min(p.x);
        bmin.y = bmin.y.min(p.y);
        bmin.z = bmin.z.min(p.z);
        bmax.x = bmax.x.max(p.x);
        bmax.y = bmax.y.max(p.y);
        bmax.z = bmax.z.max(p.z);
    }
    let center = bmin.add(bmax).scale(0.5);
    let mut max_r2 = 0.0_f64;
    for &p in pts {
        let d = p.sub(center);
        max_r2 = max_r2.max(d.dot(d));
    }
    (center, max_r2.sqrt().max(0.05))
}

#[allow(clippy::too_many_arguments)]
fn rasterize_view(
    model: &Model,
    tris: &[Tri],
    _group_worlds: &[Mat4],
    center: Vec3,
    radius: f64,
    dir: Vec3,
    up: Vec3,
    w: usize,
    h: usize,
    transparent_bg: bool,
    lit: Option<&LitScene>,
) -> (Vec<u8>, Vec<f64>, Vec<u32>) {
    let mut rgba = vec![0u8; w * h * 4];
    if !transparent_bg {
        for y in 0..h {
            let t = y as f64 / (h.max(1) as f64);
            let r = (232.0 + (212.0 - 232.0) * t) as u8;
            let g = (237.0 + (220.0 - 237.0) * t) as u8;
            let b = (244.0 + (232.0 - 244.0) * t) as u8;
            for x in 0..w {
                let idx = (y * w + x) * 4;
                rgba[idx] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255;
            }
        }
    }

    let mut z_buf = vec![f64::INFINITY; w * h];
    let mut id_buf = vec![0u32; w * h];

    let cam_dist = radius * 4.0 + 1.0;
    let eye = center.add(dir.scale(cam_dist));
    let view = Mat4::look_at(eye, center, up);
    let half_extent = radius * 1.18;
    let key_light = Vec3::new(0.38, 0.72, 0.58).normalize();
    let fill_light = Vec3::new(-0.55, 0.25, 0.45).normalize();
    let view_dir = Vec3::new(0.0, 0.0, 1.0);
    let half_vec = key_light.add(view_dir).normalize();

    for tri in tris {
        let c0 = view.transform_point(tri.p[0]);
        let c1 = view.transform_point(tri.p[1]);
        let c2 = view.transform_point(tri.p[2]);

        let sx0 = (0.5 + c0.x / (2.0 * half_extent)) * w as f64;
        let sy0 = (0.5 - c0.y / (2.0 * half_extent)) * h as f64;
        let sx1 = (0.5 + c1.x / (2.0 * half_extent)) * w as f64;
        let sy1 = (0.5 - c1.y / (2.0 * half_extent)) * h as f64;
        let sx2 = (0.5 + c2.x / (2.0 * half_extent)) * w as f64;
        let sy2 = (0.5 - c2.y / (2.0 * half_extent)) * h as f64;

        let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
        if area.abs() < 1e-6 {
            continue;
        }
        // Backface cull closed procedural meshes (in Y-down screen space, front CCW triangles have area > 0).
        if !tri.double_sided && area < 0.0 {
            continue;
        }
        let inv_area = 1.0 / area;

        let cn0 = view.transform_dir(tri.n[0]).normalize();
        let cn1 = view.transform_dir(tri.n[1]).normalize();
        let cn2 = view.transform_dir(tri.n[2]).normalize();

        let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
        let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(w as isize - 1).max(0) as usize;
        let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
        let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(h as isize - 1).max(0) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        let z0 = -c0.z;
        let z1 = -c1.z;
        let z2 = -c2.z;

        for py in min_y..=max_y {
            let fy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let w0 = edge_fn(sx1, sy1, sx2, sy2, fx, fy) * inv_area;
                let w1 = edge_fn(sx2, sy2, sx0, sy0, fx, fy) * inv_area;
                let w2 = edge_fn(sx0, sy0, sx1, sy1, fx, fy) * inv_area;
                if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                    continue;
                }

                let depth = w0 * z0 + w1 * z1 + w2 * z2;
                let pidx = py * w + px;
                if depth >= z_buf[pidx] {
                    continue;
                }

                let mut n_cam = cn0
                    .scale(w0)
                    .add(cn1.scale(w1))
                    .add(cn2.scale(w2))
                    .normalize();
                if tri.double_sided && n_cam.z < 0.0 {
                    n_cam = n_cam.scale(-1.0);
                }

                let mut ndotl = n_cam.dot(key_light).max(0.0);
                let mut fill = n_cam.dot(fill_light).max(0.0);
                // Lit preview: world-space sun with cast shadows and sky/ground ambient.
                let lit_shade = lit.map(|ls| {
                    let pw = tri.p[0].scale(w0).add(tri.p[1].scale(w1)).add(tri.p[2].scale(w2));
                    let mut nw = tri.n[0]
                        .scale(w0)
                        .add(tri.n[1].scale(w1))
                        .add(tri.n[2].scale(w2))
                        .normalize();
                    if tri.double_sided && nw.dot(dir) < 0.0 {
                        nw = nw.scale(-1.0);
                    }
                    ls.shade(pw, nw)
                });
                if let Some((sun, _)) = lit_shade {
                    ndotl = sun;
                    fill = 0.0;
                }

                match tri.source {
                    TriSource::Tex(tex_idx) => {
                        let u = w0 * tri.uv[0][0] + w1 * tri.uv[1][0] + w2 * tri.uv[2][0];
                        let v = w0 * tri.uv[0][1] + w1 * tri.uv[1][1] + w2 * tri.uv[2][1];
                        let texel = sample_texture(model, tex_idx, u, v);
                        if texel[3] < 13 {
                            continue;
                        }
                        z_buf[pidx] = depth;
                        id_buf[pidx] = tri.part_id;
                        let is_linear = tex_idx
                            .and_then(|ti| model.textures.get(ti))
                            .map(|t| t.linear_filter)
                            .unwrap_or(false);
                        let shade = if let Some((sun, amb)) = lit_shade {
                            amb + 0.62 * sun
                        } else if is_linear {
                            0.80 + 0.16 * ndotl + 0.04 * fill
                        } else {
                            0.56 + 0.36 * ndotl + 0.08 * fill
                        };
                        let base = pidx * 4;
                        rgba[base] = ((texel[0] as f64 * shade).round()).clamp(0.0, 255.0) as u8;
                        rgba[base + 1] =
                            ((texel[1] as f64 * shade).round()).clamp(0.0, 255.0) as u8;
                        rgba[base + 2] =
                            ((texel[2] as f64 * shade).round()).clamp(0.0, 255.0) as u8;
                        rgba[base + 3] = 255;
                    }
                    TriSource::Mat(mat_idx) => {
                        let mat = &model.materials[mat_idx];
                        if mat.color[3] < 13 {
                            continue;
                        }
                        z_buf[pidx] = depth;
                        id_buf[pidx] = tri.part_id;

                        let diffuse = match lit_shade {
                            Some((sun, amb)) => amb + 0.62 * sun,
                            None => 0.52 + 0.38 * ndotl + 0.10 * fill,
                        };
                        let rough = (mat.roughness as f64).clamp(0.08, 1.0);
                        let shininess = 8.0 + (1.0 - rough) * 56.0;
                        let spec_power = (1.0 - rough * 0.85) * (0.25 + 0.55 * mat.metallic as f64);
                        let spec = n_cam.dot(half_vec).max(0.0).powf(shininess) * spec_power * 255.0;
                        let em_s = mat.emissive_strength as f64 * 0.45;

                        let base = pidx * 4;
                        for c in 0..3 {
                            let base_c = mat.color[c] as f64 * diffuse;
                            let spec_c = if mat.metallic > 0.4 {
                                spec * (0.4 + 0.6 * (mat.color[c] as f64 / 255.0))
                            } else {
                                spec
                            };
                            let em_c = mat.emissive[c] as f64 * em_s;
                            rgba[base + c] = (base_c + spec_c + em_c).round().clamp(0.0, 255.0) as u8;
                        }
                        rgba[base + 3] = 255;
                    }
                }
            }
        }
    }

    if let Some(ls) = lit {
        ls.draw_ground(&mut rgba, &z_buf, view, half_extent, w, h);
    }

    (rgba, z_buf, id_buf)
}

/// Sun, shadow map and ground for `render --lit`.
pub(crate) struct LitScene {
    sun: Vec3,
    light_view: Mat4,
    half: f64,
    res: usize,
    depth: Vec<f64>,
    bias: f64,
    normal_offset: f64,
    ground_y: f64,
    ground_half: f64,
    center: Vec3,
}

impl LitScene {
    const SHADOW_RES: usize = 2048;

    pub(crate) fn build(tris: &[Tri], center: Vec3, radius: f64) -> Self {
        // Sun from the front-right and above, so shadows fall to the back-left where the
        // ISO view can see them.
        let sun = Vec3::new(-0.45, 0.8, -0.4).normalize();
        let eye = center.add(sun.scale(radius * 4.0 + 1.0));
        let light_view = Mat4::look_at(eye, center, Vec3::new(0.0, 1.0, 0.0));
        let half = radius * 2.4 + 1e-6;
        let res = Self::SHADOW_RES;
        let mut depth = vec![f64::INFINITY; res * res];
        let to_px = |c: Vec3| {
            (
                (0.5 + c.x / (2.0 * half)) * res as f64,
                (0.5 - c.y / (2.0 * half)) * res as f64,
                -c.z,
            )
        };
        for tri in tris {
            let (x0, y0, z0) = to_px(light_view.transform_point(tri.p[0]));
            let (x1, y1, z1) = to_px(light_view.transform_point(tri.p[1]));
            let (x2, y2, z2) = to_px(light_view.transform_point(tri.p[2]));
            let area = edge_fn(x0, y0, x1, y1, x2, y2);
            if area.abs() < 1e-9 {
                continue;
            }
            let inv = 1.0 / area;
            let min_x = (x0.min(x1).min(x2).floor() as isize).max(0) as usize;
            let max_x = (x0.max(x1).max(x2).ceil() as isize).min(res as isize - 1).max(0) as usize;
            let min_y = (y0.min(y1).min(y2).floor() as isize).max(0) as usize;
            let max_y = (y0.max(y1).max(y2).ceil() as isize).min(res as isize - 1).max(0) as usize;
            for py in min_y..=max_y {
                let fy = py as f64 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f64 + 0.5;
                    let b0 = edge_fn(x1, y1, x2, y2, fx, fy) * inv;
                    let b1 = edge_fn(x2, y2, x0, y0, fx, fy) * inv;
                    let b2 = edge_fn(x0, y0, x1, y1, fx, fy) * inv;
                    if b0 < -1e-6 || b1 < -1e-6 || b2 < -1e-6 {
                        continue;
                    }
                    let d = b0 * z0 + b1 * z1 + b2 * z2;
                    let i = py * res + px;
                    if d < depth[i] {
                        depth[i] = d;
                    }
                }
            }
        }
        let texel = 2.0 * half / res as f64;
        let ground_y = tris
            .iter()
            .flat_map(|t| t.p.iter().map(|p| p.y))
            .fold(f64::INFINITY, f64::min);
        Self {
            sun,
            light_view,
            half,
            res,
            depth,
            bias: texel * 1.5 + radius * 0.002,
            normal_offset: texel * 1.5,
            ground_y: if ground_y.is_finite() { ground_y } else { 0.0 },
            ground_half: radius * 8.0,
            center,
        }
    }

    /// 1.0 = in the sun, 0.0 = in shadow (3x3 samples for soft edges).
    fn sunlight(&self, p: Vec3) -> f64 {
        let c = self.light_view.transform_point(p);
        let fx = (0.5 + c.x / (2.0 * self.half)) * self.res as f64;
        let fy = (0.5 - c.y / (2.0 * self.half)) * self.res as f64;
        let d = -c.z - self.bias;
        let (mut lit, mut n) = (0.0, 0.0);
        for oy in -1..=1 {
            for ox in -1..=1 {
                let x = fx.floor() as isize + ox;
                let y = fy.floor() as isize + oy;
                n += 1.0;
                if x < 0 || y < 0 || x >= self.res as isize || y >= self.res as isize {
                    lit += 1.0;
                    continue;
                }
                if d <= self.depth[y as usize * self.res + x as usize] {
                    lit += 1.0;
                }
            }
        }
        lit / n
    }

    /// (direct sun 0..1 including shadow, ambient) for a surface point and world normal.
    fn shade(&self, p: Vec3, n: Vec3) -> (f64, f64) {
        let ndl = n.dot(self.sun).max(0.0);
        let s = if ndl > 0.0 {
            self.sunlight(p.add(n.scale(self.normal_offset)))
        } else {
            0.0
        };
        let ambient = 0.36 + 0.18 * (0.5 + 0.5 * n.y);
        (ndl * s, ambient)
    }

    /// Draws the ground plane (with shadows) where nothing nearer was drawn.
    fn draw_ground(
        &self,
        rgba: &mut [u8],
        z_buf: &[f64],
        view: Mat4,
        half_extent: f64,
        w: usize,
        h: usize,
    ) {
        // Camera basis from the view matrix (rows of its rotation part).
        let right = Vec3::new(view.m[0], view.m[4], view.m[8]);
        let up = Vec3::new(view.m[1], view.m[5], view.m[9]);
        let fwd = Vec3::new(-view.m[2], -view.m[6], -view.m[10]);
        if fwd.y.abs() < 1e-6 {
            return;
        }
        let t_eye = Vec3::new(view.m[12], view.m[13], view.m[14]);
        // eye = -(R^T t) for a rigid view matrix.
        let eye = right
            .scale(-t_eye.x)
            .add(up.scale(-t_eye.y))
            .add(fwd.scale(t_eye.z));
        let base = [214.0, 210.0, 200.0];
        for py in 0..h {
            let cy = (0.5 - (py as f64 + 0.5) / h as f64) * 2.0 * half_extent;
            for px in 0..w {
                let cx = ((px as f64 + 0.5) / w as f64 - 0.5) * 2.0 * half_extent;
                let o = eye.add(right.scale(cx)).add(up.scale(cy));
                let t = (self.ground_y - o.y) / fwd.y;
                let pidx = py * w + px;
                if t <= 0.0 || t >= z_buf[pidx] {
                    continue;
                }
                let hit = o.add(fwd.scale(t));
                if (hit.x - self.center.x).abs() > self.ground_half
                    || (hit.z - self.center.z).abs() > self.ground_half
                {
                    continue;
                }
                let s = self.sunlight(hit.add(Vec3::new(0.0, self.normal_offset, 0.0)));
                let k = 0.66 + 0.34 * s;
                let i = pidx * 4;
                for c in 0..3 {
                    rgba[i + c] = (base[c] * k).round().clamp(0.0, 255.0) as u8;
                }
                rgba[i + 3] = 255;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_view(
    model: &Model,
    tris: &[Tri],
    group_worlds: &[Mat4],
    center: Vec3,
    radius: f64,
    dir: Vec3,
    up: Vec3,
    label: &str,
    show_bones: bool,
    outline_mode: OutlineMode,
    w: usize,
    h: usize,
    lit: Option<&LitScene>,
) -> Vec<u8> {
    let (mut rgba, z_buf, id_buf) =
        rasterize_view(model, tris, group_worlds, center, radius, dir, up, w, h, false, lit);
    let cam_dist = radius * 4.0 + 1.0;
    let eye = center.add(dir.scale(cam_dist));
    let view = Mat4::look_at(eye, center, up);
    let half_extent = radius * 1.18;

    let apply_outline = match outline_mode {
        OutlineMode::Off => None,
        OutlineMode::On => Some((0.68, 0.32)),
        OutlineMode::Auto => {
            if model.meshes.is_empty() {
                Some((0.68, 0.32))
            } else {
                Some((0.28, 0.0))
            }
        }
    };

    if let Some((sil_alpha, crease_alpha)) = apply_outline {
        let depth_thresh = radius * 0.08;
        let src_copy = rgba.clone();
        for y in 0..h {
            for x in 0..w {
                let pidx = y * w + x;
                let cid = id_buf[pidx];
                if cid == 0 {
                    continue;
                }
                let d = z_buf[pidx];
                let mut is_silhouette = false;
                let mut is_crease = false;

                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= w || ny >= h {
                        is_silhouette = true;
                        continue;
                    }
                    let nidx = ny * w + nx;
                    let nid = id_buf[nidx];
                    if nid == 0 {
                        is_silhouette = true;
                    } else if crease_alpha > 0.0
                        && nid != cid
                        && (z_buf[nidx] - d).abs() > depth_thresh
                    {
                        is_crease = true;
                    }
                }

                let alpha = if is_silhouette {
                    sil_alpha
                } else if is_crease {
                    crease_alpha
                } else {
                    0.0
                };
                if alpha > 0.0 {
                    let base = pidx * 4;
                    let ink = [31.0, 38.0, 48.0];
                    for c in 0..3 {
                        let v = src_copy[base + c] as f64 * (1.0 - alpha) + ink[c] * alpha;
                        rgba[base + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    if show_bones {
        draw_bones_overlay(&mut rgba, w, h, model, group_worlds, view, half_extent);
    }
    draw_label(&mut rgba, w, h, 8, 8, label);
    rgba
}

fn diag_view_specs() -> [ViewSpec; 6] {
    [
        ViewSpec {
            label: "ISO",
            dir: Vec3::new(0.65, 0.45, -0.75).normalize(),
            up: Vec3::new(0.0, 1.0, 0.0),
        },
        ViewSpec {
            label: "FRONT",
            dir: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::new(0.0, 1.0, 0.0),
        },
        ViewSpec {
            label: "BACK",
            dir: Vec3::new(0.0, 0.0, 1.0),
            up: Vec3::new(0.0, 1.0, 0.0),
        },
        ViewSpec {
            label: "RIGHT",
            dir: Vec3::new(1.0, 0.0, 0.0),
            up: Vec3::new(0.0, 1.0, 0.0),
        },
        ViewSpec {
            label: "LEFT",
            dir: Vec3::new(-1.0, 0.0, 0.0),
            up: Vec3::new(0.0, 1.0, 0.0),
        },
        ViewSpec {
            label: "TOP",
            dir: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::new(0.0, 0.0, 1.0),
        },
    ]
}

struct PartMeta {
    name: String,
    palette_key: Option<String>,
    base_rgb: [u8; 3],
}

fn sample_cube_base_rgb(model: &Model, cube: &crate::model::Cube) -> [u8; 3] {
    let mut sum = [0u64; 3];
    let mut count = 0u64;
    for dir in FaceDir::ALL {
        let Some(face) = cube.faces[dir as usize] else {
            continue;
        };
        let Some(tex) = model.textures.get(face.texture) else {
            continue;
        };
        if tex.width == 0 || tex.height == 0 {
            continue;
        }
        let u0 = (face.uv[0].min(face.uv[2]) / tex.uv_width.max(1.0)).clamp(0.0, 1.0);
        let u1 = (face.uv[0].max(face.uv[2]) / tex.uv_width.max(1.0)).clamp(0.0, 1.0);
        let v0 = (face.uv[1].min(face.uv[3]) / tex.uv_height.max(1.0)).clamp(0.0, 1.0);
        let v1 = (face.uv[1].max(face.uv[3]) / tex.uv_height.max(1.0)).clamp(0.0, 1.0);
        if u1 <= u0 || v1 <= v0 {
            continue;
        }
        let steps = 4usize;
        for sy in 0..steps {
            let v = v0 + (v1 - v0) * ((sy as f64 + 0.5) / steps as f64);
            for sx in 0..steps {
                let u = u0 + (u1 - u0) * ((sx as f64 + 0.5) / steps as f64);
                let px = sample_texture(model, Some(face.texture), u, v);
                if px[3] >= 13 {
                    sum[0] += px[0] as u64;
                    sum[1] += px[1] as u64;
                    sum[2] += px[2] as u64;
                    count += 1;
                }
            }
        }
    }
    if count == 0 {
        [180, 180, 180]
    } else {
        [
            (sum[0] / count) as u8,
            (sum[1] / count) as u8,
            (sum[2] / count) as u8,
        ]
    }
}

fn collect_part_meta(model: &Model) -> Vec<PartMeta> {
    let mut meta = Vec::new();
    for cube in &model.cubes {
        if !cube.has_visible_faces() {
            continue;
        }
        meta.push(PartMeta {
            name: cube.name.clone(),
            palette_key: cube.palette_key.clone(),
            base_rgb: sample_cube_base_rgb(model, cube),
        });
    }
    for mp in &model.meshes {
        let mat = model.materials.get(mp.material);
        let palette_key = mat
            .map(|m| {
                if m.name.is_empty() {
                    format!("mat_{}", mp.material)
                } else {
                    m.name.clone()
                }
            })
            .or_else(|| Some(format!("mat_{}", mp.material)));
        let base_rgb = mat
            .map(|m| [m.color[0], m.color[1], m.color[2]])
            .unwrap_or([180, 180, 180]);
        meta.push(PartMeta {
            name: mp.name.clone(),
            palette_key,
            base_rgb,
        });
    }
    meta
}

fn rgb_distance_redmean(a: [u8; 3], b: [u8; 3]) -> f64 {
    let rmean = (a[0] as f64 + b[0] as f64) * 0.5;
    let dr = a[0] as f64 - b[0] as f64;
    let dg = a[1] as f64 - b[1] as f64;
    let db = a[2] as f64 - b[2] as f64;
    (((2.0 + rmean / 256.0) * dr * dr)
        + 4.0 * dg * dg
        + ((2.0 + (255.0 - rmean) / 256.0) * db * db))
        .sqrt()
}

fn dominant_occluder(counts: &HashMap<u32, u32>, meta: &[PartMeta]) -> Option<String> {
    counts
        .iter()
        .max_by(|(&id_a, &cnt_a), (&id_b, &cnt_b)| cnt_a.cmp(&cnt_b).then_with(|| id_b.cmp(&id_a)))
        .and_then(|(&id, _)| meta.get((id as usize).saturating_sub(1)))
        .map(|m| m.name.clone())
}

/// Runs a 6-view Zero-Vision raster probe to measure per-part visibility, occlusion,
/// adjacent screen-space contrast, and front-view symmetry without rendering PNGs.
/// True for a triangle whose surface is see-through (glass): its material color, or the atlas
/// texel at its UV centroid, has alpha between the MASK cutoff (13) and fully opaque (255).
fn is_see_through_tri(model: &Model, tri: &Tri) -> bool {
    let alpha = match tri.source {
        TriSource::Mat(mat_idx) => model.materials.get(mat_idx).map(|m| m.color[3]),
        TriSource::Tex(Some(ti)) => model.textures.get(ti).and_then(|tex| {
            if tex.width == 0 || tex.height == 0 {
                return None;
            }
            let u = (tri.uv[0][0] + tri.uv[1][0] + tri.uv[2][0]) / 3.0;
            let v = (tri.uv[0][1] + tri.uv[1][1] + tri.uv[2][1]) / 3.0;
            let x = ((u.clamp(0.0, 1.0) * tex.width as f64) as usize).min(tex.width as usize - 1);
            let y = ((v.clamp(0.0, 1.0) * tex.height as f64) as usize).min(tex.height as usize - 1);
            Some(tex.rgba.pixels[(y * tex.width as usize + x) * 4 + 3])
        }),
        TriSource::Tex(None) => None,
    };
    alpha.is_some_and(|a| (13..255).contains(&a))
}

pub fn analyze_visual(model: &Model, tile_size: u32) -> VisualDiag {
    analyze_visual_posed(model, tile_size, None)
}

/// Like `analyze_visual`, with the groups posed as in animation `pose = (index, time_sec)`.
pub fn analyze_visual_posed(model: &Model, tile_size: u32, pose: Option<(usize, f64)>) -> VisualDiag {
    let resolution = tile_size.max(64);
    let w = resolution as usize;
    let h = resolution as usize;

    let posed = pose.map(|(ai, t)| model.evaluate_animation(ai, t));
    let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(posed.as_deref());
    let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
    let meta = collect_part_meta(model);
    let part_count = meta.len();

    if part_count == 0 || tris.is_empty() {
        return VisualDiag {
            resolution,
            parts: Vec::new(),
            adjacent_pairs: Vec::new(),
            front_aspect_wh: 0.0,
            front_symmetry_x: 1.0,
            front_fill_ratio: 0.0,
        };
    }

    let (center, radius) = compute_bounds(&tris);
    let view_specs = diag_view_specs();

    let mut view_px = vec![[0u32; 6]; part_count];
    let mut solo_px = vec![[0u32; 6]; part_count];
    let mut front_occ: Vec<HashMap<u32, u32>> = vec![HashMap::new(); part_count];
    let mut overall_occ: Vec<HashMap<u32, u32>> = vec![HashMap::new(); part_count];
    let mut border_map: HashMap<(u32, u32), u32> = HashMap::new();

    let mut front_aspect_wh = 0.0;
    let mut front_symmetry_x = 1.0;
    let mut front_fill_ratio = 0.0;

    let mut z_buf = vec![f64::INFINITY; w * h];
    let mut id_buf = vec![0u32; w * h];
    let mut seen_stamp = vec![0u32; w * h];

    for (vi, spec) in view_specs.iter().enumerate() {
        z_buf.fill(f64::INFINITY);
        id_buf.fill(0);
        seen_stamp.fill(0);

        let cam_dist = radius * 4.0 + 1.0;
        let eye = center.add(spec.dir.scale(cam_dist));
        let view = Mat4::look_at(eye, center, spec.up);
        let half_extent = radius * 1.18;

        // Pass 1: Z-buffer + ID buffer only. See-through triangles (glass) do not occlude;
        // their fragments are kept and counted as visible if nothing opaque is in front.
        let mut see_through: Vec<(usize, f64, u32)> = Vec::new();
        for tri in &tris {
            let tri_see_through = is_see_through_tri(model, tri);
            let c0 = view.transform_point(tri.p[0]);
            let c1 = view.transform_point(tri.p[1]);
            let c2 = view.transform_point(tri.p[2]);

            let sx0 = (0.5 + c0.x / (2.0 * half_extent)) * w as f64;
            let sy0 = (0.5 - c0.y / (2.0 * half_extent)) * h as f64;
            let sx1 = (0.5 + c1.x / (2.0 * half_extent)) * w as f64;
            let sy1 = (0.5 - c1.y / (2.0 * half_extent)) * h as f64;
            let sx2 = (0.5 + c2.x / (2.0 * half_extent)) * w as f64;
            let sy2 = (0.5 - c2.y / (2.0 * half_extent)) * h as f64;

            let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
            if area.abs() < 1e-6 {
                continue;
            }
            if !tri.double_sided && area < 0.0 {
                continue;
            }
            let inv_area = 1.0 / area;

            let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
            let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(w as isize - 1).max(0) as usize;
            let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
            let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(h as isize - 1).max(0) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let z0 = -c0.z;
            let z1 = -c1.z;
            let z2 = -c2.z;

            for py in min_y..=max_y {
                let fy = py as f64 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f64 + 0.5;
                    let w0 = edge_fn(sx1, sy1, sx2, sy2, fx, fy) * inv_area;
                    let w1 = edge_fn(sx2, sy2, sx0, sy0, fx, fy) * inv_area;
                    let w2 = edge_fn(sx0, sy0, sx1, sy1, fx, fy) * inv_area;
                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }

                    let depth = w0 * z0 + w1 * z1 + w2 * z2;
                    let pidx = py * w + px;
                    if depth >= z_buf[pidx] {
                        continue;
                    }

                    let opaque = match tri.source {
                        TriSource::Tex(tex_idx) => {
                            let u = w0 * tri.uv[0][0] + w1 * tri.uv[1][0] + w2 * tri.uv[2][0];
                            let v = w0 * tri.uv[0][1] + w1 * tri.uv[1][1] + w2 * tri.uv[2][1];
                            sample_texture(model, tex_idx, u, v)[3] >= 13
                        }
                        TriSource::Mat(mat_idx) => model
                            .materials
                            .get(mat_idx)
                            .map(|m| m.color[3] >= 13)
                            .unwrap_or(true),
                    };
                    if opaque && tri_see_through {
                        see_through.push((pidx, depth, tri.part_id));
                    } else if opaque {
                        z_buf[pidx] = depth;
                        id_buf[pidx] = tri.part_id;
                    }
                }
            }
        }

        let mut see_through_seen: HashSet<(usize, u32)> = HashSet::new();
        for &(pidx, depth, pid) in &see_through {
            if depth < z_buf[pidx] && see_through_seen.insert((pidx, pid)) {
                if let Some(counts) = view_px.get_mut((pid - 1) as usize) {
                    counts[vi] += 1;
                }
            }
        }

        // Tally per-part visible pixel counts.
        for &pid in &id_buf {
            if pid > 0 {
                if let Some(counts) = view_px.get_mut((pid - 1) as usize) {
                    counts[vi] += 1;
                }
            }
        }

        // Accumulate border pixels on ISO, FRONT, RIGHT, LEFT views.
        if matches!(vi, 0 | 1 | 3 | 4) {
            for y in 0..h {
                for x in 0..w {
                    let a = id_buf[y * w + x];
                    if a == 0 {
                        continue;
                    }
                    if x + 1 < w {
                        let b = id_buf[y * w + (x + 1)];
                        if b > 0 && a != b {
                            *border_map.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                        }
                    }
                    if y + 1 < h {
                        let b = id_buf[(y + 1) * w + x];
                        if b > 0 && a != b {
                            *border_map.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // Front view silhouette metrics.
        if vi == 1 {
            let mut fg_min_x = usize::MAX;
            let mut fg_max_x = 0usize;
            let mut fg_min_y = usize::MAX;
            let mut fg_max_y = 0usize;
            let mut fg_count = 0u32;

            for y in 0..h {
                for x in 0..w {
                    if id_buf[y * w + x] > 0 {
                        fg_min_x = fg_min_x.min(x);
                        fg_max_x = fg_max_x.max(x);
                        fg_min_y = fg_min_y.min(y);
                        fg_max_y = fg_max_y.max(y);
                        fg_count += 1;
                    }
                }
            }

            if fg_count > 0 {
                let bw = (fg_max_x - fg_min_x + 1) as f64;
                let bh = (fg_max_y - fg_min_y + 1) as f64;
                front_aspect_wh = bw / bh;
                front_fill_ratio = fg_count as f64 / (bw * bh);

                let sym_cp = view.transform_point(Vec3::new(0.0, center.y, center.z));
                let sym_x = (0.5 + sym_cp.x / (2.0 * half_extent)) * w as f64;
                let mut inter = 0u64;
                let mut union = 0u64;
                for y in 0..h {
                    for x in 0..w {
                        let fg_here = id_buf[y * w + x] > 0;
                        let mx = (2.0 * sym_x - (x as f64 + 0.5)).floor() as isize;
                        let fg_mir =
                            mx >= 0 && (mx as usize) < w && id_buf[y * w + mx as usize] > 0;
                        if fg_here && fg_mir {
                            inter += 1;
                        }
                        if fg_here || fg_mir {
                            union += 1;
                        }
                    }
                }
                front_symmetry_x = if union > 0 {
                    inter as f64 / union as f64
                } else {
                    1.0
                };
            }
        }

        // Pass 2: Solo part coverage + occluder attribution.
        for tri in &tris {
            let c0 = view.transform_point(tri.p[0]);
            let c1 = view.transform_point(tri.p[1]);
            let c2 = view.transform_point(tri.p[2]);

            let sx0 = (0.5 + c0.x / (2.0 * half_extent)) * w as f64;
            let sy0 = (0.5 - c0.y / (2.0 * half_extent)) * h as f64;
            let sx1 = (0.5 + c1.x / (2.0 * half_extent)) * w as f64;
            let sy1 = (0.5 - c1.y / (2.0 * half_extent)) * h as f64;
            let sx2 = (0.5 + c2.x / (2.0 * half_extent)) * w as f64;
            let sy2 = (0.5 - c2.y / (2.0 * half_extent)) * h as f64;

            let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
            if area.abs() < 1e-6 {
                continue;
            }
            if !tri.double_sided && area < 0.0 {
                continue;
            }
            let inv_area = 1.0 / area;

            let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
            let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(w as isize - 1).max(0) as usize;
            let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
            let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(h as isize - 1).max(0) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let p_idx = (tri.part_id - 1) as usize;
            for py in min_y..=max_y {
                let fy = py as f64 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f64 + 0.5;
                    let w0 = edge_fn(sx1, sy1, sx2, sy2, fx, fy) * inv_area;
                    let w1 = edge_fn(sx2, sy2, sx0, sy0, fx, fy) * inv_area;
                    let w2 = edge_fn(sx0, sy0, sx1, sy1, fx, fy) * inv_area;
                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }

                    let pidx = py * w + px;
                    if seen_stamp[pidx] == tri.part_id {
                        continue;
                    }
                    let opaque = match tri.source {
                        TriSource::Tex(tex_idx) => {
                            let u = w0 * tri.uv[0][0] + w1 * tri.uv[1][0] + w2 * tri.uv[2][0];
                            let v = w0 * tri.uv[0][1] + w1 * tri.uv[1][1] + w2 * tri.uv[2][1];
                            sample_texture(model, tex_idx, u, v)[3] >= 13
                        }
                        TriSource::Mat(mat_idx) => model
                            .materials
                            .get(mat_idx)
                            .map(|m| m.color[3] >= 13)
                            .unwrap_or(true),
                    };
                    if !opaque {
                        continue;
                    }

                    seen_stamp[pidx] = tri.part_id;
                    solo_px[p_idx][vi] += 1;
                    let vis_id = id_buf[pidx];
                    if vis_id != 0 && vis_id != tri.part_id {
                        *overall_occ[p_idx].entry(vis_id).or_insert(0) += 1;
                        if vi == 1 {
                            *front_occ[p_idx].entry(vis_id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }

    let mut parts = Vec::with_capacity(part_count);
    for i in 0..part_count {
        let total_px: u32 = view_px[i].iter().sum();
        let total_solo_px: u32 = solo_px[i].iter().sum();
        parts.push(PartVisEntry {
            part_id: (i + 1) as u32,
            name: meta[i].name.clone(),
            palette_key: meta[i].palette_key.clone(),
            base_rgb: meta[i].base_rgb,
            view_px: view_px[i],
            solo_px: solo_px[i],
            front_occluder: dominant_occluder(&front_occ[i], &meta),
            overall_occluder: dominant_occluder(&overall_occ[i], &meta),
            total_px,
            total_solo_px,
        });
    }

    let mut adjacent_pairs: Vec<AdjacentPairStats> = border_map
        .into_iter()
        .filter_map(|((id_a, id_b), border_px)| {
            let ma = meta.get((id_a as usize).saturating_sub(1))?;
            let mb = meta.get((id_b as usize).saturating_sub(1))?;
            let color_dist = rgb_distance_redmean(ma.base_rgb, mb.base_rgb);
            Some(AdjacentPairStats {
                part_a: ma.name.clone(),
                part_b: mb.name.clone(),
                palette_a: ma.palette_key.clone(),
                palette_b: mb.palette_key.clone(),
                border_px,
                rgb_a: ma.base_rgb,
                rgb_b: mb.base_rgb,
                color_dist,
            })
        })
        .collect();
    adjacent_pairs.sort_by(|a, b| {
        b.border_px
            .cmp(&a.border_px)
            .then_with(|| a.part_a.cmp(&b.part_a))
            .then_with(|| a.part_b.cmp(&b.part_b))
    });

    VisualDiag {
        resolution,
        parts,
        adjacent_pairs,
        front_aspect_wh,
        front_symmetry_x,
        front_fill_ratio,
    }
}

fn draw_bones_overlay(
    buf: &mut [u8],
    w: usize,
    h: usize,
    model: &Model,
    group_worlds: &[Mat4],
    view: Mat4,
    half_extent: f64,
) {
    let proj: Vec<(isize, isize)> = group_worlds
        .iter()
        .map(|gw| {
            let wp = gw.transform_point(Vec3::ZERO);
            let cp = view.transform_point(wp);
            let sx = ((0.5 + cp.x / (2.0 * half_extent)) * w as f64).round() as isize;
            let sy = ((0.5 - cp.y / (2.0 * half_extent)) * h as f64).round() as isize;
            (sx, sy)
        })
        .collect();

    for (gi, g) in model.groups.iter().enumerate() {
        if let Some(p) = g.parent {
            let (x0, y0) = proj[p];
            let (x1, y1) = proj[gi];
            draw_thick_line(buf, w, h, x0, y0, x1, y1, [230, 57, 70, 255]);
        }
    }

    for &(px, py) in &proj {
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let x = px + dx;
                let y = py + dy;
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    let is_border = dx.abs() == 2 || dy.abs() == 2;
                    let col = if is_border {
                        [31, 38, 48, 255]
                    } else {
                        [255, 204, 0, 255]
                    };
                    set_pixel(buf, w, x as usize, y as usize, col);
                }
            }
        }
    }
}

fn draw_thick_line(
    buf: &mut [u8],
    w: usize,
    h: usize,
    mut x0: isize,
    mut y0: isize,
    x1: isize,
    y1: isize,
    color: [u8; 4],
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        for oy in 0..=1 {
            for ox in 0..=1 {
                let px = x0 + ox;
                let py = y0 + oy;
                if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                    set_pixel(buf, w, px as usize, py as usize, color);
                }
            }
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[inline]
pub(crate) fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

pub(crate) fn sample_texture(model: &Model, tex_idx: Option<usize>, u: f64, v: f64) -> [u8; 4] {
    let Some(ti) = tex_idx else {
        return [205, 210, 218, 255];
    };
    let tex = &model.textures[ti];
    if tex.width == 0 || tex.height == 0 {
        return [205, 210, 218, 255];
    }
    let w = tex.width as usize;
    let h = tex.height as usize;
    if tex.linear_filter && w > 1 && h > 1 {
        let fx = u.clamp(0.0, 1.0) * (w - 1) as f64;
        let fy = v.clamp(0.0, 1.0) * (h - 1) as f64;
        let x0 = (fx.floor() as usize).min(w - 1);
        let y0 = (fy.floor() as usize).min(h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let p00 = (y0 * w + x0) * 4;
        let p10 = (y0 * w + x1) * 4;
        let p01 = (y1 * w + x0) * 4;
        let p11 = (y1 * w + x1) * 4;
        let mut out = [0u8; 4];
        for c in 0..4 {
            let v0 = tex.rgba.pixels[p00 + c] as f64 * (1.0 - tx)
                + tex.rgba.pixels[p10 + c] as f64 * tx;
            let v1 = tex.rgba.pixels[p01 + c] as f64 * (1.0 - tx)
                + tex.rgba.pixels[p11 + c] as f64 * tx;
            out[c] = (v0 * (1.0 - ty) + v1 * ty).round().clamp(0.0, 255.0) as u8;
        }
        return out;
    }
    let tx = ((u.clamp(0.0, 0.999_999)) * w as f64).floor() as usize;
    let ty = ((v.clamp(0.0, 0.999_999)) * h as f64).floor() as usize;
    let idx = (ty * w + tx) * 4;
    [
        tex.rgba.pixels[idx],
        tex.rgba.pixels[idx + 1],
        tex.rgba.pixels[idx + 2],
        tex.rgba.pixels[idx + 3],
    ]
}

fn blit_tile(
    dst: &mut [u8],
    dst_w: usize,
    src: &[u8],
    ox: usize,
    oy: usize,
    tw: usize,
    th: usize,
) {
    for y in 0..th {
        let src_start = y * tw * 4;
        let dst_start = ((oy + y) * dst_w + ox) * 4;
        dst[dst_start..dst_start + tw * 4].copy_from_slice(&src[src_start..src_start + tw * 4]);
    }
}

fn set_pixel(buf: &mut [u8], w: usize, x: usize, y: usize, color: [u8; 4]) {
    let idx = (y * w + x) * 4;
    buf[idx..idx + 4].copy_from_slice(&color);
}

pub(crate) fn draw_label(buf: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &str) {
    let scale = 2usize;
    let mut cx = x0;
    for ch in text.bytes() {
        let rows = glyph_3x5(ch.to_ascii_uppercase());
        for (ry, row_bits) in rows.iter().enumerate() {
            for rx in 0..3 {
                if (row_bits >> (2 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry * scale + sy;
                            if px < w && py < h {
                                set_pixel(buf, w, px, py, [52, 64, 82, 255]);
                            }
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
    }
}

fn glyph_3x5(ch: u8) -> [u8; 5] {
    match ch {
        b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
        b'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
        b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        b'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
        b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        b'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        b'N' => [0b110, 0b101, 0b101, 0b101, 0b101],
        b'O' => [0b010, 0b101, 0b101, 0b101, 0b010],
        b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
        b'Q' => [0b010, 0b101, 0b101, 0b111, 0b011],
        b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
        b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        b'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        b'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        b'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        b'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        b'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        b'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
        b'0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        b'2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        b'3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        b'5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        b'6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        b'7' => [0b111, 0b001, 0b001, 0b010, 0b010],
        b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        b'9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        b'/' => [0b001, 0b001, 0b010, 0b100, 0b100],
        b'.' => [0b000, 0b000, 0b000, 0b000, 0b010],
        b':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        b'-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        b'%' => [0b101, 0b001, 0b010, 0b100, 0b101],
        b'_' => [0b000, 0b000, 0b000, 0b000, 0b111],
        _ => [0; 5],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::decode_png;

    #[test]
    fn test_lit_render_casts_shadows_and_flat_render_is_unchanged() {
        let src = r##"{ "name": "tower", "palette": { "w": "#cccccc" },
            "parts": [ { "name": "tower", "from": [0, 0, 0], "size": [8, 16, 8], "color": "w" } ] }"##;
        let model = crate::input::parse_ai_json(src, false).unwrap();
        let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
        let tris = collect_triangles(&model, &cube_worlds, &mesh_worlds);
        let (center, radius) = compute_bounds(&tris);
        let lit = LitScene::build(&tris, center, radius);
        // World space is in meters (16 units = 1 m). Sun comes from (-x, +y, -z): the
        // shadow falls toward +x/+z, about 12 units long.
        let m = |x: f64, y: f64, z: f64| Vec3::new(x / 16.0, y / 16.0, z / 16.0);
        assert!(lit.sunlight(m(10.0, 0.05, 9.0)) < 0.5, "behind the tower is shaded");
        assert!(lit.sunlight(m(-10.0, 0.05, -10.0)) > 0.99, "in front of it is sunny");
        assert!(lit.sunlight(m(4.0, 16.05, 4.0)) > 0.99, "the roof is not self-shadowed");

        let flat = render_views_png(&model, &RenderOptions::default()).unwrap();
        let again = render_views_png(&model, &RenderOptions::default()).unwrap();
        assert_eq!(flat, again);
        let lit_png = render_views_png(
            &model,
            &RenderOptions {
                lit: true,
                ..RenderOptions::default()
            },
        )
        .unwrap();
        assert_ne!(flat, lit_png);
        let img = decode_png(&lit_png).unwrap();
        assert!(img.width > 0);
    }

    #[test]
    fn test_render_lowpoly_smooth_and_strip() {
        let src = r##"{
            "name": "cone_bot",
            "palette": { "red": "#d4186c", "gold": { "color": "#e9c35b", "metallic": 0.9, "roughness": 0.2 } },
            "groups": [{ "name": "root" }],
            "parts": [
                { "name": "body", "group": "root", "shape": "lathe", "profile": [[4,0],[3,5],[0,7]], "smooth": true, "color": "red" },
                { "name": "orb", "group": "root", "shape": "sphere", "anchor": { "above": "body" }, "r": 1.5, "color": "gold" }
            ],
            "animations": [{
                "name": "sway", "length": 1.0, "loop": "loop",
                "tracks": { "root": { "rot": [[0,[0,0,-8]],[0.5,[0,0,8]],[1,[0,0,-8]]] } }
            }]
        }"##;
        let model = crate::input::parse_ai_json(src, true).unwrap();
        let png = render_views_png(&model, &RenderOptions::default()).unwrap();
        let img = decode_png(&png).unwrap();
        assert_eq!(img.width, 512);
        let strip = render_anim_strip_png(&model, "sway", 4, 256, true, OutlineMode::Auto).unwrap();
        let simg = decode_png(&strip).unwrap();
        assert_eq!(simg.width, 512);
        assert_eq!(simg.height, 128);
    }
}
