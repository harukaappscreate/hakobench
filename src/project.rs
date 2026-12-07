//! Zero-GPU orthographic UV projection & multi-view texture atlas baking.

use std::collections::{HashMap, VecDeque};

use crate::codec::{decode_image_file, encode_png, RgbaImage};
use crate::math::{Mat4, Vec3};
use crate::media_match::{
    bbox_of_mask, detect_2x2_layout, detect_2x2_side_order_from_raw, downsample_image,
    extract_foreground_mask, rgb_dist_redmean, split_2x2,
};
use crate::model::{FaceDir, Model, Texture};

const ZBUF_SIZE: usize = 512;
const SWATCH_STRIP_H: usize = 32;
const SWATCH_SIZE: usize = 16;
const QUAD_PAD: usize = 12;
const FG_DILATE_PX: usize = 8;
const CHART_GUTTER: usize = 4;

/// Which cardinal views participate in projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectMode {
    Auto,
    Front,
    FrontBack,
    FourView,
}

/// How projected textures are mapped to mesh UVs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeMode {
    Atlas,
    Direct,
}

/// How world-space orthographics align with each reference panel's foreground bbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    Bbox,
    Height,
}

/// Side panel ordering on 2x2 sheets (`BL`, `BR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SideOrder {
    Auto,
    LeftRight,
    RightLeft,
}

/// Configuration for `run_project`.
#[derive(Debug, Clone)]
pub struct ProjectOptions {
    pub mode: ProjectMode,
    pub bake: BakeMode,
    pub fit: FitMode,
    pub side_order: SideOrder,
    pub align: bool,
    pub erode_px: usize,
    pub atlas_size: u32,
    pub tile_size: u32,
    pub min_dot: f64,
    pub bg_tol: f64,
    pub parts_filter: Option<Vec<String>>,
    pub exclude_parts: Option<Vec<String>>,
    pub occluder_pad: usize,
    pub color_guard: f64,
    pub guard_exempt: Option<Vec<String>>,
}

impl Default for ProjectOptions {
    fn default() -> Self {
        Self {
            mode: ProjectMode::Auto,
            bake: BakeMode::Atlas,
            fit: FitMode::Bbox,
            side_order: SideOrder::Auto,
            align: true,
            erode_px: 2,
            atlas_size: 1024,
            tile_size: 512,
            min_dot: 0.25,
            bg_tol: 28.0,
            parts_filter: None,
            exclude_parts: None,
            occluder_pad: 0,
            color_guard: 0.0,
            guard_exempt: None,
        }
    }
}

/// Summary statistics from a projection pass.
#[derive(Debug, Clone)]
pub struct ProjectReport {
    pub layout: String,
    pub bake_mode: String,
    pub side_order: Option<String>,
    pub views_used: Vec<String>,
    pub atlas_size: [u32; 2],
    pub chart_count: usize,
    pub total_triangles: usize,
    pub view_triangles: [usize; 4], // FRONT, BACK, RIGHT, LEFT
    pub fallback_triangles: usize,
    pub skipped_triangles: usize,
    pub projected_pct: f64,
    pub view_iou_before: [f64; 4],
    pub view_iou_after: [f64; 4],
    pub atlas_png: Vec<u8>,
}

struct PreparedView {
    bw: usize,
    bh: usize,
    aspect_wh: f64,
    crop_fg: Vec<bool>,
    dilated_rgb: Vec<[u8; 3]>,
    fg_fade: Vec<f32>,
    fg_accept: Vec<bool>, // ZBUF_SIZE x ZBUF_SIZE aligned to (u_ref, v_ref) in [-0.05, 1.05]
}

impl PreparedView {
    fn sample_rgb(&self, u: f64, v: f64) -> [f64; 3] {
        let fx = u.clamp(0.0, 1.0) * (self.bw - 1) as f64;
        let fy = v.clamp(0.0, 1.0) * (self.bh - 1) as f64;
        let x0 = (fx.floor() as usize).min(self.bw - 1);
        let y0 = (fy.floor() as usize).min(self.bh - 1);
        let x1 = (x0 + 1).min(self.bw - 1);
        let y1 = (y0 + 1).min(self.bh - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let c00 = self.dilated_rgb[y0 * self.bw + x0];
        let c10 = self.dilated_rgb[y0 * self.bw + x1];
        let c01 = self.dilated_rgb[y1 * self.bw + x0];
        let c11 = self.dilated_rgb[y1 * self.bw + x1];
        let mut out = [0.0; 3];
        for c in 0..3 {
            let v0 = c00[c] as f64 * (1.0 - tx) + c10[c] as f64 * tx;
            let v1 = c01[c] as f64 * (1.0 - tx) + c11[c] as f64 * tx;
            out[c] = v0 * (1.0 - ty) + v1 * ty;
        }
        out
    }

    fn sample_fade(&self, u: f64, v: f64) -> f32 {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 0.0;
        }
        let fx = u * (self.bw - 1) as f64;
        let fy = v * (self.bh - 1) as f64;
        let x0 = (fx.floor() as usize).min(self.bw - 1);
        let y0 = (fy.floor() as usize).min(self.bh - 1);
        let x1 = (x0 + 1).min(self.bw - 1);
        let y1 = (y0 + 1).min(self.bh - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let f00 = self.fg_fade[y0 * self.bw + x0];
        let f10 = self.fg_fade[y0 * self.bw + x1];
        let f01 = self.fg_fade[y1 * self.bw + x0];
        let f11 = self.fg_fade[y1 * self.bw + x1];
        let a = f00 * (1.0 - tx) + f10 * tx;
        let b = f01 * (1.0 - tx) + f11 * tx;
        a * (1.0 - ty) + b * ty
    }

    fn sample_fg_mask(&self, u: f64, v: f64) -> bool {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return false;
        }
        let ix = (u * (self.bw - 1) as f64).round().clamp(0.0, (self.bw - 1) as f64) as usize;
        let iy = (v * (self.bh - 1) as f64).round().clamp(0.0, (self.bh - 1) as f64) as usize;
        self.crop_fg[iy * self.bw + ix]
    }
}

struct WorldTri {
    p: [Vec3; 3],
    double_sided: bool,
    is_excluded: bool,
    mat_rgb: [u8; 3],
}

#[derive(Clone, Copy)]
struct ViewAlign {
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
}

impl Default for ViewAlign {
    fn default() -> Self {
        Self {
            sx: 1.0,
            sy: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

struct ViewProjData {
    dir: Vec3,
    view_mat: Mat4,
    m_min_x: f64,
    m_max_x: f64,
    m_max_y: f64,
    target_w: f64,
    m_h: f64,
    cx_mid: f64,
    model_aspect: f64,
    align: ViewAlign,
    z_buf: Vec<f64>,
    excl_z_buf: Vec<f64>,
    excl_rgb_buf: Vec<[u8; 3]>,
    excl_mask: Vec<bool>,
}

impl ViewProjData {
    fn base_uv_depth(&self, p: Vec3, fit: FitMode) -> (f64, f64, f64) {
        let c = self.view_mat.transform_point(p);
        let u = match fit {
            FitMode::Bbox => (c.x - self.m_min_x) / (self.m_max_x - self.m_min_x).max(1e-6),
            FitMode::Height => 0.5 + (c.x - self.cx_mid) / self.target_w.max(1e-6),
        };
        let v = (self.m_max_y - c.y) / self.m_h.max(1e-6);
        (u, v, -c.z)
    }

    fn project_uv_depth(&self, p: Vec3, fit: FitMode) -> (f64, f64, f64) {
        let (u0, v0, z) = self.base_uv_depth(p, fit);
        let u = (u0 - 0.5) * self.align.sx + 0.5 + self.align.tx;
        let v = (v0 - 0.5) * self.align.sy + 0.5 + self.align.ty;
        (u, v, z)
    }
}

/// Bakes reference media orthographic views onto `model.meshes` via a UV atlas texture.
pub fn run_project(
    media_path: &str,
    model: &mut Model,
    opts: &ProjectOptions,
) -> Result<ProjectReport, String> {
    let raw = decode_image_file(media_path)?;
    let is_2x2 = detect_2x2_layout(&raw, opts.bg_tol);

    let (layout_str, side_order_str, prep_views): (String, Option<String>, [Option<PreparedView>; 4]) =
        if is_2x2 {
            let quads = split_2x2(&raw);
            let bl_is_right = match opts.side_order {
                SideOrder::Auto => detect_2x2_side_order_from_raw(&quads, opts.bg_tol, model),
                SideOrder::LeftRight => false,
                SideOrder::RightLeft => true,
            };
            let side_desc = if bl_is_right {
                "BL=RIGHT, BR=LEFT"
            } else {
                "BL=LEFT, BR=RIGHT"
            };
            let p_front = prepare_view(&quads[0], opts.bg_tol, opts.erode_px);
            let p_back = prepare_view(&quads[1], opts.bg_tol, opts.erode_px);
            let (p_right, p_left) = if bl_is_right {
                (
                    prepare_view(&quads[2], opts.bg_tol, opts.erode_px),
                    prepare_view(&quads[3], opts.bg_tol, opts.erode_px),
                )
            } else {
                (
                    prepare_view(&quads[3], opts.bg_tol, opts.erode_px),
                    prepare_view(&quads[2], opts.bg_tol, opts.erode_px),
                )
            };
            (
                "image_2x2".to_string(),
                Some(side_desc.to_string()),
                [p_front, p_back, p_right, p_left],
            )
        } else {
            let p_front = prepare_view(&raw, opts.bg_tol, opts.erode_px);
            ("image_single".to_string(), None, [p_front, None, None, None])
        };

    let candidate_views: Vec<usize> = match (opts.mode, is_2x2) {
        (ProjectMode::Front, _) | (_, false) => vec![0],
        (ProjectMode::FrontBack, true) => vec![0, 1],
        (ProjectMode::FourView, true) | (ProjectMode::Auto, true) => vec![0, 1, 2, 3],
    };

    let filters = normalize_filter_list(&opts.parts_filter);
    let excludes = normalize_filter_list(&opts.exclude_parts);
    let guard_exempts = normalize_filter_list(&opts.guard_exempt);

    let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
    let (world_tris, center, model_radius) =
        collect_world_tris(model, &cube_worlds, &mesh_worlds, excludes.as_deref());

    let view_dirs = [
        Vec3::new(0.0, 0.0, -1.0), // FRONT
        Vec3::new(0.0, 0.0, 1.0),  // BACK
        Vec3::new(1.0, 0.0, 0.0),  // RIGHT
        Vec3::new(-1.0, 0.0, 0.0), // LEFT
    ];
    let view_names = ["FRONT", "BACK", "RIGHT", "LEFT"];
    let up = Vec3::new(0.0, 1.0, 0.0);

    let mut view_data: Vec<ViewProjData> = Vec::with_capacity(4);
    let mut view_iou_before = [0.0f64; 4];
    let mut view_iou_after = [0.0f64; 4];

    for vi in 0..4 {
        let dir = view_dirs[vi];
        let cam_dist = model_radius * 4.0 + 1.0;
        let eye = center.add(dir.scale(cam_dist));
        let view_mat = Mat4::look_at(eye, center, up);

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for tri in &world_tris {
            for p in &tri.p {
                let c = view_mat.transform_point(*p);
                min_x = min_x.min(c.x);
                max_x = max_x.max(c.x);
                min_y = min_y.min(c.y);
                max_y = max_y.max(c.y);
            }
        }
        if !min_x.is_finite() {
            min_x = -0.5;
            max_x = 0.5;
            min_y = -0.5;
            max_y = 0.5;
        }
        let m_w = (max_x - min_x).max(1e-5);
        let m_h = (max_y - min_y).max(1e-5);
        let cx_mid = (min_x + max_x) * 0.5;
        let ref_aspect = prep_views[vi].as_ref().map(|p| p.aspect_wh).unwrap_or(1.0);
        let target_w = (m_h * ref_aspect).max(1e-5);

        let mut vd = ViewProjData {
            dir,
            view_mat,
            m_min_x: min_x,
            m_max_x: max_x,
            m_max_y: max_y,
            target_w,
            m_h,
            cx_mid,
            model_aspect: m_w / m_h,
            align: ViewAlign::default(),
            z_buf: Vec::new(),
            excl_z_buf: Vec::new(),
            excl_rgb_buf: Vec::new(),
            excl_mask: Vec::new(),
        };

        if candidate_views.contains(&vi) {
            if let Some(pv) = &prep_views[vi] {
                let (iou0, iou1, best_align) =
                    align_view_transform(&world_tris, &vd, pv, opts.fit, opts.align);
                vd.align = best_align;
                view_iou_before[vi] = round3(iou0);
                view_iou_after[vi] = round3(iou1);
            }
        }
        view_data.push(vd);
    }

    // Decide final active views (Auto gates side views on silhouette IoU and aspect match).
    let mut active_views: Vec<usize> = Vec::new();
    for &vi in &candidate_views {
        let Some(pv) = &prep_views[vi] else {
            continue;
        };
        if opts.mode == ProjectMode::Auto && vi >= 2 {
            let aspect_diff = (pv.aspect_wh - view_data[vi].model_aspect).abs();
            if view_iou_after[vi] < 0.58 || aspect_diff > 0.22 {
                continue;
            }
        }
        active_views.push(vi);
    }
    if active_views.is_empty() && prep_views[0].is_some() {
        active_views.push(0);
    }

    for &vi in &active_views {
        view_data[vi].z_buf = vec![f64::INFINITY; ZBUF_SIZE * ZBUF_SIZE];
        view_data[vi].excl_z_buf = vec![f64::INFINITY; ZBUF_SIZE * ZBUF_SIZE];
        view_data[vi].excl_rgb_buf = vec![[0u8; 3]; ZBUF_SIZE * ZBUF_SIZE];
        view_data[vi].excl_mask = vec![false; ZBUF_SIZE * ZBUF_SIZE];
        rasterize_depth_buffer(&world_tris, &mut view_data[vi], opts.fit, opts.occluder_pad);
    }

    let views_used: Vec<String> = active_views
        .iter()
        .map(|&vi| view_names[vi].to_string())
        .collect();

    let (
        bake_mode_str,
        atlas_size,
        chart_count,
        total_triangles,
        view_triangles,
        fallback_triangles,
        skipped_triangles,
        atlas_png,
    ) = match opts.bake {
        BakeMode::Atlas => run_atlas_bake(
            model,
            &mesh_worlds,
            &prep_views,
            &view_data,
            &active_views,
            model_radius,
            opts,
            filters.as_deref(),
            excludes.as_deref(),
            guard_exempts.as_deref(),
        )?,
        BakeMode::Direct => run_direct_bake(
            model,
            &mesh_worlds,
            &prep_views,
            &view_data,
            &active_views,
            model_radius,
            opts,
            filters.as_deref(),
            excludes.as_deref(),
        )?,
    };

    let proj_sum: usize = view_triangles.iter().sum();
    let active_total = total_triangles.saturating_sub(skipped_triangles).max(1);
    let projected_pct = (proj_sum as f64 * 100.0) / active_total as f64;

    Ok(ProjectReport {
        layout: layout_str,
        bake_mode: bake_mode_str,
        side_order: side_order_str,
        views_used,
        atlas_size,
        chart_count,
        total_triangles,
        view_triangles,
        fallback_triangles,
        skipped_triangles,
        projected_pct,
        view_iou_before,
        view_iou_after,
        atlas_png,
    })
}

fn prepare_view(raw: &RgbaImage, bg_tol: f64, erode_px: usize) -> Option<PreparedView> {
    let img = if raw.width > 1024 || raw.height > 1024 {
        downsample_image(raw, 1024)
    } else {
        raw.clone()
    };
    let w = img.width as usize;
    let h = img.height as usize;
    let (mask, bg_rgb) = extract_foreground_mask(&img, bg_tol);
    let [rx0, ry0, rx1, ry1] = bbox_of_mask(&mask, w, h)?;
    let bw = (rx1 - rx0 + 1).max(2);
    let bh = (ry1 - ry0 + 1).max(2);
    let aspect_wh = bw as f64 / bh as f64;

    let mut crop_fg = vec![false; bw * bh];
    let mut crop_rgb = vec![[128u8; 3]; bw * bh];
    let mut dist_to_bg = vec![u16::MAX; bw * bh];
    let mut queue = VecDeque::new();

    for dy in 0..bh {
        for dx in 0..bw {
            let sx = rx0 + dx;
            let sy = ry0 + dy;
            let sidx = sy * w + sx;
            let di = dy * bw + dx;
            if mask[sidx] {
                crop_fg[di] = true;
                let sb = sidx * 4;
                crop_rgb[di] = [img.pixels[sb], img.pixels[sb + 1], img.pixels[sb + 2]];
                if sx == 0 || sy == 0 || sx + 1 >= w || sy + 1 >= h {
                    dist_to_bg[di] = 1;
                    queue.push_back((dx, dy));
                }
            } else {
                dist_to_bg[di] = 0;
                queue.push_back((dx, dy));
            }
        }
    }

    while let Some((x, y)) = queue.pop_front() {
        let d = dist_to_bg[y * bw + x];
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= bw || ny >= bh {
                continue;
            }
            let ni = ny * bw + nx;
            if dist_to_bg[ni] > d.saturating_add(1) {
                dist_to_bg[ni] = d.saturating_add(1);
                queue.push_back((nx, ny));
            }
        }
    }

    // Separable sliding window max on `dist_to_bg` over radius `erode_px + 1` to preserve thin features.
    let mut seed_fg = crop_fg.clone();
    if erode_px > 0 {
        let win_r = erode_px + 1;
        let max_dist_local = local_max_2d(&dist_to_bg, bw, bh, win_r);
        let halo_thresh = bg_tol * 2.4;
        for i in 0..(bw * bh) {
            if !crop_fg[i] {
                continue;
            }
            let d = dist_to_bg[i] as usize;
            let lmax = max_dist_local[i] as usize;
            if d <= erode_px && lmax > erode_px {
                seed_fg[i] = false;
            } else if d == 1 && rgb_euclid(crop_rgb[i], bg_rgb) < halo_thresh && lmax > 1 {
                seed_fg[i] = false;
            }
        }
    }

    // Multi-source BFS color dilation from eroded interior `seed_fg` across the whole view crop.
    let mut filled = seed_fg.clone();
    let mut dilated_rgb = crop_rgb;
    let mut cqueue = VecDeque::new();
    for y in 0..bh {
        for x in 0..bw {
            if filled[y * bw + x] {
                cqueue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = cqueue.pop_front() {
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= bw || ny >= bh {
                continue;
            }
            let ni = ny * bw + nx;
            if filled[ni] {
                continue;
            }
            let mut sum = [0u32; 3];
            let mut cnt = 0u32;
            for (ax, ay) in [
                (nx.wrapping_sub(1), ny),
                (nx + 1, ny),
                (nx, ny.wrapping_sub(1)),
                (nx, ny + 1),
            ] {
                if ax < bw && ay < bh {
                    let ai = ay * bw + ax;
                    if filled[ai] {
                        sum[0] += dilated_rgb[ai][0] as u32;
                        sum[1] += dilated_rgb[ai][1] as u32;
                        sum[2] += dilated_rgb[ai][2] as u32;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                dilated_rgb[ni] = [
                    (sum[0] / cnt) as u8,
                    (sum[1] / cnt) as u8,
                    (sum[2] / cnt) as u8,
                ];
                filled[ni] = true;
                cqueue.push_back((nx, ny));
            }
        }
    }

    let fg_fade: Vec<f32> = (0..(bw * bh))
        .map(|i| {
            if !crop_fg[i] {
                0.0
            } else {
                (dist_to_bg[i] as f32 / 4.0).clamp(0.0, 1.0)
            }
        })
        .collect();

    let fg_accept = build_dilated_accept_mask(&crop_fg, bw, bh);

    Some(PreparedView {
        bw,
        bh,
        aspect_wh,
        crop_fg,
        dilated_rgb,
        fg_fade,
        fg_accept,
    })
}

fn local_max_2d(grid: &[u16], w: usize, h: usize, radius: usize) -> Vec<u16> {
    let mut tmp = vec![0u16; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut mx = 0u16;
            for xi in x0..=x1 {
                mx = mx.max(grid[row + xi]);
            }
            tmp[row + x] = mx;
        }
    }
    let mut out = vec![0u16; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut mx = 0u16;
            for yi in y0..=y1 {
                mx = mx.max(tmp[yi * w + x]);
            }
            out[y * w + x] = mx;
        }
    }
    out
}

fn align_view_transform(
    world_tris: &[WorldTri],
    vd: &ViewProjData,
    pv: &PreparedView,
    fit: FitMode,
    enable_align: bool,
) -> (f64, f64, ViewAlign) {
    const EVAL_N: usize = 64;
    const FINAL_N: usize = 96;

    let model_96 = rasterize_model_silhouette(world_tris, vd, fit, FINAL_N);
    let ref_96 = resample_ref_silhouette(pv, FINAL_N);
    let iou_before = eval_affine_iou(&model_96, &ref_96, FINAL_N, ViewAlign::default());

    if !enable_align {
        return (iou_before, iou_before, ViewAlign::default());
    }

    let model_64 = rasterize_model_silhouette(world_tris, vd, fit, EVAL_N);
    let ref_64 = resample_ref_silhouette(pv, EVAL_N);

    let mut best_align = ViewAlign::default();
    let mut best_score = eval_affine_iou(&model_64, &ref_64, EVAL_N, best_align);

    for sx in [0.92, 0.96, 1.00, 1.04, 1.08] {
        for sy in [0.94, 0.98, 1.00, 1.02, 1.06] {
            for tx in [-0.06, -0.03, 0.0, 0.03, 0.06] {
                for ty in [-0.04, -0.02, 0.0, 0.02, 0.04] {
                    let cand = ViewAlign { sx, sy, tx, ty };
                    let iou = eval_affine_iou(&model_64, &ref_64, EVAL_N, cand);
                    let reg = 0.06 * ((sx - 1.0).abs() + (sy - 1.0).abs() + tx.abs() + ty.abs());
                    let score = iou - reg;
                    if score > best_score {
                        best_score = score;
                        best_align = cand;
                    }
                }
            }
        }
    }

    let center_a = best_align;
    for dsx in [-0.02, -0.01, 0.0, 0.01, 0.02] {
        for dsy in [-0.02, -0.01, 0.0, 0.01, 0.02] {
            for dtx in [-0.01, 0.0, 0.01] {
                for dty in [-0.01, 0.0, 0.01] {
                    let cand = ViewAlign {
                        sx: (center_a.sx + dsx).clamp(0.88, 1.12),
                        sy: (center_a.sy + dsy).clamp(0.88, 1.12),
                        tx: (center_a.tx + dtx).clamp(-0.08, 0.08),
                        ty: (center_a.ty + dty).clamp(-0.08, 0.08),
                    };
                    let iou = eval_affine_iou(&model_64, &ref_64, EVAL_N, cand);
                    let reg =
                        0.06 * ((cand.sx - 1.0).abs() + (cand.sy - 1.0).abs() + cand.tx.abs() + cand.ty.abs());
                    let score = iou - reg;
                    if score > best_score {
                        best_score = score;
                        best_align = cand;
                    }
                }
            }
        }
    }

    let iou_after = eval_affine_iou(&model_96, &ref_96, FINAL_N, best_align);
    if iou_after <= iou_before + 0.002 {
        (iou_before, iou_before, ViewAlign::default())
    } else {
        (iou_before, iou_after, best_align)
    }
}

fn rasterize_model_silhouette(
    tris: &[WorldTri],
    vd: &ViewProjData,
    fit: FitMode,
    n: usize,
) -> Vec<bool> {
    let mut mask = vec![false; n * n];
    for tri in tris {
        let (u0, v0, _) = vd.base_uv_depth(tri.p[0], fit);
        let (u1, v1, _) = vd.base_uv_depth(tri.p[1], fit);
        let (u2, v2, _) = vd.base_uv_depth(tri.p[2], fit);
        let sx0 = u0 * n as f64;
        let sy0 = v0 * n as f64;
        let sx1 = u1 * n as f64;
        let sy1 = v1 * n as f64;
        let sx2 = u2 * n as f64;
        let sy2 = v2 * n as f64;
        let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
        if area.abs() < 1e-6 || (!tri.double_sided && area < 0.0) {
            continue;
        }
        let inv_area = 1.0 / area;
        let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
        let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(n as isize - 1).max(0) as usize;
        let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
        let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(n as isize - 1).max(0) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        for py in min_y..=max_y {
            let fy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let w0 = edge_fn(sx1, sy1, sx2, sy2, fx, fy) * inv_area;
                let w1 = edge_fn(sx2, sy2, sx0, sy0, fx, fy) * inv_area;
                let w2 = edge_fn(sx0, sy0, sx1, sy1, fx, fy) * inv_area;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    mask[py * n + px] = true;
                }
            }
        }
    }
    mask
}

fn resample_ref_silhouette(pv: &PreparedView, n: usize) -> Vec<bool> {
    let mut out = vec![false; n * n];
    for y in 0..n {
        let v = (y as f64 + 0.5) / n as f64;
        for x in 0..n {
            let u = (x as f64 + 0.5) / n as f64;
            out[y * n + x] = pv.sample_fg_mask(u, v);
        }
    }
    out
}

fn eval_affine_iou(model_mask: &[bool], ref_mask: &[bool], n: usize, align: ViewAlign) -> f64 {
    let mut inter = 0usize;
    let mut union = 0usize;
    let inv_sx = 1.0 / align.sx.max(1e-4);
    let inv_sy = 1.0 / align.sy.max(1e-4);

    for gy in 0..n {
        let v_ref = (gy as f64 + 0.5) / n as f64;
        let v0 = (v_ref - 0.5 - align.ty) * inv_sy + 0.5;
        let my_valid = (0.0..1.0).contains(&v0);
        let my = if my_valid {
            ((v0 * n as f64).floor() as usize).min(n - 1)
        } else {
            0
        };
        for gx in 0..n {
            let r = ref_mask[gy * n + gx];
            let m = if my_valid {
                let u_ref = (gx as f64 + 0.5) / n as f64;
                let u0 = (u_ref - 0.5 - align.tx) * inv_sx + 0.5;
                if (0.0..1.0).contains(&u0) {
                    let mx = ((u0 * n as f64).floor() as usize).min(n - 1);
                    model_mask[my * n + mx]
                } else {
                    false
                }
            } else {
                false
            };
            if r || m {
                union += 1;
                if r && m {
                    inter += 1;
                }
            }
        }
    }
    if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    }
}

struct ChartPlan {
    mesh_idx: usize,
    tri_indices: Vec<usize>,
    u_axis: Vec3,
    v_axis: Vec3,
    min_u: f64,
    min_v: f64,
    span_u: f64,
    span_v: f64,
    px_x: usize,
    px_y: usize,
    px_w: usize,
    px_h: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_atlas_bake(
    model: &mut Model,
    mesh_worlds: &[Mat4],
    prep_views: &[Option<PreparedView>; 4],
    view_data: &[ViewProjData],
    active_views: &[usize],
    model_radius: f64,
    opts: &ProjectOptions,
    filters: Option<&[String]>,
    excludes: Option<&[String]>,
    guard_exempts: Option<&[String]>,
) -> Result<(String, [u32; 2], usize, usize, [usize; 4], usize, usize, Vec<u8>), String> {
    let atlas_sz = opts.atlas_size.clamp(512, 2048) as usize;
    let mut charts: Vec<ChartPlan> = Vec::new();
    let mut total_triangles = 0usize;
    let mut skipped_triangles = 0usize;
    let mut active_meshes: Vec<bool> = vec![false; model.meshes.len()];

    for (mi, mp) in model.meshes.iter().enumerate() {
        let tri_cnt = mp.indices.len() / 3;
        total_triangles += tri_cnt;
        if !should_project_part(&mp.name, filters, excludes) {
            skipped_triangles += tri_cnt;
            continue;
        }
        if tri_cnt == 0 {
            continue;
        }
        active_meshes[mi] = true;
        extract_mesh_charts(mi, mp, &mut charts);
    }

    if charts.is_empty() {
        return run_direct_bake(
            model,
            mesh_worlds,
            prep_views,
            view_data,
            active_views,
            model_radius,
            opts,
            filters,
            excludes,
        );
    }

    pack_charts_optimal(&mut charts, atlas_sz);

    let tex_len = atlas_sz * atlas_sz;
    let mut sum_rgb = vec![[0.0f64; 3]; tex_len];
    let mut sum_w = vec![0.0f64; tex_len];
    let mut covered = vec![false; tex_len];
    let mut owner_mesh = vec![usize::MAX; tex_len];

    let mesh_count = model.meshes.len();
    let mut clean_samples: Vec<Vec<[u8; 3]>> = vec![Vec::new(); mesh_count];
    let mut per_mesh_tri_uvs: Vec<Vec<[[f32; 2]; 3]>> = model
        .meshes
        .iter()
        .map(|mp| vec![[[0.0, 0.0]; 3]; mp.indices.len() / 3])
        .collect();
    let mut view_triangles = [0usize; 4];
    let mut fallback_triangles = 0usize;

    for chart in &charts {
        let mi = chart.mesh_idx;
        let mp = &model.meshes[mi];
        let world = mesh_worlds[mi];
        let mat_rgb = model
            .materials
            .get(mp.material)
            .map(|m| [m.color[0], m.color[1], m.color[2]])
            .unwrap_or([204, 204, 204]);
        let active_guard = if opts.color_guard <= 0.0
            || guard_exempts
                .map(|g| {
                    let ln = mp.name.to_lowercase();
                    g.iter().any(|pat| ln.contains(pat))
                })
                .unwrap_or(false)
        {
            0.0
        } else {
            opts.color_guard
        };

        for &ti in &chart.tri_indices {
            let i0 = mp.indices[ti * 3] as usize;
            let i1 = mp.indices[ti * 3 + 1] as usize;
            let i2 = mp.indices[ti * 3 + 2] as usize;

            let lp = [
                Vec3::new(mp.positions[i0][0] as f64, mp.positions[i0][1] as f64, mp.positions[i0][2] as f64),
                Vec3::new(mp.positions[i1][0] as f64, mp.positions[i1][1] as f64, mp.positions[i1][2] as f64),
                Vec3::new(mp.positions[i2][0] as f64, mp.positions[i2][1] as f64, mp.positions[i2][2] as f64),
            ];
            let wp = [
                world.transform_point(lp[0]),
                world.transform_point(lp[1]),
                world.transform_point(lp[2]),
            ];
            let wn = [
                world.transform_dir(Vec3::new(mp.normals[i0][0] as f64, mp.normals[i0][1] as f64, mp.normals[i0][2] as f64)).normalize(),
                world.transform_dir(Vec3::new(mp.normals[i1][0] as f64, mp.normals[i1][1] as f64, mp.normals[i1][2] as f64)).normalize(),
                world.transform_dir(Vec3::new(mp.normals[i2][0] as f64, mp.normals[i2][1] as f64, mp.normals[i2][2] as f64)).normalize(),
            ];

            let mut sx = [0.0f64; 3];
            let mut sy = [0.0f64; 3];
            for k in 0..3 {
                let u_m = lp[k].dot(chart.u_axis);
                let v_m = lp[k].dot(chart.v_axis);
                let nu = ((u_m - chart.min_u) / chart.span_u.max(1e-6)).clamp(0.0, 1.0);
                let nv = ((v_m - chart.min_v) / chart.span_v.max(1e-6)).clamp(0.0, 1.0);
                sx[k] = chart.px_x as f64 + 0.5 + nu * (chart.px_w.saturating_sub(1) as f64);
                sy[k] = chart.px_y as f64 + 0.5 + nv * (chart.px_h.saturating_sub(1) as f64);
                per_mesh_tri_uvs[mi][ti][k] = [
                    (sx[k] / atlas_sz as f64) as f32,
                    (sy[k] / atlas_sz as f64) as f32,
                ];
            }

            // Track dominant view at triangle centroid for reporting.
            let c_pos = wp[0].add(wp[1]).add(wp[2]).scale(1.0 / 3.0);
            let c_nrm = wp[1].sub(wp[0]).cross(wp[2].sub(wp[0])).normalize();
            if let Some(best_vi) = pick_best_view_for_sample(
                c_pos,
                c_nrm,
                prep_views,
                view_data,
                active_views,
                model_radius,
                opts.fit,
                opts.occluder_pad,
                mat_rgb,
                active_guard,
            ) {
                view_triangles[best_vi] += 1;
            } else {
                fallback_triangles += 1;
            }

            let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
            let min_px = (sx[0].min(sx[1]).min(sx[2]).floor() as isize).max(chart.px_x as isize) as usize;
            let max_px = (sx[0].max(sx[1]).max(sx[2]).ceil() as isize)
                .min((chart.px_x + chart.px_w) as isize - 1).max(0) as usize;
            let min_py = (sy[0].min(sy[1]).min(sy[2]).floor() as isize).max(chart.px_y as isize) as usize;
            let max_py = (sy[0].max(sy[1]).max(sy[2]).ceil() as isize)
                .min((chart.px_y + chart.px_h) as isize - 1).max(0) as usize;

            let mut any_texel = false;
            if area.abs() >= 1e-4 && min_px <= max_px && min_py <= max_py {
                let inv_area = 1.0 / area;
                for py in min_py..=max_py {
                    let fy = py as f64 + 0.5;
                    for px in min_px..=max_px {
                        let fx = px as f64 + 0.5;
                        let mut w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], fx, fy) * inv_area;
                        let mut w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], fx, fy) * inv_area;
                        let mut w2 = edge_fn(sx[0], sy[0], sx[1], sy[1], fx, fy) * inv_area;
                        if w0 < -0.02 || w1 < -0.02 || w2 < -0.02 {
                            continue;
                        }
                        w0 = w0.max(0.0);
                        w1 = w1.max(0.0);
                        w2 = w2.max(0.0);
                        let ws = (w0 + w1 + w2).max(1e-9);
                        w0 /= ws;
                        w1 /= ws;
                        w2 /= ws;

                        let pos = wp[0].scale(w0).add(wp[1].scale(w1)).add(wp[2].scale(w2));
                        let nrm = wn[0].scale(w0).add(wn[1].scale(w1)).add(wn[2].scale(w2)).normalize();
                        let tidx = py * atlas_sz + px;
                        accumulate_texel(
                            tidx,
                            mi,
                            pos,
                            nrm,
                            prep_views,
                            view_data,
                            active_views,
                            model_radius,
                            opts.fit,
                            opts.occluder_pad,
                            mat_rgb,
                            active_guard,
                            &mut sum_rgb,
                            &mut sum_w,
                            &mut covered,
                            &mut owner_mesh,
                            &mut clean_samples,
                        );
                        any_texel = true;
                    }
                }
            }

            // Guarantee micro triangles still seed texels at their vertices.
            if !any_texel {
                for k in 0..3 {
                    let px = (sx[k].floor() as isize)
                        .clamp(chart.px_x as isize, (chart.px_x + chart.px_w) as isize - 1) as usize;
                    let py = (sy[k].floor() as isize)
                        .clamp(chart.px_y as isize, (chart.px_y + chart.px_h) as isize - 1) as usize;
                    let tidx = py * atlas_sz + px;
                    accumulate_texel(
                        tidx,
                        mi,
                        wp[k],
                        wn[k],
                        prep_views,
                        view_data,
                        active_views,
                        model_radius,
                        opts.fit,
                        opts.occluder_pad,
                        mat_rgb,
                        active_guard,
                        &mut sum_rgb,
                        &mut sum_w,
                        &mut covered,
                        &mut owner_mesh,
                        &mut clean_samples,
                    );
                }
            }
        }
    }

    // Pass 2: Compute tone-matched fallback per MeshPart & resolve final atlas pixels.
    let mut fallback_rgb = vec![[204.0f64, 204.0, 204.0]; mesh_count];
    for (mi, mp) in model.meshes.iter().enumerate() {
        let mat_c = model
            .materials
            .get(mp.material)
            .map(|m| [m.color[0] as f64, m.color[1] as f64, m.color[2] as f64])
            .unwrap_or([204.0, 204.0, 204.0]);
        if clean_samples[mi].len() >= 16 {
            let med = median_rgb(&clean_samples[mi]);
            fallback_rgb[mi] = [
                med[0] * 0.75 + mat_c[0] * 0.25,
                med[1] * 0.75 + mat_c[1] * 0.25,
                med[2] * 0.75 + mat_c[2] * 0.25,
            ];
        } else {
            fallback_rgb[mi] = mat_c;
        }
    }

    let mut atlas_pixels = vec![0u8; tex_len * 4];
    for px in atlas_pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[180, 180, 180, 255]);
    }
    for i in 0..tex_len {
        if !covered[i] {
            continue;
        }
        let mi = owner_mesh[i];
        let fb = if mi < mesh_count {
            fallback_rgb[mi]
        } else {
            [204.0, 204.0, 204.0]
        };
        let w = sum_w[i];
        let alpha = (w / 0.25).clamp(0.0, 1.0);
        let pr = if w > 1e-6 {
            [sum_rgb[i][0] / w, sum_rgb[i][1] / w, sum_rgb[i][2] / w]
        } else {
            fb
        };
        let b = i * 4;
        for c in 0..3 {
            let v = pr[c] * alpha + fb[c] * (1.0 - alpha);
            atlas_pixels[b + c] = v.round().clamp(0.0, 255.0) as u8;
        }
        atlas_pixels[b + 3] = 255;
    }

    // 4-pixel gutter bleed around covered chart interiors to eliminate seam lines.
    let mut bleed_mask = covered;
    for _pass in 0..CHART_GUTTER {
        let prev_mask = bleed_mask.clone();
        let prev_px = atlas_pixels.clone();
        for y in 0..atlas_sz {
            for x in 0..atlas_sz {
                let i = y * atlas_sz + x;
                if prev_mask[i] {
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut cnt = 0u32;
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < atlas_sz && ny < atlas_sz {
                        let ni = ny * atlas_sz + nx;
                        if prev_mask[ni] {
                            let nb = ni * 4;
                            sum[0] += prev_px[nb] as u32;
                            sum[1] += prev_px[nb + 1] as u32;
                            sum[2] += prev_px[nb + 2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let b = i * 4;
                    atlas_pixels[b] = (sum[0] / cnt) as u8;
                    atlas_pixels[b + 1] = (sum[1] / cnt) as u8;
                    atlas_pixels[b + 2] = (sum[2] / cnt) as u8;
                    atlas_pixels[b + 3] = 255;
                    bleed_mask[i] = true;
                }
            }
        }
    }

    let atlas_png = encode_png(atlas_sz as u32, atlas_sz as u32, &atlas_pixels)?;
    let atlas_tex_idx = model.textures.len();
    model.textures.push(Texture {
        name: "baked_atlas.png".to_string(),
        width: atlas_sz as u32,
        height: atlas_sz as u32,
        uv_width: atlas_sz as f64,
        uv_height: atlas_sz as f64,
        png_bytes: atlas_png.clone(),
        rgba: RgbaImage {
            width: atlas_sz as u32,
            height: atlas_sz as u32,
            pixels: atlas_pixels,
        },
        linear_filter: true,
    });

    // Write unshared per-triangle UVs onto target MeshParts preserving smooth normals.
    for (mi, mp) in model.meshes.iter_mut().enumerate() {
        if !active_meshes[mi] {
            continue;
        }
        let tri_cnt = mp.indices.len() / 3;
        let mut new_pos = Vec::with_capacity(tri_cnt * 3);
        let mut new_nrm = Vec::with_capacity(tri_cnt * 3);
        let mut new_uvs = Vec::with_capacity(tri_cnt * 3);
        let mut new_idx = Vec::with_capacity(tri_cnt * 3);

        for (ti, tri) in mp.indices.chunks_exact(3).enumerate() {
            let base = new_pos.len() as u32;
            for c in 0..3 {
                let vi = tri[c] as usize;
                new_pos.push(mp.positions[vi]);
                new_nrm.push(mp.normals[vi]);
                new_uvs.push(per_mesh_tri_uvs[mi][ti][c]);
            }
            new_idx.extend_from_slice(&[base, base + 1, base + 2]);
        }

        mp.positions = new_pos;
        mp.normals = new_nrm;
        mp.indices = new_idx;
        mp.uvs = Some(new_uvs);
        mp.texture = Some(atlas_tex_idx);
    }

    Ok((
        "atlas".to_string(),
        [atlas_sz as u32, atlas_sz as u32],
        charts.len(),
        total_triangles,
        view_triangles,
        fallback_triangles,
        skipped_triangles,
        atlas_png,
    ))
}

fn is_excluded_prop_bleed(sampled: [f64; 3], mat_rgb: [u8; 3], excl_rgb: [u8; 3]) -> bool {
    let m = [mat_rgb[0] as f64, mat_rgb[1] as f64, mat_rgb[2] as f64];
    let e = [excl_rgb[0] as f64, excl_rgb[1] as f64, excl_rgb[2] as f64];
    let dem = [e[0] - m[0], e[1] - m[1], e[2] - m[2]];
    let len2 = dem[0] * dem[0] + dem[1] * dem[1] + dem[2] * dem[2];
    if len2 < 2500.0 {
        return false;
    }
    let dsm = [sampled[0] - m[0], sampled[1] - m[1], sampled[2] - m[2]];
    let t = (dsm[0] * dem[0] + dsm[1] * dem[1] + dsm[2] * dem[2]) / len2;
    if !(0.35..=1.25).contains(&t) {
        return false;
    }
    let tc = t.clamp(0.0, 1.0);
    let px = m[0] + tc * dem[0] - sampled[0];
    let py = m[1] + tc * dem[1] - sampled[1];
    let pz = m[2] + tc * dem[2] - sampled[2];
    let perp = (px * px + py * py + pz * pz).sqrt();
    perp < 30.0
}

fn color_guard_factor(rgb: [f64; 3], mat_rgb: [u8; 3], guard: f64) -> f64 {
    if guard <= 0.0 {
        return 1.0;
    }
    let su8 = [
        rgb[0].round().clamp(0.0, 255.0) as u8,
        rgb[1].round().clamp(0.0, 255.0) as u8,
        rgb[2].round().clamp(0.0, 255.0) as u8,
    ];
    let d = rgb_dist_redmean(su8, mat_rgb);
    let hi = guard * 1.15;
    if d >= hi {
        0.0
    } else {
        let lo = guard * 0.85;
        if d <= lo {
            1.0
        } else {
            (hi - d) / (hi - lo).max(1e-6)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_texel(
    tidx: usize,
    mi: usize,
    pos: Vec3,
    nrm: Vec3,
    prep_views: &[Option<PreparedView>; 4],
    view_data: &[ViewProjData],
    active_views: &[usize],
    model_radius: f64,
    fit: FitMode,
    occluder_pad: usize,
    mat_rgb: [u8; 3],
    active_guard: f64,
    sum_rgb: &mut [[f64; 3]],
    sum_w: &mut [f64],
    covered: &mut [bool],
    owner_mesh: &mut [usize],
    clean_samples: &mut [Vec<[u8; 3]>],
) {
    covered[tidx] = true;
    owner_mesh[tidx] = mi;

    let mut local_rgb = [0.0f64; 3];
    let mut local_w = 0.0f64;

    for &vi in active_views {
        let Some(pv) = &prep_views[vi] else {
            continue;
        };
        let vd = &view_data[vi];
        let dot = nrm.dot(vd.dir);
        if dot <= 0.08 {
            continue;
        }
        let (u_ref, v_ref, depth) = vd.project_uv_depth(pos, fit);
        if !(-0.02..=1.02).contains(&u_ref) || !(-0.02..=1.02).contains(&v_ref) {
            continue;
        }
        let zx = ((u_ref + 0.05) / 1.10 * ZBUF_SIZE as f64)
            .floor()
            .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
        let zy = ((v_ref + 0.05) / 1.10 * ZBUF_SIZE as f64)
            .floor()
            .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
        let zidx = zy * ZBUF_SIZE + zx;
        let bias = model_radius * (0.012 + 0.018 * (1.0 - dot).max(0.0));
        if depth > vd.z_buf[zidx] + bias {
            continue;
        }
        let fade = pv.sample_fade(u_ref, v_ref);
        if fade <= 0.05 {
            continue;
        }
        let rgb = pv.sample_rgb(u_ref, v_ref);
        if occluder_pad > 0
            && vd.excl_mask[zidx]
            && depth > vd.excl_z_buf[zidx] + bias * 0.5
            && is_excluded_prop_bleed(rgb, mat_rgb, vd.excl_rgb_buf[zidx])
        {
            continue;
        }
        let guard_f = color_guard_factor(rgb, mat_rgb, active_guard);
        if guard_f <= 0.01 {
            continue;
        }
        let view_wt = if vi < 2 { 1.0 } else { 0.85 };
        let w = dot.powf(3.5) * (fade as f64) * view_wt * guard_f;
        local_rgb[0] += rgb[0] * w;
        local_rgb[1] += rgb[1] * w;
        local_rgb[2] += rgb[2] * w;
        local_w += w;
    }

    if local_w > sum_w[tidx] {
        sum_rgb[tidx] = local_rgb;
        sum_w[tidx] = local_w;
    }
    if local_w >= 0.35 && clean_samples[mi].len() < 4096 {
        clean_samples[mi].push([
            (local_rgb[0] / local_w).round().clamp(0.0, 255.0) as u8,
            (local_rgb[1] / local_w).round().clamp(0.0, 255.0) as u8,
            (local_rgb[2] / local_w).round().clamp(0.0, 255.0) as u8,
        ]);
    }
}

#[allow(clippy::too_many_arguments)]
fn pick_best_view_for_sample(
    pos: Vec3,
    nrm: Vec3,
    prep_views: &[Option<PreparedView>; 4],
    view_data: &[ViewProjData],
    active_views: &[usize],
    model_radius: f64,
    fit: FitMode,
    occluder_pad: usize,
    mat_rgb: [u8; 3],
    active_guard: f64,
) -> Option<usize> {
    let mut best_vi = None;
    let mut best_w = 0.15;
    for &vi in active_views {
        let Some(pv) = &prep_views[vi] else {
            continue;
        };
        let vd = &view_data[vi];
        let dot = nrm.dot(vd.dir);
        if dot <= 0.12 {
            continue;
        }
        let (u_ref, v_ref, depth) = vd.project_uv_depth(pos, fit);
        if !(-0.02..=1.02).contains(&u_ref) || !(-0.02..=1.02).contains(&v_ref) {
            continue;
        }
        let zx = ((u_ref + 0.05) / 1.10 * ZBUF_SIZE as f64)
            .floor()
            .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
        let zy = ((v_ref + 0.05) / 1.10 * ZBUF_SIZE as f64)
            .floor()
            .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
        let zidx = zy * ZBUF_SIZE + zx;
        let bias = model_radius * (0.012 + 0.018 * (1.0 - dot).max(0.0));
        if depth > vd.z_buf[zidx] + bias {
            continue;
        }
        let fade = pv.sample_fade(u_ref, v_ref);
        if fade <= 0.1 {
            continue;
        }
        let rgb = pv.sample_rgb(u_ref, v_ref);
        if occluder_pad > 0
            && vd.excl_mask[zidx]
            && depth > vd.excl_z_buf[zidx] + bias * 0.5
            && is_excluded_prop_bleed(rgb, mat_rgb, vd.excl_rgb_buf[zidx])
        {
            continue;
        }
        let guard_f = color_guard_factor(rgb, mat_rgb, active_guard);
        if guard_f <= 0.01 {
            continue;
        }
        let w = dot * (fade as f64) * guard_f;
        if w > best_w {
            best_w = w;
            best_vi = Some(vi);
        }
    }
    best_vi
}

fn median_rgb(samples: &[[u8; 3]]) -> [f64; 3] {
    let n = samples.len();
    let mut rs: Vec<u8> = samples.iter().map(|c| c[0]).collect();
    let mut gs: Vec<u8> = samples.iter().map(|c| c[1]).collect();
    let mut bs: Vec<u8> = samples.iter().map(|c| c[2]).collect();
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    [rs[n / 2] as f64, gs[n / 2] as f64, bs[n / 2] as f64]
}

fn bucket_axes(b: usize) -> (Vec3, Vec3, Vec3) {
    match b {
        0 => (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),   // +X
        1 => (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)),   // -X
        2 => (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0)),    // +Y
        3 => (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, -1.0, 0.0)),  // -Y
        4 => (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),  // +Z (BACK)
        _ => (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, -1.0)),  // -Z (FRONT)
    }
}

fn extract_mesh_charts(mesh_idx: usize, mp: &crate::model::MeshPart, out: &mut Vec<ChartPlan>) {
    let tri_cnt = mp.indices.len() / 3;
    let mut buckets: [Vec<usize>; 6] = Default::default();

    for ti in 0..tri_cnt {
        let i0 = mp.indices[ti * 3] as usize;
        let i1 = mp.indices[ti * 3 + 1] as usize;
        let i2 = mp.indices[ti * 3 + 2] as usize;
        let p0 = Vec3::new(mp.positions[i0][0] as f64, mp.positions[i0][1] as f64, mp.positions[i0][2] as f64);
        let p1 = Vec3::new(mp.positions[i1][0] as f64, mp.positions[i1][1] as f64, mp.positions[i1][2] as f64);
        let p2 = Vec3::new(mp.positions[i2][0] as f64, mp.positions[i2][1] as f64, mp.positions[i2][2] as f64);
        let fn_loc = p1.sub(p0).cross(p2.sub(p0));
        let ax = fn_loc.x.abs();
        let ay = fn_loc.y.abs();
        let az = fn_loc.z.abs();
        let b = if ax >= ay && ax >= az {
            if fn_loc.x >= 0.0 { 0 } else { 1 }
        } else if ay >= az {
            if fn_loc.y >= 0.0 { 2 } else { 3 }
        } else if fn_loc.z >= 0.0 {
            4
        } else {
            5
        };
        buckets[b].push(ti);
    }

    // Map position vertex keys to find connected islands within each bucket.
    let mut vkey_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut vert_to_key = vec![0usize; mp.positions.len()];
    for (vi, p) in mp.positions.iter().enumerate() {
        let k = (
            (p[0] as f64 * 10000.0).round() as i64,
            (p[1] as f64 * 10000.0).round() as i64,
            (p[2] as f64 * 10000.0).round() as i64,
        );
        let next = vkey_map.len();
        let id = *vkey_map.entry(k).or_insert(next);
        vert_to_key[vi] = id;
    }

    for (b, tri_list) in buckets.iter().enumerate() {
        if tri_list.is_empty() {
            continue;
        }
        let mut vk_to_tris: HashMap<usize, Vec<usize>> = HashMap::new();
        for (local_i, &ti) in tri_list.iter().enumerate() {
            for c in 0..3 {
                let vk = vert_to_key[mp.indices[ti * 3 + c] as usize];
                vk_to_tris.entry(vk).or_default().push(local_i);
            }
        }
        let mut visited = vec![false; tri_list.len()];
        let (u_axis, v_axis, n_axis) = bucket_axes(b);
        for start in 0..tri_list.len() {
            if visited[start] {
                continue;
            }
            let mut island = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(cur) = q.pop_front() {
                let ti = tri_list[cur];
                island.push(ti);
                for c in 0..3 {
                    let vk = vert_to_key[mp.indices[ti * 3 + c] as usize];
                    if let Some(nbrs) = vk_to_tris.get(&vk) {
                        for &ni in nbrs {
                            if !visited[ni] {
                                visited[ni] = true;
                                q.push_back(ni);
                            }
                        }
                    }
                }
            }
            split_island_nonoverlap(
                mesh_idx,
                mp,
                island,
                u_axis,
                v_axis,
                n_axis,
                0,
                out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn split_island_nonoverlap(
    mesh_idx: usize,
    mp: &crate::model::MeshPart,
    island: Vec<usize>,
    u_axis: Vec3,
    v_axis: Vec3,
    n_axis: Vec3,
    depth: usize,
    out: &mut Vec<ChartPlan>,
) {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_area = 0.0f64;

    let mut tri_2d: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(island.len());
    for &ti in &island {
        let mut us = [0.0; 3];
        let mut vs = [0.0; 3];
        for c in 0..3 {
            let p = mp.positions[mp.indices[ti * 3 + c] as usize];
            let vp = Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
            let u = vp.dot(u_axis);
            let v = vp.dot(v_axis);
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            us[c] = u;
            vs[c] = v;
        }
        sum_area += 0.5 * ((us[1] - us[0]) * (vs[2] - vs[0]) - (us[2] - us[0]) * (vs[1] - vs[0])).abs();
        tri_2d.push((us, vs));
    }

    let span_u = (max_u - min_u).max(1e-4);
    let span_v = (max_v - min_v).max(1e-4);

    if depth < 4 && island.len() > 4 {
        const G: usize = 32;
        let mut occ = [false; G * G];
        for (us, vs) in &tri_2d {
            let sx = [
                (us[0] - min_u) / span_u * G as f64,
                (us[1] - min_u) / span_u * G as f64,
                (us[2] - min_u) / span_u * G as f64,
            ];
            let sy = [
                (vs[0] - min_v) / span_v * G as f64,
                (vs[1] - min_v) / span_v * G as f64,
                (vs[2] - min_v) / span_v * G as f64,
            ];
            let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv = 1.0 / area;
            let x0 = (sx[0].min(sx[1]).min(sx[2]).floor() as isize).max(0) as usize;
            let x1 = (sx[0].max(sx[1]).max(sx[2]).ceil() as isize).min(G as isize - 1).max(0) as usize;
            let y0 = (sy[0].min(sy[1]).min(sy[2]).floor() as isize).max(0) as usize;
            let y1 = (sy[0].max(sy[1]).max(sy[2]).ceil() as isize).min(G as isize - 1).max(0) as usize;
            for py in y0..=y1 {
                let fy = py as f64 + 0.5;
                for px in x0..=x1 {
                    let fx = px as f64 + 0.5;
                    let w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], fx, fy) * inv;
                    let w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], fx, fy) * inv;
                    let w2 = edge_fn(sx[0], sy[0], sx[1], sy[1], fx, fy) * inv;
                    if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                        occ[py * G + px] = true;
                    }
                }
            }
        }
        let occ_cnt = occ.iter().filter(|&&b| b).count();
        let occ_area = (occ_cnt as f64 / (G * G) as f64) * (span_u * span_v);
        if sum_area > occ_area * 1.22 {
            let mut sorted: Vec<(f64, usize)> = island
                .iter()
                .map(|&ti| {
                    let mut sum_n = 0.0;
                    for c in 0..3 {
                        let p = mp.positions[mp.indices[ti * 3 + c] as usize];
                        sum_n += Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64).dot(n_axis);
                    }
                    (sum_n / 3.0, ti)
                })
                .collect();
            sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mid = sorted.len() / 2;
            let left: Vec<usize> = sorted[..mid].iter().map(|x| x.1).collect();
            let right: Vec<usize> = sorted[mid..].iter().map(|x| x.1).collect();
            if !left.is_empty() && !right.is_empty() {
                split_island_nonoverlap(mesh_idx, mp, left, u_axis, v_axis, n_axis, depth + 1, out);
                split_island_nonoverlap(mesh_idx, mp, right, u_axis, v_axis, n_axis, depth + 1, out);
                return;
            }
        }
    }

    out.push(ChartPlan {
        mesh_idx,
        tri_indices: island,
        u_axis,
        v_axis,
        min_u,
        min_v,
        span_u,
        span_v,
        px_x: 0,
        px_y: 0,
        px_w: 6,
        px_h: 6,
    });
}

fn pack_charts_optimal(charts: &mut [ChartPlan], atlas_sz: usize) {
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        charts[b]
            .span_v
            .partial_cmp(&charts[a].span_v)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                charts[b]
                    .span_u
                    .partial_cmp(&charts[a].span_u)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let try_pack = |ppm: f64| -> Option<Vec<(usize, usize, usize, usize)>> {
        let mut placed = vec![(0usize, 0usize, 0usize, 0usize); charts.len()];
        let margin = CHART_GUTTER;
        let max_coord = atlas_sz.saturating_sub(margin);
        let mut x = margin;
        let mut y = margin;
        let mut shelf_h = 0usize;

        for &idx in &order {
            let cw = (charts[idx].span_u * ppm)
                .ceil()
                .clamp(6.0, (atlas_sz - margin * 2) as f64) as usize;
            let ch = (charts[idx].span_v * ppm)
                .ceil()
                .clamp(6.0, (atlas_sz - margin * 2) as f64) as usize;
            if x + cw > max_coord {
                x = margin;
                y += shelf_h + CHART_GUTTER;
                shelf_h = 0;
            }
            if y + ch > max_coord {
                return None;
            }
            placed[idx] = (x, y, cw, ch);
            x += cw + CHART_GUTTER;
            shelf_h = shelf_h.max(ch);
        }
        Some(placed)
    };

    let mut lo = 4.0f64;
    let mut hi = 24000.0f64;
    let mut best_placed = try_pack(lo).unwrap_or_else(|| {
        vec![(4, 4, 6, 6); charts.len()]
    });

    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if let Some(p) = try_pack(mid) {
            best_placed = p;
            lo = mid;
        } else {
            hi = mid;
        }
    }

    for (i, &(x, y, w, h)) in best_placed.iter().enumerate() {
        charts[i].px_x = x;
        charts[i].px_y = y;
        charts[i].px_w = w;
        charts[i].px_h = h;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_direct_bake(
    model: &mut Model,
    mesh_worlds: &[Mat4],
    prep_views: &[Option<PreparedView>; 4],
    view_data: &[ViewProjData],
    active_views: &[usize],
    model_radius: f64,
    opts: &ProjectOptions,
    filters: Option<&[String]>,
    excludes: Option<&[String]>,
) -> Result<(String, [u32; 2], usize, usize, [usize; 4], usize, usize, Vec<u8>), String> {
    let tile = opts.tile_size.clamp(256, 1024) as usize;
    let atlas_w = tile * 2;
    let atlas_h = tile * 2;
    let quad_region_h = atlas_h.saturating_sub(SWATCH_STRIP_H);
    let qw = atlas_w / 2;
    let qh = quad_region_h / 2;

    let mut atlas_pixels = vec![0u8; atlas_w * atlas_h * 4];
    for px in atlas_pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[204, 204, 204, 255]);
    }

    let cols_sw = (atlas_w / SWATCH_SIZE).max(1);
    let mut swatch_uvs = Vec::with_capacity(model.materials.len().max(1));
    if model.materials.is_empty() {
        let oy = quad_region_h;
        fill_rect(&mut atlas_pixels, atlas_w, 0, oy, SWATCH_SIZE, SWATCH_SIZE, [204, 204, 204, 255]);
        swatch_uvs.push([8.0 / atlas_w as f64, (oy as f64 + 8.0) / atlas_h as f64]);
    } else {
        for (mi, mat) in model.materials.iter().enumerate() {
            let col = mi % cols_sw;
            let row = mi / cols_sw;
            let ox = col * SWATCH_SIZE;
            let oy = quad_region_h + row * SWATCH_SIZE;
            if oy + SWATCH_SIZE <= atlas_h {
                fill_rect(&mut atlas_pixels, atlas_w, ox, oy, SWATCH_SIZE, SWATCH_SIZE, mat.color);
                swatch_uvs.push([(ox as f64 + 8.0) / atlas_w as f64, (oy as f64 + 8.0) / atlas_h as f64]);
            } else {
                swatch_uvs.push([8.0 / atlas_w as f64, (quad_region_h as f64 + 8.0) / atlas_h as f64]);
            }
        }
    }

    let quad_origins = [(0, 0), (qw, 0), (0, qh), (qw, qh)];
    let mut quad_rects = [(0usize, 0usize, 1usize, 1usize); 4];
    for &vi in active_views {
        if let Some(pv) = &prep_views[vi] {
            let (ox, oy) = quad_origins[vi];
            let cx0 = ox + QUAD_PAD;
            let cy0 = oy + QUAD_PAD;
            let cw = qw.saturating_sub(QUAD_PAD * 2).max(16);
            let ch = qh.saturating_sub(QUAD_PAD * 2).max(16);
            quad_rects[vi] = (cx0, cy0, cw, ch);
            for dy in 0..qh {
                let ny = (dy as isize - QUAD_PAD as isize) as f64 / (ch.saturating_sub(1) as f64);
                for dx in 0..qw {
                    let nx = (dx as isize - QUAD_PAD as isize) as f64 / (cw.saturating_sub(1) as f64);
                    let rgb = pv.sample_rgb(nx, ny);
                    let ab = ((oy + dy) * atlas_w + (ox + dx)) * 4;
                    atlas_pixels[ab] = rgb[0].round().clamp(0.0, 255.0) as u8;
                    atlas_pixels[ab + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
                    atlas_pixels[ab + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
                    atlas_pixels[ab + 3] = 255;
                }
            }
        }
    }

    let atlas_png = encode_png(atlas_w as u32, atlas_h as u32, &atlas_pixels)?;
    let atlas_tex_idx = model.textures.len();
    model.textures.push(Texture {
        name: "projected_atlas.png".to_string(),
        width: atlas_w as u32,
        height: atlas_h as u32,
        uv_width: atlas_w as f64,
        uv_height: atlas_h as f64,
        png_bytes: atlas_png.clone(),
        rgba: RgbaImage {
            width: atlas_w as u32,
            height: atlas_h as u32,
            pixels: atlas_pixels,
        },
        linear_filter: true,
    });

    let mut total_triangles = 0usize;
    let mut view_triangles = [0usize; 4];
    let mut fallback_triangles = 0usize;
    let mut skipped_triangles = 0usize;
    let z_eps = model_radius * 0.018;

    for (mi, mp) in model.meshes.iter_mut().enumerate() {
        let tri_cnt = mp.indices.len() / 3;
        total_triangles += tri_cnt;
        if !should_project_part(&mp.name, filters, excludes) {
            skipped_triangles += tri_cnt;
            continue;
        }

        let world = mesh_worlds[mi];
        let sw_uv = swatch_uvs
            .get(mp.material)
            .copied()
            .unwrap_or([8.0 / atlas_w as f64, (quad_region_h as f64 + 8.0) / atlas_h as f64]);

        let mut new_pos: Vec<[f32; 3]> = Vec::with_capacity(tri_cnt * 3);
        let mut new_nrm: Vec<[f32; 3]> = Vec::with_capacity(tri_cnt * 3);
        let mut new_uvs: Vec<[f32; 2]> = Vec::with_capacity(tri_cnt * 3);
        let mut new_idx: Vec<u32> = Vec::with_capacity(tri_cnt * 3);

        for tri in mp.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;

            let wp = [
                world.transform_point(Vec3::new(mp.positions[i0][0] as f64, mp.positions[i0][1] as f64, mp.positions[i0][2] as f64)),
                world.transform_point(Vec3::new(mp.positions[i1][0] as f64, mp.positions[i1][1] as f64, mp.positions[i1][2] as f64)),
                world.transform_point(Vec3::new(mp.positions[i2][0] as f64, mp.positions[i2][1] as f64, mp.positions[i2][2] as f64)),
            ];
            let face_n = wp[1].sub(wp[0]).cross(wp[2].sub(wp[0])).normalize();
            let centroid = wp[0].add(wp[1]).add(wp[2]).scale(1.0 / 3.0);
            let samples = [
                centroid,
                wp[0].scale(0.65).add(centroid.scale(0.35)),
                wp[1].scale(0.65).add(centroid.scale(0.35)),
                wp[2].scale(0.65).add(centroid.scale(0.35)),
            ];

            let mut best_view: Option<usize> = None;
            let mut best_score = 0.0f64;

            for &vi in active_views {
                let Some(pv) = &prep_views[vi] else {
                    continue;
                };
                let vd = &view_data[vi];
                let dot = face_n.dot(vd.dir);
                if dot < opts.min_dot {
                    continue;
                }
                let mut vis_hits = 0usize;
                let mut fg_hits = 0usize;
                for &sp in &samples {
                    let (u_loc, v_loc, depth) = vd.project_uv_depth(sp, opts.fit);
                    if !((-0.05..=1.05).contains(&u_loc) && (-0.05..=1.05).contains(&v_loc)) {
                        continue;
                    }
                    let sx = ((u_loc + 0.05) / 1.10 * ZBUF_SIZE as f64)
                        .floor()
                        .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
                    let sy = ((v_loc + 0.05) / 1.10 * ZBUF_SIZE as f64)
                        .floor()
                        .clamp(0.0, (ZBUF_SIZE - 1) as f64) as usize;
                    let idx = sy * ZBUF_SIZE + sx;
                    if depth <= vd.z_buf[idx] + z_eps {
                        vis_hits += 1;
                    }
                    if pv.fg_accept[idx] {
                        fg_hits += 1;
                    }
                }
                if vis_hits >= 2 && fg_hits >= 2 {
                    let score = dot * (vis_hits as f64 / 4.0);
                    if score > best_score {
                        best_score = score;
                        best_view = Some(vi);
                    }
                }
            }

            let base = new_pos.len() as u32;
            new_pos.push(mp.positions[i0]);
            new_pos.push(mp.positions[i1]);
            new_pos.push(mp.positions[i2]);
            new_nrm.push(mp.normals[i0]);
            new_nrm.push(mp.normals[i1]);
            new_nrm.push(mp.normals[i2]);
            new_idx.extend_from_slice(&[base, base + 1, base + 2]);

            if let Some(vi) = best_view {
                view_triangles[vi] += 1;
                let vd = &view_data[vi];
                let (ox, oy) = quad_origins[vi];
                let (cx0, cy0, cw, ch) = quad_rects[vi];
                for p in wp {
                    let (u_loc, v_loc, _) = vd.project_uv_depth(p, opts.fit);
                    let uc = u_loc.clamp(-0.015, 1.015);
                    let vc = v_loc.clamp(-0.015, 1.015);
                    let px = (cx0 as f64 + uc * (cw as f64 - 1.0))
                        .clamp(ox as f64 + 2.0, (ox + qw) as f64 - 3.0);
                    let py = (cy0 as f64 + vc * (ch as f64 - 1.0))
                        .clamp(oy as f64 + 2.0, (oy + qh) as f64 - 3.0);
                    new_uvs.push([(px / atlas_w as f64) as f32, (py / atlas_h as f64) as f32]);
                }
            } else {
                fallback_triangles += 1;
                let uv = [sw_uv[0] as f32, sw_uv[1] as f32];
                new_uvs.extend_from_slice(&[uv, uv, uv]);
            }
        }

        mp.positions = new_pos;
        mp.normals = new_nrm;
        mp.indices = new_idx;
        mp.uvs = Some(new_uvs);
        mp.texture = Some(atlas_tex_idx);
    }

    Ok((
        "direct".to_string(),
        [atlas_w as u32, atlas_h as u32],
        0,
        total_triangles,
        view_triangles,
        fallback_triangles,
        skipped_triangles,
        atlas_png,
    ))
}

fn build_dilated_accept_mask(inner_fg: &[bool], cw: usize, ch: usize) -> Vec<bool> {
    let mut dist = vec![u16::MAX; cw * ch];
    let mut queue = VecDeque::new();
    for y in 0..ch {
        for x in 0..cw {
            let i = y * cw + x;
            if inner_fg[i] {
                dist[i] = 0;
                queue.push_back((x, y));
            }
        }
    }
    let max_r = (FG_DILATE_PX as u16)
        .max(((cw.min(ch) as f64) * 0.025).round() as u16);
    while let Some((x, y)) = queue.pop_front() {
        let d = dist[y * cw + x];
        if d >= max_r {
            continue;
        }
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= cw || ny >= ch {
                continue;
            }
            let ni = ny * cw + nx;
            if dist[ni] > d + 1 {
                dist[ni] = d + 1;
                queue.push_back((nx, ny));
            }
        }
    }

    let mut out = vec![false; ZBUF_SIZE * ZBUF_SIZE];
    for sy in 0..ZBUF_SIZE {
        let v_loc = (sy as f64 + 0.5) / ZBUF_SIZE as f64 * 1.10 - 0.05;
        if !(0.0..=1.0).contains(&v_loc) {
            continue;
        }
        let iy = (v_loc * (ch - 1) as f64).round().clamp(0.0, (ch - 1) as f64) as usize;
        for sx in 0..ZBUF_SIZE {
            let u_loc = (sx as f64 + 0.5) / ZBUF_SIZE as f64 * 1.10 - 0.05;
            if !(0.0..=1.0).contains(&u_loc) {
                continue;
            }
            let ix = (u_loc * (cw - 1) as f64).round().clamp(0.0, (cw - 1) as f64) as usize;
            out[sy * ZBUF_SIZE + sx] = dist[iy * cw + ix] <= max_r;
        }
    }
    out
}

fn collect_world_tris(
    model: &Model,
    cube_worlds: &[Mat4],
    mesh_worlds: &[Mat4],
    excludes: Option<&[String]>,
) -> (Vec<WorldTri>, Vec3, f64) {
    let mut tris = Vec::new();
    let mut pts = Vec::new();

    for (ci, cube) in model.cubes.iter().enumerate() {
        if !cube.has_visible_faces() {
            continue;
        }
        let world = cube_worlds[ci];
        let (min_m, max_m) = cube.local_bounds_m();
        let [x1, y1, z1] = min_m;
        let [x2, y2, z2] = max_m;
        for dir in FaceDir::ALL {
            if cube.faces[dir as usize].is_none() {
                continue;
            }
            let c = dir.corners(x1, y1, z1, x2, y2, z2);
            let wp = [
                world.transform_point(Vec3::from_array(c[0])),
                world.transform_point(Vec3::from_array(c[1])),
                world.transform_point(Vec3::from_array(c[2])),
                world.transform_point(Vec3::from_array(c[3])),
            ];
            for &(i0, i1, i2) in &[(0usize, 2usize, 1usize), (2, 3, 1)] {
                let tri = [wp[i0], wp[i1], wp[i2]];
                pts.extend_from_slice(&tri);
                tris.push(WorldTri {
                    p: tri,
                    double_sided: true,
                    is_excluded: false,
                    mat_rgb: [180, 180, 180],
                });
            }
        }
    }

    for (mi, mp) in model.meshes.iter().enumerate() {
        let world = mesh_worlds[mi];
        let is_excluded = excludes
            .map(|ex| {
                let ln = mp.name.to_lowercase();
                ex.iter().any(|pat| ln.contains(pat))
            })
            .unwrap_or(false);
        let mat_rgb = model
            .materials
            .get(mp.material)
            .map(|m| [m.color[0], m.color[1], m.color[2]])
            .unwrap_or([180, 180, 180]);
        let wp: Vec<Vec3> = mp
            .positions
            .iter()
            .map(|p| world.transform_point(Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64)))
            .collect();
        for tri in mp.indices.chunks_exact(3) {
            let t = [wp[tri[0] as usize], wp[tri[1] as usize], wp[tri[2] as usize]];
            pts.extend_from_slice(&t);
            tris.push(WorldTri {
                p: t,
                double_sided: false,
                is_excluded,
                mat_rgb,
            });
        }
    }

    if pts.is_empty() {
        return (tris, Vec3::ZERO, 0.5);
    }
    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in &pts {
        bmin.x = bmin.x.min(p.x);
        bmin.y = bmin.y.min(p.y);
        bmin.z = bmin.z.min(p.z);
        bmax.x = bmax.x.max(p.x);
        bmax.y = bmax.y.max(p.y);
        bmax.z = bmax.z.max(p.z);
    }
    let center = bmin.add(bmax).scale(0.5);
    let mut max_r2 = 0.0_f64;
    for &p in &pts {
        let d = p.sub(center);
        max_r2 = max_r2.max(d.dot(d));
    }
    (tris, center, max_r2.sqrt().max(0.05))
}

fn rasterize_depth_buffer(
    tris: &[WorldTri],
    vd: &mut ViewProjData,
    fit: FitMode,
    occluder_pad: usize,
) {
    for tri in tris {
        let (u0, v0, z0) = vd.project_uv_depth(tri.p[0], fit);
        let (u1, v1, z1) = vd.project_uv_depth(tri.p[1], fit);
        let (u2, v2, z2) = vd.project_uv_depth(tri.p[2], fit);

        let sx0 = (u0 + 0.05) / 1.10 * ZBUF_SIZE as f64;
        let sy0 = (v0 + 0.05) / 1.10 * ZBUF_SIZE as f64;
        let sx1 = (u1 + 0.05) / 1.10 * ZBUF_SIZE as f64;
        let sy1 = (v1 + 0.05) / 1.10 * ZBUF_SIZE as f64;
        let sx2 = (u2 + 0.05) / 1.10 * ZBUF_SIZE as f64;
        let sy2 = (v2 + 0.05) / 1.10 * ZBUF_SIZE as f64;

        let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
        if area.abs() < 1e-6 {
            continue;
        }
        if !tri.double_sided && area < 0.0 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
        let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(ZBUF_SIZE as isize - 1).max(0) as usize;
        let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
        let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(ZBUF_SIZE as isize - 1).max(0) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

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
                let idx = py * ZBUF_SIZE + px;
                if depth < vd.z_buf[idx] {
                    vd.z_buf[idx] = depth;
                }
                if tri.is_excluded && depth < vd.excl_z_buf[idx] {
                    vd.excl_z_buf[idx] = depth;
                    vd.excl_rgb_buf[idx] = tri.mat_rgb;
                    vd.excl_mask[idx] = true;
                }
            }
        }
    }

    if occluder_pad > 0 {
        let mut dist = vec![usize::MAX; ZBUF_SIZE * ZBUF_SIZE];
        let mut q = VecDeque::new();
        for y in 0..ZBUF_SIZE {
            for x in 0..ZBUF_SIZE {
                let i = y * ZBUF_SIZE + x;
                if vd.excl_mask[i] {
                    dist[i] = 0;
                    q.push_back((x, y));
                }
            }
        }
        while let Some((x, y)) = q.pop_front() {
            let i = y * ZBUF_SIZE + x;
            let d = dist[i];
            if d >= occluder_pad {
                continue;
            }
            let z_src = vd.excl_z_buf[i];
            let rgb_src = vd.excl_rgb_buf[i];
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx >= ZBUF_SIZE || ny >= ZBUF_SIZE {
                    continue;
                }
                let ni = ny * ZBUF_SIZE + nx;
                if dist[ni] > d + 1 {
                    dist[ni] = d + 1;
                    vd.excl_mask[ni] = true;
                    vd.excl_z_buf[ni] = z_src;
                    vd.excl_rgb_buf[ni] = rgb_src;
                    q.push_back((nx, ny));
                }
            }
        }
    }
}

#[inline]
fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

fn fill_rect(buf: &mut [u8], buf_w: usize, ox: usize, oy: usize, rw: usize, rh: usize, rgba: [u8; 4]) {
    for dy in 0..rh {
        for dx in 0..rw {
            let i = ((oy + dy) * buf_w + (ox + dx)) * 4;
            buf[i..i + 4].copy_from_slice(&rgba);
        }
    }
}

fn rgb_euclid(a: [u8; 3], b: [u8; 3]) -> f64 {
    let dr = a[0] as f64 - b[0] as f64;
    let dg = a[1] as f64 - b[1] as f64;
    let db = a[2] as f64 - b[2] as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

fn normalize_filter_list(list: &Option<Vec<String>>) -> Option<Vec<String>> {
    let items: Vec<String> = list
        .as_ref()?
        .iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(items)
    }
}

fn should_project_part(
    name: &str,
    filters: Option<&[String]>,
    excludes: Option<&[String]>,
) -> bool {
    let lname = name.to_lowercase();
    if let Some(f) = filters {
        if !f.iter().any(|pat| lname.contains(pat)) {
            return false;
        }
    }
    if let Some(ex) = excludes {
        if ex.iter().any(|pat| lname.contains(pat)) {
            return false;
        }
    }
    true
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbmodel::{export_bbmodel, parse_bbmodel};
    use crate::glb::export_glb;
    use crate::input::parse_ai_json;

    fn make_synthetic_2x2_png(offset_xy: (i32, i32)) -> Vec<u8> {
        let w = 256u32;
        let h = 256u32;
        let mut px = vec![255u8; (w * h * 4) as usize];
        let panels = [
            (0i32, 0i32, [220u8, 40, 40, 255]),   // TL: red
            (128, 0, [40, 80, 220, 255]),         // TR: blue
            (0, 128, [40, 190, 60, 255]),         // BL: green
            (128, 128, [230, 200, 40, 255]),      // BR: yellow
        ];
        for (qx, qy, col) in panels {
            let x0 = (qx + 24 + offset_xy.0).max(qx + 4);
            let x1 = (qx + 104 + offset_xy.0).min(qx + 124);
            let y0 = (qy + 24 + offset_xy.1).max(qy + 4);
            let y1 = (qy + 104 + offset_xy.1).min(qy + 124);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = ((y as u32 * w + x as u32) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&col);
                }
            }
        }
        encode_png(w, h, &px).expect("encode test png")
    }

    #[test]
    fn test_projection_occlusion_and_fallback() {
        let json_src = r##"{
          "name": "occ_test",
          "palette": { "gray": "#707880" },
          "parts": [
            { "name": "front_blocker", "shape": "sphere", "pos": [0, 8, -4], "r": 6.0, "scale": [1.0, 1.0, 0.5], "color": "gray", "seg": 12, "rings": 8 },
            { "name": "rear_occluded", "shape": "sphere", "pos": [0, 8, 4], "r": 3.0, "scale": [1.0, 1.0, 0.7], "color": "gray", "seg": 10, "rings": 6 }
          ]
        }"##;

        let tmp = std::env::temp_dir().join(format!("hakobench_proj_test_{}.png", std::process::id()));
        std::fs::write(&tmp, make_synthetic_2x2_png((0, 0))).expect("write tmp png");

        // 1. Direct mode occlusion test
        let mut model_d = parse_ai_json(json_src, false).expect("parse direct");
        let opts_d = ProjectOptions {
            mode: ProjectMode::FourView,
            bake: BakeMode::Direct,
            side_order: SideOrder::LeftRight,
            tile_size: 256,
            ..ProjectOptions::default()
        };
        let rep_d = run_project(tmp.to_str().unwrap(), &mut model_d, &opts_d).expect("direct");
        assert!(rep_d.view_triangles[0] > 0);
        assert!(rep_d.fallback_triangles > 0);
        let rear_uvs = model_d.meshes[1].uvs.as_ref().unwrap();
        let tl_red_hits = rear_uvs.iter().filter(|uv| uv[0] < 0.5 && uv[1] < 0.45).count();
        assert_eq!(tl_red_hits, 0, "direct mode: occluded rear must not sample FRONT");

        // 2. Atlas mode occlusion + no white leak test
        let mut model_a = parse_ai_json(json_src, false).expect("parse atlas");
        let opts_a = ProjectOptions {
            mode: ProjectMode::FourView,
            bake: BakeMode::Atlas,
            side_order: SideOrder::LeftRight,
            atlas_size: 512,
            ..ProjectOptions::default()
        };
        let rep_a = run_project(tmp.to_str().unwrap(), &mut model_a, &opts_a).expect("atlas");
        let _ = std::fs::remove_file(&tmp);

        assert!(rep_a.chart_count >= 2);
        let tex = &model_a.textures[0];
        let mut front_red_hits = 0usize;
        let mut rear_front_red_hits = 0usize;
        for (mi, mp) in model_a.meshes.iter().enumerate() {
            let uvs = mp.uvs.as_ref().unwrap();
            for (vi, uv) in uvs.iter().enumerate() {
                let tx = ((uv[0] as f64) * (tex.width - 1) as f64)
                    .round()
                    .clamp(0.0, (tex.width - 1) as f64) as usize;
                let ty = ((uv[1] as f64) * (tex.height - 1) as f64)
                    .round()
                    .clamp(0.0, (tex.height - 1) as f64) as usize;
                let i = (ty * tex.width as usize + tx) * 4;
                let rgb = [tex.rgba.pixels[i], tex.rgba.pixels[i + 1], tex.rgba.pixels[i + 2]];
                assert_ne!(rgb, [255, 255, 255], "white background leaked in atlas");
                let is_red = rgb[0] > 160 && rgb[1] < 80 && rgb[2] < 80;
                if mi == 0 && mp.normals[vi][2] < -0.5 && is_red {
                    front_red_hits += 1;
                }
                if mi == 1 && mp.normals[vi][2] < -0.5 && is_red {
                    rear_front_red_hits += 1;
                }
            }
        }
        assert!(front_red_hits > 0, "front blocker should receive FRONT red in atlas");
        assert_eq!(rear_front_red_hits, 0, "occluded rear sphere front must not receive red in atlas");
    }

    #[test]
    fn test_projected_glb_and_bbmodel_roundtrip() {
        let json_src = r##"{
          "name": "rt_proj",
          "palette": { "gold": "#d8a848" },
          "parts": [
            { "name": "body", "shape": "sphere", "pos": [0, 8, 0], "r": 5.0, "smooth": true, "color": "gold", "seg": 12, "rings": 8 }
          ]
        }"##;
        let mut model = parse_ai_json(json_src, false).expect("parse model");
        let tmp = std::env::temp_dir().join(format!("hakobench_proj_rt_{}.png", std::process::id()));
        std::fs::write(&tmp, make_synthetic_2x2_png((0, 0))).expect("write tmp png");

        let opts = ProjectOptions {
            mode: ProjectMode::FrontBack,
            bake: BakeMode::Atlas,
            atlas_size: 512,
            ..ProjectOptions::default()
        };
        let rep = run_project(tmp.to_str().unwrap(), &mut model, &opts).expect("run project");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(rep.bake_mode, "atlas");

        let glb_bytes = export_glb(&model).expect("export glb");
        assert!(glb_bytes.len() > 24);
        assert_eq!(&glb_bytes[0..4], b"glTF");
        let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
        let json_chunk = std::str::from_utf8(&glb_bytes[20..20 + json_len]).unwrap();
        assert!(json_chunk.contains("TEXCOORD_0"));
        assert!(json_chunk.contains("9729"));

        let bb_str = export_bbmodel(&model).expect("export bbmodel");
        let parsed = parse_bbmodel(&bb_str).expect("parse bbmodel");
        assert_eq!(parsed.meshes.len(), 1);
        assert!(parsed.meshes[0].uvs.is_some());
        assert_eq!(parsed.meshes[0].texture, Some(0));
    }

    #[test]
    fn test_render_views_ref_roundtrip_matches_unchanged_model() {
        let json_src = include_str!("../examples/santa_claus.json");
        let mut model = parse_ai_json(json_src, false).expect("parse model");
        let png = crate::render::render_reference_sheet_png(&model, 512).expect("render ref sheet");
        let tmp = std::env::temp_dir().join(format!("hakobench_ref_rt_{}.png", std::process::id()));
        std::fs::write(&tmp, png).expect("write tmp png");
        let rep = run_project(tmp.to_str().unwrap(), &mut model, &ProjectOptions::default()).expect("run project");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(rep.layout, "image_2x2");
        assert_eq!(rep.side_order.as_deref(), Some("BL=RIGHT, BR=LEFT"));
        for (vi, iou) in rep.view_iou_after.iter().enumerate() {
            assert!(*iou >= 0.9, "view {vi}: IoU {iou} for an unchanged model");
        }
    }

    #[test]
    fn test_wrong_layout_sheet_finishes() {
        // Feeding the ISO/FRONT/SIDE/TOP check sheet makes alignment shift the model
        // partly off the depth buffer; this used to loop for minutes.
        let json_src = include_str!("../examples/santa_claus.json");
        let mut model = parse_ai_json(json_src, false).expect("parse model");
        let png = crate::render::render_views_png(&model, &crate::render::RenderOptions::default()).expect("render 4 views");
        let tmp = std::env::temp_dir().join(format!("hakobench_wrong_sheet_{}.png", std::process::id()));
        std::fs::write(&tmp, png).expect("write tmp png");
        let rep = run_project(tmp.to_str().unwrap(), &mut model, &ProjectOptions::default());
        let _ = std::fs::remove_file(&tmp);
        assert!(rep.is_ok());
    }

    #[test]
    fn test_alignment_improves_shifted_silhouette() {
        let json_src = r##"{
          "name": "align_test",
          "palette": { "red": "#dc2828" },
          "parts": [
            { "name": "box_body", "shape": "cube", "from": [-6, 2, -6], "to": [6, 14, 6], "bevel": 0.4, "color": "red" }
          ]
        }"##;
        let mut model = parse_ai_json(json_src, false).expect("parse model");
        let (_, cw, mw) = model.compute_world_transforms(None);
        let (world_tris_and_v_0, world_tris_and_v_1, world_tris_and_v_2) =
            collect_world_tris(&model, &cw, &mw, None);
        let _ = (world_tris_and_v_0, world_tris_and_v_1, world_tris_and_v_2);

        // Place foreground shifted slightly + not tightly centered via extra uncropped border mask:
        // Simulate offset aspect vs sphere inside square vs wide panel:
        let w = 256u32;
        let h = 256u32;
        let mut px = vec![255u8; (w * h * 4) as usize];
        // Tall left-heavy asymmetric shape inside TL quadrant vs circle model -> height/bbox registration improves IoU
        for qx in 0..128 {
            for qy in 0..128 {
                let in_main = (24..104).contains(&qx) && (24..104).contains(&qy);
                let in_tab = (12..24).contains(&qx) && (92..104).contains(&qy);
                if in_main || in_tab {
                    let i = ((qy as u32 * w + qx as u32) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&[220, 40, 40, 255]);
                }
            }
        }
        for &(ox, oy, col) in &[(128u32, 0u32, [40u8, 80, 220, 255]), (0, 128, [40, 190, 60, 255]), (128, 128, [230, 200, 40, 255])] {
            for y in (oy + 24)..(oy + 104) {
                for x in (ox + 24)..(ox + 104) {
                    let i = ((y * w + x) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&col);
                }
            }
        }
        let tmp = std::env::temp_dir().join(format!("hakobench_align_{}.png", std::process::id()));
        std::fs::write(&tmp, encode_png(w, h, &px).unwrap()).unwrap();

        let opts = ProjectOptions {
            mode: ProjectMode::FrontBack,
            align: true,
            atlas_size: 512,
            ..ProjectOptions::default()
        };
        let rep = run_project(tmp.to_str().unwrap(), &mut model, &opts).expect("run project");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            rep.view_iou_after[0] >= rep.view_iou_before[0],
            "expected alignment IoU >= before ({} < {})",
            rep.view_iou_after[0],
            rep.view_iou_before[0]
        );
        assert!(rep.view_iou_after[0] > rep.view_iou_before[0]);
    }

    #[test]
    fn test_color_guard_and_exclude_parts() {
        let json_src = r##"{
          "name": "guard_test",
          "palette": {
            "black": "#18191e",
            "silver": "#e2e4ea"
          },
          "parts": [
            { "name": "sword_guard", "shape": "cube", "from": [-5, 4, -6], "to": [-1, 12, -4], "bevel": 0.2, "color": "silver" },
            { "name": "black_dress", "shape": "cube", "from": [-6, 2, -2], "to": [6, 14, 4], "bevel": 0.2, "color": "black" }
          ]
        }"##;
        let mut model = parse_ai_json(json_src, false).expect("parse model");

        // TL panel: left half bright white [245,245,245], right half dark gray [70,74,84]
        let w = 256u32;
        let h = 256u32;
        let mut px = vec![255u8; (w * h * 4) as usize];
        for qy in 20..108 {
            for qx in 20..64 {
                let i = ((qy * w + qx) * 4) as usize;
                px[i..i + 4].copy_from_slice(&[245, 245, 245, 255]);
            }
            for qx in 64..108 {
                let i = ((qy * w + qx) * 4) as usize;
                px[i..i + 4].copy_from_slice(&[70, 74, 84, 255]);
            }
        }
        // Other 3 quadrants filled dark gray so 2x2 detects cleanly
        for &(ox, oy) in &[(128u32, 0u32), (0, 128), (128, 128)] {
            for y in (oy + 24)..(oy + 104) {
                for x in (ox + 24)..(ox + 104) {
                    let i = ((y * w + x) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&[50, 52, 58, 255]);
                }
            }
        }

        let tmp = std::env::temp_dir().join(format!("hakobench_guard_{}.png", std::process::id()));
        std::fs::write(&tmp, encode_png(w, h, &px).unwrap()).unwrap();

        let opts = ProjectOptions {
            mode: ProjectMode::Front,
            bake: BakeMode::Atlas,
            atlas_size: 512,
            exclude_parts: Some(vec!["sword".to_string()]),
            color_guard: 160.0,
            ..ProjectOptions::default()
        };
        let rep = run_project(tmp.to_str().unwrap(), &mut model, &opts).expect("run project");
        let _ = std::fs::remove_file(&tmp);

        assert!(rep.skipped_triangles > 0);
        // Excluded sword stays untextured
        assert!(model.meshes[0].uvs.is_none());
        assert!(model.meshes[0].texture.is_none());
        // black_dress is textured, and NO bright white texel (> 170) survives on its UV vertices
        let tex = &model.textures[0];
        let dress_uvs = model.meshes[1].uvs.as_ref().expect("dress uvs");
        let mut dark_gray_seen = false;
        for uv in dress_uvs {
            let tx = ((uv[0] as f64) * (tex.width - 1) as f64)
                .round()
                .clamp(0.0, (tex.width - 1) as f64) as usize;
            let ty = ((uv[1] as f64) * (tex.height - 1) as f64)
                .round()
                .clamp(0.0, (tex.height - 1) as f64) as usize;
            let i = (ty * tex.width as usize + tx) * 4;
            let luma = (tex.rgba.pixels[i] as u16 + tex.rgba.pixels[i + 1] as u16 + tex.rgba.pixels[i + 2] as u16) / 3;
            assert!(luma < 140, "bright white leaked through color_guard: luma={luma}");
            if luma > 40 {
                dark_gray_seen = true;
            }
        }
        assert!(dark_gray_seen, "expected dark-gray detail to pass through color_guard");
    }

    #[test]
    fn test_occluder_pad_blocks_prop_bleed_preserves_skin() {
        let json_src = r##"{
          "name": "occ_pad_test",
          "palette": {
            "black": "#18191e",
            "white_prop": "#e6eaf0"
          },
          "parts": [
            { "name": "sword_prop", "shape": "cube", "from": [-3, 3, -6], "to": [-1, 13, -4], "bevel": 0.2, "color": "white_prop" },
            { "name": "black_bodice", "shape": "cube", "from": [-6, 2, -2], "to": [6, 14, 4], "bevel": 0.2, "color": "black" }
          ]
        }"##;
        let mut model = parse_ai_json(json_src, false).expect("parse model");

        // TL panel: left half has a wide white stripe around the excluded prop, right half has warm peach skin
        let w = 256u32;
        let h = 256u32;
        let mut px = vec![255u8; (w * h * 4) as usize];
        for qy in 16..112 {
            for qx in 16..112 {
                let i = ((qy * w + qx) * 4) as usize;
                let col = if qx < 68 {
                    [236, 238, 244, 255] // wide white prop + halo
                } else {
                    [245, 200, 185, 255] // warm peach skin patch
                };
                px[i..i + 4].copy_from_slice(&col);
            }
        }
        for &(ox, oy) in &[(128u32, 0u32), (0, 128), (128, 128)] {
            for y in (oy + 24)..(oy + 104) {
                for x in (ox + 24)..(ox + 104) {
                    let i = ((y * w + x) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&[28, 30, 36, 255]);
                }
            }
        }
        let tmp = std::env::temp_dir().join(format!("hakobench_occpad_{}.png", std::process::id()));
        std::fs::write(&tmp, encode_png(w, h, &px).unwrap()).unwrap();

        let opts = ProjectOptions {
            mode: ProjectMode::Front,
            bake: BakeMode::Atlas,
            atlas_size: 512,
            exclude_parts: Some(vec!["sword".to_string()]),
            occluder_pad: 24,
            ..ProjectOptions::default()
        };
        run_project(tmp.to_str().unwrap(), &mut model, &opts).expect("run project");
        let _ = std::fs::remove_file(&tmp);

        let tex = &model.textures[0];
        let bodice = &model.meshes[1];
        let uvs = bodice.uvs.as_ref().unwrap();
        let mut white_bleed_near_prop = 0usize;
        let mut warm_skin_hits = 0usize;
        for (vi, uv) in uvs.iter().enumerate() {
            if bodice.normals[vi][2] > -0.5 {
                continue;
            }
            let tx = ((uv[0] as f64) * (tex.width - 1) as f64)
                .round()
                .clamp(0.0, (tex.width - 1) as f64) as usize;
            let ty = ((uv[1] as f64) * (tex.height - 1) as f64)
                .round()
                .clamp(0.0, (tex.height - 1) as f64) as usize;
            let i = (ty * tex.width as usize + tx) * 4;
            let rgb = [tex.rgba.pixels[i], tex.rgba.pixels[i + 1], tex.rgba.pixels[i + 2]];
            let is_neutral_white = rgb[0] > 200 && rgb[2] > 200 && (rgb[0] as i16 - rgb[2] as i16).abs() < 15;
            if bodice.positions[vi][0] < 0.0 && is_neutral_white {
                white_bleed_near_prop += 1;
            }
            if bodice.positions[vi][0] > 0.1 && rgb[0] > 190 && (rgb[0] as i16 - rgb[2] as i16) > 30 {
                warm_skin_hits += 1;
            }
        }
        assert_eq!(white_bleed_near_prop, 0, "expected occluder_pad to suppress white sword bleed");
        assert!(warm_skin_hits > 0, "expected warm peach skin patch to stay preserved");
    }
}
