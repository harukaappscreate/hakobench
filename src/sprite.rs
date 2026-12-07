//! Engine-agnostic 2D sprite sheet, AutoSprite-compatible atlas JSON, and animated GIF exporter.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Map, Value};

use crate::codec::{encode_png, PYXEL_PALETTE};
use crate::gif::{encode_animated_gif, nearest_palette_index, quantize_median_cut, GifFrame};
use crate::math::{Mat4, Vec3};
use crate::model::{AnimLoop, Model};
use crate::render::{collect_triangles, edge_fn, sample_texture, Tri, TriSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpriteViewPreset {
    Front,
    Side,
    TopDown,
    Iso,
}

impl SpriteViewPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            SpriteViewPreset::Front => "front",
            SpriteViewPreset::Side => "side",
            SpriteViewPreset::TopDown => "topdown",
            SpriteViewPreset::Iso => "iso",
        }
    }

    pub fn default_yaw_pitch(self) -> (f64, f64) {
        match self {
            SpriteViewPreset::Front => (0.0, 0.0),
            SpriteViewPreset::Side => (90.0, 0.0),
            SpriteViewPreset::TopDown => (0.0, 35.0),
            SpriteViewPreset::Iso => (45.0, 30.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpriteOutline {
    Off,
    Black,
    Dark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpriteShade {
    Smooth,
    Toon,
    Flat,
}

impl SpriteShade {
    pub fn as_str(self) -> &'static str {
        match self {
            SpriteShade::Smooth => "smooth",
            SpriteShade::Toon => "toon",
            SpriteShade::Flat => "flat",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasFormat {
    Aseprite,
    AutoSprite,
}

impl AtlasFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            AtlasFormat::Aseprite => "aseprite",
            AtlasFormat::AutoSprite => "autosprite",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpritePalette {
    None,
    Auto16,
    Auto32,
    Pyxel16,
    Custom(Vec<[u8; 3]>),
}

#[derive(Clone, Debug)]
pub struct AnimRequest {
    pub name: String,
    pub frames: u32,
}

#[derive(Clone, Debug)]
pub struct SpriteOptions {
    pub cell_w: u32,
    pub cell_h: u32,
    pub view: SpriteViewPreset,
    pub pitch_deg: Option<f64>,
    pub yaw_deg: Option<f64>,
    pub dirs: u32,
    pub anims: Vec<AnimRequest>,
    pub cols: Option<u32>,
    pub outline: SpriteOutline,
    pub inner_outline: SpriteOutline,
    pub shade: SpriteShade,
    pub palette: SpritePalette,
    pub bg: Option<[u8; 3]>,
    pub pad: Option<u32>,
    pub fps: Option<f64>,
    pub ssaa: Option<u32>,
    pub atlas_format: AtlasFormat,
    pub gif_scale: Option<u32>,
}

impl Default for SpriteOptions {
    fn default() -> Self {
        Self {
            cell_w: 32,
            cell_h: 32,
            view: SpriteViewPreset::Side,
            pitch_deg: None,
            yaw_deg: None,
            dirs: 1,
            anims: Vec::new(),
            cols: None,
            outline: SpriteOutline::Dark,
            inner_outline: SpriteOutline::Off,
            shade: SpriteShade::Smooth,
            palette: SpritePalette::None,
            bg: None,
            pad: None,
            fps: None,
            ssaa: None,
            atlas_format: AtlasFormat::Aseprite,
            gif_scale: None,
        }
    }
}

pub struct SpriteOutputs {
    pub png_bytes: Vec<u8>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub atlas_json: Value,
    pub atlas_text: String,
    pub gif_bytes: Option<Vec<u8>>,
    pub sheet_w: u32,
    pub sheet_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub frame_count: u32,
    pub ssaa_used: u32,
    pub unique_colors: usize,
}

struct SampledFrame {
    anim_name: String,
    frame_idx: u32,
    duration_s: f64,
    tris: Vec<Tri>,
}

struct DirEntry {
    label: String,
    yaw_deg: f64,
    pitch_deg: f64,
}

/// Renders a sprite sheet PNG, AutoSprite-compatible atlas JSON, and optional animated GIF.
pub fn render_sprite_sheet(
    model: &Model,
    opts: &SpriteOptions,
    with_gif: bool,
    png_basename: &str,
) -> Result<SpriteOutputs, String> {
    validate_options(opts)?;

    let sampled = sample_model_frames(model, opts)?;
    if sampled.is_empty() {
        return Err("no sprite frames to render".to_string());
    }

    let pad = opts.pad.unwrap_or_else(|| {
        let auto = if opts.outline == SpriteOutline::Off { 1 } else { 2 };
        auto.min(opts.cell_w.min(opts.cell_h) / 4)
    });

    let dirs = build_directions(opts);
    let frames_per_dir = sampled.len() as u32;

    let (cols, rows) = if opts.dirs == 1 {
        if let Some(c) = opts.cols {
            let cols = c.clamp(1, frames_per_dir);
            let rows = frames_per_dir.div_ceil(cols);
            (cols, rows)
        } else {
            (frames_per_dir, 1)
        }
    } else {
        (frames_per_dir, opts.dirs)
    };

    let sheet_w = cols * opts.cell_w;
    let sheet_h = rows * opts.cell_h;
    if sheet_w > 4096 || sheet_h > 4096 {
        return Err(format!(
            "sprite sheet {sheet_w}x{sheet_h} exceeds 4096x4096 limit; reduce --cell, --frames, or --dirs"
        ));
    }

    let (pivot_center, max_abs_x, min_cy, max_cy) =
        compute_locked_framing(&sampled, &dirs)?;

    let usable_w = (opts.cell_w as f64 - 2.0 * pad as f64).max(1.0);
    let usable_h = (opts.cell_h as f64 - 2.0 * pad as f64).max(1.0);
    let span_x = (2.0 * max_abs_x).max(1e-4);
    let span_y = (max_cy - min_cy).max(1e-4);
    let px_per_unit = (usable_w / span_x).min(usable_h / span_y);

    let cw = opts.cell_w as usize;
    let ch = opts.cell_h as usize;
    let ssaa_used = opts.ssaa.unwrap_or_else(|| {
        if opts.cell_w.max(opts.cell_h) <= 128 {
            2
        } else {
            1
        }
    });
    let depth_thresh = (max_abs_x + span_y).max(0.1) * 0.035;

    // Rasterize all (dir, frame) tiles with crisp binary alpha, optional inner creases, and silhouette outline.
    let mut tiles: Vec<Vec<u8>> = Vec::with_capacity(dirs.len() * sampled.len());
    for d in &dirs {
        let (dir_v, up_v) = camera_dir(d.yaw_deg, d.pitch_deg);
        let cam_dist = (max_abs_x + span_y) * 4.0 + 2.0;
        let eye = pivot_center.add(dir_v.scale(cam_dist));
        let view = Mat4::look_at(eye, pivot_center, up_v);

        for sf in &sampled {
            let (mut tile, z_buf, id_buf) = render_tile_ssaa(
                model,
                &sf.tris,
                &view,
                cw,
                ch,
                pad as f64,
                min_cy,
                px_per_unit,
                opts.shade,
                ssaa_used,
            );
            apply_inner_outline(&mut tile, &z_buf, &id_buf, cw, ch, opts.inner_outline, depth_thresh);
            apply_pixel_outline(&mut tile, cw, ch, opts.outline);
            tiles.push(tile);
        }
    }

    apply_sheet_palette(&mut tiles, &opts.palette);
    let unique_colors = count_unique_opaque_colors(&tiles);
    if let Some(bg_rgb) = opts.bg {
        fill_tile_backgrounds(&mut tiles, bg_rgb);
    }

    struct Placement<'a> {
        idx: usize,
        x: usize,
        y: usize,
        dir_label: &'a str,
        sf: &'a SampledFrame,
    }
    let mut canvas = vec![0u8; (sheet_w as usize) * (sheet_h as usize) * 4];
    let mut placements: Vec<Placement<'_>> = Vec::with_capacity(dirs.len() * sampled.len());

    if opts.dirs == 1 {
        for (fi, sf) in sampled.iter().enumerate() {
            let c = (fi as u32) % cols;
            let r = (fi as u32) / cols;
            let ox = (c * opts.cell_w) as usize;
            let oy = (r * opts.cell_h) as usize;
            blit_rgba(&mut canvas, sheet_w as usize, &tiles[fi], ox, oy, cw, ch);
            placements.push(Placement {
                idx: fi,
                x: ox,
                y: oy,
                dir_label: dirs[0].label.as_str(),
                sf,
            });
        }
    } else {
        let mut idx = 0usize;
        for (di, d) in dirs.iter().enumerate() {
            for (fi, sf) in sampled.iter().enumerate() {
                let tile_idx = di * sampled.len() + fi;
                let ox = fi * cw;
                let oy = di * ch;
                blit_rgba(&mut canvas, sheet_w as usize, &tiles[tile_idx], ox, oy, cw, ch);
                placements.push(Placement {
                    idx,
                    x: ox,
                    y: oy,
                    dir_label: d.label.as_str(),
                    sf,
                });
                idx += 1;
            }
        }
    }

    let png_bytes = encode_png(sheet_w, sheet_h, &canvas)?;

    let total_dur_s: f64 = sampled.iter().map(|s| s.duration_s).sum();
    let anim_meta = build_anim_summary(&sampled);
    let dir_labels: Vec<&str> = dirs.iter().map(|d| d.label.as_str()).collect();

    let (atlas_json, atlas_text) = match opts.atlas_format {
        AtlasFormat::Aseprite => {
            let mut frames_arr = Vec::with_capacity(placements.len());
            for p in &placements {
                let dur_ms = (p.sf.duration_s * 1000.0).round().max(1.0) as u32;
                let filename = if opts.dirs == 1 {
                    format!("{}_{}", p.sf.anim_name, p.sf.frame_idx)
                } else {
                    format!("{}_{}_{}", p.sf.anim_name, p.dir_label, p.sf.frame_idx)
                };
                frames_arr.push(json!({
                    "filename": filename,
                    "frame": { "x": p.x, "y": p.y, "w": opts.cell_w, "h": opts.cell_h },
                    "rotated": false,
                    "trimmed": false,
                    "spriteSourceSize": { "x": 0, "y": 0, "w": opts.cell_w, "h": opts.cell_h },
                    "sourceSize": { "w": opts.cell_w, "h": opts.cell_h },
                    "duration": dur_ms,
                }));
            }
            let mut tags = Vec::new();
            let anim_spans = build_anim_spans(&sampled);
            for (di, d) in dirs.iter().enumerate() {
                let dir_base = di * sampled.len();
                for (name, start, count) in &anim_spans {
                    let from = dir_base + start;
                    let to = from + count - 1;
                    let tag_name = if opts.dirs == 1 {
                        name.clone()
                    } else {
                        format!("{name}_{}", d.label)
                    };
                    tags.push(json!({
                        "name": tag_name,
                        "from": from,
                        "to": to,
                        "direction": "forward",
                    }));
                }
            }
            let val = json!({
                "frames": frames_arr,
                "meta": {
                    "app": "hakobench",
                    "image": png_basename,
                    "format": "RGBA8888",
                    "size": { "w": sheet_w, "h": sheet_h },
                    "scale": "1",
                    "cols": cols,
                    "rows": rows,
                    "view": opts.view.as_str(),
                    "shade": opts.shade.as_str(),
                    "directions": dir_labels,
                    "frameTags": tags,
                }
            });
            let txt = serde_json::to_string_pretty(&val)
                .map_err(|e| format!("failed to serialize aseprite atlas: {e}"))?;
            (val, txt)
        }
        AtlasFormat::AutoSprite => {
            let mut frames_map = Map::new();
            let mut ordered_entries: Vec<(String, Value)> = Vec::with_capacity(placements.len());
            for p in &placements {
                let entry = json!({
                    "x": p.x,
                    "y": p.y,
                    "w": opts.cell_w,
                    "h": opts.cell_h,
                    "duration": 1,
                    "dir": p.dir_label,
                    "anim": p.sf.anim_name,
                    "frame": p.sf.frame_idx,
                });
                frames_map.insert(p.idx.to_string(), entry.clone());
                ordered_entries.push((p.idx.to_string(), entry));
            }
            let meta_val = json!({
                "image": png_basename,
                "size": { "w": sheet_w, "h": sheet_h },
                "frame_size": { "w": opts.cell_w, "h": opts.cell_h },
                "duration_s": (total_dur_s * 1000.0).round() / 1000.0,
                "cols": cols,
                "rows": rows,
                "view": opts.view.as_str(),
                "shade": opts.shade.as_str(),
                "directions": dir_labels,
                "animations": anim_meta,
            });
            let val = json!({
                "frames": Value::Object(frames_map),
                "meta": meta_val,
            });
            let txt = format_autosprite_ordered(&ordered_entries, &meta_val)?;
            (val, txt)
        }
    };

    let gif_bytes = if with_gif {
        let scale = opts.gif_scale.unwrap_or_else(|| {
            let max_w_scale = (2048 / (opts.dirs * opts.cell_w).max(1)).max(1);
            let max_h_scale = (2048 / opts.cell_h.max(1)).max(1);
            let target = 128u32.div_ceil(opts.cell_h.max(1)).clamp(1, 6);
            target.min(max_w_scale).min(max_h_scale)
        });
        let gif_w = opts.dirs * opts.cell_w * scale;
        let gif_h = opts.cell_h * scale;
        if gif_w > 2048 || gif_h > 2048 {
            return Err(format!(
                "GIF frame dimensions {gif_w}x{gif_h} exceed 2048x2048 limit; reduce --gif-scale or --cell"
            ));
        }

        let mut gif_frames = Vec::with_capacity(sampled.len());
        for (fi, sf) in sampled.iter().enumerate() {
            let mut rgba = vec![0u8; (gif_w as usize) * (gif_h as usize) * 4];
            for di in 0..dirs.len() {
                let tile = &tiles[di * sampled.len() + fi];
                blit_scaled_nn(
                    &mut rgba,
                    gif_w as usize,
                    tile,
                    cw,
                    ch,
                    di * cw * (scale as usize),
                    0,
                    scale as usize,
                );
            }
            let delay_cs = ((sf.duration_s * 100.0).round() as u16).clamp(3, 500);
            gif_frames.push(GifFrame {
                width: gif_w,
                height: gif_h,
                rgba,
                delay_cs,
            });
        }
        Some(encode_animated_gif(&gif_frames, opts.bg.is_none())?)
    } else {
        None
    };

    Ok(SpriteOutputs {
        png_bytes,
        atlas_json,
        atlas_text,
        gif_bytes,
        sheet_w,
        sheet_h,
        cols,
        rows,
        frame_count: dirs.len() as u32 * frames_per_dir,
        ssaa_used,
        unique_colors,
    })
}

fn validate_options(opts: &SpriteOptions) -> Result<(), String> {
    if !(8..=512).contains(&opts.cell_w) || !(8..=512).contains(&opts.cell_h) {
        return Err(format!(
            "invalid --cell {}x{} (supported range: 8..=512)",
            opts.cell_w, opts.cell_h
        ));
    }
    if !matches!(opts.dirs, 1 | 2 | 4 | 8) {
        return Err(format!(
            "invalid --dirs {} (expected 1, 2, 4, or 8)",
            opts.dirs
        ));
    }
    if let Some(s) = opts.ssaa {
        if s != 1 && s != 2 {
            return Err(format!("invalid --ssaa {s} (expected 1 or 2)"));
        }
    }
    if let Some(fps) = opts.fps {
        if !fps.is_finite() || fps <= 0.0 || fps > 120.0 {
            return Err("invalid --fps (expected 0 < fps <= 120)".to_string());
        }
    }
    if let Some(s) = opts.gif_scale {
        if !(1..=8).contains(&s) {
            return Err("invalid --gif-scale (expected 1..=8)".to_string());
        }
    }
    if let Some(p) = opts.pad {
        let max_pad = opts.cell_w.min(opts.cell_h) / 4;
        if p > max_pad {
            return Err(format!(
                "invalid --pad {p} (must be <= {max_pad} for {}x{} cell)",
                opts.cell_w, opts.cell_h
            ));
        }
    }
    if let SpritePalette::Custom(ref cols) = opts.palette {
        if cols.is_empty() || cols.len() > 256 {
            return Err("custom palette must have 1..=256 colors".to_string());
        }
    }
    for req in &opts.anims {
        if req.frames == 0 || req.frames > 64 {
            return Err(format!(
                "invalid frame count {} for animation '{}' (expected 1..=64)",
                req.frames, req.name
            ));
        }
    }
    Ok(())
}

fn sample_model_frames(model: &Model, opts: &SpriteOptions) -> Result<Vec<SampledFrame>, String> {
    if opts.anims.is_empty() {
        let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
        let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
        let dur = opts.fps.map(|f| 1.0 / f).unwrap_or(0.2);
        return Ok(vec![SampledFrame {
            anim_name: "pose".to_string(),
            frame_idx: 0,
            duration_s: dur,
            tris,
        }]);
    }

    let mut out = Vec::new();
    for req in &opts.anims {
        let anim_idx = model
            .animations
            .iter()
            .position(|a| a.name == req.name)
            .ok_or_else(|| format!("animation '{}' not found", req.name))?;
        let anim = &model.animations[anim_idx];
        let frames = req.frames;
        let frame_dur = opts.fps.map(|f| 1.0 / f).unwrap_or_else(|| {
            if anim.length > 1e-6 {
                anim.length / (frames as f64)
            } else {
                0.125
            }
        });

        for k in 0..frames {
            let t = if frames == 1 || anim.length <= 1e-6 {
                0.0
            } else if anim.loop_mode == AnimLoop::Loop {
                anim.length * (k as f64) / (frames as f64)
            } else {
                anim.length * (k as f64) / ((frames - 1) as f64)
            };
            let trs = model.evaluate_animation(anim_idx, t);
            let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(Some(&trs));
            let tris = collect_triangles(model, &cube_worlds, &mesh_worlds);
            out.push(SampledFrame {
                anim_name: req.name.clone(),
                frame_idx: k,
                duration_s: frame_dur,
                tris,
            });
        }
    }
    Ok(out)
}

fn build_directions(opts: &SpriteOptions) -> Vec<DirEntry> {
    let (def_yaw, def_pitch) = opts.view.default_yaw_pitch();
    let yaw = opts.yaw_deg.unwrap_or(def_yaw);
    let pitch = opts.pitch_deg.unwrap_or(def_pitch);

    match opts.dirs {
        1 => vec![DirEntry {
            label: opts.view.as_str().to_string(),
            yaw_deg: yaw,
            pitch_deg: pitch,
        }],
        2 => {
            if opts.view == SpriteViewPreset::Side {
                vec![
                    DirEntry {
                        label: "right".to_string(),
                        yaw_deg: yaw,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "left".to_string(),
                        yaw_deg: yaw + 180.0,
                        pitch_deg: pitch,
                    },
                ]
            } else {
                vec![
                    DirEntry {
                        label: "south".to_string(),
                        yaw_deg: yaw,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "north".to_string(),
                        yaw_deg: yaw + 180.0,
                        pitch_deg: pitch,
                    },
                ]
            }
        }
        4 => {
            if opts.view == SpriteViewPreset::Iso {
                vec![
                    DirEntry {
                        label: "se".to_string(),
                        yaw_deg: yaw,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "ne".to_string(),
                        yaw_deg: yaw + 90.0,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "nw".to_string(),
                        yaw_deg: yaw + 180.0,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "sw".to_string(),
                        yaw_deg: yaw + 270.0,
                        pitch_deg: pitch,
                    },
                ]
            } else {
                vec![
                    DirEntry {
                        label: "south".to_string(),
                        yaw_deg: yaw,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "west".to_string(),
                        yaw_deg: yaw - 90.0,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "east".to_string(),
                        yaw_deg: yaw + 90.0,
                        pitch_deg: pitch,
                    },
                    DirEntry {
                        label: "north".to_string(),
                        yaw_deg: yaw + 180.0,
                        pitch_deg: pitch,
                    },
                ]
            }
        }
        8 => vec![
            DirEntry {
                label: "s".to_string(),
                yaw_deg: yaw,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "sw".to_string(),
                yaw_deg: yaw - 45.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "w".to_string(),
                yaw_deg: yaw - 90.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "nw".to_string(),
                yaw_deg: yaw - 135.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "n".to_string(),
                yaw_deg: yaw + 180.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "ne".to_string(),
                yaw_deg: yaw + 135.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "e".to_string(),
                yaw_deg: yaw + 90.0,
                pitch_deg: pitch,
            },
            DirEntry {
                label: "se".to_string(),
                yaw_deg: yaw + 45.0,
                pitch_deg: pitch,
            },
        ],
        _ => unreachable!(),
    }
}

fn camera_dir(yaw_deg: f64, pitch_deg: f64) -> (Vec3, Vec3) {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians();
    let dir = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        -yaw.cos() * pitch.cos(),
    )
    .normalize();
    let up = if pitch.abs() > 89.0_f64.to_radians() {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    (dir, up)
}

fn compute_locked_framing(
    sampled: &[SampledFrame],
    dirs: &[DirEntry],
) -> Result<(Vec3, f64, f64, f64), String> {
    let mut min_v = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max_v = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut any_tri = false;

    for sf in sampled {
        for tri in &sf.tris {
            any_tri = true;
            for p in tri.p {
                min_v.x = min_v.x.min(p.x);
                min_v.y = min_v.y.min(p.y);
                min_v.z = min_v.z.min(p.z);
                max_v.x = max_v.x.max(p.x);
                max_v.y = max_v.y.max(p.y);
                max_v.z = max_v.z.max(p.z);
            }
        }
    }
    if !any_tri {
        return Err("model has no visible geometry to render".to_string());
    }

    let pivot_center = Vec3::new(
        0.5 * (min_v.x + max_v.x),
        min_v.y,
        0.5 * (min_v.z + max_v.z),
    );
    let diag = max_v.sub(min_v).length().max(0.1);
    let cam_dist = diag * 4.0 + 2.0;

    let mut max_abs_x = 0.0f64;
    let mut min_cy = f64::INFINITY;
    let mut max_cy = f64::NEG_INFINITY;

    for d in dirs {
        let (dir_v, up_v) = camera_dir(d.yaw_deg, d.pitch_deg);
        let eye = pivot_center.add(dir_v.scale(cam_dist));
        let view = Mat4::look_at(eye, pivot_center, up_v);
        for sf in sampled {
            for tri in &sf.tris {
                for p in tri.p {
                    let c = view.transform_point(p);
                    max_abs_x = max_abs_x.max(c.x.abs());
                    min_cy = min_cy.min(c.y);
                    max_cy = max_cy.max(c.y);
                }
            }
        }
    }

    Ok((pivot_center, max_abs_x, min_cy, max_cy))
}

#[allow(clippy::too_many_arguments)]
fn render_tile_ssaa(
    model: &Model,
    tris: &[Tri],
    view: &Mat4,
    w: usize,
    h: usize,
    pad: f64,
    min_cy: f64,
    px_per_unit: f64,
    shade_mode: SpriteShade,
    ssaa: u32,
) -> (Vec<u8>, Vec<f64>, Vec<u32>) {
    if ssaa <= 1 {
        return rasterize_ortho_tile(model, tris, view, w, h, pad, min_cy, px_per_unit, shade_mode);
    }

    let hw = w * 2;
    let hh = h * 2;
    let (hi_rgba, hi_z, hi_id) = rasterize_ortho_tile(
        model,
        tris,
        view,
        hw,
        hh,
        pad * 2.0,
        min_cy,
        px_per_unit * 2.0,
        shade_mode,
    );

    let mut rgba = vec![0u8; w * h * 4];
    let mut z_buf = vec![f64::INFINITY; w * h];
    let mut id_buf = vec![0u32; w * h];

    for y in 0..h {
        for x in 0..w {
            let mut best_z = f64::INFINITY;
            let mut best_sub = None;
            for dy in 0..2 {
                for dx in 0..2 {
                    let sidx = (y * 2 + dy) * hw + (x * 2 + dx);
                    if hi_rgba[sidx * 4 + 3] >= 128 && hi_z[sidx] < best_z {
                        best_z = hi_z[sidx];
                        best_sub = Some(sidx);
                    }
                }
            }
            if let Some(sidx) = best_sub {
                let didx = y * w + x;
                z_buf[didx] = hi_z[sidx];
                id_buf[didx] = hi_id[sidx];
                rgba[didx * 4..didx * 4 + 4].copy_from_slice(&hi_rgba[sidx * 4..sidx * 4 + 4]);
            }
        }
    }

    (rgba, z_buf, id_buf)
}

#[allow(clippy::too_many_arguments)]
fn rasterize_ortho_tile(
    model: &Model,
    tris: &[Tri],
    view: &Mat4,
    w: usize,
    h: usize,
    pad: f64,
    min_cy: f64,
    px_per_unit: f64,
    shade_mode: SpriteShade,
) -> (Vec<u8>, Vec<f64>, Vec<u32>) {
    let mut rgba = vec![0u8; w * h * 4];
    let mut z_buf = vec![f64::INFINITY; w * h];
    let mut id_buf = vec![0u32; w * h];

    let key_light = Vec3::new(0.38, 0.72, 0.58).normalize();
    let fill_light = Vec3::new(-0.55, 0.25, 0.45).normalize();
    let view_dir = Vec3::new(0.0, 0.0, 1.0);
    let half_vec = key_light.add(view_dir).normalize();

    let half_w = (w as f64) * 0.5;
    let ground_y = (h as f64) - pad;

    for tri in tris {
        let c0 = view.transform_point(tri.p[0]);
        let c1 = view.transform_point(tri.p[1]);
        let c2 = view.transform_point(tri.p[2]);

        let sx0 = half_w + c0.x * px_per_unit;
        let sy0 = ground_y - (c0.y - min_cy) * px_per_unit;
        let sx1 = half_w + c1.x * px_per_unit;
        let sy1 = ground_y - (c1.y - min_cy) * px_per_unit;
        let sx2 = half_w + c2.x * px_per_unit;
        let sy2 = ground_y - (c2.y - min_cy) * px_per_unit;

        let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
        if area.abs() < 1e-6 {
            continue;
        }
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

                let ndotl = n_cam.dot(key_light).max(0.0);
                let fill = n_cam.dot(fill_light).max(0.0);

                match tri.source {
                    TriSource::Tex(tex_idx) => {
                        let u = w0 * tri.uv[0][0] + w1 * tri.uv[1][0] + w2 * tri.uv[2][0];
                        let v = w0 * tri.uv[0][1] + w1 * tri.uv[1][1] + w2 * tri.uv[2][1];
                        let texel = sample_texture(model, tex_idx, u, v);
                        if texel[3] < 128 {
                            continue;
                        }
                        z_buf[pidx] = depth;
                        id_buf[pidx] = tri.part_id;
                        let shade = match shade_mode {
                            SpriteShade::Flat => 1.0,
                            SpriteShade::Toon => {
                                let lit = 0.78 * ndotl + 0.22 * fill;
                                if lit > 0.62 {
                                    1.06
                                } else if lit > 0.26 {
                                    0.90
                                } else {
                                    0.66
                                }
                            }
                            SpriteShade::Smooth => {
                                let is_linear = tex_idx
                                    .and_then(|ti| model.textures.get(ti))
                                    .map(|t| t.linear_filter)
                                    .unwrap_or(false);
                                if is_linear {
                                    0.80 + 0.16 * ndotl + 0.04 * fill
                                } else {
                                    0.58 + 0.34 * ndotl + 0.08 * fill
                                }
                            }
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
                        if mat.color[3] < 128 {
                            continue;
                        }
                        z_buf[pidx] = depth;
                        id_buf[pidx] = tri.part_id;
                        let em_s = mat.emissive_strength as f64 * 0.45;
                        let base = pidx * 4;
                        match shade_mode {
                            SpriteShade::Flat => {
                                for c in 0..3 {
                                    let em_c = mat.emissive[c] as f64 * em_s;
                                    rgba[base + c] =
                                        (mat.color[c] as f64 + em_c).round().clamp(0.0, 255.0) as u8;
                                }
                            }
                            SpriteShade::Toon => {
                                let lit = 0.78 * ndotl + 0.22 * fill;
                                let cel = if lit > 0.62 {
                                    1.06
                                } else if lit > 0.26 {
                                    0.90
                                } else {
                                    0.66
                                };
                                let spec_cel =
                                    if mat.metallic > 0.5 && n_cam.dot(half_vec) > 0.92 {
                                        55.0
                                    } else {
                                        0.0
                                    };
                                for c in 0..3 {
                                    let em_c = mat.emissive[c] as f64 * em_s;
                                    rgba[base + c] = (mat.color[c] as f64 * cel + spec_cel + em_c)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8;
                                }
                            }
                            SpriteShade::Smooth => {
                                let diffuse = 0.54 + 0.36 * ndotl + 0.10 * fill;
                                let rough = (mat.roughness as f64).clamp(0.08, 1.0);
                                let shininess = 8.0 + (1.0 - rough) * 56.0;
                                let spec_power =
                                    (1.0 - rough * 0.85) * (0.25 + 0.55 * mat.metallic as f64);
                                let spec =
                                    n_cam.dot(half_vec).max(0.0).powf(shininess) * spec_power * 255.0;
                                for c in 0..3 {
                                    let base_c = mat.color[c] as f64 * diffuse;
                                    let spec_c = if mat.metallic > 0.4 {
                                        spec * (0.4 + 0.6 * (mat.color[c] as f64 / 255.0))
                                    } else {
                                        spec
                                    };
                                    let em_c = mat.emissive[c] as f64 * em_s;
                                    rgba[base + c] =
                                        (base_c + spec_c + em_c).round().clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                        rgba[base + 3] = 255;
                    }
                }
            }
        }
    }

    (rgba, z_buf, id_buf)
}

fn apply_inner_outline(
    rgba: &mut [u8],
    z_buf: &[f64],
    id_buf: &[u32],
    w: usize,
    h: usize,
    mode: SpriteOutline,
    depth_thresh: f64,
) {
    if mode == SpriteOutline::Off {
        return;
    }
    let src = rgba.to_vec();
    for y in 0..h {
        for x in 0..w {
            let a = y * w + x;
            if src[a * 4 + 3] < 128 {
                continue;
            }
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if nx >= w || ny >= h {
                    continue;
                }
                let b = ny * w + nx;
                if src[b * 4 + 3] < 128 {
                    continue;
                }
                if id_buf[a] != id_buf[b] && (z_buf[a] - z_buf[b]).abs() > depth_thresh {
                    let far = if z_buf[a] > z_buf[b] { a } else { b };
                    let fi = far * 4;
                    match mode {
                        SpriteOutline::Black => {
                            rgba[fi..fi + 4].copy_from_slice(&[16, 16, 22, 255]);
                        }
                        SpriteOutline::Dark => {
                            rgba[fi] = ((src[fi] as f64) * 0.45).round() as u8;
                            rgba[fi + 1] = ((src[fi + 1] as f64) * 0.45).round() as u8;
                            rgba[fi + 2] = ((src[fi + 2] as f64) * 0.47).round() as u8;
                            rgba[fi + 3] = 255;
                        }
                        SpriteOutline::Off => {}
                    }
                }
            }
        }
    }
}

fn apply_pixel_outline(rgba: &mut [u8], w: usize, h: usize, mode: SpriteOutline) {
    if mode == SpriteOutline::Off {
        return;
    }
    let src = rgba.to_vec();
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if src[idx + 3] >= 128 {
                continue;
            }
            let mut sum = [0u32; 3];
            let mut cnt = 0u32;
            let neighbors = [
                (x > 0).then(|| (x - 1, y)),
                (x + 1 < w).then(|| (x + 1, y)),
                (y > 0).then(|| (x, y - 1)),
                (y + 1 < h).then(|| (x, y + 1)),
            ];
            for nb in neighbors.into_iter().flatten() {
                let ni = (nb.1 * w + nb.0) * 4;
                if src[ni + 3] >= 128 {
                    sum[0] += src[ni] as u32;
                    sum[1] += src[ni + 1] as u32;
                    sum[2] += src[ni + 2] as u32;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                match mode {
                    SpriteOutline::Black => {
                        rgba[idx..idx + 4].copy_from_slice(&[12, 12, 18, 255]);
                    }
                    SpriteOutline::Dark => {
                        rgba[idx] = ((sum[0] as f64 / cnt as f64) * 0.36).round() as u8;
                        rgba[idx + 1] = ((sum[1] as f64 / cnt as f64) * 0.36).round() as u8;
                        rgba[idx + 2] = ((sum[2] as f64 / cnt as f64) * 0.38).round() as u8;
                        rgba[idx + 3] = 255;
                    }
                    SpriteOutline::Off => {}
                }
            }
        }
    }
}

fn apply_sheet_palette(tiles: &mut [Vec<u8>], palette: &SpritePalette) {
    let target_palette: Vec<[u8; 3]> = match palette {
        SpritePalette::None => return,
        SpritePalette::Pyxel16 => PYXEL_PALETTE.to_vec(),
        SpritePalette::Custom(cols) => cols.clone(),
        SpritePalette::Auto16 | SpritePalette::Auto32 => {
            let max_c = if *palette == SpritePalette::Auto16 {
                16
            } else {
                32
            };
            let mut samples = Vec::new();
            for tile in tiles.iter() {
                for px in tile.chunks_exact(4) {
                    if px[3] >= 128 {
                        samples.push([px[0], px[1], px[2]]);
                    }
                }
            }
            if samples.is_empty() {
                return;
            }
            quantize_median_cut(&samples, max_c)
        }
    };

    if target_palette.is_empty() {
        return;
    }

    let mut cache: HashMap<[u8; 3], [u8; 3]> = HashMap::new();
    for tile in tiles.iter_mut() {
        for px in tile.chunks_exact_mut(4) {
            if px[3] >= 128 {
                let key = [px[0], px[1], px[2]];
                let mapped = *cache.entry(key).or_insert_with(|| {
                    let idx = nearest_palette_index(key, &target_palette);
                    target_palette[idx]
                });
                px[0] = mapped[0];
                px[1] = mapped[1];
                px[2] = mapped[2];
            }
        }
    }
}

fn count_unique_opaque_colors(tiles: &[Vec<u8>]) -> usize {
    let mut set: HashSet<[u8; 3]> = HashSet::new();
    for tile in tiles {
        for px in tile.chunks_exact(4) {
            if px[3] >= 128 {
                set.insert([px[0], px[1], px[2]]);
            }
        }
    }
    set.len()
}

fn fill_tile_backgrounds(tiles: &mut [Vec<u8>], bg: [u8; 3]) {
    for tile in tiles.iter_mut() {
        for px in tile.chunks_exact_mut(4) {
            if px[3] < 128 {
                px[0] = bg[0];
                px[1] = bg[1];
                px[2] = bg[2];
                px[3] = 255;
            }
        }
    }
}

fn blit_rgba(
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

#[allow(clippy::too_many_arguments)]
fn blit_scaled_nn(
    dst: &mut [u8],
    dst_w: usize,
    src: &[u8],
    sw: usize,
    sh: usize,
    ox: usize,
    oy: usize,
    scale: usize,
) {
    for sy in 0..sh {
        for sx in 0..sw {
            let sidx = (sy * sw + sx) * 4;
            let px = [src[sidx], src[sidx + 1], src[sidx + 2], src[sidx + 3]];
            for dy in 0..scale {
                let ty = oy + sy * scale + dy;
                for dx in 0..scale {
                    let tx = ox + sx * scale + dx;
                    let didx = (ty * dst_w + tx) * 4;
                    dst[didx..didx + 4].copy_from_slice(&px);
                }
            }
        }
    }
}

fn build_anim_spans(sampled: &[SampledFrame]) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < sampled.len() {
        let name = &sampled[start].anim_name;
        let mut end = start + 1;
        while end < sampled.len() && &sampled[end].anim_name == name {
            end += 1;
        }
        out.push((name.clone(), start, end - start));
        start = end;
    }
    out
}

fn build_anim_summary(sampled: &[SampledFrame]) -> Vec<Value> {
    build_anim_spans(sampled)
        .into_iter()
        .map(|(name, start, count)| {
            json!({
                "name": name,
                "start": start,
                "count": count,
            })
        })
        .collect()
}

fn format_autosprite_ordered(entries: &[(String, Value)], meta: &Value) -> Result<String, String> {
    let mut out = String::from("{\n  \"frames\": {\n");
    for (ei, (k, v)) in entries.iter().enumerate() {
        let v_str = serde_json::to_string_pretty(v)
            .map_err(|e| format!("failed to serialize frame '{k}': {e}"))?;
        let mut indented = String::new();
        for (li, line) in v_str.lines().enumerate() {
            if li > 0 {
                indented.push('\n');
            }
            indented.push_str("    ");
            indented.push_str(line);
        }
        out.push_str(&format!("    \"{k}\": {}", indented.trim_start()));
        if ei + 1 < entries.len() {
            out.push(',');
        }
        out.push('\n');
    }
    let meta_str = serde_json::to_string_pretty(meta)
        .map_err(|e| format!("failed to serialize meta: {e}"))?;
    let mut meta_indented = String::new();
    for (li, line) in meta_str.lines().enumerate() {
        if li > 0 {
            meta_indented.push('\n');
        }
        meta_indented.push_str("  ");
        meta_indented.push_str(line);
    }
    out.push_str(&format!("  }},\n  \"meta\": {}\n}}\n", meta_indented.trim_start()));
    Ok(out)
}

/// Parses a Lospec-style `.hex` palette file (`RRGGBB` or `#RRGGBB` lines).
pub fn parse_hex_palette(text: &str) -> Result<Vec<[u8; 3]>, String> {
    let mut cols = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        let hex = line.strip_prefix('#').unwrap_or(line);
        if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            // Skip full-line comments beginning with `# `
            if line.starts_with('#') && line[1..].contains(char::is_whitespace) {
                continue;
            }
            return Err(format!("invalid hex color at line {}: '{}'", ln + 1, raw.trim()));
        }
        let r = u8::from_str_radix(&hex[0..2], 16).map_err(|e| e.to_string())?;
        let g = u8::from_str_radix(&hex[2..4], 16).map_err(|e| e.to_string())?;
        let b = u8::from_str_radix(&hex[4..6], 16).map_err(|e| e.to_string())?;
        cols.push([r, g, b]);
    }
    if cols.is_empty() || cols.len() > 256 {
        return Err(format!("palette must contain 1..=256 colors (got {})", cols.len()));
    }
    Ok(cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::decode_png;
    use crate::input::parse_ai_json;

    fn sample_animated_model() -> Model {
        let json = r##"{
          "name": "sprite_bot",
          "palette": { "body": "#3c78d8", "visor": "#ffd966", "limb": "#cc4125" },
          "groups": [
            { "name": "root", "pivot": [0, 0, 0] },
            { "name": "leg_l", "parent": "root", "pivot": [2, 6, 0] },
            { "name": "leg_r", "parent": "root", "pivot": [-2, 6, 0] }
          ],
          "parts": [
            { "name": "torso", "group": "root", "from": [-4, 6, -3], "size": [8, 10, 6], "color": "body" },
            { "name": "head", "group": "root", "from": [-3, 16, -3], "size": [6, 6, 6], "color": "visor" },
            { "name": "leg_l_box", "group": "leg_l", "from": [1, 0, -1.5], "size": [3, 6, 3], "color": "limb" },
            { "name": "leg_r_box", "group": "leg_r", "from": [-4, 0, -1.5], "size": [3, 6, 3], "color": "limb" }
          ],
          "animations": [
            {
              "name": "walk",
              "length": 1.0,
              "loop": "loop",
              "tracks": {
                "leg_l": { "rot": [[0, [25, 0, 0]], [0.5, [-25, 0, 0]], [1.0, [25, 0, 0]]] },
                "leg_r": { "rot": [[0, [-25, 0, 0]], [0.5, [25, 0, 0]], [1.0, [-25, 0, 0]]] }
              }
            }
          ]
        }"##;
        parse_ai_json(json, false).unwrap()
    }

    #[test]
    fn test_sprite_single_and_multidir_sheet_and_atlas() {
        let model = sample_animated_model();
        let opts_ase = SpriteOptions {
            cell_w: 32,
            cell_h: 32,
            view: SpriteViewPreset::TopDown,
            dirs: 4,
            anims: vec![AnimRequest {
                name: "walk".to_string(),
                frames: 4,
            }],
            ..Default::default()
        };
        let out_ase = render_sprite_sheet(&model, &opts_ase, false, "bot_4dir.png").unwrap();
        assert_eq!(out_ase.sheet_w, 128);
        assert_eq!(out_ase.sheet_h, 128);
        assert_eq!(out_ase.cols, 4);
        assert_eq!(out_ase.rows, 4);
        assert_eq!(out_ase.frame_count, 16);
        assert_eq!(out_ase.ssaa_used, 2);

        let img = decode_png(&out_ase.png_bytes).unwrap();
        assert_eq!(img.width, 128);
        assert_eq!(img.height, 128);
        assert!(img.pixels.chunks_exact(4).all(|px| px[3] == 0 || px[3] == 255));
        assert!(img.pixels.chunks_exact(4).any(|px| px[3] == 255));
        assert!(img.pixels.chunks_exact(4).any(|px| px[3] == 0));

        // Default Aseprite array format checks
        let frames_arr = out_ase.atlas_json["frames"].as_array().unwrap();
        assert_eq!(frames_arr.len(), 16);
        assert_eq!(frames_arr[0]["frame"]["x"], 0);
        assert_eq!(frames_arr[5]["frame"]["x"], 32);
        assert_eq!(frames_arr[5]["frame"]["y"], 32);
        assert_eq!(frames_arr[0]["duration"], 250);
        assert_eq!(out_ase.atlas_json["meta"]["frameTags"][3]["name"], "walk_north");

        // AutoSprite format + strict numeric key order check
        let opts_auto = SpriteOptions {
            atlas_format: AtlasFormat::AutoSprite,
            ..opts_ase
        };
        let out_auto = render_sprite_sheet(&model, &opts_auto, false, "bot_4dir.png").unwrap();
        assert_eq!(out_auto.atlas_json["meta"]["size"]["w"], 128);
        assert_eq!(out_auto.atlas_json["meta"]["frame_size"]["w"], 32);
        assert_eq!(out_auto.atlas_json["frames"]["0"]["x"], 0);
        assert_eq!(out_auto.atlas_json["frames"]["5"]["x"], 32);
        assert_eq!(out_auto.atlas_json["frames"]["5"]["y"], 32);
        assert_eq!(out_auto.atlas_json["frames"]["15"]["dir"], "north");
        let p2 = out_auto.atlas_text.find("\"2\":").unwrap();
        let p10 = out_auto.atlas_text.find("\"10\":").unwrap();
        assert!(p2 < p10, "AutoSprite keys must be numerically ordered");
    }

    #[test]
    fn test_sprite_palette_auto16_and_pyxel16_and_bg() {
        let model = sample_animated_model();
        let opts16 = SpriteOptions {
            cell_w: 24,
            cell_h: 24,
            dirs: 1,
            cols: Some(2),
            anims: vec![AnimRequest {
                name: "walk".to_string(),
                frames: 4,
            }],
            palette: SpritePalette::Auto16,
            ..Default::default()
        };
        let out16 = render_sprite_sheet(&model, &opts16, false, "bot_16.png").unwrap();
        assert_eq!(out16.sheet_w, 48);
        assert_eq!(out16.sheet_h, 48);
        assert!(out16.unique_colors <= 16);

        let opts_pyx = SpriteOptions {
            cell_w: 24,
            cell_h: 24,
            palette: SpritePalette::Pyxel16,
            bg: Some([10, 20, 30]),
            ..Default::default()
        };
        let out_pyx = render_sprite_sheet(&model, &opts_pyx, false, "bot_pyx.png").unwrap();
        let img = decode_png(&out_pyx.png_bytes).unwrap();
        assert!(img.pixels.chunks_exact(4).all(|px| px[3] == 255));
    }

    #[test]
    fn test_sprite_gif_generation() {
        let model = sample_animated_model();
        let opts = SpriteOptions {
            cell_w: 32,
            cell_h: 32,
            dirs: 4,
            anims: vec![AnimRequest {
                name: "walk".to_string(),
                frames: 4,
            }],
            gif_scale: Some(2),
            ..Default::default()
        };
        let out = render_sprite_sheet(&model, &opts, true, "bot.png").unwrap();
        let gif = out.gif_bytes.unwrap();
        assert_eq!(&gif[..6], b"GIF89a");
        assert_eq!(*gif.last().unwrap(), 0x3B);
    }

    #[test]
    fn test_sprite_bounds_validation() {
        let model = sample_animated_model();
        let bad_dirs = SpriteOptions {
            dirs: 3,
            ..Default::default()
        };
        assert!(render_sprite_sheet(&model, &bad_dirs, false, "x.png").is_err());

        let bad_cell = SpriteOptions {
            cell_w: 4,
            ..Default::default()
        };
        assert!(render_sprite_sheet(&model, &bad_cell, false, "x.png").is_err());

        let missing_anim = SpriteOptions {
            anims: vec![AnimRequest {
                name: "jump".to_string(),
                frames: 4,
            }],
            ..Default::default()
        };
        assert!(render_sprite_sheet(&model, &missing_anim, false, "x.png").is_err());
    }

    #[test]
    fn test_sprite_shade_modes_differ() {
        let model = sample_animated_model();
        let o_smooth = SpriteOptions {
            cell_w: 48,
            cell_h: 48,
            view: SpriteViewPreset::Iso,
            shade: SpriteShade::Smooth,
            ..Default::default()
        };
        let o_toon = SpriteOptions {
            shade: SpriteShade::Toon,
            ..o_smooth.clone()
        };
        let o_flat = SpriteOptions {
            shade: SpriteShade::Flat,
            ..o_smooth.clone()
        };
        let r_s = render_sprite_sheet(&model, &o_smooth, false, "s.png").unwrap();
        let r_t = render_sprite_sheet(&model, &o_toon, false, "t.png").unwrap();
        let r_f = render_sprite_sheet(&model, &o_flat, false, "f.png").unwrap();
        assert_ne!(r_s.png_bytes, r_t.png_bytes);
        assert_ne!(r_t.png_bytes, r_f.png_bytes);
        assert!(r_f.unique_colors < r_s.unique_colors);
        assert_eq!(r_t.atlas_json["meta"]["shade"], "toon");
    }

    #[test]
    fn test_sprite_ssaa_preserves_thin_blade() {
        let thin_json = r##"{
          "name": "thin_rod",
          "palette": { "steel": "#dde4f0" },
          "groups": [{ "name": "root", "pivot": [0, 0, 0] }],
          "parts": [
            { "name": "hilt", "group": "root", "from": [-2, 0, -2], "size": [4, 2, 4], "color": "steel" },
            { "name": "rod", "group": "root", "shape": "cone", "pos": [0, 2, 0], "pivot": [0, 2, 0], "r_bottom": 0.18, "r_top": 0.04, "h": 18.0, "seg": 6, "rot": [35, 0, 0], "color": "steel" }
          ]
        }"##;
        let model = parse_ai_json(thin_json, false).unwrap();
        let o1 = SpriteOptions {
            cell_w: 64,
            cell_h: 64,
            view: SpriteViewPreset::Side,
            outline: SpriteOutline::Off,
            shade: SpriteShade::Toon,
            ssaa: Some(1),
            ..Default::default()
        };
        let o2 = SpriteOptions {
            ssaa: Some(2),
            ..o1.clone()
        };
        let r1 = decode_png(&render_sprite_sheet(&model, &o1, false, "1.png").unwrap().png_bytes).unwrap();
        let r2 = decode_png(&render_sprite_sheet(&model, &o2, false, "2.png").unwrap().png_bytes).unwrap();
        let c1 = r1.pixels.chunks_exact(4).filter(|p| p[3] == 255).count();
        let c2 = r2.pixels.chunks_exact(4).filter(|p| p[3] == 255).count();
        assert!(c2 > c1, "ssaa=2 should capture more thin blade pixels ({c2} vs {c1})");
    }

    #[test]
    fn test_sprite_inner_outline_darkens_overlap() {
        let overlap_json = r##"{
          "name": "overlap",
          "palette": { "a": "#d0d0d0", "b": "#d0d0d0" },
          "groups": [{ "name": "root", "pivot": [0, 0, 0] }],
          "parts": [
            { "name": "back", "group": "root", "from": [-5, 0, 0], "size": [10, 12, 2], "color": "a" },
            { "name": "front", "group": "root", "from": [-2, 3, -3], "size": [4, 6, 2], "color": "b" }
          ]
        }"##;
        let model = parse_ai_json(overlap_json, false).unwrap();
        let o_off = SpriteOptions {
            cell_w: 48,
            cell_h: 48,
            view: SpriteViewPreset::Front,
            shade: SpriteShade::Flat,
            inner_outline: SpriteOutline::Off,
            ..Default::default()
        };
        let o_on = SpriteOptions {
            inner_outline: SpriteOutline::Dark,
            ..o_off.clone()
        };
        let r_off = render_sprite_sheet(&model, &o_off, false, "off.png").unwrap();
        let r_on = render_sprite_sheet(&model, &o_on, false, "on.png").unwrap();
        assert_ne!(r_off.png_bytes, r_on.png_bytes);
        assert!(r_on.unique_colors > r_off.unique_colors);
    }
}
