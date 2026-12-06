//! Image (`png`/`jpg`) and video (`mp4`/`mov`/`webm`) inspection, palette extraction,
//! and 4-view orthographic silhouette + color matching against `hakobench` models.

use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::codec::{decode_image_file, encode_png, quantize_rgb_pyxel, RgbaImage};
use crate::model::Model;
use crate::render::{draw_label, render_cardinal_match_views, MatchRenderView};

const COMP_SIZE: usize = 96;
const COMP_INNER: usize = 88;
const COMP_BOTTOM_Y: usize = 92;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutMode {
    Auto,
    TwoByTwo,
    Single,
}

#[derive(Debug, Clone)]
pub struct MatchOptions {
    pub layout: LayoutMode,
    pub frames: Option<usize>,
    pub times: Option<Vec<f64>>,
    pub bg_tol: f64,
    pub preset_pyxel: bool,
    pub sheet_out: Option<String>,
    pub diff_out: Option<String>,
    pub size: u32,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            layout: LayoutMode::Auto,
            frames: None,
            times: None,
            bg_tol: 28.0,
            preset_pyxel: false,
            sheet_out: None,
            diff_out: None,
            size: 160,
        }
    }
}

#[derive(Debug, Clone)]
struct PanelData {
    label: String,
    t_sec: Option<f64>,
    img: RgbaImage,
    mask: Vec<bool>,
    bg_rgb: [u8; 3],
    bbox: Option<[usize; 4]>, // min_x, min_y, max_x, max_y (inclusive)
    aspect_wh: f64,
    fill_ratio: f64,
    symmetry_x: f64,
    centroid_xy: [f64; 2],
}

#[derive(Debug, Clone)]
struct PaletteSwatch {
    rgb: [u8; 3],
    hex: String,
    pyxel_hex: Option<String>,
    pct: f64,
}

#[derive(Debug, Clone)]
struct NormalizedView {
    mask: Vec<bool>,       // COMP_SIZE * COMP_SIZE
    rgb: Vec<[u8; 3]>,     // COMP_SIZE * COMP_SIZE
}

#[derive(Debug, Clone)]
struct CellDiff {
    label: &'static str,
    missing: f64,
    extra: f64,
}

#[derive(Debug, Clone)]
struct ViewMatchMetrics {
    view_name: String,
    ref_label: String,
    t_sec: Option<f64>,
    silhouette_iou: f64,
    color_score: f64,
    aspect_ref: f64,
    aspect_model: f64,
    aspect_diff: f64,
    grid_3x3: Vec<CellDiff>,
    norm_ref: NormalizedView,
    norm_model: NormalizedView,
}

struct TempDirGuard {
    path: PathBuf,
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn run_match(
    media_path: &str,
    model: Option<&Model>,
    opts: &MatchOptions,
) -> Result<Value, String> {
    let is_video = is_video_extension(media_path);
    let (media_type, source_size, panels) = if is_video {
        let frame_count = opts.frames.unwrap_or(if model.is_some() { 12 } else { 8 });
        let (src_size, raw_frames) = extract_video_frames(media_path, opts.times.as_deref(), frame_count)?;
        let panels: Vec<PanelData> = raw_frames
            .into_iter()
            .enumerate()
            .map(|(idx, (t_sec, img))| {
                let work = downsample_image(&img, 320);
                let label = format!("T{:.1}S", t_sec);
                let _ = idx;
                analyze_panel(label, Some(t_sec), work, opts.bg_tol)
            })
            .collect();
        ("video_turntable".to_string(), src_size, panels)
    } else {
        let raw = decode_image_file(media_path)?;
        let src_size = [raw.width, raw.height];
        let use_2x2 = match opts.layout {
            LayoutMode::TwoByTwo => true,
            LayoutMode::Single => false,
            LayoutMode::Auto => detect_2x2_layout(&raw, opts.bg_tol),
        };
        let panels = if use_2x2 {
            let quads = split_2x2(&raw);
            let labels = ["TL", "TR", "BL", "BR"];
            quads
                .into_iter()
                .zip(labels.into_iter())
                .map(|(q, lbl)| {
                    let work = downsample_image(&q, 320);
                    analyze_panel(lbl.to_string(), None, work, opts.bg_tol)
                })
                .collect()
        } else {
            let work = downsample_image(&raw, 360);
            vec![analyze_panel("SINGLE".to_string(), None, work, opts.bg_tol)]
        };
        let mtype = if use_2x2 {
            "image_2x2".to_string()
        } else {
            "image_single".to_string()
        };
        (mtype, src_size, panels)
    };

    if panels.is_empty() {
        return Err("no readable panels or frames found in media".to_string());
    }

    let bg_hex = rgb_to_hex(panels[0].bg_rgb);
    let palette = extract_dominant_palette(&panels, opts.preset_pyxel, 10);

    if let Some(sheet_path) = &opts.sheet_out {
        let png = render_inspect_sheet(&panels, &palette, opts.size.max(96) as usize)?;
        fs::write(sheet_path, &png)
            .map_err(|e| format!("failed to write sheet '{sheet_path}': {e}"))?;
    }

    let views_json: Vec<Value> = panels
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut obj = json!({
                "index": i,
                "label": p.label,
                "aspect_wh": round3(p.aspect_wh),
                "fill_ratio": round3(p.fill_ratio),
                "symmetry_x": round3(p.symmetry_x),
                "centroid_xy": [round3(p.centroid_xy[0]), round3(p.centroid_xy[1])],
                "fg_present": p.bbox.is_some(),
            });
            if let Some(t) = p.t_sec {
                obj["t_sec"] = json!(round3(t));
            }
            if let Some([x0, y0, x1, y1]) = p.bbox {
                let w = p.img.width.max(1) as f64;
                let h = p.img.height.max(1) as f64;
                obj["bbox_norm"] = json!([
                    round3(x0 as f64 / w),
                    round3(y0 as f64 / h),
                    round3((x1 + 1) as f64 / w),
                    round3((y1 + 1) as f64 / h),
                ]);
            }
            obj
        })
        .collect();

    let palette_json: Vec<Value> = palette
        .iter()
        .map(|sw| {
            let mut obj = json!({
                "hex": sw.hex,
                "pct": round1(sw.pct),
            });
            if let Some(ph) = &sw.pyxel_hex {
                obj["pyxel_hex"] = json!(ph);
            }
            obj
        })
        .collect();

    if let Some(model) = model {
        let model_views = render_cardinal_match_views(model, opts.size.clamp(96, 256));
        let (matched, side_order) =
            match_panels_to_model(&media_type, &panels, &model_views, opts.preset_pyxel)?;

        if let Some(diff_path) = &opts.diff_out {
            let png = render_diff_sheet(&matched, opts.size.clamp(96, 256) as usize)?;
            fs::write(diff_path, &png)
                .map_err(|e| format!("failed to write diff '{diff_path}': {e}"))?;
        }

        let n = matched.len().max(1) as f64;
        let mean_iou = matched.iter().map(|m| m.silhouette_iou).sum::<f64>() / n;
        let mean_color = matched.iter().map(|m| m.color_score).sum::<f64>() / n;
        let combined = mean_iou * 0.72 + mean_color * 0.28;
        let hints = build_actionable_hints(&matched, &palette);

        let matched_json: Vec<Value> = matched
            .iter()
            .map(|m| {
                let cells: HashMap<&str, Value> = m
                    .grid_3x3
                    .iter()
                    .filter(|c| c.missing >= 0.08 || c.extra >= 0.08)
                    .map(|c| {
                        (
                            c.label,
                            json!({
                                "missing": round2(c.missing),
                                "extra": round2(c.extra),
                            }),
                        )
                    })
                    .collect();
                let mut entry = json!({
                    "view": m.view_name,
                    "ref_panel": m.ref_label,
                    "silhouette_iou": round3(m.silhouette_iou),
                    "color_score": round3(m.color_score),
                    "aspect_ref": round3(m.aspect_ref),
                    "aspect_model": round3(m.aspect_model),
                    "aspect_diff": round3(m.aspect_diff),
                    "hotspots_3x3": cells,
                });
                if let Some(t) = m.t_sec {
                    entry["matched_time_sec"] = json!(round3(t));
                }
                entry
            })
            .collect();

        let mut out = json!({
            "mode": "compare",
            "media_type": media_type,
            "source_size": source_size,
            "bg_hex": bg_hex,
            "palette": palette_json,
            "summary": {
                "mean_iou": round3(mean_iou),
                "mean_color_score": round3(mean_color),
                "combined_score": round3(combined),
            },
            "views": matched_json,
            "actionable_hints": hints,
        });
        if let Some(order) = side_order {
            out["side_order"] = json!(order);
        }
        Ok(out)
    } else {
        Ok(json!({
            "mode": "inspect",
            "media_type": media_type,
            "source_size": source_size,
            "bg_hex": bg_hex,
            "palette": palette_json,
            "panel_count": panels.len(),
            "views": views_json,
        }))
    }
}

fn is_video_extension(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".mp4")
        || lower.ends_with(".mov")
        || lower.ends_with(".webm")
        || lower.ends_with(".mkv")
        || lower.ends_with(".m4v")
}

fn extract_video_frames(
    video_path: &str,
    explicit_times: Option<&[f64]>,
    frame_count: usize,
) -> Result<([u32; 2], Vec<(f64, RgbaImage)>), String> {
    if !Path::new(video_path).exists() {
        return Err(format!("video file '{video_path}' not found"));
    }
    // A file name starting with '-' would be read by ffprobe/ffmpeg as an option.
    let safe_path = if video_path.starts_with('-') {
        format!("./{video_path}")
    } else {
        video_path.to_string()
    };
    let video_path = safe_path.as_str();

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration:stream=width,height",
            "-of",
            "json",
            video_path,
        ])
        .output()
        .map_err(|e| {
            format!("failed to invoke `ffprobe` ({e}). Ensure `ffmpeg` and `ffprobe` are installed on PATH for video matching.")
        })?;

    if !probe.status.success() {
        let stderr = String::from_utf8_lossy(&probe.stderr);
        return Err(format!("ffprobe failed on '{video_path}': {stderr}"));
    }

    let probe_json: Value = serde_json::from_slice(&probe.stdout)
        .map_err(|e| format!("failed to parse ffprobe JSON: {e}"))?;

    let stream0 = probe_json
        .get("streams")
        .and_then(|s| s.get(0))
        .ok_or_else(|| "video has no readable video stream".to_string())?;
    let vw = stream0
        .get("width")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let vh = stream0
        .get("height")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let duration = probe_json
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1.0)
        .max(0.1);

    let timestamps: Vec<f64> = if let Some(ts) = explicit_times {
        if ts.is_empty() {
            return Err("--times list cannot be empty".to_string());
        }
        ts.iter()
            .map(|&t| t.clamp(0.0, (duration - 0.04).max(0.0)))
            .collect()
    } else {
        let n = frame_count.clamp(4, 32);
        (0..n)
            .map(|k| {
                let raw_t = (duration * (k as f64)) / (n as f64);
                raw_t.clamp(0.0, (duration - 0.04).max(0.0))
            })
            .collect()
    };

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = env::temp_dir().join(format!(
        "hakobench_match_{}_{}",
        std::process::id(),
        nonce
    ));
    fs::create_dir_all(&temp_dir)
        .map_err(|e| format!("failed to create temp frame directory: {e}"))?;
    let _guard = TempDirGuard {
        path: temp_dir.clone(),
    };

    let mut frames = Vec::with_capacity(timestamps.len());
    for (idx, &t) in timestamps.iter().enumerate() {
        let out_png = temp_dir.join(format!("f_{idx:03}.png"));
        let out_str = out_png.to_string_lossy().to_string();
        let ts_str = format!("{t:.3}");
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-ss",
                &ts_str,
                "-i",
                video_path,
                "-frames:v",
                "1",
                "-vf",
                "scale='min(640,iw)':-2",
                "-y",
                &out_str,
            ])
            .status()
            .map_err(|e| {
                format!("failed to invoke `ffmpeg` ({e}). Install `ffmpeg` to enable video frame extraction.")
            })?;
        if !status.success() {
            return Err(format!("ffmpeg failed extracting frame at {t:.3}s"));
        }
        let img = decode_image_file(&out_str)?;
        frames.push((t, img));
    }

    Ok(([vw, vh], frames))
}

fn band_fg_ratio_v(mask: &[bool], w: usize, h: usize, x0: usize, x1: usize) -> f64 {
    let mut fg = 0usize;
    let mut tot = 0usize;
    for y in 0..h {
        for x in x0..=x1.min(w - 1) {
            tot += 1;
            if mask[y * w + x] {
                fg += 1;
            }
        }
    }
    fg as f64 / tot.max(1) as f64
}

fn band_fg_ratio_h(mask: &[bool], w: usize, h: usize, y0: usize, y1: usize) -> f64 {
    let mut fg = 0usize;
    let mut tot = 0usize;
    for y in y0..=y1.min(h - 1) {
        for x in 0..w {
            tot += 1;
            if mask[y * w + x] {
                fg += 1;
            }
        }
    }
    fg as f64 / tot.max(1) as f64
}

pub(crate) fn detect_2x2_layout(raw: &RgbaImage, bg_tol: f64) -> bool {
    let thumb = downsample_image(raw, 256);
    let w = thumb.width as usize;
    let h = thumb.height as usize;
    if w < 32 || h <= 32 {
        return false;
    }
    let (mask, _) = extract_foreground_mask(&thumb, bg_tol);
    let mid_x = w / 2;
    let mid_y = h / 2;
    let pad = (w.min(h) / 64).max(2);

    let mut q_counts = [0usize; 4];
    let mut q_totals = [0usize; 4];
    for y in 0..h {
        if y.abs_diff(mid_y) <= pad {
            continue;
        }
        for x in 0..w {
            if x.abs_diff(mid_x) <= pad {
                continue;
            }
            let qi = ((y >= mid_y) as usize) * 2 + ((x >= mid_x) as usize);
            q_totals[qi] += 1;
            if mask[y * w + x] {
                q_counts[qi] += 1;
            }
        }
    }
    for qi in 0..4 {
        let frac = q_counts[qi] as f64 / (q_totals[qi].max(1) as f64);
        if frac < 0.004 {
            return false;
        }
    }

    let band_x = (w / 64).max(2);
    let band_y = (h / 64).max(2);
    let v_ratio = band_fg_ratio_v(&mask, w, h, mid_x.saturating_sub(band_x), mid_x + band_x);
    let h_ratio = band_fg_ratio_h(&mask, w, h, mid_y.saturating_sub(band_y), mid_y + band_y);
    if v_ratio < 0.14 && h_ratio < 0.14 {
        return true;
    }

    let search_x = (w / 24).max(4);
    let search_y = (h / 24).max(4);
    let min_v_col = (mid_x.saturating_sub(search_x)..=(mid_x + search_x).min(w - 1))
        .map(|x| {
            let fg = (0..h).filter(|&y| mask[y * w + x]).count();
            fg as f64 / h.max(1) as f64
        })
        .fold(f64::INFINITY, f64::min);
    let min_h_row = (mid_y.saturating_sub(search_y)..=(mid_y + search_y).min(h - 1))
        .map(|y| {
            let fg = (0..w).filter(|&x| mask[y * w + x]).count();
            fg as f64 / w.max(1) as f64
        })
        .fold(f64::INFINITY, f64::min);

    let v_line_rows = (0..h)
        .filter(|&y| {
            (mid_x.saturating_sub(2)..=(mid_x + 2).min(w - 1)).any(|x| mask[y * w + x])
        })
        .count();
    let h_line_cols = (0..w)
        .filter(|&x| {
            (mid_y.saturating_sub(2)..=(mid_y + 2).min(h - 1)).any(|y| mask[y * w + x])
        })
        .count();
    let v_line_cov = v_line_rows as f64 / h.max(1) as f64;
    let h_line_cov = h_line_cols as f64 / w.max(1) as f64;

    let v_sep = min_v_col < 0.06 || v_line_cov >= 0.75;
    let h_sep = min_h_row < 0.06 || h_line_cov >= 0.75;
    v_sep && h_sep
}

pub(crate) fn split_2x2(raw: &RgbaImage) -> Vec<RgbaImage> {
    let w = raw.width as usize;
    let h = raw.height as usize;
    let hw = w / 2;
    let hh = h / 2;
    let seam_pad = if w >= 64 && h >= 64 {
        (w.min(h) / 160).clamp(2, 10)
    } else {
        0
    };
    let rects = [
        (0usize, 0usize, hw.saturating_sub(seam_pad), hh.saturating_sub(seam_pad)),
        (hw + seam_pad, 0, w.saturating_sub(hw + seam_pad), hh.saturating_sub(seam_pad)),
        (0, hh + seam_pad, hw.saturating_sub(seam_pad), h.saturating_sub(hh + seam_pad)),
        (
            hw + seam_pad,
            hh + seam_pad,
            w.saturating_sub(hw + seam_pad),
            h.saturating_sub(hh + seam_pad),
        ),
    ];
    rects
        .into_iter()
        .map(|(ox, oy, cw, ch)| {
            let cw = cw.max(1);
            let ch = ch.max(1);
            let mut pixels = vec![0u8; cw * ch * 4];
            for y in 0..ch {
                let src_start = ((oy + y) * w + ox) * 4;
                let dst_start = y * cw * 4;
                pixels[dst_start..dst_start + cw * 4]
                    .copy_from_slice(&raw.pixels[src_start..src_start + cw * 4]);
            }
            RgbaImage {
                width: cw as u32,
                height: ch as u32,
                pixels,
            }
        })
        .collect()
}

pub(crate) fn downsample_image(img: &RgbaImage, max_dim: u32) -> RgbaImage {
    let w = img.width as usize;
    let h = img.height as usize;
    let m = max_dim as usize;
    if w <= m && h <= m {
        return img.clone();
    }
    let (nw, nh) = if w >= h {
        (m, ((h * m) / w.max(1)).max(1))
    } else {
        (((w * m) / h.max(1)).max(1), m)
    };
    let mut pixels = vec![0u8; nw * nh * 4];
    for ny in 0..nh {
        let y0 = (ny * h) / nh;
        let y1 = (((ny + 1) * h) / nh).max(y0 + 1).min(h);
        for nx in 0..nw {
            let x0 = (nx * w) / nw;
            let x1 = (((nx + 1) * w) / nw).max(x0 + 1).min(w);
            let mut sum = [0u64; 4];
            let mut cnt = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = (sy * w + sx) * 4;
                    sum[0] += img.pixels[i] as u64;
                    sum[1] += img.pixels[i + 1] as u64;
                    sum[2] += img.pixels[i + 2] as u64;
                    sum[3] += img.pixels[i + 3] as u64;
                    cnt += 1;
                }
            }
            let o = (ny * nw + nx) * 4;
            pixels[o] = (sum[0] / cnt) as u8;
            pixels[o + 1] = (sum[1] / cnt) as u8;
            pixels[o + 2] = (sum[2] / cnt) as u8;
            pixels[o + 3] = (sum[3] / cnt) as u8;
        }
    }
    RgbaImage {
        width: nw as u32,
        height: nh as u32,
        pixels,
    }
}

fn rgb_euclid(a: [u8; 3], b: [u8; 3]) -> f64 {
    let dr = a[0] as f64 - b[0] as f64;
    let dg = a[1] as f64 - b[1] as f64;
    let db = a[2] as f64 - b[2] as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

pub(crate) fn rgb_dist_redmean(a: [u8; 3], b: [u8; 3]) -> f64 {
    let rmean = (a[0] as f64 + b[0] as f64) * 0.5;
    let dr = a[0] as f64 - b[0] as f64;
    let dg = a[1] as f64 - b[1] as f64;
    let db = a[2] as f64 - b[2] as f64;
    (((2.0 + rmean / 256.0) * dr * dr)
        + 4.0 * dg * dg
        + ((2.0 + (255.0 - rmean) / 256.0) * db * db))
        .sqrt()
}

pub(crate) fn extract_foreground_mask(img: &RgbaImage, bg_tol: f64) -> (Vec<bool>, [u8; 3]) {
    let w = img.width as usize;
    let h = img.height as usize;
    let n = w * h;
    if w == 0 || h == 0 {
        return (Vec::new(), [230, 230, 230]);
    }

    let mut border_rs = Vec::new();
    let mut border_gs = Vec::new();
    let mut border_bs = Vec::new();
    let mut border_transparent = 0usize;
    let mut border_total = 0usize;

    let mut push_border = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        border_total += 1;
        if img.pixels[i + 3] < 128 {
            border_transparent += 1;
        }
        border_rs.push(img.pixels[i]);
        border_gs.push(img.pixels[i + 1]);
        border_bs.push(img.pixels[i + 2]);
    };

    for x in 0..w {
        push_border(x, 0);
        if h > 1 {
            push_border(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        push_border(0, y);
        if w > 1 {
            push_border(w - 1, y);
        }
    }

    border_rs.sort_unstable();
    border_gs.sort_unstable();
    border_bs.sort_unstable();
    let mid = border_rs.len() / 2;
    let bg_rgb = [border_rs[mid], border_gs[mid], border_bs[mid]];

    if border_transparent * 20 >= border_total.max(1) {
        let mask = (0..n).map(|p| img.pixels[p * 4 + 3] >= 128).collect();
        return (mask, bg_rgb);
    }

    let bg_sat = bg_rgb.iter().copied().max().unwrap_or(0)
        - bg_rgb.iter().copied().min().unwrap_or(0);
    let bg_luma = (bg_rgb[0] as u16 + bg_rgb[1] as u16 + bg_rgb[2] as u16) / 3;
    let studio_vignette = bg_sat <= 24 && bg_luma >= 120;

    let mut is_bg = vec![false; n];
    let mut queue = VecDeque::new();

    let px_rgb = |idx: usize| -> [u8; 3] {
        let b = idx * 4;
        [img.pixels[b], img.pixels[b + 1], img.pixels[b + 2]]
    };

    for x in 0..w {
        for y in [0usize, h - 1] {
            let idx = y * w + x;
            if !is_bg[idx] && rgb_euclid(px_rgb(idx), bg_rgb) <= bg_tol {
                is_bg[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    for y in 1..h.saturating_sub(1) {
        for x in [0usize, w - 1] {
            let idx = y * w + x;
            if !is_bg[idx] && rgb_euclid(px_rgb(idx), bg_rgb) <= bg_tol {
                is_bg[idx] = true;
                queue.push_back((x, y));
            }
        }
    }

    while let Some((x, y)) = queue.pop_front() {
        let cur_rgb = px_rgb(y * w + x);
        let neighbors = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ];
        for (nx, ny) in neighbors {
            if nx >= w || ny >= h {
                continue;
            }
            let nidx = ny * w + nx;
            if is_bg[nidx] {
                continue;
            }
            let nrgb = px_rgb(nidx);
            let dist_bg = rgb_euclid(nrgb, bg_rgb);
            let pass = if dist_bg <= bg_tol {
                true
            } else if studio_vignette && dist_bg <= bg_tol * 1.65 {
                let sat = nrgb.iter().copied().max().unwrap_or(0)
                    - nrgb.iter().copied().min().unwrap_or(0);
                sat <= 26 && rgb_euclid(nrgb, cur_rgb) <= 9.0
            } else {
                false
            };
            if pass {
                is_bg[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    let mut mask: Vec<bool> = is_bg.into_iter().map(|b| !b).collect();
    filter_small_components(&mut mask, w, h);
    (mask, bg_rgb)
}

fn filter_small_components(mask: &mut [bool], w: usize, h: usize) {
    let n = w * h;
    let mut comp_id = vec![0u32; n];
    let mut comp_sizes = vec![0usize];
    let mut queue = VecDeque::new();
    let mut next_id = 1u32;

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !mask[start] || comp_id[start] != 0 {
                continue;
            }
            let cid = next_id;
            next_id += 1;
            comp_id[start] = cid;
            queue.push_back((x, y));
            let mut size = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                size += 1;
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let nidx = ny * w + nx;
                    if mask[nidx] && comp_id[nidx] == 0 {
                        comp_id[nidx] = cid;
                        queue.push_back((nx, ny));
                    }
                }
            }
            comp_sizes.push(size);
        }
    }

    let max_size = comp_sizes.iter().copied().max().unwrap_or(0);
    if max_size == 0 {
        return;
    }
    let min_keep = ((n as f64 * 0.0015).round() as usize)
        .max((max_size as f64 * 0.015).round() as usize)
        .max(6);

    for i in 0..n {
        let cid = comp_id[i] as usize;
        if cid > 0 && comp_sizes[cid] < min_keep {
            mask[i] = false;
        }
    }
}

fn analyze_panel(label: String, t_sec: Option<f64>, img: RgbaImage, bg_tol: f64) -> PanelData {
    let (mask, bg_rgb) = extract_foreground_mask(&img, bg_tol);
    let w = img.width as usize;
    let h = img.height as usize;

    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut fg_count = 0usize;
    let mut sum_x = 0usize;
    let mut sum_y = 0usize;

    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                fg_count += 1;
                sum_x += x;
                sum_y += y;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }

    let (bbox, aspect_wh, fill_ratio, symmetry_x, centroid_xy) = if fg_count > 0 {
        let bw = (max_x - min_x + 1) as f64;
        let bh = (max_y - min_y + 1) as f64;
        let cx = (sum_x as f64 / fg_count as f64 - min_x as f64) / bw;
        let cy = (sum_y as f64 / fg_count as f64 - min_y as f64) / bh;
        let mut inter = 0usize;
        let mut union = 0usize;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let mx = max_x - (x - min_x);
                let a = mask[y * w + x];
                let b = mask[y * w + mx];
                if a || b {
                    union += 1;
                    if a && b {
                        inter += 1;
                    }
                }
            }
        }
        let sym = if union > 0 {
            inter as f64 / union as f64
        } else {
            1.0
        };
        (
            Some([min_x, min_y, max_x, max_y]),
            bw / bh.max(1.0),
            fg_count as f64 / (w * h).max(1) as f64,
            sym,
            [cx, cy],
        )
    } else {
        (None, 0.0, 0.0, 1.0, [0.5, 0.5])
    };

    PanelData {
        label,
        t_sec,
        img,
        mask,
        bg_rgb,
        bbox,
        aspect_wh,
        fill_ratio,
        symmetry_x,
        centroid_xy,
    }
}

fn extract_dominant_palette(
    panels: &[PanelData],
    preset_pyxel: bool,
    max_colors: usize,
) -> Vec<PaletteSwatch> {
    let mut bins: HashMap<u16, (u64, u64, u64, u64)> = HashMap::new();
    let mut total_fg = 0u64;

    for p in panels {
        for (i, &fg) in p.mask.iter().enumerate() {
            if !fg {
                continue;
            }
            let b = i * 4;
            let r = p.img.pixels[b];
            let g = p.img.pixels[b + 1];
            let bl = p.img.pixels[b + 2];
            let key = (((r >> 3) as u16) << 10) | (((g >> 3) as u16) << 5) | ((bl >> 3) as u16);
            let e = bins.entry(key).or_insert((0, 0, 0, 0));
            e.0 += 1;
            e.1 += r as u64;
            e.2 += g as u64;
            e.3 += bl as u64;
            total_fg += 1;
        }
    }

    if total_fg == 0 {
        return Vec::new();
    }

    let mut ranked: Vec<(u64, [u8; 3])> = bins
        .into_values()
        .map(|(c, rs, gs, bs)| (c, [(rs / c) as u8, (gs / c) as u8, (bs / c) as u8]))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0));

    let mut chosen: Vec<[u8; 3]> = Vec::new();
    let mut chosen_counts: Vec<u64> = Vec::new();

    for (count, rgb) in &ranked {
        if let Some(nearest) = chosen
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                rgb_dist_redmean(*rgb, **a)
                    .partial_cmp(&rgb_dist_redmean(*rgb, **b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        {
            let (idx, c) = nearest;
            if rgb_dist_redmean(*rgb, *c) < 56.0 {
                chosen_counts[idx] += *count;
                continue;
            }
        }
        if chosen.len() < max_colors {
            chosen.push(*rgb);
            chosen_counts.push(*count);
        }
    }

    // Re-attribute remaining bins beyond max_colors to nearest swatch for cleaner percentages.
    let mut swatches: Vec<PaletteSwatch> = chosen
        .into_iter()
        .zip(chosen_counts.into_iter())
        .map(|(rgb, cnt)| {
            let pyxel_hex = if preset_pyxel {
                Some(rgb_to_hex(quantize_rgb_pyxel(rgb)))
            } else {
                None
            };
            PaletteSwatch {
                rgb,
                hex: rgb_to_hex(rgb),
                pyxel_hex,
                pct: (cnt as f64 * 100.0) / (total_fg as f64),
            }
        })
        .collect();
    swatches.sort_by(|a, b| {
        b.pct
            .partial_cmp(&a.pct)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    swatches
}

fn normalize_view(
    rgba: &[u8],
    mask: &[bool],
    w: usize,
    h: usize,
    bbox: Option<[usize; 4]>,
) -> NormalizedView {
    let mut out_mask = vec![false; COMP_SIZE * COMP_SIZE];
    let mut out_rgb = vec![[0u8; 3]; COMP_SIZE * COMP_SIZE];

    let Some([x0, y0, x1, y1]) = bbox else {
        return NormalizedView {
            mask: out_mask,
            rgb: out_rgb,
        };
    };

    let bw = (x1 - x0 + 1) as f64;
    let bh = (y1 - y0 + 1) as f64;
    let scale = (COMP_INNER as f64) / bw.max(bh).max(1.0);
    let dw = (bw * scale).max(1.0);
    let dh = (bh * scale).max(1.0);
    let ox = ((COMP_SIZE as f64) - dw) * 0.5;
    let oy = (COMP_BOTTOM_Y as f64) - dh;

    for gy in 0..COMP_SIZE {
        let sy_f = (gy as f64 - oy) / scale + y0 as f64;
        if sy_f < y0 as f64 - 0.5 || sy_f > y1 as f64 + 0.5 {
            continue;
        }
        let sy = (sy_f.round() as isize).clamp(0, (h as isize) - 1) as usize;
        for gx in 0..COMP_SIZE {
            let sx_f = (gx as f64 - ox) / scale + x0 as f64;
            if sx_f < x0 as f64 - 0.5 || sx_f > x1 as f64 + 0.5 {
                continue;
            }
            let sx = (sx_f.round() as isize).clamp(0, (w as isize) - 1) as usize;
            let sidx = sy * w + sx;
            if mask[sidx] {
                let gidx = gy * COMP_SIZE + gx;
                out_mask[gidx] = true;
                let sb = sidx * 4;
                out_rgb[gidx] = [rgba[sb], rgba[sb + 1], rgba[sb + 2]];
            }
        }
    }

    NormalizedView {
        mask: out_mask,
        rgb: out_rgb,
    }
}

pub(crate) fn bbox_of_mask(mask: &[bool], w: usize, h: usize) -> Option<[usize; 4]> {
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if any {
        Some([min_x, min_y, max_x, max_y])
    } else {
        None
    }
}

fn compare_panel_to_model(
    panel: &PanelData,
    model_view: &MatchRenderView,
    preset_pyxel: bool,
) -> ViewMatchMetrics {
    let norm_ref = normalize_view(
        &panel.img.pixels,
        &panel.mask,
        panel.img.width as usize,
        panel.img.height as usize,
        panel.bbox,
    );
    let m_bbox = bbox_of_mask(&model_view.mask, model_view.width, model_view.height);
    let norm_model = normalize_view(
        &model_view.rgba,
        &model_view.mask,
        model_view.width,
        model_view.height,
        m_bbox,
    );

    let mut inter = 0usize;
    let mut union = 0usize;
    let mut color_sum = 0.0f64;

    let cell_labels = ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"];
    let mut cell_miss = [0usize; 9];
    let mut cell_extra = [0usize; 9];
    let mut cell_union = [0usize; 9];

    for gy in 0..COMP_SIZE {
        let cy = (gy * 3) / COMP_SIZE;
        for gx in 0..COMP_SIZE {
            let cx = (gx * 3) / COMP_SIZE;
            let cidx = cy * 3 + cx;
            let idx = gy * COMP_SIZE + gx;
            let r = norm_ref.mask[idx];
            let m = norm_model.mask[idx];
            if r || m {
                union += 1;
                cell_union[cidx] += 1;
                if r && m {
                    inter += 1;
                    let cr = if preset_pyxel {
                        quantize_rgb_pyxel(norm_ref.rgb[idx])
                    } else {
                        norm_ref.rgb[idx]
                    };
                    let cm = if preset_pyxel {
                        quantize_rgb_pyxel(norm_model.rgb[idx])
                    } else {
                        norm_model.rgb[idx]
                    };
                    color_sum += rgb_dist_redmean(cr, cm);
                } else if r && !m {
                    cell_miss[cidx] += 1;
                } else if m && !r {
                    cell_extra[cidx] += 1;
                }
            }
        }
    }

    let silhouette_iou = if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };
    let color_score = if inter > 0 {
        let mean_dist = color_sum / inter as f64;
        (1.0 - (mean_dist / 260.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let aspect_model = if let Some([mx0, my0, mx1, my1]) = m_bbox {
        (mx1 - mx0 + 1) as f64 / ((my1 - my0 + 1) as f64).max(1.0)
    } else {
        0.0
    };
    let aspect_diff = aspect_model - panel.aspect_wh;

    let grid_3x3 = (0..9)
        .map(|ci| {
            let denom = cell_union[ci].max(16) as f64;
            CellDiff {
                label: cell_labels[ci],
                missing: cell_miss[ci] as f64 / denom,
                extra: cell_extra[ci] as f64 / denom,
            }
        })
        .collect();

    ViewMatchMetrics {
        view_name: model_view.label.clone(),
        ref_label: panel.label.clone(),
        t_sec: panel.t_sec,
        silhouette_iou,
        color_score,
        aspect_ref: panel.aspect_wh,
        aspect_model,
        aspect_diff,
        grid_3x3,
        norm_ref,
        norm_model,
    }
}

fn match_score(m: &ViewMatchMetrics) -> f64 {
    m.silhouette_iou + 0.30 * m.color_score
}

/// Detects 2x2 side panel order (`panels = [TL, TR, BL, BR]`), returning `true` when `BL=RIGHT, BR=LEFT`.
pub(crate) fn detect_2x2_side_order_from_raw(
    quads: &[RgbaImage],
    bg_tol: f64,
    model: &Model,
) -> bool {
    if quads.len() != 4 {
        return false;
    }
    let panels: Vec<PanelData> = quads
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let work = downsample_image(q, 256);
            analyze_panel(format!("Q{i}"), None, work, bg_tol)
        })
        .collect();
    let model_views = render_cardinal_match_views(model, 128);
    let a_bl = compare_panel_to_model(&panels[2], &model_views[3], false);
    let a_br = compare_panel_to_model(&panels[3], &model_views[2], false);
    let score_a = match_score(&a_bl) + match_score(&a_br);

    let b_bl = compare_panel_to_model(&panels[2], &model_views[2], false);
    let b_br = compare_panel_to_model(&panels[3], &model_views[3], false);
    let score_b = match_score(&b_bl) + match_score(&b_br);
    score_b > score_a
}

fn match_panels_to_model(
    media_type: &str,
    panels: &[PanelData],
    model_views: &[MatchRenderView; 4], // [FRONT, BACK, RIGHT, LEFT]
    preset_pyxel: bool,
) -> Result<(Vec<ViewMatchMetrics>, Option<String>), String> {
    if media_type == "image_2x2" && panels.len() == 4 {
        let m_front = compare_panel_to_model(&panels[0], &model_views[0], preset_pyxel);
        let m_back = compare_panel_to_model(&panels[1], &model_views[1], preset_pyxel);

        // Option A: BL = LEFT(3), BR = RIGHT(2)
        let a_bl = compare_panel_to_model(&panels[2], &model_views[3], preset_pyxel);
        let a_br = compare_panel_to_model(&panels[3], &model_views[2], preset_pyxel);
        let score_a = match_score(&a_bl) + match_score(&a_br);

        // Option B: BL = RIGHT(2), BR = LEFT(3)
        let b_bl = compare_panel_to_model(&panels[2], &model_views[2], preset_pyxel);
        let b_br = compare_panel_to_model(&panels[3], &model_views[3], preset_pyxel);
        let score_b = match_score(&b_bl) + match_score(&b_br);

        if score_b > score_a {
            Ok((
                vec![m_front, m_back, b_bl, b_br],
                Some("BL=RIGHT, BR=LEFT".to_string()),
            ))
        } else {
            Ok((
                vec![m_front, m_back, a_bl, a_br],
                Some("BL=LEFT, BR=RIGHT".to_string()),
            ))
        }
    } else if media_type == "image_single" {
        let candidates: Vec<ViewMatchMetrics> = model_views
            .iter()
            .map(|mv| compare_panel_to_model(&panels[0], mv, preset_pyxel))
            .collect();
        let best = candidates
            .into_iter()
            .max_by(|a, b| {
                match_score(a)
                    .partial_cmp(&match_score(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .ok_or_else(|| "no views to match".to_string())?;
        Ok((vec![best], None))
    } else {
        // Video turntable: pick 4 distinct frames matching FRONT(0), RIGHT(2), BACK(1), LEFT(3)
        let target_order = [0usize, 2usize, 1usize, 3usize];
        if panels.len() == 4 {
            let out = target_order
                .iter()
                .enumerate()
                .map(|(pi, &mi)| compare_panel_to_model(&panels[pi], &model_views[mi], preset_pyxel))
                .collect();
            return Ok((out, None));
        }

        // Precompute full matrix panels x 4 model views
        let matrix: Vec<Vec<ViewMatchMetrics>> = panels
            .iter()
            .map(|p| {
                target_order
                    .iter()
                    .map(|&mi| compare_panel_to_model(p, &model_views[mi], preset_pyxel))
                    .collect()
            })
            .collect();

        // Keep top 6 candidate frame indices per cardinal view for exact distinct search
        let top_k = panels.len().min(6);
        let mut cands: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for vi in 0..4 {
            let mut ranked: Vec<(usize, f64)> = (0..panels.len())
                .map(|pi| (pi, match_score(&matrix[pi][vi])))
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            cands[vi] = ranked.into_iter().take(top_k).map(|(pi, _)| pi).collect();
        }

        let mut best_combo = [0usize, 1.min(panels.len() - 1), 2.min(panels.len() - 1), 3.min(panels.len() - 1)];
        let mut best_total = f64::NEG_INFINITY;
        for &p0 in &cands[0] {
            for &p1 in &cands[1] {
                if p1 == p0 {
                    continue;
                }
                for &p2 in &cands[2] {
                    if p2 == p0 || p2 == p1 {
                        continue;
                    }
                    for &p3 in &cands[3] {
                        if p3 == p0 || p3 == p1 || p3 == p2 {
                            continue;
                        }
                        let tot = match_score(&matrix[p0][0])
                            + match_score(&matrix[p1][1])
                            + match_score(&matrix[p2][2])
                            + match_score(&matrix[p3][3]);
                        if tot > best_total {
                            best_total = tot;
                            best_combo = [p0, p1, p2, p3];
                        }
                    }
                }
            }
        }

        let out = (0..4)
            .map(|vi| matrix[best_combo[vi]][vi].clone())
            .collect();
        Ok((out, None))
    }
}

fn build_actionable_hints(matched: &[ViewMatchMetrics], palette: &[PaletteSwatch]) -> Vec<String> {
    let mut hints = Vec::new();
    for m in matched {
        if m.aspect_diff.abs() >= 0.08 {
            let dir = if m.aspect_diff < 0.0 {
                "too narrow vs reference"
            } else {
                "too wide vs reference"
            };
            hints.push(format!(
                "{}: aspect w/h {:.2} vs ref {:.2} ({dir})",
                m.view_name, m.aspect_model, m.aspect_ref
            ));
        }
        let mut worst: Vec<&CellDiff> = m
            .grid_3x3
            .iter()
            .filter(|c| c.missing >= 0.14 || c.extra >= 0.14)
            .collect();
        worst.sort_by(|a, b| {
            (b.missing + b.extra)
                .partial_cmp(&(a.missing + a.extra))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for c in worst.into_iter().take(2) {
            if c.missing >= c.extra {
                hints.push(format!(
                    "{} {}: missing silhouette ({:.0}% of cell)",
                    m.view_name,
                    c.label,
                    c.missing * 100.0
                ));
            } else {
                hints.push(format!(
                    "{} {}: extra protrusion ({:.0}% of cell)",
                    m.view_name,
                    c.label,
                    c.extra * 100.0
                ));
            }
        }
    }
    if hints.is_empty() && !palette.is_empty() {
        hints.push(format!(
            "good overall alignment; top reference colors: {}",
            palette
                .iter()
                .take(4)
                .map(|s| s.hex.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    hints.truncate(8);
    hints
}

fn render_inspect_sheet(
    panels: &[PanelData],
    palette: &[PaletteSwatch],
    tile: usize,
) -> Result<Vec<u8>, String> {
    let cols = if panels.len() <= 1 {
        1
    } else if panels.len() == 4 {
        2
    } else {
        panels.len().min(4)
    };
    let rows = panels.len().div_ceil(cols);
    let palette_h = 34usize;
    let img_w = cols * tile;
    let img_h = rows * tile + palette_h;
    let mut canvas = vec![238u8; img_w * img_h * 4];
    for px in canvas.chunks_exact_mut(4) {
        px[3] = 255;
    }

    for (pi, p) in panels.iter().enumerate() {
        let col = pi % cols;
        let row = pi / cols;
        let ox = col * tile;
        let oy = row * tile;

        for ty in 0..tile {
            let sy = ((ty * (p.img.height as usize)) / tile).min(p.img.height as usize - 1);
            for tx in 0..tile {
                let sx = ((tx * (p.img.width as usize)) / tile).min(p.img.width as usize - 1);
                let si = (sy * (p.img.width as usize) + sx) * 4;
                let di = ((oy + ty) * img_w + (ox + tx)) * 4;
                let fg = p.mask[sy * (p.img.width as usize) + sx];
                if fg {
                    canvas[di] = p.img.pixels[si];
                    canvas[di + 1] = p.img.pixels[si + 1];
                    canvas[di + 2] = p.img.pixels[si + 2];
                } else {
                    canvas[di] = 216;
                    canvas[di + 1] = 222;
                    canvas[di + 2] = 232;
                }
                canvas[di + 3] = 255;
            }
        }

        if let Some([x0, y0, x1, y1]) = p.bbox {
            let bx0 = ox + (x0 * tile) / (p.img.width as usize).max(1);
            let by0 = oy + (y0 * tile) / (p.img.height as usize).max(1);
            let bx1 = ox + ((x1 + 1) * tile) / (p.img.width as usize).max(1);
            let by1 = oy + ((y1 + 1) * tile) / (p.img.height as usize).max(1);
            draw_rect_outline(&mut canvas, img_w, img_h, bx0, by0, bx1, by1, [42, 168, 96, 255]);
        }
        draw_label(&mut canvas, img_w, img_h, ox + 6, oy + 6, &p.label);
    }

    // Bottom palette bar
    let py0 = rows * tile + 4;
    if !palette.is_empty() {
        let sw_w = (img_w / palette.len()).max(8);
        for (si, sw) in palette.iter().enumerate() {
            let sx0 = si * sw_w;
            let sx1 = ((si + 1) * sw_w).min(img_w);
            for y in py0..(img_h - 4) {
                for x in sx0..sx1 {
                    let di = (y * img_w + x) * 4;
                    canvas[di] = sw.rgb[0];
                    canvas[di + 1] = sw.rgb[1];
                    canvas[di + 2] = sw.rgb[2];
                    canvas[di + 3] = 255;
                }
            }
        }
    }

    encode_png(img_w as u32, img_h as u32, &canvas)
}

fn render_diff_sheet(matched: &[ViewMatchMetrics], tile: usize) -> Result<Vec<u8>, String> {
    let cols = 3usize; // Reference | Model | Diff Overlay
    let rows = matched.len().max(1);
    let img_w = cols * tile;
    let img_h = rows * tile;
    let mut canvas = vec![232u8; img_w * img_h * 4];
    for px in canvas.chunks_exact_mut(4) {
        px[3] = 255;
    }

    for (ri, m) in matched.iter().enumerate() {
        let oy = ri * tile;
        for ty in 0..tile {
            let gy = ((ty * COMP_SIZE) / tile).min(COMP_SIZE - 1);
            for tx in 0..tile {
                let gx = ((tx * COMP_SIZE) / tile).min(COMP_SIZE - 1);
                let gidx = gy * COMP_SIZE + gx;
                let rm = m.norm_ref.mask[gidx];
                let mm = m.norm_model.mask[gidx];

                // Col 0: Reference
                let d0 = ((oy + ty) * img_w + tx) * 4;
                if rm {
                    let c = m.norm_ref.rgb[gidx];
                    canvas[d0] = c[0];
                    canvas[d0 + 1] = c[1];
                    canvas[d0 + 2] = c[2];
                } else {
                    canvas[d0] = 228;
                    canvas[d0 + 1] = 233;
                    canvas[d0 + 2] = 240;
                }

                // Col 1: Model
                let d1 = ((oy + ty) * img_w + (tile + tx)) * 4;
                if mm {
                    let c = m.norm_model.rgb[gidx];
                    canvas[d1] = c[0];
                    canvas[d1 + 1] = c[1];
                    canvas[d1 + 2] = c[2];
                } else {
                    canvas[d1] = 228;
                    canvas[d1 + 1] = 233;
                    canvas[d1 + 2] = 240;
                }

                // Col 2: Diff overlay (Green=overlap, Red=missing in model, Blue=extra in model)
                let d2 = ((oy + ty) * img_w + (2 * tile + tx)) * 4;
                let dc = match (rm, mm) {
                    (true, true) => [64, 188, 108],
                    (true, false) => [228, 72, 86],
                    (false, true) => [72, 132, 232],
                    (false, false) => [236, 240, 246],
                };
                canvas[d2] = dc[0];
                canvas[d2 + 1] = dc[1];
                canvas[d2 + 2] = dc[2];
            }
        }

        let lbl_ref = format!("REF {}", m.ref_label);
        let lbl_mod = format!("MOD {}", m.view_name);
        let lbl_iou = format!("IOU {}%", (m.silhouette_iou * 100.0).round() as u32);
        draw_label(&mut canvas, img_w, img_h, 6, oy + 6, &lbl_ref);
        draw_label(&mut canvas, img_w, img_h, tile + 6, oy + 6, &lbl_mod);
        draw_label(&mut canvas, img_w, img_h, 2 * tile + 6, oy + 6, &lbl_iou);
    }

    encode_png(img_w as u32, img_h as u32, &canvas)
}

fn draw_rect_outline(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    col: [u8; 4],
) {
    let x1c = x1.min(w.saturating_sub(1));
    let y1c = y1.min(h.saturating_sub(1));
    for x in x0..=x1c {
        for y in [y0, y1c] {
            if x < w && y < h {
                let i = (y * w + x) * 4;
                buf[i..i + 4].copy_from_slice(&col);
            }
        }
    }
    for y in y0..=y1c {
        for x in [x0, x1c] {
            if x < w && y < h {
                let i = (y * w + x) * 4;
                buf[i..i + 4].copy_from_slice(&col);
            }
        }
    }
}

fn rgb_to_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::decode_image_bytes;

    #[test]
    fn test_floodfill_preserves_bright_interior_highlights() {
        let w = 64u32;
        let h = 64u32;
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        // Light gray studio background (#e6e6e6)
        for px in pixels.chunks_exact_mut(4) {
            px[0] = 230;
            px[1] = 230;
            px[2] = 230;
            px[3] = 255;
        }
        // Dark body box [16..48, 12..52] with bright #ffffff highlight inside [24..40, 20..32]
        for y in 12..52 {
            for x in 16..48 {
                let i = (y * w as usize + x) * 4;
                let is_hi = (24..40).contains(&x) && (20..32).contains(&y);
                let v = if is_hi { 245 } else { 40 };
                pixels[i] = v;
                pixels[i + 1] = v;
                pixels[i + 2] = v + 10;
            }
        }
        let img = RgbaImage {
            width: w,
            height: h,
            pixels,
        };
        let (mask, bg) = extract_foreground_mask(&img, 28.0);
        assert_eq!(bg, [230, 230, 230]);
        assert!(!mask[0]);
        // Interior bright highlight must stay foreground!
        assert!(mask[26 * w as usize + 32]);
    }

    #[test]
    fn test_detect_2x2_and_swapped_side_matching() {
        let src = r##"{
            "name": "asym_bot",
            "palette": { "blue": "#395c98", "red": "#d4186c" },
            "groups": [{ "name": "root" }],
            "parts": [
                { "name": "torso", "group": "root", "from": [-3, 0, -2], "size": [6, 8, 4], "color": "blue" },
                { "name": "nose", "group": "root", "from": [-1, 5, -5], "size": [2, 2, 3], "color": "red" }
            ]
        }"##;
        let model = crate::input::parse_ai_json(src, false).unwrap();
        let views = render_cardinal_match_views(&model, 96);
        // Compose synthetic 2x2 sheet with swapped bottom panels: TL=FRONT(0), TR=BACK(1), BL=RIGHT(2), BR=LEFT(3)
        let tile = 96usize;
        let mut sheet_px = vec![0u8; (tile * 2) * (tile * 2) * 4];
        for px in sheet_px.chunks_exact_mut(4) {
            px[0] = 232;
            px[1] = 232;
            px[2] = 232;
            px[3] = 255;
        }
        let placements = [(0, 0, 0), (1, tile, 0), (2, 0, tile), (3, tile, tile)];
        for (vi, ox, oy) in placements {
            let v = &views[vi];
            for y in 0..tile {
                for x in 0..tile {
                    let si = (y * tile + x) * 4;
                    if v.rgba[si + 3] >= 128 {
                        let di = ((oy + y) * (tile * 2) + (ox + x)) * 4;
                        sheet_px[di] = v.rgba[si];
                        sheet_px[di + 1] = v.rgba[si + 1];
                        sheet_px[di + 2] = v.rgba[si + 2];
                    }
                }
            }
        }
        let sheet = RgbaImage {
            width: (tile * 2) as u32,
            height: (tile * 2) as u32,
            pixels: sheet_px,
        };
        assert!(detect_2x2_layout(&sheet, 28.0));
        let panels: Vec<PanelData> = split_2x2(&sheet)
            .into_iter()
            .zip(["TL", "TR", "BL", "BR"])
            .map(|(q, lbl)| analyze_panel(lbl.to_string(), None, q, 28.0))
            .collect();
        let (matched, side_order) =
            match_panels_to_model("image_2x2", &panels, &views, false).unwrap();
        assert_eq!(side_order.as_deref(), Some("BL=RIGHT, BR=LEFT"));
        for m in &matched {
            assert!(
                m.silhouette_iou > 0.90,
                "expected high IoU for {}, got {}",
                m.view_name,
                m.silhouette_iou
            );
            assert!(m.color_score > 0.85);
        }

        // Also check PNG magic dispatch works via decode_image_bytes
        let png = encode_png(sheet.width, sheet.height, &sheet.pixels).unwrap();
        let round = decode_image_bytes(&png).unwrap();
        assert_eq!(round.width, sheet.width);
    }

    #[test]
    fn test_detect_2x2_with_center_grid_lines() {
        let w = 240usize;
        let h = 240usize;
        let mut px = vec![0u8; w * h * 4];
        for p in px.chunks_exact_mut(4) {
            p[0] = 224;
            p[1] = 224;
            p[2] = 224;
            p[3] = 255;
        }
        // Draw dark 2px crosshair divider lines across the center
        for y in 0..h {
            for x in [w / 2 - 1, w / 2] {
                let i = (y * w + x) * 4;
                px[i] = 24;
                px[i + 1] = 24;
                px[i + 2] = 24;
            }
        }
        for y in [h / 2 - 1, h / 2] {
            for x in 0..w {
                let i = (y * w + x) * 4;
                px[i] = 24;
                px[i + 1] = 24;
                px[i + 2] = 24;
            }
        }
        // Draw distinct centered subjects inside all 4 quadrants
        for &(cx, cy) in &[(60usize, 60usize), (180, 60), (60, 180), (180, 180)] {
            for y in (cy - 22)..(cy + 22) {
                for x in (cx - 14)..(cx + 14) {
                    let i = (y * w + x) * 4;
                    px[i] = 52;
                    px[i + 1] = 78;
                    px[i + 2] = 128;
                }
            }
        }
        let img = RgbaImage {
            width: w as u32,
            height: h as u32,
            pixels: px,
        };
        assert!(detect_2x2_layout(&img, 28.0));
        let panels = split_2x2(&img);
        assert_eq!(panels.len(), 4);
        let p0 = analyze_panel("TL".to_string(), None, panels[0].clone(), 28.0);
        assert!(p0.bbox.is_some());
        assert!(p0.aspect_wh > 0.5 && p0.aspect_wh < 0.8);
    }

    #[test]
    fn test_detect_2x2_with_grid_lines_and_corner_labels() {
        let w = 240usize;
        let h = 240usize;
        let mut px = vec![0u8; w * h * 4];
        for p in px.chunks_exact_mut(4) {
            p[0] = 226;
            p[1] = 226;
            p[2] = 226;
            p[3] = 255;
        }
        // Center crosshair lines
        for y in 0..h {
            for x in [w / 2 - 1, w / 2] {
                let i = (y * w + x) * 4;
                px[i] = 30;
                px[i + 1] = 30;
                px[i + 2] = 30;
            }
        }
        for y in [h / 2 - 1, h / 2] {
            for x in 0..w {
                let i = (y * w + x) * 4;
                px[i] = 30;
                px[i + 1] = 30;
                px[i + 2] = 30;
            }
        }
        // Corner labels near mid_y (e.g., spanning horizontal strip just below mid_y)
        for y in (h / 2 + 8)..(h / 2 + 16) {
            for x in 10..60 {
                if (x / 4) % 2 == 0 {
                    let i = (y * w + x) * 4;
                    px[i] = 20;
                    px[i + 1] = 20;
                    px[i + 2] = 20;
                }
            }
        }
        for &(cx, cy) in &[(60usize, 60usize), (180, 60), (60, 180), (180, 180)] {
            for y in (cy - 20)..(cy + 20) {
                for x in (cx - 12)..(cx + 12) {
                    let i = (y * w + x) * 4;
                    px[i] = 52;
                    px[i + 1] = 52;
                    px[i + 2] = 64;
                }
            }
        }
        let img = RgbaImage {
            width: w as u32,
            height: h as u32,
            pixels: px,
        };
        assert!(detect_2x2_layout(&img, 28.0));
    }
}
