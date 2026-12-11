//! Spatial inspection (`inspect`) and structural/contact-graph linting (`lint`) for cubes + meshes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde::Serialize;
use serde_json::{json, Value};

use crate::math::Vec3;
use crate::model::{FaceDir, Model};
use crate::render::{analyze_visual, analyze_visual_posed, PartVisEntry, DIAG_VIEW_LABELS};

#[derive(Debug, Clone, Serialize)]
pub struct LintIssue {
    pub code: String,
    /// "error" for errors; "high" / "medium" / "low" for warnings (see `warning_severity`).
    pub severity: String,
    pub message: String,
    pub hint: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LintSummary {
    pub parts: usize,
    pub cubes: usize,
    pub meshes: usize,
    pub triangles: usize,
    pub groups: usize,
    pub animations: usize,
    pub palette_colors: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct LintReport {
    pub ok: bool,
    pub errors: Vec<LintIssue>,
    pub warnings: Vec<LintIssue>,
    pub summary: LintSummary,
    /// Warning counts over ALL warnings (also the ones a view hides).
    pub counts: LintCounts,
    /// Present only when `lint --profile` / `--min-severity` was used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<LintView>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LintCounts {
    pub errors: usize,
    pub warnings: usize,
    pub by_severity: BTreeMap<String, usize>,
    pub by_code: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LintView {
    pub profile: String,
    pub min_severity: String,
    /// Warnings left out of `warnings` by this view, counted by code.
    pub hidden: BTreeMap<String, usize>,
}

/// Severity of a warning code. "high" = the model is probably broken where you cannot see it
/// (sunk, flying, swung around a wrong pivot); "low" = cosmetic notes that big scenes produce by the hundred.
pub fn warning_severity(code: &str) -> &'static str {
    match code {
        "below_ground" | "floating_part" | "far_pivot" => "high",
        "hidden_part" | "mostly_buried" | "low_contrast_adjacent" => "low",
        _ => "medium",
    }
}

fn severity_rank(s: &str) -> u8 {
    match s {
        "error" => 0,
        "high" => 1,
        "medium" => 2,
        _ => 3,
    }
}

/// Parses a --min-severity value.
pub fn parse_min_severity(v: &str) -> Result<&'static str, String> {
    match v {
        "high" => Ok("high"),
        "medium" => Ok("medium"),
        "low" => Ok("low"),
        other => Err(format!("invalid severity '{other}' (expected high|medium|low)")),
    }
}

/// Reorders warnings by severity (high first, original order kept within a level) and
/// moves warnings below `min_severity` out of the list into `view.hidden` counts.
pub fn apply_lint_view(report: &mut LintReport, profile: &str, min_severity: &str) {
    let min_rank = severity_rank(min_severity);
    report.warnings.sort_by_key(|w| severity_rank(&w.severity));
    let mut hidden: BTreeMap<String, usize> = BTreeMap::new();
    report.warnings.retain(|w| {
        if severity_rank(&w.severity) > min_rank {
            *hidden.entry(w.code.clone()).or_insert(0) += 1;
            false
        } else {
            true
        }
    });
    report.view = Some(LintView {
        profile: profile.to_string(),
        min_severity: min_severity.to_string(),
        hidden,
    });
}

struct PartBox {
    name: String,
    min: [f64; 3],
    max: [f64; 3],
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round3_arr(v: [f64; 3]) -> [f64; 3] {
    [round3(v[0]), round3(v[1]), round3(v[2])]
}

fn compute_part_aabbs(model: &Model) -> Vec<PartBox> {
    let (_, cube_worlds, mesh_worlds) = model.compute_world_transforms(None);
    let mut boxes = Vec::new();

    for (ci, cube) in model.cubes.iter().enumerate() {
        if !cube.has_visible_faces() {
            continue;
        }
        let (min_m, max_m) = cube.local_bounds_m();
        let w = cube_worlds[ci];
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for ix in 0..2 {
            let x = if ix == 0 { min_m[0] } else { max_m[0] };
            for iy in 0..2 {
                let y = if iy == 0 { min_m[1] } else { max_m[1] };
                for iz in 0..2 {
                    let z = if iz == 0 { min_m[2] } else { max_m[2] };
                    let wp = w.transform_point(Vec3::new(x, y, z));
                    let arr = [wp.x * 16.0, wp.y * 16.0, wp.z * 16.0];
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(arr[k]);
                        bmax[k] = bmax[k].max(arr[k]);
                    }
                }
            }
        }
        boxes.push(PartBox {
            name: cube.name.clone(),
            min: bmin,
            max: bmax,
        });
    }

    for (mi, mp) in model.meshes.iter().enumerate() {
        if mp.positions.is_empty() {
            continue;
        }
        let w = mesh_worlds[mi];
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for p in &mp.positions {
            let wp = w.transform_point(Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
            let arr = [wp.x * 16.0, wp.y * 16.0, wp.z * 16.0];
            for k in 0..3 {
                bmin[k] = bmin[k].min(arr[k]);
                bmax[k] = bmax[k].max(arr[k]);
            }
        }
        boxes.push(PartBox {
            name: mp.name.clone(),
            min: bmin,
            max: bmax,
        });
    }

    boxes
}

/// Box (in input units, before any rotation) and pivot checks for `far_pivot`.
fn grow(bmin: &mut [f64; 3], bmax: &mut [f64; 3], p: [f64; 3]) {
    for k in 0..3 {
        bmin[k] = bmin[k].min(p[k]);
        bmax[k] = bmax[k].max(p[k]);
    }
}

fn cube_input_box(c: &crate::model::Cube) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    grow(&mut bmin, &mut bmax, [c.from[0] - c.inflate, c.from[1] - c.inflate, c.from[2] - c.inflate]);
    grow(&mut bmin, &mut bmax, [c.to[0] + c.inflate, c.to[1] + c.inflate, c.to[2] + c.inflate]);
    (bmin, bmax)
}

fn mesh_input_box(m: &crate::model::MeshPart) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in &m.positions {
        grow(
            &mut bmin,
            &mut bmax,
            [
                m.origin[0] + p[0] as f64 * 16.0,
                m.origin[1] + p[1] as f64 * 16.0,
                m.origin[2] + p[2] as f64 * 16.0,
            ],
        );
    }
    (bmin, bmax)
}

/// A pivot counts as "far" when it is more than max(16 units = 1 m, the parts' largest side)
/// away from the box of the parts it rotates.
const FAR_PIVOT_MIN_UNITS: f64 = 16.0;

fn far_pivot_issue(kind: &str, name: &str, pivot: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> Option<LintIssue> {
    if !bmin[0].is_finite() {
        return None;
    }
    let mut d2 = 0.0;
    let mut extent: f64 = 0.0;
    for k in 0..3 {
        let d = (bmin[k] - pivot[k]).max(pivot[k] - bmax[k]).max(0.0);
        d2 += d * d;
        extent = extent.max(bmax[k] - bmin[k]);
    }
    let dist = d2.sqrt();
    if dist <= FAR_PIVOT_MIN_UNITS.max(extent) {
        return None;
    }
    let c = [
        round3((bmin[0] + bmax[0]) * 0.5),
        round3((bmin[1] + bmax[1]) * 0.5),
        round3((bmin[2] + bmax[2]) * 0.5),
    ];
    let p = round3_arr(pivot);
    let (lo, hi) = (round3_arr(bmin), round3_arr(bmax));
    Some(LintIssue {
        code: "far_pivot".to_string(),
        severity: String::new(),
        message: format!(
            "{kind} '{name}' rotates around pivot [{}, {}, {}], which is {:.2} units ({:.2} m) away from the parts it turns (box [{}, {}, {}] to [{}, {}, {}]); the parts swing far from where they were placed",
            p[0], p[1], p[2], dist, dist / 16.0, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
        ),
        hint: format!(
            "pivots use the same absolute coordinates as 'from'/'pos' (not coordinates relative to the group); put the pivot at the joint, inside or next to the box (its centre is [{}, {}, {}]). Ignore this only if the far pivot is intended (an orbit)",
            c[0], c[1], c[2]
        ),
    })
}

fn far_pivot_warnings(model: &Model, warnings: &mut Vec<LintIssue>) {
    let nonzero = |r: [f64; 3]| r.iter().any(|v| v.abs() > 1e-9);
    let mut anim_rot: HashSet<usize> = HashSet::new();
    for a in &model.animations {
        for t in &a.tracks {
            if matches!(t.channel, crate::model::AnimChannel::Rotation) {
                anim_rot.insert(t.group_index);
            }
        }
    }
    let ng = model.groups.len();
    for gi in 0..ng {
        if !nonzero(model.groups[gi].rotation) && !anim_rot.contains(&gi) {
            continue;
        }
        // gi itself plus every descendant group.
        let mut inside = vec![false; ng];
        for (gj, flag) in inside.iter_mut().enumerate() {
            let mut cur = Some(gj);
            let mut steps = 0;
            while let Some(c) = cur {
                if c == gi {
                    *flag = true;
                    break;
                }
                steps += 1;
                if steps > ng {
                    break;
                }
                cur = model.groups.get(c).and_then(|g| g.parent);
            }
        }
        let in_g = |pg: Option<usize>| pg.is_some_and(|p| p < ng && inside[p]);
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for c in model.cubes.iter().filter(|c| c.has_visible_faces() && in_g(c.parent_group)) {
            let (a, b) = cube_input_box(c);
            grow(&mut bmin, &mut bmax, a);
            grow(&mut bmin, &mut bmax, b);
        }
        for m in model.meshes.iter().filter(|m| !m.positions.is_empty() && in_g(m.parent_group)) {
            let (a, b) = mesh_input_box(m);
            grow(&mut bmin, &mut bmax, a);
            grow(&mut bmin, &mut bmax, b);
        }
        let g = &model.groups[gi];
        if let Some(w) = far_pivot_issue("group", &g.name, g.origin, bmin, bmax) {
            warnings.push(w);
        }
    }
    for c in model.cubes.iter().filter(|c| c.has_visible_faces() && nonzero(c.rotation)) {
        let (a, b) = cube_input_box(c);
        if let Some(w) = far_pivot_issue("part", &c.name, c.origin, a, b) {
            warnings.push(w);
        }
    }
    for m in model.meshes.iter().filter(|m| !m.positions.is_empty() && nonzero(m.rotation)) {
        let (a, b) = mesh_input_box(m);
        if let Some(w) = far_pivot_issue("part", &m.name, m.origin, a, b) {
            warnings.push(w);
        }
    }
}

fn count_triangles(model: &Model) -> usize {
    let cube_tris: usize = model
        .cubes
        .iter()
        .map(|c| c.faces.iter().filter(|f| f.is_some()).count() * 2)
        .sum();
    let mesh_tris: usize = model.meshes.iter().map(|m| m.indices.len() / 3).sum();
    cube_tris + mesh_tris
}

fn count_palette_colors(model: &Model) -> usize {
    let mut colors: HashSet<[u8; 3]> = HashSet::new();
    for tex in &model.textures {
        for px in tex.rgba.pixels.chunks_exact(4) {
            if px[3] >= 13 {
                colors.insert([px[0], px[1], px[2]]);
            }
        }
    }
    for mat in &model.materials {
        if mat.color[3] >= 13 {
            colors.insert([mat.color[0], mat.color[1], mat.color[2]]);
        }
    }
    colors.len()
}

/// Produces a compact JSON spatial + Zero-Vision visual summary of `model`.
pub fn inspect_model(model: &Model, include_part_vis: bool) -> Value {
    let boxes = compute_part_aabbs(model);
    let (bmin, bmax) = if boxes.is_empty() {
        ([0.0; 3], [0.0; 3])
    } else {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for b in &boxes {
            for k in 0..3 {
                mn[k] = mn[k].min(b.min[k]);
                mx[k] = mx[k].max(b.max[k]);
            }
        }
        (mn, mx)
    };
    let size = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];

    let tex_res = model
        .textures
        .first()
        .map(|t| [t.width, t.height])
        .unwrap_or([0, 0]);

    let anims: Vec<Value> = model
        .animations
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "length": round3(a.length),
                "tracks": a.tracks.len(),
            })
        })
        .collect();

    let vis = analyze_visual(model, 128);
    // Hidden in the rest pose; `shown_in_animation: true` = some animation brings it into
    // view (lint does not warn about those).
    let rest_hidden: Vec<&str> = vis
        .parts
        .iter()
        .filter(|p| looks_hidden(p))
        .map(|p| p.name.as_str())
        .collect();
    let shown_in_anim = parts_shown_in_animations(model, &rest_hidden);
    let hidden_parts: Vec<Value> = vis
        .parts
        .iter()
        .filter(|p| looks_hidden(p))
        .map(|p| {
            json!({
                "name": p.name,
                "occluder": p.overall_occluder,
                "shown_in_animation": shown_in_anim.contains(p.name.as_str()),
            })
        })
        .collect();
    let occluded_front_parts: Vec<Value> = vis
        .parts
        .iter()
        .filter(|p| p.solo_px[1] >= 4 && (p.view_px[1] as f64 / p.solo_px[1] as f64) < 0.35)
        .map(|p| {
            let ratio = p.view_px[1] as f64 / p.solo_px[1] as f64;
            json!({
                "name": p.name,
                "front_px": p.view_px[1],
                "front_vis": round3(ratio),
                "front_occluder": p.front_occluder,
            })
        })
        .collect();
    let low_contrast_pairs: Vec<Value> = vis
        .adjacent_pairs
        .iter()
        .filter(|pair| {
            pair.palette_a.is_some()
                && pair.palette_b.is_some()
                && pair.palette_a != pair.palette_b
                && pair.border_px >= 12
                && pair.color_dist < 45.0
        })
        .map(|pair| {
            json!({
                "part_a": pair.part_a,
                "part_b": pair.part_b,
                "palette_a": pair.palette_a,
                "palette_b": pair.palette_b,
                "color_dist": round3(pair.color_dist),
                "border_px": pair.border_px,
            })
        })
        .collect();

    let mut visual_obj = serde_json::Map::new();
    visual_obj.insert("front_aspect_wh".to_string(), json!(round3(vis.front_aspect_wh)));
    visual_obj.insert("front_symmetry_x".to_string(), json!(round3(vis.front_symmetry_x)));
    visual_obj.insert("front_fill_ratio".to_string(), json!(round3(vis.front_fill_ratio)));
    visual_obj.insert("hidden_parts".to_string(), Value::Array(hidden_parts));
    visual_obj.insert(
        "occluded_front_parts".to_string(),
        Value::Array(occluded_front_parts),
    );
    visual_obj.insert(
        "low_contrast_pairs".to_string(),
        Value::Array(low_contrast_pairs),
    );

    if include_part_vis {
        let parts_vis: Vec<Value> = vis
            .parts
            .iter()
            .map(|p| {
                let views: Vec<&str> = (0..6)
                    .filter(|&v| p.view_px[v] > 0)
                    .map(|v| DIAG_VIEW_LABELS[v])
                    .collect();
                let front_vis = if p.solo_px[1] > 0 {
                    round3(p.view_px[1] as f64 / p.solo_px[1] as f64)
                } else {
                    0.0
                };
                json!({
                    "name": p.name,
                    "views": views,
                    "front_px": p.view_px[1],
                    "front_vis": front_vis,
                    "total_px": p.total_px,
                    "front_occluder": p.front_occluder,
                })
            })
            .collect();
        visual_obj.insert("parts".to_string(), Value::Array(parts_vis));
    }

    json!({
        "name": model.name,
        "bounds": {
            "min": round3_arr(bmin),
            "max": round3_arr(bmax),
            "size": round3_arr(size),
        },
        "parts": boxes.len(),
        "cubes": model.cubes.iter().filter(|c| c.has_visible_faces()).count(),
        "meshes": model.meshes.len(),
        "triangles": count_triangles(model),
        "groups": model.groups.len(),
        "texture": tex_res,
        "animations": anims,
        "visual": Value::Object(visual_obj),
    })
}

/// Lints `model` for bone cycles, UV bounds/overlap, floating parts, heavy penetration, and Pyxel limits.
/// Parts may dip this far below y = 0 (in units, same as the contact tolerance) before
/// `below_ground` is reported.
const GROUND_TOL_UNITS: f64 = 0.25;

fn looks_hidden(p: &PartVisEntry) -> bool {
    p.total_solo_px >= 4 && p.total_px == 0
}

fn looks_buried(p: &PartVisEntry) -> bool {
    if !(p.total_px > 0 && p.total_solo_px >= 16 && p.total_px < 10) {
        return false;
    }
    let max_view_vis_ratio = (0..6)
        .filter(|&v| p.solo_px[v] > 0)
        .map(|v| p.view_px[v] as f64 / p.solo_px[v] as f64)
        .fold(0.0_f64, f64::max);
    max_view_vis_ratio < 0.12
}

/// Most poses sampled per animation, and in total, when looking for parts that an
/// animation brings into view.
const MAX_POSES_PER_ANIM: usize = 8;
const MAX_POSES_TOTAL: usize = 32;

/// Sample times of one animation: its keyframe times plus the start, middle and end.
fn anim_sample_times(anim: &crate::model::Animation) -> Vec<f64> {
    let mut times: Vec<f64> = vec![0.0, anim.length * 0.5, anim.length];
    for tr in &anim.tracks {
        times.extend(tr.keyframes.iter().map(|k| k.time));
    }
    times.retain(|t| t.is_finite() && *t >= 0.0);
    times.sort_by(|a, b| a.total_cmp(b));
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if times.len() > MAX_POSES_PER_ANIM {
        // keep the ends and spread the rest evenly
        let n = times.len();
        times = (0..MAX_POSES_PER_ANIM)
            .map(|i| times[i * (n - 1) / (MAX_POSES_PER_ANIM - 1)])
            .collect();
    }
    times
}

/// Names among `candidates` that are visible in at least one sampled animation pose.
fn parts_shown_in_animations<'a>(model: &Model, candidates: &[&'a str]) -> HashSet<&'a str> {
    let mut shown: HashSet<&'a str> = HashSet::new();
    if candidates.is_empty() || model.animations.is_empty() {
        return shown;
    }
    let mut poses_left = MAX_POSES_TOTAL;
    'anims: for (ai, anim) in model.animations.iter().enumerate() {
        for t in anim_sample_times(anim) {
            if poses_left == 0 {
                break 'anims;
            }
            poses_left -= 1;
            let vis = analyze_visual_posed(model, 128, Some((ai, t)));
            for p in &vis.parts {
                if let Some(&name) = candidates.iter().find(|c| **c == p.name) {
                    if !looks_hidden(p) && !looks_buried(p) {
                        shown.insert(name);
                    }
                }
            }
            if shown.len() == candidates.len() {
                break 'anims;
            }
        }
    }
    shown
}

pub fn lint_model(model: &Model, preset_pyxel: bool) -> LintReport {
    let mut errors: Vec<LintIssue> = Vec::new();
    let mut warnings: Vec<LintIssue> = Vec::new();

    // 0. Notes collected while reading the input (settings that would otherwise be ignored silently).
    for note in &model.input_notes {
        warnings.push(LintIssue {
            code: note.code.clone(),
            severity: String::new(),
            message: note.message.clone(),
            hint: note.hint.clone(),
        });
    }

    // 1. Cyclic bone hierarchy check
    for (gi, g) in model.groups.iter().enumerate() {
        let mut cur = g.parent;
        let mut steps = 0usize;
        while let Some(p) = cur {
            if p == gi {
                errors.push(LintIssue {
                    code: "cyclic_bone".to_string(),
                    severity: String::new(),
                    message: format!("group '{}' participates in a parent cycle", g.name),
                    hint: "break the cycle so every group's parent chain reaches root".to_string(),
                });
                break;
            }
            steps += 1;
            if steps > model.groups.len() {
                errors.push(LintIssue {
                    code: "cyclic_bone".to_string(),
                    severity: String::new(),
                    message: format!("group '{}' leads to a parent cycle", g.name),
                    hint: "ensure group parents form a DAG".to_string(),
                });
                break;
            }
            cur = model.groups.get(p).and_then(|pg| pg.parent);
        }
    }

    // 2. UV bounds & UV overlap for textured cubes
    let mut rects_by_tex: Vec<(usize, String, [f64; 4])> = Vec::new();
    for cube in &model.cubes {
        for dir in FaceDir::ALL {
            let Some(face) = cube.faces[dir as usize] else {
                continue;
            };
            let (uw, uh) = model
                .textures
                .get(face.texture)
                .map(|t| (t.uv_width, t.uv_height))
                .unwrap_or((model.resolution[0] as f64, model.resolution[1] as f64));
            let umin = face.uv[0].min(face.uv[2]);
            let umax = face.uv[0].max(face.uv[2]);
            let vmin = face.uv[1].min(face.uv[3]);
            let vmax = face.uv[1].max(face.uv[3]);
            if umin < -1e-4 || vmin < -1e-4 || umax > uw + 1e-4 || vmax > uh + 1e-4 {
                errors.push(LintIssue {
                    code: "uv_out_of_bounds".to_string(),
                    severity: String::new(),
                    message: format!(
                        "cube '{}' face {:?} UV [{:.2}, {:.2}, {:.2}, {:.2}] exceeds texture {}x{}",
                        cube.name, dir, face.uv[0], face.uv[1], face.uv[2], face.uv[3], uw, uh
                    ),
                    hint: "keep UV coordinates within [0, uv_width] x [0, uv_height]".to_string(),
                });
            }
            if (umax - umin) > 1e-4 && (vmax - vmin) > 1e-4 {
                rects_by_tex.push((
                    face.texture,
                    format!("{}.{:?}", cube.name, dir),
                    [umin, vmin, umax, vmax],
                ));
            }
        }
    }

    for i in 0..rects_by_tex.len() {
        let (t1, ref n1, r1) = rects_by_tex[i];
        for (t2, ref n2, r2) in &rects_by_tex[i + 1..] {
            if t1 != *t2 {
                continue;
            }
            let ox = r1[2].min(r2[2]) - r1[0].max(r2[0]);
            let oy = r1[3].min(r2[3]) - r1[1].max(r2[1]);
            // Exactly identical rectangles are intentional shared color swatches.
            if ox > 1e-3 && oy > 1e-3 && r1 != *r2 {
                warnings.push(LintIssue {
                    code: "uv_overlap".to_string(),
                    severity: String::new(),
                    message: format!("UV overlap between {n1} and {n2} on texture {t1}"),
                    hint: "separate face UV rectangles to avoid shared texels".to_string(),
                });
                break;
            }
        }
    }

    // 3. Contact graph (floating parts) & heavy overlap across ALL cubes + meshes
    let boxes = compute_part_aabbs(model);

    // Ground check: the model should stand on y = 0, not sink below it.
    if let Some(low) = boxes
        .iter()
        .min_by(|a, b| a.min[1].total_cmp(&b.min[1]))
        .filter(|b| b.min[1] < -GROUND_TOL_UNITS)
    {
        let depth = -low.min[1];
        warnings.push(LintIssue {
            code: "below_ground".to_string(),
            severity: String::new(),
            message: format!(
                "model goes {:.2} units ({:.3} m) below the ground (y=0); lowest part '{}' bottom y={:.2}",
                depth,
                depth / 16.0,
                low.name,
                low.min[1]
            ),
            hint: format!("move the whole model up by {depth:.2} units so its lowest point is at y=0"),
        });
    }

    if boxes.len() >= 2 {
        let eps = 0.25;
        let n = boxes.len();
        let mut adj = vec![Vec::new(); n];

        // Parts resting on the ground plane (y = 0) count as connected through the ground.
        let on_ground: Vec<usize> = (0..n).filter(|&i| boxes[i].min[1].abs() <= eps).collect();
        for w in on_ground.windows(2) {
            adj[w[0]].push(w[1]);
            adj[w[1]].push(w[0]);
        }

        for i in 0..n {
            for j in (i + 1)..n {
                let a = &boxes[i];
                let b = &boxes[j];
                let touches =
                    (0..3).all(|k| a.max[k] + eps >= b.min[k] && b.max[k] + eps >= a.min[k]);
                if touches {
                    adj[i].push(j);
                    adj[j].push(i);
                }

                let ix = (a.max[0].min(b.max[0]) - a.min[0].max(b.min[0])).max(0.0);
                let iy = (a.max[1].min(b.max[1]) - a.min[1].max(b.min[1])).max(0.0);
                let iz = (a.max[2].min(b.max[2]) - a.min[2].max(b.min[2])).max(0.0);
                let ov = ix * iy * iz;
                if ov > 1e-4 {
                    let va = aabb_vol(a);
                    let vb = aabb_vol(b);
                    if va > 1e-4 && vb > 1e-4 {
                        let ra = ov / va;
                        let rb = ov / vb;
                        // Warn when two similarly sized parts heavily penetrate each other
                        // (avoids false positives on small belts/eyes/buckles attached to a torso/head).
                        if ra > 0.65 && rb > 0.65 {
                            warnings.push(LintIssue {
                                code: "heavy_overlap".to_string(),
                                severity: String::new(),
                                message: format!(
                                    "parts '{}' and '{}' overlap by {:.0}%/{:.0}% of their volumes",
                                    a.name,
                                    b.name,
                                    ra * 100.0,
                                    rb * 100.0
                                ),
                                hint: "adjust 'pos'/'size' or 'anchor' to reduce penetration"
                                    .to_string(),
                            });
                        }
                    }
                }
            }
        }

        let mut comp = vec![usize::MAX; n];
        let mut components: Vec<Vec<usize>> = Vec::new();
        for start in 0..n {
            if comp[start] != usize::MAX {
                continue;
            }
            let cid = components.len();
            let mut members = Vec::new();
            let mut q = VecDeque::new();
            comp[start] = cid;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                members.push(u);
                for &v in &adj[u] {
                    if comp[v] == usize::MAX {
                        comp[v] = cid;
                        q.push_back(v);
                    }
                }
            }
            components.push(members);
        }

        if components.len() > 1 {
            let anchor_cid = (0..components.len())
                .min_by(|&c1, &c2| {
                    let y1 = components[c1]
                        .iter()
                        .map(|&i| boxes[i].min[1])
                        .fold(f64::INFINITY, f64::min);
                    let y2 = components[c2]
                        .iter()
                        .map(|&i| boxes[i].min[1])
                        .fold(f64::INFINITY, f64::min);
                    y1.total_cmp(&y2)
                        .then_with(|| components[c2].len().cmp(&components[c1].len()))
                })
                .unwrap_or(0);

            for (cid, members) in components.iter().enumerate() {
                if cid == anchor_cid {
                    continue;
                }
                let names: Vec<&str> = members.iter().map(|&i| boxes[i].name.as_str()).collect();
                let mut min_gap = f64::INFINITY;
                for &i in members {
                    for &j in &components[anchor_cid] {
                        let gap = aabb_distance(&boxes[i], &boxes[j]);
                        min_gap = min_gap.min(gap);
                    }
                }
                warnings.push(LintIssue {
                    code: "floating_part".to_string(),
                    severity: String::new(),
                    message: format!(
                        "floating part(s) [{}] disconnected from main body (gap {:.2} units)",
                        names.join(", "),
                        min_gap
                    ),
                    hint: "use 'anchor' or adjust position/size so parts touch (<= 0.25 gap)"
                        .to_string(),
                });
            }
        }
    }

    let tri_count = count_triangles(model);
    let pal_count = count_palette_colors(model);
    let node_count = model.groups.len() + boxes.len();
    let vis_cubes = model.cubes.iter().filter(|c| c.has_visible_faces()).count();

    if preset_pyxel {
        if pal_count > 16 {
            warnings.push(LintIssue {
                code: "pyxel_palette_exceeds_16".to_string(),
                severity: String::new(),
                message: format!("model uses {pal_count} colors (Pyxel default palette is 16)"),
                hint: "run with --preset pyxel to quantize colors or reduce palette".to_string(),
            });
        }
        if tri_count > 1000 {
            warnings.push(LintIssue {
                code: "pyxel_high_triangles".to_string(),
                severity: String::new(),
                message: format!("model has {tri_count} triangles (recommended <= 1000 for Pyxel)"),
                hint: "lower 'seg'/'rings' on low-poly parts or merge static boxes".to_string(),
            });
        }
        if node_count > 64 {
            warnings.push(LintIssue {
                code: "pyxel_high_nodes".to_string(),
                severity: String::new(),
                message: format!("model has {node_count} nodes (recommended <= 64 for Pyxel)"),
                hint: "combine static parts into fewer nodes".to_string(),
            });
        }
        for tex in &model.textures {
            if tex.width > 256 || tex.height > 256 {
                warnings.push(LintIssue {
                    code: "pyxel_large_texture".to_string(),
                    severity: String::new(),
                    message: format!(
                        "texture '{}' is {}x{} (recommended <= 256x256 for Pyxel)",
                        tex.name, tex.width, tex.height
                    ),
                    hint: "reduce cube sizes or per-face pixel grids".to_string(),
                });
            }
        }
    }

    // 4. Zero-Vision visual diagnostics (visibility, occlusion, contrast, expect_visible)
    let vis = analyze_visual(model, 128);
    // A part hidden in the rest pose may come into view while an animation plays (a coin
    // inside a chest whose lid opens). Check those parts in sampled animation poses too.
    let rest_hidden: Vec<&str> = vis
        .parts
        .iter()
        .filter(|p| looks_hidden(p) || looks_buried(p))
        .map(|p| p.name.as_str())
        .collect();
    let shown_in_anim = parts_shown_in_animations(model, &rest_hidden);
    for p in &vis.parts {
        if shown_in_anim.contains(p.name.as_str()) {
            continue;
        }
        if p.total_solo_px >= 4 && p.total_px == 0 {
            let occ = p
                .overall_occluder
                .as_deref()
                .unwrap_or("another part");
            warnings.push(LintIssue {
                code: "hidden_part".to_string(),
                severity: String::new(),
                message: format!(
                    "part '{}' is completely occluded across all 6 views (0 px visible, occluded by '{}')",
                    p.name, occ
                ),
                hint: format!("move '{}' outward or reduce size of '{}'", p.name, occ),
            });
        } else if p.total_px > 0 && p.total_solo_px >= 16 && p.total_px < 10 {
            let max_view_vis_ratio = (0..6)
                .filter(|&v| p.solo_px[v] > 0)
                .map(|v| p.view_px[v] as f64 / p.solo_px[v] as f64)
                .fold(0.0_f64, f64::max);
            if max_view_vis_ratio < 0.12 {
                let occ = p
                    .overall_occluder
                    .as_deref()
                    .unwrap_or("another part");
                warnings.push(LintIssue {
                    code: "mostly_buried".to_string(),
                    severity: String::new(),
                    message: format!(
                        "part '{}' is mostly buried ({} px total visible, max view {:.1}%, occluded by '{}')",
                        p.name,
                        p.total_px,
                        max_view_vis_ratio * 100.0,
                        occ
                    ),
                    hint: format!("pull '{}' forward or check intersection with '{}'", p.name, occ),
                });
            }
        }
    }

    for pair in &vis.adjacent_pairs {
        if pair.palette_a.is_none()
            || pair.palette_b.is_none()
            || pair.palette_a == pair.palette_b
            || pair.border_px < 12
        {
            continue;
        }
        let pa = pair.palette_a.as_deref().unwrap_or("");
        let pb = pair.palette_b.as_deref().unwrap_or("");
        if preset_pyxel && pair.color_dist < 5.0 {
            warnings.push(LintIssue {
                code: "pyxel_color_collision".to_string(),
                severity: String::new(),
                message: format!(
                    "adjacent parts '{}' ({}) and '{}' ({}) quantized to the same Pyxel color ({} border px, dist {:.1})",
                    pair.part_a, pa, pair.part_b, pb, pair.border_px, pair.color_dist
                ),
                hint: "pick distinct Pyxel palette hues/values so adjacent parts do not merge".to_string(),
            });
        } else if pair.color_dist < 45.0 {
            warnings.push(LintIssue {
                code: "low_contrast_adjacent".to_string(),
                severity: String::new(),
                message: format!(
                    "adjacent parts '{}' ({}) and '{}' ({}) have low visual contrast (dist {:.1}, {} border px)",
                    pair.part_a, pa, pair.part_b, pb, pair.color_dist, pair.border_px
                ),
                hint: "increase brightness or hue separation between touching materials".to_string(),
            });
        }
    }

    let vis_by_name: HashMap<&str, &PartVisEntry> =
        vis.parts.iter().map(|p| (p.name.as_str(), p)).collect();
    for req in &model.expect_visible.front {
        match vis_by_name.get(req.as_str()) {
            None => errors.push(LintIssue {
                code: "missing_expected_part".to_string(),
                severity: String::new(),
                message: format!("expect_visible.front references unknown or invisible part '{req}'"),
                hint: "check spelling in 'expect_visible.front' or ensure part has visible geometry".to_string(),
            }),
            Some(p) if p.view_px[1] == 0 => {
                let occ = p
                    .front_occluder
                    .as_deref()
                    .unwrap_or("unknown/back-facing");
                errors.push(LintIssue {
                    code: "expected_part_occluded".to_string(),
                    severity: String::new(),
                    message: format!(
                        "expected front-visible part '{req}' has 0 visible pixels in FRONT view (occluded by '{occ}')"
                    ),
                    hint: format!("bring '{req}' in front of '{occ}' or uncover it"),
                });
            }
            Some(_) => {}
        }
    }
    for req in &model.expect_visible.any {
        match vis_by_name.get(req.as_str()) {
            None => errors.push(LintIssue {
                code: "missing_expected_part".to_string(),
                severity: String::new(),
                message: format!("expect_visible.any references unknown or invisible part '{req}'"),
                hint: "check spelling in 'expect_visible.any' or ensure part has visible geometry".to_string(),
            }),
            Some(p) if p.total_px == 0 => {
                let occ = p
                    .overall_occluder
                    .as_deref()
                    .unwrap_or("unknown/back-facing");
                errors.push(LintIssue {
                    code: "expected_part_occluded".to_string(),
                    severity: String::new(),
                    message: format!(
                        "expected visible part '{req}' has 0 visible pixels across all 6 views (occluded by '{occ}')"
                    ),
                    hint: format!("expose '{req}' outside '{occ}'"),
                });
            }
            Some(_) => {}
        }
    }

    // 5. Pivots far away from the parts they rotate (e.g. a pivot left in another coordinate frame).
    far_pivot_warnings(model, &mut warnings);

    for e in &mut errors {
        e.severity = "error".to_string();
    }
    let mut by_code: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_severity: BTreeMap<String, usize> = BTreeMap::new();
    for w in &mut warnings {
        w.severity = warning_severity(&w.code).to_string();
        *by_code.entry(w.code.clone()).or_insert(0) += 1;
        *by_severity.entry(w.severity.clone()).or_insert(0) += 1;
    }
    let counts = LintCounts {
        errors: errors.len(),
        warnings: warnings.len(),
        by_severity,
        by_code,
    };

    LintReport {
        ok: errors.is_empty(),
        counts,
        view: None,
        errors,
        warnings,
        summary: LintSummary {
            parts: boxes.len(),
            cubes: vis_cubes,
            meshes: model.meshes.len(),
            triangles: tri_count,
            groups: model.groups.len(),
            animations: model.animations.len(),
            palette_colors: pal_count,
        },
    }
}

fn aabb_vol(b: &PartBox) -> f64 {
    (b.max[0] - b.min[0]).max(0.0)
        * (b.max[1] - b.min[1]).max(0.0)
        * (b.max[2] - b.min[2]).max(0.0)
}

fn aabb_distance(a: &PartBox, b: &PartBox) -> f64 {
    let mut sq = 0.0;
    for k in 0..3 {
        let d = if a.max[k] < b.min[k] {
            b.min[k] - a.max[k]
        } else if b.max[k] < a.min[k] {
            a.min[k] - b.max[k]
        } else {
            0.0
        };
        sq += d * d;
    }
    sq.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::parse_ai_json;

    fn box_of<'a>(boxes: &'a [PartBox], name: &str) -> &'a PartBox {
        boxes.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("no part {name}"))
    }

    fn center(b: &PartBox) -> [f64; 3] {
        [(b.min[0] + b.max[0]) / 2.0, (b.min[1] + b.max[1]) / 2.0, (b.min[2] + b.max[2]) / 2.0]
    }

    #[test]
    fn test_repeat_line_grid_circle_scatter() {
        let pole = |rep: &str| {
            format!(
                r##"{{ "name": "poles", "palette": {{ "g": "#777777", "w": "#bbbbbb" }}, "parts": [
                  {{ "name": "pole", "shape": "cylinder", "pos": [20, 0, 0], "r": 1, "h": 20, "color": "g", "repeat": {rep} }},
                  {{ "name": "arm", "from": [20, 17, -4], "size": [2, 1, 8], "color": "w", "repeat": {rep} }}
                ] }}"##
            )
        };
        // Line: 5 copies 30 units apart along X.
        let m = parse_ai_json(&pole(r#"{ "count": 5, "step": [30, 0, 0] }"#), false).unwrap();
        let boxes = compute_part_aabbs(&m);
        assert_eq!(boxes.len(), 10);
        assert!((center(box_of(&boxes, "arm_5"))[0] - 141.0).abs() < 1e-6);

        // Grid 3 x 2 on X/Z.
        let m = parse_ai_json(&pole(r#"{ "grid": [3, 2], "step": [30, 0, 40] }"#), false).unwrap();
        let boxes = compute_part_aabbs(&m);
        assert_eq!(boxes.len(), 12);
        let c = center(box_of(&boxes, "pole_6"));
        assert!((c[0] - 80.0).abs() < 1e-6 && (c[2] - 40.0).abs() < 1e-6, "{c:?}");

        // Circle: 4 copies around the origin; the 2nd one is turned 90 degrees.
        let m = parse_ai_json(&pole(r#"{ "circle": 4 }"#), false).unwrap();
        let boxes = compute_part_aabbs(&m);
        let arm2 = box_of(&boxes, "arm_2");
        let c = center(arm2);
        assert!(c[0].abs() < 1e-6 && (c[1] - 17.5).abs() < 1e-6 && (c[2] + 21.0).abs() < 1e-6, "{c:?}");
        assert!(((arm2.max[0] - arm2.min[0]) - 8.0).abs() < 1e-6, "arm turned with the pole");
        let report = lint_model(&m, false);
        assert!(!codes(&report).contains(&"floating_part".to_string()), "{:?}", codes(&report));

        // Scatter with random turns: every arm stays at the same distance from its pole.
        let m = parse_ai_json(
            &pole(r#"{ "scatter": 12, "area": [[-200, -200], [200, 200]], "seed": 3, "min_gap": 30, "random_turn": true, "origin": [20, 0, 0] }"#),
            false,
        )
        .unwrap();
        let boxes = compute_part_aabbs(&m);
        for k in 1..=12 {
            let (pn, an) = if k == 1 {
                ("pole".to_string(), "arm".to_string())
            } else {
                (format!("pole_{k}"), format!("arm_{k}"))
            };
            let pc = center(box_of(&boxes, &pn));
            let ac = center(box_of(&boxes, &an));
            let d = ((pc[0] - ac[0]).powi(2) + (pc[2] - ac[2]).powi(2)).sqrt();
            assert!((d - 1.0).abs() < 1e-6, "copy {k}: {d}");
        }
        // Same seed, same result.
        let again = parse_ai_json(
            &pole(r#"{ "scatter": 12, "area": [[-200, -200], [200, 200]], "seed": 3, "min_gap": 30, "random_turn": true, "origin": [20, 0, 0] }"#),
            false,
        )
        .unwrap();
        assert_eq!(compute_part_aabbs(&again).len(), boxes.len());
        assert_eq!(
            center(box_of(&compute_part_aabbs(&again), "arm_7")),
            center(box_of(&boxes, "arm_7"))
        );

        // Mistakes are explained.
        let both = r##"{ "name": "x", "parts": [ { "name": "a", "from": [0,0,0], "size": [1,1,1] },
            { "name": "b", "anchor": { "above": "a" }, "size": [1,1,1], "repeat": { "count": 2, "step": [2,0,0] } } ] }"##;
        assert!(parse_ai_json(both, false).unwrap_err().contains("both 'repeat' and 'anchor'"));
        let two = r##"{ "name": "x", "parts": [ { "name": "a", "from": [0,0,0], "size": [1,1,1],
            "repeat": { "count": 2, "circle": 3, "step": [2,0,0] } } ] }"##;
        assert!(parse_ai_json(two, false).unwrap_err().contains("exactly one"));
        let many = r##"{ "name": "x", "parts": [ { "name": "a", "from": [0,0,0], "size": [1,1,1],
            "repeat": { "grid": [100, 20], "step": [2,0,2] } } ] }"##;
        assert!(parse_ai_json(many, false).unwrap_err().contains("max 1000"));
    }

    #[test]
    fn test_patterns_on_cubes_and_big_pattern_scene() {
        let src = r##"{ "name": "shop", "palette": { "mortar": "#d8d2c4", "brick": "#a04a32", "brick2": "#8c3f2b", "grout": "#e8e8e8", "tile": "#5b6c8f" },
            "parts": [
              { "name": "wall", "from": [-16, 0, -8], "size": [32, 24, 16],
                "pattern": { "type": "brick", "colors": ["mortar", "brick", "brick2"] },
                "faces": { "up": { "pattern": { "type": "tile", "colors": ["grout", "tile"], "cell": [4, 4] } } } }
            ] }"##;
        let model = parse_ai_json(src, false).unwrap();
        let cube = &model.cubes[0];
        // North face: 32 x 24 units at 2 px per unit.
        let n = cube.faces[FaceDir::North as usize].unwrap();
        assert_eq!((n.uv[2] - n.uv[0], n.uv[3] - n.uv[1]), (64.0, 48.0));
        let report = lint_model(&model, false);
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert!(!codes(&report).contains(&"uv_overlap".to_string()));

        // A face cannot mix pattern and grid; beveled cubes report the ignored pattern.
        let both = src.replace(r#""cell": [4, 4] }"#, r#""cell": [4, 4] }, "grid": ["ab"]"#);
        assert!(parse_ai_json(&both, false).unwrap_err().contains("use one of them"));
        let bev = r##"{ "name": "b", "parts": [ { "name": "b", "from": [0,0,0], "size": [8,8,8], "bevel": 1,
            "pattern": { "type": "noise", "colors": ["#777777", "#555555"] } } ] }"##;
        let report = lint_model(&parse_ai_json(bev, false).unwrap(), false);
        assert!(report.warnings.iter().any(|w| w.code == "faces_ignored" && w.message.starts_with("pattern on 'b'")));

        // 300 brick shops: identical walls share atlas rectangles, so the street still builds.
        let shop = r#"{ "name": "s", "from": [0, 0, 0], "size": [64, 48, 48], "color": "brick",
            "pattern": { "type": "brick", "colors": ["mortar", "brick", "brick2"], "res": 2 },
            "repeat": { "grid": [20, 15], "step": [80, 0, 80] } }"#;
        let street = format!(
            r##"{{ "name": "street", "palette": {{ "mortar": "#d8d2c4", "brick": "#a04a32", "brick2": "#8c3f2b" }}, "parts": [{shop}] }}"##
        );
        let model = parse_ai_json(&street, false).expect("pattern street builds");
        assert_eq!(model.cubes.len(), 300);
        assert!(model.textures[0].width <= 4096);
    }

    fn codes(report: &LintReport) -> Vec<String> {
        report.warnings.iter().map(|w| w.code.clone()).collect()
    }

    #[test]
    fn test_part_shown_by_animation_is_not_hidden() {
        let src = r##"{ "name": "chest", "palette": { "wood": "#8a5a32", "gold": "#e9c35b" },
            "groups": [ { "name": "root", "pivot": [0, 0, 0] }, { "name": "lid", "parent": "root", "pivot": [0, 10, 5] } ],
            "parts": [
              { "name": "body", "group": "root", "from": [-8, 0, -5], "size": [16, 10, 10], "color": "wood" },
              { "name": "lid", "group": "lid", "from": [-8, 10, -5], "size": [16, 4, 10], "color": "wood" },
              { "name": "coins", "group": "root", "from": [-4, 10, -2], "size": [8, 1, 4], "color": "gold" },
              { "name": "secret", "group": "root", "from": [-2, 2, -1], "size": [2, 2, 2], "color": "gold" }
            ],
            "animations": [ { "name": "open", "length": 1.0, "loop": "hold",
              "tracks": { "lid": { "rot": [[0, [0, 0, 0]], [1, [70, 0, 0]]] } } } ] }"##;
        let model = parse_ai_json(src, false).unwrap();
        let hidden: Vec<String> = lint_model(&model, false)
            .warnings
            .iter()
            .filter(|w| w.code == "hidden_part")
            .map(|w| w.message.clone())
            .collect();
        assert_eq!(hidden.len(), 1, "{hidden:?}");
        assert!(hidden[0].contains("'secret'"), "{hidden:?}");
        let insp = inspect_model(&model, false);
        let hp = insp["visual"]["hidden_parts"].as_array().unwrap();
        let mark = |n: &str| hp.iter().find(|h| h["name"] == n).map(|h| h["shown_in_animation"].clone());
        assert_eq!(mark("coins"), Some(json!(true)), "{hp:?}");
        assert_eq!(mark("secret"), Some(json!(false)), "{hp:?}");

        // Without the animation the coins under the closed lid are reported.
        let still = src.replace(r#""rot": [[0, [0, 0, 0]], [1, [70, 0, 0]]]"#, r#""rot": [[0, [0, 0, 0]], [1, [0, 0, 0]]]"#);
        let report = lint_model(&parse_ai_json(&still, false).unwrap(), false);
        assert_eq!(report.warnings.iter().filter(|w| w.code == "hidden_part").count(), 2);
    }

    #[test]
    fn test_paint_pbr_lost_is_reported() {
        let src = r##"{ "name": "chest", "palette": { "wood": "#8a5a32",
              "gold": { "color": "#e9c35b", "metallic": 0.9 }, "glow": { "color": "#ffe08a", "emissive": "#ffe08a" } },
            "parts": [
              { "name": "lock", "from": [0, 0, 0], "size": [4, 4, 1], "color": "gold",
                "faces": { "north": { "fill": "gold", "dots": [[1, 1, "glow"]] } } },
              { "name": "lid", "from": [0, 4, 0], "size": [4, 1, 4], "color": "wood",
                "pattern": { "type": "stripe", "colors": ["wood", "gold"] } },
              { "name": "body", "from": [0, 5, 0], "size": [4, 1, 4], "color": "gold",
                "faces": { "up": "gold" } }
            ] }"##;
        let report = lint_model(&parse_ai_json(src, false).unwrap(), false);
        let msgs: Vec<&str> = report
            .warnings
            .iter()
            .filter(|w| w.code == "paint_pbr_lost")
            .map(|w| w.message.as_str())
            .collect();
        assert_eq!(msgs.len(), 2, "{msgs:?}");
        assert!(msgs[0].contains("'lock'") && msgs[0].contains("'glow'") && !msgs[0].contains("'gold'"));
        assert!(msgs[1].contains("'lid'") && msgs[1].contains("'gold'"));
    }

    #[test]
    fn test_faces_on_beveled_cube_are_reported() {
        let src = r##"{ "name": "sign", "palette": { "w": "#ffffff", "r": "#ff0000" },
            "parts": [
              { "name": "sign_band", "from": [-8, 0, -1], "size": [16, 4, 2], "color": "w", "bevel": 0.4,
                "faces": { "north": { "grid": ["rr", "r."], "legend": { "r": "r" } } } },
              { "name": "ball", "shape": "sphere", "pos": [0, 8, 0], "r": 2, "color": "w",
                "faces": { "north": "r" } },
              { "name": "plain", "from": [-8, 4, -1], "size": [16, 2, 2], "color": "w",
                "faces": { "north": "r" } }
            ] }"##;
        let report = lint_model(&parse_ai_json(src, false).unwrap(), false);
        let msgs: Vec<&str> = report
            .warnings
            .iter()
            .filter(|w| w.code == "faces_ignored")
            .map(|w| w.message.as_str())
            .collect();
        assert_eq!(msgs.len(), 2, "{msgs:?}");
        assert!(msgs[0].contains("'sign_band'") && msgs[0].contains("bevel=0.4"));
        assert!(msgs[1].contains("'ball'") && msgs[1].contains("shape='sphere'"));
    }

    #[test]
    fn test_ground_contact_and_below_ground() {
        let on_ground = r##"{ "name": "shop", "palette": { "w": "#888888" },
            "parts": [
              { "name": "shop", "from": [-8, 0, -8], "size": [16, 16, 16], "color": "w" },
              { "name": "crate", "from": [20, 0, 0], "size": [4, 4, 4], "color": "w" }
            ] }"##;
        let report = lint_model(&parse_ai_json(on_ground, false).unwrap(), false);
        assert!(!codes(&report).contains(&"floating_part".to_string()), "{:?}", codes(&report));
        assert!(!codes(&report).contains(&"below_ground".to_string()));

        // A crate hanging in the air is still floating.
        let in_air = on_ground.replace("[20, 0, 0]", "[20, 6, 0]");
        let report = lint_model(&parse_ai_json(&in_air, false).unwrap(), false);
        assert!(codes(&report).contains(&"floating_part".to_string()));

        let sunk = on_ground.replace("[-8, 0, -8]", "[-8, -2, -8]");
        let report = lint_model(&parse_ai_json(&sunk, false).unwrap(), false);
        let w = report.warnings.iter().find(|w| w.code == "below_ground").expect("below_ground");
        assert!(w.message.contains("2.00 units") && w.message.contains("'shop'"), "{}", w.message);
    }

    #[test]
    fn test_far_pivot_and_scene_view() {
        // Person moved to x=200 but the arm group's pivot was left near the origin.
        let bad = r##"{ "name": "p", "palette": { "s": "#f0c8a0", "c": "#3355aa" },
            "groups": [ { "name": "body", "pivot": [200, 0, 100] },
                        { "name": "arm_l", "parent": "body", "pivot": [4, 22, 0], "rot": [0, 0, 80] } ],
            "parts": [
              { "name": "torso", "group": "body", "from": [196, 0, 98], "size": [8, 25, 4], "color": "c" },
              { "name": "arm", "group": "arm_l", "from": [204, 14, 99], "size": [2, 10, 2], "color": "s" },
              { "name": "lamp", "from": [180, 0, 80], "size": [2, 2, 2], "color": "s", "rot": [0, 45, 0], "pivot": [0, 0, 0] }
            ] }"##;
        let report = lint_model(&parse_ai_json(bad, false).unwrap(), false);
        let fp: Vec<&LintIssue> = report.warnings.iter().filter(|w| w.code == "far_pivot").collect();
        assert_eq!(fp.len(), 2, "{:?}", codes(&report));
        assert!(fp[0].message.contains("group 'arm_l'") && fp[0].hint.contains("[205, 19, 100]"), "{}", fp[0].hint);
        assert!(fp[1].message.contains("part 'lamp'"));
        assert!(fp.iter().all(|w| w.severity == "high"));
        assert_eq!(report.counts.by_code.get("far_pivot"), Some(&2));

        // Pivot at the shoulder: no warning.
        let good = bad.replace("[4, 22, 0]", "[205, 24, 100]").replace(", \"pivot\": [0, 0, 0]", "");
        let report = lint_model(&parse_ai_json(&good, false).unwrap(), false);
        assert!(!codes(&report).contains(&"far_pivot".to_string()), "{:?}", codes(&report));

        // Scene view: high first, low ones only counted.
        let scene = r##"{ "name": "s", "palette": { "w": "#888888", "b": "#202020" },
            "parts": [
              { "name": "shop", "from": [-8, -2, -8], "size": [16, 16, 16], "color": "w" },
              { "name": "inner", "from": [-2, 2, -2], "size": [4, 4, 4], "color": "b" }
            ] }"##;
        let mut report = lint_model(&parse_ai_json(scene, false).unwrap(), false);
        assert!(report.view.is_none());
        let total = report.counts.warnings;
        assert!(codes(&report).contains(&"hidden_part".to_string()));
        apply_lint_view(&mut report, "scene", "medium");
        assert_eq!(report.warnings[0].code, "below_ground");
        assert!(report.warnings.iter().all(|w| w.severity != "low"));
        let view = report.view.as_ref().unwrap();
        assert_eq!(view.hidden.get("hidden_part"), Some(&1));
        assert_eq!(report.counts.warnings, total);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["view"]["profile"], "scene");
    }

    #[test]
    fn test_unknown_keys_and_face_images() {
        // Unknown keys are reported, '_' keys are comments.
        let src = r##"{ "name": "m", "units_per_meter": 16, "_note": "comment",
            "palette": { "w": { "color": "#888888", "shine": 1 } },
            "parts": [ { "name": "box", "from": [0, 0, 0], "size": [4, 4, 4], "color": "w", "colour": "#ff0000",
                         "faces": { "up": { "fill": "w", "grids": [] } } } ] }"##;
        let report = lint_model(&crate::input::parse_ai_json_in(src, false, None).unwrap(), false);
        let uk: Vec<&LintIssue> = report.warnings.iter().filter(|w| w.code == "unknown_key").collect();
        let msgs: Vec<&str> = uk.iter().map(|w| w.message.as_str()).collect();
        assert_eq!(uk.len(), 4, "{msgs:?}");
        assert!(uk[0].message.contains("'units_per_meter' at the top level") && uk[0].hint.contains("meters"));
        assert!(msgs.iter().any(|m| m.contains("'shine' in palette 'w'")));
        assert!(msgs.iter().any(|m| m.contains("'colour' in part 'box'")));
        assert!(msgs.iter().any(|m| m.contains("'grids' in face 'up' of part 'box'")));
        assert!(uk.iter().all(|w| w.severity == "medium"));

        // Images: face image, part image, conflicts, missing file, beveled cube note.
        let dir = std::env::temp_dir().join(format!("hb_faceimg_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tex")).unwrap();
        let px: Vec<u8> = (0..4 * 2).flat_map(|i| if i % 4 < 2 { [255u8, 0, 0, 255] } else { [0, 0, 255, 255] }).collect();
        std::fs::write(dir.join("tex/s.png"), crate::codec::encode_png(4, 2, &px).unwrap()).unwrap();
        let ok = r##"{ "name": "m", "parts": [
            { "name": "sign", "from": [0, 0, 0], "size": [8, 4, 1], "color": "#204080",
              "faces": { "north": { "image": { "file": "tex/s.png", "rect": [0, 0, 4, 2] } } } },
            { "name": "crate", "from": [10, 0, 0], "size": [2, 2, 2], "image": "tex/s.png" },
            { "name": "round", "from": [20, 0, 0], "size": [2, 2, 2], "bevel": 0.5, "image": "tex/s.png" } ] }"##;
        let model = crate::input::parse_ai_json_in(ok, false, Some(&dir)).unwrap();
        let report = lint_model(&model, false);
        assert!(report.ok, "{:?}", report.errors);
        let fi = report.warnings.iter().find(|w| w.code == "faces_ignored").expect("faces_ignored");
        assert!(fi.message.starts_with("image on 'round'"), "{}", fi.message);
        assert!(!model.textures.is_empty());

        let both = ok.replace(r#""rect": [0, 0, 4, 2] }"#, r#""rect": [0, 0, 4, 2] }, "grid": ["ab"]"#);
        let e = crate::input::parse_ai_json_in(&both, false, Some(&dir)).unwrap_err();
        assert!(e.contains("one of them per face"), "{e}");
        let both_part = ok.replace(r##""image": "tex/s.png" },"##, r##""image": "tex/s.png", "pattern": { "type": "noise", "colors": ["#000000", "#ffffff"] } },"##);
        let e = crate::input::parse_ai_json_in(&both_part, false, Some(&dir)).unwrap_err();
        assert!(e.contains("both 'pattern' and 'image'"), "{e}");
        let e = crate::input::parse_ai_json_in(ok, false, None).unwrap_err();
        assert!(e.contains("was not found"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_glass_does_not_hide_contents_and_exports_blend() {
        let src = r##"{ "name": "case", "palette": { "glass": "#aaddff55", "cake": "#ff6688" },
            "parts": [
              { "name": "case", "from": [-4, 0, -4], "size": [8, 8, 8], "color": "glass" },
              { "name": "cake", "from": [-1, 0.01, -1], "size": [2, 2, 2], "color": "cake" },
              { "name": "dome", "shape": "sphere", "pos": [0, 14, 0], "r": 3, "color": "glass" },
              { "name": "berry", "shape": "sphere", "pos": [0, 14, 0], "r": 1, "color": "cake" }
            ] }"##;
        let model = parse_ai_json(src, false).unwrap();
        let report = lint_model(&model, false);
        assert!(!codes(&report).contains(&"hidden_part".to_string()), "{:?}", codes(&report));

        let glb = crate::glb::export_glb(&model).unwrap();
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        let modes: Vec<&str> = gltf["materials"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["alphaMode"].as_str())
            .collect();
        assert!(modes.iter().filter(|m| **m == "BLEND").count() >= 2, "{modes:?}");

        // Fully opaque models keep the old single MASK atlas material.
        let opaque = parse_ai_json(&src.replace("#aaddff55", "#aaddff"), false).unwrap();
        assert!(codes(&lint_model(&opaque, false)).contains(&"hidden_part".to_string()));
    }

    #[test]
    fn test_big_scene_shares_color_swatches() {
        let parts: Vec<String> = (0..1800)
            .map(|i| {
                format!(
                    r#"{{ "name": "p{i}", "from": [{}, 0, {}], "size": [16, 16, 16], "color": "{}" }}"#,
                    (i % 60) * 20,
                    (i / 60) * 20,
                    if i % 2 == 0 { "a" } else { "b" }
                )
            })
            .collect();
        let src = format!(
            r##"{{ "name": "street", "palette": {{ "a": "#888888", "b": "#cc4422", "r": "#ff0000" }},
                "parts": [{}, {{ "name": "sign", "from": [0, 20, 0], "size": [16, 4, 1], "color": "a",
                  "faces": {{ "north": {{ "grid": ["rrrr....", "r..r.rr."], "legend": {{ "r": "r" }} }} }} }}] }}"##,
            parts.join(",")
        );
        let model = parse_ai_json(&src, false).expect("1,800-part scene builds");
        assert!(model.textures[0].width <= 1024);
        let report = lint_model(&model, false);
        assert!(!codes(&report).contains(&"uv_overlap".to_string()));
        // The painted sign keeps its own 8x2 rectangle; plain faces use a 1x1 swatch texel.
        let sign = model.cubes.iter().find(|c| c.name == "sign").unwrap();
        let north = sign.faces[FaceDir::North as usize].unwrap();
        assert_eq!((north.uv[2] - north.uv[0], north.uv[3] - north.uv[1]), (8.0, 2.0));
        let plain = model.cubes[1].faces[FaceDir::North as usize].unwrap();
        assert_eq!((plain.uv[2] - plain.uv[0], plain.uv[3] - plain.uv[1]), (1.0, 1.0));
    }

    #[test]
    fn test_visual_detects_hidden_part() {
        let src = r##"{
            "name": "nested",
            "palette": { "red": "#c82828", "blue": "#395c98" },
            "parts": [
                { "name": "outer", "from": [-4, 0, -4], "size": [8, 8, 8], "color": "red" },
                { "name": "inner", "from": [-1, 2, -1], "size": [2, 2, 2], "color": "blue" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let report = lint_model(&model, false);
        let hidden = report
            .warnings
            .iter()
            .find(|w| w.code == "hidden_part")
            .expect("expected hidden_part warning");
        assert!(hidden.message.contains("inner"));
        assert!(hidden.message.contains("outer"));
    }

    #[test]
    fn test_visual_detects_low_contrast_and_pyxel_collision() {
        let src = r##"{
            "name": "close_colors",
            "palette": { "coat": "#c82828", "belt": "#c42626" },
            "parts": [
                { "name": "coat_box", "from": [-4, 0, -2], "size": [8, 8, 4], "color": "coat" },
                { "name": "belt_box", "from": [-4.05, 3, -2.05], "size": [8.1, 2, 4.1], "color": "belt" }
            ]
        }"##;
        let model_std = parse_ai_json(src, false).unwrap();
        let rep_std = lint_model(&model_std, false);
        assert!(
            rep_std
                .warnings
                .iter()
                .any(|w| w.code == "low_contrast_adjacent"),
            "expected low_contrast_adjacent, got {:?}",
            rep_std.warnings
        );

        let model_pyx = parse_ai_json(src, true).unwrap();
        let rep_pyx = lint_model(&model_pyx, true);
        assert!(
            rep_pyx
                .warnings
                .iter()
                .any(|w| w.code == "pyxel_color_collision"),
            "expected pyxel_color_collision, got {:?}",
            rep_pyx.warnings
        );
    }

    #[test]
    fn test_visual_same_palette_no_false_positive() {
        let src = r##"{
            "name": "same_pal",
            "palette": { "fur": "#eeeeee" },
            "parts": [
                { "name": "beard_a", "from": [-3, 0, -2], "size": [6, 4, 4], "color": "fur" },
                { "name": "beard_b", "from": [-2, 4, -2], "size": [4, 4, 4], "color": "fur" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let rep = lint_model(&model, false);
        assert!(
            !rep.warnings
                .iter()
                .any(|w| w.code == "low_contrast_adjacent" || w.code == "pyxel_color_collision"),
            "unexpected contrast warning: {:?}",
            rep.warnings
        );
    }

    #[test]
    fn test_visual_expect_visible_catches_occluded_front() {
        let src = r##"{
            "name": "occluded_brow",
            "palette": { "fur": "#eeeeee", "skin": "#edc7b0" },
            "parts": [
                { "name": "head", "from": [-3, 0, -2], "size": [6, 6, 4], "color": "skin" },
                { "name": "hat_brim", "from": [-3.5, 4, -3], "size": [7, 2.5, 5], "color": "fur" },
                { "name": "brow_l", "from": [0.5, 4.3, -2.2], "size": [1.5, 0.8, 0.5], "color": "fur" }
            ],
            "expect_visible": { "front": ["brow_l"] }
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let rep = lint_model(&model, false);
        assert!(!rep.ok);
        let err = rep
            .errors
            .iter()
            .find(|e| e.code == "expected_part_occluded")
            .expect("expected expected_part_occluded error");
        assert!(err.message.contains("brow_l"));
        assert!(err.message.contains("hat_brim"));
    }

    #[test]
    fn test_visual_front_symmetry_score() {
        let src = r##"{
            "name": "sym",
            "palette": { "a": "#395c98", "b": "#e9c35b" },
            "parts": [
                { "name": "core", "from": [-2, 0, -2], "size": [4, 6, 4], "color": "a" },
                { "name": "arm_l", "from": [2, 2, -1], "size": [2, 3, 2], "color": "b", "mirror_x": "arm_r" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let val = inspect_model(&model, true);
        let sym = val["visual"]["front_symmetry_x"].as_f64().unwrap();
        assert!(sym >= 0.95, "expected front_symmetry_x >= 0.95, got {sym}");
    }
}
