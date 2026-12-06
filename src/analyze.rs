//! Spatial inspection (`inspect`) and structural/contact-graph linting (`lint`) for cubes + meshes.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::Serialize;
use serde_json::{json, Value};

use crate::math::Vec3;
use crate::model::{FaceDir, Model};
use crate::render::{analyze_visual, PartVisEntry, DIAG_VIEW_LABELS};

#[derive(Debug, Clone, Serialize)]
pub struct LintIssue {
    pub code: String,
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
    let hidden_parts: Vec<Value> = vis
        .parts
        .iter()
        .filter(|p| p.total_solo_px >= 4 && p.total_px == 0)
        .map(|p| {
            json!({
                "name": p.name,
                "occluder": p.overall_occluder,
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
pub fn lint_model(model: &Model, preset_pyxel: bool) -> LintReport {
    let mut errors: Vec<LintIssue> = Vec::new();
    let mut warnings: Vec<LintIssue> = Vec::new();

    // 1. Cyclic bone hierarchy check
    for (gi, g) in model.groups.iter().enumerate() {
        let mut cur = g.parent;
        let mut steps = 0usize;
        while let Some(p) = cur {
            if p == gi {
                errors.push(LintIssue {
                    code: "cyclic_bone".to_string(),
                    message: format!("group '{}' participates in a parent cycle", g.name),
                    hint: "break the cycle so every group's parent chain reaches root".to_string(),
                });
                break;
            }
            steps += 1;
            if steps > model.groups.len() {
                errors.push(LintIssue {
                    code: "cyclic_bone".to_string(),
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
            if ox > 1e-3 && oy > 1e-3 {
                warnings.push(LintIssue {
                    code: "uv_overlap".to_string(),
                    message: format!("UV overlap between {n1} and {n2} on texture {t1}"),
                    hint: "separate face UV rectangles to avoid shared texels".to_string(),
                });
                break;
            }
        }
    }

    // 3. Contact graph (floating parts) & heavy overlap across ALL cubes + meshes
    let boxes = compute_part_aabbs(model);
    if boxes.len() >= 2 {
        let eps = 0.25;
        let n = boxes.len();
        let mut adj = vec![Vec::new(); n];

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
                message: format!("model uses {pal_count} colors (Pyxel default palette is 16)"),
                hint: "run with --preset pyxel to quantize colors or reduce palette".to_string(),
            });
        }
        if tri_count > 1000 {
            warnings.push(LintIssue {
                code: "pyxel_high_triangles".to_string(),
                message: format!("model has {tri_count} triangles (recommended <= 1000 for Pyxel)"),
                hint: "lower 'seg'/'rings' on low-poly parts or merge static boxes".to_string(),
            });
        }
        if node_count > 64 {
            warnings.push(LintIssue {
                code: "pyxel_high_nodes".to_string(),
                message: format!("model has {node_count} nodes (recommended <= 64 for Pyxel)"),
                hint: "combine static parts into fewer nodes".to_string(),
            });
        }
        for tex in &model.textures {
            if tex.width > 256 || tex.height > 256 {
                warnings.push(LintIssue {
                    code: "pyxel_large_texture".to_string(),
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
    for p in &vis.parts {
        if p.total_solo_px >= 4 && p.total_px == 0 {
            let occ = p
                .overall_occluder
                .as_deref()
                .unwrap_or("another part");
            warnings.push(LintIssue {
                code: "hidden_part".to_string(),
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
                message: format!(
                    "adjacent parts '{}' ({}) and '{}' ({}) quantized to the same Pyxel color ({} border px, dist {:.1})",
                    pair.part_a, pa, pair.part_b, pb, pair.border_px, pair.color_dist
                ),
                hint: "pick distinct Pyxel palette hues/values so adjacent parts do not merge".to_string(),
            });
        } else if pair.color_dist < 45.0 {
            warnings.push(LintIssue {
                code: "low_contrast_adjacent".to_string(),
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
                    message: format!(
                        "expected visible part '{req}' has 0 visible pixels across all 6 views (occluded by '{occ}')"
                    ),
                    hint: format!("expose '{req}' outside '{occ}'"),
                });
            }
            Some(_) => {}
        }
    }

    LintReport {
        ok: errors.is_empty(),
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
