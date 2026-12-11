//! Unified AI declarative JSON parser supporting Box-UV cubes and 8 procedural low-poly primitives.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::codec::quantize_rgb_pyxel;
use crate::image_tex::{image_paint, ImageCtx};
use crate::geom::{
    finalize_mesh, gen_bevel_box, gen_capsule, gen_cylinder, gen_extrude, gen_lathe, gen_sphere,
    gen_strand,
    gen_torus, gen_tube, mirror_mesh_x, RawMesh, StrandCross,
};
use crate::model::{
    AnimChannel, AnimInterp, AnimLoop, AnimTrack, Animation, Cube, ExpectVisible, Face, FaceDir,
    Group, InputNote, Keyframe, MaterialSpec, MeshPart, Model,
};
use crate::pattern::{parse_pattern, render_pattern};
use crate::repeat::{plan_repeat, AiRepeat, RepeatXform};
use crate::uv_pack::{pack_and_render_atlas, FacePaint};

#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(default)]
struct AiModelInput {
    name: String,
    /// Who made the model; written to the GLB `asset.copyright`.
    author: Option<String>,
    /// License name such as "CC0-1.0"; written to the GLB `asset.copyright`.
    license: Option<String>,
    palette: HashMap<String, Value>,
    groups: Vec<AiGroup>,
    cubes: Vec<AiPart>,
    parts: Vec<AiPart>,
    animations: Vec<AiAnimation>,
    expect_visible: Option<Value>,
}

#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(default)]
struct AiGroup {
    name: String,
    parent: Option<String>,
    pivot: [f64; 3],
    rot: [f64; 3],
}

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
#[serde(default)]
struct AiPart {
    name: String,
    shape: Option<String>,
    group: Option<String>,
    pos: Option<[f64; 3]>,
    from: Option<[f64; 3]>,
    to: Option<[f64; 3]>,
    size: Option<[f64; 3]>,
    anchor: Option<AiAnchor>,
    pivot: Option<[f64; 3]>,
    rot: [f64; 3],
    scale: Option<[f64; 3]>,
    inflate: f64,
    color: Option<String>,
    material: Option<String>,
    smooth: Option<bool>,
    faces: HashMap<String, Value>,
    mirror_x: Option<String>,
    // Procedural shape parameters
    bevel: f64,
    bevel_seg: Option<u32>,
    r: Option<f64>,
    r_bottom: Option<f64>,
    r_top: Option<f64>,
    r_major: Option<f64>,
    r_minor: Option<f64>,
    h: Option<f64>,
    seg: Option<u32>,
    rings: Option<u32>,
    tube_seg: Option<u32>,
    profile: Option<Vec<[f64; 2]>>,
    points: Option<Vec<[f64; 3]>>,
    radii: Option<Vec<f64>>,
    caps: Option<bool>,
    // Strand primitive parameters
    w: Option<f64>,
    t: Option<f64>,
    widths: Option<Vec<f64>>,
    /// strand: one number or one per point; extrude (`open: true`): the plate thickness.
    thickness: Option<NumOrList>,
    twist: Option<Vec<f64>>,
    orient_center: Option<[f64; 3]>,
    cross: Option<String>,
    subdiv: Option<u32>,
    /// Copies of this part in a line / grid / circle / scatter.
    repeat: Option<AiRepeat>,
    /// Extrude: profile depth and direction.
    depth: Option<f64>,
    axis: Option<String>,
    /// Extrude: `open: true` reads `profile` as an open line and makes a bent plate
    /// `thickness` (or `t`) units thick along it (a hollow lid, a curved wall, a gutter).
    open: Option<bool>,
    /// Pattern texture for every face of a plain cube (faces can override).
    pattern: Option<Value>,
    /// Image file for every face of a plain cube (faces can override).
    image: Option<Value>,
}

/// A number or a list of numbers (`"thickness": 0.6` or `"thickness": [0.6, 0.4]`).
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(untagged)]
enum NumOrList {
    One(f64),
    Many(Vec<f64>),
}

impl NumOrList {
    fn first(&self) -> Option<f64> {
        match self {
            NumOrList::One(v) => Some(*v),
            NumOrList::Many(v) => v.first().copied(),
        }
    }
}

#[derive(Debug, Deserialize, Serialize, Default, Clone)]
#[serde(default)]
struct AiAnchor {
    above: Option<String>,
    below: Option<String>,
    front: Option<String>,
    north: Option<String>,
    back: Option<String>,
    south: Option<String>,
    left: Option<String>,
    east: Option<String>,
    right: Option<String>,
    west: Option<String>,
    gap: f64,
    offset: [f64; 3],
}

#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(default)]
struct AiAnimation {
    name: String,
    length: f64,
    #[serde(rename = "loop")]
    loop_mode: Option<String>,
    snapping: Option<f64>,
    interp: Option<String>,
    tracks: HashMap<String, AiTrack>,
}

#[derive(Debug, Deserialize, Serialize, Default)]
#[serde(default)]
struct AiTrack {
    pos: Option<Vec<(f64, [f64; 3])>>,
    rot: Option<Vec<(f64, [f64; 3])>>,
    scale: Option<Vec<(f64, [f64; 3])>>,
    interp: Option<String>,
}

struct PendingCube {
    name: String,
    group_name: Option<String>,
    from: [f64; 3],
    to: [f64; 3],
    origin: [f64; 3],
    rot: [f64; 3],
    inflate: f64,
    face_paints: [Option<FacePaint>; 6],
    palette_key: Option<String>,
    pbr: Option<MaterialSpec>,
}

struct PendingMesh {
    name: String,
    group_name: Option<String>,
    origin: [f64; 3],
    rot: [f64; 3],
    material: usize,
    smooth: bool,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    /// Patterned extrude: where each vertex lands in its pattern paint.
    paint_uv: Option<MeshPaintUv>,
}

/// Pattern paints of a patterned `extrude` (one for both end caps, one strip around the sides)
/// and, per vertex, which paint it uses and its spot there in units from the paint's top left.
#[derive(Clone)]
struct MeshPaintUv {
    paints: [FacePaint; 2],
    /// pixels per unit of the pattern
    res: f64,
    /// per vertex: (paint 0 = caps / 1 = sides, u units, v units)
    corners: Vec<(u8, f64, f64)>,
}

/// Parses an AI declarative JSON string into a `Model` (cubes + procedural meshes + atlas).
/// Parses with `image` paths relative to the current folder (used by tests).
#[cfg(test)]
pub fn parse_ai_json(json_str: &str, preset_pyxel: bool) -> Result<Model, String> {
    parse_ai_json_in(json_str, preset_pyxel, None)
}

/// Like `parse_ai_json`, with `image` paths looked up in `base_dir` (the JSON file's folder;
/// `None` = the current folder).
pub fn parse_ai_json_in(
    json_str: &str,
    preset_pyxel: bool,
    base_dir: Option<&Path>,
) -> Result<Model, String> {
    let mut raw: AiModelInput =
        serde_json::from_str(json_str).map_err(|e| format!("invalid input JSON: {e}"))?;
    let img_ctx = ImageCtx::new(base_dir);

    // 1. Parse palette entries (hex string or PBR object).
    let mut palette_mats: HashMap<String, MaterialSpec> = HashMap::new();
    for (k, v) in &raw.palette {
        palette_mats.insert(k.clone(), parse_palette_entry(k, v, preset_pyxel)?);
    }

    // 2. Validate & topologically sort explicit groups.
    let mut raw_groups: Vec<AiGroup> = Vec::with_capacity(raw.groups.len());
    let mut raw_group_idx: HashMap<String, usize> = HashMap::new();
    for g in raw.groups {
        if g.name.is_empty() {
            return Err("group name cannot be empty".to_string());
        }
        if raw_group_idx.contains_key(&g.name) {
            return Err(format!("duplicate group name '{}'", g.name));
        }
        raw_group_idx.insert(g.name.clone(), raw_groups.len());
        raw_groups.push(g);
    }

    for g in &raw_groups {
        if let Some(ref p) = g.parent {
            if !raw_group_idx.contains_key(p) {
                return Err(format!(
                    "group '{}' references unknown parent '{}' (define it in 'groups')",
                    g.name, p
                ));
            }
        }
    }

    let topo_order = topo_sort_groups(&raw_groups, &raw_group_idx)?;
    let mut groups: Vec<Group> = Vec::with_capacity(topo_order.len());
    let mut group_name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut group_mirror_map: HashMap<String, String> = HashMap::new();
    for ri in topo_order {
        let rg = &raw_groups[ri];
        let parent_idx = rg.parent.as_ref().map(|p| group_name_to_idx[p]);
        let idx = groups.len();
        groups.push(Group {
            name: rg.name.clone(),
            parent: parent_idx,
            origin: rg.pivot,
            rotation: rg.rot,
        });
        group_name_to_idx.insert(rg.name.clone(), idx);
    }

    // 3. Process `cubes` followed by `parts`.
    let mut input_notes: Vec<InputNote> = unknown_key_notes(json_str);
    let source_parts: Vec<AiPart> = std::mem::take(&mut raw.cubes)
        .into_iter()
        .chain(std::mem::take(&mut raw.parts))
        .collect();
    let expanded_parts = expand_repeats(source_parts, &mut input_notes)?;
    let all_parts: Vec<&AiPart> = expanded_parts.iter().collect();
    let mut resolved_bounds: HashMap<String, ([f64; 3], [f64; 3])> = HashMap::new();
    let mut total_procedural_tris: usize = 0;
    let mut pending_cubes: Vec<PendingCube> = Vec::new();
    let mut pending_meshes: Vec<PendingMesh> = Vec::new();
    let mut materials: Vec<MaterialSpec> = Vec::new();
    let mut mat_cache: HashMap<String, usize> = HashMap::new();
    let explicit_part_names: HashSet<&str> = all_parts.iter().map(|p| p.name.as_str()).collect();

    for rc in all_parts {
        if rc.name.is_empty() {
            return Err("part name cannot be empty".to_string());
        }
        check_mirror_x_direction(rc, &explicit_part_names)?;
        if let Some(ref gname) = rc.group {
            if !group_name_to_idx.contains_key(gname) {
                return Err(format!(
                    "part '{}' references unknown group '{}' (hint: add '{}' to 'groups')",
                    rc.name, gname, gname
                ));
            }
        }

        let shape = rc.shape.as_deref().unwrap_or("cube");
        let color_ref = rc.material.as_deref().or(rc.color.as_deref());
        let extrude_pattern = shape == "extrude" && rc.pattern.is_some();
        if (!rc.faces.is_empty() || (rc.pattern.is_some() && !extrude_pattern) || rc.image.is_some())
            && !(shape == "cube" && rc.bevel <= 1e-5)
        {
            let reason = if shape == "cube" {
                format!("bevel={}", rc.bevel)
            } else {
                format!("shape='{shape}'")
            };
            input_notes.push(InputNote {
                code: "faces_ignored".to_string(),
                message: format!(
                    "{} on '{}' {} ignored because {reason}; only plain cubes (bevel: 0) can be painted{}",
                    if !rc.faces.is_empty() {
                        "faces"
                    } else if rc.pattern.is_some() && !extrude_pattern {
                        "pattern"
                    } else {
                        "image"
                    },
                    rc.name,
                    if rc.faces.is_empty() { "is" } else { "are" },
                    if shape == "extrude" { " (an extrude takes only 'pattern')" } else { "" }
                ),
                hint: format!(
                    "set bevel: 0 on '{}', or paint a thin plain cube placed on its surface",
                    rc.name
                ),
            });
        }

        if shape == "cube" && rc.bevel <= 1e-5 {
            let (from, to) =
                resolve_cube_bounds(rc, &resolved_bounds).map_err(|e| add_mirror_hint(e, rc))?;
            resolved_bounds.insert(rc.name.clone(), (from, to));

            let origin = rc.pivot.unwrap_or([
                (from[0] + to[0]) * 0.5,
                (from[1] + to[1]) * 0.5,
                (from[2] + to[2]) * 0.5,
            ]);
            let part_spec = match color_ref {
                Some(c) => Some(resolve_material_spec(c, &palette_mats, preset_pyxel)?),
                None => None,
            };
            let default_color = part_spec.as_ref().map(|m| m.color).unwrap_or([204, 204, 204, 255]);
            let cube_pbr = part_spec.filter(|m| m.has_pbr());
            let face_paints =
                resolve_cube_faces(rc, from, to, default_color, &palette_mats, preset_pyxel, &img_ctx)?;
            paint_pbr_notes(rc, cube_pbr.as_ref(), &palette_mats, &mut input_notes);
            let cube_palette_key = color_ref
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            pending_cubes.push(PendingCube {
                name: rc.name.clone(),
                group_name: rc.group.clone(),
                from,
                to,
                origin,
                rot: rc.rot,
                inflate: rc.inflate,
                face_paints,
                palette_key: cube_palette_key.clone(),
                pbr: cube_pbr.clone(),
            });

            if let Some(ref mirror_name) = rc.mirror_x {
                let mirror_group_name = resolve_mirror_group(
                    rc.group.as_deref(),
                    mirror_name,
                    &mut groups,
                    &mut group_name_to_idx,
                    &mut group_mirror_map,
                );
                let m_from = [-to[0], from[1], from[2]];
                let m_to = [-from[0], to[1], to[2]];
                let m_origin = [-origin[0], origin[1], origin[2]];
                let m_rot = [rc.rot[0], -rc.rot[1], -rc.rot[2]];
                let m_paints = mirror_face_paints_x(&pending_cubes.last().unwrap().face_paints);
                let m_cube_name = if rc.group.as_deref() == mirror_group_name.as_deref() {
                    mirror_name.clone()
                } else {
                    format!("{mirror_name}_box")
                };
                resolved_bounds.insert(m_cube_name.clone(), (m_from, m_to));

                pending_cubes.push(PendingCube {
                    name: m_cube_name,
                    group_name: mirror_group_name,
                    from: m_from,
                    to: m_to,
                    origin: m_origin,
                    rot: m_rot,
                    inflate: rc.inflate,
                    face_paints: m_paints,
                    palette_key: cube_palette_key,
                    pbr: cube_pbr,
                });
            }
        } else {
            // Procedural low-poly shape (cylinder, cone, sphere, capsule, torus, lathe, tube, bevel cube)
            let mut raw_mesh =
                build_procedural_raw(shape, rc, &resolved_bounds).map_err(|e| add_mirror_hint(e, rc))?;
            if raw_mesh.tris.len() > MAX_PART_TRIANGLES {
                return Err(format!(
                    "part '{}' has {} triangles (max {MAX_PART_TRIANGLES}); lower 'seg'/'rings' or split the part",
                    rc.name,
                    raw_mesh.tris.len()
                ));
            }
            total_procedural_tris += raw_mesh.tris.len();
            if total_procedural_tris > MAX_MODEL_TRIANGLES {
                return Err(format!(
                    "model exceeds {MAX_MODEL_TRIANGLES} low-poly triangles at part '{}'; lower 'seg'/'rings' or remove parts",
                    rc.name
                ));
            }
            if let Some(sc) = rc.scale {
                if sc[0] <= 0.0 || sc[1] <= 0.0 || sc[2] <= 0.0 {
                    return Err(format!(
                        "part '{}' scale factors must be positive, got {sc:?}",
                        rc.name
                    ));
                }
                raw_mesh.scale_centered(sc);
            }
            let (mut bmin, mut bmax) = raw_mesh.bounds();

            if let Some(ref anc) = rc.anchor {
                let size = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
                let (target_min, _) = compute_anchored_bounds(&rc.name, anc, size, &resolved_bounds)?;
                let delta = [
                    target_min[0] - bmin[0],
                    target_min[1] - bmin[1],
                    target_min[2] - bmin[2],
                ];
                raw_mesh.translate(delta);
                let (nbmin, nbmax) = raw_mesh.bounds();
                bmin = nbmin;
                bmax = nbmax;
            }

            resolved_bounds.insert(rc.name.clone(), (bmin, bmax));
            let origin = rc.pivot.unwrap_or([
                (bmin[0] + bmax[0]) * 0.5,
                (bmin[1] + bmax[1]) * 0.5,
                (bmin[2] + bmax[2]) * 0.5,
            ]);
            let smooth = rc.smooth.unwrap_or_else(|| default_smooth_for_shape(shape));
            let mat_idx = get_or_insert_material(
                color_ref.unwrap_or("#cccccc"),
                &palette_mats,
                preset_pyxel,
                &mut materials,
                &mut mat_cache,
            )?;
            let (positions, normals, indices, paint_uv) = if extrude_pattern {
                let resolve = |c: &str| resolve_material_spec(c, &palette_mats, preset_pyxel).map(|m| m.color);
                let spec = parse_pattern(&rc.name, rc.pattern.as_ref().unwrap(), &resolve)?;
                let part_pbr = resolve_material_spec(color_ref.unwrap_or("#cccccc"), &palette_mats, preset_pyxel)?;
                paint_pbr_notes(rc, Some(&part_pbr).filter(|m| m.has_pbr()), &palette_mats, &mut input_notes);
                let axis = match rc.axis.as_deref() {
                    Some("x") => 'x',
                    Some("y") => 'y',
                    _ => 'z',
                };
                let (pos, nrm, idx, uv) = extrude_paint_layout(&rc.name, &raw_mesh, origin, smooth, axis, &spec)?;
                (pos, nrm, idx, Some(uv))
            } else {
                let (pos, nrm, idx) = finalize_mesh(&raw_mesh, origin, smooth);
                (pos, nrm, idx, None)
            };

            pending_meshes.push(PendingMesh {
                name: rc.name.clone(),
                group_name: rc.group.clone(),
                origin,
                rot: rc.rot,
                material: mat_idx,
                smooth,
                positions,
                normals,
                indices,
                paint_uv,
            });

            if let Some(ref mirror_name) = rc.mirror_x {
                let mirror_group_name = resolve_mirror_group(
                    rc.group.as_deref(),
                    mirror_name,
                    &mut groups,
                    &mut group_name_to_idx,
                    &mut group_mirror_map,
                );
                let m_origin = [-origin[0], origin[1], origin[2]];
                let m_rot = [rc.rot[0], -rc.rot[1], -rc.rot[2]];
                let last_m = pending_meshes.last().unwrap();
                let (m_pos, m_nrm, m_idx) =
                    mirror_mesh_x(&last_m.positions, &last_m.normals, &last_m.indices);
                let m_paint_uv = last_m.paint_uv.clone();
                let m_bmin = [-bmax[0], bmin[1], bmin[2]];
                let m_bmax = [-bmin[0], bmax[1], bmax[2]];
                let m_name = if rc.group.as_deref() == mirror_group_name.as_deref() {
                    mirror_name.clone()
                } else {
                    format!("{mirror_name}_mesh")
                };
                resolved_bounds.insert(m_name.clone(), (m_bmin, m_bmax));

                pending_meshes.push(PendingMesh {
                    name: m_name,
                    group_name: mirror_group_name,
                    origin: m_origin,
                    rot: m_rot,
                    material: mat_idx,
                    smooth,
                    positions: m_pos,
                    normals: m_nrm,
                    indices: m_idx,
                    paint_uv: m_paint_uv,
                });
            }
        }
    }

    // 4. Auto Box UV packing for textured cubes (if any cubes exist).
    let mut textures = Vec::new();
    let mut cubes: Vec<Cube> = Vec::with_capacity(pending_cubes.len());
    let mut resolution = [16u32, 16u32];

    let has_mesh_paints = pending_meshes.iter().any(|m| m.paint_uv.is_some());
    let mut mesh_paint_rects: Vec<Option<[crate::uv_pack::PackedRect; 2]>> = vec![None; pending_meshes.len()];
    let mut atlas_size = (1.0f64, 1.0f64);
    if !pending_cubes.is_empty() || has_mesh_paints {
        let mut flat_paints: Vec<FacePaint> = Vec::new();
        let mut paint_map: Vec<[Option<usize>; 6]> = Vec::with_capacity(pending_cubes.len());
        for pc in &pending_cubes {
            let mut indices = [None; 6];
            for fi in 0..6 {
                if let Some(ref fp) = pc.face_paints[fi] {
                    indices[fi] = Some(flat_paints.len());
                    flat_paints.push(fp.clone());
                }
            }
            paint_map.push(indices);
        }

        let mut mesh_paint_idx: Vec<Option<usize>> = Vec::with_capacity(pending_meshes.len());
        for pm in &pending_meshes {
            match pm.paint_uv {
                Some(ref uv) => {
                    mesh_paint_idx.push(Some(flat_paints.len()));
                    flat_paints.push(uv.paints[0].clone());
                    flat_paints.push(uv.paints[1].clone());
                }
                None => mesh_paint_idx.push(None),
            }
        }

        let (atlas_tex, packed_rects) = pack_and_render_atlas(&flat_paints, preset_pyxel)?;
        resolution = [atlas_tex.width, atlas_tex.height];
        atlas_size = (atlas_tex.uv_width, atlas_tex.uv_height);
        textures.push(atlas_tex);
        for (mi, pi) in mesh_paint_idx.into_iter().enumerate() {
            if let Some(pi) = pi {
                mesh_paint_rects[mi] = Some([packed_rects[pi], packed_rects[pi + 1]]);
            }
        }

        for (ci, pc) in pending_cubes.into_iter().enumerate() {
            let mut faces: [Option<Face>; 6] = [None; 6];
            for fi in 0..6 {
                if let Some(pidx) = paint_map[ci][fi] {
                    let r = packed_rects[pidx];
                    faces[fi] = Some(Face {
                        uv: [
                            r.x as f64,
                            r.y as f64,
                            (r.x + r.w) as f64,
                            (r.y + r.h) as f64,
                        ],
                        texture: 0,
                        rotation: 0,
                    });
                }
            }
            let parent_group = pc.group_name.as_ref().map(|g| group_name_to_idx[g]);
            cubes.push(Cube {
                name: pc.name,
                parent_group,
                from: pc.from,
                to: pc.to,
                origin: pc.origin,
                rotation: pc.rot,
                inflate: pc.inflate,
                faces,
                palette_key: pc.palette_key,
                pbr: pc.pbr,
            });
        }
    }

    let meshes: Vec<MeshPart> = pending_meshes
        .into_iter()
        .enumerate()
        .map(|(mi, pm)| {
            let (uvs, texture) = match (&pm.paint_uv, mesh_paint_rects[mi]) {
                (Some(puv), Some(rects)) => {
                    let uvs = puv
                        .corners
                        .iter()
                        .map(|&(which, u, v)| {
                            let (r, p) = (rects[which as usize], &puv.paints[which as usize]);
                            let sx = r.w as f64 / p.width.max(1) as f64;
                            let sy = r.h as f64 / p.height.max(1) as f64;
                            [
                                ((r.x as f64 + u * puv.res * sx) / atlas_size.0) as f32,
                                ((r.y as f64 + v * puv.res * sy) / atlas_size.1) as f32,
                            ]
                        })
                        .collect();
                    (Some(uvs), Some(0usize))
                }
                _ => (None, None),
            };
            MeshPart {
                name: pm.name,
                parent_group: pm.group_name.as_ref().map(|g| group_name_to_idx[g]),
                origin: pm.origin,
                rotation: pm.rot,
                material: pm.material,
                smooth: pm.smooth,
                positions: pm.positions,
                normals: pm.normals,
                indices: pm.indices,
                uvs,
                texture,
            }
        })
        .collect();

    // 5. Resolve animations.
    let mut animations: Vec<Animation> = Vec::with_capacity(raw.animations.len());
    for ra in &raw.animations {
        let loop_mode = match ra.loop_mode.as_deref() {
            Some("loop") => AnimLoop::Loop,
            Some("hold") => AnimLoop::Hold,
            _ => AnimLoop::Once,
        };
        let snapping = ra
            .snapping
            .filter(|s| s.is_finite() && *s >= 1.0)
            .unwrap_or(24.0);
        let default_interp = parse_interp(ra.interp.as_deref());

        let mut tracks: Vec<AnimTrack> = Vec::new();
        let mut track_names: Vec<&String> = ra.tracks.keys().collect();
        track_names.sort();

        for gname in track_names {
            let &g_idx = group_name_to_idx.get(gname).ok_or_else(|| {
                let mut avail: Vec<&str> = group_name_to_idx.keys().map(|s| s.as_str()).collect();
                avail.sort();
                format!(
                    "animation '{}' references unknown group '{}' (available: {})",
                    ra.name,
                    gname,
                    avail.join(", ")
                )
            })?;
            let tr = &ra.tracks[gname];
            let interp = tr
                .interp
                .as_deref()
                .map(|s| parse_interp(Some(s)))
                .unwrap_or(default_interp);

            if let Some(ref pts) = tr.pos {
                tracks.push(build_track(g_idx, AnimChannel::Position, pts, interp));
            }
            if let Some(ref pts) = tr.rot {
                tracks.push(build_track(g_idx, AnimChannel::Rotation, pts, interp));
            }
            if let Some(ref pts) = tr.scale {
                tracks.push(build_track(g_idx, AnimChannel::Scale, pts, interp));
            }
        }

        animations.push(Animation {
            name: if ra.name.is_empty() {
                "anim".to_string()
            } else {
                ra.name.clone()
            },
            loop_mode,
            length: ra.length.max(0.0),
            snapping,
            tracks,
        });
    }

    let expect_visible = parse_expect_visible(raw.expect_visible.as_ref())?;

    Ok(Model {
        name: if raw.name.is_empty() {
            "model".to_string()
        } else {
            raw.name
        },
        resolution,
        groups,
        cubes,
        meshes,
        materials,
        textures,
        animations,
        expect_visible,
        input_notes,
        author: clean_meta(raw.author),
        license: clean_meta(raw.license),
    })
}

/// Trims an `author`/`license` value; empty strings count as not given.
fn clean_meta(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Keys of a serde struct, taken from its serialized default value.
fn struct_keys<T: Serialize + Default>() -> HashSet<String> {
    match serde_json::to_value(T::default()) {
        Ok(Value::Object(m)) => m.keys().cloned().collect(),
        _ => HashSet::new(),
    }
}

/// `unknown_key` notes for keys hakobench does not read (they would otherwise be ignored silently).
/// Keys starting with `_` or `$` are treated as comments.
fn unknown_key_notes(json_str: &str) -> Vec<InputNote> {
    let Ok(Value::Object(root)) = serde_json::from_str::<Value>(json_str) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    let set = |keys: &[&str]| -> HashSet<String> { keys.iter().map(|k| k.to_string()).collect() };
    let top = struct_keys::<AiModelInput>();
    let group_keys = struct_keys::<AiGroup>();
    let part_keys = struct_keys::<AiPart>();
    let anchor_keys = struct_keys::<AiAnchor>();
    let anim_keys = struct_keys::<AiAnimation>();
    let track_keys = struct_keys::<AiTrack>();
    let face_keys = set(&["fill", "grid", "legend", "dots", "hide", "pattern", "image"]);
    let palette_keys = set(&["color", "metallic", "roughness", "emissive", "emissive_strength"]);
    let expect_keys = set(&["front", "any"]);

    let mut check = |obj: &serde_json::Map<String, Value>, known: &HashSet<String>, place: &str| {
        for key in obj.keys() {
            if key.starts_with('_') || key.starts_with('$') || known.contains(key) {
                continue;
            }
            let hint = if key == "units_per_meter" || key == "scale_units" || key == "unit" || key == "units" {
                "hakobench always uses 16 units = 1 m and writes the GLB in meters; there is no scale key, so remove it".to_string()
            } else {
                let mut k: Vec<&String> = known.iter().collect();
                k.sort();
                let list: Vec<&str> = k.iter().map(|s| s.as_str()).collect();
                format!(
                    "check the spelling (known keys here: {}); start a key with '_' to keep it as a comment",
                    list.join(", ")
                )
            };
            notes.push(InputNote {
                code: "unknown_key".to_string(),
                message: format!("unknown key '{key}' {place} is ignored"),
                hint,
            });
        }
    };

    check(&root, &top, "at the top level");
    if let Some(Value::Object(pal)) = root.get("palette") {
        for (name, v) in pal {
            if let Value::Object(o) = v {
                check(o, &palette_keys, &format!("in palette '{name}'"));
            }
        }
    }
    if let Some(Value::Object(ev)) = root.get("expect_visible") {
        check(ev, &expect_keys, "in 'expect_visible'");
    }
    if let Some(Value::Array(gs)) = root.get("groups") {
        for (i, g) in gs.iter().enumerate() {
            if let Value::Object(o) = g {
                let name = o.get("name").and_then(|n| n.as_str()).unwrap_or("");
                check(o, &group_keys, &format!("in group '{name}' (groups[{i}])"));
            }
        }
    }
    for list in ["cubes", "parts"] {
        let Some(Value::Array(ps)) = root.get(list) else {
            continue;
        };
        for (i, p) in ps.iter().enumerate() {
            let Value::Object(o) = p else {
                continue;
            };
            let name = o.get("name").and_then(|n| n.as_str()).unwrap_or("");
            check(o, &part_keys, &format!("in part '{name}' ({list}[{i}])"));
            if let Some(Value::Object(a)) = o.get("anchor") {
                check(a, &anchor_keys, &format!("in the anchor of part '{name}'"));
            }
            if let Some(Value::Object(fs)) = o.get("faces") {
                for (fname, fv) in fs {
                    if let Value::Object(fo) = fv {
                        check(fo, &face_keys, &format!("in face '{fname}' of part '{name}'"));
                    }
                }
            }
        }
    }
    if let Some(Value::Array(anims)) = root.get("animations") {
        for (i, a) in anims.iter().enumerate() {
            let Value::Object(o) = a else {
                continue;
            };
            let name = o.get("name").and_then(|n| n.as_str()).unwrap_or("");
            check(o, &anim_keys, &format!("in animation '{name}' (animations[{i}])"));
            if let Some(Value::Object(tr)) = o.get("tracks") {
                for (g, tv) in tr {
                    if let Value::Object(to) = tv {
                        check(to, &track_keys, &format!("in track '{g}' of animation '{name}'"));
                    }
                }
            }
        }
    }
    notes
}

fn parse_expect_visible(val: Option<&Value>) -> Result<ExpectVisible, String> {
    let Some(v) = val else {
        return Ok(ExpectVisible::default());
    };
    let mut out = ExpectVisible::default();
    match v {
        Value::Array(arr) => {
            out.front = parse_string_array(arr, "expect_visible")?;
        }
        Value::Object(map) => {
            for (k, fv) in map {
                match k.as_str() {
                    "front" => {
                        let arr = fv
                            .as_array()
                            .ok_or_else(|| "'expect_visible.front' must be an array".to_string())?;
                        out.front = parse_string_array(arr, "expect_visible.front")?;
                    }
                    "any" => {
                        let arr = fv
                            .as_array()
                            .ok_or_else(|| "'expect_visible.any' must be an array".to_string())?;
                        out.any = parse_string_array(arr, "expect_visible.any")?;
                    }
                    other => {
                        return Err(format!(
                            "unknown key '{other}' in 'expect_visible' (expected 'front' or 'any')"
                        ));
                    }
                }
            }
        }
        _ => {
            return Err(
                "'expect_visible' must be an array or { \"front\": [...], \"any\": [...] }"
                    .to_string(),
            );
        }
    }
    Ok(out)
}

fn parse_string_array(arr: &[Value], field: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("'{field}[{idx}]' must be a non-empty string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

/// Outline of a bent plate: the open line `line` plus the same line moved `t` units to the
/// inside (toward the line that would close it from the last point back to the first; a
/// straight line moves to its left). Corners get mitred joints.
#[allow(clippy::needless_range_loop)]
fn open_plate_outline(line: &[[f64; 2]], t: f64) -> Result<Vec<[f64; 2]>, String> {
    if !(t.is_finite() && t > 0.0) {
        return Err("'thickness' must be a positive number".to_string());
    }
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(line.len());
    for &p in line {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err("profile has a non-finite number".to_string());
        }
        if pts.last().is_some_and(|q: &[f64; 2]| (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9) {
            continue;
        }
        pts.push(p);
    }
    if pts.len() < 2 {
        return Err("an open profile needs at least 2 different points".to_string());
    }
    let n = pts.len();
    // Which side is "inside": sign of the area of the line closed back to its start.
    let area2: f64 = (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let side = if area2 < -1e-9 { -1.0 } else { 1.0 };
    let seg_normal = |i: usize| -> [f64; 2] {
        let (a, b) = (pts[i], pts[i + 1]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = (dx * dx + dy * dy).sqrt();
        [-dy / l * side, dx / l * side]
    };
    // An end slides along the line joining the two ends (so a lid's rim stays flat on the
    // box), as far as needed to keep the plate `t` thick; a straight plate just moves sideways.
    let end_offset = |end: usize, other: usize, seg: usize| -> [f64; 2] {
        let nn = seg_normal(seg);
        let (cx, cy) = (pts[other][0] - pts[end][0], pts[other][1] - pts[end][1]);
        let cl = (cx * cx + cy * cy).sqrt();
        if cl > 1e-9 {
            let (cx, cy) = (cx / cl, cy / cl);
            let along = cx * nn[0] + cy * nn[1]; // how much the chord points inward
            if along > 0.25 {
                let sdist = t / along;
                return [cx * sdist, cy * sdist];
            }
        }
        [nn[0] * t, nn[1] * t]
    };
    let mut inner = Vec::with_capacity(n);
    for i in 0..n {
        let off = if i == 0 {
            end_offset(0, n - 1, 0)
        } else if i == n - 1 {
            end_offset(n - 1, 0, n - 2)
        } else {
            let (n1, n2) = (seg_normal(i - 1), seg_normal(i));
            let (bx, by) = (n1[0] + n2[0], n1[1] + n2[1]);
            let bl = (bx * bx + by * by).sqrt();
            if bl < 1e-9 {
                return Err(format!("the line turns back on itself at point {i}"));
            }
            let (bx, by) = (bx / bl, by / bl);
            let cos_half = bx * n1[0] + by * n1[1];
            if cos_half < 0.25 {
                return Err(format!("the corner at point {i} is too sharp for a plate; round it with more points"));
            }
            [bx * t / cos_half, by * t / cos_half]
        };
        inner.push([pts[i][0] + off[0], pts[i][1] + off[1]]);
    }
    // A thickness bigger than the curve allows flips inner segments backwards.
    for i in 0..n - 1 {
        let (o0, o1, i0, i1) = (pts[i], pts[i + 1], inner[i], inner[i + 1]);
        let dot = (o1[0] - o0[0]) * (i1[0] - i0[0]) + (o1[1] - o0[1]) * (i1[1] - i0[1]);
        if dot <= 0.0 {
            return Err(format!(
                "thickness {t} is too big for this line (the inner side turns back near points {i}-{}); use a smaller thickness or a gentler curve",
                i + 1
            ));
        }
    }
    let mut outline = pts;
    outline.extend(inner.into_iter().rev());
    Ok(outline)
}

/// Palette keys a part paints with (face fills, dots, grid legends, pattern colors).
fn paint_color_keys(rc: &AiPart) -> Vec<String> {
    fn pattern_keys(v: &Value, out: &mut Vec<String>) {
        if let Some(cs) = v.get("colors").and_then(|c| c.as_array()) {
            out.extend(cs.iter().filter_map(|c| c.as_str()).map(|c| c.trim().to_string()));
        }
    }
    let mut out = Vec::new();
    if let Some(ref p) = rc.pattern {
        pattern_keys(p, &mut out);
    }
    for v in rc.faces.values() {
        match v {
            Value::String(k) => out.push(k.trim().to_string()),
            Value::Object(o) => {
                if let Some(f) = o.get("fill").and_then(|f| f.as_str()) {
                    out.push(f.trim().to_string());
                }
                if let Some(ds) = o.get("dots").and_then(|d| d.as_array()) {
                    for d in ds {
                        if let Some(k) = d.get(2).and_then(|k| k.as_str()) {
                            out.push(k.trim().to_string());
                        }
                    }
                }
                if let Some(lg) = o.get("legend").and_then(|l| l.as_object()) {
                    out.extend(lg.values().filter_map(|k| k.as_str()).map(|k| k.trim().to_string()));
                }
                if let Some(p) = o.get("pattern") {
                    pattern_keys(p, &mut out);
                }
            }
            _ => {}
        }
    }
    out.sort();
    out.dedup();
    out
}

/// True when painting with `paint` instead of making it its own part would visibly lose
/// something: a clearly more metallic color (0.3 or more above the part) or a glow the part does not
/// have. Small roughness/metallic differences (skin vs shaded skin) are not worth a warning.
fn paint_loses_pbr(paint: &MaterialSpec, part: Option<&MaterialSpec>) -> bool {
    let part_metallic = part.map(|p| p.metallic).unwrap_or(0.0);
    let glows = |m: &MaterialSpec| m.emissive_strength > 0.0 && m.emissive != [0, 0, 0];
    let metal_lost = paint.metallic - part_metallic >= 0.3;
    let glow_lost = glows(paint)
        && !part.is_some_and(|p| {
            glows(p) && p.emissive == paint.emissive && (p.emissive_strength - paint.emissive_strength).abs() < 1e-4
        });
    metal_lost || glow_lost
}

/// Warns `paint_pbr_lost` when a painted bit (dots, grid, pattern) uses a palette color whose
/// metallic / roughness / glow differs from the part color: the texture keeps only its color.
fn paint_pbr_notes(
    rc: &AiPart,
    part_pbr: Option<&MaterialSpec>,
    palette: &HashMap<String, MaterialSpec>,
    notes: &mut Vec<InputNote>,
) {
    let lost: Vec<String> = paint_color_keys(rc)
        .into_iter()
        .filter(|k| {
            palette.get(k).is_some_and(|m| paint_loses_pbr(m, part_pbr))
        })
        .collect();
    if lost.is_empty() {
        return;
    }
    notes.push(InputNote {
        code: "paint_pbr_lost".to_string(),
        message: format!(
            "'{}' paints with {} but a painted texture keeps only the color: metal and glow come from the part color ({})",
            rc.name,
            lost.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "),
            rc.material.as_deref().or(rc.color.as_deref()).unwrap_or("none")
        ),
        hint: format!(
            "make the metal or glowing bit its own part with color '{}' (for example a thin plain cube on the surface)",
            lost[0]
        ),
    });
}

/// Lays a pattern on a patterned `extrude`: both end caps share one paint (the outline's
/// bounding box), and the sides share one strip that runs around the outline, so the pattern
/// continues from side to side. Rows follow the extrude direction for axis x/z (roof tiles,
/// lid planks) and go around the walls for axis y (bricks on a floor-plan wall).
/// Returns flat-shaded vertices (or the smooth normals when `smooth`), indices and paint UVs.
#[allow(clippy::type_complexity)]
fn extrude_paint_layout(
    owner: &str,
    raw: &RawMesh,
    origin: [f64; 3],
    smooth: bool,
    axis: char,
    spec: &crate::pattern::PatternSpec,
) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>, MeshPaintUv), String> {
    // gen_extrude: verts = ring at t=0 (n) + ring at t=depth (n); tris = cap pairs, then 2 per side.
    let n = raw.verts.len() / 2;
    let side_start = raw.tris.len().saturating_sub(2 * n);
    let (ai, pa, pb) = match axis {
        'x' => (0usize, 2usize, 1usize),
        'y' => (1, 0, 2),
        _ => (2, 0, 1),
    };
    let ab = |v: &[f64; 3]| (v[pa], v[pb]);
    let (mut amin, mut amax, mut bmin, mut bmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    let (mut tmin, mut tmax) = (f64::MAX, f64::MIN);
    for v in &raw.verts {
        let (a, b) = ab(v);
        amin = amin.min(a);
        amax = amax.max(a);
        bmin = bmin.min(b);
        bmax = bmax.max(b);
        tmin = tmin.min(v[ai]);
        tmax = tmax.max(v[ai]);
    }
    // Arc length around the outline (ring 0), per ring vertex.
    let mut s_at = vec![0.0f64; n + 1];
    for i in 0..n {
        let (p, q) = (raw.verts[i], raw.verts[(i + 1) % n]);
        let (pa_, pb_) = ab(&p);
        let (qa, qb) = ab(&q);
        s_at[i + 1] = s_at[i] + ((qa - pa_).powi(2) + (qb - pb_).powi(2)).sqrt();
    }
    let perim = s_at[n];
    let depth = tmax - tmin;
    let units = |x: f64| x.ceil().max(1.0) as u32;
    let cap = render_pattern(owner, spec, units(amax - amin), units(bmax - bmin), 11)?;
    let strip = if axis == 'y' {
        render_pattern(owner, spec, units(perim), units(depth), 12)?
    } else {
        render_pattern(owner, spec, units(depth), units(perim), 12)?
    };

    let (flat_pos, flat_nrm, _) = finalize_mesh(raw, origin, false);
    let smooth_nrm = if smooth { Some(finalize_mesh(raw, origin, true).1) } else { None };
    let mut nrm = Vec::with_capacity(flat_nrm.len());
    let mut corners = Vec::with_capacity(flat_pos.len());
    for (k, tri) in raw.tris.iter().enumerate() {
        let side = if k >= side_start { Some((k - side_start) / 2) } else { None };
        for (c, &vi) in tri.iter().enumerate() {
            let v = raw.verts[vi as usize];
            nrm.push(match smooth_nrm {
                Some(ref sn) => sn[vi as usize],
                None => flat_nrm[k * 3 + c],
            });
            match side {
                None => {
                    let (a, b) = ab(&v);
                    let vv = if axis == 'y' { b - bmin } else { bmax - b };
                    corners.push((0u8, a - amin, vv));
                }
                Some(i) => {
                    let ring = vi as usize % n;
                    let s = if ring == i { s_at[i] } else { s_at[i + 1] };
                    let t = v[ai];
                    if axis == 'y' {
                        corners.push((1u8, s, tmax - t));
                    } else {
                        corners.push((1u8, t - tmin, s));
                    }
                }
            }
        }
    }
    let idx: Vec<u32> = (0..flat_pos.len() as u32).collect();
    Ok((
        flat_pos,
        nrm,
        idx,
        MeshPaintUv {
            paints: [cap, strip],
            res: spec.res as f64,
            corners,
        },
    ))
}

fn default_smooth_for_shape(shape: &str) -> bool {
    matches!(shape, "sphere" | "capsule" | "torus" | "tube" | "strand" | "cube")
}

/// Upper limits for resolution fields. A typo such as `"seg": 200000` would otherwise
/// try to allocate gigabytes of memory before any error could be reported.
const MAX_SEG: u32 = 256;
const MAX_RINGS: u32 = 128;
const MAX_TUBE_SEG: u32 = 128;
const MAX_PART_TRIANGLES: usize = 200_000;
const MAX_MODEL_TRIANGLES: usize = 1_000_000;

fn check_resolution(rc: &AiPart) -> Result<(), String> {
    for (field, value, max) in [
        ("seg", rc.seg, MAX_SEG),
        ("rings", rc.rings, MAX_RINGS),
        ("tube_seg", rc.tube_seg, MAX_TUBE_SEG),
    ] {
        if let Some(v) = value {
            if v > max {
                return Err(format!("part '{}' {field} = {v} is too large (max {max})", rc.name));
            }
        }
    }
    Ok(())
}

fn build_procedural_raw(
    shape: &str,
    rc: &AiPart,
    resolved: &HashMap<String, ([f64; 3], [f64; 3])>,
) -> Result<RawMesh, String> {
    check_resolution(rc)?;
    match shape {
        "cube" => {
            let (from, to) = resolve_cube_bounds(rc, resolved)?;
            Ok(gen_bevel_box(from, to, rc.bevel, rc.bevel_seg.unwrap_or(2)))
        }
        "cylinder" | "cone" => {
            let h = rc
                .h
                .or_else(|| rc.size.map(|s| s[1]))
                .ok_or_else(|| format!("part '{}' ({shape}) requires 'h' or 'size'", rc.name))?;
            let rb = rc
                .r_bottom
                .or(rc.r)
                .or_else(|| rc.size.map(|s| s[0] * 0.5))
                .ok_or_else(|| format!("part '{}' ({shape}) requires 'r' or 'r_bottom'", rc.name))?;
            let rt = if shape == "cone" {
                rc.r_top.unwrap_or(0.0)
            } else {
                rc.r_top.unwrap_or(rb)
            };
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            let seg = rc.seg.unwrap_or(if shape == "cone" { 10 } else { 12 });
            Ok(gen_cylinder(pos, rb, rt, h, seg))
        }
        "sphere" => {
            let radii = if let Some(sz) = rc.size {
                [sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5]
            } else if let Some(r) = rc.r {
                [r, r, r]
            } else {
                return Err(format!("part '{}' (sphere) requires 'r' or 'size'", rc.name));
            };
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            Ok(gen_sphere(
                pos,
                radii,
                rc.seg.unwrap_or(12),
                rc.rings.unwrap_or(8),
            ))
        }
        "capsule" => {
            let r = rc
                .r
                .or_else(|| rc.size.map(|s| s[0] * 0.5))
                .ok_or_else(|| format!("part '{}' (capsule) requires 'r' or 'size'", rc.name))?;
            let h = rc
                .h
                .or_else(|| rc.size.map(|s| s[1]))
                .ok_or_else(|| format!("part '{}' (capsule) requires 'h' or 'size'", rc.name))?;
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            Ok(gen_capsule(
                pos,
                r,
                h,
                rc.seg.unwrap_or(12),
                rc.rings.unwrap_or(5),
            ))
        }
        "torus" => {
            let rm = rc
                .r_major
                .ok_or_else(|| format!("part '{}' (torus) requires 'r_major'", rc.name))?;
            let rn = rc
                .r_minor
                .ok_or_else(|| format!("part '{}' (torus) requires 'r_minor'", rc.name))?;
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            Ok(gen_torus(
                pos,
                rm,
                rn,
                rc.seg.unwrap_or(16),
                rc.tube_seg.unwrap_or(8),
            ))
        }
        "lathe" => {
            let profile = rc
                .profile
                .as_deref()
                .ok_or_else(|| format!("part '{}' (lathe) requires 'profile'", rc.name))?;
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            Ok(gen_lathe(pos, profile, rc.seg.unwrap_or(12)))
        }
        "extrude" => {
            let profile = rc
                .profile
                .as_deref()
                .ok_or_else(|| format!("part '{}' (extrude) requires 'profile': [[a,b],...]", rc.name))?;
            let depth = rc
                .depth
                .ok_or_else(|| format!("part '{}' (extrude) requires 'depth'", rc.name))?;
            let axis = match rc.axis.as_deref() {
                None | Some("z") => 'z',
                Some("x") => 'x',
                Some("y") => 'y',
                Some(other) => {
                    return Err(format!(
                        "part '{}' has unknown axis '{other}' (expected x|y|z)",
                        rc.name
                    ))
                }
            };
            let pos = rc.pos.unwrap_or([0.0, 0.0, 0.0]);
            if rc.open == Some(true) {
                let t = rc.thickness.as_ref().and_then(|v| v.first()).or(rc.t).ok_or_else(|| {
                    format!("part '{}' (extrude) has open: true and needs 'thickness' (plate thickness in units)", rc.name)
                })?;
                let outline = open_plate_outline(profile, t).map_err(|e| format!("part '{}' (extrude): {e}", rc.name))?;
                return gen_extrude(pos, &outline, depth, axis).map_err(|e| {
                    if e.contains("cross") {
                        format!(
                            "part '{}' (extrude): thickness {t} is too big for this line (the inner side crosses itself); use a smaller thickness or a gentler curve",
                            rc.name
                        )
                    } else {
                        format!("part '{}' (extrude): {e}", rc.name)
                    }
                });
            }
            if rc.thickness.is_some() || rc.t.is_some() {
                return Err(format!(
                    "part '{}' (extrude) has 'thickness' but no \"open\": true; thickness makes a plate along an open line",
                    rc.name
                ));
            }
            gen_extrude(pos, profile, depth, axis).map_err(|e| format!("part '{}' (extrude): {e}", rc.name))
        }
        "tube" => {
            let points = rc
                .points
                .as_deref()
                .ok_or_else(|| format!("part '{}' (tube) requires 'points'", rc.name))?;
            let radii: Vec<f64> = if let Some(ref rs) = rc.radii {
                rs.clone()
            } else if let Some(r) = rc.r {
                vec![r; points.len()]
            } else {
                return Err(format!("part '{}' (tube) requires 'r' or 'radii'", rc.name));
            };
            let mut raw = gen_tube(points, &radii, rc.seg.unwrap_or(8), rc.caps.unwrap_or(true));
            if let Some(pos) = rc.pos {
                raw.translate(pos);
            }
            Ok(raw)
        }
        "strand" => {
            let points = rc
                .points
                .as_deref()
                .ok_or_else(|| format!("part '{}' (strand) requires 'points'", rc.name))?;
            if points.len() < 2 {
                return Err(format!("part '{}' (strand) requires at least 2 points", rc.name));
            }
            let widths: Vec<f64> = if let Some(ref ws) = rc.widths {
                ws.clone()
            } else if let Some(w) = rc.w {
                vec![w; points.len()]
            } else if let Some(ref rs) = rc.radii {
                rs.iter().map(|r| r * 2.0).collect()
            } else {
                return Err(format!("part '{}' (strand) requires 'widths' or 'w'", rc.name));
            };
            let thickness: Vec<f64> = if let Some(ref ts) = rc.thickness {
                match ts {
                    NumOrList::One(t) => vec![*t; points.len()],
                    NumOrList::Many(v) => v.clone(),
                }
            } else if let Some(t) = rc.t {
                vec![t; points.len()]
            } else {
                widths.iter().map(|w| w * 0.42).collect()
            };
            let twists = rc.twist.as_deref().unwrap_or(&[]);
            let cross = match rc.cross.as_deref() {
                None | Some("crescent") => StrandCross::Crescent,
                Some("diamond") => StrandCross::Diamond,
                Some(other) => {
                    return Err(format!(
                        "part '{}' has unknown cross '{other}' (expected crescent|diamond)",
                        rc.name
                    ))
                }
            };
            let mut raw = gen_strand(
                points,
                &widths,
                &thickness,
                twists,
                rc.orient_center,
                cross,
                rc.subdiv.unwrap_or(2),
                rc.caps.unwrap_or(true),
            );
            if let Some(pos) = rc.pos {
                raw.translate(pos);
            }
            Ok(raw)
        }
        other => Err(format!(
            "part '{}' has unknown shape '{other}' (expected cube/cylinder/cone/sphere/capsule/torus/lathe/extrude/tube/strand)",
            rc.name
        )),
    }
}

/// Replaces every part that has `repeat` by its copies: the first keeps the name, the
/// others are `name_2`, `name_3`, ... (`mirror_x` names get the same suffix).
fn expand_repeats(parts: Vec<AiPart>, notes: &mut Vec<InputNote>) -> Result<Vec<AiPart>, String> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Some(rep) = part.repeat.clone() else {
            out.push(part);
            continue;
        };
        if part.anchor.is_some() {
            return Err(format!(
                "part '{}' uses both 'repeat' and 'anchor'; place it with 'from'/'pos'/'points' to repeat it",
                part.name
            ));
        }
        let plan = plan_repeat(&part.name, &rep)?;
        let pivot = match part.pivot {
            Some(pv) => pv,
            None => default_pivot(&part)?,
        };
        if let Some(msg) = plan.short_note {
            notes.push(InputNote {
                code: "repeat_short".to_string(),
                message: msg,
                hint: format!("make 'area' bigger or 'min_gap' smaller on '{}'", part.name),
            });
        }
        for (k, xf) in plan.xforms.iter().enumerate() {
            let mut copy = transform_part(&part, xf, pivot);
            copy.repeat = None;
            if k > 0 {
                copy.name = format!("{}_{}", part.name, k + 1);
                if let Some(ref m) = part.mirror_x {
                    copy.mirror_x = Some(format!("{}_{}", m, k + 1));
                }
            }
            out.push(copy);
        }
    }
    Ok(out)
}

/// The point a part turns around when it has no `pivot`: the box center for cubes, the
/// bounds center of the generated mesh for other shapes (same rule as the main parser).
fn default_pivot(part: &AiPart) -> Result<[f64; 3], String> {
    let shape = part.shape.as_deref().unwrap_or("cube");
    if shape == "cube" {
        let (from, to) = resolve_cube_bounds(part, &HashMap::new())?;
        return Ok([
            (from[0] + to[0]) * 0.5,
            (from[1] + to[1]) * 0.5,
            (from[2] + to[2]) * 0.5,
        ]);
    }
    let mut raw = build_procedural_raw(shape, part, &HashMap::new())?;
    if let Some(sc) = part.scale {
        raw.scale_centered(sc);
    }
    let (mn, mx) = raw.bounds();
    Ok([(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5])
}

/// Moves a whole part by one repeat transform. The part keeps its shape; its turning point
/// P goes to `xf(P)`, every position is shifted by `xf(P) - P`, and the turn is added to `rot`.
fn transform_part(part: &AiPart, xf: &RepeatXform, pivot: [f64; 3]) -> AiPart {
    let mut p = part.clone();
    let moved = xf.apply(pivot);
    let d = [moved[0] - pivot[0], moved[1] - pivot[1], moved[2] - pivot[2]];
    let shift = |v: [f64; 3]| [v[0] + d[0], v[1] + d[1], v[2] + d[2]];
    p.from = part.from.map(shift);
    p.to = part.to.map(shift);
    p.pos = part.pos.map(shift);
    p.points = part.points.as_ref().map(|pts| pts.iter().map(|&q| shift(q)).collect());
    p.orient_center = part.orient_center.map(shift);
    if p.pos.is_none() && p.points.is_none() && p.from.is_none() {
        // Shapes placed at the origin by default.
        p.pos = Some(d);
    }
    p.pivot = Some(moved);
    p.rot = xf.turn_rot(part.rot);
    p
}

/// `mirror_x: "copy"` makes an X-mirrored copy named "copy" FROM the part it is on.
/// Reject the two common mistakes: the reversed "inherit from" form, and writing the
/// copy by hand as well (which would create two parts with the same name).
fn check_mirror_x_direction(rc: &AiPart, explicit_part_names: &HashSet<&str>) -> Result<(), String> {
    let Some(ref copy) = rc.mirror_x else {
        return Ok(());
    };
    if copy == &rc.name {
        return Err(format!(
            "part '{name}' has mirror_x: \"{copy}\" (its own name). mirror_x names the NEW mirrored copy, e.g. put \"mirror_x\": \"{name}_mirror\" or a left/right name on '{name}'",
            name = rc.name
        ));
    }
    if !explicit_part_names.contains(copy.as_str()) {
        return Ok(());
    }
    if part_has_placement(rc) {
        Err(format!(
            "part '{name}' has mirror_x: \"{copy}\", but '{copy}' is also written as its own part, so there would be two '{copy}'. mirror_x already makes the copy: remove the '{copy}' entry (or remove mirror_x from '{name}')",
            name = rc.name
        ))
    } else {
        Err(format!(
            "part '{name}' has no geometry and mirror_x: \"{copy}\". mirror_x works the other way: it makes a mirrored copy FROM the part it is on. Fix: remove the '{name}' entry and add \"mirror_x\": \"{name}\" to '{copy}'",
            name = rc.name
        ))
    }
}

fn part_has_placement(rc: &AiPart) -> bool {
    rc.from.is_some()
        || rc.to.is_some()
        || rc.size.is_some()
        || rc.pos.is_some()
        || rc.points.is_some()
        || rc.anchor.is_some()
}

fn add_mirror_hint(err: String, rc: &AiPart) -> String {
    match rc.mirror_x {
        Some(ref copy) if !part_has_placement(rc) => format!(
            "{err} (note: mirror_x makes the mirrored copy \"{copy}\" FROM this part, so define the geometry here; it does not copy from another part)"
        ),
        _ => err,
    }
}

fn resolve_mirror_group(
    src_group: Option<&str>,
    mirror_name: &str,
    groups: &mut Vec<Group>,
    group_name_to_idx: &mut HashMap<String, usize>,
    group_mirror_map: &mut HashMap<String, String>,
) -> Option<String> {
    let src_gname = src_group?;
    if let Some(existing_mirror) = group_mirror_map.get(src_gname) {
        return Some(existing_mirror.clone());
    }
    if group_name_to_idx.contains_key(mirror_name) {
        group_mirror_map.insert(src_gname.to_string(), mirror_name.to_string());
        return Some(mirror_name.to_string());
    }
    let sg = &groups[group_name_to_idx[src_gname]];
    if sg.origin[0].abs() > 1e-6 {
        let new_idx = groups.len();
        groups.push(Group {
            name: mirror_name.to_string(),
            parent: sg.parent,
            origin: [-sg.origin[0], sg.origin[1], sg.origin[2]],
            rotation: [sg.rotation[0], -sg.rotation[1], -sg.rotation[2]],
        });
        group_name_to_idx.insert(mirror_name.to_string(), new_idx);
        group_mirror_map.insert(src_gname.to_string(), mirror_name.to_string());
        Some(mirror_name.to_string())
    } else {
        Some(src_gname.to_string())
    }
}

fn parse_palette_entry(name: &str, v: &Value, preset_pyxel: bool) -> Result<MaterialSpec, String> {
    match v {
        Value::String(hex) => {
            let mut color = parse_hex_color(hex)?;
            if preset_pyxel {
                let q = quantize_rgb_pyxel([color[0], color[1], color[2]]);
                color = [q[0], q[1], q[2], color[3]];
            }
            Ok(MaterialSpec {
                name: name.to_string(),
                color,
                metallic: 0.0,
                roughness: 0.85,
                emissive: [0, 0, 0],
                emissive_strength: 0.0,
            })
        }
        Value::Object(obj) => {
            let hex = obj
                .get("color")
                .and_then(|c| c.as_str())
                .ok_or_else(|| format!("palette '{name}' object must include 'color' hex"))?;
            let mut color = parse_hex_color(hex)?;
            let mut emissive = match obj.get("emissive").and_then(|e| e.as_str()) {
                Some(eh) => {
                    let ec = parse_hex_color(eh)?;
                    [ec[0], ec[1], ec[2]]
                }
                None => [0, 0, 0],
            };
            if preset_pyxel {
                let q = quantize_rgb_pyxel([color[0], color[1], color[2]]);
                color = [q[0], q[1], q[2], color[3]];
                if emissive != [0, 0, 0] {
                    emissive = quantize_rgb_pyxel(emissive);
                }
            }
            let metallic = obj
                .get("metallic")
                .and_then(|m| m.as_f64())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32;
            let roughness = obj
                .get("roughness")
                .and_then(|r| r.as_f64())
                .unwrap_or(0.85)
                .clamp(0.0, 1.0) as f32;
            let emissive_strength = obj
                .get("emissive_strength")
                .and_then(|s| s.as_f64())
                .unwrap_or(if emissive != [0, 0, 0] { 1.0 } else { 0.0 })
                .clamp(0.0, 2.0) as f32;
            Ok(MaterialSpec {
                name: name.to_string(),
                color,
                metallic,
                roughness,
                emissive,
                emissive_strength,
            })
        }
        _ => Err(format!("palette '{name}' must be a hex string or object")),
    }
}

fn resolve_material_spec(
    spec: &str,
    palette: &HashMap<String, MaterialSpec>,
    preset_pyxel: bool,
) -> Result<MaterialSpec, String> {
    if let Some(m) = palette.get(spec) {
        return Ok(m.clone());
    }
    if !spec.starts_with('#') {
        let mut keys: Vec<&str> = palette.keys().map(|k| k.as_str()).collect();
        keys.sort();
        return Err(format!(
            "unknown color/material '{spec}' (use #rrggbb hex or a palette key: [{}])",
            keys.join(", ")
        ));
    }
    let mut color = parse_hex_color(spec)?;
    if preset_pyxel {
        let q = quantize_rgb_pyxel([color[0], color[1], color[2]]);
        color = [q[0], q[1], q[2], color[3]];
    }
    Ok(MaterialSpec {
        name: spec.to_string(),
        color,
        metallic: 0.0,
        roughness: 0.85,
        emissive: [0, 0, 0],
        emissive_strength: 0.0,
    })
}

fn get_or_insert_material(
    spec: &str,
    palette: &HashMap<String, MaterialSpec>,
    preset_pyxel: bool,
    materials: &mut Vec<MaterialSpec>,
    cache: &mut HashMap<String, usize>,
) -> Result<usize, String> {
    if let Some(&idx) = cache.get(spec) {
        return Ok(idx);
    }
    let mat = resolve_material_spec(spec, palette, preset_pyxel)?;
    let idx = materials.len();
    materials.push(mat);
    cache.insert(spec.to_string(), idx);
    Ok(idx)
}

fn topo_sort_groups(
    raw_groups: &[AiGroup],
    idx_map: &HashMap<String, usize>,
) -> Result<Vec<usize>, String> {
    let mut state = vec![0u8; raw_groups.len()];
    let mut order = Vec::with_capacity(raw_groups.len());

    fn visit(
        i: usize,
        raw_groups: &[AiGroup],
        idx_map: &HashMap<String, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        if state[i] == 2 {
            return Ok(());
        }
        if state[i] == 1 {
            return Err(format!(
                "cyclic bone hierarchy detected involving group '{}'",
                raw_groups[i].name
            ));
        }
        state[i] = 1;
        if let Some(ref p) = raw_groups[i].parent {
            let pi = idx_map[p];
            visit(pi, raw_groups, idx_map, state, order)?;
        }
        state[i] = 2;
        order.push(i);
        Ok(())
    }

    for i in 0..raw_groups.len() {
        visit(i, raw_groups, idx_map, &mut state, &mut order)?;
    }
    Ok(order)
}

fn compute_anchored_bounds(
    part_name: &str,
    anc: &AiAnchor,
    size: [f64; 3],
    resolved: &HashMap<String, ([f64; 3], [f64; 3])>,
) -> Result<([f64; 3], [f64; 3]), String> {
    let mut targets: Vec<(&str, &str)> = Vec::new();
    if let Some(ref t) = anc.above {
        targets.push(("above", t));
    }
    if let Some(ref t) = anc.below {
        targets.push(("below", t));
    }
    if let Some(ref t) = anc.front {
        targets.push(("front", t));
    }
    if let Some(ref t) = anc.north {
        targets.push(("north", t));
    }
    if let Some(ref t) = anc.back {
        targets.push(("back", t));
    }
    if let Some(ref t) = anc.south {
        targets.push(("south", t));
    }
    if let Some(ref t) = anc.left {
        targets.push(("left", t));
    }
    if let Some(ref t) = anc.east {
        targets.push(("east", t));
    }
    if let Some(ref t) = anc.right {
        targets.push(("right", t));
    }
    if let Some(ref t) = anc.west {
        targets.push(("west", t));
    }
    if targets.len() != 1 {
        return Err(format!(
            "part '{}' anchor must specify exactly one direction (above/below/front/back/left/right)",
            part_name
        ));
    }
    let (dir, target_name) = targets[0];
    let &(t_from, t_to) = resolved.get(target_name).ok_or_else(|| {
        format!(
            "part '{}' anchor references unknown or later part '{}' (define '{}' earlier)",
            part_name, target_name, target_name
        )
    })?;

    let cx = (t_from[0] + t_to[0]) * 0.5;
    let cy = (t_from[1] + t_to[1]) * 0.5;
    let cz = (t_from[2] + t_to[2]) * 0.5;
    let g = anc.gap;
    let off = anc.offset;

    let (mut from, mut to) = match dir {
        "above" => (
            [cx - size[0] * 0.5, t_to[1] + g, cz - size[2] * 0.5],
            [cx + size[0] * 0.5, t_to[1] + g + size[1], cz + size[2] * 0.5],
        ),
        "below" => (
            [cx - size[0] * 0.5, t_from[1] - g - size[1], cz - size[2] * 0.5],
            [cx + size[0] * 0.5, t_from[1] - g, cz + size[2] * 0.5],
        ),
        "front" | "north" => (
            [cx - size[0] * 0.5, cy - size[1] * 0.5, t_from[2] - g - size[2]],
            [cx + size[0] * 0.5, cy + size[1] * 0.5, t_from[2] - g],
        ),
        "back" | "south" => (
            [cx - size[0] * 0.5, cy - size[1] * 0.5, t_to[2] + g],
            [cx + size[0] * 0.5, cy + size[1] * 0.5, t_to[2] + g + size[2]],
        ),
        "left" | "east" => (
            [t_to[0] + g, cy - size[1] * 0.5, cz - size[2] * 0.5],
            [t_to[0] + g + size[0], cy + size[1] * 0.5, cz + size[2] * 0.5],
        ),
        "right" | "west" => (
            [t_from[0] - g - size[0], cy - size[1] * 0.5, cz - size[2] * 0.5],
            [t_from[0] - g, cy + size[1] * 0.5, cz + size[2] * 0.5],
        ),
        _ => unreachable!(),
    };
    for i in 0..3 {
        from[i] += off[i];
        to[i] += off[i];
    }
    Ok((from, to))
}

fn resolve_cube_bounds(
    rc: &AiPart,
    resolved: &HashMap<String, ([f64; 3], [f64; 3])>,
) -> Result<([f64; 3], [f64; 3]), String> {
    if let Some(ref anc) = rc.anchor {
        let size = rc.size.ok_or_else(|| {
            format!("cube '{}' uses 'anchor' and must also specify 'size'", rc.name)
        })?;
        validate_size(&rc.name, size)?;
        return compute_anchored_bounds(&rc.name, anc, size, resolved);
    }

    if let (Some(from), Some(size)) = (rc.from, rc.size) {
        validate_size(&rc.name, size)?;
        return Ok((from, [from[0] + size[0], from[1] + size[1], from[2] + size[2]]));
    }

    if let (Some(from), Some(to)) = (rc.from, rc.to) {
        let size = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        validate_size(&rc.name, size)?;
        return Ok((from, to));
    }

    Err(format!(
        "cube '{}' must specify ('from' + 'size'), ('from' + 'to'), or ('anchor' + 'size')",
        rc.name
    ))
}

fn validate_size(name: &str, size: [f64; 3]) -> Result<(), String> {
    if size[0] < 0.0 || size[1] < 0.0 || size[2] < 0.0 {
        return Err(format!("part '{name}' cannot have negative size {size:?}"));
    }
    Ok(())
}

fn resolve_cube_faces(
    rc: &AiPart,
    from: [f64; 3],
    to: [f64; 3],
    default_color: [u8; 4],
    palette: &HashMap<String, MaterialSpec>,
    preset_pyxel: bool,
    img_ctx: &ImageCtx,
) -> Result<[Option<FacePaint>; 6], String> {
    let sx = (to[0] - from[0]).abs();
    let sy = (to[1] - from[1]).abs();
    let sz = (to[2] - from[2]).abs();

    let dir_names = [
        ("east", FaceDir::East),
        ("west", FaceDir::West),
        ("up", FaceDir::Up),
        ("down", FaceDir::Down),
        ("south", FaceDir::South),
        ("north", FaceDir::North),
    ];

    let mut known_keys: HashSet<&str> = HashSet::new();
    for (k, _) in dir_names {
        known_keys.insert(k);
    }
    for key in rc.faces.keys() {
        if !known_keys.contains(key.as_str()) {
            return Err(format!(
                "cube '{}' has unknown face '{}' (expected north/south/east/west/up/down)",
                rc.name, key
            ));
        }
    }

    let resolve = |c: &str| resolve_material_spec(c, palette, preset_pyxel).map(|m| m.color);
    let part_pattern = match rc.pattern {
        Some(ref v) => Some(parse_pattern(&rc.name, v, &resolve)?),
        None => None,
    };
    if part_pattern.is_some() && rc.image.is_some() {
        return Err(format!(
            "part '{}' has both 'pattern' and 'image'; use one of them (or put one inside 'faces')",
            rc.name
        ));
    }

    let mut out: [Option<FacePaint>; 6] = [None, None, None, None, None, None];
    for (key, dir) in dir_names {
        let (base_w, base_h) = match dir {
            FaceDir::North | FaceDir::South => (sx.ceil().max(1.0) as u32, sy.ceil().max(1.0) as u32),
            FaceDir::East | FaceDir::West => (sz.ceil().max(1.0) as u32, sy.ceil().max(1.0) as u32),
            FaceDir::Up | FaceDir::Down => (sx.ceil().max(1.0) as u32, sz.ceil().max(1.0) as u32),
        };

        let Some(val) = rc.faces.get(key) else {
            if let Some(ref iv) = rc.image {
                let owner = format!("{}.{key}", rc.name);
                out[dir as usize] = Some(image_paint(&owner, iv, default_color, preset_pyxel, img_ctx)?);
                continue;
            }
            if let Some(ref spec) = part_pattern {
                out[dir as usize] = Some(render_pattern(&rc.name, spec, base_w, base_h, dir as u64)?);
                continue;
            }
            out[dir as usize] = Some(FacePaint {
                width: base_w,
                height: base_h,
                fill: default_color,
                pixels: Vec::new(),
            });
            continue;
        };

        out[dir as usize] = parse_face_spec(
            &rc.name,
            key,
            val,
            base_w,
            base_h,
            default_color,
            palette,
            preset_pyxel,
            img_ctx,
        )?;
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn parse_face_spec(
    cube_name: &str,
    face_name: &str,
    val: &Value,
    base_w: u32,
    base_h: u32,
    default_color: [u8; 4],
    palette: &HashMap<String, MaterialSpec>,
    preset_pyxel: bool,
    img_ctx: &ImageCtx,
) -> Result<Option<FacePaint>, String> {
    match val {
        Value::Null => Ok(None),
        Value::String(s) if s == "none" => Ok(None),
        Value::String(s) => {
            let fill = resolve_material_spec(s, palette, preset_pyxel)?.color;
            Ok(Some(FacePaint {
                width: base_w,
                height: base_h,
                fill,
                pixels: Vec::new(),
            }))
        }
        Value::Object(obj) => {
            if obj.get("hide").and_then(|v| v.as_bool()) == Some(true) {
                return Ok(None);
            }
            let fill = match obj.get("fill").and_then(|v| v.as_str()) {
                Some(c) => resolve_material_spec(c, palette, preset_pyxel)?.color,
                None => default_color,
            };

            if let Some(iv) = obj.get("image") {
                if obj.contains_key("grid") || obj.contains_key("dots") || obj.contains_key("pattern") {
                    return Err(format!(
                        "cube '{cube_name}' face '{face_name}' uses 'image' with 'pattern'/'grid'/'dots'; use one of them per face"
                    ));
                }
                let owner = format!("{cube_name}.{face_name}");
                return Ok(Some(image_paint(&owner, iv, fill, preset_pyxel, img_ctx)?));
            }

            if let Some(pat) = obj.get("pattern") {
                if obj.contains_key("grid") || obj.contains_key("dots") {
                    return Err(format!(
                        "cube '{cube_name}' face '{face_name}' uses 'pattern' with 'grid'/'dots'; use one of them (or put the sign on a thin cube in front)"
                    ));
                }
                let resolve = |c: &str| resolve_material_spec(c, palette, preset_pyxel).map(|m| m.color);
                let owner = format!("{cube_name}.{face_name}");
                let spec = parse_pattern(&owner, pat, &resolve)?;
                let salt = face_name.bytes().fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
                return Ok(Some(render_pattern(&owner, &spec, base_w, base_h, salt)?));
            }

            let mut w = base_w;
            let mut h = base_h;
            let mut pixels: Vec<(u32, u32, [u8; 4])> = Vec::new();

            if let Some(grid_arr) = obj.get("grid").and_then(|v| v.as_array()) {
                let legend = obj.get("legend").and_then(|v| v.as_object());
                let gh = grid_arr.len() as u32;
                let gw = grid_arr
                    .iter()
                    .filter_map(|r| r.as_str())
                    .map(|s| s.chars().count() as u32)
                    .max()
                    .unwrap_or(1);
                w = gw.max(1);
                h = gh.max(1);
                for (ry, row_val) in grid_arr.iter().enumerate() {
                    let row_str = row_val.as_str().ok_or_else(|| {
                        format!("cube '{cube_name}' face '{face_name}' grid rows must be strings")
                    })?;
                    for (rx, ch) in row_str.chars().enumerate() {
                        if ch == '.' || ch == ' ' {
                            continue;
                        }
                        let ch_str = ch.to_string();
                        let col_ref = legend
                            .and_then(|lg| lg.get(&ch_str))
                            .and_then(|v| v.as_str())
                            .unwrap_or(&ch_str);
                        let col = resolve_material_spec(col_ref, palette, preset_pyxel)?.color;
                        pixels.push((rx as u32, ry as u32, col));
                    }
                }
            }

            if let Some(dots_arr) = obj.get("dots").and_then(|v| v.as_array()) {
                for dot in dots_arr {
                    let arr = dot.as_array().ok_or_else(|| {
                        format!("cube '{cube_name}' face '{face_name}' dots entries must be [x, y, color]")
                    })?;
                    if arr.len() < 3 {
                        return Err(format!(
                            "cube '{cube_name}' face '{face_name}' dot must have [x, y, color]"
                        ));
                    }
                    let dx = arr[0].as_u64().ok_or_else(|| {
                        format!("cube '{cube_name}' face '{face_name}' dot x must be non-negative int")
                    })? as u32;
                    let dy = arr[1].as_u64().ok_or_else(|| {
                        format!("cube '{cube_name}' face '{face_name}' dot y must be non-negative int")
                    })? as u32;
                    let col_str = arr[2].as_str().ok_or_else(|| {
                        format!("cube '{cube_name}' face '{face_name}' dot color must be a string")
                    })?;
                    let col = resolve_material_spec(col_str, palette, preset_pyxel)?.color;
                    w = w.max(dx + 1);
                    h = h.max(dy + 1);
                    pixels.push((dx, dy, col));
                }
            }

            Ok(Some(FacePaint {
                width: w,
                height: h,
                fill,
                pixels,
            }))
        }
        _ => Err(format!(
            "cube '{cube_name}' face '{face_name}' must be null, color string, or object"
        )),
    }
}

fn mirror_face_paints_x(src: &[Option<FacePaint>; 6]) -> [Option<FacePaint>; 6] {
    let mut out: [Option<FacePaint>; 6] = [None, None, None, None, None, None];
    let swap_map = [
        (FaceDir::East as usize, FaceDir::West as usize),
        (FaceDir::West as usize, FaceDir::East as usize),
        (FaceDir::Up as usize, FaceDir::Up as usize),
        (FaceDir::Down as usize, FaceDir::Down as usize),
        (FaceDir::South as usize, FaceDir::South as usize),
        (FaceDir::North as usize, FaceDir::North as usize),
    ];
    for (src_i, dst_i) in swap_map {
        if let Some(ref fp) = src[src_i] {
            let flipped_pixels = fp
                .pixels
                .iter()
                .map(|&(px, py, col)| (fp.width.saturating_sub(1 + px), py, col))
                .collect();
            out[dst_i] = Some(FacePaint {
                width: fp.width,
                height: fp.height,
                fill: fp.fill,
                pixels: flipped_pixels,
            });
        }
    }
    out
}

fn parse_hex_color(hex: &str) -> Result<[u8; 4], String> {
    let h = hex.trim_start_matches('#');
    match h.len() {
        3 => {
            let r = u8::from_str_radix(&h[0..1], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let g = u8::from_str_radix(&h[1..2], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let b = u8::from_str_radix(&h[2..3], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            Ok([r * 17, g * 17, b * 17, 255])
        }
        6 => {
            let r = u8::from_str_radix(&h[0..2], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let g = u8::from_str_radix(&h[2..4], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let b = u8::from_str_radix(&h[4..6], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            Ok([r, g, b, 255])
        }
        8 => {
            let r = u8::from_str_radix(&h[0..2], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let g = u8::from_str_radix(&h[2..4], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let b = u8::from_str_radix(&h[4..6], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            let a = u8::from_str_radix(&h[6..8], 16).map_err(|_| format!("invalid hex '{hex}'"))?;
            Ok([r, g, b, a])
        }
        _ => Err(format!("invalid hex color '{hex}'")),
    }
}

fn parse_interp(s: Option<&str>) -> AnimInterp {
    match s {
        Some("catmullrom") => AnimInterp::CatmullRom,
        Some("step") => AnimInterp::Step,
        _ => AnimInterp::Linear,
    }
}

fn build_track(
    group_index: usize,
    channel: AnimChannel,
    pts: &[(f64, [f64; 3])],
    interp: AnimInterp,
) -> AnimTrack {
    let mut kfs: Vec<Keyframe> = pts
        .iter()
        .map(|&(t, value)| Keyframe {
            time: t.max(0.0),
            value,
            interp,
        })
        .collect();
    kfs.sort_by(|a, b| a.time.total_cmp(&b.time));
    AnimTrack {
        group_index,
        channel,
        keyframes: kfs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_extrude_plate() {
        // A half-round lid line, 0.5 units thick, growing toward the closing line (inside).
        let arc = [[4.0, 0.0], [3.0, 3.0], [0.0, 4.0], [-3.0, 3.0], [-4.0, 0.0]];
        let o = open_plate_outline(&arc, 0.5).unwrap();
        assert_eq!(o.len(), 10);
        assert!(o[7][1] > 3.0 && o[7][1] < 4.0, "inner apex should sit below the outer one: {:?}", o[7]);
        assert!(o[5][1].abs() < 1e-9 && o[9][1].abs() < 1e-9, "rim stays on the closing line: {o:?}");
        let r = |p: [f64; 2]| (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!(r(o[7]) < r(arc[2]), "{o:?}");
        // Too thick for the curve, too few points, and thickness without open: true.
        assert!(open_plate_outline(&[[0.0, 0.0]], 1.0).is_err());
        let bad = r##"{ "name": "x", "parts": [ { "name": "lid", "shape": "extrude", "depth": 4,
            "open": true, "thickness": 9, "profile": [[4, 0], [3, 3], [0, 4], [-3, 3], [-4, 0]] } ] }"##;
        assert!(parse_ai_json(bad, false).unwrap_err().contains("too big"));
        let no_open = bad.replace(r#""open": true, "#, "");
        assert!(parse_ai_json(&no_open, false).unwrap_err().contains("open"));
        let ok = bad.replace(r#""thickness": 9"#, r#""thickness": 0.5"#);
        let model = parse_ai_json(&ok, false).unwrap();
        assert_eq!(model.meshes.len(), 1);
    }

    #[test]
    fn test_parts_and_pbr_palette() {
        let src = r##"{
            "name": "poly_test",
            "palette": {
                "coat": "#d4186c",
                "gold": { "color": "#e9c35b", "metallic": 0.9, "roughness": 0.2 }
            },
            "groups": [{ "name": "root" }],
            "parts": [
                { "name": "base", "group": "root", "shape": "cylinder", "r": 4, "h": 6, "color": "coat" },
                { "name": "hat", "group": "root", "shape": "cone", "anchor": { "above": "base" }, "r": 3, "h": 5, "color": "gold" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        assert_eq!(model.meshes.len(), 2);
        assert_eq!(model.materials.len(), 2);
        assert!(model.materials[1].metallic > 0.8);
    }

    #[test]
    fn test_mirror_x_centered_group_and_limb() {
        let src = r##"{
            "name": "mix",
            "palette": { "a": "#395c98" },
            "groups": [
                { "name": "prop", "pivot": [0, 5, 0] },
                { "name": "arm_l", "parent": "prop", "pivot": [4, 4, 0] }
            ],
            "parts": [
                { "name": "post_l", "group": "prop", "from": [3, 0, -0.5], "size": [1, 5, 1], "color": "a", "mirror_x": "post_r" },
                { "name": "arm_box", "group": "arm_l", "shape": "capsule", "pos": [4, 0, 0], "r": 1, "h": 4, "color": "a", "mirror_x": "arm_r" }
            ]
        }"##;
        let model = parse_ai_json(src, true).unwrap();
        // prop, arm_l, arm_r (post_r stays inside prop!)
        assert_eq!(model.groups.len(), 3);
        assert_eq!(model.cubes.len(), 2);
        assert_eq!(model.cubes[1].parent_group, Some(0));
        assert_eq!(model.meshes.len(), 2);
        assert_eq!(model.meshes[1].parent_group, Some(2));
    }

    #[test]
    fn test_mirror_x_wrong_direction_and_duplicate_are_explained() {
        let base = |parts: &str| {
            format!(r##"{{ "name": "m", "palette": {{ "d": "#222222" }}, "parts": [{parts}] }}"##)
        };
        // Reversed ("inherit from") form: the error must say how to fix it.
        let inherit = base(
            r#"{ "name": "eye_r", "from": [0.75, 7.6, -4.78], "size": [0.45, 0.45, 0.18], "color": "d" },
               { "name": "eye_l", "mirror_x": "eye_r", "color": "d" }"#,
        );
        let e = parse_ai_json(&inherit, false).unwrap_err();
        assert!(e.contains("works the other way") && e.contains("add \"mirror_x\": \"eye_l\" to 'eye_r'"), "{e}");
        // Same mistake with a non-cube shape.
        let inherit_sphere = base(
            r#"{ "name": "eye_r", "shape": "sphere", "pos": [1, 7, -4], "r": 0.3, "color": "d" },
               { "name": "eye_l", "shape": "sphere", "mirror_x": "eye_r", "color": "d" }"#,
        );
        assert!(parse_ai_json(&inherit_sphere, false).unwrap_err().contains("works the other way"));
        // Copy written by hand as well: would create two 'eye_l'.
        let both = base(
            r#"{ "name": "eye_r", "from": [0.75, 7.6, -4.78], "size": [0.45, 0.45, 0.18], "color": "d", "mirror_x": "eye_l" },
               { "name": "eye_l", "from": [-1.2, 7.6, -4.78], "size": [0.45, 0.45, 0.18], "color": "d" }"#,
        );
        let e = parse_ai_json(&both, false).unwrap_err();
        assert!(e.contains("two 'eye_l'"), "{e}");
        // mirror_x naming the part itself.
        let own = base(r#"{ "name": "eye_r", "from": [1, 7, -4], "size": [0.4, 0.4, 0.2], "color": "d", "mirror_x": "eye_r" }"#);
        assert!(parse_ai_json(&own, false).unwrap_err().contains("its own name"));
        // Geometry-less part whose mirror target is not a part: plain error gets a note.
        let typo = base(r#"{ "name": "eye_l", "mirror_x": "eye_x", "color": "d" }"#);
        let e = parse_ai_json(&typo, false).unwrap_err();
        assert!(e.contains("must specify") && e.contains("FROM this part"), "{e}");
        // Correct form still works: one side written, copy generated.
        let ok = base(r#"{ "name": "eye_r", "from": [0.75, 7.6, -4.78], "size": [0.45, 0.45, 0.18], "color": "d", "mirror_x": "eye_l" }"#);
        let m = parse_ai_json(&ok, false).unwrap();
        assert_eq!(m.cubes.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["eye_r", "eye_l"]);
    }

    #[test]
    fn test_procedural_scale_centered() {
        let src = r##"{
            "name": "scaled_beard",
            "palette": { "fur": "#eeeeee" },
            "groups": [{ "name": "root" }],
            "parts": [
                {
                    "name": "beard", "group": "root", "shape": "lathe",
                    "pos": [0, 0, 0],
                    "profile": [[0, 0], [3, 3], [0, 6]],
                    "scale": [1.0, 1.0, 0.5],
                    "seg": 8, "color": "fur"
                }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let max_z = model.meshes[0]
            .positions
            .iter()
            .map(|p| p[2].abs())
            .fold(0.0_f32, f32::max);
        // 3.0 * 0.5 / 16.0 = 0.09375 m
        assert!((max_z - 0.09375).abs() < 1e-4, "expected 0.09375, got {max_z}");
    }

    #[test]
    fn test_strand_parse_and_mirror_x() {
        let src = r##"{
            "name": "hair_test",
            "palette": { "silver": "#dce0e8" },
            "groups": [{ "name": "head", "pivot": [0, 24, 0] }],
            "parts": [
                {
                    "name": "lock_l",
                    "group": "head",
                    "shape": "strand",
                    "points": [[2.0, 29.0, -0.5], [2.4, 27.0, -1.0], [1.9, 25.0, -0.9]],
                    "widths": [1.0, 1.2, 0.0],
                    "thickness": [0.45, 0.5, 0.0],
                    "orient_center": [0.0, 27.0, 0.2],
                    "color": "silver",
                    "mirror_x": "lock_r"
                }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        assert_eq!(model.meshes.len(), 2);
        let max_l = model.meshes[0].positions.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_r = model.meshes[1].positions.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        assert!((max_l + min_r).abs() < 1e-4, "expected mirrored X symmetry: {max_l} vs {min_r}");
    }

    #[test]
    fn test_resolution_limits_reject_huge_seg() {
        let json = r##"{"name":"big","palette":{"a":"#ff0000"},"groups":[{"name":"root","pivot":[0,0,0]}],
            "parts":[{"name":"ball","group":"root","shape":"sphere","pos":[0,8,0],"size":[8,8,8],"seg":200000,"rings":200000,"color":"a"}]}"##;
        let err = parse_ai_json(json, false).expect_err("huge seg must be rejected");
        assert!(err.contains("too large"), "unexpected error: {err}");
    }

}
