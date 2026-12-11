//! Blockbench 5.0 `.bbmodel` JSON parser and exporter for cubes and procedural meshes.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::codec::{decode_base64, decode_png, encode_base64, encode_png};
use crate::geom::{finalize_mesh, RawMesh};
use crate::model::{
    AnimChannel, AnimInterp, AnimLoop, AnimTrack, Animation, Cube, ExpectVisible, Face, FaceDir,
    Group, Keyframe, MaterialSpec, MeshPart, Model, Texture,
};

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawBbModel {
    name: String,
    resolution: RawResolution,
    elements: Vec<RawElement>,
    groups: Vec<RawGroup>,
    outliner: Vec<Value>,
    textures: Vec<RawTexture>,
    animations: Vec<RawAnimation>,
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct RawResolution {
    width: u32,
    height: u32,
}

impl Default for RawResolution {
    fn default() -> Self {
        Self {
            width: 16,
            height: 16,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct RawGroup {
    name: String,
    uuid: String,
    origin: [f64; 3],
    rotation: [f64; 3],
    visibility: bool,
    export: bool,
}

impl Default for RawGroup {
    fn default() -> Self {
        Self {
            name: String::new(),
            uuid: String::new(),
            origin: [0.0; 3],
            rotation: [0.0; 3],
            visibility: true,
            export: true,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct RawElement {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    uuid: String,
    from: [f64; 3],
    to: [f64; 3],
    origin: [f64; 3],
    rotation: [f64; 3],
    inflate: Option<f64>,
    visibility: Option<bool>,
    export: Option<bool>,
    shading: Option<String>,
    vertices: HashMap<String, [f64; 3]>,
    faces: HashMap<String, Value>,
}

impl Default for RawElement {
    fn default() -> Self {
        Self {
            name: "cube".to_string(),
            kind: "cube".to_string(),
            uuid: String::new(),
            from: [0.0; 3],
            to: [0.0; 3],
            origin: [0.0; 3],
            rotation: [0.0; 3],
            inflate: None,
            visibility: None,
            export: None,
            shading: None,
            vertices: HashMap::new(),
            faces: HashMap::new(),
        }
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawFace {
    uv: [f64; 4],
    texture: Value,
    rotation: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawTexture {
    name: String,
    id: String,
    width: u32,
    height: u32,
    uv_width: u32,
    uv_height: u32,
    source: String,
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct RawAnimation {
    name: String,
    #[serde(rename = "loop")]
    loop_mode: String,
    length: f64,
    snapping: f64,
    animators: HashMap<String, RawAnimator>,
}

impl Default for RawAnimation {
    fn default() -> Self {
        Self {
            name: String::new(),
            loop_mode: "once".to_string(),
            length: 0.0,
            snapping: 24.0,
            animators: HashMap::new(),
        }
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawAnimator {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    keyframes: Vec<RawKeyframe>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawKeyframe {
    channel: String,
    time: f64,
    interpolation: String,
    data_points: Vec<RawDataPoint>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct RawDataPoint {
    x: Value,
    y: Value,
    z: Value,
}

/// Parses Blockbench 5.0 `.bbmodel` JSON text into `Model`.
pub fn parse_bbmodel(json_str: &str) -> Result<Model, String> {
    let raw: RawBbModel =
        serde_json::from_str(json_str).map_err(|e| format!("failed to parse bbmodel JSON: {e}"))?;

    let res_w = raw.resolution.width.max(1);
    let res_h = raw.resolution.height.max(1);

    let mut textures = Vec::with_capacity(raw.textures.len());
    let mut tex_id_map: HashMap<String, usize> = HashMap::new();
    for (idx, rt) in raw.textures.iter().enumerate() {
        if !rt.id.is_empty() {
            tex_id_map.insert(rt.id.clone(), idx);
        }
        let b64 = strip_data_uri(&rt.source);
        let png_bytes = decode_base64(b64)
            .map_err(|e| format!("texture '{}' base64 decode failed: {e}", rt.name))?;
        let rgba = decode_png(&png_bytes)
            .map_err(|e| format!("texture '{}' PNG decode failed: {e}", rt.name))?;
        let uv_w = if rt.uv_width > 0 {
            rt.uv_width
        } else {
            res_w
        };
        let uv_h = if rt.uv_height > 0 {
            rt.uv_height
        } else {
            res_h
        };
        textures.push(Texture {
            name: rt.name.clone(),
            width: rgba.width,
            height: rgba.height,
            uv_width: uv_w as f64,
            uv_height: uv_h as f64,
            png_bytes,
            rgba,
            linear_filter: false,
        });
    }

    let group_map: HashMap<String, &RawGroup> = raw
        .groups
        .iter()
        .map(|g| (g.uuid.clone(), g))
        .collect();
    let elem_map: HashMap<String, &RawElement> = raw
        .elements
        .iter()
        .map(|e| (e.uuid.clone(), e))
        .collect();

    let mut groups: Vec<Group> = Vec::new();
    let mut cubes: Vec<Cube> = Vec::new();
    let mut meshes: Vec<MeshPart> = Vec::new();
    let mut materials: Vec<MaterialSpec> = Vec::new();
    let mut mat_cache: HashMap<[u8; 4], usize> = HashMap::new();
    let mut group_uuid_to_idx: HashMap<String, usize> = HashMap::new();
    let mut visited_elems: HashMap<String, bool> = HashMap::new();

    if !raw.outliner.is_empty() {
        for item in &raw.outliner {
            walk_outliner(
                item,
                None,
                &group_map,
                &elem_map,
                &tex_id_map,
                &textures,
                &mut groups,
                &mut cubes,
                &mut meshes,
                &mut materials,
                &mut mat_cache,
                &mut group_uuid_to_idx,
                &mut visited_elems,
            )?;
        }
    } else {
        // Fallback if outliner is empty: add elements directly at root.
        for el in &raw.elements {
            if is_active_cube(el) {
                cubes.push(convert_element(el, None, &tex_id_map, textures.len())?);
            } else if is_active_mesh(el) {
                meshes.push(convert_mesh_element(
                    el,
                    None,
                    &tex_id_map,
                    &textures,
                    &mut materials,
                    &mut mat_cache,
                )?);
            }
        }
    }

    let mut animations = Vec::with_capacity(raw.animations.len());
    for ra in &raw.animations {
        let loop_mode = match ra.loop_mode.as_str() {
            "loop" => AnimLoop::Loop,
            "hold" => AnimLoop::Hold,
            _ => AnimLoop::Once,
        };
        let snapping = if ra.snapping.is_finite() && ra.snapping >= 1.0 {
            ra.snapping
        } else {
            24.0
        };

        let mut tracks: Vec<AnimTrack> = Vec::new();
        // Deterministic ordering: follow group index order when mapping animators.
        let mut group_tracks: HashMap<(usize, AnimChannel), Vec<Keyframe>> = HashMap::new();

        for (uid, animator) in &ra.animators {
            if !animator.kind.is_empty() && animator.kind != "bone" {
                continue;
            }
            let Some(&g_idx) = group_uuid_to_idx.get(uid) else {
                continue;
            };
            for rk in &animator.keyframes {
                let channel = match rk.channel.as_str() {
                    "position" => AnimChannel::Position,
                    "rotation" => AnimChannel::Rotation,
                    "scale" => AnimChannel::Scale,
                    _ => continue,
                };
                let interp = match rk.interpolation.as_str() {
                    "catmullrom" => AnimInterp::CatmullRom,
                    "step" => AnimInterp::Step,
                    _ => AnimInterp::Linear,
                };
                let dp = rk.data_points.first();
                let value = match dp {
                    Some(d) => [
                        parse_num_value(&d.x)?,
                        parse_num_value(&d.y)?,
                        parse_num_value(&d.z)?,
                    ],
                    None => [0.0; 3],
                };
                group_tracks
                    .entry((g_idx, channel))
                    .or_default()
                    .push(Keyframe {
                        time: rk.time.max(0.0),
                        value,
                        interp,
                    });
            }
        }

        let mut keys: Vec<(usize, AnimChannel)> = group_tracks.keys().copied().collect();
        keys.sort_by_key(|&(gi, ch)| {
            let ci = match ch {
                AnimChannel::Position => 0,
                AnimChannel::Rotation => 1,
                AnimChannel::Scale => 2,
            };
            (gi, ci)
        });

        for key in keys {
            let mut kfs = group_tracks.remove(&key).unwrap_or_default();
            kfs.sort_by(|a, b| a.time.total_cmp(&b.time));
            // Deduplicate identical timestamps (keep latest).
            let mut dedup: Vec<Keyframe> = Vec::with_capacity(kfs.len());
            for kf in kfs {
                if let Some(last) = dedup.last_mut() {
                    if (last.time - kf.time).abs() < 1e-6 {
                        *last = kf;
                        continue;
                    }
                }
                dedup.push(kf);
            }
            if !dedup.is_empty() {
                tracks.push(AnimTrack {
                    group_index: key.0,
                    channel: key.1,
                    keyframes: dedup,
                });
            }
        }

        animations.push(Animation {
            name: ra.name.clone(),
            loop_mode,
            length: ra.length.max(0.0),
            snapping,
            tracks,
        });
    }

    for mp in &meshes {
        if let Some(ti) = mp.texture {
            if let Some(tex) = textures.get_mut(ti) {
                if tex.width >= 256 {
                    tex.linear_filter = true;
                }
            }
        }
    }

    Ok(Model {
        name: if raw.name.is_empty() {
            "model".to_string()
        } else {
            raw.name
        },
        resolution: [res_w, res_h],
        groups,
        cubes,
        meshes,
        materials,
        textures,
        animations,
        expect_visible: ExpectVisible::default(),
        input_notes: Vec::new(),
        author: None,
        license: None,
    })
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

/// Exports `Model` to Blockbench 5.0 `.bbmodel` JSON text (including `type: "mesh"` parts).
pub fn export_bbmodel(model: &Model) -> Result<String, String> {
    let group_uuids: Vec<String> = (0..model.groups.len())
        .map(|i| format!("10000000-0000-4000-8000-{:012x}", i + 1))
        .collect();
    let cube_uuids: Vec<String> = (0..model.cubes.len())
        .map(|i| format!("20000000-0000-4000-8000-{:012x}", i + 1))
        .collect();
    let mesh_uuids: Vec<String> = (0..model.meshes.len())
        .map(|i| format!("21000000-0000-4000-8000-{:012x}", i + 1))
        .collect();

    let face_keys = [
        ("east", FaceDir::East),
        ("west", FaceDir::West),
        ("up", FaceDir::Up),
        ("down", FaceDir::Down),
        ("south", FaceDir::South),
        ("north", FaceDir::North),
    ];

    let mut elements: Vec<Value> = model
        .cubes
        .iter()
        .enumerate()
        .map(|(ci, cube)| {
            let mut faces_obj = serde_json::Map::new();
            for (key, dir) in face_keys {
                if let Some(f) = cube.faces[dir as usize] {
                    let mut fo = serde_json::Map::new();
                    fo.insert("uv".to_string(), json!(f.uv));
                    fo.insert("texture".to_string(), json!(f.texture));
                    if f.rotation != 0 {
                        fo.insert("rotation".to_string(), json!(f.rotation));
                    }
                    faces_obj.insert(key.to_string(), Value::Object(fo));
                } else {
                    faces_obj.insert(
                        key.to_string(),
                        json!({ "uv": [0, 0, 0, 0], "texture": null }),
                    );
                }
            }
            let mut el = json!({
                "name": cube.name,
                "box_uv": false,
                "rescale": false,
                "locked": false,
                "from": cube.from,
                "to": cube.to,
                "origin": cube.origin,
                "type": "cube",
                "export": true,
                "faces": Value::Object(faces_obj),
                "uuid": cube_uuids[ci],
            });
            if cube.rotation.iter().any(|v| v.abs() > 1e-9) {
                el["rotation"] = json!(cube.rotation);
            }
            if cube.inflate.abs() > 1e-9 {
                el["inflate"] = json!(cube.inflate);
            }
            el
        })
        .collect();

    let mut textures_json: Vec<Value> = model
        .textures
        .iter()
        .enumerate()
        .map(|(ti, tex)| {
            let uuid = format!("30000000-0000-4000-8000-{:012x}", ti + 1);
            let source = format!("data:image/png;base64,{}", encode_base64(&tex.png_bytes));
            json!({
                "name": tex.name,
                "id": ti.to_string(),
                "width": tex.width,
                "height": tex.height,
                "uv_width": tex.uv_width as u32,
                "uv_height": tex.uv_height as u32,
                "visible": true,
                "internal": true,
                "saved": false,
                "uuid": uuid,
                "source": source,
            })
        })
        .collect();

    if !model.meshes.is_empty() {
        let swatch: u32 = 4;
        let cols: u32 = 4;
        let need_materials_tex = model
            .meshes
            .iter()
            .any(|mp| mp.texture.is_none() || mp.uvs.is_none());
        let mut mat_tex_idx: usize = 0;

        if need_materials_tex {
            let mat_count = model.materials.len().max(1) as u32;
            let rows = ((mat_count + cols - 1) / cols).max(1);
            let tex_w = (cols * swatch).next_power_of_two().max(16);
            let tex_h = (rows * swatch).next_power_of_two().max(16);
            let mut pixels = vec![0u8; (tex_w as usize) * (tex_h as usize) * 4];
            for px in pixels.chunks_exact_mut(4) {
                px.copy_from_slice(&[204, 204, 204, 255]);
            }
            for (mi, mat) in model.materials.iter().enumerate() {
                let ox = ((mi as u32) % cols) * swatch;
                let oy = ((mi as u32) / cols) * swatch;
                for dy in 0..swatch {
                    for dx in 0..swatch {
                        let idx = (((oy + dy) * tex_w + (ox + dx)) as usize) * 4;
                        pixels[idx..idx + 4].copy_from_slice(&mat.color);
                    }
                }
            }
            let mat_png = encode_png(tex_w, tex_h, &pixels)?;
            mat_tex_idx = model.textures.len();
            let mat_uuid = format!("30000000-0000-4000-8000-{:012x}", mat_tex_idx + 1);
            let mat_source = format!("data:image/png;base64,{}", encode_base64(&mat_png));
            textures_json.push(json!({
                "name": "materials.png",
                "id": mat_tex_idx.to_string(),
                "width": tex_w,
                "height": tex_h,
                "uv_width": tex_w,
                "uv_height": tex_h,
                "visible": true,
                "internal": true,
                "saved": false,
                "uuid": mat_uuid,
                "source": mat_source,
            }));
        }

        for (mi, mp) in model.meshes.iter().enumerate() {
            let mut key_to_vid: HashMap<(i64, i64, i64), String> = HashMap::new();
            let mut pos_to_vid: Vec<String> = Vec::with_capacity(mp.positions.len());
            let mut vertices_obj = serde_json::Map::new();
            let mut next_v = 0usize;

            for p in &mp.positions {
                let x = p[0] as f64 * 16.0;
                let y = p[1] as f64 * 16.0;
                let z = p[2] as f64 * 16.0;
                let qkey = (
                    (x * 10000.0).round() as i64,
                    (y * 10000.0).round() as i64,
                    (z * 10000.0).round() as i64,
                );
                let vid = if let Some(existing) = key_to_vid.get(&qkey) {
                    existing.clone()
                } else {
                    let vname = format!("v{next_v}");
                    next_v += 1;
                    key_to_vid.insert(qkey, vname.clone());
                    vertices_obj.insert(
                        vname.clone(),
                        json!([round4(x), round4(y), round4(z)]),
                    );
                    vname
                };
                pos_to_vid.push(vid);
            }

            let textured = match (&mp.uvs, mp.texture) {
                (Some(uvs), Some(ti)) if uvs.len() == mp.positions.len() && ti < model.textures.len() => {
                    Some((uvs, ti, model.textures[ti].uv_width, model.textures[ti].uv_height))
                }
                _ => None,
            };

            let u_sw = ((mp.material as u32 % cols) * swatch) as f64 + 2.0;
            let v_sw = ((mp.material as u32 / cols) * swatch) as f64 + 2.0;
            let mut faces_obj = serde_json::Map::new();
            let mut fi = 0usize;
            for tri in mp.indices.chunks_exact(3) {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let v0 = &pos_to_vid[i0];
                let v1 = &pos_to_vid[i1];
                let v2 = &pos_to_vid[i2];
                if v0 == v1 || v1 == v2 || v2 == v0 {
                    continue;
                }
                let mut uv_map = serde_json::Map::new();
                let tex_id = if let Some((uvs, ti, uv_w, uv_h)) = textured {
                    uv_map.insert(
                        v0.clone(),
                        json!([round4(uvs[i0][0] as f64 * uv_w), round4(uvs[i0][1] as f64 * uv_h)]),
                    );
                    uv_map.insert(
                        v1.clone(),
                        json!([round4(uvs[i1][0] as f64 * uv_w), round4(uvs[i1][1] as f64 * uv_h)]),
                    );
                    uv_map.insert(
                        v2.clone(),
                        json!([round4(uvs[i2][0] as f64 * uv_w), round4(uvs[i2][1] as f64 * uv_h)]),
                    );
                    ti
                } else {
                    uv_map.insert(v0.clone(), json!([u_sw, v_sw]));
                    uv_map.insert(v1.clone(), json!([u_sw, v_sw]));
                    uv_map.insert(v2.clone(), json!([u_sw, v_sw]));
                    mat_tex_idx
                };
                faces_obj.insert(
                    format!("f{fi}"),
                    json!({
                        "vertices": [v0, v1, v2],
                        "uv": Value::Object(uv_map),
                        "texture": tex_id,
                    }),
                );
                fi += 1;
            }

            let mut el = json!({
                "name": mp.name,
                "type": "mesh",
                "uuid": mesh_uuids[mi],
                "origin": mp.origin,
                "shading": if mp.smooth { "smooth" } else { "flat" },
                "export": true,
                "visibility": true,
                "vertices": Value::Object(vertices_obj),
                "faces": Value::Object(faces_obj),
            });
            if mp.rotation.iter().any(|rv| rv.abs() > 1e-9) {
                el["rotation"] = json!(mp.rotation);
            }
            elements.push(el);
        }
    }

    let groups_json: Vec<Value> = model
        .groups
        .iter()
        .enumerate()
        .map(|(gi, g)| {
            json!({
                "name": g.name,
                "origin": g.origin,
                "rotation": g.rotation,
                "color": 0,
                "uuid": group_uuids[gi],
                "export": true,
                "visibility": true,
            })
        })
        .collect();

    fn build_outliner_children(
        parent: Option<usize>,
        model: &Model,
        group_uuids: &[String],
        cube_uuids: &[String],
        mesh_uuids: &[String],
    ) -> Vec<Value> {
        let mut items = Vec::new();
        for (ci, c) in model.cubes.iter().enumerate() {
            if c.parent_group == parent {
                items.push(Value::String(cube_uuids[ci].clone()));
            }
        }
        for (mi, m) in model.meshes.iter().enumerate() {
            if m.parent_group == parent {
                items.push(Value::String(mesh_uuids[mi].clone()));
            }
        }
        for (gi, g) in model.groups.iter().enumerate() {
            if g.parent == parent {
                let children = build_outliner_children(
                    Some(gi),
                    model,
                    group_uuids,
                    cube_uuids,
                    mesh_uuids,
                );
                items.push(json!({
                    "uuid": group_uuids[gi],
                    "isOpen": true,
                    "children": children,
                }));
            }
        }
        items
    }

    let outliner = build_outliner_children(None, model, &group_uuids, &cube_uuids, &mesh_uuids);

    let animations_json: Vec<Value> = model
        .animations
        .iter()
        .map(|anim| {
            let mut animators_map = serde_json::Map::new();
            let mut by_group: HashMap<usize, Vec<Value>> = HashMap::new();
            for tr in &anim.tracks {
                let ch_str = match tr.channel {
                    AnimChannel::Position => "position",
                    AnimChannel::Rotation => "rotation",
                    AnimChannel::Scale => "scale",
                };
                for kf in &tr.keyframes {
                    let interp_str = match kf.interp {
                        AnimInterp::Linear => "linear",
                        AnimInterp::CatmullRom => "catmullrom",
                        AnimInterp::Step => "step",
                    };
                    by_group.entry(tr.group_index).or_default().push(json!({
                        "channel": ch_str,
                        "time": kf.time,
                        "interpolation": interp_str,
                        "data_points": [{
                            "x": kf.value[0],
                            "y": kf.value[1],
                            "z": kf.value[2],
                        }],
                    }));
                }
            }
            for gi in 0..model.groups.len() {
                if let Some(kfs) = by_group.remove(&gi) {
                    animators_map.insert(
                        group_uuids[gi].clone(),
                        json!({
                            "name": model.groups[gi].name,
                            "type": "bone",
                            "keyframes": kfs,
                        }),
                    );
                }
            }
            let loop_str = match anim.loop_mode {
                AnimLoop::Loop => "loop",
                AnimLoop::Hold => "hold",
                AnimLoop::Once => "once",
            };
            json!({
                "name": anim.name,
                "loop": loop_str,
                "length": anim.length,
                "snapping": anim.snapping,
                "animators": Value::Object(animators_map),
            })
        })
        .collect();

    let doc = json!({
        "meta": {
            "format_version": "5.0",
            "model_format": "free",
            "box_uv": false,
        },
        "name": model.name,
        "resolution": {
            "width": model.resolution[0],
            "height": model.resolution[1],
        },
        "elements": elements,
        "groups": groups_json,
        "outliner": outliner,
        "textures": textures_json,
        "animations": animations_json,
    });

    serde_json::to_string_pretty(&doc).map_err(|e| format!("failed to serialize bbmodel: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn walk_outliner(
    node: &Value,
    parent_group: Option<usize>,
    group_map: &HashMap<String, &RawGroup>,
    elem_map: &HashMap<String, &RawElement>,
    tex_id_map: &HashMap<String, usize>,
    textures: &[Texture],
    groups: &mut Vec<Group>,
    cubes: &mut Vec<Cube>,
    meshes: &mut Vec<MeshPart>,
    materials: &mut Vec<MaterialSpec>,
    mat_cache: &mut HashMap<[u8; 4], usize>,
    group_uuid_to_idx: &mut HashMap<String, usize>,
    visited_elems: &mut HashMap<String, bool>,
) -> Result<(), String> {
    if let Some(uuid) = node.as_str() {
        if visited_elems.contains_key(uuid) {
            return Ok(());
        }
        visited_elems.insert(uuid.to_string(), true);
        if let Some(el) = elem_map.get(uuid) {
            if is_active_cube(el) {
                cubes.push(convert_element(el, parent_group, tex_id_map, textures.len())?);
            } else if is_active_mesh(el) {
                meshes.push(convert_mesh_element(
                    el,
                    parent_group,
                    tex_id_map,
                    textures,
                    materials,
                    mat_cache,
                )?);
            }
        }
        return Ok(());
    }

    let Some(obj) = node.as_object() else {
        return Ok(());
    };
    let uuid = obj
        .get("uuid")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let (name, origin, rotation, visible, export) = if let Some(rg) = group_map.get(&uuid) {
        (
            rg.name.clone(),
            rg.origin,
            rg.rotation,
            rg.visibility,
            rg.export,
        )
    } else {
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("group")
            .to_string();
        let origin = parse_vec3_opt(obj.get("origin")).unwrap_or([0.0; 3]);
        let rotation = parse_vec3_opt(obj.get("rotation")).unwrap_or([0.0; 3]);
        let visible = obj
            .get("visibility")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let export = obj.get("export").and_then(|v| v.as_bool()).unwrap_or(true);
        (name, origin, rotation, visible, export)
    };

    if !visible || !export {
        return Ok(());
    }

    let g_idx = groups.len();
    groups.push(Group {
        name,
        parent: parent_group,
        origin,
        rotation,
    });
    if !uuid.is_empty() {
        group_uuid_to_idx.insert(uuid, g_idx);
    }

    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        for child in children {
            walk_outliner(
                child,
                Some(g_idx),
                group_map,
                elem_map,
                tex_id_map,
                textures,
                groups,
                cubes,
                meshes,
                materials,
                mat_cache,
                group_uuid_to_idx,
                visited_elems,
            )?;
        }
    }

    Ok(())
}

fn is_active_cube(el: &RawElement) -> bool {
    (el.kind.is_empty() || el.kind == "cube")
        && el.visibility.unwrap_or(true)
        && el.export.unwrap_or(true)
}

fn is_active_mesh(el: &RawElement) -> bool {
    el.kind == "mesh" && el.visibility.unwrap_or(true) && el.export.unwrap_or(true)
}

fn convert_mesh_element(
    el: &RawElement,
    parent_group: Option<usize>,
    tex_id_map: &HashMap<String, usize>,
    textures: &[Texture],
    materials: &mut Vec<MaterialSpec>,
    mat_cache: &mut HashMap<[u8; 4], usize>,
) -> Result<MeshPart, String> {
    let smooth = el.shading.as_deref() == Some("smooth");

    let mut vert_map: HashMap<String, u32> = HashMap::new();
    let mut raw_verts: Vec<[f64; 3]> = Vec::new();
    let mut raw_tris: Vec<[u32; 3]> = Vec::new();
    let mut tri_uvs: Vec<[[f32; 2]; 3]> = Vec::new();
    let mut mesh_tex_idx: Option<usize> = None;
    let mut multi_tex = false;
    let mut uv_min = [f32::INFINITY; 2];
    let mut uv_max = [f32::NEG_INFINITY; 2];

    let mut face_keys: Vec<&String> = el.faces.keys().collect();
    face_keys.sort();

    let mut sampled_rgba: Option<[u8; 4]> = None;

    for fk in face_keys {
        let fval = &el.faces[fk];
        let face_ti = resolve_texture(
            fval.get("texture").unwrap_or(&Value::Null),
            tex_id_map,
            textures.len(),
        );
        if let Some(ti) = face_ti {
            match mesh_tex_idx {
                None => mesh_tex_idx = Some(ti),
                Some(prev) if prev != ti => multi_tex = true,
                _ => {}
            }
        }
        if sampled_rgba.is_none() {
            if let Some(ti) = face_ti {
                if let Some(uv_obj) = fval.get("uv").and_then(|u| u.as_object()) {
                    let mut sum_u = 0.0;
                    let mut sum_v = 0.0;
                    let mut cnt = 0usize;
                    for uv_val in uv_obj.values() {
                        if let Some(arr) = uv_val.as_array() {
                            if arr.len() >= 2 {
                                if let (Some(u), Some(v)) = (arr[0].as_f64(), arr[1].as_f64()) {
                                    sum_u += u;
                                    sum_v += v;
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    if cnt > 0 && ti < textures.len() {
                        let tex = &textures[ti];
                        if tex.width > 0 && tex.height > 0 {
                            let u = sum_u / cnt as f64;
                            let v = sum_v / cnt as f64;
                            let px = ((u / tex.uv_width.max(1.0)).clamp(0.0, 0.999_999)
                                * tex.width as f64)
                                .floor() as usize;
                            let py = ((v / tex.uv_height.max(1.0)).clamp(0.0, 0.999_999)
                                * tex.height as f64)
                                .floor() as usize;
                            let idx = (py * tex.width as usize + px) * 4;
                            sampled_rgba = Some([
                                tex.rgba.pixels[idx],
                                tex.rgba.pixels[idx + 1],
                                tex.rgba.pixels[idx + 2],
                                tex.rgba.pixels[idx + 3],
                            ]);
                        }
                    }
                }
            }
        }

        let Some(v_arr) = fval.get("vertices").and_then(|v| v.as_array()) else {
            continue;
        };
        if v_arr.len() < 3 {
            continue;
        }
        let uv_obj = fval.get("uv").and_then(|u| u.as_object());
        let (uv_w, uv_h) = face_ti
            .and_then(|ti| textures.get(ti))
            .map(|t| (t.uv_width.max(1.0), t.uv_height.max(1.0)))
            .unwrap_or((16.0, 16.0));
        let mut poly_idx: Vec<u32> = Vec::with_capacity(v_arr.len());
        let mut poly_uv: Vec<[f32; 2]> = Vec::with_capacity(v_arr.len());
        let mut valid_face = true;
        for vref in v_arr {
            let Some(vname) = vref.as_str() else {
                valid_face = false;
                break;
            };
            if let Some(&idx) = vert_map.get(vname) {
                poly_idx.push(idx);
            } else if let Some(&local) = el.vertices.get(vname) {
                let idx = raw_verts.len() as u32;
                raw_verts.push([
                    el.origin[0] + local[0],
                    el.origin[1] + local[1],
                    el.origin[2] + local[2],
                ]);
                vert_map.insert(vname.to_string(), idx);
                poly_idx.push(idx);
            } else {
                valid_face = false;
                break;
            }
            let uv_pt = uv_obj
                .and_then(|m| m.get(vname))
                .and_then(|v| v.as_array())
                .filter(|a| a.len() >= 2)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]))
                .map(|[u, v]| [(u / uv_w) as f32, (v / uv_h) as f32])
                .unwrap_or([0.0, 0.0]);
            uv_min[0] = uv_min[0].min(uv_pt[0]);
            uv_min[1] = uv_min[1].min(uv_pt[1]);
            uv_max[0] = uv_max[0].max(uv_pt[0]);
            uv_max[1] = uv_max[1].max(uv_pt[1]);
            poly_uv.push(uv_pt);
        }
        if !valid_face || poly_idx.len() < 3 {
            continue;
        }
        for k in 1..(poly_idx.len() - 1) {
            raw_tris.push([poly_idx[0], poly_idx[k], poly_idx[k + 1]]);
            tri_uvs.push([poly_uv[0], poly_uv[k], poly_uv[k + 1]]);
        }
    }

    let rgba = sampled_rgba.unwrap_or([204, 204, 204, 255]);
    let mat_idx = if let Some(&existing) = mat_cache.get(&rgba) {
        existing
    } else {
        let idx = materials.len();
        materials.push(MaterialSpec {
            name: format!("mat_{idx}"),
            color: rgba,
            metallic: 0.0,
            roughness: 0.75,
            emissive: [0, 0, 0],
            emissive_strength: 0.0,
        });
        mat_cache.insert(rgba, idx);
        idx
    };

    let raw_mesh = RawMesh {
        verts: raw_verts,
        tris: raw_tris,
    };
    let (base_pos, base_nrm, base_idx) = finalize_mesh(&raw_mesh, el.origin, smooth);

    let uv_span = (uv_max[0] - uv_min[0]).max(uv_max[1] - uv_min[1]);
    let (positions, normals, indices, uvs, texture) = if !multi_tex
        && mesh_tex_idx.is_some()
        && uv_span > 1e-3
        && base_idx.len() == tri_uvs.len() * 3
    {
        let mut pos = Vec::with_capacity(base_idx.len());
        let mut nrm = Vec::with_capacity(base_idx.len());
        let mut uvs_out = Vec::with_capacity(base_idx.len());
        let mut idx = Vec::with_capacity(base_idx.len());
        for (ti, tri) in base_idx.chunks_exact(3).enumerate() {
            for c in 0..3 {
                let vi = tri[c] as usize;
                idx.push(pos.len() as u32);
                pos.push(base_pos[vi]);
                nrm.push(base_nrm[vi]);
                uvs_out.push(tri_uvs[ti][c]);
            }
        }
        (pos, nrm, idx, Some(uvs_out), mesh_tex_idx)
    } else {
        (base_pos, base_nrm, base_idx, None, None)
    };

    Ok(MeshPart {
        name: if el.name.is_empty() {
            "mesh".to_string()
        } else {
            el.name.clone()
        },
        parent_group,
        origin: el.origin,
        rotation: el.rotation,
        material: mat_idx,
        smooth,
        positions,
        normals,
        indices,
        uvs,
        texture,
    })
}

fn convert_element(
    el: &RawElement,
    parent_group: Option<usize>,
    tex_id_map: &HashMap<String, usize>,
    tex_count: usize,
) -> Result<Cube, String> {
    let mut faces: [Option<Face>; 6] = [None; 6];
    let face_keys = [
        ("east", FaceDir::East),
        ("west", FaceDir::West),
        ("up", FaceDir::Up),
        ("down", FaceDir::Down),
        ("south", FaceDir::South),
        ("north", FaceDir::North),
    ];

    for (key, dir) in face_keys {
        if let Some(fval) = el.faces.get(key) {
            if let Ok(rf) = serde_json::from_value::<RawFace>(fval.clone()) {
                if let Some(tex_idx) = resolve_texture(&rf.texture, tex_id_map, tex_count) {
                    let rot_i = rf.rotation.unwrap_or(0.0).round() as i32;
                    let rot = rot_i.rem_euclid(360) as u16;
                    faces[dir as usize] = Some(Face {
                        uv: rf.uv,
                        texture: tex_idx,
                        rotation: rot,
                    });
                }
            }
        }
    }

    Ok(Cube {
        name: if el.name.is_empty() {
            "cube".to_string()
        } else {
            el.name.clone()
        },
        parent_group,
        from: el.from,
        to: el.to,
        origin: el.origin,
        rotation: el.rotation,
        inflate: el.inflate.unwrap_or(0.0),
        faces,
        palette_key: None,
        pbr: None,
    })
}

fn resolve_texture(
    val: &Value,
    tex_id_map: &HashMap<String, usize>,
    tex_count: usize,
) -> Option<usize> {
    match val {
        Value::Null => None,
        Value::Number(n) => n.as_u64().map(|i| i as usize).filter(|&i| i < tex_count),
        Value::String(s) => tex_id_map
            .get(s)
            .copied()
            .or_else(|| s.parse::<usize>().ok().filter(|&i| i < tex_count)),
        _ => None,
    }
}

fn strip_data_uri(src: &str) -> &str {
    if let Some(pos) = src.find("base64,") {
        &src[pos + "base64,".len()..]
    } else {
        src
    }
}

fn parse_num_value(v: &Value) -> Result<f64, String> {
    match v {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| "invalid numeric animation value".to_string()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(0.0)
            } else {
                trimmed
                    .parse::<f64>()
                    .map_err(|e| format!("non-numeric animation expression '{trimmed}': {e}"))
            }
        }
        Value::Null => Ok(0.0),
        _ => Err(format!("unexpected animation value type: {v}")),
    }
}

fn parse_vec3_opt(v: Option<&Value>) -> Option<[f64; 3]> {
    let arr = v?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_f64().unwrap_or(0.0),
        arr[1].as_f64().unwrap_or(0.0),
        arr[2].as_f64().unwrap_or(0.0),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::encode_png;

    #[test]
    fn test_parse_minimal_bbmodel() {
        let png = encode_png(16, 16, &vec![255u8; 16 * 16 * 4]).unwrap();
        let b64 = simple_b64(&png);
        let bb = format!(
            r#"{{
                "meta": {{"format_version": "5.0", "model_format": "free", "box_uv": false}},
                "name": "tiny",
                "resolution": {{"width": 16, "height": 16}},
                "elements": [{{
                    "name": "box",
                    "type": "cube",
                    "uuid": "c1",
                    "from": [-4, 0, -4],
                    "to": [4, 8, 4],
                    "origin": [0, 4, 0],
                    "faces": {{
                        "north": {{"uv": [0, 0, 8, 8], "texture": 0}},
                        "south": {{"uv": [0, 0, 8, 8], "texture": 0}},
                        "east":  {{"uv": [0, 0, 8, 8], "texture": 0}},
                        "west":  {{"uv": [0, 0, 8, 8], "texture": 0}},
                        "up":    {{"uv": [0, 0, 8, 8], "texture": 0}},
                        "down":  {{"uv": [0, 0, 8, 8], "texture": 0}}
                    }}
                }}],
                "groups": [{{"name": "root", "uuid": "g1", "origin": [0, 0, 0], "rotation": [0, 0, 0]}}],
                "outliner": [{{"uuid": "g1", "children": ["c1"]}}],
                "textures": [{{"name": "tex.png", "id": "0", "width": 16, "height": 16, "uv_width": 16, "uv_height": 16, "source": "data:image/png;base64,{b64}"}}],
                "animations": []
            }}"#
        );
        let model = parse_bbmodel(&bb).unwrap();
        assert_eq!(model.name, "tiny");
        assert_eq!(model.groups.len(), 1);
        assert_eq!(model.cubes.len(), 1);
        assert_eq!(model.textures.len(), 1);
        assert_eq!(model.cubes[0].parent_group, Some(0));

        // Round-trip export_bbmodel -> parse_bbmodel
        let exported = export_bbmodel(&model).unwrap();
        let model2 = parse_bbmodel(&exported).unwrap();
        assert_eq!(model2.name, model.name);
        assert_eq!(model2.groups.len(), model.groups.len());
        assert_eq!(model2.cubes.len(), model.cubes.len());
        assert_eq!(model2.textures.len(), model.textures.len());
    }

    #[test]
    fn test_bbmodel_mesh_export_and_roundtrip() {
        let src = r##"{
            "name": "hybrid_toy",
            "palette": { "red": "#c82828", "gold": "#e9c35b", "blue": "#395c98" },
            "groups": [{ "name": "root", "pivot": [0, 0, 0] }],
            "parts": [
                { "name": "base", "group": "root", "from": [-3, 0, -3], "size": [6, 2, 6], "color": "blue" },
                { "name": "body", "group": "root", "shape": "lathe", "pos": [0, 2, 0], "profile": [[3,0],[2.5,4],[0,5]], "seg": 8, "color": "red" },
                { "name": "orb", "group": "root", "shape": "sphere", "pos": [0, 8, 0], "r": 1.4, "seg": 8, "rings": 4, "smooth": true, "color": "gold" }
            ],
            "animations": [{
                "name": "spin", "length": 1.0, "loop": "loop",
                "tracks": { "root": { "rot": [[0,[0,0,0]], [1,[0,360,0]]] } }
            }]
        }"##;
        let model = crate::input::parse_ai_json(src, false).unwrap();
        assert_eq!(model.cubes.len(), 1);
        assert_eq!(model.meshes.len(), 2);

        let exported = export_bbmodel(&model).unwrap();
        assert!(exported.contains("\"type\": \"mesh\""));
        assert!(exported.contains("\"vertices\""));
        assert!(exported.contains("\"faces\""));
        assert!(exported.contains("\"materials.png\""));

        let rt = parse_bbmodel(&exported).unwrap();
        assert_eq!(rt.name, model.name);
        assert_eq!(rt.groups.len(), model.groups.len());
        assert_eq!(rt.cubes.len(), model.cubes.len());
        assert_eq!(rt.meshes.len(), model.meshes.len());
        assert_eq!(rt.animations.len(), model.animations.len());
        let tris_orig: usize = model.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let tris_rt: usize = rt.meshes.iter().map(|m| m.indices.len() / 3).sum();
        assert_eq!(tris_rt, tris_orig);

        let glb = crate::glb::export_glb(&rt).unwrap();
        assert!(glb.starts_with(b"glTF"));
    }

    fn simple_b64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }
}
