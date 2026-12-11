//! glTF 2.0 `.glb` binary exporter supporting Box-UV cubes and procedural PBR meshes.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::codec::srgb8_to_linear;
use crate::math::{euler_deg_zyx_to_quat, Quat};
use crate::model::{eval_track_value, AnimChannel, AnimInterp, FaceDir, MaterialSpec, Model};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;
const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

struct BinBuilder {
    buf: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn push_bytes(&mut self, data: &[u8], target: Option<u32>) -> usize {
        while !self.buf.len().is_multiple_of(4) {
            self.buf.push(0);
        }
        let byte_offset = self.buf.len();
        self.buf.extend_from_slice(data);
        let byte_length = data.len();

        let mut bv = json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
        });
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        let idx = self.buffer_views.len();
        self.buffer_views.push(bv);
        idx
    }

    fn push_f32_vec3(&mut self, items: &[[f32; 3]], target: Option<u32>, with_minmax: bool) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 12);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in items {
            for i in 0..3 {
                min[i] = min[i].min(v[i]);
                max[i] = max[i].max(v[i]);
                bytes.extend_from_slice(&v[i].to_le_bytes());
            }
        }
        let bv = self.push_bytes(&bytes, target);
        let mut acc = json!({
            "bufferView": bv,
            "componentType": COMP_FLOAT,
            "count": items.len(),
            "type": "VEC3",
        });
        if with_minmax && !items.is_empty() {
            acc["min"] = json!(min);
            acc["max"] = json!(max);
        }
        let idx = self.accessors.len();
        self.accessors.push(acc);
        idx
    }

    fn push_f32_vec2(&mut self, items: &[[f32; 2]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 8);
        for v in items {
            bytes.extend_from_slice(&v[0].to_le_bytes());
            bytes.extend_from_slice(&v[1].to_le_bytes());
        }
        let bv = self.push_bytes(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_FLOAT,
            "count": items.len(),
            "type": "VEC2",
        }));
        idx
    }

    fn push_f32_vec4(&mut self, items: &[[f32; 4]]) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 16);
        for v in items {
            for c in v {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bv = self.push_bytes(&bytes, None);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_FLOAT,
            "count": items.len(),
            "type": "VEC4",
        }));
        idx
    }

    fn push_f32_scalar(&mut self, items: &[f32], with_minmax: bool) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 4);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in items {
            min = min.min(v);
            max = max.max(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.push_bytes(&bytes, None);
        let mut acc = json!({
            "bufferView": bv,
            "componentType": COMP_FLOAT,
            "count": items.len(),
            "type": "SCALAR",
        });
        if with_minmax && !items.is_empty() {
            acc["min"] = json!([min]);
            acc["max"] = json!([max]);
        }
        let idx = self.accessors.len();
        self.accessors.push(acc);
        idx
    }

    fn push_u16_scalar(&mut self, items: &[u16], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 2);
        for &v in items {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.push_bytes(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_UNSIGNED_SHORT,
            "count": items.len(),
            "type": "SCALAR",
        }));
        idx
    }

    fn push_u32_scalar(&mut self, items: &[u32], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(items.len() * 4);
        for &v in items {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let bv = self.push_bytes(&bytes, target);
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_UNSIGNED_INT,
            "count": items.len(),
            "type": "SCALAR",
        }));
        idx
    }
}

/// Exports `Model` to a glTF 2.0 `.glb` binary byte vector.
/// True when a cube face's atlas rectangle holds any see-through texel: alpha at or above
/// the MASK cutoff (13) but below fully opaque (255), e.g. a `#rrggbbaa` glass color.
pub(crate) fn face_is_translucent(model: &Model, face: &crate::model::Face) -> bool {
    let Some(tex) = model.textures.get(face.texture) else {
        return false;
    };
    if tex.width == 0 || tex.height == 0 || tex.uv_width <= 0.0 || tex.uv_height <= 0.0 {
        return false;
    }
    let sx = tex.width as f64 / tex.uv_width;
    let sy = tex.height as f64 / tex.uv_height;
    let x0 = (face.uv[0].min(face.uv[2]) * sx).floor().max(0.0) as usize;
    let x1 = ((face.uv[0].max(face.uv[2]) * sx).ceil() as usize).min(tex.width as usize);
    let y0 = (face.uv[1].min(face.uv[3]) * sy).floor().max(0.0) as usize;
    let y1 = ((face.uv[1].max(face.uv[3]) * sy).ceil() as usize).min(tex.height as usize);
    let w = tex.width as usize;
    (y0..y1).any(|y| {
        (x0..x1).any(|x| {
            let a = tex.rgba.pixels[(y * w + x) * 4 + 3];
            (13..255).contains(&a)
        })
    })
}

/// True when every texel in the pixel box `[x0, x1) x [y0, y1)` of `tex` is fully opaque.
fn texels_opaque(tex: &crate::model::Texture, x0: usize, x1: usize, y0: usize, y1: usize) -> bool {
    let w = tex.width as usize;
    (y0..y1).all(|y| (x0..x1).all(|x| tex.rgba.pixels[(y * w + x) * 4 + 3] == 255))
}

/// True when a cube face's paint has no see-through or cut-out texel.
fn face_is_opaque(model: &Model, face: &crate::model::Face) -> bool {
    let Some(tex) = model.textures.get(face.texture) else {
        return false;
    };
    if tex.width == 0 || tex.height == 0 || tex.uv_width <= 0.0 || tex.uv_height <= 0.0 {
        return false;
    }
    let sx = tex.width as f64 / tex.uv_width;
    let sy = tex.height as f64 / tex.uv_height;
    let x0 = (face.uv[0].min(face.uv[2]) * sx).floor().max(0.0) as usize;
    let x1 = ((face.uv[0].max(face.uv[2]) * sx).ceil() as usize).min(tex.width as usize);
    let y0 = (face.uv[1].min(face.uv[3]) * sy).floor().max(0.0) as usize;
    let y1 = ((face.uv[1].max(face.uv[3]) * sy).ceil() as usize).min(tex.height as usize);
    texels_opaque(tex, x0, x1, y0, y1)
}

/// True when the mesh is a closed surface: every edge (matched by position) is shared by
/// exactly two triangles, so drawing only the front faces never shows a hole.
fn mesh_is_closed(positions: &[[f32; 3]], indices: &[u32]) -> bool {
    let key = |i: u32| {
        let p = positions[i as usize];
        [
            (p[0] * 1.0e5).round() as i64,
            (p[1] * 1.0e5).round() as i64,
            (p[2] * 1.0e5).round() as i64,
        ]
    };
    let mut edges: std::collections::HashMap<([i64; 3], [i64; 3]), u32> = std::collections::HashMap::new();
    for t in indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (ka, kb) = (key(a), key(b));
            if ka == kb {
                continue;
            }
            let e = if ka < kb { (ka, kb) } else { (kb, ka) };
            *edges.entry(e).or_insert(0) += 1;
        }
    }
    !edges.is_empty() && edges.values().all(|&c| c == 2)
}

/// True when the texels each triangle of a textured mesh samples (box around its three
/// UVs) are all opaque.
fn mesh_uvs_opaque(tex: &crate::model::Texture, uvs: &[[f32; 2]], indices: &[u32]) -> bool {
    if uvs.is_empty() || tex.width == 0 || tex.height == 0 {
        return false;
    }
    let (w, h) = (tex.width as f32, tex.height as f32);
    indices.chunks_exact(3).all(|t| {
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &i in t {
            let uv = uvs[i as usize];
            u0 = u0.min(uv[0]);
            u1 = u1.max(uv[0]);
            v0 = v0.min(uv[1]);
            v1 = v1.max(uv[1]);
        }
        let x0 = (u0 * w).floor().max(0.0) as usize;
        let x1 = ((u1 * w).ceil() as usize).min(tex.width as usize);
        let y0 = (v0 * h).floor().max(0.0) as usize;
        let y1 = ((v1 * h).ceil() as usize).min(tex.height as usize);
        texels_opaque(tex, x0, x1, y0, y1)
    })
}

/// glTF `emissiveFactor` for a palette color with a glow (same rule for meshes and cubes).
fn emissive_factor(mat: &MaterialSpec) -> Option<[f32; 3]> {
    if mat.emissive_strength > 0.0 && mat.emissive != [0, 0, 0] {
        Some([
            (srgb8_to_linear(mat.emissive[0]) * mat.emissive_strength).clamp(0.0, 1.0),
            (srgb8_to_linear(mat.emissive[1]) * mat.emissive_strength).clamp(0.0, 1.0),
            (srgb8_to_linear(mat.emissive[2]) * mat.emissive_strength).clamp(0.0, 1.0),
        ])
    } else {
        None
    }
}

/// Key that identifies one set of PBR settings (palette entries with equal settings share).
fn pbr_key(mat: &MaterialSpec) -> String {
    format!(
        "{:.4}/{:.4}/{:?}/{:.4}",
        mat.metallic, mat.roughness, mat.emissive, mat.emissive_strength
    )
}

/// Text for glTF `asset.copyright`: "author, license" (either one alone when only one is set).
pub fn copyright_text(model: &Model) -> Option<String> {
    match (&model.author, &model.license) {
        (Some(a), Some(l)) => Some(format!("{a}, {l}")),
        (Some(a), None) => Some(a.clone()),
        (None, Some(l)) => Some(l.clone()),
        (None, None) => None,
    }
}

pub fn export_glb(model: &Model) -> Result<Vec<u8>, String> {
    let mut bin = BinBuilder::new();

    // 1. Textured materials (0..T) + procedural PBR materials (T..T+M)
    let mut images = Vec::with_capacity(model.textures.len());
    let mut textures = Vec::with_capacity(model.textures.len());
    let mut materials = Vec::with_capacity(model.textures.len() + model.materials.len() + 1);
    let has_linear = model.textures.iter().any(|t| t.linear_filter);
    let samplers = if model.textures.is_empty() {
        Vec::new()
    } else if has_linear {
        vec![
            json!({
                "magFilter": 9728,
                "minFilter": 9728,
                "wrapS": 33071,
                "wrapT": 33071,
            }),
            json!({
                "magFilter": 9729,
                "minFilter": 9729,
                "wrapS": 33071,
                "wrapT": 33071,
            }),
        ]
    } else {
        vec![json!({
            "magFilter": 9728,
            "minFilter": 9728,
            "wrapS": 33071,
            "wrapT": 33071,
        })]
    };

    for (ti, tex) in model.textures.iter().enumerate() {
        let bv = bin.push_bytes(&tex.png_bytes, None);
        images.push(json!({
            "mimeType": "image/png",
            "bufferView": bv,
        }));
        textures.push(json!({
            "sampler": if tex.linear_filter { 1 } else { 0 },
            "source": ti,
            "name": tex.name,
        }));
        if tex.linear_filter {
            materials.push(json!({
                "pbrMetallicRoughness": {
                    "metallicFactor": 0,
                    "roughnessFactor": 0.85,
                    "baseColorTexture": { "index": ti },
                },
                "doubleSided": false,
            }));
        } else {
            materials.push(json!({
                "pbrMetallicRoughness": {
                    "metallicFactor": 0,
                    "roughnessFactor": 1,
                    "baseColorTexture": { "index": ti },
                },
                "alphaMode": "MASK",
                "alphaCutoff": 0.05,
                "doubleSided": true,
            }));
        }
    }

    let mat_offset = materials.len();
    for mat in &model.materials {
        let base_factor = [
            srgb8_to_linear(mat.color[0]),
            srgb8_to_linear(mat.color[1]),
            srgb8_to_linear(mat.color[2]),
            mat.color[3] as f32 / 255.0,
        ];
        let mut mjson = json!({
            "name": mat.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": base_factor,
                "metallicFactor": mat.metallic,
                "roughnessFactor": mat.roughness,
            },
            "doubleSided": false,
        });
        if mat.color[3] < 255 {
            mjson["alphaMode"] = json!("BLEND");
        }
        if let Some(ef) = emissive_factor(mat) {
            mjson["emissiveFactor"] = json!(ef);
        }
        materials.push(mjson);
    }

    let has_fallback_cube_mat = model.textures.is_empty();
    if materials.is_empty() {
        materials.push(json!({
            "pbrMetallicRoughness": {
                "metallicFactor": 0,
                "roughnessFactor": 1,
                "baseColorFactor": [0.6, 0.6, 0.6, 1.0],
            },
            "doubleSided": true,
        }));
    }

    // Translucent cube faces (texel alpha between the MASK cutoff and 255) get a BLEND
    // material per atlas, appended after all other materials so existing indices stay put.
    let mut blend_mat_of_tex: BTreeMap<usize, usize> = BTreeMap::new();
    if !has_fallback_cube_mat {
        for cube in &model.cubes {
            for face in cube.faces.iter().flatten() {
                if !blend_mat_of_tex.contains_key(&face.texture) && face_is_translucent(model, face) {
                    let ti = face.texture;
                    blend_mat_of_tex.insert(ti, materials.len());
                    materials.push(json!({
                        "name": format!("atlas{ti}_translucent"),
                        "pbrMetallicRoughness": {
                            "metallicFactor": 0,
                            "roughnessFactor": 1,
                            "baseColorTexture": { "index": ti },
                        },
                        "alphaMode": "BLEND",
                        "doubleSided": true,
                    }));
                }
            }
        }
    }

    // Atlas materials that carry a part color's metallic / roughness / glow. A plain cube
    // (and a patterned extrude) draws from the shared atlas texture; when its own color has
    // PBR settings in the palette, it gets a copy of the atlas material with those settings.
    let mut pbr_variant_of: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut atlas_pbr_material = |materials: &mut Vec<Value>, base_mat: usize, spec: &MaterialSpec| -> usize {
        let key = (base_mat, pbr_key(spec));
        if let Some(&mi) = pbr_variant_of.get(&key) {
            return mi;
        }
        let mut mj = materials[base_mat].clone();
        let base_name = mj
            .get("name")
            .and_then(|n| n.as_str())
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("atlas{base_mat}"));
        mj["name"] = json!(format!("{base_name}_{}", spec.name));
        mj["pbrMetallicRoughness"]["metallicFactor"] = json!(spec.metallic);
        mj["pbrMetallicRoughness"]["roughnessFactor"] = json!(spec.roughness);
        if let Some(ef) = emissive_factor(spec) {
            mj["emissiveFactor"] = json!(ef);
        }
        let mi = materials.len();
        materials.push(mj);
        pbr_variant_of.insert(key, mi);
        mi
    };

    // A closed, fully opaque textured part does not need the atlas material's cut-out
    // (MASK) and two-sided drawing: it gets an OPAQUE, one-sided copy, lighter for engines.
    let mut opaque_variant_of: BTreeMap<usize, usize> = BTreeMap::new();
    let mut atlas_opaque_material = |materials: &mut Vec<Value>, base_mat: usize| -> usize {
        if materials[base_mat].get("alphaMode").and_then(|a| a.as_str()) != Some("MASK") {
            return base_mat;
        }
        if let Some(&mi) = opaque_variant_of.get(&base_mat) {
            return mi;
        }
        let mut mj = materials[base_mat].clone();
        if let Some(o) = mj.as_object_mut() {
            o.remove("alphaMode");
            o.remove("alphaCutoff");
            o.insert("doubleSided".to_string(), json!(false));
            let base_name = o
                .get("name")
                .and_then(|n| n.as_str())
                .map(|n| n.to_string())
                .unwrap_or_else(|| format!("atlas{base_mat}"));
            o.insert("name".to_string(), json!(format!("{base_name}_opaque")));
        }
        let mi = materials.len();
        materials.push(mj);
        opaque_variant_of.insert(base_mat, mi);
        mi
    };

    // 2. Meshes: Box-UV cubes + Procedural low-poly MeshParts
    let mut meshes: Vec<Value> = Vec::new();
    let mut cube_to_mesh: Vec<Option<usize>> = vec![None; model.cubes.len()];

    for (ci, cube) in model.cubes.iter().enumerate() {
        if !cube.has_visible_faces() {
            continue;
        }
        let (min_m, max_m) = cube.local_bounds_m();
        let [x1, y1, z1] = min_m;
        let [x2, y2, z2] = max_m;

        let mut by_tex: BTreeMap<(usize, bool), Vec<(FaceDir, crate::model::Face)>> = BTreeMap::new();
        for dir in FaceDir::ALL {
            if let Some(face) = cube.faces[dir as usize] {
                let translucent = blend_mat_of_tex.contains_key(&face.texture)
                    && face_is_translucent(model, &face);
                by_tex.entry((face.texture, translucent)).or_default().push((dir, face));
            }
        }

        let closed = cube.faces.iter().all(|f| f.is_some());
        let mut primitives = Vec::with_capacity(by_tex.len());
        for ((tex_idx, translucent), face_list) in by_tex {
            let opaque = closed && !translucent && face_list.iter().all(|(_, f)| face_is_opaque(model, f));
            let (uv_w, uv_h) = model
                .textures
                .get(tex_idx)
                .map(|t| (t.uv_width, t.uv_height))
                .unwrap_or((model.resolution[0] as f64, model.resolution[1] as f64));

            let mut positions: Vec<[f32; 3]> = Vec::with_capacity(face_list.len() * 4);
            let mut normals: Vec<[f32; 3]> = Vec::with_capacity(face_list.len() * 4);
            let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(face_list.len() * 4);
            let mut indices: Vec<u16> = Vec::with_capacity(face_list.len() * 6);

            for (fi, (dir, face)) in face_list.into_iter().enumerate() {
                let corners = dir.corners(x1, y1, z1, x2, y2, z2);
                let nrm = dir.normal();
                let uv_corners = face.normalized_uv_corners(uv_w, uv_h);
                let base = (fi * 4) as u16;

                for k in 0..4 {
                    positions.push([
                        corners[k][0] as f32,
                        corners[k][1] as f32,
                        corners[k][2] as f32,
                    ]);
                    normals.push([nrm[0] as f32, nrm[1] as f32, nrm[2] as f32]);
                    uvs.push([uv_corners[k][0] as f32, uv_corners[k][1] as f32]);
                }
                indices.extend_from_slice(&[base, base + 2, base + 1, base + 2, base + 3, base + 1]);
            }

            let pos_acc = bin.push_f32_vec3(&positions, Some(TARGET_ARRAY_BUFFER), true);
            let nrm_acc = bin.push_f32_vec3(&normals, Some(TARGET_ARRAY_BUFFER), false);
            let uv_acc = bin.push_f32_vec2(&uvs, Some(TARGET_ARRAY_BUFFER));
            let idx_acc = bin.push_u16_scalar(&indices, Some(TARGET_ELEMENT_ARRAY_BUFFER));

            let mut mat_idx = if has_fallback_cube_mat {
                0
            } else if translucent {
                blend_mat_of_tex[&tex_idx]
            } else {
                tex_idx
            };
            if !has_fallback_cube_mat && opaque {
                mat_idx = atlas_opaque_material(&mut materials, mat_idx);
            }
            if let (false, Some(spec)) = (has_fallback_cube_mat, cube.pbr.as_ref()) {
                mat_idx = atlas_pbr_material(&mut materials, mat_idx, spec);
            }
            primitives.push(json!({
                "mode": 4,
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                },
                "indices": idx_acc,
                "material": mat_idx,
            }));
        }

        let mesh_idx = meshes.len();
        meshes.push(json!({ "primitives": primitives }));
        cube_to_mesh[ci] = Some(mesh_idx);
    }

    let mut mesh_part_to_gltf_mesh: Vec<usize> = Vec::with_capacity(model.meshes.len());
    for mp in &model.meshes {
        let pos_acc = bin.push_f32_vec3(&mp.positions, Some(TARGET_ARRAY_BUFFER), true);
        let nrm_acc = bin.push_f32_vec3(&mp.normals, Some(TARGET_ARRAY_BUFFER), false);
        let idx_acc = if mp.positions.len() <= u16::MAX as usize {
            let u16_idx: Vec<u16> = mp.indices.iter().map(|&i| i as u16).collect();
            bin.push_u16_scalar(&u16_idx, Some(TARGET_ELEMENT_ARRAY_BUFFER))
        } else {
            bin.push_u32_scalar(&mp.indices, Some(TARGET_ELEMENT_ARRAY_BUFFER))
        };
        let mesh_idx = meshes.len();
        if let (Some(uvs), Some(tex_idx)) = (&mp.uvs, mp.texture) {
            if uvs.len() == mp.positions.len() && tex_idx < model.textures.len() {
                let uv_acc = bin.push_f32_vec2(uvs, Some(TARGET_ARRAY_BUFFER));
                let mut mat_idx = tex_idx;
                if mesh_uvs_opaque(&model.textures[tex_idx], uvs, &mp.indices) && mesh_is_closed(&mp.positions, &mp.indices) {
                    mat_idx = atlas_opaque_material(&mut materials, mat_idx);
                }
                if let Some(spec) = model.materials.get(mp.material).filter(|m| m.has_pbr()) {
                    mat_idx = atlas_pbr_material(&mut materials, tex_idx, spec);
                }
                meshes.push(json!({
                    "primitives": [{
                        "mode": 4,
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "TEXCOORD_0": uv_acc,
                        },
                        "indices": idx_acc,
                        "material": mat_idx,
                    }]
                }));
                mesh_part_to_gltf_mesh.push(mesh_idx);
                continue;
            }
        }
        meshes.push(json!({
            "primitives": [{
                "mode": 4,
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                },
                "indices": idx_acc,
                "material": mat_offset + mp.material,
            }]
        }));
        mesh_part_to_gltf_mesh.push(mesh_idx);
    }

    // 3. Nodes & Scene Hierarchy
    let mut nodes: Vec<Value> = Vec::new();
    let mut group_children: Vec<Vec<usize>> = vec![Vec::new(); model.groups.len()];
    let mut root_nodes: Vec<usize> = Vec::new();

    let mut group_node_idx = Vec::with_capacity(model.groups.len());
    for (gi, g) in model.groups.iter().enumerate() {
        let (t, q, _) = model.group_rest_trs(gi);
        let mut node = json!({ "name": g.name });
        if !is_zero_vec3(t.to_array()) {
            node["translation"] = json!([t.x, t.y, t.z]);
        }
        if !is_identity_quat(q) {
            node["rotation"] = json!([q.x, q.y, q.z, q.w]);
        }
        let ni = nodes.len();
        nodes.push(node);
        group_node_idx.push(ni);
        match g.parent {
            Some(p) => group_children[p].push(ni),
            None => root_nodes.push(ni),
        }
    }

    for (ci, cube) in model.cubes.iter().enumerate() {
        let Some(mesh_idx) = cube_to_mesh[ci] else {
            continue;
        };
        let (t, q, _) = model.cube_rest_trs(ci);
        let mut node = json!({
            "name": cube.name,
            "mesh": mesh_idx,
        });
        if !is_zero_vec3(t.to_array()) {
            node["translation"] = json!([t.x, t.y, t.z]);
        }
        if !is_identity_quat(q) {
            node["rotation"] = json!([q.x, q.y, q.z, q.w]);
        }
        let ni = nodes.len();
        nodes.push(node);
        match cube.parent_group {
            Some(p) => group_children[p].push(ni),
            None => root_nodes.push(ni),
        }
    }

    for (mi, mp) in model.meshes.iter().enumerate() {
        let mesh_idx = mesh_part_to_gltf_mesh[mi];
        let (t, q, _) = model.mesh_rest_trs(mi);
        let mut node = json!({
            "name": mp.name,
            "mesh": mesh_idx,
        });
        if !is_zero_vec3(t.to_array()) {
            node["translation"] = json!([t.x, t.y, t.z]);
        }
        if !is_identity_quat(q) {
            node["rotation"] = json!([q.x, q.y, q.z, q.w]);
        }
        let ni = nodes.len();
        nodes.push(node);
        match mp.parent_group {
            Some(p) => group_children[p].push(ni),
            None => root_nodes.push(ni),
        }
    }

    for (gi, children) in group_children.into_iter().enumerate() {
        if !children.is_empty() {
            nodes[group_node_idx[gi]]["children"] = json!(children);
        }
    }

    // 4. Animations
    let mut animations = Vec::with_capacity(model.animations.len());
    for anim in &model.animations {
        let mut channels = Vec::new();
        let mut samplers = Vec::new();

        for track in &anim.tracks {
            if track.keyframes.is_empty() {
                continue;
            }
            let node_idx = group_node_idx[track.group_index];
            let kfs = &track.keyframes;
            let has_catmull = kfs.iter().any(|k| k.interp == AnimInterp::CatmullRom);
            let all_step = kfs.iter().all(|k| k.interp == AnimInterp::Step);

            let mut times = build_sample_times(kfs, anim.length, anim.snapping, has_catmull);
            if track.channel == AnimChannel::Rotation && !all_step {
                times = refine_rotation_times(kfs, anim.loop_mode, anim.length, &times);
            }
            let input_f32: Vec<f32> = times.iter().map(|&t| t as f32).collect();
            let input_acc = bin.push_f32_scalar(&input_f32, true);

            let (base_t, base_q, _) = model.group_rest_trs(track.group_index);
            let (path, output_acc) = match track.channel {
                AnimChannel::Position => {
                    let vals: Vec<[f32; 3]> = times
                        .iter()
                        .map(|&t| {
                            let v = eval_track_value(kfs, anim.loop_mode, anim.length, t);
                            [
                                (base_t.x + v[0] / 16.0) as f32,
                                (base_t.y + v[1] / 16.0) as f32,
                                (base_t.z + v[2] / 16.0) as f32,
                            ]
                        })
                        .collect();
                    ("translation", bin.push_f32_vec3(&vals, None, false))
                }
                AnimChannel::Rotation => {
                    let mut prev_q: Option<Quat> = None;
                    let vals: Vec<[f32; 4]> = times
                        .iter()
                        .map(|&t| {
                            let v = eval_track_value(kfs, anim.loop_mode, anim.length, t);
                            let q_anim = euler_deg_zyx_to_quat(v[0], v[1], v[2]);
                            let mut q = base_q.mul(q_anim).normalize();
                            if let Some(pq) = prev_q {
                                if pq.dot(q) < 0.0 {
                                    q = q.negate();
                                }
                            }
                            prev_q = Some(q);
                            [q.x as f32, q.y as f32, q.z as f32, q.w as f32]
                        })
                        .collect();
                    ("rotation", bin.push_f32_vec4(&vals))
                }
                AnimChannel::Scale => {
                    let vals: Vec<[f32; 3]> = times
                        .iter()
                        .map(|&t| {
                            let v = eval_track_value(kfs, anim.loop_mode, anim.length, t);
                            [v[0] as f32, v[1] as f32, v[2] as f32]
                        })
                        .collect();
                    ("scale", bin.push_f32_vec3(&vals, None, false))
                }
            };

            let samp_idx = samplers.len();
            let gltf_interp = if all_step { "STEP" } else { "LINEAR" };
            samplers.push(json!({
                "input": input_acc,
                "interpolation": gltf_interp,
                "output": output_acc,
            }));
            channels.push(json!({
                "sampler": samp_idx,
                "target": {
                    "node": node_idx,
                    "path": path,
                },
            }));
        }

        if !channels.is_empty() {
            animations.push(json!({
                "name": anim.name,
                "channels": channels,
                "samplers": samplers,
            }));
        }
    }

    while !bin.buf.len().is_multiple_of(4) {
        bin.buf.push(0);
    }

    // Drop materials no primitive uses (the plain atlas material when every cube carries
    // its own PBR copy, or a palette color only used by a patterned extrude).
    let mut used = vec![false; materials.len()];
    for m in &meshes {
        for pr in m["primitives"].as_array().into_iter().flatten() {
            if let Some(mi) = pr["material"].as_u64() {
                used[mi as usize] = true;
            }
        }
    }
    if used.iter().any(|u| !u) && used.iter().any(|u| *u) {
        let mut remap = vec![0usize; materials.len()];
        let mut kept = Vec::with_capacity(materials.len());
        for (i, m) in materials.into_iter().enumerate() {
            if used[i] {
                remap[i] = kept.len();
                kept.push(m);
            }
        }
        materials = kept;
        for m in meshes.iter_mut() {
            if let Some(prims) = m["primitives"].as_array_mut() {
                for pr in prims {
                    if let Some(mi) = pr["material"].as_u64() {
                        pr["material"] = json!(remap[mi as usize]);
                    }
                }
            }
        }
    }

    let mut gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "hakobench",
        },
        "scene": 0,
        "scenes": [{
            "name": model.name,
            "nodes": root_nodes,
        }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "buffers": [{
            "byteLength": bin.buf.len(),
        }],
        "bufferViews": bin.buffer_views,
        "accessors": bin.accessors,
    });
    if let Some(c) = copyright_text(model) {
        gltf["asset"]["copyright"] = json!(c);
        let mut extras = serde_json::Map::new();
        if let Some(ref a) = model.author {
            extras.insert("author".to_string(), json!(a));
        }
        if let Some(ref l) = model.license {
            extras.insert("license".to_string(), json!(l));
        }
        gltf["asset"]["extras"] = Value::Object(extras);
    }

    if !textures.is_empty() {
        gltf["textures"] = json!(textures);
        gltf["samplers"] = json!(samplers);
        gltf["images"] = json!(images);
    }
    if !animations.is_empty() {
        gltf["animations"] = json!(animations);
    }

    let mut json_bytes = serde_json::to_vec(&gltf)
        .map_err(|e| format!("failed to serialize glTF JSON: {e}"))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(0x20);
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.buf.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin.buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin.buf);

    Ok(out)
}

fn build_sample_times(
    kfs: &[crate::model::Keyframe],
    length: f64,
    snapping: f64,
    has_catmull: bool,
) -> Vec<f64> {
    if kfs.len() == 1 {
        return vec![kfs[0].time.max(0.0)];
    }
    if !has_catmull {
        return strictly_increasing_times(kfs.iter().map(|k| k.time.max(0.0)).collect());
    }

    let max_t = length.max(kfs.last().map(|k| k.time).unwrap_or(0.0));
    let mut ts: Vec<f64> = kfs.iter().map(|k| k.time.max(0.0)).collect();
    if max_t > 1e-6 {
        let step = 1.0 / snapping.max(1.0);
        let n_steps = (max_t / step).floor() as usize;
        for i in 0..=n_steps {
            let t = (i as f64) * step;
            if t <= max_t + 1e-6 {
                ts.push(t.min(max_t));
            }
        }
        ts.push(max_t);
    }
    strictly_increasing_times(ts)
}

/// Largest Euler step (degrees, any axis) between two exported rotation samples.
const MAX_ROT_STEP_DEG: f64 = 90.0;

/// glTF players interpolate rotations as quaternions along the shortest way, so a key step of
/// 180 degrees or more (e.g. 0 -> 360 for one full turn) would turn the wrong way or not at all.
/// Adds samples so that no step between exported samples is larger than `MAX_ROT_STEP_DEG`.
fn refine_rotation_times(
    kfs: &[crate::model::Keyframe],
    loop_mode: crate::model::AnimLoop,
    length: f64,
    times: &[f64],
) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(times.len());
    for (i, &t1) in times.iter().enumerate() {
        if i > 0 {
            let t0 = times[i - 1];
            let a = eval_track_value(kfs, loop_mode, length, t0);
            let b = eval_track_value(kfs, loop_mode, length, t1);
            let d = (0..3).map(|k| (b[k] - a[k]).abs()).fold(0.0, f64::max);
            if d > MAX_ROT_STEP_DEG {
                let n = (d / MAX_ROT_STEP_DEG).ceil() as usize;
                for j in 1..n {
                    out.push(t0 + (t1 - t0) * (j as f64) / (n as f64));
                }
            }
        }
        out.push(t1);
    }
    out
}

fn strictly_increasing_times(mut ts: Vec<f64>) -> Vec<f64> {
    ts.sort_by(|a, b| a.total_cmp(b));
    let mut out: Vec<f64> = Vec::with_capacity(ts.len());
    for t in ts {
        let clamped = t.max(0.0);
        if let Some(&last) = out.last() {
            if clamped <= last + 1e-5 {
                continue;
            }
        }
        out.push(clamped);
    }
    if out.is_empty() {
        out.push(0.0);
    }
    out
}

fn is_zero_vec3(v: [f64; 3]) -> bool {
    v[0].abs() < 1e-12 && v[1].abs() < 1e-12 && v[2].abs() < 1e-12
}

fn is_identity_quat(q: Quat) -> bool {
    q.x.abs() < 1e-12 && q.y.abs() < 1e-12 && q.z.abs() < 1e-12 && (q.w.abs() - 1.0).abs() < 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::parse_ai_json;

    #[test]
    fn test_export_glb_with_pbr_meshes() {
        let src = r##"{
            "name": "pbr_cone",
            "palette": {
                "gold": { "color": "#e9c35b", "metallic": 0.9, "roughness": 0.2 },
                "glow": { "color": "#d4186c", "emissive": "#d4186c", "emissive_strength": 0.8 }
            },
            "groups": [{ "name": "root" }],
            "parts": [
                { "name": "cone1", "group": "root", "shape": "cone", "r": 3, "h": 5, "color": "gold" },
                { "name": "orb", "group": "root", "shape": "sphere", "anchor": { "above": "cone1" }, "r": 1, "color": "glow" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        let glb = export_glb(&model).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        assert_eq!(gltf["meshes"].as_array().unwrap().len(), 2);
        assert_eq!(gltf["materials"].as_array().unwrap().len(), 2);
        assert!(gltf["materials"][1]["emissiveFactor"].is_array());
    }

    fn glb_json(glb: &[u8]) -> Value {
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&glb[20..20 + json_len]).unwrap()
    }

    fn node_material<'a>(gltf: &'a Value, name: &str) -> &'a Value {
        let node = gltf["nodes"].as_array().unwrap().iter().find(|n| n["name"] == name).unwrap();
        let mesh = &gltf["meshes"][node["mesh"].as_u64().unwrap() as usize];
        let mi = mesh["primitives"][0]["material"].as_u64().unwrap() as usize;
        &gltf["materials"][mi]
    }

    #[test]
    fn test_plain_cubes_keep_palette_pbr() {
        let src = r##"{
            "name": "pbr_boxes",
            "palette": {
                "iron": { "color": "#55585e", "metallic": 0.9, "roughness": 0.3 },
                "glow": { "color": "#ffe08a", "emissive": "#ffe08a" },
                "wood": "#8a5a32"
            },
            "parts": [
                { "name": "band", "from": [0, 0, 0], "size": [4, 2, 4], "color": "iron" },
                { "name": "band2", "from": [6, 0, 0], "size": [4, 2, 4], "color": "iron",
                  "pattern": { "type": "stripe", "colors": ["iron", "wood"] } },
                { "name": "lamp", "from": [12, 0, 0], "size": [2, 2, 2], "color": "glow" },
                { "name": "plank", "from": [16, 0, 0], "size": [4, 2, 4], "color": "wood" }
            ]
        }"##;
        let gltf = glb_json(&export_glb(&parse_ai_json(src, false).unwrap()).unwrap());
        for name in ["band", "band2"] {
            let m = node_material(&gltf, name);
            assert!(m["pbrMetallicRoughness"]["metallicFactor"].as_f64().unwrap() > 0.8, "{name}: {m}");
            assert!(m["pbrMetallicRoughness"]["baseColorTexture"].is_object());
        }
        assert!(node_material(&gltf, "lamp")["emissiveFactor"].is_array());
        let plain = node_material(&gltf, "plank");
        assert_eq!(plain["pbrMetallicRoughness"]["metallicFactor"].as_f64(), Some(0.0));
        assert_eq!(plain["pbrMetallicRoughness"]["roughnessFactor"].as_f64(), Some(1.0));
        // iron cubes share one material copy; no material is left unused.
        assert_eq!(gltf["materials"].as_array().unwrap().len(), 3);
        assert!(gltf["asset"].get("copyright").is_none());
    }

    #[test]
    fn test_opaque_closed_parts_are_one_sided() {
        let src = r##"{ "name": "cut", "palette": { "leaf": "#3a7a3a", "clear": "#00000000" },
            "parts": [
              { "name": "leafy", "from": [0, 0, 0], "size": [8, 8, 1], "color": "leaf",
                "faces": { "north": { "fill": "leaf", "grid": ["aa..", "a..a"], "legend": { "a": "clear" } } } },
              { "name": "open_box", "from": [10, 0, 0], "size": [4, 4, 4], "color": "leaf", "faces": { "south": "none" } },
              { "name": "solid", "from": [16, 0, 0], "size": [4, 4, 4], "color": "leaf" },
              { "name": "lid", "shape": "extrude", "axis": "x", "pos": [0, 10, 0], "depth": 8, "color": "leaf",
                "open": true, "thickness": 0.5, "profile": [[4, 0], [3, 3], [0, 4], [-3, 3], [-4, 0]],
                "pattern": { "type": "plank", "colors": ["#222222", "leaf"] } }
            ] }"##;
        let gltf = glb_json(&export_glb(&parse_ai_json(src, false).unwrap()).unwrap());
        for name in ["leafy", "open_box"] {
            let m = node_material(&gltf, name);
            assert_eq!(m["alphaMode"], "MASK", "{name}: {m}");
            assert_eq!(m["doubleSided"], true, "{name}: {m}");
        }
        for name in ["solid", "lid"] {
            let m = node_material(&gltf, name);
            assert!(m.get("alphaMode").is_none(), "{name}: {m}");
            assert_eq!(m["doubleSided"], false, "{name}: {m}");
        }
    }

    #[test]
    fn test_extrude_pattern_and_copyright() {
        let src = r##"{
            "name": "lid", "author": "haruka_apps", "license": "CC0-1.0",
            "palette": { "seam": "#4a3020", "wood": "#8a5a32", "wood2": "#7a4e2b" },
            "parts": [
                { "name": "lid", "shape": "extrude", "axis": "x", "pos": [0, 0, 0], "depth": 16, "color": "wood",
                  "profile": [[-5, 0], [5, 0], [5, 1], [3.5, 3.5], [0, 5], [-3.5, 3.5], [-5, 1]],
                  "pattern": { "type": "plank", "colors": ["seam", "wood", "wood2"] }, "mirror_x": "lid2" }
            ]
        }"##;
        let model = parse_ai_json(src, false).unwrap();
        assert!(model.input_notes.iter().all(|n| n.code != "faces_ignored"), "{:?}", model.input_notes);
        for mp in &model.meshes {
            let uvs = mp.uvs.as_ref().expect("patterned extrude has UVs");
            assert_eq!(uvs.len(), mp.positions.len());
            assert_eq!(mp.texture, Some(0));
            assert!(uvs.iter().all(|uv| (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])));
        }
        let gltf = glb_json(&export_glb(&model).unwrap());
        assert_eq!(gltf["asset"]["copyright"], "haruka_apps, CC0-1.0");
        assert_eq!(gltf["asset"]["extras"]["license"], "CC0-1.0");
        assert!(node_material(&gltf, "lid")["pbrMetallicRoughness"]["baseColorTexture"].is_object());
    }

    #[test]
    fn test_full_turn_rotation_is_split() {
        // 0 -> 360 in one key step must still turn in glTF (quaternion players take the short way)
        let src = r##"{
            "name": "spinner",
            "groups": [{ "name": "root", "pivot": [0,0,0] }],
            "parts": [{ "name": "box", "group": "root", "from": [-2,0,-1], "size": [4,4,2], "color": "#8a5a32" }],
            "animations": [
              { "name": "spin", "length": 2.0, "loop": "loop", "tracks": { "root": { "rot": [[0,[0,0,0]],[2,[0,360,0]]] } } },
              { "name": "swing", "length": 1.0, "tracks": { "root": { "rot": [[0,[0,0,0]],[1,[30,0,0]]] } } },
              { "name": "snap", "length": 1.0, "interp": "step", "tracks": { "root": { "rot": [[0,[0,0,0]],[1,[0,270,0]]] } } }
            ]
        }"##;
        let glb = export_glb(&parse_ai_json(src, false).unwrap()).unwrap();
        let gltf = glb_json(&glb);
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let bin = &glb[20 + json_len + 8..];
        let read = |acc_idx: u64| -> Vec<f32> {
            let acc = &gltf["accessors"][acc_idx as usize];
            let bv = &gltf["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
            let n = acc["count"].as_u64().unwrap() as usize
                * match acc["type"].as_str().unwrap() { "VEC4" => 4, "VEC3" => 3, _ => 1 };
            let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
            (0..n).map(|i| f32::from_le_bytes(bin[off + i * 4..off + i * 4 + 4].try_into().unwrap())).collect()
        };
        let sampler = |name: &str| {
            let a = gltf["animations"].as_array().unwrap().iter().find(|a| a["name"] == name).unwrap();
            let s = &a["samplers"][0];
            (read(s["input"].as_u64().unwrap()), read(s["output"].as_u64().unwrap()), s["interpolation"].clone())
        };
        let (times, q, _) = sampler("spin");
        assert_eq!(times.len(), 5, "0..360 split into 4 steps of 90 degrees");
        for w in q.chunks(4).collect::<Vec<_>>().windows(2) {
            let dot: f32 = (0..4).map(|k| w[0][k] * w[1][k]).sum();
            assert!(dot > 0.70, "each exported step turns at most 90 degrees, dot {dot}");
        }
        let last = &q[q.len() - 4..];
        assert!(last[3].abs() > 0.999, "a full turn ends where it started");
        assert_eq!(sampler("swing").0.len(), 2, "small steps keep their keys");
        let (snap_t, _, interp) = sampler("snap");
        assert_eq!(interp, "STEP");
        assert_eq!(snap_t.len(), 2, "step keys are not split");
    }
}
