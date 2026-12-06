//! Compact AI specification (`spec`) and JSON Schema (`spec --schema`).

use serde_json::{json, Value};

/// Returns a compact AI-facing specification for `hakobench`.
pub fn compact_spec() -> &'static str {
    r##"hakobench: headless 3D box & low-poly modeler + multi-view UV projector (16 units = 1.0 m).
Axes: +X left(east), -X right(west), +Y up, -Y down, -Z front(north), +Z back(south).

JSON Input Schema:
{
  "name": "model_name",
  "palette": {
    "mat": "#rrggbb",
    "gold": { "color": "#e9c35b", "metallic": 0.9, "roughness": 0.25 },
    "glow": { "color": "#d4186c", "emissive": "#d4186c", "emissive_strength": 0.8 }
  },
  "groups": [{ "name": "root", "pivot": [0,0,0] }],
  "parts": [
    { "name": "box", "group": "root", "from": [-4,0,-2], "size": [8,10,4], "color": "mat", "bevel": 0 },
    { "name": "hat", "group": "root", "shape": "cone", "anchor": { "above": "box" }, "r": 3, "h": 5, "seg": 10, "color": "mat" }
  ],
  "animations": [
    { "name": "walk", "length": 1.0, "loop": "loop", "tracks": { "root": { "rot": [[0,[0,0,0]], [1,[0,360,0]]] } } }
  ],
  "expect_visible": { "front": ["box", "hat"], "any": [] }
}

Shapes (`parts` or `cubes`):
- cube (default): `from`+`size`/`to`/`anchor`, optional `bevel`, `faces` (`fill`/`dots`/`grid`/`legend`/null).
- cylinder / cone: `r` or `r_bottom`+`r_top`, `h`, `seg`.
- sphere: `r` or `size:[sx,sy,sz]`, `seg`, `rings`.
- capsule: `r`, `h`, `seg`, `rings`.
- torus: `r_major`, `r_minor`, `seg`, `tube_seg`.
- lathe: `profile: [[r,y],...]`, `seg`.
- tube: `points: [[x,y,z],...]`, `r` or `radii:[...]`, `seg`, `caps`.
- strand: flat crescent/diamond ribbon/hair lock; `points: [[x,y,z],...]`, `widths`/`w`, optional `thickness`/`t`, `twist`, `orient_center: [cx,cy,cz]`, `cross: crescent|diamond`, `subdiv: 1..4`, `caps`.
Limits: `seg` <= 256, `rings` <= 128, `tube_seg` <= 128, 200k triangles per part, 1M low-poly triangles per model.
Options: `smooth: true|false`, `scale: [sx,sy,sz]`, `anchor: {above|below|front|back|left|right, gap, offset}`, `mirror_x: "name"`.

Zero-Vision Diagnostics:
- `lint` detects `hidden_part`, `mostly_buried`, `low_contrast_adjacent`, `pyxel_color_collision`, and fails on occluded `expect_visible`.
- `inspect [--preset pyxel]` reports `visual` (`front_aspect_wh`, `front_symmetry_x`, `hidden_parts`, `occluded_front_parts`, `low_contrast_pairs`, per-part `views`/`front_vis`).

Commands:
  hakobench build <in.json|-> [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--strip anim:4:out.png] [--outline auto|on|off] [--bones] [--preset pyxel] [--strict]
  hakobench render <in.json|in.bbmodel> -o <out.png> [--views 4|6] [--anim name] [--time sec] [--frames N] [--outline auto|on|off] [--bones] [--size 512]
  hakobench inspect <in.json|in.bbmodel> [--preset pyxel]
  hakobench lint <in.json|in.bbmodel> [--preset pyxel] [--strict]
  hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]
  hakobench match <media.(png|jpg|jpeg|mp4)> [<in.json|in.bbmodel>] [--layout auto|2x2|single] [--frames N] [--times t0,t1,t2,t3] [--sheet out.png] [--diff out.png] [--preset pyxel]
  hakobench project <media.(png|jpg|jpeg)> <in.json|in.bbmodel> [--mode auto|front|front-back|4view] [--bake atlas|direct] [--fit bbox|height] [--align on|off] [--erode 2] [--atlas-size 1024] [--parts a,b] [--exclude-parts a,b] [--occluder-pad 0] [--color-guard 0] [--guard-exempt a,b] [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--atlas out_atlas.png]
"##
}

/// Returns a JSON Schema describing the AI model input JSON format.
pub fn json_schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "hakobench_input",
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "palette": { "type": "object" },
            "groups": { "type": "array" },
            "cubes": { "type": "array" },
            "parts": { "type": "array" },
            "animations": { "type": "array" },
            "expect_visible": {
                "type": ["array", "object"],
                "properties": {
                    "front": { "type": "array", "items": { "type": "string" } },
                    "any": { "type": "array", "items": { "type": "string" } }
                }
            }
        }
    })
}
