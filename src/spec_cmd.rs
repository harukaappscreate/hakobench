//! Compact AI specification (`spec`) and JSON Schema (`spec --schema`).

use serde_json::{json, Value};

/// Returns a compact AI-facing specification for `hakobench`.
pub fn compact_spec() -> &'static str {
    r##"hakobench: headless 3D box & low-poly modeler + multi-view UV projector (16 units = 1.0 m).
Axes: +X left(east), -X right(west), +Y up, -Y down, -Z front(north), +Z back(south).

JSON Input Schema:
{
  "name": "model_name",
  "author": "your name", "license": "CC0-1.0",
  "palette": {
    "mat": "#5b6c8f",
    "gold": { "color": "#e9c35b", "metallic": 0.9, "roughness": 0.25 },
    "glow": { "color": "#d4186c", "emissive": "#d4186c", "emissive_strength": 0.8 }
  },
  "groups": [
    { "name": "root", "pivot": [0,0,0] },
    { "name": "lid", "parent": "root", "pivot": [0,10,0] }
  ],
  "parts": [
    { "name": "box", "group": "root", "from": [-4,0,-2], "size": [8,10,4], "color": "mat",
      "faces": { "north": { "fill": "mat", "dots": [[2,3,"glow"],[5,3,"glow"]] } } },
    { "name": "knob", "group": "root", "shape": "sphere", "pos": [4.5,5,0], "r": 1.2, "seg": 10, "rings": 6, "color": "gold" },
    { "name": "hat", "group": "lid", "shape": "cone", "anchor": { "above": "box" }, "r": 3, "h": 5, "seg": 10, "rot": [0,0,10], "color": "gold" }
  ],
  "animations": [
    { "name": "walk", "length": 1.0, "loop": "loop", "interp": "linear", "tracks": {
      "root": { "rot": [[0,[0,0,0]], [1,[0,360,0]]] },
      "lid": { "pos": [[0,[0,0,0]], [0.5,[0,1,0]], [1,[0,0,0]]] } } }
  ],
  "expect_visible": { "front": ["box", "hat"], "any": [] }
}

Keys (positions and sizes in units; angles in degrees):
- part: `name` (unique), `group`, `color` or `material` (palette key or "#rrggbb"), `shape` (default `cube`), `rot: [x,y,z]` around `pivot: [x,y,z]` (default: part center), `cubes` and `parts` arrays both work.
- where a part goes: cube `from` + `size` (or `from` + `to`); cylinder/cone/capsule/lathe `pos` = bottom center; extrude `pos` = outline origin; sphere/torus `pos` = center (torus lies flat around +Y); tube/strand `points` are absolute; any shape can use `anchor` instead.
- group: `name`, `parent` (group name), `pivot`, `rot`. Every `pivot` (group or part) is in the same absolute coordinates as `from`/`pos`, never relative to the parent group; move it together with the parts (`lint` warns `far_pivot` when a rotating pivot is far from its parts). Animation tracks are keyed by group name.
- faces (plain cube, `bevel: 0`): keys `north` (front), `south`, `east`, `west`, `up`, `down`. Value = palette key, `"none"`/null (hidden), or `{ "fill": key, "dots": [[x,y,key],...], "grid": ["ab.", ...], "legend": { "a": key }, "hide": false }` (`.` or space = no paint), or `{ "pattern": {...} }` / `{ "image": ... }` (below).
- face paint direction: every face reads correctly when seen from outside: `grid` row 0 = top, column 0 = left (north/south/east/west seen from that side; `up` seen from above with the north edge at the top; `down` seen from below with the south edge at the top). A `mirror_x` copy gets mirrored paint (text reads backwards): paint signs on both sides instead. Face resolution = the `grid` size (any size; use it for text); without `grid`, `dots` fit the face size in units (1 px per unit). `faces` on a beveled cube or another shape are ignored (`lint` warns `faces_ignored`).
- see-through: a color with alpha (`#rrggbbaa`, e.g. glass `#aaddff55`) is exported as glTF `BLEND` and does not hide parts behind it in `lint` (`render`/`sprite` previews draw it opaque).
- scale: always 16 units = 1 m; the GLB is written in meters (glTF's unit). There is no scale key.
- unknown keys: `lint` warns `unknown_key` for keys hakobench does not read (typos would otherwise be ignored silently); start a key with `_` to keep a comment.
- author / license (top level, optional): written to the GLB `asset.copyright` as "author, license" (and `asset.extras`), so a model taken out of a pack still says who made it and how it may be used.
- palette PBR: `metallic`, `roughness` and `emissive` work on every shape, plain cubes included (a cube's texture keeps the part color's settings). A color used only inside paint (`dots`, `grid`, a `pattern` color) keeps just its color; when that loses a clear metal look (metallic 0.3 or more above the part color) or a glow, `lint` warns `paint_pbr_lost` - make that bit its own part. Closed, fully opaque textured parts (plain cubes with all six faces, patterned extrudes) are written as OPAQUE one-sided materials; faces with see-through or cut-out paint (`#rrggbb00`, a hidden face) keep the cut-out, two-sided material.
- ground: y = 0 is the floor. `lint` counts parts resting on it as connected and warns `below_ground` if anything is lower. Big scenes: when faces would overflow a 1024 px atlas, unpainted faces share one small swatch per color, identical painted faces share space, and the atlas may grow to 4096 px automatically.
- animation: `length` (sec), `loop`: `loop` | `hold` | `once` (default), `interp`: `linear` (default) | `step` | `catmullrom` (also per track), `snapping` (fps, default 24); each track has optional `pos` / `rot` / `scale` lists of `[time, [x,y,z]]`. A `rot` step of any size works, e.g. `[[0,[0,0,0]],[2,[0,360,0]]]` for one full turn: the GLB gets extra samples so no exported step is over 90 degrees (glTF players turn quaternions the short way).

Shapes (`parts` or `cubes`):
- cube (default): `from`+`size`/`to`/`anchor`, optional `bevel`, `faces` (`fill`/`dots`/`grid`/`legend`/`pattern`/`image`/null).
- cylinder / cone: `r` or `r_bottom`+`r_top`, `h`, `seg`.
- sphere: `r` or `size:[sx,sy,sz]`, `seg`, `rings`.
- capsule: `r`, `h`, `seg`, `rings`.
- torus: `r_major`, `r_minor`, `seg`, `tube_seg`.
- lathe: `profile: [[r,y],...]`, `seg`.
- extrude: flat outline made solid; `profile: [[a,b],...]` (must not cross itself), `depth`, `axis`: `z` (default; outline in x/y, e.g. a gable or stairs seen from the side) | `x` (outline in z/y) | `y` (outline in x/z = floor plan, walls go up). Runs from `pos` for `depth` along +axis. Takes `pattern` (not `faces`/`image`): both end caps share one paint and the sides get one strip running around the outline, so the pattern continues from side to side; rows follow the extrude direction for axis x/z (roof tiles, lid planks) and go around the walls for axis y (bricks). `open: true` + `thickness` (units; or `t`) reads `profile` as an open line and makes a bent plate that thick along it, grown toward the inside (toward the line joining the two ends; ends slide along that line so a lid's rim sits flat): a hollow lid, a curved wall, a gutter. Close the ends with separate thin parts if needed; a thickness the curve cannot hold is an error.
- tube: `points: [[x,y,z],...]`, `r` or `radii:[...]`, `seg`, `caps`.
- strand: flat crescent/diamond ribbon/hair lock; `points: [[x,y,z],...]`, `widths`/`w`, optional `thickness`/`t`, `twist`, `orient_center: [cx,cy,cz]`, `cross: crescent|diamond`, `subdiv: 1..4`, `caps`.
Shape picks: gable/sloped roofs, stairs, L-shaped walls, signs with a shape = `extrude`; pots, poles, domes, round towers = `lathe`; pipes, bent rails, cables, handrails = `tube` (points follow the curve); cloth strips, banners, hair = `strand`.
Limits: `seg` <= 256, `rings` <= 128, `tube_seg` <= 128, 200k triangles per part, 1M low-poly triangles per model.
Options: `smooth: true|false`, `scale: [sx,sy,sz]`, `anchor: {above|below|front|back|left|right, gap, offset}`, `mirror_x: "copy_name"`.
- `mirror_x` goes on ONE fully defined part and ALSO makes its X-mirrored copy named "copy_name" (e.g. on `eye_r`: `"mirror_x": "eye_l"`, and write no `eye_l` entry). It never copies from another part. In a group whose pivot x is not 0, the value names the mirrored group (made if missing) and the copy is named `copy_name_box` / `copy_name_mesh`.
- `repeat` (any part, not with `anchor`; max 1000 copies; copies are named `name`, `name_2`, `name_3`, ...): line `{ "count": 5, "step": [dx,dy,dz] }`; grid `{ "grid": [nx,nz] or [nx,ny,nz], "step": [dx,dy,dz] }`; circle `{ "circle": 8, "center": [x,y,z], "arc": 360 }` (copies turn around the vertical axis through `center`); scatter `{ "scatter": 20, "area": [[x0,z0],[x1,z1]], "seed": 1, "min_gap": 4, "random_turn": true, "origin": [x,y,z] }` (`origin` = the point of the object moved onto each random spot). For an object made of several parts (pole + lamp), give every part the same `repeat`.
- `pattern` (plain cubes and `extrude`): texture written in JSON, on the part (all faces) or inside one face (`"faces": { "up": { "pattern": {...} } }`); a face with `grid`/`dots`/`image` keeps its own paint. `{ "type": "brick" | "tile" | "plank" | "stripe" | "noise", "colors": [lines-or-base, fill, more fills...], "cell": [w,h] units (brick 4x2, tile 4x4, plank 16x2, stripe width 2), "res": 1..8 px per unit (default 2), "seed": 1, "dir": "vertical" | "horizontal" (stripe), "amount": 0..1 (noise speckles) }`. brick/tile/plank: first color = mortar/grout/seams, the rest vary per brick/tile/board.
- `image` (plain cubes): a PNG/JPEG file painted on a face, for signs, posters, labels, dirt: `"faces": { "north": { "image": "tex/sign.png" } }`, or a part of one picture `{ "file": "tex/posters.png", "rect": [x, y, w, h] }` (image pixels, from the top left). On the part (`"image": "crate.png"`) it covers every face. Paths are relative to the JSON file's folder; a missing file or a rect outside the picture is an error. The picture is stretched over the whole face, top of the picture = top of the face as described in "face paint direction"; transparent pixels show the face's `fill` (default: the part color). Longer side scaled down to at most 256 px; for fine text on big signs add `"max_px": 512` (16..1024, never scaled up; bigger pictures make the texture atlas bigger). One paint per face: `image`, `pattern`, or `grid`/`dots` (two of them on one face is an error); a face entry beats the part's `image`/`pattern`; a part cannot have both `image` and `pattern`.

Zero-Vision Diagnostics:
- `lint` detects `hidden_part`, `mostly_buried`, `low_contrast_adjacent`, `pyxel_color_collision`, and fails on occluded `expect_visible`. A part hidden in the rest pose but shown while an animation plays (coins under a lid that opens) gets no `hidden_part`/`mostly_buried`: lint also looks at each animation's keyframe times, start, middle and end (`inspect` lists such parts in `hidden_parts` with `shown_in_animation: true`). `build` takes the same `--profile` / `--min-severity` as `lint`, so `build --strict --min-severity medium` checks and writes in one step. Every warning has `severity`: `high` (`below_ground`, `floating_part`, `far_pivot`: probably broken), `low` (`hidden_part`, `mostly_buried`, `low_contrast_adjacent`), `medium` (the rest); `counts` totals them by severity and code. For big scenes use `lint --profile scene`: high first, low ones only counted in `view.hidden` (`--min-severity high|medium|low` overrides; `--strict` then fails only on the warnings shown).
- `inspect [--preset pyxel]` reports `visual` (`front_aspect_wh`, `front_symmetry_x`, `hidden_parts`, `occluded_front_parts`, `low_contrast_pairs`, per-part `views`/`front_vis`).

Commands:
  hakobench build <in.json|-> [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--strip anim:4:out.png] [--lit] [--outline auto|on|off] [--bones] [--preset pyxel] [--strict] [--profile full|scene] [--min-severity high|medium|low]
  hakobench render <in.json|in.bbmodel> -o <out.png> [--views 4|6|ref] [--lit] [--anim name] [--time sec] [--frames N] [--outline auto|on|off] [--bones] [--size 512]
  hakobench inspect <in.json|in.bbmodel> [--preset pyxel]
  hakobench lint <in.json|in.bbmodel> [--preset pyxel] [--profile full|scene] [--min-severity high|medium|low] [--strict]
  hakobench pack <folder> -o <out_folder> [--strict] [--profile full|scene] [--min-severity high|medium|low] [--require author,license] [--size 256] [--cols 4] [--lit] [--preset pyxel]
  hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]
  hakobench match <media.(png|jpg|jpeg|mp4|mov|webm)> [<in.json|in.bbmodel>] [--layout auto|2x2|single] [--frames N] [--times t0,t1,t2,t3] [--sheet out.png] [--diff out.png] [--preset pyxel]
  hakobench project <media.(png|jpg|jpeg)> <in.json|in.bbmodel> [--mode auto|front|front-back|4view] [--bake atlas|direct] [--fit bbox|height] [--align on|off] [--erode 2] [--atlas-size 1024] [--parts a,b] [--exclude-parts a,b] [--occluder-pad 0] [--color-guard 0] [--guard-exempt a,b] [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--atlas out_atlas.png]
  hakobench sprite  <in.json|in.bbmodel|-> -o <out.png> [--cell 32|WxH] [--view front|side|topdown|iso] [--dirs 1|2|4|8] [--anim name [--frames 4] | --anims a:4,b:6] [--cols N] [--outline off|black|dark] [--inner-outline off|dark|black] [--shade smooth|toon|flat] [--ssaa 1|2] [--palette none|auto16|auto32|pyxel16|file.hex] [--bg transparent|#RRGGBB] [--atlas-format aseprite|autosprite] [--gif preview.gif]
  pack notes: builds every *.json directly in <folder> (sorted) into <out_folder>: <name>.glb, previews/<name>.png (unlabeled ISO), and catalog.csv / catalog.md / catalog.json (file, name = the JSON `name`, author, license, size in m, triangles, GLB bytes, status, warning codes) plus catalog.png (all previews in a grid with names). A model with lint errors, or with warnings under --strict (after --profile/--min-severity), gets no GLB, is listed as failed, and pack exits 1; an old GLB/preview of it in <out_folder> is removed. `--require author,license` fails models whose `author` / `license` is empty (`missing_author` / `missing_license`), e.g. for a CC0 pack. Use it to build an asset pack in one go.
  render notes: `--lit` adds a sun with cast shadows and a ground plane to judge the finished look (preview only; the GLB is not changed). Without it the flat, fast render is used.
  sprite notes: best for 32-96 px game sprites; `--ssaa 2` is the default for cells <= 128 px (keeps thin swords/tails connected); atlas JSON defaults to Aseprite array (`duration` in ms, `frameTags`).
Sheet layouts: `render --views 4` = TL ISO, TR FRONT, BL SIDE, BR TOP (`--views 6`: ISO FRONT BACK / RIGHT LEFT TOP); these are check sheets, never references. `project`/`match` read a 2x2 reference = TL FRONT, TR BACK, BL/BR RIGHT/LEFT (side order auto-detected). `render --views ref` writes exactly that layout (rest pose, flat #E6E6E6 background, no labels) for render -> repaint -> project.
"##
}

/// Returns a JSON Schema describing the AI model input JSON format.
pub fn json_schema() -> Value {
    let vec3 = json!({ "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 });
    let keyframes = json!({
        "type": "array",
        "items": { "type": "array", "prefixItems": [{ "type": "number" }, vec3.clone()], "minItems": 2, "maxItems": 2 }
    });
    let pattern = json!({
        "type": "object",
        "description": "Texture written in JSON for plain cube faces.",
        "additionalProperties": false,
        "properties": {
            "type": { "enum": ["brick", "tile", "plank", "stripe", "noise"] },
            "colors": { "type": "array", "items": { "type": "string" }, "minItems": 2 },
            "cell": { "type": "array", "items": { "type": "number", "exclusiveMinimum": 0 }, "minItems": 1, "maxItems": 2 },
            "res": { "type": "integer", "minimum": 1, "maximum": 8 },
            "seed": { "type": "integer", "minimum": 0 },
            "dir": { "enum": ["vertical", "horizontal"] },
            "amount": { "type": "number", "minimum": 0, "maximum": 1 }
        },
        "required": ["type", "colors"]
    });
    let image = json!({
        "description": "PNG/JPEG painted on plain cube faces; path relative to the JSON file.",
        "oneOf": [
            { "type": "string" },
            {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "file": { "type": "string" },
                    "rect": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "minItems": 4, "maxItems": 4, "description": "[x, y, w, h] in image pixels" },
                    "max_px": { "type": "integer", "minimum": 16, "maximum": 1024, "description": "longer side limit in pixels (default 256)" }
                },
                "required": ["file"]
            }
        ]
    });
    let face = json!({
        "oneOf": [
            { "type": "null" },
            { "type": "string", "description": "palette key, #rrggbb, or \"none\" to hide" },
            {
                "type": "object",
                "properties": {
                    "fill": { "type": "string" },
                    "dots": { "type": "array", "items": { "type": "array", "description": "[x, y, color]" } },
                    "grid": { "type": "array", "items": { "type": "string" }, "description": "rows; '.' or space = no paint" },
                    "legend": { "type": "object", "additionalProperties": { "type": "string" } },
                    "hide": { "type": "boolean" },
                    "pattern": pattern.clone(),
                    "image": image.clone()
                },
                "additionalProperties": false
            }
        ]
    });
    let anchor_target = json!({ "type": "string" });
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "hakobench_input",
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "author": { "type": "string", "description": "who made the model; GLB asset.copyright" },
            "license": { "type": "string", "description": "license such as CC0-1.0; GLB asset.copyright" },
            "palette": {
                "type": "object",
                "additionalProperties": {
                    "oneOf": [
                        { "type": "string", "description": "#rrggbb" },
                        {
                            "type": "object",
                            "properties": {
                                "color": { "type": "string" },
                                "metallic": { "type": "number" },
                                "roughness": { "type": "number" },
                                "emissive": { "type": "string" },
                                "emissive_strength": { "type": "number" }
                            },
                            "required": ["color"]
                        }
                    ]
                }
            },
            "groups": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "parent": { "type": "string" },
                        "pivot": vec3.clone(),
                        "rot": vec3.clone()
                    },
                    "required": ["name"]
                }
            },
            "cubes": { "type": "array", "items": { "$ref": "#/$defs/part" } },
            "parts": { "type": "array", "items": { "$ref": "#/$defs/part" } },
            "animations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "length": { "type": "number" },
                        "loop": { "enum": ["loop", "hold", "once"] },
                        "interp": { "enum": ["linear", "step", "catmullrom"] },
                        "snapping": { "type": "number" },
                        "tracks": {
                            "type": "object",
                            "description": "keyed by group name",
                            "additionalProperties": {
                                "type": "object",
                                "properties": {
                                    "pos": keyframes.clone(),
                                    "rot": keyframes.clone(),
                                    "scale": keyframes.clone(),
                                    "interp": { "enum": ["linear", "step", "catmullrom"] }
                                }
                            }
                        }
                    },
                    "required": ["name", "length"]
                }
            },
            "expect_visible": {
                "type": ["array", "object"],
                "properties": {
                    "front": { "type": "array", "items": { "type": "string" } },
                    "any": { "type": "array", "items": { "type": "string" } }
                }
            }
        },
        "$defs": {
            "part": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "shape": { "enum": ["cube", "cylinder", "cone", "sphere", "capsule", "torus", "lathe", "extrude", "tube", "strand"] },
                    "group": { "type": "string" },
                    "color": { "type": "string" },
                    "material": { "type": "string" },
                    "from": vec3.clone(),
                    "to": vec3.clone(),
                    "size": vec3.clone(),
                    "pos": vec3.clone(),
                    "pivot": vec3.clone(),
                    "rot": vec3.clone(),
                    "scale": vec3.clone(),
                    "inflate": { "type": "number" },
                    "smooth": { "type": "boolean" },
                    "mirror_x": { "type": "string", "description": "Name of the X-mirrored copy to generate FROM this part (define one side only; do not add an entry for the copy). In a group with pivot x != 0 it names the mirrored group and the copy is <value>_box / <value>_mesh." },
                    "anchor": {
                        "type": "object",
                        "properties": {
                            "above": anchor_target.clone(), "below": anchor_target.clone(),
                            "front": anchor_target.clone(), "back": anchor_target.clone(),
                            "left": anchor_target.clone(), "right": anchor_target.clone(),
                            "north": anchor_target.clone(), "south": anchor_target.clone(),
                            "east": anchor_target.clone(), "west": anchor_target.clone(),
                            "gap": { "type": "number" },
                            "offset": vec3.clone()
                        }
                    },
                    "faces": {
                        "type": "object",
                        "properties": {
                            "north": face.clone(), "south": face.clone(), "east": face.clone(),
                            "west": face.clone(), "up": face.clone(), "down": face.clone()
                        },
                        "additionalProperties": false
                    },
                    "bevel": { "type": "number" },
                    "bevel_seg": { "type": "integer", "minimum": 1, "maximum": 8 },
                    "r": { "type": "number" },
                    "r_bottom": { "type": "number" },
                    "r_top": { "type": "number" },
                    "r_major": { "type": "number" },
                    "r_minor": { "type": "number" },
                    "h": { "type": "number" },
                    "seg": { "type": "integer", "minimum": 1, "maximum": 256 },
                    "rings": { "type": "integer", "minimum": 1, "maximum": 128 },
                    "tube_seg": { "type": "integer", "minimum": 1, "maximum": 128 },
                    "profile": { "type": "array", "items": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 } },
                    "points": { "type": "array", "items": vec3.clone() },
                    "radii": { "type": "array", "items": { "type": "number" } },
                    "caps": { "type": "boolean" },
                    "w": { "type": "number" },
                    "t": { "type": "number" },
                    "widths": { "type": "array", "items": { "type": "number" } },
                    "thickness": { "oneOf": [ { "type": "number" }, { "type": "array", "items": { "type": "number" } } ], "description": "strand: per point or one value; extrude with open: plate thickness" },
                    "open": { "type": "boolean", "description": "extrude: profile is an open line made into a plate thickness thick" },
                    "twist": { "type": "array", "items": { "type": "number" } },
                    "orient_center": vec3.clone(),
                    "cross": { "enum": ["crescent", "diamond"] },
                    "subdiv": { "type": "integer", "minimum": 1, "maximum": 4 },
                    "depth": { "type": "number", "exclusiveMinimum": 0, "description": "extrude: thickness along +axis" },
                    "axis": { "enum": ["x", "y", "z"], "description": "extrude: direction (default z)" },
                    "repeat": {
                        "type": "object",
                        "description": "Copies in a line (count+step), grid (grid+step), circle (circle, center, arc) or scatter (scatter, area, seed, min_gap, random_turn, origin). Exactly one mode.",
                        "additionalProperties": false,
                        "properties": {
                            "count": { "type": "integer", "minimum": 1 },
                            "step": vec3.clone(),
                            "grid": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "minItems": 2, "maxItems": 3 },
                            "circle": { "type": "integer", "minimum": 1 },
                            "center": vec3.clone(),
                            "arc": { "type": "number", "exclusiveMinimum": 0, "maximum": 360 },
                            "scatter": { "type": "integer", "minimum": 1 },
                            "area": { "type": "array", "items": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 }, "minItems": 2, "maxItems": 2 },
                            "seed": { "type": "integer", "minimum": 0 },
                            "min_gap": { "type": "number", "minimum": 0 },
                            "random_turn": { "type": "boolean" },
                            "origin": vec3.clone()
                        }
                    },
                    "pattern": pattern.clone(),
                    "image": image.clone()
                },
                "required": ["name"]
            }
        }
    })
}
