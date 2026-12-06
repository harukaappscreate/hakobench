# hakobench

English | [日本語](README.ja.md)

A single-binary, **agent-first headless 3D (box + low-poly) modeler, rigid animation engine, and Zero-GPU multi-view UV projector** with no UI, no Electron, and no GPU required.

* **Input**: Compact declarative JSON (`Box-UV` cubes + 8 procedural low-poly shapes including `strand`, relative `anchor` placement, `mirror_x` symmetry, bone animations, and `expect_visible` checks), `.bbmodel`, or reference images/videos (`png`/`jpg`/`jpeg`/`mp4`) via `match` and `project`
* **Automatic pipeline**: Shelf-packed Box UV atlases (power-of-two size, 1px padding, zero overlap) + PBR material merging (`metallic` / `roughness` / `emissive`) + contact-graph connectivity check + **Zero-Vision Visual Diagnostics** (6-view ID-buffer occlusion, burial, adjacent contrast, and front-visibility checks) + **Multi-View UV Projection Baking** (auto-unwrapped UV charts + 2D silhouette registration + Z-buffered blending)
* **Output**: Standard engine-agnostic `.glb` (glTF 2.0, textured & untextured PBR), `.bbmodel` 5.0 (mixed `cube` / `mesh` + per-face UV roundtrip support), Zero-GPU multi-view / animation-strip PNGs, silhouette/color diff sheets, projected UV atlases, and spatial + visual diagnostic JSON
* **Offline & clean-room**: Zero network calls and zero code copied from any third-party modeling software

> **Format compatibility note**: `.bbmodel` and `.glb` import/export are independent format-compatible implementations; `hakobench` is not affiliated with the Blockbench project.

---

## Build & Install

Tested on macOS (Apple Silicon) and Linux. Windows is not tested.

### Cargo (Rust)

```sh
cargo build --release
```

Output binary: `target/release/hakobench`

### pip (Python CLI wrapper via `maturin`)

Install the `hakobench` CLI directly into your Python environment from source (requires a Rust toolchain):

```sh
pip install .
```

Or build a standalone wheel:

```sh
maturin build --release
```

---

## Supported Shapes, Diagnostics & UV Projection

* **Box primitive (`cube`)**: Pixel painting via `fill` / `dots` / `grid` / `legend`, automatic Box UV packing, and optional `bevel` corners
* **8 procedural low-poly shapes**: `cylinder` / `cone`, `sphere` (ellipsoid), `capsule`, `torus`, `lathe` (revolved profile), `tube` (curved spine), and `strand` (curved crescent/diamond ribbon & hair lock with `orient_center`, `widths`, `thickness`, `twist`, and `subdiv`), plus `smooth: true | false` and `scale: [sx, sy, sz]`
* **Zero-Vision Visual Diagnostics (zero image tokens required)**:
  * `lint` runs a 6-view software raster probe to catch `hidden_part` (with exact `occluder` part name), `mostly_buried`, `low_contrast_adjacent`, `pyxel_color_collision`, and `expect_visible` (`front` / `any`) errors in milliseconds using pure JSON
  * `inspect [--preset pyxel]` reports front aspect ratio, fill ratio, left-right silhouette symmetry score, visible view list, and per-part front exposure (`front_vis`)
* **Zero-GPU Multi-View UV Projection (`project`)**:
  * Auto-unwraps 6-axis non-overlapping mesh UV charts into a compact packed atlas (`512` / `1024` / `2048` px, 4px gutter bleed)
  * Runs coarse-to-fine 2D affine silhouette registration (`--align on`) between the 3D geometry and each panel of a 2×2 or single-view reference image
  * Performs Z-buffered per-texel multi-view blending (`--mode auto|front|front-back|4view`), morphological anti-halo edge erosion (`--erode`), perceptual color guard (`--color-guard`, `--guard-exempt`), and excluded-prop Z-buffer bleed suppression (`--exclude-parts`, `--occluder-pad`)
  * Exports linear-filtered textured `.glb` (`TEXCOORD_0`) and per-face UV `.bbmodel` 5.0 with roundtrip support

---

## Agent Workflow

1. Give the compact specification to your AI agent:
   ```sh
   ./target/release/hakobench spec
   # Or fetch JSON Schema:
   ./target/release/hakobench spec --schema
   ```
2. Pipe or pass the generated JSON to export `.glb`, `.bbmodel`, and studio preview PNGs in one shot:
   ```sh
   cat model.json | ./target/release/hakobench build - \
     --glb out.glb \
     --bbmodel out.bbmodel \
     --render out_4view.png \
     --strip walk:4:out_walk_strip.png \
     --preset pyxel \
     --strict
   ```
3. *(Optional)* Bake a 2×2 orthographic turnaround sheet directly onto the low-poly geometry:
   ```sh
   ./target/release/hakobench project turnaround_2x2.png examples/clockwork_owl.json \
     --mode auto \
     --atlas-size 1024 \
     --glb clockwork_owl_proj.glb \
     --bbmodel clockwork_owl_proj.bbmodel \
     --render clockwork_owl_proj_4view.png
   ```
4. Let the agent iterate in milliseconds using `inspect` / `lint` **Zero-Vision JSON feedback** (occluded parts, low contrast, floating parts), and inspect the final 4-view / animation-strip PNGs once at the end.

---

## Subcommands

| Command | Purpose |
|---|---|
| `hakobench spec [--schema]` | Print the compact AI specification (or JSON Schema) |
| `hakobench build <in.json\|-> ...` | Build `.glb` / `.bbmodel` / multi-view PNG / strip PNG from declarative JSON |
| `hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]` | Convert `.bbmodel` headlessly to `.glb` |
| `hakobench render <in.json\|in.bbmodel> -o <out.png> [--views 4\|6] [--anim name] [--time sec] [--frames N] [--outline auto\|on\|off] [--bones] [--size 512] [--preset pyxel]` | Render studio multi-view or animation-strip PNG on CPU |
| `hakobench inspect <in.json\|in.bbmodel> [--preset pyxel]` | Report bounds, triangle/bone counts, animations, and Zero-Vision visual metrics |
| `hakobench lint <in.json\|in.bbmodel> [--preset pyxel] [--strict]` | Check connectivity, penetration, occlusion, contrast, UV integrity, and optional preset limits |
| `hakobench match <media.(png\|jpg\|jpeg\|mp4\|mov\|webm)> [<in.json\|in.bbmodel>] ...` | Inspect reference palettes/silhouettes or score a model against 2x2 sheets & turntable videos (`--sheet` / `--diff`, `ffmpeg` required for videos) |
| `hakobench project <media.(png\|jpg\|jpeg)> <in.json\|in.bbmodel> ...` | Project front / back / 4-view reference images onto auto-unwrapped mesh UV atlases (`--mode`, `--bake`, `--align`, `--erode`, `--atlas-size`, `--exclude-parts`, `--occluder-pad`, `--color-guard`) |

---

## Reference Prompt Templates (`prompts/`)

* `prompts/turnaround_4view.txt` — Engine-agnostic 2×2 orthographic 4-view turnaround sheet prompt (`<SUBJECT>` slot)
* `prompts/turntable_mp4.txt` — Smooth 360° orthographic turntable video prompt (`<SUBJECT>` slot)
* `prompts/showcase_subjects.md` — 5 original `<SUBJECT>` descriptions across characters, mechs, vehicles, and creatures

---

## Sample Models (`examples/`)

* `examples/clockwork_owl.json` — Clockwork astronomical owl automaton with astrolabe chest cage & rotating wind-up key
* `examples/teapot_airship.json` — Alchemist's teapot airship with spinning side rotors, bow spout & slung gondola
* `examples/cyber_maiden.json` — Box-UV + low-poly hybrid armored character with pixel-art face, ponytail & `walk` animation
* `examples/kitsune_automaton.json` — Origami-armored fox automaton with faceted mask, floating paper lantern & 4 fanned tails (`idle` / `walk`)
* `examples/santa_claus.json` — Low-poly Santa Claus & gift sack (with `walk` animation)
* `examples/reindeer_sleigh.json` — Glowing-nose reindeer & wooden sleigh with gifts (with `trot` animation)
* `examples/xmas_tree_lantern.json` — Beveled snow plinth, ornament tree & swinging hex lantern (with `glow_sway` animation)

```sh
./target/release/hakobench build examples/santa_claus.json \
  --glb santa_claus.glb \
  --bbmodel santa_claus.bbmodel \
  --render santa_claus_4view.png \
  --strip walk:4:santa_claus_walk_strip.png \
  --preset pyxel \
  --strict
```

`santa_claus`, `reindeer_sleigh` and `xmas_tree_lantern` are Pyxel-ready and pass `--preset pyxel --strict`. The other four are general-purpose models (about 2,300–3,000 triangles), so they pass `--strict` but get Pyxel warnings such as the 1,000-triangle recommendation.

---

## Best Fit & Limitations

### Best Fit
* **Stylized low-poly & box assets**: Chibi / retro-3D characters, mascots, mechs, automatons, vehicles, creatures, and diorama / game props where faceted or toy-like geometry is the intended aesthetic.
* **UV-projected stylized characters & painted props**: When paired with an orthographic 2×2 reference sheet, `project` transfers painted facial expressions, clothing motifs, gradients, and surface textures directly onto clean, bone-rigged low-poly geometry without leaving blocky single-color surfaces or losing `.bbmodel` editability.
* **Fast headless generation**: Let an AI agent iterate in milliseconds (zero GPU, zero GUI) from declarative JSON or reference media, then export engine-agnostic `.glb` (glTF 2.0) and `.bbmodel` 5.0 (`--preset pyxel` is optional).
* **Primary vs. optional media inputs**: 2×2 orthographic 4-view `png`/`jpg` turnaround sheets are the zero-dependency primary workflow for `match` and `project`. Optional `.mp4`/`.mov`/`.webm` 360° turntable support (via local `ffmpeg`) helps `match` evaluate angles cleanly when multi-view still images suffer from pose drift.
* **Clean hand-off to GUI tools**: Because `.bbmodel` preserves bone hierarchy, animations, materials, and projected UV atlases, you can open the output in Blockbench for final visual polish or custom pixel painting.

### Limitations (Out of Scope)
* **Not a neural organic sculptor**: Geometry is still built from explicit procedural primitives (`cube`, `sphere`, `capsule`, `lathe`, `tube`, `strand`, etc.), so silhouette fidelity depends on how closely the procedural base mesh matches the target art. Fine sculpted micro-geometry (individual fingers without explicit bones/shapes, complex cloth folds, or photorealistic anatomy) is limited to what procedural shapes provide.
* **Projection depends on orthographic consistency & alignment**: `project` expects reasonably orthographic reference views with matching silhouettes. Strong perspective foreshortening, large pose discrepancies between front/side/back views, or tightly overlapping back props can cause boundary stretching or occlusion artifacts unless tuned with `--mode front-back`, `--exclude-parts`, `--occluder-pad`, or manual Blockbench cleanup.
* **Lint after projection**: `lint` compares adjacent parts by their base material colors. A projected `.bbmodel` can therefore report `low_contrast_adjacent` warnings (and fail `--strict`) even when the painted texture looks fine.
* **Resolution limits**: `seg` <= 256, `rings` <= 128, `tube_seg` <= 128, and at most 200k triangles per part / 1M low-poly triangles per model, so a typo cannot exhaust memory.
* **Rigid-body animation only**: Bone tracks apply rigid pivot transforms (rotation/translation), not smooth vertex-weighted skinning.
* **When to use other tools**: For unconstrained photorealistic or high-poly figurine geometry reconstruction from a single illustration, use neural Image-to-3D models (e.g., TRELLIS, Hunyuan3D) or full sculpting/character suites (e.g., Blender, VRoid).

---

## License

MIT License — [LICENSE](LICENSE) (`Copyright (c) 2026 haruka_apps`)
