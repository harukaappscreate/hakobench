# hakobench

English | [日本語](README.ja.md)

A single-binary, **agent-first headless 3D (box + low-poly) modeler, rigid animation engine, and Zero-GPU multi-view UV projector** with no UI, no Electron, and no GPU required.

* **Input**: Compact declarative JSON (`Box-UV` cubes + 8 procedural low-poly shapes including `strand`, relative `anchor` placement, `mirror_x` symmetry, bone animations, and `expect_visible` checks), `.bbmodel`, or reference images/videos (`png`/`jpg`/`jpeg`/`mp4`) via `match` and `project`
* **Automatic pipeline**: Shelf-packed Box UV atlases (power-of-two size, 1px padding, zero overlap) + PBR material merging (`metallic` / `roughness` / `emissive`) + contact-graph connectivity check + **Zero-Vision Visual Diagnostics** (6-view ID-buffer occlusion, burial, adjacent contrast, and front-visibility checks) + **Multi-View UV Projection Baking** (auto-unwrapped UV charts + 2D silhouette registration + Z-buffered blending)
* **Output**: Standard engine-agnostic `.glb` (glTF 2.0, textured & untextured PBR), `.bbmodel` 5.0 (mixed `cube` / `mesh` + per-face UV roundtrip support), Zero-GPU multi-view / animation-strip PNGs, silhouette/color diff sheets, projected UV atlases, engine-agnostic 2D sprite sheets + Aseprite/AutoSprite JSON atlases + animated GIF previews (`sprite`), and spatial + visual diagnostic JSON
* **Offline & independent**: Runs without a network connection; no code is copied from other modeling software

> **Format compatibility note**: `.bbmodel` and `.glb` import/export are independent format-compatible implementations; `hakobench` is not affiliated with the Blockbench project.
>
> **Not official, no warranty**: `hakobench` is not an official Pyxel tool (the `--preset pyxel` option only targets Pyxel). It comes with no warranty; use it at your own risk.

![The 8 sample models in examples/, drawn by hakobench render --lit](docs/examples.png)

*The 8 sample models in [`examples/`](examples/), drawn by `hakobench render --views 4 --lit` itself (only the slanted view of each is shown).*

---

## Build & Install

Tested on macOS (Apple Silicon) and Linux. Windows is not tested. A Rust toolchain is required.

### Recommended: `cargo install`

```sh
cargo install --path .
```

This puts `hakobench` in `~/.cargo/bin`, so it works from any terminal, including terminals opened by an AI agent.

### pip (via `maturin`)

```sh
pip install .
```

This installs `hakobench` into the active Python environment. If that is a virtual environment (`.venv`), the command is only found while it is activated. Tell your AI agent the full path (for example `.venv/bin/hakobench`) if it opens its own terminal.

### Build only

```sh
cargo build --release   # binary: target/release/hakobench
maturin build --release # standalone wheel
```

---

## Supported Shapes, Diagnostics & UV Projection

* **Box primitive (`cube`)**: Pixel painting via `fill` / `dots` / `grid` / `legend`, JSON-written `pattern` textures (`brick` / `tile` / `plank` / `stripe` / `noise`), PNG/JPEG `image` files on faces (signs, posters, labels; whole picture or a `rect` of it, path relative to the JSON; up to 256 px by default, `max_px` up to 1024 for fine text), automatic Box UV packing, and optional `bevel` corners; palette `metallic` / `roughness` / `emissive` carry over to the cube's textured GLB material
* **9 procedural low-poly shapes**: `cylinder` / `cone`, `sphere` (ellipsoid), `capsule`, `torus`, `lathe` (revolved profile), `extrude` (flat outline made solid: gable roofs, stairs, L-shaped walls; takes a `pattern` that runs around the outline, e.g. tiled roofs or a planked rounded lid; `open: true` + `thickness` makes a bent plate along an open line, e.g. a hollow lid), `tube` (curved spine), and `strand` (curved crescent/diamond ribbon & hair lock with `orient_center`, `widths`, `thickness`, `twist`, and `subdiv`), plus `smooth: true | false` and `scale: [sx, sy, sz]`
* **Author & license**: top-level `author` / `license` (e.g. `"CC0-1.0"`) are written to the GLB `asset.copyright`, so a model taken out of an asset pack still carries them
* **Repeat placement**: `repeat` copies a part in a line, a grid, a circle, or scattered over an area (seeded, with `min_gap` and `random_turn`)
* **Lit preview**: `render --lit` adds a sun with cast shadows and a ground plane to judge the finished look (the GLB is unchanged)
* **Zero-Vision Visual Diagnostics (zero image tokens required)**:
  * `lint` runs a 6-view software raster probe to catch `hidden_part` (with exact `occluder` part name), `mostly_buried`, `low_contrast_adjacent`, `pyxel_color_collision`, and `expect_visible` (`front` / `any`) errors in milliseconds using pure JSON; a part that an animation brings into view (coins under an opening lid) is not reported as hidden
  * `inspect [--preset pyxel]` reports front aspect ratio, fill ratio, left-right silhouette symmetry score, visible view list, and per-part front exposure (`front_vis`)
* **Zero-GPU Multi-View UV Projection (`project`)**:
  * Auto-unwraps 6-axis non-overlapping mesh UV charts into a compact packed atlas (`512` / `1024` / `2048` px, 4px gutter bleed)
  * Runs coarse-to-fine 2D affine silhouette registration (`--align on`) between the 3D geometry and each panel of a 2×2 or single-view reference image
  * Performs Z-buffered per-texel multi-view blending (`--mode auto|front|front-back|4view`), morphological anti-halo edge erosion (`--erode`), perceptual color guard (`--color-guard`, `--guard-exempt`), and excluded-prop Z-buffer bleed suppression (`--exclude-parts`, `--occluder-pad`)
  * Exports linear-filtered textured `.glb` (`TEXCOORD_0`) and per-face UV `.bbmodel` 5.0 with roundtrip support

---

## Agent Workflow

`hakobench` is made for AI agents that can run terminal commands (for example coding agents). You do not write the JSON yourself: ask the agent for a model in one message, and it writes the JSON, builds, reads the diagnostics and fixes the JSON on its own.

Example request to an agent:

> Use hakobench to make a small black cat mascot. First run `hakobench spec` and read it. Write the model JSON, then run `hakobench build cat.json --glb cat.glb --bbmodel cat.bbmodel --render cat_4view.png --strict` and fix the JSON until there are 0 errors and 0 warnings. Show me the 4-view PNG at the end.
>
> *(Optional, for 2D games)* Then also make a 32 px, 4-direction walk sprite sheet and a GIF preview with `hakobench sprite`.

### A real run: one sentence, one black cat

We asked an AI agent in a new chat, which had never used hakobench, only this (translated from Japanese):

> Use hakobench to make a black cat. Put it in *(a folder)*.

The agent read `hakobench spec` by itself, wrote a 44-part JSON with 11 bone groups and `idle` / `walk` animations, and fixed it until `lint --strict` reported 0 errors and 0 warnings. It also wrote the `.glb`, the `.bbmodel` (opens in Blockbench) and the preview PNGs. The JSON is kept unchanged as [`examples/kuroneko.json`](examples/kuroneko.json); the picture below is that JSON drawn again with the current version (`render --views 4 --lit`).

![The black cat the agent made: slanted, front, side and top views](docs/kuroneko_4view.png)

What the agent does:

1. Reads the compact specification (`hakobench spec`, about 1,600 words, with a valid example and every key) or the JSON Schema (`hakobench spec --schema`).
2. Writes the model JSON and builds everything in one shot:
   ```sh
   hakobench build model.json \
     --glb out.glb \
     --bbmodel out.bbmodel \
     --render out_4view.png \
     --strip walk:4:out_walk_strip.png \
     --strict
   ```
3. Iterates in milliseconds on the **Zero-Vision JSON feedback** from `build` / `lint` / `inspect` (hidden or floating parts, low contrast, missing `expect_visible` parts), and looks at the PNGs only at the end.
4. *(Optional)* Bakes a 2×2 orthographic turnaround sheet onto the model. The sheet must be TL FRONT, TR BACK, bottom RIGHT/LEFT; the `render --views 4` check sheet (ISO/FRONT/SIDE/TOP) does not work here. To repaint the model's own views, start from `hakobench render model.json --views ref -o turnaround_2x2.png`:
   ```sh
   hakobench project turnaround_2x2.png model.json \
     --mode auto --atlas-size 1024 \
     --glb model_proj.glb --bbmodel model_proj.bbmodel --render model_proj_4view.png
   ```
5. *(Optional)* Bakes 2D game sprites from the same model (see [`sprite`](#2d-sprite-sheet--animated-gif-export-sprite)):
   ```sh
   hakobench sprite model.json --anim walk --frames 4 --dirs 4 --cell 32 \
     --shade toon -o model_walk.png --gif model_walk.gif
   ```

With a chat-only AI (no terminal), you can still paste the `spec` output into the chat, save the JSON it writes, run `build` yourself, and paste the result back.

---

## Subcommands

| Command | Purpose |
|---|---|
| `hakobench spec [--schema]` | Print the compact AI specification (or JSON Schema) |
| `hakobench build <in.json\|-> ...` | Build `.glb` / `.bbmodel` / multi-view PNG / strip PNG from declarative JSON (`--strict` with `--profile` / `--min-severity` like `lint`) |
| `hakobench pack <folder> -o <out_folder> [--strict] [--min-severity ...] [--require author,license] [--size 256] [--cols 4] [--lit]` | Build every model JSON in a folder for an asset pack (`--require author,license` fails models without them): GLBs, unlabeled ISO previews, and a catalog (`catalog.csv` / `.md` / `.json` with author, license, size in m, triangles, GLB size, status, plus `catalog.png` with all previews) |
| `hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]` | Convert `.bbmodel` headlessly to `.glb` |
| `hakobench render <in.json\|in.bbmodel> -o <out.png> [--views 4\|6\|ref] [--anim name] [--time sec] [--frames N] [--lit] [--outline auto\|on\|off] [--bones] [--size 512] [--preset pyxel]` | Render studio multi-view or animation-strip PNG on CPU |
| `hakobench inspect <in.json\|in.bbmodel> [--preset pyxel]` | Report bounds, triangle/bone counts, animations, and Zero-Vision visual metrics |
| `hakobench lint <in.json\|in.bbmodel> [--preset pyxel] [--profile full\|scene] [--min-severity high\|medium\|low] [--strict]` | Check connectivity, penetration, occlusion, contrast, UV integrity, pivots, unknown keys (typos), and optional preset limits. Each warning has a `severity`, `counts` totals them, and `--profile scene` lists only high/medium ones (high first) for big scenes |
| `hakobench match <media.(png\|jpg\|jpeg\|mp4\|mov\|webm)> [<in.json\|in.bbmodel>] ...` | Inspect reference palettes/silhouettes or score a model against 2x2 sheets & turntable videos (`--sheet` / `--diff`, `ffmpeg` required for videos) |
| `hakobench project <media.(png\|jpg\|jpeg)> <in.json\|in.bbmodel> ...` | Project front / back / 4-view reference images onto auto-unwrapped mesh UV atlases (`--mode`, `--bake`, `--align`, `--erode`, `--atlas-size`, `--exclude-parts`, `--occluder-pad`, `--color-guard`) |
| `hakobench sprite <in.json\|in.bbmodel\|-> -o <out.png> ...` | Render consistent 1/2/4/8-direction 2D sprite sheets (`--cell`, `--view`, `--shade`, `--outline`, `--inner-outline`, `--ssaa`, `--palette`) + Aseprite/AutoSprite atlas JSON + optional animated `--gif` |

### 2D Sprite Sheet & Animated GIF Export (`sprite`)

Because `hakobench` authors the 3D geometry and bone animations directly, the `sprite` subcommand lets you bake matching 2D sprite sheets across multiple directions (`1`/`2`/`4`/`8`) and animations (`--anims`) in milliseconds without proportions or outfits drifting between frames (best suited for `32`–`96` px game sprites; cells `8`–`512` px are supported):

```sh
hakobench sprite examples/santa_claus.json \
  --anim walk --frames 4 --view topdown --dirs 4 \
  --cell 32 --shade toon --outline dark --inner-outline dark \
  -o santa_4dir.png --gif santa_4dir.gif
```

![Santa walking in 4 directions, made by the command above (shown 3x with --gif-scale 3)](docs/santa_walk.gif)

* Ground-locked orthographic framing keeps feet aligned across every direction and frame.
* Auto `2×2` coverage SSAA (`--ssaa 2` default for `<= 128` px) prevents thin weapons, tails, or straps from breaking into dashed pixels while keeping crisp binary transparency.
* Outputs Aseprite JSON array (`--atlas-format aseprite`, default, with millisecond `duration` and `frameTags`) or AutoSprite-compatible JSON (`--atlas-format autosprite`), plus an infinite-looping animated `--gif` preview with zero external dependencies.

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
* `examples/kuroneko.json` — Black cat with a red collar and bell (`idle` / `walk`), written by an AI agent from one sentence (see [A real run](#a-real-run-one-sentence-one-black-cat))
* `examples/brick_shop.json` — Brick shop with an `extrude` gable roof and stairs, `pattern` walls / door / awning / pavement, and `repeat` street lamps & scattered crates (try `render --lit`)

```sh
hakobench build examples/santa_claus.json \
  --glb santa_claus.glb \
  --bbmodel santa_claus.bbmodel \
  --render santa_claus_4view.png \
  --strip walk:4:santa_claus_walk_strip.png \
  --preset pyxel \
  --strict
```

`santa_claus`, `reindeer_sleigh` and `xmas_tree_lantern` are Pyxel-ready and pass `--preset pyxel --strict`. The other four characters are general-purpose models (about 2,300–3,000 triangles), so they pass `--strict` but get Pyxel warnings such as the 1,000-triangle recommendation. `brick_shop` passes `--strict`; with `--preset pyxel` it warns that its 512 px pattern atlas is larger than the 256 px Pyxel recommendation.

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
