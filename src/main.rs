//! CLI entry point for `hakobench`.
#![recursion_limit = "256"]

mod analyze;
mod bbmodel;
mod codec;
mod geom;
mod gif;
mod glb;
mod image_tex;
mod input;
mod math;
mod media_match;
mod model;
mod pack;
mod pattern;
mod project;
mod render;
mod repeat;
mod spec_cmd;
mod sprite;
mod uv_pack;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::process;
use std::time::Instant;

use serde_json::{json, Value};

use crate::analyze::{apply_lint_view, inspect_model, lint_model, parse_min_severity, LintReport};
use crate::bbmodel::{export_bbmodel, parse_bbmodel};
use crate::codec::{encode_png, quantize_rgb_pyxel, quantize_rgba_image_pyxel};
use crate::glb::export_glb;
use crate::input::parse_ai_json_in;
use crate::media_match::{run_match, LayoutMode, MatchOptions};
use crate::model::Model;
use crate::project::{run_project, BakeMode, FitMode, ProjectMode, ProjectOptions, SideOrder};
use crate::render::{parse_views_arg, render_anim_strip_png, render_views_png, OutlineMode, RenderOptions};
use crate::spec_cmd::{compact_spec, json_schema};
use crate::sprite::{
    parse_hex_palette, render_sprite_sheet, AnimRequest, AtlasFormat, SpriteOptions,
    SpriteOutline, SpritePalette, SpriteShade, SpriteViewPreset,
};

fn main() {
    if let Err(err) = run() {
        eprintln!("hakobench error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "spec" => cmd_spec(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "convert" => cmd_convert(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "lint" => cmd_lint(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "match" => cmd_match(&args[1..]),
        "project" => cmd_project(&args[1..]),
        "sprite" => cmd_sprite(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Run `hakobench --help` for usage."
        )),
    }
}

fn print_usage() {
    println!(
        "\
hakobench - headless 3D box & low-poly modeler, rigid animation, and UV projection CLI

USAGE:
  hakobench spec    [--schema]
  hakobench build   <input.json|-> [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png]
                    [--strip anim:4:out.png] [--views 4|6|ref] [--lit] [--outline auto|on|off] [--bones] [--size 512] [--preset pyxel]
                    [--strict] [--profile full|scene] [--min-severity high|medium|low]
  hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]
  hakobench render  <in.json|in.bbmodel> -o <out.png> [--views 4|6|ref] [--anim <name>] [--time <sec>]
                    [--frames N] [--lit] [--outline auto|on|off] [--bones] [--size 512] [--preset pyxel]
  hakobench inspect <in.json|in.bbmodel> [--preset pyxel]
  hakobench lint    <in.json|in.bbmodel> [--preset pyxel] [--profile full|scene] [--min-severity high|medium|low] [--strict]
  hakobench pack    <folder> -o <out_folder> [--strict] [--profile full|scene] [--min-severity high|medium|low]
                    [--require author,license] [--size 256] [--cols 4] [--lit] [--preset pyxel]
  hakobench match   <media.(png|jpg|jpeg|mp4|mov|webm)> [<in.json|in.bbmodel>]
                    [--layout auto|2x2|single] [--frames N] [--times t0,t1,t2,t3]
                    [--bg-tol 28] [--preset pyxel] [--sheet out.png] [--diff out.png] [--size 160]
  hakobench project <media.(png|jpg|jpeg)> <in.json|in.bbmodel>
                    [--mode auto|front|front-back|4view] [--bake atlas|direct] [--fit bbox|height]
                    [--align on|off] [--erode 2] [--atlas-size 1024]
                    [--parts a,b] [--exclude-parts a,b] [--occluder-pad 0] [--color-guard 0] [--guard-exempt a,b]
                    [--tile 512] [--min-dot 0.25] [--bg-tol 28] [--side-order auto|lr|rl]
                    [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--atlas out_atlas.png]
                    [--views 4|6|ref] [--size 768] [--outline auto|on|off]
  hakobench sprite  <in.json|in.bbmodel|-> -o <out.png> [--cell 32|WxH] [--view front|side|topdown|iso]
                    [--pitch deg] [--yaw deg] [--dirs 1|2|4|8] [--anim name [--frames 4] | --anims a:4,b:6]
                    [--cols N] [--outline off|black|dark] [--inner-outline off|dark|black] [--shade smooth|toon|flat]
                    [--ssaa 1|2] [--palette none|auto16|auto32|pyxel16|file.hex] [--bg transparent|#RRGGBB]
                    [--pad N] [--fps N] [--atlas out-atlas.json | --no-atlas] [--atlas-format aseprite|autosprite]
                    [--gif preview.gif [--gif-scale N]] [--preset pyxel]
"
    );
}

fn parse_preset_value(val: &str) -> Result<bool, String> {
    match val {
        "pyxel" => Ok(true),
        other => Err(format!("unknown preset '{other}' (supported: pyxel)")),
    }
}

fn parse_outline_mode(val: &str) -> Result<OutlineMode, String> {
    match val {
        "auto" => Ok(OutlineMode::Auto),
        "on" => Ok(OutlineMode::On),
        "off" => Ok(OutlineMode::Off),
        other => Err(format!("invalid --outline '{other}' (expected auto|on|off)")),
    }
}

fn read_input_source(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))
    }
}

fn load_model_auto(path: &str, preset_pyxel: bool) -> Result<Model, String> {
    let src = read_input_source(path)?;
    let is_bbmodel = if path.ends_with(".bbmodel") {
        true
    } else {
        let v: Value =
            serde_json::from_str(&src).map_err(|e| format!("invalid JSON in '{path}': {e}"))?;
        v.get("elements").is_some() || v.get("meta").is_some()
    };

    if is_bbmodel {
        let mut model = parse_bbmodel(&src)?;
        if preset_pyxel {
            for tex in &mut model.textures {
                quantize_rgba_image_pyxel(&mut tex.rgba);
                tex.png_bytes = encode_png(tex.width, tex.height, &tex.rgba.pixels)?;
            }
            for mat in &mut model.materials {
                let rgb = quantize_rgb_pyxel([mat.color[0], mat.color[1], mat.color[2]]);
                mat.color = [rgb[0], rgb[1], rgb[2], mat.color[3]];
                if mat.emissive != [0, 0, 0] {
                    mat.emissive = quantize_rgb_pyxel(mat.emissive);
                }
            }
        }
        Ok(model)
    } else {
        let base = if path == "-" {
            None
        } else {
            std::path::Path::new(path).parent()
        };
        parse_ai_json_in(&src, preset_pyxel, base)
    }
}

fn cmd_spec(args: &[String]) -> Result<(), String> {
    let mut schema = false;
    for a in args {
        match a.as_str() {
            "--schema" => schema = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s => return Err(format!("unknown flag '{s}'")),
        }
    }
    if schema {
        let out = serde_json::to_string_pretty(&json_schema())
            .map_err(|e| format!("failed to format schema: {e}"))?;
        println!("{out}");
    } else {
        print!("{}", compact_spec());
    }
    Ok(())
}

/// Reads `--profile full|scene` / `--min-severity high|medium|low` at `args[*i]`
/// (shared by `lint`, `build` and `pack`). Returns false when the flag is not one of them.
fn parse_lint_view_flag(
    args: &[String],
    i: &mut usize,
    profile: &mut Option<String>,
    min_severity: &mut Option<&'static str>,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--profile" => {
            *i += 1;
            let val = args
                .get(*i)
                .ok_or_else(|| "--profile requires full|scene".to_string())?;
            match val.as_str() {
                "full" | "scene" => *profile = Some(val.clone()),
                other => return Err(format!("invalid --profile '{other}' (expected full|scene)")),
            }
            Ok(true)
        }
        "--min-severity" => {
            *i += 1;
            let val = args
                .get(*i)
                .ok_or_else(|| "--min-severity requires high|medium|low".to_string())?;
            *min_severity = Some(parse_min_severity(val)?);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Applies `--profile` / `--min-severity` to a lint report (no flags = report unchanged).
fn apply_view_flags(report: &mut LintReport, profile: Option<String>, min_severity: Option<&'static str>) {
    if profile.is_some() || min_severity.is_some() {
        // scene: big scenes produce hundreds of cosmetic notes; show high+medium, high first.
        let prof = profile.unwrap_or_else(|| "full".to_string());
        let default_min = if prof == "scene" { "medium" } else { "low" };
        apply_lint_view(report, &prof, min_severity.unwrap_or(default_min));
    }
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut profile: Option<String> = None;
    let mut min_severity: Option<&'static str> = None;
    let mut out_glb: Option<String> = None;
    let mut out_bbmodel: Option<String> = None;
    let mut out_render: Option<String> = None;
    let mut strips: Vec<(String, u32, String)> = Vec::new();
    let mut preset_pyxel = false;
    let mut strict = false;
    let mut render_opts = RenderOptions::default();

    let mut i = 0;
    while i < args.len() {
        if parse_lint_view_flag(args, &mut i, &mut profile, &mut min_severity)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--glb" => {
                i += 1;
                out_glb = Some(
                    args.get(i)
                        .ok_or_else(|| "--glb requires an output path".to_string())?
                        .clone(),
                );
            }
            "--bbmodel" => {
                i += 1;
                out_bbmodel = Some(
                    args.get(i)
                        .ok_or_else(|| "--bbmodel requires an output path".to_string())?
                        .clone(),
                );
            }
            "--render" => {
                i += 1;
                out_render = Some(
                    args.get(i)
                        .ok_or_else(|| "--render requires an output path".to_string())?
                        .clone(),
                );
            }
            "--strip" => {
                i += 1;
                let spec = args
                    .get(i)
                    .ok_or_else(|| "--strip requires <anim>:<frames>:<out.png>".to_string())?;
                strips.push(parse_strip_arg(spec)?);
            }
            "--outline" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--outline requires auto|on|off".to_string())?;
                render_opts.outline = parse_outline_mode(val)?;
            }
            "--bones" => render_opts.show_bones = true,
            "--lit" => render_opts.lit = true,
            "--views" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--views requires 4, 6 or ref".to_string())?;
                let v = parse_views_arg(val)?;
                render_opts.views = v;
            }
            "--size" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--size requires pixels".to_string())?;
                render_opts.size = val.parse().map_err(|_| format!("invalid --size '{val}'"))?;
            }
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "--strict" => strict = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| "missing <input.json|->".to_string())?;
    let model = load_model_auto(&in_path, preset_pyxel)?;
    let mut report = lint_model(&model, preset_pyxel);
    apply_view_flags(&mut report, profile, min_severity);

    if !report.errors.is_empty() || (strict && !report.warnings.is_empty()) {
        let report_json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize lint report: {e}"))?;
        eprintln!("{report_json}");
        return Err(format!(
            "lint failed ({} errors, {} warnings)",
            report.errors.len(),
            report.warnings.len()
        ));
    }

    let mut written: Vec<String> = Vec::new();
    if let Some(ref p) = out_glb {
        let bytes = export_glb(&model)?;
        fs::write(p, &bytes).map_err(|e| format!("failed to write '{p}': {e}"))?;
        written.push(p.clone());
    }
    if let Some(ref p) = out_bbmodel {
        let text = export_bbmodel(&model)?;
        fs::write(p, text).map_err(|e| format!("failed to write '{p}': {e}"))?;
        written.push(p.clone());
    }
    if let Some(ref p) = out_render {
        let png = render_views_png(&model, &render_opts)?;
        fs::write(p, &png).map_err(|e| format!("failed to write '{p}': {e}"))?;
        written.push(p.clone());
    }
    for (anim, frames, p) in &strips {
        let png = render_anim_strip_png(
            &model,
            anim,
            *frames,
            render_opts.size,
            render_opts.show_bones,
            render_opts.outline,
        )?;
        fs::write(p, &png).map_err(|e| format!("failed to write '{p}': {e}"))?;
        written.push(p.clone());
    }

    let out = json!({
        "inspect": inspect_model(&model, false),
        "lint": {
            "ok": report.ok,
            "errors": report.errors.len(),
            "warnings": report.warnings.len(),
        },
        "outputs": written,
    });
    println!(
        "{}",
        serde_json::to_string(&out).map_err(|e| format!("failed to format output: {e}"))?
    );
    Ok(())
}

fn parse_strip_arg(spec: &str) -> Result<(String, u32, String), String> {
    let mut parts = spec.splitn(3, ':');
    let anim = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("invalid --strip '{spec}' (expected <anim>:<frames>:<out.png>)"))?;
    let frames_str = parts
        .next()
        .ok_or_else(|| format!("invalid --strip '{spec}' (expected <anim>:<frames>:<out.png>)"))?;
    let out_path = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("invalid --strip '{spec}' (expected <anim>:<frames>:<out.png>)"))?;
    let frames: u32 = frames_str
        .parse()
        .map_err(|_| format!("invalid frame count '{frames_str}' in --strip"))?;
    if frames == 0 {
        return Err("--strip frame count must be >= 1".to_string());
    }
    Ok((anim.to_string(), frames, out_path.to_string()))
}

fn cmd_convert(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut preset_pyxel = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(
                    args.get(i)
                        .ok_or_else(|| "-o requires an output path".to_string())?
                        .clone(),
                );
            }
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| "missing input .bbmodel path".to_string())?;
    let out_path = output.ok_or_else(|| "missing -o <out.glb> path".to_string())?;

    let model = load_model_auto(&in_path, preset_pyxel)?;
    let glb_bytes = export_glb(&model)?;
    fs::write(&out_path, &glb_bytes)
        .map_err(|e| format!("failed to write '{out_path}': {e}"))?;
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut preset_pyxel = false;
    let mut frames: Option<u32> = None;
    let mut opts = RenderOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(
                    args.get(i)
                        .ok_or_else(|| "-o requires an output path".to_string())?
                        .clone(),
                );
            }
            "--views" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--views requires 4, 6 or ref".to_string())?;
                let v = parse_views_arg(val)?;
                opts.views = v;
            }
            "--anim" => {
                i += 1;
                opts.anim = Some(
                    args.get(i)
                        .ok_or_else(|| "--anim requires a name".to_string())?
                        .clone(),
                );
            }
            "--time" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--time requires seconds".to_string())?;
                opts.time = val
                    .parse()
                    .map_err(|_| format!("invalid --time '{val}'"))?;
            }
            "--frames" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--frames requires count".to_string())?;
                let n: u32 = val
                    .parse()
                    .map_err(|_| format!("invalid --frames '{val}'"))?;
                if n == 0 {
                    return Err("--frames must be >= 1".to_string());
                }
                frames = Some(n);
            }
            "--outline" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--outline requires auto|on|off".to_string())?;
                opts.outline = parse_outline_mode(val)?;
            }
            "--bones" => opts.show_bones = true,
            "--lit" => opts.lit = true,
            "--size" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--size requires pixels".to_string())?;
                opts.size = val
                    .parse()
                    .map_err(|_| format!("invalid --size '{val}'"))?;
            }
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| "missing input path".to_string())?;
    let out_path = output.ok_or_else(|| "missing -o <out.png> path".to_string())?;

    let model = load_model_auto(&in_path, preset_pyxel)?;
    let png_bytes = if let Some(n) = frames {
        let anim_name = opts
            .anim
            .as_deref()
            .ok_or_else(|| "--frames requires --anim <name>".to_string())?;
        render_anim_strip_png(&model, anim_name, n, opts.size, opts.show_bones, opts.outline)?
    } else {
        render_views_png(&model, &opts)?
    };
    fs::write(&out_path, &png_bytes)
        .map_err(|e| format!("failed to write '{out_path}': {e}"))?;
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut preset_pyxel = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }
    let in_path = input.ok_or_else(|| "missing input path".to_string())?;
    let model = load_model_auto(&in_path, preset_pyxel)?;
    let val = inspect_model(&model, true);
    println!(
        "{}",
        serde_json::to_string(&val).map_err(|e| format!("failed to format inspect JSON: {e}"))?
    );
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut profile: Option<String> = None;
    let mut min_severity: Option<&'static str> = None;
    let mut opts = pack::PackOptions {
        strict: false,
        size: 256,
        cols: 4,
        lit: false,
        preset_pyxel: false,
        require_author: false,
        require_license: false,
    };
    let mut i = 0;
    while i < args.len() {
        if parse_lint_view_flag(args, &mut i, &mut profile, &mut min_severity)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                out_dir = Some(args.get(i).ok_or_else(|| "-o requires an output folder".to_string())?.clone());
            }
            "--strict" => opts.strict = true,
            "--lit" => opts.lit = true,
            "--require" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| "--require needs author,license (or one of them)".to_string())?;
                for key in val.split(',').map(|k| k.trim()).filter(|k| !k.is_empty()) {
                    match key {
                        "author" => opts.require_author = true,
                        "license" => opts.require_license = true,
                        other => return Err(format!("unknown --require '{other}' (expected author, license)")),
                    }
                }
            }
            "--size" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| "--size requires pixels".to_string())?;
                opts.size = val.parse().map_err(|_| format!("invalid --size '{val}'"))?;
                if !(64..=1024).contains(&opts.size) {
                    return Err("--size must be 64..1024".to_string());
                }
            }
            "--cols" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| "--cols requires a number".to_string())?;
                opts.cols = val.parse().map_err(|_| format!("invalid --cols '{val}'"))?;
            }
            "--preset" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| "--preset requires a value".to_string())?;
                opts.preset_pyxel = parse_preset_value(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }
    let in_dir = input.ok_or_else(|| "missing <folder> with model .json files".to_string())?;
    let out_dir = out_dir.ok_or_else(|| "missing -o <output folder>".to_string())?;
    if std::path::Path::new(&in_dir) == std::path::Path::new(&out_dir) {
        return Err("-o must be a different folder from the input folder".to_string());
    }
    let view = |r: &mut LintReport| apply_view_flags(r, profile.clone(), min_severity);
    let (summary, all_ok) = pack::run_pack(
        std::path::Path::new(&in_dir),
        std::path::Path::new(&out_dir),
        &opts,
        &load_model_auto,
        &view,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| format!("failed to format output: {e}"))?
    );
    if !all_ok {
        process::exit(1);
    }
    Ok(())
}

fn cmd_lint(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut preset_pyxel = false;
    let mut strict = false;
    let mut profile: Option<String> = None;
    let mut min_severity: Option<&'static str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "--strict" => strict = true,
            "--profile" | "--min-severity" => {
                parse_lint_view_flag(args, &mut i, &mut profile, &mut min_severity)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| "missing input path".to_string())?;
    let model = load_model_auto(&in_path, preset_pyxel)?;
    let mut report = lint_model(&model, preset_pyxel);
    apply_view_flags(&mut report, profile, min_severity);
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to format lint JSON: {e}"))?
    );
    if !report.ok || (strict && !report.warnings.is_empty()) {
        process::exit(1);
    }
    Ok(())
}

fn cmd_match(args: &[String]) -> Result<(), String> {
    let mut media_path: Option<String> = None;
    let mut model_path: Option<String> = None;
    let mut opts = MatchOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--layout" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--layout requires auto|2x2|single".to_string())?;
                opts.layout = match v.as_str() {
                    "auto" => LayoutMode::Auto,
                    "2x2" => LayoutMode::TwoByTwo,
                    "single" => LayoutMode::Single,
                    other => {
                        return Err(format!(
                            "invalid --layout '{other}' (expected auto|2x2|single)"
                        ))
                    }
                };
            }
            "--frames" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--frames requires a positive integer".to_string())?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --frames value '{v}'"))?;
                if n < 1 {
                    return Err("--frames must be >= 1".to_string());
                }
                opts.frames = Some(n);
            }
            "--times" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--times requires comma-separated timestamps".to_string())?;
                let mut parsed = Vec::new();
                for part in v.split(',') {
                    let t: f64 = part
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid timestamp '{part}' in --times"))?;
                    parsed.push(t);
                }
                opts.times = Some(parsed);
            }
            "--bg-tol" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--bg-tol requires a numeric tolerance".to_string())?;
                opts.bg_tol = v
                    .parse()
                    .map_err(|_| format!("invalid --bg-tol value '{v}'"))?;
            }
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a value".to_string())?;
                opts.preset_pyxel = parse_preset_value(val)?;
            }
            "--sheet" => {
                i += 1;
                opts.sheet_out = Some(
                    args.get(i)
                        .ok_or_else(|| "--sheet requires an output path".to_string())?
                        .clone(),
                );
            }
            "--diff" => {
                i += 1;
                opts.diff_out = Some(
                    args.get(i)
                        .ok_or_else(|| "--diff requires an output path".to_string())?
                        .clone(),
                );
            }
            "--size" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--size requires an integer".to_string())?;
                opts.size = v
                    .parse()
                    .map_err(|_| format!("invalid --size value '{v}'"))?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if media_path.is_none() {
                    media_path = Some(s.to_string());
                } else if model_path.is_none() {
                    model_path = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let media = media_path.ok_or_else(|| "missing media input path (.png/.jpg/.jpeg/.mp4)".to_string())?;
    let model = match model_path.as_deref() {
        Some(mp) => Some(load_model_auto(mp, opts.preset_pyxel)?),
        None => None,
    };
    let report = run_match(&media, model.as_ref(), &opts)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to format match JSON: {e}"))?
    );
    Ok(())
}

fn cmd_project(args: &[String]) -> Result<(), String> {
    let mut media_path: Option<String> = None;
    let mut model_path: Option<String> = None;
    let mut opts = ProjectOptions::default();
    let mut out_glb: Option<String> = None;
    let mut out_bbmodel: Option<String> = None;
    let mut out_render: Option<String> = None;
    let mut out_atlas: Option<String> = None;
    let mut render_opts = RenderOptions {
        size: 768,
        views: 4,
        anim: None,
        time: 0.0,
        show_bones: false,
        outline: OutlineMode::Auto,
        lit: false,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--mode requires auto|front|front-back|4view".to_string())?;
                opts.mode = match v.as_str() {
                    "auto" => ProjectMode::Auto,
                    "front" => ProjectMode::Front,
                    "front-back" => ProjectMode::FrontBack,
                    "4view" => ProjectMode::FourView,
                    other => {
                        return Err(format!(
                            "invalid --mode '{other}' (expected auto|front|front-back|4view)"
                        ))
                    }
                };
            }
            "--bake" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--bake requires atlas|direct".to_string())?;
                opts.bake = match v.as_str() {
                    "atlas" => BakeMode::Atlas,
                    "direct" => BakeMode::Direct,
                    other => return Err(format!("invalid --bake '{other}' (expected atlas|direct)")),
                };
            }
            "--align" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--align requires on|off".to_string())?;
                opts.align = match v.as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("invalid --align '{other}' (expected on|off)")),
                };
            }
            "--erode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--erode requires a non-negative integer".to_string())?;
                opts.erode_px = v
                    .parse()
                    .map_err(|_| format!("invalid --erode value '{v}'"))?;
            }
            "--atlas-size" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--atlas-size requires a pixel size (512|1024|2048)".to_string())?;
                opts.atlas_size = v
                    .parse()
                    .map_err(|_| format!("invalid --atlas-size value '{v}'"))?;
            }
            "--fit" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--fit requires bbox|height".to_string())?;
                opts.fit = match v.as_str() {
                    "bbox" => FitMode::Bbox,
                    "height" => FitMode::Height,
                    other => return Err(format!("invalid --fit '{other}' (expected bbox|height)")),
                };
            }
            "--side-order" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--side-order requires auto|lr|rl".to_string())?;
                opts.side_order = match v.as_str() {
                    "auto" => SideOrder::Auto,
                    "lr" => SideOrder::LeftRight,
                    "rl" => SideOrder::RightLeft,
                    other => {
                        return Err(format!(
                            "invalid --side-order '{other}' (expected auto|lr|rl)"
                        ))
                    }
                };
            }
            "--parts" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--parts requires comma-separated part names".to_string())?;
                opts.parts_filter = Some(v.split(',').map(|s| s.to_string()).collect());
            }
            "--exclude-parts" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--exclude-parts requires comma-separated part names".to_string())?;
                opts.exclude_parts = Some(v.split(',').map(|s| s.to_string()).collect());
            }
            "--occluder-pad" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--occluder-pad requires a non-negative integer".to_string())?;
                opts.occluder_pad = v
                    .parse()
                    .map_err(|_| format!("invalid --occluder-pad value '{v}'"))?;
            }
            "--color-guard" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--color-guard requires a numeric threshold".to_string())?;
                opts.color_guard = v
                    .parse()
                    .map_err(|_| format!("invalid --color-guard value '{v}'"))?;
            }
            "--guard-exempt" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--guard-exempt requires comma-separated part names".to_string())?;
                opts.guard_exempt = Some(v.split(',').map(|s| s.to_string()).collect());
            }
            "--tile" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--tile requires a pixel size".to_string())?;
                opts.tile_size = v
                    .parse()
                    .map_err(|_| format!("invalid --tile value '{v}'"))?;
            }
            "--min-dot" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--min-dot requires a float".to_string())?;
                opts.min_dot = v
                    .parse()
                    .map_err(|_| format!("invalid --min-dot value '{v}'"))?;
            }
            "--bg-tol" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--bg-tol requires a numeric tolerance".to_string())?;
                opts.bg_tol = v
                    .parse()
                    .map_err(|_| format!("invalid --bg-tol value '{v}'"))?;
            }
            "--glb" => {
                i += 1;
                out_glb = Some(
                    args.get(i)
                        .ok_or_else(|| "--glb requires an output path".to_string())?
                        .clone(),
                );
            }
            "--bbmodel" => {
                i += 1;
                out_bbmodel = Some(
                    args.get(i)
                        .ok_or_else(|| "--bbmodel requires an output path".to_string())?
                        .clone(),
                );
            }
            "--render" => {
                i += 1;
                out_render = Some(
                    args.get(i)
                        .ok_or_else(|| "--render requires an output path".to_string())?
                        .clone(),
                );
            }
            "--atlas" => {
                i += 1;
                out_atlas = Some(
                    args.get(i)
                        .ok_or_else(|| "--atlas requires an output path".to_string())?
                        .clone(),
                );
            }
            "--views" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--views requires 4, 6 or ref".to_string())?;
                let v = parse_views_arg(val)?;
                render_opts.views = v;
            }
            "--size" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--size requires pixels".to_string())?;
                render_opts.size = val.parse().map_err(|_| format!("invalid --size '{val}'"))?;
            }
            "--outline" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--outline requires auto|on|off".to_string())?;
                render_opts.outline = parse_outline_mode(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if media_path.is_none() {
                    media_path = Some(s.to_string());
                } else if model_path.is_none() {
                    model_path = Some(s.to_string());
                } else {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    let media = media_path.ok_or_else(|| "missing reference media path".to_string())?;
    let mpath = model_path.ok_or_else(|| "missing <in.json|in.bbmodel> path".to_string())?;
    let mut model = load_model_auto(&mpath, false)?;
    let report = run_project(&media, &mut model, &opts)?;

    if let Some(p) = &out_atlas {
        fs::write(p, &report.atlas_png)
            .map_err(|e| format!("failed to write atlas '{p}': {e}"))?;
    }
    if let Some(p) = &out_glb {
        let glb = export_glb(&model)?;
        fs::write(p, &glb).map_err(|e| format!("failed to write glb '{p}': {e}"))?;
    }
    if let Some(p) = &out_bbmodel {
        let bb = export_bbmodel(&model)?;
        fs::write(p, bb.as_bytes()).map_err(|e| format!("failed to write bbmodel '{p}': {e}"))?;
    }
    if let Some(p) = &out_render {
        let png = render_views_png(&model, &render_opts)?;
        fs::write(p, &png).map_err(|e| format!("failed to write render '{p}': {e}"))?;
    }

    let summary = json!({
        "layout": report.layout,
        "bake_mode": report.bake_mode,
        "side_order": report.side_order,
        "views_used": report.views_used,
        "atlas_size": report.atlas_size,
        "chart_count": report.chart_count,
        "total_triangles": report.total_triangles,
        "view_triangles": {
            "FRONT": report.view_triangles[0],
            "BACK": report.view_triangles[1],
            "RIGHT": report.view_triangles[2],
            "LEFT": report.view_triangles[3],
        },
        "view_iou_before": {
            "FRONT": report.view_iou_before[0],
            "BACK": report.view_iou_before[1],
            "RIGHT": report.view_iou_before[2],
            "LEFT": report.view_iou_before[3],
        },
        "view_iou_after": {
            "FRONT": report.view_iou_after[0],
            "BACK": report.view_iou_after[1],
            "RIGHT": report.view_iou_after[2],
            "LEFT": report.view_iou_after[3],
        },
        "fallback_triangles": report.fallback_triangles,
        "skipped_triangles": report.skipped_triangles,
        "projected_pct": (report.projected_pct * 10.0).round() / 10.0,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("failed to format project JSON: {e}"))?
    );
    Ok(())
}

fn parse_cell_size(val: &str) -> Result<(u32, u32), String> {
    if let Some((a, b)) = val.split_once('x').or_else(|| val.split_once('X')) {
        let w: u32 = a.parse().map_err(|_| format!("invalid --cell width '{a}'"))?;
        let h: u32 = b.parse().map_err(|_| format!("invalid --cell height '{b}'"))?;
        Ok((w, h))
    } else {
        let s: u32 = val.parse().map_err(|_| format!("invalid --cell '{val}'"))?;
        Ok((s, s))
    }
}

fn parse_hex_rgb_arg(val: &str) -> Result<[u8; 3], String> {
    let hex = val.strip_prefix('#').unwrap_or(val);
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex color '{val}' (expected #RRGGBB)"));
    }
    let r = u8::from_str_radix(&hex[0..2], 16).map_err(|e| e.to_string())?;
    let g = u8::from_str_radix(&hex[2..4], 16).map_err(|e| e.to_string())?;
    let b = u8::from_str_radix(&hex[4..6], 16).map_err(|e| e.to_string())?;
    Ok([r, g, b])
}

fn default_atlas_path(png_out: &str) -> String {
    let p = Path::new(png_out);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("sprite");
    let fname = format!("{stem}-atlas.json");
    match p.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(fname).to_string_lossy().into_owned(),
        _ => fname,
    }
}

fn cmd_sprite(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut out_atlas: Option<String> = None;
    let mut no_atlas = false;
    let mut out_gif: Option<String> = None;
    let mut opts = SpriteOptions::default();
    let mut single_anim: Option<String> = None;
    let mut single_frames: Option<u32> = None;
    let mut multi_anims: Option<Vec<AnimRequest>> = None;
    let mut explicit_palette = false;
    let mut preset_pyxel = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                out_png = Some(
                    args.get(i)
                        .ok_or_else(|| "-o requires a PNG output path".to_string())?
                        .clone(),
                );
            }
            "--atlas" => {
                i += 1;
                out_atlas = Some(
                    args.get(i)
                        .ok_or_else(|| "--atlas requires a JSON output path".to_string())?
                        .clone(),
                );
            }
            "--no-atlas" => no_atlas = true,
            "--gif" => {
                i += 1;
                out_gif = Some(
                    args.get(i)
                        .ok_or_else(|| "--gif requires a GIF output path".to_string())?
                        .clone(),
                );
            }
            "--gif-scale" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--gif-scale requires an integer 1..=8".to_string())?;
                opts.gif_scale = Some(
                    val.parse()
                        .map_err(|_| format!("invalid --gif-scale '{val}'"))?,
                );
            }
            "--cell" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--cell requires pixels (e.g. 32 or 32x48)".to_string())?;
                let (w, h) = parse_cell_size(val)?;
                opts.cell_w = w;
                opts.cell_h = h;
            }
            "--view" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--view requires front|side|topdown|iso".to_string())?;
                opts.view = match val.as_str() {
                    "front" => SpriteViewPreset::Front,
                    "side" => SpriteViewPreset::Side,
                    "topdown" => SpriteViewPreset::TopDown,
                    "iso" => SpriteViewPreset::Iso,
                    other => {
                        return Err(format!(
                            "invalid --view '{other}' (expected front|side|topdown|iso)"
                        ))
                    }
                };
            }
            "--pitch" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--pitch requires degrees".to_string())?;
                opts.pitch_deg = Some(val.parse().map_err(|_| format!("invalid --pitch '{val}'"))?);
            }
            "--yaw" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--yaw requires degrees".to_string())?;
                opts.yaw_deg = Some(val.parse().map_err(|_| format!("invalid --yaw '{val}'"))?);
            }
            "--dirs" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--dirs requires 1|2|4|8".to_string())?;
                opts.dirs = val.parse().map_err(|_| format!("invalid --dirs '{val}'"))?;
            }
            "--anim" => {
                i += 1;
                single_anim = Some(
                    args.get(i)
                        .ok_or_else(|| "--anim requires an animation name".to_string())?
                        .clone(),
                );
            }
            "--frames" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--frames requires a positive integer".to_string())?;
                single_frames = Some(
                    val.parse()
                        .map_err(|_| format!("invalid --frames '{val}'"))?,
                );
            }
            "--anims" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--anims requires name:frames,...".to_string())?;
                let mut list = Vec::new();
                for part in val.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let (name, count_s) = trimmed.split_once(':').ok_or_else(|| {
                        format!("invalid --anims entry '{trimmed}' (expected name:frames)")
                    })?;
                    let frames: u32 = count_s
                        .parse()
                        .map_err(|_| format!("invalid frame count '{count_s}' in --anims"))?;
                    list.push(AnimRequest {
                        name: name.to_string(),
                        frames,
                    });
                }
                if list.is_empty() {
                    return Err("--anims requires at least one name:frames entry".to_string());
                }
                multi_anims = Some(list);
            }
            "--cols" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--cols requires a positive integer".to_string())?;
                let c: u32 = val.parse().map_err(|_| format!("invalid --cols '{val}'"))?;
                if c == 0 {
                    return Err("--cols must be >= 1".to_string());
                }
                opts.cols = Some(c);
            }
            "--outline" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--outline requires off|black|dark".to_string())?;
                opts.outline = match val.as_str() {
                    "off" => SpriteOutline::Off,
                    "black" => SpriteOutline::Black,
                    "dark" => SpriteOutline::Dark,
                    other => {
                        return Err(format!(
                            "invalid --outline '{other}' (expected off|black|dark)"
                        ))
                    }
                };
            }
            "--shade" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--shade requires smooth|toon|flat".to_string())?;
                opts.shade = match val.as_str() {
                    "smooth" => SpriteShade::Smooth,
                    "toon" => SpriteShade::Toon,
                    "flat" => SpriteShade::Flat,
                    other => {
                        return Err(format!(
                            "invalid --shade '{other}' (expected smooth|toon|flat)"
                        ))
                    }
                };
            }
            "--inner-outline" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--inner-outline requires off|dark|black".to_string())?;
                opts.inner_outline = match val.as_str() {
                    "off" => SpriteOutline::Off,
                    "dark" => SpriteOutline::Dark,
                    "black" => SpriteOutline::Black,
                    other => {
                        return Err(format!(
                            "invalid --inner-outline '{other}' (expected off|dark|black)"
                        ))
                    }
                };
            }
            "--ssaa" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--ssaa requires 1 or 2".to_string())?;
                opts.ssaa = Some(val.parse().map_err(|_| format!("invalid --ssaa '{val}'"))?);
            }
            "--atlas-format" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--atlas-format requires aseprite|autosprite".to_string())?;
                opts.atlas_format = match val.as_str() {
                    "aseprite" => AtlasFormat::Aseprite,
                    "autosprite" => AtlasFormat::AutoSprite,
                    other => {
                        return Err(format!(
                            "invalid --atlas-format '{other}' (expected aseprite|autosprite)"
                        ))
                    }
                };
            }
            "--palette" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    "--palette requires none|auto16|auto32|pyxel16|file.hex".to_string()
                })?;
                explicit_palette = true;
                opts.palette = match val.as_str() {
                    "none" => SpritePalette::None,
                    "auto16" => SpritePalette::Auto16,
                    "auto32" => SpritePalette::Auto32,
                    "pyxel16" => SpritePalette::Pyxel16,
                    path => {
                        let text = fs::read_to_string(path)
                            .map_err(|e| format!("failed to read palette '{path}': {e}"))?;
                        SpritePalette::Custom(parse_hex_palette(&text)?)
                    }
                };
            }
            "--bg" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--bg requires transparent|#RRGGBB".to_string())?;
                opts.bg = if val == "transparent" {
                    None
                } else {
                    Some(parse_hex_rgb_arg(val)?)
                };
            }
            "--pad" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--pad requires pixel count".to_string())?;
                opts.pad = Some(val.parse().map_err(|_| format!("invalid --pad '{val}'"))?);
            }
            "--fps" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--fps requires a number".to_string())?;
                opts.fps = Some(val.parse().map_err(|_| format!("invalid --fps '{val}'"))?);
            }
            "--preset" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--preset requires a name".to_string())?;
                preset_pyxel = parse_preset_value(val)?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') && s != "-" => return Err(format!("unknown flag '{s}'")),
            s => {
                if input.is_none() {
                    input = Some(s.to_string());
                } else {
                    return Err(format!("unexpected argument '{s}'"));
                }
            }
        }
        i += 1;
    }

    if single_anim.is_some() && multi_anims.is_some() {
        return Err("cannot combine --anim and --anims".to_string());
    }
    if multi_anims.is_some() && single_frames.is_some() {
        return Err("cannot combine --anims with --frames".to_string());
    }
    if single_frames.is_some() && single_anim.is_none() {
        return Err("--frames requires --anim <name>".to_string());
    }
    if let Some(list) = multi_anims {
        opts.anims = list;
    } else if let Some(name) = single_anim {
        opts.anims = vec![AnimRequest {
            name,
            frames: single_frames.unwrap_or(4),
        }];
    }
    if preset_pyxel && !explicit_palette {
        opts.palette = SpritePalette::Pyxel16;
    }

    let in_path = input.ok_or_else(|| "missing <in.json|in.bbmodel|->".to_string())?;
    let png_path = out_png.ok_or_else(|| "sprite requires -o <out.png>".to_string())?;
    if no_atlas && out_atlas.is_some() {
        return Err("cannot combine --atlas and --no-atlas".to_string());
    }

    let t0 = Instant::now();
    let model = load_model_auto(&in_path, preset_pyxel)?;
    let png_basename = Path::new(&png_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sprite.png")
        .to_string();

    let res = render_sprite_sheet(&model, &opts, out_gif.is_some(), &png_basename)?;

    if let Some(parent) = Path::new(&png_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory for '{png_path}': {e}"))?;
        }
    }
    fs::write(&png_path, &res.png_bytes)
        .map_err(|e| format!("failed to write sprite PNG '{png_path}': {e}"))?;

    let written_atlas = if no_atlas {
        None
    } else {
        let ap = out_atlas.unwrap_or_else(|| default_atlas_path(&png_path));
        if let Some(parent) = Path::new(&ap).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory for '{ap}': {e}"))?;
            }
        }
        fs::write(&ap, res.atlas_text.as_bytes())
            .map_err(|e| format!("failed to write atlas JSON '{ap}': {e}"))?;
        Some(ap)
    };

    if let (Some(gp), Some(gbytes)) = (&out_gif, &res.gif_bytes) {
        if let Some(parent) = Path::new(gp).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory for '{gp}': {e}"))?;
            }
        }
        fs::write(gp, gbytes)
            .map_err(|e| format!("failed to write GIF '{gp}': {e}"))?;
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 100_000.0).round() / 100.0;
    let summary = json!({
        "png": png_path,
        "atlas": written_atlas,
        "atlas_format": opts.atlas_format.as_str(),
        "gif": out_gif,
        "size": [res.sheet_w, res.sheet_h],
        "cell": [opts.cell_w, opts.cell_h],
        "cols": res.cols,
        "rows": res.rows,
        "dirs": opts.dirs,
        "frames": res.frame_count,
        "ssaa": res.ssaa_used,
        "unique_colors": res.unique_colors,
        "ms": elapsed_ms,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("failed to format sprite JSON: {e}"))?
    );
    Ok(())
}
