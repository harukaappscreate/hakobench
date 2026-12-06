//! CLI entry point for `hakobench`.
#![recursion_limit = "256"]

mod analyze;
mod bbmodel;
mod codec;
mod geom;
mod glb;
mod input;
mod math;
mod media_match;
mod model;
mod project;
mod render;
mod spec_cmd;
mod uv_pack;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

use serde_json::{json, Value};

use crate::analyze::{inspect_model, lint_model};
use crate::bbmodel::{export_bbmodel, parse_bbmodel};
use crate::codec::{encode_png, quantize_rgb_pyxel, quantize_rgba_image_pyxel};
use crate::glb::export_glb;
use crate::input::parse_ai_json;
use crate::media_match::{run_match, LayoutMode, MatchOptions};
use crate::model::Model;
use crate::project::{run_project, BakeMode, FitMode, ProjectMode, ProjectOptions, SideOrder};
use crate::render::{render_anim_strip_png, render_views_png, OutlineMode, RenderOptions};
use crate::spec_cmd::{compact_spec, json_schema};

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
        "match" => cmd_match(&args[1..]),
        "project" => cmd_project(&args[1..]),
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
                    [--strip anim:4:out.png] [--views 4|6] [--outline auto|on|off] [--bones] [--size 512] [--preset pyxel] [--strict]
  hakobench convert <in.bbmodel> -o <out.glb> [--preset pyxel]
  hakobench render  <in.json|in.bbmodel> -o <out.png> [--views 4|6] [--anim <name>] [--time <sec>]
                    [--frames N] [--outline auto|on|off] [--bones] [--size 512] [--preset pyxel]
  hakobench inspect <in.json|in.bbmodel> [--preset pyxel]
  hakobench lint    <in.json|in.bbmodel> [--preset pyxel] [--strict]
  hakobench match   <media.(png|jpg|jpeg|mp4|mov|webm)> [<in.json|in.bbmodel>]
                    [--layout auto|2x2|single] [--frames N] [--times t0,t1,t2,t3]
                    [--bg-tol 28] [--preset pyxel] [--sheet out.png] [--diff out.png] [--size 160]
  hakobench project <media.(png|jpg|jpeg)> <in.json|in.bbmodel>
                    [--mode auto|front|front-back|4view] [--bake atlas|direct] [--fit bbox|height]
                    [--align on|off] [--erode 2] [--atlas-size 1024]
                    [--parts a,b] [--exclude-parts a,b] [--occluder-pad 0] [--color-guard 0] [--guard-exempt a,b]
                    [--tile 512] [--min-dot 0.25] [--bg-tol 28] [--side-order auto|lr|rl]
                    [--glb out.glb] [--bbmodel out.bbmodel] [--render out.png] [--atlas out_atlas.png]
                    [--views 4|6] [--size 768] [--outline auto|on|off]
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
        parse_ai_json(&src, preset_pyxel)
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

fn cmd_build(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut out_glb: Option<String> = None;
    let mut out_bbmodel: Option<String> = None;
    let mut out_render: Option<String> = None;
    let mut strips: Vec<(String, u32, String)> = Vec::new();
    let mut preset_pyxel = false;
    let mut strict = false;
    let mut render_opts = RenderOptions::default();

    let mut i = 0;
    while i < args.len() {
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
            "--views" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--views requires 4 or 6".to_string())?;
                let v: u8 = val.parse().map_err(|_| format!("invalid --views '{val}'"))?;
                if v != 4 && v != 6 {
                    return Err("--views must be 4 or 6".to_string());
                }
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
    let report = lint_model(&model, preset_pyxel);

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
                    .ok_or_else(|| "--views requires 4 or 6".to_string())?;
                let v: u8 = val
                    .parse()
                    .map_err(|_| format!("invalid --views '{val}'"))?;
                if v != 4 && v != 6 {
                    return Err("--views must be 4 or 6".to_string());
                }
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

fn cmd_lint(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut preset_pyxel = false;
    let mut strict = false;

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
    let report = lint_model(&model, preset_pyxel);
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
                    .ok_or_else(|| "--views requires 4 or 6".to_string())?;
                let v: u8 = val.parse().map_err(|_| format!("invalid --views '{val}'"))?;
                if v != 4 && v != 6 {
                    return Err("--views must be 4 or 6".to_string());
                }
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
