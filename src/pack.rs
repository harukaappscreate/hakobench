//! `pack`: builds every model JSON in a folder and writes a catalog for an asset pack.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::analyze::{inspect_model, lint_model, LintReport};
use crate::codec::encode_png;
use crate::glb::export_glb;
use crate::model::Model;
use crate::render::{draw_caption, render_preview_rgba, OutlineMode};

pub struct PackOptions {
    pub strict: bool,
    pub size: u32,
    pub cols: u32,
    pub lit: bool,
    pub preset_pyxel: bool,
    /// `--require author,license`: models with any of these empty fail.
    pub require_author: bool,
    pub require_license: bool,
}

/// One row of the catalog.
struct Entry {
    file: String,
    name: String,
    author: String,
    license: String,
    triangles: u64,
    size_m: [f64; 3],
    glb_bytes: usize,
    warnings: Vec<String>,
    errors: Vec<String>,
    ok: bool,
    preview: Option<Vec<u8>>,
}

fn csv_field(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn codes(report: &LintReport, errors: bool) -> Vec<String> {
    let list = if errors { &report.errors } else { &report.warnings };
    let mut c: Vec<String> = list.iter().map(|w| w.code.clone()).collect();
    c.sort();
    c.dedup();
    c
}

/// Builds every `*.json` directly inside `in_dir` (sorted by file name) into `out_dir`:
/// `<file>.glb`, `previews/<file>.png`, and `catalog.csv` / `catalog.md` / `catalog.json` /
/// `catalog.png`. A model with lint errors (or, with `strict`, warnings left after
/// `view`) gets no GLB and is listed as failed. Returns the summary and whether all passed.
pub fn run_pack(
    in_dir: &Path,
    out_dir: &Path,
    opts: &PackOptions,
    load: &dyn Fn(&str, bool) -> Result<Model, String>,
    view: &dyn Fn(&mut LintReport),
) -> Result<(Value, bool), String> {
    let mut files: Vec<PathBuf> = fs::read_dir(in_dir)
        .map_err(|e| format!("cannot read folder '{}': {e}", in_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("no .json files in '{}'", in_dir.display()));
    }
    let prev_dir = out_dir.join("previews");
    fs::create_dir_all(&prev_dir).map_err(|e| format!("cannot create '{}': {e}", prev_dir.display()))?;

    let mut entries: Vec<Entry> = Vec::with_capacity(files.len());
    for path in &files {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        let file = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        // A GLB or preview left from an earlier run must not be shipped if this model now fails.
        let _ = fs::remove_file(out_dir.join(format!("{stem}.glb")));
        let _ = fs::remove_file(prev_dir.join(format!("{stem}.png")));
        let model = match load(&path.to_string_lossy(), opts.preset_pyxel) {
            Ok(m) => m,
            Err(e) => {
                entries.push(Entry {
                    file,
                    name: stem,
                    author: String::new(),
                    license: String::new(),
                    triangles: 0,
                    size_m: [0.0; 3],
                    glb_bytes: 0,
                    warnings: Vec::new(),
                    errors: vec![e],
                    ok: false,
                    preview: None,
                });
                continue;
            }
        };
        let mut report = lint_model(&model, opts.preset_pyxel);
        view(&mut report);
        let mut missing: Vec<String> = Vec::new();
        if opts.require_author && model.author.is_none() {
            missing.push("missing_author".to_string());
        }
        if opts.require_license && model.license.is_none() {
            missing.push("missing_license".to_string());
        }
        let ok = report.errors.is_empty()
            && missing.is_empty()
            && !(opts.strict && !report.warnings.is_empty());
        let info = inspect_model(&model, false);
        let size = info["bounds"]["size"].as_array().cloned().unwrap_or_default();
        let size_m = [0, 1, 2].map(|k| size.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) / 16.0);
        let mut glb_bytes = 0;
        let mut preview = None;
        if ok {
            let glb = export_glb(&model)?;
            glb_bytes = glb.len();
            let out = out_dir.join(format!("{stem}.glb"));
            fs::write(&out, &glb).map_err(|e| format!("failed to write '{}': {e}", out.display()))?;
            let rgba = render_preview_rgba(&model, opts.size, opts.lit, OutlineMode::Auto);
            let png = encode_png(opts.size, opts.size, &rgba)?;
            let out = prev_dir.join(format!("{stem}.png"));
            fs::write(&out, &png).map_err(|e| format!("failed to write '{}': {e}", out.display()))?;
            preview = Some(rgba);
        }
        let mut errors = if report.errors.is_empty() { Vec::new() } else { codes(&report, true) };
        errors.extend(missing);
        entries.push(Entry {
            file,
            name: if model.name.trim().is_empty() { stem } else { model.name.clone() },
            author: model.author.clone().unwrap_or_default(),
            license: model.license.clone().unwrap_or_default(),
            triangles: info["triangles"].as_u64().unwrap_or(0),
            size_m,
            glb_bytes,
            warnings: codes(&report, false),
            errors,
            ok,
            preview,
        });
    }

    // catalog.csv / catalog.md / catalog.json
    let mut csv = String::from("file,name,author,license,width_m,height_m,depth_m,triangles,glb_bytes,status,warnings\n");
    let mut md = String::from(
        "| Model | File | Author | License | Width (m) | Height (m) | Depth (m) | Triangles | GLB | Status |\n|---|---|---|---|---:|---:|---:|---:|---:|---|\n",
    );
    let mut rows = Vec::with_capacity(entries.len());
    for e in &entries {
        let status = if e.ok { "ok".to_string() } else { "failed".to_string() };
        let notes = if e.errors.is_empty() { e.warnings.join(" ") } else { e.errors.join(" ") };
        csv.push_str(&format!(
            "{},{},{},{},{:.2},{:.2},{:.2},{},{},{},{}\n",
            csv_field(&e.file),
            csv_field(&e.name),
            csv_field(&e.author),
            csv_field(&e.license),
            e.size_m[0],
            e.size_m[1],
            e.size_m[2],
            e.triangles,
            e.glb_bytes,
            status,
            csv_field(&notes)
        ));
        let glb = if e.ok { format!("{:.2} MiB", e.glb_bytes as f64 / 1048576.0) } else { "-".to_string() };
        let st = if e.ok { "ok".to_string() } else { format!("failed: {}", md_cell(&notes)) };
        md.push_str(&format!(
            "| `{}` | `{}` | {} | {} | {:.2} | {:.2} | {:.2} | {} | {} | {} |\n",
            md_cell(&e.name),
            md_cell(&e.file),
            md_cell(&e.author),
            md_cell(&e.license),
            e.size_m[0],
            e.size_m[1],
            e.size_m[2],
            e.triangles,
            glb,
            st
        ));
        rows.push(json!({
            "file": e.file,
            "name": e.name,
            "author": e.author,
            "license": e.license,
            "size_m": [e.size_m[0], e.size_m[1], e.size_m[2]],
            "triangles": e.triangles,
            "glb_bytes": e.glb_bytes,
            "ok": e.ok,
            "warnings": e.warnings,
            "errors": e.errors,
        }));
    }
    let built = entries.iter().filter(|e| e.ok).count();
    let total_tris: u64 = entries.iter().filter(|e| e.ok).map(|e| e.triangles).sum();
    let total_bytes: usize = entries.iter().map(|e| e.glb_bytes).sum();
    md.push_str(&format!(
        "\n**{built} of {} models built, {total_tris} triangles, {total_bytes} bytes of GLB.**\n",
        entries.len()
    ));
    let summary = json!({
        "models": entries.len(),
        "built": built,
        "failed": entries.len() - built,
        "triangles": total_tris,
        "glb_bytes": total_bytes,
        "entries": rows,
    });
    let write = |name: &str, bytes: &[u8]| -> Result<(), String> {
        let p = out_dir.join(name);
        fs::write(&p, bytes).map_err(|e| format!("failed to write '{}': {e}", p.display()))
    };
    write("catalog.csv", csv.as_bytes())?;
    write("catalog.md", md.as_bytes())?;
    write(
        "catalog.json",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?.as_bytes(),
    )?;

    // catalog.png: previews in a grid, file name under each (failed models are left out).
    let shown: Vec<&Entry> = entries.iter().filter(|e| e.preview.is_some()).collect();
    if !shown.is_empty() {
        let cell = opts.size as usize;
        let label_h = 22usize;
        let cols = (opts.cols.max(1) as usize).min(shown.len());
        let rows_n = shown.len().div_ceil(cols);
        let (w, h) = (cols * cell, rows_n * (cell + label_h));
        let mut sheet = vec![0u8; w * h * 4];
        for px in sheet.chunks_exact_mut(4) {
            px.copy_from_slice(&[236, 238, 242, 255]);
        }
        for (i, e) in shown.iter().enumerate() {
            let (cx, cy) = ((i % cols) * cell, (i / cols) * (cell + label_h));
            let src = e.preview.as_ref().unwrap();
            for y in 0..cell {
                let d = ((cy + y) * w + cx) * 4;
                let s = y * cell * 4;
                sheet[d..d + cell * 4].copy_from_slice(&src[s..s + cell * 4]);
            }
            let max_chars = (cell.saturating_sub(8)) / 8;
            // The built-in font has only ASCII; a name in another script falls back to the file name.
            let shown_name = if e.name.is_ascii() {
                e.name.as_str()
            } else {
                e.file.trim_end_matches(".json")
            };
            let label: String = shown_name.chars().take(max_chars).collect();
            draw_caption(&mut sheet, w, h, cx + 4, cy + cell + 6, &label);
        }
        write("catalog.png", &encode_png(w as u32, h as u32, &sheet)?)?;
    }
    let all_ok = built == entries.len();
    Ok((summary, all_ok))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(path: &str, preset: bool) -> Result<Model, String> {
        let src = fs::read_to_string(path).map_err(|e| e.to_string())?;
        crate::input::parse_ai_json_in(&src, preset, Path::new(path).parent())
    }

    #[test]
    fn test_pack_builds_folder_and_catalog() {
        let root = std::env::temp_dir().join(format!("hb_pack_{}", std::process::id()));
        let (inp, out) = (root.join("in"), root.join("out"));
        fs::create_dir_all(&inp).unwrap();
        fs::write(
            inp.join("crate.json"),
            r##"{ "name": "crate", "author": "someone", "license": "CC0-1.0", "palette": { "w": "#8a5a32" },
                "parts": [ { "name": "box", "from": [-8, 0, -8], "size": [16, 16, 16], "color": "w" } ] }"##,
        )
        .unwrap();
        fs::write(inp.join("broken.json"), r#"{ "name": "b", "parts": [ { "name": "x", "shape": "blob" } ] }"#).unwrap();
        fs::write(inp.join("notes.txt"), "not a model").unwrap();
        fs::write(
            inp.join("no_license.json"),
            r##"{ "name": "plain box", "palette": { "w": "#8a5a32" },
                "parts": [ { "name": "box", "from": [-8, 0, -8], "size": [16, 16, 16], "color": "w" } ] }"##,
        )
        .unwrap();
        let mut opts = PackOptions {
            strict: true,
            size: 64,
            cols: 4,
            lit: false,
            preset_pyxel: false,
            require_author: false,
            require_license: false,
        };
        // Without --require, a model with no author/license builds.
        let (summary, _) = run_pack(&inp, &out, &opts, &load, &|_r: &mut LintReport| {}).unwrap();
        assert_eq!(summary["built"], 2);
        assert!(out.join("no_license.glb").exists());
        opts.require_author = true;
        opts.require_license = true;
        let (summary, all_ok) = run_pack(&inp, &out, &opts, &load, &|_r: &mut LintReport| {}).unwrap();
        assert!(!all_ok);
        assert_eq!(summary["models"], 3);
        assert_eq!(summary["built"], 1);
        assert!(out.join("crate.glb").exists() && !out.join("broken.glb").exists());
        assert!(!out.join("no_license.glb").exists(), "the earlier GLB of a now-failing model is removed");
        assert!(out.join("previews/crate.png").exists() && out.join("catalog.png").exists());
        let csv = fs::read_to_string(out.join("catalog.csv")).unwrap();
        assert!(csv.contains("crate.json,crate,someone,CC0-1.0,1.00,1.00,1.00,12,"), "{csv}");
        assert!(csv.contains("broken.json,broken,") && csv.contains(",failed,"), "{csv}");
        // the name column is the JSON name; file stays the file name
        assert!(csv.contains("no_license.json,plain box,,,") && csv.contains("missing_author missing_license"), "{csv}");
        let _ = fs::remove_dir_all(&root);
    }
}
