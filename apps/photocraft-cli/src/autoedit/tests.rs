use std::path::{Path, PathBuf};

use crate::test_support::{Invoke, invoke};

/// Writes a PNG whose RGB pixels `f` gives.
fn png(path: &Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            px.extend_from_slice(&f(x, y));
            px.push(255);
        }
    }
    std::fs::write(path, photocraft_codecs::encode_png_rgba8(w, h, &px, &Default::default()).unwrap()).unwrap();
}

/// A textured grey scene at `level` of full brightness.
fn scene(level: f32) -> impl Fn(u32, u32) -> [u8; 3] {
    move |x, y| {
        let v = ((60 + (x * 3 + y * 2) % 140) as f32 * level) as u8;
        [v, v, v]
    }
}

/// Median brightness of a PNG, 0..255.
fn median(path: &Path) -> u8 {
    let rgba = photocraft_codecs::decode(&std::fs::read(path).unwrap()).unwrap().to_rgba8();
    let mut l: Vec<u8> =
        rgba.as_chunks::<4>().0.iter().map(|p| ((u32::from(p[0]) * 2126 + u32::from(p[1]) * 7152 + u32::from(p[2]) * 722) / 10_000) as u8).collect();
    l.sort_unstable();
    l[l.len() / 2]
}

fn s(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Learns a style from pairs where every photo was brightened.
fn brightening_style(dir: &Path) -> PathBuf {
    for d in ["before", "after"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    for (i, level) in [0.4f32, 0.5, 0.6, 0.7].into_iter().enumerate() {
        png(&dir.join(format!("before/p{i}.png")), 48, 36, scene(level));
        png(&dir.join(format!("after/p{i}.png")), 48, 36, scene(level + (1.2 - level) * 0.6));
    }
    let style = dir.join("style.json");
    let Invoke { code, stdout, stderr } =
        invoke(&["autoedit", "learn", "--before", &s(&dir.join("before")), "--after", &s(&dir.join("after")), "--out", &s(&style)]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("4 pair(s)"), "{stdout}");
    style
}

#[test]
fn a_learned_brightening_brightens_new_photos_and_keeps_the_originals() {
    let dir = tempfile::tempdir().unwrap();
    let style = brightening_style(dir.path());
    let inbox = dir.path().join("inbox");
    std::fs::create_dir(&inbox).unwrap();
    png(&inbox.join("new.png"), 64, 48, scene(0.45));
    let original = std::fs::read(inbox.join("new.png")).unwrap();
    let out = dir.path().join("edited");

    let Invoke { code, stdout, stderr } = invoke(&["autoedit", "run", "--style", &s(&style), "--in", &s(&inbox), "--out", &s(&out)]);
    assert_eq!(code, 0, "{stdout}{stderr}");
    assert!(stdout.contains("1 edited"), "{stdout}");
    assert!(median(&out.join("new.png")) > median(&inbox.join("new.png")), "the edited photo is brighter");
    assert_eq!(std::fs::read(inbox.join("new.png")).unwrap(), original, "the original is untouched");

    let Invoke { code, stdout, .. } = invoke(&["autoedit", "status", "--out", &s(&out)]);
    assert_eq!(code, 0);
    assert!(stdout.contains("1 done"), "{stdout}");
}

#[test]
fn a_second_run_skips_finished_photos_and_redoes_changed_ones() {
    let dir = tempfile::tempdir().unwrap();
    let style = brightening_style(dir.path());
    let inbox = dir.path().join("inbox");
    std::fs::create_dir(&inbox).unwrap();
    png(&inbox.join("a.png"), 32, 24, scene(0.5));
    png(&inbox.join("b.png"), 32, 24, scene(0.5));
    let out = dir.path().join("edited");
    let args = ["autoedit", "run", "--style", &s(&style), "--in", &s(&inbox), "--out", &s(&out)];
    let first = invoke(&args);
    assert!(first.stdout.contains("2 edited"), "{}{}", first.stdout, first.stderr);

    let again = invoke(&args);
    assert!(again.stdout.contains("0 edited"), "{}", again.stdout);

    // A new version of a.png (another size) is edited again; b.png is not.
    png(&inbox.join("a.png"), 40, 30, scene(0.3));
    let third = invoke(&args);
    assert!(third.stdout.contains("1 edited"), "{}", third.stdout);
    let (w, _) = size(&out.join("a.png"));
    assert_eq!(w, 40, "the changed photo's new version was edited");
}

fn size(path: &Path) -> (u32, u32) {
    let img = photocraft_codecs::decode(&std::fs::read(path).unwrap()).unwrap();
    (img.width(), img.height())
}

#[test]
fn the_output_folder_cannot_be_or_contain_the_input_folder() {
    let dir = tempfile::tempdir().unwrap();
    let style = brightening_style(dir.path());
    let inbox = dir.path().join("before");
    let r = invoke(&["autoedit", "run", "--style", &s(&style), "--in", &s(&inbox), "--out", &s(&inbox)]);
    assert_eq!(r.code, 1, "{}", r.stdout);
    assert!(r.stderr.contains("separate folder"), "{}", r.stderr);
    let r = invoke(&["autoedit", "run", "--style", &s(&style), "--in", &s(&inbox), "--out", &s(dir.path())]);
    assert_eq!(r.code, 1, "{}", r.stdout);
    assert!(r.stderr.contains("inside --out"), "{}", r.stderr);
}

#[cfg(target_os = "linux")]
#[test]
fn a_run_in_progress_holds_the_output_folder() {
    let dir = tempfile::tempdir().unwrap();
    let style = brightening_style(dir.path());
    let out = dir.path().join("edited");
    let state = out.join(photocraft_autoedit::export::STATE_DIR);
    std::fs::create_dir_all(&state).unwrap();
    // The test's own process is certainly running.
    std::fs::write(state.join("run.lock"), std::process::id().to_string()).unwrap();
    let r = invoke(&["autoedit", "run", "--style", &s(&style), "--in", &s(&dir.path().join("before")), "--out", &s(&out)]);
    assert_eq!(r.code, 1, "{}", r.stdout);
    assert!(r.stderr.contains("another Style Auto Edit run"), "{}", r.stderr);
}

#[test]
fn learning_needs_a_source_and_unmatched_pairs_teach_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let out = s(&dir.path().join("style.json"));
    assert_eq!(invoke(&["autoedit", "learn", "--out", &out]).code, 2, "no source is a usage error");
    for d in ["before", "after"] {
        std::fs::create_dir(dir.path().join(d)).unwrap();
    }
    png(&dir.path().join("before/one.png"), 8, 8, scene(0.5));
    png(&dir.path().join("after/two.png"), 8, 8, scene(0.7));
    let r = invoke(&["autoedit", "learn", "--before", &s(&dir.path().join("before")), "--after", &s(&dir.path().join("after")), "--out", &out]);
    assert_eq!(r.code, 1);
    assert!(r.stderr.contains("no edited photo with the same name"), "{}", r.stderr);
    assert!(r.stderr.contains("nothing to learn from"), "{}", r.stderr);
    assert!(!dir.path().join("style.json").exists(), "no style file is written");
}

#[test]
fn a_preset_alone_makes_a_style_that_applies_its_settings() {
    let dir = tempfile::tempdir().unwrap();
    let preset = dir.path().join("look.xmp");
    std::fs::write(&preset, r#"<x:xmpmeta><rdf:Description crs:Exposure2012="+0.80" crs:GrainAmount="15"/></x:xmpmeta>"#).unwrap();
    let style = dir.path().join("style.json");
    let r = invoke(&["autoedit", "learn", "--preset", &s(&preset), "--out", &s(&style)]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let inbox = dir.path().join("inbox");
    std::fs::create_dir(&inbox).unwrap();
    png(&inbox.join("a.png"), 32, 24, scene(0.4));
    let out = dir.path().join("edited");
    let r = invoke(&["autoedit", "run", "--style", &s(&style), "--in", &s(&inbox), "--out", &s(&out)]);
    assert_eq!(r.code, 0, "{}{}", r.stdout, r.stderr);
    assert!(median(&out.join("a.png")) > median(&inbox.join("a.png")), "the preset's exposure was applied");
}
