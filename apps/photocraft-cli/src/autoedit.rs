//! `photocraft-cli autoedit`: Style Auto Edit. Learns an editing style from examples, then edits
//! folders of photos with it unattended, keeping the originals.
//!
//! The planning lives in `photocraft-autoedit`; this module runs it against the engine. Each photo
//! is opened headless, measured from a preview, edited with the RAW Develop Filter (and the
//! style's lookup table), checked against the planned look once and saved to the output folder.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use photocraft_autoedit::export::{STATE_DIR, check_folders, output_path};
use photocraft_autoedit::queue::now_secs;
use photocraft_autoedit::{Added, Job, JobQueue, JobState, Plan, Preview, Signature, StyleModel, Trainer, analyze, load_lut, load_preset};
use photocraft_automation::Headless;
use photocraft_io::ExportOptions;
use serde_json::{Value, json};

use crate::args::{AutoEditArgs, AutoEditCommand, AutoLearnArgs, AutoRunArgs, AutoStatusArgs};
use crate::batch::is_input;
use crate::{CliError, Result};

/// The long side of the preview each photo is measured on.
const PREVIEW_SIDE: u32 = 512;
const QUEUE_FILE: &str = "queue.json";
const LOCK_FILE: &str = "run.lock";

pub(crate) fn autoedit(a: &AutoEditArgs, out: &mut dyn Write, err: &mut dyn Write) -> Result {
    match &a.command {
        AutoEditCommand::Learn(l) => learn(l, out, err),
        AutoEditCommand::Run(r) => run(r, out, err),
        AutoEditCommand::Status(s) => status(s, out),
    }
}

fn other(message: impl Into<String>) -> CliError {
    CliError::Other(message.into())
}

/// The images directly in `dir`, sorted.
fn images_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir).map_err(|source| CliError::ReadDir { path: dir.to_path_buf(), source })?;
    let mut images = Vec::new();
    for entry in entries {
        let path = entry.map_err(|source| CliError::ReadDir { path: dir.to_path_buf(), source })?.path();
        if is_input(&path) {
            images.push(path);
        }
    }
    images.sort();
    Ok(images)
}

/// The preview of the open document, as 8-bit RGBA.
fn preview_of(h: &Headless) -> Result<(Vec<u8>, usize, usize)> {
    let i = h.session.active_index().ok_or_else(|| other("no document is open"))?;
    let img = photocraft_compose::thumbnail(&h.session.documents()[i].doc, PREVIEW_SIDE);
    Ok((img.pixels, img.width as usize, img.height as usize))
}

fn preview(px: &(Vec<u8>, usize, usize)) -> Result<Preview<'_>> {
    Preview::new(px.1, px.2, &px.0).ok_or_else(|| other("the image is empty"))
}

/// Opens `path` headless and measures it.
fn measure(path: &Path, approve_high_memory: bool) -> Result<photocraft_autoedit::ImageStats> {
    let mut h = Headless::trusted_local();
    h.open_with_approval(path, approve_high_memory)?;
    let px = preview_of(&h)?;
    let stats = analyze(&preview(&px)?);
    let _ = h.close(None);
    Ok(stats)
}

fn stem_key(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default()
}

fn learn(a: &AutoLearnArgs, out: &mut dyn Write, err: &mut dyn Write) -> Result {
    let mut trainer = Trainer::new();
    let mut warned = 0usize;
    if let (Some(before_dir), Some(after_dir)) = (&a.before, &a.after) {
        let afters: BTreeMap<String, PathBuf> = images_in(after_dir)?.into_iter().map(|p| (stem_key(&p), p)).collect();
        let mut matched = HashSet::new();
        for before in images_in(before_dir)? {
            let key = stem_key(&before);
            let Some(after) = afters.get(&key) else {
                let _ = writeln!(err, "warning: {}: no edited photo with the same name in {}", before.display(), after_dir.display());
                warned += 1;
                continue;
            };
            matched.insert(key);
            match (measure(&before, a.approve_high_memory), measure(after, a.approve_high_memory)) {
                (Ok(b), Ok(e)) => {
                    let _ = writeln!(out, "pair  {} -> {} ({})", before.display(), after.display(), b.scene.label());
                    trainer.add_pair(b, e);
                }
                (Err(e), _) | (_, Err(e)) => {
                    let _ = writeln!(err, "warning: skipped the pair {}: {e}", before.display());
                    warned += 1;
                }
            }
        }
        for (key, after) in &afters {
            if !matched.contains(key) {
                let _ = writeln!(err, "warning: {}: no original with the same name in {}", after.display(), before_dir.display());
                warned += 1;
            }
        }
    }
    if let Some(dir) = &a.references {
        for path in images_in(dir)? {
            match measure(&path, a.approve_high_memory) {
                Ok(s) => {
                    let _ = writeln!(out, "ref   {} ({})", path.display(), s.scene.label());
                    trainer.add_reference(s);
                }
                Err(e) => {
                    let _ = writeln!(err, "warning: skipped {}: {e}", path.display());
                    warned += 1;
                }
            }
        }
    }
    for path in &a.preset {
        trainer.add_preset(load_preset(path).map_err(|e| other(e.to_string()))?);
        let _ = writeln!(out, "preset {}", path.display());
    }
    if let Some(path) = &a.lut {
        trainer.set_lut(load_lut(path).map_err(|e| other(e.to_string()))?);
        let _ = writeln!(out, "lut   {}", path.display());
    }
    let model = trainer.fit();
    if model.is_empty() {
        return Err(other("nothing to learn from: give --before and --after folders with matching file names, --references, --preset or --lut"));
    }
    let json = serde_json::to_vec_pretty(&model)?;
    photocraft_format::atomic_write(&a.out, &json)?;
    let s = &model.summary;
    let scenes: Vec<String> = photocraft_autoedit::SceneKind::ALL
        .iter()
        .filter(|k| s.per_scene[k.index()] > 0)
        .map(|k| format!("{} {}", s.per_scene[k.index()], k.label()))
        .collect();
    let _ = writeln!(
        out,
        "learned from {} pair(s) and {} reference photo(s){}; wrote {}",
        s.pairs,
        s.references,
        if scenes.is_empty() { String::new() } else { format!(" ({})", scenes.join(", ")) },
        a.out.display()
    );
    if s.pairs + s.references < 10 && s.pairs + s.references > 0 {
        let _ = writeln!(err, "note: with fewer than 10 examples the style is a rough average; 20 or more pairs let it adapt to each photo");
    }
    if warned > 0 {
        let _ = writeln!(err, "{warned} file(s) skipped");
    }
    Ok(())
}

fn load_model(path: &Path) -> Result<StyleModel> {
    let text = std::fs::read_to_string(path).map_err(|e| other(format!("{}: {e}", path.display())))?;
    let model: StyleModel = serde_json::from_str(&text).map_err(|e| other(format!("{}: not a Style Auto Edit style: {e}", path.display())))?;
    if model.version > photocraft_autoedit::model::MODEL_VERSION {
        return Err(other(format!("{}: made by a newer PhotoCraft; update to use it", path.display())));
    }
    Ok(model)
}

fn state_dir(out_dir: &Path) -> PathBuf {
    out_dir.join(STATE_DIR)
}

fn load_queue(out_dir: &Path) -> Result<JobQueue> {
    let path = state_dir(out_dir).join(QUEUE_FILE);
    match std::fs::read_to_string(&path) {
        Ok(text) => JobQueue::from_json(&text).map_err(|e| other(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(JobQueue::default()),
        Err(e) => Err(other(format!("{}: {e}", path.display()))),
    }
}

fn save_queue(out_dir: &Path, q: &JobQueue) -> Result {
    photocraft_format::atomic_write(&state_dir(out_dir).join(QUEUE_FILE), q.to_json().as_bytes())?;
    Ok(())
}

/// Holds the output folder for one run; removed when the run ends.
struct RunLock(PathBuf);

impl RunLock {
    fn take(out_dir: &Path) -> Result<RunLock> {
        let path = state_dir(out_dir).join(LOCK_FILE);
        for _ in 0..2 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    let _ = write!(f, "{}", std::process::id());
                    return Ok(RunLock(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let pid = std::fs::read_to_string(&path).unwrap_or_default();
                    // On Linux a run that was stopped without cleaning up is recognised and its
                    // lock taken over; elsewhere the person removes it.
                    let proc_fs = Path::new("/proc/self").exists();
                    let alive = !proc_fs || pid.trim().is_empty() || Path::new("/proc").join(pid.trim()).exists();
                    if alive {
                        return Err(other(format!(
                            "another Style Auto Edit run (process {}) is using {}; if none is running, delete {}",
                            pid.trim(),
                            out_dir.display(),
                            path.display()
                        )));
                    }
                    let _ = std::fs::remove_file(&path);
                }
                Err(e) => return Err(other(format!("{}: {e}", path.display()))),
            }
        }
        Err(other(format!("could not lock {}", path.display())))
    }
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn signature(path: &Path) -> Signature {
    std::fs::metadata(path)
        .map(|m| Signature {
            size: m.len(),
            modified_secs: m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs()),
        })
        .unwrap_or_default()
}

/// Adds the input folder's photos to the queue; returns how many were new or changed.
fn scan(a: &AutoRunArgs, in_dir: &Path, out_dir: &Path, q: &mut JobQueue) -> Result<usize> {
    let inputs: Vec<(String, String)> = if a.recursive {
        photocraft_engine::file_cmds::list_images_tree_filtered(in_dir, out_dir, "photocraft-cli autoedit run", is_input)?
            .into_iter()
            .map(|i| (i.path, i.rel_dir))
            .collect()
    } else {
        images_in(in_dir)?.into_iter().map(|p| (p.to_string_lossy().into_owned(), String::new())).collect()
    };
    let now = now_secs();
    let mut added = 0;
    for (path, rel) in inputs {
        if q.add(&path, &rel, signature(Path::new(&path)), now) != Added::Unchanged {
            added += 1;
        }
    }
    Ok(added)
}

/// What a worker reports back to the main thread, which prints and saves.
enum Event {
    Done { job: Job, output: PathBuf, plan: Box<Plan>, refined: bool, warnings: Vec<String> },
    Failed { job: Job, error: String },
}

struct Shared {
    queue: JobQueue,
    /// Outputs other photos have or are being written to.
    reserved: HashSet<PathBuf>,
    inputs: HashSet<PathBuf>,
}

fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Plans the output path for `job`, reserving it.
fn reserve_output(shared: &mut Shared, job: &Job, out_dir: &Path, ext: &str) -> Result<PathBuf> {
    let previous = job.output.as_ref().map(PathBuf::from);
    let path = output_path(out_dir, &job.rel_dir, Path::new(&job.input), ext, |p| {
        let p = absolute(p);
        if previous.as_ref().is_some_and(|prev| absolute(prev) == p) {
            return false;
        }
        // Another photo's result, an original, or a file that was there before.
        shared.reserved.contains(&p) || shared.inputs.contains(&p) || p.exists()
    })
    .map_err(|e| other(e.to_string()))?;
    shared.reserved.insert(absolute(&path));
    Ok(path)
}

/// The per-photo choices of a run.
#[derive(Clone, Copy)]
struct EditOptions {
    strength: f32,
    refine: bool,
    approve_high_memory: bool,
}

/// Opens, edits and saves one photo.
fn edit_one(job: &Job, target: &Path, ext: &str, model: &StyleModel, a: EditOptions, opts: &ExportOptions) -> Result<(Plan, bool, Vec<String>)> {
    let input = Path::new(&job.input);
    let mut h = Headless::trusted_local();
    let opened = h.open_with_approval(input, a.approve_high_memory)?;
    let mut warnings: Vec<String> = serde_json::from_value(opened["warnings"].clone()).unwrap_or_default();
    // A layered file is flattened so the edit applies to the whole picture; the original keeps
    // its layers.
    let layers = h.inspect(None)?["layers"].as_array().map_or(0, Vec::len);
    if layers > 1 {
        h.command_run("layer.flattenImage", json!({})).map_err(|source| CliError::Command { id: "layer.flattenImage".into(), source })?;
    }
    let px = preview_of(&h)?;
    let mut plan = photocraft_autoedit::plan(model, &preview(&px)?, a.strength);
    let creative = !model.preset.creative.is_empty();
    let apply = |h: &mut Headless, plan: &Plan| -> Result {
        if creative || !plan.params.is_neutral() {
            h.command_run("filter.cameraRaw", plan.filter_params.clone()).map_err(|source| CliError::Command { id: "filter.cameraRaw".into(), source })?;
        }
        Ok(())
    };
    apply(&mut h, &plan)?;
    // The planner works on an approximation of the filter: measure the real result and correct
    // the settings, at most twice.
    let mut refined = false;
    if a.refine && !plan.params.is_neutral() {
        for _ in 0..2 {
            let after = preview_of(&h)?;
            let Some(better) = photocraft_autoedit::refine(&plan, &preview(&after)?) else { break };
            h.command_run("edit.undo", json!({})).map_err(|source| CliError::Command { id: "edit.undo".into(), source })?;
            apply(&mut h, &better)?;
            plan = better;
            refined = true;
        }
    }
    if let Some(lut) = &model.lut {
        h.command_run("image.adjustments.colorLookup", lut.command_params())
            .map_err(|source| CliError::Command { id: "image.adjustments.colorLookup".into(), source })?;
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let saved = h.save(None, Some(target), Some(ext), opts)?;
    warnings.extend(serde_json::from_value::<Vec<String>>(saved["warnings"].clone()).unwrap_or_default());
    warnings.extend(h.drain_diagnostics());
    warnings.dedup();
    let _ = h.close(None);
    Ok((plan, refined, warnings))
}

fn run(a: &AutoRunArgs, out: &mut dyn Write, err: &mut dyn Write) -> Result {
    let model = Arc::new(load_model(&a.style)?);
    let (in_dir, out_dir) = (absolute(&a.in_dir), absolute(&a.out));
    if !in_dir.is_dir() {
        return Err(other(format!("--in {} is not a folder", a.in_dir.display())));
    }
    let same = |x: &Path, y: &Path| matches!((std::fs::canonicalize(x), std::fs::canonicalize(y)), (Ok(x), Ok(y)) if x == y);
    check_folders(&in_dir, &out_dir, same).map_err(|e| other(e.to_string()))?;
    if in_dir.starts_with(&out_dir) {
        return Err(other("--in must not be inside --out: edited photos could land on the originals"));
    }
    std::fs::create_dir_all(state_dir(&out_dir))?;
    let _lock = RunLock::take(&out_dir)?;
    let mut queue = load_queue(&out_dir)?;
    let now = now_secs();
    let recovered = queue.recover(now);
    if recovered > 0 {
        let _ = writeln!(err, "resuming: {recovered} photo(s) from a stopped run are queued again");
    }
    queue.retry_failed(a.retries + 1, now);
    let opts = ExportOptions::from(&a.export);
    let format = a.export.format.as_deref().map(|f| f.strip_prefix('.').unwrap_or(f).to_owned());
    let shared = Arc::new(Mutex::new(Shared { queue, reserved: HashSet::new(), inputs: HashSet::new() }));
    let (mut ok, mut failed) = (0usize, 0usize);
    loop {
        {
            let mut s = shared.lock().map_err(|_| other("the job queue lock was poisoned"))?;
            let added = scan(a, &in_dir, &out_dir, &mut s.queue)?;
            s.inputs = s.queue.jobs.iter().map(|j| absolute(Path::new(&j.input))).collect();
            s.reserved = s.queue.jobs.iter().filter_map(|j| j.output.as_ref().map(|o| absolute(Path::new(o)))).collect();
            save_queue(&out_dir, &s.queue)?;
            let c = s.queue.counts();
            if added > 0 || a.watch.is_none() {
                let _ = writeln!(out, "queue: {} pending, {} done, {} failed ({} new)", c.pending, c.completed, c.failed, added);
            }
        }
        let (tx, rx) = mpsc::channel::<Event>();
        let workers: Vec<_> = (0..a.jobs.max(1))
            .map(|_| {
                let (shared, model, tx, opts, format, out_dir) =
                    (Arc::clone(&shared), Arc::clone(&model), tx.clone(), opts.clone(), format.clone(), out_dir.clone());
                let edit = EditOptions { strength: a.strength, refine: !a.no_refine, approve_high_memory: a.approve_high_memory };
                std::thread::spawn(move || {
                    loop {
                        let claimed = {
                            let Ok(mut s) = shared.lock() else { return };
                            let Some(job) = s.queue.claim(now_secs()) else { return };
                            let ext = format.clone().unwrap_or_else(|| photocraft_engine::file_cmds::batch_same_format(&job.input));
                            let target = reserve_output(&mut s, &job, &out_dir, &ext);
                            (job, ext, target)
                        };
                        let (job, ext, target) = claimed;
                        let result = target.and_then(|t| edit_one(&job, &t, &ext, &model, edit, &opts).map(|r| (t, r)));
                        let event = match result {
                            Ok((output, (plan, refined, warnings))) => Event::Done { job, output, plan: Box::new(plan), refined, warnings },
                            Err(e) => Event::Failed { job, error: e.to_string() },
                        };
                        if tx.send(event).is_err() {
                            return;
                        }
                    }
                })
            })
            .collect();
        drop(tx);
        for event in rx {
            let mut s = shared.lock().map_err(|_| other("the job queue lock was poisoned"))?;
            match event {
                Event::Done { job, output, plan, refined, warnings } => {
                    ok += 1;
                    let scene = plan.before.scene.label().to_owned();
                    let _ = writeln!(out, "ok    {} -> {} ({scene}{})", job.input, output.display(), if refined { ", refined" } else { "" });
                    for w in &warnings {
                        let _ = writeln!(err, "warning: {}: {w}", job.input);
                    }
                    let applied = json!({"filter": plan.filter_params, "lut": plan.lut, "target": plan.target, "measured": plan.before});
                    s.queue.complete(job.id, output.to_string_lossy().into_owned(), scene, applied, warnings, now_secs());
                }
                Event::Failed { job, error } => {
                    failed += 1;
                    let _ = writeln!(err, "FAIL  {}: {error}", job.input);
                    s.queue.fail(job.id, error, now_secs());
                }
            }
            save_queue(&out_dir, &s.queue)?;
        }
        for w in workers {
            let _ = w.join();
        }
        let Some(secs) = a.watch else { break };
        std::thread::sleep(std::time::Duration::from_secs(secs));
        if let Ok(mut s) = shared.lock() {
            s.queue.retry_failed(a.retries + 1, now_secs());
        }
    }
    let c = shared.lock().map_or_else(|_| Default::default(), |s| s.queue.counts());
    let _ = writeln!(out, "{ok} edited, {failed} failed this run; queue: {} done, {} failed, {} pending", c.completed, c.failed, c.pending);
    if failed > 0 { Err(CliError::FilesFailed(failed)) } else { Ok(()) }
}

fn status(a: &AutoStatusArgs, out: &mut dyn Write) -> Result {
    let q = load_queue(&absolute(&a.out))?;
    if q.jobs.is_empty() && !state_dir(&a.out).join(QUEUE_FILE).exists() {
        return Err(other(format!("{} has no Style Auto Edit queue", a.out.display())));
    }
    let c = q.counts();
    if a.json {
        let failed: Vec<Value> =
            q.jobs.iter().filter(|j| j.state == JobState::Failed).map(|j| json!({"input": j.input, "error": j.error, "attempts": j.attempts})).collect();
        let _ = writeln!(out, "{}", json!({"counts": c, "total": c.total(), "failed": failed}));
        return Ok(());
    }
    let _ = writeln!(out, "{} photo(s): {} done, {} pending, {} in progress, {} failed", c.total(), c.completed, c.pending, c.processing, c.failed);
    for j in q.jobs.iter().filter(|j| j.state == JobState::Failed) {
        let _ = writeln!(out, "FAIL  {} (tried {}x): {}", j.input, j.attempts, j.error.as_deref().unwrap_or(""));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
