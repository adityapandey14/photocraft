//! The export manager's rules: where each edited photo goes, so originals are never replaced.

use std::path::{Component, Path, PathBuf};

/// The folder inside the output folder that holds the queue, the lock and the run log.
pub const STATE_DIR: &str = ".photocraft-autoedit";

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ExportError {
    #[error("the output folder is the input folder; edited photos must go to a separate folder so the originals are kept")]
    OutIsIn,
    #[error("the output folder is inside a folder the photos come from without being skipped: {0}")]
    Overlap(String),
    #[error("a photo's folder is not inside the input folder: {0}")]
    BadRelDir(String),
}

/// Refuses an output folder that is the input folder. `same` says whether two paths are the same
/// existing folder (the caller resolves links).
pub fn check_folders(in_dir: &Path, out_dir: &Path, same: impl Fn(&Path, &Path) -> bool) -> Result<(), ExportError> {
    if same(in_dir, out_dir) || in_dir == out_dir {
        return Err(ExportError::OutIsIn);
    }
    Ok(())
}

/// The output path for an input: `<out>/<rel_dir>/<stem>.<ext>`, or `<stem>-2.<ext>`, `-3`, … when
/// `taken` says that name is already another photo's result (two inputs `a.jpg` and `a.png` in one
/// folder). `rel_dir` must be a relative path of plain folder names.
pub fn output_path(out_dir: &Path, rel_dir: &str, input: &Path, ext: &str, taken: impl Fn(&Path) -> bool) -> Result<PathBuf, ExportError> {
    let rel = Path::new(rel_dir);
    if rel.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(ExportError::BadRelDir(rel_dir.to_owned()));
    }
    let folder = out_dir.join(rel);
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "photo".into());
    let ext = ext.trim_start_matches('.');
    let mut candidate = folder.join(format!("{stem}.{ext}"));
    let mut n = 2;
    while taken(&candidate) {
        candidate = folder.join(format!("{stem}-{n}.{ext}"));
        n += 1;
    }
    Ok(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_input_folder_cannot_be_the_output_folder() {
        assert_eq!(check_folders(Path::new("/p"), Path::new("/p"), |_, _| false), Err(ExportError::OutIsIn));
        assert_eq!(check_folders(Path::new("/p"), Path::new("./p"), |_, _| true), Err(ExportError::OutIsIn));
        assert!(check_folders(Path::new("/p"), Path::new("/p/edited"), |_, _| false).is_ok());
    }

    #[test]
    fn subfolders_are_kept_and_a_clash_gets_a_number() {
        let first = output_path(Path::new("/out"), "day1", Path::new("/in/day1/a.png"), "jpg", |_| false).unwrap();
        assert_eq!(first, Path::new("/out/day1/a.jpg"));
        let second = output_path(Path::new("/out"), "day1", Path::new("/in/day1/a.tif"), "jpg", |p| p == first).unwrap();
        assert_eq!(second, Path::new("/out/day1/a-2.jpg"));
    }

    #[test]
    fn a_folder_that_climbs_out_of_the_output_is_refused() {
        assert!(output_path(Path::new("/out"), "../x", Path::new("a.jpg"), "jpg", |_| false).is_err());
        assert!(output_path(Path::new("/out"), "/abs", Path::new("a.jpg"), "jpg", |_| false).is_err());
    }
}
