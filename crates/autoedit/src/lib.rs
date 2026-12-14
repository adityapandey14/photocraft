//! Style Auto Edit: learns a photographer's editing style from examples and edits batches of
//! photos to match it, unattended.
//!
//! This crate is the engine-independent core:
//!
//! - [`analysis`]: measures a photo (tone, colour, white balance, skin tones, detail, noise) and
//!   guesses its scene (portrait, landscape, low light, high key, general).
//! - [`model`]: the style model, learned from before/after pairs, reference photos and presets.
//! - [`plan`]: plans each photo's RAW Develop Filter settings from its measurements and the model,
//!   and corrects a plan from the engine's real result.
//! - [`develop`]: the planned settings and an approximate preview of them used by the planner.
//! - [`preset`]: JSON and XMP develop presets and colour lookup tables as learning sources.
//! - [`queue`]: the persistent job queue (pending, processing, completed, failed).
//! - [`export`]: output paths in a separate folder, so originals are kept.
//!
//! `photocraft-cli autoedit` runs it against the engine: it opens each photo headless, applies the
//! plan with `filter.cameraRaw` (and `image.adjustments.colorLookup` for a lookup table), checks
//! the result and saves it.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod analysis;
pub mod develop;
pub mod export;
pub mod model;
pub mod plan;
pub mod preset;
pub mod queue;

pub use analysis::{ImageStats, Preview, SceneKind, analyze};
pub use develop::DevelopParams;
pub use model::{StyleModel, Trainer};
pub use plan::{Plan, plan, refine};
pub use preset::{LutData, PresetLook, load_lut, load_preset};
pub use queue::{Added, Counts, Job, JobQueue, JobState, Signature};
