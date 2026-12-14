//! The style model: what a photo should look like after editing, given how it looks before.
//!
//! The model learns the *look* the photographer edits toward, not the slider values they used, so
//! it adapts to each photo: a dark photo is brightened more than a bright one, a warm-lit room is
//! cooled more than daylight. Three learning sources feed it:
//!
//! - **Before / after pairs.** For each measurement (median brightness, shadows, highlights,
//!   contrast, saturation, warmth, tint and skin tone) the model fits how much the photographer
//!   changed it as a ridge regression on the before photo's measurements, plus a per-scene offset
//!   (portraits, landscapes, low light, …) shrunk toward the global fit when a scene has few
//!   examples. With few pairs it falls back to the average change; with many it follows the
//!   photographer's habits as they vary with the photo.
//! - **Reference photos.** Finished photos in the wanted style. They set a target level per scene
//!   that each photo is drawn part of the way toward, keeping some of its own character.
//! - **Presets and lookup tables.** Fixed creative settings and offsets ([`crate::preset`]),
//!   applied on top of the per-photo plan.
//!
//! It is a small statistical model with no neural network and no data leaves the machine.

use serde::{Deserialize, Serialize};

use crate::analysis::{ImageStats, SceneKind};
use crate::preset::{LutData, PresetLook};

/// Version of the saved model format.
pub const MODEL_VERSION: u32 = 1;

/// The measurements the model predicts, in [`ImageStats`] units.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Look {
    pub luma_p02: f32,
    pub luma_p50: f32,
    pub luma_p98: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub warmth: f32,
    pub tint: f32,
    /// Skin tone; only used when the photo has skin.
    pub skin_hue: f32,
    pub skin_saturation: f32,
    pub skin_luma: f32,
}

const N_TONE: usize = 7;

impl Look {
    pub fn of(s: &ImageStats) -> Look {
        Look {
            luma_p02: s.luma_p02,
            luma_p50: s.luma_p50,
            luma_p98: s.luma_p98,
            contrast: s.contrast,
            saturation: s.saturation,
            warmth: s.warmth,
            tint: s.tint,
            skin_hue: s.skin_hue,
            skin_saturation: s.skin_saturation,
            skin_luma: s.skin_luma,
        }
    }

    fn tone(&self) -> [f32; N_TONE] {
        [self.luma_p02, self.luma_p50, self.luma_p98, self.contrast, self.saturation, self.warmth, self.tint]
    }

    fn set_tone(&mut self, t: [f32; N_TONE]) {
        [self.luma_p02, self.luma_p50, self.luma_p98, self.contrast, self.saturation, self.warmth, self.tint] = t;
    }

    fn skin(&self) -> [f32; 3] {
        [self.skin_hue, self.skin_saturation, self.skin_luma]
    }

    /// Keeps every measurement in a range a real photo can reach.
    fn bounded(mut self) -> Look {
        self.luma_p02 = self.luma_p02.clamp(0.0, 0.6);
        self.luma_p98 = self.luma_p98.clamp(0.4, 1.0);
        self.luma_p50 = self.luma_p50.clamp(self.luma_p02 + 0.01, (self.luma_p98 - 0.01).max(self.luma_p02 + 0.02));
        self.contrast = self.contrast.clamp(0.02, 0.45);
        self.saturation = self.saturation.clamp(0.0, 0.8);
        self.warmth = self.warmth.clamp(-0.4, 0.4);
        self.tint = self.tint.clamp(-0.3, 0.3);
        self.skin_hue = self.skin_hue.rem_euclid(360.0);
        self.skin_saturation = self.skin_saturation.clamp(0.0, 0.8);
        self.skin_luma = self.skin_luma.clamp(0.05, 0.95);
        self
    }
}

/// Signed difference between two hues, −180..180 degrees.
fn hue_delta(to: f32, from: f32) -> f32 {
    (to - from + 180.0).rem_euclid(360.0) - 180.0
}

/// A linear map on standardized features: `intercept + Σ coef[i] * (x[i] − mean[i]) / scale[i]`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Linear {
    pub intercept: f32,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub coef: Vec<f32>,
}

impl Linear {
    pub fn eval(&self, x: &[f32]) -> f32 {
        let mut y = self.intercept;
        for (i, xi) in x.iter().enumerate() {
            let (m, s, c) = (self.mean.get(i).copied().unwrap_or(0.0), self.scale.get(i).copied().unwrap_or(1.0), self.coef.get(i).copied().unwrap_or(0.0));
            y += c * (xi - m) / s;
        }
        y
    }

    /// Weighted ridge regression. With no rows it is the zero map; with one row, a constant.
    /// `lambda` is in units of rows: it is the weight of the pull toward a flat (constant) fit.
    pub fn fit(xs: &[Vec<f32>], ys: &[f32], ws: &[f32], lambda: f32) -> Linear {
        let total: f32 = ws.iter().sum();
        let dim = xs.first().map_or(0, Vec::len);
        if xs.is_empty() || total <= 0.0 {
            return Linear { intercept: 0.0, mean: vec![0.0; dim], scale: vec![1.0; dim], coef: vec![0.0; dim] };
        }
        let wmean = |f: &dyn Fn(usize) -> f32| (0..xs.len()).map(|r| ws[r] * f(r)).sum::<f32>() / total;
        let mean: Vec<f32> = (0..dim).map(|j| wmean(&|r| xs[r][j])).collect();
        let scale: Vec<f32> = (0..dim).map(|j| wmean(&|r| (xs[r][j] - mean[j]).powi(2)).sqrt().max(1e-4)).collect();
        let y_mean = wmean(&|r| ys[r]);
        let z = |r: usize, j: usize| (xs[r][j] - mean[j]) / scale[j];
        // (ZᵀWZ + λI) c = ZᵀW(y − ȳ)
        let mut a = vec![vec![0.0f64; dim + 1]; dim];
        for (j, row) in a.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().take(dim).enumerate() {
                *cell = (0..xs.len()).map(|r| f64::from(ws[r] * z(r, j) * z(r, k))).sum();
            }
            row[j] += f64::from(lambda);
            row[dim] = (0..xs.len()).map(|r| f64::from(ws[r] * z(r, j) * (ys[r] - y_mean))).sum();
        }
        let coef = solve_linear(a).unwrap_or_else(|| vec![0.0; dim]);
        Linear { intercept: y_mean, mean, scale, coef }
    }
}

/// Gaussian elimination with partial pivoting on an augmented `n × (n+1)` matrix.
fn solve_linear(mut a: Vec<Vec<f64>>) -> Option<Vec<f32>> {
    let n = a.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..=n {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[i][k] * x[k]).sum();
        x[i] = (a[i][n] - s) / a[i][i];
    }
    Some(x.into_iter().map(|v| v as f32).collect())
}

/// Learned detail habits: how much sharpening and noise reduction the photographer applies.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetailHabits {
    /// RAW Develop Filter sharpening amount, 0..150.
    pub sharpen_amount: f32,
    /// Luminance noise reduction, 0..100, for a photo as noisy as the training photos were.
    pub noise_reduction: f32,
    /// Mean noise of the training before photos, which `noise_reduction` is scaled against.
    pub reference_noise: f32,
}

/// Counts of what the model learned from, for the record and for the CLI's summary.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingSummary {
    pub pairs: usize,
    pub references: usize,
    /// Examples per scene, in [`SceneKind::ALL`] order.
    pub per_scene: [usize; 5],
}

/// A saved, learned editing style.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StyleModel {
    pub version: u32,
    /// The change of each tone measurement, as a function of the before measurements.
    pub tone_change: Vec<Linear>,
    /// Per-scene offsets added to `tone_change`, in [`SceneKind::ALL`] order.
    pub scene_offset: Vec<[f32; N_TONE]>,
    /// The change of the skin tone (hue degrees, saturation, luma) as a function of the before skin.
    pub skin_change: Vec<Linear>,
    /// The reference photos' mean look per scene (`None` where a scene had none), and overall.
    pub reference_look: Vec<Option<Look>>,
    pub reference_overall: Option<Look>,
    /// How far (0..1) a photo is drawn toward the reference look.
    pub reference_pull: f32,
    pub detail: DetailHabits,
    pub preset: PresetLook,
    /// A colour lookup table applied after the develop settings.
    pub lut: Option<LutData>,
    pub summary: TrainingSummary,
}

impl Default for StyleModel {
    fn default() -> Self {
        StyleModel {
            version: MODEL_VERSION,
            tone_change: vec![Linear::default(); N_TONE],
            scene_offset: vec![[0.0; N_TONE]; SceneKind::ALL.len()],
            skin_change: vec![Linear::default(); 3],
            reference_look: vec![None; SceneKind::ALL.len()],
            reference_overall: None,
            reference_pull: 0.0,
            detail: DetailHabits::default(),
            preset: PresetLook::default(),
            lut: None,
            summary: TrainingSummary::default(),
        }
    }
}

impl StyleModel {
    /// Whether the model has anything to apply.
    pub fn is_empty(&self) -> bool {
        self.summary.pairs == 0 && self.summary.references == 0 && self.preset.is_empty() && self.lut.is_none()
    }

    /// The look a photo with these measurements should be edited toward. `strength` scales the
    /// change (1 = as learned).
    pub fn predict(&self, before: &ImageStats, strength: f32) -> Look {
        let start = Look::of(before);
        let x = start.tone();
        let scene = before.scene.index();
        let mut tone = x;
        for (i, t) in tone.iter_mut().enumerate() {
            let change = self.tone_change.get(i).map_or(0.0, |m| m.eval(&x)) + self.scene_offset.get(scene).map_or(0.0, |o| o[i]);
            *t += change;
        }
        let reference = self.reference_look.get(scene).copied().flatten().or(self.reference_overall);
        if let Some(r) = reference {
            let r = r.tone();
            for (t, r) in tone.iter_mut().zip(r) {
                *t += (r - *t) * self.reference_pull;
            }
        }
        let mut look = start;
        // Scale the whole change by `strength`.
        let scaled: Vec<f32> = x.iter().zip(tone).map(|(a, b)| a + (b - a) * strength).collect();
        let mut arr = [0.0; N_TONE];
        arr.copy_from_slice(&scaled);
        look.set_tone(arr);
        if before.skin_fraction > 0.01 {
            let skin = start.skin();
            let d: Vec<f32> = self.skin_change.iter().map(|m| m.eval(&skin) * strength).collect();
            look.skin_hue = skin[0] + d.first().copied().unwrap_or(0.0);
            look.skin_saturation = skin[1] + d.get(1).copied().unwrap_or(0.0);
            look.skin_luma = skin[2] + d.get(2).copied().unwrap_or(0.0);
            if let Some(r) = reference.filter(|r| r.skin_saturation > 0.0) {
                look.skin_hue += hue_delta(r.skin_hue, look.skin_hue) * self.reference_pull * strength;
            }
        }
        look.bounded()
    }

    /// Sharpening and noise reduction for a photo with these measurements.
    pub fn detail_for(&self, before: &ImageStats) -> (f32, f32) {
        let d = &self.detail;
        let nr = if d.reference_noise > 0.0 { d.noise_reduction * (before.noise / d.reference_noise).clamp(0.25, 2.5) } else { d.noise_reduction };
        // Sharpening a noisy photo sharpens its noise: ease off as noise reduction rises.
        let sharpen = d.sharpen_amount * (1.0 - nr / 200.0);
        (sharpen.clamp(0.0, 150.0), nr.clamp(0.0, 100.0))
    }
}

/// Collects examples and fits a [`StyleModel`].
#[derive(Debug, Default)]
pub struct Trainer {
    pairs: Vec<(ImageStats, ImageStats)>,
    references: Vec<ImageStats>,
    preset: PresetLook,
    lut: Option<LutData>,
    /// Weight of the ridge pull toward the average change, in rows.
    pub ridge: f32,
    /// Shrinkage of each scene's offset toward 0, in rows.
    pub scene_prior: f32,
}

impl Trainer {
    pub fn new() -> Self {
        Trainer { ridge: 4.0, scene_prior: 3.0, ..Default::default() }
    }

    pub fn add_pair(&mut self, before: ImageStats, after: ImageStats) {
        self.pairs.push((before, after));
    }

    pub fn add_reference(&mut self, finished: ImageStats) {
        self.references.push(finished);
    }

    pub fn add_preset(&mut self, look: PresetLook) {
        self.preset.merge(look);
    }

    pub fn set_lut(&mut self, lut: LutData) {
        self.lut = Some(lut);
    }

    pub fn fit(self) -> StyleModel {
        let mut model = StyleModel { preset: self.preset, lut: self.lut, ..StyleModel::default() };
        let xs: Vec<Vec<f32>> = self.pairs.iter().map(|(b, _)| Look::of(b).tone().to_vec()).collect();
        let ws = vec![1.0; xs.len()];
        for (i, change) in model.tone_change.iter_mut().enumerate() {
            let ys: Vec<f32> = self.pairs.iter().map(|(b, a)| Look::of(a).tone()[i] - Look::of(b).tone()[i]).collect();
            *change = Linear::fit(&xs, &ys, &ws, self.ridge);
        }
        // Per-scene offsets: the scene's mean residual from the global fit, shrunk toward 0.
        for scene in SceneKind::ALL {
            let rows: Vec<usize> = (0..self.pairs.len()).filter(|&r| self.pairs[r].0.scene == scene).collect();
            model.summary.per_scene[scene.index()] += rows.len();
            if rows.is_empty() {
                continue;
            }
            let mut off = [0.0; N_TONE];
            for (i, o) in off.iter_mut().enumerate() {
                let resid: f32 = rows
                    .iter()
                    .map(|&r| {
                        let (b, a) = &self.pairs[r];
                        (Look::of(a).tone()[i] - Look::of(b).tone()[i]) - model.tone_change[i].eval(&xs[r])
                    })
                    .sum();
                *o = resid / (rows.len() as f32 + self.scene_prior);
            }
            model.scene_offset[scene.index()] = off;
        }
        // Skin: only pairs where both photos show skin.
        let skin_rows: Vec<&(ImageStats, ImageStats)> = self.pairs.iter().filter(|(b, a)| b.skin_fraction > 0.01 && a.skin_fraction > 0.01).collect();
        let sx: Vec<Vec<f32>> = skin_rows.iter().map(|(b, _)| Look::of(b).skin().to_vec()).collect();
        let sw = vec![1.0; sx.len()];
        for (i, change) in model.skin_change.iter_mut().enumerate() {
            let ys: Vec<f32> =
                skin_rows.iter().map(|(b, a)| if i == 0 { hue_delta(a.skin_hue, b.skin_hue) } else { Look::of(a).skin()[i] - Look::of(b).skin()[i] }).collect();
            *change = Linear::fit(&sx, &ys, &sw, self.ridge);
        }
        // Detail habits from how sharpness and noise changed.
        if !self.pairs.is_empty() {
            let n = self.pairs.len() as f32;
            let sharpen = self.pairs.iter().map(|(b, a)| (a.sharpness / b.sharpness.max(1e-4)).clamp(0.5, 3.0)).sum::<f32>() / n;
            let denoise = self.pairs.iter().map(|(b, a)| (a.noise / b.noise.max(1e-4)).clamp(0.2, 2.0)).sum::<f32>() / n;
            model.detail = DetailHabits {
                sharpen_amount: ((sharpen - 1.03) * 120.0).clamp(0.0, 150.0),
                noise_reduction: ((1.0 - denoise) * 150.0).clamp(0.0, 100.0),
                reference_noise: self.pairs.iter().map(|(b, _)| b.noise).sum::<f32>() / n,
            };
        }
        // Reference looks per scene and overall.
        for scene in SceneKind::ALL {
            let refs: Vec<&ImageStats> = self.references.iter().filter(|r| r.scene == scene).collect();
            model.summary.per_scene[scene.index()] += refs.len();
            model.reference_look[scene.index()] = mean_look(&refs);
        }
        model.reference_overall = mean_look(&self.references.iter().collect::<Vec<_>>());
        // References pull harder when there are many and when there are few pairs to follow.
        let (nr, np) = (self.references.len() as f32, self.pairs.len() as f32);
        model.reference_pull = if nr > 0.0 { 0.65 * nr / (nr + 2.0) * (4.0 / (4.0 + np)).max(0.25) } else { 0.0 };
        model.summary.pairs = self.pairs.len();
        model.summary.references = self.references.len();
        model
    }
}

fn mean_look(stats: &[&ImageStats]) -> Option<Look> {
    if stats.is_empty() {
        return None;
    }
    let n = stats.len() as f32;
    let mut sum = [0.0; N_TONE];
    for s in stats {
        for (acc, v) in sum.iter_mut().zip(Look::of(s).tone()) {
            *acc += v;
        }
    }
    let mut look = Look::default();
    look.set_tone(sum.map(|v| v / n));
    let skin: Vec<&&ImageStats> = stats.iter().filter(|s| s.skin_fraction > 0.01).collect();
    if !skin.is_empty() {
        let k = skin.len() as f32;
        let (x, y) = skin.iter().fold((0.0f32, 0.0f32), |(x, y), s| (x + s.skin_hue.to_radians().cos(), y + s.skin_hue.to_radians().sin()));
        look.skin_hue = y.atan2(x).to_degrees().rem_euclid(360.0);
        look.skin_saturation = skin.iter().map(|s| s.skin_saturation).sum::<f32>() / k;
        look.skin_luma = skin.iter().map(|s| s.skin_luma).sum::<f32>() / k;
    }
    Some(look)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(p50: f32, warmth: f32, scene: SceneKind) -> ImageStats {
        ImageStats {
            luma_p02: (p50 - 0.3).max(0.01),
            luma_p50: p50,
            luma_p98: (p50 + 0.35).min(0.99),
            luma_mean: p50,
            contrast: 0.18,
            saturation: 0.2,
            warmth,
            scene,
            ..Default::default()
        }
    }

    /// A photographer who lifts every photo toward a 0.5 median and removes half the warmth.
    fn habit(before: &ImageStats) -> ImageStats {
        let mut a = *before;
        a.luma_p50 = before.luma_p50 + (0.5 - before.luma_p50) * 0.8;
        a.warmth = before.warmth * 0.5;
        a
    }

    #[test]
    fn the_model_learns_a_change_that_depends_on_the_photo() {
        let mut t = Trainer::new();
        for i in 0..24 {
            let b = stats(0.2 + 0.025 * i as f32, 0.02 * (i % 5) as f32, SceneKind::General);
            t.add_pair(b, habit(&b));
        }
        let m = t.fit();
        let dark = m.predict(&stats(0.22, 0.0, SceneKind::General), 1.0);
        let bright = m.predict(&stats(0.7, 0.0, SceneKind::General), 1.0);
        assert!(dark.luma_p50 > 0.22, "a dark photo is brightened");
        assert!(bright.luma_p50 < 0.7, "a bright photo is darkened");
        let warm = m.predict(&stats(0.4, 0.08, SceneKind::General), 1.0);
        assert!(warm.warmth < 0.08 && warm.warmth > 0.0, "warmth is reduced, not removed");
    }

    #[test]
    fn with_one_pair_the_model_applies_the_average_change() {
        let mut t = Trainer::new();
        let b = stats(0.3, 0.0, SceneKind::General);
        t.add_pair(b, habit(&b));
        let m = t.fit();
        let p = m.predict(&stats(0.6, 0.0, SceneKind::General), 1.0);
        assert!(p.luma_p50 > 0.6, "{}", p.luma_p50);
    }

    #[test]
    fn strength_zero_leaves_the_look_alone() {
        let mut t = Trainer::new();
        let b = stats(0.3, 0.05, SceneKind::General);
        t.add_pair(b, habit(&b));
        let m = t.fit();
        let s = stats(0.35, 0.05, SceneKind::General);
        let p = m.predict(&s, 0.0);
        assert!((p.luma_p50 - 0.35).abs() < 1e-4 && (p.warmth - 0.05).abs() < 1e-4);
    }

    #[test]
    fn scenes_learn_their_own_offsets() {
        let mut t = Trainer::new();
        for i in 0..12 {
            let mut b = stats(0.4 + 0.01 * i as f32, 0.0, SceneKind::Portrait);
            let mut a = b;
            a.warmth = 0.06;
            t.add_pair(b, a);
            b.scene = SceneKind::Landscape;
            a = b;
            a.warmth = -0.06;
            t.add_pair(b, a);
        }
        let m = t.fit();
        let portrait = m.predict(&stats(0.45, 0.0, SceneKind::Portrait), 1.0);
        let landscape = m.predict(&stats(0.45, 0.0, SceneKind::Landscape), 1.0);
        assert!(portrait.warmth > landscape.warmth);
    }

    #[test]
    fn reference_photos_draw_a_photo_part_of_the_way_toward_their_look() {
        let mut t = Trainer::new();
        for _ in 0..6 {
            t.add_reference(stats(0.6, 0.05, SceneKind::General));
        }
        let m = t.fit();
        let p = m.predict(&stats(0.3, 0.0, SceneKind::General), 1.0);
        assert!(p.luma_p50 > 0.3 && p.luma_p50 < 0.6);
        assert!(p.warmth > 0.0 && p.warmth < 0.05);
    }

    #[test]
    fn noise_reduction_follows_how_noisy_the_photo_is() {
        let mut t = Trainer::new();
        for _ in 0..4 {
            let b = ImageStats { noise: 0.02, sharpness: 0.05, ..stats(0.4, 0.0, SceneKind::General) };
            let a = ImageStats { noise: 0.01, sharpness: 0.05, ..b };
            t.add_pair(b, a);
        }
        let m = t.fit();
        let (_, quiet) = m.detail_for(&ImageStats { noise: 0.01, ..Default::default() });
        let (_, noisy) = m.detail_for(&ImageStats { noise: 0.04, ..Default::default() });
        assert!(noisy > quiet && quiet > 0.0);
    }

    #[test]
    fn a_model_survives_a_json_round_trip() {
        let mut t = Trainer::new();
        let b = stats(0.3, 0.0, SceneKind::LowLight);
        t.add_pair(b, habit(&b));
        t.add_reference(stats(0.5, 0.0, SceneKind::General));
        let m = t.fit();
        let text = serde_json::to_string(&m).unwrap();
        let back: StyleModel = serde_json::from_str(&text).unwrap();
        assert_eq!(back.summary.pairs, 1);
        assert_eq!(back.predict(&b, 1.0), m.predict(&b, 1.0));
    }
}
