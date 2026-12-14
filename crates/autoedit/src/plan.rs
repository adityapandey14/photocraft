//! Planning one photo: measure it, predict its target look, and search for the develop settings
//! that reach that look.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::analysis::{ImageStats, Preview, analyze, chroma, hue, is_skin, luma};
use crate::develop::{DevelopParams, simulate};
use crate::model::{Look, StyleModel};

/// Everything decided for one photo, kept in the job record so a result can be explained.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    pub before: ImageStats,
    pub target: Look,
    /// The planned settings, preset offsets included.
    pub params: DevelopParams,
    /// The `filter.cameraRaw` parameters to run.
    pub filter_params: Value,
    /// Whether the style's lookup table is applied after the filter.
    pub lut: bool,
}

/// The most pixels the search simulates per step.
const SAMPLE: usize = 4096;
const STEPS: usize = 16;

/// Up to [`SAMPLE`] opaque pixels spread evenly over the preview, and whether each read as skin
/// before editing (skin is tracked by position, as an edit can move a colour out of the skin range).
fn sample(preview: &Preview<'_>) -> (Vec<[f32; 3]>, Vec<bool>) {
    let all = preview.pixels();
    let stride = all.len().div_ceil(SAMPLE).max(1);
    let px: Vec<[f32; 3]> = all.iter().step_by(stride).map(|(c, _)| *c).collect();
    let skin = px.iter().map(|c| is_skin(*c)).collect();
    (px, skin)
}

/// The [`Look`] of a pixel sample, measured as [`analyze`] measures a photo.
pub fn sample_look(px: &[[f32; 3]], skin: &[bool]) -> Look {
    if px.is_empty() {
        return Look::default();
    }
    let n = px.len() as f32;
    let mut l: Vec<f32> = px.iter().map(|c| luma(*c)).collect();
    let mean = l.iter().sum::<f32>() / n;
    let contrast = (l.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
    let (mut warm, mut green, mut mids) = (0.0, 0.0, 0usize);
    let (mut sx, mut sy, mut ss, mut sl, mut sk) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize);
    for (c, is) in px.iter().zip(skin) {
        let v = luma(*c);
        if (0.15..=0.85).contains(&v) {
            warm += c[0] - c[2];
            green += c[1] - (c[0] + c[2]) / 2.0;
            mids += 1;
        }
        if *is {
            let h = hue(*c).to_radians();
            sx += h.cos();
            sy += h.sin();
            ss += chroma(*c);
            sl += v;
            sk += 1;
        }
    }
    l.sort_by(f32::total_cmp);
    let pct = |p: f32| l[((l.len() - 1) as f32 * p).round() as usize];
    let m = mids.max(1) as f32;
    let k = sk.max(1) as f32;
    Look {
        luma_p02: pct(0.02),
        luma_p50: pct(0.5),
        luma_p98: pct(0.98),
        contrast,
        saturation: px.iter().map(|c| chroma(*c)).sum::<f32>() / n,
        warmth: warm / m,
        tint: green / m,
        skin_hue: if sk > 0 { sy.atan2(sx).to_degrees().rem_euclid(360.0) } else { 0.0 },
        skin_saturation: ss / k,
        skin_luma: sl / k,
    }
}

/// One correction step: moves `p` so that `current` gets closer to `target`. `gain` (0..1]
/// damps the step. `skin` says whether the photo has skin worth steering.
pub fn step(p: DevelopParams, current: &Look, target: &Look, gain: f32, skin: bool) -> DevelopParams {
    let mut p = p;
    let ratio = (target.luma_p50 + 0.02) / (current.luma_p50 + 0.02);
    // Display values are roughly linear light to the power 1/2.2, so stops ≈ 2.2 · log2(ratio).
    p.exposure += (2.2 * ratio.log2() * gain).clamp(-1.0, 1.0);
    p.contrast += (target.contrast - current.contrast) / current.contrast.max(0.03) * 90.0 * gain;
    p.shadows += (target.luma_p02 - current.luma_p02) * 320.0 * gain;
    p.highlights += (target.luma_p98 - current.luma_p98) * 320.0 * gain;
    p.temperature += (target.warmth - current.warmth) * 260.0 * gain;
    p.tint -= (target.tint - current.tint) * 420.0 * gain;
    p.saturation += (target.saturation / current.saturation.max(0.01) - 1.0) * 85.0 * gain;
    if skin {
        let dh = (target.skin_hue - current.skin_hue + 180.0).rem_euclid(360.0) - 180.0;
        p.skin_hue += (dh / 0.18 * gain).clamp(-30.0, 30.0);
        p.skin_saturation += (target.skin_saturation / current.skin_saturation.max(0.01) - 1.0) * 70.0 * gain;
        p.skin_luminance += (target.skin_luma - current.skin_luma) * 450.0 * gain;
    }
    p.clamped()
}

/// How far `current` is from `target`: a weighted root mean square over the tone and colour
/// measurements, the median brightness and the colour casts counting most.
fn gap(current: &Look, target: &Look) -> f32 {
    let terms = [
        (3.0, current.luma_p50 - target.luma_p50),
        (1.0, current.luma_p02 - target.luma_p02),
        (1.0, current.luma_p98 - target.luma_p98),
        (2.0, current.contrast - target.contrast),
        (1.5, current.saturation - target.saturation),
        (2.0, current.warmth - target.warmth),
        (2.0, current.tint - target.tint),
    ];
    let w: f32 = terms.iter().map(|(w, _)| w).sum();
    (terms.iter().map(|(w, d)| w * d * d).sum::<f32>() / w).sqrt()
}

/// Searches for the adaptive settings that take the sample to `target`, on the simulated filter.
fn search(px: &[[f32; 3]], skin: &[bool], target: &Look) -> DevelopParams {
    let has_skin = skin.iter().filter(|s| **s).count() * 100 >= px.len().max(1);
    let mut p = DevelopParams::default();
    let mut best = (f32::INFINITY, p);
    for i in 0..STEPS {
        let mut trial = px.to_vec();
        simulate(&mut trial, &p);
        let now = sample_look(&trial, skin);
        let g = gap(&now, target);
        if g < best.0 {
            best = (g, p);
        }
        if g < 0.002 {
            break;
        }
        // Bold first steps, finer later ones.
        let gain = if i < 3 { 0.8 } else { 0.5 };
        p = step(p, &now, target, gain, has_skin);
    }
    best.1
}

/// Plans one photo from its preview.
pub fn plan(model: &StyleModel, preview: &Preview<'_>, strength: f32) -> Plan {
    let before = analyze(preview);
    let target = model.predict(&before, strength);
    let (px, skin) = sample(preview);
    let adaptive = if model.summary.pairs + model.summary.references > 0 { search(&px, &skin, &target) } else { DevelopParams::default() };
    let (sharpen, denoise) = model.detail_for(&before);
    let mut params = adaptive;
    params.sharpen_amount = sharpen * strength.min(1.0);
    params.noise_luminance = denoise * strength.min(1.0);
    let params = params.plus(&model.preset.offsets, 1.0).clamped();
    let filter_params = params.to_filter_params(&model.preset.creative);
    Plan { before, target, params, filter_params, lut: model.lut.is_some() }
}

/// After the engine applied `plan`, corrects its settings from the measured result (`after`, the
/// engine's own render), so a gap between the simulation and the real filter does not reach the
/// photo. Returns `None` when the result is already close enough.
pub fn refine(plan: &Plan, after: &Preview<'_>) -> Option<Plan> {
    let (px, _) = sample(after);
    let skin: Vec<bool> = px.iter().map(|c| is_skin(*c)).collect();
    let measured = sample_look(&px, &skin);
    if gap(&measured, &plan.target) < 0.01 {
        return None;
    }
    let has_skin = plan.before.skin_fraction > 0.01;
    let params = step(plan.params, &measured, &plan.target, 0.7, has_skin);
    let creative = plan.filter_params.as_object().cloned().unwrap_or_default();
    // The creative settings stay; the planned ones are replaced, so start from the creative map
    // without the orange band the previous plan added to.
    let mut creative = crate::preset::split(creative).creative;
    creative.retain(|k, _| !matches!(k.as_str(), "hslHue" | "hslSat" | "hslLum"));
    let base = plan.filter_params.as_object().cloned().unwrap_or_default();
    for key in ["hslHue", "hslSat", "hslLum"] {
        if let Some(Value::Array(band)) = base.get(key) {
            let mut band = band.clone();
            if let Some(o) = band.get_mut(crate::develop::ORANGE_BAND) {
                *o = serde_json::json!(0);
            }
            if band.iter().any(|v| v.as_f64().unwrap_or(0.0) != 0.0) {
                creative.insert(key.to_owned(), Value::Array(band));
            }
        }
    }
    Some(Plan { filter_params: params.to_filter_params(&creative), params, ..plan.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Trainer;

    fn photo(w: usize, h: usize, scale: f32, cast: [f32; 3]) -> Vec<u8> {
        let mut v = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let base = (x + y) as f32 / (w + h) as f32 * scale;
                for c in cast {
                    v.push((base * c * 255.0).clamp(0.0, 255.0) as u8);
                }
                v.push(255);
            }
        }
        v
    }

    fn preview(px: &[u8], w: usize, h: usize) -> Preview<'_> {
        Preview::new(w, h, px).unwrap()
    }

    #[test]
    fn the_search_moves_a_photo_toward_its_target() {
        let px = photo(64, 48, 0.5, [1.0, 0.95, 0.9]);
        let p = preview(&px, 64, 48);
        let before = analyze(&p);
        let target = Look { luma_p50: before.luma_p50 + 0.15, warmth: before.warmth - 0.02, ..Look::of(&before) };
        let (s, skin) = sample(&p);
        let params = search(&s, &skin, &target);
        assert!(params.exposure > 0.0, "{params:?}");
        assert!(params.temperature < 0.0, "{params:?}");
        let mut out = s.clone();
        simulate(&mut out, &params);
        let after = sample_look(&out, &skin);
        assert!((after.luma_p50 - target.luma_p50).abs() < (before.luma_p50 - target.luma_p50).abs());
    }

    #[test]
    fn an_empty_style_plans_nothing() {
        let px = photo(16, 16, 0.6, [1.0, 1.0, 1.0]);
        let plan = plan(&StyleModel::default(), &preview(&px, 16, 16), 1.0);
        assert!(plan.params.is_neutral());
    }

    #[test]
    fn a_learned_brightening_plans_positive_exposure_for_a_dark_photo() {
        let mut t = Trainer::new();
        for scale in [0.3, 0.4, 0.5] {
            let b = photo(32, 32, scale, [1.0, 1.0, 1.0]);
            let a = photo(32, 32, scale * 1.6, [1.0, 1.0, 1.0]);
            t.add_pair(analyze(&preview(&b, 32, 32)), analyze(&preview(&a, 32, 32)));
        }
        let model = t.fit();
        let dark = photo(32, 32, 0.35, [1.0, 1.0, 1.0]);
        let plan = plan(&model, &preview(&dark, 32, 32), 1.0);
        assert!(plan.params.exposure > 0.1, "{:?}", plan.params);
        assert!(plan.filter_params["exposure"].as_f64().unwrap() > 0.1);
    }

    #[test]
    fn refine_corrects_a_result_that_fell_short_and_leaves_a_close_one() {
        let px = photo(32, 32, 0.4, [1.0, 1.0, 1.0]);
        let before = analyze(&preview(&px, 32, 32));
        let mut target = Look::of(&before);
        target.luma_p50 += 0.2;
        let plan = Plan {
            before,
            target,
            params: DevelopParams { exposure: 0.2, ..Default::default() },
            filter_params: serde_json::json!({"exposure": 0.2, "grainAmount": 10}),
            lut: false,
        };
        // The engine's result came out as dark as the original: refine must push exposure up.
        let fixed = refine(&plan, &preview(&px, 32, 32)).unwrap();
        assert!(fixed.params.exposure > 0.2);
        assert_eq!(fixed.filter_params["grainAmount"], 10, "creative settings survive a refine");
        // A result at the target needs nothing more.
        let mut on_target = plan.clone();
        on_target.target = Look::of(&before);
        assert!(refine(&on_target, &preview(&px, 32, 32)).is_none());
    }
}
