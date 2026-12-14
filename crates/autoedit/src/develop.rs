//! The develop settings Style Auto Edit plans for each photo, and an approximate preview of them.
//!
//! The settings are a subset of the RAW Develop Filter's (`filter.cameraRaw`) parameters, with its
//! names and ranges, so a plan is applied by the engine's own filter. [`simulate`] is a deliberately
//! simple stand-in for that filter, used only to search for settings that reach a target look; the
//! caller can measure the engine's real result and correct the plan (see the CLI's refine pass).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::analysis::{chroma, hue, luma};

/// The adaptive settings: the ones planned per photo from its measurements.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DevelopParams {
    /// Exposure in stops, −5..5.
    pub exposure: f32,
    /// −100..100 for the rest unless noted.
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub temperature: f32,
    pub tint: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub clarity: f32,
    pub dehaze: f32,
    /// The orange colour band of the HSL mixer, where skin tones sit: hue, saturation, luminance.
    pub skin_hue: f32,
    pub skin_saturation: f32,
    pub skin_luminance: f32,
    /// 0..150.
    pub sharpen_amount: f32,
    /// 0..100.
    pub noise_luminance: f32,
}

/// The filter's ranges for each setting, by its parameter name.
pub const RANGES: &[(&str, f32, f32)] = &[
    ("exposure", -5.0, 5.0),
    ("contrast", -100.0, 100.0),
    ("highlights", -100.0, 100.0),
    ("shadows", -100.0, 100.0),
    ("whites", -100.0, 100.0),
    ("blacks", -100.0, 100.0),
    ("temperature", -100.0, 100.0),
    ("tint", -100.0, 100.0),
    ("vibrance", -100.0, 100.0),
    ("saturation", -100.0, 100.0),
    ("clarity", -100.0, 100.0),
    ("dehaze", -100.0, 100.0),
    ("skinHue", -100.0, 100.0),
    ("skinSaturation", -100.0, 100.0),
    ("skinLuminance", -100.0, 100.0),
    ("sharpenAmount", 0.0, 150.0),
    ("noiseLuminance", 0.0, 100.0),
];

/// The RAW Develop Filter's HSL bands, in its order; skin tones are in the orange band.
pub const HSL_BANDS: usize = 8;
pub const ORANGE_BAND: usize = 1;

impl DevelopParams {
    fn fields_mut(&mut self) -> [(&'static str, &mut f32); 17] {
        [
            ("exposure", &mut self.exposure),
            ("contrast", &mut self.contrast),
            ("highlights", &mut self.highlights),
            ("shadows", &mut self.shadows),
            ("whites", &mut self.whites),
            ("blacks", &mut self.blacks),
            ("temperature", &mut self.temperature),
            ("tint", &mut self.tint),
            ("vibrance", &mut self.vibrance),
            ("saturation", &mut self.saturation),
            ("clarity", &mut self.clarity),
            ("dehaze", &mut self.dehaze),
            ("skinHue", &mut self.skin_hue),
            ("skinSaturation", &mut self.skin_saturation),
            ("skinLuminance", &mut self.skin_luminance),
            ("sharpenAmount", &mut self.sharpen_amount),
            ("noiseLuminance", &mut self.noise_luminance),
        ]
    }

    /// Every setting inside the filter's range; a value that is not a number becomes 0.
    pub fn clamped(mut self) -> Self {
        for (name, v) in self.fields_mut() {
            let (lo, hi) = RANGES.iter().find(|(n, ..)| *n == name).map_or((-100.0, 100.0), |(_, lo, hi)| (*lo, *hi));
            *v = if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        }
        self
    }

    /// Adds `other` setting by setting (presets on top of a planned correction).
    pub fn plus(mut self, other: &DevelopParams, amount: f32) -> Self {
        let mut o = *other;
        for ((_, a), (_, b)) in self.fields_mut().into_iter().zip(o.fields_mut()) {
            *a += *b * amount;
        }
        self
    }

    /// Reads the settings this type knows from RAW Develop Filter parameters (a JSON object),
    /// leaving the rest at 0. The orange HSL band fills the skin settings.
    pub fn from_filter_params(v: &Map<String, Value>) -> Self {
        let mut p = DevelopParams::default();
        for (name, field) in p.fields_mut() {
            if let Some(x) = v.get(name).and_then(Value::as_f64) {
                *field = x as f32;
            }
        }
        let band = |key: &str| v.get(key).and_then(Value::as_array).and_then(|a| a.get(ORANGE_BAND)).and_then(Value::as_f64).map(|x| x as f32);
        p.skin_hue = band("hslHue").unwrap_or(p.skin_hue);
        p.skin_saturation = band("hslSat").unwrap_or(p.skin_saturation);
        p.skin_luminance = band("hslLum").unwrap_or(p.skin_luminance);
        p
    }

    /// The parameters for the engine's `filter.cameraRaw` command. `creative` holds settings
    /// passed through unchanged (colour grading, HSL bands other than orange, grain, vignette, …);
    /// the planned settings take their own keys, and the planned skin settings are added to the
    /// creative orange band.
    pub fn to_filter_params(&self, creative: &Map<String, Value>) -> Value {
        let mut out = creative.clone();
        let mut me = *self;
        let skin = [("hslHue", me.skin_hue), ("hslSat", me.skin_saturation), ("hslLum", me.skin_luminance)];
        for (name, v) in me.fields_mut() {
            if name.starts_with("skin") {
                continue;
            }
            out.insert(name.to_owned(), json!(round2(*v)));
        }
        for (key, v) in skin {
            let mut band: Vec<f64> = out.get(key).and_then(Value::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
            band.resize(HSL_BANDS, 0.0);
            band[ORANGE_BAND] = (band[ORANGE_BAND] + f64::from(v)).clamp(-100.0, 100.0);
            if band.iter().any(|x| *x != 0.0) {
                out.insert(key.to_owned(), json!(band.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>()));
            }
        }
        Value::Object(out)
    }

    /// Whether every setting is (close to) zero: nothing to apply.
    pub fn is_neutral(&self) -> bool {
        let mut me = *self;
        me.fields_mut().iter().all(|(_, v)| v.abs() < 0.005)
    }
}

fn round2(v: f32) -> f64 {
    (f64::from(v) * 100.0).round() / 100.0
}

fn to_linear(v: f32) -> f32 {
    v.max(0.0).powf(2.2)
}

fn to_display(v: f32) -> f32 {
    v.max(0.0).powf(1.0 / 2.2)
}

/// An approximation of the RAW Develop Filter for planning: exposure and white balance in linear
/// light, then tone regions, contrast, saturation, vibrance and the orange band in display values.
/// Clarity, dehaze, sharpening and noise reduction are not simulated (they barely move the
/// statistics the planner aims at). `rgb` is 0..1 display RGB, changed in place.
pub fn simulate(rgb: &mut [[f32; 3]], p: &DevelopParams) {
    let gain = 2f32.powf(p.exposure);
    let (t, tint) = (p.temperature / 100.0, p.tint / 100.0);
    // Warmer: more red, less blue. Positive tint: magenta, less green.
    let wb = [1.0 + 0.25 * t, 1.0 - 0.18 * tint, 1.0 - 0.3 * t];
    let contrast = 1.0 + 0.55 * p.contrast / 100.0;
    let sat = 1.0 + p.saturation / 100.0;
    for c in rgb.iter_mut() {
        for (i, v) in c.iter_mut().enumerate() {
            *v = to_display(to_linear(*v) * gain * wb[i]);
        }
        let l = luma(*c).clamp(0.0, 1.0);
        let shadow_w = (1.0 - l).powi(2) * (1.0 - (1.0 - l).powi(6));
        let high_w = l.powi(2) * (1.0 - l.powi(6));
        let (white_w, black_w) = (l.powi(4), (1.0 - l).powi(4));
        let lift = 0.18 * (p.shadows / 100.0 * shadow_w + p.highlights / 100.0 * high_w) + 0.1 * (p.whites / 100.0 * white_w + p.blacks / 100.0 * black_w);
        for v in c.iter_mut() {
            *v += lift;
            *v = 0.5 + (*v - 0.5) * contrast;
        }
        let l = luma(*c);
        let ch = chroma(*c).clamp(0.0, 1.0);
        let vib = 1.0 + p.vibrance / 100.0 * (1.0 - ch).powi(2);
        let mut f = sat * vib;
        let h = hue(*c);
        let skin_w = band_weight(h, 30.0, 25.0);
        f *= 1.0 + skin_w * p.skin_saturation / 100.0;
        let skin_lift = skin_w * 0.15 * p.skin_luminance / 100.0;
        for v in c.iter_mut() {
            *v = (l + (*v - l) * f + skin_lift).clamp(0.0, 1.0);
        }
        if skin_w > 0.0 && p.skin_hue.abs() > 0.01 {
            *c = rotate_hue(*c, skin_w * p.skin_hue * 0.3);
        }
    }
}

/// 1 at `centre`, falling to 0 at `centre ± half` degrees.
fn band_weight(h: f32, centre: f32, half: f32) -> f32 {
    let d = ((h - centre + 180.0).rem_euclid(360.0) - 180.0).abs();
    (1.0 - d / half).max(0.0)
}

/// Rotates a colour's hue by `deg` around its luma (a YIQ-style rotation).
fn rotate_hue(c: [f32; 3], deg: f32) -> [f32; 3] {
    let (s, co) = deg.to_radians().sin_cos();
    let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let i = 0.596 * c[0] - 0.274 * c[1] - 0.322 * c[2];
    let q = 0.211 * c[0] - 0.523 * c[1] + 0.312 * c[2];
    let (i, q) = (i * co - q * s, i * s + q * co);
    [(y + 0.956 * i + 0.621 * q).clamp(0.0, 1.0), (y - 0.272 * i - 0.647 * q).clamp(0.0, 1.0), (y - 1.106 * i + 1.703 * q).clamp(0.0, 1.0)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_luma(px: &[[f32; 3]]) -> f32 {
        px.iter().map(|c| luma(*c)).sum::<f32>() / px.len() as f32
    }

    fn ramp() -> Vec<[f32; 3]> {
        (0..64)
            .map(|i| {
                let v = i as f32 / 63.0;
                [v, v * 0.9, v * 0.8]
            })
            .collect()
    }

    #[test]
    fn exposure_brightens_and_negative_exposure_darkens() {
        let base = mean_luma(&ramp());
        let mut up = ramp();
        simulate(&mut up, &DevelopParams { exposure: 1.0, ..Default::default() });
        let mut down = ramp();
        simulate(&mut down, &DevelopParams { exposure: -1.0, ..Default::default() });
        assert!(mean_luma(&up) > base && mean_luma(&down) < base);
    }

    #[test]
    fn neutral_settings_leave_pixels_alone() {
        let mut px = ramp();
        simulate(&mut px, &DevelopParams::default());
        for (a, b) in px.iter().zip(ramp()) {
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn clamping_keeps_settings_in_the_filters_ranges() {
        let p = DevelopParams { exposure: 9.0, sharpen_amount: -4.0, contrast: f32::NAN, ..Default::default() }.clamped();
        assert!(p.exposure <= 5.0 && p.sharpen_amount >= 0.0 && p.contrast == 0.0);
    }

    #[test]
    fn filter_params_keep_creative_settings_and_add_skin_to_the_orange_band() {
        let creative: Map<String, Value> = serde_json::from_value(json!({"grainAmount": 20, "hslSat": [0, 10, 0, 0, 0, 0, 0, 0], "exposure": 3})).unwrap();
        let p = DevelopParams { exposure: 0.5, skin_saturation: -5.0, ..Default::default() };
        let v = p.to_filter_params(&creative);
        assert_eq!(v["grainAmount"], 20);
        assert_eq!(v["exposure"], 0.5, "the planned exposure replaces the creative one");
        assert_eq!(v["hslSat"][ORANGE_BAND], 5.0);
        assert!(v.get("hslHue").is_none(), "an all-zero band is left out");
    }

    #[test]
    fn filter_params_round_trip_the_known_settings() {
        let p = DevelopParams { exposure: 0.25, temperature: 12.0, skin_hue: -4.0, ..Default::default() };
        let v = p.to_filter_params(&Map::new());
        assert_eq!(DevelopParams::from_filter_params(v.as_object().unwrap()), p);
    }
}
