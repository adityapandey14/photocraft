//! Editing presets and colour lookup tables the user supplies as a learning source.
//!
//! A preset is either RAW Develop Filter parameters as JSON (what `photocraft-cli commands
//! filter.cameraRaw` lists) or an XMP develop-settings file (the `crs:` namespace that raw editors
//! write to presets and sidecars). Settings that Style Auto Edit plans per photo (exposure,
//! contrast, white balance, …) become fixed offsets on top of each plan; everything else (colour
//! grading, HSL bands, curves, grain, vignette) passes through unchanged as the creative look.
//!
//! Only use presets and lookup tables you made or have the rights to use.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::develop::{DevelopParams, HSL_BANDS, RANGES};

#[derive(Debug, thiserror::Error)]
pub enum PresetError {
    #[error("{path}: {message}")]
    Invalid { path: PathBuf, message: String },
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
}

/// A preset split into the planned settings it shifts and the creative settings it carries.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PresetLook {
    /// Added to every photo's planned settings.
    pub offsets: DevelopParams,
    /// Passed to the RAW Develop Filter as they are.
    pub creative: Map<String, Value>,
    /// Where each part came from, for the record.
    pub sources: Vec<String>,
}

impl PresetLook {
    /// Combines two presets: offsets add up, a later preset's creative setting replaces an
    /// earlier one's.
    pub fn merge(&mut self, other: PresetLook) {
        self.offsets = self.offsets.plus(&other.offsets, 1.0).clamped();
        self.creative.extend(other.creative);
        self.sources.extend(other.sources);
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_neutral() && self.creative.is_empty()
    }
}

/// Reads a preset file: `.xmp` as XMP develop settings, anything else as JSON.
pub fn load_preset(path: &Path) -> Result<PresetLook, PresetError> {
    let text = std::fs::read_to_string(path).map_err(|source| PresetError::Io { path: path.to_path_buf(), source })?;
    let is_xmp = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("xmp"));
    let params = if is_xmp {
        xmp_to_filter_params(&text)
    } else {
        let v: Value = serde_json::from_str(&text).map_err(|e| PresetError::Invalid { path: path.to_path_buf(), message: e.to_string() })?;
        // Bare parameters, or wrapped as {"params": {...}} like a recorded command.
        let v = v.get("params").cloned().unwrap_or(v);
        v.as_object()
            .cloned()
            .ok_or_else(|| PresetError::Invalid { path: path.to_path_buf(), message: "expected a JSON object of RAW Develop Filter parameters".into() })?
    };
    if params.is_empty() {
        return Err(PresetError::Invalid { path: path.to_path_buf(), message: "no develop settings found".into() });
    }
    let mut look = split(params);
    look.sources.push(path.display().to_string());
    Ok(look)
}

/// Splits filter parameters into planned-setting offsets and creative settings.
pub fn split(mut params: Map<String, Value>) -> PresetLook {
    let offsets = DevelopParams::from_filter_params(&params).clamped();
    for (name, ..) in RANGES {
        params.remove(*name);
    }
    // The orange band is a planned setting; the other bands stay creative.
    for key in ["hslHue", "hslSat", "hslLum"] {
        if let Some(Value::Array(band)) = params.get_mut(key) {
            if let Some(orange) = band.get_mut(crate::develop::ORANGE_BAND) {
                *orange = json!(0);
            }
            if band.iter().all(|x| x.as_f64() == Some(0.0)) {
                params.remove(key);
            }
        }
    }
    // Settings the filter takes from the document it runs on, never from a preset.
    params.remove("layer");
    params.remove("encodingGamma");
    PresetLook { offsets, creative: params, sources: Vec::new() }
}

/// The XMP develop settings this reader maps, as (XMP name, filter parameter).
const XMP_NUMBERS: &[(&str, &str)] = &[
    ("Exposure2012", "exposure"),
    ("Contrast2012", "contrast"),
    ("Highlights2012", "highlights"),
    ("Shadows2012", "shadows"),
    ("Whites2012", "whites"),
    ("Blacks2012", "blacks"),
    ("IncrementalTemperature", "temperature"),
    ("IncrementalTint", "tint"),
    ("Vibrance", "vibrance"),
    ("Saturation", "saturation"),
    ("Clarity2012", "clarity"),
    ("Dehaze", "dehaze"),
    ("Texture", "texture"),
    ("Sharpness", "sharpenAmount"),
    ("SharpenRadius", "sharpenRadius"),
    ("SharpenDetail", "sharpenDetail"),
    ("SharpenEdgeMasking", "sharpenMasking"),
    ("LuminanceSmoothing", "noiseLuminance"),
    ("ColorNoiseReduction", "noiseColor"),
    ("GrainAmount", "grainAmount"),
    ("GrainSize", "grainSize"),
    ("GrainFrequency", "grainRoughness"),
    ("PostCropVignetteAmount", "vignetteAmount"),
    ("PostCropVignetteMidpoint", "vignetteMidpoint"),
    ("PostCropVignetteRoundness", "vignetteRoundness"),
    ("PostCropVignetteFeather", "vignetteFeather"),
    ("ParametricHighlights", "curveHighlights"),
    ("ParametricLights", "curveLights"),
    ("ParametricDarks", "curveDarks"),
    ("ParametricShadows", "curveShadows"),
];

const XMP_BANDS: [&str; HSL_BANDS] = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"];

/// The value of `crs:<name>`, written as an attribute (`crs:Name="1.5"`) or an element
/// (`<crs:Name>1.5</crs:Name>`).
fn xmp_value<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let attr = format!("crs:{name}=\"");
    if let Some(i) = find_whole(text, &attr) {
        let rest = &text[i + attr.len()..];
        return rest.find('"').map(|end| &rest[..end]);
    }
    let open = format!("<crs:{name}>");
    let i = find_whole(text, &open)?;
    let rest = &text[i + open.len()..];
    rest.find('<').map(|end| rest[..end].trim())
}

/// The first `needle` not preceded by a name character (so `crs:Saturation` doesn't match inside
/// `crs:SaturationAdjustmentRed`, which ends differently anyway, and `crs:Exposure2012` doesn't
/// match `xcrs:Exposure2012`).
fn find_whole(text: &str, needle: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = text[from..].find(needle) {
        let at = from + i;
        let before = text[..at].chars().next_back();
        if !before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            return Some(at);
        }
        from = at + needle.len();
    }
    None
}

fn xmp_number(text: &str, name: &str) -> Option<f64> {
    xmp_value(text, name)?.trim().trim_start_matches('+').parse().ok()
}

/// The RAW Develop Filter parameters an XMP develop-settings document holds.
pub fn xmp_to_filter_params(text: &str) -> Map<String, Value> {
    let mut out = Map::new();
    for (xmp, param) in XMP_NUMBERS {
        if let Some(v) = xmp_number(text, xmp) {
            out.insert((*param).to_owned(), json!(v));
        }
    }
    for (prefix, key) in [("HueAdjustment", "hslHue"), ("SaturationAdjustment", "hslSat"), ("LuminanceAdjustment", "hslLum")] {
        let band: Vec<f64> = XMP_BANDS.iter().map(|b| xmp_number(text, &format!("{prefix}{b}")).unwrap_or(0.0)).collect();
        if band.iter().any(|v| *v != 0.0) {
            out.insert(key.to_owned(), json!(band));
        }
    }
    out
}

/// A colour lookup table kept inside the style file, so a style works on any machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LutData {
    /// The table's file name; its extension tells the engine the format.
    pub file_name: String,
    pub text: String,
}

impl LutData {
    /// The parameters for the engine's `image.adjustments.colorLookup` command.
    pub fn command_params(&self) -> Value {
        json!({"data": self.text, "fileName": self.file_name})
    }
}

/// Reads a colour lookup table: `.cube` (checked for its `LUT_3D_SIZE` or `LUT_1D_SIZE` line),
/// `.3dl` or `.look`. The engine parses the table when it applies it.
pub fn load_lut(path: &Path) -> Result<LutData, PresetError> {
    let invalid = |message: &str| PresetError::Invalid { path: path.to_path_buf(), message: message.to_owned() };
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if !matches!(ext.as_str(), "cube" | "3dl" | "look") {
        return Err(invalid("expected a .cube, .3dl or .look lookup table"));
    }
    let text = std::fs::read_to_string(path).map_err(|source| PresetError::Io { path: path.to_path_buf(), source })?;
    if ext == "cube" {
        let has_size = text.lines().any(|l| {
            let l = l.trim_start();
            l.starts_with("LUT_3D_SIZE") || l.starts_with("LUT_1D_SIZE")
        });
        if !has_size {
            return Err(invalid("not a .cube lookup table (no LUT_3D_SIZE or LUT_1D_SIZE line)"));
        }
    } else if text.trim().is_empty() {
        return Err(invalid("the lookup table is empty"));
    }
    let file_name = path.file_name().map_or_else(|| format!("look.{ext}"), |n| n.to_string_lossy().into_owned());
    Ok(LutData { file_name, text })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp_attributes_and_elements_are_both_read() {
        let xmp = r#"<rdf:Description crs:Exposure2012="+0.35" crs:Vibrance="12" crs:SaturationAdjustmentOrange="-8">
            <crs:Clarity2012>15</crs:Clarity2012></rdf:Description>"#;
        let p = xmp_to_filter_params(xmp);
        assert_eq!(p["exposure"], 0.35);
        assert_eq!(p["vibrance"], 12.0);
        assert_eq!(p["clarity"], 15.0);
        assert_eq!(p["hslSat"][1], -8.0);
    }

    #[test]
    fn a_longer_xmp_name_does_not_match_a_shorter_one() {
        let p = xmp_to_filter_params(r#"crs:SaturationAdjustmentRed="20""#);
        assert!(p.get("saturation").is_none());
        assert_eq!(p["hslSat"][0], 20.0);
    }

    #[test]
    fn a_preset_splits_into_offsets_and_creative_settings() {
        let params: Map<String, Value> = serde_json::from_value(json!({
            "exposure": 0.3, "grainAmount": 25, "hslSat": [5, -10, 0, 0, 0, 0, 0, 0], "layer": 4
        }))
        .unwrap();
        let look = split(params);
        assert!((look.offsets.exposure - 0.3).abs() < 1e-6);
        assert!((look.offsets.skin_saturation + 10.0).abs() < 1e-6);
        assert_eq!(look.creative["grainAmount"], 25);
        assert_eq!(look.creative["hslSat"][0], 5);
        assert_eq!(look.creative["hslSat"][1], 0, "the orange band is planned, not passed through");
        assert!(look.creative.get("exposure").is_none() && look.creative.get("layer").is_none());
    }

    #[test]
    fn a_json_preset_without_settings_is_refused() {
        let dir = std::env::temp_dir().join(format!("autoedit-preset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty.json");
        std::fs::write(&path, "{}").unwrap();
        assert!(load_preset(&path).is_err());
        let cube = dir.join("look.cube");
        std::fs::write(&cube, "TITLE \"x\"\n0 0 0\n").unwrap();
        assert!(load_lut(&cube).is_err());
        std::fs::write(&cube, "LUT_3D_SIZE 2\n0 0 0\n").unwrap();
        assert_eq!(load_lut(&cube).unwrap().file_name, "look.cube");
        assert!(load_lut(&dir.join("look.png")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
