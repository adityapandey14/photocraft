//! Image analysis: the measurements the style model learns from and aims at.
//!
//! Everything here works on a small 8-bit RGBA preview (a few hundred pixels on the long side), so a
//! 50-megapixel photo costs the same as a thumbnail. Values are display-referred (the preview's own
//! encoding), in 0..1 unless a field says otherwise.

use serde::{Deserialize, Serialize};

/// What kind of photo this looks like. A heuristic from colour and tone statistics, not a trained
/// classifier: it picks which of the learned per-scene corrections applies.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SceneKind {
    /// Visible skin covers a meaningful part of the frame.
    Portrait,
    /// Sky at the top of the frame, foliage or earth below.
    Landscape,
    /// A dark exposure: night, indoor available light.
    LowLight,
    /// A bright, airy exposure.
    HighKey,
    /// None of the above.
    #[default]
    General,
}

impl SceneKind {
    pub const ALL: [SceneKind; 5] = [SceneKind::Portrait, SceneKind::Landscape, SceneKind::LowLight, SceneKind::HighKey, SceneKind::General];

    pub fn label(self) -> &'static str {
        match self {
            SceneKind::Portrait => "portrait",
            SceneKind::Landscape => "landscape",
            SceneKind::LowLight => "low light",
            SceneKind::HighKey => "high key",
            SceneKind::General => "general",
        }
    }

    pub fn index(self) -> usize {
        match self {
            SceneKind::Portrait => 0,
            SceneKind::Landscape => 1,
            SceneKind::LowLight => 2,
            SceneKind::HighKey => 3,
            SceneKind::General => 4,
        }
    }
}

/// An 8-bit RGBA preview borrowed from the caller.
#[derive(Debug, Clone, Copy)]
pub struct Preview<'a> {
    pub width: usize,
    pub height: usize,
    /// `width * height * 4` bytes, row-major RGBA.
    pub rgba: &'a [u8],
}

impl<'a> Preview<'a> {
    /// `None` when the buffer is shorter than `width * height * 4` or the image is empty.
    pub fn new(width: usize, height: usize, rgba: &'a [u8]) -> Option<Self> {
        let need = width.checked_mul(height)?.checked_mul(4)?;
        (width > 0 && height > 0 && rgba.len() >= need).then_some(Self { width, height, rgba })
    }

    /// The opaque pixels as 0..1 RGB, with their row. Transparent pixels (alpha < 50%) are left out:
    /// they are not part of the photo.
    pub fn pixels(&self) -> Vec<([f32; 3], usize)> {
        let mut out = Vec::with_capacity(self.width * self.height);
        for (i, px) in self.rgba.as_chunks::<4>().0.iter().take(self.width * self.height).enumerate() {
            if px[3] >= 128 {
                out.push(([f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0], i / self.width));
            }
        }
        out
    }
}

/// The measurements of one photo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ImageStats {
    /// Mean luma.
    pub luma_mean: f32,
    /// Luma percentiles: deep shadows, median and bright highlights.
    pub luma_p02: f32,
    pub luma_p50: f32,
    pub luma_p98: f32,
    /// Standard deviation of luma: global contrast.
    pub contrast: f32,
    /// Mean chroma (max channel − min channel).
    pub saturation: f32,
    /// Mean red − blue over the midtones: positive is warm, negative cool.
    pub warmth: f32,
    /// Mean green − (red + blue) / 2 over the midtones: positive is green, negative magenta.
    pub tint: f32,
    /// Share of pixels that read as skin.
    pub skin_fraction: f32,
    /// Mean hue of the skin pixels in degrees (0 when there are none).
    pub skin_hue: f32,
    /// Mean chroma of the skin pixels.
    pub skin_saturation: f32,
    /// Mean luma of the skin pixels.
    pub skin_luma: f32,
    /// Mean absolute Laplacian of luma: how much fine detail and edge contrast there is.
    pub sharpness: f32,
    /// Estimated noise standard deviation (fast Laplacian-difference estimate).
    pub noise: f32,
    /// Share of pixels at or near white / black.
    pub clipped_highlights: f32,
    pub clipped_shadows: f32,
    pub scene: SceneKind,
}

/// Rec. 709 luma of display-encoded RGB.
pub fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Chroma: the spread between the largest and the smallest channel.
pub fn chroma(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// Hue in degrees, 0..360 (0 for a grey).
pub fn hue(c: [f32; 3]) -> f32 {
    let (max, min) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    let d = max - min;
    if d <= f32::EPSILON {
        return 0.0;
    }
    let h = if (max - c[0]).abs() <= f32::EPSILON {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if (max - c[1]).abs() <= f32::EPSILON {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    (h * 60.0).rem_euclid(360.0)
}

/// Whether a colour falls in the usual skin range of the YCbCr chroma plane. A deliberately broad
/// rule: it catches the skin of every complexion and also some wood, sand and warm walls, which is
/// why a photo counts as a portrait only above a share of the frame.
pub fn is_skin(c: [f32; 3]) -> bool {
    let (r, g, b) = (c[0] * 255.0, c[1] * 255.0, c[2] * 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    y > 40.0 && (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr)
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f32 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// Measures a preview. An image with no opaque pixels measures as all zeros, scene `General`.
pub fn analyze(preview: &Preview<'_>) -> ImageStats {
    let pixels = preview.pixels();
    if pixels.is_empty() {
        return ImageStats::default();
    }
    let n = pixels.len() as f32;
    let mut lumas: Vec<f32> = pixels.iter().map(|(c, _)| luma(*c)).collect();
    let luma_mean = lumas.iter().sum::<f32>() / n;
    let contrast = (lumas.iter().map(|l| (l - luma_mean).powi(2)).sum::<f32>() / n).sqrt();
    let saturation = pixels.iter().map(|(c, _)| chroma(*c)).sum::<f32>() / n;

    let (mut warm, mut green, mut mids) = (0.0f32, 0.0f32, 0usize);
    let (mut skin, mut skin_hue_x, mut skin_hue_y, mut skin_sat, mut skin_luma) = (0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut bright, mut dark) = (0usize, 0usize);
    // Sky-like pixels in the top third, foliage or earth below it.
    let (mut sky, mut top, mut ground, mut bottom) = (0usize, 0usize, 0usize, 0usize);
    for (c, row) in &pixels {
        let l = luma(*c);
        if (0.15..=0.85).contains(&l) {
            warm += c[0] - c[2];
            green += c[1] - (c[0] + c[2]) / 2.0;
            mids += 1;
        }
        if l >= 0.97 {
            bright += 1;
        }
        if l <= 0.03 {
            dark += 1;
        }
        if is_skin(*c) {
            skin += 1;
            let h = hue(*c).to_radians();
            skin_hue_x += h.cos();
            skin_hue_y += h.sin();
            skin_sat += chroma(*c);
            skin_luma += l;
        }
        let h = hue(*c);
        if *row < preview.height / 3 {
            top += 1;
            let blue_sky = (180.0..=260.0).contains(&h) && chroma(*c) > 0.08 && l > 0.35;
            let bright_overcast = l > 0.75 && chroma(*c) < 0.08;
            if blue_sky || bright_overcast {
                sky += 1;
            }
        } else if *row >= preview.height / 2 {
            bottom += 1;
            if (40.0..=170.0).contains(&h) && chroma(*c) > 0.06 {
                ground += 1;
            }
        }
    }
    lumas.sort_by(f32::total_cmp);
    let mids_n = mids.max(1) as f32;
    let skin_fraction = skin as f32 / n;
    let (skin_hue, skin_saturation, skin_luma) = if skin > 0 {
        let s = skin as f32;
        (skin_hue_y.atan2(skin_hue_x).to_degrees().rem_euclid(360.0), skin_sat / s, skin_luma / s)
    } else {
        (0.0, 0.0, 0.0)
    };
    let (sharpness, noise) = detail(preview);
    let mut stats = ImageStats {
        luma_mean,
        luma_p02: percentile(&lumas, 0.02),
        luma_p50: percentile(&lumas, 0.50),
        luma_p98: percentile(&lumas, 0.98),
        contrast,
        saturation,
        warmth: warm / mids_n,
        tint: green / mids_n,
        skin_fraction,
        skin_hue,
        skin_saturation,
        skin_luma,
        sharpness,
        noise,
        clipped_highlights: bright as f32 / n,
        clipped_shadows: dark as f32 / n,
        scene: SceneKind::General,
    };
    let sky_share = if top > 0 { sky as f32 / top as f32 } else { 0.0 };
    let ground_share = if bottom > 0 { ground as f32 / bottom as f32 } else { 0.0 };
    stats.scene = classify(&stats, sky_share, ground_share);
    stats
}

/// The scene heuristic, in priority order: exposure first (a dark portrait is edited as a dark
/// photo), then subject.
fn classify(s: &ImageStats, sky_share: f32, ground_share: f32) -> SceneKind {
    if s.luma_mean < 0.2 {
        SceneKind::LowLight
    } else if s.skin_fraction > 0.06 {
        SceneKind::Portrait
    } else if sky_share > 0.35 && ground_share > 0.2 {
        SceneKind::Landscape
    } else if s.luma_mean > 0.68 {
        SceneKind::HighKey
    } else {
        SceneKind::General
    }
}

/// Mean absolute Laplacian of luma (detail) and a noise estimate, over the opaque preview.
///
/// The noise estimate convolves luma with the difference of two Laplacians, which cancels on
/// smooth gradients and edges alike to first order and leaves mostly pixel-to-pixel noise; the
/// mean absolute response, scaled by √(π/2) / 6, estimates the noise standard deviation.
fn detail(p: &Preview<'_>) -> (f32, f32) {
    let (w, h) = (p.width, p.height);
    if w < 3 || h < 3 {
        return (0.0, 0.0);
    }
    let l: Vec<f32> =
        p.rgba.as_chunks::<4>().0.iter().take(w * h).map(|px| luma([f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0])).collect();
    let at = |x: usize, y: usize| l[y * w + x];
    let (mut lap_sum, mut noise_sum, mut count) = (0.0f64, 0.0f64, 0usize);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            if p.rgba[(y * w + x) * 4 + 3] < 128 {
                continue;
            }
            let c = at(x, y);
            let cross = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1);
            let diag = at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1);
            lap_sum += f64::from((cross - 4.0 * c).abs());
            // [1 -2 1; -2 4 -2; 1 -2 1]
            noise_sum += f64::from((4.0 * c - 2.0 * cross + diag).abs());
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let sharpness = (lap_sum / count as f64) as f32;
    let noise = ((std::f64::consts::FRAC_PI_2).sqrt() * noise_sum / (6.0 * count as f64)) as f32;
    (sharpness, noise)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = f(x, y);
                v.extend_from_slice(&[r, g, b, 255]);
            }
        }
        v
    }

    fn stats(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> ImageStats {
        let px = image(w, h, f);
        analyze(&Preview::new(w, h, &px).unwrap())
    }

    #[test]
    fn a_dark_frame_is_low_light_and_brighter_frames_measure_brighter() {
        let dark = stats(32, 32, |x, _| [20 + x as u8, 20, 20]);
        let mid = stats(32, 32, |x, _| [100 + x as u8, 100, 100]);
        assert_eq!(dark.scene, SceneKind::LowLight);
        assert!(mid.luma_mean > dark.luma_mean);
        assert!(mid.luma_p98 >= mid.luma_p50 && mid.luma_p50 >= mid.luma_p02);
    }

    #[test]
    fn a_warm_cast_reads_warmer_than_a_cool_one() {
        let warm = stats(16, 16, |_, _| [170, 120, 90]);
        let cool = stats(16, 16, |_, _| [90, 120, 170]);
        assert!(warm.warmth > 0.0 && cool.warmth < 0.0);
    }

    #[test]
    fn a_frame_full_of_skin_tones_is_a_portrait() {
        // A mid skin tone with a slightly darker band, over most of a mid-grey frame.
        let s = stats(40, 40, |x, _| if x < 30 { [205, 150, 120] } else { [120, 120, 120] });
        assert!(s.skin_fraction > 0.5);
        assert_eq!(s.scene, SceneKind::Portrait);
        assert!((10.0..50.0).contains(&s.skin_hue), "{}", s.skin_hue);
    }

    #[test]
    fn blue_sky_over_green_ground_is_a_landscape() {
        let s = stats(30, 30, |_, y| if y < 12 { [110, 160, 230] } else { [70, 130, 50] });
        assert_eq!(s.scene, SceneKind::Landscape);
    }

    #[test]
    fn noise_reads_higher_on_a_noisy_frame_than_on_a_smooth_gradient() {
        let smooth = stats(48, 48, |x, y| {
            let v = (60 + x + y) as u8;
            [v, v, v]
        });
        // Deterministic pseudo-random speckle.
        let noisy = stats(48, 48, |x, y| {
            let n = ((x * 7919 + y * 104_729) % 41) as u8;
            let v = 100 + n;
            [v, v, v]
        });
        assert!(noisy.noise > smooth.noise * 4.0, "{} vs {}", noisy.noise, smooth.noise);
    }

    #[test]
    fn transparent_pixels_are_not_measured() {
        let mut px = image(8, 8, |_, _| [250, 250, 250]);
        for chunk in px.as_chunks_mut::<4>().0 {
            chunk[3] = 0;
        }
        let s = analyze(&Preview::new(8, 8, &px).unwrap());
        assert_eq!(s.luma_mean, 0.0);
    }

    #[test]
    fn a_short_buffer_is_refused() {
        assert!(Preview::new(4, 4, &[0; 10]).is_none());
        assert!(Preview::new(0, 4, &[]).is_none());
    }
}
