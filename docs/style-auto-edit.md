# Style Auto Edit

`photocraft-cli autoedit` learns an editing style and applies it to folders of photos. The engine is the `photocraft-autoedit` crate (no dependency on the rest of PhotoCraft); the CLI command connects it to the headless editor.

## Parts

| Part | Where | What it does |
| --- | --- | --- |
| Image analysis | `crates/autoedit/src/analysis.rs` | Measures a downscaled preview: brightness percentiles, contrast, saturation, warmth and tint, skin share and skin tone, sharpness, noise, clipping, and a scene type (portrait, landscape, low light, high key, general). |
| Style learning | `crates/autoedit/src/model.rs` | Fits how each measurement changed between before and after photos, as a weighted ridge regression on the before photo's measurements, plus a small correction per scene type. Reference photos add a target look per scene. Detail habits (sharpening, noise reduction) are learned from how sharpness and noise changed. |
| Presets and lookup tables | `crates/autoedit/src/preset.rs` | Reads RAW Develop settings from XMP or JSON and checks `.cube`, `.3dl` and `.look` files. Tone and skin settings become offsets on the learned edit; the rest (curves, grading, grain, and so on) is applied as given. |
| Edit planning | `crates/autoedit/src/plan.rs` | Turns "this photo should end up looking like X" into RAW Develop Filter settings, by searching against a fast approximation of the filter. After the real filter runs, the result is measured again and corrected up to twice. |
| Job manager | `crates/autoedit/src/queue.rs` | A queue saved as JSON in the output folder. Each photo is pending, in progress, done or failed; a photo is recognized by path, size and modification time, so a changed photo is edited again and a finished one is skipped. Failed photos are retried (`--retries`). |
| Export | `crates/autoedit/src/export.rs`, `apps/photocraft-cli/src/autoedit.rs` | Writes to a separate folder that keeps the input's subfolders, never over an original, and refuses an output folder that is, or contains, the input. |

## Commands

```sh
photocraft-cli autoedit learn  --before DIR --after DIR [--references DIR] [--preset FILE]... [--lut FILE] --out style.json
photocraft-cli autoedit run    --style style.json --in DIR --out DIR [--recursive] [--strength 0..1.5] [--jobs N] [--watch SECONDS] [--no-refine] [--retries N] [export options]
photocraft-cli autoedit status --out DIR [--json]
```

`run` takes the same export options as `batch` (`--format`, `--quality` and the others). Only one run can use an output folder at a time. A model with fewer than 10 examples is a rough average; 20 or more pairs let it adapt to each photo.

## Limits

- The model is statistical, not a neural network, and the scene type is a simple rule on color and brightness, not object recognition.
- Clarity, dehaze and texture are not learned; they come only from a preset.
- Camera and lens details (EXIF) are not used yet.
- Style Auto Edit is a CLI command. There is no panel in the desktop app and no MCP method for it yet.
