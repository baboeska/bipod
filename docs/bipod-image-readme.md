# Bipod Image

`bipod-image.py` is a batch image sorter (sharing `modules/` with `bipod-live.py` and `bipod-video.py`). It scans supported image files, runs object detection, and routes each image to one or more category folders. It processes still images independently; it does not track objects across time.

Supported inference backends:

- **RTX** - NVIDIA TensorRT + RF-DETR
- **OpenVINO** - Intel CPU, GPU, NPU, or AUTO
- **RKNN** - Rockchip NPU + YOLO
- **Vulkan** - NCNN + Vulkan GPU (`--gpu-index`)

The program scans a directory of images, detects objects, and copies images into sorted category folders such as:

```text
person/
car/
bird/
person+car/
dog/
empty_or_unknown/
```

---

# Features

- Batch image sorting using AI object detection
- Automatic backend selection
- Support for RTX, OpenVINO, RKNN, and Vulkan
- Optional image tiling for improved small-object detection
- Class filtering and exclusions
- Forensic metadata support
- Corrupt and invalid image protection
- Detailed run summaries and failure logging
- Dry-run mode for testing without copying files

---

# Quick Start

Using settings from `config.yaml` (when present):

```bash
python bipod-image.py
```

Using a specific model:

```bash
python bipod-image.py \
    --model ./yolo26s_openvino_model
```

Using a specific backend:

```bash
python bipod-image.py \
    --backend ov \
    --model ./yolo26s_openvino_model
```

Preview sorting without copying files:

```bash
python bipod-image.py --dry-run
```

---

# Command Line Arguments

## Configuration

### `--config`

Specify a YAML configuration file.

```bash
python bipod-image.py \
    --config config.yaml
```

If omitted, Bipod searches for `config.yaml` first, then `bipod-live-config.yaml`, in the current directory and beside the script:

```text
config.yaml
bipod-live-config.yaml
```

---

## Model Selection

### `--model` / `-m`

Path to the model to use.

Examples:

```bash
python bipod-image.py \
    --model ./yolo26s_openvino_model
```

```bash
python bipod-image.py \
    --model ./rfdetr_trt_model/rfdetr-large_fp16.trt
```

```bash
python bipod-image.py \
    --model ./yolo26s-rk3568-int8.rknn
```

If omitted, Bipod will attempt to load:

```yaml
detection:
  model: "./model_path"
```

from the configuration file.

---

## Backend Selection

### `--backend` / `-b`

Available options:

```text
auto
rtx
ov
rknn
```

Example:

```bash
python bipod-image.py \
    --backend ov
```

When using:

```bash
--backend auto
```

Bipod will attempt to determine the correct backend from the selected model.

---

## Input & Output

### `--input` / `-i`

Directory containing images to process.

Default:

```text
~/Pictures
```

Example:

```bash
python bipod-image.py \
    --input ./photos
```

### `--output` / `-o`

Destination folder for sorted images.

Default:

```text
~/Pictures_Sorted
```

Example:

```bash
python bipod-image.py \
    --output ./sorted
```

---

# Detection Settings

## `--conf` / `-c`

Confidence threshold.

Higher values reduce false detections.

Example:

```bash
python bipod-image.py \
    --conf 0.50
```

Typical values:

| Value | Behaviour |
|---------|---------|
| 0.25 | Sensitive |
| 0.40 | Good default |
| 0.50 | Fewer false positives |
| 0.70 | High confidence only |

---

## `--mode`

Controls how images are processed.

Available modes:

```text
auto
resize
tile
both
hybrid
```

### auto

Uses tiling only when required.

Recommended for most users.

### resize

Runs a single inference pass.

Fastest option.

### tile

Splits images into overlapping tiles before inference.

Best for small or distant objects.

### both / hybrid

Runs a normal pass and falls back to tiling when appropriate.

---

## `--tile-size`

Tile dimensions in pixels.

Example:

```bash
python bipod-image.py \
    --tile-size 640
```

---

## `--tile-overlap`

Overlap between neighbouring tiles.

Example:

```bash
python bipod-image.py \
    --tile-overlap 100
```

---

## `--tile-threshold`

Image long-edge size that triggers tiling.

Example:

```bash
python bipod-image.py \
    --tile-threshold 1000
```

---

## OpenVINO Device Selection

### `--device`

OpenVINO device target.

Default:

```text
AUTO
```

Example:

```bash
python bipod-image.py \
    --backend ov \
    --device GPU
```

Common options:

```text
AUTO
CPU
GPU
NPU
```

---

## Dry Run

### `--dry-run`

Tests detection and sorting logic without copying files.

Example:

```bash
python bipod-image.py --dry-run
```

Useful when verifying:

- Model selection
- Class filtering
- Folder structure
- Detection thresholds

---

# Configuration File Support

`bipod-image.py` reads supported settings from `config.yaml` when present; `--config` can select another file.

Precedence depends on the setting. Explicit `--model`, `--conf`, `--device`, and tile arguments override matching configured values. `--backend` overrides the config unless its value is `auto`, which defers to a configured backend when present. Class filters and priority come from the config. A configured multi-category mode takes precedence over `--multi-mode`; without a configured value, the CLI option or its default is used.

---

## Model

```yaml
detection:
  model: "./yolo26s_openvino_model"
```

Used when `--model` is not specified.

---

## Confidence

```yaml
detection:
  confidence: 0.40
```

Used when `--conf` is not specified.

---

## Class Filtering

Only these classes will be sorted:

```yaml
classes:
  - person
  - car
  - bird
```

Example result:

```text
person/
car/
bird/
```

Images containing other objects will be ignored for classification.

---

## Class Exclusions

Exclude specific object types:

```yaml
exclude:
  - cat
```

Cats may still be detected internally but will not be used for sorting.

---

## Priority Ordering

Controls which class is preferred when using single-category sorting.

```yaml
sorting:
  priority:
    - person
    - car
    - dog
    - bird
```

Higher items have greater priority.

---

## Multi-Category Mode

Controls how images containing multiple objects are handled.

```yaml
sorting:
  multi_category_mode: combine
```

Available modes:

### combine

Creates combined folder names.

```text
person+car/
person+dog/
```

### copy_each

Copies the image into every matching category.

```text
person/
car/
bird/
```

### single

Uses the highest-priority detected class.

```text
person/
```

---

## Tile Settings

```yaml
detection:
  tile_size: 640
  tile_overlap: 100
  tile_threshold: 1000
```

Used when equivalent command-line arguments are not supplied.

---

## Timezone

```yaml
timezone: "Pacific/Auckland"
```

Used for:

- Failure logs
- Run summaries
- Forensic timestamps
- Sorted-image provenance records

---

## Forensics Support

When enabled, Bipod Image can embed provenance metadata into sorted images and generate manifests.

Example:

```yaml
forensics:
  enabled: true
  sort_enabled: true
  jpeg_metadata_enabled: true
  write_sidecar: true
```

When enabled, Bipod Image can:

- Generate SHA-256 hashes
- Embed provenance information into JPEGs
- Create forensic manifests
- Record sorting timestamps
- Store source file tracking information

---

# Output Files

The output directory may contain:

```text
Pictures_Sorted/
├── person/
├── car/
├── bird/
├── person+car/
├── empty_or_unknown/
├── failures.csv
├── sorted_ledger.csv
├── run_summary.txt
└── sorted_forensics_<timestamp>.json
```

The ledger and timestamped forensic manifest are produced when the corresponding forensic options are enabled. A dry run previews routing and writes no sorted files, ledger, or manifest.

## `failures.csv`

Records:

- Corrupt images
- Unsupported files
- Inference failures
- Copy failures

## run_summary.txt

Contains:

- Backend used
- Model used
- Detection settings
- Image statistics
- Sorted image counts
- Failure statistics

## `sorted_forensics_<timestamp>.json`

Generated when forensic manifest output is enabled.

Contains provenance and SHA-256 information for sorted images.

---

# Notes

- Command-line arguments override configuration file settings.
- `--backend auto` is recommended for most users.
- `--mode auto` is recommended for most users.
- `--dry-run` is strongly recommended before processing large image collections.
- Images with no qualifying detections are placed in `empty_or_unknown`.
- Corrupt, malformed, and decompression-bomb images are automatically rejected and logged.
