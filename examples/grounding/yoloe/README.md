# YOLOE: Universal Object Detection in X-AnyLabeling

## Overview

YOLOE (You Only Look Once, Extended) brings state-of-the-art "anything" detection capabilities to X-AnyLabeling. Based on the research paper [YOLOE](https://arxiv.org/abs/2503.07465), this model enables real-time detection and segmentation of any object you can describe or indicate visually, eliminating traditional category constraints.

<img src=".data/visualization.png" width="100%" />

## Installation

### Prerequisites

Create a dedicated conda environment for YOLOE:

```bash
conda create -n yoloe python=3.10 -y
conda activate yoloe
```

### YOLOE Setup

Clone and install the YOLOE repository:

```bash
git clone https://github.com/THU-MIG/yoloe.git
cd yoloe
pip install -r requirements.txt
```

> **Note:** For complete YOLOE documentation, visit the [official repository](https://github.com/THU-MIG/yoloe/tree/main).

### X-AnyLabeling Integration

Install X-AnyLabeling in the same environment:

```bash
cd ..
git clone https://github.com/CVHub520/X-AnyLabeling.git
cd X-AnyLabeling
pip install -r requirements.txt
```

> **Note:** See our installation guide ([English](../../../docs/en/get_started.md) | [Chinese](../../../docs/zh_cn/get_started.md)) for detailed instructions.

Launch the application:

```bash
python anylabeling/app.py
```

## Detection Modes

https://github.com/user-attachments/assets/52cbdb5d-cc60-4be5-826f-903ea4330ca8

YOLOE supports three distinct detection modes, each optimized for different use cases:

### Text Prompting

Specify target objects using natural language descriptions.

**Usage:**
1. Enter object names in the text field (e.g., `person`, `car`, `bicycle`)
2. Separate multiple classes with periods or commas: `person.car.bicycle` or `dog,cat,tree`
3. Click **Send** to initiate detection

This mode leverages YOLOE's text understanding capabilities to identify objects based on semantic descriptions.

### Visual Prompting

Guide detection by marking examples directly on the image.

**Usage:**
1. Click **+Rect** to activate drawing mode
2. Draw bounding boxes around target objects or regions of interest
3. Add multiple prompts for different object instances
4. Click **Send** to process visual cues or use **Clear** to remove all visual prompts

Visual prompts help YOLOE understand object characteristics through spatial context and appearance.

### Prompt-Free Detection

Detect objects from a predefined class vocabulary without explicit prompting.

**Activation:** Click **Send** with no text input and no visual prompts.

**Class Configuration:** Customize the detection vocabulary in your YOLOE configuration file (e.g., `yoloe_v8l.yaml`):

**Option 1: List Format**
```yaml
type: yoloe
...
classes:
  - person
  - vehicle
  - animal
  - furniture
```

**Option 2: Dictionary Format**
```yaml
type: yoloe
...
classes:
  0: person
  1: vehicle
  2: animal
  3: furniture
```

**Option 3: External File**
```yaml
type: yoloe
...
classes: /path/to/classes.txt
```

Where `classes.txt` contains one class per line:
```text
person
vehicle
animal
furniture
```

**Default Behavior:** When no `classes` field is specified, X-AnyLabeling uses a comprehensive vocabulary from [here](../../../anylabeling/services/auto_labeling/configs/ram/ram_tag_list.txt).

## Batch Processing

Process multiple images efficiently using consistent detection parameters.

**Activation:** Press `Ctrl+M` (Windows/Linux) or `Cmd+M` (macOS)

**Supported Modes:**
- **Text Prompting:** Enter text prompts before starting batch processing to apply them across all images
- **Prompt-Free:** Leave text field empty to use configured class vocabulary for all images

> **Note:** Visual prompting is not available in batch mode due to its interactive nature.

## Open-Vocabulary Video Tracking

Load the built-in `YOLOE-11-S-TrackTrack` configuration to assign a stable
`group_id` to each detected instance across consecutive video frames. The
`group_id` is the object's `track_id` and is preserved by MOT and MOTS export.

The tracking configuration supports text prompting and prompt-free detection:

1. Load a video or an ordered directory of video frames.
2. Select `YOLOE-11-S-TrackTrack` from the model list.
3. Enter one or more object names, or leave the text field empty to use the
   configured vocabulary.
4. Run the current frame and verify the detections.
5. Press `Ctrl+M` on Windows/Linux or `Cmd+M` on macOS to process the remaining
   frames.
6. Use the Group ID Manager (`Alt+G`) to review or correct object identities.

Run `Reset Tracker` before starting a different video. Changing the text prompt
automatically resets the tracker because numeric class IDs belong to the active
prompt vocabulary.

Tracking can recover brief missed detections within `track_buffer`. Long
occlusions, visually similar instances, abrupt camera cuts, and fast small
objects can still cause identity switches. Review these cases before exporting
training data.

## YOLOE + SAM 2 Identity-Consistent Video Annotation

The `YOLOE-11-S + SAM 2 Video (Tiny)` model combines periodic
open-vocabulary discovery with mask propagation:

```text
YOLOE keyframe detection
→ one-to-one association with active tracks
→ current-frame SAM 2 reseeding for new or drifted targets
→ SAM 2 propagation between keyframes
→ temporal quality checks
→ human-review queue
```

The scheduler owns the persistent integer identity. The same value is written
to `Shape.group_id`, passed to SAM 2 as its object ID, and exported as the MOT
or MOTS track ID.

### SAM 2 Camera Dependency

X-AnyLabeling's incremental frame API uses the Camera Predictor branch linked
by the existing SAM 2 video configurations. Pin the dependency for a
reproducible environment:

```bash
git clone https://github.com/CVHub520/segment-anything-2.git sam2-xany
cd sam2-xany
git checkout 9238368a6db458f2e693bd10919f9827a09240cf
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e .
```

`SAM2_BUILD_CUDA=0` disables the optional connected-components extension.
YOLOE and SAM 2 model inference still run on CUDA. The composite model detects
the missing extension and disables hole-filling postprocessing automatically.

Download the matching SAM 2 Tiny checkpoint:

```bash
mkdir -p ~/models/sam2
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt \
  -o ~/models/sam2/sam2_hiera_tiny.pt
```

### X-AnyLabeling Workflow

1. Convert a video to an ordered frame directory or open a video through the
   existing X-AnyLabeling video import flow.
2. Select `YOLOE-11-S + SAM 2 Video (Tiny)`.
3. Enter period-separated classes such as
   `basketball.person.basketball hoop`.
4. Run batch processing over the ordered frames.
5. Review shapes whose `needs_review` field is true and inspect
   `xanylabeling_review_queue.json` for merged abnormal frame ranges.
6. Correct masks, labels, and `group_id` values with the existing canvas,
   Label Manager, and Group ID Manager.
7. Export MOT or MOTS when cross-frame identity is required. Export YOLO or
   COCO after review for closed-set detector training.

The model resets temporal state when the prompt, frame directory, or frame
order changes. Failed model calls leave existing annotation JSON files intact.
Each recursively scanned frame directory starts its own zero-based sequence.

### Quality-Control Signals

The review queue records:

- class jitter on a persistent identity;
- detector-to-SAM mask and bounding-box disagreement;
- mask drift, center jumps, and abrupt area changes;
- track breaks beyond `max_lost_frames`;
- duplicate tracks whose SAM masks converge on the same visible object;
- retired tracks followed by newly allocated identities.

Each frame JSON stores its keyframe flag, relative frame index, review reasons,
and per-shape source. The queue sidecar stores merged frame ranges, affected
track IDs, metrics, severity, and review status.

### Reproducible CLI Test

Use the included script to extract a consecutive clip, run the real composite
model, save X-AnyLabeling JSON files, and calculate track continuity:

```bash
python examples/grounding/yoloe/run_yoloe_sam2_video.py \
  --video /path/to/input.mp4 \
  --output /path/to/output-run \
  --yoloe-model ~/models/yoloe/yoloe-11s-seg.pt \
  --yoloe-pf-model ~/models/yoloe/yoloe-11s-seg-pf.pt \
  --embedding-model ~/models/yoloe/mobileclip_blt.pt \
  --sam2-model ~/models/sam2/sam2_hiera_tiny.pt \
  --prompt 'basketball.person.basketball hoop' \
  --redetect-interval 15 \
  --conf 0.10 \
  --max-frames 300
```

The output contains:

```text
frames/                              extracted sequential frames
labels/frame_XXXXXX.json             editable X-AnyLabeling annotations
labels/xanylabeling_review_queue.json
summary.json                         first/last frame, gaps, speed, review count
```

Render a compact video that overlays labels and persistent group IDs:

```bash
python examples/grounding/yoloe/render_video_annotation_preview.py \
  --run-dir /path/to/output-run \
  --fps 30
```

The default class-specific confidence policy keeps `basketball` at the global
threshold while applying stricter thresholds to `person` and
`basketball hoop`. This retains small moving balls and reduces low-confidence
person false positives.

### Basketball Resolution Benchmark

Compare full-frame 640, full-frame 1280, and overlapping 960-pixel tiles on
ground-truth YOLO labels. Class `0` is treated as the moving basketball. The
benchmark selects frames by ground-truth center speed and reports small-object
recall, false positives, consecutive misses, throughput, and a confidence
threshold sweep:

```bash
python examples/grounding/yoloe/benchmark_ball_resolution.py \
  --video /path/to/010.mp4 \
  --labels /path/to/labels/train \
  --output /path/to/ball-resolution-benchmark \
  --yoloe-model ~/models/yoloe/yoloe-11s-seg.pt \
  --yoloe-pf-model ~/models/yoloe/yoloe-11s-seg-pf.pt \
  --embedding-model ~/models/yoloe/mobileclip_blt.pt \
  --conf 0.05 \
  --min-speed 30 \
  --max-speed 100
```

The tiled mode uses 960-pixel tiles with 20 percent overlap by default and
maps all detections back to source-video coordinates before NMS.

### Temporal Basketball Experimental Branch

The optional temporal branch provides a complete small-scale training and
inference path for fast basketballs:

```text
five causal RGB frames
→ shared convolutional backbone
→ Transformer encoder
→ current-frame heatmap, normalized box, and visibility state
→ supplemental detection in the existing ID and SAM 2 scheduler
```

Visibility has three supervised states: `visible`, `person_occlusion`, and
`out_of_frame`. Reviewed JSONL events provide the latter two states and take
priority over YOLO boxes inside their confirmed missing-frame intervals.

Copy `temporal_ball_manifest.example.json` and assign whole videos to either
`train` or `validation`. Do not randomly split adjacent windows from one
video, because that leaks nearly identical frames into validation.

Train one model scale:

```bash
python examples/grounding/yoloe/train_temporal_ball.py \
  --manifest /path/to/temporal_manifest.json \
  --output /path/to/temporal-small \
  --scale small \
  --window-size 5 \
  --image-size 224 \
  --epochs 10 \
  --device cuda
```

Run a controlled parameter and effective-data grid:

```bash
python examples/grounding/yoloe/run_temporal_ball_scaling.py \
  --manifest /path/to/temporal_manifest.json \
  --output /path/to/scaling-runs \
  --scales tiny small base \
  --sample-budgets 500 1000 2000 \
  --epochs 10
```

Every summary records trainable parameters, decoded training and validation
frames, effective samples per epoch, loss, visibility accuracy, visible-ball
center recall, and center error. This is a finite-data capacity experiment.
A plateau at larger scales supports a data or optimization limit within this
dataset and training setup. It does not establish a universal scaling law.

Enable a trained checkpoint in the existing CLI without changing YOLOE's
redetection interval:

```bash
python examples/grounding/yoloe/run_yoloe_sam2_video.py \
  [existing model and video arguments] \
  --temporal-ball-model /path/to/best.pt \
  --temporal-ball-conf 0.25
```

The built-in YAML keeps `temporal_ball_enabled: false`. Existing GUI behavior
remains unchanged until a checkpoint path is supplied and the option is
explicitly enabled.
