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

**Activation:** Press `Ctrl+B` (Windows/Linux) or `Cmd+B` (macOS).

**Supported Modes:**
- **Text Prompting:** Enter text prompts before starting batch processing to apply them across all images
- **Prompt-Free:** Leave text field empty to use configured class vocabulary for all images

> **Note:** Visual prompting is not available in batch mode due to its interactive nature.

For multiple video clips in one directory, use continuous numeric frame names
with a distinct prefix for each clip, or place each clip in a separate
directory. Filenames without numeric indices are treated as one continuous
sequence in the current list order.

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

## YOLOE + SAM 2 Video Annotation

The optional `YOLOE-11-S + SAM 2 Video (Tiny)` model combines periodic
open-vocabulary discovery with mask propagation and persistent identities:

```text
YOLOE keyframe detection
→ association with active tracks
→ SAM 2 prompt registration or refresh
→ mask propagation between detector keyframes
→ temporal quality checks
→ review queue and editable annotations
```

The scheduler owns each integer identity. The same value is written to
`Shape.group_id`, passed to SAM 2 as the object ID, and retained by MOT or MOTS
export.

### Workflow

1. Open a video or an ordered frame directory.
2. Select `YOLOE-11-S + SAM 2 Video (Tiny)`.
3. Enter one or more period-separated classes, for example
   `person.vehicle.traffic light`.
4. Process the current frame, then run batch processing over consecutive
   frames.
5. Review low-confidence, drifting, or broken tracks in the generated review
   queue.
6. Correct masks, labels, and `group_id` values with the existing annotation
   tools before export.

The model resets its temporal state when the prompt, frame directory, or frame
order changes. Existing frame-independent YOLOE configurations remain
unchanged.

### Occlusion Safeguards and Identity Recovery

The video scheduler applies two bounded rule sets to labels listed in
`propagation_guard_labels`:

- A propagated mask is rejected before it updates track geometry when its area
  or center movement exceeds the detector-confirmed bounds. The same frame
  triggers YOLOE redetection. A compatible detection refreshes SAM 2 memory
  with the existing `group_id`.
- A track that remains missing beyond `max_lost_frames` enters a retired-track
  pool. A later detection can recover the old `group_id` when its label, motion
  distance, area ratio, and elapsed time pass the configured gates. Retired
  identities expire after `retired_track_ttl` frames.

Occluder-overlap checks are available for guarded masks contained inside a
person or another configured occluder. The default overlap threshold is `1.0`,
which leaves this optional signal disabled until it is tuned for the target
video domain.

These rules keep detector-confirmed geometry separate from rejected SAM 2
observations. An occluded object may have no visible annotation on intermediate
frames while its identity remains eligible for recovery.

### Reproducible CLI Run

Use the included script to extract a consecutive clip, run the composite
model, save editable X-AnyLabeling JSON files, and summarize identity events:

```bash
python examples/grounding/yoloe/run_yoloe_sam2_video.py \
  --video /path/to/input.mp4 \
  --output /path/to/output-run \
  --yoloe-model /path/to/yoloe-11s-seg.pt \
  --yoloe-pf-model /path/to/yoloe-11s-seg-pf.pt \
  --embedding-model /path/to/mobileclip_blt.pt \
  --sam2-model /path/to/sam2_hiera_tiny.pt \
  --prompt 'person.ball' \
  --redetect-interval 15 \
  --conf 0.25 \
  --max-frames 300
```

The CLI uses a `640 × 640` YOLOE input and confidence `0.25` by default. Both
values can be changed explicitly with `--input-size` and `--conf`. Repeat
`--class-conf-threshold 'LABEL=CONFIDENCE'` to apply class-specific YOLOE
thresholds. SAM 2 still receives the original extracted frame.

The output contains:

```text
frames/                              extracted sequential frames
labels/frame_XXXXXX.json             editable X-AnyLabeling annotations
labels/xanylabeling_review_queue.json
summary.json                         sources, events, tracks, gaps, and speed
```

`summary.json` includes the global and class-specific confidence thresholds,
the exact `occlusion_recovery_config`, `source_counts`, and `event_counts`. A
same-frame drift repair contributes
`yoloe_reinitialized_sam2` to `source_counts`. Recovery from the retired pool
contributes `yoloe_reactivated_sam2`. Rejected propagation and track-break
signals are counted by event type and are also available with per-frame
metrics in the saved annotation metadata.

### Occlusion Evaluation Protocol

Prepare a consecutive clip with manually confirmed occlusion intervals. For
each event, record the guarded object's `group_id` on the last reliable frame
before occlusion and on the first reliable frame after reappearance. Count the
event as an identity recovery when both values match.

Store one video's reviewed events in one JSONL file. The loader also accepts
pretty-printed JSON objects separated by whitespace. One evaluation call may
load multiple files for the same video. It rejects event sets containing more
than one `video_id` because the prediction and truth paths each identify one
video:

```json
{
  "event_id": "demo_occ_0001",
  "video_id": "demo",
  "last_visible_frame": 120,
  "first_missing_frame": 121,
  "reappear_frame": 130,
  "same_ball": true,
  "disappear_reason": "person_occlusion",
  "review_status": "confirmed",
  "reappear_bbox_index": 0
}
```

`reappear_bbox_index` is optional. When present, it is the zero-based index of
the target among `ball_class_id` boxes in that frame's YOLO detection file.
`last_visible_bbox_index` provides the same optional disambiguation for the
pre-occlusion frame. Existing event files sometimes store a global annotation
index under `reappear_bbox_index`. Values outside the current frame's ball-box
range remain in the result, use all target boxes as a max-IoU fallback, and are
reported as `max_iou_fallback_out_of_range`. This makes the ambiguity visible
instead of treating a global index as a frame-local index.

Run the evaluator after generating prediction JSON files:

```bash
python examples/grounding/yoloe/evaluate_occlusion_events.py \
  --events /path/to/demo.jsonl \
  --predictions /path/to/output-run/labels \
  --ground-truth /path/to/yolo-labels \
  --retired-track-ttl 150 \
  --max-lost-frames 10 \
  --output /path/to/output-run/occlusion_metrics.json
```

Use the scheduler values from the run. The evaluator measures the retired
track age after `max_lost_frames`, matching the scheduler's retirement frame.

Ground-truth files must use five-column YOLO detection rows:
`class_id center_x center_y width height`. The evaluator rejects segmentation
polygon rows because their leading coordinates cannot be interpreted safely as
a detection box.

Report these measurements together:

- eligible occlusion events;
- recovered original IDs and identity-recovery rate;
- newly allocated IDs after reappearance;
- rejected-propagation and detector-refresh counts;
- longest missing span inside each recovered track;
- processing FPS and the exact B/C thresholds used for the run.

The aggregate metrics also count `explicit_index`,
`max_iou_fallback_missing_index`, `max_iou_fallback_out_of_range`, and
`no_ground_truth` target-selection outcomes. Report the fallback counts next to
identity recovery so multi-ball ambiguity remains visible.

Inspect the frame JSON files and review queue for every failed event. The
aggregate source and event counters confirm that recovery paths executed, but
they do not identify a correct recovery without the manually confirmed
before-and-after identity comparison.

### Experimental Temporal Basketball Workflow

The temporal basketball branch is an optional experiment layered on the
YOLOE, SAM 2, and B/C identity-recovery pipeline. The built-in generic
`YOLOE-11-S + SAM 2 Video (Tiny)` configuration remains at a `640 × 640` YOLOE
input and confidence `0.25`.

Use
`yoloe_11s_sam2_tiny_video_temporal_experimental.yaml` for the basketball
experiment. It uses a `1280 × 1280` YOLOE input, confidence `0.10`, and
class-specific thresholds. Its temporal branch remains disabled until a
trained checkpoint path is supplied. This separate configuration keeps the
generic GUI behavior unchanged.

For GUI testing, copy the experimental YAML outside the source tree, set
`temporal_ball_enabled: true`, set `temporal_ball_model_path` to `best.pt`, and
load the copy through `AI → Load Custom Model`. Keeping the checked-in path
empty prevents a local checkpoint path from leaking into a commit.

The two input sizes serve different models:

- YOLOE receives the full frame resized with letterboxing to `1280 × 1280` in
  the experimental run.
- The temporal model decodes five causal frames at its checkpoint's training
  size, `224 × 224` by default.
- SAM 2 receives the extracted frame at its original resolution.

Copy `temporal_ball_manifest.example.json` and replace its relative paths.
Assign complete videos to `train` or `validation`. The trainer rejects a video
path used in both splits and rejects duplicate sequence IDs. Adjacent windows
from one video therefore stay on one side of evaluation.

The manifest's `ball_class_id` is the class ID stored in each five-column YOLO
label file on disk. It stays independent of the text-prompt order used during
runtime inference. For example, keep `ball_class_id: 0` when basketball rows
begin with `0`, even when a runtime prompt assigns basketball class ID `1`.

The temporal target loader applies these supervision rules:

- one unambiguous basketball box supervises a visible frame;
- a manually confirmed JSONL interval supervises `person_occlusion` or
  `out_of_frame`;
- a missing label without a reviewed event is ignored;
- a frame containing multiple basketball boxes is ignored by the current
  temporal trainer. Endpoint box indices remain available to the occlusion
  evaluator and are not interpreted as temporal-training selections.

Ignored target frames can still provide visual context to a neighboring
causal window. They do not contribute heatmap, box, visibility, or evaluation
losses.

Train a small model after preparing at least one whole training video and one
whole validation video:

```bash
python examples/grounding/yoloe/train_temporal_ball.py \
  --manifest /path/to/temporal_ball_manifest.json \
  --output /path/to/temporal-small \
  --scale small \
  --window-size 5 \
  --image-size 224 \
  --epochs 10 \
  --batch-size 16 \
  --device cuda \
  --seed 7
```

The best validation epoch is saved as `best.pt`. This checkpoint is an
inference artifact. It contains the architecture config, model `state_dict`,
parameter count, and experiment metadata such as scale, seed, and best epoch.
The metadata also records the manifest SHA-256, Git revision when available,
and the training hyperparameters used for that run.
It does not contain optimizer state, gradient scaler state, random-number
state, or the complete training history, so training cannot resume from it.
`summary.json` retains the epoch history and marks the checkpoint as
`inference_only`.

Run the trained checkpoint through the full 1280 YOLOE video pipeline:

`--temporal-ball-class-id` is the zero-based position of
`--temporal-ball-label` in the runtime `--prompt`. Dot and comma separators
produce the same order. The CLI validates this mapping before loading models
when `--temporal-ball-model` is supplied. Current prompt mappings include:

| Runtime prompt | Temporal label | Runtime class ID |
|---|---|---:|
| `person.basketball.basketball hoop` | `basketball` | `1` |
| `basketball.person.basketball hoop` | `basketball` | `0` |
| `sports ball.person.basketball hoop` | `sports ball` | `0` |

```bash
python examples/grounding/yoloe/run_yoloe_sam2_video.py \
  --video /path/to/010.mp4 \
  --output /path/to/010-temporal-run \
  --yoloe-model /path/to/yoloe-11s-seg.pt \
  --yoloe-pf-model /path/to/yoloe-11s-seg-pf.pt \
  --embedding-model /path/to/mobileclip_blt.pt \
  --sam2-model /path/to/sam2_hiera_tiny.pt \
  --prompt 'person.basketball.basketball hoop' \
  --input-size 1280 \
  --conf 0.10 \
  --class-conf-threshold person=0.25 \
  --class-conf-threshold basketball=0.10 \
  --class-conf-threshold 'basketball hoop=0.20' \
  --temporal-ball-model /path/to/temporal-small/best.pt \
  --temporal-ball-conf 0.25 \
  --temporal-ball-label basketball \
  --temporal-ball-class-id 1 \
  --max-frames 300
```

Then evaluate the manually reviewed disappearance and reappearance events:

```bash
python examples/grounding/yoloe/evaluate_occlusion_events.py \
  --events /path/to/010.jsonl \
  --predictions /path/to/010-temporal-run/labels \
  --ground-truth /path/to/010/labels \
  --retired-track-ttl 150 \
  --max-lost-frames 10 \
  --output /path/to/010-temporal-run/occlusion_metrics.json
```

Run the finite-capacity and optimization-budget grid with repeated seeds:

```bash
python examples/grounding/yoloe/run_temporal_ball_scaling.py \
  --manifest /path/to/temporal_ball_manifest.json \
  --output /path/to/temporal-scaling \
  --scales tiny small base \
  --optimization-budgets 500 1000 2000 \
  --seeds 7 17 29 \
  --epochs 10 \
  --device cuda
```

An optimization budget is the number of samples drawn with replacement per
epoch. Increasing it also increases gradient updates. The output reports every
seed and mean with population standard deviation for each scale and budget.
These measurements form a finite-data capacity study tied to this dataset,
split, objective, and training budget. A plateau or reversal does not establish
a universal scaling law. The validation split currently selects the best epoch
and compares the grid, so the output is exploratory. Reserve an additional
untouched test set before reporting a final model comparison.

The experimental model uses a shared CNN and a Transformer over global
per-frame tokens. The spatial heatmap still comes from the selected frame's CNN
feature map, and the box head has limited explicit spatial information. This
implementation validates the data, training, checkpoint, streaming inference,
and scheduler integration path. Strong high-speed localization gains require a
larger and cleaner dataset or a later spatiotemporal-token design.

Temporal candidates also depend on the labeled basketball identity. YOLOE
recall, motion blur, a ball occupying only a few input pixels, and ambiguous
static basketball objects remain detector limits. Report visible-frame recall,
false positives, occlusion ID recovery, parameter count, and every supervision
filter count together with qualitative results.
