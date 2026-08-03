"""Lightweight temporal basketball detection for video annotation."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .occlusion_evaluation import OcclusionEvent, load_occlusion_events
from .video_tracking import VideoDetection


VISIBILITY_VISIBLE = 0
VISIBILITY_OCCLUDED = 1
VISIBILITY_OUT_OF_FRAME = 2
VISIBILITY_UNKNOWN = -1


@dataclass(frozen=True, slots=True)
class TemporalBallConfig:
    """Architecture and input configuration for a temporal ball model.

    Attributes:
        window_size (int): Number of consecutive frames per sample.
        image_size (int): Square network input resolution.
        base_channels (int): Width of the shared convolutional backbone.
        embedding_dim (int): Transformer token dimension.
        num_heads (int): Attention heads per encoder layer.
        num_layers (int): Transformer encoder depth.
        dropout (float): Transformer dropout probability.
    """

    window_size: int = 5
    image_size: int = 224
    base_channels: int = 16
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1

    def __post_init__(self) -> None:
        """Validate shape and attention constraints."""
        if self.window_size < 2:
            raise ValueError("window_size must be at least 2")
        if self.image_size < 32 or self.image_size % 4:
            raise ValueError(
                "image_size must be at least 32 and divisible by 4"
            )
        if self.base_channels < 4:
            raise ValueError("base_channels must be at least 4")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")


MODEL_SCALES: dict[str, dict[str, int]] = {
    "tiny": {"base_channels": 8, "embedding_dim": 32, "num_layers": 1},
    "small": {"base_channels": 16, "embedding_dim": 64, "num_layers": 2},
    "base": {"base_channels": 24, "embedding_dim": 96, "num_layers": 4},
}


def config_for_scale(
    scale: str,
    window_size: int = 5,
    image_size: int = 224,
) -> TemporalBallConfig:
    """Build one controlled parameter-scaling configuration.

    Args:
        scale (str): One of ``tiny``, ``small``, or ``base``.
        window_size (int): Consecutive input frames.
        image_size (int): Square input resolution.

    Returns:
        TemporalBallConfig: Configuration for the requested scale.

    Raises:
        ValueError: If the scale name is unknown.
    """
    if scale not in MODEL_SCALES:
        raise ValueError(f"unknown model scale: {scale}")
    return TemporalBallConfig(
        window_size=window_size,
        image_size=image_size,
        **MODEL_SCALES[scale],
    )


class TemporalBallTransformer(nn.Module):
    """Shared CNN plus Transformer encoder for ball and visibility outputs."""

    def __init__(self, config: TemporalBallConfig) -> None:
        """Construct the temporal network.

        Args:
            config (TemporalBallConfig): Architecture configuration.
        """
        super().__init__()
        self.config = config
        channels = config.base_channels
        feature_channels = channels * 4
        self.backbone = nn.Sequential(
            self._conv_block(3, channels, stride=2),
            self._conv_block(channels, channels * 2, stride=2),
            self._conv_block(channels * 2, feature_channels, stride=1),
        )
        self.token_projection = nn.Linear(
            feature_channels, config.embedding_dim
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.window_size, config.embedding_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_dim,
            nhead=config.num_heads,
            dim_feedforward=config.embedding_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.num_layers,
            enable_nested_tensor=False,
        )
        self.temporal_to_spatial = nn.Linear(
            config.embedding_dim, feature_channels
        )
        self.heatmap_head = nn.Sequential(
            self._conv_block(feature_channels, channels * 2),
            nn.Conv2d(channels * 2, 1, kernel_size=1),
        )
        self.visibility_head = nn.Sequential(
            nn.LayerNorm(config.embedding_dim),
            nn.Linear(config.embedding_dim, 3),
        )
        self.box_head = nn.Sequential(
            nn.LayerNorm(config.embedding_dim),
            nn.Linear(config.embedding_dim, config.embedding_dim),
            nn.GELU(),
            nn.Linear(config.embedding_dim, 4),
            nn.Sigmoid(),
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    @staticmethod
    def _conv_block(
        input_channels: int,
        output_channels: int,
        stride: int = 1,
    ) -> nn.Sequential:
        """Build a normalization-safe convolution block.

        Args:
            input_channels (int): Input channel count.
            output_channels (int): Output channel count.
            stride (int): Convolution stride.

        Returns:
            nn.Sequential: Convolution, group normalization, and GELU.
        """
        groups = max(1, min(8, output_channels // 4))
        return nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, output_channels),
            nn.GELU(),
        )

    def forward(
        self,
        frames: torch.Tensor,
        target_index: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        """Predict a ball heatmap, box, and visibility state.

        Args:
            frames (torch.Tensor): Normalized ``B,T,3,H,W`` input.
            target_index (Optional[int]): Frame token to predict. The final
                frame is used for causal inference when omitted.

        Returns:
            dict[str, torch.Tensor]: Heatmap logits, normalized ``cxcywh`` box,
            and three-class visibility logits.
        """
        if frames.ndim != 5:
            raise ValueError("frames must have shape B,T,3,H,W")
        batch, steps, channels, height, width = frames.shape
        if steps != self.config.window_size or channels != 3:
            raise ValueError("input does not match configured window size")
        features = self.backbone(
            frames.reshape(batch * steps, channels, height, width)
        )
        _, feature_channels, feature_height, feature_width = features.shape
        features = features.reshape(
            batch,
            steps,
            feature_channels,
            feature_height,
            feature_width,
        )
        tokens = features.mean(dim=(-1, -2))
        tokens = self.token_projection(tokens) + self.position_embedding
        encoded = self.temporal_encoder(tokens)
        selected_index = steps - 1 if target_index is None else target_index
        selected_index %= steps
        temporal = encoded[:, selected_index]
        spatial = features[:, selected_index]
        spatial = (
            spatial + self.temporal_to_spatial(temporal)[:, :, None, None]
        )
        return {
            "heatmap_logits": self.heatmap_head(spatial),
            "box": self.box_head(temporal),
            "visibility_logits": self.visibility_head(temporal),
        }

    def parameter_count(self) -> int:
        """Return the number of trainable parameters.

        Returns:
            int: Trainable scalar parameter count.
        """
        return sum(parameter.numel() for parameter in self.parameters())


@dataclass(frozen=True, slots=True)
class BallFrameTarget:
    """Normalized target and supervision state for one video frame.

    Attributes:
        bbox (Optional[tuple[float, float, float, float]]): Normalized
            ``cxcywh`` basketball box when one unambiguous target exists.
        visibility (int): Visibility class, or ``VISIBILITY_UNKNOWN`` when the
            frame lacks reviewed supervision.
        supervision_valid (bool): Whether heatmap and visibility losses should
            include this frame.
    """

    bbox: Optional[tuple[float, float, float, float]]
    visibility: int
    supervision_valid: bool = True


class TemporalBallWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory resized video windows with YOLO and occlusion targets."""

    def __init__(
        self,
        frames: np.ndarray,
        targets: list[BallFrameTarget],
        config: TemporalBallConfig,
        causal: bool = True,
    ) -> None:
        """Create windows from preloaded RGB frames.

        Args:
            frames (np.ndarray): ``N,H,W,3`` uint8 RGB frames.
            targets (list[BallFrameTarget]): One target per input frame.
            config (TemporalBallConfig): Model input configuration.
            causal (bool): Predict the last frame when true, otherwise the
                center frame.
        """
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("frames must have shape N,H,W,3")
        if len(frames) != len(targets):
            raise ValueError("frames and targets must have equal length")
        self.frames = frames
        self.targets = targets
        self.config = config
        self.causal = causal

    def __len__(self) -> int:
        """Return the number of target frames."""
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Build one edge-padded temporal training sample.

        Args:
            index (int): Target frame index.

        Returns:
            dict[str, torch.Tensor]: Frames, heatmap, box, visibility, and
            supervision masks.
        """
        indices = self._window_indices(index)
        frames = torch.from_numpy(self.frames[indices].copy()).float() / 255.0
        frames = frames.permute(0, 3, 1, 2)
        target = self.targets[index]
        feature_size = self.config.image_size // 4
        heatmap = torch.zeros(
            (1, feature_size, feature_size), dtype=torch.float32
        )
        box = torch.zeros(4, dtype=torch.float32)
        supervision_valid = torch.tensor(
            target.supervision_valid, dtype=torch.bool
        )
        box_valid = torch.tensor(
            target.supervision_valid and target.bbox is not None,
            dtype=torch.bool,
        )
        if target.bbox is not None:
            box = torch.tensor(target.bbox, dtype=torch.float32)
            self._draw_gaussian(heatmap[0], box[0], box[1], sigma=1.5)
        return {
            "frames": frames,
            "heatmap": heatmap,
            "box": box,
            "box_valid": box_valid,
            "visibility": torch.tensor(target.visibility, dtype=torch.long),
            "supervision_valid": supervision_valid,
        }

    def _window_indices(self, index: int) -> np.ndarray:
        """Return edge-padded frame indices for one target.

        Args:
            index (int): Target frame index.

        Returns:
            np.ndarray: Integer source indices.
        """
        if self.causal:
            start = index - self.config.window_size + 1
        else:
            start = index - self.config.window_size // 2
        return np.clip(
            np.arange(start, start + self.config.window_size),
            0,
            len(self.frames) - 1,
        )

    @staticmethod
    def _draw_gaussian(
        heatmap: torch.Tensor,
        center_x: float,
        center_y: float,
        sigma: float,
    ) -> None:
        """Draw a normalized Gaussian target in place.

        Args:
            heatmap (torch.Tensor): Two-dimensional target map.
            center_x (float): Normalized horizontal center.
            center_y (float): Normalized vertical center.
            sigma (float): Standard deviation in heatmap pixels.
        """
        height, width = heatmap.shape
        x = center_x * (width - 1)
        y = center_y * (height - 1)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height), torch.arange(width), indexing="ij"
        )
        gaussian = torch.exp(
            -((grid_x - x) ** 2 + (grid_y - y) ** 2) / (2 * sigma**2)
        )
        heatmap.copy_(torch.maximum(heatmap, gaussian))


def load_video_frames(video_path: str | Path, image_size: int) -> np.ndarray:
    """Decode and resize an entire video into RGB uint8 frames.

    Args:
        video_path (str | Path): Input video.
        image_size (int): Square output size.

    Returns:
        np.ndarray: ``N,H,W,3`` resized RGB frames.

    Raises:
        RuntimeError: If the video cannot be opened or contains no frames.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            resized = cv2.resize(frame, (image_size, image_size))
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"video contains no decodable frames: {video_path}")
    return np.stack(frames)


def _load_unambiguous_ball_boxes(
    frame_count: int,
    label_dir: str | Path,
    ball_class_id: int,
) -> dict[int, tuple[float, float, float, float]]:
    """Load frames containing exactly one valid five-column ball box.

    Args:
        frame_count (int): Number of decoded video frames.
        label_dir (str | Path): Directory containing ``frame_XXXXXX.txt``.
        ball_class_id (int): YOLO class index assigned to basketball.

    Returns:
        dict[int, tuple[float, float, float, float]]: Normalized boxes by
        zero-based frame index. Missing and multi-ball frames are omitted.
    """
    root = Path(label_dir)
    boxes: dict[int, tuple[float, float, float, float]] = {}
    for path in root.glob("frame_*.txt"):
        try:
            frame_index = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        candidates: list[tuple[float, tuple[float, float, float, float]]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 5:
                continue
            try:
                class_value = float(fields[0])
                cx, cy, width, height = map(float, fields[1:5])
            except ValueError:
                continue
            coordinates = np.asarray([cx, cy, width, height])
            if (
                not np.isfinite(class_value)
                or not class_value.is_integer()
                or not np.isfinite(coordinates).all()
                or not 0.0 <= cx <= 1.0
                or not 0.0 <= cy <= 1.0
                or not 0.0 < width <= 1.0
                or not 0.0 < height <= 1.0
            ):
                continue
            class_id = int(class_value)
            if class_id != ball_class_id:
                continue
            candidates.append((width * height, (cx, cy, width, height)))
        if not 0 <= frame_index < frame_count:
            continue
        if len(candidates) == 1:
            boxes[frame_index] = candidates[0][1]
    return boxes


def _load_reviewed_visibility(
    frame_count: int,
    event_paths: Iterable[str | Path],
    expected_video_id: Optional[str] = None,
) -> dict[int, int]:
    """Expand supported reviewed events into per-frame visibility labels.

    Args:
        frame_count (int): Number of decoded video frames.
        event_paths (Iterable[str | Path]): Reviewed occlusion event files.
        expected_video_id (Optional[str]): Manifest identity that every event
            must reference when provided.

    Returns:
        dict[int, int]: Supported visibility class by frame index.
    """
    events = load_occlusion_events(event_paths)
    reviewed_visibility: dict[int, int] = {}
    states = {
        "person_occlusion": VISIBILITY_OCCLUDED,
        "out_of_frame": VISIBILITY_OUT_OF_FRAME,
    }
    for event in events:
        if (
            expected_video_id is not None
            and event.video_id != expected_video_id
        ):
            raise ValueError(
                f"event {event.event_id} references video {event.video_id}, "
                f"expected {expected_video_id}"
            )
        state = states.get(event.disappear_reason)
        if state is None:
            continue
        start = max(0, event.first_missing_frame)
        end = min(frame_count, event.reappear_frame)
        reviewed_visibility.update(
            {frame_index: state for frame_index in range(start, end)}
        )
    return reviewed_visibility


def load_ball_targets(
    frame_count: int,
    label_dir: str | Path,
    ball_class_id: int = 1,
    event_paths: Iterable[str | Path] = (),
    expected_video_id: Optional[str] = None,
) -> list[BallFrameTarget]:
    """Load normalized YOLO boxes and reviewed visibility intervals.

    Args:
        frame_count (int): Number of decoded video frames.
        label_dir (str | Path): Directory containing ``frame_XXXXXX.txt``.
        ball_class_id (int): YOLO class index assigned to basketball.
        event_paths (Iterable[str | Path]): Reviewed occlusion event files.
        expected_video_id (Optional[str]): Manifest identity required in each
            reviewed event when provided.

    Returns:
        list[BallFrameTarget]: One target per decoded frame.
    """
    boxes = _load_unambiguous_ball_boxes(
        frame_count,
        label_dir,
        ball_class_id,
    )
    reviewed_visibility = (
        _load_reviewed_visibility(
            frame_count,
            event_paths,
            expected_video_id=expected_video_id,
        )
        if event_paths
        else {}
    )

    targets: list[BallFrameTarget] = []
    for frame_index in range(frame_count):
        bbox = boxes.get(frame_index)
        reviewed_state = reviewed_visibility.get(frame_index)
        if reviewed_state is not None:
            targets.append(
                BallFrameTarget(
                    bbox=None,
                    visibility=reviewed_state,
                    supervision_valid=True,
                )
            )
        elif bbox is not None:
            targets.append(
                BallFrameTarget(
                    bbox=bbox,
                    visibility=VISIBILITY_VISIBLE,
                    supervision_valid=True,
                )
            )
        else:
            targets.append(
                BallFrameTarget(
                    bbox=None,
                    visibility=VISIBILITY_UNKNOWN,
                    supervision_valid=False,
                )
            )
    return targets


def temporal_ball_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    heatmap_weight: float = 1.0,
    visibility_weight: float = 0.5,
    box_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-task heatmap, visibility, and visible-box losses.

    Args:
        outputs (dict[str, torch.Tensor]): Model predictions.
        batch (dict[str, torch.Tensor]): Batched dataset targets.
        heatmap_weight (float): Heatmap loss multiplier.
        visibility_weight (float): Visibility loss multiplier.
        box_weight (float): Visible-box loss multiplier.

    Returns:
        tuple: Scalar loss and detached component metrics.
    """
    supervision_valid = batch.get(
        "supervision_valid",
        torch.ones_like(batch["box_valid"], dtype=torch.bool),
    ).bool()
    if supervision_valid.any():
        heatmap_loss = nn.functional.binary_cross_entropy_with_logits(
            outputs["heatmap_logits"][supervision_valid],
            batch["heatmap"][supervision_valid],
        )
        visibility_loss = nn.functional.cross_entropy(
            outputs["visibility_logits"][supervision_valid],
            batch["visibility"][supervision_valid],
        )
    else:
        heatmap_loss = outputs["heatmap_logits"].sum() * 0.0
        visibility_loss = outputs["visibility_logits"].sum() * 0.0
    box_valid = batch["box_valid"].bool() & supervision_valid
    if box_valid.any():
        box_loss = nn.functional.smooth_l1_loss(
            outputs["box"][box_valid], batch["box"][box_valid]
        )
    else:
        box_loss = outputs["box"].sum() * 0.0
    total = (
        heatmap_loss * heatmap_weight
        + visibility_loss * visibility_weight
        + box_loss * box_weight
    )
    return total, {
        "heatmap_loss": float(heatmap_loss.detach()),
        "visibility_loss": float(visibility_loss.detach()),
        "box_loss": float(box_loss.detach()),
    }


def temporal_ball_detection_scores(
    outputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute the confidence used to emit temporal ball detections.

    Args:
        outputs (dict[str, torch.Tensor]): Batched model predictions.

    Returns:
        torch.Tensor: Per-sample ``P(visible) * max(P(heatmap))`` scores.
    """
    visible_probability = outputs["visibility_logits"].softmax(-1)[
        :, VISIBILITY_VISIBLE
    ]
    heatmap_probability = (
        outputs["heatmap_logits"].sigmoid().flatten(start_dim=1).amax(dim=1)
    )
    return visible_probability * heatmap_probability


class TemporalBallPredictor:
    """Causal frame-buffered inference wrapper for scheduler fusion."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        confidence_threshold: float = 0.25,
        label: str = "basketball",
        class_id: int = 1,
    ) -> None:
        """Load a temporal checkpoint for streaming inference.

        Args:
            checkpoint_path (str | Path): Checkpoint created by the trainer.
            device (str | torch.device): Torch inference device.
            confidence_threshold (float): Minimum visible-ball confidence.
            label (str): Detection class label.
            class_id (int): Detection class index.
        """
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        self.config = TemporalBallConfig(**payload["config"])
        self.device = torch.device(device)
        self.model = TemporalBallTransformer(self.config).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.confidence_threshold = confidence_threshold
        self.label = label
        self.class_id = class_id
        self.frames: deque[np.ndarray] = deque(maxlen=self.config.window_size)

    def reset(self) -> None:
        """Clear buffered frames for a new sequence."""
        self.frames.clear()

    @torch.inference_mode()
    def update(self, frame: np.ndarray) -> Optional[VideoDetection]:
        """Consume one RGB frame and predict the current-frame basketball.

        Args:
            frame (np.ndarray): Current RGB frame.

        Returns:
            Optional[VideoDetection]: Temporal candidate above threshold.
        """
        resized = cv2.resize(
            frame.astype(np.uint8, copy=False),
            (self.config.image_size, self.config.image_size),
        )
        self.frames.append(resized)
        while len(self.frames) < self.config.window_size:
            self.frames.appendleft(resized)
        tensor = torch.from_numpy(np.stack(self.frames).copy()).float() / 255.0
        tensor = tensor.permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
        outputs = self.model(tensor)
        score = float(temporal_ball_detection_scores(outputs)[0].cpu())
        if score < self.confidence_threshold:
            return None
        cx, cy, width, height = outputs["box"][0].detach().cpu().tolist()
        frame_height, frame_width = frame.shape[:2]
        x_min = max(0.0, (cx - width / 2.0) * frame_width)
        y_min = max(0.0, (cy - height / 2.0) * frame_height)
        x_max = min(float(frame_width), (cx + width / 2.0) * frame_width)
        y_max = min(float(frame_height), (cy + height / 2.0) * frame_height)
        if x_max <= x_min or y_max <= y_min:
            return None
        return VideoDetection(
            bbox=np.asarray([x_min, y_min, x_max, y_max], dtype=np.float32),
            label=self.label,
            score=score,
            class_id=self.class_id,
            mask=None,
            source="temporal_ball",
        )


def save_temporal_checkpoint(
    path: str | Path,
    model: TemporalBallTransformer,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Save a portable model checkpoint and experiment metadata.

    Args:
        path (str | Path): Destination checkpoint.
        model (TemporalBallTransformer): Trained model.
        metadata (Optional[dict[str, Any]]): JSON-compatible experiment data.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "parameter_count": model.parameter_count(),
            "metadata": metadata or {},
        },
        destination,
    )


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a temporal dataset manifest.

    Args:
        path (str | Path): JSON manifest path.

    Returns:
        dict[str, Any]: Parsed manifest.
    """
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest.get("sequences"), list):
        raise ValueError("manifest must contain a sequences list")
    return manifest


__all__ = [
    "BallFrameTarget",
    "MODEL_SCALES",
    "TemporalBallConfig",
    "TemporalBallPredictor",
    "TemporalBallTransformer",
    "TemporalBallWindowDataset",
    "VISIBILITY_OCCLUDED",
    "VISIBILITY_OUT_OF_FRAME",
    "VISIBILITY_UNKNOWN",
    "VISIBILITY_VISIBLE",
    "config_for_scale",
    "load_ball_targets",
    "load_manifest",
    "load_video_frames",
    "save_temporal_checkpoint",
    "temporal_ball_detection_scores",
    "temporal_ball_loss",
]
