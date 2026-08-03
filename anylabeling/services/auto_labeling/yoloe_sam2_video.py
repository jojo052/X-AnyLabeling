"""Open-vocabulary video annotation with YOLOE and SAM 2."""

from __future__ import annotations

import os
import re
import traceback
from importlib.util import find_spec
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
from PyQt6 import QtCore
from PyQt6.QtCore import QCoreApplication

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.shape import Shape

from .model import Model
from .sam2_video_adapter import SAM2VideoAdapter
from .types import AutoLabelingResult
from .video_annotation_scheduler import (
    VideoFrameAnnotation,
    VideoSchedulerConfig,
    YOLOESAM2Scheduler,
)
from .video_tracking import QualityThresholds, VideoDetection
from .yoloe import YOLOE, YOLOE_AVAILABLE

try:
    import torch
    from sam2.build_sam import build_sam2_camera_predictor

    from .temporal_ball import TemporalBallPredictor

    YOLOE_SAM2_VIDEO_AVAILABLE = YOLOE_AVAILABLE
except ImportError:
    YOLOE_SAM2_VIDEO_AVAILABLE = False


class YOLOESAM2Video(Model):
    """Discover objects with YOLOE and propagate stable masks with SAM 2.

    YOLOE runs on the first frame, at a configurable interval, and whenever
    SAM 2 loses a target. The scheduler associates detections with existing
    masks, registers new objects, refreshes drifted objects with the same
    ``group_id``, and records quality failures in a review queue.
    """

    class Meta:
        """Required configuration fields and visible X-AnyLabeling widgets."""

        required_config_names = [
            "type",
            "name",
            "display_name",
            "model_path",
            "model_pf_path",
            "embedding_model_path",
            "sam2_model_cfg",
            "sam2_model_path",
        ]
        widgets = [
            "output_label",
            "output_select_combobox",
            "edit_text",
            "button_send",
            "input_iou",
            "edit_iou",
            "input_conf",
            "edit_conf",
            "toggle_preserve_existing_annotations",
            "button_reset_tracker",
            "mask_fineness_slider",
            "mask_fineness_value_label",
        ]
        output_modes = {
            "polygon": QCoreApplication.translate("Model", "Polygon"),
            "rectangle": QCoreApplication.translate("Model", "Rectangle"),
        }
        default_output_mode = "polygon"

    def __init__(self, model_config: dict[str, Any], on_message: Any) -> None:
        """Load YOLOE, SAM 2, and the temporal scheduler.

        Args:
            model_config (dict[str, Any]): Composite model configuration.
            on_message (Any): UI status callback.

        Raises:
            ImportError: If YOLOE or SAM 2 dependencies are unavailable.
            FileNotFoundError: If a required model cannot be downloaded.
        """
        if not YOLOE_SAM2_VIDEO_AVAILABLE:
            raise ImportError(
                "YOLOE + SAM 2 video model requires YOLOE, mobileclip, "
                "supervision, and the official sam2 package."
            )
        super().__init__(model_config, on_message)
        self.replace = True
        self.epsilon = float(self.config.get("mask_fineness", 0.001))
        self.class_conf_thresholds = {
            str(label): float(threshold)
            for label, threshold in self.config.get(
                "class_conf_thresholds", {}
            ).items()
        }
        self._sequence_directory: Optional[str] = None
        self._last_filename: Optional[str] = None
        self._autocast_context: Optional[Any] = None
        self.temporal_ball: Optional[TemporalBallPredictor] = None

        resolved_paths: dict[str, str] = {}
        for field_name in (
            "model_path",
            "model_pf_path",
            "embedding_model_path",
            "sam2_model_path",
        ):
            resolved = self.get_model_abs_path(self.config, field_name)
            if not resolved or not os.path.isfile(resolved):
                raise FileNotFoundError(
                    f"Could not download or initialize {field_name}"
                )
            resolved_paths[field_name] = resolved

        detector_config = {
            "type": "yoloe",
            "name": f"{self.config['name']}-detector",
            "display_name": f"{self.config['display_name']} detector",
            "model_path": resolved_paths["model_path"],
            "model_pf_path": resolved_paths["model_pf_path"],
            "embedding_model_path": resolved_paths["embedding_model_path"],
            "input_height": int(self.config.get("input_height", 640)),
            "input_width": int(self.config.get("input_width", 640)),
            "iou_threshold": float(self.config.get("iou_threshold", 0.70)),
            "conf_threshold": float(self.config.get("conf_threshold", 0.25)),
            "max_det": int(self.config.get("max_det", 1000)),
            "with_mask": True,
            "config_file": self.config.get("config_file", ""),
        }
        self.detector = YOLOE(detector_config, on_message)

        device = self._select_device(
            str(self.config.get("device_type", "cuda"))
        )
        if bool(self.config.get("temporal_ball_enabled", False)):
            temporal_path = os.path.abspath(
                os.path.expanduser(
                    str(self.config.get("temporal_ball_model_path", ""))
                )
            )
            if not os.path.isfile(temporal_path):
                raise FileNotFoundError(
                    "temporal_ball_model_path is required when the temporal "
                    "basketball branch is enabled"
                )
            self.temporal_ball = TemporalBallPredictor(
                temporal_path,
                device=device,
                confidence_threshold=float(
                    self.config.get("temporal_ball_conf_threshold", 0.25)
                ),
                label=str(
                    self.config.get("temporal_ball_label", "basketball")
                ),
                class_id=int(self.config.get("temporal_ball_class_id", 1)),
            )
        apply_postprocessing = bool(
            self.config.get("sam2_apply_postprocessing", device.type != "cpu")
        )
        if apply_postprocessing:
            try:
                extension_available = find_spec("sam2._C") is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                extension_available = False
            if not extension_available:
                logger.warning(
                    "SAM 2 CUDA postprocessing extension is unavailable; "
                    "hole filling is disabled while CUDA model inference "
                    "remains enabled."
                )
                apply_postprocessing = False
        if device.type == "cuda":
            self._autocast_context = torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            )
            self._autocast_context.__enter__()
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        predictor = build_sam2_camera_predictor(
            self.config["sam2_model_cfg"],
            resolved_paths["sam2_model_path"],
            device=device,
            apply_postprocessing=apply_postprocessing,
        )
        self.sam2 = SAM2VideoAdapter(predictor)
        scheduler_config = VideoSchedulerConfig(
            detection_interval=int(self.config.get("redetect_interval", 15)),
            association_iou_threshold=float(
                self.config.get("association_iou_threshold", 0.30)
            ),
            association_center_threshold=float(
                self.config.get("association_center_threshold", 1.50)
            ),
            class_mismatch_iou_threshold=float(
                self.config.get("class_mismatch_iou_threshold", 0.70)
            ),
            reinitialize_iou_threshold=float(
                self.config.get("reinitialize_iou_threshold", 0.50)
            ),
            reinitialize_mask_iou_threshold=float(
                self.config.get("reinitialize_mask_iou_threshold", 0.50)
            ),
            reinitialize_cooldown=int(
                self.config.get("reinitialize_cooldown", 3)
            ),
            drift_patience=int(self.config.get("drift_patience", 1)),
            max_lost_frames=int(self.config.get("max_lost_frames", 10)),
            mask_threshold=float(self.config.get("sam2_mask_threshold", 0.0)),
            propagation_guard_labels=tuple(
                self.config.get(
                    "propagation_guard_labels", ["ball", "basketball"]
                )
            ),
            propagation_max_area_ratio=float(
                self.config.get("propagation_max_area_ratio", 6.0)
            ),
            propagation_max_center_jump=float(
                self.config.get("propagation_max_center_jump", 5.0)
            ),
            propagation_occluder_labels=tuple(
                self.config.get(
                    "propagation_occluder_labels", ["person", "player"]
                )
            ),
            propagation_max_occluder_overlap=float(
                self.config.get("propagation_max_occluder_overlap", 1.0)
            ),
            propagation_occluder_check_interval=int(
                self.config.get("propagation_occluder_check_interval", 3)
            ),
            retired_track_ttl=int(self.config.get("retired_track_ttl", 150)),
            reactivation_center_threshold=float(
                self.config.get("reactivation_center_threshold", 3.0)
            ),
            reactivation_center_growth=float(
                self.config.get("reactivation_center_growth", 0.06)
            ),
            reactivation_max_center_threshold=float(
                self.config.get("reactivation_max_center_threshold", 12.0)
            ),
            reactivation_max_area_ratio=float(
                self.config.get("reactivation_max_area_ratio", 4.0)
            ),
            reactivation_time_penalty=float(
                self.config.get("reactivation_time_penalty", 0.50)
            ),
            supplemental_nms_iou_threshold=float(
                self.config.get("supplemental_nms_iou_threshold", 0.50)
            ),
            duplicate_mask_iou_threshold=float(
                self.config.get("duplicate_mask_iou_threshold", 0.92)
            ),
            duplicate_bbox_iou_threshold=float(
                self.config.get("duplicate_bbox_iou_threshold", 0.95)
            ),
            cross_class_duplicate_iou_threshold=float(
                self.config.get("cross_class_duplicate_iou_threshold", 0.98)
            ),
        )
        quality_thresholds = QualityThresholds(
            min_bbox_iou=float(self.config.get("min_temporal_bbox_iou", 0.10)),
            min_mask_iou=float(self.config.get("min_temporal_mask_iou", 0.10)),
            max_area_ratio=float(self.config.get("max_area_ratio", 3.0)),
            max_center_jump=float(self.config.get("max_center_jump", 2.0)),
            class_jitter_window=int(self.config.get("class_jitter_window", 4)),
            class_jitter_changes=int(
                self.config.get("class_jitter_changes", 1)
            ),
            max_missing_frames=scheduler_config.max_lost_frames,
            min_model_bbox_iou=float(
                self.config.get("min_model_bbox_iou", 0.50)
            ),
            min_model_mask_iou=float(
                self.config.get("min_model_mask_iou", 0.50)
            ),
            review_merge_gap=int(self.config.get("review_merge_gap", 3)),
        )
        self.scheduler = YOLOESAM2Scheduler(
            self._detect_frame,
            self.sam2,
            config=scheduler_config,
            quality_thresholds=quality_thresholds,
        )

    @staticmethod
    def _select_device(device_type: str) -> Any:
        """Choose an available PyTorch device.

        Args:
            device_type (str): Requested ``cuda``, ``mps``, or ``cpu``.

        Returns:
            Any: Selected ``torch.device``.
        """
        if device_type == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if device_type == "mps" and torch.backends.mps.is_available():
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            return torch.device("mps")
        return torch.device("cpu")

    def _detect_frame(
        self, frame: np.ndarray, text_prompt: str
    ) -> list[VideoDetection]:
        """Run raw YOLOE detection for the scheduler.

        Args:
            frame (np.ndarray): Current RGB frame.
            text_prompt (str): Active class vocabulary.

        Returns:
            list[VideoDetection]: Open-vocabulary observations.
        """
        detections = self.detector.predict_detections(
            Image.fromarray(frame.astype(np.uint8, copy=False)), text_prompt
        )
        return [
            detection
            for detection in detections
            if detection.score
            >= self.class_conf_thresholds.get(detection.label, 0.0)
        ]

    def set_auto_labeling_iou(self, value: float) -> None:
        """Update the YOLOE IoU threshold.

        Args:
            value (float): New positive threshold.
        """
        self.detector.set_auto_labeling_iou(value)

    def set_auto_labeling_conf(self, value: float) -> None:
        """Update the YOLOE confidence threshold.

        Args:
            value (float): New positive threshold.
        """
        self.detector.set_auto_labeling_conf(value)

    def set_mask_fineness(self, epsilon: float) -> None:
        """Update polygon simplification fineness.

        Args:
            epsilon (float): Contour approximation ratio.
        """
        self.epsilon = max(0.0, float(epsilon))

    def set_auto_labeling_preserve_existing_annotations_state(
        self, state: bool
    ) -> None:
        """Choose whether automatic results replace existing shapes.

        Args:
            state (bool): ``True`` to preserve existing annotations.
        """
        self.replace = not state

    def set_auto_labeling_reset_tracker(self) -> None:
        """Reset detector, SAM 2, global identities, and review state."""
        self.scheduler.reset()
        self.detector.set_auto_labeling_reset_tracker()
        self._sequence_directory = None
        self._last_filename = None
        if self.temporal_ball is not None:
            self.temporal_ball.reset()

    @staticmethod
    def _frame_name_parts(filename: str) -> Optional[tuple[str, int]]:
        """Extract a stable stem prefix and trailing numeric frame index."""
        stem = os.path.splitext(os.path.basename(filename))[0]
        match = re.match(r"^(.*?)(\d+)$", stem)
        if match is None:
            return None
        return match.group(1), int(match.group(2))

    @staticmethod
    def _files_are_consecutive(previous: str, current: str) -> bool:
        """Check frame order when both filenames provide numeric suffixes.

        Args:
            previous (str): Previous normalized frame filename.
            current (str): Current normalized frame filename.

        Returns:
            bool: ``True`` for adjacent numeric suffixes or when filenames do
            not expose a numeric ordering convention.
        """
        previous_parts = YOLOESAM2Video._frame_name_parts(previous)
        current_parts = YOLOESAM2Video._frame_name_parts(current)
        if previous_parts is None or current_parts is None:
            return previous != current
        previous_prefix, previous_index = previous_parts
        current_prefix, current_index = current_parts
        return (
            current_prefix == previous_prefix
            and current_index == previous_index + 1
        )

    def get_review_queue(self) -> list[dict[str, object]]:
        """Return the current JSON-compatible review queue.

        Returns:
            list[dict[str, object]]: Merged abnormal video segments.
        """
        return self.scheduler.review_queue()

    def predict_shapes(
        self,
        image: Any,
        filename: Optional[str] = None,
        text_prompt: Optional[str] = None,
        run_tracker: bool = False,
        frame_index: Optional[int] = None,
    ) -> AutoLabelingResult:
        """Annotate one sequential frame and preserve object identities.

        Args:
            image (Any): Current Qt image. The file path remains authoritative.
            filename (Optional[str]): Current extracted video frame path.
            text_prompt (Optional[str]): Dot-separated YOLOE classes.
            run_tracker (bool): Video mode flag supplied by batch processing.
            frame_index (Optional[int]): Explicit zero-based frame index.

        Returns:
            AutoLabelingResult: Shapes with stable ``group_id`` and metadata.
        """
        del run_tracker
        if image is None or filename is None:
            return AutoLabelingResult([], replace=False)
        prompt = (text_prompt or self.scheduler.text_prompt).strip()
        if not prompt:
            raise ValueError("Enter at least one text-prompt class")
        try:
            pil_image = Image.open(filename).convert("RGB")
            frame = np.asarray(pil_image)
            normalized_filename = os.path.abspath(filename)
            sequence_directory = os.path.dirname(normalized_filename)
            explicit_index = None if frame_index is None else int(frame_index)
            restart_sequence = (
                self.scheduler.sequence_id is None
                or sequence_directory != self._sequence_directory
                or prompt != self.scheduler.text_prompt
                or (explicit_index == 0 and self.scheduler.frame_index >= 0)
            )
            if (
                not restart_sequence
                and self._last_filename is not None
                and not self._files_are_consecutive(
                    self._last_filename, normalized_filename
                )
            ):
                restart_sequence = True

            if restart_sequence:
                self.scheduler.start_sequence(sequence_directory, prompt)
                if self.temporal_ball is not None:
                    self.temporal_ball.reset()
                self._sequence_directory = sequence_directory
                current_index = 0
            else:
                current_index = (
                    self.scheduler.frame_index + 1
                    if explicit_index is None
                    else explicit_index
                )
            temporal_detection = (
                self.temporal_ball.update(frame)
                if self.temporal_ball is not None
                else None
            )
            if temporal_detection is None:
                annotation = self.scheduler.process_frame(frame, current_index)
            else:
                annotation = self.scheduler.process_frame(
                    frame,
                    current_index,
                    supplemental_detections=[temporal_detection],
                )
            self._last_filename = normalized_filename
            shapes = self._annotation_to_shapes(annotation)
            metadata = self._annotation_metadata(annotation)
            return AutoLabelingResult(
                shapes,
                replace=self.replace,
                image_path=filename,
                metadata=metadata,
            )
        except Exception as error:
            logger.warning("Could not inference YOLOE + SAM 2 video model")
            logger.warning(error)
            traceback.print_exc()
            raise

    def _annotation_to_shapes(
        self, annotation: VideoFrameAnnotation
    ) -> list[Shape]:
        """Convert scheduler observations to X-AnyLabeling shapes.

        Args:
            annotation (VideoFrameAnnotation): Current scheduler output.

        Returns:
            list[Shape]: Polygon or rectangle annotations.
        """
        shapes: list[Shape] = []
        for track_id, observation in annotation.observations.items():
            shape = self._observation_to_shape(observation)
            if shape is None:
                continue
            reasons = sorted(
                {
                    event.event_type
                    for event in annotation.events
                    if event.track_id in (None, track_id)
                }
            )
            shape.group_id = track_id
            shape.score = observation.score
            shape.label = observation.label
            shape.other_data.update(
                {
                    "track_source": annotation.sources.get(track_id),
                    "sequence_id": self.scheduler.sequence_id,
                    "frame_index": annotation.frame_index,
                    "keyframe": annotation.keyframe,
                    "needs_review": bool(reasons),
                    "review_reasons": reasons,
                    "review_status": "pending" if reasons else "not_required",
                }
            )
            shapes.append(shape)
        return shapes

    def _observation_to_shape(
        self, observation: VideoDetection
    ) -> Optional[Shape]:
        """Convert one observation into the selected output geometry.

        Args:
            observation (VideoDetection): Identity-associated observation.

        Returns:
            Optional[Shape]: Shape, or ``None`` for an empty polygon mask.
        """
        shape = Shape(flags={})
        if self.output_mode == "rectangle" or observation.mask is None:
            x_min, y_min, x_max, y_max = observation.bbox.tolist()
            for x, y in (
                (x_min, y_min),
                (x_max, y_min),
                (x_max, y_max),
                (x_min, y_max),
            ):
                shape.add_point(QtCore.QPointF(float(x), float(y)))
            shape.shape_type = "rectangle"
        else:
            mask = observation.mask.astype(np.uint8, copy=False)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if not contours:
                return None
            contour = max(contours, key=cv2.contourArea)
            epsilon = self.epsilon * cv2.arcLength(contour, True)
            points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(points) < 3:
                return None
            for x, y in points.tolist():
                shape.add_point(QtCore.QPointF(float(x), float(y)))
            shape.shape_type = "polygon"
        shape.closed = True
        shape.selected = False
        return shape

    def _annotation_metadata(
        self, annotation: VideoFrameAnnotation
    ) -> dict[str, object]:
        """Build per-frame metadata and the current review queue.

        Args:
            annotation (VideoFrameAnnotation): Current scheduler output.

        Returns:
            dict[str, object]: JSON-compatible automatic labeling metadata.
        """
        reasons = sorted({event.event_type for event in annotation.events})
        return {
            "sequence_id": self.scheduler.sequence_id,
            "frame_index": annotation.frame_index,
            "keyframe": annotation.keyframe,
            "sources": dict(annotation.sources),
            "events": [
                {
                    "type": event.event_type,
                    "start_frame": event.start_frame,
                    "end_frame": event.end_frame,
                    "track_id": event.track_id,
                    "severity": event.severity,
                    "metrics": event.metrics,
                }
                for event in annotation.events
            ],
            "review_required": bool(reasons),
            "review_reasons": reasons,
            "review_queue": self.scheduler.review_queue(),
        }

    def unload(self) -> None:
        """Release both model backends and their temporal state."""
        self.scheduler.reset()
        if self.temporal_ball is not None:
            self.temporal_ball.reset()
            self.temporal_ball = None
        self.detector.unload()
        if self._autocast_context is not None:
            self._autocast_context.__exit__(None, None, None)
            self._autocast_context = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = ["YOLOESAM2Video", "YOLOE_SAM2_VIDEO_AVAILABLE"]
