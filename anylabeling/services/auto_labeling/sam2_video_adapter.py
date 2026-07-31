"""Stateful adapter for SAM 2 camera video predictors."""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class SAM2FrameResult:
    """Masks produced by SAM 2 for one video frame.

    Attributes:
        frame_idx (int): Zero-based index of the current video frame.
        mask_logits_by_object_id (Mapping[int, Any]): Mask logits keyed by
            the explicit object IDs returned by the SAM 2 predictor.
    """

    frame_idx: int
    mask_logits_by_object_id: Mapping[int, Any]


class SAM2VideoAdapter:
    """Adapt a SAM 2 camera predictor to an object-ID-safe video API.

    The camera predictor returns two parallel sequences, ``out_obj_ids`` and
    ``out_mask_logits``. Their order can change as objects are added during a
    video. This adapter turns every response into an explicit object-ID map so
    callers never need to infer identity from a list position.

    Args:
        predictor (Any): A SAM 2 camera predictor exposing
            ``load_first_frame``, ``add_new_prompt``, ``track``, and
            ``reset_state``.
    """

    def __init__(self, predictor: Any) -> None:
        """Initialize the adapter around an injected SAM 2 predictor.

        Args:
            predictor (Any): SAM 2 camera predictor or a compatible test
                double.
        """
        self._predictor = predictor
        self._started = False
        self._frame_idx = -1
        self._predictor_frame_idx = -1
        self._object_ids: Set[int] = set()
        self._latest_frame: Optional[np.ndarray] = None

    @property
    def started(self) -> bool:
        """Return whether a video sequence has been started.

        Returns:
            bool: ``True`` after ``start`` and before ``reset``.
        """
        return self._started

    @property
    def frame_idx(self) -> int:
        """Return the current zero-based frame index.

        Returns:
            int: Current frame index, or ``-1`` before ``start``.
        """
        return self._frame_idx

    @property
    def object_ids(self) -> Tuple[int, ...]:
        """Return registered object IDs in deterministic numeric order.

        Returns:
            Tuple[int, ...]: IDs registered in the current video sequence.
        """
        return tuple(sorted(self._object_ids))

    def start(self, frame: np.ndarray) -> None:
        """Start a video sequence from its first frame.

        Starting a new sequence resets the previous predictor state when the
        adapter is already active.

        Args:
            frame (np.ndarray): First RGB or BGR frame accepted by the
                underlying camera predictor.
        """
        if frame is None:
            raise ValueError("frame must not be None")
        if self._started:
            self.reset()
        self._predictor.load_first_frame(frame)
        self._started = True
        self._frame_idx = 0
        self._predictor_frame_idx = 0
        self._object_ids.clear()
        self._latest_frame = np.asarray(frame).copy()

    def add_object(
        self,
        object_id: int,
        *,
        bbox: Optional[Sequence[float]] = None,
        points: Optional[Sequence[Sequence[float]]] = None,
        labels: Optional[Sequence[int]] = None,
    ) -> SAM2FrameResult:
        """Register a newly discovered object on the current frame.

        Args:
            object_id (int): Stable identity assigned by the scheduler.
            bbox (Optional[Sequence[float]]): ``xyxy`` box coordinates.
            points (Optional[Sequence[Sequence[float]]]): Point prompts as
                ``(x, y)`` pairs.
            labels (Optional[Sequence[int]]): SAM point labels corresponding
                one-to-one with ``points``.

        Returns:
            SAM2FrameResult: Predictor masks mapped by returned object ID.

        Raises:
            RuntimeError: If the video sequence has not been started.
            ValueError: If the ID is already registered or the prompt is
                invalid.
        """
        self._ensure_started()
        normalized_id = self._normalize_object_id(object_id)
        if normalized_id in self._object_ids:
            raise ValueError(
                f"object_id {normalized_id} is already registered; "
                "use reinitialize() to refresh it"
            )
        result = self._submit_prompt(
            normalized_id, bbox=bbox, points=points, labels=labels
        )
        self._object_ids.add(normalized_id)
        return result

    def propagate(self, frame: np.ndarray) -> SAM2FrameResult:
        """Propagate all registered masks to the next video frame.

        Args:
            frame (np.ndarray): Next sequential video frame.

        Returns:
            SAM2FrameResult: Propagated mask logits keyed by object ID.

        Raises:
            RuntimeError: If the sequence has not been started.
            ValueError: If ``frame`` is ``None``.
        """
        self._ensure_started()
        if frame is None:
            raise ValueError("frame must not be None")
        if not self._object_ids:
            self._frame_idx += 1
            self._latest_frame = np.asarray(frame).copy()
            return SAM2FrameResult(self._frame_idx, {})
        output = self._predictor.track(frame)
        next_frame_idx = self._frame_idx + 1
        result = self._parse_track_output(output, next_frame_idx)
        self._frame_idx = next_frame_idx
        self._predictor_frame_idx += 1
        self._latest_frame = np.asarray(frame).copy()
        return result

    def restart_current_frame(
        self,
        bboxes_by_object_id: Mapping[int, Sequence[float]],
    ) -> SAM2FrameResult:
        """Restart camera memory and reseed all active IDs on this frame.

        X-AnyLabeling's SAM 2 camera predictor rejects a new object ID after
        propagation starts. Periodic YOLOE discovery can introduce a target
        later in the video, so the adapter restarts SAM 2 on the current image
        and submits every active scheduler-owned ID again.

        Args:
            bboxes_by_object_id (Mapping[int, Sequence[float]]): Complete set
                of active stable IDs and current ``xyxy`` seed boxes.

        Returns:
            SAM2FrameResult: Reseeded masks keyed by stable object ID.

        Raises:
            RuntimeError: If the sequence has not started or the current frame
                is unavailable.
            ValueError: If no active prompts are supplied.
        """
        self._ensure_started()
        if not bboxes_by_object_id:
            raise ValueError("bboxes_by_object_id must not be empty")
        if self._latest_frame is None:
            raise RuntimeError("the current frame is unavailable for restart")

        self._predictor.reset_state()
        self._predictor.load_first_frame(self._latest_frame)
        self._predictor_frame_idx = 0
        self._object_ids.clear()

        result = SAM2FrameResult(self._frame_idx, {})
        for raw_object_id in sorted(bboxes_by_object_id):
            object_id = self._normalize_object_id(raw_object_id)
            result = self._submit_prompt(
                object_id,
                bbox=bboxes_by_object_id[raw_object_id],
                points=None,
                labels=None,
            )
            self._object_ids.add(object_id)
        return result

    def reinitialize(
        self,
        object_id: int,
        *,
        bbox: Optional[Sequence[float]] = None,
        points: Optional[Sequence[Sequence[float]]] = None,
        labels: Optional[Sequence[int]] = None,
    ) -> SAM2FrameResult:
        """Refresh an existing object prompt without changing its identity.

        Args:
            object_id (int): Existing stable object identity.
            bbox (Optional[Sequence[float]]): Updated ``xyxy`` box.
            points (Optional[Sequence[Sequence[float]]]): Updated point
                prompts.
            labels (Optional[Sequence[int]]): Labels corresponding to
                ``points``.

        Returns:
            SAM2FrameResult: Refreshed masks keyed by returned object ID.

        Raises:
            RuntimeError: If the sequence has not been started.
            KeyError: If ``object_id`` has not been registered.
            ValueError: If the prompt is invalid.
        """
        self._ensure_started()
        normalized_id = self._normalize_object_id(object_id)
        if normalized_id not in self._object_ids:
            raise KeyError(
                f"object_id {normalized_id} has not been registered"
            )
        result = self._submit_prompt(
            normalized_id, bbox=bbox, points=points, labels=labels
        )
        self._commit_pending_prompts()
        return result

    def reset(self) -> None:
        """Reset predictor state and clear all temporal identities."""
        if self._started:
            self._predictor.reset_state()
        self._started = False
        self._frame_idx = -1
        self._predictor_frame_idx = -1
        self._object_ids.clear()
        self._latest_frame = None

    def _ensure_started(self) -> None:
        """Ensure a first frame has been loaded.

        Raises:
            RuntimeError: If ``start`` has not been called.
        """
        if not self._started:
            raise RuntimeError("start() must be called before video inference")

    def _submit_prompt(
        self,
        object_id: int,
        *,
        bbox: Optional[Sequence[float]],
        points: Optional[Sequence[Sequence[float]]],
        labels: Optional[Sequence[int]],
    ) -> SAM2FrameResult:
        """Normalize and submit one box or point prompt.

        Args:
            object_id (int): Stable object identity.
            bbox (Optional[Sequence[float]]): Optional ``xyxy`` box.
            points (Optional[Sequence[Sequence[float]]]): Optional points.
            labels (Optional[Sequence[int]]): Optional point labels.

        Returns:
            SAM2FrameResult: Prompt response mapped by returned object ID.
        """
        prompt = self._normalize_prompt(bbox, points, labels)
        output = self._predictor.add_new_prompt(
            frame_idx=self._predictor_frame_idx,
            obj_id=object_id,
            **prompt,
        )
        return self._parse_prompt_output(output)

    def _commit_pending_prompts(self) -> None:
        """Consolidate a correction into camera-predictor memory.

        The camera backend runs this preflight automatically only before its
        first ``track`` call. Calling it after a same-ID correction makes that
        correction available to later propagation frames.
        """
        state = getattr(self._predictor, "condition_state", None)
        preflight = getattr(
            self._predictor, "propagate_in_video_preflight", None
        )
        if (
            isinstance(state, Mapping)
            and state.get("tracking_has_started", False)
            and callable(preflight)
        ):
            preflight()

    def _normalize_prompt(
        self,
        bbox: Optional[Sequence[float]],
        points: Optional[Sequence[Sequence[float]]],
        labels: Optional[Sequence[int]],
    ) -> Dict[str, np.ndarray]:
        """Validate one supported SAM 2 prompt.

        Args:
            bbox (Optional[Sequence[float]]): Optional ``xyxy`` box.
            points (Optional[Sequence[Sequence[float]]]): Optional points.
            labels (Optional[Sequence[int]]): Optional point labels.

        Returns:
            Dict[str, np.ndarray]: Keyword arguments for ``add_new_prompt``.

        Raises:
            ValueError: If the prompt does not contain exactly one complete
                box or point prompt.
        """
        has_bbox = bbox is not None
        has_points = points is not None or labels is not None
        if has_bbox == has_points:
            raise ValueError(
                "provide exactly one prompt type: bbox or points with labels"
            )
        if has_bbox:
            bbox_array = np.asarray(bbox, dtype=np.float32)
            if bbox_array.size != 4:
                raise ValueError("bbox must contain four xyxy coordinates")
            return {"bbox": bbox_array.reshape(2, 2)}

        if points is None or labels is None:
            raise ValueError("points and labels must be provided together")
        points_array = np.asarray(points, dtype=np.float32)
        labels_array = np.asarray(labels, dtype=np.int32)
        if points_array.ndim != 2 or points_array.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")
        if labels_array.ndim != 1:
            raise ValueError("labels must have shape (N,)")
        if len(points_array) == 0 or len(points_array) != len(labels_array):
            raise ValueError(
                "points and labels must have equal non-zero length"
            )
        return {"points": points_array, "labels": labels_array}

    def _parse_prompt_output(self, output: Any) -> SAM2FrameResult:
        """Parse ``add_new_prompt`` output.

        Args:
            output (Any): Predictor output tuple.

        Returns:
            SAM2FrameResult: Mask logits mapped by object ID.

        Raises:
            RuntimeError: If the output shape is incompatible.
        """
        if not isinstance(output, (tuple, list)) or len(output) != 3:
            raise RuntimeError(
                "add_new_prompt() must return "
                "(frame_idx, out_obj_ids, out_mask_logits)"
            )
        _, out_obj_ids, out_mask_logits = output
        return self._map_outputs(self._frame_idx, out_obj_ids, out_mask_logits)

    def _parse_track_output(
        self, output: Any, frame_idx: int
    ) -> SAM2FrameResult:
        """Parse known SAM 2 camera predictor track output variants.

        Args:
            output (Any): Predictor output tuple.
            frame_idx (int): Frame index represented by the output.

        Returns:
            SAM2FrameResult: Mask logits mapped by object ID.

        Raises:
            RuntimeError: If the output shape is incompatible.
        """
        if not isinstance(output, (tuple, list)):
            raise RuntimeError("track() must return a tuple or list")
        if len(output) == 2:
            out_obj_ids, out_mask_logits = output
        elif len(output) == 3:
            _, out_obj_ids, out_mask_logits = output
        else:
            raise RuntimeError(
                "track() must return (out_obj_ids, out_mask_logits) or "
                "(frame_idx, out_obj_ids, out_mask_logits)"
            )
        return self._map_outputs(frame_idx, out_obj_ids, out_mask_logits)

    def _map_outputs(
        self,
        frame_idx: int,
        out_obj_ids: Any,
        out_mask_logits: Any,
    ) -> SAM2FrameResult:
        """Map predictor masks using explicit IDs from the same response.

        Args:
            frame_idx (int): Frame index represented by the response.
            out_obj_ids (Any): Ordered object IDs returned by SAM 2.
            out_mask_logits (Any): Mask logits aligned with ``out_obj_ids``.

        Returns:
            SAM2FrameResult: Object-ID-safe output mapping.

        Raises:
            RuntimeError: If IDs and masks have different lengths or an ID is
                repeated in one response.
        """
        try:
            object_ids = list(out_obj_ids)
            mask_count = len(out_mask_logits)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "SAM 2 outputs must be sized object ID and mask sequences"
            ) from error
        if len(object_ids) != mask_count:
            raise RuntimeError(
                "SAM 2 returned different numbers of object IDs and masks"
            )

        masks_by_object_id: Dict[int, Any] = {}
        for index, raw_object_id in enumerate(object_ids):
            object_id = self._normalize_object_id(raw_object_id)
            if object_id in masks_by_object_id:
                raise RuntimeError(
                    f"SAM 2 returned duplicate object_id {object_id}"
                )
            masks_by_object_id[object_id] = out_mask_logits[index]
        return SAM2FrameResult(frame_idx, masks_by_object_id)

    @staticmethod
    def _normalize_object_id(object_id: Any) -> int:
        """Convert scalar predictor IDs to Python integers.

        Args:
            object_id (Any): Python, NumPy, or tensor scalar ID.

        Returns:
            int: Normalized object ID.

        Raises:
            ValueError: If the input is not an integer scalar.
        """
        if hasattr(object_id, "item"):
            object_id = object_id.item()
        if isinstance(object_id, bool) or not isinstance(
            object_id, (int, np.integer)
        ):
            raise ValueError("object_id must be an integer scalar")
        return int(object_id)
