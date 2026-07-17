import unittest
from typing import Dict, List, Tuple

import numpy as np

from anylabeling.services.auto_labeling.sam2_video_adapter import (
    SAM2VideoAdapter,
)


class FakeSAM2CameraPredictor:
    """Small CPU-only stand-in for the SAM 2 camera predictor API."""

    def __init__(self) -> None:
        """Initialize recorded calls and temporal object state."""
        self.object_ids: List[int] = []
        self.loaded_frames: List[np.ndarray] = []
        self.prompt_calls: List[Tuple[int, int, Dict[str, np.ndarray]]] = []
        self.tracked_frames: List[np.ndarray] = []
        self.reset_count: int = 0
        self.preflight_count: int = 0
        self.condition_state = {"tracking_has_started": False}

    def load_first_frame(self, frame: np.ndarray) -> None:
        """Record the first frame loaded by the adapter.

        Args:
            frame (np.ndarray): First video frame.
        """
        self.loaded_frames.append(frame)

    def add_new_prompt(
        self, frame_idx: int, obj_id: int, **prompt: np.ndarray
    ) -> Tuple[int, List[int], np.ndarray]:
        """Register or refresh an ID and return reversed-order outputs.

        Args:
            frame_idx (int): Frame receiving the prompt.
            obj_id (int): Stable object identity.
            **prompt (np.ndarray): Box or point prompt arrays.

        Returns:
            Tuple[int, List[int], np.ndarray]: Frame index, reversed object
            IDs, and matching fake mask logits.
        """
        self.prompt_calls.append((frame_idx, obj_id, prompt))
        if (
            obj_id not in self.object_ids
            and self.condition_state["tracking_has_started"]
        ):
            raise RuntimeError("Cannot add new object after tracking starts")
        if obj_id not in self.object_ids:
            self.object_ids.append(obj_id)
        return frame_idx, *self._ordered_outputs()

    def track(self, frame: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """Record a propagated frame and return fake masks.

        Args:
            frame (np.ndarray): Next video frame.

        Returns:
            Tuple[List[int], np.ndarray]: Reversed IDs and matching masks.
        """
        self.tracked_frames.append(frame)
        self.condition_state["tracking_has_started"] = True
        return self._ordered_outputs()

    def propagate_in_video_preflight(self) -> None:
        """Record consolidation of prompts submitted after tracking began."""
        self.preflight_count += 1
        self.condition_state["tracking_has_started"] = True

    def reset_state(self) -> None:
        """Clear all fake predictor identities."""
        self.reset_count += 1
        self.object_ids = []
        self.condition_state["tracking_has_started"] = False

    def _ordered_outputs(self) -> Tuple[List[int], np.ndarray]:
        """Build outputs whose order differs from registration order.

        Returns:
            Tuple[List[int], np.ndarray]: Reversed IDs and identity-valued
            masks.
        """
        object_ids = list(reversed(self.object_ids))
        mask_logits = np.stack(
            [np.full((1, 2, 2), object_id) for object_id in object_ids]
        )
        return object_ids, mask_logits


class TestSAM2VideoAdapter(unittest.TestCase):
    """Verify temporal registration and ID-safe output mapping."""

    def setUp(self) -> None:
        """Start a fresh adapter and fake predictor for every test."""
        self.predictor = FakeSAM2CameraPredictor()
        self.adapter = SAM2VideoAdapter(self.predictor)
        self.first_frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.adapter.start(self.first_frame)

    def test_dynamic_object_registration_reseeds_current_frame(self) -> None:
        """A late object should restart and reseed every stable identity."""
        self.adapter.add_object(11, bbox=[1, 2, 5, 6])
        first_propagation = self.adapter.propagate(
            np.ones((8, 8, 3), dtype=np.uint8)
        )
        registration = self.adapter.restart_current_frame(
            {
                11: [1, 2, 5, 6],
                22: [2, 3, 6, 7],
            }
        )

        self.assertEqual(first_propagation.frame_idx, 1)
        self.assertEqual(registration.frame_idx, 1)
        self.assertEqual(self.predictor.prompt_calls[-1][0], 0)
        self.assertEqual(self.predictor.reset_count, 1)
        self.assertEqual(self.adapter.object_ids, (11, 22))
        self.assertEqual(set(registration.mask_logits_by_object_id), {11, 22})

    def test_empty_sequence_advances_without_calling_camera_track(
        self,
    ) -> None:
        """Frames before the first discovery should not run a zero-object batch."""
        result = self.adapter.propagate(np.ones((8, 8, 3), dtype=np.uint8))

        self.assertEqual(result.frame_idx, 1)
        self.assertEqual(result.mask_logits_by_object_id, {})
        self.assertEqual(self.predictor.tracked_frames, [])

    def test_camera_backend_rejects_direct_late_registration(self) -> None:
        """The adapter test double should mirror the real camera contract."""
        self.adapter.add_object(11, bbox=[1, 2, 5, 6])
        self.adapter.propagate(np.ones((8, 8, 3), dtype=np.uint8))

        with self.assertRaisesRegex(RuntimeError, "after tracking"):
            self.adapter.add_object(22, bbox=[2, 3, 6, 7])

    def test_output_order_is_mapped_by_explicit_object_id(self) -> None:
        """Returned masks should follow explicit IDs despite order changes."""
        self.adapter.add_object(11, bbox=[1, 2, 5, 6])
        result = self.adapter.add_object(22, bbox=[2, 3, 6, 7])

        np.testing.assert_array_equal(
            result.mask_logits_by_object_id[11],
            np.full((1, 2, 2), 11),
        )
        np.testing.assert_array_equal(
            result.mask_logits_by_object_id[22],
            np.full((1, 2, 2), 22),
        )

    def test_reinitialize_keeps_same_object_id(self) -> None:
        """A drift correction should refresh an existing stable ID."""
        self.adapter.add_object(7, bbox=[0, 0, 4, 4])
        self.adapter.propagate(np.ones((8, 8, 3), dtype=np.uint8))
        result = self.adapter.reinitialize(7, bbox=[1, 1, 5, 5])

        self.assertEqual(self.predictor.prompt_calls[-1][0], 1)
        self.assertEqual(self.predictor.prompt_calls[-1][1], 7)
        self.assertEqual(self.adapter.object_ids, (7,))
        self.assertEqual(list(result.mask_logits_by_object_id), [7])
        self.assertEqual(self.predictor.preflight_count, 1)
        np.testing.assert_array_equal(
            self.predictor.prompt_calls[-1][2]["bbox"],
            np.array([[1, 1], [5, 5]], dtype=np.float32),
        )

    def test_point_prompt_is_normalized_for_predictor(self) -> None:
        """Point prompts should use SAM-compatible NumPy shapes and dtypes."""
        self.adapter.add_object(
            3,
            points=[[2, 4], [6, 7]],
            labels=[1, 0],
        )

        prompt = self.predictor.prompt_calls[-1][2]
        np.testing.assert_array_equal(
            prompt["points"], np.array([[2, 4], [6, 7]], np.float32)
        )
        np.testing.assert_array_equal(
            prompt["labels"], np.array([1, 0], np.int32)
        )

    def test_existing_id_requires_reinitialize(self) -> None:
        """Duplicate registration should direct callers to reinitialize."""
        self.adapter.add_object(5, bbox=[0, 0, 4, 4])

        with self.assertRaisesRegex(ValueError, "reinitialize"):
            self.adapter.add_object(5, bbox=[1, 1, 5, 5])

    def test_reset_clears_sequence_state(self) -> None:
        """Reset should clear predictor and adapter temporal state."""
        self.adapter.add_object(5, bbox=[0, 0, 4, 4])
        self.adapter.reset()

        self.assertFalse(self.adapter.started)
        self.assertEqual(self.adapter.frame_idx, -1)
        self.assertEqual(self.adapter.object_ids, ())
        self.assertEqual(self.predictor.reset_count, 1)
        with self.assertRaisesRegex(RuntimeError, "start"):
            self.adapter.propagate(self.first_frame)

    def test_mismatched_output_lengths_are_rejected(self) -> None:
        """Parallel SAM 2 outputs with unequal lengths should be rejected."""

        def mismatched_track(
            frame: np.ndarray,
        ) -> Tuple[List[int], np.ndarray]:
            """Return deliberately misaligned IDs and masks.

            Args:
                frame (np.ndarray): Ignored test frame.

            Returns:
                Tuple[List[int], np.ndarray]: Two IDs and one mask.
            """
            del frame
            return [1, 2], np.zeros((1, 2, 2))

        self.predictor.track = mismatched_track
        self.adapter.add_object(1, bbox=[0, 0, 4, 4])

        with self.assertRaisesRegex(RuntimeError, "different numbers"):
            self.adapter.propagate(self.first_frame)


if __name__ == "__main__":
    unittest.main()
