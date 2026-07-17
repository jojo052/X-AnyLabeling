import unittest

from anylabeling.services.auto_labeling import (
    _AUTO_LABELING_RESET_TRACKER_MODELS,
)


class TestResetTrackerRegistry(unittest.TestCase):
    """Validate models that expose temporal tracker reset controls."""

    def test_yoloe_models_are_registered(self) -> None:
        """Ensure both YOLOE tracking models receive reset requests."""
        expected_models = {"yoloe", "yoloe_sam2_video"}

        self.assertTrue(
            expected_models.issubset(_AUTO_LABELING_RESET_TRACKER_MODELS)
        )
