import unittest

from anylabeling.services.auto_labeling import (
    _AUTO_LABELING_RESET_TRACKER_MODELS,
)


class TestResetTrackerRegistry(unittest.TestCase):
    """Validate models that expose temporal tracker reset controls."""

    def test_yoloe_sam2_video_is_registered(self) -> None:
        """Ensure the composite video model receives reset requests."""
        self.assertIn("yoloe_sam2_video", _AUTO_LABELING_RESET_TRACKER_MODELS)
