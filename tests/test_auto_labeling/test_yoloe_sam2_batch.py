import json
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from anylabeling.services.auto_labeling import (
    _BATCH_PROCESSING_VIDEO_TEXT_PROMPT_MODELS,
)
from anylabeling.services.auto_labeling.model_manager import ModelManager
from anylabeling.services.auto_labeling.types import AutoLabelingResult
from anylabeling.views.labeling.utils import batch


class RecordingModel:
    """Record model calls without loading inference dependencies."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, str, dict[str, object]]] = []

    def predict_shapes(
        self, image: object, filename: str, **kwargs: object
    ) -> AutoLabelingResult:
        """Record one prediction call and return an empty result."""
        self.calls.append((image, filename, kwargs))
        return AutoLabelingResult([])


class RecordingManager:
    """Provide the batch worker's small model-manager interface."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, str, dict[str, object]]] = []
        self.loaded_model_config = {"type": "yoloe_sam2_video"}
        self.reset_count = 0

    def predict_shapes(
        self, image: object, filename: str, **kwargs: object
    ) -> AutoLabelingResult:
        """Record one batch prediction and return an empty result."""
        self.calls.append((image, filename, kwargs))
        return AutoLabelingResult([])

    def set_auto_labeling_reset_tracker(self) -> None:
        """Record that batch completion resets temporal model state."""
        self.reset_count += 1


def test_combined_model_manager_forwards_prompt_tracker_and_frame() -> None:
    """Forward all temporal open-vocabulary inputs only to the new model."""
    assert "yoloe_sam2_video" in _BATCH_PROCESSING_VIDEO_TEXT_PROMPT_MODELS
    recording_model = RecordingModel()
    with mock.patch.object(ModelManager, "load_model_configs"):
        manager = ModelManager()
    manager.loaded_model_config = {
        "type": "yoloe_sam2_video",
        "model": recording_model,
    }

    result = manager.predict_shapes(
        object(),
        "frame_004.jpg",
        text_prompt="person.vehicle",
        run_tracker=True,
        frame_index=4,
        batch=True,
    )

    assert result is not None
    assert result.image_path == "frame_004.jpg"
    assert recording_model.calls[0][2] == {
        "text_prompt": "person.vehicle",
        "run_tracker": True,
        "frame_index": 4,
    }


def test_batch_worker_uses_sequence_relative_frame_indices() -> None:
    """Start frame numbering at zero even when processing a list suffix."""
    manager = RecordingManager()
    app = SimpleNamespace(
        auto_labeling_widget=SimpleNamespace(model_manager=manager),
        cancel_processing=False,
        image=object(),
        image_index=1,
    )
    worker = batch.BatchProcessingThread(
        app=app,
        image_list=["ignored.jpg", "frame_a.jpg", "frame_b.jpg"],
        image_index=1,
        model_type="yoloe_sam2_video",
        text_prompt="person.vehicle",
        run_tracker=True,
        skip_detection=False,
    )

    with mock.patch.object(batch, "save_auto_labeling_result"):
        worker.run()

    assert [call[1] for call in manager.calls] == [
        "frame_a.jpg",
        "frame_b.jpg",
    ]
    assert [call[2] for call in manager.calls] == [
        {
            "text_prompt": "person.vehicle",
            "run_tracker": True,
            "batch": True,
            "frame_index": 0,
        },
        {
            "text_prompt": "person.vehicle",
            "run_tracker": True,
            "batch": True,
            "frame_index": 1,
        },
    ]
    assert app.image_index == 3
    assert manager.reset_count == 1


def test_batch_worker_restarts_frame_indices_for_each_directory() -> None:
    """Each recursively scanned frame directory should start at frame zero."""
    manager = RecordingManager()
    app = SimpleNamespace(
        auto_labeling_widget=SimpleNamespace(model_manager=manager),
        cancel_processing=False,
        image=object(),
        image_index=0,
    )
    worker = batch.BatchProcessingThread(
        app=app,
        image_list=[
            "clip_a/frame_0001.jpg",
            "clip_a/frame_0002.jpg",
            "clip_b/frame_0001.jpg",
        ],
        image_index=0,
        model_type="yoloe_sam2_video",
        text_prompt="person.vehicle",
        run_tracker=True,
        skip_detection=False,
    )

    with mock.patch.object(batch, "save_auto_labeling_result"):
        worker.run()

    assert [call[2]["frame_index"] for call in manager.calls] == [0, 1, 0]


@pytest.mark.parametrize(
    ("image_list", "expected_indices"),
    [
        (
            [
                "clip/frame_0001.jpg",
                "clip/frame_0003.jpg",
                "clip/frame_0004.jpg",
            ],
            [0, 0, 1],
        ),
        (
            [
                "clip/frame_0002.jpg",
                "clip/frame_0001.jpg",
                "clip/frame_0002.jpg",
            ],
            [0, 0, 1],
        ),
        (
            [
                "clip/practice_a_0001.jpg",
                "clip/practice_b_0002.jpg",
                "clip/practice_b_0003.jpg",
            ],
            [0, 0, 1],
        ),
    ],
    ids=["numeric-gap", "reverse-order", "filename-prefix-change"],
)
def test_batch_worker_restarts_indices_at_filename_sequence_boundaries(
    image_list: list[str], expected_indices: list[int]
) -> None:
    """Use natural filename order to isolate same-directory video segments."""
    manager = RecordingManager()
    app = SimpleNamespace(
        auto_labeling_widget=SimpleNamespace(model_manager=manager),
        cancel_processing=False,
        image=object(),
        image_index=0,
    )
    worker = batch.BatchProcessingThread(
        app=app,
        image_list=image_list,
        image_index=0,
        model_type="yoloe_sam2_video",
        text_prompt="person.vehicle",
        run_tracker=True,
        skip_detection=False,
    )

    with mock.patch.object(batch, "save_auto_labeling_result"):
        worker.run()

    assert [call[2]["frame_index"] for call in manager.calls] == (
        expected_indices
    )


def test_batch_model_error_is_raised_to_the_worker() -> None:
    """Batch prediction errors should stop processing before labels are saved."""

    class FailingModel:
        def predict_shapes(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("backend failure")

    with mock.patch.object(ModelManager, "load_model_configs"):
        manager = ModelManager()
    manager.loaded_model_config = {
        "type": "yoloe_sam2_video",
        "model": FailingModel(),
    }

    with pytest.raises(RuntimeError, match="backend failure"):
        manager.predict_shapes(
            object(),
            "frame_0001.jpg",
            text_prompt="player",
            run_tracker=True,
            frame_index=0,
            batch=True,
        )


def test_failed_result_does_not_overwrite_existing_annotations(
    tmp_path,
) -> None:
    """A failed model call must leave the prior label JSON untouched."""
    image_file = tmp_path / "frame_0001.png"
    label_file = tmp_path / "frame_0001.json"
    Image.new("RGB", (8, 6), "white").save(image_file)
    original = {
        "imagePath": image_file.name,
        "imageWidth": 8,
        "imageHeight": 6,
        "shapes": [{"label": "manual-player"}],
    }
    label_file.write_text(json.dumps(original), encoding="utf-8")
    app = SimpleNamespace(
        output_dir=None,
        _config={"store_data": False},
    )

    saved = batch.save_auto_labeling_result(app, str(image_file), None)

    assert saved is False
    assert json.loads(label_file.read_text(encoding="utf-8")) == original


def test_batch_save_persists_frame_metadata_and_review_queue(tmp_path) -> None:
    """Write per-frame metadata and the cumulative review queue separately."""
    image_file = tmp_path / "frame_0002.png"
    Image.new("RGB", (8, 6), "white").save(image_file)
    app = SimpleNamespace(
        output_dir=None,
        _config={"store_data": False},
    )
    review_segments = [
        {
            "sequence_id": "practice_01",
            "track_id": 7,
            "start_frame": 1,
            "end_frame": 2,
            "reasons": ["tracking_drift"],
            "status": "pending",
        }
    ]
    result = AutoLabelingResult(
        [],
        metadata={
            "sequence_id": "practice_01",
            "frame_index": 2,
            "keyframe": False,
            "review_queue": review_segments,
        },
    )

    batch.save_auto_labeling_result(app, str(image_file), result)

    with (tmp_path / "frame_0002.json").open(encoding="utf-8") as stream:
        frame_data = json.load(stream)
    assert frame_data["autoLabeling"] == {
        "sequence_id": "practice_01",
        "frame_index": 2,
        "keyframe": False,
    }
    assert "review_queue" not in frame_data["autoLabeling"]

    with (tmp_path / "xanylabeling_review_queue.json").open(
        encoding="utf-8"
    ) as stream:
        review_data = json.load(stream)
    assert review_data == {
        "version": 1,
        "sequence_id": "practice_01",
        "segments": review_segments,
    }
