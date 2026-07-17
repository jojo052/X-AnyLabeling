import json
import os
import tempfile
import unittest
from unittest import mock

import yaml

from anylabeling.views.labeling.label_converter import LabelConverter


class TestLabelConverterPoseConfig(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _write_pose_cfg(self, data):
        cfg_path = os.path.join(self.temp_dir, "pose.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        return cfg_path

    def test_missing_has_visible_defaults_to_true(self):
        cfg_path = self._write_pose_cfg(
            {"classes": {"person": ["nose", "left_eye"]}}
        )

        converter = LabelConverter(pose_cfg_file=cfg_path)

        self.assertTrue(converter.has_visible)
        self.assertEqual(converter.classes, ["person"])

    def test_explicit_has_visible_false_is_respected(self):
        cfg_path = self._write_pose_cfg(
            {
                "has_visible": False,
                "classes": {"person": ["nose", "left_eye"]},
            }
        )

        converter = LabelConverter(pose_cfg_file=cfg_path)

        self.assertFalse(converter.has_visible)

    def test_missing_classes_raises_value_error(self):
        cfg_path = self._write_pose_cfg({"has_visible": True})

        with self.assertRaises(ValueError):
            LabelConverter(pose_cfg_file=cfg_path)


class TestLabelConverterObbBounds(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.classes_file = os.path.join(self.temp_dir, "classes.txt")
        with open(self.classes_file, "w", encoding="utf-8") as f:
            f.write("plane\n")
        self.converter = LabelConverter(classes_file=self.classes_file)

    def tearDown(self):
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _write_label_file(self, points):
        label_file = os.path.join(self.temp_dir, "label.json")
        data = {
            "imagePath": "image.jpg",
            "imageWidth": 100,
            "imageHeight": 50,
            "shapes": [
                {
                    "label": "plane",
                    "shape_type": "rotation",
                    "points": points,
                }
            ],
        }
        with open(label_file, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return label_file

    def test_dota_skips_rotation_shape_with_any_out_of_bounds_point(self):
        label_file = self._write_label_file(
            [[-1, 10], [20, 10], [20, 20], [10, 20]]
        )
        output_file = os.path.join(self.temp_dir, "label.txt")

        self.converter.custom_to_dota(label_file, output_file)

        with open(output_file, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "")

    def test_yolo_obb_skips_rotation_shape_with_any_out_of_bounds_point(self):
        label_file = self._write_label_file(
            [[-1, 10], [20, 10], [20, 20], [10, 20]]
        )
        output_file = os.path.join(self.temp_dir, "label.txt")

        self.converter.custom_to_yolo(label_file, output_file, "obb")

        with open(output_file, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "")


class TestLabelConverterVocValidation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.converter = LabelConverter()
        self.input_file = os.path.join(self.temp_dir.name, "input.xml")
        self.output_file = os.path.join(self.temp_dir.name, "output.json")

    def _convert(self, objects, mode="rectangle"):
        xml = (
            "<annotation><filename>image.jpg</filename>"
            "<size><width>100</width><height>50</height></size>"
            f"{objects}</annotation>"
        )
        with open(self.input_file, "w", encoding="utf-8") as f:
            f.write(xml)
        self.converter.voc_to_custom(
            self.input_file, self.output_file, "image.jpg", mode
        )
        with open(self.output_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_missing_geometry_is_skipped(self):
        objects = (
            "<object><name>missing</name></object>"
            "<object><name>valid</name><bndbox>"
            "<xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax>"
            "</bndbox></object>"
        )

        with mock.patch(
            "anylabeling.views.labeling.label_converter.logger.warning"
        ) as warning:
            data = self._convert(objects)

        self.assertEqual(
            [shape["label"] for shape in data["shapes"]], ["valid"]
        )
        warning.assert_called_once()
        self.assertIn("VOC object 1", warning.call_args.args[0])
        self.assertIn(self.input_file, warning.call_args.args[0])

    def test_incomplete_geometry_is_skipped(self):
        objects = (
            "<object><name>incomplete</name><bndbox>"
            "<xmin>1</xmin><ymin>2</ymin><xmax>3</xmax>"
            "</bndbox></object>"
        )

        with mock.patch(
            "anylabeling.views.labeling.label_converter.logger.warning"
        ) as warning:
            data = self._convert(objects)

        self.assertEqual(data["shapes"], [])
        warning.assert_called_once()
        self.assertIn("bndbox/ymax", warning.call_args.args[0])


class TestLabelConverterTrackingExports(unittest.TestCase):
    """Validate cross-frame identity in MOT and MOTS exports."""

    def setUp(self) -> None:
        """Create isolated label, output, and class paths."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.labels_dir = os.path.join(self.temp_dir.name, "labels")
        self.output_dir = os.path.join(self.temp_dir.name, "output")
        os.makedirs(self.labels_dir)
        os.makedirs(self.output_dir)
        classes_file = os.path.join(self.temp_dir.name, "classes.txt")
        with open(classes_file, "w", encoding="utf-8") as file:
            file.write("player\n")
        self.converter = LabelConverter(classes_file=classes_file)

    def _write_label(
        self, file_name: str, shape_type: str, group_id: int
    ) -> None:
        """Write one tracking label file.

        Args:
            file_name (str): JSON label file name.
            shape_type (str): Shape type accepted by the target exporter.
            group_id (int): Cross-frame tracking identifier.
        """
        points = [[10, 10], [30, 10], [30, 30], [10, 30]]
        data = {
            "imagePath": f"{os.path.splitext(file_name)[0]}.jpg",
            "imageWidth": 100,
            "imageHeight": 50,
            "shapes": [
                {
                    "label": "player",
                    "shape_type": shape_type,
                    "group_id": group_id,
                    "points": points,
                }
            ],
        }
        label_file = os.path.join(self.labels_dir, file_name)
        with open(label_file, "w", encoding="utf-8") as file:
            json.dump(data, file)

    def test_mot_preserves_zero_group_id_and_numeric_frame_order(self) -> None:
        """Export MOT rows using numeric order and retain track ID zero."""
        self._write_label("clip_frame_10.json", "rectangle", 10)
        self._write_label("clip-frame-2.json", "rectangle", 2)
        self._write_label("clip_1.json", "rectangle", 0)

        self.converter.custom_to_mot(self.labels_dir, self.output_dir)

        gt_file = os.path.join(self.output_dir, "gt.txt")
        with open(gt_file, "r", encoding="utf-8") as file:
            rows = [line.strip().split(",") for line in file if line.strip()]
        self.assertEqual(
            [(int(row[0]), int(row[1])) for row in rows],
            [(1, 0), (2, 2), (10, 10)],
        )

    def test_mots_preserves_zero_group_id_and_numeric_frame_order(
        self,
    ) -> None:
        """Export MOTS rows using numeric order and retain track ID zero."""
        self._write_label("clip_frame_10.json", "polygon", 10)
        self._write_label("clip-frame-2.json", "polygon", 2)
        self._write_label("clip_1.json", "polygon", 0)

        self.converter.custom_to_mots(self.labels_dir, self.output_dir)

        gt_file = os.path.join(self.output_dir, "custom_gt.txt")
        with open(gt_file, "r", encoding="utf-8") as file:
            rows = [line.strip().split() for line in file if line.strip()]
        self.assertEqual(
            [(int(row[0]), int(row[1])) for row in rows],
            [(1, 0), (2, 2), (10, 10)],
        )

    def test_tracking_exports_ignore_review_queue_sidecar(self) -> None:
        """Review metadata JSON should not be parsed as a frame annotation."""
        self._write_label("clip_1.json", "rectangle", 4)
        review_file = os.path.join(
            self.labels_dir, "xanylabeling_review_queue.json"
        )
        with open(review_file, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "version": 1,
                    "sequence_id": "clip",
                    "segments": [],
                },
                file,
            )

        self.converter.custom_to_mot(self.labels_dir, self.output_dir)

        with open(
            os.path.join(self.output_dir, "gt.txt"),
            "r",
            encoding="utf-8",
        ) as file:
            rows = [line for line in file if line.strip()]
        self.assertEqual(len(rows), 1)

        self._write_label("clip_2.json", "polygon", 4)
        self.converter.custom_to_mots(self.labels_dir, self.output_dir)
        with open(
            os.path.join(self.output_dir, "custom_gt.txt"),
            "r",
            encoding="utf-8",
        ) as file:
            rows = [line for line in file if line.strip()]
        self.assertEqual(len(rows), 1)
