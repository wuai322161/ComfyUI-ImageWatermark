"""Standalone tests for the image-watermark compositor and loader.

Run with the ComfyUI Python environment:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nodes  # noqa: E402
from nodes import ImageWatermark, apply_watermark  # noqa: E402


def solid(height: int, width: int, rgb, batch: int = 1, dtype=torch.float32):
    color = torch.tensor(rgb, dtype=torch.float32).view(1, 1, 1, 3)
    return color.expand(batch, height, width, 3).clone().to(dtype=dtype)


def changed_bbox(before: torch.Tensor, after: torch.Tensor, threshold: float = 1e-6):
    difference = (after - before).abs().amax(dim=-1)[0]
    ys, xs = torch.where(difference > threshold)
    if ys.numel() == 0:
        return None
    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max()),
    )


class CompositorTests(unittest.TestCase):
    def setUp(self):
        self.node = ImageWatermark()

    def apply(self, image, watermark, **overrides):
        params = dict(
            position="bottom_right",
            size_mode="original",
            size_percent=20.0,
            reference="width",
            margin_x=10.0,
            margin_y=10.0,
            margin_unit="pixels",
            opacity=1.0,
            custom_x=50.0,
            custom_y=50.0,
            invert_mask=False,
        )
        params.update(overrides)
        (result,) = self.node.apply(image, watermark, **params)
        return result

    def test_all_nine_anchors_landscape(self):
        target = solid(480, 640, (0.2, 0.2, 0.2))
        mark = solid(50, 100, (1.0, 0.0, 0.0))
        expected_xy = {
            "top_left": (10, 10),
            "top_center": (270, 10),
            "top_right": (530, 10),
            "middle_left": (10, 215),
            "center": (270, 215),
            "middle_right": (530, 215),
            "bottom_left": (10, 420),
            "bottom_center": (270, 420),
            "bottom_right": (530, 420),
        }
        for position, (x, y) in expected_xy.items():
            with self.subTest(position=position):
                result = self.apply(target, mark, position=position)
                self.assertEqual(
                    changed_bbox(target, result),
                    (x, y, x + 99, y + 49),
                )

    def test_relative_size_references(self):
        target = solid(480, 640, (0.0, 0.0, 0.0))
        mark = solid(50, 100, (1.0, 1.0, 1.0))  # 2:1
        cases = {
            "width": (128, 64),
            "height": (192, 96),
            "shorter_side": (96, 48),
            "longer_side": (128, 64),
        }
        for reference, (width, height) in cases.items():
            with self.subTest(reference=reference):
                result = self.apply(
                    target,
                    mark,
                    size_mode="relative",
                    size_percent=20.0,
                    reference=reference,
                    position="top_left",
                    margin_x=0.0,
                    margin_y=0.0,
                )
                bbox = changed_bbox(target, result)
                self.assertIsNotNone(bbox)
                x0, y0, x1, y1 = bbox
                self.assertEqual((x1 - x0 + 1, y1 - y0 + 1), (width, height))
                self.assertEqual((x0, y0), (0, 0))

    def test_same_graph_works_for_every_aspect_ratio(self):
        mark = solid(100, 200, (0.0, 1.0, 1.0))  # 2:1
        cases = [
            (360, 640),   # 16:9 landscape
            (640, 360),   # 9:16 portrait
            (512, 512),   # square
            (300, 1200),  # ultra-wide
            (1200, 300),  # tall banner
        ]
        for height, width in cases:
            target = solid(height, width, (0.1, 0.1, 0.1))
            for position in nodes.POSITIONS[:-1]:
                with self.subTest(size=(width, height), position=position):
                    result = self.apply(
                        target,
                        mark,
                        position=position,
                        size_mode="relative",
                        size_percent=20.0,
                        reference="width",
                        margin_x=5.0,
                        margin_y=5.0,
                        margin_unit="percent",
                    )
                    bbox = changed_bbox(target, result)
                    self.assertIsNotNone(bbox)
                    x0, y0, x1, y1 = bbox
                    self.assertGreaterEqual(x0, 0)
                    self.assertGreaterEqual(y0, 0)
                    self.assertLess(x1, width)
                    self.assertLess(y1, height)

                    mark_width = x1 - x0 + 1
                    mark_height = y1 - y0 + 1
                    self.assertLessEqual(mark_width, int(width * 0.2) + 2)
                    self.assertLessEqual(mark_height, height)
                    self.assertAlmostEqual(mark_width / mark_height, 2.0, delta=0.1)

    def test_oversized_original_is_downscaled_not_cropped(self):
        target = solid(240, 320, (0.0, 0.0, 0.0))
        mark = solid(500, 1000, (1.0, 1.0, 1.0))  # 2:1, much larger than target
        result = self.apply(
            target,
            mark,
            size_mode="original",
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        x0, y0, x1, y1 = changed_bbox(target, result)
        self.assertEqual((x0, y0, x1, y1), (0, 0, 319, 159))

    def test_portrait_target_wide_watermark(self):
        target = solid(900, 300, (0.0, 0.0, 0.0))
        mark = solid(200, 800, (1.0, 1.0, 1.0))  # 4:1
        result = self.apply(
            target,
            mark,
            size_mode="original",
            position="bottom_right",
            margin_x=0.0,
            margin_y=0.0,
        )
        x0, y0, x1, y1 = changed_bbox(target, result)
        self.assertEqual((x0, y0, x1, y1), (0, 825, 299, 899))

    def test_extreme_aspect_ratios_do_not_crash(self):
        cases = [(8, 10000, (0.0, 0.0, 0.0)), (10000, 8, (0.0, 0.0, 0.0))]
        mark = solid(100, 100, (1.0, 1.0, 1.0))
        for height, width, color in cases:
            target = solid(height, width, color)
            with self.subTest(size=(width, height)):
                result = self.apply(
                    target,
                    mark,
                    position="bottom_right",
                    margin_x=10.0,
                    margin_y=10.0,
                    margin_unit="percent",
                )
                self.assertEqual(tuple(result.shape), (1, height, width, 3))
                bbox = changed_bbox(target, result)
                self.assertIsNotNone(bbox)
                x0, y0, x1, y1 = bbox
                self.assertGreaterEqual(x0, 0)
                self.assertGreaterEqual(y0, 0)
                self.assertLess(x1, width)
                self.assertLess(y1, height)

    def test_alpha_is_honoured(self):
        target = solid(50, 100, (0.0, 0.0, 1.0))
        mark = solid(50, 100, (1.0, 0.0, 0.0))
        alpha = torch.zeros((1, 50, 100), dtype=torch.float32)
        alpha[:, :, 50:] = 1.0
        result = self.apply(
            target,
            mark,
            watermark_mask=alpha,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(torch.allclose(result[:, :, :50], target[:, :, :50]))
        self.assertTrue(
            torch.allclose(
                result[:, :, 50:],
                torch.ones_like(result[:, :, 50:]) * torch.tensor([1.0, 0.0, 0.0]),
            )
        )

    def test_opacity(self):
        target = solid(20, 40, (0.0, 0.0, 0.0))
        mark = solid(20, 40, (1.0, 1.0, 1.0))
        result = self.apply(
            target,
            mark,
            opacity=0.5,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertAlmostEqual(float(result[0, 0, 0, 0]), 0.5, places=5)
        self.assertAlmostEqual(float(result[0, 19, 39, 0]), 0.5, places=5)

    def test_invert_mask(self):
        target = solid(40, 60, (0.0, 0.0, 1.0))
        mark = solid(40, 60, (1.0, 0.0, 0.0))
        transparent = torch.zeros((1, 40, 60), dtype=torch.float32)

        unchanged = self.apply(
            target,
            mark,
            watermark_mask=transparent,
            invert_mask=False,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(torch.allclose(unchanged, target))

        visible = self.apply(
            target,
            mark,
            watermark_mask=transparent,
            invert_mask=True,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertFalse(torch.allclose(visible, target))
        self.assertAlmostEqual(float(visible[0, 0, 0, 0]), 1.0, places=5)

    def test_custom_position(self):
        target = solid(480, 640, (0.0, 0.0, 0.0))
        mark = solid(50, 100, (1.0, 1.0, 1.0))
        cases = {
            (0.0, 0.0): (0, 0),
            (100.0, 100.0): (540, 430),
            (50.0, 50.0): (270, 215),
        }
        for (cx, cy), expected in cases.items():
            with self.subTest(custom=(cx, cy)):
                result = self.apply(
                    target,
                    mark,
                    position="custom",
                    custom_x=cx,
                    custom_y=cy,
                    margin_x=0.0,
                    margin_y=0.0,
                )
                bbox = changed_bbox(target, result)
                self.assertEqual(bbox[:2], expected)

    def test_batch_broadcast(self):
        targets = solid(100, 120, (0.0, 0.0, 0.0), batch=3)
        targets[1] = torch.tensor([0.0, 1.0, 0.0])
        targets[2] = torch.tensor([0.0, 0.0, 1.0])
        mark = solid(20, 20, (1.0, 1.0, 1.0), batch=1)
        result = self.apply(
            targets,
            mark,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertEqual(tuple(result.shape), (3, 100, 120, 3))
        for index in range(3):
            self.assertTrue(
                torch.allclose(
                    result[index, 0, 0],
                    torch.tensor([1.0, 1.0, 1.0]),
                    atol=1e-5,
                )
            )

    def test_batch_pairing(self):
        targets = solid(80, 80, (0.0, 0.0, 0.0), batch=2)
        marks = solid(20, 20, (1.0, 0.0, 0.0), batch=2)
        marks[1] = torch.tensor([0.0, 1.0, 0.0])
        result = self.apply(
            targets,
            marks,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(
            torch.allclose(result[0, 0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(result[1, 0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)
        )

    def test_preserves_dtype_and_extra_channels(self):
        target = solid(100, 100, (0.0, 0.0, 0.0), dtype=torch.float16)
        target = torch.cat(
            (
                target,
                torch.full((1, 100, 100, 1), 0.25, dtype=torch.float16),
            ),
            dim=-1,
        )
        mark = solid(20, 20, (1.0, 1.0, 1.0))
        result = self.apply(
            target,
            mark,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result.shape[-1], 4)
        self.assertTrue(torch.all(result[..., 3] == 0.25))

    def test_auto_color_switches_black_and_white(self):
        mark = solid(20, 20, (1.0, 0.0, 0.0))
        cases = [
            ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),  # white background -> black
            ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),  # black background -> white
        ]
        for background, expected in cases:
            with self.subTest(background=background):
                target = solid(100, 100, background)
                result = self.apply(
                    target,
                    mark,
                    auto_color=True,
                    position="top_left",
                    margin_x=0.0,
                    margin_y=0.0,
                )
                self.assertTrue(
                    torch.allclose(
                        result[0, 10, 10],
                        torch.tensor(expected),
                        atol=1e-5,
                    )
                )

    def test_auto_color_threshold_and_hex_colors(self):
        target = solid(100, 100, (0.6, 0.6, 0.6))
        mark = solid(20, 20, (1.0, 0.0, 0.0))
        common = dict(
            auto_color=True,
            on_light_color="#112233",
            on_dark_color="#FF0000",
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )

        light = self.apply(target, mark, auto_threshold=0.5, **common)
        self.assertTrue(
            torch.allclose(
                light[0, 10, 10],
                torch.tensor([17 / 255, 34 / 255, 51 / 255]),
                atol=1e-5,
            )
        )

        dark = self.apply(target, mark, auto_threshold=0.8, **common)
        self.assertTrue(
            torch.allclose(
                dark[0, 10, 10],
                torch.tensor([1.0, 0.0, 0.0]),
                atol=1e-5,
            )
        )

    def test_auto_color_uses_alpha_weighted_background(self):
        target = solid(100, 100, (0.0, 0.0, 0.0))
        target[:, :, :60] = 1.0  # mostly white
        mark = solid(100, 100, (1.0, 0.0, 0.0))
        alpha = torch.zeros((1, 100, 100), dtype=torch.float32)
        alpha[:, :, 80:] = 1.0  # visible only over the black right side
        result = self.apply(
            target,
            mark,
            watermark_mask=alpha,
            auto_color=True,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(
            torch.allclose(result[0, 50, 90], torch.ones(3), atol=1e-5)
        )
        # A naive full-bbox average would have chosen black here.
        self.assertTrue(torch.allclose(result[0, 50, 10], target[0, 50, 10]))

    def test_auto_color_batch_is_per_image(self):
        targets = solid(100, 100, (0.0, 0.0, 0.0), batch=2)
        targets[0] = 1.0
        mark = solid(20, 20, (1.0, 0.0, 0.0))
        result = self.apply(
            targets,
            mark,
            auto_color=True,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(torch.allclose(result[0, 10, 10], torch.zeros(3), atol=1e-5))
        self.assertTrue(torch.allclose(result[1, 10, 10], torch.ones(3), atol=1e-5))

    def test_auto_color_disabled_keeps_original_color(self):
        target = solid(100, 100, (1.0, 1.0, 1.0))
        mark = solid(20, 20, (1.0, 0.0, 0.0))
        result = self.apply(
            target,
            mark,
            auto_color=False,
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(
            torch.allclose(result[0, 10, 10], torch.tensor([1.0, 0.0, 0.0]))
        )

    def test_auto_color_named_and_short_hex(self):
        target = solid(100, 100, (1.0, 1.0, 1.0))
        mark = solid(20, 20, (0.0, 0.0, 1.0))
        result = self.apply(
            target,
            mark,
            auto_color=True,
            on_light_color="black",
            on_dark_color="#0f0",
            position="top_left",
            margin_x=0.0,
            margin_y=0.0,
        )
        self.assertTrue(torch.allclose(result[0, 10, 10], torch.zeros(3), atol=1e-5))

    def test_auto_color_invalid_color_is_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(
                solid(50, 50, (1.0, 1.0, 1.0)),
                solid(10, 10, (1.0, 0.0, 0.0)),
                auto_color=True,
                on_light_color="not-a-color",
            )

    def test_invalid_position_rejected(self):
        with self.assertRaises(ValueError):
            self.apply(
                solid(10, 10, (0.0, 0.0, 0.0)),
                solid(5, 5, (1.0, 1.0, 1.0)),
                position="somewhere",
            )


class FakeFolderPaths:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)

    def get_input_directory(self):
        return self.root

    def _path(self, name: str):
        annotated = name
        if annotated.endswith(" [input]"):
            annotated = annotated[: -len(" [input]")]
        return os.path.join(self.root, annotated)

    def get_annotated_filepath(self, name: str):
        return self._path(name)

    def exists_annotated_filepath(self, name: str):
        return os.path.isfile(self._path(name))

    @staticmethod
    def filter_files_content_types(files, content_types):
        extensions = {
            "image": (
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".bmp",
                ".gif",
                ".tif",
                ".tiff",
            )
        }
        allowed = tuple(
            ext for kind in content_types for ext in extensions.get(kind, ())
        )
        return [name for name in files if name.lower().endswith(allowed)]


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.fake = FakeFolderPaths(self.tempdir.name)
        self.original_folder_paths = nodes.folder_paths
        nodes.folder_paths = self.fake

    def tearDown(self):
        nodes.folder_paths = self.original_folder_paths
        self.tempdir.cleanup()

    def _write_rgba(self):
        array = np.zeros((40, 80, 4), dtype=np.uint8)
        array[:, :40] = [0, 0, 0, 0]
        array[:, 40:] = [255, 0, 0, 128]
        Image.fromarray(array, "RGBA").save(
            os.path.join(self.tempdir.name, "logo.png")
        )

    def test_loader_returns_premultiplied_inputs_and_alpha(self):
        self._write_rgba()
        loaded = nodes.LoadWatermarkImage().load_image("logo.png")
        self.assertIn("ui", loaded)
        image, alpha = loaded["result"]
        self.assertEqual(tuple(image.shape), (1, 40, 80, 3))
        self.assertEqual(tuple(alpha.shape), (1, 40, 80))
        self.assertTrue(torch.all(alpha[:, :, :40] == 0.0))
        self.assertTrue(torch.allclose(alpha[:, :, 40:], torch.tensor(128 / 255)))
        self.assertTrue(torch.all(image[:, :, 40:, 0] > 0.99))
        self.assertEqual(loaded["ui"]["images"][0]["filename"], "logo.png")

    def test_loader_file_list_and_validation(self):
        self._write_rgba()
        with open(os.path.join(self.tempdir.name, "notes.txt"), "w") as handle:
            handle.write("not an image")
        required = nodes.LoadWatermarkImage.INPUT_TYPES()["required"]["image"]
        self.assertEqual(required[0], ["logo.png"])
        self.assertTrue(nodes.LoadWatermarkImage.VALIDATE_INPUTS("logo.png"))
        self.assertIsInstance(
            nodes.LoadWatermarkImage.VALIDATE_INPUTS("missing.png"), str
        )
        self.assertIsInstance(nodes.LoadWatermarkImage.IS_CHANGED("logo.png"), str)

    def test_loader_preview_subfolder(self):
        os.makedirs(os.path.join(self.tempdir.name, "logos"))
        Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(
            os.path.join(self.tempdir.name, "logos", "sub.png")
        )
        loaded = nodes.LoadWatermarkImage().load_image("logos/sub.png")
        preview = loaded["ui"]["images"][0]
        self.assertEqual(preview["filename"], "sub.png")
        self.assertEqual(preview["subfolder"], "logos")


if __name__ == "__main__":
    unittest.main(verbosity=2)
