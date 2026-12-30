"""Compare the installed wheel with a ComfyUI checkout on PYTHONPATH."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from comfy_native import image_to_uint8
from comfy.cli_args import args

args.cpu = True

from comfy_api.latest._ui import ImageSaveHelper
from nodes import SaveImage


class ComfyUIParity(unittest.TestCase):
    def test_saved_pixels(self):
        rng = torch.Generator().manual_seed(23)
        with tempfile.TemporaryDirectory() as folder:
            saver = SaveImage()
            saver.output_dir = folder
            for dtype in (torch.float16, torch.float32):
                for channels in (3, 4):
                    batch = torch.rand(2, channels, 35, 41, dtype=dtype, generator=rng)
                    batch = (1.5 * batch - 0.25).movedim(1, -1)
                    batch[0, :16, :16, 0] = (torch.arange(256) / 255).to(dtype).reshape(16, 16)
                    for frames in (batch, batch.contiguous(), batch[:, 1:-1, 2::2]):
                        with self.subTest(dtype=dtype, strides=frames.stride(), channels=channels):
                            actual = image_to_uint8(frames.numpy())
                            saved = saver.save_images(frames)["ui"]["images"]
                            for i, frame in enumerate(frames):
                                pil = ImageSaveHelper._convert_tensor_to_pil(frame)
                                np.testing.assert_array_equal(actual[i], np.asarray(pil))
                                with Image.open(Path(folder) / saved[i]["filename"]) as png:
                                    np.testing.assert_array_equal(actual[i], np.asarray(png))


if __name__ == "__main__":
    unittest.main()
