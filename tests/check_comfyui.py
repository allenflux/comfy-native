"""Compare the installed wheel with a ComfyUI checkout on PYTHONPATH."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from comfy_native import grow_mask, image_color_to_mask, image_to_uint8
from comfy.cli_args import args

# A checkout may already be using this package. Always compare to upstream.
os.environ["COMFY_NATIVE_IMAGE"] = "0"
os.environ["COMFY_NATIVE_MASK"] = "0"
args.cpu = True

from comfy_api.latest._ui import ImageSaveHelper
from comfy_extras.nodes_mask import GrowMask, ImageColorToMask
from nodes import SaveImage


class ComfyUIParity(unittest.TestCase):
    def test_binary_masks(self):
        rng = np.random.default_rng(23)
        for h, w in [(1, 3), (19, 1), (31, 43)]:
            for density in (0, 0.03, 0.5, 0.97, 1):
                masks = (rng.random((2, h, w)) < density).astype(np.float32)
                for tapered in (True, False):
                    for radius in (-12, -1, 0, 1, 12):
                        with self.subTest(shape=masks.shape, radius=radius, tapered=tapered):
                            ref = GrowMask.execute(torch.from_numpy(masks), radius, tapered)[0]
                            actual = np.stack([grow_mask(m, radius, tapered) for m in masks])
                            np.testing.assert_array_equal(ref.numpy(), actual)

    def test_color_keys(self):
        levels = (np.arange(255, dtype=np.float32) + 0.5) / 255.0
        values = np.stack([np.nextafter(levels, 0), levels, np.nextafter(levels, 1)])
        pixels = torch.from_numpy(values).unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, 3)
        for level in range(256):
            key = level * 0x010101
            ref = ImageColorToMask.execute(pixels, key)[0]
            np.testing.assert_array_equal(ref.numpy(), image_color_to_mask(pixels.numpy(), key))
        rgba = torch.rand((2, 4, 37, 53), generator=torch.Generator().manual_seed(23)).movedim(1, -1)
        rgba[:, ::2, ::2, :3] = torch.tensor([-1, 0.5, 2.0])
        rgba[:, 0, 1, :] = torch.tensor([-torch.inf, 0.5, torch.inf, torch.nan])
        for frame in (rgba, rgba.contiguous(), rgba[:, ::2, 1:], rgba[..., :3]):
            ref = ImageColorToMask.execute(frame, 0x0080FF)[0]
            np.testing.assert_array_equal(ref.numpy(), image_color_to_mask(frame.numpy(), 0x0080FF))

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
