import unittest

import numpy as np

from comfy_native import grow_mask, image_color_to_mask


def grow_reference(mask, expand, tapered):
    h, w = mask.shape
    op = np.maximum if expand > 0 else np.minimum
    for _ in range(abs(expand)):
        padded = np.pad(mask, 1, mode="edge")
        mask = op.reduce([padded[y:y+h, x:x+w] for y in range(3) for x in range(3)
                          if not tapered or y == 1 or x == 1])
    return mask


class MaskTests(unittest.TestCase):
    def check_output(self, expected, convert, source, *args):
        original = source.copy()
        actual = convert(source, *args)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.c_contiguous)
        self.assertTrue(actual.flags.writeable)
        self.assertFalse(np.shares_memory(source, actual))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(source, original)

    def test_grow_and_shrink(self):
        rng = np.random.default_rng(23)
        for shape in ((1, 1), (1, 9), (8, 1), (9, 13)):
            sparse = (rng.random(shape) < 0.1).astype(np.float32)
            corner = np.zeros(shape, np.float32)
            corner[0, 0] = 1
            for mask in (corner, 1 - corner, sparse, 1 - sparse):
                mask.setflags(write=False)
                for tapered in (True, False):
                    for expand in (-15, -2, -1, 0, 1, 2, 15):
                        with self.subTest(shape=shape, expand=expand, tapered=tapered):
                            expected = grow_reference(mask, expand, tapered)
                            self.check_output(expected, grow_mask, mask, expand, tapered)
        self.check_output(grow_reference(corner, 1, True), grow_mask, corner, 1)

    def test_integer_radius(self):
        mask = np.eye(3, dtype=np.float32)
        for tapered in (True, False):
            for radius in (2**63, 2**128, np.uint64(2**64 - 1)):
                self.check_output(np.ones_like(mask), grow_mask, mask, radius, tapered)
                self.check_output(np.zeros_like(mask), grow_mask, mask, -int(radius), tapered)
        for radius in (True, False, np.bool_(True), 1.0):
            with self.assertRaises(TypeError):
                grow_mask(mask, radius)

    def test_grow_unsupported_masks(self):
        mask = np.zeros((5, 7), np.float32)
        for view in (mask.T, mask[::-1], mask[:, ::2]):
            self.assertIsNone(grow_mask(view, 1))
        for value in (0.5, -1, 2, np.nan, np.inf, np.nextafter(np.float32(1), np.float32(0))):
            mask[-1, -1] = value
            self.assertIsNone(grow_mask(mask, 1))
            self.assertIsNone(grow_mask(mask, 0))
            self.assertIsNone(grow_mask(mask, -1, False))

    def test_zero_radius_copies_exactly(self):
        mask = np.array([[0., -0., 1.]], dtype=np.float32)
        result = grow_mask(mask, 0)
        self.assertFalse(np.shares_memory(mask, result))
        self.assertEqual(mask.tobytes(), result.tobytes())

    def test_color_layouts(self):
        rng = np.random.default_rng(23)
        rgb = np.array([0x00, 0x80, 0xFF], np.uint8)
        for channels in (3, 4):
            image = rng.uniform(-0.5, 1.5, (2, 9, 13, channels)).astype(np.float32)
            image[:, ::2, ::2, :3] = [-0.1, 0.5, 1.1]
            planar = np.moveaxis(np.ascontiguousarray(np.moveaxis(image, -1, 1)), 1, -1)
            for view in (image, planar, image[:, ::-1, 2::2], planar[::-1, 1:, ::-1],
                         image.swapaxes(1, 2), image[..., ::-1].copy()[..., ::-1],
                         np.broadcast_to(image[:1], image.shape)):
                with self.subTest(shape=view.shape, strides=view.strides):
                    rounded = np.rint(np.clip(view[..., :3], 0, 1) * 255.0)
                    self.check_output((rounded == rgb).all(-1), image_color_to_mask, view, 0x0080FF)

    def test_color_halfway_values(self):
        ties = (np.arange(255, dtype=np.float32) + 0.5) / 255.0
        values = np.stack([np.nextafter(ties, np.float32(0)), ties, np.nextafter(ties, np.float32(1))])
        image = np.broadcast_to(values[None, ..., None], (1, 3, 255, 3))
        rounded = np.rint(values * 255.0)
        for level in range(256):
            self.check_output(rounded[None] == level, image_color_to_mask, image, level * 0x010101)

    def test_nonfinite_color_and_alpha(self):
        image = np.zeros((1, 1, 3, 4), np.float32)
        image[..., 3] = [np.nan, np.inf, -np.inf]
        self.check_output(np.ones((1, 1, 3)), image_color_to_mask, image, 0)
        image[0, 0, -1, :3] = [-np.inf, 0.5, np.inf]
        self.check_output([[[0, 0, 1]]], image_color_to_mask, image, 0x0080FF)
        for channel in range(3):
            image[0, 0, -1, channel] = np.nan
            self.assertIsNone(image_color_to_mask(image, 0))
            image[0, 0, -1, channel] = 0

    def test_empty_inputs(self):
        for shape in ((0, 3), (2, 0)):
            self.check_output(np.empty(shape), grow_mask, np.empty(shape, np.float32), 2)
        for shape in ((0, 2, 3, 3), (1, 0, 3, 3), (1, 2, 0, 4)):
            self.check_output(np.empty(shape[:-1]), image_color_to_mask, np.empty(shape, np.float32), 0)

    def test_unsupported_storage(self):
        data = np.ndarray((3, 4), np.float32, buffer=bytearray(49), offset=1)
        data.fill(0)
        for mask in (data, np.ma.array(data.copy(), mask=True),
                     data.astype(data.dtype.newbyteorder()), data.astype(np.float16),
                     data.astype(np.float64), data.astype(np.uint8)):
            self.assertIsNone(grow_mask(mask, 1))
            self.assertIsNone(image_color_to_mask(mask.reshape(1, 1, 4, 3), 0))

    def test_invalid_inputs(self):
        for convert in (grow_mask, image_color_to_mask):
            with self.assertRaises(TypeError):
                convert([], 0)
            with self.assertRaises(ValueError):
                convert(np.zeros((1, 1, 3), np.float32), 0)
        for channels in (0, 1, 2, 5):
            with self.assertRaises(ValueError):
                image_color_to_mask(np.empty((1, 1, 1, channels), np.float32), 0)
        for color in (-1, 0x1000000):
            with self.assertRaises(ValueError):
                image_color_to_mask(np.zeros((1, 1, 1, 3), np.float32), color)
