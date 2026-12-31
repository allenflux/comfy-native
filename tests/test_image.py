import unittest

import numpy as np

from comfy_native import _native, image_to_uint8


def reference(image):
    return np.clip(255.0 * image, 0, 255).astype(np.uint8)


class ImageConversionTests(unittest.TestCase):
    def check_pixels(self, image):
        original = image.copy()
        actual = image_to_uint8(image)
        self.assertEqual(actual.shape, image.shape)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertTrue(actual.flags.c_contiguous)
        self.assertTrue(actual.flags.writeable)
        self.assertFalse(np.shares_memory(image, actual))
        np.testing.assert_array_equal(actual, reference(image))
        np.testing.assert_array_equal(image, original)
        return actual

    def test_layouts(self):
        rng = np.random.default_rng(23)
        for dtype in (np.float16, np.float32):
            for channels in (1, 2, 3, 4):
                planar = rng.uniform(-0.5, 1.5, (2, channels, 13, 19)).astype(dtype)
                frames = np.moveaxis(planar, 1, -1)
                packed = np.ascontiguousarray(frames)
                for a in (frames, packed, frames[1], packed[0], frames[0, ..., 0],
                          frames[:, 2:-2, 1:-1], frames[:, ::-1, ::2, ::-1],
                          packed[0, ::2, ::-2], frames.swapaxes(1, 2), frames[:0],
                          frames[:, :, :0], np.broadcast_to(frames[:1], frames.shape)):
                    with self.subTest(dtype=dtype, shape=a.shape, strides=a.strides):
                        self.check_pixels(a)

    def test_byte_boundaries(self):
        for dtype in (np.float16, np.float32, np.float64):
            levels = (np.arange(256) / 255).astype(dtype)
            values = np.stack([np.nextafter(levels, dtype(-np.inf)), levels,
                               np.nextafter(levels, dtype(np.inf))])
            values.setflags(write=False)
            self.check_pixels(values)

    def test_every_float16_bit_pattern(self):
        values = np.arange(65536, dtype=np.uint16).view(np.float16)
        with np.errstate(all="ignore"):
            # Separate the two paths so a single NaN cannot mask a native mismatch.
            finite = np.isfinite(255.0 * values)
            regular = values[finite].reshape(-1, 1)
            out = np.empty(regular.shape, dtype=np.uint8)
            self.assertTrue(_native.convert(regular, out))
            np.testing.assert_array_equal(out, reference(regular))
            self.check_pixels(values[~finite].reshape(-1, 1))

    def test_numpy_error_policy(self):
        for dtype in (np.float16, np.float32):
            with np.errstate(invalid="raise", over="raise"):
                with self.assertRaises(FloatingPointError):
                    image_to_uint8(np.array([[np.nan]], dtype=dtype))
                with self.assertRaises(FloatingPointError):
                    image_to_uint8(np.array([[np.finfo(dtype).max]], dtype=dtype))
                self.check_pixels(np.array([[-np.inf, np.inf]], dtype=dtype))

    def test_unaligned_and_swapped(self):
        data = np.ndarray((3, 4), dtype=np.float32, buffer=bytearray(49), offset=1)
        data[:] = np.linspace(-0.1, 1.1, 12).reshape(3, 4)
        self.check_pixels(data)
        self.check_pixels(data.astype(data.dtype.newbyteorder()))

    def test_masked_arrays_keep_the_mask(self):
        for dtype in (np.float32, np.float64):
            image = np.ma.array([[0.5, 1.0]], mask=[[False, True]], dtype=dtype)
            actual = image_to_uint8(image)
            self.assertIsInstance(actual, np.ma.MaskedArray)
            np.testing.assert_array_equal(actual.mask, image.mask)
            self.assertEqual(actual[0, 0], 127)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            image_to_uint8([[0.5]])
        for shape in ((), (5,), (1, 1, 1, 1, 1)):
            with self.assertRaises(ValueError):
                image_to_uint8(np.empty(shape, np.float32))
        image = np.zeros((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            _native.convert(image, np.empty((3, 2), dtype=np.uint8))
        with self.assertRaises(ValueError):
            _native.convert(image, np.empty((3, 2), dtype=np.uint8).T)
