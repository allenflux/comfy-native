"""Time CPU conversion, Pillow construction and in-memory PNG encoding."""

from io import BytesIO
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from comfy_native import image_to_uint8
from image import reference


def encode(convert, image):
    stream = BytesIO()
    start = perf_counter()
    pixels = convert(image)
    Image.fromarray(pixels).save(stream, format="PNG", compress_level=4)
    elapsed = perf_counter() - start
    return elapsed * 1000, stream.getvalue()


def main():
    rng = np.random.default_rng(23)
    image = np.moveaxis(rng.random((3, 2160, 3840), dtype=np.float32), 0, -1)
    _, expected = encode(reference, image)
    _, actual = encode(image_to_uint8, image)
    with Image.open(BytesIO(actual)) as png:
        np.testing.assert_array_equal(np.asarray(png), reference(image))

    timings = {reference: [], image_to_uint8: []}
    for i in range(7):
        for convert in (reversed(timings) if i % 2 else timings):
            elapsed, data = encode(convert, image)
            if data != expected:
                raise AssertionError("Encoded PNG bytes differ from the NumPy baseline")
            timings[convert].append(elapsed)

    before, after = map(median, timings.values())
    print(f"NumPy {before:.2f} ms   Rust {after:.2f} ms   Change {(after / before - 1):+.2%}")
    print(f"All 14 PNGs match the reference ({len(expected):,} bytes each)")


if __name__ == "__main__":
    main()
