"""Measure CPU conversion only. Inputs and PNG encoding are outside the timer."""

import statistics
import time
import tracemalloc

import numpy as np

from comfy_native import image_to_uint8


def reference(image):
    scaled = 255.0 * image
    return np.clip(scaled, 0, 255).astype(np.uint8)


def measure(convert, image):
    tracemalloc.start()
    convert(image)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    times = []
    for _ in range(11):
        start = time.perf_counter()
        convert(image)
        times.append(time.perf_counter() - start)
    return f"{statistics.median(times) * 1000:7.2f} ms {peak / 2**20:6.1f} MiB"


def main():
    rng = np.random.default_rng(23)
    print("CPU RGB, 11 runs, median and traced peak excluding input")
    print(f"{'Input':31} {'NumPy':23} Rust")
    for width, height in ((1920, 1080), (3840, 2160)):
        for dtype in (np.float32, np.float16):
            for layout in ("HWC", "CHW→HWC"):
                shape = (height, width, 3) if layout == "HWC" else (3, height, width)
                image = rng.random(shape, dtype=np.float32).astype(dtype, copy=False)
                if layout != "HWC":
                    image = np.moveaxis(image, 0, -1)
                np.testing.assert_array_equal(reference(image), image_to_uint8(image))
                label = f"{width}x{height} {image.dtype} {layout}"
                print(f"{label:31} {measure(reference, image)}   {measure(image_to_uint8, image)}")


if __name__ == "__main__":
    main()
