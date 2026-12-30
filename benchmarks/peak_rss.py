"""Measure process peak RSS before and after one CPU conversion on macOS or Linux."""

import hashlib
import resource
import subprocess
import sys
from statistics import median

import numpy as np

from comfy_native import image_to_uint8
from image import reference


def peak_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def measure(convert):
    rng = np.random.default_rng(23)
    image = np.moveaxis(rng.random((3, 2160, 3840), dtype=np.float32), 0, -1)
    before = peak_mib()
    pixels = convert(image)
    after = peak_mib()

    if pixels.shape != image.shape or pixels.dtype != np.uint8:
        raise AssertionError("Expected uint8 pixels with the input shape")
    digest = hashlib.sha256()
    for row in pixels:
        digest.update(row.tobytes(order="C"))
    print(before, after, digest.hexdigest())


def summary(values):
    return f"{median(values):6.2f} [{min(values):6.2f}, {max(values):6.2f}]"


def main():
    samples = {"NumPy": [], "Rust": []}
    hashes = set()
    for _ in range(7):
        for name, runs in samples.items():
            cmd = [sys.executable, "-B", __file__, name]
            before, after, digest = subprocess.check_output(cmd, text=True).split()
            runs.append((float(before), float(after)))
            hashes.add(digest)
    if len(hashes) != 1:
        raise AssertionError("Pixel hashes differ between runs")

    print("3840x2160 RGB float32 CHW→HWC, 7 fresh processes per method")
    print("Peak RSS in MiB, median [min, max]")
    print(f"{'Method':8} {'Before':25} {'After':25} Increase")
    for name, runs in samples.items():
        before, after = zip(*runs)
        increase = [end - start for start, end in runs]
        print(f"{name:8} {summary(before):25} {summary(after):25} {summary(increase)}")
    print(f"All 14 outputs match SHA-256 {hashes.pop()}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        measure({"NumPy": reference, "Rust": image_to_uint8}[sys.argv[1]])
