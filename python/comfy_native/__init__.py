"""CPU image operations for ComfyUI."""

import numpy as np
from numpy.typing import NDArray

from . import _native

__all__ = ["image_to_uint8"]


def image_to_uint8(image: np.ndarray) -> NDArray[np.uint8]:
    """Scale HW, HWC or BHWC pixels by 255, clip and truncate in input precision.

    Returns a new C-contiguous array. Do not mutate the input while this runs.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3, 4):
        raise ValueError("expected HW, HWC or BHWC image data")

    if image.flags.aligned and image.dtype in (np.float32, np.float16):
        out = np.empty(image.shape, dtype=np.uint8)
        if _native.convert(image, out):
            return out
        del out

    # Preserve NumPy's warnings and seterr policy for NaNs and overflow.
    return np.clip(255.0 * image, 0, 255).astype(np.uint8, order="C")
