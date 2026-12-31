"""CPU image and mask operations for ComfyUI."""

from operator import index

import numpy as np
from numpy.typing import NDArray

from . import _native

__all__ = ["image_to_uint8", "grow_mask", "image_color_to_mask"]


def image_to_uint8(image: np.ndarray) -> NDArray[np.uint8]:
    """Scale HW, HWC or BHWC pixels by 255, clip and truncate in input precision.

    Returns a new C-contiguous array. Subclasses keep NumPy's own semantics.
    Do not mutate the input while this runs.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3, 4):
        raise ValueError("expected HW, HWC or BHWC image data")

    if type(image) is np.ndarray and image.flags.aligned and image.dtype in (np.float32, np.float16):
        out = np.empty(image.shape, dtype=np.uint8)
        if _native.convert(image, out):
            return out
        del out

    # Preserve NumPy's warnings and seterr policy for NaNs and overflow.
    return np.clip(255.0 * image, 0, 255).astype(np.uint8, order="C")


def grow_mask(
    mask: np.ndarray, expand: int, tapered_corners: bool = True
) -> NDArray[np.float32] | None:
    """Dilate (+) or erode (-) a binary HW mask by a pixel radius.

    True selects a diamond, False a square. Return None for soft masks or
    unsupported storage so the caller can use its original grayscale filter.
    Do not mutate the input while this runs.
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("expected a single HW mask")
    if isinstance(expand, (bool, np.bool_)):
        raise TypeError("expand must be an integer pixel radius, not a boolean")
    # No two pixels are farther apart than H + W, even with the diamond kernel.
    limit = sum(mask.shape)
    radius = max(-limit, min(index(expand), limit))
    if type(mask) is not np.ndarray or mask.dtype != np.float32:
        return None
    if not mask.flags.aligned or not mask.flags.c_contiguous:
        return None
    out = np.empty(mask.shape, dtype=np.float32)
    if _native.grow_mask(mask, out, radius, bool(tapered_corners)):
        return out
    return None


def image_color_to_mask(image: np.ndarray, color: int) -> NDArray[np.float32] | None:
    """Match a 0xRRGGBB color using nearest-even rounding. Alpha is ignored.

    Accept BHWC RGB(A) and return BHW. Return None for unsupported storage
    or NaN in RGB. Infinities clamp to 0 or 1. Do not mutate the input while this runs.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 4 or image.shape[-1] not in (3, 4):
        raise ValueError("expected a BHWC image with RGB or RGBA channels")
    color = index(color)
    if not 0 <= color <= 0xFFFFFF:
        raise ValueError("color must be in the range 0x000000 to 0xffffff")
    if type(image) is not np.ndarray or image.dtype != np.float32 or not image.flags.aligned:
        return None
    out = np.empty(image.shape[:3], dtype=np.float32)
    if _native.image_color_to_mask(image, out, color):
        return out
    return None
