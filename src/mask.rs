use numpy::ndarray::{ArrayView4, Axis};
use numpy::{
    PyReadonlyArray2, PyReadonlyArray4, PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[inline]
fn neighbor<const SQUARE: bool>(row: &[f32], x: usize) -> f32 {
    let mut d = row[x];
    if SQUARE {
        if x > 0 {
            d = d.min(row[x - 1]);
        }
        if x + 1 < row.len() {
            d = d.min(row[x + 1]);
        }
    }
    d
}

// Binary dilation thresholds the distance to the nearest one. Erosion uses
// the same transform with zeros as seeds and the result inverted. The cross
// kernel uses Manhattan distance, the square kernel allows diagonal steps.
fn grow<const SQUARE: bool>(src: &[f32], dst: &mut [f32], width: usize, expand: i64) -> bool {
    if src.is_empty() {
        return true;
    }
    if expand == 0 {
        dst.copy_from_slice(src);
        return src.iter().all(|&v| v == 0.0 || v == 1.0);
    }
    let height = src.len() / width;
    let erode = expand < 0;
    let seed = if erode { 0.0 } else { 1.0 };
    let radius = expand.unsigned_abs();
    // The output doubles as our only scratch buffer. Distances up to and
    // including radius + 1 must be exactly representable in float32.
    if radius >= 1 << 24 && width + height > 1 << 24 {
        return false;
    }
    for (y, input) in src.chunks_exact(width).enumerate() {
        let (before, tail) = dst.split_at_mut(y * width);
        let row = &mut tail[..width];
        let mut left = f32::INFINITY;
        for (x, &v) in input.iter().enumerate() {
            if v != 0.0 && v != 1.0 {
                return false;
            }
            if v == seed {
                left = 0.0;
            } else {
                if y > 0 {
                    left = left.min(neighbor::<SQUARE>(&before[before.len() - width..], x));
                }
                left += 1.0;
            }
            row[x] = left;
        }
    }
    for y in (0..height).rev() {
        let (head, below) = dst.split_at_mut((y + 1) * width);
        let row = &mut head[y * width..];
        let mut right = f32::INFINITY;
        for x in (0..width).rev() {
            if !below.is_empty() {
                right = right.min(neighbor::<SQUARE>(&below[..width], x));
            }
            right = row[x].min(right + 1.0);
            row[x] = right;
        }
    }
    for d in dst {
        *d = if (*d <= radius as f32) ^ erode {
            1.0
        } else {
            0.0
        };
    }
    true
}

#[pyfunction]
pub fn grow_mask(
    py: Python<'_>,
    mask: PyReadonlyArray2<'_, f32>,
    mut output: PyReadwriteArray2<'_, f32>,
    expand: i64,
    tapered_corners: bool,
) -> PyResult<bool> {
    if mask.shape() != output.shape()
        || !mask.is_c_contiguous()
        || !output.is_c_contiguous()
        || !mask.is_aligned()
        || !output.is_aligned()
    {
        return Err(PyValueError::new_err(
            "Expected matching C-contiguous HW arrays",
        ));
    }
    let width = mask.shape()[1];
    let src = mask.as_slice()?;
    let dst = output.as_slice_mut()?;
    Ok(py.detach(|| {
        if tapered_corners {
            grow::<false>(src, dst, width, expand)
        } else {
            grow::<true>(src, dst, width, expand)
        }
    }))
}

#[inline]
fn channel(value: f32) -> f32 {
    (value.clamp(0.0, 1.0) * 255.0).round_ties_even()
}

#[inline]
fn matches(rgb: [f32; 3], target: [f32; 3], result: &mut f32) -> bool {
    let [r, g, b] = rgb;
    let hit = (channel(r) == target[0]) & (channel(g) == target[1]) & (channel(b) == target[2]);
    *result = if hit { 1.0 } else { 0.0 };
    !(r.is_nan() | g.is_nan() | b.is_nan())
}

fn packed_mask<const C: usize>(src: &[f32], dst: &mut [f32], target: [f32; 3]) -> bool {
    let mut valid = true;
    for (p, out) in src.as_chunks::<C>().0.iter().zip(dst) {
        valid &= matches([p[0], p[1], p[2]], target, out);
    }
    valid
}

fn color_mask(src: ArrayView4<'_, f32>, dst: &mut [f32], color: u32) -> bool {
    let target = [
        (color >> 16) as f32,
        ((color >> 8) & 255) as f32,
        (color & 255) as f32,
    ];
    if let Some(packed) = src.as_slice() {
        return if src.shape()[3] == 3 {
            packed_mask::<3>(packed, dst, target)
        } else {
            packed_mask::<4>(packed, dst, target)
        };
    }
    // Iterate frames independently so a batched BCHW -> BHWC view can
    // still read three contiguous channel planes without copying the input.
    let mut valid = true;
    let pixels = src.shape()[1] * src.shape()[2];
    for (frame, mask) in src.outer_iter().zip(dst.chunks_exact_mut(pixels)) {
        let r = frame.index_axis(Axis(2), 0);
        let g = frame.index_axis(Axis(2), 1);
        let b = frame.index_axis(Axis(2), 2);
        if let (Some(r), Some(g), Some(b)) = (r.as_slice(), g.as_slice(), b.as_slice()) {
            for (i, out) in mask.iter_mut().enumerate() {
                valid &= matches([r[i], g[i], b[i]], target, out);
            }
        } else {
            for (((&red, &green), &blue), out) in r.iter().zip(&g).zip(&b).zip(mask) {
                valid &= matches([red, green, blue], target, out);
            }
        }
    }
    valid
}

#[pyfunction]
pub fn image_color_to_mask(
    py: Python<'_>,
    image: PyReadonlyArray4<'_, f32>,
    mut output: PyReadwriteArray3<'_, f32>,
    color: u32,
) -> PyResult<bool> {
    if !image.is_aligned()
        || !matches!(image.shape()[3], 3 | 4)
        || &image.shape()[..3] != output.shape()
        || !output.is_c_contiguous()
        || !output.is_aligned()
        || color > 0xffffff
    {
        return Err(PyValueError::new_err(
            "Expected aligned RGB(A), matching BHW output and 24-bit color",
        ));
    }
    if output.is_empty() {
        return Ok(true);
    }
    let src = image.as_array();
    let dst = output.as_slice_mut()?;
    Ok(py.detach(|| color_mask(src, dst, color)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::array;

    #[test]
    fn kernels_differ_at_corners() {
        let src = [0., 0., 0., 0., 1., 0., 0., 0., 0.];
        let mut dst = [0.; 9];
        assert!(grow::<false>(&src, &mut dst, 3, 1));
        assert_eq!(dst, [0., 1., 0., 1., 1., 1., 0., 1., 0.]);
        assert!(grow::<true>(&src, &mut dst, 3, 1));
        assert_eq!(dst, [1.; 9]);
    }

    #[test]
    fn erosion_ignores_outside_and_rejects_soft_masks() {
        let mut dst = [0.; 3];
        assert!(grow::<false>(&[1.; 3], &mut dst, 1, -500));
        assert_eq!(dst, [1.; 3]);
        assert!(!grow::<false>(&[0., 1., 0.5], &mut dst, 3, -1));
    }

    #[test]
    fn infinities_clamp_but_nan_needs_torch() {
        let mut dst = 0.;
        assert!(matches(
            [f32::NEG_INFINITY, 0.5, f32::INFINITY],
            [0., 128., 255.],
            &mut dst
        ));
        assert_eq!(dst, 1.);
        assert!(!matches([0., 0., f32::NAN], [0.; 3], &mut dst));
    }

    #[test]
    fn rounds_to_even_and_ignores_alpha() {
        let image = array![[[[0.5, 2.5 / 255., 1.2, f32::NAN], [0., 0., 0., 1.]]]];
        let mut dst = [0.; 2];
        assert!(color_mask(image.view(), &mut dst, 0x8002ff));
        assert_eq!(dst, [1., 0.]);
    }
}
