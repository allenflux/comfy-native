use half::f16;
use numpy::ndarray::{ArrayView2, ArrayViewD, Ix2};

#[inline]
pub fn scale_f32(value: f32) -> (u8, bool) {
    let scaled = value * 255.0;
    (scaled as u8, scaled.is_finite())
}

#[inline]
pub fn scale_f16(value: f16) -> (u8, bool) {
    // NumPy rounds the product to half precision before truncating to a byte.
    let scaled = value * f16::from_f32_const(255.0);
    (scaled.to_f32() as u8, scaled.is_finite())
}

pub fn convert<T: Copy>(
    src: ArrayViewD<'_, T>,
    dst: &mut [u8],
    scale: impl Fn(T) -> (u8, bool) + Copy,
) -> bool {
    let mut valid = true;
    if let Some(values) = src.as_slice() {
        for (&v, byte) in values.iter().zip(dst) {
            let (pixel, ok) = scale(v);
            *byte = pixel;
            valid &= ok;
        }
        return valid;
    }

    if src.ndim() > 2 {
        let len = dst.len() / src.shape()[0];
        return src
            .outer_iter()
            .zip(dst.chunks_exact_mut(len))
            .all(|(part, out)| convert(part, out, scale));
    }

    let Ok(row) = src.into_dimensionality::<Ix2>() else {
        return false;
    };
    // VAE.decode moves the channel axis without interleaving the planes.
    // Read each plane one row at a time so a cropped view works too.
    if row.strides()[0] == 1 {
        match row.ncols() {
            3 => return interleave(row, dst.as_chunks_mut::<3>().0, scale),
            4 => return interleave(row, dst.as_chunks_mut::<4>().0, scale),
            _ => {}
        }
    }
    for (&v, byte) in row.iter().zip(dst) {
        let (pixel, ok) = scale(v);
        *byte = pixel;
        valid &= ok;
    }
    valid
}

fn interleave<T: Copy, const C: usize>(
    row: ArrayView2<'_, T>,
    dst: &mut [[u8; C]],
    scale: impl Fn(T) -> (u8, bool),
) -> bool {
    let mut valid = true;
    for (channel, plane) in row.columns().into_iter().enumerate() {
        let Some(values) = plane.to_slice() else {
            return false;
        };
        for (&v, pixel) in values.iter().zip(dst.iter_mut()) {
            let (byte, ok) = scale(v);
            pixel[channel] = byte;
            valid &= ok;
        }
    }
    valid
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::ndarray::{array, s};

    #[test]
    fn clip_and_truncate() {
        let pixels = array![[-1.0, 0.0, 0.5, 0.999, 1.0, 1.5]];
        let mut out = [0; 6];
        assert!(convert(pixels.view().into_dyn(), &mut out, scale_f32));
        assert_eq!(out, [0, 0, 127, 254, 255, 255]);
    }

    #[test]
    fn round_before_truncation_in_half_precision() {
        let level = f16::from_f32(1.0 / 255.0);
        assert_eq!(scale_f16(level), (1, true));
        assert_eq!(scale_f32(level.to_f32()), (0, true));
    }

    #[test]
    fn interleave_cropped_planes() {
        let planes = array![[0., 1., 0.], [0.5, 0., 0.], [1., 0.5, 0.]];
        let source = planes.slice(s![.., ..2]).reversed_axes();
        let mut out = [0; 6];
        assert!(convert(source.into_dyn(), &mut out, scale_f32));
        assert_eq!(out, [0, 127, 255, 255, 0, 127]);
    }

    #[test]
    fn exceptional_products_need_numpy() {
        assert!(!scale_f32(f32::NAN).1);
        assert!(!scale_f32(f32::MAX).1);
        assert!(!scale_f16(f16::MAX).1);
    }
}
