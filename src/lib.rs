use half::f16;
use numpy::{PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod image;
mod mask;

#[derive(FromPyObject)]
enum Pixels<'py> {
    F32(PyReadonlyArrayDyn<'py, f32>),
    F16(PyReadonlyArrayDyn<'py, f16>),
}

/// Return false when NumPy needs to handle an exceptional floating-point value.
#[pyfunction]
fn convert(
    py: Python<'_>,
    image: Pixels<'_>,
    mut output: PyReadwriteArrayDyn<'_, u8>,
) -> PyResult<bool> {
    let input = match &image {
        Pixels::F32(a) => a.as_untyped(),
        Pixels::F16(a) => a.as_untyped(),
    };
    if !input.is_aligned() || !(2..=4).contains(&input.ndim()) || input.shape() != output.shape() {
        return Err(PyValueError::new_err(
            "Expected an aligned image and matching output shape",
        ));
    }
    if !output.is_c_contiguous() {
        return Err(PyValueError::new_err("Expected C-contiguous output"));
    }
    let dst = output.as_slice_mut()?;
    if dst.is_empty() {
        return Ok(true);
    }
    match image {
        Pixels::F32(a) => {
            let src = a.as_array();
            Ok(py.detach(|| image::convert(src, dst, image::scale_f32)))
        }
        Pixels::F16(a) => {
            let src = a.as_array();
            Ok(py.detach(|| image::convert(src, dst, image::scale_f16)))
        }
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(convert, module)?)?;
    module.add_function(wrap_pyfunction!(mask::grow_mask, module)?)?;
    module.add_function(wrap_pyfunction!(mask::image_color_to_mask, module)?)
}
