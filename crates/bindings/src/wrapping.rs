use ndarray::Array2;
use numpy::{
    PyArray2, PyArray3, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use rst_core::trajectory::dcd::FrameRange;
use rst_core::wrapping::{unwrap_dcd, unwrap_system, UnwrapDcdError};

use crate::{
    array2_to_coords, array3_to_trajectory, box_lengths_angstrom_to_nm, coords_angstrom_to_nm,
    trajectory_to_array3,
};

fn extract_f32_or_f64<'py, D: ndarray::Dimension>(
    py: Python<'py>,
    arr: &Bound<'py, numpy::PyUntypedArray>,
) -> PyResult<(numpy::PyReadonlyArray<'py, f64, D>, bool)> {
    let is_f32 = arr.dtype().is_equiv_to(&numpy::dtype::<f32>(py));
    let extracted = if is_f32 {
        arr.call_method1("astype", (numpy::dtype::<f64>(py),))?
            .extract()?
    } else {
        arr.extract()?
    };
    Ok((extracted, is_f32))
}

#[pyfunction]
#[pyo3(name = "unwrap_system", signature = (trajectory, box_dimensions, fragment_indices=None))]
fn unwrap_system_py<'py>(
    py: Python<'py>,
    trajectory: &Bound<'py, numpy::PyUntypedArray>,
    box_dimensions: &Bound<'py, numpy::PyUntypedArray>,
    #[allow(unused_variables)] fragment_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (traj_f64, is_f32): (PyReadonlyArray3<'py, f64>, bool) =
        extract_f32_or_f64(py, trajectory)?;
    let (box_f64, _): (PyReadonlyArray2<'py, f64>, bool) = extract_f32_or_f64(py, box_dimensions)?;

    let traj_arr = traj_f64.as_array();
    let box_arr = box_f64.as_array();
    if box_arr.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "Expected box_dimensions shape (n_frames, 3), got ({}, {})",
            box_arr.shape()[0],
            box_arr.shape()[1]
        )));
    }

    let traj_vec = array3_to_trajectory(&traj_arr);
    let box_vec = array2_to_coords(&box_arr);

    let unwrapped = unwrap_system(&traj_vec, &box_vec).map_err(PyValueError::new_err)?;

    let result_f64 = trajectory_to_array3(&unwrapped).to_pyarray(py);

    if is_f32 {
        let result_f32 = result_f64.call_method1("astype", (numpy::dtype::<f32>(py),))?;
        Ok(result_f32)
    } else {
        Ok(result_f64.into_any())
    }
}

/// Unwrap a DCD trajectory to remove periodic boundary artifacts.
///
/// Reads coordinates and box dimensions directly from the DCD file,
/// performs unwrapping, and returns the unwrapped trajectory.
///
/// # Arguments
/// * `dcd_path` - Path to the DCD trajectory file
/// * `start_frame` - First frame to read (0-indexed, default 0)
/// * `end_frame` - Last frame to read (exclusive, default all frames)
/// * `stride` - Read every Nth frame (default 1)
///
/// # Returns
/// Tuple of (unwrapped_trajectory, box_dimensions) as numpy arrays
#[pyfunction]
#[pyo3(name = "unwrap_dcd", signature = (dcd_path, start_frame=0, end_frame=None, stride=1))]
fn unwrap_dcd_py<'py>(
    py: Python<'py>,
    dcd_path: &str,
    start_frame: usize,
    end_frame: Option<usize>,
    stride: usize,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray2<f64>>)> {
    let range = FrameRange {
        start: start_frame,
        end: end_frame,
        stride,
    };
    let out = unwrap_dcd(dcd_path, range).map_err(|e| match e {
        UnwrapDcdError::Io(m) => PyIOError::new_err(m),
        UnwrapDcdError::Invalid(m) => PyValueError::new_err(m),
    })?;

    let unwrapped_nm: Vec<Vec<[f64; 3]>> = out
        .positions
        .iter()
        .map(|f| coords_angstrom_to_nm(f))
        .collect();
    let box_nm: Vec<[f64; 3]> = out
        .box_lengths
        .iter()
        .map(box_lengths_angstrom_to_nm)
        .collect();

    Ok((
        trajectory_to_array3(&unwrapped_nm).to_pyarray(py),
        Array2::from(box_nm).to_pyarray(py),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unwrap_system_py, m)?)?;
    m.add_function(wrap_pyfunction!(unwrap_dcd_py, m)?)?;
    Ok(())
}
