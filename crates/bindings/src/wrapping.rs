use ndarray::Array2;
use numpy::{
    PyArray2, PyArray3, PyArrayDescrMethods, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use rst_core::trajectory::dcd::FrameRange;
use rst_core::wrapping::{unwrap_dcd, unwrap_system, UnwrapDcdError};

use crate::{
    array2_to_coords, array3_to_trajectory, extract_usize_vec, trajectory_to_array3, PyTopology,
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

/// Remove periodic boundary jumps from an in-memory trajectory.
///
/// `trajectory` `(n_frames, n_atoms, 3)` and `box_dimensions` `(n_frames, 3)`
/// use Å and return unwrapped coordinates in Å (preserving float32/float64 dtype).
/// Optional `fragment_indices` `(n_atoms,)` and/or `topology` make fragments whole in frame 0
/// and unwrap them coherently across frames.
#[pyfunction]
#[pyo3(name = "unwrap_system", signature = (trajectory, box_dimensions, fragment_indices=None, topology=None))]
fn unwrap_system_py<'py>(
    py: Python<'py>,
    trajectory: &Bound<'py, numpy::PyUntypedArray>,
    box_dimensions: &Bound<'py, numpy::PyUntypedArray>,
    fragment_indices: Option<&Bound<'py, PyAny>>,
    topology: Option<&PyTopology>,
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

    let frags = fragment_indices
        .map(|obj| extract_usize_vec(obj, "fragment_indices"))
        .transpose()?;

    let traj_vec = array3_to_trajectory(&traj_arr);
    let box_vec = array2_to_coords(&box_arr);

    let unwrapped = unwrap_system(
        &traj_vec,
        &box_vec,
        frags.as_deref(),
        topology.map(|t| &t.inner),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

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
/// Optional `fragment_indices` `(n_atoms,)` and/or `topology` reconstruct broken covalent
/// Fragments in the initial frame and unwrap multi-atom Fragments coherently across frames.
#[pyfunction]
#[pyo3(name = "unwrap_dcd", signature = (dcd_path, start_frame=0, end_frame=None, stride=1, fragment_indices=None, topology=None))]
fn unwrap_dcd_py<'py>(
    py: Python<'py>,
    dcd_path: &str,
    start_frame: usize,
    end_frame: Option<usize>,
    stride: usize,
    fragment_indices: Option<&Bound<'py, PyAny>>,
    topology: Option<&PyTopology>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray2<f64>>)> {
    let range = FrameRange {
        start: start_frame,
        end: end_frame,
        stride,
    };
    let frags = fragment_indices
        .map(|obj| extract_usize_vec(obj, "fragment_indices"))
        .transpose()?;
    let out = unwrap_dcd(
        dcd_path,
        range,
        frags.as_deref(),
        topology.map(|t| &t.inner),
    )
    .map_err(|e| match e {
        UnwrapDcdError::Io(m) => PyIOError::new_err(m),
        UnwrapDcdError::Invalid(m) => PyValueError::new_err(m),
    })?;

    Ok((
        trajectory_to_array3(&out.positions).to_pyarray(py),
        Array2::from(out.box_lengths).to_pyarray(py),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unwrap_system_py, m)?)?;
    m.add_function(wrap_pyfunction!(unwrap_dcd_py, m)?)?;
    Ok(())
}
