use std::borrow::Cow;

use ndarray::Array2;
use numpy::{
    PyArray, PyArray2, PyArray3, PyArrayDescrMethods, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use rst_core::trajectory::dcd::FrameRange;
use rst_core::wrapping::{
    unwrap_dcd_flat, unwrap_system_in_place, unwrap_system_into, UnwrapDcdError,
};

use crate::{
    coords_cow, extract_inplace_traj_mut, extract_usize_vec, flat_traj_to_pyarray3,
    flat_traj_to_pyarray3_f32, traj_flat_cow, PyTopology,
};

fn extract_box_dimensions_f32(arr: &Bound<'_, PyUntypedArray>) -> PyResult<Vec<[f64; 3]>> {
    let box_f32: PyReadonlyArray2<'_, f32> = arr.extract()?;
    let shape = box_f32.shape();
    if shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "Expected box_dimensions shape (n_frames, 3), got ({}, {})",
            shape[0], shape[1]
        )));
    }
    if box_f32.is_c_contiguous() {
        if let Ok(slice) = box_f32.as_slice() {
            return Ok(slice
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[x, y, z]| [x as f64, y as f64, z as f64])
                .collect());
        }
    }
    let view = box_f32.as_array();
    Ok((0..shape[0])
        .map(|i| {
            [
                view[[i, 0]] as f64,
                view[[i, 1]] as f64,
                view[[i, 2]] as f64,
            ]
        })
        .collect())
}

fn traj_f32_to_flat_f64(
    py: Python<'_>,
    traj_f32: &PyReadonlyArray3<'_, f32>,
) -> PyResult<Vec<[f64; 3]>> {
    let shape = traj_f32.shape();
    if shape[2] != 3 {
        return Err(PyValueError::new_err(format!(
            "trajectory must have shape (n_frames, n_atoms, 3), got ({}, {}, {})",
            shape[0], shape[1], shape[2]
        )));
    }
    if traj_f32.is_c_contiguous() {
        if let Ok(slice) = traj_f32.as_slice() {
            return Ok(py.detach(|| {
                slice
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[x, y, z]| [x as f64, y as f64, z as f64])
                    .collect()
            }));
        }
    }
    let view = traj_f32.as_array();
    let (n_frames, n_atoms) = (shape[0], shape[1]);
    let mut buf = Vec::with_capacity(n_frames * n_atoms);
    for f in 0..n_frames {
        for a in 0..n_atoms {
            buf.push([
                view[[f, a, 0]] as f64,
                view[[f, a, 1]] as f64,
                view[[f, a, 2]] as f64,
            ]);
        }
    }
    Ok(buf)
}

/// Remove periodic boundary jumps from an in-memory trajectory.
///
/// `trajectory` `(n_frames, n_atoms, 3)` and `box_dimensions` `(n_frames, 3)`
/// use Å and return unwrapped coordinates in Å (preserving float32/float64 dtype).
/// Optional `fragment_indices` `(n_atoms,)` and/or `topology` make fragments whole in frame 0
/// and unwrap them coherently across frames.
#[pyfunction]
#[pyo3(name = "unwrap_system", signature = (trajectory, box_dimensions, fragment_indices=None, topology=None, inplace=false))]
fn unwrap_system_py<'py>(
    py: Python<'py>,
    trajectory: &Bound<'py, PyUntypedArray>,
    box_dimensions: &Bound<'py, PyUntypedArray>,
    fragment_indices: Option<&Bound<'py, PyAny>>,
    topology: Option<&PyTopology>,
    inplace: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let box_f64_guard: Option<PyReadonlyArray2<'py, f64>> =
        if box_dimensions.dtype().is_equiv_to(&numpy::dtype::<f32>(py)) {
            None
        } else {
            Some(box_dimensions.extract()?)
        };
    let box_cow: Cow<'_, [[f64; 3]]> = match &box_f64_guard {
        Some(guard) => coords_cow(guard, "box_dimensions")?,
        None => Cow::Owned(extract_box_dimensions_f32(box_dimensions)?),
    };
    let box_slice: &[[f64; 3]] = &box_cow;

    let frags = fragment_indices
        .map(|obj| extract_usize_vec(obj, "fragment_indices"))
        .transpose()?;
    let frags_slice = frags.as_deref();
    let topo_ref = topology.map(|t| &t.inner);

    let is_f32 = trajectory.dtype().is_equiv_to(&numpy::dtype::<f32>(py));

    if inplace {
        let mut traj_rw = extract_inplace_traj_mut(trajectory.as_any())?;
        let n_atoms = traj_rw.shape()[1];
        let slice_mut = traj_rw.as_slice_mut().map_err(|_| {
            PyValueError::new_err("inplace=True requires a C-contiguous writable float64 array")
        })?;
        let chunks_mut = slice_mut.as_chunks_mut::<3>().0;
        py.detach(|| unwrap_system_in_place(chunks_mut, n_atoms, box_slice, frags_slice, topo_ref))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        drop(traj_rw);
        return Ok(trajectory.as_any().clone());
    }

    if is_f32 {
        let traj_f32: PyReadonlyArray3<'py, f32> = trajectory.extract()?;
        let shape = traj_f32.shape().to_vec();
        let (n_frames, n_atoms) = (shape[0], shape[1]);
        let mut flat_f64 = traj_f32_to_flat_f64(py, &traj_f32)?;
        py.detach(|| {
            unwrap_system_in_place(&mut flat_f64, n_atoms, box_slice, frags_slice, topo_ref)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        return Ok(flat_traj_to_pyarray3_f32(py, flat_f64, n_frames, n_atoms)?.into_any());
    }

    let traj_ro: PyReadonlyArray3<'py, f64> = trajectory.extract()?;
    let shape = traj_ro.shape().to_vec();
    let (n_frames, n_atoms) = (shape[0], shape[1]);
    let traj_cow = traj_flat_cow(&traj_ro, "trajectory")?;
    let traj_slice: &[[f64; 3]] = &traj_cow;

    let out_flat = py
        .detach(|| {
            let mut out = vec![[0.0; 3]; n_frames * n_atoms];
            unwrap_system_into(
                traj_slice,
                n_atoms,
                box_slice,
                frags_slice,
                topo_ref,
                &mut out,
            )?;
            Ok::<_, rst_core::wrapping::UnwrapError>(out)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok(flat_traj_to_pyarray3(py, out_flat, n_frames, n_atoms)?.into_any())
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
    let frags_slice = frags.as_deref();
    let topo_ref = topology.map(|t| &t.inner);

    let out = py
        .detach(|| unwrap_dcd_flat(dcd_path, range, frags_slice, topo_ref))
        .map_err(|e| match e {
            UnwrapDcdError::Io(m) => PyIOError::new_err(m),
            UnwrapDcdError::Invalid(m) => PyValueError::new_err(m),
        })?;

    Ok((
        flat_traj_to_pyarray3(py, out.positions, out.n_frames, out.n_atoms)?,
        PyArray::from_owned_array(py, Array2::from(out.box_lengths)),
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unwrap_system_py, m)?)?;
    m.add_function(wrap_pyfunction!(unwrap_dcd_py, m)?)?;
    Ok(())
}
