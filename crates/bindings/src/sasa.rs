// Historical unit exception (cf. ADR-0002): the standalone Python SASA entry
// points (`calculate_sasa*`, `compute_sasa*_from_topology`, `get_vdw_radius`)
// take coordinates, radii, and `probe_radius=1.4` in Å and return Å² so
// existing callers are not silently broken.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rst_core::element;
use rst_sasa::{vdw_radius, FrameSasa, SasaConfig, SasaModel, DEFAULT_VDW_RADIUS};

use crate::{array2_to_coords, array3_to_trajectory, PyTopology};

fn sasa_model_from_arrays(
    radii: PyReadonlyArray1<'_, f64>,
    residue_indices: PyReadonlyArray1<'_, i64>,
    config: SasaConfig,
) -> SasaModel {
    let radii_vec: Vec<f64> = radii.as_array().iter().copied().collect();
    let res_idx: Vec<usize> = residue_indices
        .as_array()
        .iter()
        .map(|&x| x as usize)
        .collect();
    SasaModel::new(&radii_vec, &res_idx, config)
}

fn frame_sasa_to_pydict<'py>(py: Python<'py>, sasa: FrameSasa) -> PyResult<Bound<'py, PyDict>> {
    let per_residue = sasa.dense_per_residue();
    let result = PyDict::new(py);
    result.set_item("per_atom", PyArray1::from_vec(py, sasa.per_atom))?;
    result.set_item("per_residue", PyArray1::from_vec(py, per_residue))?;
    result.set_item("total", sasa.total)?;
    Ok(result)
}

fn trajectory_sasa_to_pydict<'py>(
    py: Python<'py>,
    frames: Vec<FrameSasa>,
) -> PyResult<Bound<'py, PyDict>> {
    let n_frames = frames.len();
    let n_atoms = frames.first().map_or(0, |f| f.per_atom.len());

    let mut all_per_atom = Vec::with_capacity(n_frames * n_atoms);
    let mut per_residue_list = Vec::with_capacity(n_frames);
    let mut totals = Vec::with_capacity(n_frames);

    for frame in frames {
        all_per_atom.extend_from_slice(&frame.per_atom);
        totals.push(frame.total);
        let frame_dict = PyDict::new(py);
        for (k, v) in frame.per_residue {
            frame_dict.set_item(k, v)?;
        }
        per_residue_list.push(frame_dict);
    }

    let result = PyDict::new(py);
    result.set_item("per_atom", PyArray1::from_vec(py, all_per_atom))?;
    result.set_item("per_residue", PyList::new(py, &per_residue_list)?)?;
    result.set_item("total", PyArray1::from_vec(py, totals))?;
    Ok(result)
}

fn vdw_radius_from_symbol(symbol: &str) -> f64 {
    element::from_symbol(symbol)
        .and_then(vdw_radius)
        .unwrap_or(DEFAULT_VDW_RADIUS)
}

#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960))]
fn calculate_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    frame_sasa_to_pydict(py, model.evaluate(&coords))
}

#[pyfunction]
#[pyo3(signature = (trajectory, radii, residue_indices, probe_radius=1.4, n_sphere_points=960))]
fn calculate_sasa_trajectory<'py>(
    py: Python<'py>,
    trajectory: PyReadonlyArray3<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let traj = array3_to_trajectory(&trajectory.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    trajectory_sasa_to_pydict(py, model.evaluate_trajectory(&traj))
}

#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960))]
fn calculate_residue_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    Ok(PyArray1::from_vec(py, model.per_residue(&coords)))
}

#[pyfunction]
#[pyo3(signature = (coordinates, radii, probe_radius=1.4, n_sphere_points=960))]
fn calculate_total_sasa(
    coordinates: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<f64> {
    let coords = array2_to_coords(&coordinates.as_array());
    let radii_vec: Vec<f64> = radii.as_array().iter().copied().collect();
    let model = SasaModel::from_radii(
        &radii_vec,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    Ok(model.total(&coords))
}

/// Calculate SASA using topology for radii and residue mapping.
///
/// This is a convenience function that extracts radii and residue indices
/// from the topology automatically.
#[pyfunction]
#[pyo3(name = "compute_sasa_from_topology", signature = (topology, coordinates, probe_radius=1.4, n_sphere_points=960))]
fn compute_sasa_from_topology_py<'py>(
    py: Python<'py>,
    topology: &PyTopology,
    coordinates: PyReadonlyArray2<'py, f64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let model = SasaModel::from_topology(
        &topology.inner,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    frame_sasa_to_pydict(py, model.evaluate(&coords))
}

/// Calculate SASA over a trajectory using topology for radii and residue mapping.
///
/// This is a convenience function that extracts radii and residue indices
/// from the topology automatically.
#[pyfunction]
#[pyo3(name = "compute_sasa_trajectory_from_topology", signature = (topology, trajectory, probe_radius=1.4, n_sphere_points=960))]
fn compute_sasa_trajectory_from_topology_py<'py>(
    py: Python<'py>,
    topology: &PyTopology,
    trajectory: PyReadonlyArray3<'py, f64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let traj = array3_to_trajectory(&trajectory.as_array());
    let model = SasaModel::from_topology(
        &topology.inner,
        SasaConfig {
            probe_radius,
            n_sphere_points,
        },
    );
    trajectory_sasa_to_pydict(py, model.evaluate_trajectory(&traj))
}

#[pyfunction]
#[pyo3(name = "get_vdw_radius")]
fn get_vdw_radius_py(element: &str) -> f64 {
    vdw_radius_from_symbol(element)
}

#[pyfunction]
fn get_radii_array<'py>(py: Python<'py>, elements: Vec<String>) -> Bound<'py, PyArray1<f64>> {
    let radii: Vec<f64> = elements.iter().map(|e| vdw_radius_from_symbol(e)).collect();
    PyArray1::from_vec(py, radii)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(calculate_sasa, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_sasa_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_residue_sasa, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_total_sasa, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sasa_from_topology_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        compute_sasa_trajectory_from_topology_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(get_vdw_radius_py, m)?)?;
    m.add_function(wrap_pyfunction!(get_radii_array, m)?)?;
    Ok(())
}
