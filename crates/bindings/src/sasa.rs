use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rst_sasa::{vdw_radius_from_symbol, FrameSasa, SasaConfig, SasaMode, SasaModel};

use crate::{
    array2_to_coords, array3_to_trajectory, extract_atom_target, extract_optional_fragment_target,
    extract_usize_vec, PyTopology,
};

fn to_f64_vec(arr: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    arr.as_array().iter().copied().collect()
}

fn sasa_model_from_arrays(
    radii: PyReadonlyArray1<'_, f64>,
    residue_indices: PyReadonlyArray1<'_, i64>,
    atom_indices: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    config: SasaConfig,
) -> PyResult<SasaModel> {
    let radii_vec = to_f64_vec(radii);
    let res_idx: Vec<usize> = residue_indices
        .as_array()
        .iter()
        .map(|&x| x as usize)
        .collect();
    let model = SasaModel::new(&radii_vec, &res_idx, config);
    apply_array_subset(model, atom_indices, in_context)
}

fn apply_array_subset(
    model: SasaModel,
    atom_indices: Option<&Bound<'_, PyAny>>,
    in_context: bool,
) -> PyResult<SasaModel> {
    let Some(atoms_obj) = atom_indices else {
        return Ok(model);
    };
    let atoms = extract_usize_vec(atoms_obj, "atom_indices")?;
    let mode = if in_context {
        SasaMode::InContext {
            context_atoms: None,
        }
    } else {
        SasaMode::Isolated
    };
    model
        .with_subset(&atoms, mode)
        .map_err(PyValueError::new_err)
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

/// Compute per-atom, per-residue, and total SASA in Å² for `coordinates` `(n_atoms, 3)`,
/// `radii` `(n_atoms,)`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, atom_indices=None, in_context=false))]
fn calculate_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    atom_indices: Option<&Bound<'py, PyAny>>,
    in_context: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        atom_indices,
        in_context,
        SasaConfig::new(probe_radius, n_sphere_points),
    )?;
    let sasa = model.try_evaluate(&coords).map_err(PyValueError::new_err)?;
    frame_sasa_to_pydict(py, sasa)
}

/// Compute SASA in Å² across a `trajectory` `(n_frames, n_atoms, 3)` with `radii` and
/// `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (trajectory, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, atom_indices=None, in_context=false))]
fn calculate_sasa_trajectory<'py>(
    py: Python<'py>,
    trajectory: PyReadonlyArray3<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    atom_indices: Option<&Bound<'py, PyAny>>,
    in_context: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let traj = array3_to_trajectory(&trajectory.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        atom_indices,
        in_context,
        SasaConfig::new(probe_radius, n_sphere_points),
    )?;
    let frames = model
        .try_evaluate_trajectory(&traj)
        .map_err(PyValueError::new_err)?;
    trajectory_sasa_to_pydict(py, frames)
}

/// Compute dense per-residue SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, atom_indices=None, in_context=false))]
fn calculate_residue_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    atom_indices: Option<&Bound<'py, PyAny>>,
    in_context: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let model = sasa_model_from_arrays(
        radii,
        residue_indices,
        atom_indices,
        in_context,
        SasaConfig::new(probe_radius, n_sphere_points),
    )?;
    let sasa = model.try_evaluate(&coords).map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, sasa.dense_per_residue()))
}

/// Compute total SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, probe_radius=1.4, n_sphere_points=960, atom_indices=None, in_context=false))]
fn calculate_total_sasa(
    coordinates: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    probe_radius: f64,
    n_sphere_points: usize,
    atom_indices: Option<&Bound<'_, PyAny>>,
    in_context: bool,
) -> PyResult<f64> {
    let coords = array2_to_coords(&coordinates.as_array());
    let radii_vec = to_f64_vec(radii);
    let model = apply_array_subset(
        SasaModel::from_radii(&radii_vec, SasaConfig::new(probe_radius, n_sphere_points)),
        atom_indices,
        in_context,
    )?;
    Ok(model
        .try_evaluate(&coords)
        .map_err(PyValueError::new_err)?
        .total)
}

/// Calculate SASA in Å² using topology radii and residue mapping (`coordinates` and
/// `probe_radius` in Å), optionally restricted to a fragment in isolated or in-context mode.
#[pyfunction]
#[pyo3(name = "compute_sasa_from_topology", signature = (topology, coordinates, probe_radius=1.4, n_sphere_points=960, selection=None, residue_indices=None, in_context=false, context=None))]
fn compute_sasa_from_topology_py<'py>(
    py: Python<'py>,
    topology: &PyTopology,
    coordinates: PyReadonlyArray2<'py, f64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    residue_indices: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let target = extract_optional_fragment_target(selection, residue_indices)?;
    let ctx = context
        .map(|c| extract_atom_target(c, "context"))
        .transpose()?;
    let model = SasaModel::from_topology_selection(
        &topology.inner,
        target.as_ref(),
        in_context,
        ctx.as_ref(),
        Some(&coords),
        SasaConfig::new(probe_radius, n_sphere_points),
    )
    .map_err(PyValueError::new_err)?;
    let sasa = model.try_evaluate(&coords).map_err(PyValueError::new_err)?;
    frame_sasa_to_pydict(py, sasa)
}

/// Calculate SASA in Å² over a `trajectory` `(n_frames, n_atoms, 3)` in Å using topology
/// radii and residue mapping (`probe_radius` in Å), optionally restricted to a fragment.
#[pyfunction]
#[pyo3(name = "compute_sasa_trajectory_from_topology", signature = (topology, trajectory, probe_radius=1.4, n_sphere_points=960, selection=None, residue_indices=None, in_context=false, context=None))]
fn compute_sasa_trajectory_from_topology_py<'py>(
    py: Python<'py>,
    topology: &PyTopology,
    trajectory: PyReadonlyArray3<'py, f64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    residue_indices: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let traj = array3_to_trajectory(&trajectory.as_array());
    let target = extract_optional_fragment_target(selection, residue_indices)?;
    let ctx = context
        .map(|c| extract_atom_target(c, "context"))
        .transpose()?;
    let ref_coords = traj.first().map(|f| f.as_slice());
    let model = SasaModel::from_topology_selection(
        &topology.inner,
        target.as_ref(),
        in_context,
        ctx.as_ref(),
        ref_coords,
        SasaConfig::new(probe_radius, n_sphere_points),
    )
    .map_err(PyValueError::new_err)?;
    let frames = model
        .try_evaluate_trajectory(&traj)
        .map_err(PyValueError::new_err)?;
    trajectory_sasa_to_pydict(py, frames)
}

/// Return the Bondi van der Waals radius in Å for an element symbol (case-insensitive).
#[pyfunction]
#[pyo3(name = "get_vdw_radius")]
fn get_vdw_radius_py(element: &str) -> f64 {
    vdw_radius_from_symbol(element)
}

/// Return Bondi van der Waals radii in Å for a sequence of element symbols.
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
