use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rst_sasa::{
    compute_sasa_from_topology, compute_sasa_trajectory_from_topology, evaluate_sasa,
    evaluate_sasa_trajectory, vdw_radius_from_symbol, ArrayTarget, FrameSasa, SasaConfig, SasaMode,
    TopologySasaMode,
};

use crate::{
    array2_to_coords, array3_to_trajectory, extract_atom_target, extract_optional_subset_selection,
    extract_usize_vec, PySelection, PyTopology,
};

fn to_f64_vec(arr: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    arr.as_array().iter().copied().collect()
}

fn extract_array_atoms(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(sel) = obj.extract::<PyRef<PySelection>>() {
        Ok(sel.inner.indices.clone())
    } else {
        extract_usize_vec(obj, name)
    }
}

fn extract_array_target_and_mode(
    selection: Option<&Bound<'_, PyAny>>,
    atom_indices: Option<&Bound<'_, PyAny>>,
    target_residues: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<ArrayTarget>, SasaMode)> {
    let target_count = usize::from(selection.is_some())
        + usize::from(atom_indices.is_some())
        + usize::from(target_residues.is_some());
    if target_count > 1 {
        return Err(PyValueError::new_err(
            "Pass at most one of 'selection', 'atom_indices', or 'target_residues'",
        ));
    }
    let ctx_atoms = context
        .map(|c| extract_array_atoms(c, "context"))
        .transpose()?;
    let mode = SasaMode::from_options(in_context, ctx_atoms).map_err(PyValueError::new_err)?;

    let target = if let Some(sel) = selection {
        Some(ArrayTarget::Atoms(extract_array_atoms(sel, "selection")?))
    } else if let Some(atoms) = atom_indices {
        Some(ArrayTarget::Atoms(extract_array_atoms(
            atoms,
            "atom_indices",
        )?))
    } else if let Some(res) = target_residues {
        Some(ArrayTarget::Residues(extract_usize_vec(
            res,
            "target_residues",
        )?))
    } else {
        None
    };

    Ok((target, mode))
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
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, atom_indices=None, target_residues=None, in_context=false, context=None))]
fn calculate_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    atom_indices: Option<&Bound<'py, PyAny>>,
    target_residues: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let radii_vec = to_f64_vec(radii);
    let res_vec = extract_usize_vec(residue_indices.as_any(), "residue_indices")?;
    let (target, mode) = extract_array_target_and_mode(
        selection,
        atom_indices,
        target_residues,
        in_context,
        context,
    )?;
    let sasa = evaluate_sasa(
        &coords,
        &radii_vec,
        Some(&res_vec),
        SasaConfig::new(probe_radius, n_sphere_points),
        target,
        mode,
    )
    .map_err(PyValueError::new_err)?;
    frame_sasa_to_pydict(py, sasa)
}

/// Compute SASA in Å² across a `trajectory` `(n_frames, n_atoms, 3)` with `radii` and
/// `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (trajectory, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, atom_indices=None, target_residues=None, in_context=false, context=None))]
fn calculate_sasa_trajectory<'py>(
    py: Python<'py>,
    trajectory: PyReadonlyArray3<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    atom_indices: Option<&Bound<'py, PyAny>>,
    target_residues: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let traj = array3_to_trajectory(&trajectory.as_array());
    let radii_vec = to_f64_vec(radii);
    let res_vec = extract_usize_vec(residue_indices.as_any(), "residue_indices")?;
    let (target, mode) = extract_array_target_and_mode(
        selection,
        atom_indices,
        target_residues,
        in_context,
        context,
    )?;
    let frames = evaluate_sasa_trajectory(
        &traj,
        &radii_vec,
        &res_vec,
        SasaConfig::new(probe_radius, n_sphere_points),
        target,
        mode,
    )
    .map_err(PyValueError::new_err)?;
    trajectory_sasa_to_pydict(py, frames)
}

/// Compute dense per-residue SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, atom_indices=None, target_residues=None, in_context=false, context=None))]
fn calculate_residue_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    atom_indices: Option<&Bound<'py, PyAny>>,
    target_residues: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let coords = array2_to_coords(&coordinates.as_array());
    let radii_vec = to_f64_vec(radii);
    let res_vec = extract_usize_vec(residue_indices.as_any(), "residue_indices")?;
    let (target, mode) = extract_array_target_and_mode(
        selection,
        atom_indices,
        target_residues,
        in_context,
        context,
    )?;
    let sasa = evaluate_sasa(
        &coords,
        &radii_vec,
        Some(&res_vec),
        SasaConfig::new(probe_radius, n_sphere_points),
        target,
        mode,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, sasa.dense_per_residue()))
}

/// Compute total SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, probe_radius=1.4, n_sphere_points=960, selection=None, atom_indices=None, residue_indices=None, target_residues=None, in_context=false, context=None))]
fn calculate_total_sasa(
    coordinates: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'_, PyAny>>,
    atom_indices: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
    target_residues: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let coords = array2_to_coords(&coordinates.as_array());
    let radii_vec = to_f64_vec(radii);
    let res_vec = residue_indices
        .map(|r| extract_usize_vec(r, "residue_indices"))
        .transpose()?;
    let (target, mode) = extract_array_target_and_mode(
        selection,
        atom_indices,
        target_residues,
        in_context,
        context,
    )?;
    let sasa = evaluate_sasa(
        &coords,
        &radii_vec,
        res_vec.as_deref(),
        SasaConfig::new(probe_radius, n_sphere_points),
        target,
        mode,
    )
    .map_err(PyValueError::new_err)?;
    Ok(sasa.total)
}

fn extract_topology_mode(
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<TopologySasaMode> {
    let ctx = context
        .map(|c| extract_atom_target(c, "context"))
        .transpose()?;
    TopologySasaMode::from_options(in_context, ctx).map_err(PyValueError::new_err)
}

/// Calculate SASA in Å² using topology radii and residue mapping (`coordinates` and
/// `probe_radius` in Å), optionally restricted to a subset selection in isolated or in-context mode.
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
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let mode = extract_topology_mode(in_context, context)?;
    let sasa = compute_sasa_from_topology(
        &topology.inner,
        &coords,
        SasaConfig::new(probe_radius, n_sphere_points),
        target.as_ref(),
        mode,
    )
    .map_err(PyValueError::new_err)?;
    frame_sasa_to_pydict(py, sasa)
}

/// Calculate SASA in Å² over a `trajectory` `(n_frames, n_atoms, 3)` in Å using topology
/// radii and residue mapping (`probe_radius` in Å), optionally restricted to a subset selection.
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
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let mode = extract_topology_mode(in_context, context)?;
    let frames = compute_sasa_trajectory_from_topology(
        &topology.inner,
        &traj,
        SasaConfig::new(probe_radius, n_sphere_points),
        target.as_ref(),
        mode,
    )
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
