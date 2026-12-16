use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rst_sasa::{
    compute_sasa_from_topology, compute_sasa_trajectory_from_topology, evaluate_sasa,
    evaluate_sasa_trajectory, vdw_radius_from_symbol, ArraySasaOptions, FrameSasa, SasaConfig,
    SasaMode, SasaModel, TopologySasaMode,
};

use crate::{
    coords_cow, extract_atom_target, extract_optional_subset_selection, extract_usize_vec,
    flat_to_nested_frames, slice_cow, traj_flat_cow, PySelection, PyTopology,
};

fn extract_array_atoms(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(sel) = obj.extract::<PyRef<PySelection>>() {
        Ok(sel.inner.indices.clone())
    } else {
        extract_usize_vec(obj, name)
    }
}

pub(crate) fn extract_array_options(
    selection: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<ArraySasaOptions> {
    let target = selection
        .map(|s| extract_array_atoms(s, "selection"))
        .transpose()?;
    let ctx_atoms = context
        .map(|c| extract_array_atoms(c, "context"))
        .transpose()?;
    ArraySasaOptions::new(target, in_context, ctx_atoms)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn eval_single_frame_array_sasa(
    py: Python<'_>,
    coordinates: PyReadonlyArray2<'_, f64>,
    radii: PyReadonlyArray1<'_, f64>,
    residue_indices: Option<PyReadonlyArray1<'_, i64>>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<FrameSasa> {
    let coords = coords_cow(&coordinates, "coordinates")?;
    let radii_cow = slice_cow(&radii);
    let res_vec = residue_indices
        .map(|r| extract_usize_vec(r.as_any(), "residue_indices"))
        .transpose()?;
    let options = extract_array_options(selection, in_context, context)?;
    let coords_slice: &[[f64; 3]] = &coords;
    let radii_slice: &[f64] = &radii_cow;
    let res_slice = res_vec.as_deref();
    py.detach(|| {
        evaluate_sasa(
            coords_slice,
            radii_slice,
            res_slice,
            SasaConfig::new(probe_radius, n_sphere_points),
            options,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn frame_sasa_to_pydict<'py>(
    py: Python<'py>,
    sasa: FrameSasa,
) -> PyResult<Bound<'py, PyDict>> {
    let per_residue = sasa.dense_per_residue();
    let result = PyDict::new(py);
    result.set_item("per_atom", PyArray1::from_vec(py, sasa.per_atom))?;
    result.set_item("per_residue", PyArray1::from_vec(py, per_residue))?;
    result.set_item("total", sasa.total)?;
    Ok(result)
}

pub(crate) fn trajectory_sasa_to_pydict<'py>(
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
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, in_context=false, context=None))]
fn calculate_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sasa = eval_single_frame_array_sasa(
        py,
        coordinates,
        radii,
        Some(residue_indices),
        probe_radius,
        n_sphere_points,
        selection,
        in_context,
        context,
    )?;
    frame_sasa_to_pydict(py, sasa)
}

/// Compute SASA in Å² across a `trajectory` `(n_frames, n_atoms, 3)` with `radii` and
/// `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (trajectory, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, in_context=false, context=None))]
fn calculate_sasa_trajectory<'py>(
    py: Python<'py>,
    trajectory: PyReadonlyArray3<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = trajectory.shape().to_vec();
    let (n_frames, n_atoms) = (shape[0], shape[1]);
    let traj_cow = traj_flat_cow(&trajectory, "trajectory")?;
    let radii_cow = slice_cow(&radii);
    let res_vec = extract_usize_vec(residue_indices.as_any(), "residue_indices")?;
    let options = extract_array_options(selection, in_context, context)?;

    let traj_slice: &[[f64; 3]] = &traj_cow;
    let radii_slice: &[f64] = &radii_cow;
    let frames = py
        .detach(|| {
            let nested = flat_to_nested_frames(traj_slice, n_frames, n_atoms);
            evaluate_sasa_trajectory(
                &nested,
                radii_slice,
                &res_vec,
                SasaConfig::new(probe_radius, n_sphere_points),
                options,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    trajectory_sasa_to_pydict(py, frames)
}

/// Compute dense per-residue SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, residue_indices, probe_radius=1.4, n_sphere_points=960, selection=None, in_context=false, context=None))]
fn calculate_residue_sasa<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    radii: PyReadonlyArray1<'py, f64>,
    residue_indices: PyReadonlyArray1<'py, i64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'py, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sasa = eval_single_frame_array_sasa(
        py,
        coordinates,
        radii,
        Some(residue_indices),
        probe_radius,
        n_sphere_points,
        selection,
        in_context,
        context,
    )?;
    Ok(PyArray1::from_vec(py, sasa.dense_per_residue()))
}

/// Compute total SASA in Å² for `coordinates`, `radii`, and `probe_radius` in Å.
#[pyfunction]
#[pyo3(signature = (coordinates, radii, probe_radius=1.4, n_sphere_points=960, selection=None, in_context=false, context=None))]
fn calculate_total_sasa(
    py: Python<'_>,
    coordinates: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    probe_radius: f64,
    n_sphere_points: usize,
    selection: Option<&Bound<'_, PyAny>>,
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let sasa = eval_single_frame_array_sasa(
        py,
        coordinates,
        radii,
        None,
        probe_radius,
        n_sphere_points,
        selection,
        in_context,
        context,
    )?;
    Ok(sasa.total)
}

pub(crate) fn extract_topology_mode(
    in_context: bool,
    context: Option<&Bound<'_, PyAny>>,
) -> PyResult<TopologySasaMode> {
    let ctx = context
        .map(|c| extract_atom_target(c, "context"))
        .transpose()?;
    TopologySasaMode::from_options(in_context, ctx)
        .map_err(|e| PyValueError::new_err(e.to_string()))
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
    let coords = coords_cow(&coordinates, "coordinates")?;
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let mode = extract_topology_mode(in_context, context)?;
    let topo_ref = &topology.inner;
    let coords_slice: &[[f64; 3]] = &coords;
    let sasa = py
        .detach(|| {
            compute_sasa_from_topology(
                topo_ref,
                coords_slice,
                SasaConfig::new(probe_radius, n_sphere_points),
                target.as_ref(),
                mode,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
    let shape = trajectory.shape().to_vec();
    let (n_frames, n_atoms) = (shape[0], shape[1]);
    let traj_cow = traj_flat_cow(&trajectory, "trajectory")?;
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let mode = extract_topology_mode(in_context, context)?;
    let topo_ref = &topology.inner;
    let traj_slice: &[[f64; 3]] = &traj_cow;
    let frames = py
        .detach(|| {
            let nested = flat_to_nested_frames(traj_slice, n_frames, n_atoms);
            compute_sasa_trajectory_from_topology(
                topo_ref,
                &nested,
                SasaConfig::new(probe_radius, n_sphere_points),
                target.as_ref(),
                mode,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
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

/// Reusable Shrake-Rupley SASA evaluator precomputing the Fibonacci sphere and
/// selection/occlusion setup once for multi-frame workflows.
#[pyclass(name = "SasaModel")]
struct PySasaModel {
    inner: SasaModel,
}

#[pymethods]
impl PySasaModel {
    #[new]
    #[pyo3(signature = (radii, residue_indices=None, probe_radius=1.4, n_sphere_points=960, selection=None, in_context=false, context=None))]
    fn new(
        py: Python<'_>,
        radii: PyReadonlyArray1<'_, f64>,
        residue_indices: Option<PyReadonlyArray1<'_, i64>>,
        probe_radius: f64,
        n_sphere_points: usize,
        selection: Option<&Bound<'_, PyAny>>,
        in_context: bool,
        context: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let radii_cow = slice_cow(&radii);
        let res_vec = residue_indices
            .map(|r| extract_usize_vec(r.as_any(), "residue_indices"))
            .transpose()?;
        let options = extract_array_options(selection, in_context, context)?;
        let config = SasaConfig::new(probe_radius, n_sphere_points);
        let radii_slice: &[f64] = &radii_cow;
        let res_slice = res_vec.as_deref();

        let inner = py
            .detach(|| {
                let model = match res_slice {
                    Some(res) => {
                        if res.len() != radii_slice.len() {
                            return Err(format!(
                                "residue_indices length ({}) does not match radii length ({})",
                                res.len(),
                                radii_slice.len()
                            ));
                        }
                        SasaModel::new(radii_slice, res, config)
                    }
                    None => SasaModel::from_radii(radii_slice, config),
                };
                match options.target_atoms {
                    None => {
                        if !matches!(options.mode, SasaMode::Isolated) {
                            return Err("in_context=True requires a target selection".to_string());
                        }
                        Ok(model)
                    }
                    Some(ref targets) => model
                        .with_subset(targets, options.mode)
                        .map_err(|e| e.to_string()),
                }
            })
            .map_err(PyValueError::new_err)?;

        Ok(Self { inner })
    }

    /// Construct a reusable `SasaModel` from an `AmberTopology` with optional subset selection.
    #[classmethod]
    #[pyo3(signature = (topology, probe_radius=1.4, n_sphere_points=960, selection=None, residue_indices=None, in_context=false, context=None, reference_coordinates=None))]
    fn from_topology(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        topology: &PyTopology,
        probe_radius: f64,
        n_sphere_points: usize,
        selection: Option<&Bound<'_, PyAny>>,
        residue_indices: Option<&Bound<'_, PyAny>>,
        in_context: bool,
        context: Option<&Bound<'_, PyAny>>,
        reference_coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let target = extract_optional_subset_selection(selection, residue_indices)?;
        let mode = extract_topology_mode(in_context, context)?;
        let ref_cow = reference_coordinates
            .as_ref()
            .map(|c| coords_cow(c, "reference_coordinates"))
            .transpose()?;
        let ref_slice = ref_cow.as_deref();
        let topo_ref = &topology.inner;
        let config = SasaConfig::new(probe_radius, n_sphere_points);

        let inner = py
            .detach(|| {
                SasaModel::from_topology_selection(
                    topo_ref,
                    target.as_ref(),
                    mode,
                    ref_slice,
                    config,
                )
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self { inner })
    }

    /// Evaluate per-atom, per-residue, and total SASA in Å² for a single frame `(n_atoms, 3)`.
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        coordinates: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sasa = self.eval_frame(py, &coordinates)?;
        frame_sasa_to_pydict(py, sasa)
    }

    /// Evaluate per-atom SASA in Å² for a single frame `(n_atoms, 3)`.
    fn per_atom<'py>(
        &self,
        py: Python<'py>,
        coordinates: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sasa = self.eval_frame(py, &coordinates)?;
        Ok(PyArray1::from_vec(py, sasa.per_atom))
    }

    /// Evaluate dense per-residue SASA in Å² for a single frame `(n_atoms, 3)`.
    fn per_residue<'py>(
        &self,
        py: Python<'py>,
        coordinates: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sasa = self.eval_frame(py, &coordinates)?;
        Ok(PyArray1::from_vec(py, sasa.dense_per_residue()))
    }

    /// Evaluate total SASA in Å² for a single frame `(n_atoms, 3)`.
    fn total(&self, py: Python<'_>, coordinates: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        Ok(self.eval_frame(py, &coordinates)?.total)
    }

    /// Evaluate per-atom, per-residue, and total SASA across a trajectory `(n_frames, n_atoms, 3)`.
    fn evaluate_trajectory<'py>(
        &self,
        py: Python<'py>,
        trajectory: PyReadonlyArray3<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let shape = trajectory.shape().to_vec();
        let (n_frames, n_atoms) = (shape[0], shape[1]);
        let traj = traj_flat_cow(&trajectory, "trajectory")?;
        let traj_slice: &[[f64; 3]] = &traj;
        let frames = py
            .detach(|| {
                let mut out = Vec::with_capacity(n_frames);
                for f in 0..n_frames {
                    let frame = &traj_slice[f * n_atoms..(f + 1) * n_atoms];
                    out.push(self.inner.try_evaluate(frame)?);
                }
                Ok::<_, rst_sasa::SasaError>(out)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        trajectory_sasa_to_pydict(py, frames)
    }

    /// Evaluate total SASA in Å² for each frame of `trajectory` `(n_frames, n_atoms, 3)` as a 1D array.
    fn totals_trajectory<'py>(
        &self,
        py: Python<'py>,
        trajectory: PyReadonlyArray3<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let shape = trajectory.shape().to_vec();
        let (n_frames, n_atoms) = (shape[0], shape[1]);
        let traj = traj_flat_cow(&trajectory, "trajectory")?;
        let traj_slice: &[[f64; 3]] = &traj;
        let totals = py
            .detach(|| {
                let mut out = Vec::with_capacity(n_frames);
                for f in 0..n_frames {
                    let frame = &traj_slice[f * n_atoms..(f + 1) * n_atoms];
                    out.push(self.inner.try_evaluate(frame)?.total);
                }
                Ok::<_, rst_sasa::SasaError>(out)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyArray1::from_vec(py, totals))
    }

    fn __repr__(&self) -> String {
        "<SasaModel>".to_string()
    }
}

impl PySasaModel {
    fn eval_frame(
        &self,
        py: Python<'_>,
        coordinates: &PyReadonlyArray2<'_, f64>,
    ) -> PyResult<FrameSasa> {
        let coords = coords_cow(coordinates, "coordinates")?;
        let coords_slice: &[[f64; 3]] = &coords;
        py.detach(|| self.inner.try_evaluate(coords_slice))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySasaModel>()?;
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
