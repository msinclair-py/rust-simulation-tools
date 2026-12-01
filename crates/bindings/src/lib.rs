#![allow(clippy::type_complexity)]
#![allow(clippy::useless_conversion)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::wrong_self_convention)]

use ndarray::{Array2, Array3};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::fingerprint::{compute_fingerprints_from_residues, PartnerData, ResidueData};
use rst_core::kabsch::kabsch_align;
use rst_core::sasa::{get_vdw_radius, SASAEngine};
use rst_core::selection::Selection;
use rst_core::topology::{AtomSelection, Topology};
use rst_core::trajectory::dcd::{read_dcd_header, DcdReader};
use rst_core::units::{scale_coords, ANGSTROM_TO_NM, KCAL_TO_KJ, NM_TO_ANGSTROM};
use rst_core::wrapping::unwrap_system;

use rst_ipsae::{ChainType, ScoringParams};

use rst_tleap::IonCount;

use rst_minimize::config::MinimizeConfig;
use rst_minimize::force::EnergyComponents;
use rst_minimize::io as minimize_io;
use rst_minimize::minimizer;

use rst_mmpbsa::binding::{self, BindingConfig, SolvationMethod, TrajectoryFormat};
use rst_mmpbsa::decomposition;
use rst_mmpbsa::entropy;
use rst_mmpbsa::gb_energy::{self, GbModel, GbParams};
use rst_mmpbsa::mdcrd::MdcrdReader;
use rst_mmpbsa::mm_energy;
use rst_mmpbsa::pb_energy::{self, PbParams};
use rst_mmpbsa::sa_energy::{self, SaParams};

// ============================================================================
// Helper: convert ndarray3 to Vec<Vec<[f64;3]>>
// ============================================================================

fn array3_to_trajectory(arr: &ndarray::ArrayView3<f64>) -> Vec<Vec<[f64; 3]>> {
    let n_frames = arr.shape()[0];
    let n_atoms = arr.shape()[1];
    let mut traj = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let mut frame = Vec::with_capacity(n_atoms);
        for j in 0..n_atoms {
            frame.push([arr[[i, j, 0]], arr[[i, j, 1]], arr[[i, j, 2]]]);
        }
        traj.push(frame);
    }
    traj
}

fn trajectory_to_array3(traj: &[Vec<[f64; 3]>]) -> Array3<f64> {
    let n_frames = traj.len();
    let n_atoms = if n_frames > 0 { traj[0].len() } else { 0 };
    let mut result = Array3::<f64>::zeros((n_frames, n_atoms, 3));
    for (i, frame) in traj.iter().enumerate() {
        for (j, atom) in frame.iter().enumerate() {
            result[[i, j, 0]] = atom[0];
            result[[i, j, 1]] = atom[1];
            result[[i, j, 2]] = atom[2];
        }
    }
    result
}

fn array2_to_coords(arr: &ndarray::ArrayView2<f64>) -> Vec<[f64; 3]> {
    let n = arr.shape()[0];
    (0..n)
        .map(|i| [arr[[i, 0]], arr[[i, 1]], arr[[i, 2]]])
        .collect()
}

// Unit edge (ADR-0002): Rust readers and physics work in Å; the Python API
// takes and returns nm. Every length crossing goes through these helpers.

/// Python-side nm → Rust-side Å.
fn coords_nm_to_angstrom(coords: &[[f64; 3]]) -> Vec<[f64; 3]> {
    scale_coords(coords, NM_TO_ANGSTROM)
}

/// Rust-side Å → Python-side nm.
fn coords_angstrom_to_nm(coords: &[[f64; 3]]) -> Vec<[f64; 3]> {
    scale_coords(coords, ANGSTROM_TO_NM)
}

/// Box lengths `[a, b, c]`: Å → nm.
fn box_lengths_angstrom_to_nm(b: &[f64; 3]) -> [f64; 3] {
    [
        b[0] * ANGSTROM_TO_NM,
        b[1] * ANGSTROM_TO_NM,
        b[2] * ANGSTROM_TO_NM,
    ]
}

/// Unit-cell `[a, b, c, alpha, beta, gamma]`: lengths Å → nm, angles unchanged.
fn unit_cell_angstrom_to_nm(cell: &[f64; 6]) -> [f64; 6] {
    let [a, b, c] = box_lengths_angstrom_to_nm(&[cell[0], cell[1], cell[2]]);
    [a, b, c, cell[3], cell[4], cell[5]]
}

// ============================================================================
// KABSCH ALIGNMENT
// ============================================================================

#[pyfunction]
#[pyo3(name = "kabsch_align", signature = (trajectory, reference, align_indices))]
fn kabsch_align_py<'py>(
    py: Python<'py>,
    trajectory: PyReadonlyArray3<'py, f64>,
    reference: PyReadonlyArray2<'py, f64>,
    align_indices: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let traj_arr = trajectory.as_array();
    let ref_arr = reference.as_array();

    let traj_vec = array3_to_trajectory(&traj_arr);
    let ref_vec = array2_to_coords(&ref_arr);

    let align_idx: Vec<usize> = align_indices
        .as_array()
        .iter()
        .map(|&i| i as usize)
        .collect();

    let aligned = kabsch_align(&traj_vec, &ref_vec, &align_idx);

    Ok(trajectory_to_array3(&aligned).to_pyarray_bound(py))
}

// ============================================================================
// UNWRAPPING
// ============================================================================

#[pyfunction]
#[pyo3(name = "unwrap_system", signature = (trajectory, box_dimensions, fragment_indices=None))]
fn unwrap_system_py<'py>(
    py: Python<'py>,
    trajectory: &Bound<'py, numpy::PyUntypedArray>,
    box_dimensions: &Bound<'py, numpy::PyUntypedArray>,
    #[allow(unused_variables)] fragment_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<PyObject> {
    // Check if input is f32
    let is_f32 = trajectory
        .dtype()
        .is_equiv_to(&numpy::dtype_bound::<f32>(py));

    // Convert to f64 for processing
    let traj_f64: PyReadonlyArray3<'py, f64> = if is_f32 {
        let arr = trajectory.call_method1("astype", (numpy::dtype_bound::<f64>(py),))?;
        arr.extract()?
    } else {
        trajectory.extract()?
    };
    let box_f64: PyReadonlyArray2<'py, f64> = if is_f32 {
        let arr = box_dimensions.call_method1("astype", (numpy::dtype_bound::<f64>(py),))?;
        arr.extract()?
    } else {
        box_dimensions.extract()?
    };

    let traj_arr = traj_f64.as_array();
    let box_arr = box_f64.as_array();
    let n_frames = traj_arr.shape()[0];

    let traj_vec = array3_to_trajectory(&traj_arr);

    let box_vec: Vec<[f64; 3]> = (0..n_frames)
        .map(|i| [box_arr[[i, 0]], box_arr[[i, 1]], box_arr[[i, 2]]])
        .collect();

    let unwrapped = unwrap_system(&traj_vec, &box_vec).map_err(PyValueError::new_err)?;

    let result_f64 = trajectory_to_array3(&unwrapped).to_pyarray_bound(py);

    if is_f32 {
        let result_f32 = result_f64.call_method1("astype", (numpy::dtype_bound::<f32>(py),))?;
        Ok(result_f32.into())
    } else {
        Ok(result_f64.into())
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
    let mut reader = DcdReader::open(dcd_path)
        .map_err(|e| PyIOError::new_err(format!("Failed to open DCD: {}", e)))?;

    if !reader.header().has_unit_cell {
        return Err(PyValueError::new_err(
            "DCD file does not contain unit cell information required for unwrapping",
        ));
    }

    let total_frames = reader.n_frames();
    let actual_end = end_frame.unwrap_or(total_frames).min(total_frames);

    if start_frame >= actual_end {
        return Err(PyValueError::new_err(format!(
            "start_frame ({}) must be less than end_frame ({})",
            start_frame, actual_end
        )));
    }

    // Read selected frames
    let mut trajectory: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut box_dimensions: Vec<[f64; 3]> = Vec::new();

    for frame_idx in (start_frame..actual_end).step_by(stride) {
        reader.seek_frame(frame_idx).map_err(|e| {
            PyIOError::new_err(format!("Failed to seek to frame {}: {}", frame_idx, e))
        })?;

        match reader.read_frame() {
            Ok(Some((coords, Some(box_info)))) => {
                // box_info is [a, b, c, alpha, beta, gamma]; lengths in Å
                trajectory.push(coords);
                box_dimensions.push([box_info[0], box_info[1], box_info[2]]);
            }
            Ok(Some((_, None))) => {
                return Err(PyValueError::new_err(format!(
                    "Frame {} missing unit cell information",
                    frame_idx
                )));
            }
            Ok(None) => break,
            Err(e) => {
                return Err(PyIOError::new_err(format!(
                    "Failed to read frame {}: {}",
                    frame_idx, e
                )));
            }
        }
    }

    if trajectory.is_empty() {
        return Err(PyValueError::new_err("No frames were read from DCD file"));
    }

    // Perform unwrapping
    let unwrapped = unwrap_system(&trajectory, &box_dimensions)
        .map_err(|e| PyValueError::new_err(format!("Unwrapping failed: {}", e)))?;

    // Convert to numpy arrays
    let n_frames = unwrapped.len();

    let unwrapped_nm: Vec<Vec<[f64; 3]>> =
        unwrapped.iter().map(|f| coords_angstrom_to_nm(f)).collect();
    let traj_array = trajectory_to_array3(&unwrapped_nm);
    let mut box_array = Array2::<f64>::zeros((n_frames, 3));
    for (i, box_dim) in box_dimensions.iter().enumerate() {
        let [a, b, c] = box_lengths_angstrom_to_nm(box_dim);
        box_array[[i, 0]] = a;
        box_array[[i, 1]] = b;
        box_array[[i, 2]] = c;
    }

    Ok((
        traj_array.to_pyarray_bound(py),
        box_array.to_pyarray_bound(py),
    ))
}

// ============================================================================
// SASA
// ============================================================================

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
    let coords_vec = array2_to_coords(&coordinates.as_array());
    let radii_slice = radii.as_array();
    let radii_vec: Vec<f64> = radii_slice.iter().copied().collect();
    let res_idx: Vec<usize> = residue_indices
        .as_array()
        .iter()
        .map(|&x| x as usize)
        .collect();

    let engine = SASAEngine::new(
        &coords_vec,
        &radii_vec,
        &res_idx,
        probe_radius,
        n_sphere_points,
    );

    let per_atom = engine.calculate_per_atom_sasa();
    let per_residue_map = engine.calculate_per_residue_sasa();

    // Convert HashMap to sorted Vec<f64>
    let per_residue = hashmap_to_sorted_vec(&per_residue_map);

    let total: f64 = per_atom.iter().sum();

    let result = PyDict::new_bound(py);
    result.set_item("per_atom", PyArray1::from_vec_bound(py, per_atom))?;
    result.set_item("per_residue", PyArray1::from_vec_bound(py, per_residue))?;
    result.set_item("total", total)?;

    Ok(result)
}

fn hashmap_to_sorted_vec(map: &std::collections::HashMap<usize, f64>) -> Vec<f64> {
    if map.is_empty() {
        return Vec::new();
    }
    let max_key = *map.keys().max().unwrap();
    let mut vec = vec![0.0; max_key + 1];
    for (&k, &v) in map {
        vec[k] = v;
    }
    vec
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
    let traj = trajectory.as_array();
    let n_frames = traj.shape()[0];
    let n_atoms = traj.shape()[1];

    let radii_vec: Vec<f64> = radii.as_array().iter().copied().collect();
    let res_idx: Vec<usize> = residue_indices
        .as_array()
        .iter()
        .map(|&x| x as usize)
        .collect();
    let mut all_per_atom: Vec<f64> = Vec::with_capacity(n_frames * n_atoms);
    let mut totals: Vec<f64> = Vec::with_capacity(n_frames);
    let mut per_residue_list: Vec<Bound<'py, PyDict>> = Vec::with_capacity(n_frames);

    for frame_idx in 0..n_frames {
        let coords: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| {
                [
                    traj[[frame_idx, i, 0]],
                    traj[[frame_idx, i, 1]],
                    traj[[frame_idx, i, 2]],
                ]
            })
            .collect();

        let engine = SASAEngine::new(&coords, &radii_vec, &res_idx, probe_radius, n_sphere_points);
        let per_atom = engine.calculate_per_atom_sasa();
        let per_residue_map = engine.calculate_per_residue_sasa();

        let total: f64 = per_atom.iter().sum();
        totals.push(total);
        all_per_atom.extend_from_slice(&per_atom);

        let frame_dict = PyDict::new_bound(py);
        for (&k, &v) in &per_residue_map {
            frame_dict.set_item(k, v)?;
        }
        per_residue_list.push(frame_dict);
    }

    let result = PyDict::new_bound(py);
    result.set_item("per_atom", PyArray1::from_vec_bound(py, all_per_atom))?;
    result.set_item("per_residue", PyList::new_bound(py, &per_residue_list))?;
    result.set_item("total", PyArray1::from_vec_bound(py, totals))?;

    Ok(result)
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
    let coords_vec = array2_to_coords(&coordinates.as_array());
    let radii_vec: Vec<f64> = radii.as_array().iter().copied().collect();
    let res_idx: Vec<usize> = residue_indices
        .as_array()
        .iter()
        .map(|&x| x as usize)
        .collect();

    let engine = SASAEngine::new(
        &coords_vec,
        &radii_vec,
        &res_idx,
        probe_radius,
        n_sphere_points,
    );
    let per_residue_map = engine.calculate_per_residue_sasa();
    let per_residue = hashmap_to_sorted_vec(&per_residue_map);

    Ok(PyArray1::from_vec_bound(py, per_residue))
}

#[pyfunction]
#[pyo3(signature = (coordinates, radii, probe_radius=1.4, n_sphere_points=960))]
fn calculate_total_sasa(
    coordinates: PyReadonlyArray2<f64>,
    radii: PyReadonlyArray1<f64>,
    probe_radius: f64,
    n_sphere_points: usize,
) -> PyResult<f64> {
    let coords_vec = array2_to_coords(&coordinates.as_array());
    let radii_vec: Vec<f64> = radii.as_array().iter().copied().collect();
    let res_idx: Vec<usize> = (0..coords_vec.len()).collect();

    let engine = SASAEngine::new(
        &coords_vec,
        &radii_vec,
        &res_idx,
        probe_radius,
        n_sphere_points,
    );
    Ok(engine.calculate_total_sasa())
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
    let coords_vec = array2_to_coords(&coordinates.as_array());
    let residue_indices = topology.inner.atom_residue_indices();

    let engine = SASAEngine::new(
        &coords_vec,
        topology.inner.radii(),
        &residue_indices,
        probe_radius,
        n_sphere_points,
    );

    let per_atom = engine.calculate_per_atom_sasa();
    let per_residue_map = engine.calculate_per_residue_sasa();
    let per_residue = hashmap_to_sorted_vec(&per_residue_map);
    let total: f64 = per_atom.iter().sum();

    let result = PyDict::new_bound(py);
    result.set_item("per_atom", PyArray1::from_vec_bound(py, per_atom))?;
    result.set_item("per_residue", PyArray1::from_vec_bound(py, per_residue))?;
    result.set_item("total", total)?;

    Ok(result)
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
    let traj = trajectory.as_array();
    let n_frames = traj.shape()[0];
    let n_atoms = traj.shape()[1];

    let residue_indices = topology.inner.atom_residue_indices();

    let mut all_per_atom: Vec<f64> = Vec::with_capacity(n_frames * n_atoms);
    let mut totals: Vec<f64> = Vec::with_capacity(n_frames);
    let mut per_residue_list: Vec<Bound<'py, PyDict>> = Vec::with_capacity(n_frames);

    for frame_idx in 0..n_frames {
        let coords: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| {
                [
                    traj[[frame_idx, i, 0]],
                    traj[[frame_idx, i, 1]],
                    traj[[frame_idx, i, 2]],
                ]
            })
            .collect();

        let engine = SASAEngine::new(
            &coords,
            topology.inner.radii(),
            &residue_indices,
            probe_radius,
            n_sphere_points,
        );
        let per_atom = engine.calculate_per_atom_sasa();
        let per_residue_map = engine.calculate_per_residue_sasa();

        let total: f64 = per_atom.iter().sum();
        totals.push(total);
        all_per_atom.extend_from_slice(&per_atom);

        let frame_dict = PyDict::new_bound(py);
        for (&k, &v) in &per_residue_map {
            frame_dict.set_item(k, v)?;
        }
        per_residue_list.push(frame_dict);
    }

    let result = PyDict::new_bound(py);
    result.set_item("per_atom", PyArray1::from_vec_bound(py, all_per_atom))?;
    result.set_item("per_residue", PyList::new_bound(py, &per_residue_list))?;
    result.set_item("total", PyArray1::from_vec_bound(py, totals))?;

    Ok(result)
}

#[pyfunction]
#[pyo3(name = "get_vdw_radius")]
fn get_vdw_radius_py(element: &str) -> f64 {
    get_vdw_radius(element)
}

#[pyfunction]
fn get_radii_array<'py>(py: Python<'py>, elements: Vec<String>) -> Bound<'py, PyArray1<f64>> {
    let radii: Vec<f64> = elements.iter().map(|e| get_vdw_radius(e)).collect();
    PyArray1::from_vec_bound(py, radii)
}

// ============================================================================
// FINGERPRINTS
// ============================================================================

#[pyfunction]
#[pyo3(name = "compute_fingerprints")]
fn compute_fingerprints_py<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f64>,
    charges: PyReadonlyArray1<'py, f64>,
    sigmas: PyReadonlyArray1<'py, f64>,
    epsilons: PyReadonlyArray1<'py, f64>,
    resmap_indices: PyReadonlyArray1<'py, i64>,
    resmap_offsets: PyReadonlyArray1<'py, i64>,
    binder_indices: PyReadonlyArray1<'py, i64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let positions_vec = array2_to_coords(&positions.as_array());
    let charges_arr = charges.as_array();
    let sigmas_arr = sigmas.as_array();
    let epsilons_arr = epsilons.as_array();
    let indices_arr = resmap_indices.as_array();
    let offsets_arr = resmap_offsets.as_array();
    let binder_arr = binder_indices.as_array();

    let charges_slice = charges_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Charges array must be contiguous"))?;
    let sigmas_slice = sigmas_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Sigmas array must be contiguous"))?;
    let epsilons_slice = epsilons_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Epsilons array must be contiguous"))?;
    let indices_slice = indices_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Resmap indices array must be contiguous"))?;
    let offsets_slice = offsets_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Resmap offsets array must be contiguous"))?;
    let binder_slice = binder_arr
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Binder indices array must be contiguous"))?;

    // Build ResidueData for each residue
    let n_residues = offsets_slice.len() - 1;
    let mut residues = Vec::with_capacity(n_residues);

    for r in 0..n_residues {
        let start = offsets_slice[r] as usize;
        let end = offsets_slice[r + 1] as usize;
        let atom_indices: Vec<usize> = (start..end).map(|k| indices_slice[k] as usize).collect();

        let residue = ResidueData::from_global_indices(
            &positions_vec,
            charges_slice,
            sigmas_slice,
            epsilons_slice,
            &atom_indices,
        );
        residues.push(residue);
    }

    // Build PartnerData
    let binder_indices_usize: Vec<usize> = binder_slice.iter().map(|&i| i as usize).collect();
    let partner = PartnerData::new(
        &positions_vec,
        charges_slice,
        sigmas_slice,
        epsilons_slice,
        &binder_indices_usize,
    );

    let (elec, vdw) = compute_fingerprints_from_residues(&residues, &partner);

    Ok((
        PyArray1::from_vec_bound(py, vdw),
        PyArray1::from_vec_bound(py, elec),
    ))
}

// ============================================================================
// SELECTION
// ============================================================================

/// A selection of atoms with direct property access.
///
/// Selection objects provide MDAnalysis-style access to atom properties,
/// supporting set operations and aggregate calculations.
#[pyclass(name = "Selection")]
#[derive(Clone)]
pub struct PySelection {
    inner: Selection,
}

#[pymethods]
impl PySelection {
    /// Atom indices (0-based) as a numpy array.
    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let i64_indices: Vec<i64> = self.inner.indices.iter().map(|&x| x as i64).collect();
        PyArray1::from_vec_bound(py, i64_indices)
    }

    /// Atom names for each selected atom.
    #[getter]
    fn atom_names<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, &self.inner.atom_names)
    }

    /// Residue name for each selected atom.
    #[getter]
    fn residue_names<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, &self.inner.residue_names)
    }

    /// Residue index (0-based) for each selected atom.
    #[getter]
    fn residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let i64_indices: Vec<i64> = self
            .inner
            .residue_indices
            .iter()
            .map(|&x| x as i64)
            .collect();
        PyArray1::from_vec_bound(py, i64_indices)
    }

    /// Atomic masses for each selected atom.
    #[getter]
    fn masses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.masses.clone())
    }

    /// Partial charges for each selected atom.
    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.charges.clone())
    }

    /// Born radii for each selected atom.
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.radii.clone())
    }

    /// Positions (coordinates) for each selected atom as (n_atoms, 3) array.
    /// Returns None if coordinates were not provided during selection.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner.positions().map(|pos| {
            let n = pos.len();
            let mut arr = Array2::<f64>::zeros((n, 3));
            for (i, &[x, y, z]) in pos.iter().enumerate() {
                arr[[i, 0]] = x;
                arr[[i, 1]] = y;
                arr[[i, 2]] = z;
            }
            arr.to_pyarray_bound(py)
        })
    }

    /// Check if this selection has positions attached.
    #[getter]
    fn has_positions(&self) -> bool {
        self.inner.has_positions()
    }

    /// Unique residue names in the selection (deduplicated, sorted by residue index).
    #[getter]
    fn unique_residue_names<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let names: Vec<&str> = self.inner.unique_residue_names();
        PyList::new_bound(py, names)
    }

    /// Unique residue indices (0-based) in the selection (sorted).
    #[getter]
    fn unique_residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let indices: Vec<i64> = self
            .inner
            .unique_residue_indices()
            .iter()
            .map(|&x| x as i64)
            .collect();
        PyArray1::from_vec_bound(py, indices)
    }

    /// Number of atoms in the selection.
    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms
    }

    /// Number of unique residues in the selection.
    #[getter]
    fn n_residues(&self) -> usize {
        self.inner.n_residues
    }

    /// Calculate the total mass of all atoms in the selection.
    fn total_mass(&self) -> f64 {
        self.inner.total_mass()
    }

    /// Calculate the total charge of all atoms in the selection.
    fn total_charge(&self) -> f64 {
        self.inner.total_charge()
    }

    /// Union of two selections (atoms in either selection).
    fn __or__(&self, other: &PySelection) -> PySelection {
        PySelection {
            inner: self.inner.union(&other.inner),
        }
    }

    /// Intersection of two selections (atoms in both selections).
    fn __and__(&self, other: &PySelection) -> PySelection {
        PySelection {
            inner: self.inner.intersection(&other.inner),
        }
    }

    /// Difference of two selections (atoms in self but not in other).
    fn __sub__(&self, other: &PySelection) -> PySelection {
        PySelection {
            inner: self.inner.difference(&other.inner),
        }
    }

    /// Number of atoms in the selection.
    fn __len__(&self) -> usize {
        self.inner.n_atoms
    }

    fn __repr__(&self) -> String {
        format!(
            "<Selection: {} atoms, {} residues>",
            self.inner.n_atoms, self.inner.n_residues
        )
    }
}

// ============================================================================
// AMBER PRMTOP
// ============================================================================

/// A Topology. Python keeps the historical class name `AmberTopology`
/// so existing scripts keep working (ADR-0001: bindings only translate).
#[pyclass(name = "AmberTopology")]
struct PyTopology {
    inner: Topology,
}

#[pymethods]
impl PyTopology {
    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    #[getter]
    fn n_residues(&self) -> usize {
        self.inner.n_residues()
    }

    #[getter]
    fn atom_names<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, self.inner.atom_names())
    }

    #[getter]
    fn residue_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, self.inner.residue_labels())
    }

    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.charges().to_vec())
    }

    /// Per-atom LJ σ in nm.
    fn sigmas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, lj_nm_kj(&self.inner).0)
    }

    /// Per-atom LJ ε in kJ/mol.
    fn epsilons<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, lj_nm_kj(&self.inner).1)
    }

    fn atom_residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let indices = self.inner.atom_residue_indices();
        let i64_indices: Vec<i64> = indices.iter().map(|&x| x as i64).collect();
        PyArray1::from_vec_bound(py, i64_indices)
    }

    fn build_resmap<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let (indices, offsets) = self.inner.build_resmap();
        (
            PyArray1::from_vec_bound(py, indices),
            PyArray1::from_vec_bound(py, offsets),
        )
    }

    fn residue_pointers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ptrs: Vec<i64> = self
            .inner
            .residue_starts()
            .iter()
            .map(|&x| x as i64)
            .collect();
        PyArray1::from_vec_bound(py, ptrs)
    }

    fn build_selection<'py>(
        &self,
        py: Python<'py>,
        residue_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let selection = self
            .inner
            .build_selection(&residue_indices)
            .map_err(PyValueError::new_err)?;

        let dict = PyDict::new_bound(py);
        let atom_indices: Vec<i64> = selection.atom_indices.iter().map(|&x| x as i64).collect();
        let offsets: Vec<i64> = selection
            .residue_offsets
            .iter()
            .map(|&x| x as i64)
            .collect();
        dict.set_item("atom_indices", PyArray1::from_vec_bound(py, atom_indices))?;
        dict.set_item("residue_offsets", PyArray1::from_vec_bound(py, offsets))?;
        dict.set_item(
            "residue_labels",
            PyList::new_bound(py, &selection.residue_labels),
        )?;

        Ok(dict)
    }

    fn get_atom_indices<'py>(
        &self,
        py: Python<'py>,
        residue_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let indices = self
            .inner
            .get_atom_indices_for_residues(&residue_indices)
            .map_err(PyValueError::new_err)?;
        let i64_indices: Vec<i64> = indices.iter().map(|&x| x as i64).collect();
        Ok(PyArray1::from_vec_bound(py, i64_indices))
    }

    #[pyo3(signature = (expression, coordinates=None))]
    fn select_atoms(
        &self,
        expression: &str,
        coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Vec<usize>> {
        match coordinates {
            Some(coords) => {
                let coords_vec = array2_to_coords(&coords.as_array());
                rst_core::selection::select_with_coordinates(&self.inner, expression, &coords_vec)
                    .map_err(|e| PyValueError::new_err(e.to_string()))
            }
            None => rst_core::selection::select(&self.inner, expression)
                .map_err(|e| PyValueError::new_err(e.to_string())),
        }
    }

    /// Select atoms and return a Selection object with direct property access.
    ///
    /// This is the object-oriented alternative to `select_atoms()` that provides
    /// direct access to atom properties like names, masses, and charges.
    ///
    /// # Arguments
    /// * `expression` - VMD-style selection expression (e.g., "protein and name CA")
    /// * `coordinates` - Optional atom coordinates for spatial queries (required for `within`)
    ///
    /// # Returns
    /// A `Selection` object containing the selected atoms with their properties
    ///
    /// # Example
    /// ```python
    /// sel = topo.select("protein and name CA")
    /// print(f"Selected {sel.n_atoms} atoms from {sel.n_residues} residues")
    /// print(f"Total mass: {sel.total_mass():.2f}")
    /// print(f"Unique residues: {sel.unique_residue_names}")
    /// ```
    #[pyo3(signature = (expression, coordinates=None))]
    fn select(
        &self,
        expression: &str,
        coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<PySelection> {
        let selection = match coordinates {
            Some(coords) => {
                let coords_vec = array2_to_coords(&coords.as_array());
                rst_core::selection::select_full_with_coordinates(
                    &self.inner,
                    expression,
                    &coords_vec,
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?
            }
            None => rst_core::selection::select_full(&self.inner, expression)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        };
        Ok(PySelection { inner: selection })
    }

    fn bonds(&self) -> Vec<(usize, usize)> {
        self.inner.bonds().iter().map(|b| (b.i, b.j)).collect()
    }

    fn get_bonds_for_residue(&self, residue_idx: usize) -> PyResult<Vec<(usize, usize)>> {
        self.inner
            .get_bonds_for_residue(residue_idx)
            .map_err(PyValueError::new_err)
    }

    fn get_bonds_for_residues(&self, residue_indices: Vec<usize>) -> PyResult<Vec<(usize, usize)>> {
        self.inner
            .get_bonds_for_residues(&residue_indices)
            .map_err(PyValueError::new_err)
    }
}

/// Per-atom LJ (σ in nm, ε in kJ/mol): the units the Python API and the
/// fingerprint calculation promise (ADR-0002).
fn lj_nm_kj(top: &Topology) -> (Vec<f64>, Vec<f64>) {
    (0..top.n_atoms())
        .map(|i| {
            let (sigma, epsilon) = top.lj_sigma_epsilon(i);
            (sigma * ANGSTROM_TO_NM, epsilon * KCAL_TO_KJ)
        })
        .unzip()
}

#[pyfunction]
#[pyo3(name = "read_prmtop")]
fn read_prmtop_py(path: &str) -> PyResult<PyTopology> {
    let inner = parse_prmtop(path).map_err(PyIOError::new_err)?;
    Ok(PyTopology { inner })
}

// ============================================================================
// AMBER INPCRD
// ============================================================================

#[pyfunction]
#[pyo3(name = "read_inpcrd")]
fn read_inpcrd_py<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)> {
    let coords = parse_inpcrd(path).map_err(PyIOError::new_err)?;
    let positions_nm = coords_angstrom_to_nm(&coords.positions);

    let n_atoms = positions_nm.len();
    let mut coord_array = Array2::<f64>::zeros((n_atoms, 3));
    for (i, &[x, y, z]) in positions_nm.iter().enumerate() {
        coord_array[[i, 0]] = x;
        coord_array[[i, 1]] = y;
        coord_array[[i, 2]] = z;
    }

    let box_dims = coords
        .box_dimensions
        .map(|b| box_lengths_angstrom_to_nm(&b).to_vec());

    Ok((coord_array.to_pyarray_bound(py), box_dims))
}

// ============================================================================
// DCD TRAJECTORY
// ============================================================================

#[pyclass(name = "DcdReader")]
struct PyDcdReader {
    reader: DcdReader,
}

#[pymethods]
impl PyDcdReader {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let reader = DcdReader::open(path).map_err(PyIOError::new_err)?;
        Ok(PyDcdReader { reader })
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.reader.n_frames()
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.reader.n_atoms()
    }

    #[getter]
    fn has_unit_cell(&self) -> bool {
        self.reader.header().has_unit_cell
    }

    #[getter]
    fn current_frame(&self) -> usize {
        self.reader.current_frame()
    }

    fn seek(&mut self, frame: usize) -> PyResult<()> {
        self.reader.seek_frame(frame).map_err(PyIOError::new_err)
    }

    fn read_frame<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)>> {
        match self.reader.read_frame() {
            Ok(Some((coords, box_info))) => {
                let coords = coords_angstrom_to_nm(&coords);
                let n_atoms = coords.len();
                let mut coord_array = Array2::<f64>::zeros((n_atoms, 3));
                for (i, &[x, y, z]) in coords.iter().enumerate() {
                    coord_array[[i, 0]] = x;
                    coord_array[[i, 1]] = y;
                    coord_array[[i, 2]] = z;
                }

                let box_list = box_info.map(|b| unit_cell_angstrom_to_nm(&b).to_vec());

                Ok(Some((coord_array.to_pyarray_bound(py), box_list)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(PyIOError::new_err(e)),
        }
    }

    fn read_frame_at<'py>(
        &mut self,
        py: Python<'py>,
        frame_index: usize,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)>> {
        self.seek(frame_index)?;
        self.read_frame(py)
    }

    fn read_all<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Option<Bound<'py, PyArray2<f64>>>)> {
        let (all_positions, all_boxes) =
            self.reader.read_all_frames().map_err(PyIOError::new_err)?;

        if all_positions.is_empty() {
            return Err(PyValueError::new_err("No frames to read"));
        }

        let n_frames = all_positions.len();
        let n_atoms = all_positions[0].len();

        let mut traj_array = Array3::<f64>::zeros((n_frames, n_atoms, 3));
        let mut has_box = false;
        let mut box_array = Array2::<f64>::zeros((n_frames, 6));

        for (frame_idx, coords) in all_positions.iter().enumerate() {
            let coords = coords_angstrom_to_nm(coords);
            for (atom_idx, &[x, y, z]) in coords.iter().enumerate() {
                traj_array[[frame_idx, atom_idx, 0]] = x;
                traj_array[[frame_idx, atom_idx, 1]] = y;
                traj_array[[frame_idx, atom_idx, 2]] = z;
            }

            if let Some(box_dims) = &all_boxes[frame_idx] {
                has_box = true;
                for (i, &val) in unit_cell_angstrom_to_nm(box_dims).iter().enumerate() {
                    box_array[[frame_idx, i]] = val;
                }
            }
        }

        let box_result = if has_box {
            Some(box_array.to_pyarray_bound(py))
        } else {
            None
        };

        Ok((traj_array.to_pyarray_bound(py), box_result))
    }
}

#[pyfunction]
#[pyo3(name = "read_dcd_header")]
fn read_dcd_header_py<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let header = read_dcd_header(path).map_err(PyIOError::new_err)?;

    let dict = PyDict::new_bound(py);
    dict.set_item("n_frames", header.n_frames)?;
    dict.set_item("n_atoms", header.n_atoms)?;
    dict.set_item("start_timestep", header.start_timestep)?;
    dict.set_item("timestep_interval", header.timestep_interval)?;
    dict.set_item("timestep", header.timestep)?;
    dict.set_item("has_unit_cell", header.has_unit_cell)?;
    dict.set_item("is_charmm", header.is_charmm)?;
    dict.set_item("is_64bit", header.is_64bit)?;
    dict.set_item("is_big_endian", header.is_big_endian)?;
    dict.set_item("titles", PyList::new_bound(py, &header.titles))?;
    dict.set_item("first_frame_offset", header.first_frame_offset)?;
    dict.set_item("frame_size", header.frame_size)?;

    Ok(dict)
}

// ============================================================================
// FINGERPRINT SESSION
// ============================================================================

#[pyclass(name = "FingerprintMode", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyFingerprintMode {
    Target = 0,
    Binder = 1,
}

#[pyclass(name = "FingerprintSession")]
struct PyFingerprintSession {
    topology: Topology,
    /// Per-atom LJ σ (nm) and ε (kJ/mol) for the fingerprint calculation.
    fp_sigmas: Vec<f64>,
    fp_epsilons: Vec<f64>,
    dcd_reader: Option<DcdReader>,
    target_residues: Vec<usize>,
    binder_residues: Vec<usize>,
    fingerprint_mode: PyFingerprintMode,
    return_residue_names: bool,
    // Cached selections
    target_selection: Option<AtomSelection>,
    binder_atom_indices: Vec<usize>,
}

#[pymethods]
impl PyFingerprintSession {
    #[new]
    #[pyo3(signature = (topology_path, dcd_path=None))]
    fn new(topology_path: &str, dcd_path: Option<&str>) -> PyResult<Self> {
        let topology = parse_prmtop(topology_path)
            .map_err(|e| PyIOError::new_err(format!("Failed to read topology: {}", e)))?;

        let dcd_reader = if let Some(path) = dcd_path {
            Some(
                DcdReader::open(path)
                    .map_err(|e| PyIOError::new_err(format!("Failed to open DCD: {}", e)))?,
            )
        } else {
            None
        };

        let (fp_sigmas, fp_epsilons) = lj_nm_kj(&topology);
        Ok(PyFingerprintSession {
            topology,
            fp_sigmas,
            fp_epsilons,
            dcd_reader,
            target_residues: Vec::new(),
            binder_residues: Vec::new(),
            fingerprint_mode: PyFingerprintMode::Target,
            return_residue_names: false,
            target_selection: None,
            binder_atom_indices: Vec::new(),
        })
    }

    fn set_target_residues(&mut self, residue_indices: Vec<usize>) -> PyResult<()> {
        let selection = self
            .topology
            .build_selection(&residue_indices)
            .map_err(PyValueError::new_err)?;
        self.target_residues = residue_indices;
        self.target_selection = Some(selection);
        Ok(())
    }

    fn set_binder_residues(&mut self, residue_indices: Vec<usize>) -> PyResult<()> {
        // Check for overlap with target residues
        if !self.target_residues.is_empty() {
            let target_set: std::collections::HashSet<usize> =
                self.target_residues.iter().copied().collect();
            for &idx in &residue_indices {
                if target_set.contains(&idx) {
                    return Err(PyValueError::new_err(format!(
                        "Binder and target selections overlap at residue {}",
                        idx
                    )));
                }
            }
        }

        let indices = self
            .topology
            .get_atom_indices_for_residues(&residue_indices)
            .map_err(PyValueError::new_err)?;
        self.binder_residues = residue_indices;
        self.binder_atom_indices = indices;
        Ok(())
    }

    fn set_fingerprint_mode(&mut self, mode: PyFingerprintMode) -> PyResult<()> {
        self.fingerprint_mode = mode;
        Ok(())
    }

    #[getter]
    fn return_residue_names(&self) -> bool {
        self.return_residue_names
    }

    #[setter]
    fn set_return_residue_names(&mut self, value: bool) {
        self.return_residue_names = value;
    }

    fn compute_next_frame<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyObject>> {
        let reader = self
            .dcd_reader
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("No DCD file loaded"))?;

        let frame_data = reader.read_frame().map_err(PyIOError::new_err)?;

        let (positions, _box_info) = match frame_data {
            Some(data) => data,
            None => return Ok(None),
        };
        // Fingerprint follows OpenMM conventions (nm, kJ/mol).
        let positions = coords_angstrom_to_nm(&positions);

        if self.target_selection.is_none() {
            return Err(PyValueError::new_err("Target selection not set"));
        }
        if self.binder_atom_indices.is_empty() && self.binder_residues.is_empty() {
            return Err(PyValueError::new_err("Binder selection not set"));
        }

        // Determine which residues to fingerprint and which are partners based on mode
        let (fingerprint_residues, partner_indices) = match self.fingerprint_mode {
            PyFingerprintMode::Target => {
                let selection = self.target_selection.as_ref().unwrap();
                let n_residues = selection.residue_offsets.len() - 1;
                let mut residues = Vec::with_capacity(n_residues);
                for r in 0..n_residues {
                    let start = selection.residue_offsets[r];
                    let end = selection.residue_offsets[r + 1];
                    let atom_indices = &selection.atom_indices[start..end];
                    let residue = ResidueData::from_global_indices(
                        &positions,
                        self.topology.charges(),
                        &self.fp_sigmas,
                        &self.fp_epsilons,
                        atom_indices,
                    );
                    residues.push(residue);
                }
                (residues, self.binder_atom_indices.clone())
            }
            PyFingerprintMode::Binder => {
                // Build binder selection for fingerprinting
                let binder_selection = self
                    .topology
                    .build_selection(&self.binder_residues)
                    .map_err(PyValueError::new_err)?;
                let n_residues = binder_selection.residue_offsets.len() - 1;
                let mut residues = Vec::with_capacity(n_residues);
                for r in 0..n_residues {
                    let start = binder_selection.residue_offsets[r];
                    let end = binder_selection.residue_offsets[r + 1];
                    let atom_indices = &binder_selection.atom_indices[start..end];
                    let residue = ResidueData::from_global_indices(
                        &positions,
                        self.topology.charges(),
                        &self.fp_sigmas,
                        &self.fp_epsilons,
                        atom_indices,
                    );
                    residues.push(residue);
                }
                // Partner is the target atoms
                let target_selection = self.target_selection.as_ref().unwrap();
                (residues, target_selection.atom_indices.clone())
            }
        };

        let partner = PartnerData::new(
            &positions,
            self.topology.charges(),
            &self.fp_sigmas,
            &self.fp_epsilons,
            &partner_indices,
        );

        let (elec, vdw) = compute_fingerprints_from_residues(&fingerprint_residues, &partner);

        let vdw_arr = PyArray1::from_vec_bound(py, vdw);
        let elec_arr = PyArray1::from_vec_bound(py, elec);

        if self.return_residue_names {
            let indices = match self.fingerprint_mode {
                PyFingerprintMode::Target => &self.target_residues,
                PyFingerprintMode::Binder => &self.binder_residues,
            };
            let labels: Vec<&str> = indices
                .iter()
                .filter_map(|&i| self.topology.residue_labels().get(i).map(|s| s.as_str()))
                .collect();
            let names = PyList::new_bound(py, &labels);
            Ok(Some((vdw_arr, elec_arr, names).into_py(py)))
        } else {
            Ok(Some((vdw_arr, elec_arr).into_py(py)))
        }
    }

    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<PyObject>> {
        self.compute_next_frame(py)
    }

    // Properties

    #[getter]
    fn n_atoms(&self) -> usize {
        self.topology.n_atoms()
    }

    #[getter]
    fn n_residues(&self) -> usize {
        self.topology.n_residues()
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.dcd_reader.as_ref().map(|r| r.n_frames()).unwrap_or(0)
    }

    #[getter]
    fn current_frame(&self) -> usize {
        self.dcd_reader
            .as_ref()
            .map(|r| r.current_frame())
            .unwrap_or(0)
    }

    fn seek(&mut self, frame: usize) -> PyResult<()> {
        let reader = self
            .dcd_reader
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("No DCD trajectory loaded"))?;
        reader.seek_frame(frame).map_err(PyIOError::new_err)
    }

    #[getter]
    fn residue_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let indices = match self.fingerprint_mode {
            PyFingerprintMode::Target => &self.target_residues,
            PyFingerprintMode::Binder => &self.binder_residues,
        };
        let labels: Vec<&str> = indices
            .iter()
            .filter_map(|&i| self.topology.residue_labels().get(i).map(|s| s.as_str()))
            .collect();
        PyList::new_bound(py, &labels)
    }

    #[getter]
    fn n_fingerprint_residues(&self) -> usize {
        match self.fingerprint_mode {
            PyFingerprintMode::Target => self.target_residues.len(),
            PyFingerprintMode::Binder => self.binder_residues.len(),
        }
    }

    #[getter]
    fn fingerprint_mode(&self) -> PyFingerprintMode {
        self.fingerprint_mode
    }

    /// Get the binder residue indices (0-based).
    #[getter]
    fn binder_residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, &self.binder_residues)
    }

    /// Get the target residue indices (0-based).
    #[getter]
    fn target_residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        PyList::new_bound(py, &self.target_residues)
    }

    /// Get the binder residue labels directly (independent of fingerprint_mode).
    #[getter]
    fn binder_residue_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let labels: Vec<&str> = self
            .binder_residues
            .iter()
            .filter_map(|&i| self.topology.residue_labels().get(i).map(|s| s.as_str()))
            .collect();
        PyList::new_bound(py, &labels)
    }

    /// Get the target residue labels directly (independent of fingerprint_mode).
    #[getter]
    fn target_residue_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let labels: Vec<&str> = self
            .target_residues
            .iter()
            .filter_map(|&i| self.topology.residue_labels().get(i).map(|s| s.as_str()))
            .collect();
        PyList::new_bound(py, &labels)
    }
}

// ============================================================================
// MM-PBSA: Configuration types
// ============================================================================

#[pyclass(name = "GbModel", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyGbModel {
    Hct = 0,
    ObcI = 1,
    ObcII = 2,
}

impl PyGbModel {
    fn to_rust(&self) -> GbModel {
        match self {
            PyGbModel::Hct => GbModel::Hct,
            PyGbModel::ObcI => GbModel::ObcI,
            PyGbModel::ObcII => GbModel::ObcII,
        }
    }
}

#[pyclass(name = "GbParams")]
#[derive(Clone)]
struct PyGbParams {
    inner: GbParams,
}

#[pymethods]
impl PyGbParams {
    #[new]
    #[pyo3(signature = (model=None, solute_dielectric=None, solvent_dielectric=None, salt_concentration=None, temperature=None, offset=None, rgbmax=None, cutoff=None))]
    fn new(
        model: Option<PyGbModel>,
        solute_dielectric: Option<f64>,
        solvent_dielectric: Option<f64>,
        salt_concentration: Option<f64>,
        temperature: Option<f64>,
        offset: Option<f64>,
        rgbmax: Option<f64>,
        cutoff: Option<f64>,
    ) -> Self {
        let mut params = GbParams::default();
        if let Some(m) = model {
            params.model = m.to_rust();
        }
        if let Some(v) = solute_dielectric {
            params.solute_dielectric = v;
        }
        if let Some(v) = solvent_dielectric {
            params.solvent_dielectric = v;
        }
        if let Some(v) = salt_concentration {
            params.salt_concentration = v;
        }
        if let Some(v) = temperature {
            params.temperature = v;
        }
        if let Some(v) = offset {
            params.offset = v;
        }
        if let Some(v) = rgbmax {
            params.rgbmax = v;
        }
        if let Some(v) = cutoff {
            params.cutoff = v;
        }
        PyGbParams { inner: params }
    }

    #[getter]
    fn solute_dielectric(&self) -> f64 {
        self.inner.solute_dielectric
    }
    #[getter]
    fn solvent_dielectric(&self) -> f64 {
        self.inner.solvent_dielectric
    }
    #[getter]
    fn salt_concentration(&self) -> f64 {
        self.inner.salt_concentration
    }
    #[getter]
    fn temperature(&self) -> f64 {
        self.inner.temperature
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }
}

#[pyclass(name = "PbParams")]
#[derive(Clone)]
struct PyPbParams {
    inner: PbParams,
}

#[pymethods]
impl PyPbParams {
    #[new]
    #[pyo3(signature = (grid_spacing=None, grid_buffer=None, solute_dielectric=None, solvent_dielectric=None, salt_concentration=None, temperature=None, probe_radius=None, ion_radius=None, tolerance=None, max_iterations=None, fillratio=None, fscale=None))]
    fn new(
        grid_spacing: Option<f64>,
        grid_buffer: Option<f64>,
        solute_dielectric: Option<f64>,
        solvent_dielectric: Option<f64>,
        salt_concentration: Option<f64>,
        temperature: Option<f64>,
        probe_radius: Option<f64>,
        ion_radius: Option<f64>,
        tolerance: Option<f64>,
        max_iterations: Option<usize>,
        fillratio: Option<f64>,
        fscale: Option<usize>,
    ) -> Self {
        let mut params = PbParams::default();
        if let Some(v) = grid_spacing {
            params.grid_spacing = v;
        }
        if let Some(v) = grid_buffer {
            params.grid_buffer = v;
        }
        if let Some(v) = solute_dielectric {
            params.solute_dielectric = v;
        }
        if let Some(v) = solvent_dielectric {
            params.solvent_dielectric = v;
        }
        if let Some(v) = salt_concentration {
            params.salt_concentration = v;
        }
        if let Some(v) = temperature {
            params.temperature = v;
        }
        if let Some(v) = probe_radius {
            params.probe_radius = v;
        }
        if let Some(v) = ion_radius {
            params.ion_radius = v;
        }
        if let Some(v) = tolerance {
            params.tolerance = v;
        }
        if let Some(v) = max_iterations {
            params.max_iterations = v;
        }
        if let Some(v) = fillratio {
            params.fillratio = v;
        }
        if let Some(v) = fscale {
            params.fscale = v;
        }
        PyPbParams { inner: params }
    }

    #[getter]
    fn grid_spacing(&self) -> f64 {
        self.inner.grid_spacing
    }
    #[getter]
    fn solute_dielectric(&self) -> f64 {
        self.inner.solute_dielectric
    }
    #[getter]
    fn solvent_dielectric(&self) -> f64 {
        self.inner.solvent_dielectric
    }
    #[getter]
    fn salt_concentration(&self) -> f64 {
        self.inner.salt_concentration
    }
    #[getter]
    fn temperature(&self) -> f64 {
        self.inner.temperature
    }
}

#[pyclass(name = "SaParams")]
#[derive(Clone)]
struct PySaParams {
    inner: SaParams,
}

#[pymethods]
impl PySaParams {
    #[new]
    #[pyo3(signature = (surface_tension=None, offset=None, probe_radius=None, n_sphere_points=None))]
    fn new(
        surface_tension: Option<f64>,
        offset: Option<f64>,
        probe_radius: Option<f64>,
        n_sphere_points: Option<usize>,
    ) -> Self {
        let mut params = SaParams::default();
        if let Some(v) = surface_tension {
            params.surface_tension = v;
        }
        if let Some(v) = offset {
            params.offset = v;
        }
        if let Some(v) = probe_radius {
            params.probe_radius = v;
        }
        if let Some(v) = n_sphere_points {
            params.n_sphere_points = v;
        }
        PySaParams { inner: params }
    }

    #[getter]
    fn surface_tension(&self) -> f64 {
        self.inner.surface_tension
    }
    #[getter]
    fn offset(&self) -> f64 {
        self.inner.offset
    }
    #[getter]
    fn probe_radius(&self) -> f64 {
        self.inner.probe_radius
    }
    #[getter]
    fn n_sphere_points(&self) -> usize {
        self.inner.n_sphere_points
    }
}

// ============================================================================
// MM-PBSA: Result types
// ============================================================================

#[pyclass(name = "MmEnergy")]
struct PyMmEnergy {
    inner: mm_energy::MmEnergy,
}

#[pymethods]
impl PyMmEnergy {
    #[getter]
    fn bond(&self) -> f64 {
        self.inner.bond
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.inner.angle
    }
    #[getter]
    fn dihedral(&self) -> f64 {
        self.inner.dihedral
    }
    #[getter]
    fn vdw(&self) -> f64 {
        self.inner.vdw
    }
    #[getter]
    fn elec(&self) -> f64 {
        self.inner.elec
    }
    #[getter]
    fn vdw_14(&self) -> f64 {
        self.inner.vdw_14
    }
    #[getter]
    fn elec_14(&self) -> f64 {
        self.inner.elec_14
    }

    fn total(&self) -> f64 {
        self.inner.total()
    }
}

#[pyclass(name = "GbEnergy")]
struct PyGbEnergy {
    inner: gb_energy::GbEnergy,
}

#[pymethods]
impl PyGbEnergy {
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total
    }

    fn born_radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.born_radii.clone())
    }
}

#[pyclass(name = "SaEnergy")]
struct PySaEnergy {
    inner: sa_energy::SaEnergy,
}

#[pymethods]
impl PySaEnergy {
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total
    }
    #[getter]
    fn total_sasa(&self) -> f64 {
        self.inner.total_sasa
    }

    fn per_atom_sasa<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec_bound(py, self.inner.per_atom_sasa.clone())
    }
}

#[pyclass(name = "FrameEnergy")]
struct PyFrameEnergy {
    inner: binding::FrameEnergy,
}

#[pymethods]
impl PyFrameEnergy {
    #[getter]
    fn delta_mm(&self) -> f64 {
        self.inner.delta_mm
    }
    #[getter]
    fn delta_polar(&self) -> f64 {
        self.inner.delta_polar
    }
    /// Backward-compatible alias.
    #[getter]
    fn delta_gb(&self) -> f64 {
        self.inner.delta_polar
    }
    #[getter]
    fn delta_sa(&self) -> f64 {
        self.inner.delta_sa
    }
    #[getter]
    fn delta_total(&self) -> f64 {
        self.inner.delta_total
    }

    #[getter]
    fn complex_mm(&self) -> f64 {
        self.inner.complex.mm
    }
    #[getter]
    fn complex_polar(&self) -> f64 {
        self.inner.complex.polar
    }
    #[getter]
    fn complex_gb(&self) -> f64 {
        self.inner.complex.polar
    }
    #[getter]
    fn complex_sa(&self) -> f64 {
        self.inner.complex.sa
    }
    #[getter]
    fn complex_total(&self) -> f64 {
        self.inner.complex.total()
    }

    #[getter]
    fn receptor_mm(&self) -> f64 {
        self.inner.receptor.mm
    }
    #[getter]
    fn receptor_polar(&self) -> f64 {
        self.inner.receptor.polar
    }
    #[getter]
    fn receptor_gb(&self) -> f64 {
        self.inner.receptor.polar
    }
    #[getter]
    fn receptor_sa(&self) -> f64 {
        self.inner.receptor.sa
    }
    #[getter]
    fn receptor_total(&self) -> f64 {
        self.inner.receptor.total()
    }

    #[getter]
    fn ligand_mm(&self) -> f64 {
        self.inner.ligand.mm
    }
    #[getter]
    fn ligand_polar(&self) -> f64 {
        self.inner.ligand.polar
    }
    #[getter]
    fn ligand_gb(&self) -> f64 {
        self.inner.ligand.polar
    }
    #[getter]
    fn ligand_sa(&self) -> f64 {
        self.inner.ligand.sa
    }
    #[getter]
    fn ligand_total(&self) -> f64 {
        self.inner.ligand.total()
    }
}

#[pyclass(name = "BindingResult")]
struct PyBindingResult {
    inner: binding::BindingResult,
}

#[pymethods]
impl PyBindingResult {
    #[getter]
    fn mean_delta_mm(&self) -> f64 {
        self.inner.mean_delta_mm
    }
    #[getter]
    fn mean_delta_polar(&self) -> f64 {
        self.inner.mean_delta_polar
    }
    #[getter]
    fn mean_delta_gb(&self) -> f64 {
        self.inner.mean_delta_polar
    }
    #[getter]
    fn mean_delta_sa(&self) -> f64 {
        self.inner.mean_delta_sa
    }
    #[getter]
    fn mean_delta_total(&self) -> f64 {
        self.inner.mean_delta_total
    }
    #[getter]
    fn std_delta_total(&self) -> f64 {
        self.inner.std_delta_total
    }
    #[getter]
    fn std_delta_mm(&self) -> f64 {
        self.inner.std_delta_mm
    }
    #[getter]
    fn std_delta_polar(&self) -> f64 {
        self.inner.std_delta_polar
    }
    #[getter]
    fn std_delta_gb(&self) -> f64 {
        self.inner.std_delta_polar
    }
    #[getter]
    fn std_delta_sa(&self) -> f64 {
        self.inner.std_delta_sa
    }
    #[getter]
    fn sem_delta_total(&self) -> f64 {
        self.inner.sem_delta_total
    }

    #[getter]
    fn frames(&self) -> Vec<PyFrameEnergy> {
        self.inner
            .frames
            .iter()
            .map(|f| PyFrameEnergy { inner: f.clone() })
            .collect()
    }

    fn last_frame_coords<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.inner.last_frame_coords.len();
        let mut arr = Array2::<f64>::zeros((n, 3));
        for (i, &[x, y, z]) in self.inner.last_frame_coords.iter().enumerate() {
            arr[[i, 0]] = x;
            arr[[i, 1]] = y;
            arr[[i, 2]] = z;
        }
        arr.to_pyarray_bound(py)
    }
}

#[pyclass(name = "ResidueContribution")]
struct PyResidueContribution {
    inner: decomposition::ResidueContribution,
}

#[pymethods]
impl PyResidueContribution {
    #[getter]
    fn residue_index(&self) -> usize {
        self.inner.residue_index
    }
    #[getter]
    fn residue_label(&self) -> &str {
        &self.inner.residue_label
    }
    #[getter]
    fn vdw(&self) -> f64 {
        self.inner.vdw
    }
    #[getter]
    fn elec(&self) -> f64 {
        self.inner.elec
    }
    #[getter]
    fn polar(&self) -> f64 {
        self.inner.polar
    }
    #[getter]
    fn gb(&self) -> f64 {
        self.inner.polar
    }
    #[getter]
    fn sa(&self) -> f64 {
        self.inner.sa
    }

    fn total(&self) -> f64 {
        self.inner.total()
    }
}

#[pyclass(name = "DecompositionResult")]
struct PyDecompositionResult {
    inner: decomposition::DecompositionResult,
}

#[pymethods]
impl PyDecompositionResult {
    #[getter]
    fn receptor_residues(&self) -> Vec<PyResidueContribution> {
        self.inner
            .receptor_residues
            .iter()
            .map(|r| PyResidueContribution { inner: r.clone() })
            .collect()
    }
    #[getter]
    fn ligand_residues(&self) -> Vec<PyResidueContribution> {
        self.inner
            .ligand_residues
            .iter()
            .map(|r| PyResidueContribution { inner: r.clone() })
            .collect()
    }
}

#[pyclass(name = "EntropyEstimate")]
struct PyEntropyEstimate {
    inner: entropy::EntropyEstimate,
}

#[pymethods]
impl PyEntropyEstimate {
    #[getter]
    fn minus_tds(&self) -> f64 {
        self.inner.minus_tds
    }
    #[getter]
    fn method(&self) -> String {
        match self.inner.method {
            entropy::EntropyMethod::InteractionEntropy => "interaction_entropy".to_string(),
            entropy::EntropyMethod::QuasiHarmonic => "quasi_harmonic".to_string(),
        }
    }
}

// ============================================================================
// MM-PBSA: MdcrdReader
// ============================================================================

#[pyclass(name = "MdcrdReader")]
struct PyMdcrdReader {
    reader: MdcrdReader,
}

#[pymethods]
impl PyMdcrdReader {
    #[new]
    fn new(path: &str, n_atoms: usize, has_box: bool) -> PyResult<Self> {
        let reader = MdcrdReader::open(path, n_atoms, has_box).map_err(PyIOError::new_err)?;
        Ok(PyMdcrdReader { reader })
    }

    fn read_frame<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match self.reader.read_frame() {
            Ok(Some((coords, _box_dims))) => {
                let n = coords.len();
                let mut arr = Array2::<f64>::zeros((n, 3));
                for (i, &[x, y, z]) in coords.iter().enumerate() {
                    arr[[i, 0]] = x;
                    arr[[i, 1]] = y;
                    arr[[i, 2]] = z;
                }
                Ok(Some(arr.to_pyarray_bound(py)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(PyIOError::new_err(e)),
        }
    }

    #[getter]
    fn current_frame(&self) -> usize {
        self.reader.current_frame()
    }

    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.read_frame(py)
    }
}

// ============================================================================
// MM-PBSA: Functions
// ============================================================================

#[pyfunction]
#[pyo3(name = "compute_mm_energy")]
fn compute_mm_energy_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
) -> PyResult<PyMmEnergy> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let inner = mm_energy::compute_mm_energy(&topology.inner, &coords_vec);
    Ok(PyMmEnergy { inner })
}

#[pyfunction]
#[pyo3(name = "compute_gb_energy", signature = (topology, coords, gb_params=None))]
fn compute_gb_energy_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    gb_params: Option<&PyGbParams>,
) -> PyResult<PyGbEnergy> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let params = gb_params.map(|p| p.inner.clone()).unwrap_or_default();
    let inner = gb_energy::compute_gb_energy(&topology.inner, &coords_vec, &params);
    Ok(PyGbEnergy { inner })
}

#[pyfunction]
#[pyo3(name = "compute_sa_energy", signature = (topology, coords, sa_params=None))]
fn compute_sa_energy_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    sa_params: Option<&PySaParams>,
) -> PyResult<PySaEnergy> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let params = sa_params.map(|p| p.inner.clone()).unwrap_or_default();
    let inner = sa_energy::compute_sa_energy(&topology.inner, &coords_vec, &params);
    Ok(PySaEnergy { inner })
}

/// Build a SolvationMethod from optional Python params.
fn build_solvation_method(
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
) -> SolvationMethod {
    if let Some(pb) = pb_params {
        SolvationMethod::PB(pb.inner.clone())
    } else {
        SolvationMethod::GB(gb_params.map(|p| p.inner.clone()).unwrap_or_default())
    }
}

#[pyfunction]
#[pyo3(name = "compute_binding_energy", signature = (topology, trajectory_path, receptor_residues, ligand_residues, gb_params=None, pb_params=None, sa_params=None, trajectory_format=None, has_box=false, stride=1, start_frame=0, end_frame=usize::MAX))]
fn compute_binding_energy_py(
    topology: &Bound<'_, PyAny>,
    trajectory_path: &str,
    receptor_residues: Vec<usize>,
    ligand_residues: Vec<usize>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    trajectory_format: Option<&str>,
    has_box: bool,
    stride: usize,
    start_frame: usize,
    end_frame: usize,
) -> PyResult<PyBindingResult> {
    let topo = if let Ok(t) = topology.extract::<PyRef<PyTopology>>() {
        t.inner.clone()
    } else if let Ok(path) = topology.extract::<&str>() {
        parse_prmtop(path).map_err(PyIOError::new_err)?
    } else {
        return Err(PyValueError::new_err(
            "topology must be an AmberTopology object or a path string",
        ));
    };
    let fmt = match trajectory_format.unwrap_or("mdcrd") {
        "dcd" => TrajectoryFormat::Dcd,
        _ => TrajectoryFormat::Mdcrd { has_box },
    };
    let config = BindingConfig {
        receptor_residues,
        ligand_residues,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
        trajectory_format: fmt,
        stride,
        start_frame,
        end_frame,
    };
    let inner =
        binding::compute_binding_energy(&topo, std::path::Path::new(trajectory_path), &config)
            .map_err(PyValueError::new_err)?;
    Ok(PyBindingResult { inner })
}

#[pyfunction]
#[pyo3(name = "compute_binding_energy_single_frame", signature = (topology, coords, receptor_residues, ligand_residues, gb_params=None, pb_params=None, sa_params=None))]
fn compute_binding_energy_single_frame_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    receptor_residues: Vec<usize>,
    ligand_residues: Vec<usize>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
) -> PyResult<PyFrameEnergy> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let config = BindingConfig {
        receptor_residues,
        ligand_residues,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
        trajectory_format: TrajectoryFormat::Mdcrd { has_box: false },
        stride: 1,
        start_frame: 0,
        end_frame: 0,
    };
    let inner = binding::compute_binding_energy_single_frame(&topology.inner, &coords_vec, &config)
        .map_err(PyValueError::new_err)?;
    Ok(PyFrameEnergy { inner })
}

#[pyfunction]
#[pyo3(name = "decompose_binding_energy", signature = (topology, coords, receptor_residues, ligand_residues, gb_params=None, sa_params=None))]
fn decompose_binding_energy_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    receptor_residues: Vec<usize>,
    ligand_residues: Vec<usize>,
    gb_params: Option<&PyGbParams>,
    sa_params: Option<&PySaParams>,
) -> PyResult<PyDecompositionResult> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let gb = gb_params.map(|p| p.inner.clone()).unwrap_or_default();
    let sa = sa_params.map(|p| p.inner.clone()).unwrap_or_default();
    let inner = decomposition::decompose_binding_energy(
        &topology.inner,
        &coords_vec,
        &receptor_residues,
        &ligand_residues,
        &gb,
        &sa,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyDecompositionResult { inner })
}

#[pyfunction]
#[pyo3(name = "interaction_entropy", signature = (frames, temperature=298.15))]
fn interaction_entropy_py(
    frames: Vec<PyRef<PyFrameEnergy>>,
    temperature: f64,
) -> Option<PyEntropyEstimate> {
    let frame_refs: Vec<binding::FrameEnergy> = frames.iter().map(|f| f.inner.clone()).collect();
    entropy::interaction_entropy(&frame_refs, temperature).map(|inner| PyEntropyEstimate { inner })
}

#[pyfunction]
#[pyo3(name = "quasi_harmonic_entropy", signature = (trajectory_3d, masses, temperature=298.15))]
fn quasi_harmonic_entropy_py(
    trajectory_3d: PyReadonlyArray3<f64>,
    masses: PyReadonlyArray1<f64>,
    temperature: f64,
) -> Option<PyEntropyEstimate> {
    let traj = array3_to_trajectory(&trajectory_3d.as_array());
    let masses_vec: Vec<f64> = masses.as_array().iter().copied().collect();
    entropy::quasi_harmonic_entropy(&traj, &masses_vec, temperature)
        .map(|inner| PyEntropyEstimate { inner })
}

#[pyclass(name = "PbEnergy")]
struct PyPbEnergy {
    inner: pb_energy::PbEnergy,
}

#[pymethods]
impl PyPbEnergy {
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total
    }
}

#[pyfunction]
#[pyo3(name = "compute_pb_energy", signature = (topology, coords, pb_params=None, solute_residues=None))]
fn compute_pb_energy_py(
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    pb_params: Option<&PyPbParams>,
    solute_residues: Option<Vec<usize>>,
) -> PyResult<PyPbEnergy> {
    let coords_nm = array2_to_coords(&coords.as_array());
    let coords_vec = coords_nm_to_angstrom(&coords_nm);
    let params = pb_params.map(|p| p.inner.clone()).unwrap_or_default();
    let inner = pb_energy::compute_pb_energy_solvated(
        &topology.inner,
        &coords_vec,
        &params,
        solute_residues.as_deref(),
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyPbEnergy { inner })
}

#[pyfunction]
#[pyo3(name = "extract_subtopology")]
fn extract_subtopology_py(topology: &PyTopology, atom_indices: Vec<usize>) -> PyResult<PyTopology> {
    let inner = topology
        .inner
        .subset(&atom_indices)
        .map_err(PyValueError::new_err)?;
    Ok(PyTopology { inner })
}

// ============================================================================
// ipSAE
// ============================================================================

fn chain_pair_to_dict<'py>(
    py: Python<'py>,
    pair: &rst_ipsae::ChainPairScore,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("chain1", &pair.chain1)?;
    d.set_item("chain2", &pair.chain2)?;
    d.set_item("pDockQ", pair.pdockq)?;
    d.set_item("pDockQ2", pair.pdockq2)?;
    d.set_item("LIS", pair.lis)?;
    d.set_item("ipTM", pair.iptm)?;
    d.set_item("ipSAE", pair.ipsae)?;
    Ok(d)
}

fn ipsae_result_to_dict<'py>(
    py: Python<'py>,
    result: &rst_ipsae::IpsaeResult,
) -> PyResult<Bound<'py, PyDict>> {
    let directed: Vec<Bound<'py, PyDict>> = result
        .directed_pairs
        .iter()
        .map(|p| chain_pair_to_dict(py, p))
        .collect::<PyResult<_>>()?;
    let max: Vec<Bound<'py, PyDict>> = result
        .max_pairs
        .iter()
        .map(|p| chain_pair_to_dict(py, p))
        .collect::<PyResult<_>>()?;

    let out = PyDict::new_bound(py);
    out.set_item("directed_pairs", PyList::new_bound(py, &directed))?;
    out.set_item("max_pairs", PyList::new_bound(py, &max))?;
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "compute_ipsae", signature = (structure_path, plddt, pae, pdockq_cutoff=8.0, pae_cutoff=12.0))]
fn compute_ipsae_py<'py>(
    py: Python<'py>,
    structure_path: &str,
    plddt: PyReadonlyArray1<'py, f64>,
    pae: PyReadonlyArray1<'py, f64>,
    pdockq_cutoff: f64,
    pae_cutoff: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let params = ScoringParams {
        pdockq_cutoff,
        pae_cutoff,
    };
    let plddt_slice = plddt.as_slice().map_err(PyValueError::new_err)?;
    let pae_slice = pae.as_slice().map_err(PyValueError::new_err)?;

    let result = rst_ipsae::compute_ipsae(
        std::path::Path::new(structure_path),
        plddt_slice,
        pae_slice,
        &params,
    )
    .map_err(PyValueError::new_err)?;

    ipsae_result_to_dict(py, &result)
}

#[pyfunction]
#[pyo3(name = "compute_ipsae_from_arrays", signature = (coords, chains, chain_types, plddt, pae, pdockq_cutoff=8.0, pae_cutoff=12.0))]
fn compute_ipsae_from_arrays_py<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    chains: Vec<String>,
    chain_types: std::collections::HashMap<String, String>,
    plddt: PyReadonlyArray1<'py, f64>,
    pae: PyReadonlyArray1<'py, f64>,
    pdockq_cutoff: f64,
    pae_cutoff: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let coords_arr = coords.as_array();
    let n = coords_arr.shape()[0];
    let mut coord_vec = Vec::with_capacity(n);
    for i in 0..n {
        coord_vec.push([coords_arr[[i, 0]], coords_arr[[i, 1]], coords_arr[[i, 2]]]);
    }

    let rust_chain_types: std::collections::HashMap<String, ChainType> = chain_types
        .into_iter()
        .map(|(k, v)| {
            let ct = if v == "nucleic_acid" {
                ChainType::NucleicAcid
            } else {
                ChainType::Protein
            };
            (k, ct)
        })
        .collect();

    // Derive residue_names from chain_types (default to protein-like names)
    let residue_names: Vec<String> = chains
        .iter()
        .map(|c| {
            if rust_chain_types.get(c) == Some(&ChainType::NucleicAcid) {
                "DA".to_string()
            } else {
                "ALA".to_string()
            }
        })
        .collect();

    let structure = rst_ipsae::Structure {
        coords: coord_vec,
        chains,
        residue_names,
        chain_types: rust_chain_types,
    };

    let params = ScoringParams {
        pdockq_cutoff,
        pae_cutoff,
    };
    let plddt_slice = plddt.as_slice().map_err(PyValueError::new_err)?;
    let pae_slice = pae.as_slice().map_err(PyValueError::new_err)?;

    let result =
        rst_ipsae::scoring::compute_ipsae_scores(&structure, plddt_slice, pae_slice, &params)
            .map_err(PyValueError::new_err)?;

    ipsae_result_to_dict(py, &result)
}

// ============================================================================
// TLEAP: SystemBuilder and System
// ============================================================================

/// A molecular system built from PDB, mol2, or mmCIF files.
///
/// Holds atoms, bonds, residues, and optional periodic box information.
/// Created via `SystemBuilder.load_pdb()`, `SystemBuilder.load_mol2()`,
/// `SystemBuilder.load_mmcif()`, or `SystemBuilder.combine()`.
#[pyclass(name = "System")]
struct PySystem {
    inner: rst_tleap::System,
}

#[pymethods]
impl PySystem {
    /// Number of atoms in the system.
    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    /// Number of residues in the system.
    #[getter]
    fn n_residues(&self) -> usize {
        self.inner.n_residues()
    }

    /// Total charge of the system (sum of all atom partial charges).
    #[getter]
    fn total_charge(&self) -> f64 {
        self.inner.total_charge()
    }

    /// Periodic box dimensions [x, y, z] in Angstroms, or None for vacuum.
    #[getter]
    fn box_dimensions(&self) -> Option<[f64; 3]> {
        self.inner.box_dimensions
    }

    /// Periodic box angles [alpha, beta, gamma] in degrees, or None.
    #[getter]
    fn box_angles(&self) -> Option<[f64; 3]> {
        self.inner.box_angles
    }

    fn __repr__(&self) -> String {
        format!(
            "<System: {} atoms, {} residues, charge={:.2}>",
            self.inner.n_atoms(),
            self.inner.n_residues(),
            self.inner.total_charge()
        )
    }
}

/// High-level molecular system builder (tleap replacement).
///
/// Provides a programmatic API for building molecular systems:
/// load force fields, load structures, combine, solvate, add ions,
/// and write AMBER prmtop/inpcrd/PDB output files.
///
/// # Example
///
/// ```python
/// builder = SystemBuilder()
/// builder.load_protein_ff19sb()
/// builder.load_water_opc()
///
/// system = builder.load_pdb("protein.pdb")
/// builder.solvate_box(system, buffer=12.0)
/// builder.add_ions(system, "Na+", count="neutralize")
/// builder.write_amber(system, "system.prmtop", "system.inpcrd")
/// ```
#[pyclass(name = "SystemBuilder")]
struct PySystemBuilder {
    inner: rst_tleap::SystemBuilder,
}

#[pymethods]
impl PySystemBuilder {
    #[new]
    fn new() -> Self {
        PySystemBuilder {
            inner: rst_tleap::SystemBuilder::new(),
        }
    }

    // -- Force field loading --

    /// Load the ff19SB protein force field.
    fn load_protein_ff19sb(&mut self) -> PyResult<()> {
        self.inner
            .load_protein_ff19sb()
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the Lipid21 force field.
    fn load_lipid21(&mut self) -> PyResult<()> {
        self.inner.load_lipid21().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the GAFF2 general force field.
    fn load_gaff2(&mut self) -> PyResult<()> {
        self.inner.load_gaff2().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the OPC water model and associated ion parameters.
    fn load_water_opc(&mut self) -> PyResult<()> {
        self.inner.load_water_opc().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load a custom `.lib` or `.off` residue library file from disk.
    fn load_custom_lib(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .load_custom_lib(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(())
    }

    /// Load a custom `frcmod` parameter modification file from disk.
    fn load_custom_frcmod(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .load_custom_frcmod(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(())
    }

    // -- Structure loading --

    /// Load a PDB file and return a System.
    fn load_pdb(&self, path: &str) -> PyResult<PySystem> {
        let system = self
            .inner
            .load_pdb(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(PySystem { inner: system })
    }

    /// Load a mol2 file (pre-parameterized by antechamber) and return a System.
    fn load_mol2(&self, path: &str) -> PyResult<PySystem> {
        let system = self
            .inner
            .load_mol2(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(PySystem { inner: system })
    }

    /// Load an mmCIF file and return a System.
    fn load_mmcif(&self, path: &str) -> PyResult<PySystem> {
        let system = self
            .inner
            .load_mmcif(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(PySystem { inner: system })
    }

    /// Load a ligand file (SDF or mol2) and parameterize it with GAFF2 + AM1-BCC.
    ///
    /// Runs the antechamber pipeline internally to assign GAFF2 atom types
    /// and AM1-BCC charges, then returns a System ready for simulation.
    ///
    /// # Arguments
    /// * `path` - Path to the input file (.sdf, .mol, or .mol2).
    /// * `net_charge` - Net molecular charge (default 0).
    #[pyo3(signature = (path, net_charge=0))]
    fn load_ligand(&self, path: &str, net_charge: i32) -> PyResult<PySystem> {
        let system = self
            .inner
            .load_ligand(std::path::Path::new(path), net_charge)
            .map_err(PyValueError::new_err)?;
        Ok(PySystem { inner: system })
    }

    /// Combine multiple systems into one.
    ///
    /// All atoms, bonds, and residues are concatenated with proper index
    /// offsets. Returns a new combined System.
    fn combine(&self, systems: Vec<PyRef<PySystem>>) -> PySystem {
        let rust_systems: Vec<rst_tleap::System> =
            systems.iter().map(|s| s.inner.clone()).collect();
        let combined = self.inner.combine(rust_systems);
        PySystem { inner: combined }
    }

    // -- Solvation and ions --

    /// Solvate the system in a rectangular box of OPC water.
    ///
    /// # Arguments
    /// * `system` - System to solvate (modified in place).
    /// * `buffer` - Buffer distance in Angstroms on each side (default 12.0).
    /// * `closeness` - Scale factor on the sum of solute and solvent van der Waals radii below which a water is rejected (tleap's default, 1.0).
    #[pyo3(signature = (system, buffer=12.0, closeness=1.0))]
    fn solvate_box(&self, system: &mut PySystem, buffer: f64, closeness: f64) -> PyResult<()> {
        self.inner
            .solvate_box(&mut system.inner, buffer, closeness)
            .map_err(PyValueError::new_err)
    }

    /// Add ions to a solvated system by replacing water molecules.
    ///
    /// # Arguments
    /// * `system` - The solvated system (modified in place).
    /// * `ion` - Ion residue name (e.g. "Na+", "Cl-", "K+").
    /// * `count` - One of:
    ///   - ``"neutralize"`` (default) — add counterions to neutralize the
    ///     system charge.
    ///   - An **integer** — add exactly that many ions.
    ///   - A **float** — interpreted as a molar concentration (e.g. ``0.150``
    ///     for 150 mM).  The number of ions is computed from the water count
    ///     using ``n = round(C * n_water / (55.5 + 2*C))``.
    ///
    /// # Returns
    /// The number of ions actually placed.
    #[pyo3(signature = (system, ion, count=None))]
    fn add_ions(
        &self,
        system: &mut PySystem,
        ion: &str,
        count: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let ion_count = match count {
            None => IonCount::Neutralize,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    match s.to_lowercase().as_str() {
                        "neutralize" => IonCount::Neutralize,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "Invalid count string '{}'. \
                                 Use 'neutralize', an integer, or a float concentration in M.",
                                s
                            )));
                        }
                    }
                } else if let Ok(n) = obj.extract::<usize>() {
                    IonCount::Count(n)
                } else if let Ok(c) = obj.extract::<f64>() {
                    IonCount::Concentration(c)
                } else {
                    return Err(PyValueError::new_err(
                        "count must be 'neutralize', a positive integer, \
                         or a float concentration in M (e.g. 0.150 for 150 mM)",
                    ));
                }
            }
        };

        self.inner
            .add_ions(&mut system.inner, ion, ion_count)
            .map_err(PyValueError::new_err)
    }

    /// Add a 1:1 salt at a target molar concentration.
    ///
    /// Convenience method that (1) neutralizes the system charge with the
    /// appropriate counterion and (2) adds equal numbers of cation and anion
    /// to reach the target concentration.
    ///
    /// # Arguments
    /// * `system` - The solvated system (modified in place).
    /// * `cation` - Cation residue name (default ``"Na+"``).
    /// * `anion` - Anion residue name (default ``"Cl-"``).
    /// * `concentration` - Target salt concentration in mol/L (default 0.150
    ///   for 150 mM).
    ///
    /// # Returns
    /// Tuple ``(n_cation, n_anion)`` — total ions of each type placed
    /// (neutralization + excess).
    #[pyo3(signature = (system, cation="Na+", anion="Cl-", concentration=0.150))]
    fn add_salt(
        &self,
        system: &mut PySystem,
        cation: &str,
        anion: &str,
        concentration: f64,
    ) -> PyResult<(usize, usize)> {
        self.inner
            .add_salt(&mut system.inner, cation, anion, concentration)
            .map_err(PyValueError::new_err)
    }

    // -- Output --

    /// Write the prmtop (topology) file.
    fn write_prmtop(&self, system: &PySystem, path: &str) -> PyResult<()> {
        self.inner
            .write_prmtop(&system.inner, std::path::Path::new(path))
            .map_err(PyIOError::new_err)
    }

    /// Write the inpcrd (coordinates) file.
    fn write_inpcrd(&self, system: &PySystem, path: &str) -> PyResult<()> {
        self.inner
            .write_inpcrd(&system.inner, std::path::Path::new(path))
            .map_err(PyIOError::new_err)
    }

    /// Write a PDB file from the system.
    fn write_pdb(&self, system: &PySystem, path: &str) -> PyResult<()> {
        self.inner
            .write_pdb(&system.inner, std::path::Path::new(path))
            .map_err(PyIOError::new_err)
    }

    /// Write both prmtop and inpcrd files.
    ///
    /// # Arguments
    /// * `system` - The system to write.
    /// * `prmtop_path` - Path for the topology file.
    /// * `inpcrd_path` - Path for the coordinate file.
    fn write_amber(&self, system: &PySystem, prmtop_path: &str, inpcrd_path: &str) -> PyResult<()> {
        self.inner
            .write_prmtop(&system.inner, std::path::Path::new(prmtop_path))
            .map_err(PyIOError::new_err)?;
        self.inner
            .write_inpcrd(&system.inner, std::path::Path::new(inpcrd_path))
            .map_err(PyIOError::new_err)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        "<SystemBuilder>".to_string()
    }
}

// ============================================================================
// MINIMIZE: Configuration and Results
// ============================================================================

/// Configuration for energy minimization.
///
/// Controls steepest-descent / conjugate-gradient minimization runs.
/// All length quantities are in Angstroms, energy quantities in kcal/mol.
///
/// # Example
///
/// ```python
/// config = MinimizeConfig(max_cycles=5000, sd_cycles=500, cutoff=10.0)
/// ```
#[pyclass(name = "MinimizeConfig")]
#[derive(Clone)]
struct PyMinimizeConfig {
    inner: MinimizeConfig,
}

#[pymethods]
impl PyMinimizeConfig {
    #[new]
    #[pyo3(signature = (
        max_cycles=None,
        sd_cycles=None,
        convergence_rms=None,
        cutoff=None,
        restraint_mask=None,
        restraint_weight=None,
        initial_step_size=None,
    ))]
    fn new(
        max_cycles: Option<usize>,
        sd_cycles: Option<usize>,
        convergence_rms: Option<f64>,
        cutoff: Option<f64>,
        restraint_mask: Option<String>,
        restraint_weight: Option<f64>,
        initial_step_size: Option<f64>,
    ) -> Self {
        let mut config = MinimizeConfig::default();
        if let Some(v) = max_cycles {
            config.max_cycles = v;
        }
        if let Some(v) = sd_cycles {
            config.sd_cycles = v;
        }
        if let Some(v) = convergence_rms {
            config.convergence_rms = v;
        }
        if let Some(v) = cutoff {
            config.cutoff = v;
        }
        if restraint_mask.is_some() {
            config.restraint_mask = restraint_mask;
        }
        if let Some(v) = restraint_weight {
            config.restraint_weight = v;
        }
        if let Some(v) = initial_step_size {
            config.initial_step_size = v;
        }
        PyMinimizeConfig { inner: config }
    }

    #[getter]
    fn max_cycles(&self) -> usize {
        self.inner.max_cycles
    }
    #[getter]
    fn sd_cycles(&self) -> usize {
        self.inner.sd_cycles
    }
    #[getter]
    fn convergence_rms(&self) -> f64 {
        self.inner.convergence_rms
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }
    #[getter]
    fn restraint_mask(&self) -> Option<String> {
        self.inner.restraint_mask.clone()
    }
    #[getter]
    fn restraint_weight(&self) -> f64 {
        self.inner.restraint_weight
    }
    #[getter]
    fn initial_step_size(&self) -> f64 {
        self.inner.initial_step_size
    }

    fn __repr__(&self) -> String {
        format!(
            "<MinimizeConfig: max_cycles={}, sd_cycles={}, convergence_rms={}, cutoff={}>",
            self.inner.max_cycles,
            self.inner.sd_cycles,
            self.inner.convergence_rms,
            self.inner.cutoff
        )
    }
}

/// Energy components from a force evaluation during minimization.
///
/// All values are in kcal/mol.
#[pyclass(name = "EnergyComponents")]
#[derive(Clone)]
struct PyEnergyComponents {
    inner: EnergyComponents,
}

#[pymethods]
impl PyEnergyComponents {
    #[getter]
    fn bond(&self) -> f64 {
        self.inner.bond
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.inner.angle
    }
    #[getter]
    fn dihedral(&self) -> f64 {
        self.inner.dihedral
    }
    #[getter]
    fn vdw(&self) -> f64 {
        self.inner.vdw
    }
    #[getter]
    fn elec_direct(&self) -> f64 {
        self.inner.elec_direct
    }
    #[getter]
    fn elec_recip(&self) -> f64 {
        self.inner.elec_recip
    }
    #[getter]
    fn vdw_14(&self) -> f64 {
        self.inner.vdw_14
    }
    #[getter]
    fn elec_14(&self) -> f64 {
        self.inner.elec_14
    }
    #[getter]
    fn restraint(&self) -> f64 {
        self.inner.restraint
    }

    fn total(&self) -> f64 {
        self.inner.total()
    }

    fn __repr__(&self) -> String {
        format!(
            "<EnergyComponents: total={:.4} kcal/mol>",
            self.inner.total()
        )
    }
}

/// Result of an energy minimization run.
///
/// Attributes:
///     final_energy: Final energy in kcal/mol.
///     final_rms: Final RMS gradient in kcal/(mol*A).
///     cycles: Number of minimization cycles performed.
///     converged: Whether the minimization converged.
///     energy_components: Breakdown of energy terms.
#[pyclass(name = "MinimizeResult")]
#[derive(Clone)]
struct PyMinimizeResult {
    inner: minimizer::MinimizeResult,
}

#[pymethods]
impl PyMinimizeResult {
    #[getter]
    fn final_energy(&self) -> f64 {
        self.inner.final_energy
    }

    #[getter]
    fn final_rms(&self) -> f64 {
        self.inner.final_rms
    }

    #[getter]
    fn cycles(&self) -> usize {
        self.inner.cycles
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn energy_components(&self) -> PyEnergyComponents {
        PyEnergyComponents {
            inner: self.inner.energy_components.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "<MinimizeResult: energy={:.4}, rms={:.6}, cycles={}, converged={}>",
            self.inner.final_energy, self.inner.final_rms, self.inner.cycles, self.inner.converged
        )
    }
}

/// Run energy minimization from file paths.
///
/// Reads the topology and coordinates, performs minimization, optionally
/// writes the result to an output file, and returns the minimization result.
///
/// # Arguments
/// * `prmtop_path` - Path to an AMBER prmtop file.
/// * `inpcrd_path` - Path to an AMBER inpcrd file.
/// * `config` - Minimization configuration.
/// * `output` - Optional path to write minimized coordinates (inpcrd format).
///
/// # Returns
/// A `MinimizeResult` with final energy, RMS gradient, cycle count, and
/// convergence status.
#[pyfunction]
#[pyo3(name = "minimize", signature = (prmtop_path, inpcrd_path, config=None, output=None))]
fn minimize_py(
    prmtop_path: &str,
    inpcrd_path: &str,
    config: Option<&PyMinimizeConfig>,
    output: Option<&str>,
) -> PyResult<PyMinimizeResult> {
    let topology = parse_prmtop(prmtop_path).map_err(PyIOError::new_err)?;

    let crd = parse_inpcrd(inpcrd_path).map_err(PyIOError::new_err)?;
    let (mut positions, mut box_dims) = (crd.positions, crd.box_dimensions);

    let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();

    let result = minimizer::minimize(&topology, &mut positions, &mut box_dims, &cfg)
        .map_err(PyValueError::new_err)?;

    if let Some(out_path) = output {
        minimize_io::write_minimized_coords(
            std::path::Path::new(out_path),
            &positions,
            box_dims,
            "minimized coordinates",
        )
        .map_err(PyIOError::new_err)?;
    }

    Ok(PyMinimizeResult { inner: result })
}

/// Run energy minimization using an existing AmberTopology object.
///
/// Similar to `minimize()` but accepts a pre-loaded topology instead of
/// a file path, avoiding redundant file I/O.
///
/// # Arguments
/// * `topology` - An AmberTopology object (from `read_prmtop`).
/// * `inpcrd_path` - Path to an AMBER inpcrd file.
/// * `config` - Minimization configuration.
/// * `output` - Optional path to write minimized coordinates (inpcrd format).
///
/// # Returns
/// A `MinimizeResult` with final energy, RMS gradient, cycle count, and
/// convergence status.
#[pyfunction]
#[pyo3(name = "minimize_topology", signature = (topology, inpcrd_path, config=None, output=None))]
fn minimize_topology_py(
    topology: &PyTopology,
    inpcrd_path: &str,
    config: Option<&PyMinimizeConfig>,
    output: Option<&str>,
) -> PyResult<PyMinimizeResult> {
    let crd = parse_inpcrd(inpcrd_path).map_err(PyIOError::new_err)?;
    let (mut positions, mut box_dims) = (crd.positions, crd.box_dimensions);

    let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();

    let result = minimizer::minimize(&topology.inner, &mut positions, &mut box_dims, &cfg)
        .map_err(PyValueError::new_err)?;

    if let Some(out_path) = output {
        minimize_io::write_minimized_coords(
            std::path::Path::new(out_path),
            &positions,
            box_dims,
            "minimized coordinates",
        )
        .map_err(PyIOError::new_err)?;
    }

    Ok(PyMinimizeResult { inner: result })
}

// ============================================================================
// MODULE DEFINITION
// ============================================================================

#[pymodule]
fn rust_simulation_tools(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Kabsch
    m.add_function(wrap_pyfunction!(kabsch_align_py, m)?)?;

    // Wrapping
    m.add_function(wrap_pyfunction!(unwrap_system_py, m)?)?;
    m.add_function(wrap_pyfunction!(unwrap_dcd_py, m)?)?;

    // SASA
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

    // Fingerprints
    m.add_function(wrap_pyfunction!(compute_fingerprints_py, m)?)?;

    // AMBER
    m.add_class::<PyTopology>()?;
    m.add_class::<PySelection>()?;
    m.add_function(wrap_pyfunction!(read_prmtop_py, m)?)?;
    m.add_function(wrap_pyfunction!(read_inpcrd_py, m)?)?;

    // DCD
    m.add_class::<PyDcdReader>()?;
    m.add_function(wrap_pyfunction!(read_dcd_header_py, m)?)?;

    // Fingerprint Session
    m.add_class::<PyFingerprintSession>()?;
    m.add_class::<PyFingerprintMode>()?;

    // MM-PBSA
    m.add_class::<PyGbModel>()?;
    m.add_class::<PyGbParams>()?;
    m.add_class::<PyPbParams>()?;
    m.add_class::<PySaParams>()?;
    m.add_class::<PyPbEnergy>()?;
    m.add_class::<PyMmEnergy>()?;
    m.add_class::<PyGbEnergy>()?;
    m.add_class::<PySaEnergy>()?;
    m.add_class::<PyFrameEnergy>()?;
    m.add_class::<PyBindingResult>()?;
    m.add_class::<PyResidueContribution>()?;
    m.add_class::<PyDecompositionResult>()?;
    m.add_class::<PyEntropyEstimate>()?;
    m.add_class::<PyMdcrdReader>()?;
    m.add_function(wrap_pyfunction!(compute_mm_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gb_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sa_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_pb_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_binding_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_binding_energy_single_frame_py, m)?)?;
    m.add_function(wrap_pyfunction!(decompose_binding_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(interaction_entropy_py, m)?)?;
    m.add_function(wrap_pyfunction!(quasi_harmonic_entropy_py, m)?)?;
    m.add_function(wrap_pyfunction!(extract_subtopology_py, m)?)?;

    // ipSAE
    m.add_function(wrap_pyfunction!(compute_ipsae_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ipsae_from_arrays_py, m)?)?;

    // tleap (System Builder)
    m.add_class::<PySystem>()?;
    m.add_class::<PySystemBuilder>()?;

    // Minimize
    m.add_class::<PyMinimizeConfig>()?;
    m.add_class::<PyEnergyComponents>()?;
    m.add_class::<PyMinimizeResult>()?;
    m.add_function(wrap_pyfunction!(minimize_py, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_topology_py, m)?)?;

    // Antechamber / AM1
    m.add_function(wrap_pyfunction!(parameterize_ligand_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_am1_charges_py, m)?)?;

    Ok(())
}

// ============================================================================
// ANTECHAMBER / AM1
// ============================================================================

/// Parameterize a small-molecule ligand: assign GAFF2 atom types and AM1-BCC charges.
///
/// Reads an SDF or mol2 input file, runs the antechamber pipeline (ring detection,
/// aromaticity, bond/atom typing, AM1-BCC or Gasteiger charges), and writes a
/// parameterized mol2 file.
///
/// # Arguments
/// * `input_path` - Path to the input file (SDF or mol2).
/// * `output_path` - Path for the output mol2 file.
/// * `net_charge` - Net molecular charge (default 0).
/// * `charge_method` - Charge method: "am1bcc" (default) or "gasteiger".
#[pyfunction]
#[pyo3(name = "parameterize_ligand", signature = (input_path, output_path, net_charge=0, charge_method="am1bcc"))]
fn parameterize_ligand_py(
    input_path: &str,
    output_path: &str,
    net_charge: i32,
    charge_method: &str,
) -> PyResult<()> {
    let config = rst_antechamber::AntechamberConfig {
        net_charge,
        charge_method: charge_method.parse().map_err(PyValueError::new_err)?,
    };

    let result = rst_antechamber::parameterize_file(std::path::Path::new(input_path), &config)
        .map_err(|e| match e {
            rst_antechamber::LigandFileError::Read(msg) => PyIOError::new_err(msg),
            rst_antechamber::LigandFileError::UnsupportedFormat(ext) => PyValueError::new_err(
                format!("Unsupported input format '{ext}'. Use .sdf, .mol, or .mol2"),
            ),
            other => PyValueError::new_err(other.to_string()),
        })?;

    let mol2_out = rst_antechamber::to_mol2(&result);

    // Write mol2 file
    write_mol2_file(&mol2_out, std::path::Path::new(output_path)).map_err(PyIOError::new_err)?;

    Ok(())
}

/// Compute AM1 Mulliken charges for a molecule.
///
/// # Arguments
/// * `atomic_numbers` - Array of atomic numbers.
/// * `coords` - Nx3 array of Cartesian coordinates in Angstroms.
/// * `charge` - Net molecular charge (default 0).
///
/// # Returns
/// Array of Mulliken partial charges.
#[pyfunction]
#[pyo3(name = "compute_am1_charges", signature = (atomic_numbers, coords, charge=0))]
fn compute_am1_charges_py<'py>(
    py: Python<'py>,
    atomic_numbers: PyReadonlyArray1<'py, i64>,
    coords: PyReadonlyArray2<'py, f64>,
    charge: i32,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let an_view = atomic_numbers.as_array();
    let coord_view = coords.as_array();

    let n = an_view.len();
    if coord_view.shape()[0] != n || coord_view.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "Expected coords shape ({}, 3), got ({}, {})",
            n,
            coord_view.shape()[0],
            coord_view.shape()[1]
        )));
    }

    let an: Vec<u8> = an_view.iter().map(|&x| x as u8).collect();
    let c: Vec<[f64; 3]> = (0..n)
        .map(|i| [coord_view[[i, 0]], coord_view[[i, 1]], coord_view[[i, 2]]])
        .collect();

    let charges = rst_am1::compute_am1_charges(&an, &c, charge).map_err(PyValueError::new_err)?;

    Ok(charges.to_pyarray_bound(py))
}

/// Write a mol2 file from a Mol2Molecule struct.
fn write_mol2_file(
    mol: &rst_core::mol2::Mol2Molecule,
    path: &std::path::Path,
) -> Result<(), String> {
    use std::fmt::Write as FmtWrite;
    use std::fs;

    let mut content = String::new();

    // MOLECULE section
    writeln!(content, "@<TRIPOS>MOLECULE").unwrap();
    writeln!(content, "{}", mol.name).unwrap();
    writeln!(
        content,
        "{:>5}{:>6}{:>6}{:>6}{:>6}",
        mol.atoms.len(),
        mol.bonds.len(),
        mol.substructures.len(),
        0,
        0
    )
    .unwrap();
    writeln!(content, "SMALL").unwrap();
    writeln!(content, "USER_CHARGES").unwrap();
    writeln!(content).unwrap();

    // ATOM section
    writeln!(content, "@<TRIPOS>ATOM").unwrap();
    for atom in &mol.atoms {
        writeln!(
            content,
            "{:>7} {:<8} {:>10.4} {:>10.4} {:>10.4} {:<8} {:>5} {:<8} {:>10.6}",
            atom.id,
            atom.name,
            atom.position[0],
            atom.position[1],
            atom.position[2],
            atom.atom_type,
            atom.residue_id,
            atom.residue_name,
            atom.charge,
        )
        .unwrap();
    }

    // BOND section
    writeln!(content, "@<TRIPOS>BOND").unwrap();
    for (i, bond) in mol.bonds.iter().enumerate() {
        writeln!(
            content,
            "{:>6}{:>5}{:>5} {}",
            i + 1,
            bond.atom1 + 1,
            bond.atom2 + 1,
            bond.bond_type,
        )
        .unwrap();
    }

    // SUBSTRUCTURE section
    if !mol.substructures.is_empty() {
        writeln!(content, "@<TRIPOS>SUBSTRUCTURE").unwrap();
        for sub in &mol.substructures {
            writeln!(
                content,
                "{:>7} {:<8} {:>5} TEMP              0 ****  ****    0 ROOT",
                sub.id,
                sub.name,
                sub.root_atom + 1,
            )
            .unwrap();
        }
    }

    fs::write(path, content)
        .map_err(|e| format!("Failed to write mol2 file '{}': {}", path.display(), e))
}
