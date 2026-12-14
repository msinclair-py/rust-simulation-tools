#![allow(clippy::type_complexity)]
#![allow(clippy::useless_conversion)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::wrong_self_convention)]

mod sasa;
mod wrapping;

use ndarray::{Array2, Array3};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn, ToPyArray,
};
use pyo3::exceptions::{PyIOError, PyRuntimeWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use rst_core::amber::inpcrd::parse_inpcrd;
use rst_core::amber::prmtop::parse_prmtop;
use rst_core::fingerprint::{
    compute_fingerprints, FingerprintMode, FrameFingerprint, Session as FingerprintSession,
    SessionError,
};
use rst_core::kabsch::kabsch_align;
use rst_core::selection::{Selection, SubsetSelection};
use rst_core::topology::{BornRadiiSet, Topology, DEFAULT_HMR_MASS};
use rst_core::trajectory::dcd::{read_dcd_header, DcdReader, ReadAllError};
use rst_core::trajectory::{FrameRange, MdcrdReader, TrajectoryFormat};

use rst_ipsae::ScoringParams;

use rst_tleap::IonCount;

use rst_minimize::config::MinimizeConfig;
use rst_minimize::force::EnergyComponents;
use rst_minimize::minimizer;
use rst_minimize::{minimize_with_options, CoordinatesInput, MinimizeFileError, TopologyInput};

use rst_mmpbsa::alanine_scan::{self, AlanineScanOptions};
use rst_mmpbsa::binding::{
    self, BindingSpec, SolvationMethod, SubsystemTrajectoryInput, ThreeTrajectorySpec,
    TrajectoryOptions,
};
use rst_mmpbsa::decomposition;
use rst_mmpbsa::entropy;
use rst_mmpbsa::gb_energy::{self, GbModel, GbParams};
use rst_mmpbsa::mm_energy::compute_mm_energy_subset;
use rst_mmpbsa::pb_energy::{self, PbParams};
use rst_mmpbsa::sa_energy::{self, NonpolarModel, SaParams};
use rst_mmpbsa::CovalentCutWarning;

// ============================================================================
// Helper: convert ndarray3 to Vec<Vec<[f64;3]>>
// ============================================================================

pub(crate) fn array3_to_trajectory(arr: &ndarray::ArrayView3<f64>) -> Vec<Vec<[f64; 3]>> {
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

pub(crate) fn trajectory_to_array3(traj: &[Vec<[f64; 3]>]) -> Array3<f64> {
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

pub(crate) fn array2_to_coords(arr: &ndarray::ArrayView2<f64>) -> Vec<[f64; 3]> {
    let n = arr.shape()[0];
    (0..n)
        .map(|i| [arr[[i, 0]], arr[[i, 1]], arr[[i, 2]]])
        .collect()
}

pub(crate) fn try_array2_to_coords(
    arr: &ndarray::ArrayView2<f64>,
    name: &str,
) -> PyResult<Vec<[f64; 3]>> {
    if arr.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n_atoms, 3), got ({}, {})",
            arr.shape()[0],
            arr.shape()[1]
        )));
    }
    Ok(array2_to_coords(arr))
}

pub(crate) fn coords_to_array2(coords: &[[f64; 3]]) -> Array2<f64> {
    Array2::from(coords.to_vec())
}

pub(crate) fn extract_usize_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        v.into_iter()
            .map(|x| {
                usize::try_from(x).map_err(|_| {
                    PyValueError::new_err(format!(
                        "{name} must contain non-negative indices, got {x}"
                    ))
                })
            })
            .collect()
    } else if let Ok(v) = obj.extract::<Vec<usize>>() {
        Ok(v)
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be a 1D integer sequence or numpy array"
        )))
    }
}

fn extract_selection_or_expr(obj: &Bound<'_, PyAny>) -> Option<SubsetSelection> {
    if let Ok(sel) = obj.extract::<PyRef<PySelection>>() {
        Some(SubsetSelection::from(sel.inner.clone()))
    } else if let Ok(expr) = obj.extract::<String>() {
        Some(SubsetSelection::Expr(expr))
    } else {
        None
    }
}

pub(crate) fn extract_atom_target(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<SubsetSelection> {
    if let Some(target) = extract_selection_or_expr(obj) {
        Ok(target)
    } else {
        Ok(SubsetSelection::Atoms(extract_usize_vec(obj, name)?))
    }
}

pub(crate) fn extract_optional_subset_selection(
    selection: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<SubsetSelection>> {
    match (selection, residue_indices) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "Pass either 'selection' or 'residue_indices', not both",
        )),
        (Some(sel), None) => Ok(Some(extract_atom_target(sel, "selection")?)),
        (None, Some(res)) => Ok(Some(SubsetSelection::Residues(extract_usize_vec(
            res,
            "residue_indices",
        )?))),
        (None, None) => Ok(None),
    }
}

// ============================================================================
// KABSCH ALIGNMENT
// ============================================================================

/// Align `trajectory` `(n_frames, n_atoms, 3)` onto `reference` `(n_atoms, 3)` (both in Å)
/// by minimizing RMSD over `align_indices`, returning aligned coordinates in Å.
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

    Ok(trajectory_to_array3(&aligned).to_pyarray(py))
}

// ============================================================================
// FINGERPRINTS
// ============================================================================

fn i64_slice_to_usize_vec(slice: &[i64], name: &str) -> PyResult<Vec<usize>> {
    slice
        .iter()
        .map(|&x| {
            usize::try_from(x).map_err(|_| {
                PyValueError::new_err(format!("{name} must contain non-negative indices, got {x}"))
            })
        })
        .collect()
}

/// Compute per-residue `(vdw, elec)` interaction fingerprints in kcal/mol.
///
/// `positions` `(n_atoms, 3)` and `sigmas` `(n_atoms,)` are in Å; `epsilons` `(n_atoms,)`
/// is in kcal/mol; `charges` `(n_atoms,)` is in elementary charge units (`e`).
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
    let positions_vec = try_array2_to_coords(&positions.as_array(), "positions")?;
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

    let resmap_indices_usize = i64_slice_to_usize_vec(indices_slice, "resmap_indices")?;
    let resmap_offsets_usize = i64_slice_to_usize_vec(offsets_slice, "resmap_offsets")?;
    let binder_indices_usize = i64_slice_to_usize_vec(binder_slice, "binder_indices")?;

    let (vdw, elec) = compute_fingerprints(
        &positions_vec,
        charges_slice,
        sigmas_slice,
        epsilons_slice,
        &resmap_indices_usize,
        &resmap_offsets_usize,
        &binder_indices_usize,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok((PyArray1::from_vec(py, vdw), PyArray1::from_vec(py, elec)))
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
        PyArray1::from_vec(py, i64_indices)
    }

    /// Atom names for each selected atom.
    #[getter]
    fn atom_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.inner.atom_names)
    }

    /// Residue name for each selected atom.
    #[getter]
    fn residue_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.inner.residue_names)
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
        PyArray1::from_vec(py, i64_indices)
    }

    /// Atomic masses in amu for each selected atom.
    #[getter]
    fn masses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.masses.clone())
    }

    /// Partial charges in elementary charge units (`e`) for each selected atom.
    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.charges.clone())
    }

    /// Born radii in Å for each selected atom.
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.radii.clone())
    }

    /// Positions (coordinates) in Å for each selected atom as an `(n_atoms, 3)` array.
    /// Returns `None` if coordinates were not provided during selection.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .positions()
            .map(|pos| coords_to_array2(pos).to_pyarray(py))
    }

    /// Check if this selection has positions attached.
    #[getter]
    fn has_positions(&self) -> bool {
        self.inner.has_positions()
    }

    /// Set or update the positions (in Å) for this selection from full-topology `(n_atoms, 3)` coordinates.
    fn set_positions(&mut self, coordinates: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let coords_vec = try_array2_to_coords(&coordinates.as_array(), "coordinates")?;
        self.inner
            .set_positions(&coords_vec)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Unique residue names in the selection (deduplicated, sorted by residue index).
    #[getter]
    fn unique_residue_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let names: Vec<&str> = self.inner.unique_residue_names();
        PyList::new(py, names)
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
        PyArray1::from_vec(py, indices)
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

    /// Calculate the total mass (amu) of all atoms in the selection.
    fn total_mass(&self) -> f64 {
        self.inner.total_mass()
    }

    /// Calculate the total charge (elementary charge units, `e`) of all atoms in the selection.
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

/// Named Born radii set for Generalized Born / Poisson-Boltzmann solvation.
#[pyclass(name = "BornRadiiSet", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyBornRadiiSet {
    Bondi = 0,
    Mbondi = 1,
    Mbondi2 = 2,
    Mbondi3 = 3,
}

impl PyBornRadiiSet {
    fn to_rust(self) -> BornRadiiSet {
        match self {
            PyBornRadiiSet::Bondi => BornRadiiSet::Bondi,
            PyBornRadiiSet::Mbondi => BornRadiiSet::Mbondi,
            PyBornRadiiSet::Mbondi2 => BornRadiiSet::Mbondi2,
            PyBornRadiiSet::Mbondi3 => BornRadiiSet::Mbondi3,
        }
    }
}

/// A Topology. Python keeps the historical class name `AmberTopology`
/// so existing scripts keep working (ADR-0001: bindings only translate).
#[pyclass(name = "AmberTopology")]
pub(crate) struct PyTopology {
    pub(crate) inner: Topology,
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
    fn atom_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.atom_names())
    }

    #[getter]
    fn residue_labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.residue_labels())
    }

    /// Per-atom partial charges in elementary charge units (`e`).
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.charges().to_vec())
    }

    /// Per-atom LJ σ in Å.
    fn sigmas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.sigmas())
    }

    /// Per-atom LJ ε in kcal/mol.
    fn epsilons<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.epsilons())
    }

    /// Per-atom masses in amu.
    fn masses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.masses().to_vec())
    }

    /// Per-atom intrinsic Born radii in Å.
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.radii().to_vec())
    }

    /// Per-atom Generalized Born screening factors.
    fn screen<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.screen().to_vec())
    }

    /// Return a new AmberTopology with intrinsic Born radii and GB screening factors
    /// assigned according to `radius_set`.
    fn with_born_radii(&self, radius_set: PyBornRadiiSet) -> PyTopology {
        PyTopology {
            inner: self.inner.with_born_radii(radius_set.to_rust()),
        }
    }

    /// Return a new AmberTopology with hydrogen masses repartitioned to `target_h_mass`
    /// (default 3.024 amu), conserving total molecular mass.
    #[pyo3(signature = (target_h_mass=DEFAULT_HMR_MASS, repartition_water=false))]
    fn repartition_hydrogen_masses(
        &self,
        target_h_mass: f64,
        repartition_water: bool,
    ) -> PyResult<PyTopology> {
        let inner = self
            .inner
            .repartition_hydrogen_masses(target_h_mass, repartition_water)
            .map_err(PyValueError::new_err)?;
        Ok(PyTopology { inner })
    }

    /// Serialize this topology directly to an AMBER7-format prmtop file.
    fn write_prmtop(&self, path: &str) -> PyResult<()> {
        self.inner.write_prmtop(path).map_err(PyIOError::new_err)
    }

    fn atom_residue_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let indices = self.inner.atom_residue_indices();
        let i64_indices: Vec<i64> = indices.iter().map(|&x| x as i64).collect();
        PyArray1::from_vec(py, i64_indices)
    }

    fn build_resmap<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let (indices, offsets) = self.inner.build_resmap();
        (
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, offsets),
        )
    }

    fn residue_pointers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ptrs: Vec<i64> = self
            .inner
            .residue_starts()
            .iter()
            .map(|&x| x as i64)
            .collect();
        PyArray1::from_vec(py, ptrs)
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

        let dict = PyDict::new(py);
        let atom_indices: Vec<i64> = selection.atom_indices.iter().map(|&x| x as i64).collect();
        let offsets: Vec<i64> = selection
            .residue_offsets
            .iter()
            .map(|&x| x as i64)
            .collect();
        dict.set_item("atom_indices", PyArray1::from_vec(py, atom_indices))?;
        dict.set_item("residue_offsets", PyArray1::from_vec(py, offsets))?;
        dict.set_item(
            "residue_labels",
            PyList::new(py, &selection.residue_labels)?,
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
        Ok(PyArray1::from_vec(py, i64_indices))
    }

    /// Select 0-based atom indices matching a VMD-style `expression`.
    ///
    /// `coordinates` `(n_atoms, 3)` and `within` distance cutoffs are in Å.
    #[pyo3(signature = (expression, coordinates=None))]
    fn select_atoms(
        &self,
        expression: &str,
        coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Vec<usize>> {
        match coordinates {
            Some(coords) => {
                let coords_vec = try_array2_to_coords(&coords.as_array(), "coordinates")?;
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
    /// * `expression` - VMD-style selection expression (e.g., `"protein and within 5.0 of resname LIG"`, cutoffs in Å)
    /// * `coordinates` - Optional `(n_atoms, 3)` atom coordinates in Å (required for `within`)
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
                let coords_vec = try_array2_to_coords(&coords.as_array(), "coordinates")?;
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

#[pyfunction]
#[pyo3(name = "read_prmtop")]
fn read_prmtop_py(path: &str) -> PyResult<PyTopology> {
    let inner = parse_prmtop(path).map_err(PyIOError::new_err)?;
    Ok(PyTopology { inner })
}

// ============================================================================
// AMBER INPCRD
// ============================================================================

/// Read an AMBER inpcrd/rst7 file, returning `(positions, box_dimensions)` in Å.
#[pyfunction]
#[pyo3(name = "read_inpcrd")]
fn read_inpcrd_py<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)> {
    let coords = parse_inpcrd(path).map_err(PyIOError::new_err)?;
    let box_dims = coords.box_dimensions.map(|b| b.to_vec());

    Ok((coords_to_array2(&coords.positions).to_pyarray(py), box_dims))
}

// ============================================================================
// DCD TRAJECTORY
// ============================================================================

/// Binary DCD trajectory reader returning coordinates in Å and unit cells in `(Å, degrees)`.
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

    /// Read the next frame as `(positions, unit_cell)`, with positions and cell lengths in Å
    /// and cell angles `[alpha, beta, gamma]` in degrees.
    fn read_frame<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)>> {
        match self.reader.read_frame() {
            Ok(Some((coords, box_info))) => {
                let box_list = box_info.map(|b| b.to_vec());
                Ok(Some((coords_to_array2(&coords).to_pyarray(py), box_list)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(PyIOError::new_err(e)),
        }
    }

    /// Seek to `frame_index` and read `(positions, unit_cell)` in Å and degrees.
    fn read_frame_at<'py>(
        &mut self,
        py: Python<'py>,
        frame_index: usize,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)>> {
        self.seek(frame_index)?;
        self.read_frame(py)
    }

    /// Read all frames as `(trajectory, unit_cells)` with coordinates and box lengths in Å
    /// and box angles in degrees.
    fn read_all<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Option<Bound<'py, PyArray2<f64>>>)> {
        let traj = self.reader.read_all().map_err(|e| match e {
            ReadAllError::Empty => PyValueError::new_err(e.to_string()),
            ReadAllError::Io(m) => PyIOError::new_err(m),
        })?;
        let positions = trajectory_to_array3(&traj.positions).to_pyarray(py);
        let unit_cells = traj
            .unit_cells
            .map(|cells| Array2::from(cells).to_pyarray(py));
        Ok((positions, unit_cells))
    }
}

/// Read metadata from a DCD file header (`timestep` is in CHARMM AKMA time units as stored on disk).
#[pyfunction]
#[pyo3(name = "read_dcd_header")]
fn read_dcd_header_py<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let header = read_dcd_header(path).map_err(PyIOError::new_err)?;

    let dict = PyDict::new(py);
    dict.set_item("n_frames", header.n_frames)?;
    dict.set_item("n_atoms", header.n_atoms)?;
    dict.set_item("start_timestep", header.start_timestep)?;
    dict.set_item("timestep_interval", header.timestep_interval)?;
    dict.set_item("timestep", header.timestep)?;
    dict.set_item("has_unit_cell", header.has_unit_cell)?;
    dict.set_item("is_charmm", header.is_charmm)?;
    dict.set_item("is_64bit", header.is_64bit)?;
    dict.set_item("is_big_endian", header.is_big_endian)?;
    dict.set_item("titles", PyList::new(py, &header.titles)?)?;
    dict.set_item("first_frame_offset", header.first_frame_offset)?;
    dict.set_item("frame_size", header.frame_size)?;

    Ok(dict)
}

// ============================================================================
// FINGERPRINT SESSION
// ============================================================================

#[pyclass(name = "FingerprintMode", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyFingerprintMode {
    Target = 0,
    Binder = 1,
}

impl From<PyFingerprintMode> for FingerprintMode {
    fn from(mode: PyFingerprintMode) -> Self {
        match mode {
            PyFingerprintMode::Target => FingerprintMode::Target,
            PyFingerprintMode::Binder => FingerprintMode::Binder,
        }
    }
}

impl From<FingerprintMode> for PyFingerprintMode {
    fn from(mode: FingerprintMode) -> Self {
        match mode {
            FingerprintMode::Target => PyFingerprintMode::Target,
            FingerprintMode::Binder => PyFingerprintMode::Binder,
        }
    }
}

fn session_err(e: SessionError) -> PyErr {
    match e {
        SessionError::Io(m) => PyIOError::new_err(m),
        SessionError::Invalid(m) => PyValueError::new_err(m),
    }
}

fn frame_fingerprint_to_py<'py>(
    py: Python<'py>,
    fp: FrameFingerprint,
) -> PyResult<Bound<'py, PyAny>> {
    let vdw = PyArray1::from_vec(py, fp.vdw);
    let elec = PyArray1::from_vec(py, fp.elec);
    match fp.residue_labels {
        Some(labels) => {
            let names = PyList::new(py, labels)?;
            Ok((vdw, elec, names).into_pyobject(py)?.into_any())
        }
        None => Ok((vdw, elec).into_pyobject(py)?.into_any()),
    }
}

/// Stateful interaction-fingerprint calculator streaming per-residue `(vdw, elec)`
/// energies in kcal/mol over a DCD trajectory or single-frame coordinate arrays.
#[pyclass(name = "FingerprintSession")]
struct PyFingerprintSession {
    inner: FingerprintSession,
}

fn extract_selection_and_coords(
    selection: &Bound<'_, PyAny>,
    coordinates: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<(SubsetSelection, Option<Vec<[f64; 3]>>)> {
    let target = extract_atom_target(selection, "selection")?;
    let coords = coordinates
        .map(|c| try_array2_to_coords(&c.as_array(), "coordinates"))
        .transpose()?;
    Ok((target, coords))
}

#[pymethods]
impl PyFingerprintSession {
    #[new]
    #[pyo3(signature = (topology, dcd_path=None))]
    fn new(topology: &Bound<'_, PyAny>, dcd_path: Option<&str>) -> PyResult<Self> {
        let dcd = dcd_path.map(std::path::Path::new);
        let inner = if let Ok(t) = topology.extract::<PyRef<PyTopology>>() {
            FingerprintSession::from_topology(t.inner.clone(), dcd).map_err(session_err)?
        } else if let Ok(path) = topology.extract::<std::path::PathBuf>() {
            FingerprintSession::open(path, dcd).map_err(session_err)?
        } else {
            return Err(PyValueError::new_err(
                "topology must be an AmberTopology object or a path string",
            ));
        };
        Ok(PyFingerprintSession { inner })
    }

    fn set_target_residues(&mut self, residue_indices: &Bound<'_, PyAny>) -> PyResult<()> {
        let residues = extract_usize_vec(residue_indices, "residue_indices")?;
        self.inner
            .set_target_residues(residues)
            .map_err(session_err)
    }

    fn set_binder_residues(&mut self, residue_indices: &Bound<'_, PyAny>) -> PyResult<()> {
        let residues = extract_usize_vec(residue_indices, "residue_indices")?;
        self.inner
            .set_binder_residues(residues)
            .map_err(session_err)
    }

    #[pyo3(signature = (selection, coordinates=None))]
    fn set_target_selection(
        &mut self,
        selection: &Bound<'_, PyAny>,
        coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<()> {
        let (target, coords) = extract_selection_and_coords(selection, coordinates)?;
        self.inner
            .set_target_selection(&target, coords.as_deref())
            .map_err(session_err)
    }

    #[pyo3(signature = (selection, coordinates=None))]
    fn set_binder_selection(
        &mut self,
        selection: &Bound<'_, PyAny>,
        coordinates: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<()> {
        let (binder, coords) = extract_selection_and_coords(selection, coordinates)?;
        self.inner
            .set_binder_selection(&binder, coords.as_deref())
            .map_err(session_err)
    }

    fn set_fingerprint_mode(&mut self, mode: PyFingerprintMode) -> PyResult<()> {
        self.inner.set_mode(mode.into());
        Ok(())
    }

    #[getter]
    fn return_residue_names(&self) -> bool {
        self.inner.return_residue_names()
    }

    #[setter]
    fn set_return_residue_names(&mut self, value: bool) {
        self.inner.set_return_residue_names(value);
    }

    fn compute_frame<'py>(
        &self,
        py: Python<'py>,
        positions: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let coords = try_array2_to_coords(&positions.as_array(), "positions")?;
        let fp = self.inner.compute_frame(&coords).map_err(session_err)?;
        frame_fingerprint_to_py(py, fp)
    }

    fn compute_next_frame<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(fp) = self.inner.next_frame().map_err(session_err)? else {
            return Ok(None);
        };
        Ok(Some(frame_fingerprint_to_py(py, fp)?))
    }

    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.compute_next_frame(py)
    }

    // Properties

    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.topology().n_atoms()
    }

    #[getter]
    fn n_residues(&self) -> usize {
        self.inner.topology().n_residues()
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    #[getter]
    fn current_frame(&self) -> usize {
        self.inner.current_frame()
    }

    fn seek(&mut self, frame: usize) -> PyResult<()> {
        self.inner.seek(frame).map_err(session_err)
    }

    #[getter]
    fn residue_labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.fingerprint_residue_labels())
    }

    #[getter]
    fn n_fingerprint_residues(&self) -> usize {
        self.inner.fingerprint_residues().len()
    }

    #[getter]
    fn fingerprint_mode(&self) -> PyFingerprintMode {
        self.inner.mode().into()
    }

    /// Get the binder residue indices (0-based).
    #[getter]
    fn binder_residue_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.binder_residues())
    }

    /// Get the target residue indices (0-based).
    #[getter]
    fn target_residue_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.target_residues())
    }

    /// Get the binder residue labels directly (independent of fingerprint_mode).
    #[getter]
    fn binder_residue_labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.binder_residue_labels())
    }

    /// Get the target residue labels directly (independent of fingerprint_mode).
    #[getter]
    fn target_residue_labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.inner.target_residue_labels())
    }
}

// ============================================================================
// MM-PBSA: Configuration types
// ============================================================================

#[pyclass(name = "GbModel", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyGbModel {
    Hct = 0,
    ObcI = 1,
    ObcII = 2,
    GbNeck2 = 3,
}

impl PyGbModel {
    fn to_rust(&self) -> GbModel {
        match self {
            PyGbModel::Hct => GbModel::Hct,
            PyGbModel::ObcI => GbModel::ObcI,
            PyGbModel::ObcII => GbModel::ObcII,
            PyGbModel::GbNeck2 => GbModel::GbNeck2,
        }
    }

    fn from_rust(model: GbModel) -> Self {
        match model {
            GbModel::Hct => PyGbModel::Hct,
            GbModel::ObcI => PyGbModel::ObcI,
            GbModel::ObcII => PyGbModel::ObcII,
            GbModel::GbNeck2 => PyGbModel::GbNeck2,
        }
    }
}

/// Generalized Born solvation parameters (lengths `offset`, `rgbmax`, `cutoff` in Å;
/// `salt_concentration` in mol/L; `temperature` in K).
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
        let mut params = model
            .map(|m| GbParams::for_model(m.to_rust()))
            .unwrap_or_default();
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
    fn model(&self) -> PyGbModel {
        PyGbModel::from_rust(self.inner.model)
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
    fn offset(&self) -> f64 {
        self.inner.offset
    }
    #[getter]
    fn rgbmax(&self) -> f64 {
        self.inner.rgbmax
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }
}

/// Poisson-Boltzmann solver parameters (`grid_spacing`, `grid_buffer`, `probe_radius`,
/// `ion_radius` in Å; `salt_concentration` in mol/L; `temperature` in K).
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
    fn grid_buffer(&self) -> f64 {
        self.inner.grid_buffer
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
    fn probe_radius(&self) -> f64 {
        self.inner.probe_radius
    }
    #[getter]
    fn ion_radius(&self) -> f64 {
        self.inner.ion_radius
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    #[getter]
    fn max_iterations(&self) -> usize {
        self.inner.max_iterations
    }
    #[getter]
    fn fillratio(&self) -> f64 {
        self.inner.fillratio
    }
    #[getter]
    fn fscale(&self) -> usize {
        self.inner.fscale
    }
}

/// Non-polar solvation model (`LinearSasa` / `inp=1` or `CavityDispersion` / `inp=2`).
#[pyclass(name = "NonpolarModel", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyNonpolarModel {
    LinearSasa = 1,
    CavityDispersion = 2,
}

impl PyNonpolarModel {
    fn to_rust(self) -> NonpolarModel {
        match self {
            PyNonpolarModel::LinearSasa => NonpolarModel::LinearSasa,
            PyNonpolarModel::CavityDispersion => NonpolarModel::CavityDispersion,
        }
    }

    fn from_rust(model: NonpolarModel) -> Self {
        match model {
            NonpolarModel::LinearSasa => PyNonpolarModel::LinearSasa,
            NonpolarModel::CavityDispersion => PyNonpolarModel::CavityDispersion,
        }
    }
}

/// Non-polar surface-area solvation parameters (`surface_tension` in kcal/(mol·Å²),
/// `offset` in kcal/mol, `probe_radius` in Å).
#[pyclass(name = "SaParams")]
#[derive(Clone)]
struct PySaParams {
    inner: SaParams,
}

#[pymethods]
impl PySaParams {
    #[new]
    #[pyo3(signature = (surface_tension=None, offset=None, probe_radius=None, n_sphere_points=None, nonpolar_model=None))]
    fn new(
        surface_tension: Option<f64>,
        offset: Option<f64>,
        probe_radius: Option<f64>,
        n_sphere_points: Option<usize>,
        nonpolar_model: Option<PyNonpolarModel>,
    ) -> Self {
        let mut params = match nonpolar_model {
            Some(m) => SaParams::from_model(m.to_rust()),
            None => SaParams::default(),
        };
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

    /// Construct `SaParams` configured for AMBER `inp=2` (`CavityDispersion`) defaults.
    #[staticmethod]
    fn cavity_dispersion() -> Self {
        PySaParams {
            inner: SaParams::cavity_dispersion(),
        }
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
    #[getter]
    fn nonpolar_model(&self) -> PyNonpolarModel {
        PyNonpolarModel::from_rust(self.inner.nonpolar_model)
    }
}

// ============================================================================
// MM-PBSA: Result types
// ============================================================================

/// Molecular mechanics energy breakdown in kcal/mol.
#[pyclass(name = "MmEnergy")]
struct PyMmEnergy {
    inner: rst_mm::MmEnergy,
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
    fn cmap(&self) -> f64 {
        self.inner.cmap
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

/// Generalized Born solvation energy (`total` in kcal/mol; `born_radii()` in Å).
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
        PyArray1::from_vec(py, self.inner.born_radii.clone())
    }
}

/// Non-polar surface-area solvation result (`total` in kcal/mol; `total_sasa` and
/// `per_atom_sasa()` in Å²).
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
    #[getter]
    fn cavity(&self) -> f64 {
        self.inner.cavity
    }
    #[getter]
    fn dispersion(&self) -> f64 {
        self.inner.dispersion
    }

    fn per_atom_sasa<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.per_atom_sasa.clone())
    }

    fn per_atom_dispersion<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.per_atom_dispersion.clone())
    }
}

/// Single-frame MM-PBSA/GBSA binding energy terms in kcal/mol.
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

/// Trajectory-averaged MM-PBSA/GBSA binding free energy summary (energies in kcal/mol).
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

    /// Stripped complex coordinates `(n_complex_atoms, 3)` of the last analyzed frame in Å.
    fn last_frame_coords<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        coords_to_array2(&self.inner.last_frame_coords).to_pyarray(py)
    }
}

/// Single-frame energy terms (kcal/mol) for one subsystem (complex, receptor, or ligand).
#[pyclass(name = "SubsystemEnergy")]
struct PySubsystemEnergy {
    inner: binding::SubsystemEnergy,
}

#[pymethods]
impl PySubsystemEnergy {
    #[getter]
    fn mm(&self) -> f64 {
        self.inner.mm
    }
    #[getter]
    fn polar(&self) -> f64 {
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

/// Per-subsystem trajectory summary for 3-trajectory MM-PBSA/GBSA (energies in kcal/mol).
#[pyclass(name = "SubsystemTrajectoryResult")]
struct PySubsystemTrajectoryResult {
    inner: binding::SubsystemTrajectoryResult,
}

#[pymethods]
impl PySubsystemTrajectoryResult {
    #[getter]
    fn frames(&self) -> Vec<PySubsystemEnergy> {
        self.inner
            .frames
            .iter()
            .map(|f| PySubsystemEnergy { inner: f.clone() })
            .collect()
    }
    #[getter]
    fn mean_mm(&self) -> f64 {
        self.inner.mean_mm
    }
    #[getter]
    fn mean_polar(&self) -> f64 {
        self.inner.mean_polar
    }
    #[getter]
    fn mean_sa(&self) -> f64 {
        self.inner.mean_sa
    }
    #[getter]
    fn mean_total(&self) -> f64 {
        self.inner.mean_total
    }
    #[getter]
    fn std_mm(&self) -> f64 {
        self.inner.std_mm
    }
    #[getter]
    fn std_polar(&self) -> f64 {
        self.inner.std_polar
    }
    #[getter]
    fn std_sa(&self) -> f64 {
        self.inner.std_sa
    }
    #[getter]
    fn std_total(&self) -> f64 {
        self.inner.std_total
    }
    #[getter]
    fn sem_mm(&self) -> f64 {
        self.inner.sem_mm
    }
    #[getter]
    fn sem_polar(&self) -> f64 {
        self.inner.sem_polar
    }
    #[getter]
    fn sem_sa(&self) -> f64 {
        self.inner.sem_sa
    }
    #[getter]
    fn sem_total(&self) -> f64 {
        self.inner.sem_total
    }
    fn last_frame_coords<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        coords_to_array2(&self.inner.last_frame_coords).to_pyarray(py)
    }
}

/// Result of a 3-trajectory MM-PBSA/GBSA binding free energy calculation (energies in kcal/mol).
#[pyclass(name = "ThreeTrajectoryBindingResult")]
struct PyThreeTrajectoryBindingResult {
    inner: binding::ThreeTrajectoryBindingResult,
}

#[pymethods]
impl PyThreeTrajectoryBindingResult {
    #[getter]
    fn complex(&self) -> PySubsystemTrajectoryResult {
        PySubsystemTrajectoryResult {
            inner: self.inner.complex.clone(),
        }
    }
    #[getter]
    fn receptor(&self) -> PySubsystemTrajectoryResult {
        PySubsystemTrajectoryResult {
            inner: self.inner.receptor.clone(),
        }
    }
    #[getter]
    fn ligand(&self) -> PySubsystemTrajectoryResult {
        PySubsystemTrajectoryResult {
            inner: self.inner.ligand.clone(),
        }
    }
    #[getter]
    fn mean_delta_mm(&self) -> f64 {
        self.inner.mean_delta_mm
    }
    #[getter]
    fn mean_delta_polar(&self) -> f64 {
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
    fn std_delta_mm(&self) -> f64 {
        self.inner.std_delta_mm
    }
    #[getter]
    fn std_delta_polar(&self) -> f64 {
        self.inner.std_delta_polar
    }
    #[getter]
    fn std_delta_sa(&self) -> f64 {
        self.inner.std_delta_sa
    }
    #[getter]
    fn std_delta_total(&self) -> f64 {
        self.inner.std_delta_total
    }
    #[getter]
    fn sem_delta_mm(&self) -> f64 {
        self.inner.sem_delta_mm
    }
    #[getter]
    fn sem_delta_polar(&self) -> f64 {
        self.inner.sem_delta_polar
    }
    #[getter]
    fn sem_delta_sa(&self) -> f64 {
        self.inner.sem_delta_sa
    }
    #[getter]
    fn sem_delta_total(&self) -> f64 {
        self.inner.sem_delta_total
    }
}

/// Result of an in-memory alanine scanning calculation (energies in kcal/mol).
#[pyclass(name = "AlanineScanResult")]
struct PyAlanineScanResult {
    inner: alanine_scan::AlanineScanResult,
}

#[pymethods]
impl PyAlanineScanResult {
    #[getter]
    fn residue_index(&self) -> usize {
        self.inner.residue_index
    }
    #[getter]
    fn original_residue(&self) -> &str {
        &self.inner.original_residue
    }
    #[getter]
    fn mutant_residue(&self) -> &str {
        &self.inner.mutant_residue
    }
    #[getter]
    fn wild_type(&self) -> PyBindingResult {
        PyBindingResult {
            inner: self.inner.wild_type.clone(),
        }
    }
    #[getter]
    fn mutant(&self) -> PyBindingResult {
        PyBindingResult {
            inner: self.inner.mutant.clone(),
        }
    }
    #[getter]
    fn delta_delta_mm(&self) -> f64 {
        self.inner.delta_delta_mm
    }
    #[getter]
    fn delta_delta_polar(&self) -> f64 {
        self.inner.delta_delta_polar
    }
    #[getter]
    fn delta_delta_sa(&self) -> f64 {
        self.inner.delta_delta_sa
    }
    #[getter]
    fn delta_delta_total(&self) -> f64 {
        self.inner.delta_delta_total
    }
    #[getter]
    fn std_delta_delta_total(&self) -> f64 {
        self.inner.std_delta_delta_total
    }
    #[getter]
    fn sem_delta_delta_total(&self) -> f64 {
        self.inner.sem_delta_delta_total
    }
}

/// Per-residue binding energy contribution in kcal/mol.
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

/// Per-residue binding energy decomposition (receptor and ligand contributions in kcal/mol).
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

/// Configurational/interaction entropy estimate (`minus_tds` = `-TΔS` in kcal/mol).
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

/// AMBER ASCII trajectory (`.mdcrd` / `.crd`) reader returning frame coordinates in Å.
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

    /// Read the next frame as an `(n_atoms, 3)` coordinate array in Å, or `None` at EOF.
    fn read_frame<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match self.reader.read_frame() {
            Ok(Some((coords, _box_dims))) => Ok(Some(coords_to_array2(&coords).to_pyarray(py))),
            Ok(None) => Ok(None),
            Err(e) => Err(PyIOError::new_err(e)),
        }
    }

    /// Read the next frame as `(positions, box_lengths)` in Å, or `None` at EOF.
    ///
    /// `positions` has shape `(n_atoms, 3)` and `box_lengths` is `[a, b, c]` when `has_box=True`
    /// or `None` otherwise.
    fn read_frame_with_box<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Option<Vec<f64>>)>> {
        match self.reader.read_frame() {
            Ok(Some((coords, box_dims))) => {
                let box_list = box_dims.map(|b| b.to_vec());
                Ok(Some((coords_to_array2(&coords).to_pyarray(py), box_list)))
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

fn emit_py_warnings(py: Python<'_>, warnings: &[CovalentCutWarning]) -> PyResult<()> {
    let cls = py.get_type::<PyRuntimeWarning>();
    for msg in warnings {
        let c_msg = std::ffi::CString::new(msg.to_string())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        PyErr::warn(py, &cls, &c_msg, 1)?;
    }
    Ok(())
}

fn extract_partner_target(
    residues_or_sel: Option<&Bound<'_, PyAny>>,
    selection: Option<&Bound<'_, PyAny>>,
    role: &str,
) -> PyResult<SubsetSelection> {
    match (residues_or_sel, selection) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(format!(
            "Pass either '{role}_residues' or '{role}_selection', not both"
        ))),
        (None, Some(sel)) => extract_atom_target(sel, &format!("{role}_selection")),
        (Some(obj), None) => {
            if let Some(target) = extract_selection_or_expr(obj) {
                Ok(target)
            } else {
                Ok(SubsetSelection::Residues(extract_usize_vec(
                    obj,
                    &format!("{role}_residues"),
                )?))
            }
        }
        (None, None) => Err(PyValueError::new_err(format!(
            "Missing {role} selection: pass '{role}_residues' or '{role}_selection'"
        ))),
    }
}

/// Compute molecular mechanics energy (kcal/mol) for `coords` `(n_atoms, 3)` in Å,
/// optionally restricted to `selection` (`Selection`, VMD string, or atom indices) or `residue_indices`.
#[pyfunction]
#[pyo3(name = "compute_mm_energy", signature = (topology, coords, selection=None, residue_indices=None))]
fn compute_mm_energy_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    selection: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMmEnergy> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let (inner, warnings) = compute_mm_energy_subset(&topology.inner, &coords_vec, target.as_ref())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &warnings)?;
    Ok(PyMmEnergy { inner })
}

/// Compute Generalized Born solvation energy (kcal/mol) for `coords` `(n_atoms, 3)` in Å,
/// optionally restricted to `selection` (`Selection`, VMD string, or atom indices) or `residue_indices`.
#[pyfunction]
#[pyo3(name = "compute_gb_energy", signature = (topology, coords, gb_params=None, selection=None, residue_indices=None))]
fn compute_gb_energy_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    gb_params: Option<&PyGbParams>,
    selection: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyGbEnergy> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let params = gb_params.map(|p| p.inner.clone()).unwrap_or_default();
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let (inner, warnings) =
        gb_energy::compute_gb_energy_subset(&topology.inner, &coords_vec, &params, target.as_ref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &warnings)?;
    Ok(PyGbEnergy { inner })
}

/// Compute non-polar surface-area solvation energy (kcal/mol; SASA in Å²) for `coords` in Å,
/// optionally restricted to `selection` (`Selection`, VMD string, or atom indices) or `residue_indices`.
#[pyfunction]
#[pyo3(name = "compute_sa_energy", signature = (topology, coords, sa_params=None, selection=None, residue_indices=None))]
fn compute_sa_energy_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    sa_params: Option<&PySaParams>,
    selection: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySaEnergy> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let params = sa_params.map(|p| p.inner.clone()).unwrap_or_default();
    let target = extract_optional_subset_selection(selection, residue_indices)?;
    let (inner, warnings) =
        sa_energy::compute_sa_energy_subset(&topology.inner, &coords_vec, &params, target.as_ref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &warnings)?;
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

/// Compute trajectory-averaged MM-PBSA/GBSA binding energy (kcal/mol) from a DCD or MDCRD file.
#[pyfunction]
#[pyo3(name = "compute_binding_energy", signature = (topology, trajectory_path, receptor_residues=None, ligand_residues=None, gb_params=None, pb_params=None, sa_params=None, trajectory_format=None, has_box=false, stride=1, start_frame=0, end_frame=None, receptor_selection=None, ligand_selection=None, allow_covalent_cuts=false))]
fn compute_binding_energy_py(
    py: Python<'_>,
    topology: &Bound<'_, PyAny>,
    trajectory_path: &str,
    receptor_residues: Option<&Bound<'_, PyAny>>,
    ligand_residues: Option<&Bound<'_, PyAny>>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    trajectory_format: Option<&str>,
    has_box: bool,
    stride: usize,
    start_frame: usize,
    end_frame: Option<usize>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
    allow_covalent_cuts: bool,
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
    let spec = BindingSpec {
        receptor: extract_partner_target(receptor_residues, receptor_selection, "receptor")?,
        ligand: extract_partner_target(ligand_residues, ligand_selection, "ligand")?,
        allow_covalent_cuts,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
    };
    let format = TrajectoryFormat::resolve(
        std::path::Path::new(trajectory_path),
        trajectory_format,
        has_box,
    )
    .map_err(PyValueError::new_err)?;
    let traj_opts = TrajectoryOptions {
        format,
        range: FrameRange {
            start: start_frame,
            end: end_frame,
            stride,
        },
    };
    let inner = binding::compute_binding_energy(
        &topo,
        std::path::Path::new(trajectory_path),
        &spec,
        &traj_opts,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.warnings)?;
    Ok(PyBindingResult { inner })
}

/// Compute single-frame MM-PBSA/GBSA binding energy (kcal/mol) for `coords` `(n_atoms, 3)` in Å.
#[pyfunction]
#[pyo3(name = "compute_binding_energy_single_frame", signature = (topology, coords, receptor_residues=None, ligand_residues=None, gb_params=None, pb_params=None, sa_params=None, receptor_selection=None, ligand_selection=None, allow_covalent_cuts=false))]
fn compute_binding_energy_single_frame_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    receptor_residues: Option<&Bound<'_, PyAny>>,
    ligand_residues: Option<&Bound<'_, PyAny>>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
    allow_covalent_cuts: bool,
) -> PyResult<PyFrameEnergy> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let spec = BindingSpec {
        receptor: extract_partner_target(receptor_residues, receptor_selection, "receptor")?,
        ligand: extract_partner_target(ligand_residues, ligand_selection, "ligand")?,
        allow_covalent_cuts,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
    };
    let inner = binding::compute_binding_energy_single_frame(&topology.inner, &coords_vec, &spec)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.warnings)?;
    Ok(PyFrameEnergy { inner })
}

/// Decompose single-frame MM-GBSA or MM-PBSA binding energy (kcal/mol) per residue for `coords` in Å.
#[pyfunction]
#[pyo3(name = "decompose_binding_energy", signature = (topology, coords, receptor_residues=None, ligand_residues=None, gb_params=None, pb_params=None, sa_params=None, receptor_selection=None, ligand_selection=None, allow_covalent_cuts=false))]
fn decompose_binding_energy_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    receptor_residues: Option<&Bound<'_, PyAny>>,
    ligand_residues: Option<&Bound<'_, PyAny>>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
    allow_covalent_cuts: bool,
) -> PyResult<PyDecompositionResult> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let rec_target = extract_partner_target(receptor_residues, receptor_selection, "receptor")?;
    let lig_target = extract_partner_target(ligand_residues, ligand_selection, "ligand")?;
    let solvation = build_solvation_method(gb_params, pb_params);
    let sa = sa_params.map(|p| p.inner.clone()).unwrap_or_default();
    let inner = decomposition::decompose_binding_energy_selections(
        &topology.inner,
        &coords_vec,
        &rec_target,
        &lig_target,
        solvation,
        &sa,
        allow_covalent_cuts,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.warnings)?;
    Ok(PyDecompositionResult { inner })
}

fn extract_topology_arg(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Topology> {
    if let Ok(t) = obj.extract::<PyRef<PyTopology>>() {
        Ok(t.inner.clone())
    } else if let Ok(path) = obj.extract::<&str>() {
        parse_prmtop(path).map_err(PyIOError::new_err)
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be an AmberTopology object or a path string"
        )))
    }
}

fn extract_single_residue_target(obj: &Bound<'_, PyAny>) -> PyResult<SubsetSelection> {
    if let Ok(idx) = obj.extract::<usize>() {
        Ok(SubsetSelection::Residues(vec![idx]))
    } else if let Some(target) = extract_selection_or_expr(obj) {
        Ok(target)
    } else {
        Ok(SubsetSelection::Residues(extract_usize_vec(
            obj,
            "target_residue",
        )?))
    }
}

/// Compute 3-trajectory MM-PBSA/GBSA binding energy (kcal/mol) from independent
/// complex, receptor, and ligand topologies and trajectories.
#[pyfunction]
#[pyo3(name = "compute_binding_energy_three_trajectory", signature = (complex_topology, complex_trajectory, receptor_topology, receptor_trajectory, ligand_topology, ligand_trajectory, gb_params=None, pb_params=None, sa_params=None, trajectory_format=None, has_box=false, stride=1, start_frame=0, end_frame=None, complex_selection=None, receptor_selection=None, ligand_selection=None))]
fn compute_binding_energy_three_trajectory_py(
    py: Python<'_>,
    complex_topology: &Bound<'_, PyAny>,
    complex_trajectory: &str,
    receptor_topology: &Bound<'_, PyAny>,
    receptor_trajectory: &str,
    ligand_topology: &Bound<'_, PyAny>,
    ligand_trajectory: &str,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    trajectory_format: Option<&str>,
    has_box: bool,
    stride: usize,
    start_frame: usize,
    end_frame: Option<usize>,
    complex_selection: Option<&Bound<'_, PyAny>>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyThreeTrajectoryBindingResult> {
    let com_top = extract_topology_arg(complex_topology, "complex_topology")?;
    let rec_top = extract_topology_arg(receptor_topology, "receptor_topology")?;
    let lig_top = extract_topology_arg(ligand_topology, "ligand_topology")?;

    let range = FrameRange {
        start: start_frame,
        end: end_frame,
        stride,
    };
    let make_opts = |path: &str| -> PyResult<TrajectoryOptions> {
        let format =
            TrajectoryFormat::resolve(std::path::Path::new(path), trajectory_format, has_box)
                .map_err(PyValueError::new_err)?;
        Ok(TrajectoryOptions { format, range })
    };

    let mut com_in = SubsystemTrajectoryInput::new(
        &com_top,
        std::path::Path::new(complex_trajectory),
        make_opts(complex_trajectory)?,
    );
    if let Some(sel) = extract_optional_subset_selection(complex_selection, None)? {
        com_in = com_in.with_selection(sel);
    }

    let mut rec_in = SubsystemTrajectoryInput::new(
        &rec_top,
        std::path::Path::new(receptor_trajectory),
        make_opts(receptor_trajectory)?,
    );
    if let Some(sel) = extract_optional_subset_selection(receptor_selection, None)? {
        rec_in = rec_in.with_selection(sel);
    }

    let mut lig_in = SubsystemTrajectoryInput::new(
        &lig_top,
        std::path::Path::new(ligand_trajectory),
        make_opts(ligand_trajectory)?,
    );
    if let Some(sel) = extract_optional_subset_selection(ligand_selection, None)? {
        lig_in = lig_in.with_selection(sel);
    }

    let spec = ThreeTrajectorySpec {
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
    };
    let inner = binding::compute_binding_energy_three_trajectory(&com_in, &rec_in, &lig_in, &spec)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.complex.warnings)?;
    emit_py_warnings(py, &inner.receptor.warnings)?;
    emit_py_warnings(py, &inner.ligand.warnings)?;
    Ok(PyThreeTrajectoryBindingResult { inner })
}

/// Run in-memory alanine scanning over a trajectory file (energies in kcal/mol).
#[pyfunction]
#[pyo3(name = "compute_alanine_scan", signature = (topology, trajectory_path, target_residue, receptor_residues=None, ligand_residues=None, gb_params=None, pb_params=None, sa_params=None, trajectory_format=None, has_box=false, stride=1, start_frame=0, end_frame=None, receptor_selection=None, ligand_selection=None, allow_covalent_cuts=false, mutant_topology=None))]
fn compute_alanine_scan_py(
    py: Python<'_>,
    topology: &Bound<'_, PyAny>,
    trajectory_path: &str,
    target_residue: &Bound<'_, PyAny>,
    receptor_residues: Option<&Bound<'_, PyAny>>,
    ligand_residues: Option<&Bound<'_, PyAny>>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    trajectory_format: Option<&str>,
    has_box: bool,
    stride: usize,
    start_frame: usize,
    end_frame: Option<usize>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
    allow_covalent_cuts: bool,
    mutant_topology: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyAlanineScanResult> {
    let topo = extract_topology_arg(topology, "topology")?;
    let mut_topo = match mutant_topology {
        Some(obj) => Some(extract_topology_arg(obj, "mutant_topology")?),
        None => None,
    };
    let target = extract_single_residue_target(target_residue)?;
    let spec = BindingSpec {
        receptor: extract_partner_target(receptor_residues, receptor_selection, "receptor")?,
        ligand: extract_partner_target(ligand_residues, ligand_selection, "ligand")?,
        allow_covalent_cuts,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
    };
    let format = TrajectoryFormat::resolve(
        std::path::Path::new(trajectory_path),
        trajectory_format,
        has_box,
    )
    .map_err(PyValueError::new_err)?;
    let traj_opts = TrajectoryOptions {
        format,
        range: FrameRange {
            start: start_frame,
            end: end_frame,
            stride,
        },
    };
    let opts = AlanineScanOptions {
        mutant_topology: mut_topo.as_ref(),
    };
    let inner = alanine_scan::compute_alanine_scan(
        &topo,
        std::path::Path::new(trajectory_path),
        &target,
        &spec,
        &traj_opts,
        &opts,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.wild_type.warnings)?;
    emit_py_warnings(py, &inner.mutant.warnings)?;
    Ok(PyAlanineScanResult { inner })
}

/// Run in-memory alanine scanning on a single coordinate frame (coords in Å, energies in kcal/mol).
#[pyfunction]
#[pyo3(name = "compute_alanine_scan_single_frame", signature = (topology, coords, target_residue, receptor_residues=None, ligand_residues=None, gb_params=None, pb_params=None, sa_params=None, receptor_selection=None, ligand_selection=None, allow_covalent_cuts=false, mutant_topology=None))]
fn compute_alanine_scan_single_frame_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    target_residue: &Bound<'_, PyAny>,
    receptor_residues: Option<&Bound<'_, PyAny>>,
    ligand_residues: Option<&Bound<'_, PyAny>>,
    gb_params: Option<&PyGbParams>,
    pb_params: Option<&PyPbParams>,
    sa_params: Option<&PySaParams>,
    receptor_selection: Option<&Bound<'_, PyAny>>,
    ligand_selection: Option<&Bound<'_, PyAny>>,
    allow_covalent_cuts: bool,
    mutant_topology: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyAlanineScanResult> {
    let coords_vec = array2_to_coords(&coords.as_array());
    let mut_topo = match mutant_topology {
        Some(obj) => Some(extract_topology_arg(obj, "mutant_topology")?),
        None => None,
    };
    let target = extract_single_residue_target(target_residue)?;
    let spec = BindingSpec {
        receptor: extract_partner_target(receptor_residues, receptor_selection, "receptor")?,
        ligand: extract_partner_target(ligand_residues, ligand_selection, "ligand")?,
        allow_covalent_cuts,
        solvation_method: build_solvation_method(gb_params, pb_params),
        sa_params: sa_params.map(|p| p.inner.clone()).unwrap_or_default(),
    };
    let opts = AlanineScanOptions {
        mutant_topology: mut_topo.as_ref(),
    };
    let inner = alanine_scan::compute_alanine_scan_single_frame(
        &topology.inner,
        &coords_vec,
        &target,
        &spec,
        &opts,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &inner.wild_type.warnings)?;
    emit_py_warnings(py, &inner.mutant.warnings)?;
    Ok(PyAlanineScanResult { inner })
}

/// Estimate `-TΔS` (kcal/mol) via interaction entropy from `FrameEnergy` samples at `temperature` (K).
#[pyfunction]
#[pyo3(name = "interaction_entropy", signature = (frames, temperature=298.15))]
fn interaction_entropy_py(
    frames: Vec<PyRef<PyFrameEnergy>>,
    temperature: f64,
) -> Option<PyEntropyEstimate> {
    let frame_refs: Vec<binding::FrameEnergy> = frames.iter().map(|f| f.inner.clone()).collect();
    entropy::interaction_entropy(&frame_refs, temperature).map(|inner| PyEntropyEstimate { inner })
}

/// Estimate `-TΔS` (kcal/mol) via Schlitter/Andricioaei-Karplus quasi-harmonic analysis.
///
/// `trajectory_3d` has shape `(n_frames, n_atoms, 3)` in Å, `masses` `(n_atoms,)` in amu,
/// and `temperature` in K.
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

/// Poisson-Boltzmann polar solvation energy (`total` in kcal/mol).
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

/// Compute Poisson-Boltzmann polar solvation energy (kcal/mol) for `coords` `(n_atoms, 3)` in Å,
/// optionally restricted to `selection` (`Selection`, VMD string, or atom indices) or `residue_indices`/`solute_residues`.
#[pyfunction]
#[pyo3(name = "compute_pb_energy", signature = (topology, coords, pb_params=None, solute_residues=None, selection=None, residue_indices=None))]
fn compute_pb_energy_py(
    py: Python<'_>,
    topology: &PyTopology,
    coords: PyReadonlyArray2<f64>,
    pb_params: Option<&PyPbParams>,
    solute_residues: Option<&Bound<'_, PyAny>>,
    selection: Option<&Bound<'_, PyAny>>,
    residue_indices: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPbEnergy> {
    if solute_residues.is_some() && residue_indices.is_some() {
        return Err(PyValueError::new_err(
            "Pass either 'solute_residues' or 'residue_indices', not both",
        ));
    }
    let coords_vec = array2_to_coords(&coords.as_array());
    let params = pb_params.map(|p| p.inner.clone()).unwrap_or_default();
    let target = extract_optional_subset_selection(selection, solute_residues.or(residue_indices))?;
    let (inner, warnings) =
        pb_energy::compute_pb_energy_subset(&topology.inner, &coords_vec, &params, target.as_ref())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    emit_py_warnings(py, &warnings)?;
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
    let d = PyDict::new(py);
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

    let out = PyDict::new(py);
    out.set_item("directed_pairs", PyList::new(py, &directed)?)?;
    out.set_item("max_pairs", PyList::new(py, &max)?)?;
    Ok(out)
}

/// Compute ipSAE/pDockQ/LIS/ipTM interface scores from a PDB or mmCIF file
/// (`pdockq_cutoff` and `pae_cutoff` in Å).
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

/// Compute ipSAE/pDockQ/LIS/ipTM interface scores from in-memory CA/C1' `coords` `(n, 3)`,
/// `pdockq_cutoff`, and `pae_cutoff` in Å.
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
    if coords_arr.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "coords must have shape (N, 3), got ({}, {})",
            coords_arr.shape()[0],
            coords_arr.shape()[1]
        )));
    }
    let n = coords_arr.shape()[0];
    let mut coord_vec = Vec::with_capacity(n);
    for i in 0..n {
        coord_vec.push([coords_arr[[i, 0]], coords_arr[[i, 1]], coords_arr[[i, 2]]]);
    }

    let params = ScoringParams {
        pdockq_cutoff,
        pae_cutoff,
    };
    let plddt_slice = plddt.as_slice().map_err(PyValueError::new_err)?;
    let pae_slice = pae.as_slice().map_err(PyValueError::new_err)?;

    let result = rst_ipsae::compute_ipsae_from_arrays(
        &coord_vec,
        &chains,
        &chain_types,
        plddt_slice,
        pae_slice,
        &params,
    )
    .map_err(PyValueError::new_err)?;

    ipsae_result_to_dict(py, &result)
}

fn ipsae2_pair_to_dict<'py>(
    py: Python<'py>,
    pair: &rst_ipsae::Ipsae2PairScore,
    include_legacy_metrics: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("chn1", &pair.chn1)?;
    d.set_item("chn2", &pair.chn2)?;
    d.set_item("type1", &pair.type1)?;
    d.set_item("type2", &pair.type2)?;
    d.set_item("mol1", &pair.mol1)?;
    d.set_item("mol2", &pair.mol2)?;
    d.set_item("iptm", pair.iptm)?;
    d.set_item("ipsae", pair.ipsae)?;
    d.set_item("ipsae12", pair.ipsae12)?;
    d.set_item("ipsae21", pair.ipsae21)?;
    d.set_item("ipsae_source", pair.ipsae_source.as_str())?;
    d.set_item("align_token12", &pair.align_token12)?;
    d.set_item("align_token21", &pair.align_token21)?;
    d.set_item("iPAE12", pair.ipae12)?;
    d.set_item("iPAE21", pair.ipae21)?;
    d.set_item("n0_12", pair.n0_12)?;
    d.set_item("n0_21", pair.n0_21)?;
    d.set_item("d0_12", pair.d0_12)?;
    d.set_item("d0_21", pair.d0_21)?;
    d.set_item("n_scored_contact12", pair.n_scored_contact12)?;
    d.set_item("n_scored_contact21", pair.n_scored_contact21)?;
    match pair.pae_cutoff12 {
        rst_ipsae::PaeCutoffApplied::Value(v) => d.set_item("pae_cutoff12", v)?,
        rst_ipsae::PaeCutoffApplied::None => d.set_item("pae_cutoff12", "none")?,
        rst_ipsae::PaeCutoffApplied::NotApplicable => d.set_item("pae_cutoff12", "NA")?,
    }
    match pair.pae_cutoff21 {
        rst_ipsae::PaeCutoffApplied::Value(v) => d.set_item("pae_cutoff21", v)?,
        rst_ipsae::PaeCutoffApplied::None => d.set_item("pae_cutoff21", "none")?,
        rst_ipsae::PaeCutoffApplied::NotApplicable => d.set_item("pae_cutoff21", "NA")?,
    }
    d.set_item("native_iptm12", pair.native_iptm12)?;
    d.set_item("native_iptm21", pair.native_iptm21)?;
    if include_legacy_metrics {
        d.set_item("pDockQ", pair.pdockq)?;
        d.set_item("pDockQ2", pair.pdockq2)?;
        d.set_item("LIS", pair.lis)?;
    }
    Ok(d)
}

/// Compute directional ipSAE2 interface scores from structure and predictor PAE/confidence files.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    name = "compute_ipsae2",
    signature = (
        structure_path,
        pae_path,
        *,
        confidence_path=None,
        groups=None,
        pae_cutoff=10.0,
        contact_cutoff=5.0,
        fixed_d0=2.0,
        protein_min_d0=2.0,
        protein_fixed_d0=None,
        all_pairs=false,
        include_legacy_metrics=false,
        pdockq_cutoff=8.0,
    )
)]
fn compute_ipsae2_py<'py>(
    py: Python<'py>,
    structure_path: &str,
    pae_path: &str,
    confidence_path: Option<&str>,
    groups: Option<Vec<Vec<String>>>,
    pae_cutoff: f64,
    contact_cutoff: f64,
    fixed_d0: f64,
    protein_min_d0: f64,
    protein_fixed_d0: Option<f64>,
    all_pairs: bool,
    include_legacy_metrics: bool,
    pdockq_cutoff: f64,
) -> PyResult<Bound<'py, PyList>> {
    let params = rst_ipsae::Ipsae2Params {
        pae_cutoff,
        contact_cutoff,
        fixed_d0,
        protein_min_d0,
        protein_fixed_d0,
        all_pairs,
        groups: groups.unwrap_or_default(),
        include_legacy_metrics,
        pdockq_cutoff,
    };
    let rows = rst_ipsae::compute_ipsae2(
        std::path::Path::new(structure_path),
        std::path::Path::new(pae_path),
        confidence_path.map(std::path::Path::new),
        &params,
    )
    .map_err(PyValueError::new_err)?;

    let dicts: Vec<Bound<'py, PyDict>> = rows
        .iter()
        .map(|p| ipsae2_pair_to_dict(py, p, include_legacy_metrics))
        .collect::<PyResult<_>>()?;
    PyList::new(py, &dicts)
}

/// Compute directional ipSAE2 interface scores from in-memory token arrays.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    name = "compute_ipsae2_from_arrays",
    signature = (
        coords,
        chains,
        token_types,
        pae,
        *,
        resnames=None,
        resnums=None,
        atom_names=None,
        frame_valid=None,
        plddt=None,
        native_iptm=None,
        groups=None,
        pae_cutoff=10.0,
        contact_cutoff=5.0,
        fixed_d0=2.0,
        protein_min_d0=2.0,
        protein_fixed_d0=None,
        all_pairs=false,
        include_legacy_metrics=false,
        pdockq_cutoff=8.0,
    )
)]
fn compute_ipsae2_from_arrays_py<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    chains: Vec<String>,
    token_types: Vec<String>,
    pae: PyReadonlyArrayDyn<'py, f64>,
    resnames: Option<Vec<String>>,
    resnums: Option<Vec<String>>,
    atom_names: Option<Vec<String>>,
    frame_valid: Option<Vec<bool>>,
    plddt: Option<PyReadonlyArray1<'py, f64>>,
    native_iptm: Option<std::collections::HashMap<(String, String), f64>>,
    groups: Option<Vec<Vec<String>>>,
    pae_cutoff: f64,
    contact_cutoff: f64,
    fixed_d0: f64,
    protein_min_d0: f64,
    protein_fixed_d0: Option<f64>,
    all_pairs: bool,
    include_legacy_metrics: bool,
    pdockq_cutoff: f64,
) -> PyResult<Bound<'py, PyList>> {
    let coords_arr = coords.as_array();
    if coords_arr.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "coords must have shape (N, 3), got ({}, {})",
            coords_arr.shape()[0],
            coords_arr.shape()[1]
        )));
    }
    let n = coords_arr.shape()[0];
    let mut coord_vec = Vec::with_capacity(n);
    for i in 0..n {
        coord_vec.push([coords_arr[[i, 0]], coords_arr[[i, 1]], coords_arr[[i, 2]]]);
    }

    let pae_arr = pae.as_array();
    let pae_vec: Vec<f64> = match pae_arr.ndim() {
        1 => pae_arr.iter().copied().collect(),
        2 => {
            if pae_arr.shape()[0] != n || pae_arr.shape()[1] != n {
                return Err(PyValueError::new_err(format!(
                    "2D pae must have shape ({0}, {0}), got ({1}, {2})",
                    n,
                    pae_arr.shape()[0],
                    pae_arr.shape()[1]
                )));
            }
            let mut v = Vec::with_capacity(n * n);
            for i in 0..n {
                for j in 0..n {
                    v.push(pae_arr[[i, j]]);
                }
            }
            v
        }
        d => {
            return Err(PyValueError::new_err(format!(
                "pae must be a 1D (N*N,) or 2D (N, N) array, got {}D",
                d
            )));
        }
    };

    let plddt_slice = match &plddt {
        Some(arr) => Some(arr.as_slice().map_err(PyValueError::new_err)?),
        None => None,
    };

    let options = rst_ipsae::Ipsae2ArrayOptions {
        resnames: resnames.as_deref(),
        resnums: resnums.as_deref(),
        atom_names: atom_names.as_deref(),
        frame_valid: frame_valid.as_deref(),
        plddt: plddt_slice,
        native_iptm: native_iptm.as_ref(),
    };
    let params = rst_ipsae::Ipsae2Params {
        pae_cutoff,
        contact_cutoff,
        fixed_d0,
        protein_min_d0,
        protein_fixed_d0,
        all_pairs,
        groups: groups.unwrap_or_default(),
        include_legacy_metrics,
        pdockq_cutoff,
    };

    let rows = rst_ipsae::compute_ipsae2_from_arrays(
        &coord_vec,
        &chains,
        &token_types,
        &pae_vec,
        &options,
        &params,
    )
    .map_err(PyValueError::new_err)?;

    let dicts: Vec<Bound<'py, PyDict>> = rows
        .iter()
        .map(|p| ipsae2_pair_to_dict(py, p, include_legacy_metrics))
        .collect::<PyResult<_>>()?;
    PyList::new(py, &dicts)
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

    /// Total charge of the system in elementary charge units (`e`).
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

    /// Atomic Cartesian coordinates as an (N, 3) float64 numpy array in Angstroms.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        coords_to_array2(&self.inner.positions()).to_pyarray(py)
    }

    /// Add an explicit covalent bond between two 0-based global atom indices.
    fn add_bond(&mut self, atom1: usize, atom2: usize) -> PyResult<()> {
        self.inner
            .add_bond_checked(atom1, atom2)
            .map_err(PyValueError::new_err)
    }

    /// Add an explicit covalent bond between two atoms specified by 0-based
    /// residue index and atom name.
    fn add_bond_by_name(
        &mut self,
        res1: usize,
        atom1: &str,
        res2: usize,
        atom2: &str,
    ) -> PyResult<()> {
        self.inner
            .add_bond_by_name(res1, atom1, res2, atom2)
            .map_err(PyValueError::new_err)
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

/// In-memory AMBER residue template (`.lib` / `.off`).
#[pyclass(name = "ResidueTemplate")]
#[derive(Clone)]
struct PyResidueTemplate {
    inner: rst_core::forcefield::residue_lib::ResidueTemplate,
}

#[pymethods]
impl PyResidueTemplate {
    /// Residue template name (e.g. `"COV"`, `"MSE"`).
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Number of atoms in the template.
    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.atoms.len()
    }

    /// Atom names in template order.
    #[getter]
    fn atom_names(&self) -> Vec<String> {
        self.inner.atoms.iter().map(|a| a.name.clone()).collect()
    }

    /// Force-field atom types in template order.
    #[getter]
    fn atom_types(&self) -> Vec<String> {
        self.inner
            .atoms
            .iter()
            .map(|a| a.atom_type.clone())
            .collect()
    }

    /// Partial charges in elementary charge units (`e`).
    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let q: Vec<f64> = self.inner.atoms.iter().map(|a| a.charge).collect();
        q.to_pyarray(py)
    }

    /// 0-based index of the polymer head attachment atom, if any.
    #[getter]
    fn head_atom(&self) -> Option<usize> {
        self.inner.head_atom
    }

    /// 0-based index of the polymer tail attachment atom, if any.
    #[getter]
    fn tail_atom(&self) -> Option<usize> {
        self.inner.tail_atom
    }

    /// Format this template in AMBER `.lib` / `.off` text format.
    fn to_lib_string(&self) -> String {
        rst_core::forcefield::residue_lib::format_lib(&[&self.inner])
    }

    /// Write this template to an AMBER `.lib` / `.off` file on disk.
    fn write_lib(&self, path: &str) -> PyResult<()> {
        rst_core::forcefield::residue_lib::write_lib_file(
            &[&self.inner],
            std::path::Path::new(path),
        )
        .map_err(PyIOError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "ResidueTemplate(name='{}', n_atoms={})",
            self.inner.name,
            self.inner.atoms.len()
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
/// Invoke a `SystemBuilder` loader with an optional Python residue-renaming callback.
fn load_with_optional_renamer(
    residue_renamer: Option<&Bound<'_, PyAny>>,
    load_plain: impl FnOnce() -> Result<rst_tleap::System, String>,
    load_with_hook: impl FnOnce(
        &mut dyn FnMut(char, i32, &str) -> Option<String>,
    ) -> Result<rst_tleap::System, String>,
) -> PyResult<rst_tleap::System> {
    if let Some(cb) = residue_renamer {
        if !cb.is_callable() {
            return Err(PyTypeError::new_err("residue_renamer must be callable"));
        }
        let mut py_err: Option<PyErr> = None;
        let mut hook = |chain: char, seq: i32, name: &str| {
            if py_err.is_some() {
                return None;
            }
            match cb
                .call1((chain.to_string(), seq, name))
                .and_then(|v| v.extract::<Option<String>>())
            {
                Ok(opt) => opt,
                Err(e) => {
                    py_err = Some(e);
                    None
                }
            }
        };
        let res = load_with_hook(&mut hook);
        if let Some(err) = py_err {
            return Err(err);
        }
        res.map_err(PyIOError::new_err)
    } else {
        load_plain().map_err(PyIOError::new_err)
    }
}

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

    /// Load the ff14SB protein force field.
    fn load_protein_ff14sb(&mut self) -> PyResult<()> {
        self.inner
            .load_protein_ff14sb()
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load phosphorylated amino acid parameters (`phosaa19SB`).
    fn load_phosaa19sb(&mut self) -> PyResult<()> {
        self.inner
            .load_phosaa19sb()
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the DNA.OL15 nucleic acid force field.
    fn load_dna_ol15(&mut self) -> PyResult<()> {
        self.inner.load_dna_ol15().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the DNA.OL21 nucleic acid force field.
    fn load_dna_ol21(&mut self) -> PyResult<()> {
        self.inner.load_dna_ol21().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the RNA.OL3 nucleic acid force field.
    fn load_rna_ol3(&mut self) -> PyResult<()> {
        self.inner.load_rna_ol3().map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Load the RNA.Shaw nucleic acid force field.
    fn load_rna_shaw(&mut self) -> PyResult<()> {
        self.inner.load_rna_shaw().map_err(PyValueError::new_err)?;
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

    /// Load the TIP3P water model and associated Joung–Cheatham / Li–Merz ion parameters.
    fn load_water_tip3p(&mut self) -> PyResult<()> {
        self.inner
            .load_water_tip3p()
            .map_err(PyValueError::new_err)?;
        Ok(())
    }

    /// Active water model name (`"opc"`, `"tip3p"`, or `None`).
    #[getter]
    fn water_model(&self) -> Option<&'static str> {
        self.inner.water_model().map(|m| match m {
            rst_tleap::WaterModel::Opc => "opc",
            rst_tleap::WaterModel::Tip3p => "tip3p",
        })
    }

    /// Load a custom `.lib` or `.off` residue library file from disk.
    fn load_custom_lib(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .load_custom_lib(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(())
    }

    /// Register an in-memory `ResidueTemplate` directly on this builder.
    fn register_residue_template(&mut self, template: &PyResidueTemplate) {
        self.inner.register_residue_template(template.inner.clone());
    }

    /// Load a custom `frcmod` parameter modification file from disk.
    fn load_custom_frcmod(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .load_custom_frcmod(std::path::Path::new(path))
            .map_err(PyIOError::new_err)?;
        Ok(())
    }

    /// Set the Born radii set assigned during parameterization (default: `BornRadiiSet.Mbondi`).
    fn set_born_radii(&mut self, radius_set: PyBornRadiiSet) {
        self.inner.set_born_radii(radius_set.to_rust());
    }

    /// Whether automatic disulfide detection (`SSBOND` / `SG`–`SG < 2.5 Å`) is enabled.
    #[getter]
    fn auto_detect_disulfides(&self) -> bool {
        self.inner.auto_detect_disulfides()
    }

    /// Enable or disable automatic disulfide detection on `load_pdb` / `load_mmcif` (default: `True`).
    fn set_auto_detect_disulfides(&mut self, enabled: bool) {
        self.inner.set_auto_detect_disulfides(enabled);
    }

    // -- Structure loading --

    /// Load a PDB file and return a System.
    ///
    /// Optional `residue_renamer` callable `(chain_id: str, res_seq: int, res_name: str) -> str | None`
    /// overrides residue names before disulfide detection and template matching.
    #[pyo3(signature = (path, residue_renamer=None))]
    fn load_pdb(
        &self,
        path: &str,
        residue_renamer: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySystem> {
        let p = std::path::Path::new(path);
        let system = load_with_optional_renamer(
            residue_renamer,
            || self.inner.load_pdb(p),
            |hook| self.inner.load_pdb_with_renamer(p, hook),
        )?;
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
    ///
    /// Optional `residue_renamer` callable `(chain_id: str, res_seq: int, res_name: str) -> str | None`
    /// overrides residue names before disulfide detection and template matching.
    #[pyo3(signature = (path, residue_renamer=None))]
    fn load_mmcif(
        &self,
        path: &str,
        residue_renamer: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySystem> {
        let p = std::path::Path::new(path);
        let system = load_with_optional_renamer(
            residue_renamer,
            || self.inner.load_mmcif(p),
            |hook| self.inner.load_mmcif_with_renamer(p, hook),
        )?;
        Ok(PySystem { inner: system })
    }

    /// Load a ligand file (SDF or mol2) and parameterize it with GAFF2.
    ///
    /// Runs the antechamber pipeline internally to assign GAFF2 atom types
    /// and partial charges ("am1bcc" default or "gasteiger"), optionally
    /// auto-applies Empirical parameter fallback (`parmchk2`), and returns
    /// a System ready for simulation.
    ///
    /// # Arguments
    /// * `path` - Path to the input file (.sdf, .mol, or .mol2).
    /// * `net_charge` - Net molecular charge (default 0).
    /// * `charge_method` - Charge method: "am1bcc" (default) or "gasteiger" (`None` uses default).
    /// * `optimize_geometry` - Optimize ligand geometry with AM1 before AM1-BCC charges (default True).
    /// * `auto_fallback` - Automatically apply Empirical parameter fallback (default True).
    /// * `allow_attn` - Allow unresolved `ATTN, need revision` terms instead of failing fast (default False).
    #[pyo3(signature = (path, net_charge=0, charge_method="am1bcc", optimize_geometry=true, auto_fallback=true, allow_attn=false))]
    fn load_ligand(
        &mut self,
        path: &str,
        net_charge: i32,
        charge_method: Option<&str>,
        optimize_geometry: bool,
        auto_fallback: bool,
        allow_attn: bool,
    ) -> PyResult<PySystem> {
        let method = match charge_method {
            Some(s) => s.parse().map_err(PyValueError::new_err)?,
            None => rst_tleap::ChargeMethod::Am1Bcc,
        };
        let options = rst_tleap::LigandOptions {
            net_charge,
            charge_method: method,
            optimize_geometry,
            auto_fallback,
            allow_attn,
        };
        let system = self
            .inner
            .load_ligand_with_options(std::path::Path::new(path), &options)
            .map_err(PyValueError::new_err)?;
        Ok(PySystem { inner: system })
    }

    /// Add an explicit covalent bond between two 0-based global atom indices
    /// (matching `tleap`'s `bond` command).
    fn add_bond(&self, system: &mut PySystem, atom1: usize, atom2: usize) -> PyResult<()> {
        self.inner
            .add_bond(&mut system.inner, atom1, atom2)
            .map_err(PyValueError::new_err)
    }

    /// Add an explicit covalent bond between two atoms identified by 0-based
    /// residue index and atom name.
    fn add_bond_by_name(
        &self,
        system: &mut PySystem,
        res1: usize,
        atom1: &str,
        res2: usize,
        atom2: &str,
    ) -> PyResult<()> {
        self.inner
            .add_bond_by_name(&mut system.inner, res1, atom1, res2, atom2)
            .map_err(PyValueError::new_err)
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
                if obj.is_instance_of::<PyBool>() {
                    return Err(PyTypeError::new_err(
                        "count must be 'neutralize', a non-negative integer, \
                         or a positive float concentration in M, not bool",
                    ));
                } else if obj.is_instance_of::<PyString>() {
                    let s: String = obj.extract()?;
                    IonCount::parse_str(&s).map_err(PyValueError::new_err)?
                } else if obj.is_instance_of::<PyInt>() {
                    let n: i64 = obj.extract()?;
                    IonCount::from_count(n).map_err(PyValueError::new_err)?
                } else if obj.is_instance_of::<PyFloat>() {
                    let c: f64 = obj.extract()?;
                    IonCount::from_concentration(c).map_err(PyValueError::new_err)?
                } else {
                    return Err(PyTypeError::new_err(
                        "count must be 'neutralize', a non-negative integer, \
                         or a positive float concentration in M (e.g. 0.150 for 150 mM)",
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

    // -- Parameterization and output --

    /// Parameterize the system and return an in-memory AmberTopology.
    #[pyo3(signature = (system, title="system"))]
    fn parameterize(&self, system: &PySystem, title: &str) -> PyResult<PyTopology> {
        let topology = self
            .inner
            .parameterize(&system.inner, title)
            .map_err(PyValueError::new_err)?;
        Ok(PyTopology { inner: topology })
    }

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
            .write_amber_files(
                &system.inner,
                std::path::Path::new(prmtop_path),
                std::path::Path::new(inpcrd_path),
            )
            .map_err(PyIOError::new_err)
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
/// Controls steepest-descent / conjugate-gradient minimization runs:
/// `cutoff` and `initial_step_size` are in Å, `convergence_rms` in kcal/(mol·Å),
/// and `restraint_weight` in kcal/(mol·Å²).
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
        restraints=None,
        restraint_weight=None,
        initial_step_size=None,
        restraint_mask=None,
        gb_params=None,
    ))]
    fn new(
        max_cycles: Option<usize>,
        sd_cycles: Option<usize>,
        convergence_rms: Option<f64>,
        cutoff: Option<f64>,
        restraints: Option<&Bound<'_, PyAny>>,
        restraint_weight: Option<f64>,
        initial_step_size: Option<f64>,
        restraint_mask: Option<String>,
        gb_params: Option<&PyGbParams>,
    ) -> PyResult<Self> {
        let restraints_sel = match (restraints, restraint_mask) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "Pass either 'restraints' or 'restraint_mask', not both",
                ));
            }
            (Some(obj), None) => Some(extract_atom_target(obj, "restraints")?),
            (None, Some(legacy_expr)) => Some(SubsetSelection::Expr(legacy_expr)),
            (None, None) => None,
        };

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
        config.restraints = restraints_sel;
        if let Some(v) = restraint_weight {
            config.restraint_weight = v;
        }
        if let Some(v) = initial_step_size {
            config.initial_step_size = v;
        }
        config.gb_params = gb_params.map(|p| p.inner.clone());
        Ok(PyMinimizeConfig { inner: config })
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
    fn restraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.restraints {
            None => Ok(py.None().into_bound(py)),
            Some(SubsetSelection::Expr(s)) => Ok(s.as_str().into_pyobject(py)?.into_any()),
            Some(SubsetSelection::Atoms(v)) => Ok(PyList::new(py, v)?.into_any()),
            Some(SubsetSelection::Residues(_)) => {
                unreachable!("PyMinimizeConfig only constructs Expr, Atoms, or Selection")
            }
            Some(SubsetSelection::Selection(sel)) => Ok(Bound::new(
                py,
                PySelection {
                    inner: (**sel).clone(),
                },
            )?
            .into_any()),
        }
    }
    #[getter]
    fn restraint_mask(&self) -> Option<String> {
        match &self.inner.restraints {
            Some(SubsetSelection::Expr(s)) => Some(s.clone()),
            _ => None,
        }
    }
    #[getter]
    fn restraint_weight(&self) -> f64 {
        self.inner.restraint_weight
    }
    #[getter]
    fn initial_step_size(&self) -> f64 {
        self.inner.initial_step_size
    }
    #[getter]
    fn gb_params(&self) -> Option<PyGbParams> {
        self.inner
            .gb_params
            .clone()
            .map(|inner| PyGbParams { inner })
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
    fn cmap(&self) -> f64 {
        self.inner.cmap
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
    fn gb(&self) -> f64 {
        self.inner.gb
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
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        coords_to_array2(&self.inner.positions).to_pyarray(py)
    }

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

fn extract_box_dimensions(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    if let Ok(arr) = obj.extract::<[f64; 3]>() {
        return Ok(arr);
    }
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        if v.len() == 3 {
            return Ok([v[0], v[1], v[2]]);
        }
        return Err(PyValueError::new_err(format!(
            "box_dimensions must have length 3, got {}",
            v.len()
        )));
    }
    Err(PyValueError::new_err(
        "box_dimensions must be a 3-element sequence (lx, ly, lz) in Angstroms",
    ))
}

/// Shared translation layer for `minimize` and `minimize_topology`.
fn run_minimize(
    topology: &Bound<'_, PyAny>,
    coordinates: &Bound<'_, PyAny>,
    config: Option<&PyMinimizeConfig>,
    output: Option<&std::path::Path>,
    box_dimensions: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMinimizeResult> {
    let topo_ref = topology.extract::<PyRef<PyTopology>>().ok();
    let topo_path = if topo_ref.is_none() {
        Some(topology.extract::<std::path::PathBuf>().map_err(|_| {
            PyValueError::new_err("topology must be an AmberTopology object or a prmtop path")
        })?)
    } else {
        None
    };
    let topo_input = match (&topo_ref, &topo_path) {
        (Some(t), _) => TopologyInput::Topology(&t.inner),
        (None, Some(p)) => TopologyInput::PrmtopPath(p.as_path()),
        (None, None) => unreachable!(),
    };

    let coords_vec = if let Ok(arr) = coordinates.extract::<PyReadonlyArray2<f64>>() {
        Some(try_array2_to_coords(&arr.as_array(), "coordinates")?)
    } else {
        None
    };
    let coords_path = if coords_vec.is_none() {
        Some(coordinates.extract::<std::path::PathBuf>().map_err(|_| {
            PyValueError::new_err(
                "coordinates must be an (N, 3) float64 numpy array or an inpcrd path",
            )
        })?)
    } else {
        None
    };
    let coords_input = match (&coords_vec, &coords_path) {
        (Some(v), _) => CoordinatesInput::Positions(v.as_slice()),
        (None, Some(p)) => CoordinatesInput::InpcrdPath(p.as_path()),
        (None, None) => unreachable!(),
    };

    let box_dims = box_dimensions.map(extract_box_dimensions).transpose()?;
    let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();

    minimize_with_options(topo_input, coords_input, &cfg, output, box_dims)
        .map(|inner| PyMinimizeResult { inner })
        .map_err(|e| match e {
            MinimizeFileError::Io(m) => PyIOError::new_err(m),
            MinimizeFileError::Minimize(m) => PyValueError::new_err(m),
        })
}

/// Run energy minimization from an `AmberTopology` or prmtop path and either
/// an `(N, 3)` numpy array in Å or an inpcrd path.
///
/// # Arguments
/// * `topology` - An `AmberTopology` object or path to an AMBER prmtop file.
/// * `coordinates` - An `(N, 3)` float64 numpy array in Å or path to an AMBER inpcrd/rst7 file.
/// * `config` - Optional `MinimizeConfig`.
/// * `output` - Optional path to write minimized coordinates (inpcrd format).
/// * `box_dimensions` - Optional `(lx, ly, lz)` periodic box override in Å. When `None`,
///   defaults from the inpcrd box (for file inputs) or topology box metadata (for array inputs).
///
/// # Returns
/// A `MinimizeResult` exposing `positions` as an `(N, 3)` numpy array in Å, along with
/// `final_energy`, `final_rms`, `cycles`, `converged`, and `energy_components`.
#[pyfunction]
#[pyo3(
    name = "minimize",
    signature = (topology, coordinates, config=None, output=None, box_dimensions=None)
)]
fn minimize_py(
    topology: &Bound<'_, PyAny>,
    coordinates: &Bound<'_, PyAny>,
    config: Option<&PyMinimizeConfig>,
    output: Option<std::path::PathBuf>,
    box_dimensions: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMinimizeResult> {
    run_minimize(
        topology,
        coordinates,
        config,
        output.as_deref(),
        box_dimensions,
    )
}

/// Thin alias for `minimize()`.
#[pyfunction]
#[pyo3(
    name = "minimize_topology",
    signature = (topology, coordinates, config=None, output=None, box_dimensions=None)
)]
fn minimize_topology_py(
    topology: &Bound<'_, PyAny>,
    coordinates: &Bound<'_, PyAny>,
    config: Option<&PyMinimizeConfig>,
    output: Option<std::path::PathBuf>,
    box_dimensions: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMinimizeResult> {
    run_minimize(
        topology,
        coordinates,
        config,
        output.as_deref(),
        box_dimensions,
    )
}

// ============================================================================
// MODULE DEFINITION
// ============================================================================

#[pymodule]
fn rust_simulation_tools(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Kabsch
    m.add_function(wrap_pyfunction!(kabsch_align_py, m)?)?;

    // Wrapping & SASA
    wrapping::register(m)?;
    sasa::register(m)?;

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
    m.add_class::<PyNonpolarModel>()?;
    m.add_class::<PySaParams>()?;
    m.add_class::<PyPbEnergy>()?;
    m.add_class::<PyMmEnergy>()?;
    m.add_class::<PyGbEnergy>()?;
    m.add_class::<PySaEnergy>()?;
    m.add_class::<PyFrameEnergy>()?;
    m.add_class::<PyBindingResult>()?;
    m.add_class::<PySubsystemEnergy>()?;
    m.add_class::<PySubsystemTrajectoryResult>()?;
    m.add_class::<PyThreeTrajectoryBindingResult>()?;
    m.add_class::<PyAlanineScanResult>()?;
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
    m.add_function(wrap_pyfunction!(
        compute_binding_energy_three_trajectory_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(compute_alanine_scan_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_alanine_scan_single_frame_py, m)?)?;
    m.add_function(wrap_pyfunction!(decompose_binding_energy_py, m)?)?;
    m.add_function(wrap_pyfunction!(interaction_entropy_py, m)?)?;
    m.add_function(wrap_pyfunction!(quasi_harmonic_entropy_py, m)?)?;
    m.add_function(wrap_pyfunction!(extract_subtopology_py, m)?)?;

    // ipSAE
    m.add_function(wrap_pyfunction!(compute_ipsae_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ipsae_from_arrays_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ipsae2_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ipsae2_from_arrays_py, m)?)?;

    // tleap (System Builder)
    m.add_class::<PyBornRadiiSet>()?;
    m.add_class::<PyResidueTemplate>()?;
    m.add_class::<PySystem>()?;
    m.add_class::<PySystemBuilder>()?;
    m.add_function(wrap_pyfunction!(prepare_residue_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_lib_py, m)?)?;

    // Minimize
    m.add_class::<PyMinimizeConfig>()?;
    m.add_class::<PyEnergyComponents>()?;
    m.add_class::<PyMinimizeResult>()?;
    m.add_function(wrap_pyfunction!(minimize_py, m)?)?;
    m.add_function(wrap_pyfunction!(minimize_topology_py, m)?)?;

    // Antechamber / AM1
    m.add_class::<PyEstimatedTerm>()?;
    m.add_class::<PyParmchk2Result>()?;
    m.add_class::<PyAm1OptResult>()?;
    m.add_function(wrap_pyfunction!(parameterize_ligand_py, m)?)?;
    m.add_function(wrap_pyfunction!(parmchk2_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_am1_charges_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_am1_gradient_py, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_am1_geometry_py, m)?)?;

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
/// * `optimize_geometry` - Optimize ligand geometry with AM1 before AM1-BCC charges (default True).
#[pyfunction]
#[pyo3(name = "parameterize_ligand", signature = (input_path, output_path, net_charge=0, charge_method="am1bcc", optimize_geometry=true))]
fn parameterize_ligand_py(
    input_path: &str,
    output_path: &str,
    net_charge: i32,
    charge_method: &str,
    optimize_geometry: bool,
) -> PyResult<()> {
    let config = rst_antechamber::AntechamberConfig {
        net_charge,
        charge_method: charge_method.parse().map_err(PyValueError::new_err)?,
        optimize_geometry,
    };

    rst_antechamber::parameterize_file_to_mol2(
        std::path::Path::new(input_path),
        std::path::Path::new(output_path),
        &config,
    )
    .map_err(|e| match e {
        rst_antechamber::LigandFileError::Read(msg)
        | rst_antechamber::LigandFileError::Write(msg) => PyIOError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    })?;

    Ok(())
}

/// Prepare an in-memory `ResidueTemplate` from a parameterized `.mol2` file.
#[pyfunction]
#[pyo3(
    name = "prepare_residue",
    signature = (mol2_path, residue_name, head_atom=None, tail_atom=None, omit_atoms=None, net_charge=0.0)
)]
fn prepare_residue_py(
    mol2_path: &str,
    residue_name: &str,
    head_atom: Option<String>,
    tail_atom: Option<String>,
    omit_atoms: Option<Vec<String>>,
    net_charge: f64,
) -> PyResult<PyResidueTemplate> {
    let config = rst_antechamber::PrepareResidueConfig {
        residue_name: residue_name.to_string(),
        head_atom,
        tail_atom,
        omit_atoms: omit_atoms.unwrap_or_default(),
        net_charge,
    };
    let inner =
        rst_antechamber::prepare_residue_from_mol2_file(std::path::Path::new(mol2_path), &config)
            .map_err(PyValueError::new_err)?;
    Ok(PyResidueTemplate { inner })
}

/// Write one or more `ResidueTemplate` objects to an AMBER `.lib` / `.off` file.
#[pyfunction]
#[pyo3(name = "write_lib")]
fn write_lib_py(templates: Vec<PyRef<'_, PyResidueTemplate>>, path: &str) -> PyResult<()> {
    let refs: Vec<&rst_core::forcefield::residue_lib::ResidueTemplate> =
        templates.iter().map(|t| &t.inner).collect();
    rst_core::forcefield::residue_lib::write_lib_file(&refs, std::path::Path::new(path))
        .map_err(PyIOError::new_err)
}

/// Provenance and penalty score for a single estimated parameter term.
#[pyclass(name = "EstimatedTerm")]
#[derive(Clone)]
struct PyEstimatedTerm {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    atom_types: Vec<String>,
    #[pyo3(get)]
    penalty: f64,
    #[pyo3(get)]
    source: String,
    #[pyo3(get)]
    attn: bool,
}

#[pymethods]
impl PyEstimatedTerm {
    fn __repr__(&self) -> String {
        format!(
            "EstimatedTerm(kind={:?}, atom_types={:?}, penalty={:.1}, attn={})",
            self.kind, self.atom_types, self.penalty, self.attn
        )
    }
}

/// Result of standalone Empirical parameter fallback (`parmchk2`).
#[pyclass(name = "Parmchk2Result")]
struct PyParmchk2Result {
    inner: rst_antechamber::Parmchk2Result,
}

#[pymethods]
impl PyParmchk2Result {
    #[getter]
    fn terms(&self) -> Vec<PyEstimatedTerm> {
        self.inner
            .terms
            .iter()
            .map(|t| PyEstimatedTerm {
                kind: t.kind.to_string(),
                atom_types: t.atom_types.clone(),
                penalty: t.penalty,
                source: t.source.clone(),
                attn: t.attn,
            })
            .collect()
    }

    #[getter]
    fn has_attn(&self) -> bool {
        self.inner.has_attn
    }

    #[getter]
    fn max_penalty(&self) -> f64 {
        self.inner.max_penalty
    }

    /// Format the estimated parameters as an AMBER `.frcmod` string.
    fn to_frcmod_string(&self) -> String {
        self.inner.to_frcmod_string()
    }

    /// Write the estimated parameters to an AMBER `.frcmod` file.
    fn write_frcmod(&self, path: &str) -> PyResult<()> {
        self.inner
            .write_frcmod(std::path::Path::new(path))
            .map_err(PyIOError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Parmchk2Result(n_terms={}, has_attn={}, max_penalty={:.1})",
            self.inner.terms.len(),
            self.inner.has_attn,
            self.inner.max_penalty
        )
    }
}

/// Run Empirical parameter fallback (`parmchk2`) on a GAFF2-typed `.mol2` file.
#[pyfunction]
#[pyo3(name = "parmchk2", signature = (input_path, output_path=None, allow_attn=false))]
fn parmchk2_py(
    input_path: &str,
    output_path: Option<&str>,
    allow_attn: bool,
) -> PyResult<PyParmchk2Result> {
    let cfg = rst_antechamber::Parmchk2Config { allow_attn };
    let res = rst_antechamber::generate_frcmod_file(
        std::path::Path::new(input_path),
        output_path.map(std::path::Path::new),
        &cfg,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyParmchk2Result { inner: res })
}

fn extract_am1_inputs(
    atomic_numbers: &PyReadonlyArray1<'_, i64>,
    coords: &PyReadonlyArray2<'_, f64>,
) -> PyResult<(Vec<u8>, Vec<[f64; 3]>)> {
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
    Ok((an, c))
}

/// Compute AM1 Mulliken charges for a molecule.
#[pyfunction]
#[pyo3(name = "compute_am1_charges", signature = (atomic_numbers, coords, charge=0))]
fn compute_am1_charges_py<'py>(
    py: Python<'py>,
    atomic_numbers: PyReadonlyArray1<'py, i64>,
    coords: PyReadonlyArray2<'py, f64>,
    charge: i32,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (an, c) = extract_am1_inputs(&atomic_numbers, &coords)?;
    let charges = rst_am1::compute_am1_charges(&an, &c, charge).map_err(PyValueError::new_err)?;
    Ok(charges.to_pyarray(py))
}

fn vec3_to_pyarray2<'py>(
    py: Python<'py>,
    data: &[[f64; 3]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = data.len();
    let mut flat = Vec::with_capacity(n * 3);
    for v in data {
        flat.extend_from_slice(v);
    }
    let arr = ndarray::Array2::from_shape_vec((n, 3), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.to_pyarray(py))
}

/// Compute analytical AM1 energy gradient in kcal/(mol * Angstrom).
#[pyfunction]
#[pyo3(name = "compute_am1_gradient", signature = (atomic_numbers, coords, charge=0))]
fn compute_am1_gradient_py<'py>(
    py: Python<'py>,
    atomic_numbers: PyReadonlyArray1<'py, i64>,
    coords: PyReadonlyArray2<'py, f64>,
    charge: i32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (an, c) = extract_am1_inputs(&atomic_numbers, &coords)?;
    let res =
        rst_am1::compute_am1_gradient(&an, &c, charge, None).map_err(PyValueError::new_err)?;
    vec3_to_pyarray2(py, &res.gradient_kcal)
}

/// Result of an AM1 L-BFGS geometry optimization.
#[pyclass(name = "Am1OptResult")]
struct PyAm1OptResult {
    inner: rst_am1::Am1OptResult,
}

#[pymethods]
impl PyAm1OptResult {
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec3_to_pyarray2(py, &self.inner.coords)
    }

    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.scf.charges.to_pyarray(py)
    }

    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec3_to_pyarray2(py, &self.inner.gradient_kcal)
    }

    #[getter]
    fn heat_of_formation(&self) -> f64 {
        self.inner.scf.heat_of_formation
    }

    #[getter]
    fn rms_gradient(&self) -> f64 {
        self.inner.rms_gradient_kcal
    }

    #[getter]
    fn max_gradient(&self) -> f64 {
        self.inner.max_gradient_kcal
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.inner.n_steps
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "Am1OptResult(converged={}, n_steps={}, rms_gradient={:.4}, heat_of_formation={:.3})",
            self.inner.converged,
            self.inner.n_steps,
            self.inner.rms_gradient_kcal,
            self.inner.scf.heat_of_formation
        )
    }
}

/// Optimize molecular geometry with AM1 using L-BFGS and analytical gradients.
#[pyfunction]
#[pyo3(name = "optimize_am1_geometry", signature = (atomic_numbers, coords, charge=0, max_steps=200, grad_rms_tol=0.05))]
fn optimize_am1_geometry_py(
    atomic_numbers: PyReadonlyArray1<'_, i64>,
    coords: PyReadonlyArray2<'_, f64>,
    charge: i32,
    max_steps: usize,
    grad_rms_tol: f64,
) -> PyResult<PyAm1OptResult> {
    let (an, c) = extract_am1_inputs(&atomic_numbers, &coords)?;
    let cfg = rst_am1::Am1OptConfig {
        max_steps,
        grad_rms_tol,
        ..Default::default()
    };
    let res = rst_am1::optimize_am1_geometry(&an, &c, charge, Some(cfg))
        .map_err(PyValueError::new_err)?;
    Ok(PyAm1OptResult { inner: res })
}
