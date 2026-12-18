"""Fast algorithms for molecular dynamics trajectories and AMBER workflows.

All APIs in ``rust_simulation_tools`` follow AMBER unit conventions end to end:

- Lengths and Cartesian coordinates: Angstroms (Å)
- Solvent-accessible surface areas: square Angstroms (Å²)
- Energies and free energies: kcal/mol
- Partial atomic charges: elementary charge units (``e``)
- Atomic masses: atomic mass units (amu)
- Angles: degrees
- Temperatures: Kelvin (K)
- Concentrations: mol/L (M)
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

_PathLike = str | os.PathLike[str]
_IntSequence = Sequence[int] | NDArray[np.integer[Any]]
_SubsetSelectionArg = Selection | str | _IntSequence
_FingerprintFrame = (
    tuple[NDArray[np.float64], NDArray[np.float64]]
    | tuple[NDArray[np.float64], NDArray[np.float64], list[str]]
)

# =============================================================================
# Topology & Selections
# =============================================================================

class Selection:
    """Subset selection of atoms from a Topology with direct property access.

    Provides MDAnalysis-style access to per-atom properties (names, residue
    membership, masses, partial charges, Born radii, and optional coordinates)
    along with set operations (``|``, ``&``, ``-``) and aggregate queries.
    """

    @property
    def indices(self) -> NDArray[np.int64]:
        """0-based atom indices in the parent Topology.

        Returns
        -------
        NDArray[np.int64]
            1D array of shape ``(n_atoms,)`` containing 0-based atom indices.
        """
        ...

    @property
    def atom_names(self) -> list[str]:
        """Atom names for each selected atom.

        Returns
        -------
        list[str]
            List of length ``n_atoms`` containing atom names.
        """
        ...

    @property
    def residue_names(self) -> list[str]:
        """Residue name for each selected atom.

        Returns
        -------
        list[str]
            List of length ``n_atoms`` containing residue names.
        """
        ...

    @property
    def residue_indices(self) -> NDArray[np.int64]:
        """0-based residue index for each selected atom.

        Returns
        -------
        NDArray[np.int64]
            1D array of shape ``(n_atoms,)`` containing 0-based residue indices.
        """
        ...

    @property
    def masses(self) -> NDArray[np.float64]:
        """Atomic masses for each selected atom in amu.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with atomic masses in amu.
        """
        ...

    @property
    def charges(self) -> NDArray[np.float64]:
        """Partial atomic charges in elementary charge units (``e``).

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with partial charges in ``e``.
        """
        ...

    @property
    def radii(self) -> NDArray[np.float64]:
        """Intrinsic Born radii in Å for each selected atom.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with radii in Å.
        """
        ...

    @property
    def positions(self) -> NDArray[np.float64] | None:
        """Cartesian coordinates in Å for each selected atom, if attached.

        Returns
        -------
        NDArray[np.float64] | None
            2D array of shape ``(n_atoms, 3)`` in Å, or ``None`` if no
            coordinates were provided when constructing or updating the
            selection.
        """
        ...

    @property
    def has_positions(self) -> bool:
        """Whether this selection currently has Cartesian positions attached.

        Returns
        -------
        bool
            ``True`` if ``positions`` is populated, ``False`` otherwise.
        """
        ...

    def set_positions(self, coordinates: NDArray[np.float64]) -> None:
        """Attach or update atom coordinates in Å from full-Topology positions.

        Parameters
        ----------
        coordinates : NDArray[np.float64]
            Full-Topology coordinate array of shape ``(n_topology_atoms, 3)``
            in Å.

        Raises
        ------
        ValueError
            If ``coordinates`` does not have shape ``(n_topology_atoms, 3)`` or
            is smaller than the largest atom index in the selection.
        """
        ...

    @property
    def unique_residue_names(self) -> list[str]:
        """Deduplicated residue names in the selection, ordered by residue index.

        Returns
        -------
        list[str]
            List of length ``n_residues`` containing unique residue names.
        """
        ...

    @property
    def unique_residue_indices(self) -> NDArray[np.int64]:
        """Sorted, deduplicated 0-based residue indices in the selection.

        Returns
        -------
        NDArray[np.int64]
            1D array of shape ``(n_residues,)`` with unique 0-based residue
            indices.
        """
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the selection.

        Returns
        -------
        int
            Selected atom count.
        """
        ...

    @property
    def n_residues(self) -> int:
        """Number of unique residues represented in the selection.

        Returns
        -------
        int
            Selected unique residue count.
        """
        ...

    def total_mass(self) -> float:
        """Return the summed atomic mass of all selected atoms in amu.

        Returns
        -------
        float
            Total mass in amu.
        """
        ...

    def total_charge(self) -> float:
        """Return the summed partial charge of all selected atoms in ``e``.

        Returns
        -------
        float
            Total partial charge in elementary charge units (``e``).
        """
        ...

    def __or__(self, other: Selection) -> Selection: ...
    def __and__(self, other: Selection) -> Selection: ...
    def __sub__(self, other: Selection) -> Selection: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

class BornRadiiSet:
    """Named Born radii set for continuum solvation (Generalized Born / Poisson-Boltzmann).

    Selects the intrinsic atomic radii (in Å) and GB screening factors assigned
    to a Topology, matching AMBER ``tleap`` (``set default PBradii``) and
    ParmEd (``changeRadii``).
    """

    Bondi: ClassVar[BornRadiiSet]
    """Standard Bondi radii (``bondi``)."""
    Mbondi: ClassVar[BornRadiiSet]
    """Modified Bondi radii (``mbondi``), AMBER ``tleap`` default."""
    Mbondi2: ClassVar[BornRadiiSet]
    """H(N)-modified Bondi radii (``mbondi2``), standard for GB-OBC (``igb=2``, ``igb=5``)."""
    Mbondi3: ClassVar[BornRadiiSet]
    """Arg-H and Asp/Glu/C-term O modified Bondi2 radii (``mbondi3``), standard for GB-Neck2 (``igb=8``)."""

    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __int__(self) -> int: ...

class AmberTopology:
    """In-memory Topology holding atoms, connectivity, and force-field terms.

    Represents a molecular system's Topology—atoms, residues, covalent bonds,
    angles, dihedrals, impropers, CMAP terms, nonbonded parameters, and
    exclusions—loaded from a Prmtop file, produced by ``SystemBuilder.parameterize``,
    or extracted via ``extract_subtopology``.

    Notes
    -----
    Python retains the historical class name ``AmberTopology`` for backwards
    compatibility. All parameters are exposed in AMBER units: partial charges
    in ``e``, Lennard-Jones ``sigma`` in Å, and ``epsilon`` in kcal/mol.
    """

    @property
    def n_atoms(self) -> int:
        """Total number of atoms in the Topology.

        Returns
        -------
        int
            Atom count.
        """
        ...

    @property
    def n_residues(self) -> int:
        """Total number of residues in the Topology.

        Returns
        -------
        int
            Residue count.
        """
        ...

    @property
    def atom_names(self) -> list[str]:
        """Atom names for every atom in the Topology.

        Returns
        -------
        list[str]
            List of length ``n_atoms``.
        """
        ...

    @property
    def residue_labels(self) -> list[str]:
        """Residue labels (names) for every residue in the Topology.

        Returns
        -------
        list[str]
            List of length ``n_residues``.
        """
        ...

    def charges(self) -> NDArray[np.float64]:
        """Return per-atom partial charges in elementary charge units (``e``).

        The AMBER ``18.2223`` Prmtop charge scaling factor has already been
        removed on load.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with partial charges in ``e``.
        """
        ...

    def sigmas(self) -> NDArray[np.float64]:
        """Return per-atom Lennard-Jones ``sigma`` parameters in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with ``sigma`` values in Å.
        """
        ...

    def epsilons(self) -> NDArray[np.float64]:
        """Return per-atom Lennard-Jones ``epsilon`` well depths in kcal/mol.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with ``epsilon`` values in
            kcal/mol.
        """
        ...

    def masses(self) -> NDArray[np.float64]:
        """Return per-atom atomic masses in amu.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with atomic masses in amu.
        """
        ...

    def radii(self) -> NDArray[np.float64]:
        """Return per-atom intrinsic Born radii in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with intrinsic Born radii in Å.
        """
        ...

    def screen(self) -> NDArray[np.float64]:
        """Return per-atom Generalized Born screening factors.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with dimensionless GB screening
            factors.
        """
        ...

    def with_born_radii(self, radius_set: BornRadiiSet) -> AmberTopology:
        """Return a new Topology with intrinsic Born radii and GB screening factors reassigned.

        Equivalent to ParmEd's ``changeRadii``. The original ``AmberTopology``
        is left unchanged.

        Parameters
        ----------
        radius_set : BornRadiiSet
            Target Born radii set (``Bondi``, ``Mbondi``, ``Mbondi2``, or
            ``Mbondi3``).

        Returns
        -------
        AmberTopology
            New Topology with updated ``RADII``, ``SCREEN``, and ``RADIUS_SET``
            metadata.
        """
        ...

    def repartition_hydrogen_masses(
        self,
        target_h_mass: float = 3.024,
        repartition_water: bool = False,
    ) -> AmberTopology:
        """Return a new Topology with Hydrogen mass repartitioning (HMR) applied.

        Transfers mass from each repartitioned hydrogen's bonded heavy atom so
        total molecular mass is conserved exactly (matching ParmEd's
        ``HMassRepartition``). The original ``AmberTopology`` is left unchanged.

        Parameters
        ----------
        target_h_mass : float, optional
            Target mass for repartitioned hydrogen atoms in amu. Defaults to
            ``3.024``.
        repartition_water : bool, optional
            Whether to repartition hydrogens belonging to water residues.
            Defaults to ``False``.

        Returns
        -------
        AmberTopology
            New Topology with repartitioned atomic masses in amu.

        Raises
        ------
        ValueError
            If ``target_h_mass`` is non-finite or non-positive, or if any
            bonded heavy atom would be left with a non-positive mass.
        """
        ...

    def write_prmtop(self, path: str) -> None:
        """Serialize this Topology directly to an AMBER7-format Prmtop file.

        Parameters
        ----------
        path : str
            Output Prmtop file path.

        Raises
        ------
        OSError
            If writing or serializing the Prmtop file fails.
        """
        ...

    def atom_residue_indices(self) -> NDArray[np.int64]:
        """Return the 0-based residue index for each atom in the Topology.

        Returns
        -------
        NDArray[np.int64]
            1D array of shape ``(n_atoms,)`` mapping each atom to its 0-based
            residue index.
        """
        ...

    def build_resmap(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Build flat CSR-style residue-to-atom lookup arrays for fingerprinting.

        Returns
        -------
        tuple[NDArray[np.int64], NDArray[np.int64]]
            Tuple ``(resmap_indices, resmap_offsets)`` where atoms belonging to
            residue ``r`` are ``resmap_indices[resmap_offsets[r]:resmap_offsets[r + 1]]``.
        """
        ...

    def residue_pointers(self) -> NDArray[np.int64]:
        """Return 0-based starting atom indices for each residue.

        Returns
        -------
        NDArray[np.int64]
            1D array of shape ``(n_residues,)`` with 0-based starting atom
            indices.
        """
        ...

    def build_selection(self, residue_indices: Sequence[int]) -> dict[str, Any]:
        """Build a residue-grouped atom selection dictionary for given residues.

        Parameters
        ----------
        residue_indices : Sequence[int]
            0-based residue indices to include.

        Returns
        -------
        dict[str, Any]
            Dictionary containing:

            - ``"atom_indices"`` (``NDArray[np.int64]``): 0-based atom indices.
            - ``"residue_offsets"`` (``NDArray[np.int64]``): CSR offsets per
              selected residue.
            - ``"residue_labels"`` (``list[str]``): Residue labels for each
              selected residue.

        Raises
        ------
        ValueError
            If any residue index is out of range.
        """
        ...

    def get_atom_indices(self, residue_indices: Sequence[int]) -> NDArray[np.int64]:
        """Return 0-based atom indices belonging to the specified residues.

        Parameters
        ----------
        residue_indices : Sequence[int]
            0-based residue indices.

        Returns
        -------
        NDArray[np.int64]
            1D array of 0-based atom indices belonging to ``residue_indices``.

        Raises
        ------
        ValueError
            If any residue index is out of range.
        """
        ...

    def select_atoms(
        self,
        expression: str,
        coordinates: NDArray[np.float64] | None = None,
    ) -> list[int]:
        """Evaluate a VMD-style Subset selection expression and return atom indices.

        Parameters
        ----------
        expression : str
            VMD-style selection expression (e.g., ``"protein and name CA"`` or
            ``"protein and within 5.0 of resname LIG"``). Distance cutoffs in
            ``within`` clauses are in Å.
        coordinates : NDArray[np.float64] | None, optional
            Atom coordinates of shape ``(n_atoms, 3)`` in Å. Required when
            ``expression`` uses distance-based keywords such as ``within``.

        Returns
        -------
        list[int]
            Sorted list of 0-based atom indices matching ``expression``.

        Raises
        ------
        ValueError
            If ``expression`` is invalid, requires coordinates that were not
            supplied, or ``coordinates`` has an invalid shape.
        """
        ...

    def select(
        self,
        expression: str,
        coordinates: NDArray[np.float64] | None = None,
    ) -> Selection:
        """Evaluate a VMD-style Subset selection expression and return a ``Selection``.

        Parameters
        ----------
        expression : str
            VMD-style selection expression (e.g.,
            ``"protein and within 5.0 of resname LIG"``). Distance cutoffs in
            ``within`` clauses are in Å.
        coordinates : NDArray[np.float64] | None, optional
            Atom coordinates of shape ``(n_atoms, 3)`` in Å. Attached to the
            returned ``Selection`` and required for distance-based clauses.

        Returns
        -------
        Selection
            Selection object holding matched atoms and their properties.

        Raises
        ------
        ValueError
            If ``expression`` is invalid, requires coordinates that were not
            supplied, or ``coordinates`` has an invalid shape.
        """
        ...

    def bonds(self) -> list[tuple[int, int]]:
        """Return all covalent bonds in the Topology as 0-based atom index pairs.

        Returns
        -------
        list[tuple[int, int]]
            List of ``(atom_i, atom_j)`` 0-based index tuples.
        """
        ...

    def get_bonds_for_residue(self, residue_idx: int) -> list[tuple[int, int]]:
        """Return covalent bonds involving atoms in a single residue.

        Parameters
        ----------
        residue_idx : int
            0-based residue index.

        Returns
        -------
        list[tuple[int, int]]
            List of ``(atom_i, atom_j)`` 0-based atom index pairs.

        Raises
        ------
        ValueError
            If ``residue_idx`` is out of range.
        """
        ...

    def get_bonds_for_residues(
        self,
        residue_indices: Sequence[int],
    ) -> list[tuple[int, int]]:
        """Return covalent bonds involving atoms in the specified residues.

        Parameters
        ----------
        residue_indices : Sequence[int]
            0-based residue indices.

        Returns
        -------
        list[tuple[int, int]]
            List of ``(atom_i, atom_j)`` 0-based atom index pairs.

        Raises
        ------
        ValueError
            If any residue index is out of range.
        """
        ...

def read_prmtop(path: str) -> AmberTopology:
    """Read an AMBER Prmtop file from disk into an in-memory Topology.

    Parameters
    ----------
    path : str
        Path to the AMBER Prmtop file.

    Returns
    -------
    AmberTopology
        Parsed Topology with partial charges scaled to elementary charge units
        (``e``), Lennard-Jones ``sigma`` in Å, and ``epsilon`` in kcal/mol.

    Raises
    ------
    OSError
        If the file cannot be read or parsed as a valid Prmtop.
    """
    ...

def read_inpcrd(path: str) -> tuple[NDArray[np.float64], list[float] | None]:
    """Read an AMBER Inpcrd coordinate file from disk.

    Parameters
    ----------
    path : str
        Path to the AMBER Inpcrd file (e.g., ``.inpcrd`` or ``.rst7``).

    Returns
    -------
    tuple[NDArray[np.float64], list[float] | None]
        Tuple ``(positions, box_dimensions)`` where ``positions`` has shape
        ``(n_atoms, 3)`` in Å, and ``box_dimensions`` is ``[lx, ly, lz]`` in Å
        (or ``None`` if no periodic box is present).

    Raises
    ------
    OSError
        If the file cannot be read or parsed as a valid Inpcrd.
    """
    ...

def extract_subtopology(
    topology: AmberTopology,
    atom_indices: Sequence[int],
) -> AmberTopology:
    """Extract a new Topology containing only the specified atoms.

    Preserves all bonded terms (bonds, angles, dihedrals, impropers, CMAP),
    nonbonded parameters, and exclusions internal to the selected atom subset.

    Parameters
    ----------
    topology : AmberTopology
        Source Topology.
    atom_indices : Sequence[int]
        0-based atom indices to retain in the sub-Topology.

    Returns
    -------
    AmberTopology
        New Topology restricted to ``atom_indices``.

    Raises
    ------
    ValueError
        If ``atom_indices`` is empty, contains duplicates, or has out-of-range
        indices.
    """
    ...

# =============================================================================
# Trajectory I/O, Unwrapping & Alignment
# =============================================================================

class DcdReader:
    """Streaming reader for binary CHARMM/NAMD/OpenMM DCD trajectory files.

    Returns Cartesian coordinates and unit-cell lengths in Å, and unit-cell
    angles in degrees.
    """

    def __init__(self, path: str) -> None:
        """Open a DCD trajectory file and parse its header.

        Parameters
        ----------
        path : str
            Path to the ``.dcd`` file.

        Raises
        ------
        OSError
            If the file cannot be opened or has a malformed DCD header.
        """
        ...

    @property
    def n_frames(self) -> int:
        """Total number of frames in the DCD trajectory.

        Returns
        -------
        int
            Frame count.
        """
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms per frame in the DCD trajectory.

        Returns
        -------
        int
            Atom count.
        """
        ...

    @property
    def has_unit_cell(self) -> bool:
        """Whether the DCD trajectory stores periodic unit-cell records.

        Returns
        -------
        bool
            ``True`` if unit-cell information is present per frame.
        """
        ...

    @property
    def current_frame(self) -> int:
        """0-based index of the next frame to be read.

        Returns
        -------
        int
            Current frame cursor position.
        """
        ...

    def seek(self, frame: int) -> None:
        """Seek the reader cursor to a 0-based frame index.

        Parameters
        ----------
        frame : int
            0-based target frame index.

        Raises
        ------
        OSError
            If seeking fails or ``frame`` is out of bounds.
        """
        ...

    def read_frame(self) -> tuple[NDArray[np.float64], list[float] | None] | None:
        """Read the next frame from the DCD trajectory.

        Returns
        -------
        tuple[NDArray[np.float64], list[float] | None] | None
            Tuple ``(positions, unit_cell)`` where ``positions`` has shape
            ``(n_atoms, 3)`` in Å and ``unit_cell`` is
            ``[a, b, c, alpha, beta, gamma]`` (lengths in Å, angles in degrees)
            or ``None`` if no unit cell is stored; returns ``None`` at EOF.

        Raises
        ------
        OSError
            If reading the frame fails.
        """
        ...

    def read_frame_at(
        self,
        frame_index: int,
    ) -> tuple[NDArray[np.float64], list[float] | None] | None:
        """Seek to ``frame_index`` and read that frame.

        Parameters
        ----------
        frame_index : int
            0-based frame index to read.

        Returns
        -------
        tuple[NDArray[np.float64], list[float] | None] | None
            Tuple ``(positions, unit_cell)`` in Å and degrees, or ``None`` at
            EOF.

        Raises
        ------
        OSError
            If seeking or reading fails.
        """
        ...

    def read_all(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Read all frames from the DCD trajectory into contiguous NumPy arrays.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64] | None]
            Tuple ``(positions, unit_cells)`` where ``positions`` has shape
            ``(n_frames, n_atoms, 3)`` in Å and ``unit_cells`` has shape
            ``(n_frames, 6)`` (lengths in Å, angles in degrees) or ``None`` if
            no unit cell is stored.

        Raises
        ------
        ValueError
            If the trajectory contains zero frames.
        OSError
            If reading any frame fails.
        """
        ...

class MdcrdReader:
    """Streaming reader for AMBER ASCII trajectory (``.mdcrd`` / ``.crd``) files.

    Returns Cartesian coordinates and periodic box lengths in Å. Supports
    iteration (``for frame in reader:``) yielding ``(n_atoms, 3)`` coordinate
    arrays.
    """

    def __init__(self, path: str, n_atoms: int, has_box: bool) -> None:
        """Open an AMBER ASCII trajectory file for streaming.

        Parameters
        ----------
        path : str
            Path to the ``.mdcrd`` or ``.crd`` file.
        n_atoms : int
            Number of atoms per frame (must match the corresponding Topology).
        has_box : bool
            Whether each frame is followed by a periodic box line.

        Raises
        ------
        OSError
            If the file cannot be opened.
        """
        ...

    @property
    def current_frame(self) -> int:
        """0-based index of the next frame to be read.

        Returns
        -------
        int
            Current frame cursor position.
        """
        ...

    def read_frame(self) -> NDArray[np.float64] | None:
        """Read the next frame's atomic coordinates in Å.

        Returns
        -------
        NDArray[np.float64] | None
            Coordinate array of shape ``(n_atoms, 3)`` in Å, or ``None`` at EOF.

        Raises
        ------
        OSError
            If reading or parsing the frame fails.
        """
        ...

    def read_frame_with_box(
        self,
    ) -> tuple[NDArray[np.float64], list[float] | None] | None:
        """Read the next frame along with optional periodic box lengths in Å.

        Returns
        -------
        tuple[NDArray[np.float64], list[float] | None] | None
            Tuple ``(positions, box_lengths)`` where ``positions`` has shape
            ``(n_atoms, 3)`` in Å and ``box_lengths`` is ``[a, b, c]`` in Å
            when ``has_box=True`` (or ``None`` otherwise); returns ``None`` at
            EOF.

        Raises
        ------
        OSError
            If reading or parsing the frame fails.
        """
        ...

    def __iter__(self) -> MdcrdReader: ...
    def __next__(self) -> NDArray[np.float64]: ...

def read_dcd_header(path: str) -> dict[str, Any]:
    """Read header metadata from a binary DCD trajectory file.

    Parameters
    ----------
    path : str
        Path to the ``.dcd`` file.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``n_frames``, ``n_atoms``, ``start_timestep``,
        ``timestep_interval``, ``timestep`` (in CHARMM AKMA time units as
        stored on disk), ``has_unit_cell``, ``is_charmm``, ``is_64bit``,
        ``is_big_endian``, ``titles``, ``first_frame_offset``, and
        ``frame_size``.

    Raises
    ------
    OSError
        If the file cannot be opened or is not a valid DCD file.
    """
    ...

def unwrap_system(
    trajectory: NDArray[np.float64] | NDArray[np.float32],
    box_dimensions: NDArray[np.float64] | NDArray[np.float32],
    fragment_indices: _IntSequence | None = None,
    topology: AmberTopology | None = None,
    inplace: bool = False,
) -> NDArray[np.float64] | NDArray[np.float32]:
    """Remove periodic boundary jumps from an in-memory trajectory.

    Optionally reconstructs broken covalent Fragments in frame 0 and unwraps
    multi-atom Fragments coherently across frames. Preserves the input
    floating-point dtype (``float32`` or ``float64``).

    Parameters
    ----------
    trajectory : NDArray[np.float64] | NDArray[np.float32]
        Coordinate array of shape ``(n_frames, n_atoms, 3)`` in Å.
    box_dimensions : NDArray[np.float64] | NDArray[np.float32]
        Orthorhombic box lengths of shape ``(n_frames, 3)`` in Å.
    fragment_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Per-atom Fragment ID array of shape ``(n_atoms,)``. Atoms sharing a
        Fragment ID are kept whole and unwrapped together.
    topology : AmberTopology | None, optional
        Topology whose covalent bonds are used to make Fragments whole in the
        initial frame and track molecular connectivity.
    inplace : bool, optional
        If ``True``, unwrap a writable C-contiguous ``float64`` ``trajectory``
        in place and return it without allocating a second trajectory buffer.
        Defaults to ``False``.

    Returns
    -------
    NDArray[np.float64] | NDArray[np.float32]
        Unwrapped trajectory of shape ``(n_frames, n_atoms, 3)`` in Å with the
        same dtype as ``trajectory``.

    Raises
    ------
    ValueError
        If array shapes are incompatible, ``fragment_indices`` is invalid, or
        ``inplace=True`` is passed with a non-contiguous, read-only, or
        non-``float64`` array.
    """
    ...

def unwrap_dcd(
    dcd_path: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    stride: int = 1,
    fragment_indices: _IntSequence | None = None,
    topology: AmberTopology | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Stream and unwrap a DCD trajectory to remove periodic boundary artifacts.

    Optionally reconstructs broken covalent Fragments in the initial frame and
    unwraps multi-atom Fragments coherently across frames.

    Parameters
    ----------
    dcd_path : str
        Path to the ``.dcd`` trajectory file.
    start_frame : int, optional
        0-based first frame index to include. Defaults to ``0``.
    end_frame : int | None, optional
        Exclusive 0-based ending frame index, or ``None`` to read to EOF.
    stride : int, optional
        Frame step stride (must be >= 1). Defaults to ``1``.
    fragment_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Per-atom Fragment ID array of shape ``(n_atoms,)``.
    topology : AmberTopology | None, optional
        Topology providing covalent connectivity for Fragment reconstruction.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Tuple ``(positions, box_lengths)`` with ``positions`` of shape
        ``(n_selected_frames, n_atoms, 3)`` in Å and ``box_lengths`` of shape
        ``(n_selected_frames, 3)`` in Å.

    Raises
    ------
    OSError
        If the DCD file cannot be opened or read.
    ValueError
        If frame range parameters, unit-cell data, or Fragment specifications
        are invalid.
    """
    ...

def kabsch_align(
    trajectory: NDArray[np.float64],
    reference: NDArray[np.float64],
    align_indices: NDArray[np.int64],
    inplace: bool = False,
) -> NDArray[np.float64]:
    """Superpose a trajectory onto a reference structure via Kabsch alignment.

    Minimizes the RMSD over ``align_indices`` for every frame and applies the
    resulting optimal rigid-body rotation and translation to all atoms.

    Parameters
    ----------
    trajectory : NDArray[np.float64]
        Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.
    reference : NDArray[np.float64]
        Reference coordinates of shape ``(n_atoms, 3)`` in Å.
    align_indices : NDArray[np.int64]
        1D array of 0-based atom indices used to compute the optimal alignment.
    inplace : bool, optional
        If ``True``, align a writable C-contiguous ``float64`` ``trajectory``
        in place and return it without allocating an output trajectory.
        Defaults to ``False``.

    Returns
    -------
    NDArray[np.float64]
        Aligned trajectory of shape ``(n_frames, n_atoms, 3)`` in Å.

    Raises
    ------
    ValueError
        If coordinate shapes are invalid or ``inplace=True`` is passed with a
        non-contiguous or read-only array.
    """
    ...

# =============================================================================
# Solvent-Accessible Surface Area (SASA)
# =============================================================================

def calculate_sasa(
    coordinates: NDArray[np.float64],
    radii: NDArray[np.float64],
    residue_indices: NDArray[np.int64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: Selection | _IntSequence | None = None,
    in_context: bool = False,
    context: Selection | _IntSequence | None = None,
) -> dict[str, Any]:
    """Compute per-atom, per-residue, and total SASA in Å² for a single frame.

    Uses the Shrake-Rupley algorithm with coordinates, atomic radii, and
    ``probe_radius`` in Å.

    Parameters
    ----------
    coordinates : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    radii : NDArray[np.float64]
        Per-atom van der Waals radii of shape ``(n_atoms,)`` in Å.
    residue_indices : NDArray[np.int64]
        0-based residue index for each atom, shape ``(n_atoms,)``.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of Fibonacci sphere test points per atom. Defaults to ``960``.
    selection : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection of target atoms whose SASA is evaluated.
    in_context : bool, optional
        If ``True``, occlude selected atoms by all non-selected atoms (or by
        ``context`` if provided). Defaults to ``False``.
    context : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding atom indices when evaluating ``selection`` in
        context.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:

        - ``"per_atom"`` (``NDArray[np.float64]``): Per-atom SASA in Å².
        - ``"per_residue"`` (``NDArray[np.float64]``): Dense per-residue SASA
          in Å².
        - ``"total"`` (``float``): Total SASA in Å².

    Raises
    ------
    ValueError
        If input dimensions, radii, or selection arguments are invalid.
    """
    ...

def calculate_sasa_trajectory(
    trajectory: NDArray[np.float64],
    radii: NDArray[np.float64],
    residue_indices: NDArray[np.int64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: Selection | _IntSequence | None = None,
    in_context: bool = False,
    context: Selection | _IntSequence | None = None,
) -> dict[str, Any]:
    """Compute Shrake-Rupley SASA in Å² across all frames of a trajectory.

    Parameters
    ----------
    trajectory : NDArray[np.float64]
        Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.
    radii : NDArray[np.float64]
        Per-atom van der Waals radii of shape ``(n_atoms,)`` in Å.
    residue_indices : NDArray[np.int64]
        0-based residue index for each atom, shape ``(n_atoms,)``.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of sphere test points per atom. Defaults to ``960``.
    selection : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection of target atoms.
    in_context : bool, optional
        If ``True``, occlude selected atoms by surrounding atoms. Defaults to
        ``False``.
    context : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding atom indices.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:

        - ``"per_atom"`` (``NDArray[np.float64]``): Flattened per-atom SASA in
          Å² across frames.
        - ``"per_residue"`` (``list[dict[int, float]]``): Per-frame mapping of
          0-based residue index to SASA in Å².
        - ``"total"`` (``NDArray[np.float64]``): Total SASA per frame in Å²,
          shape ``(n_frames,)``.

    Raises
    ------
    ValueError
        If input shapes or selection options are invalid.
    """
    ...

def calculate_residue_sasa(
    coordinates: NDArray[np.float64],
    radii: NDArray[np.float64],
    residue_indices: NDArray[np.int64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: Selection | _IntSequence | None = None,
    in_context: bool = False,
    context: Selection | _IntSequence | None = None,
) -> NDArray[np.float64]:
    """Compute dense per-residue SASA in Å² for a single coordinate frame.

    Parameters
    ----------
    coordinates : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    radii : NDArray[np.float64]
        Per-atom van der Waals radii of shape ``(n_atoms,)`` in Å.
    residue_indices : NDArray[np.int64]
        0-based residue index for each atom, shape ``(n_atoms,)``.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of sphere test points per atom. Defaults to ``960``.
    selection : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection of target atoms.
    in_context : bool, optional
        If ``True``, occlude selected atoms by surrounding atoms. Defaults to
        ``False``.
    context : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding atom indices.

    Returns
    -------
    NDArray[np.float64]
        1D array of dense per-residue SASA values in Å².

    Raises
    ------
    ValueError
        If input shapes or selection options are invalid.
    """
    ...

def calculate_total_sasa(
    coordinates: NDArray[np.float64],
    radii: NDArray[np.float64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: Selection | _IntSequence | None = None,
    in_context: bool = False,
    context: Selection | _IntSequence | None = None,
) -> float:
    """Compute total SASA in Å² for a single coordinate frame.

    Parameters
    ----------
    coordinates : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    radii : NDArray[np.float64]
        Per-atom van der Waals radii of shape ``(n_atoms,)`` in Å.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of sphere test points per atom. Defaults to ``960``.
    selection : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection of target atoms.
    in_context : bool, optional
        If ``True``, occlude selected atoms by surrounding atoms. Defaults to
        ``False``.
    context : Selection | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding atom indices.

    Returns
    -------
    float
        Total solvent-accessible surface area in Å².

    Raises
    ------
    ValueError
        If input shapes or selection options are invalid.
    """
    ...

def compute_sasa_from_topology(
    topology: AmberTopology,
    coordinates: NDArray[np.float64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
    in_context: bool = False,
    context: _SubsetSelectionArg | None = None,
) -> dict[str, Any]:
    """Compute SASA in Å² using Topology radii and residue mapping.

    Parameters
    ----------
    topology : AmberTopology
        Topology supplying atomic radii and residue assignments.
    coordinates : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of sphere test points per atom. Defaults to ``960``.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection (``Selection``, VMD expression, or 0-based atom
        indices). Mutually exclusive with ``residue_indices``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        0-based residue indices to evaluate. Mutually exclusive with
        ``selection``.
    in_context : bool, optional
        If ``True``, occlude the selected subset by the rest of the Topology
        (or by ``context``). Defaults to ``False``.
    context : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding Subset selection.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``"per_atom"`` (``NDArray[np.float64]``),
        ``"per_residue"`` (``NDArray[np.float64]``), and ``"total"`` (``float``)
        in Å².

    Raises
    ------
    ValueError
        If both ``selection`` and ``residue_indices`` are supplied, or if
        coordinates or selection expressions are invalid.
    """
    ...

def compute_sasa_trajectory_from_topology(
    topology: AmberTopology,
    trajectory: NDArray[np.float64],
    probe_radius: float = 1.4,
    n_sphere_points: int = 960,
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
    in_context: bool = False,
    context: _SubsetSelectionArg | None = None,
) -> dict[str, Any]:
    """Compute SASA in Å² across a trajectory using Topology radii and residues.

    Parameters
    ----------
    topology : AmberTopology
        Topology supplying atomic radii and residue assignments.
    trajectory : NDArray[np.float64]
        Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.
    probe_radius : float, optional
        Solvent probe radius in Å. Defaults to ``1.4``.
    n_sphere_points : int, optional
        Number of sphere test points per atom. Defaults to ``960``.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection (``Selection``, VMD expression, or 0-based atom
        indices). Mutually exclusive with ``residue_indices``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        0-based residue indices to evaluate. Mutually exclusive with
        ``selection``.
    in_context : bool, optional
        If ``True``, occlude the selected subset by the rest of the Topology
        (or by ``context``). Defaults to ``False``.
    context : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Explicit occluding Subset selection.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``"per_atom"`` (``NDArray[np.float64]``),
        ``"per_residue"`` (``list[dict[int, float]]``), and ``"total"``
        (``NDArray[np.float64]``) in Å².

    Raises
    ------
    ValueError
        If both ``selection`` and ``residue_indices`` are supplied, or if
        trajectory dimensions or selection expressions are invalid.
    """
    ...

def get_vdw_radius(element: str) -> float:
    """Return the Bondi van der Waals radius in Å for an element symbol.

    Parameters
    ----------
    element : str
        Chemical element symbol (case-insensitive, e.g., ``"C"``, ``"N"``,
        ``"Fe"``).

    Returns
    -------
    float
        Bondi van der Waals radius in Å.
    """
    ...

def get_radii_array(elements: Sequence[str]) -> NDArray[np.float64]:
    """Return Bondi van der Waals radii in Å for a sequence of element symbols.

    Parameters
    ----------
    elements : Sequence[str]
        Sequence of chemical element symbols (case-insensitive).

    Returns
    -------
    NDArray[np.float64]
        1D array of Bondi van der Waals radii in Å with length
        ``len(elements)``.
    """
    ...

# =============================================================================
# Interaction Fingerprints
# =============================================================================

class FingerprintMode:
    """Directionality mode for per-residue interaction fingerprints.

    Determines whether per-residue Lennard-Jones and electrostatic interaction
    energies are accumulated onto target residues or onto binder residues.
    """

    Target: ClassVar[FingerprintMode]
    """Accumulate per-residue interaction energies onto target residues."""
    Binder: ClassVar[FingerprintMode]
    """Accumulate per-residue interaction energies onto binder residues."""

    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __int__(self) -> int: ...

class FingerprintSession:
    """Stateful per-residue interaction-fingerprint calculator.

    Streams per-residue van der Waals (Lennard-Jones) and electrostatic
    interaction energies in kcal/mol over a DCD trajectory or evaluates
    individual in-memory coordinate frames in Å. Supports Python iteration
    (``for fp in session:``) when backed by a DCD file.
    """

    def __init__(
        self,
        topology: AmberTopology | _PathLike,
        dcd_path: str | None = None,
    ) -> None:
        """Create an interaction-fingerprint session from a Topology or Prmtop.

        Parameters
        ----------
        topology : AmberTopology | str | os.PathLike[str]
            In-memory ``AmberTopology`` or path to an AMBER Prmtop file.
        dcd_path : str | None, optional
            Optional path to a DCD trajectory file for streaming frame-by-frame
            evaluation.

        Raises
        ------
        OSError
            If reading the Prmtop or DCD file fails.
        ValueError
            If ``topology`` is neither an ``AmberTopology`` nor a valid path,
            or if the DCD atom count does not match the Topology.
        """
        ...

    def set_target_residues(self, residue_indices: _IntSequence) -> None:
        """Set target residues by 0-based residue indices.

        Parameters
        ----------
        residue_indices : Sequence[int] | NDArray[np.integer]
            0-based residue indices defining the target group.

        Raises
        ------
        ValueError
            If any residue index is negative or out of bounds.
        """
        ...

    def set_binder_residues(self, residue_indices: _IntSequence) -> None:
        """Set binder residues by 0-based residue indices.

        Parameters
        ----------
        residue_indices : Sequence[int] | NDArray[np.integer]
            0-based residue indices defining the binder group.

        Raises
        ------
        ValueError
            If any residue index is negative or out of bounds.
        """
        ...

    def set_target_selection(
        self,
        selection: _SubsetSelectionArg,
        coordinates: NDArray[np.float64] | None = None,
    ) -> None:
        """Set the target group from a Subset selection.

        Parameters
        ----------
        selection : Selection | str | Sequence[int] | NDArray[np.integer]
            ``Selection`` object, VMD expression string, or 0-based atom
            indices.
        coordinates : NDArray[np.float64] | None, optional
            Optional coordinates of shape ``(n_atoms, 3)`` in Å (required for
            distance-based VMD expressions such as ``within``).

        Raises
        ------
        ValueError
            If the selection expression or coordinates are invalid.
        """
        ...

    def set_binder_selection(
        self,
        selection: _SubsetSelectionArg,
        coordinates: NDArray[np.float64] | None = None,
    ) -> None:
        """Set the binder group from a Subset selection.

        Parameters
        ----------
        selection : Selection | str | Sequence[int] | NDArray[np.integer]
            ``Selection`` object, VMD expression string, or 0-based atom
            indices.
        coordinates : NDArray[np.float64] | None, optional
            Optional coordinates of shape ``(n_atoms, 3)`` in Å (required for
            distance-based VMD expressions such as ``within``).

        Raises
        ------
        ValueError
            If the selection expression or coordinates are invalid.
        """
        ...

    def set_fingerprint_mode(self, mode: FingerprintMode) -> None:
        """Select whether fingerprints report target or binder residues.

        Parameters
        ----------
        mode : FingerprintMode
            ``FingerprintMode.Target`` or ``FingerprintMode.Binder``.
        """
        ...

    @property
    def return_residue_names(self) -> bool:
        """Whether frame computations also return residue label strings.

        Returns
        -------
        bool
            ``True`` to return ``(vdw, elec, residue_labels)``; ``False`` to
            return ``(vdw, elec)``.
        """
        ...

    @return_residue_names.setter
    def return_residue_names(self, value: bool) -> None: ...

    def compute_frame(
        self,
        positions: NDArray[np.float64],
    ) -> _FingerprintFrame:
        """Compute per-residue ``(vdw, elec)`` interaction energies for one frame.

        Parameters
        ----------
        positions : NDArray[np.float64]
            Full-Topology atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]] | tuple[NDArray[np.float64], NDArray[np.float64], list[str]]
            ``(vdw, elec)`` arrays in kcal/mol of shape
            ``(n_fingerprint_residues,)``, or ``(vdw, elec, residue_labels)``
            when ``return_residue_names`` is ``True``.

        Raises
        ------
        ValueError
            If ``positions`` has an invalid shape or target/binder groups are
            not configured.
        """
        ...

    def compute_next_frame(self) -> _FingerprintFrame | None:
        """Read and evaluate the next frame from the attached DCD trajectory.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]] | tuple[NDArray[np.float64], NDArray[np.float64], list[str]] | None
            Per-residue interaction energies in kcal/mol (with optional residue
            labels), or ``None`` at EOF.

        Raises
        ------
        OSError
            If reading the DCD frame fails.
        ValueError
            If no DCD trajectory is attached or groups are not configured.
        """
        ...

    def seek(self, frame: int) -> None:
        """Seek the attached DCD trajectory to a 0-based frame index.

        Parameters
        ----------
        frame : int
            0-based target frame index.

        Raises
        ------
        OSError
            If seeking fails.
        ValueError
            If no DCD trajectory is attached.
        """
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the session Topology.

        Returns
        -------
        int
            Atom count.
        """
        ...

    @property
    def n_residues(self) -> int:
        """Number of residues in the session Topology.

        Returns
        -------
        int
            Residue count.
        """
        ...

    @property
    def n_frames(self) -> int:
        """Total number of frames in the attached DCD trajectory (0 if none).

        Returns
        -------
        int
            Frame count.
        """
        ...

    @property
    def current_frame(self) -> int:
        """Current 0-based frame index in the attached DCD trajectory.

        Returns
        -------
        int
            Current frame cursor position.
        """
        ...

    @property
    def residue_labels(self) -> list[str]:
        """Residue labels for the active fingerprint mode (target or binder).

        Returns
        -------
        list[str]
            List of residue labels of length ``n_fingerprint_residues``.
        """
        ...

    @property
    def n_fingerprint_residues(self) -> int:
        """Number of residues in the active fingerprint output vector.

        Returns
        -------
        int
            Output residue count.
        """
        ...

    @property
    def fingerprint_mode(self) -> FingerprintMode:
        """Active ``FingerprintMode`` (``Target`` or ``Binder``).

        Returns
        -------
        FingerprintMode
            Current mode.
        """
        ...

    @property
    def binder_residue_indices(self) -> list[int]:
        """0-based residue indices configured for the binder group.

        Returns
        -------
        list[int]
            Binder residue indices.
        """
        ...

    @property
    def target_residue_indices(self) -> list[int]:
        """0-based residue indices configured for the target group.

        Returns
        -------
        list[int]
            Target residue indices.
        """
        ...

    @property
    def binder_residue_labels(self) -> list[str]:
        """Residue labels for the binder group, independent of mode.

        Returns
        -------
        list[str]
            Binder residue labels.
        """
        ...

    @property
    def target_residue_labels(self) -> list[str]:
        """Residue labels for the target group, independent of mode.

        Returns
        -------
        list[str]
            Target residue labels.
        """
        ...

    def __iter__(self) -> FingerprintSession: ...
    def __next__(self) -> _FingerprintFrame: ...

def compute_fingerprints(
    positions: NDArray[np.float64],
    charges: NDArray[np.float64],
    sigmas: NDArray[np.float64],
    epsilons: NDArray[np.float64],
    resmap_indices: NDArray[np.int64],
    resmap_offsets: NDArray[np.int64],
    binder_indices: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-residue Lennard-Jones and electrostatic fingerprints in kcal/mol.

    Low-level array entry point for interaction fingerprinting. All inputs use
    AMBER units: ``positions`` and ``sigmas`` in Å, ``epsilons`` in kcal/mol,
    and ``charges`` in elementary charge units (``e``).

    Parameters
    ----------
    positions : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    charges : NDArray[np.float64]
        Contiguous 1D partial charge array of shape ``(n_atoms,)`` in ``e``.
    sigmas : NDArray[np.float64]
        Contiguous 1D Lennard-Jones ``sigma`` array of shape ``(n_atoms,)`` in
        Å.
    epsilons : NDArray[np.float64]
        Contiguous 1D Lennard-Jones ``epsilon`` array of shape ``(n_atoms,)``
        in kcal/mol.
    resmap_indices : NDArray[np.int64]
        Contiguous CSR atom index array produced by
        ``AmberTopology.build_resmap``.
    resmap_offsets : NDArray[np.int64]
        Contiguous CSR residue offset array produced by
        ``AmberTopology.build_resmap``.
    binder_indices : NDArray[np.int64]
        Contiguous 1D array of 0-based binder atom indices.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Tuple ``(vdw, elec)`` of 1D arrays containing per-residue Lennard-Jones
        and electrostatic interaction energies in kcal/mol.

    Raises
    ------
    ValueError
        If any 1D input array is non-contiguous, contains negative indices, or
        has mismatched dimensions.
    """
    ...

# =============================================================================
# MM-PBSA / MM-GBSA & Entropy
# =============================================================================

class GbModel:
    """Generalized Born implicit-solvent model variant.

    Selects the effective Born-radius parameterization used in MM-GBSA
    and implicit-solvent minimization calculations (``Hct`` = igb=1,
    ``ObcI`` = igb=2, ``ObcII`` = igb=5, ``GbNeck2`` = igb=8).
    """

    Hct: ClassVar[GbModel]
    """Hawkins–Cramer–Truhlar Generalized Born model (AMBER ``igb=1``)."""
    ObcI: ClassVar[GbModel]
    """Onufriev–Bashford–Case I Generalized Born model (AMBER ``igb=2``)."""
    ObcII: ClassVar[GbModel]
    """Onufriev–Bashford–Case II Generalized Born model (AMBER ``igb=5``)."""
    GbNeck2: ClassVar[GbModel]
    """GB-Neck2 Generalized Born model with neck correction (AMBER ``igb=8``)."""

    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __int__(self) -> int: ...

class GbParams:
    """Configuration parameters for Generalized Born polar solvation.

    All length parameters (``offset``, ``rgbmax``, ``cutoff``) are in Å,
    ``salt_concentration`` is in mol/L (M), and ``temperature`` is in K.
    """

    def __init__(
        self,
        model: GbModel | None = None,
        solute_dielectric: float | None = None,
        solvent_dielectric: float | None = None,
        salt_concentration: float | None = None,
        temperature: float | None = None,
        offset: float | None = None,
        rgbmax: float | None = None,
        cutoff: float | None = None,
    ) -> None:
        """Create a Generalized Born parameter configuration.

        Parameters
        ----------
        model : GbModel | None, optional
            Generalized Born model (``GbModel.Hct``, ``GbModel.ObcI``,
            ``GbModel.ObcII``, or ``GbModel.GbNeck2``). Defaults to ``GbModel.ObcI``.
        solute_dielectric : float | None, optional
            Interior solute dielectric constant. Defaults to ``1.0``.
        solvent_dielectric : float | None, optional
            Exterior solvent dielectric constant. Defaults to ``78.3``.
        salt_concentration : float | None, optional
            Monovalent salt concentration in mol/L (M) for Debye-Hückel
            screening. Defaults to ``0.15``.
        temperature : float | None, optional
            Temperature in K. Defaults to ``300.0``.
        offset : float | None, optional
            Intrinsic radius offset in Å subtracted before Born integration.
            Defaults to ``0.09`` (``0.195141`` for ``GbModel.GbNeck2``).
        rgbmax : float | None, optional
            Maximum distance cutoff in Å for Born-radius integration.
        cutoff : float | None, optional
            Pairwise electrostatic interaction cutoff in Å.
        """
        ...

    @property
    def model(self) -> GbModel:
        """Generalized Born model variant.

        Returns
        -------
        GbModel
            Active GB model.
        """
        ...

    @property
    def solute_dielectric(self) -> float:
        """Interior solute dielectric constant.

        Returns
        -------
        float
            Solute dielectric constant.
        """
        ...

    @property
    def solvent_dielectric(self) -> float:
        """Exterior solvent dielectric constant.

        Returns
        -------
        float
            Solvent dielectric constant.
        """
        ...

    @property
    def salt_concentration(self) -> float:
        """Monovalent salt concentration in mol/L (M).

        Returns
        -------
        float
            Salt concentration in M.
        """
        ...

    @property
    def temperature(self) -> float:
        """Temperature in K.

        Returns
        -------
        float
            Temperature in K.
        """
        ...

    @property
    def offset(self) -> float:
        """Intrinsic Born radius offset in Å.

        Returns
        -------
        float
            Offset in Å.
        """
        ...

    @property
    def rgbmax(self) -> float:
        """Maximum integration cutoff for effective Born radii in Å.

        Returns
        -------
        float
            ``rgbmax`` cutoff in Å.
        """
        ...

    @property
    def cutoff(self) -> float:
        """Pairwise interaction cutoff in Å.

        Returns
        -------
        float
            Cutoff in Å.
        """
        ...

class PbParams:
    """Configuration parameters for the finite-difference Poisson-Boltzmann solver.

    Lengths (``grid_spacing``, ``grid_buffer``, ``probe_radius``,
    ``ion_radius``) are in Å, ``salt_concentration`` is in mol/L (M), and
    ``temperature`` is in K.
    """

    def __init__(
        self,
        grid_spacing: float | None = None,
        grid_buffer: float | None = None,
        solute_dielectric: float | None = None,
        solvent_dielectric: float | None = None,
        salt_concentration: float | None = None,
        temperature: float | None = None,
        probe_radius: float | None = None,
        ion_radius: float | None = None,
        tolerance: float | None = None,
        max_iterations: int | None = None,
        fillratio: float | None = None,
        fscale: int | None = None,
    ) -> None:
        """Create a Poisson-Boltzmann solver parameter configuration.

        Parameters
        ----------
        grid_spacing : float | None, optional
            Finite-difference grid spacing in Å.
        grid_buffer : float | None, optional
            Minimum padding distance in Å between solute atoms and grid faces.
        solute_dielectric : float | None, optional
            Interior solute dielectric constant.
        solvent_dielectric : float | None, optional
            Exterior solvent dielectric constant.
        salt_concentration : float | None, optional
            Monovalent ionic strength in mol/L (M).
        temperature : float | None, optional
            Temperature in K.
        probe_radius : float | None, optional
            Solvent probe radius in Å for dielectric boundary construction.
        ion_radius : float | None, optional
            Stern ion-exclusion layer radius in Å.
        tolerance : float | None, optional
            Relative residual convergence tolerance for the linear solver.
        max_iterations : int | None, optional
            Maximum number of solver iterations.
        fillratio : float | None, optional
            Ratio of grid box span to solute span.
        fscale : int | None, optional
            Coarse-to-fine grid focusing ratio.
        """
        ...

    @property
    def grid_spacing(self) -> float:
        """Finite-difference grid spacing in Å.

        Returns
        -------
        float
            Grid spacing in Å.
        """
        ...

    @property
    def grid_buffer(self) -> float:
        """Minimum padding distance around the solute in Å.

        Returns
        -------
        float
            Grid buffer in Å.
        """
        ...

    @property
    def solute_dielectric(self) -> float:
        """Interior solute dielectric constant.

        Returns
        -------
        float
            Solute dielectric constant.
        """
        ...

    @property
    def solvent_dielectric(self) -> float:
        """Exterior solvent dielectric constant.

        Returns
        -------
        float
            Solvent dielectric constant.
        """
        ...

    @property
    def salt_concentration(self) -> float:
        """Monovalent ionic strength in mol/L (M).

        Returns
        -------
        float
            Salt concentration in M.
        """
        ...

    @property
    def temperature(self) -> float:
        """Temperature in K.

        Returns
        -------
        float
            Temperature in K.
        """
        ...

    @property
    def probe_radius(self) -> float:
        """Solvent probe radius in Å.

        Returns
        -------
        float
            Probe radius in Å.
        """
        ...

    @property
    def ion_radius(self) -> float:
        """Stern ion-exclusion radius in Å.

        Returns
        -------
        float
            Ion radius in Å.
        """
        ...

    @property
    def tolerance(self) -> float:
        """Linear-solver convergence tolerance.

        Returns
        -------
        float
            Relative convergence tolerance.
        """
        ...

    @property
    def max_iterations(self) -> int:
        """Maximum number of linear-solver iterations.

        Returns
        -------
        int
            Maximum iterations.
        """
        ...

    @property
    def fillratio(self) -> float:
        """Ratio of grid span to solute span.

        Returns
        -------
        float
            Fill ratio.
        """
        ...

    @property
    def fscale(self) -> int:
        """Coarse-to-fine grid focusing factor.

        Returns
        -------
        int
            Focusing scale factor.
        """
        ...

class NonpolarModel:
    """Non-polar solvation model selection (AMBER ``inp=1`` vs ``inp=2``)."""

    LinearSasa: ClassVar[NonpolarModel]
    """Linear SASA model (``inp=1``): ``ΔG_np = γ · SASA + β``."""

    CavityDispersion: ClassVar[NonpolarModel]
    """Cavity SASA + WCA attractive dispersion model (``inp=2``)."""

class SaParams:
    """Configuration parameters for non-polar solvation energy.

    Supports ``LinearSasa`` (``inp=1``: ``E_SA = surface_tension * SASA + offset``)
    and ``CavityDispersion`` (``inp=2``: cavity SASA + WCA attractive dispersion).
    ``surface_tension`` is in kcal/(mol·Å²), ``offset`` in kcal/mol, and
    ``probe_radius`` in Å.
    """

    def __init__(
        self,
        surface_tension: float | None = None,
        offset: float | None = None,
        probe_radius: float | None = None,
        n_sphere_points: int | None = None,
        nonpolar_model: NonpolarModel | None = None,
    ) -> None:
        """Create a non-polar solvation configuration.

        Parameters
        ----------
        surface_tension : float | None, optional
            Surface tension coefficient ``gamma`` in kcal/(mol·Å²).
        offset : float | None, optional
            Constant energy offset ``beta`` in kcal/mol.
        probe_radius : float | None, optional
            Solvent probe radius in Å.
        n_sphere_points : int | None, optional
            Number of Fibonacci sphere points per atom for SASA quadrature.
        nonpolar_model : NonpolarModel | None, optional
            Non-polar solvation model (``LinearSasa`` default, or ``CavityDispersion``).
        """
        ...

    @staticmethod
    def cavity_dispersion() -> SaParams:
        """Construct ``SaParams`` with AMBER ``inp=2`` cavity + dispersion defaults.

        Returns
        -------
        SaParams
            Configured with ``NonpolarModel.CavityDispersion``,
            ``surface_tension=0.0378``, and ``offset=-0.5692``.
        """
        ...

    @property
    def surface_tension(self) -> float:
        """Surface tension coefficient in kcal/(mol·Å²).

        Returns
        -------
        float
            Surface tension in kcal/(mol·Å²).
        """
        ...

    @property
    def offset(self) -> float:
        """Constant non-polar solvation offset in kcal/mol.

        Returns
        -------
        float
            Offset in kcal/mol.
        """
        ...

    @property
    def probe_radius(self) -> float:
        """Solvent probe radius in Å.

        Returns
        -------
        float
            Probe radius in Å.
        """
        ...

    @property
    def n_sphere_points(self) -> int:
        """Number of sphere quadrature points per atom.

        Returns
        -------
        int
            Sphere point count.
        """
        ...

    @property
    def nonpolar_model(self) -> NonpolarModel:
        """Non-polar solvation model (``LinearSasa`` or ``CavityDispersion``).

        Returns
        -------
        NonpolarModel
            Active non-polar model.
        """
        ...

class MmEnergy:
    """Molecular mechanics gas-phase energy breakdown in kcal/mol.

    Includes bonded terms (bond, angle, dihedral, CMAP) and nonbonded terms
    (Lennard-Jones, Coulombic, and 1-4 scaled interactions).
    """

    @property
    def bond(self) -> float:
        """Bond stretching energy in kcal/mol.

        Returns
        -------
        float
            Bond energy in kcal/mol.
        """
        ...

    @property
    def angle(self) -> float:
        """Angle bending energy in kcal/mol.

        Returns
        -------
        float
            Angle energy in kcal/mol.
        """
        ...

    @property
    def dihedral(self) -> float:
        """Proper and improper torsion energy in kcal/mol.

        Returns
        -------
        float
            Dihedral energy in kcal/mol.
        """
        ...

    @property
    def cmap(self) -> float:
        """Backbone CMAP torsion correction energy in kcal/mol.

        Returns
        -------
        float
            CMAP energy in kcal/mol.
        """
        ...

    @property
    def vdw(self) -> float:
        """Nonbonded van der Waals (Lennard-Jones) energy in kcal/mol.

        Returns
        -------
        float
            Van der Waals energy in kcal/mol.
        """
        ...

    @property
    def elec(self) -> float:
        """Nonbonded Coulombic electrostatic energy in kcal/mol.

        Returns
        -------
        float
            Electrostatic energy in kcal/mol.
        """
        ...

    @property
    def vdw_14(self) -> float:
        """Scaled 1-4 van der Waals interaction energy in kcal/mol.

        Returns
        -------
        float
            1-4 van der Waals energy in kcal/mol.
        """
        ...

    @property
    def elec_14(self) -> float:
        """Scaled 1-4 electrostatic interaction energy in kcal/mol.

        Returns
        -------
        float
            1-4 electrostatic energy in kcal/mol.
        """
        ...

    def total(self) -> float:
        """Return the summed molecular mechanics energy in kcal/mol.

        Returns
        -------
        float
            Total MM energy in kcal/mol.
        """
        ...

class GbEnergy:
    """Generalized Born polar solvation energy result.

    Exposes total polar solvation free energy in kcal/mol and effective Born
    radii in Å.
    """

    @property
    def total(self) -> float:
        """Total Generalized Born polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Polar solvation energy in kcal/mol.
        """
        ...

    def born_radii(self) -> NDArray[np.float64]:
        """Return per-atom effective Born radii in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with effective Born radii in Å.
        """
        ...

class PbEnergy:
    """Poisson-Boltzmann polar solvation energy result in kcal/mol."""

    @property
    def total(self) -> float:
        """Total Poisson-Boltzmann polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Polar solvation energy in kcal/mol.
        """
        ...

class SaEnergy:
    """Non-polar surface-area solvation energy result.

    Exposes total non-polar solvation energy in kcal/mol and SASA values in Å².
    """

    @property
    def total(self) -> float:
        """Total non-polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Non-polar solvation energy in kcal/mol.
        """
        ...

    @property
    def total_sasa(self) -> float:
        """Total solvent-accessible surface area in Å².

        Returns
        -------
        float
            Total SASA in Å².
        """
        ...

    @property
    def cavity(self) -> float:
        """Cavity energy (``gamma * SASA + offset``) in kcal/mol.

        Returns
        -------
        float
            Cavity energy in kcal/mol.
        """
        ...

    @property
    def dispersion(self) -> float:
        """WCA attractive dispersion energy in kcal/mol (``0.0`` for ``LinearSasa``).

        Returns
        -------
        float
            Dispersion energy in kcal/mol.
        """
        ...

    def per_atom_sasa(self) -> NDArray[np.float64]:
        """Return per-atom solvent-accessible surface areas in Å².

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with per-atom SASA in Å².
        """
        ...

    def per_atom_dispersion(self) -> NDArray[np.float64]:
        """Return per-atom WCA dispersion energies in kcal/mol.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_atoms,)`` with per-atom dispersion in kcal/mol.
        """
        ...

class FrameEnergy:
    """Single-frame MM-PBSA / MM-GBSA binding energy breakdown in kcal/mol.

    Stores complex, receptor, ligand, and binding difference
    (``complex - receptor - ligand``) terms in kcal/mol. ``*_gb`` properties
    are backwards-compatible aliases for ``*_polar``.
    """

    @property
    def delta_mm(self) -> float:
        """Binding gas-phase MM energy change in kcal/mol.

        Returns
        -------
        float
            ``ΔE_MM`` in kcal/mol.
        """
        ...

    @property
    def delta_polar(self) -> float:
        """Binding polar solvation energy change (GB or PB) in kcal/mol.

        Returns
        -------
        float
            ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def delta_gb(self) -> float:
        """Backwards-compatible alias for ``delta_polar`` in kcal/mol.

        Returns
        -------
        float
            ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def delta_sa(self) -> float:
        """Binding non-polar solvation energy change in kcal/mol.

        Returns
        -------
        float
            ``ΔG_SA`` in kcal/mol.
        """
        ...

    @property
    def delta_total(self) -> float:
        """Total binding free energy change for this frame in kcal/mol.

        Returns
        -------
        float
            ``ΔG_bind = ΔE_MM + ΔG_polar + ΔG_SA`` in kcal/mol.
        """
        ...

    @property
    def complex_mm(self) -> float:
        """Complex gas-phase MM energy in kcal/mol.

        Returns
        -------
        float
            Complex MM energy in kcal/mol.
        """
        ...

    @property
    def complex_polar(self) -> float:
        """Complex polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Complex polar solvation energy in kcal/mol.
        """
        ...

    @property
    def complex_gb(self) -> float:
        """Backwards-compatible alias for ``complex_polar`` in kcal/mol.

        Returns
        -------
        float
            Complex polar solvation energy in kcal/mol.
        """
        ...

    @property
    def complex_sa(self) -> float:
        """Complex non-polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Complex SA energy in kcal/mol.
        """
        ...

    @property
    def complex_total(self) -> float:
        """Complex total energy (``MM + polar + SA``) in kcal/mol.

        Returns
        -------
        float
            Complex total energy in kcal/mol.
        """
        ...

    @property
    def receptor_mm(self) -> float:
        """Receptor gas-phase MM energy in kcal/mol.

        Returns
        -------
        float
            Receptor MM energy in kcal/mol.
        """
        ...

    @property
    def receptor_polar(self) -> float:
        """Receptor polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Receptor polar solvation energy in kcal/mol.
        """
        ...

    @property
    def receptor_gb(self) -> float:
        """Backwards-compatible alias for ``receptor_polar`` in kcal/mol.

        Returns
        -------
        float
            Receptor polar solvation energy in kcal/mol.
        """
        ...

    @property
    def receptor_sa(self) -> float:
        """Receptor non-polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Receptor SA energy in kcal/mol.
        """
        ...

    @property
    def receptor_total(self) -> float:
        """Receptor total energy (``MM + polar + SA``) in kcal/mol.

        Returns
        -------
        float
            Receptor total energy in kcal/mol.
        """
        ...

    @property
    def ligand_mm(self) -> float:
        """Ligand gas-phase MM energy in kcal/mol.

        Returns
        -------
        float
            Ligand MM energy in kcal/mol.
        """
        ...

    @property
    def ligand_polar(self) -> float:
        """Ligand polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Ligand polar solvation energy in kcal/mol.
        """
        ...

    @property
    def ligand_gb(self) -> float:
        """Backwards-compatible alias for ``ligand_polar`` in kcal/mol.

        Returns
        -------
        float
            Ligand polar solvation energy in kcal/mol.
        """
        ...

    @property
    def ligand_sa(self) -> float:
        """Ligand non-polar solvation energy in kcal/mol.

        Returns
        -------
        float
            Ligand SA energy in kcal/mol.
        """
        ...

    @property
    def ligand_total(self) -> float:
        """Ligand total energy (``MM + polar + SA``) in kcal/mol.

        Returns
        -------
        float
            Ligand total energy in kcal/mol.
        """
        ...

class BindingResult:
    """Trajectory-averaged MM-PBSA / MM-GBSA binding free energy summary.

    All means, standard deviations, and standard errors of the mean are in
    kcal/mol. ``*_gb`` properties are backwards-compatible aliases for
    ``*_polar``.
    """

    @property
    def mean_delta_mm(self) -> float:
        """Mean binding gas-phase MM energy change in kcal/mol.

        Returns
        -------
        float
            Mean ``ΔE_MM`` in kcal/mol.
        """
        ...

    @property
    def mean_delta_polar(self) -> float:
        """Mean binding polar solvation energy change in kcal/mol.

        Returns
        -------
        float
            Mean ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def mean_delta_gb(self) -> float:
        """Backwards-compatible alias for ``mean_delta_polar`` in kcal/mol.

        Returns
        -------
        float
            Mean ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def mean_delta_sa(self) -> float:
        """Mean binding non-polar solvation energy change in kcal/mol.

        Returns
        -------
        float
            Mean ``ΔG_SA`` in kcal/mol.
        """
        ...

    @property
    def mean_delta_total(self) -> float:
        """Mean total binding free energy change in kcal/mol.

        Returns
        -------
        float
            Mean ``ΔG_bind`` in kcal/mol.
        """
        ...

    @property
    def std_delta_total(self) -> float:
        """Standard deviation of total binding energy across frames in kcal/mol.

        Returns
        -------
        float
            Standard deviation of ``ΔG_bind`` in kcal/mol.
        """
        ...

    @property
    def std_delta_mm(self) -> float:
        """Standard deviation of ``ΔE_MM`` across frames in kcal/mol.

        Returns
        -------
        float
            Standard deviation of ``ΔE_MM`` in kcal/mol.
        """
        ...

    @property
    def std_delta_polar(self) -> float:
        """Standard deviation of ``ΔG_polar`` across frames in kcal/mol.

        Returns
        -------
        float
            Standard deviation of ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def std_delta_gb(self) -> float:
        """Backwards-compatible alias for ``std_delta_polar`` in kcal/mol.

        Returns
        -------
        float
            Standard deviation of ``ΔG_polar`` in kcal/mol.
        """
        ...

    @property
    def std_delta_sa(self) -> float:
        """Standard deviation of ``ΔG_SA`` across frames in kcal/mol.

        Returns
        -------
        float
            Standard deviation of ``ΔG_SA`` in kcal/mol.
        """
        ...

    @property
    def sem_delta_total(self) -> float:
        """Standard error of the mean of ``ΔG_bind`` in kcal/mol.

        Returns
        -------
        float
            Standard error of the mean in kcal/mol.
        """
        ...

    @property
    def frames(self) -> list[FrameEnergy]:
        """Per-frame ``FrameEnergy`` records for all analyzed trajectory frames.

        Returns
        -------
        list[FrameEnergy]
            List of per-frame binding energy breakdowns.
        """
        ...

    def last_frame_coords(self) -> NDArray[np.float64]:
        """Return stripped complex coordinates of the last analyzed frame in Å.

        Returns
        -------
        NDArray[np.float64]
            2D array of shape ``(n_complex_atoms, 3)`` in Å.
        """
        ...

class SubsystemEnergy:
    """Single-frame energy terms (kcal/mol) for one subsystem."""

    @property
    def mm(self) -> float:
        """Gas-phase MM energy in kcal/mol."""
        ...
    @property
    def polar(self) -> float:
        """Polar solvation energy (GB or PB) in kcal/mol."""
        ...
    @property
    def sa(self) -> float:
        """Non-polar solvation energy in kcal/mol."""
        ...
    def total(self) -> float:
        """Total subsystem energy (``mm + polar + sa``) in kcal/mol."""
        ...

class SubsystemTrajectoryResult:
    """Per-subsystem trajectory summary for 3-trajectory MM-PBSA/GBSA (kcal/mol)."""

    @property
    def frames(self) -> list[SubsystemEnergy]:
        """Per-frame subsystem energies in kcal/mol."""
        ...
    @property
    def mean_mm(self) -> float:
        """Mean gas-phase MM energy in kcal/mol."""
        ...
    @property
    def mean_polar(self) -> float:
        """Mean polar solvation energy in kcal/mol."""
        ...
    @property
    def mean_sa(self) -> float:
        """Mean non-polar solvation energy in kcal/mol."""
        ...
    @property
    def mean_total(self) -> float:
        """Mean total energy in kcal/mol."""
        ...
    @property
    def std_mm(self) -> float:
        """Sample standard deviation of MM energy in kcal/mol."""
        ...
    @property
    def std_polar(self) -> float:
        """Sample standard deviation of polar solvation energy in kcal/mol."""
        ...
    @property
    def std_sa(self) -> float:
        """Sample standard deviation of non-polar solvation energy in kcal/mol."""
        ...
    @property
    def std_total(self) -> float:
        """Sample standard deviation of total energy in kcal/mol."""
        ...
    @property
    def sem_mm(self) -> float:
        """Standard error of the mean of MM energy in kcal/mol."""
        ...
    @property
    def sem_polar(self) -> float:
        """Standard error of the mean of polar solvation energy in kcal/mol."""
        ...
    @property
    def sem_sa(self) -> float:
        """Standard error of the mean of non-polar solvation energy in kcal/mol."""
        ...
    @property
    def sem_total(self) -> float:
        """Standard error of the mean of total energy in kcal/mol."""
        ...
    def last_frame_coords(self) -> NDArray[np.float64]:
        """Coordinates ``(n_atoms, 3)`` of the last evaluated frame in Å."""
        ...

class ThreeTrajectoryBindingResult:
    """Result of a 3-trajectory MM-PBSA/GBSA binding free energy calculation (kcal/mol)."""

    @property
    def complex(self) -> SubsystemTrajectoryResult:
        """Complex trajectory statistics in kcal/mol."""
        ...
    @property
    def receptor(self) -> SubsystemTrajectoryResult:
        """Receptor trajectory statistics in kcal/mol."""
        ...
    @property
    def ligand(self) -> SubsystemTrajectoryResult:
        """Ligand trajectory statistics in kcal/mol."""
        ...
    @property
    def mean_delta_mm(self) -> float:
        """Ensemble-mean ΔMM energy in kcal/mol."""
        ...
    @property
    def mean_delta_polar(self) -> float:
        """Ensemble-mean ΔPolar solvation energy in kcal/mol."""
        ...
    @property
    def mean_delta_sa(self) -> float:
        """Ensemble-mean ΔSA non-polar solvation energy in kcal/mol."""
        ...
    @property
    def mean_delta_total(self) -> float:
        """Ensemble-mean ΔG_bind total energy in kcal/mol."""
        ...
    @property
    def std_delta_mm(self) -> float:
        """Propagated standard deviation of ΔMM in kcal/mol."""
        ...
    @property
    def std_delta_polar(self) -> float:
        """Propagated standard deviation of ΔPolar in kcal/mol."""
        ...
    @property
    def std_delta_sa(self) -> float:
        """Propagated standard deviation of ΔSA in kcal/mol."""
        ...
    @property
    def std_delta_total(self) -> float:
        """Propagated standard deviation of ΔG_bind in kcal/mol."""
        ...
    @property
    def sem_delta_mm(self) -> float:
        """Propagated standard error of the mean of ΔMM in kcal/mol."""
        ...
    @property
    def sem_delta_polar(self) -> float:
        """Propagated standard error of the mean of ΔPolar in kcal/mol."""
        ...
    @property
    def sem_delta_sa(self) -> float:
        """Propagated standard error of the mean of ΔSA in kcal/mol."""
        ...
    @property
    def sem_delta_total(self) -> float:
        """Propagated standard error of the mean of ΔG_bind in kcal/mol."""
        ...

class AlanineScanResult:
    """Result of an in-memory alanine scanning calculation (kcal/mol)."""

    @property
    def residue_index(self) -> int:
        """0-based index of the mutated residue."""
        ...
    @property
    def original_residue(self) -> str:
        """Wild-type residue name (e.g. ``'GLU'``)."""
        ...
    @property
    def mutant_residue(self) -> str:
        """Mutant residue name (e.g. ``'ALA'``)."""
        ...
    @property
    def wild_type(self) -> BindingResult:
        """Wild-type binding energy result in kcal/mol."""
        ...
    @property
    def mutant(self) -> BindingResult:
        """Alanine mutant binding energy result in kcal/mol."""
        ...
    @property
    def delta_delta_mm(self) -> float:
        """ΔΔG_MM = ΔG_MM(mutant) - ΔG_MM(wild_type) in kcal/mol."""
        ...
    @property
    def delta_delta_polar(self) -> float:
        """ΔΔG_polar = ΔG_polar(mutant) - ΔG_polar(wild_type) in kcal/mol."""
        ...
    @property
    def delta_delta_sa(self) -> float:
        """ΔΔG_SA = ΔG_SA(mutant) - ΔG_SA(wild_type) in kcal/mol."""
        ...
    @property
    def delta_delta_total(self) -> float:
        """ΔΔG_total = ΔG_bind(mutant) - ΔG_bind(wild_type) in kcal/mol."""
        ...
    @property
    def std_delta_delta_total(self) -> float:
        """Sample standard deviation of per-frame ΔΔG_total in kcal/mol."""
        ...
    @property
    def sem_delta_delta_total(self) -> float:
        """Standard error of the mean of per-frame ΔΔG_total in kcal/mol."""
        ...

class ResidueContribution:
    """Per-residue binding free energy contribution in kcal/mol."""

    @property
    def residue_index(self) -> int:
        """0-based residue index in the Topology.

        Returns
        -------
        int
            0-based residue index.
        """
        ...

    @property
    def residue_label(self) -> str:
        """Residue name/label (e.g., ``"ALA"``, ``"LIG"``).

        Returns
        -------
        str
            Residue label.
        """
        ...

    @property
    def vdw(self) -> float:
        """Van der Waals contribution in kcal/mol.

        Returns
        -------
        float
            Van der Waals term in kcal/mol.
        """
        ...

    @property
    def elec(self) -> float:
        """Electrostatic contribution in kcal/mol.

        Returns
        -------
        float
            Electrostatic term in kcal/mol.
        """
        ...

    @property
    def polar(self) -> float:
        """Polar solvation contribution in kcal/mol.

        Returns
        -------
        float
            Polar solvation term in kcal/mol.
        """
        ...

    @property
    def gb(self) -> float:
        """Backwards-compatible alias for ``polar`` in kcal/mol.

        Returns
        -------
        float
            Polar solvation term in kcal/mol.
        """
        ...

    @property
    def sa(self) -> float:
        """Non-polar surface-area solvation contribution in kcal/mol.

        Returns
        -------
        float
            Non-polar solvation term in kcal/mol.
        """
        ...

    def total(self) -> float:
        """Return summed per-residue contribution in kcal/mol.

        Returns
        -------
        float
            Sum of ``vdw + elec + polar + sa`` in kcal/mol.
        """
        ...

class DecompositionResult:
    """Per-residue MM-GBSA binding energy decomposition in kcal/mol."""

    @property
    def receptor_residues(self) -> list[ResidueContribution]:
        """Per-residue energy contributions for receptor residues.

        Returns
        -------
        list[ResidueContribution]
            Receptor residue contributions in kcal/mol.
        """
        ...

    @property
    def ligand_residues(self) -> list[ResidueContribution]:
        """Per-residue energy contributions for ligand residues.

        Returns
        -------
        list[ResidueContribution]
            Ligand residue contributions in kcal/mol.
        """
        ...

class EntropyEstimate:
    """Configurational or interaction entropy estimate (``-TΔS`` in kcal/mol)."""

    @property
    def minus_tds(self) -> float:
        """Entropic contribution ``-TΔS`` to binding free energy in kcal/mol.

        Returns
        -------
        float
            ``-TΔS`` in kcal/mol.
        """
        ...

    @property
    def method(self) -> str:
        """Entropy estimator name (``"interaction_entropy"`` or ``"quasi_harmonic"``).

        Returns
        -------
        str
            Method identifier.
        """
        ...

def compute_mm_energy(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
) -> MmEnergy:
    """Compute molecular mechanics energy in kcal/mol for a Topology and frame.

    Parameters
    ----------
    topology : AmberTopology
        Topology containing force-field terms (bonds, angles, dihedrals,
        impropers, CMAP, nonbonded parameters, and exclusions).
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection (``Selection``, VMD expression, or 0-based
        atom indices). Mutually exclusive with ``residue_indices``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Optional 0-based residue indices. Mutually exclusive with
        ``selection``.

    Returns
    -------
    MmEnergy
        Energy breakdown in kcal/mol.

    Raises
    ------
    ValueError
        If both ``selection`` and ``residue_indices`` are supplied, or if
        coordinates or selection arguments are invalid.
    """
    ...

def compute_gb_energy(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    gb_params: GbParams | None = None,
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
) -> GbEnergy:
    """Compute Generalized Born polar solvation energy in kcal/mol.

    Parameters
    ----------
    topology : AmberTopology
        Topology providing charges, radii, and screening parameters.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    gb_params : GbParams | None, optional
        Generalized Born configuration. Uses defaults if ``None``.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection. Mutually exclusive with ``residue_indices``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Optional 0-based residue indices. Mutually exclusive with
        ``selection``.

    Returns
    -------
    GbEnergy
        Polar solvation energy in kcal/mol and effective Born radii in Å.

    Raises
    ------
    ValueError
        If arguments are conflicting or invalid.
    """
    ...

def compute_sa_energy(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    sa_params: SaParams | None = None,
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
) -> SaEnergy:
    """Compute non-polar surface-area solvation energy in kcal/mol.

    Parameters
    ----------
    topology : AmberTopology
        Topology providing atomic radii.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    sa_params : SaParams | None, optional
        Surface-area solvation parameters. Uses defaults if ``None``.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection. Mutually exclusive with ``residue_indices``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Optional 0-based residue indices. Mutually exclusive with
        ``selection``.

    Returns
    -------
    SaEnergy
        Non-polar solvation energy in kcal/mol and SASA in Å².

    Raises
    ------
    ValueError
        If arguments are conflicting or invalid.
    """
    ...

def compute_pb_energy(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    pb_params: PbParams | None = None,
    solute_residues: _IntSequence | None = None,
    selection: _SubsetSelectionArg | None = None,
    residue_indices: _IntSequence | None = None,
) -> PbEnergy:
    """Compute Poisson-Boltzmann polar solvation energy in kcal/mol.

    Parameters
    ----------
    topology : AmberTopology
        Topology providing partial charges and atomic radii.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    pb_params : PbParams | None, optional
        Poisson-Boltzmann solver configuration. Uses defaults if ``None``.
    solute_residues : Sequence[int] | NDArray[np.integer] | None, optional
        Backwards-compatible alias for ``residue_indices``. Mutually exclusive
        with ``residue_indices`` and ``selection``.
    selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Optional Subset selection. Mutually exclusive with ``residue_indices``
        and ``solute_residues``.
    residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
        Optional 0-based residue indices. Mutually exclusive with
        ``solute_residues`` and ``selection``.

    Returns
    -------
    PbEnergy
        Poisson-Boltzmann polar solvation energy in kcal/mol.

    Raises
    ------
    ValueError
        If conflicting selection arguments are provided or the solver fails.
    """
    ...

def compute_binding_energy(
    topology: AmberTopology | str,
    trajectory_path: str,
    receptor_residues: _SubsetSelectionArg | None = None,
    ligand_residues: _SubsetSelectionArg | None = None,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    trajectory_format: str | None = None,
    has_box: bool = False,
    stride: int = 1,
    start_frame: int = 0,
    end_frame: int | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
    allow_covalent_cuts: bool = False,
) -> BindingResult:
    """Compute trajectory-averaged MM-PBSA or MM-GBSA binding free energy in kcal/mol.

    Automatically strips non-selected solvent and ions from the complex. Uses
    Poisson-Boltzmann when ``pb_params`` is provided, and Generalized Born
    otherwise.

    Parameters
    ----------
    topology : AmberTopology | str
        In-memory ``AmberTopology`` or path to an AMBER Prmtop file.
    trajectory_path : str
        Path to a DCD or AMBER ASCII (``.mdcrd`` / ``.crd``) trajectory file.
    receptor_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based receptor residue indices (or a Subset selection). Mutually
        exclusive with ``receptor_selection``.
    ligand_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based ligand residue indices (or a Subset selection). Mutually
        exclusive with ``ligand_selection``.
    gb_params : GbParams | None, optional
        Generalized Born parameters (used when ``pb_params`` is ``None``).
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables MM-PBSA mode).
    sa_params : SaParams | None, optional
        Non-polar surface-area solvation parameters.
    trajectory_format : str | None, optional
        Explicit trajectory format (``"dcd"`` or ``"mdcrd"``); inferred from
        file extension if ``None``.
    has_box : bool, optional
        Whether an ASCII ``.mdcrd`` trajectory includes periodic box lines.
        Defaults to ``False``.
    stride : int, optional
        Frame stride (>= 1). Defaults to ``1``.
    start_frame : int, optional
        0-based starting frame index. Defaults to ``0``.
    end_frame : int | None, optional
        Exclusive 0-based ending frame index, or ``None`` for EOF.
    receptor_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the receptor. Mutually exclusive with
        ``receptor_residues``.
    ligand_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the ligand. Mutually exclusive with
        ``ligand_residues``.
    allow_covalent_cuts : bool, optional
        If ``True``, emit a warning instead of raising an error when receptor
        and ligand selections sever covalent bonds. Defaults to ``False``.

    Returns
    -------
    BindingResult
        Trajectory-averaged binding free energy summary and per-frame results
        in kcal/mol.

    Raises
    ------
    OSError
        If reading the Prmtop file fails.
    ValueError
        If receptor/ligand selections, trajectory format, or frame range are
        invalid.
    """
    ...

def compute_binding_energy_single_frame(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    receptor_residues: _SubsetSelectionArg | None = None,
    ligand_residues: _SubsetSelectionArg | None = None,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
    allow_covalent_cuts: bool = False,
) -> FrameEnergy:
    """Compute single-frame MM-PBSA or MM-GBSA binding free energy in kcal/mol.

    Parameters
    ----------
    topology : AmberTopology
        Topology of the system.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    receptor_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based receptor residue indices (or Subset selection). Mutually
        exclusive with ``receptor_selection``.
    ligand_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based ligand residue indices (or Subset selection). Mutually
        exclusive with ``ligand_selection``.
    gb_params : GbParams | None, optional
        Generalized Born parameters (used when ``pb_params`` is ``None``).
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables MM-PBSA mode).
    sa_params : SaParams | None, optional
        Non-polar surface-area solvation parameters.
    receptor_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the receptor.
    ligand_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the ligand.
    allow_covalent_cuts : bool, optional
        Allow selections that cut across covalent bonds (emitting a
        ``RuntimeWarning``). Defaults to ``False``.

    Returns
    -------
    FrameEnergy
        Single-frame binding energy breakdown in kcal/mol.

    Raises
    ------
    ValueError
        If selections or coordinates are invalid.
    """
    ...

def compute_binding_energy_three_trajectory(
    complex_topology: AmberTopology | str,
    complex_trajectory: str,
    receptor_topology: AmberTopology | str,
    receptor_trajectory: str,
    ligand_topology: AmberTopology | str,
    ligand_trajectory: str,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    trajectory_format: str | None = None,
    has_box: bool = False,
    stride: int = 1,
    start_frame: int = 0,
    end_frame: int | None = None,
    complex_selection: _SubsetSelectionArg | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
) -> ThreeTrajectoryBindingResult:
    """Compute 3-trajectory MM-PBSA or MM-GBSA binding free energy in kcal/mol.

    Evaluates independent complex, receptor, and ligand trajectories (supporting
    differing frame counts and non-canceling bonded MM terms) and propagates
    ensemble uncertainties in quadrature.

    Parameters
    ----------
    complex_topology : AmberTopology | str
        Complex ``AmberTopology`` or path to a Prmtop file.
    complex_trajectory : str
        Path to the complex trajectory (DCD or AMBER ASCII ``.mdcrd``).
    receptor_topology : AmberTopology | str
        Receptor ``AmberTopology`` or path to a Prmtop file.
    receptor_trajectory : str
        Path to the receptor trajectory.
    ligand_topology : AmberTopology | str
        Ligand ``AmberTopology`` or path to a Prmtop file.
    ligand_trajectory : str
        Path to the ligand trajectory.
    gb_params : GbParams | None, optional
        Generalized Born parameters (used when ``pb_params`` is ``None``).
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables MM-PBSA mode).
    sa_params : SaParams | None, optional
        Non-polar solvation parameters (``LinearSasa`` or ``CavityDispersion``).
    trajectory_format : str | None, optional
        Explicit trajectory format (``"dcd"`` or ``"mdcrd"``); inferred if ``None``.
    has_box : bool, optional
        Whether ASCII ``.mdcrd`` trajectories include periodic box lines.
    stride : int, optional
        Frame stride (>= 1). Defaults to ``1``.
    start_frame : int, optional
        0-based starting frame index. Defaults to ``0``.
    end_frame : int | None, optional
        Exclusive 0-based ending frame index, or ``None`` for EOF.
    complex_selection : _SubsetSelectionArg | None, optional
        Optional subset selection for the complex subsystem.
    receptor_selection : _SubsetSelectionArg | None, optional
        Optional subset selection for the receptor subsystem.
    ligand_selection : _SubsetSelectionArg | None, optional
        Optional subset selection for the ligand subsystem.

    Returns
    -------
    ThreeTrajectoryBindingResult
        Per-subsystem statistics and propagated ΔG_bind mean, std, and SEM in kcal/mol.
    """
    ...

def compute_alanine_scan(
    topology: AmberTopology | str,
    trajectory_path: str,
    target_residue: int | _SubsetSelectionArg,
    receptor_residues: _SubsetSelectionArg | None = None,
    ligand_residues: _SubsetSelectionArg | None = None,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    trajectory_format: str | None = None,
    has_box: bool = False,
    stride: int = 1,
    start_frame: int = 0,
    end_frame: int | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
    allow_covalent_cuts: bool = False,
    mutant_topology: AmberTopology | str | None = None,
) -> AlanineScanResult:
    """Run in-memory alanine scanning over a trajectory file (kcal/mol).

    Parameters
    ----------
    topology : AmberTopology | str
        Wild-type complex ``AmberTopology`` or path to a Prmtop file.
    trajectory_path : str
        Path to the complex trajectory (DCD or AMBER ASCII ``.mdcrd``).
    target_residue : int | _SubsetSelectionArg
        0-based residue index or single-residue Subset selection to mutate to alanine.
    receptor_residues : _SubsetSelectionArg | None, optional
        Receptor residue indices (mutually exclusive with ``receptor_selection``).
    ligand_residues : _SubsetSelectionArg | None, optional
        Ligand residue indices (mutually exclusive with ``ligand_selection``).
    gb_params : GbParams | None, optional
        Generalized Born parameters (used when ``pb_params`` is ``None``).
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables MM-PBSA mode).
    sa_params : SaParams | None, optional
        Non-polar solvation parameters.
    trajectory_format : str | None, optional
        Explicit trajectory format (``"dcd"`` or ``"mdcrd"``); inferred if ``None``.
    has_box : bool, optional
        Whether ASCII ``.mdcrd`` trajectories include periodic box lines.
    stride : int, optional
        Frame stride (>= 1). Defaults to ``1``.
    start_frame : int, optional
        0-based starting frame index. Defaults to ``0``.
    end_frame : int | None, optional
        Exclusive 0-based ending frame index, or ``None`` for EOF.
    receptor_selection : _SubsetSelectionArg | None, optional
        Receptor Subset selection.
    ligand_selection : _SubsetSelectionArg | None, optional
        Ligand Subset selection.
    allow_covalent_cuts : bool, optional
        Allow covalent cuts between receptor and ligand. Defaults to ``False``.
    mutant_topology : AmberTopology | str | None, optional
        Optional explicit mutant complex Topology override for custom force fields.

    Returns
    -------
    AlanineScanResult
        Wild-type, mutant, and ΔΔG binding free energy results in kcal/mol.
    """
    ...

def compute_alanine_scan_single_frame(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    target_residue: int | _SubsetSelectionArg,
    receptor_residues: _SubsetSelectionArg | None = None,
    ligand_residues: _SubsetSelectionArg | None = None,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
    allow_covalent_cuts: bool = False,
    mutant_topology: AmberTopology | str | None = None,
) -> AlanineScanResult:
    """Run in-memory alanine scanning on a single coordinate frame (Å, kcal/mol).

    Parameters
    ----------
    topology : AmberTopology
        Wild-type complex ``AmberTopology``.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    target_residue : int | _SubsetSelectionArg
        0-based residue index or single-residue Subset selection to mutate to alanine.
    receptor_residues : _SubsetSelectionArg | None, optional
        Receptor residue indices (mutually exclusive with ``receptor_selection``).
    ligand_residues : _SubsetSelectionArg | None, optional
        Ligand residue indices (mutually exclusive with ``ligand_selection``).
    gb_params : GbParams | None, optional
        Generalized Born parameters (used when ``pb_params`` is ``None``).
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables MM-PBSA mode).
    sa_params : SaParams | None, optional
        Non-polar solvation parameters.
    receptor_selection : _SubsetSelectionArg | None, optional
        Receptor Subset selection.
    ligand_selection : _SubsetSelectionArg | None, optional
        Ligand Subset selection.
    allow_covalent_cuts : bool, optional
        Allow covalent cuts between receptor and ligand. Defaults to ``False``.
    mutant_topology : AmberTopology | str | None, optional
        Optional explicit mutant complex Topology override for custom force fields.

    Returns
    -------
    AlanineScanResult
        Wild-type, mutant, and ΔΔG binding free energy results in kcal/mol.
    """
    ...

def decompose_binding_energy(
    topology: AmberTopology,
    coords: NDArray[np.float64],
    receptor_residues: _SubsetSelectionArg | None = None,
    ligand_residues: _SubsetSelectionArg | None = None,
    gb_params: GbParams | None = None,
    pb_params: PbParams | None = None,
    sa_params: SaParams | None = None,
    receptor_selection: _SubsetSelectionArg | None = None,
    ligand_selection: _SubsetSelectionArg | None = None,
    allow_covalent_cuts: bool = False,
) -> DecompositionResult:
    """Decompose single-frame MM-GBSA or MM-PBSA binding free energy per residue in kcal/mol.

    Parameters
    ----------
    topology : AmberTopology
        Topology of the system.
    coords : NDArray[np.float64]
        Atomic coordinates of shape ``(n_atoms, 3)`` in Å.
    receptor_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based receptor residue indices (or Subset selection).
    ligand_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        0-based ligand residue indices (or Subset selection).
    gb_params : GbParams | None, optional
        Generalized Born parameters. Uses defaults if ``None`` and ``pb_params`` is ``None``.
    pb_params : PbParams | None, optional
        Poisson-Boltzmann parameters (enables PB per-residue decomposition).
    sa_params : SaParams | None, optional
        Non-polar surface-area parameters. Uses defaults if ``None``.
    receptor_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the receptor.
    ligand_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
        Subset selection for the ligand.
    allow_covalent_cuts : bool, optional
        Allow selections that cut across covalent bonds. Defaults to ``False``.

    Returns
    -------
    DecompositionResult
        Per-residue receptor and ligand energy contributions in kcal/mol.

    Raises
    ------
    ValueError
        If selections or coordinates are invalid.
    """
    ...

def interaction_entropy(
    frames: Sequence[FrameEnergy],
    temperature: float = 298.15,
) -> EntropyEstimate | None:
    """Estimate ``-TΔS`` in kcal/mol via interaction entropy from frame energies.

    Parameters
    ----------
    frames : Sequence[FrameEnergy]
        Sequence of per-frame binding energy samples (e.g.,
        ``BindingResult.frames``).
    temperature : float, optional
        Simulation temperature in K. Defaults to ``298.15``.

    Returns
    -------
    EntropyEstimate | None
        Entropy estimate with ``minus_tds`` in kcal/mol, or ``None`` if fewer
        than two frames are supplied or the estimate is undefined.
    """
    ...

def quasi_harmonic_entropy(
    trajectory_3d: NDArray[np.float64],
    masses: NDArray[np.float64],
    temperature: float = 298.15,
) -> EntropyEstimate | None:
    """Estimate ``-TΔS`` in kcal/mol via Schlitter/Andricioaei-Karplus analysis.

    Parameters
    ----------
    trajectory_3d : NDArray[np.float64]
        Aligned trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in
        Å.
    masses : NDArray[np.float64]
        Per-atom masses of shape ``(n_atoms,)`` in amu.
    temperature : float, optional
        Temperature in K. Defaults to ``298.15``.

    Returns
    -------
    EntropyEstimate | None
        Quasi-harmonic entropy estimate with ``minus_tds`` in kcal/mol, or
        ``None`` if insufficient frames or invalid inputs are given.
    """
    ...

# =============================================================================
# System Building & Ligand Parameterization
# =============================================================================

class System:
    """In-memory molecular system prepared for parameterization or export.

    Holds atoms, covalent bonds, residues, coordinates in Å, and optional
    periodic box metadata. Created by ``SystemBuilder.load_pdb``,
    ``load_mol2``, ``load_mmcif``, ``load_ligand``, or ``combine``.
    """

    @property
    def n_atoms(self) -> int:
        """Total number of atoms in the system.

        Returns
        -------
        int
            Atom count.
        """
        ...

    @property
    def n_residues(self) -> int:
        """Total number of residues in the system.

        Returns
        -------
        int
            Residue count.
        """
        ...

    @property
    def total_charge(self) -> float:
        """Net partial charge of the system in elementary charge units (``e``).

        Returns
        -------
        float
            Total charge in ``e``.
        """
        ...

    @property
    def box_dimensions(self) -> list[float] | None:
        """Periodic box lengths ``[lx, ly, lz]`` in Å, or ``None`` in vacuum.

        Returns
        -------
        list[float] | None
            Three-element box lengths in Å, or ``None``.
        """
        ...

    @property
    def box_angles(self) -> list[float] | None:
        """Periodic box angles ``[alpha, beta, gamma]`` in degrees, or ``None``.

        Returns
        -------
        list[float] | None
            Three-element box angles in degrees, or ``None``.
        """
        ...

    @property
    def positions(self) -> NDArray[np.float64]:
        """Atomic Cartesian coordinates in Å.

        Returns
        -------
        NDArray[np.float64]
            2D array of shape ``(n_atoms, 3)`` in Å.
        """
        ...

    def add_bond(self, atom1: int, atom2: int) -> None:
        """Add an explicit covalent bond between two 0-based global atom indices.

        Parameters
        ----------
        atom1 : int
            0-based index of the first atom.
        atom2 : int
            0-based index of the second atom.

        Raises
        ------
        ValueError
            If either atom index is out of range or ``atom1 == atom2``.
        """
        ...

    def add_bond_by_name(
        self,
        res1: int,
        atom1: str,
        res2: int,
        atom2: str,
    ) -> None:
        """Add an explicit covalent bond by 0-based residue index and atom name.

        Parameters
        ----------
        res1 : int
            0-based index of the first residue.
        atom1 : str
            Atom name within ``res1``.
        res2 : int
            0-based index of the second residue.
        atom2 : str
            Atom name within ``res2``.

        Raises
        ------
        ValueError
            If either residue index is out of range, either atom name is missing,
            or both endpoints resolve to the same atom.
        """
        ...

    def __repr__(self) -> str: ...

class ResidueTemplate:
    """In-memory AMBER residue template (``.lib`` / ``.off``).

    Produced by :func:`prepare_residue` and accepted by
    :meth:`SystemBuilder.register_residue_template` or :func:`write_lib`.
    """

    @property
    def name(self) -> str:
        """Residue template name (e.g. ``"COV"``, ``"MSE"``)."""
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the template."""
        ...

    @property
    def atom_names(self) -> list[str]:
        """Atom names in template order."""
        ...

    @property
    def atom_types(self) -> list[str]:
        """Force-field atom types in template order."""
        ...

    @property
    def charges(self) -> NDArray[np.float64]:
        """Partial charges in elementary charge units (``e``)."""
        ...

    @property
    def head_atom(self) -> int | None:
        """0-based index of the polymer head attachment atom, if any."""
        ...

    @property
    def tail_atom(self) -> int | None:
        """0-based index of the polymer tail attachment atom, if any."""
        ...

    def to_lib_string(self) -> str:
        """Format this residue template in AMBER ``.lib`` / ``.off`` text format."""
        ...

    def write_lib(self, path: str) -> None:
        """Write this residue template to an AMBER ``.lib`` / ``.off`` file on disk.

        Parameters
        ----------
        path : str
            Output ``.lib`` or ``.off`` file path.

        Raises
        ------
        OSError
            If writing the file fails.
        """
        ...

    def __repr__(self) -> str: ...

class SystemBuilder:
    """Programmatic molecular system builder (Rust replacement for AMBER tleap).

    Assembles a merged Parameter set (base force fields plus any Frcmod
    overlays), loads protein/lipid/ligand structures, solvates and neutralizes
    or adds salt, and outputs either an in-memory Topology (``AmberTopology``)
    or AMBER Prmtop, Inpcrd, and PDB files on disk.
    """

    def __init__(self) -> None:
        """Initialize an empty ``SystemBuilder`` with no loaded Parameter set."""
        ...

    def load_protein_ff19sb(self) -> None:
        """Load the embedded ff19SB protein Parameter set (including CMAP grids).

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_protein_ff14sb(self) -> None:
        """Load the embedded ff14SB protein Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_phosaa19sb(self) -> None:
        """Load embedded phosphorylated amino acid parameters (``phosaa19SB``).

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_dna_ol15(self) -> None:
        """Load the embedded DNA.OL15 nucleic acid Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_dna_ol21(self) -> None:
        """Load the embedded DNA.OL21 nucleic acid Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_rna_ol3(self) -> None:
        """Load the embedded RNA.OL3 nucleic acid Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_rna_shaw(self) -> None:
        """Load the embedded RNA.Shaw nucleic acid Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_lipid21(self) -> None:
        """Load the embedded Lipid21 lipid Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_gaff2(self) -> None:
        """Load the embedded GAFF2 general organic force-field Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_water_opc(self) -> None:
        """Load the embedded OPC 4-point water model and monovalent ion Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    def load_water_tip3p(self) -> None:
        """Load the embedded TIP3P 3-point water model and Joung–Cheatham / Li–Merz ion Parameter set.

        Raises
        ------
        ValueError
            If loading the embedded Parameter set fails.
        """
        ...

    @property
    def water_model(self) -> str | None:
        """Active water model name (``"opc"``, ``"tip3p"``, or ``None``)."""
        ...

    def load_custom_lib(self, path: str) -> None:
        """Load a custom AMBER ``.lib`` or ``.off`` residue template library.

        Parameters
        ----------
        path : str
            Path to the ``.lib`` or ``.off`` file.

        Raises
        ------
        OSError
            If reading or parsing the residue library fails.
        """
        ...

    def register_residue_template(self, template: ResidueTemplate) -> None:
        """Register an in-memory :class:`ResidueTemplate` directly on this builder.

        Parameters
        ----------
        template : ResidueTemplate
            Residue template to register (replaces any existing template with the
            same residue name).
        """
        ...

    def load_custom_frcmod(self, path: str) -> None:
        """Load a custom Frcmod file overriding matching Parameter set entries.

        Parameters
        ----------
        path : str
            Path to the ``.frcmod`` file.

        Raises
        ------
        OSError
            If reading or parsing the Frcmod file fails.
        """
        ...

    @property
    def auto_detect_disulfides(self) -> bool:
        """Whether automatic disulfide detection (``SSBOND`` / ``SG``–``SG`` < 2.5 Å) is enabled.

        Returns
        -------
        bool
            ``True`` when automatic disulfide detection is enabled (default).
        """
        ...

    def set_auto_detect_disulfides(self, enabled: bool) -> None:
        """Enable or disable automatic disulfide detection on ``load_pdb`` / ``load_mmcif``.

        Parameters
        ----------
        enabled : bool
            When ``True``, ``SSBOND`` records and ``SG``–``SG`` pairs closer
            than 2.5 Å rename ``CYS`` to ``CYX``, drop ``HG``, and add the
            ``SG``–``SG`` covalent bond.
        """
        ...

    def load_pdb(
        self,
        path: str,
        residue_renamer: Callable[[str, int, str], str | None] | None = None,
    ) -> System:
        """Load a PDB structure file into a ``System`` using loaded templates.

        Reconstructs missing hydrogens, terminal atoms (``OXT``, ``H1``–``H3``),
        and missing sidechain heavy atoms from loaded Residue templates,
        normalizes standard PDB atom-name aliases, and automatically detects
        disulfide bridges unless disabled via ``set_auto_detect_disulfides``.

        Parameters
        ----------
        path : str
            Path to the ``.pdb`` file.
        residue_renamer : Callable[[str, int, str], str | None] | None, optional
            Optional callback ``(chain_id, res_seq, res_name) -> new_name | None``
            applied before disulfide detection and template matching.

        Returns
        -------
        System
            Loaded molecular system with coordinates in Å.

        Raises
        ------
        OSError
            If reading or building the PDB structure fails.
        TypeError
            If ``residue_renamer`` is provided and is not callable.
        """
        ...

    def load_mol2(self, path: str) -> System:
        """Load a pre-parameterized Tripos ``.mol2`` file into a ``System``.

        Parameters
        ----------
        path : str
            Path to the ``.mol2`` file (e.g., produced by ``parameterize_ligand``).

        Returns
        -------
        System
            Loaded molecular system with coordinates in Å and charges in ``e``.

        Raises
        ------
        OSError
            If reading or parsing the ``.mol2`` file fails.
        """
        ...

    def load_mmcif(
        self,
        path: str,
        residue_renamer: Callable[[str, int, str], str | None] | None = None,
    ) -> System:
        """Load an mmCIF structure file into a ``System`` using loaded templates.

        Parameters
        ----------
        path : str
            Path to the ``.cif`` / ``.mmcif`` file.
        residue_renamer : Callable[[str, int, str], str | None] | None, optional
            Optional callback ``(chain_id, res_seq, res_name) -> new_name | None``
            applied before disulfide detection and template matching.

        Returns
        -------
        System
            Loaded molecular system with coordinates in Å.

        Raises
        ------
        OSError
            If reading or building the mmCIF structure fails.
        TypeError
            If ``residue_renamer`` is provided and is not callable.
        """
        ...

    def load_ligand(
        self,
        path: str,
        net_charge: int = 0,
        charge_method: str | None = "am1bcc",
        optimize_geometry: bool = True,
        auto_fallback: bool = True,
        allow_attn: bool = False,
    ) -> System:
        """Load a small-molecule ligand (SDF/MOL/mol2) and parameterize with GAFF2.

        Runs the internal antechamber pipeline to perceive bond orders,
        aromaticity, GAFF2 atom types, and partial charges in ``e``. By default,
        optimizes ligand geometry with AM1 before computing AM1-BCC charges
        (preserving input coordinates) and applies Empirical parameter fallback
        (``parmchk2``) into this builder's ``ParameterSet``.

        Parameters
        ----------
        path : str
            Path to the input ``.sdf``, ``.mol``, or ``.mol2`` file.
        net_charge : int, optional
            Formal net charge of the ligand in elementary charge units (``e``).
            Defaults to ``0``.
        charge_method : str | None, optional
            Partial charge method: ``"am1bcc"`` (default) or ``"gasteiger"``.
            Passing ``None`` uses ``"am1bcc"``.
        optimize_geometry : bool, optional
            Optimize ligand geometry with AM1 before computing AM1-BCC charges
            (default ``True``). Set to ``False`` for fast single-point charges.
        auto_fallback : bool, optional
            Automatically apply Empirical parameter fallback (``parmchk2``) for
            missing GAFF2 bonded parameters (default ``True``).
        allow_attn : bool, optional
            Allow unresolved ``ATTN, need revision`` terms when ``auto_fallback``
            is enabled instead of failing fast (default ``False``).

        Returns
        -------
        System
            Parameterized ligand ``System`` ready for ``combine`` or
            ``parameterize``.

        Raises
        ------
        ValueError
            If ``charge_method`` is unknown, ligand parameterization fails, or
            an unresolved ``ATTN`` term is encountered with ``allow_attn=False``.
        """
        ...

    def add_bond(self, system: System, atom1: int, atom2: int) -> None:
        """Add an explicit covalent bond between two 0-based global atom indices.

        Parameters
        ----------
        system : System
            System to modify in place.
        atom1 : int
            0-based index of the first atom.
        atom2 : int
            0-based index of the second atom.

        Raises
        ------
        ValueError
            If either atom index is out of range or ``atom1 == atom2``.
        """
        ...

    def add_bond_by_name(
        self,
        system: System,
        res1: int,
        atom1: str,
        res2: int,
        atom2: str,
    ) -> None:
        """Add an explicit covalent bond by 0-based residue index and atom name.

        Parameters
        ----------
        system : System
            System to modify in place.
        res1 : int
            0-based index of the first residue.
        atom1 : str
            Atom name within ``res1``.
        res2 : int
            0-based index of the second residue.
        atom2 : str
            Atom name within ``res2``.

        Raises
        ------
        ValueError
            If either residue index is out of range, either atom name is missing,
            or both endpoints resolve to the same atom.
        """
        ...

    def combine(self, systems: Sequence[System]) -> System:
        """Combine multiple ``System`` instances into a single ``System``.

        Concatenates atoms, bonds, and residues with updated index offsets.

        Parameters
        ----------
        systems : Sequence[System]
            Systems to merge (e.g., ``[protein, ligand]``).

        Returns
        -------
        System
            New combined ``System``.
        """
        ...

    def solvate_box(
        self,
        system: System,
        buffer: float = 12.0,
        closeness: float = 1.0,
    ) -> None:
        """Solvate ``system`` in-place in an orthorhombic box of OPC water.

        Parameters
        ----------
        system : System
            Molecular system to solvate (modified in-place).
        buffer : float, optional
            Minimum padding distance in Å from the solute to each box face.
            Defaults to ``12.0``.
        closeness : float, optional
            Scale factor on the sum of solute and solvent van der Waals radii
            below which overlapping water molecules are removed (matches
            tleap's default). Defaults to ``1.0``.

        Raises
        ------
        ValueError
            If water parameters are not loaded or solvation fails.
        """
        ...

    def add_ions(
        self,
        system: System,
        ion: str,
        count: Literal["neutralize"] | int | float | None = None,
    ) -> int:
        """Replace water molecules in ``system`` in-place with counterions or salt ions.

        Parameters
        ----------
        system : System
            Solvated ``System`` (modified in-place).
        ion : str
            Ion residue name from the loaded Parameter set (e.g., ``"Na+"``,
            ``"Cl-"``, ``"K+"``).
        count : Literal["neutralize"] | int | float | None, optional
            Number of ions to place:

            - ``None`` or ``"neutralize"``: add counterions to neutralize the
              system's net charge.
            - ``int``: add an exact non-negative integer count of ions.
            - ``float``: target molar concentration in mol/L (e.g., ``0.150``
              for 150 mM), converted from the water count via
              ``round(C * n_water / (55.5 + 2 * C))``.

        Returns
        -------
        int
            Number of ions actually placed.

        Raises
        ------
        TypeError
            If ``count`` is a ``bool`` or unsupported type.
        ValueError
            If ``ion`` is unknown, ``count`` is negative/invalid, or placement
            fails.
        """
        ...

    def add_salt(
        self,
        system: System,
        cation: str = "Na+",
        anion: str = "Cl-",
        concentration: float = 0.150,
    ) -> tuple[int, int]:
        """Neutralize ``system`` and add a 1:1 salt at a target molarity in-place.

        Parameters
        ----------
        system : System
            Solvated ``System`` (modified in-place).
        cation : str, optional
            Cation residue name. Defaults to ``"Na+"``.
        anion : str, optional
            Anion residue name. Defaults to ``"Cl-"``.
        concentration : float, optional
            Target bulk salt concentration in mol/L (M). Defaults to ``0.150``
            (150 mM).

        Returns
        -------
        tuple[int, int]
            Tuple ``(n_cation, n_anion)`` giving the total number of cations
            and anions placed (neutralization plus excess salt).

        Raises
        ------
        ValueError
            If ion parameters are missing or placement fails.
        """
        ...

    def set_born_radii(self, radius_set: BornRadiiSet) -> None:
        """Configure the Born radii set assigned during parameterization.

        Defaults to ``BornRadiiSet.Mbondi`` for AMBER ``tleap`` parity.

        Parameters
        ----------
        radius_set : BornRadiiSet
            Target Born radii set (``Bondi``, ``Mbondi``, ``Mbondi2``, or
            ``Mbondi3``).
        """
        ...

    def parameterize(
        self,
        system: System,
        title: str = "system",
    ) -> AmberTopology:
        """Assign force-field terms from the Parameter set and return a Topology.

        Assigns bonds, angles, dihedrals, impropers, CMAP terms, nonbonded
        Lennard-Jones parameters, and exclusions in memory without writing a
        Prmtop file.

        Parameters
        ----------
        system : System
            Prepared molecular system.
        title : str, optional
            Title string stored in the Topology header. Defaults to
            ``"system"``.

        Returns
        -------
        AmberTopology
            In-memory parameterized Topology ready for minimization or
            analysis.

        Raises
        ------
        ValueError
            If required force-field parameters are missing from the loaded
            Parameter set.
        """
        ...

    def write_prmtop(self, system: System, path: str) -> None:
        """Parameterize ``system`` and serialize its Topology to an AMBER Prmtop file.

        Parameters
        ----------
        system : System
            Prepared molecular system.
        path : str
            Output Prmtop file path.

        Raises
        ------
        OSError
            If parameterization or writing the Prmtop file fails.
        """
        ...

    def write_inpcrd(self, system: System, path: str) -> None:
        """Write coordinates (and periodic box, if present) to an AMBER Inpcrd file.

        Parameters
        ----------
        system : System
            Molecular system whose coordinates (in Å) will be written.
        path : str
            Output Inpcrd file path.

        Raises
        ------
        OSError
            If writing the Inpcrd file fails.
        """
        ...

    def write_pdb(self, system: System, path: str) -> None:
        """Write ``system`` coordinates in Å to a PDB file.

        Parameters
        ----------
        system : System
            Molecular system to write.
        path : str
            Output PDB file path.

        Raises
        ------
        OSError
            If writing the PDB file fails.
        """
        ...

    def write_amber(
        self,
        system: System,
        prmtop_path: str,
        inpcrd_path: str,
    ) -> None:
        """Write both Prmtop and Inpcrd files for ``system``.

        Parameters
        ----------
        system : System
            Prepared molecular system.
        prmtop_path : str
            Output path for the Prmtop file.
        inpcrd_path : str
            Output path for the Inpcrd file.

        Raises
        ------
        OSError
            If parameterization or writing either file fails.
        """
        ...

    def __repr__(self) -> str: ...

class EstimatedTerm:
    """Provenance and penalty score for a single empirically estimated parameter."""

    @property
    def kind(self) -> str:
        """Term category: ``"BOND"``, ``"ANGLE"``, ``"DIHE"``, or ``"IMPROPER"``."""
        ...
    @property
    def atom_types(self) -> list[str]:
        """GAFF2 atom types of the missing term."""
        ...
    @property
    def penalty(self) -> float:
        """Similarity penalty score (``0.0`` for exact or empirical rules)."""
        ...
    @property
    def source(self) -> str:
        """Human-readable provenance note (e.g. ``"same as ca-cc"`` or ``"ATTN, need revision"``)."""
        ...
    @property
    def attn(self) -> bool:
        """Whether no valid empirical analogue was found (``ATTN, need revision``)."""
        ...
    def __repr__(self) -> str: ...

class Parmchk2Result:
    """Result of standalone Empirical parameter fallback (``parmchk2``)."""

    @property
    def terms(self) -> list[EstimatedTerm]:
        """Per-term provenance, penalty scores, and ``ATTN`` indicators."""
        ...
    @property
    def has_attn(self) -> bool:
        """Whether any estimated term is flagged ``ATTN, need revision``."""
        ...
    @property
    def max_penalty(self) -> float:
        """Maximum penalty score across all estimated terms (``0.0`` if none)."""
        ...
    def to_frcmod_string(self) -> str:
        """Serialize the estimated parameters as an AMBER ``.frcmod`` string."""
        ...
    def write_frcmod(self, path: str) -> None:
        """Write the estimated parameters to an AMBER ``.frcmod`` file."""
        ...
    def __repr__(self) -> str: ...

class Am1OptResult:
    """Result of an AM1 L-BFGS geometry optimization in AMBER units (Å, kcal/mol, e)."""

    @property
    def coords(self) -> NDArray[np.float64]:
        """Optimized Cartesian coordinates of shape ``(n_atoms, 3)`` in Å."""
        ...
    @property
    def charges(self) -> NDArray[np.float64]:
        """AM1 Mulliken partial charges of shape ``(n_atoms,)`` in ``e``."""
        ...
    @property
    def gradient(self) -> NDArray[np.float64]:
        """Final analytical Cartesian gradient of shape ``(n_atoms, 3)`` in kcal/(mol·Å)."""
        ...
    @property
    def heat_of_formation(self) -> float:
        """Final AM1 heat of formation in kcal/mol."""
        ...
    @property
    def rms_gradient(self) -> float:
        """Final RMS gradient in kcal/(mol·Å)."""
        ...
    @property
    def max_gradient(self) -> float:
        """Final maximum absolute gradient component in kcal/(mol·Å)."""
        ...
    @property
    def n_steps(self) -> int:
        """Number of L-BFGS optimization steps performed."""
        ...
    @property
    def converged(self) -> bool:
        """Whether the gradient convergence criteria were satisfied."""
        ...
    def __repr__(self) -> str: ...

def parameterize_ligand(
    input_path: str,
    output_path: str,
    net_charge: int = 0,
    charge_method: str = "am1bcc",
    optimize_geometry: bool = True,
) -> None:
    """Assign GAFF2 atom types and partial charges to a ligand and write a mol2 file.

    Reads an SDF or mol2 input file, runs ring/aromaticity perception, GAFF2
    atom typing, and AM1-BCC or Gasteiger partial charge calculation (in ``e``),
    and writes the parameterized Tripos ``.mol2`` file.

    Parameters
    ----------
    input_path : str
        Path to the input ``.sdf`` or ``.mol2`` file.
    output_path : str
        Path for the output parameterized ``.mol2`` file.
    net_charge : int, optional
        Formal net molecular charge in elementary charge units (``e``).
        Defaults to ``0``.
    charge_method : str, optional
        Charge calculation method: ``"am1bcc"`` (default) or ``"gasteiger"``.
    optimize_geometry : bool, optional
        Optimize ligand geometry with AM1 before computing AM1-BCC charges
        (default ``True``). Set to ``False`` for fast single-point charges.

    Raises
    ------
    OSError
        If reading ``input_path`` or writing ``output_path`` fails.
    ValueError
        If ``charge_method`` is unsupported or parameterization fails.
    """
    ...

def parmchk2(
    input_path: str,
    output_path: str | None = None,
    allow_attn: bool = False,
) -> Parmchk2Result:
    """Run Empirical parameter fallback (``parmchk2``) on a GAFF2-typed ``.mol2`` file.

    Estimates missing GAFF2 bonded parameters (bonds, angles, proper dihedrals,
    and planar impropers) using embedded ``PARMCHK2`` equivalence tables and
    empirical rules. Fails fast by default if any missing term has no valid
    empirical analogue (``ATTN, need revision``).

    Parameters
    ----------
    input_path : str
        Path to the GAFF2-typed input ``.mol2`` file.
    output_path : str | None, optional
        Optional path to write the generated ``.frcmod`` file.
    allow_attn : bool, optional
        Allow unresolved ``ATTN, need revision`` terms instead of raising
        ``ValueError`` (default ``False``).

    Returns
    -------
    Parmchk2Result
        Estimated parameters, per-term penalty scores, and ``.frcmod``
        serialization helpers.

    Raises
    ------
    ValueError
        If reading ``input_path`` fails or unresolved ``ATTN`` terms are found
        when ``allow_attn=False``.
    OSError
        If writing ``output_path`` fails.
    """
    ...

def prepare_residue(
    mol2_path: str,
    residue_name: str,
    head_atom: str | None = None,
    tail_atom: str | None = None,
    omit_atoms: list[str] | None = None,
    net_charge: float = 0.0,
) -> ResidueTemplate:
    """Prepare an in-memory :class:`ResidueTemplate` from a parameterized ``.mol2`` file.

    Omits capping atoms listed in ``omit_atoms``, remaps internal bonds and
    head/tail polymer attachment indices, and redistributes omitted-atom charge
    uniformly onto retained atoms so the resulting template sums to ``net_charge``
    in elementary charge units (``e``).

    Parameters
    ----------
    mol2_path : str
        Path to a parameterized Tripos ``.mol2`` file (with atom types and charges).
    residue_name : str
        Residue name for the resulting template (e.g. ``"COV"``).
    head_atom : str | None, optional
        Atom name of the polymer head connection point (e.g. ``"N"``).
    tail_atom : str | None, optional
        Atom name of the polymer tail connection point (e.g. ``"C"``).
    omit_atoms : list[str] | None, optional
        Atom names of capping atoms to remove from the template.
    net_charge : float, optional
        Target net charge in elementary charge units (``e``). Defaults to ``0.0``.

    Returns
    -------
    ResidueTemplate
        In-memory residue template ready for :meth:`SystemBuilder.register_residue_template`
        or :func:`write_lib`.

    Raises
    ------
    ValueError
        If reading the file fails or atom names / charge constraints are invalid.
    """
    ...

def write_lib(templates: list[ResidueTemplate], path: str) -> None:
    """Write one or more :class:`ResidueTemplate` objects to an AMBER ``.lib`` / ``.off`` file.

    Parameters
    ----------
    templates : list[ResidueTemplate]
        Residue templates to serialize.
    path : str
        Output ``.lib`` or ``.off`` file path.

    Raises
    ------
    OSError
        If writing the file fails.
    """
    ...

def compute_am1_charges(
    atomic_numbers: NDArray[np.int64],
    coords: NDArray[np.float64],
    charge: int = 0,
) -> NDArray[np.float64]:
    """Compute AM1 semi-empirical Mulliken partial charges in ``e``.

    Parameters
    ----------
    atomic_numbers : NDArray[np.int64]
        1D array of atomic numbers (shape ``(n_atoms,)``).
    coords : NDArray[np.float64]
        2D array of Cartesian coordinates of shape ``(n_atoms, 3)`` in Å.
    charge : int, optional
        Net molecular charge in elementary charge units (``e``). Defaults to
        ``0``.

    Returns
    -------
    NDArray[np.float64]
        1D array of shape ``(n_atoms,)`` containing Mulliken partial charges in
        elementary charge units (``e``).

    Raises
    ------
    ValueError
        If ``coords`` does not have shape ``(n_atoms, 3)`` or the AM1 SCF
        calculation fails to converge.
    """
    ...

def compute_am1_gradient(
    atomic_numbers: NDArray[np.int64],
    coords: NDArray[np.float64],
    charge: int = 0,
) -> NDArray[np.float64]:
    """Compute analytical AM1 Cartesian energy gradient in kcal/(mol·Å).

    Parameters
    ----------
    atomic_numbers : NDArray[np.int64]
        1D array of atomic numbers (shape ``(n_atoms,)``).
    coords : NDArray[np.float64]
        2D array of Cartesian coordinates of shape ``(n_atoms, 3)`` in Å.
    charge : int, optional
        Net molecular charge in elementary charge units (``e``). Defaults to
        ``0``.

    Returns
    -------
    NDArray[np.float64]
        2D array of shape ``(n_atoms, 3)`` containing the analytical energy
        gradient in kcal/(mol·Å).

    Raises
    ------
    ValueError
        If ``coords`` does not have shape ``(n_atoms, 3)`` or SCF fails.
    """
    ...

def optimize_am1_geometry(
    atomic_numbers: NDArray[np.int64],
    coords: NDArray[np.float64],
    charge: int = 0,
    max_steps: int = 200,
    grad_rms_tol: float = 0.05,
) -> Am1OptResult:
    """Optimize molecular geometry with AM1 using L-BFGS and analytical gradients.

    Parameters
    ----------
    atomic_numbers : NDArray[np.int64]
        1D array of atomic numbers (shape ``(n_atoms,)``).
    coords : NDArray[np.float64]
        2D array of initial Cartesian coordinates of shape ``(n_atoms, 3)`` in Å.
    charge : int, optional
        Net molecular charge in elementary charge units (``e``). Defaults to
        ``0``.
    max_steps : int, optional
        Maximum L-BFGS optimization steps (default ``200``).
    grad_rms_tol : float, optional
        RMS gradient convergence threshold in kcal/(mol·Å) (default ``0.05``).

    Returns
    -------
    Am1OptResult
        Optimized coordinates (Å), Mulliken charges (``e``), final gradient
        (kcal/(mol·Å)), heat of formation (kcal/mol), and convergence metadata.

    Raises
    ------
    ValueError
        If ``coords`` does not have shape ``(n_atoms, 3)`` or SCF fails.
    """
    ...

# =============================================================================
# Energy Minimization
# =============================================================================

class MinimizeConfig:
    """Configuration for steepest-descent / conjugate-gradient energy minimization.

    Uses AMBER units: ``cutoff`` and ``initial_step_size`` in Å,
    ``convergence_rms`` in kcal/(mol·Å), and ``restraint_weight`` in
    kcal/(mol·Å²).
    """

    def __init__(
        self,
        max_cycles: int | None = None,
        sd_cycles: int | None = None,
        convergence_rms: float | None = None,
        cutoff: float | None = None,
        restraints: _SubsetSelectionArg | None = None,
        restraint_weight: float | None = None,
        initial_step_size: float | None = None,
        restraint_mask: str | None = None,
        gb_params: GbParams | None = None,
        method: str | None = None,
        lbfgs_history: int | None = None,
    ) -> None:
        """Create an energy minimization configuration.

        Parameters
        ----------
        max_cycles : int | None, optional
            Maximum total minimization steps (steepest descent + conjugate
            gradient).
        sd_cycles : int | None, optional
            Number of initial steepest-descent cycles before switching to
            conjugate gradient.
        convergence_rms : float | None, optional
            RMS gradient convergence threshold in kcal/(mol·Å).
        cutoff : float | None, optional
            Nonbonded direct-space cutoff distance in Å.
        restraints : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Subset selection of atoms to harmonically restrain to their initial
            coordinates. Mutually exclusive with ``restraint_mask``.
        restraint_weight : float | None, optional
            Harmonic positional restraint force constant ``k`` in
            kcal/(mol·Å²).
        initial_step_size : float | None, optional
            Initial line-search step size in Å.
        restraint_mask : str | None, optional
            Deprecated alias for passing a VMD expression to ``restraints``.
            Mutually exclusive with ``restraints``.
        gb_params : GbParams | None, optional
            Optional Generalized Born implicit-solvent parameters for
            non-periodic minimization. Combining ``gb_params`` with a periodic
            box raises ``ValueError``.
        method : str | None, optional
            Minimization algorithm: ``"sd_cg"`` (default, steepest descent then
            Polak-Ribière+ conjugate gradient) or ``"lbfgs"`` (steepest descent
            pre-relaxation then two-loop L-BFGS).
        lbfgs_history : int | None, optional
            Number of curvature pairs retained when ``method="lbfgs"``
            (default ``20``). Must be ``>= 1``; passing it with
            ``method="sd_cg"`` raises ``ValueError``.

        Raises
        ------
        ValueError
            If both ``restraints`` and ``restraint_mask`` are provided, if
            ``restraints`` contains invalid atom indices, or if ``method`` /
            ``lbfgs_history`` are invalid.
        """
        ...

    @property
    def max_cycles(self) -> int:
        """Maximum total minimization cycles.

        Returns
        -------
        int
            Maximum cycle count.
        """
        ...

    @property
    def sd_cycles(self) -> int:
        """Number of steepest-descent cycles before conjugate gradient.

        Returns
        -------
        int
            Steepest-descent cycle count.
        """
        ...

    @property
    def convergence_rms(self) -> float:
        """RMS force convergence criterion in kcal/(mol·Å).

        Returns
        -------
        float
            Convergence threshold in kcal/(mol·Å).
        """
        ...

    @property
    def cutoff(self) -> float:
        """Nonbonded direct-space cutoff in Å.

        Returns
        -------
        float
            Cutoff distance in Å.
        """
        ...

    @property
    def restraints(self) -> Selection | str | list[int] | None:
        """Configured positional restraint Subset selection, or ``None``.

        Returns
        -------
        Selection | str | list[int] | None
            The configured restraint target.
        """
        ...

    @property
    def restraint_mask(self) -> str | None:
        """VMD selection string if ``restraints`` was given as an expression.

        Returns
        -------
        str | None
            VMD expression string, or ``None`` if restraints are unset or
            specified as indices or a ``Selection``.
        """
        ...

    @property
    def restraint_weight(self) -> float:
        """Harmonic positional restraint force constant in kcal/(mol·Å²).

        Returns
        -------
        float
            Restraint weight in kcal/(mol·Å²).
        """
        ...

    @property
    def initial_step_size(self) -> float:
        """Initial minimization step size in Å.

        Returns
        -------
        float
            Initial step size in Å.
        """
        ...

    @property
    def gb_params(self) -> GbParams | None:
        """Generalized Born implicit-solvent parameters, or ``None``.

        Returns
        -------
        GbParams | None
            Configured GB parameters if implicit solvent is enabled.
        """
        ...

    @property
    def method(self) -> str:
        """Configured minimization algorithm (``"sd_cg"`` or ``"lbfgs"``).

        Returns
        -------
        str
            Minimization method name.
        """
        ...

    @property
    def lbfgs_history(self) -> int | None:
        """L-BFGS curvature history depth, or ``None`` for ``"sd_cg"``.

        Returns
        -------
        int | None
            History depth if ``method == "lbfgs"``, else ``None``.
        """
        ...

    def __repr__(self) -> str: ...

class EnergyComponents:
    """Breakdown of potential energy terms from minimization in kcal/mol."""

    @property
    def bond(self) -> float:
        """Bond stretching energy in kcal/mol.

        Returns
        -------
        float
            Bond energy in kcal/mol.
        """
        ...

    @property
    def angle(self) -> float:
        """Angle bending energy in kcal/mol.

        Returns
        -------
        float
            Angle energy in kcal/mol.
        """
        ...

    @property
    def dihedral(self) -> float:
        """Proper and improper torsion energy in kcal/mol.

        Returns
        -------
        float
            Dihedral energy in kcal/mol.
        """
        ...

    @property
    def cmap(self) -> float:
        """Backbone CMAP torsion correction energy in kcal/mol.

        Returns
        -------
        float
            CMAP energy in kcal/mol.
        """
        ...

    @property
    def vdw(self) -> float:
        """Nonbonded van der Waals (Lennard-Jones) energy in kcal/mol.

        Returns
        -------
        float
            Van der Waals energy in kcal/mol.
        """
        ...

    @property
    def elec_direct(self) -> float:
        """Direct-space (or non-periodic) electrostatic energy in kcal/mol.

        Returns
        -------
        float
            Direct electrostatic energy in kcal/mol.
        """
        ...

    @property
    def elec_recip(self) -> float:
        """Reciprocal-space PME electrostatic energy in kcal/mol.

        Returns
        -------
        float
            Reciprocal-space electrostatic energy in kcal/mol.
        """
        ...

    @property
    def vdw_14(self) -> float:
        """Scaled 1-4 van der Waals interaction energy in kcal/mol.

        Returns
        -------
        float
            1-4 van der Waals energy in kcal/mol.
        """
        ...

    @property
    def elec_14(self) -> float:
        """Scaled 1-4 electrostatic interaction energy in kcal/mol.

        Returns
        -------
        float
            1-4 electrostatic energy in kcal/mol.
        """
        ...

    @property
    def gb(self) -> float:
        """Generalized Born polar solvation energy (``EGB``) in kcal/mol.

        Returns
        -------
        float
            GB solvation energy in kcal/mol (``0.0`` when GB is disabled).
        """
        ...

    @property
    def restraint(self) -> float:
        """Harmonic positional restraint energy in kcal/mol.

        Returns
        -------
        float
            Restraint energy in kcal/mol.
        """
        ...

    def total(self) -> float:
        """Return the sum of all potential energy components in kcal/mol.

        Returns
        -------
        float
            Total potential energy in kcal/mol.
        """
        ...

    def __repr__(self) -> str: ...

class MinimizeResult:
    """Result of an energy minimization run.

    Exposes minimized Cartesian positions in Å, final energy in kcal/mol, final
    RMS gradient in kcal/(mol·Å), convergence status, and an
    ``EnergyComponents`` breakdown.
    """

    @property
    def positions(self) -> NDArray[np.float64]:
        """Minimized atomic Cartesian coordinates in Å.

        Returns
        -------
        NDArray[np.float64]
            2D array of shape ``(n_atoms, 3)`` in Å.
        """
        ...

    @property
    def final_energy(self) -> float:
        """Final total potential energy in kcal/mol.

        Returns
        -------
        float
            Final potential energy in kcal/mol.
        """
        ...

    @property
    def final_rms(self) -> float:
        """Final root-mean-square gradient norm in kcal/(mol·Å).

        Returns
        -------
        float
            Final RMS gradient in kcal/(mol·Å).
        """
        ...

    @property
    def cycles(self) -> int:
        """Number of minimization cycles executed.

        Returns
        -------
        int
            Executed cycle count.
        """
        ...

    @property
    def converged(self) -> bool:
        """Whether the RMS gradient reached ``MinimizeConfig.convergence_rms``.

        Returns
        -------
        bool
            ``True`` if converged, ``False`` otherwise.
        """
        ...

    @property
    def energy_components(self) -> EnergyComponents:
        """Detailed potential energy breakdown in kcal/mol at the final structure.

        Returns
        -------
        EnergyComponents
            Component-wise energy breakdown in kcal/mol.
        """
        ...

    def __repr__(self) -> str: ...

def minimize(
    topology: AmberTopology | _PathLike,
    coordinates: NDArray[np.float64] | _PathLike,
    config: MinimizeConfig | None = None,
    output: _PathLike | None = None,
    box_dimensions: Sequence[float] | NDArray[np.floating[Any]] | None = None,
) -> MinimizeResult:
    """Run steepest-descent / conjugate-gradient energy minimization.

    Accepts either in-memory objects (``AmberTopology`` and ``(n_atoms, 3)``
    NumPy array in Å) or on-disk AMBER Prmtop and Inpcrd file paths, or any
    combination of the two.

    Parameters
    ----------
    topology : AmberTopology | str | os.PathLike[str]
        In-memory ``AmberTopology`` or path to an AMBER Prmtop file.
    coordinates : NDArray[np.float64] | str | os.PathLike[str]
        Coordinate array of shape ``(n_atoms, 3)`` in Å or path to an AMBER
        Inpcrd file.
    config : MinimizeConfig | None, optional
        Minimization settings. Uses default ``MinimizeConfig`` if ``None``.
    output : str | os.PathLike[str] | None, optional
        Optional output path to write minimized coordinates in Inpcrd format.
    box_dimensions : Sequence[float] | NDArray[np.floating] | None, optional
        Optional ``(lx, ly, lz)`` orthorhombic periodic box override in Å. When
        ``None``, uses the Inpcrd box (for file inputs) or Topology box
        metadata (for array inputs).

    Returns
    -------
    MinimizeResult
        Minimized positions in Å, final energy in kcal/mol, RMS gradient in
        kcal/(mol·Å), convergence flag, and ``EnergyComponents``.

    Raises
    ------
    OSError
        If reading Prmtop/Inpcrd files or writing ``output`` fails.
    ValueError
        If coordinate shapes, box dimensions, restraints, or minimization
        inputs are invalid.
    """
    ...

def minimize_topology(
    topology: AmberTopology | _PathLike,
    coordinates: NDArray[np.float64] | _PathLike,
    config: MinimizeConfig | None = None,
    output: _PathLike | None = None,
    box_dimensions: Sequence[float] | NDArray[np.floating[Any]] | None = None,
) -> MinimizeResult:
    """Run energy minimization (alias for ``minimize``).

    Parameters
    ----------
    topology : AmberTopology | str | os.PathLike[str]
        In-memory ``AmberTopology`` or path to an AMBER Prmtop file.
    coordinates : NDArray[np.float64] | str | os.PathLike[str]
        Coordinate array of shape ``(n_atoms, 3)`` in Å or path to an AMBER
        Inpcrd file.
    config : MinimizeConfig | None, optional
        Minimization settings. Uses default ``MinimizeConfig`` if ``None``.
    output : str | os.PathLike[str] | None, optional
        Optional output path to write minimized coordinates in Inpcrd format.
    box_dimensions : Sequence[float] | NDArray[np.floating] | None, optional
        Optional ``(lx, ly, lz)`` periodic box override in Å.

    Returns
    -------
    MinimizeResult
        Minimization result with coordinates in Å and energies in kcal/mol.

    Raises
    ------
    OSError
        If reading or writing files fails.
    ValueError
        If inputs are invalid.
    """
    ...

# =============================================================================
# Interface Confidence Scoring (ipSAE)
# =============================================================================

def compute_ipsae(
    structure_path: str,
    plddt: NDArray[np.float64],
    pae: NDArray[np.float64],
    pdockq_cutoff: float = 8.0,
    pae_cutoff: float = 12.0,
) -> dict[str, list[dict[str, Any]]]:
    """Compute ipSAE, pDockQ, pDockQ2, LIS, and ipTM interface scores from a file.

    Parameters
    ----------
    structure_path : str
        Path to a predicted complex structure in PDB or mmCIF format.
    plddt : NDArray[np.float64]
        Contiguous 1D per-residue pLDDT confidence array of shape ``(n_res,)``.
    pae : NDArray[np.float64]
        Contiguous flattened 1D PAE matrix of shape ``(n_res * n_res,)`` in Å.
    pdockq_cutoff : float, optional
        Interface contact distance cutoff in Å for pDockQ/pDockQ2. Defaults to
        ``8.0``.
    pae_cutoff : float, optional
        Maximum PAE cutoff in Å for interface pairs. Defaults to ``12.0``.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        Dictionary with ``"directed_pairs"`` and ``"max_pairs"`` lists. Each
        entry is a dictionary with keys ``"chain1"`` (``str``), ``"chain2"``
        (``str``), ``"pDockQ"`` (``float``), ``"pDockQ2"`` (``float``),
        ``"LIS"`` (``float``), ``"ipTM"`` (``float``), and ``"ipSAE"``
        (``float``).

    Raises
    ------
    ValueError
        If arrays are non-contiguous, shapes do not match the structure, or
        parsing fails.
    """
    ...

def compute_ipsae_from_arrays(
    coords: NDArray[np.float64],
    chains: Sequence[str],
    chain_types: Mapping[str, str],
    plddt: NDArray[np.float64],
    pae: NDArray[np.float64],
    pdockq_cutoff: float = 8.0,
    pae_cutoff: float = 12.0,
) -> dict[str, list[dict[str, Any]]]:
    """Compute ipSAE, pDockQ, pDockQ2, LIS, and ipTM interface scores from arrays.

    Parameters
    ----------
    coords : NDArray[np.float64]
        Representative residue coordinates (CA for protein, C1' for nucleic
        acid) of shape ``(n_res, 3)`` in Å.
    chains : Sequence[str]
        Chain identifier for each residue (length ``n_res``).
    chain_types : Mapping[str, str]
        Mapping from chain identifier to polymer type (e.g., ``"protein"`` or
        ``"nucleic"``).
    plddt : NDArray[np.float64]
        Contiguous 1D per-residue pLDDT array of shape ``(n_res,)``.
    pae : NDArray[np.float64]
        Contiguous flattened 1D PAE matrix of shape ``(n_res * n_res,)`` in Å.
    pdockq_cutoff : float, optional
        Interface contact distance cutoff in Å. Defaults to ``8.0``.
    pae_cutoff : float, optional
        Maximum PAE cutoff in Å. Defaults to ``12.0``.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        Dictionary with ``"directed_pairs"`` and ``"max_pairs"`` lists of
        per-chain-pair score dictionaries.

    Raises
    ------
    ValueError
        If ``coords`` does not have shape ``(n_res, 3)``, arrays are
        non-contiguous, or scoring inputs are inconsistent.
    """
    ...

def compute_ipsae2(
    structure_path: str,
    pae_path: str,
    *,
    confidence_path: str | None = None,
    groups: Sequence[Sequence[str]] | None = None,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 5.0,
    fixed_d0: float = 2.0,
    protein_min_d0: float = 2.0,
    protein_fixed_d0: float | None = None,
    all_pairs: bool = False,
    include_legacy_metrics: bool = False,
    pdockq_cutoff: float = 8.0,
) -> list[dict[str, Any]]:
    """Compute directional ipSAE2 interface scores from structure and predictor files.

    Matches ``DunbrackLab/IPSAE2`` across proteins, DNA, RNA, small-molecule
    ligands, ions, modified polymer residues, and optional virtual molecules.
    Auto-detects AlphaFold 3, Boltz-1/2, ColabFold/AF2, Chai-1, and Protenix
    file formats.

    Parameters
    ----------
    structure_path : str
        Path to a predicted complex structure (``.pdb``, ``.ent``, ``.cif``,
        ``.mmcif``, or ``.gz`` compressed variants). mmCIF uses
        ``label_asym_id``.
    pae_path : str
        Path to a PAE matrix file (``.json``, ``.json.gz``, ``.npz``, or
        ``.npy``).
    confidence_path : str | None, optional
        Optional path to a summary confidence file (``.json``, ``.json.gz``,
        or ``.npz``) for native pairwise ipTM and/or pLDDT. Defaults to
        ``None`` (uses confidence fields embedded in ``pae_path`` when
        present).
    groups : Sequence[Sequence[str]] | None, optional
        Optional disjoint virtual molecules specified as chain-ID sequences
        (e.g., ``[["H", "L"]]``), auto-labeled with ``"+"`` (``"H+L"``).
        Preserves individual chain pairs and appends grouped entity pairs.
        Defaults to ``None``.
    pae_cutoff : float, optional
        Maximum PAE cutoff in Å for scored protein and nucleic-acid tokens.
        Ligands and ions are never filtered by PAE cutoff. Defaults to
        ``10.0``.
    contact_cutoff : float, optional
        Inclusive heavy-atom contact distance cutoff in Å. Pairs without
        contacts are omitted unless ``all_pairs=True``. Defaults to ``5.0``.
    fixed_d0 : float, optional
        Fixed ``d0`` scaling parameter in Å for non-protein scored entities
        (nucleic acids, ligands, ions). Defaults to ``2.0``.
    protein_min_d0 : float, optional
        Minimum ``d0`` floor in Å for length-dependent protein scaling.
        Defaults to ``2.0``.
    protein_fixed_d0 : float | None, optional
        Optional fixed ``d0`` in Å overriding length-dependent protein
        scaling. Defaults to ``None``.
    all_pairs : bool, optional
        If ``True``, report all unordered entity pairs even when not in
        heavy-atom contact. Defaults to ``False``.
    include_legacy_metrics : bool, optional
        If ``True``, include ``"pDockQ"``, ``"pDockQ2"`` (protein–protein
        pairs only, ``None`` otherwise), and ``"LIS"`` in each pair dict.
        Defaults to ``False`` (keys omitted).
    pdockq_cutoff : float, optional
        Contact distance cutoff in Å used for ``pDockQ`` and ``pDockQ2`` when
        ``include_legacy_metrics=True``. Defaults to ``8.0``.

    Returns
    -------
    list[dict[str, Any]]
        One dictionary per unordered chain or virtual-molecule pair with keys
        ``"chn1"``, ``"chn2"``, ``"type1"``, ``"type2"``, ``"mol1"``,
        ``"mol2"``, ``"iptm"``, ``"ipsae"``, ``"ipsae12"``, ``"ipsae21"``,
        ``"ipsae_source"``, ``"align_token12"``, ``"align_token21"``,
        ``"iPAE12"``, ``"iPAE21"``, ``"n0_12"``, ``"n0_21"``, ``"d0_12"``,
        ``"d0_21"``, ``"n_scored_contact12"``, ``"n_scored_contact21"``,
        ``"pae_cutoff12"``, ``"pae_cutoff21"``, ``"native_iptm12"``, and
        ``"native_iptm21"`` (plus ``"pDockQ"``, ``"pDockQ2"``, ``"LIS"`` when
        ``include_legacy_metrics=True``).

    Raises
    ------
    ValueError
        If files cannot be parsed, token counts do not match the PAE matrix,
        or virtual molecule groups are invalid.
    """
    ...

def compute_ipsae2_from_arrays(
    coords: NDArray[np.float64],
    chains: Sequence[str],
    token_types: Sequence[str],
    pae: NDArray[np.float64],
    *,
    resnames: Sequence[str] | None = None,
    resnums: Sequence[str] | None = None,
    atom_names: Sequence[str] | None = None,
    frame_valid: Sequence[bool] | None = None,
    plddt: NDArray[np.float64] | None = None,
    native_iptm: Mapping[tuple[str, str], float] | None = None,
    groups: Sequence[Sequence[str]] | None = None,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 5.0,
    fixed_d0: float = 2.0,
    protein_min_d0: float = 2.0,
    protein_fixed_d0: float | None = None,
    all_pairs: bool = False,
    include_legacy_metrics: bool = False,
    pdockq_cutoff: float = 8.0,
) -> list[dict[str, Any]]:
    """Compute directional ipSAE2 interface scores from in-memory token arrays.

    Parameters
    ----------
    coords : NDArray[np.float64]
        Token coordinates of shape ``(n_tokens, 3)`` in Å.
    chains : Sequence[str]
        Chain identifier for each token (length ``n_tokens``).
    token_types : Sequence[str]
        Molecule type for each token (``"prot"``/``"protein"``,
        ``"nuc"``/``"dna"``/``"rna"``/``"nucleic_acid"``,
        ``"lig"``/``"ligand"``, or ``"ion"``).
    pae : NDArray[np.float64]
        2D ``(n_tokens, n_tokens)`` or flattened 1D ``(n_tokens * n_tokens,)``
        PAE matrix in Å.
    resnames : Sequence[str] | None, optional
        Optional residue/component names of length ``n_tokens``.
    resnums : Sequence[str] | None, optional
        Optional residue number labels of length ``n_tokens``.
    atom_names : Sequence[str] | None, optional
        Optional representative atom names of length ``n_tokens``.
    frame_valid : Sequence[bool] | None, optional
        Optional per-token alignment frame validity flags. Defaults to
        ``True`` for all non-ion tokens.
    plddt : NDArray[np.float64] | None, optional
        Optional 1D per-token pLDDT array (``0–100`` or ``0–1``) used when
        ``include_legacy_metrics=True``.
    native_iptm : Mapping[tuple[str, str], float] | None, optional
        Optional mapping ``{(chain_i, chain_j): iptm}`` of native pairwise
        ipTM values.
    groups : Sequence[Sequence[str]] | None, optional
        Optional disjoint virtual molecules specified as chain-ID sequences
        (e.g., ``[["H", "L"]]``).
    pae_cutoff : float, optional
        Maximum PAE cutoff in Å for scored protein and nucleic-acid tokens.
        Defaults to ``10.0``.
    contact_cutoff : float, optional
        Inclusive contact distance cutoff in Å. Defaults to ``5.0``.
    fixed_d0 : float, optional
        Fixed ``d0`` scaling parameter in Å for non-protein scored entities.
        Defaults to ``2.0``.
    protein_min_d0 : float, optional
        Minimum ``d0`` floor in Å for length-dependent protein scaling.
        Defaults to ``2.0``.
    protein_fixed_d0 : float | None, optional
        Optional fixed ``d0`` in Å overriding length-dependent protein
        scaling. Defaults to ``None``.
    all_pairs : bool, optional
        If ``True``, report all unordered entity pairs. Defaults to ``False``.
    include_legacy_metrics : bool, optional
        If ``True``, include ``"pDockQ"``, ``"pDockQ2"``, and ``"LIS"`` in
        each pair dict. Defaults to ``False``.
    pdockq_cutoff : float, optional
        Contact distance cutoff in Å for ``pDockQ`` and ``pDockQ2``. Defaults
        to ``8.0``.

    Returns
    -------
    list[dict[str, Any]]
        Per-pair ipSAE2 score dictionaries matching :func:`compute_ipsae2`.

    Raises
    ------
    ValueError
        If array shapes or metadata lengths are inconsistent, or groups are
        invalid.
    """
    ...

# =============================================================================
# Reusable Multi-Frame Evaluators
# =============================================================================

class MmModel:
    """Reusable vacuum molecular mechanics evaluator bound to an ``AmberTopology``.

    Builds exclusion bitmaps, 1-4 scaling maps, scaled charges, and CMAP splines
    once so multi-frame energy and force evaluations avoid per-call rebuilds.
    """

    def __init__(self, topology: AmberTopology) -> None:
        """Create a reusable vacuum MM evaluator for ``topology``.

        Parameters
        ----------
        topology : AmberTopology
            Topology to prepare for repeated MM energy/force evaluation.
        """
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the bound topology.

        Returns
        -------
        int
            Atom count.
        """
        ...

    def energy(self, coords: NDArray[np.float64]) -> MmEnergy:
        """Evaluate vacuum MM energy in kcal/mol for a single frame.

        Parameters
        ----------
        coords : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        MmEnergy
            Vacuum MM energy breakdown in kcal/mol.
        """
        ...

    def energy_forces(
        self, coords: NDArray[np.float64]
    ) -> tuple[MmEnergy, NDArray[np.float64]]:
        """Evaluate vacuum MM energy (kcal/mol) and forces (kcal/(mol·Å)).

        Parameters
        ----------
        coords : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        tuple[MmEnergy, NDArray[np.float64]]
            Tuple ``(energy, forces)`` where ``forces`` has shape
            ``(n_atoms, 3)`` in kcal/(mol·Å).
        """
        ...

    def energy_trajectory(
        self, trajectory: NDArray[np.float64]
    ) -> list[MmEnergy]:
        """Evaluate vacuum MM energy for every frame in ``trajectory``.

        Parameters
        ----------
        trajectory : NDArray[np.float64]
            Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.

        Returns
        -------
        list[MmEnergy]
            Per-frame vacuum MM energies in kcal/mol.
        """
        ...

    def __repr__(self) -> str: ...

class GbEvaluator:
    """Reusable Generalized Born solvation evaluator bound to an ``AmberTopology``."""

    def __init__(
        self,
        topology: AmberTopology,
        gb_params: GbParams | None = None,
    ) -> None:
        """Create a reusable Generalized Born evaluator.

        Parameters
        ----------
        topology : AmberTopology
            Topology supplying partial charges, intrinsic Born radii, and
            screening factors.
        gb_params : GbParams | None, optional
            Generalized Born parameters (defaults to ``GbParams()``).
        """
        ...

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the bound topology.

        Returns
        -------
        int
            Atom count.
        """
        ...

    @property
    def params(self) -> GbParams:
        """Active Generalized Born parameter configuration.

        Returns
        -------
        GbParams
            Copy of the configured GB parameters.
        """
        ...

    def energy(self, coords: NDArray[np.float64]) -> GbEnergy:
        """Evaluate Generalized Born polar solvation energy in kcal/mol.

        Parameters
        ----------
        coords : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        GbEnergy
            GB polar solvation energy (kcal/mol) and effective Born radii (Å).
        """
        ...

    def energy_forces(
        self, coords: NDArray[np.float64]
    ) -> tuple[GbEnergy, NDArray[np.float64]]:
        """Evaluate Generalized Born energy (kcal/mol) and forces (kcal/(mol·Å)).

        Parameters
        ----------
        coords : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        tuple[GbEnergy, NDArray[np.float64]]
            Tuple ``(energy, forces)`` where ``forces`` has shape
            ``(n_atoms, 3)`` in kcal/(mol·Å).
        """
        ...

    def born_radii(self, coords: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute effective Born radii in Å for a single frame.

        Parameters
        ----------
        coords : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        NDArray[np.float64]
            Effective Born radii of shape ``(n_atoms,)`` in Å.
        """
        ...

    def energy_trajectory(
        self, trajectory: NDArray[np.float64]
    ) -> list[GbEnergy]:
        """Evaluate Generalized Born energy for every frame in ``trajectory``.

        Parameters
        ----------
        trajectory : NDArray[np.float64]
            Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.

        Returns
        -------
        list[GbEnergy]
            Per-frame GB energies in kcal/mol.
        """
        ...

    def __repr__(self) -> str: ...

class SasaModel:
    """Reusable Shrake-Rupley SASA evaluator for multi-frame workflows.

    Precomputes the Fibonacci test sphere and target/occluder atom indices once
    so repeated single-frame and trajectory calls avoid setup overhead.
    """

    def __init__(
        self,
        radii: NDArray[np.float64],
        residue_indices: NDArray[np.int64] | None = None,
        probe_radius: float = 1.4,
        n_sphere_points: int = 960,
        selection: Selection | _IntSequence | None = None,
        in_context: bool = False,
        context: Selection | _IntSequence | None = None,
    ) -> None:
        """Create a reusable array-backed SASA evaluator.

        Parameters
        ----------
        radii : NDArray[np.float64]
            Atomic van der Waals radii of shape ``(n_atoms,)`` in Å.
        residue_indices : NDArray[np.int64] | None, optional
            0-based residue index per atom of shape ``(n_atoms,)``.
        probe_radius : float, optional
            Solvent probe radius in Å. Defaults to ``1.4``.
        n_sphere_points : int, optional
            Number of Fibonacci sphere test points per atom. Defaults to ``960``.
        selection : Selection | Sequence[int] | NDArray[np.integer] | None, optional
            Optional target atom subset.
        in_context : bool, optional
            If ``True``, include occluding atoms outside ``selection``.
        context : Selection | Sequence[int] | NDArray[np.integer] | None, optional
            Optional explicit occluder atom subset when ``in_context=True``.
        """
        ...

    @classmethod
    def from_topology(
        cls,
        topology: AmberTopology,
        probe_radius: float = 1.4,
        n_sphere_points: int = 960,
        selection: _SubsetSelectionArg | None = None,
        residue_indices: _IntSequence | None = None,
        in_context: bool = False,
        context: _SubsetSelectionArg | None = None,
        reference_coordinates: NDArray[np.float64] | None = None,
    ) -> SasaModel:
        """Create a reusable SASA evaluator from an ``AmberTopology``.

        Parameters
        ----------
        topology : AmberTopology
            Topology supplying atomic radii and residue mapping.
        probe_radius : float, optional
            Solvent probe radius in Å. Defaults to ``1.4``.
        n_sphere_points : int, optional
            Number of Fibonacci sphere test points per atom. Defaults to ``960``.
        selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Optional target Subset selection.
        residue_indices : Sequence[int] | NDArray[np.integer] | None, optional
            Optional 0-based target residue indices (mutually exclusive with ``selection``).
        in_context : bool, optional
            If ``True``, occlude target atoms against surrounding solute/context atoms.
        context : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Optional explicit occluder Subset selection when ``in_context=True``.
        reference_coordinates : NDArray[np.float64] | None, optional
            Optional ``(n_atoms, 3)`` reference coordinates in Å for ``within`` selections.

        Returns
        -------
        SasaModel
            Prepared topology-backed SASA evaluator.
        """
        ...

    def evaluate(self, coordinates: NDArray[np.float64]) -> dict[str, Any]:
        """Evaluate per-atom, per-residue, and total SASA in Å² for one frame.

        Parameters
        ----------
        coordinates : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``"per_atom"``, ``"per_residue"``, and ``"total"``.
        """
        ...

    def per_atom(self, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate per-atom SASA in Å² for one frame.

        Parameters
        ----------
        coordinates : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of per-atom SASA values in Å².
        """
        ...

    def per_residue(self, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate dense per-residue SASA in Å² for one frame.

        Parameters
        ----------
        coordinates : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of dense per-residue SASA values in Å².
        """
        ...

    def total(self, coordinates: NDArray[np.float64]) -> float:
        """Evaluate total SASA in Å² for one frame.

        Parameters
        ----------
        coordinates : NDArray[np.float64]
            Atomic coordinates of shape ``(n_atoms, 3)`` in Å.

        Returns
        -------
        float
            Total solvent-accessible surface area in Å².
        """
        ...

    def evaluate_trajectory(
        self, trajectory: NDArray[np.float64]
    ) -> dict[str, Any]:
        """Evaluate SASA across all frames in ``trajectory``.

        Parameters
        ----------
        trajectory : NDArray[np.float64]
            Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``"per_atom"``, ``"per_residue"``, and ``"total"``.
        """
        ...

    def totals_trajectory(
        self, trajectory: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate total SASA in Å² for each frame as a 1D NumPy array.

        Parameters
        ----------
        trajectory : NDArray[np.float64]
            Trajectory coordinates of shape ``(n_frames, n_atoms, 3)`` in Å.

        Returns
        -------
        NDArray[np.float64]
            1D array of shape ``(n_frames,)`` with per-frame total SASA in Å².
        """
        ...

    def __repr__(self) -> str: ...

class BindingModel:
    """Reusable MM-PBSA/GBSA binding energy evaluator with prepared subsystems.

    Owns stripped complex, receptor, and ligand topologies together with prebuilt
    ``MmModel`` and ``SasaModel`` instances for zero-rebuild multi-frame evaluation.
    """

    def __init__(
        self,
        topology: AmberTopology | str,
        receptor_residues: _SubsetSelectionArg | None = None,
        ligand_residues: _SubsetSelectionArg | None = None,
        gb_params: GbParams | None = None,
        pb_params: PbParams | None = None,
        sa_params: SaParams | None = None,
        receptor_selection: _SubsetSelectionArg | None = None,
        ligand_selection: _SubsetSelectionArg | None = None,
        allow_covalent_cuts: bool = False,
        reference_coordinates: NDArray[np.float64] | None = None,
    ) -> None:
        """Prepare a reusable MM-PBSA/GBSA binding model.

        Parameters
        ----------
        topology : AmberTopology | str
            Complex topology or path to a prmtop file.
        receptor_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Receptor residue indices or Subset selection.
        ligand_residues : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Ligand residue indices or Subset selection.
        gb_params : GbParams | None, optional
            Generalized Born parameters (used when ``pb_params`` is ``None``).
        pb_params : PbParams | None, optional
            Poisson-Boltzmann parameters (selects PB polar solvation).
        sa_params : SaParams | None, optional
            Non-polar surface-area solvation parameters.
        receptor_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Alternative atom/expression receptor selection.
        ligand_selection : Selection | str | Sequence[int] | NDArray[np.integer] | None, optional
            Alternative atom/expression ligand selection.
        allow_covalent_cuts : bool, optional
            Allow covalent bonds crossing the receptor/ligand boundary with a
            warning. Defaults to ``False``.
        reference_coordinates : NDArray[np.float64] | None, optional
            Optional ``(n_atoms, 3)`` reference coordinates in Å for ``within``
            selections.
        """
        ...

    @property
    def complex_topology(self) -> AmberTopology:
        """Stripped complex topology (solute atoms only).

        Returns
        -------
        AmberTopology
            Prepared complex topology.
        """
        ...

    @property
    def receptor_topology(self) -> AmberTopology:
        """Stripped receptor topology.

        Returns
        -------
        AmberTopology
            Prepared receptor topology.
        """
        ...

    @property
    def ligand_topology(self) -> AmberTopology:
        """Stripped ligand topology.

        Returns
        -------
        AmberTopology
            Prepared ligand topology.
        """
        ...

    def evaluate_frame(self, coords: NDArray[np.float64]) -> FrameEnergy:
        """Evaluate single-frame MM-PBSA/GBSA binding energy in kcal/mol.

        Parameters
        ----------
        coords : NDArray[np.float64]
            Full-topology or stripped-complex coordinates of shape
            ``(n_atoms, 3)`` in Å.

        Returns
        -------
        FrameEnergy
            Single-frame binding energy breakdown in kcal/mol.
        """
        ...

    def evaluate_trajectory(
        self,
        trajectory_path: str,
        trajectory_format: str | None = None,
        has_box: bool = False,
        stride: int = 1,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> BindingResult:
        """Evaluate binding energy over a DCD or MDCRD trajectory file.

        Parameters
        ----------
        trajectory_path : str
            Path to the trajectory file.
        trajectory_format : str | None, optional
            Explicit format (``"dcd"`` or ``"mdcrd"``), or ``None`` to infer.
        has_box : bool, optional
            Whether an ASCII MDCRD file includes box records. Defaults to ``False``.
        stride : int, optional
            Frame step stride. Defaults to ``1``.
        start_frame : int, optional
            0-based starting frame index. Defaults to ``0``.
        end_frame : int | None, optional
            Exclusive 0-based ending frame index, or ``None`` to read to EOF.

        Returns
        -------
        BindingResult
            Trajectory-averaged binding free energy summary in kcal/mol.
        """
        ...

    def decompose_frame(
        self, coords: NDArray[np.float64]
    ) -> DecompositionResult:
        """Compute per-residue GB/SA or PB/SA decomposition for one frame.

        Parameters
        ----------
        coords : NDArray[np.float64]
            Full-topology or stripped-complex coordinates of shape
            ``(n_atoms, 3)`` in Å.

        Returns
        -------
        DecompositionResult
            Per-residue energy contributions in kcal/mol.
        """
        ...

    def __repr__(self) -> str: ...
