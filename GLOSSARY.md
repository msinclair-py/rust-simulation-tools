# rust-simulation-tools

Building, parameterizing, minimizing and analysing AMBER-style molecular systems in Rust, with Python bindings.

## Language

**Topology**:
The in-memory description of a molecular system's atoms, connectivity, and assigned force-field terms (bonds, angles, dihedrals, impropers, CMAP terms, nonbonded parameters, exclusions). Produced by the system builder, the prmtop reader, or by taking a subset of another Topology.
_Avoid_: PrmtopData, AmberTopology, system (when you mean the topology)

**Prmtop**:
The AMBER on-disk file format for a Topology. A serialisation, not a concept in its own right.
_Avoid_: parm7 (except when naming the file extension)

**Parameter set**:
The merged force-field parameters available for typing a system, loaded from a base parameter file plus any number of frcmod overlays, with AMBER's precedence rules already applied.
_Avoid_: force field params, ff params

**Frcmod**:
A force-field modification file whose entries override matching entries in the Parameter set loaded before it.
_Avoid_: patch, overlay file

**CMAP**:
A residue-specific correction to the backbone energy, tabulated on a grid of the φ and ψ torsion angles. A Parameter set holds the grids; a Topology holds one CMAP term per non-terminal residue that has a grid. ff19SB relies on CMAP in place of the backbone torsions it zeroes.
_Avoid_: correction map, cross-term (alone)

**tleap reference**:
A prmtop made by AmberTools tleap from the same structure we parameterize, committed as a test fixture alongside the script that regenerates it. The trusted answer our Topology output is compared against, for as long as AmberTools is the oracle.
_Avoid_: golden file, expected prmtop

**Fragment**:
A covalently connected molecule or user-grouped set of atoms unwrapped coherently across periodic boundaries (`fragment_indices` or connected components of a Topology's bonds).
_Avoid_: cluster, segment (when referring to PBC unwrapping units)

**Subset selection**:
A target subset of a Topology's atoms or residues — specified by atom indices, residue indices, a `Selection`, or a VMD expression (`SubsetSelection`) — evaluated in isolation or in complex context by SASA and MM-PBSA.
_Avoid_: mask (except for AMBER restraint masks), fragment (when referring to a SASA or MM-PBSA subset selection)
