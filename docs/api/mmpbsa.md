# MM-PBSA/GBSA & Entropy

Compute end-state binding free energies using Generalized Born (`OBC-I`/`OBC-II`), multigrid Poisson–Boltzmann (`PB`), and LCPO/SASA nonpolar solvation (`SA`), along with per-residue energy decomposition and interaction or quasi-harmonic entropy estimates. All energies are reported in kcal/mol.

## Configuration Classes

::: rust_simulation_tools.GbModel

::: rust_simulation_tools.GbParams

::: rust_simulation_tools.PbParams

::: rust_simulation_tools.NonpolarModel

::: rust_simulation_tools.SaParams

## Reusable Evaluators

::: rust_simulation_tools.MmModel

::: rust_simulation_tools.GbEvaluator

::: rust_simulation_tools.BindingModel

## Result Classes

::: rust_simulation_tools.MmEnergy

::: rust_simulation_tools.GbEnergy

::: rust_simulation_tools.PbEnergy

::: rust_simulation_tools.SaEnergy

::: rust_simulation_tools.FrameEnergy

::: rust_simulation_tools.BindingResult

::: rust_simulation_tools.SubsystemEnergy

::: rust_simulation_tools.SubsystemTrajectoryResult

::: rust_simulation_tools.ThreeTrajectoryBindingResult

::: rust_simulation_tools.AlanineScanResult

::: rust_simulation_tools.ResidueContribution

::: rust_simulation_tools.DecompositionResult

::: rust_simulation_tools.EntropyEstimate

## Functions

::: rust_simulation_tools.compute_mm_energy

::: rust_simulation_tools.compute_gb_energy

::: rust_simulation_tools.compute_sa_energy

::: rust_simulation_tools.compute_pb_energy

::: rust_simulation_tools.compute_binding_energy

::: rust_simulation_tools.compute_binding_energy_single_frame

::: rust_simulation_tools.compute_binding_energy_three_trajectory

::: rust_simulation_tools.compute_alanine_scan

::: rust_simulation_tools.compute_alanine_scan_single_frame

::: rust_simulation_tools.decompose_binding_energy

::: rust_simulation_tools.interaction_entropy

::: rust_simulation_tools.quasi_harmonic_entropy
