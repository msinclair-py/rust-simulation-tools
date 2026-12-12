# System Building & Topology

Build molecular systems from PDB/SDF/mol2 structures using bundled AMBER Parameter sets (`ff19SB` + CMAP, `ff14SB`, `phosaa19SB`, `DNA.OL15`, `DNA.OL21`, `RNA.OL3`, `RNA.Shaw`, `Lipid21`, `GAFF2`, `OPC`, `TIP3P`) and `Frcmod` overlays (including `LJEDIT` pair overrides), solvate and ionize, write `Prmtop`/`Inpcrd`/`.lib` files, and inspect or slice an `AmberTopology`.

## Classes

::: rust_simulation_tools.BornRadiiSet

::: rust_simulation_tools.ResidueTemplate

::: rust_simulation_tools.SystemBuilder

::: rust_simulation_tools.System

::: rust_simulation_tools.AmberTopology

## Functions

::: rust_simulation_tools.read_prmtop

::: rust_simulation_tools.read_inpcrd

::: rust_simulation_tools.extract_subtopology

::: rust_simulation_tools.write_lib
