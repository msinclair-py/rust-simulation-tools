#!/usr/bin/env bash
# Regenerate the tleap reference for the solvated ff19SB peptide fixture.
# Requires AmberTools (tleap and sander on PATH). CI does not run this; outputs
# are committed.
#
# solvated.pdb is built by our own SystemBuilder (the build_prmtop example):
# the ff19SB peptide in OPC with a 6 Å buffer, neutralized, 0.15 M NaCl.
# tleap then parameterizes that same structure, so this checks our
# parameterization and prmtop output for a periodic, solvated system; water
# and ion placement are ours and not compared (ADR 0003). cut=7 because
# sander needs cut + 2 Å skin below half the shortest box edge.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cargo run -q -p rst-tleap --example build_prmtop -- \
  ../ff19sb_peptide/peptide.pdb "$work/solvated" --solvate 6 --salt 0.15
cp "$work/solvated.pdb" solvated.pdb
box=$(awk '/^CRYST1/ {print $2, $3, $4; exit}' solvated.pdb)
cat > leap.in <<LEAP
source leaprc.protein.ff19SB
source leaprc.water.opc
m = loadpdb solvated.pdb
set m box { $box }
saveamberparm m reference.prmtop reference.inpcrd
quit
LEAP
tleap -f leap.in > leap.log
grep -q "^Exiting LEaP: Errors = 0" leap.log
../sander_energies.sh reference.prmtop reference.inpcrd \
  "imin=1, maxcyc=0, ntb=1, cut=7.0, ntpr=1" > reference.energies
rm -f leap.in leap.log reference.inpcrd
