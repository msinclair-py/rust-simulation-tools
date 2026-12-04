#!/usr/bin/env bash
# Regenerate the tleap reference for the ff19SB peptide fixture.
# Requires AmberTools (tleap and sander on PATH). CI does not run this; outputs
# are committed. The reference is built from the saved PDB so that it and our
# prmtop are evaluated at the same coordinates.
set -euo pipefail
cd "$(dirname "$0")"
cat > leap.in <<'LEAP'
source leaprc.protein.ff19SB
m = sequence { ACE ALA SER VAL GLU LYS PHE NME }
savepdb m peptide.pdb
p = loadpdb peptide.pdb
saveamberparm p reference.prmtop reference.inpcrd
quit
LEAP
tleap -f leap.in > leap.log
grep -q "^Exiting LEaP: Errors = 0" leap.log
../sander_energies.sh reference.prmtop reference.inpcrd \
  "imin=1, maxcyc=0, ntb=0, cut=999.0, igb=0, ntpr=1" > reference.energies
rm -f leap.in leap.log reference.inpcrd
