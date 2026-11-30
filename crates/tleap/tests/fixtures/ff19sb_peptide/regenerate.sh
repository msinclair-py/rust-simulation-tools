#!/usr/bin/env bash
# Regenerate the AmberTools tleap reference for the ff19SB precedence test.
# Requires AmberTools (tleap on PATH). CI does not run this; outputs are committed.
set -euo pipefail
cd "$(dirname "$0")"
cat > leap.in <<'LEAP'
source leaprc.protein.ff19SB
m = sequence { ACE ALA SER VAL GLU LYS PHE NME }
savepdb m peptide.pdb
saveamberparm m reference.prmtop reference.inpcrd
quit
LEAP
tleap -f leap.in > leap.log
rm -f leap.in reference.inpcrd
grep -q "^Exiting LEaP: Errors = 0" leap.log
rm -f leap.log
