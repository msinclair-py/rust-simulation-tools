#!/usr/bin/env bash
# Regenerate the tleap reference for the all-20-amino-acid + variants + disulfide
# + terminal caps ff19SB fixture.
# Requires AmberTools (tleap and sander on PATH). CI does not run this; outputs
# are committed.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cat > "$work/build.in" <<'LEAP'
source leaprc.protein.ff19SB
m = sequence { ACE ALA ARG ASN ASP CYS CYX GLY CYX GLN GLU HID HIE HIP ILE LEU LYS LYN MET PHE PRO SER THR TRP TYR VAL ASH GLH NME }
bond m.7.SG m.9.SG
saveamberparm m build.prmtop build.inpcrd
quit
LEAP
(cd "$work" && tleap -f build.in > build.log)
grep -q "^Exiting LEaP: Errors = 0" "$work/build.log"

# Run a brief vacuum minimization so the disulfide bond (CYX 7 - CYX 9) has a
# realistic geometry and sander single-point energies do not overflow.
cat > "$work/min.in" <<'MIN'
relax disulfide geometry
 &cntrl
  imin=1, maxcyc=100, ncyc=50,
  ntb=0, cut=999.0, igb=0,
  ntpr=50,
 /
MIN
(cd "$work" && sander -O -i min.in -p build.prmtop -c build.inpcrd -o min.out -r min.rst7)
(cd "$work" && ambpdb -p build.prmtop -c min.rst7 > relaxed.pdb)
cp "$work/relaxed.pdb" all_residues.pdb

cat > leap.in <<'LEAP'
source leaprc.protein.ff19SB
p = loadpdb all_residues.pdb
bond p.7.SG p.9.SG
saveamberparm p reference.prmtop reference.inpcrd
quit
LEAP
tleap -f leap.in > leap.log
grep -q "^Exiting LEaP: Errors = 0" leap.log
../sander_energies.sh reference.prmtop reference.inpcrd \
  "imin=1, maxcyc=0, ntb=0, cut=999.0, igb=0, ntpr=1" > reference.energies
rm -f leap.in leap.log reference.inpcrd
