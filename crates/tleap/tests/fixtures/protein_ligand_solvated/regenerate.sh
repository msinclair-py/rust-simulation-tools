#!/usr/bin/env bash
# Regenerate the tleap reference for the combined protein (ff19SB) + GAFF2
# ligand + OPC water + Na+/Cl- salt fixture.
# Requires AmberTools (tleap and sander on PATH). CI does not run this; outputs
# are committed.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp ../gaff2_ligand/aspirin.mol2 "$work/aspirin.mol2"
cat > "$work/build.in" <<'LEAP'
source leaprc.protein.ff19SB
source leaprc.gaff2
source leaprc.water.opc
p = sequence { ACE ALA VAL GLU LYS NME }
LIG = loadmol2 aspirin.mol2
saveoff LIG aspirin.lib
translate LIG { 0.0 0.0 8.0 }
m = combine { p LIG }
addions m Na+ 2 Cl- 2
solvatebox m OPCBOX 6.5
savepdb m raw.pdb
saveamberparm m build.prmtop build.inpcrd
quit
LEAP
(cd "$work" && tleap -f build.in > build.log)
grep -q "^Exiting LEaP: Errors = 0" "$work/build.log"

cp "$work/aspirin.lib" aspirin.lib

# Extract orthorhombic box dimensions from build.inpcrd, rounding each edge up
# to an even 2^a*3^b*5^c integer so sander selects an even PME NFFT and
# tleap's +L/2 coordinate shift on `set m box` lands on an exact PME grid point.
read -r bx by bz < <(python3 -c '
import math, sys
def next_even_nfft(x):
    n = max(2, math.ceil(x))
    while True:
        if n % 2 == 0:
            m = n
            for p in (2, 3, 5):
                while m % p == 0: m //= p
            if m == 1: return n
        n += 1
vals = [float(v) for v in open(sys.argv[1]).readlines()[-1].split()[:3]]
print(" ".join(f"{next_even_nfft(v):.3f}" for v in vals))
' "$work/build.inpcrd")

printf "CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n" "$bx" "$by" "$bz" > complex.pdb
grep -v '^CRYST1' "$work/raw.pdb" >> complex.pdb
box=$(awk '/^CRYST1/ {print $2, $3, $4; exit}' complex.pdb)

cat > leap.in <<LEAP
source leaprc.protein.ff19SB
source leaprc.gaff2
source leaprc.water.opc
loadoff aspirin.lib
m = loadpdb complex.pdb
set m box { $box }
saveamberparm m reference.prmtop reference.inpcrd
quit
LEAP
tleap -f leap.in > leap.log
grep -q "^Exiting LEaP: Errors = 0" leap.log
../sander_energies.sh reference.prmtop reference.inpcrd \
  "imin=1, maxcyc=0, ntb=1, cut=7.0, ntpr=1" > reference.energies
rm -f leap.in leap.log reference.inpcrd
