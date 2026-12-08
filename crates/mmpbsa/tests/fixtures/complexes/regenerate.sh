#!/usr/bin/env bash
# Regenerates the 3 compact MM-PBSA/GBSA validation complexes using AmberTools
# (tleap, antechamber, parmchk2, sander):
#   1. protein_protein: 7-res anionic peptide + 6-res cationic peptide
#   2. neutral_ligand:  8-res hydrophobic peptide + neutral aspirin (GAFF2/AM1-BCC)
#   3. charged_ligand:  8-res cationic peptide + anionic benzoate (-1, GAFF2/AM1-BCC)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
ASPIRIN_SDF="$REPO_ROOT/crates/tleap/tests/fixtures/gaff2_ligand/aspirin.sdf"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

cat > "$TMPDIR/min.in" << 'EOF'
minimize complex in GB to form clean interface
 &cntrl
  imin=1, maxcyc=200, ncyc=50, ntb=0, cut=999.0,
  igb=2, saltcon=0.15, ntxo=1,
 /
EOF

# ---------------------------------------------------------------------------
# 1. protein_protein
# ---------------------------------------------------------------------------
mkdir -p "$TMPDIR/pp" "$SCRIPT_DIR/protein_protein"
(
  cd "$TMPDIR/pp"
  cat > leap.in << 'EOF'
source leaprc.protein.ff19SB
set default PBRadii mbondi2
rec = sequence { ACE ALA GLU LEU ASP PHE NME }
lig = sequence { ACE LYS VAL ARG ALA NME }
translate lig { 0.0 6.5 0.0 }
com = combine { rec lig }
saveamberparm rec receptor.prmtop receptor.inpcrd
saveamberparm lig ligand.prmtop ligand.inpcrd
saveamberparm com complex.prmtop complex_init.inpcrd
quit
EOF
  tleap -f leap.in > leap.log 2>&1
  sander -O -i "$TMPDIR/min.in" -p complex.prmtop -c complex_init.inpcrd -o min.out -r complex.inpcrd
  cp complex.prmtop receptor.prmtop ligand.prmtop complex.inpcrd "$SCRIPT_DIR/protein_protein/"
)

# ---------------------------------------------------------------------------
# 2. neutral_ligand (receptor peptide + neutral aspirin)
# ---------------------------------------------------------------------------
mkdir -p "$TMPDIR/nl" "$SCRIPT_DIR/neutral_ligand"
(
  cd "$TMPDIR/nl"
  antechamber -i "$ASPIRIN_SDF" -fi sdf -o lig.mol2 -fo mol2 -c bcc -nc 0 -at gaff2 -rn LIG -s 0
  parmchk2 -i lig.mol2 -f mol2 -o lig.frcmod -s gaff2
  cat > leap.in << 'EOF'
source leaprc.protein.ff19SB
source leaprc.gaff2
set default PBRadii mbondi2
loadamberparams lig.frcmod
rec = sequence { ACE ALA TRP LEU VAL PHE ALA NME }
lig = loadmol2 lig.mol2
translate lig { 8.0 5.0 0.0 }
com = combine { rec lig }
saveamberparm rec receptor.prmtop receptor.inpcrd
saveamberparm lig ligand.prmtop ligand.inpcrd
saveamberparm com complex.prmtop complex_init.inpcrd
quit
EOF
  tleap -f leap.in > leap.log 2>&1
  sander -O -i "$TMPDIR/min.in" -p complex.prmtop -c complex_init.inpcrd -o min.out -r complex.inpcrd
  cp complex.prmtop receptor.prmtop ligand.prmtop complex.inpcrd "$SCRIPT_DIR/neutral_ligand/"
)

# ---------------------------------------------------------------------------
# 3. charged_ligand (cationic peptide + anionic benzoate, net charge -1)
# ---------------------------------------------------------------------------
mkdir -p "$TMPDIR/cl" "$SCRIPT_DIR/charged_ligand"
(
  cd "$TMPDIR/cl"
  cat > benzoate.sdf << 'EOF'
benzoate
  generated

 14 14  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.3950    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.0925    1.2081    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.3950    2.4162    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    2.4162    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6975    1.2081    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500   -1.3000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.0000   -1.3000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.1250   -2.3825    0.0000 O   0  5  0  0  0  0  0  0  0  0  0  0
    1.9350   -0.9353    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    3.1725    1.2081    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.9350    3.3515    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5400    3.3515    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -1.7775    1.2081    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0  0  0  0
  2  3  1  0  0  0  0
  3  4  2  0  0  0  0
  4  5  1  0  0  0  0
  5  6  2  0  0  0  0
  6  1  1  0  0  0  0
  1  7  1  0  0  0  0
  7  8  2  0  0  0  0
  7  9  1  0  0  0  0
  2 10  1  0  0  0  0
  3 11  1  0  0  0  0
  4 12  1  0  0  0  0
  5 13  1  0  0  0  0
  6 14  1  0  0  0  0
M  CHG  1   9  -1
M  END
$$$$
EOF
  antechamber -i benzoate.sdf -fi sdf -o lig.mol2 -fo mol2 -c bcc -nc -1 -at gaff2 -rn BZO -s 0
  parmchk2 -i lig.mol2 -f mol2 -o lig.frcmod -s gaff2
  cat > leap.in << 'EOF'
source leaprc.protein.ff19SB
source leaprc.gaff2
set default PBRadii mbondi2
loadamberparams lig.frcmod
rec = sequence { ACE ALA LYS VAL ARG LEU ALA NME }
lig = loadmol2 lig.mol2
translate lig { 8.0 5.0 0.0 }
com = combine { rec lig }
saveamberparm rec receptor.prmtop receptor.inpcrd
saveamberparm lig ligand.prmtop ligand.inpcrd
saveamberparm com complex.prmtop complex_init.inpcrd
quit
EOF
  tleap -f leap.in > leap.log 2>&1
  sander -O -i "$TMPDIR/min.in" -p complex.prmtop -c complex_init.inpcrd -o min.out -r complex.inpcrd
  cp complex.prmtop receptor.prmtop ligand.prmtop complex.inpcrd "$SCRIPT_DIR/charged_ligand/"
)

echo "Regenerated all 3 MM-PBSA validation complexes."
