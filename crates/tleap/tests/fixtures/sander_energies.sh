#!/usr/bin/env bash
# Usage: sander_energies.sh <prmtop> <inpcrd> "<cntrl settings>"
# Prints sander's single-point energy terms in the reference.energies format
# read by tests/ambertools_oracle.rs. Requires AmberTools (sander on PATH).
set -euo pipefail
prmtop=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
inpcrd=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
cntrl=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf 'single point\n &cntrl\n  %s,\n /\n' "$cntrl" > "$work/sp.in"
(cd "$work" && sander -O -i sp.in -p "$prmtop" -c "$inpcrd" -o sp.out)
if grep -q '= *\*\*\*' "$work/sp.out"; then
  echo "sander printed an overflowed energy (atoms overlap?):" >&2
  grep -A6 "NSTEP       ENERGY" "$work/sp.out" | head -8 >&2
  exit 1
fi
version=$(grep -m1 -oE 'Amber [0-9]+ SANDER' "$work/sp.out")
echo "# $version single point; &cntrl $cntrl"
# First energy block: from the line after the NSTEP values to a blank line.
awk '/NSTEP       ENERGY/ {f=1; skip=2; next}
     f && skip { skip--; next }
     f && NF == 0 { exit }
     f' "$work/sp.out" \
  | sed -E 's/([0-9])  +/\1\n/g' | sed -E 's/^ +//; s/ +=/ =/; s/= +/= /'
