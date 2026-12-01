//! Build an ff19SB system from a PDB and write `<out>.prmtop`, `<out>.inpcrd`
//! and `<out>.pdb`.
//!
//! ```text
//! cargo run -p rst-tleap --example build_prmtop -- <in.pdb> <out> [--solvate BUFFER_A] [--salt MOLAR]
//! ```
//!
//! `--solvate` adds an OPC water box with the given buffer (Å); `--salt`
//! (needs `--solvate`) neutralizes and adds NaCl at the given concentration.

use std::path::PathBuf;

use rst_tleap::SystemBuilder;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: build_prmtop <in.pdb> <out> [--solvate BUFFER_A] [--salt MOLAR]";
    let [input, out, flags @ ..] = args.as_slice() else {
        return Err(usage.into());
    };
    let mut solvate: Option<f64> = None;
    let mut salt: Option<f64> = None;
    for pair in flags.chunks(2) {
        let value = |v: Option<&String>| -> Result<f64, String> {
            v.and_then(|v| v.parse().ok())
                .ok_or_else(|| usage.to_string())
        };
        match pair[0].as_str() {
            "--solvate" => solvate = Some(value(pair.get(1))?),
            "--salt" => salt = Some(value(pair.get(1))?),
            _ => return Err(usage.into()),
        }
    }
    if salt.is_some() && solvate.is_none() {
        return Err("--salt needs --solvate".into());
    }

    let mut builder = SystemBuilder::new();
    builder.load_protein_ff19sb()?;
    if solvate.is_some() {
        builder.load_water_opc()?;
    }
    let mut system = builder.load_pdb(&PathBuf::from(input))?;
    if let Some(buffer) = solvate {
        builder.solvate_box(&mut system, buffer, 1.0)?;
    }
    if let Some(molar) = salt {
        builder.add_salt(&mut system, "Na+", "Cl-", molar)?;
    }

    let out = PathBuf::from(out);
    builder.write_prmtop(&system, &out.with_extension("prmtop"))?;
    builder.write_inpcrd(&system, &out.with_extension("inpcrd"))?;
    builder.write_pdb(&system, &out.with_extension("pdb"))?;
    println!(
        "{} atoms, {} residues -> {}.{{prmtop,inpcrd,pdb}}",
        system.n_atoms(),
        system.n_residues(),
        out.display()
    );
    Ok(())
}
