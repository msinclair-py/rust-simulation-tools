//! Parameterize a ligand file (SDF or mol2) with GAFF2 atom types and AM1-BCC
//! charges, writing the result as a TRIPOS mol2 file.
//!
//! ```text
//! cargo run -p rst-antechamber --example parameterize_ligand -- <in.sdf> <out.mol2> [net_charge]
//! ```

use std::path::PathBuf;

use rst_antechamber::{AntechamberConfig, ChargeMethod};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: parameterize_ligand <in.sdf> <out.mol2> [net_charge]";
    let (input, output, net_charge) = match args.as_slice() {
        [input, output] => (input, output, 0),
        [input, output, charge] => (
            input,
            output,
            charge.parse::<i32>().map_err(|_| usage.to_string())?,
        ),
        _ => return Err(usage.into()),
    };

    let config = AntechamberConfig {
        net_charge,
        charge_method: ChargeMethod::Am1Bcc,
    };
    let result = rst_antechamber::parameterize_file(&PathBuf::from(input), &config)
        .map_err(|e| e.to_string())?;
    let mol2 = rst_antechamber::to_mol2(&result);
    rst_core::mol2::write_mol2_file(&mol2, &PathBuf::from(output))?;
    println!(
        "{} atoms, {} bonds -> {}",
        mol2.atoms.len(),
        mol2.bonds.len(),
        output
    );
    Ok(())
}
