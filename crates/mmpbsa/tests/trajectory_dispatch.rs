//! MM-PBSA trajectory format dispatch and FrameRange streaming parity.

use std::io::Write;
use std::path::Path;

use rst_core::selection::SubsetSelection;
use rst_core::topology::{Atom, LjTable, Topology, TopologyBuilder};
use rst_core::trajectory::{FrameRange, TrajectoryFormat};
use rst_mmpbsa::binding::{
    compute_binding_energy, compute_binding_energy_single_frame_spec,
    compute_binding_energy_with_spec, BindingConfig, BindingSpec, SolvationMethod,
    TrajectoryOptions,
};
use rst_mmpbsa::gb_energy::GbParams;
use rst_mmpbsa::sa_energy::SaParams;

fn two_residue_topology() -> Topology {
    let mut b = TopologyBuilder::new("dimer");
    b.set_lj_table(LjTable::from_rmin_half_epsilon(&[(1.7, 0.1), (1.5, 0.15)]));

    b.add_residue("REC");
    b.add_atom(Atom {
        name: "A1".into(),
        amber_type: "C".into(),
        lj_type: 0,
        charge: 0.5,
        atomic_number: 6,
        mass: 12.0,
        radius: 1.7,
        screen: 0.72,
    });

    b.add_residue("LIG");
    b.add_atom(Atom {
        name: "B1".into(),
        amber_type: "O".into(),
        lj_type: 1,
        charge: -0.5,
        atomic_number: 8,
        mass: 16.0,
        radius: 1.5,
        screen: 0.85,
    });

    b.build().unwrap()
}

fn binding_spec() -> BindingSpec {
    BindingSpec {
        receptor: SubsetSelection::Residues(vec![0]),
        ligand: SubsetSelection::Residues(vec![1]),
        allow_covalent_cuts: false,
        solvation_method: SolvationMethod::GB(GbParams::default()),
        sa_params: SaParams::default(),
    }
}

fn write_dcd(path: &Path, frames: &[Vec<[f64; 3]>]) {
    let n_atoms = frames.first().map_or(0, |f| f.len());
    let mut buf: Vec<u8> = Vec::new();
    let int = |b: &mut Vec<u8>, v: i32| b.extend_from_slice(&v.to_le_bytes());

    int(&mut buf, 84);
    buf.extend_from_slice(b"CORD");
    int(&mut buf, frames.len() as i32);
    int(&mut buf, 0);
    int(&mut buf, 1);
    for _ in 0..6 {
        int(&mut buf, 0);
    }
    buf.extend_from_slice(&0.002f32.to_le_bytes());
    int(&mut buf, 0); // no unit cell
    buf.extend_from_slice(&[0u8; 32]);
    int(&mut buf, 24);
    int(&mut buf, 84);

    int(&mut buf, 84);
    int(&mut buf, 1);
    buf.extend_from_slice(&[b' '; 80]);
    int(&mut buf, 84);

    int(&mut buf, 4);
    int(&mut buf, n_atoms as i32);
    int(&mut buf, 4);

    for frame in frames {
        for dim in 0..3 {
            int(&mut buf, 4 * n_atoms as i32);
            for p in frame {
                buf.extend_from_slice(&(p[dim] as f32).to_le_bytes());
            }
            int(&mut buf, 4 * n_atoms as i32);
        }
    }

    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&buf))
        .expect("write DCD");
}

fn write_mdcrd(path: &Path, frames: &[Vec<[f64; 3]>]) {
    let mut out = String::from("test mdcrd\n");
    for frame in frames {
        let mut count = 0usize;
        for atom in frame {
            for &coord in atom {
                out.push_str(&format!("{:8.3}", coord));
                count += 1;
                if count.is_multiple_of(10) {
                    out.push('\n');
                }
            }
        }
        if !count.is_multiple_of(10) {
            out.push('\n');
        }
    }
    std::fs::write(path, out).expect("write mdcrd");
}

#[test]
fn omitted_format_auto_dispatches_extensions_and_matches_frame_subsets() {
    let dir = std::env::temp_dir().join(format!("rst_mmpbsa_traj_dispatch_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let top = two_residue_topology();
    let spec = binding_spec();

    // 5 frames with distinct receptor-ligand separations so each frame has a unique delta_total.
    let frames: Vec<Vec<[f64; 3]>> = (0..5)
        .map(|i| vec![[0.0, 0.0, 0.0], [3.5 + i as f64, 0.0, 0.0]])
        .collect();

    let dcd_lower = dir.join("traj.dcd");
    let dcd_upper = dir.join("TRAJ.DCD");
    let mdcrd = dir.join("traj.mdcrd");
    let crd = dir.join("traj.crd");
    let numbered = dir.join("_MMPBSA_complex.mdcrd.0");
    let unknown = dir.join("traj.xtc");

    write_dcd(&dcd_lower, &frames);
    write_dcd(&dcd_upper, &frames);
    write_mdcrd(&mdcrd, &frames);
    write_mdcrd(&crd, &frames);
    write_mdcrd(&numbered, &frames);
    std::fs::write(&unknown, b"not a trajectory").unwrap();

    let ref_f1 = compute_binding_energy_single_frame_spec(&top, &frames[1], &spec).unwrap();
    let ref_f3 = compute_binding_energy_single_frame_spec(&top, &frames[3], &spec).unwrap();

    let opts = TrajectoryOptions {
        format: TrajectoryFormat::Auto { has_box: false },
        range: FrameRange {
            start: 1,
            end: Some(5),
            stride: 2,
        },
    };

    for path in [&dcd_lower, &dcd_upper, &mdcrd, &crd, &numbered] {
        let res = compute_binding_energy_with_spec(&top, path, &spec, &opts)
            .unwrap_or_else(|e| panic!("failed for {}: {e}", path.display()));
        assert_eq!(res.frames.len(), 2, "path {}", path.display());
        assert!(
            (res.frames[0].delta_total - ref_f1.delta_total).abs() < 1e-4,
            "frame 1 mismatch for {}",
            path.display()
        );
        assert!(
            (res.frames[1].delta_total - ref_f3.delta_total).abs() < 1e-4,
            "frame 3 mismatch for {}",
            path.display()
        );
    }

    // BindingConfig::default() also auto-dispatches .DCD when trajectory_format is omitted
    let default_cfg = BindingConfig {
        receptor_residues: vec![0],
        ligand_residues: vec![1],
        start_frame: 1,
        end_frame: 5,
        stride: 2,
        ..BindingConfig::default()
    };
    let res_default = compute_binding_energy(&top, &dcd_upper, &default_cfg).unwrap();
    assert_eq!(res_default.frames.len(), 2);
    assert!((res_default.frames[0].delta_total - ref_f1.delta_total).abs() < 1e-4);

    // Explicit format overrides extension; unknown path with omitted format errors.
    let err = compute_binding_energy_with_spec(&top, &unknown, &spec, &opts).unwrap_err();
    assert!(
        err.to_string().contains("Unsupported trajectory format"),
        "unexpected error: {err}"
    );

    let explicit_dcd = TrajectoryOptions {
        format: TrajectoryFormat::Dcd,
        ..opts
    };
    let res = compute_binding_energy_with_spec(&top, &dcd_upper, &spec, &explicit_dcd).unwrap();
    assert_eq!(res.frames.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
