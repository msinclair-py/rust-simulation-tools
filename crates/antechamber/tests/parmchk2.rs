//! Tests for standalone Empirical parameter fallback (`parmchk2`-equivalent)
//! in `rst-antechamber`.

use std::path::{Path, PathBuf};

use rst_antechamber::{
    generate_frcmod, parameterize_file, parameterize_sdf, AntechamberConfig, ChargeMethod,
    Parmchk2Config,
};
use rst_core::forcefield::{data::GAFF2_DAT, frcmod::parse_frcmod, parm_dat::parse_parm_dat};

fn fixture_sdf(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ligands")
        .join(format!("{name}.sdf"))
}

#[test]
fn native_gaff2_ligand_requires_no_fallback_terms() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/antechamber_validation/methanol.sdf");
    let ac = parameterize_file(
        &path,
        &AntechamberConfig {
            net_charge: 0,
            charge_method: ChargeMethod::Gasteiger,
            optimize_geometry: false,
        },
    )
    .unwrap();

    let res = generate_frcmod(&ac.molecule, &Parmchk2Config::default()).unwrap();
    assert!(!res.has_attn);
    assert!(
        res.terms.is_empty(),
        "methanol should need no fallback terms, got: {:?}",
        res.terms
    );
    assert_eq!(res.max_penalty, 0.0);
}

#[test]
fn fallback_ligands_estimate_all_missing_terms_and_roundtrip_frcmod() {
    let base = parse_parm_dat(GAFF2_DAT).unwrap();

    let cases = [
        ("acetaminophen", 0),
        ("benzenesulfonamide", 0),
        ("methanesulfonamide", 0),
        ("indole", 0),
        ("pyridone_2", 0),
        ("guanidinium", 1),
        ("thiophene", 0),
    ];

    for (name, net_charge) in cases {
        let sdf_path = fixture_sdf(name);
        let ac = parameterize_file(
            &sdf_path,
            &AntechamberConfig {
                net_charge,
                charge_method: ChargeMethod::Gasteiger,
                optimize_geometry: false,
            },
        )
        .unwrap_or_else(|e| panic!("[{name}] antechamber failed: {e}"));

        let res = generate_frcmod(&ac.molecule, &Parmchk2Config::default())
            .unwrap_or_else(|e| panic!("[{name}] generate_frcmod failed: {e}"));

        assert!(
            !res.has_attn,
            "[{name}] unexpected ATTN terms: {:?}",
            res.terms
        );

        // Serialize to .frcmod and re-parse with rst-core's frcmod parser
        let frcmod_text = res.to_frcmod_string();
        let reparsed = parse_frcmod(&frcmod_text)
            .unwrap_or_else(|e| panic!("[{name}] parse_frcmod failed: {e}\n{frcmod_text}"));

        let mut merged = base.clone();
        merged.overlay(&reparsed);

        // Verify every bond, angle, and proper dihedral in the molecule is now covered
        let mol = &ac.molecule;
        let n = mol.atoms.len();
        let mut adj = vec![Vec::new(); n];
        for b in &mol.bonds {
            adj[b.atom1].push(b.atom2);
            adj[b.atom2].push(b.atom1);
            let t1 = &mol.atoms[b.atom1].gaff2_type;
            let t2 = &mol.atoms[b.atom2].gaff2_type;
            let bp = merged
                .bond(t1, t2)
                .unwrap_or_else(|| panic!("[{name}] missing bond {t1}-{t2} after fallback"));
            assert!(bp.force_constant > 0.0 && bp.eq_length > 0.5);
        }
        for j in 0..n {
            for a in 0..adj[j].len() {
                for b in (a + 1)..adj[j].len() {
                    let i = adj[j][a];
                    let k = adj[j][b];
                    let (t1, t2, t3) = (
                        &mol.atoms[i].gaff2_type,
                        &mol.atoms[j].gaff2_type,
                        &mol.atoms[k].gaff2_type,
                    );
                    let ap = merged.angle(t1, t2, t3).unwrap_or_else(|| {
                        panic!("[{name}] missing angle {t1}-{t2}-{t3} after fallback")
                    });
                    assert!(ap.force_constant > 0.0 && ap.eq_angle > 30.0);
                }
            }
        }
        for b in &mol.bonds {
            let (j, k) = (b.atom1, b.atom2);
            for &i in &adj[j] {
                if i == k {
                    continue;
                }
                for &l in &adj[k] {
                    if l == j || l == i {
                        continue;
                    }
                    let (t1, t2, t3, t4) = (
                        &mol.atoms[i].gaff2_type,
                        &mol.atoms[j].gaff2_type,
                        &mol.atoms[k].gaff2_type,
                        &mol.atoms[l].gaff2_type,
                    );
                    assert!(
                        merged.dihedral(t1, t2, t3, t4).is_some(),
                        "[{name}] missing dihedral {t1}-{t2}-{t3}-{t4} after fallback"
                    );
                }
            }
        }
    }
}

#[test]
fn attn_terms_fail_fast_by_default_and_succeed_with_allow_attn() {
    let borane_sdf = "\
borane
     RDKit          3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 B   0  0  0  0  0  0  0  0  0  0  0  0
    1.1900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5950    1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5950   -1.0306    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
M  END
$$$$
";
    let mut ac = parameterize_sdf(
        borane_sdf,
        &AntechamberConfig {
            net_charge: 0,
            charge_method: ChargeMethod::Gasteiger,
            optimize_geometry: false,
        },
    )
    .unwrap();
    ac.molecule.atoms[0].gaff2_type = "du".to_string();

    // Default (allow_attn = false) must fail fast
    let err = generate_frcmod(&ac.molecule, &Parmchk2Config::default()).unwrap_err();
    assert!(
        err.contains("ATTN"),
        "Expected ATTN fail-fast error message, got: {err}"
    );

    // Explicit allow_attn = true succeeds and marks ATTN
    let res = generate_frcmod(&ac.molecule, &Parmchk2Config { allow_attn: true }).unwrap();
    assert!(res.has_attn);
    assert!(res.terms.iter().any(|t| t.attn));
    let frcmod_text = res.to_frcmod_string();
    assert!(
        frcmod_text.contains("ATTN, need revision"),
        "Expected 'ATTN, need revision' in frcmod:\n{frcmod_text}"
    );
}

#[test]
fn parmchk2_output_is_deterministic_across_repeated_runs() {
    for name in ["indole", "pyridone_2", "acetaminophen"] {
        let ac = parameterize_file(
            &fixture_sdf(name),
            &AntechamberConfig {
                net_charge: 0,
                charge_method: ChargeMethod::Gasteiger,
                optimize_geometry: false,
            },
        )
        .unwrap();
        let first = generate_frcmod(&ac.molecule, &Parmchk2Config::default())
            .unwrap()
            .to_frcmod_string();
        for _ in 0..5 {
            let next = generate_frcmod(&ac.molecule, &Parmchk2Config::default())
                .unwrap()
                .to_frcmod_string();
            assert_eq!(first, next, "[{name}] non-deterministic frcmod output");
        }
    }
}

#[test]
fn standalone_parmchk2_matches_ambertools_oracle() {
    let parmchk2 = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join("parmchk2"))
            .find(|p| p.is_file())
    });
    let Some(parmchk2) = parmchk2 else {
        assert!(
            std::env::var_os("RST_REQUIRE_AMBERTOOLS").is_none(),
            "RST_REQUIRE_AMBERTOOLS is set but parmchk2 not found on PATH"
        );
        eprintln!("skipping: parmchk2 not on PATH (AmberTools not installed)");
        return;
    };

    let dir = std::env::temp_dir().join(format!("rst_ac_parmchk2_oracle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (name, net_charge) in [
        ("acetaminophen", 0),
        ("benzenesulfonamide", 0),
        ("methanesulfonamide", 0),
        ("indole", 0),
        ("pyridone_2", 0),
        ("guanidinium", 1),
    ] {
        let sdf_path = fixture_sdf(name);
        let mol2_path = dir.join(format!("{name}.mol2"));
        let ref_frcmod_path = dir.join(format!("{name}_ref.frcmod"));

        let cfg = AntechamberConfig {
            net_charge,
            charge_method: ChargeMethod::Gasteiger,
            optimize_geometry: false,
        };
        rst_antechamber::parameterize_file_to_mol2(&sdf_path, &mol2_path, &cfg).unwrap();

        let status = std::process::Command::new(&parmchk2)
            .args([
                "-i",
                mol2_path.to_str().unwrap(),
                "-f",
                "mol2",
                "-o",
                ref_frcmod_path.to_str().unwrap(),
                "-s",
                "2",
            ])
            .status()
            .expect("spawn parmchk2");
        assert!(status.success(), "[{name}] parmchk2 failed");

        let ref_text = std::fs::read_to_string(&ref_frcmod_path).unwrap();
        let ref_params = parse_frcmod(&ref_text).unwrap();
        let ref_has_attn = ref_text.contains("ATTN, need revision");

        let ours = rst_antechamber::generate_frcmod_from_file(
            &mol2_path,
            &Parmchk2Config {
                allow_attn: ref_has_attn,
            },
        )
        .unwrap_or_else(|e| panic!("[{name}] generate_frcmod_from_file failed: {e}"));

        assert_eq!(
            ours.has_attn, ref_has_attn,
            "[{name}] ATTN mismatch vs parmchk2"
        );

        // Every bond/angle/dihedral/improper estimated by parmchk2 must also be
        // covered by ours with physically consistent parameter values and finite
        // non-negative penalty scores.
        for term in &ours.terms {
            assert!(
                term.penalty.is_finite() && term.penalty >= 0.0,
                "[{name}] invalid penalty score for {:?}: {}",
                term.atom_types,
                term.penalty
            );
        }
        for bp in ref_params.all_bonds() {
            let ours_bp = ours.params.bond(&bp.type1, &bp.type2).unwrap_or_else(|| {
                panic!(
                    "[{name}] missing bond {}-{} that parmchk2 emitted",
                    bp.type1, bp.type2
                )
            });
            assert!(
                (ours_bp.eq_length - bp.eq_length).abs() < 0.15,
                "[{name}] bond {}-{} r_eq mismatch: ours={:.3} vs parmchk2={:.3}",
                bp.type1,
                bp.type2,
                ours_bp.eq_length,
                bp.eq_length
            );
            assert!(
                ours_bp.force_constant > 0.0
                    && (ours_bp.force_constant - bp.force_constant).abs()
                        <= 0.5 * bp.force_constant + 50.0,
                "[{name}] bond {}-{} k mismatch: ours={:.2} vs parmchk2={:.2}",
                bp.type1,
                bp.type2,
                ours_bp.force_constant,
                bp.force_constant
            );
        }
        for ap in ref_params.all_angles() {
            let ours_ap = ours
                .params
                .angle(&ap.type1, &ap.type2, &ap.type3)
                .unwrap_or_else(|| {
                    panic!(
                        "[{name}] missing angle {}-{}-{} that parmchk2 emitted",
                        ap.type1, ap.type2, ap.type3
                    )
                });
            assert!(
                (ours_ap.eq_angle - ap.eq_angle).abs() < 15.0,
                "[{name}] angle {}-{}-{} theta_eq mismatch: ours={:.2} vs parmchk2={:.2}",
                ap.type1,
                ap.type2,
                ap.type3,
                ours_ap.eq_angle,
                ap.eq_angle
            );
            assert!(
                ours_ap.force_constant > 0.0
                    && (ours_ap.force_constant - ap.force_constant).abs()
                        <= 0.5 * ap.force_constant + 25.0,
                "[{name}] angle {}-{}-{} k mismatch: ours={:.2} vs parmchk2={:.2}",
                ap.type1,
                ap.type2,
                ap.type3,
                ours_ap.force_constant,
                ap.force_constant
            );
        }
        for dp in ref_params.all_dihedrals() {
            let ours_dp = ours
                .params
                .dihedral(&dp.type1, &dp.type2, &dp.type3, &dp.type4)
                .unwrap_or_else(|| {
                    panic!(
                        "[{name}] missing dihedral {}-{}-{}-{} that parmchk2 emitted",
                        dp.type1, dp.type2, dp.type3, dp.type4
                    )
                });
            assert!(
                !ours_dp.terms.is_empty() && ours_dp.divider > 0.0,
                "[{name}] dihedral {}-{}-{}-{} has invalid Fourier terms",
                dp.type1,
                dp.type2,
                dp.type3,
                dp.type4
            );
            for t in &ours_dp.terms {
                assert!(
                    t.periodicity.abs() >= 1.0 && t.force_constant.is_finite(),
                    "[{name}] dihedral {}-{}-{}-{} invalid term: {t:?}",
                    dp.type1,
                    dp.type2,
                    dp.type3,
                    dp.type4
                );
            }
        }
        for ip in ref_params.all_impropers() {
            let ours_ip = ours
                .params
                .improper(&ip.type1, &ip.type2, &ip.type3, &ip.type4)
                .unwrap_or_else(|| {
                    panic!(
                        "[{name}] missing improper {}-{}-{}-{} that parmchk2 emitted",
                        ip.type1, ip.type2, ip.type3, ip.type4
                    )
                });
            assert!(
                (ours_ip.phase - ip.phase).abs() < 1.0
                    && (ours_ip.periodicity - ip.periodicity).abs() < 1e-6
                    && ours_ip.force_constant > 0.0,
                "[{name}] improper {}-{}-{}-{} mismatch: ours=({:.2}, {:.1}, {:.1}) vs parmchk2=({:.2}, {:.1}, {:.1})",
                ip.type1,
                ip.type2,
                ip.type3,
                ip.type4,
                ours_ip.force_constant,
                ours_ip.phase,
                ours_ip.periodicity,
                ip.force_constant,
                ip.phase,
                ip.periodicity
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
