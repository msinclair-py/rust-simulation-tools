//! Kabsch alignment algorithm for trajectory processing.

use nalgebra;
use rayon::prelude::*;

/// Minimum `n_frames * n_atoms` work before dispatching Kabsch alignment across Rayon threads.
const PARALLEL_WORK_THRESHOLD: usize = 25_000;

/// Compute centroid of a set of 3D points.
#[inline]
pub fn compute_centroid(points: &[[f64; 3]]) -> [f64; 3] {
    if points.is_empty() {
        return [0.0; 3];
    }
    let inv_n = 1.0 / (points.len() as f64);
    let mut sum = [0.0; 3];
    for p in points {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n]
}

#[inline]
fn compute_centroid_indexed(frame: &[[f64; 3]], indices: &[usize]) -> [f64; 3] {
    if indices.is_empty() {
        return [0.0; 3];
    }
    let inv_n = 1.0 / (indices.len() as f64);
    let mut sum = [0.0; 3];
    for &idx in indices {
        let p = frame[idx];
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n]
}

#[inline]
fn rotation_from_covariance(h: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], String> {
    let mat = nalgebra::Matrix3::new(
        h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], h[2][0], h[2][1], h[2][2],
    );

    let svd = nalgebra::SVD::new(mat, true, true);
    let u = svd
        .u
        .ok_or_else(|| "SVD decomposition failed: no U matrix".to_string())?;
    let v_t = svd
        .v_t
        .ok_or_else(|| "SVD decomposition failed: no V^T matrix".to_string())?;
    let v = v_t.transpose();
    let mut r = v * u.transpose();

    if r.determinant() < 0.0 {
        let mut v_corrected = v;
        for i in 0..3 {
            v_corrected[(i, 2)] *= -1.0;
        }
        r = v_corrected * u.transpose();
    }

    Ok([
        [r[(0, 0)], r[(0, 1)], r[(0, 2)]],
        [r[(1, 0)], r[(1, 1)], r[(1, 2)]],
        [r[(2, 0)], r[(2, 1)], r[(2, 2)]],
    ])
}

/// Compute Kabsch rotation matrix.
/// Takes mobile points, mobile centroid, and pre-centered reference points.
#[inline]
pub fn compute_kabsch_rotation(
    mobile: &[[f64; 3]],
    mobile_centroid: &[f64; 3],
    ref_centered: &[[f64; 3]],
) -> Result<[[f64; 3]; 3], String> {
    let mut h = [[0.0f64; 3]; 3];
    let n = mobile.len();

    for k in 0..n {
        let m_centered = [
            mobile[k][0] - mobile_centroid[0],
            mobile[k][1] - mobile_centroid[1],
            mobile[k][2] - mobile_centroid[2],
        ];
        let rc = ref_centered[k];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += m_centered[i] * rc[j];
            }
        }
    }

    rotation_from_covariance(h)
}

#[inline]
fn compute_kabsch_rotation_indexed(
    frame: &[[f64; 3]],
    align_indices: &[usize],
    mobile_centroid: &[f64; 3],
    ref_centered: &[[f64; 3]],
) -> Result<[[f64; 3]; 3], String> {
    let mut h = [[0.0f64; 3]; 3];

    for (k, &idx) in align_indices.iter().enumerate() {
        let p = frame[idx];
        let m_centered = [
            p[0] - mobile_centroid[0],
            p[1] - mobile_centroid[1],
            p[2] - mobile_centroid[2],
        ];
        let rc = ref_centered[k];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += m_centered[i] * rc[j];
            }
        }
    }

    rotation_from_covariance(h)
}

#[inline]
fn should_parallelize(n_frames: usize, n_atoms: usize) -> bool {
    n_frames > 1 && n_frames.saturating_mul(n_atoms) >= PARALLEL_WORK_THRESHOLD
}

struct PreparedReference<'a> {
    align_indices: &'a [usize],
    centroid: [f64; 3],
    centered: Vec<[f64; 3]>,
}

impl<'a> PreparedReference<'a> {
    fn new(reference: &[[f64; 3]], align_indices: &'a [usize]) -> Self {
        let centroid = compute_centroid_indexed(reference, align_indices);
        let centered = align_indices
            .iter()
            .map(|&idx| {
                let p = reference[idx];
                [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]]
            })
            .collect();
        Self {
            align_indices,
            centroid,
            centered,
        }
    }

    fn frame_transform(&self, frame: &[[f64; 3]]) -> Result<([f64; 3], [[f64; 3]; 3]), String> {
        let mobile_centroid = compute_centroid_indexed(frame, self.align_indices);
        let rotation = compute_kabsch_rotation_indexed(
            frame,
            self.align_indices,
            &mobile_centroid,
            &self.centered,
        )?;
        Ok((mobile_centroid, rotation))
    }

    fn align_frame_into(&self, src: &[[f64; 3]], dst: &mut [[f64; 3]]) -> Result<(), String> {
        let (mobile_centroid, rotation) = self.frame_transform(src)?;
        for (dst_p, &src_p) in dst.iter_mut().zip(src.iter()) {
            *dst_p = apply_transform(src_p, &mobile_centroid, &rotation, &self.centroid);
        }
        Ok(())
    }

    fn align_frame_in_place(&self, frame: &mut [[f64; 3]]) -> Result<(), String> {
        let (mobile_centroid, rotation) = self.frame_transform(frame)?;
        for p in frame.iter_mut() {
            *p = apply_transform(*p, &mobile_centroid, &rotation, &self.centroid);
        }
        Ok(())
    }
}

#[inline]
fn apply_transform(
    p: [f64; 3],
    mobile_centroid: &[f64; 3],
    rotation: &[[f64; 3]; 3],
    ref_centroid: &[f64; 3],
) -> [f64; 3] {
    let c0 = p[0] - mobile_centroid[0];
    let c1 = p[1] - mobile_centroid[1];
    let c2 = p[2] - mobile_centroid[2];
    [
        rotation[0][0] * c0 + rotation[0][1] * c1 + rotation[0][2] * c2 + ref_centroid[0],
        rotation[1][0] * c0 + rotation[1][1] * c1 + rotation[1][2] * c2 + ref_centroid[1],
        rotation[2][0] * c0 + rotation[2][1] * c1 + rotation[2][2] * c2 + ref_centroid[2],
    ]
}

fn validate_flat_inputs(
    coords_len: usize,
    n_atoms: usize,
    reference: &[[f64; 3]],
    align_indices: &[usize],
) -> Result<usize, String> {
    if reference.len() != n_atoms {
        return Err(format!(
            "reference length ({}) must match n_atoms ({n_atoms})",
            reference.len()
        ));
    }
    if n_atoms == 0 {
        if coords_len != 0 {
            return Err(format!(
                "coords length ({coords_len}) must be 0 when n_atoms is 0"
            ));
        }
        if !align_indices.is_empty() {
            return Err("align_indices must be empty when n_atoms is 0".into());
        }
        return Ok(0);
    }
    if !coords_len.is_multiple_of(n_atoms) {
        return Err(format!(
            "coords length ({coords_len}) must be a multiple of n_atoms ({n_atoms})"
        ));
    }
    if align_indices.is_empty() {
        return Err("align_indices must not be empty".into());
    }
    if let Some(&bad) = align_indices.iter().find(|&&idx| idx >= n_atoms) {
        return Err(format!(
            "align_indices contains out-of-range atom index {bad} (n_atoms = {n_atoms})"
        ));
    }
    Ok(coords_len / n_atoms)
}

/// Align contiguous trajectory frames into a preallocated output slice using the Kabsch algorithm.
///
/// `coords` and `out` store `n_frames * n_atoms` positions with `n_atoms` stride per frame.
pub fn kabsch_align_into(
    coords: &[[f64; 3]],
    n_atoms: usize,
    reference: &[[f64; 3]],
    align_indices: &[usize],
    out: &mut [[f64; 3]],
) -> Result<(), String> {
    if out.len() != coords.len() {
        return Err(format!(
            "output length ({}) must match input coords length ({})",
            out.len(),
            coords.len()
        ));
    }
    let n_frames = validate_flat_inputs(coords.len(), n_atoms, reference, align_indices)?;
    if n_frames == 0 {
        return Ok(());
    }

    let prepared = PreparedReference::new(reference, align_indices);

    if should_parallelize(n_frames, n_atoms) {
        coords
            .par_chunks_exact(n_atoms)
            .zip(out.par_chunks_exact_mut(n_atoms))
            .try_for_each(|(src, dst)| prepared.align_frame_into(src, dst))
    } else {
        for (src, dst) in coords
            .chunks_exact(n_atoms)
            .zip(out.chunks_exact_mut(n_atoms))
        {
            prepared.align_frame_into(src, dst)?;
        }
        Ok(())
    }
}

/// Align contiguous trajectory frames in place using the Kabsch algorithm.
///
/// `coords` stores `n_frames * n_atoms` positions with `n_atoms` stride per frame.
pub fn kabsch_align_in_place(
    coords: &mut [[f64; 3]],
    n_atoms: usize,
    reference: &[[f64; 3]],
    align_indices: &[usize],
) -> Result<(), String> {
    let n_frames = validate_flat_inputs(coords.len(), n_atoms, reference, align_indices)?;
    if n_frames == 0 {
        return Ok(());
    }

    let prepared = PreparedReference::new(reference, align_indices);

    if should_parallelize(n_frames, n_atoms) {
        coords
            .par_chunks_exact_mut(n_atoms)
            .try_for_each(|frame| prepared.align_frame_in_place(frame))
    } else {
        for frame in coords.chunks_exact_mut(n_atoms) {
            prepared.align_frame_in_place(frame)?;
        }
        Ok(())
    }
}

/// Align trajectory frames to a reference structure using Kabsch algorithm.
///
/// # Arguments
/// * `trajectory` - Frames of shape `[n_frames][n_atoms]` with `[f64; 3]` positions
/// * `reference` - Reference coordinates `[n_atoms]`
/// * `align_indices` - Atom indices to use for alignment
///
/// # Returns
/// Aligned trajectory with same shape
pub fn kabsch_align(
    trajectory: &[Vec<[f64; 3]>],
    reference: &[[f64; 3]],
    align_indices: &[usize],
) -> Vec<Vec<[f64; 3]>> {
    if trajectory.is_empty() {
        return Vec::new();
    }
    let prepared = PreparedReference::new(reference, align_indices);
    let align_one = |frame: &Vec<[f64; 3]>| {
        let mut aligned = vec![[0.0; 3]; frame.len()];
        prepared
            .align_frame_into(frame, &mut aligned)
            .expect("Kabsch SVD decomposition failed");
        aligned
    };

    if should_parallelize(trajectory.len(), trajectory[0].len()) {
        trajectory.par_iter().map(align_one).collect()
    } else {
        trajectory.iter().map(align_one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_helix(n_atoms: usize) -> Vec<[f64; 3]> {
        (0..n_atoms)
            .map(|i| {
                let t = i as f64;
                [5.0 * (t * 0.4).cos(), 5.0 * (t * 0.4).sin(), t * 1.5]
            })
            .collect()
    }

    fn make_rotated_trajectory(
        reference: &[[f64; 3]],
        n_frames: usize,
    ) -> (Vec<Vec<[f64; 3]>>, Vec<[f64; 3]>) {
        let n_atoms = reference.len();
        let mut nested = Vec::with_capacity(n_frames);
        let mut flat = Vec::with_capacity(n_frames * n_atoms);
        for f in 0..n_frames {
            let theta = 0.25 * (f as f64 + 1.0);
            let (s, c) = theta.sin_cos();
            let shift = [1.5 * f as f64, -2.0 * f as f64, 0.7 * f as f64];
            let mut frame = Vec::with_capacity(n_atoms);
            for (i, &[x, y, z]) in reference.iter().enumerate() {
                let wiggle = 0.05 * ((i as f64 + f as f64 * 0.3).sin());
                let p = [
                    c * x - s * y + shift[0] + wiggle,
                    s * x + c * y + shift[1],
                    z + shift[2] - 0.5 * wiggle,
                ];
                frame.push(p);
                flat.push(p);
            }
            nested.push(frame);
        }
        (nested, flat)
    }

    #[test]
    fn flat_into_and_in_place_match_legacy_across_single_small_and_large_workloads() {
        for (n_frames, n_atoms) in [(1, 20), (10, 50), (100, 300)] {
            let reference = make_helix(n_atoms);
            let (nested, flat) = make_rotated_trajectory(&reference, n_frames);
            let align_indices: Vec<usize> = (0..n_atoms).step_by(3).collect();

            let expected = kabsch_align(&nested, &reference, &align_indices);

            let mut out = vec![[0.0; 3]; flat.len()];
            kabsch_align_into(&flat, n_atoms, &reference, &align_indices, &mut out)
                .expect("kabsch_align_into should succeed");

            let mut in_place = flat.clone();
            kabsch_align_in_place(&mut in_place, n_atoms, &reference, &align_indices)
                .expect("kabsch_align_in_place should succeed");

            for f in 0..n_frames {
                for a in 0..n_atoms {
                    let idx = f * n_atoms + a;
                    for d in 0..3 {
                        assert!(
                            (out[idx][d] - expected[f][a][d]).abs() < 1e-12,
                            "into mismatch at frame {f} atom {a} dim {d}"
                        );
                        assert!(
                            (in_place[idx][d] - expected[f][a][d]).abs() < 1e-12,
                            "in_place mismatch at frame {f} atom {a} dim {d}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn flat_kabsch_recovers_exact_rigid_body_transform() {
        let reference = make_helix(12);
        let theta = 1.1_f64;
        let (s, c) = theta.sin_cos();
        let mut flat: Vec<[f64; 3]> = reference
            .iter()
            .map(|&[x, y, z]| [c * x - s * y + 10.0, s * x + c * y - 5.0, z + 3.0])
            .collect();
        let indices: Vec<usize> = (0..12).collect();

        kabsch_align_in_place(&mut flat, 12, &reference, &indices).unwrap();

        for (got, exp) in flat.iter().zip(reference.iter()) {
            for d in 0..3 {
                assert!((got[d] - exp[d]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn flat_kabsch_validates_dimensions_and_indices() {
        let reference = make_helix(4);
        let flat = vec![[0.0; 3]; 8]; // 2 frames x 4 atoms
        let mut out = vec![[0.0; 3]; 8];

        // Non-multiple of n_atoms
        assert!(kabsch_align_into(&flat[..7], 4, &reference, &[0, 1, 2], &mut out[..7]).is_err());
        assert!(kabsch_align_in_place(&mut flat[..7].to_vec(), 4, &reference, &[0, 1, 2]).is_err());
        // Mismatched output length
        assert!(kabsch_align_into(&flat, 4, &reference, &[0, 1, 2], &mut out[..4]).is_err());
        // Mismatched reference length
        assert!(kabsch_align_into(&flat, 4, &reference[..3], &[0, 1, 2], &mut out).is_err());
        // Empty align_indices
        assert!(kabsch_align_into(&flat, 4, &reference, &[], &mut out).is_err());
        assert!(kabsch_align_in_place(&mut flat.clone(), 4, &reference, &[]).is_err());
        // Out-of-range align index
        assert!(kabsch_align_into(&flat, 4, &reference, &[0, 4], &mut out).is_err());
        assert!(kabsch_align_in_place(&mut flat.clone(), 4, &reference, &[0, 4]).is_err());
        // Zero frames is valid when reference/indices are valid
        assert!(kabsch_align_into(&[], 4, &reference, &[0, 1], &mut []).is_ok());
        assert!(kabsch_align_in_place(&mut [], 4, &reference, &[0, 1]).is_ok());
    }
}
