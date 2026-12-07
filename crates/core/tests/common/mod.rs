//! Shared helpers for rst-core integration tests.

#![allow(dead_code)]

use std::io::Write;
use std::path::Path;

/// Write a little-endian DCD file in the CHARMM layout `DcdReader` expects.
///
/// `boxes`, when given, holds one `[a, b, c]` (Å) per frame; angles are 90°.
pub fn write_dcd(path: &Path, frames: &[Vec<[f64; 3]>], boxes: Option<&[[f64; 3]]>) {
    let n_atoms = frames.first().map_or(0, |f| f.len());
    let mut buf: Vec<u8> = Vec::new();
    let int = |b: &mut Vec<u8>, v: i32| b.extend_from_slice(&v.to_le_bytes());

    // Block 1: main header (84 bytes).
    int(&mut buf, 84);
    buf.extend_from_slice(b"CORD");
    int(&mut buf, frames.len() as i32); // n_frames
    int(&mut buf, 0); // start timestep
    int(&mut buf, 1); // interval
    for _ in 0..6 {
        int(&mut buf, 0); // n_timesteps, 4 unused, n_fixed
    }
    buf.extend_from_slice(&0.002f32.to_le_bytes());
    int(&mut buf, boxes.is_some() as i32);
    buf.extend_from_slice(&[0u8; 32]);
    int(&mut buf, 24); // CHARMM version
    int(&mut buf, 84);

    // Block 2: one title.
    int(&mut buf, 84);
    int(&mut buf, 1);
    buf.extend_from_slice(&[b' '; 80]);
    int(&mut buf, 84);

    // Block 3: atom count.
    int(&mut buf, 4);
    int(&mut buf, n_atoms as i32);
    int(&mut buf, 4);

    for (i, frame) in frames.iter().enumerate() {
        if let Some(b) = boxes {
            let [a, bb, c] = b[i];
            int(&mut buf, 48);
            // On-disk order: a, gamma, b, beta, alpha, c.
            for v in [a, 90.0, bb, 90.0, 90.0, c] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            int(&mut buf, 48);
        }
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

/// One atom per frame at `x = frame index`, so frames are identifiable.
pub fn indexed_frames(n_frames: usize) -> Vec<Vec<[f64; 3]>> {
    (0..n_frames).map(|i| vec![[i as f64, 0.0, 0.0]]).collect()
}

/// Write an AMBER ASCII mdcrd file in `%8.3f` (10 values per line) format.
///
/// `boxes`, when given, appends `[a, b, c]` (Å) after each frame's coordinates.
pub fn write_mdcrd(path: &Path, frames: &[Vec<[f64; 3]>], boxes: Option<&[[f64; 3]]>) {
    let mut out = String::from("test mdcrd\n");
    for (frame_idx, frame) in frames.iter().enumerate() {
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
        if let Some(boxes) = boxes {
            let [a, b, c] = boxes[frame_idx];
            out.push_str(&format!("{:8.3}{:8.3}{:8.3}\n", a, b, c));
        }
    }
    std::fs::write(path, out).expect("write mdcrd");
}
