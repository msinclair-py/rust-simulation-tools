//! Excluded-pair lookup.

/// Flat triangular bitmap for O(1) pair lookups without hashing.
///
/// Pair `(i, j)` with `i < j` maps to bit `j*(j-1)/2 + i`.
#[derive(Debug, Clone)]
pub struct PairBitmap {
    data: Vec<u64>,
}

impl PairBitmap {
    /// An empty bitmap for `n_atoms` atoms.
    pub fn new(n_atoms: usize) -> Self {
        let n_bits = n_atoms * n_atoms.saturating_sub(1) / 2;
        Self {
            data: vec![0u64; n_bits.div_ceil(64)],
        }
    }

    #[inline]
    fn bit(i: usize, j: usize) -> usize {
        debug_assert!(i < j);
        j * (j - 1) / 2 + i
    }

    /// Set pair `(i, j)`, `i < j`.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize) {
        let idx = Self::bit(i, j);
        self.data[idx / 64] |= 1u64 << (idx % 64);
    }

    /// Whether pair `(i, j)`, `i < j`, is set.
    #[inline]
    pub fn contains(&self, i: usize, j: usize) -> bool {
        let idx = Self::bit(i, j);
        (self.data[idx / 64] >> (idx % 64)) & 1 != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_pairs_are_contained_and_others_are_not() {
        let mut bm = PairBitmap::new(10);
        bm.set(2, 5);
        bm.set(8, 9);
        assert!(bm.contains(2, 5));
        assert!(bm.contains(8, 9));
        assert!(!bm.contains(1, 5));
        assert!(!bm.contains(2, 6));
    }

    #[test]
    fn tiny_systems_have_an_empty_bitmap() {
        PairBitmap::new(0);
        PairBitmap::new(1);
    }
}
