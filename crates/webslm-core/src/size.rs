//! Sizes computed from dimensions read in a file.
//!
//! `usize` is 32 bits on wasm32, where `65536 * 65536` wraps to 0 in a
//! release build and passes any `> limit` check. These helpers multiply in
//! 64 bits, saturating, so that a check gives the same answer on every
//! target.

/// Largest number of bytes a buffer may hold on this target.
const MAX_BYTES: u64 = isize::MAX as u64;

/// The product of `dims`, [`u64::MAX`] when it does not fit.
pub fn product(dims: &[usize]) -> u64 {
    dims.iter()
        .fold(1, |n: u64, &dim| n.saturating_mul(dim as u64))
}

/// The number of values of a buffer of shape `dims`, or `None` when a
/// buffer of that many f32 values cannot exist on this target.
pub fn buffer_len(dims: &[usize]) -> Option<usize> {
    len_within(dims, MAX_BYTES).map(|n| n as usize)
}

/// `n` as a `usize`, [`usize::MAX`] when it does not fit: a check against a
/// limit then sees a size that is too large, not its low bits.
pub fn clamped(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// Whether every product of some of `dims` fits in a `usize` on this
/// target. An empty dimension does not hide the others: the columns of a
/// `[0, n, m]` tensor are still `n * m`.
pub(crate) fn addressable(dims: &[u64]) -> bool {
    addressable_within(dims, usize::MAX as u64)
}

/// [`addressable`] where a `usize` holds at most `max`.
fn addressable_within(dims: &[u64], max: u64) -> bool {
    dims.iter()
        .try_fold(1u64, |n, &dim| n.checked_mul(dim.max(1)))
        .is_some_and(|n| n <= max)
}

/// [`buffer_len`] where a buffer holds at most `max_bytes` bytes.
fn len_within(dims: &[usize], max_bytes: u64) -> Option<u64> {
    let n = product(dims);
    (n.saturating_mul(size_of::<f32>() as u64) <= max_bytes).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_do_not_depend_on_the_pointer_width() {
        // Both wrap to 0 in 32 bits.
        assert_eq!(product(&[65536, 65536]), 1 << 32);
        assert_eq!(product(&[1 << 20, 1 << 20]), 1 << 40);
        assert_eq!(product(&[1 << 31, 1 << 31, 1 << 31]), u64::MAX);
        assert_eq!(product(&[]), 1);
        assert_eq!(product(&[usize::MAX, usize::MAX, 0]), 0);
    }

    #[test]
    fn every_partial_product_is_addressable() {
        let wasm32 = u64::from(u32::MAX);
        assert!(addressable_within(&[65535, 65536], wasm32));
        assert!(!addressable_within(&[65536, 65536], wasm32));
        assert!(!addressable_within(&[1 << 33], wasm32));
        assert!(!addressable_within(&[0, 65536, 65536], wasm32));
        assert!(!addressable(&[0, 1 << 40, 1 << 40]));
        assert!(addressable(&[]));
    }

    #[test]
    fn buffers_fit_in_the_address_space() {
        let wasm32 = i32::MAX as u64;
        assert_eq!(len_within(&[1024, 1024], wasm32), Some(1 << 20));
        assert_eq!(len_within(&[1 << 14, 1 << 15], wasm32), None);
        assert_eq!(len_within(&[65536, 65536], wasm32), None);
        assert_eq!(buffer_len(&[3, 4]), Some(12));
        assert_eq!(buffer_len(&[1 << 31, 1 << 31]), None);
    }
}
