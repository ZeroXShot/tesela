//! The bytedelta filter (Blosc2 filter id 35).
//!
//! Bytedelta runs after [`shuffle`](crate::shuffle): it splits the block into
//! `typesize` streams of `len / typesize` bytes (the planes) and replaces
//! every byte by its difference, modulo 256, with the previous byte of the
//! same stream (the first byte of a stream is kept). Bytes past the last
//! whole stream are passed through. nnU-Net stores its foreground sampling
//! locations with `[SHUFFLE, BYTEDELTA]`.
//!
//! This is the corrected filter of C-Blosc2 2.8 and later
//! (`BLOSC_FILTER_BYTEDELTA`, id 35). The older id 34
//! (`BLOSC_FILTER_BYTEDELTA_BUGGY`) is not supported.

/// Applies bytedelta to `src`, writing `dst` (same length).
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn encode(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "bytedelta needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let n = src.len() / typesize;
    let whole = n * typesize;
    dst[whole..].copy_from_slice(&src[whole..]);
    if n == 0 {
        return;
    }
    for (s, d) in src[..whole].chunks_exact(n).zip(dst[..whole].chunks_exact_mut(n)) {
        let mut prev = 0u8;
        for (&v, o) in s.iter().zip(d.iter_mut()) {
            *o = v.wrapping_sub(prev);
            prev = v;
        }
    }
}

/// Reverses [`encode`] in place.
///
/// # Panics
/// If `typesize` is 0.
pub fn decode_in_place(typesize: usize, buf: &mut [u8]) {
    assert!(typesize > 0, "typesize must be positive");
    let n = buf.len() / typesize;
    if n == 0 {
        return;
    }
    let whole = n * typesize;
    for stream in buf[..whole].chunks_exact_mut(n) {
        let mut acc = 0u8;
        for v in stream.iter_mut() {
            acc = acc.wrapping_add(*v);
            *v = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn round_trips(ts in 1usize..12, data in proptest::collection::vec(any::<u8>(), 0..500)) {
            let mut enc = vec![0u8; data.len()];
            encode(ts, &data, &mut enc);
            decode_in_place(ts, &mut enc);
            prop_assert_eq!(enc, data);
        }
    }

    #[test]
    fn known_values() {
        // Two streams of 3 bytes plus one trailing byte.
        let src = [10u8, 12, 11, 200, 100, 0, 7];
        let mut enc = [0u8; 7];
        encode(2, &src, &mut enc);
        assert_eq!(enc, [10, 2, 255, 200, 156, 156, 7]);
    }
}
