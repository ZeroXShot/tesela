//! The Blosc2 `DELTA` filter (filter id 3).
//!
//! Matches C-Blosc2's `delta_encoder` / `delta_decoder`:
//!
//! * For **block 0** of a chunk, the first item (`typesize` bytes) is kept
//!   unchanged, and every subsequent byte `i` up to `whole = (len / typesize)
//!   * typesize` is XORed with `src[i - typesize]` (the corresponding byte of
//!   the previous item). The raw unfiltered block 0 serves as the chunk's
//!   reference (`dref`).
//! * For **block `j > 0`**, every byte `i < whole` is XORed with `dref[i]`
//!   (where `dref` is the raw unfiltered block 0 of the same chunk).
//! * Trailing bytes past `whole` are copied unchanged.

/// Encodes block 0 of a chunk with the Blosc2 `DELTA` filter.
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn encode_block0(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "delta needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let whole = (src.len() / typesize) * typesize;
    if whole <= typesize {
        dst.copy_from_slice(src);
        return;
    }
    dst[..typesize].copy_from_slice(&src[..typesize]);
    for (o, (&cur, &prev)) in
        dst[typesize..whole].iter_mut().zip(src[typesize..whole].iter().zip(src[..whole - typesize].iter()))
    {
        *o = cur ^ prev;
    }
    dst[whole..].copy_from_slice(&src[whole..]);
}

/// Decodes block 0 of a chunk in place, reversing [`encode_block0`].
///
/// # Panics
/// If `typesize` is 0.
pub fn decode_block0_in_place(typesize: usize, buf: &mut [u8]) {
    assert!(typesize > 0, "typesize must be positive");
    let whole = (buf.len() / typesize) * typesize;
    if whole <= typesize {
        return;
    }
    match typesize {
        1 => {
            let mut acc = buf[0];
            for b in &mut buf[1..whole] {
                acc ^= *b;
                *b = acc;
            }
        }
        2 => {
            let mut a0 = buf[0];
            let mut a1 = buf[1];
            for c in buf[2..whole].as_chunks_mut::<2>().0 {
                a0 ^= c[0];
                a1 ^= c[1];
                c[0] = a0;
                c[1] = a1;
            }
        }
        4 => {
            let mut a = [buf[0], buf[1], buf[2], buf[3]];
            for c in buf[4..whole].as_chunks_mut::<4>().0 {
                a[0] ^= c[0];
                a[1] ^= c[1];
                a[2] ^= c[2];
                a[3] ^= c[3];
                *c = a;
            }
        }
        8 => {
            let mut a = [buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]];
            for c in buf[8..whole].as_chunks_mut::<8>().0 {
                for k in 0..8 {
                    a[k] ^= c[k];
                }
                *c = a;
            }
        }
        _ => {
            for i in typesize..whole {
                buf[i] ^= buf[i - typesize];
            }
        }
    }
}

/// Encodes block `j > 0` of a chunk against `dref` (the unfiltered block 0).
///
/// # Panics
/// If `src.len() != dst.len()`, `typesize == 0`, or `dref.len() < whole`.
pub fn encode_block_with_ref(typesize: usize, src: &[u8], dref: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "delta needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let whole = (src.len() / typesize) * typesize;
    assert!(dref.len() >= whole, "delta reference shorter than block");
    for (o, (&s, &r)) in dst[..whole].iter_mut().zip(src[..whole].iter().zip(dref[..whole].iter())) {
        *o = s ^ r;
    }
    dst[whole..].copy_from_slice(&src[whole..]);
}

/// Decodes block `j > 0` of a chunk in place against `dref` (the unfiltered block 0).
///
/// # Panics
/// If `typesize == 0` or `dref.len() < whole`.
pub fn decode_block_with_ref_in_place(typesize: usize, buf: &mut [u8], dref: &[u8]) {
    assert!(typesize > 0, "typesize must be positive");
    let whole = (buf.len() / typesize) * typesize;
    assert!(dref.len() >= whole, "delta reference shorter than block");
    for (b, &r) in buf[..whole].iter_mut().zip(dref[..whole].iter()) {
        *b ^= r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn block0_round_trips(ts in 1usize..16, data in proptest::collection::vec(any::<u8>(), 0..512)) {
            let mut enc = vec![0u8; data.len()];
            encode_block0(ts, &data, &mut enc);
            decode_block0_in_place(ts, &mut enc);
            prop_assert_eq!(enc, data);
        }

        #[test]
        fn block_with_ref_round_trips(
            ts in 1usize..16,
            dref in proptest::collection::vec(any::<u8>(), 32..256),
            len in 0usize..256,
        ) {
            let len = len.min(dref.len());
            let data: Vec<u8> = (0..len).map(|i| (i * 17 + 3) as u8).collect();
            let mut enc = vec![0u8; len];
            encode_block_with_ref(ts, &data, &dref, &mut enc);
            decode_block_with_ref_in_place(ts, &mut enc, &dref);
            prop_assert_eq!(enc, data);
        }
    }
}
