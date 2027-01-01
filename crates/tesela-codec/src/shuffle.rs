//! Byte shuffle, the main Blosc2 filter.
//!
//! Shuffling a block of `n` items of `typesize` bytes writes byte `j` of
//! item `i` to position `j * n + i`: the block becomes `typesize` *planes*,
//! plane `j` holding byte `j` of every item. Bytes past the last whole item
//! (when the block length is not a multiple of `typesize`) stay in place at
//! the end.
//!
//! Besides whole-block [`shuffle`] and [`unshuffle`], [`unshuffle_items`]
//! gathers any run of items from the planes straight into its destination.
//! A reader that needs only some rows of a block then unshuffles just those
//! rows, and writes them where they belong, in one pass.
//!
//! The kernels for 2-, 4- and 8-byte items are written so that the compiler
//! turns them into interleaving loads and stores (`ld4`/`st4` on AArch64,
//! unpack sequences on x86-64); there is no hand-written SIMD.

/// Byte-shuffles `src` into `dst` for items of `typesize` bytes.
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn shuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "shuffle needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let n = src.len() / typesize;
    let whole = n * typesize;
    if typesize == 1 || n == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let (body, tail) = dst.split_at_mut(whole);
    tail.copy_from_slice(&src[whole..]);
    let src = &src[..whole];
    match typesize {
        2 => {
            let (p0, p1) = body.split_at_mut(n);
            for (i, s) in src.as_chunks::<2>().0.iter().enumerate() {
                p0[i] = s[0];
                p1[i] = s[1];
            }
        }
        4 => {
            let (p0, rest) = body.split_at_mut(n);
            let (p1, rest) = rest.split_at_mut(n);
            let (p2, p3) = rest.split_at_mut(n);
            for (i, s) in src.as_chunks::<4>().0.iter().enumerate() {
                p0[i] = s[0];
                p1[i] = s[1];
                p2[i] = s[2];
                p3[i] = s[3];
            }
        }
        8 => shuffle8(src, body, n),
        16 => shuffle16(src, body, n),
        _ => {
            for (j, plane) in body.chunks_exact_mut(n).enumerate() {
                for (i, b) in plane.iter_mut().enumerate() {
                    *b = src[i * typesize + j];
                }
            }
        }
    }
}

/// 8-byte shuffle: direct loop that LLVM auto-vectorises with interleaving
/// loads/stores on AArch64 and x86-64.
fn shuffle8(src: &[u8], body: &mut [u8], n: usize) {
    let (p0, rest) = body.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, p7) = rest.split_at_mut(n);
    for (i, s) in src.as_chunks::<8>().0.iter().enumerate() {
        p0[i] = s[0];
        p1[i] = s[1];
        p2[i] = s[2];
        p3[i] = s[3];
        p4[i] = s[4];
        p5[i] = s[5];
        p6[i] = s[6];
        p7[i] = s[7];
    }
}

/// Cache-friendly 16-byte shuffle (e.g. `complex128` / `|V16`) using four
/// direct 4-plane passes with zero temporary staging buffers.
#[inline(never)]
fn shuffle16(src: &[u8], body: &mut [u8], n: usize) {
    let chunks = src.as_chunks::<16>().0;
    for group in 0..4 {
        let base_j = group * 4;
        let (g_body, _) = body[base_j * n..].split_at_mut(4 * n);
        let (q0, rest) = g_body.split_at_mut(n);
        let (q1, rest) = rest.split_at_mut(n);
        let (q2, q3) = rest.split_at_mut(n);
        for (i, s) in chunks.iter().enumerate() {
            q0[i] = s[base_j];
            q1[i] = s[base_j + 1];
            q2[i] = s[base_j + 2];
            q3[i] = s[base_j + 3];
        }
    }
}

/// Reverses [`shuffle`]: rebuilds the items of `src` into `dst`.
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn unshuffle(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "unshuffle needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let n = src.len() / typesize;
    let whole = n * typesize;
    dst[whole..].copy_from_slice(&src[whole..]);
    unshuffle_items(typesize, src, n, 0, &mut dst[..whole]);
}

/// Gathers items `first .. first + dst.len() / typesize` of a shuffled block
/// into `dst`, as [`unshuffle`] would have laid them out.
///
/// `block` is the whole shuffled block and `n` its number of whole items
/// (the plane length).
///
/// # Panics
/// If `dst.len()` is not a multiple of `typesize`, or the items run past `n`,
/// or `block` holds fewer than `n * typesize` bytes.
pub fn unshuffle_items(typesize: usize, block: &[u8], n: usize, first: usize, dst: &mut [u8]) {
    assert!(typesize > 0, "typesize must be positive");
    assert_eq!(dst.len() % typesize, 0, "destination is not a whole number of items");
    let count = dst.len() / typesize;
    assert!(first + count <= n, "items {first}..{} outside a block of {n} items", first + count);
    assert!(block.len() >= n * typesize, "block shorter than its planes");
    let plane = |j: usize| &block[j * n + first..j * n + first + count];
    match typesize {
        1 => dst.copy_from_slice(plane(0)),
        2 => interleave2(plane(0), plane(1), dst),
        4 => interleave4([plane(0), plane(1), plane(2), plane(3)], dst),
        8 => interleave8([plane(0), plane(1), plane(2), plane(3), plane(4), plane(5), plane(6), plane(7)], dst),
        16 => interleave16(block, n, first, dst),
        _ => {
            for j in 0..typesize {
                let p = plane(j);
                for (i, &b) in p.iter().enumerate() {
                    dst[i * typesize + j] = b;
                }
            }
        }
    }
}

#[inline]
fn interleave2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let n = dst.len() / 2;
    let (p0, p1) = (&p0[..n], &p1[..n]);
    for (i, d) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        d[0] = p0[i];
        d[1] = p1[i];
    }
}

#[inline]
fn interleave4(p: [&[u8]; 4], dst: &mut [u8]) {
    let n = dst.len() / 4;
    let (p0, p1, p2, p3) = (&p[0][..n], &p[1][..n], &p[2][..n], &p[3][..n]);
    for (i, d) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        d[0] = p0[i];
        d[1] = p1[i];
        d[2] = p2[i];
        d[3] = p3[i];
    }
}

#[inline]
fn interleave8(p: [&[u8]; 8], dst: &mut [u8]) {
    let n = dst.len() / 8;
    let (p0, p1, p2, p3) = (&p[0][..n], &p[1][..n], &p[2][..n], &p[3][..n]);
    let (p4, p5, p6, p7) = (&p[4][..n], &p[5][..n], &p[6][..n], &p[7][..n]);
    for (i, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        d[0] = p0[i];
        d[1] = p1[i];
        d[2] = p2[i];
        d[3] = p3[i];
        d[4] = p4[i];
        d[5] = p5[i];
        d[6] = p6[i];
        d[7] = p7[i];
    }
}

#[inline(never)]
fn interleave16(block: &[u8], n_plane: usize, first: usize, dst: &mut [u8]) {
    const CHUNK: usize = 256;
    let count = dst.len() / 16;
    let out = dst.as_chunks_mut::<16>().0;
    let mut g0 = [0u8; CHUNK * 4];
    let mut g1 = [0u8; CHUNK * 4];
    let mut g2 = [0u8; CHUNK * 4];
    let mut g3 = [0u8; CHUNK * 4];
    let mut off = 0;
    while off + CHUNK <= count {
        let pl = |j: usize| &block[j * n_plane + first + off..j * n_plane + first + off + CHUNK];
        interleave4([pl(0), pl(1), pl(2), pl(3)], &mut g0);
        interleave4([pl(4), pl(5), pl(6), pl(7)], &mut g1);
        interleave4([pl(8), pl(9), pl(10), pl(11)], &mut g2);
        interleave4([pl(12), pl(13), pl(14), pl(15)], &mut g3);
        let (a, b, c, e) = (g0.as_chunks::<4>().0, g1.as_chunks::<4>().0, g2.as_chunks::<4>().0, g3.as_chunks::<4>().0);
        for (i, d) in out[off..off + CHUNK].iter_mut().enumerate() {
            d[0..4].copy_from_slice(&a[i]);
            d[4..8].copy_from_slice(&b[i]);
            d[8..12].copy_from_slice(&c[i]);
            d[12..16].copy_from_slice(&e[i]);
        }
        off += CHUNK;
    }
    for (i, d) in out[off..].iter_mut().enumerate() {
        let k = first + off + i;
        for (j, b) in d.iter_mut().enumerate() {
            *b = block[j * n_plane + k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn shuffle_ref(ts: usize, src: &[u8]) -> Vec<u8> {
        let n = src.len() / ts;
        let mut out = src.to_vec();
        for i in 0..n {
            for j in 0..ts {
                out[j * n + i] = src[i * ts + j];
            }
        }
        out
    }

    proptest! {
        #[test]
        fn matches_reference_and_round_trips(ts in 1usize..20, data in proptest::collection::vec(any::<u8>(), 0..600)) {
            let mut shuffled = vec![0u8; data.len()];
            shuffle(ts, &data, &mut shuffled);
            prop_assert_eq!(&shuffled, &shuffle_ref(ts, &data));
            let mut back = vec![0u8; data.len()];
            unshuffle(ts, &shuffled, &mut back);
            prop_assert_eq!(back, data);
        }

        #[test]
        fn gathers_any_item_range(ts in prop::sample::select(vec![1usize, 2, 3, 4, 8, 16]),
                                  n in 1usize..300, a in 0usize..300, b in 0usize..300) {
            let data: Vec<u8> = (0..n * ts).map(|i| (i * 7 + i / 3) as u8).collect();
            let mut shuffled = vec![0u8; data.len()];
            shuffle(ts, &data, &mut shuffled);
            let (lo, hi) = (a.min(b) % (n + 1), a.max(b) % (n + 1));
            let (lo, hi) = (lo.min(hi), lo.max(hi));
            let mut out = vec![0u8; (hi - lo) * ts];
            unshuffle_items(ts, &shuffled, n, lo, &mut out);
            prop_assert_eq!(&out[..], &data[lo * ts..hi * ts]);
        }
    }

    #[test]
    #[should_panic(expected = "outside a block")]
    fn gather_out_of_range_panics() {
        let block = vec![0u8; 16];
        let mut out = vec![0u8; 8];
        unshuffle_items(4, &block, 4, 3, &mut out);
    }
}
