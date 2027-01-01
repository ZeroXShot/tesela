//! Bit shuffle filter (Blosc2 filter id 2).
//!
//! Matches C-Blosc2's `bshuf_trans_bit_elem` / `bshuf_untrans_bit_elem` byte
//! for byte:
//!
//! * Let `n = len / typesize`, `ng = n / 8`, `aligned = ng * 8 * typesize`.
//! * For each group `g` of 8 consecutive elements (`0..ng`), each byte lane
//!   `j` (`0..typesize`), and each bit position `k` (`0..8`), output byte
//!   `(j * 8 + k) * ng + g` stores bit `k` of byte `j` from elements
//!   `8 * g .. 8 * g + 8` (element `8 * g + m` in bit `m`).
//! * Any trailing `len - aligned` bytes (fewer than 8 leftover elements plus
//!   any partial element) are copied unchanged to the end.
//!
//! Implemented in safe Rust using an 8x8 bit-matrix SWAR transpose (`u64`)
//! tiled over groups of 64 elements (8 bytes per bit-plane) to avoid L1D
//! cache-set conflicts across the `8 * typesize` output planes.

/// Transposes an 8x8 bit matrix stored as 8 little-endian row bytes in `x`.
///
/// Row `m` (byte `m`, bits `k = 0..8`) becomes column `m` (bit `m` of output
/// byte `k`). Self-inverse: `transpose_8x8(transpose_8x8(x)) == x`.
#[inline(always)]
fn transpose_8x8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x = x ^ t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x = x ^ t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

/// Groups of 8 elements per L1-resident tile (8 groups = 64 elements = 8 bytes
/// written contiguously per bit-plane).
const GROUP_TILE: usize = 8;

/// Applies C-Blosc2 bitshuffle to `src`, writing `dst` (same length).
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn encode(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "bitshuffle needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let n = src.len() / typesize;
    let ng = n / 8;
    let aligned = ng * 8 * typesize;
    dst[aligned..].copy_from_slice(&src[aligned..]);
    if ng == 0 {
        return;
    }
    let body = &mut dst[..aligned];
    match typesize {
        1 => encode_ts::<1>(src, body, ng),
        2 => encode_ts::<2>(src, body, ng),
        4 => encode_ts::<4>(src, body, ng),
        8 => encode_ts::<8>(src, body, ng),
        _ => encode_generic(typesize, src, body, ng),
    }
}

/// Reverses [`encode`]: rebuilds the items of `src` into `dst`.
///
/// # Panics
/// If the lengths differ or `typesize` is 0.
pub fn decode(typesize: usize, src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "bitunshuffle needs equal lengths");
    assert!(typesize > 0, "typesize must be positive");
    let n = src.len() / typesize;
    let ng = n / 8;
    let aligned = ng * 8 * typesize;
    dst[aligned..].copy_from_slice(&src[aligned..]);
    if ng == 0 {
        return;
    }
    let body = &src[..aligned];
    match typesize {
        1 => decode_ts::<1>(body, &mut dst[..aligned], ng),
        2 => decode_ts::<2>(body, &mut dst[..aligned], ng),
        4 => decode_ts::<4>(body, &mut dst[..aligned], ng),
        8 => decode_ts::<8>(body, &mut dst[..aligned], ng),
        _ => decode_generic(typesize, body, &mut dst[..aligned], ng),
    }
}

fn encode_ts<const TS: usize>(src: &[u8], dst: &mut [u8], ng: usize) {
    let mut g0 = 0;
    while g0 + GROUP_TILE <= ng {
        let mut tile = [[[0u8; GROUP_TILE]; 8]; TS];
        for gt in 0..GROUP_TILE {
            let base = (g0 + gt) * 8 * TS;
            for (j, lane) in tile.iter_mut().enumerate() {
                let b = [
                    src[base + j],
                    src[base + TS + j],
                    src[base + 2 * TS + j],
                    src[base + 3 * TS + j],
                    src[base + 4 * TS + j],
                    src[base + 5 * TS + j],
                    src[base + 6 * TS + j],
                    src[base + 7 * TS + j],
                ];
                let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
                for (row, &tb) in lane.iter_mut().zip(&t) {
                    row[gt] = tb;
                }
            }
        }
        for (j, lane) in tile.iter().enumerate() {
            for (k, row) in lane.iter().enumerate() {
                let off = (j * 8 + k) * ng + g0;
                dst[off..off + GROUP_TILE].copy_from_slice(row);
            }
        }
        g0 += GROUP_TILE;
    }
    for g in g0..ng {
        let base = g * 8 * TS;
        for j in 0..TS {
            let b = [
                src[base + j],
                src[base + TS + j],
                src[base + 2 * TS + j],
                src[base + 3 * TS + j],
                src[base + 4 * TS + j],
                src[base + 5 * TS + j],
                src[base + 6 * TS + j],
                src[base + 7 * TS + j],
            ];
            let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
            for k in 0..8 {
                dst[(j * 8 + k) * ng + g] = t[k];
            }
        }
    }
}

fn decode_ts<const TS: usize>(src: &[u8], dst: &mut [u8], ng: usize) {
    let mut g0 = 0;
    while g0 + GROUP_TILE <= ng {
        let mut tile = [[[0u8; GROUP_TILE]; 8]; TS];
        for (j, lane) in tile.iter_mut().enumerate() {
            for (k, row) in lane.iter_mut().enumerate() {
                let off = (j * 8 + k) * ng + g0;
                row.copy_from_slice(&src[off..off + GROUP_TILE]);
            }
        }
        for gt in 0..GROUP_TILE {
            let base = (g0 + gt) * 8 * TS;
            for (j, lane) in tile.iter().enumerate() {
                let b = [
                    lane[0][gt],
                    lane[1][gt],
                    lane[2][gt],
                    lane[3][gt],
                    lane[4][gt],
                    lane[5][gt],
                    lane[6][gt],
                    lane[7][gt],
                ];
                let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
                for m in 0..8 {
                    dst[base + m * TS + j] = t[m];
                }
            }
        }
        g0 += GROUP_TILE;
    }
    for g in g0..ng {
        let base = g * 8 * TS;
        for j in 0..TS {
            let b = [
                src[(j * 8) * ng + g],
                src[(j * 8 + 1) * ng + g],
                src[(j * 8 + 2) * ng + g],
                src[(j * 8 + 3) * ng + g],
                src[(j * 8 + 4) * ng + g],
                src[(j * 8 + 5) * ng + g],
                src[(j * 8 + 6) * ng + g],
                src[(j * 8 + 7) * ng + g],
            ];
            let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
            for m in 0..8 {
                dst[base + m * TS + j] = t[m];
            }
        }
    }
}

fn encode_generic(ts: usize, src: &[u8], dst: &mut [u8], ng: usize) {
    for g in 0..ng {
        let base = g * 8 * ts;
        for j in 0..ts {
            let b = [
                src[base + j],
                src[base + ts + j],
                src[base + 2 * ts + j],
                src[base + 3 * ts + j],
                src[base + 4 * ts + j],
                src[base + 5 * ts + j],
                src[base + 6 * ts + j],
                src[base + 7 * ts + j],
            ];
            let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
            for k in 0..8 {
                dst[(j * 8 + k) * ng + g] = t[k];
            }
        }
    }
}

fn decode_generic(ts: usize, src: &[u8], dst: &mut [u8], ng: usize) {
    for g in 0..ng {
        let base = g * 8 * ts;
        for j in 0..ts {
            let b = [
                src[(j * 8) * ng + g],
                src[(j * 8 + 1) * ng + g],
                src[(j * 8 + 2) * ng + g],
                src[(j * 8 + 3) * ng + g],
                src[(j * 8 + 4) * ng + g],
                src[(j * 8 + 5) * ng + g],
                src[(j * 8 + 6) * ng + g],
                src[(j * 8 + 7) * ng + g],
            ];
            let t = transpose_8x8(u64::from_le_bytes(b)).to_le_bytes();
            for m in 0..8 {
                dst[base + m * ts + j] = t[m];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn encode_ref(ts: usize, src: &[u8]) -> Vec<u8> {
        let n = src.len() / ts;
        let ng = n / 8;
        let aligned = ng * 8 * ts;
        let mut out = src.to_vec();
        for g in 0..ng {
            for j in 0..ts {
                for k in 0..8 {
                    let mut byte = 0u8;
                    for m in 0..8 {
                        let bit = (src[(g * 8 + m) * ts + j] >> k) & 1;
                        byte |= bit << m;
                    }
                    out[(j * 8 + k) * ng + g] = byte;
                }
            }
        }
        out[aligned..].copy_from_slice(&src[aligned..]);
        out
    }

    proptest! {
        #[test]
        fn matches_reference_and_round_trips(ts in 1usize..18, data in proptest::collection::vec(any::<u8>(), 0..600)) {
            let mut enc = vec![0u8; data.len()];
            encode(ts, &data, &mut enc);
            prop_assert_eq!(&enc, &encode_ref(ts, &data));
            let mut back = vec![0u8; data.len()];
            decode(ts, &enc, &mut back);
            prop_assert_eq!(back, data);
        }
    }

    #[test]
    fn transpose_8x8_is_involution_and_exact() {
        for seed in 0u64..256 {
            let x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let y = transpose_8x8(x);
            assert_eq!(transpose_8x8(y), x);
            let bx = x.to_le_bytes();
            let by = y.to_le_bytes();
            for (m, &bm) in bx.iter().enumerate() {
                for (k, &bk) in by.iter().enumerate() {
                    assert_eq!((bm >> k) & 1, (bk >> m) & 1);
                }
            }
        }
    }
}
