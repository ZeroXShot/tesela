//! The bodies of the fuzz targets, shared with the stable tests in `mutations.rs`.
//!
//! Each takes arbitrary bytes and must return without panicking, hanging or allocating without bound; errors
//! are expected and ignored.

use tesela::chunk::{ChunkHeader, Scratch, decode_chunk};
use tesela::{Array, Compressor, DType, SplitMode, WriteOptions};

#[cfg(test)]
mod mutations;

/// Largest decoded size a target will allocate for (the format allows up to 2 GiB per chunk).
const MAX_BYTES: usize = 64 << 20;

/// Opens arbitrary bytes as a frame; if they open, reads every way the API offers.
pub fn frame_open(data: &[u8]) {
    let Ok(a) = Array::from_source(data) else { return };
    if a.nbytes() > MAX_BYTES {
        return;
    }
    let _ = a.verify();
    let _ = a.read_all(1);
    let _ = a.read_all(3);
    let n = a.ndim();
    let shape = a.shape().to_vec();
    if shape.iter().all(|&s| s > 0) {
        let lo: Vec<usize> = shape.iter().map(|&s| s / 3).collect();
        let hi: Vec<usize> = shape.iter().map(|&s| s - s / 4).collect();
        let _ = a.read_box(&lo, &hi, 1);
        let ext: Vec<usize> = (0..n).map(|d| hi[d] - lo[d] + 2).collect();
        let mut out = vec![0u8; ext.iter().product::<usize>() * a.dtype().size()];
        let _ = a.read_box_padded_into(&lo, &hi, &mut out, &ext, &vec![1; n], &[7], 2);
    }
}

/// Decodes arbitrary bytes as one chunk.
pub fn chunk_decode(data: &[u8]) {
    let Ok(h) = ChunkHeader::parse(data) else { return };
    if h.nbytes > MAX_BYTES {
        return;
    }
    let mut out = vec![0u8; h.nbytes];
    let _ = decode_chunk(data, &mut out, &mut Scratch::new());
}

/// Writes an array built from arbitrary bytes with arbitrary options; whatever is written must read back.
/// Returns whether anything was written.
pub fn write_read(data: &[u8]) -> bool {
    if data.len() < 16 {
        return false;
    }
    let (p, payload) = data.split_at(16);
    let ndim = 1 + usize::from(p[0] % 4);
    let ts = [1usize, 2, 4, 8][usize::from(p[1] % 4)];
    let dtype = DType::from_numpy(&format!("<u{ts}")).unwrap_or(DType::BOOL);
    let shape: Vec<usize> = (0..ndim).map(|d| 1 + usize::from(p[2 + d] % 23)).collect();
    let chunks: Vec<usize> =
        (0..ndim).map(|d| 1 + usize::from(p[6 + d]) % shape[d].max(1) + usize::from(p[6 + d] >> 7)).collect();
    let blocks: Vec<usize> = (0..ndim).map(|d| 1 + usize::from(p[10 + d]) % chunks[d]).collect();
    let items: usize = shape.iter().product();
    let mut array = vec![0u8; items * dtype.size()];
    for (i, b) in array.iter_mut().enumerate() {
        // Runs, zeros and payload bytes, so that every encoder path is reached.
        *b = if payload.is_empty() { 0 } else { payload[(i / (1 + usize::from(p[14] % 8))) % payload.len()] };
    }
    let compressor = [Compressor::Lz4, Compressor::Lz4hc, Compressor::Zstd][usize::from(p[15] % 3)];
    let filters = match p[15] / 3 % 6 {
        0 => [0, 0, 0, 0, 0, 0],
        1 => [1, 0, 0, 0, 0, 0],
        2 => [2, 0, 0, 0, 0, 0],
        3 => [3, 1, 0, 0, 0, 0],
        4 => [1, 35, 0, 0, 0, 0],
        _ => [35, 1, 0, 0, 0, 0],
    };
    let opts = WriteOptions {
        chunks,
        blocks,
        compressor,
        clevel: p[14] % 10,
        filters,
        filters_meta: [0; 6],
        split: SplitMode::from_code(1 + p[15] / 12 % 4).unwrap_or(SplitMode::Auto),
        threads: 1 + usize::from(p[13] % 3),
    };
    let Ok((frame, _)) = tesela::write::to_vec(&array, &shape, dtype, &opts) else { return false };
    let back = Array::from_source(frame).expect("Tesela opens what it wrote");
    assert_eq!(back.read_all(2).expect("Tesela reads what it wrote"), array);
    true
}
