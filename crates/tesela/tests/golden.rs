//! Reference files written by python-blosc2 (`tests/data`, made by `make.py`): Tesela reads them back to
//! the arrays they hold, and writes those arrays again into the same chunks, byte for byte.

#![allow(clippy::unwrap_used)] // Test helpers: a malformed reference file should fail the test loudly.

use std::path::{Path, PathBuf};

use tesela::{Array, Compressor, DType, SplitMode, WriteOptions};

struct Case {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    chunks: Vec<usize>,
    blocks: Vec<usize>,
    codec: u8,
    clevel: u8,
    filters: [u8; 6],
    filters_meta: [u8; 6],
    split: u8,
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("data")
}

fn cases() -> Vec<Case> {
    let list = |s: &str| s.split(',').map(|x| x.parse::<usize>().unwrap()).collect::<Vec<_>>();
    let six = |s: &str| {
        let v: Vec<u8> = s.split(',').map(|x| x.parse().unwrap()).collect();
        <[u8; 6]>::try_from(v).unwrap()
    };
    std::fs::read_to_string(data_dir().join("cases.txt"))
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Case {
                name: f[0].to_owned(),
                dtype: f[1].to_owned(),
                shape: list(f[2]),
                chunks: list(f[3]),
                blocks: list(f[4]),
                codec: f[5].parse().unwrap(),
                clevel: f[6].parse().unwrap(),
                filters: six(f[7]),
                filters_meta: six(f[8]),
                split: f[9].parse().unwrap(),
            }
        })
        .collect()
}

/// `expected` of make.py: a ramp plus hashed low bits, the first third zero.
fn expected(shape: &[usize], dtype: &str) -> Vec<u8> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n * 8);
    for i in 0..n as u64 {
        let h = i.wrapping_mul(2_654_435_761) % (1 << 32);
        let ramp = (i / 7) % 50;
        let zero = (i as usize) < n / 3;
        let f = if zero { 0.0 } else { ramp as f64 * 0.5 + (h >> 28) as f64 * 0.031_25 - 7.0 };
        let signed = dtype.as_bytes()[1] == b'i';
        let v = if zero { 0 } else { ramp as i64 + (h >> 29) as i64 - if signed { 25 } else { 0 } };
        match dtype {
            "<f4" => out.extend_from_slice(&(f as f32).to_le_bytes()),
            "<f8" => out.extend_from_slice(&f.to_le_bytes()),
            "|u1" => out.push(v as u8),
            "<i2" => out.extend_from_slice(&(v as i16).to_le_bytes()),
            "<i4" => out.extend_from_slice(&(v as i32).to_le_bytes()),
            other => panic!("no generator for {other}"),
        }
    }
    out
}

/// The box `[lo, hi)` of a C-ordered array.
fn sub_box(data: &[u8], shape: &[usize], ts: usize, lo: &[usize], hi: &[usize]) -> Vec<u8> {
    let n = shape.len();
    let mut out = Vec::new();
    let mut idx = lo.to_vec();
    if (0..n).any(|d| lo[d] >= hi[d]) {
        return out;
    }
    loop {
        let mut flat = 0;
        for d in 0..n {
            flat = flat * shape[d] + idx[d];
        }
        let run = hi[n - 1] - lo[n - 1];
        out.extend_from_slice(&data[flat * ts..(flat + run) * ts]);
        let mut d = n - 1;
        loop {
            if d == 0 {
                return out;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < hi[d] {
                break;
            }
            idx[d] = lo[d];
        }
    }
}

#[test]
fn reads_what_python_blosc2_wrote() {
    let all = cases();
    assert_eq!(all.len(), 7);
    for c in &all {
        let a = Array::open(data_dir().join(format!("{}.b2nd", c.name))).unwrap();
        assert_eq!((a.shape(), a.chunks(), a.blocks()), (&c.shape[..], &c.chunks[..], &c.blocks[..]), "{}", c.name);
        assert_eq!(a.dtype().to_numpy(), c.dtype);
        let want = expected(&c.shape, &c.dtype);
        assert_eq!(a.read_all(1).unwrap(), want, "{}", c.name);
        assert_eq!(a.read_all(3).unwrap(), want, "{}", c.name);
        let ts = a.dtype().size();
        // Boxes: centred, at each corner, one element, a full row.
        let n = c.shape.len();
        let mut boxes = vec![
            (
                c.shape.iter().map(|&s| s / 4).collect::<Vec<_>>(),
                c.shape.iter().map(|&s| s - s / 4).collect::<Vec<_>>(),
            ),
            (vec![0; n], c.shape.iter().map(|&s| s.div_ceil(3)).collect()),
            (c.shape.iter().map(|&s| s - s.div_ceil(3)).collect(), c.shape.clone()),
            (c.shape.iter().map(|&s| s / 2).collect(), c.shape.iter().map(|&s| s / 2 + 1).collect()),
        ];
        let mut row_lo: Vec<usize> = c.shape.iter().map(|&s| s / 2).collect();
        let mut row_hi: Vec<usize> = row_lo.iter().map(|&x| x + 1).collect();
        row_lo[n - 1] = 0;
        row_hi[n - 1] = c.shape[n - 1];
        boxes.push((row_lo, row_hi));
        for (lo, hi) in boxes {
            assert_eq!(
                a.read_box(&lo, &hi, 1).unwrap(),
                sub_box(&want, &c.shape, ts, &lo, &hi),
                "{} {lo:?} {hi:?}",
                c.name
            );
        }
        a.verify().unwrap();
    }
}

#[test]
fn writes_the_chunks_python_blosc2_wrote() {
    let mut compared = 0;
    for c in cases() {
        let Ok(compressor) = Compressor::from_code(c.codec) else {
            continue; // BloscLZ: read only
        };
        let path = data_dir().join(format!("{}.b2nd", c.name));
        let theirs = std::fs::read(&path).unwrap();
        let opts = WriteOptions {
            chunks: c.chunks.clone(),
            blocks: c.blocks.clone(),
            compressor,
            clevel: c.clevel,
            filters: c.filters,
            filters_meta: c.filters_meta,
            split: SplitMode::from_code(c.split).unwrap(),
            threads: 2,
        };
        let data = expected(&c.shape, &c.dtype);
        let (ours, _) = tesela::write::to_vec(&data, &c.shape, DType::from_numpy(&c.dtype).unwrap(), &opts).unwrap();
        let (fa, fb) = (Array::from_source(ours.clone()).unwrap(), Array::open(&path).unwrap());
        let (ha, hb) = (fa.frame(), fb.frame());
        assert_eq!(ha.cbytes, hb.cbytes, "{}", c.name);
        let chunks = |f: &[u8], hl: usize, cb: u64| f[hl..hl + cb as usize].to_vec();
        assert!(chunks(&ours, ha.header_len, ha.cbytes) == chunks(&theirs, hb.header_len, hb.cbytes), "{}", c.name);
        assert_eq!(fa.read_all(1).unwrap(), data);
        compared += 1;
    }
    assert_eq!(compared, 6);
}
