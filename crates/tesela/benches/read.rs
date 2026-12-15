//! Opening, cropping, reading and writing an nnU-Net-like case held in memory (no I/O).
//!
//! The case is a synthetic float32 volume of 1 x 120 x 256 x 224 (27.5 MB) with the chunk and block shapes
//! nnU-Net's `comp_blosc2_params` gives for a 3D patch of 96 x 160 x 160, LZ4HC level 5 and byte shuffle;
//! the crop is one patch, partly outside the volume (padded), as the data loader asks for.

#![allow(clippy::unwrap_used)] // A benchmark that cannot run should stop loudly.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use tesela::nnunet::{ParamLimits, comp_blosc2_params};
use tesela::{Array, DType, WriteOptions};

const SHAPE: [usize; 4] = [1, 120, 256, 224];
const PATCH: [usize; 3] = [96, 160, 160];

fn volume() -> Vec<u8> {
    let (z, y, x) = (SHAPE[1], SHAPE[2], SHAPE[3]);
    let mut out = Vec::with_capacity(z * y * x * 4);
    for k in 0..z {
        for j in 0..y {
            for i in 0..x {
                // A smooth body on a zero background, with fine texture.
                let r = ((k as f32 - 60.0).powi(2) / 2500.0
                    + (j as f32 - 128.0).powi(2) / 9000.0
                    + (i as f32 - 112.0).powi(2) / 8000.0)
                    .sqrt();
                let v = if r < 1.0 { (1.0 - r) * 3.0 + ((k * 31 + j * 17 + i * 7) % 13) as f32 * 0.01 } else { 0.0 };
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

fn options() -> WriteOptions {
    let image = SHAPE.map(|s| s as u64);
    let patch = PATCH.map(|p| p as u64);
    let (blocks, chunks) = comp_blosc2_params(image, &patch, &ParamLimits::default()).unwrap();
    let mut o = WriteOptions::nnunet(&chunks.map(|c| c as usize), &blocks.map(|b| b as usize), 1);
    o.threads = 1;
    o
}

fn read(c: &mut Criterion) {
    let data = volume();
    let opts = options();
    let (frame, _) = tesela::write::to_vec(&data, &SHAPE, DType::F32, &opts).unwrap();
    let a = Array::from_source(frame.clone()).unwrap();

    let mut g = c.benchmark_group("case");
    g.bench_function("open", |b| b.iter(|| Array::from_source(black_box(frame.as_slice())).unwrap()));

    // One patch, 20 voxels past the volume on two axes.
    let lo = [0, 40, 116, 0];
    let hi = [1, 120, 256, 140];
    let out_shape = [1, PATCH[0], PATCH[1], PATCH[2]];
    let out_lo = [0, 0, 0, 20];
    let mut out = vec![0u8; out_shape.iter().product::<usize>() * 4];
    g.throughput(Throughput::Bytes(out.len() as u64));
    g.bench_function("crop-padded", |b| {
        b.iter(|| a.read_box_padded_into(&lo, &hi, &mut out, &out_shape, &out_lo, &[0], 1).unwrap());
    });

    let mut all = vec![0u8; data.len()];
    g.throughput(Throughput::Bytes(data.len() as u64));
    for threads in [1, 4] {
        g.bench_function(format!("read-all/{threads}"), |b| b.iter(|| a.read_all_into(&mut all, threads).unwrap()));
    }
    g.sample_size(10);
    for threads in [1, 4] {
        let mut o = opts.clone();
        o.threads = threads;
        g.bench_function(format!("write/{threads}"), |b| {
            b.iter(|| tesela::write::to_vec(black_box(&data), &SHAPE, DType::F32, &o).unwrap());
        });
    }
    g.finish();
}

criterion_group!(benches, read);
criterion_main!(benches);
