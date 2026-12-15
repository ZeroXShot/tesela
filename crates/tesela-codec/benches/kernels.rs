//! Throughput of the block kernels on one 128 KiB block (nnU-Net's block size).

#![allow(clippy::unwrap_used)] // A benchmark that cannot run should stop loudly.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use tesela_codec::{lz4, shuffle};

const BLOCK: usize = 128 * 1024;

/// Float-like data: a smooth signal with noisy low bytes, as in a normalised image.
fn block() -> Vec<u8> {
    (0..BLOCK / 4)
        .flat_map(|i| {
            let x = (i as f32 * 0.01).sin() * 3.0 + ((i * 2_654_435_761) % 1000) as f32 * 1e-4;
            x.to_le_bytes()
        })
        .collect()
}

fn kernels(c: &mut Criterion) {
    let src = block();
    let mut dst = vec![0u8; BLOCK];
    let mut g = c.benchmark_group("block");
    g.throughput(Throughput::Bytes(BLOCK as u64));
    for ts in [2, 4, 8] {
        g.bench_function(format!("shuffle/{ts}"), |b| b.iter(|| shuffle::shuffle(ts, black_box(&src), &mut dst)));
        g.bench_function(format!("unshuffle/{ts}"), |b| b.iter(|| shuffle::unshuffle(ts, black_box(&src), &mut dst)));
    }
    let mut shuffled = vec![0u8; BLOCK];
    shuffle::shuffle(4, &src, &mut shuffled);
    for (name, input) in [("nofilter", &src), ("shuffle4", &shuffled)] {
        let mut comp = vec![0u8; BLOCK + BLOCK / 255 + 16];
        let n = lz4::compress_hc(input, &mut comp, 5).unwrap();
        comp.truncate(n);
        g.bench_function(format!("lz4hc5-compress/{name}"), |b| {
            let mut out = vec![0u8; BLOCK + BLOCK / 255 + 16];
            b.iter(|| lz4::compress_hc(black_box(input), &mut out, 5).unwrap());
        });
        g.bench_function(format!("lz4-decompress/{name}"), |b| {
            b.iter(|| lz4::decompress_into(black_box(&comp), &mut dst).unwrap());
        });
    }
    g.finish();
    // Decoding only the first half of a block (a crop that needs its leading rows): throughput of what is used.
    let mut g = c.benchmark_group("block-prefix");
    g.throughput(Throughput::Bytes(BLOCK as u64 / 2));
    for (name, input) in [("nofilter", &src), ("shuffle4", &shuffled)] {
        let mut comp = vec![0u8; BLOCK + BLOCK / 255 + 16];
        let n = lz4::compress_hc(input, &mut comp, 5).unwrap();
        comp.truncate(n);
        g.bench_function(format!("lz4-decompress-half/{name}"), |b| {
            b.iter(|| lz4::decompress_prefix(black_box(&comp), &mut dst, BLOCK / 2).unwrap());
        });
    }
    g.finish();
}

criterion_group!(benches, kernels);
criterion_main!(benches);
