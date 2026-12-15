//! The fuzz targets on stable: the reference files of `crates/tesela/tests/data`, and many deterministic
//! mutations of them (bit flips, overwritten words, truncations, spliced bytes), must neither panic nor hang.
//!
//! These are unit tests rather than integration tests on purpose: Cargo links a package's binaries for its
//! integration tests, and the fuzz targets are `no_main` binaries that only libFuzzer can link (MSVC refuses).

use std::path::Path;

use crate::{chunk_decode, frame_open, write_read};

fn seeds() -> Vec<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/tesela/tests/data");
    let mut out: Vec<Vec<u8>> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "b2nd"))
        .map(|p| std::fs::read(p).unwrap())
        .collect();
    out.sort();
    assert!(out.len() >= 7);
    out
}

/// A small deterministic generator (SplitMix64).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn mutate(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
    let mut v = seed.to_vec();
    for _ in 0..1 + rng.below(4) {
        let len = v.len();
        match rng.below(5) {
            0 => {
                let i = rng.below(len);
                v[i] ^= 1 << rng.below(8);
            }
            1 if len >= 4 => {
                let i = rng.below(len - 3);
                let w = [0u32, 1, 0x7FFF_FFFF, 0xFFFF_FFFF, 0x8000_0000, rng.next() as u32][rng.below(6)];
                v[i..i + 4].copy_from_slice(&w.to_le_bytes());
            }
            1 => v.clear(),
            2 => v.truncate(rng.below(len)),
            3 => {
                let i = rng.below(len);
                let extra: Vec<u8> = (0..rng.below(64)).map(|_| rng.next() as u8).collect();
                v.splice(i..i, extra);
            }
            _ => {
                let (i, j) = (rng.below(len), rng.below(len));
                let n = rng.below(32).min(len - i.max(j));
                let src = v[i..i + n].to_vec();
                v[j..j + n].copy_from_slice(&src);
            }
        }
        if v.is_empty() {
            break;
        }
    }
    v
}

#[test]
fn mutated_frames_fail_cleanly() {
    let mut rng = Rng(1);
    for seed in seeds() {
        frame_open(&seed);
        for _ in 0..400 {
            frame_open(&mutate(&mut rng, &seed));
        }
    }
}

#[test]
fn mutated_chunks_fail_cleanly() {
    let mut rng = Rng(2);
    for seed in seeds() {
        let hl = u32::from_be_bytes(seed[11..15].try_into().unwrap()) as usize;
        let chunk = &seed[hl..];
        chunk_decode(chunk);
        for _ in 0..400 {
            chunk_decode(&mutate(&mut rng, chunk));
        }
    }
}

#[test]
fn random_arrays_round_trip() {
    let mut rng = Rng(3);
    let mut written = 0;
    for _ in 0..600 {
        let len = rng.below(400);
        let data: Vec<u8> = (0..len).map(|_| if rng.below(3) == 0 { 0 } else { rng.next() as u8 }).collect();
        written += usize::from(write_read(&data));
    }
    assert!(written > 500, "only {written} arrays written");
}
