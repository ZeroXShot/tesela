//! Adversarial security tests: crafted untrusted inputs must always return
//! `Err(...)` cleanly in bounded memory and time — never panic, abort on OOM,
//! wrap integers silently, or leave stale temporary files behind.

#![allow(clippy::unwrap_used)]

use tesela::b2nd::B2ndMeta;
use tesela::chunk::{self, EXT_HEADER_LEN, Scratch, decode_chunk};
use tesela::frame::{self, FrameHeader, HeaderSpec};
use tesela::{Array, DType, WriteOptions};

#[test]
fn chunk_oom_bomb_32b_for_2gb_blocks_fails_without_allocating() {
    // A 32-byte extended chunk claiming 2 GiB uncompressed with 1-byte blocks
    // would declare ~2e9 blocks (~32 GiB Vec::with_capacity) if unchecked.
    let mut bomb = [0u8; EXT_HEADER_LEN];
    bomb[0] = 5; // version
    bomb[1] = 1; // versionlz
    bomb[2] = 0x05 | (1 << 5); // extended header (DOSHUFFLE|DOBITSHUFFLE) + LZ4
    bomb[3] = 1; // typesize
    bomb[4..8].copy_from_slice(&1_000_000_000i32.to_le_bytes()); // nbytes = 1 GB
    bomb[8..12].copy_from_slice(&1i32.to_le_bytes()); // blocksize = 1 -> 1e9 blocks!
    bomb[12..16].copy_from_slice(&(EXT_HEADER_LEN as i32).to_le_bytes()); // cbytes = 32
    // Passing a small output slice hits nbytes check; even with table_end check in block_extents
    // or decode_chunk, nothing may ever try to allocate 1e9 entries.
    let h = chunk::ChunkHeader::parse(&bomb).unwrap();
    assert_eq!(h.nblocks(), 1_000_000_000);
    assert!(h.table_end() > h.cbytes);
    // Test with a valid-sized buffer (say nbytes = 1_000_000, blocksize = 1, cbytes = 32):
    // without the pre-check, Vec::with_capacity(1_000_000) would allocate 16 MB for 32 B input.
    bomb[4..8].copy_from_slice(&64_000i32.to_le_bytes());
    let mut out = vec![0u8; 64_000];
    assert!(decode_chunk(&bomb, &mut out, &mut Scratch::new()).is_err());
}

#[test]
fn oversized_frame_header_len_rejected_before_allocation() {
    let mut raw = vec![0u8; 128];
    raw[0] = 0x9e;
    raw[1..10].copy_from_slice(b"\xa8b2frame\0");
    raw[10] = 0xd2;
    let huge = (frame::MAX_HEADER_LEN as i32) + 1;
    raw[11..15].copy_from_slice(&huge.to_be_bytes());
    assert!(FrameHeader::peek_len(&raw).is_err());
    assert!(Array::from_source(raw).is_err());
}

#[test]
fn metalayer_offset_pointing_into_fixed_header_rejected() {
    let meta = [("b2nd", &b"\x97\x00\x01"[..])];
    let mut h = frame::build_header(&HeaderSpec {
        compcode: 2,
        clevel: 5,
        splitmode: 3,
        typesize: 4,
        blocksize: 16,
        chunksize: 16,
        nthreads_c: 1,
        nthreads_d: 1,
        filters: [0; 6],
        filters_meta: [0; 6],
        metalayers: &meta,
    })
    .unwrap();
    let hlen = h.len() as u64;
    frame::patch_header(&mut h, hlen, 16, 0);
    assert!(FrameHeader::parse(&h).is_ok());
    // Overwrite the metalayer offset (right after 0xa4 "b2nd" 0xd2) to point to byte 0.
    // METALAYERS=87, +7 (map header) +1 (fixstr tag) +4 ("b2nd") +1 (0xd2) = 100
    assert_eq!(h[99], 0xd2);
    h[100..104].copy_from_slice(&0i32.to_be_bytes());
    assert!(FrameHeader::parse(&h).is_err());
}

#[test]
fn b2nd_encode_rejects_overflowing_extents() {
    let bad_shape = B2ndMeta {
        version: 0,
        shape: vec![u64::MAX],
        chunkshape: vec![4],
        blockshape: vec![4],
        dtype: Some("<f4".into()),
    };
    assert!(bad_shape.encode().is_err());

    let bad_chunk = B2ndMeta {
        version: 0,
        shape: vec![16],
        chunkshape: vec![u32::MAX],
        blockshape: vec![4],
        dtype: Some("<f4".into()),
    };
    assert!(bad_chunk.encode().is_err());
}

#[test]
fn build_header_rejects_invalid_splitmode_without_panicking() {
    for bad_split in [0u8, 5, 255] {
        let res = frame::build_header(&HeaderSpec {
            compcode: 2,
            clevel: 5,
            splitmode: bad_split,
            typesize: 4,
            blocksize: 16,
            chunksize: 16,
            nthreads_c: 1,
            nthreads_d: 1,
            filters: [0; 6],
            filters_meta: [0; 6],
            metalayers: &[],
        });
        assert!(res.is_err(), "splitmode {bad_split} must be rejected");
    }
}

#[test]
fn bloated_special_zero_chunk_rejected() {
    let mut z = chunk::zero_chunk(4, 1024, 256);
    // Inflate cbytes from 32 to 4096 while keeping Special::Zero flag.
    z[12..16].copy_from_slice(&4096i32.to_le_bytes());
    assert!(chunk::ChunkHeader::parse(&z).is_err());
}

#[test]
fn failed_write_leaves_no_temp_file_and_preserves_existing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keep.b2nd");
    let data = vec![1u8; 64];
    let ok_opts = WriteOptions::nnunet(&[16], &[8], 0);
    tesela::write_file(&path, &data, &[16], DType::F32, &ok_opts).unwrap();
    let before = std::fs::read(&path).unwrap();

    // Invalid chunk shape must fail before creating any temporary file.
    let bad_opts = WriteOptions::nnunet(&[0], &[8], 0);
    assert!(tesela::write_file(&path, &data, &[16], DType::F32, &bad_opts).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
