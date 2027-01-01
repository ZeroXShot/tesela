//! End-to-end CLI tests for `tesela info`, `verify`, `import`, `export`, `crop`, `repack`, and `diff`.

#![allow(clippy::unwrap_used)]

use std::process::Command;

use tesela::{DType, WriteOptions};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_tesela")
}

#[test]
fn cli_end_to_end_info_verify_crop_repack_diff() {
    let dir = tempfile::tempdir().unwrap();
    let shape = [1, 24, 32, 32];
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v = if i < n / 2 { -1024.0f32 } else { ((i % 97) as f32) * 0.25 };
        data.extend_from_slice(&v.to_le_bytes());
    }
    let src_b2nd = dir.path().join("src.b2nd");
    let opts = WriteOptions::nnunet(&[1, 12, 32, 32], &[1, 6, 16, 16], 1);
    tesela::write_file(&src_b2nd, &data, &shape, DType::F32, &opts).unwrap();

    // 1. info --json
    let out = Command::new(bin()).args(["info", "--json"]).arg(&src_b2nd).output().unwrap();
    assert!(out.status.success(), "info --json failed: {}", String::from_utf8_lossy(&out.stderr));
    let info_s = String::from_utf8(out.stdout).unwrap();
    assert!(info_s.contains("\"shape\":[1,24,32,32]"));
    assert!(info_s.contains("\"dtype\":\"<f4\""));

    // 2. verify --threads 2 --json
    let out = Command::new(bin()).args(["verify", "--threads", "2", "--json"]).arg(&src_b2nd).output().unwrap();
    assert!(out.status.success(), "verify failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8(out.stdout).unwrap().contains("\"ok\":true"));

    // 3. repack --filter optimal --special-values --verify
    let repacked = dir.path().join("repacked.b2nd");
    let out = Command::new(bin())
        .args(["repack", "--filter", "optimal", "--special-values", "--verify", "--threads", "2"])
        .arg(&src_b2nd)
        .arg(&repacked)
        .output()
        .unwrap();
    assert!(out.status.success(), "repack failed: {}", String::from_utf8_lossy(&out.stderr));
    let src_len = std::fs::metadata(&src_b2nd).unwrap().len();
    let rep_len = std::fs::metadata(&repacked).unwrap().len();
    assert!(rep_len <= src_len, "repacked ({rep_len} B) > src ({src_len} B): {}", String::from_utf8_lossy(&out.stdout));

    // 4. diff src vs repacked (must be bit-identical!)
    let out = Command::new(bin()).args(["diff"]).arg(&src_b2nd).arg(&repacked).output().unwrap();
    assert!(out.status.success(), "diff failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8(out.stdout).unwrap().contains("bit-identical"));

    // 5. crop sub-box to .npy and verify bytes match exact box
    let crop_npy = dir.path().join("crop.npy");
    let out = Command::new(bin())
        .args(["crop", "--lo", "0,6,8,4", "--hi", "1,18,24,20"])
        .arg(&repacked)
        .arg(&crop_npy)
        .output()
        .unwrap();
    assert!(out.status.success(), "crop failed: {}", String::from_utf8_lossy(&out.stderr));
    let imported = dir.path().join("crop.b2nd");
    let out = Command::new(bin())
        .args(["import", "--chunks", "1,12,16,16", "--blocks", "1,6,8,8", "--filter", "bitshuffle"])
        .arg(&crop_npy)
        .arg(&imported)
        .output()
        .unwrap();
    assert!(out.status.success(), "import bitshuffle failed: {}", String::from_utf8_lossy(&out.stderr));
    let expected_box = tesela::Array::open(&src_b2nd).unwrap().read_box(&[0, 6, 8, 4], &[1, 18, 24, 20], 1).unwrap();
    let got_box = tesela::Array::open(&imported).unwrap().read_all(1).unwrap();
    assert_eq!(got_box, expected_box);
}
