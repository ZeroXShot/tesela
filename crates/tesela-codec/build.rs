//! Compiles the vendored LZ4 1.11.1 block codec (see `vendor/lz4/README.md`).

fn main() {
    println!("cargo:rerun-if-changed=vendor/lz4");
    let mut cc = cc::Build::new();
    cc.file("vendor/lz4/lz4.c")
        .file("vendor/lz4/lz4hc.c")
        .include("vendor/lz4")
        // LZ4 is 20x slower unoptimised; build it optimised in every profile.
        .opt_level(3)
        // Keep the symbols private to this crate's final binary, so another
        // LZ4 in the same process (python-blosc2's, for one) never interposes.
        .define("LZ4LIB_VISIBILITY", Some(""))
        .flag_if_supported("-fvisibility=hidden")
        .warnings(false);
    cc.compile("tesela_lz4");
}
