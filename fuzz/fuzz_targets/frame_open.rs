//! Opening and reading arbitrary bytes as a B2ND frame fails cleanly.
#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| tesela_fuzz::frame_open(data));
