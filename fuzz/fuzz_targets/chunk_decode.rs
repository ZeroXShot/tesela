//! Decoding arbitrary bytes as a Blosc2 chunk fails cleanly.
#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| tesela_fuzz::chunk_decode(data));
