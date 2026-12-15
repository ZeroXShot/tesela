//! Whatever Tesela writes, it reads back unchanged.
#![no_main]
libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    tesela_fuzz::write_read(data);
});
