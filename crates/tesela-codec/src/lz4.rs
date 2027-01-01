//! LZ4 and LZ4HC block codecs.
//!
//! Both encoders produce the same LZ4 block format, so a single decoder reads
//! either. The functions are thin, length-checked wrappers around the
//! reference C library: LZ4 1.11.1, vendored and compiled by `build.rs`, the
//! version C-Blosc2 builds by default.
//!
//! Blosc2 maps its compression level onto LZ4 as follows: plain LZ4 uses an
//! acceleration of `10 - clevel`, LZ4HC passes `clevel` through. That mapping
//! is applied by the caller; these functions take the native LZ4 parameters.

#![allow(unsafe_code)] // FFI to liblz4; every call is preceded by its length checks.

use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::ptr::NonNull;

use crate::CodecError;

const NAME: &str = "LZ4";

// The stable block and stream state API of `lz4.h` and `lz4hc.h` (LZ4 >= 1.9.0, vendored 1.11.1).
unsafe extern "C" {
    fn LZ4_versionNumber() -> c_int;
    fn LZ4_decompress_safe(src: *const c_char, dst: *mut c_char, src_size: c_int, dst_capacity: c_int) -> c_int;
    fn LZ4_decompress_safe_partial(
        src: *const c_char,
        dst: *mut c_char,
        src_size: c_int,
        target_output_size: c_int,
        dst_capacity: c_int,
    ) -> c_int;
    fn LZ4_compress_fast(
        src: *const c_char,
        dst: *mut c_char,
        src_size: c_int,
        dst_capacity: c_int,
        acceleration: c_int,
    ) -> c_int;
    fn LZ4_compress_HC(
        src: *const c_char,
        dst: *mut c_char,
        src_size: c_int,
        dst_capacity: c_int,
        level: c_int,
    ) -> c_int;
    fn LZ4_createStream() -> *mut c_void;
    fn LZ4_freeStream(stream: *mut c_void) -> c_int;
    fn LZ4_compress_fast_extState_fastReset(
        state: *mut c_void,
        src: *const c_char,
        dst: *mut c_char,
        src_size: c_int,
        dst_capacity: c_int,
        acceleration: c_int,
    ) -> c_int;
    fn LZ4_createStreamHC() -> *mut c_void;
    fn LZ4_freeStreamHC(stream_hc: *mut c_void) -> c_int;
    fn LZ4_compress_HC_extStateHC_fastReset(
        state: *mut c_void,
        src: *const c_char,
        dst: *mut c_char,
        src_size: c_int,
        dst_capacity: c_int,
        level: c_int,
    ) -> c_int;
}

fn c_len(len: usize) -> Result<c_int, CodecError> {
    c_int::try_from(len).map_err(|_| CodecError::TooLarge { codec: NAME, len })
}

/// Worst-case compressed size of `len` bytes (`LZ4_COMPRESSBOUND`).
///
/// Passing an output buffer of at least this size lets liblz4 take its
/// unchecked `notLimited` inner loop while producing bit-for-bit identical
/// compressed output whenever the block shrinks.
#[must_use]
pub const fn compress_bound(len: usize) -> usize {
    len.saturating_add(len / 255).saturating_add(16)
}

/// Version of the linked LZ4 library, as `major * 10000 + minor * 100 + release`.
#[must_use]
pub fn version() -> u32 {
    // SAFETY: takes no arguments and returns a constant.
    let v = unsafe { LZ4_versionNumber() };
    u32::try_from(v).unwrap_or(0)
}

/// Decodes an LZ4 block that must expand to exactly `dst.len()` bytes.
///
/// # Errors
/// [`CodecError::Corrupt`] if the stream is malformed or would write past
/// `dst`, [`CodecError::Length`] if it decodes to fewer bytes.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<(), CodecError> {
    let src_len = c_len(src.len())?;
    let dst_len = c_len(dst.len())?;
    // SAFETY: `src` and `dst` are valid for the lengths passed, which fit in
    // a C int; LZ4_decompress_safe never reads or writes outside them.
    let n = unsafe { LZ4_decompress_safe(src.as_ptr().cast(), dst.as_mut_ptr().cast(), src_len, dst_len) };
    match usize::try_from(n) {
        Ok(n) if n == dst.len() => Ok(()),
        Ok(n) => Err(CodecError::Length { codec: NAME, expected: dst.len(), actual: n }),
        Err(_) => Err(CodecError::Corrupt { codec: NAME }),
    }
}

/// Decodes only the first `prefix` bytes of an LZ4 block into `dst[..prefix]`.
///
/// LZ4 stops as soon as the prefix is complete, which saves the rest of the
/// work when a reader needs only the leading rows of a block. Bytes of `dst`
/// past `prefix` may be overwritten with garbage (up to `dst.len()`).
///
/// # Errors
/// As [`decompress_into`]; a block shorter than `prefix` is
/// [`CodecError::Length`].
///
/// # Panics
/// If `prefix > dst.len()`.
pub fn decompress_prefix(src: &[u8], dst: &mut [u8], prefix: usize) -> Result<(), CodecError> {
    assert!(prefix <= dst.len(), "prefix {prefix} exceeds the destination ({} bytes)", dst.len());
    let src_len = c_len(src.len())?;
    let dst_len = c_len(dst.len())?;
    let target = c_len(prefix)?;
    // SAFETY: as in `decompress_into`; `target <= dst_len` as the C API requires.
    let n =
        unsafe { LZ4_decompress_safe_partial(src.as_ptr().cast(), dst.as_mut_ptr().cast(), src_len, target, dst_len) };
    match usize::try_from(n) {
        Ok(n) if n >= prefix => Ok(()),
        Ok(n) => Err(CodecError::Length { codec: NAME, expected: prefix, actual: n }),
        Err(_) => Err(CodecError::Corrupt { codec: NAME }),
    }
}

/// Compresses `src` with LZ4HC at `level` into `dst`.
///
/// Returns the compressed size, or 0 when the result does not fit in `dst`
/// (Blosc2 then stores the stream uncompressed).
///
/// # Errors
/// [`CodecError::TooLarge`] for buffers over 2 GiB.
pub fn compress_hc(src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, CodecError> {
    let src_len = c_len(src.len())?;
    let dst_len = c_len(dst.len())?;
    // SAFETY: valid buffers of the given lengths; LZ4HC writes at most `dst_len` bytes.
    let n = unsafe { LZ4_compress_HC(src.as_ptr().cast(), dst.as_mut_ptr().cast(), src_len, dst_len, level) };
    Ok(usize::try_from(n).unwrap_or(0))
}

/// Compresses `src` with LZ4 at the given acceleration into `dst`.
///
/// Returns the compressed size, or 0 when the result does not fit in `dst`.
///
/// # Errors
/// [`CodecError::TooLarge`] for buffers over 2 GiB.
pub fn compress_fast(src: &[u8], dst: &mut [u8], acceleration: i32) -> Result<usize, CodecError> {
    let src_len = c_len(src.len())?;
    let dst_len = c_len(dst.len())?;
    // SAFETY: valid buffers of the given lengths; LZ4 writes at most `dst_len` bytes.
    let n = unsafe { LZ4_compress_fast(src.as_ptr().cast(), dst.as_mut_ptr().cast(), src_len, dst_len, acceleration) };
    Ok(usize::try_from(n).unwrap_or(0))
}

/// Reusable LZ4HC encoding state (`LZ4_streamHC_t`, ~328 KiB allocated once).
///
/// Stateless `LZ4_compress_HC` allocates, zeroes 262 KiB, and frees this state
/// on every single block (`LZ4HC_HEAPMODE=1`); reusing an `HcEncoder` per
/// thread eliminates those per-block allocations and zero-fills while
/// producing bit-for-bit identical output.
pub struct HcEncoder(NonNull<c_void>);

// SAFETY: `HcEncoder` exclusively owns an opaque `LZ4_streamHC_t` allocation
// with no thread-local state; moving it to another thread is safe.
unsafe impl Send for HcEncoder {}

impl std::fmt::Debug for HcEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("lz4::HcEncoder")
    }
}

impl Default for HcEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl HcEncoder {
    /// Allocates and initializes a reusable LZ4HC state.
    ///
    /// # Panics
    /// If the C allocator fails to allocate the ~328 KiB state.
    #[must_use]
    pub fn new() -> Self {
        // SAFETY: `LZ4_createStreamHC` allocates and zeroes a valid extended `LZ4_streamHC_t`.
        let ptr = unsafe { LZ4_createStreamHC() };
        Self(NonNull::new(ptr).expect("LZ4_createStreamHC allocation failed"))
    }

    /// Compresses `src` with LZ4HC at `level` into `dst`, reusing the state
    /// without reallocating or zeroing its hash tables.
    ///
    /// # Errors
    /// [`CodecError::TooLarge`] for buffers over 2 GiB.
    pub fn compress(&mut self, src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, CodecError> {
        let src_len = c_len(src.len())?;
        let dst_len = c_len(dst.len())?;
        // SAFETY: `self.0` was created by `LZ4_createStreamHC`, remains valid across all
        // `LZ4_compress_HC_extStateHC_fastReset` calls (including failed compressions, per lz4hc.h),
        // and `src`/`dst` are valid for the checked lengths.
        let n = unsafe {
            LZ4_compress_HC_extStateHC_fastReset(
                self.0.as_ptr(),
                src.as_ptr().cast(),
                dst.as_mut_ptr().cast(),
                src_len,
                dst_len,
                level,
            )
        };
        Ok(usize::try_from(n).unwrap_or(0))
    }
}

impl Drop for HcEncoder {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by `LZ4_createStreamHC` and is freed exactly once.
        unsafe {
            let _ = LZ4_freeStreamHC(self.0.as_ptr());
        }
    }
}

/// Reusable fast-LZ4 encoding state (`LZ4_stream_t`, ~16 KiB allocated once).
///
/// Reusing the state avoids re-zeroing the hash table on every block while
/// producing bit-for-bit identical compressed blocks to [`compress_fast`].
pub struct FastEncoder(NonNull<c_void>);

// SAFETY: `FastEncoder` exclusively owns an opaque `LZ4_stream_t` allocation
// with no thread-local state; moving it to another thread is safe.
unsafe impl Send for FastEncoder {}

impl std::fmt::Debug for FastEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("lz4::FastEncoder")
    }
}

impl Default for FastEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FastEncoder {
    /// Allocates and initializes a reusable fast-LZ4 state.
    ///
    /// # Panics
    /// If the C allocator fails to allocate the ~16 KiB state.
    #[must_use]
    pub fn new() -> Self {
        // SAFETY: `LZ4_createStream` allocates and zeroes a valid `LZ4_stream_t`.
        let ptr = unsafe { LZ4_createStream() };
        Self(NonNull::new(ptr).expect("LZ4_createStream allocation failed"))
    }

    /// Compresses `src` with fast LZ4 at `acceleration` into `dst`.
    ///
    /// # Errors
    /// [`CodecError::TooLarge`] for buffers over 2 GiB.
    pub fn compress(&mut self, src: &[u8], dst: &mut [u8], acceleration: i32) -> Result<usize, CodecError> {
        let src_len = c_len(src.len())?;
        let dst_len = c_len(dst.len())?;
        // SAFETY: `self.0` was created by `LZ4_createStream` and remains properly initialized
        // across `LZ4_compress_fast_extState_fastReset` calls; `src`/`dst` have valid checked lengths.
        let n = unsafe {
            LZ4_compress_fast_extState_fastReset(
                self.0.as_ptr(),
                src.as_ptr().cast(),
                dst.as_mut_ptr().cast(),
                src_len,
                dst_len,
                acceleration,
            )
        };
        Ok(usize::try_from(n).unwrap_or(0))
    }
}

impl Drop for FastEncoder {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by `LZ4_createStream` and is freed exactly once.
        unsafe {
            let _ = LZ4_freeStream(self.0.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<u8> {
        (0..n).map(|i| ((i / 7) % 23) as u8 ^ (i % 3) as u8).collect()
    }

    #[test]
    fn round_trip_hc_and_fast() {
        let src = sample(100_000);
        let mut comp = vec![0u8; src.len() + 1024];
        for level in [1, 5, 9, 12] {
            let n = compress_hc(&src, &mut comp, level).unwrap();
            assert!(n > 0 && n < src.len());
            let mut out = vec![0u8; src.len()];
            decompress_into(&comp[..n], &mut out).unwrap();
            assert_eq!(out, src);
        }
        for accel in [1, 5, 9] {
            let n = compress_fast(&src, &mut comp, accel).unwrap();
            let mut out = vec![0u8; src.len()];
            decompress_into(&comp[..n], &mut out).unwrap();
            assert_eq!(out, src);
        }
    }

    #[test]
    fn prefix_decoding() {
        let src = sample(65_536);
        let mut comp = vec![0u8; src.len() + 1024];
        let n = compress_hc(&src, &mut comp, 5).unwrap();
        for prefix in [0, 1, 17, 4096, 40_000, 65_536] {
            let mut out = vec![0u8; src.len()];
            decompress_prefix(&comp[..n], &mut out, prefix).unwrap();
            assert_eq!(out[..prefix], src[..prefix]);
        }
    }

    #[test]
    fn wrong_length_and_garbage_are_errors() {
        let src = sample(10_000);
        let mut comp = vec![0u8; src.len() + 1024];
        let n = compress_hc(&src, &mut comp, 5).unwrap();
        let mut short = vec![0u8; src.len() - 1];
        assert!(decompress_into(&comp[..n], &mut short).is_err());
        let mut long = vec![0u8; src.len() + 1];
        assert_eq!(
            decompress_into(&comp[..n], &mut long),
            Err(CodecError::Length { codec: NAME, expected: src.len() + 1, actual: src.len() })
        );
        let mut out = vec![0u8; src.len()];
        assert!(decompress_into(&comp[..n / 2], &mut out).is_err());
        assert!(decompress_into(&[0xff; 64], &mut out).is_err());
    }

    #[test]
    fn incompressible_reports_zero() {
        let mut x = 0x1234_5678_u32;
        let src: Vec<u8> = (0..4096)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect();
        let mut comp = vec![0u8; src.len()];
        assert_eq!(compress_hc(&src, &mut comp, 5).unwrap(), 0);
    }

    #[test]
    fn version_is_known() {
        assert_eq!(version(), 11_101, "the vendored LZ4 is 1.11.1");
    }

    #[test]
    fn reusable_encoders_are_bit_identical_to_stateless() {
        let mut hc = HcEncoder::new();
        let mut fast = FastEncoder::new();
        let mut a = vec![0u8; 131_072 + 1024];
        let mut b = vec![0u8; 131_072 + 1024];
        for step in 0..40usize {
            let len = 1024 + (step * 3197) % 130_000;
            let src: Vec<u8> = (0..len).map(|i| (((i + step * 13) / 5) % 41) as u8 ^ ((i & 3) as u8)).collect();
            let level = 1 + (step % 11) as i32;
            let na = hc.compress(&src, &mut a[..len], level).unwrap();
            let nb = compress_hc(&src, &mut b[..len], level).unwrap();
            assert_eq!(na, nb, "HC length mismatch at step {step} level {level}");
            assert_eq!(&a[..na], &b[..nb], "HC byte mismatch at step {step} level {level}");

            let accel = 1 + (step % 9) as i32;
            let fa = fast.compress(&src, &mut a[..len], accel).unwrap();
            let fb = compress_fast(&src, &mut b[..len], accel).unwrap();
            assert_eq!(fa, fb, "fast length mismatch at step {step} accel {accel}");
            assert_eq!(&a[..fa], &b[..fb], "fast byte mismatch at step {step} accel {accel}");
        }
        // Trigger overflow (dst too small) and verify subsequent compression still matches bit-for-bit.
        let src = sample(65_536);
        assert_eq!(hc.compress(&src, &mut a[..16], 5).unwrap(), 0);
        assert_eq!(fast.compress(&src, &mut a[..16], 5).unwrap(), 0);
        let na = hc.compress(&src, &mut a[..src.len()], 5).unwrap();
        let nb = compress_hc(&src, &mut b[..src.len()], 5).unwrap();
        assert_eq!(&a[..na], &b[..nb]);
        let fa = fast.compress(&src, &mut a[..src.len()], 5).unwrap();
        let fb = compress_fast(&src, &mut b[..src.len()], 5).unwrap();
        assert_eq!(&a[..fa], &b[..fb]);
    }
}
