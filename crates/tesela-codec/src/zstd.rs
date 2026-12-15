//! Zstandard block codec.
//!
//! Each Blosc2 stream compressed with Zstandard is one complete Zstandard
//! frame, written with `ZSTD_compressCCtx` and read with
//! `ZSTD_decompressDCtx`. Contexts are reusable and should be kept per
//! thread: creating one costs far more than decoding a small block.

use crate::CodecError;

const NAME: &str = "Zstandard";

/// Version of the linked Zstandard library, as `major * 10000 + minor * 100 + release`.
#[must_use]
pub fn version() -> u32 {
    zstd_safe::version_number()
}

/// Highest Zstandard compression level.
#[must_use]
pub fn max_level() -> i32 {
    zstd_safe::max_c_level()
}

/// A reusable Zstandard decoding context.
pub struct Decoder(zstd_safe::DCtx<'static>);

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("zstd::Decoder")
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Creates a decoding context.
    #[must_use]
    pub fn new() -> Self {
        Self(zstd_safe::DCtx::create())
    }

    /// Decodes a Zstandard frame that must expand to exactly `dst.len()` bytes.
    ///
    /// # Errors
    /// [`CodecError::Corrupt`] for a malformed frame or one larger than
    /// `dst`, [`CodecError::Length`] for one that is shorter.
    pub fn decompress_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<(), CodecError> {
        match self.0.decompress(dst, src) {
            Ok(n) if n == dst.len() => Ok(()),
            Ok(n) => Err(CodecError::Length { codec: NAME, expected: dst.len(), actual: n }),
            Err(_) => Err(CodecError::Corrupt { codec: NAME }),
        }
    }
}

/// A reusable Zstandard encoding context.
pub struct Encoder(zstd_safe::CCtx<'static>);

impl std::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("zstd::Encoder")
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// Creates an encoding context.
    #[must_use]
    pub fn new() -> Self {
        Self(zstd_safe::CCtx::create())
    }

    /// Compresses `src` at `level` into `dst` as one Zstandard frame.
    ///
    /// Returns the compressed size, or 0 when the frame does not fit in
    /// `dst` (Blosc2 then stores the stream uncompressed).
    pub fn compress(&mut self, src: &[u8], dst: &mut [u8], level: i32) -> usize {
        self.0.compress(dst, src, level).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let src: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
        let mut enc = Encoder::new();
        let mut dec = Decoder::new();
        let mut comp = vec![0u8; src.len()];
        for level in [1, 3, 9, max_level()] {
            let n = enc.compress(&src, &mut comp, level);
            assert!(n > 0 && n < src.len());
            let mut out = vec![0u8; src.len()];
            dec.decompress_into(&comp[..n], &mut out).unwrap();
            assert_eq!(out, src);
            let mut short = vec![0u8; src.len() - 1];
            assert!(dec.decompress_into(&comp[..n], &mut short).is_err());
            let mut long = vec![0u8; src.len() + 1];
            assert!(dec.decompress_into(&comp[..n], &mut long).is_err());
        }
    }

    #[test]
    fn does_not_fit_reports_zero() {
        let src: Vec<u8> = (0..1000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let mut comp = vec![0u8; 10];
        assert_eq!(Encoder::new().compress(&src, &mut comp, 1), 0);
    }

    #[test]
    fn garbage_is_an_error() {
        let mut out = vec![0u8; 100];
        assert!(Decoder::new().decompress_into(&[1, 2, 3, 4, 5, 6, 7, 8], &mut out).is_err());
    }
}
