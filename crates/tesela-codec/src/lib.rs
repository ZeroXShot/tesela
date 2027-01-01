//! Byte-level codecs and filters of Blosc2 chunks.
//!
//! A Blosc2 chunk is a sequence of blocks; each block runs through a filter
//! pipeline (byte shuffle, bytedelta, ...) and then through a codec (LZ4,
//! LZ4HC, Zstandard, BloscLZ). This crate holds those byte-level pieces and
//! nothing else: the chunk, frame and array formats live in the `tesela`
//! crate, which forbids `unsafe` code.
//!
//! Everything here works on caller-provided buffers, never allocates on the
//! hot path, and validates every length before it reaches C code:
//!
//! * [`lz4`]: LZ4 and LZ4HC through the reference C library (`liblz4`), with
//!   the partial decoder that stops once a prefix of the block is out;
//! * [`zstd`]: Zstandard through the reference C library (`libzstd`);
//! * [`blosclz`]: a decoder for BloscLZ, the codec C-Blosc2 uses for the
//!   chunk index of a frame (Tesela never writes BloscLZ);
//! * [`shuffle`]: byte shuffle and unshuffle, including a gather kernel that
//!   unshuffles any range of items straight into its destination;
//! * [`bitshuffle`]: bit-level transpose filter (filter id 2);
//! * [`delta`]: chunk-level XOR delta filter (filter id 3);
//! * [`bytedelta`]: the bytedelta filter (filter id 35).
//!
//! The only `unsafe` code of the project outside the Python bindings is the
//! FFI in [`lz4`]; [`zstd`] goes through the safe `zstd-safe` bindings.

pub mod bitshuffle;
pub mod blosclz;
pub mod bytedelta;
pub mod delta;
pub mod lz4;
pub mod shuffle;
pub mod zstd;

/// Errors raised by the codecs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CodecError {
    /// The compressed stream is malformed.
    #[error("corrupt {codec} stream")]
    Corrupt {
        /// Codec name.
        codec: &'static str,
    },
    /// The stream decoded to a different number of bytes than expected.
    #[error("{codec} stream decodes to {actual} bytes, expected {expected}")]
    Length {
        /// Codec name.
        codec: &'static str,
        /// Expected number of bytes.
        expected: usize,
        /// Number of bytes produced.
        actual: usize,
    },
    /// A buffer exceeds what the codec can address (2 GiB for the C codecs).
    #[error("{codec} buffer of {len} bytes is too large")]
    TooLarge {
        /// Codec name.
        codec: &'static str,
        /// Offending length.
        len: usize,
    },
}
