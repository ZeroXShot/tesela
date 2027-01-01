//! Tesela reads and writes the Blosc2 B2ND arrays (`.b2nd` files) that
//! nnU-Net v2 stores its preprocessed cases in.
//!
//! It implements the part of Blosc2 those files use: contiguous frames,
//! the `b2nd` metalayer, LZ4, LZ4HC, Zstandard and BloscLZ streams, byte
//! shuffle and bytedelta filters, and special (zero, NaN, value) chunks.
//! Reads decode only the blocks a region touches, and only the prefix of a
//! block that the region needs, straight into the caller's buffer. Writes
//! stream the frame to disk chunk by chunk.
//!
//! ```no_run
//! # fn main() -> tesela::Result<()> {
//! let a = tesela::Array::open("case_000.b2nd")?;
//! assert_eq!(a.dtype(), tesela::DType::F32);
//! // A 1 x 64 x 128 x 128 patch, as bytes in C order.
//! let patch = a.read_box(&[0, 10, 20, 30], &[1, 74, 148, 158], 1)?;
//! # let _ = patch;
//! # Ok(())
//! # }
//! ```
//!
//! Everything here is safe Rust; the codecs live in `tesela-codec`.
#![deny(unsafe_code)] // allowed in one place only: `MmapSource::open`

mod array;
pub mod b2nd;
pub mod chunk;
pub mod dtype;
mod error;
pub mod frame;
mod geom;
pub mod nnunet;
pub mod source;
pub mod write;

pub use array::{Array, ChunkCounts, ChunkKind, read_meta};
pub use chunk::{Compressor, SplitMode};
pub use dtype::{DType, Kind};
pub use error::{Error, Result};
#[cfg(feature = "mmap")]
pub use source::MmapSource;
pub use source::{FileSource, Source};
pub use write::{
    Durability, FileStreamWriter, StreamWriter, WriteOptions, WriteStats, write_file, write_file_configured,
    write_file_with,
};
