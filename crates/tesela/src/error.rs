//! Error type.

use tesela_codec::CodecError;

/// Errors raised by Tesela.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Reading or writing the file failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The data is not a valid Blosc2 frame, chunk or B2ND array.
    #[error("invalid {what}: {detail}")]
    Format {
        /// The structure that failed to validate.
        what: &'static str,
        /// What is wrong with it.
        detail: String,
    },
    /// The data is valid Blosc2, but uses a feature Tesela does not implement.
    ///
    /// Tesela implements the subset of Blosc2 that nnU-Net v2 and
    /// python-blosc2's defaults produce; everything else is refused with this
    /// error rather than decoded approximately. `docs/format.md` lists the
    /// supported subset.
    #[error("unsupported Blosc2 feature: {0}")]
    Unsupported(String),
    /// A compressed stream is corrupt.
    #[error(transparent)]
    Codec(#[from] CodecError),
    /// The caller passed an invalid argument.
    #[error("invalid argument: {0}")]
    Argument(String),
}

/// Result alias.
pub type Result<T, E = Error> = std::result::Result<T, E>;

pub(crate) fn format_err(what: &'static str, detail: impl Into<String>) -> Error {
    Error::Format { what, detail: detail.into() }
}

pub(crate) fn unsupported(detail: impl Into<String>) -> Error {
    Error::Unsupported(detail.into())
}

pub(crate) fn argument(detail: impl Into<String>) -> Error {
    Error::Argument(detail.into())
}
