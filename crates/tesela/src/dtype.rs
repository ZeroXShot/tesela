//! Element types of B2ND arrays.
//!
//! B2ND stores the element type as a NumPy type string (`"<f4"`, `"|u1"`,
//! ...). Tesela moves elements as opaque little-endian bytes and never
//! interprets them, except to produce the NaN of a NaN-filled chunk; it
//! accepts every fixed-size scalar NumPy type in little-endian or
//! byte-order-free form, and refuses big-endian and structured types.

use std::fmt;

use crate::error::{Result, unsupported};

/// Kind of a scalar element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Boolean (`b`).
    Bool,
    /// Signed integer (`i`).
    Int,
    /// Unsigned integer (`u`).
    UInt,
    /// IEEE 754 floating point (`f`).
    Float,
    /// Complex floating point (`c`).
    Complex,
    /// Opaque bytes (`V`), used when a frame carries no type.
    Void,
}

/// A fixed-size, little-endian element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    kind: Kind,
    size: usize,
}

impl DType {
    /// `float32`.
    pub const F32: Self = Self { kind: Kind::Float, size: 4 };
    /// `float64`.
    pub const F64: Self = Self { kind: Kind::Float, size: 8 };
    /// `int8`.
    pub const I8: Self = Self { kind: Kind::Int, size: 1 };
    /// `int16`.
    pub const I16: Self = Self { kind: Kind::Int, size: 2 };
    /// `int32`.
    pub const I32: Self = Self { kind: Kind::Int, size: 4 };
    /// `int64`.
    pub const I64: Self = Self { kind: Kind::Int, size: 8 };
    /// `uint8`.
    pub const U8: Self = Self { kind: Kind::UInt, size: 1 };
    /// `uint16`.
    pub const U16: Self = Self { kind: Kind::UInt, size: 2 };
    /// `uint32`.
    pub const U32: Self = Self { kind: Kind::UInt, size: 4 };
    /// `uint64`.
    pub const U64: Self = Self { kind: Kind::UInt, size: 8 };
    /// `bool`.
    pub const BOOL: Self = Self { kind: Kind::Bool, size: 1 };

    /// Builds a type from its kind and size in bytes.
    ///
    /// # Errors
    /// For sizes that NumPy does not define for the kind.
    pub fn new(kind: Kind, size: usize) -> Result<Self> {
        let ok = match kind {
            Kind::Bool => size == 1,
            Kind::Int | Kind::UInt => matches!(size, 1 | 2 | 4 | 8),
            Kind::Float => matches!(size, 2 | 4 | 8),
            Kind::Complex => matches!(size, 8 | 16),
            Kind::Void => size > 0,
        };
        if ok { Ok(Self { kind, size }) } else { Err(unsupported(format!("element type {kind:?} of {size} bytes"))) }
    }

    /// Parses a NumPy type string such as `"<f4"` or `"|u1"`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) for big-endian,
    /// structured, object and unknown types.
    pub fn from_numpy(s: &str) -> Result<Self> {
        let bytes = s.as_bytes();
        if bytes.len() < 3 {
            return Err(unsupported(format!("element type {s:?}")));
        }
        match bytes[0] {
            b'<' | b'|' => {}
            b'>' => return Err(unsupported(format!("big-endian element type {s:?}"))),
            _ => return Err(unsupported(format!("element type {s:?}"))),
        }
        let kind = match bytes[1] {
            b'b' => Kind::Bool,
            b'i' => Kind::Int,
            b'u' => Kind::UInt,
            b'f' => Kind::Float,
            b'c' => Kind::Complex,
            b'V' => Kind::Void,
            _ => return Err(unsupported(format!("element type {s:?}"))),
        };
        let size: usize = s[2..].parse().map_err(|_| unsupported(format!("element type {s:?}")))?;
        let dtype = Self::new(kind, size)?;
        // NumPy writes '|' exactly for single-byte types and voids.
        if (bytes[0] == b'|') != (size == 1 || kind == Kind::Void) {
            return Err(unsupported(format!("element type {s:?}")));
        }
        Ok(dtype)
    }

    /// The NumPy type string (`"<f4"`, `"|u1"`, ...).
    #[must_use]
    pub fn to_numpy(&self) -> String {
        let order = if self.size == 1 || self.kind == Kind::Void { '|' } else { '<' };
        let code = match self.kind {
            Kind::Bool => 'b',
            Kind::Int => 'i',
            Kind::UInt => 'u',
            Kind::Float => 'f',
            Kind::Complex => 'c',
            Kind::Void => 'V',
        };
        format!("{order}{code}{}", self.size)
    }

    /// Kind of element.
    #[must_use]
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Size of one element in bytes.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Bytes of a quiet NaN for float types of 4 or 8 bytes, as C-Blosc2
    /// writes for NaN-filled chunks.
    pub(crate) fn nan_bytes(size: usize) -> Option<Vec<u8>> {
        match size {
            4 => Some(f32::NAN.to_bits().to_le_bytes().to_vec()),
            8 => Some(f64::NAN.to_bits().to_le_bytes().to_vec()),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_numpy())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_prints() {
        for s in ["<f4", "<f8", "<f2", "|u1", "|i1", "|b1", "<i2", "<u2", "<i4", "<u8", "<c8", "<c16", "|V16"] {
            assert_eq!(DType::from_numpy(s).unwrap().to_numpy(), s);
        }
        assert_eq!(DType::from_numpy("<f4").unwrap(), DType::F32);
        assert_eq!(DType::from_numpy("<i2").unwrap(), DType::I16);
    }

    #[test]
    fn refuses_what_it_cannot_move_bytewise() {
        for s in [">f4", "<f3", "|f4", "<u1", "O", "<U8", "<M8[ns]", "", "<f", "[('a', '<i4')]", "<b2"] {
            assert!(DType::from_numpy(s).is_err(), "{s} should be refused");
        }
    }

    #[test]
    fn nan_patterns() {
        assert_eq!(DType::nan_bytes(4).unwrap(), 0x7fc0_0000_u32.to_le_bytes());
        assert_eq!(DType::nan_bytes(8).unwrap(), 0x7ff8_0000_0000_0000_u64.to_le_bytes());
        assert!(DType::nan_bytes(2).is_none());
    }
}
