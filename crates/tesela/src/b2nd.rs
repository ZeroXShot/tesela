//! The `b2nd` metalayer: shape, chunk shape, block shape and element type.
//!
//! ```text
//! 0x97                       msgpack array of 7
//! version                    positive fixint (0)
//! ndim                       positive fixint (1..=8)
//! 0x90+ndim {0xd3 i64}*      shape
//! 0x90+ndim {0xd2 i32}*      chunk shape
//! 0x90+ndim {0xd2 i32}*      block shape
//! dtype_format               positive fixint (0 = NumPy)
//! 0xdb u32 bytes             dtype string, e.g. "<f4"
//! ```
//!
//! Inside a chunk, the array region is padded to a multiple of the block
//! shape (the *extended chunk shape*); blocks are stored in row-major order
//! of the block grid and each block is row-major.

use crate::dtype::DType;
use crate::error::{Result, argument, format_err, unsupported};

/// Largest number of dimensions of a B2ND array.
pub const MAX_DIM: usize = 8;

/// The parsed `b2nd` metalayer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B2ndMeta {
    /// Metalayer version.
    pub version: u8,
    /// Array shape.
    pub shape: Vec<u64>,
    /// Chunk shape.
    pub chunkshape: Vec<u32>,
    /// Block shape.
    pub blockshape: Vec<u32>,
    /// Element type, or `None` when the metalayer predates types.
    pub dtype: Option<String>,
}

fn bad(detail: impl Into<String>) -> crate::Error {
    format_err("b2nd metalayer", detail)
}

impl B2ndMeta {
    /// Parses the metalayer.
    ///
    /// # Errors
    /// For malformed content and non-NumPy type descriptions.
    pub fn parse(m: &[u8]) -> Result<Self> {
        let mut p = 0usize;
        let byte = |p: usize| m.get(p).copied().ok_or_else(|| bad("truncated"));
        let arr_tag = byte(0)?;
        if arr_tag & 0xf0 != 0x90 || (arr_tag & 0x0f) < 5 {
            return Err(bad("not a valid b2nd msgpack array"));
        }
        let version = byte(1)?;
        let ndim = usize::from(byte(2)?);
        if ndim == 0 {
            return Err(unsupported("zero-dimensional arrays"));
        }
        if ndim > MAX_DIM {
            return Err(bad(format!("{ndim} dimensions")));
        }
        p += 3;
        let mut shape = Vec::with_capacity(ndim);
        let mut chunkshape = Vec::with_capacity(ndim);
        let mut blockshape = Vec::with_capacity(ndim);
        for (k, width) in [(0usize, 8usize), (1, 4), (2, 4)] {
            if byte(p)? != 0x90 + ndim as u8 {
                return Err(bad("shape array of the wrong length"));
            }
            p += 1;
            for _ in 0..ndim {
                let marker = byte(p)?;
                if p.checked_add(1 + width).is_none_or(|end| end > m.len()) {
                    return Err(bad("truncated"));
                }
                let v = if width == 8 {
                    if marker != 0xd3 {
                        return Err(bad("shape entry is not an int64"));
                    }
                    i64::from_be_bytes(m[p + 1..p + 9].try_into().map_err(|_| bad("shape"))?)
                } else {
                    if marker != 0xd2 {
                        return Err(bad("chunk/block shape entry is not an int32"));
                    }
                    i64::from(i32::from_be_bytes(m[p + 1..p + 5].try_into().map_err(|_| bad("shape"))?))
                };
                if v < 0 {
                    return Err(bad("negative dimension"));
                }
                match k {
                    0 => shape.push(v as u64),
                    1 => chunkshape.push(v as u32),
                    _ => blockshape.push(v as u32),
                }
                p += 1 + width;
            }
        }
        let dtype = if p < m.len() {
            let format = byte(p)?;
            if format != 0 {
                return Err(unsupported(format!("dtype format {format} (only NumPy type strings are supported)")));
            }
            if byte(p + 1)? != 0xdb || p.checked_add(6).is_none_or(|end| end > m.len()) {
                return Err(bad("dtype is not a str32"));
            }
            let len = u32::from_be_bytes(m[p + 2..p + 6].try_into().map_err(|_| bad("dtype"))?) as usize;
            if len > 4096 || p.checked_add(6).and_then(|s| s.checked_add(len)).is_none_or(|end| end > m.len()) {
                return Err(bad("truncated or oversized dtype"));
            }
            Some(String::from_utf8(m[p + 6..p + 6 + len].to_vec()).map_err(|_| bad("dtype is not UTF-8"))?)
        } else {
            None
        };
        Ok(Self { version, shape, chunkshape, blockshape, dtype })
    }

    /// Serialises the metalayer as python-blosc2 does.
    ///
    /// # Errors
    /// For more than [`MAX_DIM`] dimensions or mismatched lengths.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let ndim = self.shape.len();
        if ndim == 0 || ndim > MAX_DIM || self.chunkshape.len() != ndim || self.blockshape.len() != ndim {
            return Err(argument("shape, chunk shape and block shape need 1 to 8 equal-length dimensions"));
        }
        let mut m = vec![0x97, self.version, ndim as u8, 0x90 + ndim as u8];
        for &s in &self.shape {
            let v = i64::try_from(s).map_err(|_| argument(format!("shape extent {s} exceeds i64::MAX")))?;
            m.push(0xd3);
            m.extend_from_slice(&v.to_be_bytes());
        }
        for v in [&self.chunkshape, &self.blockshape] {
            m.push(0x90 + ndim as u8);
            for &s in v {
                let sv = i32::try_from(s).map_err(|_| argument(format!("chunk/block extent {s} exceeds i32::MAX")))?;
                m.push(0xd2);
                m.extend_from_slice(&sv.to_be_bytes());
            }
        }
        m.push(0); // NumPy dtype format
        let dtype = self.dtype.as_deref().unwrap_or("|u1");
        let dlen = u32::try_from(dtype.len()).map_err(|_| argument("dtype string too long"))?;
        m.push(0xdb);
        m.extend_from_slice(&dlen.to_be_bytes());
        m.extend_from_slice(dtype.as_bytes());
        Ok(m)
    }

    /// The element type; `typesize` describes untyped arrays.
    ///
    /// # Errors
    /// For types Tesela cannot move as bytes.
    pub fn dtype(&self, typesize: usize) -> Result<DType> {
        match &self.dtype {
            Some(s) => DType::from_numpy(s),
            None => DType::new(crate::dtype::Kind::Void, typesize),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_blosc2_bytes() {
        // b2nd metalayer written by python-blosc2 4.17 for a float32 array of
        // shape (1, 70, 150, 130), chunks (1, 48, 128, 64), blocks (1, 16, 64, 32).
        let hex = "970004 94 d30000000000000001 d30000000000000046 d30000000000000096 d30000000000000082 \
                   94 d200000001 d200000030 d200000080 d200000040 \
                   94 d200000001 d200000010 d200000040 d200000020 \
                   00 db00000003 3c6634";
        let bytes: Vec<u8> = hex
            .split_whitespace()
            .flat_map(|w| (0..w.len()).step_by(2).map(move |i| u8::from_str_radix(&w[i..i + 2], 16).unwrap()))
            .collect();
        let m = B2ndMeta::parse(&bytes).unwrap();
        assert_eq!(m.shape, vec![1, 70, 150, 130]);
        assert_eq!(m.chunkshape, vec![1, 48, 128, 64]);
        assert_eq!(m.blockshape, vec![1, 16, 64, 32]);
        assert_eq!(m.dtype.as_deref(), Some("<f4"));
        assert_eq!(m.encode().unwrap(), bytes);
        assert_eq!(bytes.len(), 91);
    }

    #[test]
    fn rejects_malformed() {
        assert!(B2ndMeta::parse(&[]).is_err());
        assert!(B2ndMeta::parse(&[0x97, 0, 9]).is_err());
        assert!(B2ndMeta::parse(&[0x97, 0, 1, 0x91, 0xd3, 0, 0]).is_err());
        let ok = B2ndMeta {
            version: 0,
            shape: vec![10],
            chunkshape: vec![5],
            blockshape: vec![5],
            dtype: Some("<f8".into()),
        }
        .encode()
        .unwrap();
        for cut in 0..ok.len() - 1 {
            let _ = B2ndMeta::parse(&ok[..cut]);
        }
        // dtype format byte: before 0xdb, the u32 length and the 3-byte "<f8".
        let mut wrong = ok;
        let at = wrong.len() - 3 - 5 - 1;
        wrong[at] = 7;
        assert!(matches!(B2ndMeta::parse(&wrong), Err(crate::Error::Unsupported(_))));
    }
}
