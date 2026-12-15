//! Minimal `.npy` reading and writing (format versions 1.0 to 3.0, C order).

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use tesela::DType;

const MAGIC: &[u8] = b"\x93NUMPY";

/// An array loaded from a `.npy` file.
pub struct Npy {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Reads a C-ordered `.npy` file.
pub fn read(path: &Path) -> Result<Npy> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut pre = [0u8; 8];
    f.read_exact(&mut pre)?;
    ensure!(&pre[..6] == MAGIC, "{} is not a .npy file", path.display());
    let header_len = match pre[6] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            usize::from(u16::from_le_bytes(b))
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        v => bail!("unsupported .npy version {v}"),
    };
    ensure!(header_len <= 1 << 20, "oversized .npy header");
    let mut header = vec![0u8; header_len];
    f.read_exact(&mut header)?;
    let header = String::from_utf8(header).context(".npy header is not text")?;
    let descr = field(&header, "descr").context("no 'descr' in the .npy header")?;
    let descr = descr.trim().trim_matches(|c| c == '\'' || c == '"');
    let dtype = DType::from_numpy(descr).map_err(|e| anyhow::anyhow!("{e}"))?;
    let fortran = field(&header, "fortran_order").context("no 'fortran_order' in the .npy header")?;
    ensure!(fortran.trim() == "False", "Fortran-ordered .npy files are not supported");
    let shape_s = field(&header, "shape").context("no 'shape' in the .npy header")?;
    let shape: Vec<usize> = shape_s
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().context("bad shape in the .npy header"))
        .collect::<Result<_>>()?;
    let len = shape.iter().try_fold(dtype.size(), |a, &s| a.checked_mul(s)).context("array too large")?;
    let mut data = vec![0u8; len];
    f.read_exact(&mut data).context("truncated .npy data")?;
    Ok(Npy { dtype, shape, data })
}

/// The text of `key`'s value in a header dict like `{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }`.
fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let at = header.find(&format!("'{key}'"))?;
    let rest = &header[at + key.len() + 2..];
    let rest = rest.trim_start().strip_prefix(':')?;
    let rest = rest.trim_start();
    let end = if rest.starts_with('(') { rest.find(')')? + 1 } else { rest.find([',', '}']).unwrap_or(rest.len()) };
    Some(&rest[..end])
}

/// Writes a `.npy` file (version 1.0, or 2.0 for long headers).
pub fn write(path: &Path, dtype: DType, shape: &[usize], data: &[u8]) -> Result<()> {
    let shape_s = match shape {
        [one] => format!("({one},)"),
        _ => format!("({})", shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut dict = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {shape_s}, }}", dtype.to_numpy());
    let mut v1 = true;
    let pad_to = |dict_len: usize, prefix: usize| (64 - (prefix + dict_len + 1) % 64) % 64;
    let mut pad = pad_to(dict.len(), 10);
    if dict.len() + pad + 1 > usize::from(u16::MAX) {
        v1 = false;
        pad = pad_to(dict.len(), 12);
    }
    dict.push_str(&" ".repeat(pad));
    dict.push('\n');
    let mut w = BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    w.write_all(MAGIC)?;
    if v1 {
        w.write_all(&[1, 0])?;
        w.write_all(&(dict.len() as u16).to_le_bytes())?;
    } else {
        w.write_all(&[2, 0])?;
        w.write_all(&(dict.len() as u32).to_le_bytes())?;
    }
    w.write_all(dict.as_bytes())?;
    w.write_all(data)?;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        for shape in [vec![3usize], vec![2, 3, 4]] {
            let p = dir.path().join("a.npy");
            let n: usize = shape.iter().product();
            let data: Vec<u8> = (0..n * 2).map(|i| i as u8).collect();
            write(&p, DType::I16, &shape, &data).unwrap();
            let raw = std::fs::read(&p).unwrap();
            assert_eq!((raw.len() - data.len()) % 64, 0, "header aligned to 64 bytes");
            let a = read(&p).unwrap();
            assert_eq!(a.shape, shape);
            assert_eq!(a.dtype, DType::I16);
            assert_eq!(a.data, data);
        }
    }

    #[test]
    fn parses_numpy_headers() {
        let h = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 35, 51, 35), }";
        assert_eq!(field(h, "descr"), Some("'<f4'"));
        assert_eq!(field(h, "fortran_order"), Some("False"));
        assert_eq!(field(h, "shape"), Some("(1, 35, 51, 35)"));
    }
}
