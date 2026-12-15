//! Where frames are read from.
//!
//! By default Tesela reads files with positional reads (`pread`): a read
//! touches only the byte ranges of the blocks it decodes, the same file can
//! be read from any number of threads at once, and a file truncated or
//! rewritten underneath a reader yields an error instead of a `SIGBUS`.
//!
//! Memory sources hand out slices without copying. [`MmapSource`] (feature
//! `mmap`, on by default) maps a file instead, as python-blosc2 does with
//! `mmap_mode="r"`: chunks are decoded straight from the page cache, which
//! saves one copy of the compressed bytes (3-13% of a large 3D crop on the
//! reference machine), at the price of the contract on [`MmapSource::open`].

use std::fs::File;
use std::io;
use std::path::Path;

/// Random-access, read-only bytes.
pub trait Source: Send + Sync {
    /// Total length in bytes.
    fn len(&self) -> u64;

    /// Whether the source is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills `buf` with the bytes at `offset`.
    ///
    /// # Errors
    /// If the range lies outside the source or the read fails.
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;

    /// The whole contents, when they are already in memory.
    fn as_bytes(&self) -> Option<&[u8]> {
        None
    }
}

/// A file, read with positional reads.
#[derive(Debug)]
pub struct FileSource {
    file: File,
    len: u64,
}

impl FileSource {
    /// Opens a file for reading.
    ///
    /// # Errors
    /// If the file cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}

impl Source for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        if offset.checked_add(buf.len() as u64).is_none_or(|end| end > self.len) {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read past the end of the file"));
        }
        read_at(&self.file, buf, offset)
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "file shrank while reading")),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// A file mapped read-only into memory (feature `mmap`).
///
/// Chunks are decoded straight from the map. The header and the chunk index
/// are still read with positional reads: on a file that is not in the page
/// cache, a fault on the map reads ahead far more than those few bytes.
#[cfg(feature = "mmap")]
#[derive(Debug)]
pub struct MmapSource {
    file: File,
    map: memmap2::Mmap,
}

#[cfg(feature = "mmap")]
impl MmapSource {
    /// Maps the file at `path` read-only.
    ///
    /// # Errors
    /// If the file cannot be opened or mapped.
    ///
    /// # Safety
    /// The file must not be truncated or written to while the source, or an
    /// [`Array`](crate::Array) made from it, is alive: a truncation turns the
    /// next access to a lost page into `SIGBUS`, and a write changes bytes
    /// that the reader treats as immutable. Files replaced by renaming a new
    /// file over them, as nnU-Net and [`write_file`](crate::write_file) do,
    /// are safe: the map keeps the old file.
    #[allow(unsafe_code)]
    pub unsafe fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the caller guarantees that the file stays unchanged while
        // mapped (see above); the map is read-only and never handed out mutably.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { file, map })
    }
}

#[cfg(feature = "mmap")]
impl Source for MmapSource {
    fn len(&self) -> u64 {
        self.map.len() as u64
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        if offset.checked_add(buf.len() as u64).is_none_or(|end| end > self.len()) {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read past the end of the file"));
        }
        read_at(&self.file, buf, offset)
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(&self.map)
    }
}

impl<S: Source + ?Sized> Source for Box<S> {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        (**self).read_exact_at(buf, offset)
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        (**self).as_bytes()
    }
}

pub(crate) fn slice_read(bytes: &[u8], buf: &mut [u8], offset: u64) -> io::Result<()> {
    let start = usize::try_from(offset).map_err(|_| io::Error::from(io::ErrorKind::UnexpectedEof))?;
    match start.checked_add(buf.len()) {
        Some(end) if end <= bytes.len() => {
            buf.copy_from_slice(&bytes[start..end]);
            Ok(())
        }
        _ => Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read past the end of the buffer")),
    }
}

impl Source for Vec<u8> {
    fn len(&self) -> u64 {
        self.as_slice().len() as u64
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        slice_read(self, buf, offset)
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl Source for &[u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        slice_read(self, buf, offset)
    }

    fn as_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_and_memory_reads_agree() {
        let data: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.bin");
        std::fs::write(&path, &data).unwrap();
        let f = FileSource::open(&path).unwrap();
        assert_eq!(f.len(), 1000);
        let mut a = [0u8; 10];
        let mut b = [0u8; 10];
        f.read_exact_at(&mut a, 990).unwrap();
        data.read_exact_at(&mut b, 990).unwrap();
        assert_eq!(a, b);
        assert!(f.read_exact_at(&mut a, 991).is_err());
        assert!(data.read_exact_at(&mut a, 991).is_err());
        assert!(data.as_slice().read_exact_at(&mut a, u64::MAX).is_err());
        assert!(f.read_exact_at(&mut a, u64::MAX - 3).is_err());
    }

    #[cfg(feature = "mmap")]
    #[test]
    #[allow(unsafe_code)]
    fn mapped_reads_agree() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.bin");
        std::fs::write(&path, &data).unwrap();
        // SAFETY: the file is private to this test and never modified.
        let m: Box<dyn Source> = Box::new(unsafe { MmapSource::open(&path) }.unwrap());
        assert_eq!(m.len(), 5000);
        assert_eq!(m.as_bytes(), Some(data.as_slice()));
        let mut a = [0u8; 16];
        m.read_exact_at(&mut a, 4984).unwrap();
        assert_eq!(a[..], data[4984..]);
        assert!(m.read_exact_at(&mut a, 4985).is_err());
    }
}
