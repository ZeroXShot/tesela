//! Contiguous Blosc2 frames (*cframes*), the container of a `.b2nd` file.
//!
//! ```text
//! header   msgpack array: magic "b2frame", lengths, sizes, codec, filters,
//!          then the metalayers (the "b2nd" one holds the array geometry)
//! chunks   the data chunks, back to back
//! index    one more chunk: an int64 offset per data chunk (relative to the
//!          end of the header), or a special code for chunks without data
//! trailer  msgpack array: variable-length metalayers, trailer length,
//!          fingerprint
//! ```
//!
//! All integers in the header and trailer are big-endian; inside chunks they
//! are little-endian. Byte positions follow `frame.h` of C-Blosc2.

use crate::chunk::{self, ChunkHeader, Scratch, Special};
use crate::error::{Result, format_err, unsupported};

/// Minimum header length (fixed fields, before metalayers).
pub const HEADER_MINLEN: usize = 87;
/// Minimum trailer length.
pub const TRAILER_MINLEN: usize = 25;
/// Position of the trailer length, counted from the end of the frame.
const TRAILER_LEN_OFFSET: usize = 22;

// Header field positions (from frame.h).
const HEADER_LEN: usize = 11;
const FRAME_LEN: usize = 16;
const FLAGS: usize = 25;
const FRAME_TYPE: usize = 26;
const CODECS: usize = 27;
const OTHER_FLAGS: usize = 28;
const NBYTES: usize = 30;
const CBYTES: usize = 39;
const TYPESIZE: usize = 48;
const BLOCKSIZE: usize = 53;
const CHUNKSIZE: usize = 58;
/// Offset of the compression thread count (big-endian `i16`) in a frame header.
pub(crate) const NTHREADS_C_OFFSET: usize = 63;
const NTHREADS_C: usize = NTHREADS_C_OFFSET;
const NTHREADS_D: usize = 66;
const HAS_VLMETA: usize = 68;
const FILTER_PIPELINE: usize = 70;
const UDCODEC: usize = 77;
const CODEC_META: usize = 78;
const OTHER_FLAGS2: usize = 85;
const METALAYERS: usize = 87;

/// Frame format version written for fixed-size chunks.
const FRAME_VERSION_RC1: u8 = 2;
const FRAME_VERSION_MAX: u8 = 3;
const OFFSETS_64: u8 = 0x10;
const VARIABLE_CHUNKS: u8 = 0x40;
const VL_BLOCKS: u8 = 0x80;
const TRAILER_VERSION: u8 = 1;

/// Upper bound on the number of chunks in a frame Tesela opens or writes
/// (4 194 304). Chunks of zeros take no space in a frame, so a small file can
/// declare many; opening one costs about 40 bytes per chunk (index entries,
/// chunk ends, and the decoded index while it is parsed), at most about
/// 170 MB here. nnU-Net's arrays have thousands of chunks at most.
pub const MAX_CHUNKS: u64 = 1 << 22;
/// Upper bound on a frame header length (16 MiB). Real headers are a few
/// hundred bytes; this prevents an untrusted header length field from
/// triggering a gigabyte allocation before parsing.
pub const MAX_HEADER_LEN: usize = 16 * 1024 * 1024;
/// Upper bound on a frame trailer length (16 MiB).
pub const MAX_TRAILER_LEN: usize = 16 * 1024 * 1024;
/// Upper bound on the compressed chunk index size for [`MAX_CHUNKS`] chunks.
pub const MAX_INDEX_CBYTES: usize = (MAX_CHUNKS as usize) * 8 + 64 * 1024;

fn bad(detail: impl Into<String>) -> crate::Error {
    format_err("frame", detail)
}

fn be_i32(b: &[u8], at: usize) -> i32 {
    i32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn be_u16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

fn be_i64(b: &[u8], at: usize) -> i64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    i64::from_be_bytes(a)
}

fn expect(b: &[u8], at: usize, byte: u8, field: &str) -> Result<()> {
    if b[at] == byte { Ok(()) } else { Err(bad(format!("{field}: expected 0x{byte:02x}, found 0x{:02x}", b[at]))) }
}

/// A named metalayer and its content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metalayer {
    /// Name (at most 31 bytes).
    pub name: String,
    /// Raw content.
    pub content: Vec<u8>,
}

/// The fixed fields of a frame header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    /// Length of the header, metalayers included.
    pub header_len: usize,
    /// Length of the whole frame.
    pub frame_len: u64,
    /// Frame format version.
    pub version: u8,
    /// Codec identifier (`compcode`).
    pub compcode: u8,
    /// Compression level.
    pub clevel: u8,
    /// Split mode (`BLOSC_*_SPLIT`).
    pub splitmode: u8,
    /// Total uncompressed size of the chunks.
    pub nbytes: u64,
    /// Total compressed size of the chunks.
    pub cbytes: u64,
    /// Element size.
    pub typesize: usize,
    /// Block size.
    pub blocksize: usize,
    /// Chunk size (uncompressed).
    pub chunksize: usize,
    /// Threads used to compress.
    pub nthreads_c: i16,
    /// Threads suggested to decompress.
    pub nthreads_d: i16,
    /// Whether the trailer has variable-length metalayers.
    pub has_vlmeta: bool,
    /// Filter pipeline.
    pub filters: [u8; chunk::MAX_FILTERS],
    /// Filter parameters.
    pub filters_meta: [u8; chunk::MAX_FILTERS],
    /// Codec parameter.
    pub codec_meta: u8,
    /// Metalayers.
    pub metalayers: Vec<Metalayer>,
}

impl FrameHeader {
    /// Reads the header length from the first bytes of a frame.
    ///
    /// # Errors
    /// If the bytes do not start a frame.
    pub fn peek_len(b: &[u8]) -> Result<usize> {
        if b.len() < HEADER_MINLEN {
            return Err(bad(format!("{} bytes cannot hold a frame header", b.len())));
        }
        if &b[1..10] != b"\xa8b2frame\0" || b[0] != 0x9e {
            return Err(bad("missing \"b2frame\" magic"));
        }
        expect(b, HEADER_LEN - 1, 0xd2, "header length")?;
        let len = be_i32(b, HEADER_LEN);
        if len < HEADER_MINLEN as i32 {
            return Err(bad(format!("header length {len} too small")));
        }
        let len = len as usize;
        if len > MAX_HEADER_LEN {
            return Err(bad(format!("header length {len} exceeds limit of {MAX_HEADER_LEN} bytes")));
        }
        Ok(len)
    }

    /// Parses a frame header; `b` must hold the whole header.
    ///
    /// # Errors
    /// For malformed headers and frame features Tesela does not implement.
    pub fn parse(b: &[u8]) -> Result<Self> {
        let header_len = Self::peek_len(b)?;
        if b.len() < header_len {
            return Err(bad("truncated header"));
        }
        expect(b, FRAME_LEN - 1, 0xcf, "frame length")?;
        let frame_len = u64::from_be_bytes(b[FRAME_LEN..FRAME_LEN + 8].try_into().map_err(|_| bad("frame length"))?);
        expect(b, FLAGS - 1, 0xa4, "flags")?;
        let general = b[FLAGS];
        let version = general & 0x0f;
        if version == 0 || version > FRAME_VERSION_MAX {
            return Err(unsupported(format!("frame format version {version}")));
        }
        if general & OFFSETS_64 == 0 {
            return Err(unsupported("frames with 32-bit chunk offsets"));
        }
        if general & VARIABLE_CHUNKS != 0 {
            return Err(unsupported("frames with variable-size chunks"));
        }
        if general & VL_BLOCKS != 0 {
            return Err(unsupported("frames with variable-length blocks"));
        }
        if b[FRAME_TYPE] != 0 {
            return Err(unsupported("sparse (directory) frames"));
        }
        for (at, marker, field) in [
            (NBYTES - 1, 0xd3, "nbytes"),
            (CBYTES - 1, 0xd3, "cbytes"),
            (TYPESIZE - 1, 0xd2, "typesize"),
            (BLOCKSIZE - 1, 0xd2, "blocksize"),
            (CHUNKSIZE - 1, 0xd2, "chunksize"),
            (NTHREADS_C - 1, 0xd1, "nthreads_c"),
            (NTHREADS_D - 1, 0xd1, "nthreads_d"),
            (FILTER_PIPELINE - 1, 0xd8, "filter pipeline"),
        ] {
            expect(b, at, marker, field)?;
        }
        let nbytes = be_i64(b, NBYTES);
        let cbytes = be_i64(b, CBYTES);
        let typesize = be_i32(b, TYPESIZE);
        let blocksize = be_i32(b, BLOCKSIZE);
        let chunksize = be_i32(b, CHUNKSIZE);
        if nbytes < 0 || cbytes < 0 || typesize <= 0 || blocksize < 0 || chunksize < 0 {
            return Err(bad("negative sizes"));
        }
        if chunksize == 0 && nbytes > 0 {
            return Err(unsupported("frames with variable-size chunks"));
        }
        let has_vlmeta = match b[HAS_VLMETA] {
            0xc2 => false,
            0xc3 => true,
            other => return Err(bad(format!("vlmeta flag 0x{other:02x}"))),
        };
        let nfilters = usize::from(b[FILTER_PIPELINE]);
        if nfilters > chunk::MAX_FILTERS {
            return Err(unsupported(format!("{nfilters} filters")));
        }
        let mut filters = [0u8; chunk::MAX_FILTERS];
        let mut filters_meta = [0u8; chunk::MAX_FILTERS];
        filters.copy_from_slice(&b[FILTER_PIPELINE + 1..FILTER_PIPELINE + 7]);
        filters_meta.copy_from_slice(&b[FILTER_PIPELINE + 9..FILTER_PIPELINE + 15]);
        let mut compcode = b[CODECS] & 0x0f;
        if compcode == 6 {
            compcode = b[UDCODEC];
        }
        let metalayers = parse_metalayers(&b[..header_len])?;
        Ok(Self {
            header_len,
            frame_len,
            version,
            compcode,
            clevel: b[CODECS] >> 4,
            splitmode: b[OTHER_FLAGS] + 1,
            nbytes: nbytes as u64,
            cbytes: cbytes as u64,
            typesize: typesize as usize,
            blocksize: blocksize as usize,
            chunksize: chunksize as usize,
            nthreads_c: i16::from_be_bytes([b[NTHREADS_C], b[NTHREADS_C + 1]]),
            nthreads_d: i16::from_be_bytes([b[NTHREADS_D], b[NTHREADS_D + 1]]),
            has_vlmeta,
            filters,
            filters_meta,
            codec_meta: b[CODEC_META],
            metalayers,
        })
    }

    /// Number of chunks.
    #[must_use]
    pub fn nchunks(&self) -> u64 {
        if self.chunksize == 0 { 0 } else { self.nbytes.div_ceil(self.chunksize as u64) }
    }

    /// Content of a metalayer.
    #[must_use]
    pub fn metalayer(&self, name: &str) -> Option<&[u8]> {
        self.metalayers.iter().find(|m| m.name == name).map(|m| m.content.as_slice())
    }

    /// Byte position where the chunk index starts.
    #[must_use]
    pub fn index_offset(&self) -> u64 {
        self.header_len as u64 + self.cbytes
    }
}

/// Parses `0x93 0xcd <u16> 0xde <u16 n> {fixstr name, 0xd2 <i32 offset>}* 0xdc <u16 n> {0xc6 <u32 len> bytes}*`.
fn parse_metalayers(h: &[u8]) -> Result<Vec<Metalayer>> {
    let mut p = METALAYERS;
    let need = |p: usize, n: usize| -> Result<()> {
        if p.checked_add(n).is_some_and(|end| end <= h.len()) {
            Ok(())
        } else {
            Err(bad("metalayers run past the header"))
        }
    };
    need(p, 7)?;
    expect(h, p, 0x93, "metalayers")?;
    expect(h, p + 1, 0xcd, "metalayer index size")?;
    expect(h, p + 4, 0xde, "metalayer map")?;
    let n = usize::from(be_u16(h, p + 5));
    p += 7;
    let mut entries = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        need(p, 1)?;
        if h[p] & 0xe0 != 0xa0 {
            return Err(bad("metalayer name is not a short string"));
        }
        let len = usize::from(h[p] & 0x1f);
        need(p + 1, len + 5)?;
        let name = std::str::from_utf8(&h[p + 1..p + 1 + len]).map_err(|_| bad("metalayer name is not UTF-8"))?;
        expect(h, p + 1 + len, 0xd2, "metalayer offset")?;
        let off = be_i32(h, p + 2 + len);
        entries.push((name.to_owned(), off));
        p += len + 6;
    }
    need(p, 3)?;
    expect(h, p, 0xdc, "metalayer contents")?;
    if usize::from(be_u16(h, p + 1)) != n {
        return Err(bad("metalayer count mismatch"));
    }
    let contents_start = p + 3;
    let mut out = Vec::with_capacity(entries.len());
    for (name, off) in entries {
        let off = usize::try_from(off).map_err(|_| bad("negative metalayer offset"))?;
        if off < contents_start {
            return Err(bad("metalayer offset points into the header or map"));
        }
        need(off, 5)?;
        expect(h, off, 0xc6, "metalayer content")?;
        let len = be_i32(h, off + 1);
        let len = usize::try_from(len).map_err(|_| bad("negative metalayer length"))?;
        need(off + 5, len)?;
        out.push(Metalayer { name, content: h[off + 5..off + 5 + len].to_vec() });
    }
    Ok(out)
}

/// Where a chunk is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkRef {
    /// Stored at this offset from the end of the header.
    At(u64),
    /// Not stored: every element has the special value.
    Special(Special),
}

/// Decodes the chunk index; `tail` holds the frame from the index chunk to
/// the end of the frame.
///
/// # Errors
/// If the index is malformed or does not fit the frame.
pub fn parse_index(h: &FrameHeader, tail: &[u8], scratch: &mut Scratch) -> Result<(Vec<ChunkRef>, usize)> {
    let nchunks = h.nchunks();
    if nchunks > MAX_CHUNKS {
        return Err(unsupported(format!("{nchunks} chunks (Tesela opens up to {MAX_CHUNKS})")));
    }
    if nchunks == 0 {
        return Ok((Vec::new(), 0));
    }
    let ch = ChunkHeader::parse(tail).map_err(|e| bad(format!("chunk index: {e}")))?;
    let expected =
        usize::try_from(nchunks).ok().and_then(|n| n.checked_mul(8)).ok_or_else(|| bad("chunk index size overflow"))?;
    if ch.nbytes != expected {
        return Err(bad(format!("chunk index holds {} bytes for {nchunks} chunks", ch.nbytes)));
    }
    if ch.cbytes > tail.len() {
        return Err(bad("chunk index runs past the frame"));
    }
    let mut raw = vec![0u8; expected];
    chunk::decode_chunk(&tail[..ch.cbytes], &mut raw, scratch)?;
    let mut refs = Vec::with_capacity(nchunks as usize);
    for (i, e) in raw.as_chunks::<8>().0.iter().enumerate() {
        let v = i64::from_le_bytes(*e);
        if v >= 0 {
            let v = v as u64;
            if v.checked_add(chunk::MIN_HEADER_LEN as u64).is_none_or(|end| end > h.cbytes) {
                return Err(bad(format!("chunk {i} at offset {v} lies outside the {} chunk bytes", h.cbytes)));
            }
            refs.push(ChunkRef::At(v));
        } else {
            let code = ((v as u64) >> 56) as u8 & 0x7;
            match Special::from_code(code) {
                Some(s @ (Special::Zero | Special::Nan | Special::Uninit)) => refs.push(ChunkRef::Special(s)),
                _ => return Err(bad(format!("chunk {i} has an invalid special code {code}"))),
            }
        }
    }
    Ok((refs, ch.cbytes))
}

/// Names of the variable-length metalayers in a trailer.
///
/// # Errors
/// If the trailer is malformed.
pub fn parse_trailer(trailer: &[u8]) -> Result<Vec<String>> {
    let t = trailer;
    if t.len() < TRAILER_MINLEN {
        return Err(bad("trailer too short"));
    }
    if t[0] != 0x94 || t[2] != 0x93 || t[3] != 0xcd || t[6] != 0xde {
        return Err(bad("malformed trailer"));
    }
    if t[1] > 0x7f {
        return Err(bad("trailer version"));
    }
    let n = usize::from(be_u16(t, 7));
    let mut p = 9;
    let mut names = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        if p >= t.len() || t[p] & 0xe0 != 0xa0 {
            return Err(bad("malformed vlmetalayer name"));
        }
        let len = usize::from(t[p] & 0x1f);
        if p.checked_add(len).and_then(|e| e.checked_add(6)).is_none_or(|end| end > t.len()) {
            return Err(bad("truncated vlmetalayer index"));
        }
        names.push(String::from_utf8_lossy(&t[p + 1..p + 1 + len]).into_owned());
        p += len + 6;
    }
    Ok(names)
}

/// Locates the trailer: returns its length.
///
/// # Errors
/// If the frame end does not hold a valid trailer length.
pub fn trailer_len(frame_end: &[u8]) -> Result<usize> {
    if frame_end.len() < TRAILER_MINLEN {
        return Err(bad("frame too short for a trailer"));
    }
    let at = frame_end.len() - TRAILER_LEN_OFFSET;
    if frame_end[at - 1] != 0xce || frame_end[frame_end.len() - 18] != 0xd8 {
        return Err(bad("malformed trailer end"));
    }
    let len = u32::from_be_bytes([frame_end[at], frame_end[at + 1], frame_end[at + 2], frame_end[at + 3]]) as usize;
    if len < TRAILER_MINLEN || len > frame_end.len() || len > MAX_TRAILER_LEN {
        return Err(bad(format!("trailer length {len}")));
    }
    Ok(len)
}

/// Fields of a frame header to write.
#[derive(Clone, Debug)]
pub struct HeaderSpec<'a> {
    /// Codec identifier.
    pub compcode: u8,
    /// Compression level.
    pub clevel: u8,
    /// Split mode identifier.
    pub splitmode: u8,
    /// Element size.
    pub typesize: usize,
    /// Block size.
    pub blocksize: usize,
    /// Chunk size.
    pub chunksize: usize,
    /// Threads used to compress.
    pub nthreads_c: i16,
    /// Threads suggested to decompress.
    pub nthreads_d: i16,
    /// Filter pipeline.
    pub filters: [u8; chunk::MAX_FILTERS],
    /// Filter parameters.
    pub filters_meta: [u8; chunk::MAX_FILTERS],
    /// Metalayers (name, content).
    pub metalayers: &'a [(&'a str, &'a [u8])],
}

/// Builds a frame header as C-Blosc2's `new_header_frame` does. The size
/// fields are filled in by [`patch_header`].
///
/// # Errors
/// For invalid split modes, oversized sizes/metalayers, or metalayer names
/// of 32 bytes or more.
pub fn build_header(spec: &HeaderSpec<'_>) -> Result<Vec<u8>> {
    if spec.splitmode == 0 || spec.splitmode > 4 {
        return Err(crate::error::argument(format!("split mode {} outside 1..=4", spec.splitmode)));
    }
    let typesize = i32::try_from(spec.typesize).map_err(|_| crate::error::argument("typesize too large"))?;
    let blocksize = i32::try_from(spec.blocksize).map_err(|_| crate::error::argument("blocksize too large"))?;
    let chunksize = i32::try_from(spec.chunksize).map_err(|_| crate::error::argument("chunksize too large"))?;
    let mut h = vec![0u8; HEADER_MINLEN];
    h[0] = 0x9e;
    h[1] = 0xa8;
    h[2..10].copy_from_slice(b"b2frame\0");
    h[HEADER_LEN - 1] = 0xd2;
    h[FRAME_LEN - 1] = 0xcf;
    h[FLAGS - 1] = 0xa4;
    h[FLAGS] = FRAME_VERSION_RC1 + OFFSETS_64;
    h[FRAME_TYPE] = 0;
    h[CODECS] = (spec.compcode & 0x0f) | (spec.clevel << 4);
    h[OTHER_FLAGS] = spec.splitmode - 1;
    h[NBYTES - 1] = 0xd3;
    h[CBYTES - 1] = 0xd3;
    h[TYPESIZE - 1] = 0xd2;
    h[TYPESIZE..TYPESIZE + 4].copy_from_slice(&typesize.to_be_bytes());
    h[BLOCKSIZE - 1] = 0xd2;
    h[BLOCKSIZE..BLOCKSIZE + 4].copy_from_slice(&blocksize.to_be_bytes());
    h[CHUNKSIZE - 1] = 0xd2;
    h[CHUNKSIZE..CHUNKSIZE + 4].copy_from_slice(&chunksize.to_be_bytes());
    h[NTHREADS_C - 1] = 0xd1;
    h[NTHREADS_C..NTHREADS_C + 2].copy_from_slice(&spec.nthreads_c.to_be_bytes());
    h[NTHREADS_D - 1] = 0xd1;
    h[NTHREADS_D..NTHREADS_D + 2].copy_from_slice(&spec.nthreads_d.to_be_bytes());
    h[HAS_VLMETA] = 0xc2;
    h[FILTER_PIPELINE - 1] = 0xd8;
    h[FILTER_PIPELINE] = chunk::MAX_FILTERS as u8;
    h[FILTER_PIPELINE + 1..FILTER_PIPELINE + 7].copy_from_slice(&spec.filters);
    h[FILTER_PIPELINE + 9..FILTER_PIPELINE + 15].copy_from_slice(&spec.filters_meta);
    h[UDCODEC] = spec.compcode;
    h[CODEC_META] = 0;
    h[OTHER_FLAGS2] = 0;

    // Metalayers: index map, then contents.
    let n = spec.metalayers.len();
    if n > 16 {
        return Err(crate::error::argument("at most 16 metalayers"));
    }
    h.push(0x93);
    h.push(0xcd);
    h.extend_from_slice(&[0, 0]); // map size, patched below
    h.push(0xde);
    h.extend_from_slice(&(n as u16).to_be_bytes());
    let mut slots = Vec::with_capacity(n);
    for (name, _) in spec.metalayers {
        if name.len() >= 32 {
            return Err(crate::error::argument(format!("metalayer name {name:?} is too long")));
        }
        h.push(0xa0 + name.len() as u8);
        h.extend_from_slice(name.as_bytes());
        h.push(0xd2);
        slots.push(h.len());
        h.extend_from_slice(&[0; 4]);
    }
    let map_size =
        u16::try_from(h.len() - HEADER_MINLEN).map_err(|_| crate::error::argument("metalayer map exceeds 64 KiB"))?;
    h[METALAYERS + 2..METALAYERS + 4].copy_from_slice(&map_size.to_be_bytes());
    h.push(0xdc);
    h.extend_from_slice(&(n as u16).to_be_bytes());
    for ((_, content), slot) in spec.metalayers.iter().zip(slots) {
        let at = i32::try_from(h.len()).map_err(|_| crate::error::argument("frame header too large"))?;
        h[slot..slot + 4].copy_from_slice(&at.to_be_bytes());
        let clen = u32::try_from(content.len()).map_err(|_| crate::error::argument("metalayer content too large"))?;
        h.push(0xc6);
        h.extend_from_slice(&clen.to_be_bytes());
        h.extend_from_slice(content);
    }
    if h.len() > MAX_HEADER_LEN {
        return Err(crate::error::argument("frame header exceeds maximum length"));
    }
    let len = i32::try_from(h.len()).map_err(|_| crate::error::argument("frame header too large"))?;
    h[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&len.to_be_bytes());
    Ok(h)
}

/// Fills the size fields of a header built by [`build_header`].
pub fn patch_header(h: &mut [u8], frame_len: u64, nbytes: u64, cbytes: u64) {
    h[FRAME_LEN..FRAME_LEN + 8].copy_from_slice(&frame_len.to_be_bytes());
    h[NBYTES..NBYTES + 8].copy_from_slice(&(nbytes as i64).to_be_bytes());
    h[CBYTES..CBYTES + 8].copy_from_slice(&(cbytes as i64).to_be_bytes());
}

/// Builds a trailer without variable-length metalayers, as
/// `frame_update_trailer` does.
#[must_use]
pub fn build_trailer() -> Vec<u8> {
    let mut t = vec![0x94, TRAILER_VERSION, 0x93, 0xcd, 0, 0, 0xde, 0, 0];
    let map_size = (t.len() - 3) as u16;
    t[4..6].copy_from_slice(&map_size.to_be_bytes());
    t.extend_from_slice(&[0xdc, 0, 0]);
    let len = (t.len() + 23) as u32;
    t.push(0xce);
    t.extend_from_slice(&len.to_be_bytes());
    t.push(0xd8);
    t.push(0); // no fingerprint
    t.extend_from_slice(&[0; 16]);
    t
}

/// The index entry of a special chunk.
#[must_use]
pub fn special_offset(s: Special) -> i64 {
    let code: u64 = match s {
        Special::Zero => 1,
        Special::Nan => 2,
        Special::Value => 3,
        Special::Uninit => 4,
    };
    ((1u64 << 63) | (code << 56)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let meta = [("b2nd", &b"\x97\x00\x01"[..])];
        let spec = HeaderSpec {
            compcode: 2,
            clevel: 5,
            splitmode: 3,
            typesize: 4,
            blocksize: 131_072,
            chunksize: 1_572_864,
            nthreads_c: 4,
            nthreads_d: 1,
            filters: [1, 0, 0, 0, 0, 0],
            filters_meta: [0; 6],
            metalayers: &meta,
        };
        let mut h = build_header(&spec).unwrap();
        patch_header(&mut h, 12_345, 2 * 1_572_864, 999);
        let p = FrameHeader::parse(&h).unwrap();
        assert_eq!(p.header_len, h.len());
        assert_eq!(p.frame_len, 12_345);
        assert_eq!((p.compcode, p.clevel, p.splitmode), (2, 5, 3));
        assert_eq!((p.nbytes, p.cbytes, p.typesize, p.blocksize, p.chunksize), (3_145_728, 999, 4, 131_072, 1_572_864));
        assert_eq!(p.nchunks(), 2);
        assert_eq!(p.filters, [1, 0, 0, 0, 0, 0]);
        assert_eq!(p.metalayer("b2nd"), Some(&b"\x97\x00\x01"[..]));
        // Same layout as C-Blosc2: one metalayer "b2nd" gives a map of 17 bytes.
        assert_eq!(&h[87..94], &[0x93, 0xcd, 0x00, 0x11, 0xde, 0x00, 0x01]);
    }

    #[test]
    fn trailer_round_trip() {
        let t = build_trailer();
        assert_eq!(t.len(), 35);
        assert_eq!(trailer_len(&t).unwrap(), 35);
        assert!(parse_trailer(&t).unwrap().is_empty());
        assert_eq!(&t[..17], &[0x94, 1, 0x93, 0xcd, 0, 6, 0xde, 0, 0, 0xdc, 0, 0, 0xce, 0, 0, 0, 0x23]);
    }

    #[test]
    fn special_offsets() {
        assert_eq!(special_offset(Special::Zero) as u64, 0x8100_0000_0000_0000);
    }

    #[test]
    fn rejects_garbage() {
        assert!(FrameHeader::parse(&[0u8; 100]).is_err());
        let mut h = build_header(&HeaderSpec {
            compcode: 1,
            clevel: 1,
            splitmode: 3,
            typesize: 1,
            blocksize: 0,
            chunksize: 10,
            nthreads_c: 1,
            nthreads_d: 1,
            filters: [0; 6],
            filters_meta: [0; 6],
            metalayers: &[],
        })
        .unwrap();
        patch_header(&mut h, 100, 10, 10);
        assert!(FrameHeader::parse(&h).is_ok());
        for i in 0..h.len() {
            let mut c = h.clone();
            c[i] ^= 0xff;
            let _ = FrameHeader::parse(&c);
        }
        h[FLAGS] |= VARIABLE_CHUNKS;
        assert!(matches!(FrameHeader::parse(&h), Err(crate::Error::Unsupported(_))));
    }
}
