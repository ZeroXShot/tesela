//! Blosc2 chunks: header, block decoding and block encoding.
//!
//! A chunk is a header (16 bytes, or 32 for the extended header every
//! Blosc2 writer emits), a table of block starts (`i32` each), and the
//! blocks. Each block is `nstreams` streams (one, or `typesize` when the
//! block is split), each prefixed by its compressed size `csize`:
//!
//! | `csize`        | stream                                          |
//! |----------------|-------------------------------------------------|
//! | `0`            | a run of zero bytes, nothing follows            |
//! | `< 0`          | a run of the byte `-csize`; a token byte (1) follows |
//! | `== neblock`   | stored uncompressed                              |
//! | otherwise      | compressed with the chunk's codec               |
//!
//! After the codec, a block runs backwards through the filter pipeline
//! (slots 5 to 0 of the header). Chunks may also be stored uncompressed
//! (*memcpyed*) or be *special*: all zeros, all NaN, one repeated value, or
//! uninitialised, with no data at all.
//!
//! The rules here follow C-Blosc2 3.x (`read_chunk_header`, `blosc_d`,
//! `blosc_c` and `blosc_compress_context` in `blosc2.c`). Where C-Blosc2
//! rejects a chunk, so does Tesela; features outside the supported subset
//! are refused with [`Error::Unsupported`](crate::Error::Unsupported).

use tesela_codec::{bitshuffle, blosclz, bytedelta, delta, lz4, shuffle, zstd};

use crate::error::{Result, format_err, unsupported};

/// Length of the Blosc1-compatible chunk header.
pub const MIN_HEADER_LEN: usize = 16;
/// Length of the extended (Blosc2) chunk header.
pub const EXT_HEADER_LEN: usize = 32;
/// Largest block C-Blosc2 accepts.
pub const MAX_BLOCKSIZE: usize = 536_866_816;
/// Number of filter slots.
pub const MAX_FILTERS: usize = 6;
/// Chunks smaller than this are always stored uncompressed.
const MIN_BUFFERSIZE: usize = 32;
/// Most streams a split block may have.
const MAX_STREAMS: usize = 16;

// Header flags (byte 2).
const DOSHUFFLE: u8 = 0x1;
const MEMCPYED: u8 = 0x2;
const DOBITSHUFFLE: u8 = 0x4;
const DODELTA: u8 = 0x8;
const DONT_SPLIT: u8 = 0x10;

// Blosc2 flags (byte 31).
const USEDICT: u8 = 0x1;
const BIGENDIAN: u8 = 0x2;
const LAZY_CHUNK: u8 = 0x8;
const INSTR_CODEC: u8 = 0x80;
// Blosc2 flags 2 (byte 30).
const VL_BLOCKS: u8 = 0x1;

/// Chunk format version written by C-Blosc2 3.x for fixed-size blocks.
const VERSION_STABLE: u8 = 5;
/// Highest chunk format version known.
const VERSION_MAX: u8 = 6;
/// Format version of the Blosc2 alpha series, whose sixth filter slot is garbage.
const VERSION_ALPHA: u8 = 3;

/// Filter identifiers.
pub mod filter {
    /// No filter.
    pub const NOFILTER: u8 = 0;
    /// Byte shuffle.
    pub const SHUFFLE: u8 = 1;
    /// Bit shuffle (C-Blosc2 bit-level transpose).
    pub const BITSHUFFLE: u8 = 2;
    /// Delta (chunk-level XOR delta against block 0).
    pub const DELTA: u8 = 3;
    /// Precision truncation; lossy at compression, nothing to undo.
    pub const TRUNC_PREC: u8 = 4;
    /// Bytedelta (the corrected filter, id 35).
    pub const BYTEDELTA: u8 = 35;
}

/// Kinds of special chunks, which store no data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    /// Every byte is zero.
    Zero,
    /// Every element is a quiet NaN (4- and 8-byte floats only).
    Nan,
    /// Every element equals the value stored after the header.
    Value,
    /// Undefined contents; Tesela reads them as zeros.
    Uninit,
}

impl Special {
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Zero),
            2 => Some(Self::Nan),
            3 => Some(Self::Value),
            4 => Some(Self::Uninit),
            _ => None,
        }
    }
}

/// Format of the compressed streams of a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// BloscLZ.
    BloscLz,
    /// LZ4 (written by both LZ4 and LZ4HC).
    Lz4,
    /// Zstandard.
    Zstd,
}

/// Compressors Tesela can write with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compressor {
    /// LZ4, fast mode (Blosc2 codec 1).
    Lz4,
    /// LZ4HC (Blosc2 codec 2), nnU-Net's codec for preprocessed data.
    Lz4hc,
    /// Zstandard (Blosc2 codec 5), python-blosc2's default.
    Zstd,
}

impl Compressor {
    /// Blosc2 codec identifier (`compcode`).
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            Self::Lz4 => 1,
            Self::Lz4hc => 2,
            Self::Zstd => 5,
        }
    }

    /// Stream format of the codec (bits 5-7 of the chunk flags).
    fn format_code(self) -> u8 {
        match self {
            Self::Lz4 | Self::Lz4hc => 1,
            Self::Zstd => 4,
        }
    }

    /// Parses a Blosc2 codec identifier.
    ///
    /// # Errors
    /// For codecs Tesela cannot write.
    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Lz4hc),
            5 => Ok(Self::Zstd),
            _ => Err(unsupported(format!("writing with Blosc2 codec {code}"))),
        }
    }
}

/// How blocks are divided into streams when compressing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitMode {
    /// Always one stream per byte of the type.
    Always,
    /// Never split.
    Never,
    /// Blosc2's heuristic (python-blosc2's default).
    Auto,
    /// Same as `Auto` in Blosc2 3.x.
    ForwardCompat,
}

impl SplitMode {
    /// The Blosc2 identifier (`BLOSC_ALWAYS_SPLIT` = 1 ...).
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            Self::Always => 1,
            Self::Never => 2,
            Self::Auto => 3,
            Self::ForwardCompat => 4,
        }
    }

    /// The mode with Blosc2 identifier `code`.
    ///
    /// # Errors
    /// [`Error::Argument`](crate::Error::Argument) for codes other than 1 to 4.
    pub fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(Self::Always),
            2 => Ok(Self::Never),
            3 => Ok(Self::Auto),
            4 => Ok(Self::ForwardCompat),
            other => Err(crate::error::argument(format!("split mode {other}"))),
        }
    }
}

/// A parsed and validated chunk header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkHeader {
    /// Chunk format version.
    pub version: u8,
    /// Codec format version.
    pub versionlz: u8,
    /// Header flags.
    pub flags: u8,
    /// Type size stored in the header.
    pub typesize: usize,
    /// Uncompressed size.
    pub nbytes: usize,
    /// Block size (clamped to `nbytes`, as C-Blosc2 does).
    pub blocksize: usize,
    /// Compressed size, header included.
    pub cbytes: usize,
    /// Filter pipeline, applied from slot 0 at compression.
    pub filters: [u8; MAX_FILTERS],
    /// Per-filter parameters.
    pub filters_meta: [u8; MAX_FILTERS],
    /// Codec identifier (extended header only).
    pub udcodec: u8,
    /// Codec parameter (extended header only).
    pub compcode_meta: u8,
    /// Blosc2 flags 2.
    pub flags2: u8,
    /// Blosc2 flags.
    pub blosc2_flags: u8,
    extended: bool,
}

fn rd_i32(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn bad(detail: impl Into<String>) -> crate::Error {
    format_err("chunk", detail)
}

impl ChunkHeader {
    /// Parses a chunk header from the start of `bytes`.
    ///
    /// # Errors
    /// [`Error::Format`](crate::Error::Format) for malformed headers,
    /// [`Error::Unsupported`](crate::Error::Unsupported) for valid ones that
    /// use features Tesela does not implement (dictionaries, variable-length
    /// blocks, big-endian data, instrumented codecs).
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < MIN_HEADER_LEN {
            return Err(bad(format!("{} bytes cannot hold a header", bytes.len())));
        }
        let nbytes = rd_i32(bytes, 4);
        let blocksize = rd_i32(bytes, 8);
        let cbytes = rd_i32(bytes, 12);
        if nbytes < 0 {
            return Err(bad(format!("negative nbytes {nbytes}")));
        }
        if (cbytes as i64) < MIN_HEADER_LEN as i64 {
            return Err(bad(format!("cbytes {cbytes} is smaller than the header")));
        }
        if blocksize <= 0 || blocksize as usize > MAX_BLOCKSIZE {
            return Err(bad(format!("blocksize {blocksize} out of range")));
        }
        let mut h = Self {
            version: bytes[0],
            versionlz: bytes[1],
            flags: bytes[2],
            typesize: usize::from(bytes[3]),
            nbytes: nbytes as usize,
            blocksize: blocksize as usize,
            cbytes: cbytes as usize,
            filters: [0; MAX_FILTERS],
            filters_meta: [0; MAX_FILTERS],
            udcodec: 0,
            compcode_meta: 0,
            flags2: 0,
            blosc2_flags: 0,
            extended: false,
        };
        if h.typesize == 0 {
            return Err(bad("typesize is zero"));
        }
        if h.flags & (DOSHUFFLE | DOBITSHUFFLE) == (DOSHUFFLE | DOBITSHUFFLE) {
            if h.cbytes < EXT_HEADER_LEN {
                return Err(bad(format!("cbytes {} cannot hold an extended header", h.cbytes)));
            }
            if bytes.len() < EXT_HEADER_LEN {
                return Err(bad("truncated extended header"));
            }
            h.extended = true;
            h.filters.copy_from_slice(&bytes[16..22]);
            h.udcodec = bytes[22];
            h.compcode_meta = bytes[23];
            h.filters_meta.copy_from_slice(&bytes[24..30]);
            h.flags2 = bytes[30];
            h.blosc2_flags = bytes[31];
            let special = (h.blosc2_flags >> 4) & 0x7;
            if h.flags2 & VL_BLOCKS != 0 {
                return Err(unsupported("chunks with variable-length blocks"));
            }
            if special != 0 {
                match Special::from_code(special) {
                    Some(Special::Value) => {
                        let ts = h.cbytes - EXT_HEADER_LEN;
                        if ts == 0 || ts > h.nbytes || !h.nbytes.is_multiple_of(ts) {
                            return Err(bad(format!("value chunk of {} bytes with a {ts}-byte value", h.nbytes)));
                        }
                    }
                    Some(Special::Zero) => {
                        if h.cbytes != EXT_HEADER_LEN {
                            return Err(bad(format!("zero chunk has cbytes {}, expected {EXT_HEADER_LEN}", h.cbytes)));
                        }
                    }
                    Some(_) => {
                        if h.cbytes != EXT_HEADER_LEN {
                            return Err(bad(format!(
                                "special chunk has cbytes {}, expected {EXT_HEADER_LEN}",
                                h.cbytes
                            )));
                        }
                        if !h.nbytes.is_multiple_of(h.typesize) {
                            return Err(bad("nbytes is not a multiple of typesize"));
                        }
                    }
                    None => return Err(bad(format!("unknown special value {special}"))),
                }
            }
            if h.version == VERSION_ALPHA {
                h.filters[5] = 0;
                h.filters_meta[5] = 0;
            }
            if h.blosc2_flags & USEDICT != 0 {
                return Err(unsupported("chunks compressed with a dictionary"));
            }
            if h.blosc2_flags & BIGENDIAN != 0 {
                return Err(unsupported("big-endian chunks"));
            }
            if h.blosc2_flags & LAZY_CHUNK != 0 {
                return Err(bad("lazy chunks only exist in memory"));
            }
            if h.blosc2_flags & INSTR_CODEC != 0 {
                return Err(unsupported("instrumented chunks"));
            }
        } else {
            // Blosc1-style header: filters come from the flags.
            if h.flags & DOSHUFFLE != 0 {
                h.filters[MAX_FILTERS - 1] = filter::SHUFFLE;
            }
            if h.flags & DOBITSHUFFLE != 0 {
                h.filters[MAX_FILTERS - 1] = filter::BITSHUFFLE;
            }
            if h.flags & DODELTA != 0 {
                h.filters[MAX_FILTERS - 2] = filter::DELTA;
            }
        }
        if h.version > VERSION_MAX && h.flags2 & !VL_BLOCKS != 0 {
            return Err(unsupported(format!("chunk format version {}", h.version)));
        }
        if h.nbytes > 0 && h.blocksize > h.nbytes {
            h.blocksize = h.nbytes;
        }
        Ok(h)
    }

    /// Header length: 32 bytes for extended headers, 16 otherwise.
    #[must_use]
    pub fn header_len(&self) -> usize {
        if self.extended { EXT_HEADER_LEN } else { MIN_HEADER_LEN }
    }

    /// The special kind of a chunk without data, if any.
    #[must_use]
    pub fn special(&self) -> Option<Special> {
        if self.extended { Special::from_code((self.blosc2_flags >> 4) & 0x7) } else { None }
    }

    /// Whether the data is stored uncompressed after the header.
    #[must_use]
    pub fn is_memcpyed(&self) -> bool {
        self.flags & MEMCPYED != 0
    }

    /// Number of blocks.
    #[must_use]
    pub fn nblocks(&self) -> usize {
        self.nbytes.div_ceil(self.blocksize)
    }

    /// Size of block `j` (the last one may be shorter).
    #[must_use]
    pub fn block_len(&self, j: usize) -> usize {
        let leftover = self.nbytes % self.blocksize;
        if j + 1 == self.nblocks() && leftover > 0 { leftover } else { self.blocksize }
    }

    fn is_leftover(&self, j: usize) -> bool {
        j + 1 == self.nblocks() && !self.nbytes.is_multiple_of(self.blocksize)
    }

    /// Number of streams in block `j`.
    #[must_use]
    pub fn nstreams(&self, j: usize) -> usize {
        if self.flags & DONT_SPLIT == 0 && !self.is_leftover(j) { self.typesize } else { 1 }
    }

    /// Stream format of the codec.
    ///
    /// # Errors
    /// For zlib and user-defined codecs, which Tesela does not decode.
    pub fn format(&self) -> Result<Format> {
        match self.flags >> 5 {
            0 => Ok(Format::BloscLz),
            1 => Ok(Format::Lz4),
            4 => Ok(Format::Zstd),
            3 => Err(unsupported("zlib-compressed chunks")),
            other => Err(unsupported(format!("codec format {other}"))),
        }
    }

    /// Length of the header and block-start table, i.e. where block data may begin.
    #[must_use]
    pub fn table_end(&self) -> usize {
        self.nblocks().saturating_mul(4).saturating_add(self.header_len())
    }

    /// Checked version of [`table_end`](Self::table_end) that returns `None` on overflow.
    pub(crate) fn checked_table_end(&self) -> Option<usize> {
        self.nblocks().checked_mul(4)?.checked_add(self.header_len())
    }
}

/// One step of the backward (decoding) filter pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Unshuffle(usize),
    BitUnshuffle(usize),
    Delta(usize),
    ByteDelta(usize),
}

/// Decoding filter pipeline of a chunk, in application order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pipeline {
    steps: [Option<Step>; MAX_FILTERS],
    len: usize,
}

impl Pipeline {
    /// Builds the backward pipeline from slots 5 down to 0.
    pub(crate) fn of(h: &ChunkHeader) -> Result<Self> {
        let mut steps = [None; MAX_FILTERS];
        let mut n = 0;
        for i in (0..MAX_FILTERS).rev() {
            let meta = usize::from(h.filters_meta[i]);
            let size = if meta == 0 { h.typesize } else { meta };
            let step = match h.filters[i] {
                filter::NOFILTER | filter::TRUNC_PREC => None,
                filter::SHUFFLE => (size > 1).then_some(Step::Unshuffle(size)),
                filter::BITSHUFFLE => Some(Step::BitUnshuffle(size)),
                filter::DELTA => Some(Step::Delta(size)),
                filter::BYTEDELTA => Some(Step::ByteDelta(size)),
                34 => return Err(unsupported("the pre-2.8 BYTEDELTA filter (id 34)")),
                other => return Err(unsupported(format!("filter {other}"))),
            };
            if step.is_some() {
                steps[n] = step;
                n += 1;
            }
        }
        Ok(Self { steps, len: n })
    }

    fn iter(&self) -> impl Iterator<Item = Step> + '_ {
        self.steps[..self.len].iter().map_while(|s| *s)
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the pipeline includes the chunk-level `DELTA` filter.
    pub(crate) fn has_delta(&self) -> bool {
        self.iter().any(|s| matches!(s, Step::Delta(_)))
    }

    /// The shuffle size if the pipeline is exactly one byte shuffle.
    fn only_shuffle(&self) -> Option<usize> {
        if self.len == 1
            && let Some(Step::Unshuffle(s)) = self.steps[0]
        {
            return Some(s);
        }
        None
    }

    /// If the final backward step is `Unshuffle(s)` and every preceding step
    /// runs in place (`ByteDelta` or `Delta`), returns `Some(s)` so callers can
    /// fuse unshuffling directly into the destination without `scratch.b`.
    fn fused_trailing_unshuffle(&self) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let Some(Step::Unshuffle(s)) = self.steps[self.len - 1] else {
            return None;
        };
        if self.steps[..self.len - 1].iter().all(|st| matches!(st, Some(Step::ByteDelta(_) | Step::Delta(_)))) {
            Some(s)
        } else {
            None
        }
    }
}

/// Per-thread decoding state: the Zstandard context and two block buffers.
#[derive(Debug, Default)]
pub struct Scratch {
    zstd: Option<zstd::Decoder>,
    a: Vec<u8>,
    b: Vec<u8>,
}

impl Scratch {
    /// Creates empty scratch space; buffers grow on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// A decoded block, as seen by the code that copies it into an array.
#[derive(Debug)]
pub(crate) enum Block<'a> {
    /// Every byte is zero.
    Zero,
    /// Items in order. After a prefix decode only the requested items are valid.
    Plain(&'a [u8]),
    /// Byte-shuffled planes still in `scratch.a` (`ts` planes of `n` bytes),
    /// ready to unshuffle straight into the destination without a temporary copy.
    Shuffled { bytes: &'a [u8], ts: usize, n: usize },
}

/// Which part of a block the caller needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    /// The whole block.
    All,
    /// Items `first..end` (in the block's row-major order, `first < end`).
    ///
    /// Codecs that support prefix decoding stop at `end`, and trailing byte
    /// unshuffling only transforms `first..end`, leaving other items untouched.
    Range { first: usize, end: usize },
}

/// Bytes of stream `s` (of `nstreams`, each `neblock` long) that are needed
/// to recover the first `items` items under `pipeline`; `None` when the
/// pipeline mixes bytes and the whole stream is needed.
fn stream_need(
    pipeline: &Pipeline,
    typesize: usize,
    bsize: usize,
    nstreams: usize,
    neblock: usize,
    s: usize,
    items: usize,
) -> Option<usize> {
    if pipeline.is_empty() {
        // Stream s holds bytes [s * neblock, (s + 1) * neblock) of the block.
        let need = (items * typesize).saturating_sub(s * neblock);
        return Some(need.min(neblock));
    }
    match pipeline.only_shuffle() {
        Some(ts) if ts == typesize && bsize.is_multiple_of(ts) => {
            let plane = bsize / ts;
            if nstreams == 1 {
                // Planes back to back in one stream: all but the last in full.
                Some(((ts - 1) * plane + items).min(neblock))
            } else if nstreams == ts {
                Some(items.min(neblock))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Decodes block `j` of the chunk with header `h`.
///
/// `block` holds the block's bytes, from its start (its entry in the block
/// table) to at most the end of the chunk. `need` limits codec prefix decoding
/// and trailing unshuffling to the needed item range when the pipeline allows
/// it. When `prefer_fused` is `true` and the final backward filter is a
/// matching byte shuffle, returns [`Block::Shuffled`] so the caller can
/// unshuffle directly into its destination without touching `scratch.b`. For
/// chunks using the `DELTA` filter, `dref` holds the raw unfiltered block 0
/// when `j > 0`. The result borrows the scratch buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_block<'s>(
    h: &ChunkHeader,
    pipeline: &Pipeline,
    j: usize,
    block: &[u8],
    need: Need,
    prefer_fused: bool,
    dref: Option<&[u8]>,
    scratch: &'s mut Scratch,
) -> Result<Block<'s>> {
    let bsize = h.block_len(j);
    let format = h.format()?;
    let nstreams = h.nstreams(j);
    let neblock = bsize / nstreams;
    if neblock == 0 || neblock * nstreams != bsize {
        return Err(bad(format!("block of {bsize} bytes cannot hold {nstreams} streams")));
    }
    if scratch.a.len() < bsize {
        scratch.a.resize(bsize, 0);
    }
    let has_delta = pipeline.has_delta();
    let prefix_items = match need {
        Need::All => None,
        Need::Range { end, .. } if !has_delta => Some(end),
        Need::Range { .. } => None,
    };
    let mut pos = 0usize;
    let mut all_zero = true;
    for s in 0..nstreams {
        let out_range = s * neblock..(s + 1) * neblock;
        let want = match prefix_items {
            None => neblock,
            Some(items) => stream_need(pipeline, h.typesize, bsize, nstreams, neblock, s, items).unwrap_or(neblock),
        };
        if block.len().saturating_sub(pos) < 4 {
            return Err(bad("truncated stream size"));
        }
        let csize = rd_i32(block, pos);
        pos += 4;
        if csize == 0 {
            if want > 0 {
                scratch.a[out_range].fill(0);
            }
            continue;
        }
        all_zero = false;
        if csize < 0 {
            if block.len().saturating_sub(pos) < 1 {
                return Err(bad("truncated run token"));
            }
            let token = block[pos];
            pos += 1;
            if token & 1 == 0 {
                return Err(bad(format!("unknown stream token {token}")));
            }
            if csize < -255 {
                return Err(bad(format!("run of value {csize}")));
            }
            if want > 0 {
                scratch.a[out_range].fill((-csize) as u8);
            }
            continue;
        }
        let csize = csize as usize;
        if block.len() - pos < csize {
            return Err(bad("stream runs past the chunk"));
        }
        let src = &block[pos..pos + csize];
        pos += csize;
        let dst = &mut scratch.a[out_range];
        if want == 0 {
            continue;
        }
        if csize == neblock {
            dst[..want].copy_from_slice(&src[..want]);
            continue;
        }
        match format {
            Format::Lz4 if want < neblock => lz4::decompress_prefix(src, dst, want)?,
            Format::Lz4 => lz4::decompress_into(src, dst)?,
            Format::Zstd => scratch.zstd.get_or_insert_with(zstd::Decoder::new).decompress_into(src, dst)?,
            Format::BloscLz => blosclz::decompress_into(src, dst)?,
        }
    }
    if all_zero && !(has_delta && j > 0) {
        // Every non-delta filter (and delta on block 0) maps all-zeros to all-zeros.
        return Ok(Block::Zero);
    }
    if pipeline.is_empty() {
        return Ok(Block::Plain(&scratch.a[..bsize]));
    }
    // Fast path: when the final backward step is `Unshuffle(ts)` matching the item size
    // and all preceding steps run in place, run them on `scratch.a`, then either return
    // `Block::Shuffled` (for single-run / sparse fused copies) or unshuffle ONLY the
    // needed `[first..end)` item range into `scratch.b`.
    if let Some(ts) = pipeline.fused_trailing_unshuffle()
        && ts == h.typesize
        && bsize.is_multiple_of(ts)
    {
        for step in pipeline.steps[..pipeline.len - 1].iter().map_while(|s| *s) {
            apply_in_place_step(step, j, dref, &mut scratch.a[..bsize])?;
        }
        let n = bsize / ts;
        if prefer_fused {
            return Ok(Block::Shuffled { bytes: &scratch.a[..bsize], ts, n });
        }
        if scratch.b.len() < bsize {
            scratch.b.resize(bsize, 0);
        }
        match need {
            Need::All => shuffle::unshuffle(ts, &scratch.a[..bsize], &mut scratch.b[..bsize]),
            Need::Range { first, end } => {
                let end = end.min(n);
                let first = first.min(end);
                shuffle::unshuffle_items(ts, &scratch.a[..bsize], n, first, &mut scratch.b[first * ts..end * ts]);
            }
        }
        return Ok(Block::Plain(&scratch.b[..bsize]));
    }
    if scratch.b.len() < bsize {
        scratch.b.resize(bsize, 0);
    }
    // The whole pipeline over the whole block.
    let mut in_a = true;
    for step in pipeline.iter() {
        match step {
            Step::ByteDelta(_) | Step::Delta(_) => {
                let buf = if in_a { &mut scratch.a[..bsize] } else { &mut scratch.b[..bsize] };
                apply_in_place_step(step, j, dref, buf)?;
            }
            Step::Unshuffle(size) => {
                let (a, b) = (&mut scratch.a[..bsize], &mut scratch.b[..bsize]);
                if in_a {
                    shuffle::unshuffle(size, a, b);
                } else {
                    shuffle::unshuffle(size, b, a);
                }
                in_a = !in_a;
            }
            Step::BitUnshuffle(size) => {
                let (a, b) = (&mut scratch.a[..bsize], &mut scratch.b[..bsize]);
                if in_a {
                    bitshuffle::decode(size, a, b);
                } else {
                    bitshuffle::decode(size, b, a);
                }
                in_a = !in_a;
            }
        }
    }
    Ok(Block::Plain(if in_a { &scratch.a[..bsize] } else { &scratch.b[..bsize] }))
}

fn apply_in_place_step(step: Step, j: usize, dref: Option<&[u8]>, buf: &mut [u8]) -> Result<()> {
    match step {
        Step::ByteDelta(size) => bytedelta::decode_in_place(size, buf),
        Step::Delta(size) => {
            if j == 0 {
                delta::decode_block0_in_place(size, buf);
            } else {
                let r = dref.ok_or_else(|| bad("missing delta reference block"))?;
                let whole = (buf.len() / size) * size;
                if r.len() < whole {
                    return Err(bad("delta reference block shorter than target block"));
                }
                delta::decode_block_with_ref_in_place(size, buf, r);
            }
        }
        Step::Unshuffle(_) | Step::BitUnshuffle(_) => {}
    }
    Ok(())
}

/// Byte ranges (relative to the chunk start) of every block of a regular
/// chunk: from its table entry to the next larger entry, or to `cbytes`.
///
/// `table` holds at least the header and the block-start table.
pub(crate) fn block_extents(h: &ChunkHeader, table: &[u8], out: &mut Vec<(usize, usize)>) -> Result<()> {
    let nblocks = h.nblocks();
    let start = h.header_len();
    let Some(table_end) = h.checked_table_end() else {
        return Err(bad("block table size overflow"));
    };
    if table.len() < table_end || h.cbytes < table_end {
        return Err(bad("truncated block table"));
    }
    out.clear();
    out.reserve(nblocks);
    let mut prev = 0usize;
    let mut strictly_increasing = true;
    for j in 0..nblocks {
        let b = rd_i32(table, start + 4 * j);
        // C-Blosc2: a block start must lie strictly inside the chunk.
        if b <= 0 || b as usize >= h.cbytes || (b as usize) < table_end {
            return Err(bad(format!("block {j} starts at {b}, outside the chunk")));
        }
        let b = b as usize;
        if j > 0 && b <= prev {
            strictly_increasing = false;
        }
        prev = b;
        out.push((b, h.cbytes));
    }
    if strictly_increasing {
        for j in 0..nblocks.saturating_sub(1) {
            out[j].1 = out[j + 1].0;
        }
        return Ok(());
    }
    let mut sorted: Vec<usize> = out.iter().map(|&(s, _)| s).collect();
    sorted.sort_unstable();
    sorted.dedup();
    for e in out.iter_mut() {
        let i = sorted.partition_point(|&s| s <= e.0);
        if i < sorted.len() {
            e.1 = sorted[i];
        }
    }
    Ok(())
}

/// Fills `out` (the whole decoded chunk, `nbytes` long) with the contents of
/// a special chunk.
pub(crate) fn fill_special(h: &ChunkHeader, chunk: &[u8], special: Special, out: &mut [u8]) -> Result<()> {
    match special {
        Special::Zero | Special::Uninit => out.fill(0),
        Special::Nan => {
            let pattern = crate::dtype::DType::nan_bytes(h.typesize)
                .ok_or_else(|| bad(format!("NaN chunk with typesize {}", h.typesize)))?;
            fill_pattern(out, &pattern);
        }
        Special::Value => {
            let ts = h.cbytes - EXT_HEADER_LEN;
            if chunk.len() < EXT_HEADER_LEN + ts {
                return Err(bad("truncated value chunk"));
            }
            fill_pattern(out, &chunk[EXT_HEADER_LEN..EXT_HEADER_LEN + ts]);
        }
    }
    Ok(())
}

pub(crate) fn fill_pattern(out: &mut [u8], pattern: &[u8]) {
    if pattern.is_empty() {
        return;
    }
    if pattern.iter().all(|&b| b == pattern[0]) {
        out.fill(pattern[0]);
    } else {
        for c in out.chunks_mut(pattern.len()) {
            c.copy_from_slice(&pattern[..c.len()]);
        }
    }
}

/// Decodes a whole chunk held in memory into `out` (`nbytes` long).
///
/// # Errors
/// If the chunk is malformed, uses unsupported features, or `out` has the
/// wrong length.
pub fn decode_chunk(chunk: &[u8], out: &mut [u8], scratch: &mut Scratch) -> Result<()> {
    let h = ChunkHeader::parse(chunk)?;
    if out.len() != h.nbytes {
        return Err(bad(format!("chunk holds {} bytes, buffer has {}", h.nbytes, out.len())));
    }
    if chunk.len() < h.cbytes {
        return Err(bad(format!("chunk of {} bytes truncated to {}", h.cbytes, chunk.len())));
    }
    let chunk = &chunk[..h.cbytes];
    if let Some(special) = h.special() {
        return fill_special(&h, chunk, special, out);
    }
    if h.is_memcpyed() {
        let hl = h.header_len();
        if h.cbytes != h.nbytes + hl {
            return Err(bad("memcpyed chunk with inconsistent sizes"));
        }
        out.copy_from_slice(&chunk[hl..]);
        return Ok(());
    }
    let pipeline = Pipeline::of(&h)?;
    // Validate table_end BEFORE reserving `extents` so a 32-byte chunk declaring
    // 2 billion blocks cannot trigger a multi-GiB allocation.
    let table_end = h.checked_table_end().ok_or_else(|| bad("block table size overflow"))?;
    if h.cbytes < table_end {
        return Err(bad("truncated block table"));
    }
    let has_delta = pipeline.has_delta();
    let mut extents = Vec::with_capacity(h.nblocks());
    block_extents(&h, chunk, &mut extents)?;
    for (j, &(start, end)) in extents.iter().enumerate() {
        let off = j * h.blocksize;
        let len = h.block_len(j);
        let dref = if has_delta && j > 0 { Some(&out[..h.block_len(0)]) } else { None };
        match decode_block(&h, &pipeline, j, &chunk[start..end], Need::All, true, dref, scratch)? {
            Block::Zero => out[off..off + len].fill(0),
            Block::Plain(b) => out[off..off + len].copy_from_slice(b),
            Block::Shuffled { bytes, ts, .. } => shuffle::unshuffle(ts, bytes, &mut out[off..off + len]),
        }
    }
    Ok(())
}

/// Parameters of a chunk encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Codec.
    pub compressor: Compressor,
    /// Compression level, 0 (store) to 9.
    pub clevel: u8,
    /// Filter pipeline, applied from slot 0.
    pub filters: [u8; MAX_FILTERS],
    /// Per-filter parameters.
    pub filters_meta: [u8; MAX_FILTERS],
    /// Stream splitting.
    pub split: SplitMode,
    /// Bytes per element (1 to 255).
    pub typesize: usize,
    /// Block size in bytes. 0 means one block per chunk; unlike C-Blosc2,
    /// Tesela does not pick a block size by itself (B2ND always sets one).
    pub blocksize: usize,
}

impl EncodeOptions {
    /// Checks the options.
    ///
    /// # Errors
    /// For levels above 9, typesizes outside 1..=255 and unsupported filters.
    pub fn validate(&self) -> Result<()> {
        if self.clevel > 9 {
            return Err(crate::error::argument(format!("clevel {} is above 9", self.clevel)));
        }
        if self.typesize == 0 || self.typesize > 255 {
            return Err(crate::error::argument(format!("typesize {} outside 1..=255", self.typesize)));
        }
        if self.blocksize > MAX_BLOCKSIZE {
            return Err(crate::error::argument(format!("blocksize {} too large", self.blocksize)));
        }
        for &f in &self.filters {
            if !matches!(f, filter::NOFILTER | filter::SHUFFLE | filter::BITSHUFFLE | filter::DELTA | filter::BYTEDELTA)
            {
                return Err(unsupported(format!("writing with filter {f}")));
            }
        }
        Ok(())
    }

    /// Whether the filter pipeline uses the chunk-level `DELTA` filter.
    #[must_use]
    pub(crate) fn has_delta(&self) -> bool {
        self.filters.contains(&filter::DELTA)
    }

    /// Number of active filter stages that transform a block.
    fn active_filter_count(&self) -> usize {
        let mut n = 0;
        for i in 0..MAX_FILTERS {
            let meta = usize::from(self.filters_meta[i]);
            let size = if meta == 0 { self.typesize } else { meta };
            match self.filters[i] {
                filter::SHUFFLE if size > 1 => n += 1,
                filter::BITSHUFFLE | filter::DELTA | filter::BYTEDELTA => n += 1,
                _ => {}
            }
        }
        n
    }

    /// Whether all active filters are pure byte/bit permutations (preserve any constant-byte run).
    fn only_permutations(&self) -> bool {
        self.filters.iter().all(|&f| matches!(f, filter::NOFILTER | filter::SHUFFLE | filter::BITSHUFFLE))
    }

    fn has_shuffle(&self) -> bool {
        self.filters.contains(&filter::SHUFFLE)
    }

    /// C-Blosc2's `split_block`.
    fn splits(&self, blocksize: usize) -> bool {
        match self.split {
            SplitMode::Always => true,
            SplitMode::Never => false,
            SplitMode::Auto | SplitMode::ForwardCompat => {
                let fast = match self.compressor {
                    Compressor::Lz4 => true,
                    Compressor::Zstd => self.clevel <= 5,
                    Compressor::Lz4hc => false,
                };
                fast && self.has_shuffle()
                    && self.typesize <= MAX_STREAMS
                    && blocksize / self.typesize >= MIN_BUFFERSIZE
            }
        }
    }

    /// `zstd_wrap_compress`: levels 1-8 map to 1, 3, ..., 15, level 9 to the
    /// maximum. (Its later `if (clevel == 8)` tests the mapped, always odd,
    /// level and never applies; it is kept here for fidelity.)
    fn zstd_level(&self) -> i32 {
        let c = i32::from(self.clevel);
        let l = if c < 9 { c * 2 - 1 } else { zstd::max_level() };
        if l == 8 { zstd::max_level() - 2 } else { l }
    }
}

/// Whether every byte of `s` (not empty) equals the first, as C-Blosc2's
/// `get_run` checks before compressing a stream. Compares 64 bytes a step,
/// which the compiler vectorises: byte by byte it is eight times slower, and
/// the padding of edge chunks is long runs of zeros.
fn is_run(s: &[u8]) -> bool {
    let Some(&first) = s.first() else {
        return false;
    };
    let (head, tail) = s.as_chunks::<64>();
    head.iter().all(|c| c.iter().fold(0, |acc, &b| acc | (b ^ first)) == 0) && tail.iter().all(|&b| b == first)
}

/// How [`Encoder::assemble_head`] lays out a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Assembled {
    /// Header and block offsets written: the blocks' bytes follow, in order.
    Blocks,
    /// Header written, flagged as a run of zeros: it is the whole chunk.
    Zero,
    /// Nothing written: the chunk is stored uncompressed, its header from
    /// [`Encoder::assemble_raw`].
    Raw(RawHeader),
}

/// Header flags of a chunk stored uncompressed. C-Blosc2 keeps the block
/// layout flags when compression was tried and did not pay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawHeader(u8);

/// Per-thread encoding state: reusable LZ4/LZ4HC/Zstandard contexts and
/// lazily allocated filter/output scratch buffers.
#[derive(Debug)]
pub struct Encoder {
    opts: EncodeOptions,
    lz4_hc: Option<lz4::HcEncoder>,
    lz4_fast: Option<lz4::FastEncoder>,
    zstd: Option<zstd::Encoder>,
    f1: Vec<u8>,
    f2: Vec<u8>,
    out: Vec<u8>,
}

/// One compressed block, ready to be placed in a chunk.
#[derive(Debug, Default, Clone)]
pub struct EncodedBlock {
    /// The block's streams (sizes and data).
    pub bytes: Vec<u8>,
    /// Whether every stream is a zero run.
    pub all_zero: bool,
    /// Number of streams.
    pub nstreams: usize,
}

impl Encoder {
    /// Creates an encoder.
    ///
    /// # Errors
    /// If the options are invalid.
    pub fn new(opts: EncodeOptions) -> Result<Self> {
        opts.validate()?;
        Ok(Self { opts, lz4_hc: None, lz4_fast: None, zstd: None, f1: Vec::new(), f2: Vec::new(), out: Vec::new() })
    }

    /// The options.
    #[must_use]
    pub fn options(&self) -> &EncodeOptions {
        &self.opts
    }

    /// Effective block size for a chunk of `nbytes`, as `blosc_stune_next_blocksize`
    /// settles a user block size: clamped to the chunk and rounded down to
    /// whole items.
    fn blocksize(&self, nbytes: usize) -> usize {
        let ts = self.opts.typesize;
        if nbytes < ts {
            return 1;
        }
        let mut b = if self.opts.blocksize == 0 { nbytes } else { self.opts.blocksize };
        b = b.min(nbytes);
        if b > ts {
            b = b / ts * ts;
        }
        b.max(1)
    }

    /// Whether blocks of a chunk of `nbytes` are stored as one stream.
    fn dont_split(&self, nbytes: usize) -> bool {
        !self.opts.splits(self.blocksize(nbytes))
    }

    /// Compresses one block (`leftover` when it is the short last block of
    /// its chunk) into `out`. `dont_split` must come from the chunk.
    ///
    /// For chunks without `DELTA`, call this directly; for `DELTA` chunks use
    /// [`encode_block_with_dref`](Self::encode_block_with_dref).
    pub fn encode_block(&mut self, src: &[u8], leftover: bool, dont_split: bool, out: &mut EncodedBlock) -> Result<()> {
        self.encode_block_with_dref(src, 0, leftover, dont_split, None, out)
    }

    /// Compresses block `j` of a chunk, supplying the chunk's unfiltered block
    /// 0 in `dref` when `j > 0` and the pipeline contains `DELTA`.
    pub fn encode_block_with_dref(
        &mut self,
        src: &[u8],
        j: usize,
        leftover: bool,
        dont_split: bool,
        dref: Option<&[u8]>,
        out: &mut EncodedBlock,
    ) -> Result<()> {
        let ts = self.opts.typesize;
        let bsize = src.len();
        let nstreams = if !dont_split && !leftover { ts } else { 1 };
        let neblock = bsize / nstreams;
        out.bytes.clear();
        out.nstreams = nstreams;

        // Upfront constant-byte fast path: skips filter passes and buffer
        // allocations completely on all-zero padding/background blocks (and on
        // constant-byte blocks under permutation-only pipelines).
        let can_check_run = !src.is_empty() && !(self.opts.has_delta() && j > 0);
        let mut checked_non_run = false;
        if can_check_run {
            if is_run(src) {
                let first = src[0];
                if first == 0 {
                    out.all_zero = true;
                    out.bytes.resize(4 * nstreams, 0);
                    return Ok(());
                }
                if self.opts.only_permutations() {
                    out.all_zero = false;
                    let hdr = (-i32::from(first)).to_le_bytes();
                    out.bytes.reserve(5 * nstreams);
                    for _ in 0..nstreams {
                        out.bytes.extend_from_slice(&hdr);
                        out.bytes.push(1);
                    }
                    return Ok(());
                }
            } else {
                checked_non_run = true;
            }
        }

        // Lazily allocate only the filter scratch buffers actually needed by the pipeline.
        let active = self.opts.active_filter_count();
        if active >= 1 && self.f1.len() < bsize {
            self.f1.resize(bsize, 0);
        }
        if active >= 2 && self.f2.len() < bsize {
            self.f2.resize(bsize, 0);
        }
        // Forward pipeline, slot 0 first. `at`: 0 = still in `src`, 1 = in f1, 2 = in f2.
        let mut at = 0u8;
        if active > 0 {
            for i in 0..MAX_FILTERS {
                let meta = usize::from(self.opts.filters_meta[i]);
                let size = if meta == 0 { ts } else { meta };
                let f = self.opts.filters[i];
                let is_active = match f {
                    filter::SHUFFLE => size > 1,
                    filter::BITSHUFFLE | filter::DELTA | filter::BYTEDELTA => true,
                    _ => false,
                };
                if !is_active {
                    continue;
                }
                let (inp, dst): (&[u8], &mut [u8]) = match at {
                    0 => {
                        at = 1;
                        (src, &mut self.f1[..bsize])
                    }
                    1 => {
                        at = 2;
                        (&self.f1[..bsize], &mut self.f2[..bsize])
                    }
                    _ => {
                        at = 1;
                        (&self.f2[..bsize], &mut self.f1[..bsize])
                    }
                };
                match f {
                    filter::SHUFFLE => shuffle::shuffle(size, inp, dst),
                    filter::BITSHUFFLE => bitshuffle::encode(size, inp, dst),
                    filter::BYTEDELTA => bytedelta::encode(size, inp, dst),
                    filter::DELTA => {
                        if j == 0 {
                            delta::encode_block0(size, inp, dst);
                        } else {
                            let r = dref.ok_or_else(|| crate::error::argument("missing delta reference block"))?;
                            delta::encode_block_with_ref(size, inp, r, dst);
                        }
                    }
                    _ => {}
                }
            }
        }
        let filtered: &[u8] = match at {
            0 => src,
            1 => &self.f1[..bsize],
            _ => &self.f2[..bsize],
        };

        // A byte/bit permutation cannot turn a non-run into a single-stream run.
        let skip_stream_run = nstreams == 1 && checked_non_run && self.opts.only_permutations();
        let out_need = match self.opts.compressor {
            Compressor::Lz4 | Compressor::Lz4hc => lz4::compress_bound(neblock),
            Compressor::Zstd => neblock,
        };
        out.all_zero = true;
        for s in 0..nstreams {
            let stream = &filtered[s * neblock..(s + 1) * neblock];
            if !skip_stream_run && is_run(stream) {
                let first = stream[0];
                out.bytes.extend_from_slice(&(-i32::from(first)).to_le_bytes());
                if first != 0 {
                    out.bytes.push(1);
                    out.all_zero = false;
                }
                continue;
            }
            out.all_zero = false;
            if self.out.len() < out_need {
                self.out.resize(out_need, 0);
            }
            let buf = &mut self.out[..out_need];
            let n = match self.opts.compressor {
                Compressor::Lz4hc => self.lz4_hc.get_or_insert_with(lz4::HcEncoder::new).compress(
                    stream,
                    buf,
                    i32::from(self.opts.clevel),
                )?,
                Compressor::Lz4 => self.lz4_fast.get_or_insert_with(lz4::FastEncoder::new).compress(
                    stream,
                    buf,
                    10 - i32::from(self.opts.clevel),
                )?,
                Compressor::Zstd => {
                    let level = self.opts.zstd_level();
                    self.zstd.get_or_insert_with(zstd::Encoder::new).compress(stream, buf, level)
                }
            };
            if n == 0 || n >= neblock {
                out.bytes.extend_from_slice(&(neblock as i32).to_le_bytes());
                out.bytes.extend_from_slice(stream);
            } else {
                out.bytes.extend_from_slice(&(n as i32).to_le_bytes());
                out.bytes.extend_from_slice(&buf[..n]);
            }
        }
        Ok(())
    }

    /// Compresses a whole chunk serially, appending it to `out`.
    ///
    /// # Errors
    /// If the chunk exceeds 2 GiB or a codec fails.
    pub fn encode_chunk(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let nbytes = src.len();
        let mut blocks = Vec::new();
        if !self.memcpyed_upfront(nbytes) {
            let bs = self.blocksize(nbytes);
            let dont_split = self.dont_split(nbytes);
            let nblocks = nbytes.div_ceil(bs);
            let has_delta = self.opts.has_delta();
            let dref = has_delta.then(|| &src[..bs.min(nbytes)]);
            for j in 0..nblocks {
                let block = &src[j * bs..((j + 1) * bs).min(nbytes)];
                let mut eb = EncodedBlock::default();
                self.encode_block_with_dref(
                    block,
                    j,
                    block.len() < bs,
                    dont_split,
                    if j > 0 { dref } else { None },
                    &mut eb,
                )?;
                blocks.push(eb);
            }
        }
        self.assemble(src, &blocks, out)
    }

    /// Whether a chunk of `nbytes` is stored uncompressed without trying.
    #[must_use]
    pub fn memcpyed_upfront(&self, nbytes: usize) -> bool {
        self.opts.clevel == 0 || nbytes < MIN_BUFFERSIZE
    }

    /// Block size and block count used for a chunk of `nbytes`.
    #[must_use]
    pub fn block_layout(&self, nbytes: usize) -> (usize, usize, bool) {
        let bs = self.blocksize(nbytes);
        (bs, nbytes.div_ceil(bs), self.dont_split(nbytes))
    }

    /// Assembles a chunk from its blocks, as C-Blosc2 does: blocks in order,
    /// all-zero chunks become special zero chunks, chunks that do not shrink
    /// below `nbytes + 32` are stored uncompressed. `blocks` is empty when
    /// [`memcpyed_upfront`](Self::memcpyed_upfront) holds.
    ///
    /// # Errors
    /// If the chunk exceeds 2 GiB or `blocks` does not match it.
    pub fn assemble(&self, src: &[u8], blocks: &[EncodedBlock], out: &mut Vec<u8>) -> Result<()> {
        match self.assemble_head(src.len(), blocks, out)? {
            Assembled::Blocks => blocks.iter().for_each(|b| out.extend_from_slice(&b.bytes)),
            Assembled::Zero => {}
            Assembled::Raw(how) => {
                self.assemble_raw(src.len(), how, out)?;
                out.extend_from_slice(src);
            }
        }
        Ok(())
    }

    /// The start of [`assemble`](Self::assemble), for writers that pass the
    /// blocks on without copying them: decides how a chunk of `nbytes` made
    /// of `blocks` is stored and appends its header (and block offsets) to
    /// `out`.
    ///
    /// # Errors
    /// If the chunk exceeds 2 GiB or `blocks` does not match it.
    pub fn assemble_head(&self, nbytes: usize, blocks: &[EncodedBlock], out: &mut Vec<u8>) -> Result<Assembled> {
        if nbytes > i32::MAX as usize - EXT_HEADER_LEN {
            return Err(crate::error::argument(format!("chunk of {nbytes} bytes exceeds 2 GiB")));
        }
        let destsize = nbytes + EXT_HEADER_LEN;
        let bs = self.blocksize(nbytes);
        let nblocks = nbytes.div_ceil(bs);
        let table_end = EXT_HEADER_LEN + 4 * nblocks;
        let untried = DOSHUFFLE | DOBITSHUFFLE;
        if self.memcpyed_upfront(nbytes) || table_end > destsize {
            return Ok(Assembled::Raw(RawHeader(untried)));
        }
        if blocks.len() != nblocks {
            return Err(crate::error::argument("block count does not match the chunk"));
        }
        let mut flags = untried | (u8::from(self.dont_split(nbytes)) << 4) | (self.opts.compressor.format_code() << 5);
        if self.opts.filters.contains(&filter::DELTA) {
            flags |= DODELTA;
        }
        let total = blocks
            .iter()
            .try_fold(table_end, |acc, b| acc.checked_add(b.bytes.len()))
            .ok_or_else(|| crate::error::argument("compressed chunk size overflow"))?;
        if total > destsize {
            return Ok(Assembled::Raw(RawHeader(flags)));
        }
        let nstreams: usize = blocks.iter().map(|b| b.nstreams).sum();
        if blocks.iter().all(|b| b.all_zero) && total == table_end + 4 * nstreams {
            self.write_header(out, flags, nbytes, bs, EXT_HEADER_LEN, true);
            return Ok(Assembled::Zero);
        }
        self.write_header(out, flags, nbytes, bs, total, false);
        let mut pos = table_end;
        for b in blocks {
            out.extend_from_slice(&(pos as i32).to_le_bytes());
            pos += b.bytes.len();
        }
        Ok(Assembled::Blocks)
    }

    /// Appends the header of a chunk of `nbytes` stored uncompressed, as
    /// [`assemble_head`](Self::assemble_head) decided: the chunk's bytes follow.
    ///
    /// # Errors
    /// If the chunk exceeds 2 GiB.
    pub fn assemble_raw(&self, nbytes: usize, how: RawHeader, out: &mut Vec<u8>) -> Result<()> {
        if nbytes > i32::MAX as usize - EXT_HEADER_LEN {
            return Err(crate::error::argument(format!("chunk of {nbytes} bytes exceeds 2 GiB")));
        }
        self.write_header(out, how.0 | MEMCPYED, nbytes, self.blocksize(nbytes), nbytes + EXT_HEADER_LEN, false);
        Ok(())
    }

    fn write_header(&self, out: &mut Vec<u8>, flags: u8, nbytes: usize, bs: usize, cbytes: usize, zero: bool) {
        out.push(VERSION_STABLE);
        out.push(1); // codec format version: 1 for every codec
        out.push(flags);
        out.push(self.opts.typesize as u8);
        out.extend_from_slice(&(nbytes as i32).to_le_bytes());
        out.extend_from_slice(&(bs as i32).to_le_bytes());
        out.extend_from_slice(&(cbytes as i32).to_le_bytes());
        out.extend_from_slice(&self.opts.filters);
        out.push(self.opts.compressor.code());
        out.push(0); // compcode_meta
        out.extend_from_slice(&self.opts.filters_meta);
        out.push(0); // flags2
        out.push(if zero { 1 << 4 } else { 0 });
    }
}

/// Builds the header of a special zero chunk of `nbytes`.
#[must_use]
pub fn zero_chunk(typesize: usize, nbytes: usize, blocksize: usize) -> [u8; EXT_HEADER_LEN] {
    let mut h = [0u8; EXT_HEADER_LEN];
    h[0] = VERSION_STABLE;
    h[1] = 1;
    h[2] = DOSHUFFLE | DOBITSHUFFLE | MEMCPYED;
    h[3] = typesize as u8;
    h[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    h[8..12].copy_from_slice(&(blocksize.min(nbytes).max(1) as i32).to_le_bytes());
    h[12..16].copy_from_slice(&(EXT_HEADER_LEN as i32).to_le_bytes());
    h[31] = 1 << 4;
    h
}

/// Builds a special repeated-value chunk (`Special::Value`) storing `value`
/// (`typesize` bytes) after the 32-byte extended header.
#[must_use]
pub fn value_chunk(typesize: usize, nbytes: usize, blocksize: usize, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(EXT_HEADER_LEN + value.len());
    out.push(VERSION_STABLE);
    out.push(1);
    out.push(DOSHUFFLE | DOBITSHUFFLE);
    out.push(typesize as u8);
    out.extend_from_slice(&(nbytes as i32).to_le_bytes());
    out.extend_from_slice(&(blocksize.min(nbytes).max(1) as i32).to_le_bytes());
    out.extend_from_slice(&((EXT_HEADER_LEN + value.len()) as i32).to_le_bytes());
    out.extend_from_slice(&[0; 15]);
    out.push(3 << 4); // Special::Value
    out.extend_from_slice(value);
    out
}

/// Returns `Some(&buf[..ts])` if every `ts`-byte element of `buf` equals the
/// first element (and `buf` is non-empty and a multiple of `ts`).
#[must_use]
pub(crate) fn constant_element(buf: &[u8], ts: usize) -> Option<&[u8]> {
    if ts == 0 || buf.len() < ts || !buf.len().is_multiple_of(ts) {
        return None;
    }
    let first = &buf[..ts];
    if ts == 1 {
        return is_run(buf).then_some(first);
    }
    let ok = match ts {
        2 => {
            let pat = [first[0], first[1]];
            buf.as_chunks::<2>().0.iter().all(|&c| c == pat)
        }
        4 => {
            let pat = [first[0], first[1], first[2], first[3]];
            buf.as_chunks::<4>().0.iter().all(|&c| c == pat)
        }
        8 => {
            let mut pat = [0u8; 8];
            pat.copy_from_slice(first);
            buf.as_chunks::<8>().0.iter().all(|&c| c == pat)
        }
        _ => buf.chunks_exact(ts).all(|c| c == first),
    };
    ok.then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn opts(compressor: Compressor, clevel: u8, filters: [u8; 6], typesize: usize, blocksize: usize) -> EncodeOptions {
        EncodeOptions { compressor, clevel, filters, filters_meta: [0; 6], split: SplitMode::Auto, typesize, blocksize }
    }

    fn round_trip(o: EncodeOptions, data: &[u8]) -> Vec<u8> {
        let mut enc = Encoder::new(o).unwrap();
        let mut chunk = Vec::new();
        enc.encode_chunk(data, &mut chunk).unwrap();
        let h = ChunkHeader::parse(&chunk).unwrap();
        assert_eq!(h.cbytes, chunk.len());
        assert_eq!(h.nbytes, data.len());
        let mut out = vec![0xAAu8; data.len()];
        decode_chunk(&chunk, &mut out, &mut Scratch::new()).unwrap();
        assert_eq!(out, data);
        chunk
    }

    fn smooth(n: usize, ts: usize) -> Vec<u8> {
        (0..n / ts)
            .flat_map(|i| {
                let v = ((i as f32 * 0.01).sin() * 1000.0) as i64;
                v.to_le_bytes()[..ts].to_vec()
            })
            .collect()
    }

    #[test]
    fn round_trips_every_codec_and_filter() {
        let shuffle = [1, 0, 0, 0, 0, 0];
        let bitshuffle = [2, 0, 0, 0, 0, 0];
        let delta = [3, 0, 0, 0, 0, 0];
        let delta_shuffle = [3, 1, 0, 0, 0, 0];
        let none = [0; 6];
        let sbd = [1, 35, 0, 0, 0, 0];
        let tail_shuffle = [0, 0, 0, 0, 0, 1];
        for c in [Compressor::Lz4, Compressor::Lz4hc, Compressor::Zstd] {
            for f in [shuffle, bitshuffle, delta, delta_shuffle, none, sbd, tail_shuffle] {
                for ts in [1usize, 2, 4, 8] {
                    for clevel in [1u8, 5, 9] {
                        let data = smooth(40_000 * ts / 4 * 4, ts);
                        round_trip(opts(c, clevel, f, ts, 4096), &data);
                        round_trip(opts(c, clevel, f, ts, 0), &data);
                    }
                }
            }
        }
    }

    #[test]
    fn zeros_become_a_special_chunk() {
        let data = vec![0u8; 65_536];
        let chunk = round_trip(opts(Compressor::Lz4hc, 5, [1, 0, 0, 0, 0, 0], 4, 8192), &data);
        assert_eq!(chunk.len(), EXT_HEADER_LEN);
        assert_eq!(ChunkHeader::parse(&chunk).unwrap().special(), Some(Special::Zero));
    }

    #[test]
    fn runs_and_incompressible_data() {
        let mut data = vec![7u8; 65_536];
        data[40_000..].fill(0);
        let chunk = round_trip(opts(Compressor::Zstd, 1, [0, 0, 0, 0, 0, 1], 2, 8192), &data);
        assert!(chunk.len() < 200, "runs should cost a few bytes per stream, got {}", chunk.len());
        let mut x = 99u64;
        let noise: Vec<u8> = (0..30_000)
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (x >> 33) as u8
            })
            .collect();
        let chunk = round_trip(opts(Compressor::Lz4hc, 5, [0; 6], 4, 4096), &noise);
        assert!(ChunkHeader::parse(&chunk).unwrap().is_memcpyed());
        let tiny = [1u8, 2, 3];
        let chunk = round_trip(opts(Compressor::Lz4, 5, [0; 6], 1, 0), &tiny);
        assert!(ChunkHeader::parse(&chunk).unwrap().is_memcpyed());
        let stored = round_trip(opts(Compressor::Lz4, 0, [1, 0, 0, 0, 0, 0], 4, 0), &smooth(4096, 4));
        assert!(ChunkHeader::parse(&stored).unwrap().is_memcpyed());
    }

    #[test]
    fn split_decisions_match_blosc2() {
        let o = opts(Compressor::Lz4hc, 5, [1, 0, 0, 0, 0, 0], 4, 131_072);
        assert!(!o.splits(131_072));
        let o = opts(Compressor::Zstd, 1, [0, 0, 0, 0, 0, 1], 2, 131_072);
        assert!(o.splits(131_072));
        let o = opts(Compressor::Zstd, 9, [1, 35, 0, 0, 0, 0], 8, 4096);
        assert!(!o.splits(4096));
        let o = opts(Compressor::Lz4, 5, [0; 6], 4, 4096);
        assert!(!o.splits(4096));
        let o = opts(Compressor::Lz4, 5, [1, 0, 0, 0, 0, 0], 4, 64);
        assert!(!o.splits(64));
        // C-Blosc2 maps 8 to 15: its "level 8 -> max - 2" branch tests the mapped level, never 8.
        assert_eq!(opts(Compressor::Zstd, 8, [0; 6], 1, 0).zstd_level(), 15);
        assert_eq!(opts(Compressor::Zstd, 9, [0; 6], 1, 0).zstd_level(), zstd::max_level());
        assert_eq!(opts(Compressor::Zstd, 3, [0; 6], 1, 0).zstd_level(), 5);
    }

    #[test]
    fn prefix_decoding_matches_full_decoding() {
        for (f, split) in [
            ([0u8; 6], SplitMode::Never),
            ([1, 0, 0, 0, 0, 0], SplitMode::Never),
            ([1, 0, 0, 0, 0, 0], SplitMode::Always),
            ([0; 6], SplitMode::Always),
        ] {
            let data = smooth(65_536, 4);
            let mut o = opts(Compressor::Lz4hc, 5, f, 4, 16_384);
            o.split = split;
            let mut enc = Encoder::new(o).unwrap();
            let mut chunk = Vec::new();
            enc.encode_chunk(&data, &mut chunk).unwrap();
            let h = ChunkHeader::parse(&chunk).unwrap();
            let p = Pipeline::of(&h).unwrap();
            let mut ext = Vec::new();
            block_extents(&h, &chunk, &mut ext).unwrap();
            let mut scratch = Scratch::new();
            for (j, &(s, e)) in ext.iter().enumerate() {
                for items in [1usize, 100, 2048, 4095, 4096] {
                    for prefer_fused in [false, true] {
                        let need = Need::Range { first: 0, end: items };
                        let got = match decode_block(&h, &p, j, &chunk[s..e], need, prefer_fused, None, &mut scratch)
                            .unwrap()
                        {
                            Block::Plain(b) => b[..items * 4].to_vec(),
                            Block::Zero => vec![0; items * 4],
                            Block::Shuffled { bytes, ts, n } => {
                                let mut out = vec![0u8; items * ts];
                                shuffle::unshuffle_items(ts, bytes, n, 0, &mut out);
                                out
                            }
                        };
                        assert_eq!(got, data[j * 16_384..j * 16_384 + items * 4]);
                    }
                }
                // Sub-range starting past item 0 (e.g. bottom half of a block).
                let need = Need::Range { first: 1024, end: 3072 };
                let got = match decode_block(&h, &p, j, &chunk[s..e], need, false, None, &mut scratch).unwrap() {
                    Block::Plain(b) => b[1024 * 4..3072 * 4].to_vec(),
                    Block::Zero => vec![0; 2048 * 4],
                    Block::Shuffled { .. } => unreachable!(),
                };
                assert_eq!(got, data[j * 16_384 + 1024 * 4..j * 16_384 + 3072 * 4]);
            }
        }
    }

    #[test]
    fn rejects_unsupported_features() {
        let mut enc = Encoder::new(opts(Compressor::Lz4, 5, [1, 0, 0, 0, 0, 0], 4, 0)).unwrap();
        let mut chunk = Vec::new();
        enc.encode_chunk(&smooth(4096, 4), &mut chunk).unwrap();
        let mut c = chunk.clone();
        c[16] = 34; // pre-2.8 buggy bytedelta
        assert!(matches!(decode_chunk(&c, &mut vec![0; 4096], &mut Scratch::new()), Err(crate::Error::Unsupported(_))));
        let mut c = chunk.clone();
        c[31] |= USEDICT;
        assert!(matches!(ChunkHeader::parse(&c), Err(crate::Error::Unsupported(_))));
        let mut c = chunk.clone();
        c[2] = (c[2] & 0x1f) | (3 << 5);
        assert!(matches!(decode_chunk(&c, &mut vec![0; 4096], &mut Scratch::new()), Err(crate::Error::Unsupported(_))));
        let mut c = chunk;
        c[30] = VL_BLOCKS;
        assert!(matches!(ChunkHeader::parse(&c), Err(crate::Error::Unsupported(_))));
    }

    #[test]
    fn special_chunks() {
        let z = zero_chunk(4, 1000, 100);
        let mut out = vec![1u8; 1000];
        decode_chunk(&z, &mut out, &mut Scratch::new()).unwrap();
        assert!(out.iter().all(|&b| b == 0));
        let mut nan = z;
        nan[31] = 2 << 4;
        decode_chunk(&nan, &mut out, &mut Scratch::new()).unwrap();
        assert!(out.chunks(4).all(|c| f32::from_le_bytes(c.try_into().unwrap()).is_nan()));
        let mut val = z.to_vec();
        val[31] = 3 << 4;
        val[12..16].copy_from_slice(&36i32.to_le_bytes());
        val.extend_from_slice(&[1, 2, 3, 4]);
        decode_chunk(&val, &mut out, &mut Scratch::new()).unwrap();
        assert!(out.chunks(4).all(|c| c == [1, 2, 3, 4]));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn arbitrary_round_trips(ts in prop::sample::select(vec![1usize, 2, 4, 8]),
                                 n in 1usize..20_000,
                                 bs in 0usize..9000,
                                 c in prop::sample::select(vec![Compressor::Lz4, Compressor::Lz4hc, Compressor::Zstd]),
                                 clevel in 0u8..10,
                                 f in prop::sample::select(vec![[0u8; 6], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0], [1, 35, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]]),
                                 split in prop::sample::select(vec![SplitMode::Auto, SplitMode::Always, SplitMode::Never]),
                                 seed in any::<u64>()) {
            let mut x = seed | 1;
            let data: Vec<u8> = (0..n * ts).map(|i| {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                if (i / 64) % 3 == 0 { 0 } else { (x % 7) as u8 }
            }).collect();
            let mut o = opts(c, clevel, f, ts, bs / ts * ts);
            o.split = split;
            round_trip(o, &data);
        }

        #[test]
        fn garbage_never_panics(data in proptest::collection::vec(any::<u8>(), 0..400), out_len in 0usize..4096) {
            let mut out = vec![0u8; out_len];
            let _ = decode_chunk(&data, &mut out, &mut Scratch::new());
        }
    }
}
