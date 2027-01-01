//! BloscLZ decoder.
//!
//! BloscLZ is C-Blosc2's own LZ77 codec. nnU-Net never selects it for data,
//! but C-Blosc2 compresses the chunk index of every frame with it, so a
//! reader needs the decoder. Tesela writes its own indexes with LZ4 and never
//! encodes BloscLZ.
//!
//! The decoder follows `blosclz_decompress` of C-Blosc2 3.x token by token,
//! including where it gives up, so that a stream is accepted here exactly
//! when C-Blosc2 accepts it. The format:
//!
//! * the low 5 bits of the first byte are the first control byte;
//! * a control byte below 32 starts a literal run of `ctrl + 1` bytes;
//! * otherwise its top 3 bits give a match length (7 means "extended by the
//!   following bytes until one is not 255"), its low 5 bits the high bits of
//!   the distance, completed by the next byte; distance 8191 is followed by a
//!   16-bit far distance. Matches copy `len + 3` bytes from `distance + 1`
//!   bytes back, overlapping as in any LZ77 codec.

use crate::CodecError;

const NAME: &str = "BloscLZ";
const MAX_DISTANCE: usize = 8191;

fn corrupt() -> CodecError {
    CodecError::Corrupt { codec: NAME }
}

/// Decodes a BloscLZ stream that must expand to exactly `dst.len()` bytes.
///
/// # Errors
/// [`CodecError::Corrupt`] if the stream is malformed, [`CodecError::Length`]
/// if it ends early.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<(), CodecError> {
    let n = decompress(src, dst)?;
    if n == dst.len() { Ok(()) } else { Err(CodecError::Length { codec: NAME, expected: dst.len(), actual: n }) }
}

/// Decodes a BloscLZ stream into `dst`; returns the number of bytes written.
fn decompress(src: &[u8], dst: &mut [u8]) -> Result<usize, CodecError> {
    let ip_limit = src.len();
    let op_limit = dst.len();
    if ip_limit == 0 {
        return Ok(0);
    }
    let mut ip = 1usize;
    let mut op = 0usize;
    let mut ctrl = usize::from(src[0] & 31);

    loop {
        if ctrl >= 32 {
            // Match.
            let mut len = (ctrl >> 5) - 1;
            let mut ofs = (ctrl & 31) << 8;
            if len == 7 - 1 {
                loop {
                    if ip + 1 >= ip_limit {
                        return Err(corrupt());
                    }
                    let code = usize::from(src[ip]);
                    ip += 1;
                    if len > op_limit.saturating_sub(code) {
                        return Err(corrupt());
                    }
                    len += code;
                    if code != 255 {
                        break;
                    }
                }
            } else if ip + 1 >= ip_limit {
                return Err(corrupt());
            }
            let code = usize::from(src[ip]);
            ip += 1;
            len += 3;
            ofs += code;
            if ofs == MAX_DISTANCE {
                if ip + 1 >= ip_limit {
                    return Err(corrupt());
                }
                ofs = (usize::from(src[ip]) << 8) + usize::from(src[ip + 1]) + MAX_DISTANCE;
                ip += 2;
            }
            if len > op_limit - op {
                return Err(corrupt());
            }
            // The reference must lie strictly inside the output written so far.
            if ofs >= op {
                return Err(corrupt());
            }
            // C-Blosc2 stops before copying a match that ends the stream:
            // valid streams always end with literals.
            if ip >= ip_limit {
                break;
            }
            ctrl = usize::from(src[ip]);
            ip += 1;

            let from = op - ofs - 1;
            if from + len <= op {
                dst.copy_within(from..from + len, op);
            } else if ofs == 0 {
                // Single-byte run (RLE), common in compressed index chunks.
                let val = dst[from];
                dst[op..op + len].fill(val);
            } else {
                // Overlapping copy: repeats the last `ofs + 1` bytes.
                for k in 0..len {
                    dst[op + k] = dst[from + k];
                }
            }
            op += len;
        } else {
            // Literal run.
            let run = ctrl + 1;
            if run > op_limit - op || run > ip_limit - ip {
                return Err(corrupt());
            }
            dst[op..op + run].copy_from_slice(&src[ip..ip + run]);
            op += run;
            ip += run;
            if ip >= ip_limit {
                break;
            }
            ctrl = usize::from(src[ip]);
            ip += 1;
        }
    }
    Ok(op)
}

#[cfg(test)]
#[allow(clippy::identity_op)] // Tokens are spelt out as (length << 5) | high offset bits, even when those are 0.
mod tests {
    use super::*;

    /// A tiny BloscLZ encoder that emits only literals and simple matches,
    /// enough to exercise every decoder path.
    fn literal_stream(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, chunk) in data.chunks(32).enumerate() {
            let ctrl = (chunk.len() - 1) as u8;
            if i == 0 {
                out.push(ctrl & 31);
            } else {
                out.push(ctrl);
            }
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn literals_only() {
        let data: Vec<u8> = (0..100u8).collect();
        let s = literal_stream(&data);
        let mut out = vec![0u8; 100];
        decompress_into(&s, &mut out).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn short_and_long_matches() {
        // "abcd" then a match of 10 bytes at distance 4 (ofs = 3), then 2 literals.
        let mut s = vec![3u8, b'a', b'b', b'c', b'd'];
        // len field: (len - 3) = 7 -> needs extension? 10 - 3 = 7 >= 6, so use extended form:
        // ctrl top bits = 7 (len = 6 before extension), extension byte 1 -> len = 7, +3 = 10.
        s.push((7 << 5) | 0);
        s.push(1); // extension, not 255: stop
        s.push(3); // low byte of distance: ofs = 3 -> distance 4
        s.push(1); // next ctrl: literal of 2 bytes
        s.extend_from_slice(b"xy");
        let mut out = vec![0u8; 16];
        decompress_into(&s, &mut out).unwrap();
        assert_eq!(&out, b"abcdabcdabcdabxy");

        // Short match: ctrl top bits = 2 -> len = 1 + 3 = 4, distance 1 (ofs 0): a run.
        let s = vec![0u8, b'z', (2 << 5) | 0, 0, 0, b'!'];
        let mut out = vec![0u8; 6];
        decompress_into(&s, &mut out).unwrap();
        assert_eq!(&out, b"zzzzz!");
    }

    #[test]
    fn malformed_streams_fail() {
        let mut out = vec![0u8; 16];
        // Literal longer than the input.
        assert!(decompress_into(&[10, 1, 2], &mut out).is_err());
        // Match reaching before the start.
        assert!(decompress_into(&[0, b'a', (2 << 5) | 0, 5, 0, b'!'], &mut out).is_err());
        // Match running past the output.
        let mut small = vec![0u8; 3];
        assert!(decompress_into(&[0, b'a', (2 << 5) | 0, 0, 0, b'!'], &mut small).is_err());
        // Truncated.
        assert!(decompress_into(&[0, b'a', (7 << 5) | 0], &mut out).is_err());
        // Short output is a length error.
        let mut long = vec![0u8; 101];
        let data: Vec<u8> = (0..100u8).collect();
        assert!(matches!(
            decompress_into(&literal_stream(&data), &mut long),
            Err(CodecError::Length { expected: 101, actual: 100, .. })
        ));
    }

    #[test]
    fn arbitrary_bytes_never_panic() {
        let mut x = 0x9e37_79b9_u32;
        for len in 0..300 {
            let src: Vec<u8> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as u8
                })
                .collect();
            let mut out = vec![0u8; 512];
            let _ = decompress_into(&src, &mut out);
        }
    }
}
