//! DEFLATE decompression (RFC 1951) and the zlib wrapper (RFC 1950),
//! implemented from scratch on std only — no crates.
//!
//! This exists so [`crate::pdf`] can read `FlateDecode` PDF streams, but it
//! is a general-purpose decoder:
//!
//! - [`inflate`] decodes a raw DEFLATE stream (stored, fixed-Huffman and
//!   dynamic-Huffman blocks, length/distance back-references into the
//!   output window).
//! - [`unzlib`] decodes the zlib format: 2-byte header check, raw DEFLATE
//!   body, Adler-32 checksum verification.
//!
//! Malformed input is an [`Error`] value, never a panic. Output is capped
//! at 256 MiB so a tiny "zip bomb" input cannot exhaust memory.

use crate::error::{Error, Result};

/// Maximum decompressed size accepted (256 MiB).
const MAX_OUTPUT: usize = 256 * 1024 * 1024;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(format!("inflate: {}", msg.into())))
}

/// LSB-first bit reader over the compressed bytes (RFC 1951 §3.1.1:
/// Huffman codes are packed starting with the most-significant bit of the
/// code, everything else with the least-significant bit first — the
/// canonical-code decode below reads one bit at a time, which handles the
/// Huffman packing naturally).
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    /// Read `n` bits (0..=16) as an integer, LSB first.
    fn bits(&mut self, n: u32) -> Result<u32> {
        while self.bit_cnt < n {
            let byte = *self
                .data
                .get(self.pos)
                .ok_or_else(|| Error::ShapeMismatch("inflate: unexpected end of input".into()))?;
            self.pos += 1;
            self.bit_buf |= (byte as u32) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        let value = if n == 0 {
            0
        } else {
            self.bit_buf & ((1u32 << n) - 1)
        };
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(value)
    }

    /// Discard bits up to the next byte boundary (stored blocks).
    fn align_to_byte(&mut self) {
        let drop = self.bit_cnt % 8;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    /// Read one whole byte; the reader must be byte-aligned and have no
    /// buffered bits left over beyond whole bytes.
    fn byte(&mut self) -> Result<u8> {
        if self.bit_cnt >= 8 {
            let value = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            Ok(value)
        } else {
            debug_assert_eq!(self.bit_cnt, 0);
            let byte = *self
                .data
                .get(self.pos)
                .ok_or_else(|| Error::ShapeMismatch("inflate: unexpected end of input".into()))?;
            self.pos += 1;
            Ok(byte)
        }
    }
}

/// A canonical Huffman code: counts per code length plus the symbols
/// sorted by (length, symbol), decoded the way RFC 1951 §3.2.2 lays out
/// (the same algorithm as zlib's `puff.c`).
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Build from per-symbol code lengths (0 = symbol not used).
    /// Oversubscribed length sets are an error; incomplete sets are
    /// accepted and simply error if an unused code path is ever read
    /// (some encoders emit a single 1-bit distance code, which is
    /// legitimately incomplete).
    fn new(lengths: &[u8]) -> Result<Huffman> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return err(format!("huffman code length {len} exceeds 15"));
            }
            counts[len as usize] += 1;
        }
        counts[0] = 0;

        // Oversubscription check: `left` is the number of codes still
        // available at each length.
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return err("oversubscribed huffman code lengths");
            }
        }

        let mut offsets = [0u16; 16];
        for len in 1..15 {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let total: usize = counts[1..].iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len != 0 {
                symbols[offsets[len as usize] as usize] = symbol as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Huffman { counts, symbols })
    }

    fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= reader.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        err("invalid huffman code in stream")
    }
}

/// Length codes 257..=285: base length and extra-bit count (RFC 1951
/// §3.2.5). Code 285 is length 258 with no extra bits.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Distance codes 0..=29: base distance and extra-bit count. Codes 30
/// and 31 never occur in valid data and are rejected.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// Order in which code-length-code lengths are stored (RFC 1951 §3.2.7).
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn check_cap(out_len: usize, adding: usize) -> Result<()> {
    if out_len.checked_add(adding).is_none_or(|n| n > MAX_OUTPUT) {
        return err(format!(
            "decompressed output exceeds the {} MiB safety cap",
            MAX_OUTPUT / (1024 * 1024)
        ));
    }
    Ok(())
}

fn inflate_stored(reader: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<()> {
    reader.align_to_byte();
    let len = reader.byte()? as usize | ((reader.byte()? as usize) << 8);
    let nlen = reader.byte()? as usize | ((reader.byte()? as usize) << 8);
    if len != (!nlen & 0xffff) {
        return err(format!("stored block LEN {len} does not match NLEN {nlen}"));
    }
    check_cap(out.len(), len)?;
    for _ in 0..len {
        out.push(reader.byte()?);
    }
    Ok(())
}

fn inflate_compressed(
    reader: &mut BitReader<'_>,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
) -> Result<()> {
    loop {
        let symbol = lit.decode(reader)?;
        match symbol {
            0..=255 => {
                check_cap(out.len(), 1)?;
                out.push(symbol as u8);
            }
            256 => return Ok(()), // end of block
            257..=285 => {
                let idx = (symbol - 257) as usize;
                let length = LENGTH_BASE[idx] as usize + reader.bits(LENGTH_EXTRA[idx])? as usize;
                if dist.is_empty() {
                    return err("length code used but no distance codes are defined");
                }
                let dist_symbol = dist.decode(reader)?;
                if dist_symbol > 29 {
                    return err(format!("invalid distance code {dist_symbol}"));
                }
                let distance = DIST_BASE[dist_symbol as usize] as usize
                    + reader.bits(DIST_EXTRA[dist_symbol as usize])? as usize;
                if distance > out.len() {
                    return err(format!(
                        "back-reference distance {distance} exceeds {} bytes decoded so far",
                        out.len()
                    ));
                }
                check_cap(out.len(), length)?;
                // Byte-by-byte so overlapping copies (distance < length)
                // repeat the pattern, as DEFLATE requires.
                let start = out.len() - distance;
                for i in 0..length {
                    let byte = out[start + i];
                    out.push(byte);
                }
            }
            _ => return err(format!("invalid literal/length code {symbol}")),
        }
    }
}

fn fixed_tables() -> Result<(Huffman, Huffman)> {
    // RFC 1951 §3.2.6 fixed code lengths.
    let mut lit_lengths = [0u8; 288];
    for (i, len) in lit_lengths.iter_mut().enumerate() {
        *len = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let dist_lengths = [5u8; 30];
    Ok((Huffman::new(&lit_lengths)?, Huffman::new(&dist_lengths)?))
}

fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman)> {
    let hlit = reader.bits(5)? as usize + 257;
    let hdist = reader.bits(5)? as usize + 1;
    let hclen = reader.bits(4)? as usize + 4;

    let mut clen_lengths = [0u8; 19];
    for &slot in CLEN_ORDER.iter().take(hclen) {
        clen_lengths[slot] = reader.bits(3)? as u8;
    }
    let clen = Huffman::new(&clen_lengths)?;
    if clen.is_empty() {
        return err("dynamic block defines no code-length codes");
    }

    let total = hlit + hdist;
    let mut lengths = vec![0u8; total];
    let mut i = 0;
    while i < total {
        let symbol = clen.decode(reader)?;
        match symbol {
            0..=15 => {
                lengths[i] = symbol as u8;
                i += 1;
            }
            16 => {
                // Copy the previous length 3..=6 times.
                if i == 0 {
                    return err("repeat code 16 with no previous length");
                }
                let prev = lengths[i - 1];
                let repeat = 3 + reader.bits(2)? as usize;
                if i + repeat > total {
                    return err("code lengths overrun the dynamic table");
                }
                for _ in 0..repeat {
                    lengths[i] = prev;
                    i += 1;
                }
            }
            17 => {
                // Zero length 3..=10 times.
                let repeat = 3 + reader.bits(3)? as usize;
                if i + repeat > total {
                    return err("code lengths overrun the dynamic table");
                }
                i += repeat; // lengths are already zero
            }
            18 => {
                // Zero length 11..=138 times.
                let repeat = 11 + reader.bits(7)? as usize;
                if i + repeat > total {
                    return err("code lengths overrun the dynamic table");
                }
                i += repeat;
            }
            _ => return err(format!("invalid code-length symbol {symbol}")),
        }
    }

    if lengths[256] == 0 {
        return err("dynamic block has no end-of-block code");
    }
    let lit = Huffman::new(&lengths[..hlit])?;
    let dist = Huffman::new(&lengths[hlit..])?;
    Ok((lit, dist))
}

/// Decompress a raw DEFLATE stream (RFC 1951) — no zlib/gzip wrapper.
/// Trailing bytes after the final block are ignored. Output is capped at
/// 256 MiB; malformed input returns an error instead of panicking.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>> {
    let mut reader = BitReader::new(data);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = reader.bits(1)?;
        let btype = reader.bits(2)?;
        match btype {
            0 => inflate_stored(&mut reader, &mut out)?,
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_compressed(&mut reader, &lit, &dist, &mut out)?;
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut reader)?;
                inflate_compressed(&mut reader, &lit, &dist, &mut out)?;
            }
            _ => return err("reserved block type 3 in deflate stream"),
        }
        if bfinal == 1 {
            return Ok(out);
        }
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // Chunk so the sums cannot overflow u32 between reductions.
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

/// Decompress zlib-format data (RFC 1950): verifies the 2-byte header
/// (compression method 8, header checksum, no preset dictionary) and the
/// trailing Adler-32 of the decompressed bytes. This is the format PDF
/// `FlateDecode` streams use.
pub fn unzlib(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return err(format!(
            "zlib data too short: {} bytes (need at least a 2-byte header and 4-byte adler32)",
            data.len()
        ));
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0f != 8 {
        return err(format!(
            "zlib header compression method {} is not deflate (8)",
            cmf & 0x0f
        ));
    }
    if cmf >> 4 > 7 {
        return err(format!(
            "zlib header window size CINFO {} exceeds 7 (32K window)",
            cmf >> 4
        ));
    }
    if ((cmf as u16) << 8 | flg as u16) % 31 != 0 {
        return err("zlib header checksum (FCHECK) mismatch");
    }
    if flg & 0x20 != 0 {
        return err("zlib preset dictionary (FDICT) is not supported");
    }
    let (body, trailer) = data[2..].split_at(data.len() - 6);
    let out = inflate(body)?;
    let expected = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let actual = adler32(&out);
    if actual != expected {
        return err(format!(
            "zlib adler32 mismatch: stream says {expected:#010x}, decompressed data hashes to {actual:#010x}"
        ));
    }
    Ok(out)
}
