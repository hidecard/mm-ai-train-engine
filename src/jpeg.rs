//! JPEG decoder (own, std-only) — images to grayscale for the CNN.
//!
//! Supported: sequential Huffman JPEG (SOF0 baseline, SOF1 extended
//! sequential) and progressive Huffman JPEG (SOF2: spectral selection
//! and successive approximation — DC first/refinement scans, AC
//! first/refinement scans with EOBRUN, in any valid scan script),
//! 8-bit samples, 1 component (grayscale) or 3 components
//! (YCbCr, or RGB when the component ids are `R`/`G`/`B` or an Adobe
//! APP14 segment says transform 0); chroma subsampling via per-component
//! sampling factors (4:4:4, 4:2:2, 4:2:0, 4:1:1 and any other H/V in
//! 1..=4), standard or custom (optimized) Huffman tables, 8- or 16-bit
//! quantization tables, restart intervals (DRI/RSTn, in progressive
//! scans too), and interleaved or single-component scans. Other
//! APPn/COM segments are skipped.
//!
//! EXIF orientation (APP1 `Exif\0\0`, tag `0x0112`, either byte order)
//! is applied, so phone photos decode upright (orientations 5-8 swap
//! width/height); malformed EXIF is ignored. A progressive file whose
//! later AC scans are missing still decodes from the coefficients
//! received once every component has its DC scan (a DC-only
//! progressive JPEG is valid, just blurry); a missing DC scan is an
//! error. Progressive coefficients are buffered as `i32` per
//! coefficient until the final IDCT, so a progressive decode uses
//! roughly 4 bytes/pixel/component of coefficient memory.
//!
//! Conversion to grayscale: YCbCr -> RGB (JFIF coefficients, clamped),
//! then BT.601 luma `0.299 R + 0.587 G + 0.114 B` (same as PPM/PNG),
//! pixels normalized to `0.0..=1.0`. Grayscale JPEGs use Y directly.
//! Chroma upsampling is nearest-neighbour (no libjpeg-style "fancy"
//! triangle filter), so saturated colour edges can differ from libjpeg
//! by a few counts; luma — and therefore the grayscale result — is barely
//! affected.
//!
//! Honest limits, all reported as clear errors instead of decoding
//! wrong: lossless (SOF3), arithmetic coding
//! (SOF9-SOF11/SOF13-SOF15, DAC), 12-bit (or any non-8-bit) samples,
//! 4-component CMYK/YCCK, height 0 (DNL), and hierarchical frames.
//! Embedded colour profiles are ignored. A scan that ends exactly at a
//! complete MCU boundary without EOI is accepted. Corrupt or truncated
//! input returns an error — this module never panics on bad input.

use crate::error::{Error, Result};
use crate::image::{apply_exif_orientation, exif_orientation, GrayImage};

/// Refuse absurd dimensions before allocating (same cap as PNG).
const MAX_PIXELS: usize = 64 * 1024 * 1024;

fn jpeg_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(format!("JPEG: {}", msg.into())))
}

/// Zigzag scan order: `ZIGZAG[k]` is the row-major index of the k-th
/// coefficient in zigzag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, //
    17, 24, 32, 25, 18, 11, 4, 5, //
    12, 19, 26, 33, 40, 48, 41, 34, //
    27, 20, 13, 6, 7, 14, 21, 28, //
    35, 42, 49, 56, 57, 50, 43, 36, //
    29, 22, 15, 23, 30, 37, 44, 51, //
    58, 59, 52, 45, 38, 31, 39, 46, //
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// True when `bytes` starts with the JPEG SOI marker (`FF D8`).
pub fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8
}

/// Decode a baseline or progressive JPEG to grayscale (EXIF
/// orientation applied), pixels normalized to `0.0..=1.0`.
pub fn decode_jpeg(bytes: &[u8]) -> Result<GrayImage> {
    if !is_jpeg(bytes) {
        return jpeg_err("missing SOI marker (not a JPEG file)");
    }
    let mut dec = Decoder {
        quant: [None, None, None, None],
        dc_tables: [None, None, None, None],
        ac_tables: [None, None, None, None],
        frame: None,
        restart_interval: 0,
        adobe_transform: None,
        orientation: None,
    };
    dec.run(bytes)
}

// ------------------------------------------------------------- Huffman

struct HuffTable {
    /// Canonical decode bounds per code length 1..=16 (index 0 unused).
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    symbols: Vec<u8>,
    /// 8-bit peek LUT: `(symbol, code length)`, length 0 = use slow path.
    lut: [(u8, u8); 256],
}

impl HuffTable {
    fn build(counts: &[u8; 16], symbols: &[u8]) -> Result<HuffTable> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total == 0 || total > 256 || total != symbols.len() {
            return jpeg_err(format!(
                "bad Huffman table ({total} codes, {} symbols)",
                symbols.len()
            ));
        }
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];
        let mut lut = [(0u8, 0u8); 256];
        let mut code: i32 = 0;
        let mut k = 0usize;
        for len in 1..=16usize {
            let count = counts[len - 1] as i32;
            if count > 0 {
                if code + count > (1i32 << len) {
                    return jpeg_err("overfull Huffman table");
                }
                val_ptr[len] = k;
                min_code[len] = code;
                max_code[len] = code + count - 1;
                if len <= 8 {
                    for i in 0..count {
                        let sym = symbols[k + i as usize];
                        let start = ((code + i) as usize) << (8 - len);
                        for slot in &mut lut[start..start + (1usize << (8 - len))] {
                            *slot = (sym, len as u8);
                        }
                    }
                }
                k += count as usize;
                code += count;
            }
            code <<= 1;
        }
        Ok(HuffTable {
            min_code,
            max_code,
            val_ptr,
            symbols: symbols.to_vec(),
            lut,
        })
    }
}

// ------------------------------------------------------------ bit reader

/// MSB-first bit reader over entropy-coded data. Handles `FF 00` byte
/// stuffing; a real marker (`FF` + non-zero, non-`FF`) stops the fill and
/// is remembered in `marker` so restart/EOI handling can check it. Bits
/// are never invented: running out is a truncation error.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
    marker: Option<u8>,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
            marker: None,
        }
    }

    fn fill(&mut self) {
        while self.bit_cnt <= 24 && self.marker.is_none() {
            if self.pos >= self.data.len() {
                return;
            }
            let b = self.data[self.pos];
            if b != 0xFF {
                self.pos += 1;
                self.bit_buf = (self.bit_buf << 8) | b as u32;
                self.bit_cnt += 8;
            } else if self.pos + 1 >= self.data.len() {
                return; // lone trailing FF: no more usable bits
            } else {
                match self.data[self.pos + 1] {
                    0x00 => {
                        self.pos += 2;
                        self.bit_buf = (self.bit_buf << 8) | 0xFF;
                        self.bit_cnt += 8;
                    }
                    0xFF => {
                        self.pos += 1; // padding FF before a marker
                    }
                    m => {
                        self.pos += 2;
                        self.marker = Some(m);
                    }
                }
            }
        }
    }

    fn get_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill();
        }
        if self.bit_cnt < n {
            return jpeg_err("truncated entropy-coded data");
        }
        self.bit_cnt -= n;
        Ok((self.bit_buf >> self.bit_cnt) & ((1u32 << n) - 1))
    }

    fn decode(&mut self, table: &HuffTable) -> Result<u8> {
        if self.bit_cnt < 16 {
            self.fill();
        }
        if self.bit_cnt >= 8 {
            let peek = ((self.bit_buf >> (self.bit_cnt - 8)) & 0xFF) as usize;
            let (sym, len) = table.lut[peek];
            if len > 0 {
                self.bit_cnt -= len as u32;
                return Ok(sym);
            }
        }
        // Slow path: walk canonical codes length by length.
        let mut code: i32 = 0;
        for len in 1..=16usize {
            code = (code << 1) | self.get_bits(1)? as i32;
            if table.max_code[len] >= 0 && code <= table.max_code[len] {
                let idx = table.val_ptr[len] + (code - table.min_code[len]) as usize;
                return Ok(table.symbols[idx]);
            }
        }
        jpeg_err("invalid Huffman code in entropy data")
    }

    /// Receive `n` bits and sign-extend (JPEG EXTEND procedure).
    fn receive_extend(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.get_bits(n)? as i32;
        if v < (1i32 << (n - 1)) {
            Ok(v - (1i32 << n) + 1)
        } else {
            Ok(v)
        }
    }

    /// At a restart boundary: drop padding bits to the byte boundary,
    /// then require the expected RSTn marker.
    fn expect_restart(&mut self, expected: u8) -> Result<()> {
        let pad = self.bit_cnt % 8;
        self.bit_cnt -= pad;
        if self.bit_cnt > 0 {
            return jpeg_err("expected restart marker, found extra entropy data");
        }
        if self.marker.is_none() {
            // Marker not prefetched yet: read it directly.
            while self.pos + 1 < self.data.len()
                && self.data[self.pos] == 0xFF
                && self.data[self.pos + 1] == 0xFF
            {
                self.pos += 1;
            }
            if self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF {
                let m = self.data[self.pos + 1];
                if m != 0x00 {
                    self.pos += 2;
                    self.marker = Some(m);
                }
            }
        }
        match self.marker.take() {
            Some(m) if m == 0xD0 + expected => Ok(()),
            Some(m) => jpeg_err(format!(
                "expected restart marker RST{expected}, found marker FF {m:02X}"
            )),
            None => jpeg_err("truncated file: missing restart marker"),
        }
    }
}

// --------------------------------------------------------------- decoder

#[derive(Clone)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    quant_id: usize,
    /// Sampled plane dimensions (before block padding).
    pw: usize,
    ph: usize,
    /// Decoded samples, row-major, `plane_w` wide (block-padded).
    plane: Vec<u8>,
    plane_w: usize,
    /// Sequential frames: the component's full scan has been decoded.
    scanned: bool,
    dc_pred: i32,
    /// Progressive frames: quantized coefficients per block, zigzag
    /// order, on the interleaved block grid (`blocks_x` by
    /// `blocks_y`). Single-component scans fill the top-left
    /// `ceil(pw/8)` by `ceil(ph/8)` sub-grid; any extra dummy blocks
    /// (only from interleaved DC scans) are never sampled.
    coeffs: Vec<[i32; 64]>,
    blocks_x: usize,
    blocks_y: usize,
    /// Progressive successive-approximation state: `-1` = initial scan
    /// for this coefficient not seen yet, otherwise the `Ah` the next
    /// refinement scan must carry (`0` = fully refined).
    dc_next_ah: i16,
    ac_next_ah: [i16; 64],
}

struct Frame {
    width: usize,
    height: usize,
    h_max: usize,
    v_max: usize,
    progressive: bool,
    components: Vec<Component>,
}

struct Decoder {
    quant: [Option<[u16; 64]>; 4],
    dc_tables: [Option<HuffTable>; 4],
    ac_tables: [Option<HuffTable>; 4],
    frame: Option<Frame>,
    restart_interval: usize,
    adobe_transform: Option<u8>,
    orientation: Option<u8>,
}

/// Read a length-prefixed segment body starting at `pos` (just past the
/// marker). Returns `(body, next_pos)`.
fn segment<'a>(bytes: &'a [u8], pos: usize, marker: u8) -> Result<(&'a [u8], usize)> {
    if pos + 2 > bytes.len() {
        return jpeg_err(format!("truncated segment FF {marker:02X}"));
    }
    let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
    if len < 2 || pos + len > bytes.len() {
        return jpeg_err(format!(
            "bad segment length {len} for marker FF {marker:02X}"
        ));
    }
    Ok((&bytes[pos + 2..pos + len], pos + len))
}

impl Decoder {
    fn run(&mut self, bytes: &[u8]) -> Result<GrayImage> {
        let mut pos = 2usize; // past SOI
        let mut pending: Option<u8> = None;
        loop {
            let marker = match pending.take() {
                Some(m) => m,
                None => {
                    // Find next marker: FF, skipping padding FFs. Any
                    // other bytes between segments are skipped leniently.
                    let mut found = None;
                    while pos + 1 < bytes.len() {
                        if bytes[pos] == 0xFF && bytes[pos + 1] != 0x00 {
                            if bytes[pos + 1] == 0xFF {
                                pos += 1;
                                continue;
                            }
                            found = Some(bytes[pos + 1]);
                            pos += 2;
                            break;
                        }
                        pos += 1;
                    }
                    match found {
                        Some(m) => m,
                        None => break, // EOF: finish checks below decide
                    }
                }
            };
            match marker {
                0xD9 => break,           // EOI
                0x01 | 0xD0..=0xD7 => {} // TEM / stray RSTn: skip
                0xD8 => return jpeg_err("unexpected second SOI marker"),
                0xDB => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    self.parse_dqt(body)?;
                }
                0xC4 => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    self.parse_dht(body)?;
                }
                0xDD => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    if body.len() != 2 {
                        return jpeg_err("bad DRI segment");
                    }
                    self.restart_interval = u16::from_be_bytes([body[0], body[1]]) as usize;
                }
                0xDA => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    let (end_pos, end_marker) = self.decode_scan(bytes, next, body)?;
                    pos = end_pos;
                    pending = end_marker;
                }
                0xC0 | 0xC1 => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    self.parse_sof(body, false)?;
                }
                0xC2 => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    self.parse_sof(body, true)?;
                }
                0xE1 => {
                    // APP1: EXIF (orientation) or XMP (ignored).
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    if self.orientation.is_none() && body.starts_with(b"Exif\0\0") {
                        self.orientation = exif_orientation(body);
                    }
                }
                0xC3 => return jpeg_err("lossless JPEG (SOF3) is not supported"),
                0xC5..=0xC7 => return jpeg_err("hierarchical JPEG is not supported"),
                0xC9..=0xCB | 0xCD..=0xCF | 0xCC => {
                    return jpeg_err(
                        "arithmetic-coded JPEG is not supported; \
                         re-save with Huffman coding",
                    )
                }
                0xEE => {
                    let (body, next) = segment(bytes, pos, marker)?;
                    pos = next;
                    if body.len() >= 12 && &body[..5] == b"Adobe" {
                        self.adobe_transform = Some(body[11]);
                    }
                }
                // APPn, COM, DNL, and anything else length-prefixed: skip.
                _ => {
                    let (_, next) = segment(bytes, pos, marker)?;
                    pos = next;
                }
            }
        }
        self.finish()
    }

    fn parse_dqt(&mut self, body: &[u8]) -> Result<()> {
        let mut i = 0;
        while i < body.len() {
            let pq = body[i] >> 4;
            let tq = (body[i] & 0x0F) as usize;
            i += 1;
            if tq > 3 {
                return jpeg_err(format!("quantization table id {tq} out of range"));
            }
            let mut table = [0u16; 64];
            match pq {
                0 => {
                    if i + 64 > body.len() {
                        return jpeg_err("truncated DQT segment");
                    }
                    for (k, slot) in table.iter_mut().enumerate() {
                        *slot = body[i + k] as u16;
                    }
                    i += 64;
                }
                1 => {
                    if i + 128 > body.len() {
                        return jpeg_err("truncated DQT segment");
                    }
                    for (k, slot) in table.iter_mut().enumerate() {
                        *slot = u16::from_be_bytes([body[i + 2 * k], body[i + 2 * k + 1]]);
                    }
                    i += 128;
                }
                _ => return jpeg_err(format!("bad DQT precision {pq}")),
            }
            if table.iter().any(|&q| q == 0) {
                return jpeg_err("quantization table contains a zero");
            }
            self.quant[tq] = Some(table);
        }
        Ok(())
    }

    fn parse_dht(&mut self, body: &[u8]) -> Result<()> {
        let mut i = 0;
        while i < body.len() {
            if i + 17 > body.len() {
                return jpeg_err("truncated DHT segment");
            }
            let tc = body[i] >> 4;
            let th = (body[i] & 0x0F) as usize;
            if th > 3 || tc > 1 {
                return jpeg_err(format!("bad Huffman table class/id {tc}/{th}"));
            }
            let mut counts = [0u8; 16];
            counts.copy_from_slice(&body[i + 1..i + 17]);
            let total: usize = counts.iter().map(|&c| c as usize).sum();
            if i + 17 + total > body.len() {
                return jpeg_err("truncated DHT segment");
            }
            let table = HuffTable::build(&counts, &body[i + 17..i + 17 + total])?;
            if tc == 0 {
                self.dc_tables[th] = Some(table);
            } else {
                self.ac_tables[th] = Some(table);
            }
            i += 17 + total;
        }
        Ok(())
    }

    fn parse_sof(&mut self, body: &[u8], progressive: bool) -> Result<()> {
        if self.frame.is_some() {
            return jpeg_err("multiple SOF markers");
        }
        if body.len() < 6 {
            return jpeg_err("truncated SOF segment");
        }
        let precision = body[0];
        if precision != 8 {
            return jpeg_err(format!(
                "{precision}-bit JPEG is not supported (8-bit only)"
            ));
        }
        let height = u16::from_be_bytes([body[1], body[2]]) as usize;
        let width = u16::from_be_bytes([body[3], body[4]]) as usize;
        let ncomp = body[5] as usize;
        if width == 0 {
            return jpeg_err("zero image width");
        }
        if height == 0 {
            return jpeg_err("height 0 (DNL) JPEG is not supported");
        }
        if width.checked_mul(height).map_or(true, |n| n > MAX_PIXELS) {
            return jpeg_err(format!(
                "image {width}x{height} too large (limit {MAX_PIXELS} pixels)"
            ));
        }
        if ncomp != 1 && ncomp != 3 {
            return jpeg_err(format!(
                "{ncomp}-component JPEG is not supported (grayscale or 3-component colour only; CMYK/YCCK not supported)"
            ));
        }
        if body.len() != 6 + 3 * ncomp {
            return jpeg_err("bad SOF segment length");
        }
        let mut components = Vec::with_capacity(ncomp);
        let (mut h_max, mut v_max) = (1usize, 1usize);
        let mut sampling_sum = 0usize;
        for c in 0..ncomp {
            let id = body[6 + 3 * c];
            let h = (body[7 + 3 * c] >> 4) as usize;
            let v = (body[7 + 3 * c] & 0x0F) as usize;
            let quant_id = body[8 + 3 * c] as usize;
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
                return jpeg_err(format!("bad sampling factor {h}x{v}"));
            }
            if quant_id > 3 {
                return jpeg_err(format!("quantization table id {quant_id} out of range"));
            }
            if components.iter().any(|p: &Component| p.id == id) {
                return jpeg_err(format!("duplicate component id {id}"));
            }
            h_max = h_max.max(h);
            v_max = v_max.max(v);
            sampling_sum += h * v;
            components.push(Component {
                id,
                h,
                v,
                quant_id,
                pw: 0,
                ph: 0,
                plane: Vec::new(),
                plane_w: 0,
                scanned: false,
                dc_pred: 0,
                coeffs: Vec::new(),
                blocks_x: 0,
                blocks_y: 0,
                dc_next_ah: -1,
                ac_next_ah: [-1; 64],
            });
        }
        // The JPEG spec caps sum(Hi*Vi) at 10. Without it, three
        // 4x4-sampled components at the pixel cap would allocate
        // ~768 MiB of progressive coefficient grids from a tiny file.
        if sampling_sum > 10 {
            return jpeg_err(format!(
                "sampling factors sum to {sampling_sum} (JPEG limit is 10)"
            ));
        }
        for comp in &mut components {
            comp.pw = (width * comp.h).div_ceil(h_max);
            comp.ph = (height * comp.v).div_ceil(v_max);
            if progressive {
                comp.blocks_x = width.div_ceil(8 * h_max) * comp.h;
                comp.blocks_y = height.div_ceil(8 * v_max) * comp.v;
                comp.coeffs = vec![[0i32; 64]; comp.blocks_x * comp.blocks_y];
            }
        }
        self.frame = Some(Frame {
            width,
            height,
            h_max,
            v_max,
            progressive,
            components,
        });
        Ok(())
    }

    /// Decode one SOS scan. Returns where marker parsing should resume.
    fn decode_scan(
        &mut self,
        bytes: &[u8],
        entropy_start: usize,
        header: &[u8],
    ) -> Result<(usize, Option<u8>)> {
        match self.frame.as_ref() {
            Some(f) if f.progressive => {
                return self.decode_scan_progressive(bytes, entropy_start, header);
            }
            Some(_) => {}
            None => return jpeg_err("SOS marker before SOF"),
        }
        let frame = self.frame.as_mut().unwrap();
        if header.is_empty() {
            return jpeg_err("truncated SOS segment");
        }
        let ns = header[0] as usize;
        if ns == 0 || ns > frame.components.len() || header.len() != 1 + 2 * ns + 3 {
            return jpeg_err("bad SOS segment");
        }
        let (ss, se, ahal) = (header[1 + 2 * ns], header[2 + 2 * ns], header[3 + 2 * ns]);
        if ss != 0 || se != 63 || ahal != 0 {
            return jpeg_err(
                "progressive scan parameters (Ss/Se/Ah/Al) in a \
                 sequential JPEG frame",
            );
        }
        // Resolve scan components: (frame index, dc table, ac table).
        let mut scan: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
        for s in 0..ns {
            let id = header[1 + 2 * s];
            let td = (header[2 + 2 * s] >> 4) as usize;
            let ta = (header[2 + 2 * s] & 0x0F) as usize;
            if td > 3 || ta > 3 {
                return jpeg_err("Huffman table id out of range in SOS");
            }
            let idx = frame
                .components
                .iter()
                .position(|c| c.id == id)
                .ok_or_else(|| {
                    Error::ShapeMismatch(format!("JPEG: SOS component id {id} not in frame"))
                })?;
            if frame.components[idx].scanned {
                return jpeg_err(format!("component id {id} scanned twice"));
            }
            if scan.iter().any(|&(i, _, _)| i == idx) {
                return jpeg_err(format!("component id {id} twice in one scan"));
            }
            if self.dc_tables[td].is_none() || self.ac_tables[ta].is_none() {
                return jpeg_err("SOS references an undefined Huffman table");
            }
            if self.quant[frame.components[idx].quant_id].is_none() {
                return jpeg_err("component references an undefined quantization table");
            }
            scan.push((idx, td, ta));
        }

        // MCU geometry. Interleaved scans step by the largest sampling
        // factors; a single-component scan is plain block raster order.
        let interleaved = ns > 1;
        let (mcus_x, mcus_y) = if interleaved {
            (
                frame.width.div_ceil(8 * frame.h_max),
                frame.height.div_ceil(8 * frame.v_max),
            )
        } else {
            let c = &frame.components[scan[0].0];
            (c.pw.div_ceil(8), c.ph.div_ceil(8))
        };
        // Allocate planes sized to the block grid this scan will fill.
        for &(idx, _, _) in &scan {
            let comp = &mut frame.components[idx];
            let (bh, bv) = if interleaved {
                (comp.h, comp.v)
            } else {
                (1, 1)
            };
            comp.plane_w = mcus_x * bh * 8;
            comp.plane = vec![0u8; comp.plane_w * mcus_y * bv * 8];
            comp.dc_pred = 0;
        }

        // Snapshot sampling factors so the frame borrow can end before
        // the decode loop (decode_block needs &mut self).
        let comp_hv: Vec<(usize, usize)> = frame.components.iter().map(|c| (c.h, c.v)).collect();
        let basis = idct_basis();
        let mut reader = BitReader::new(bytes, entropy_start);
        let total_mcus = mcus_x * mcus_y;
        let mut rst_expected = 0u8;
        for mcu in 0..total_mcus {
            if self.restart_interval > 0 && mcu > 0 && mcu % self.restart_interval == 0 {
                reader.expect_restart(rst_expected)?;
                rst_expected = (rst_expected + 1) % 8;
                let frame = self.frame.as_mut().unwrap();
                for &(idx, _, _) in &scan {
                    frame.components[idx].dc_pred = 0;
                }
            }
            let (mx, my) = (mcu % mcus_x, mcu / mcus_x);
            for &(idx, td, ta) in &scan {
                let (bh, bv) = if interleaved { comp_hv[idx] } else { (1, 1) };
                for by in 0..bv {
                    for bx in 0..bh {
                        let block = self.decode_block(&mut reader, idx, td, ta)?;
                        let comp = &mut self.frame.as_mut().unwrap().components[idx];
                        let ox = (mx * bh + bx) * 8;
                        let oy = (my * bv + by) * 8;
                        idct_to_plane(&block, &basis, &mut comp.plane, comp.plane_w, ox, oy);
                    }
                }
            }
        }
        let frame = self.frame.as_mut().unwrap();
        for &(idx, _, _) in &scan {
            frame.components[idx].scanned = true;
        }
        // Resume marker parsing after the entropy data. Prefetched bits
        // may already include the terminating marker; if not, the outer
        // loop scans forward from `pos` (skipping the final padding byte
        // and any stuffed bytes it may contain).
        Ok((reader.pos, reader.marker))
    }

    /// Huffman-decode + dequantize one 8x8 block (row-major coefficients).
    fn decode_block(
        &mut self,
        reader: &mut BitReader,
        comp_idx: usize,
        td: usize,
        ta: usize,
    ) -> Result<[f32; 64]> {
        let quant = self.quant[self.frame.as_ref().unwrap().components[comp_idx].quant_id].unwrap();
        let mut block = [0f32; 64];
        let dc_table = self.dc_tables[td].as_ref().unwrap();
        let cat = reader.decode(dc_table)? as u32;
        if cat > 15 {
            return jpeg_err(format!("bad DC category {cat}"));
        }
        let diff = reader.receive_extend(cat)?;
        let frame = self.frame.as_mut().unwrap();
        // Checked like the progressive path: many blocks of maximum
        // DC diff would otherwise overflow i32 (panic in debug).
        frame.components[comp_idx].dc_pred =
            frame.components[comp_idx]
                .dc_pred
                .checked_add(diff)
                .ok_or_else(|| Error::ShapeMismatch("JPEG: DC coefficient out of range".into()))?;
        let dc = frame.components[comp_idx].dc_pred;
        block[0] = dc as f32 * quant[0] as f32;

        let ac_table = self.ac_tables[ta].as_ref().unwrap();
        let mut k = 1usize;
        while k < 64 {
            let rs = reader.decode(ac_table)?;
            let (run, size) = ((rs >> 4) as usize, (rs & 0x0F) as u32);
            if size == 0 {
                if run == 15 {
                    k += 16; // ZRL
                    if k > 64 {
                        return jpeg_err("AC run past end of block");
                    }
                    continue;
                }
                break; // EOB
            }
            if size > 15 {
                return jpeg_err(format!("bad AC coefficient size {size}"));
            }
            k += run;
            if k >= 64 {
                return jpeg_err("AC run past end of block");
            }
            let value = reader.receive_extend(size)?;
            block[ZIGZAG[k]] = value as f32 * quant[k] as f32;
            k += 1;
        }
        Ok(block)
    }

    // ------------------------------------------ progressive (SOF2) scans

    /// Decode one progressive scan: DC first/refinement (interleaved
    /// or single-component) or AC first/refinement (single-component,
    /// spectral band `Ss..=Se`, successive approximation `Ah`/`Al`).
    /// Coefficients accumulate in each component's `coeffs` grid; the
    /// IDCT runs in `finish`. Follows ITU T.81 Annex F.
    fn decode_scan_progressive(
        &mut self,
        bytes: &[u8],
        entropy_start: usize,
        header: &[u8],
    ) -> Result<(usize, Option<u8>)> {
        if header.is_empty() {
            return jpeg_err("truncated SOS segment");
        }
        let ns = header[0] as usize;
        let frame = self.frame.as_ref().unwrap();
        if ns == 0 || ns > frame.components.len() || header.len() != 1 + 2 * ns + 3 {
            return jpeg_err("bad SOS segment");
        }
        let (ss, se) = (header[1 + 2 * ns] as usize, header[2 + 2 * ns] as usize);
        let (ah, al) = (header[3 + 2 * ns] >> 4, header[3 + 2 * ns] & 0x0F);
        if ah > 13 || al > 13 {
            return jpeg_err(format!(
                "bad successive-approximation bits Ah={ah} Al={al} (max 13)"
            ));
        }
        if ah > 0 && al != ah - 1 {
            return jpeg_err(format!(
                "bad successive-approximation bits Ah={ah} Al={al} (refinement needs Al = Ah-1)"
            ));
        }
        if ss == 0 && se != 0 {
            return jpeg_err("progressive DC scan must have Ss=Se=0");
        }
        if ss > 0 && (ns != 1 || se < ss || se > 63) {
            return jpeg_err(format!(
                "bad progressive AC scan (components {ns}, band Ss={ss} Se={se}; AC scans are single-component with 1<=Ss<=Se<=63)"
            ));
        }
        // Resolve scan components: (frame index, dc table, ac table).
        let mut scan: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
        for s in 0..ns {
            let id = header[1 + 2 * s];
            let td = (header[2 + 2 * s] >> 4) as usize;
            let ta = (header[2 + 2 * s] & 0x0F) as usize;
            if td > 3 || ta > 3 {
                return jpeg_err("Huffman table id out of range in SOS");
            }
            let idx = frame
                .components
                .iter()
                .position(|c| c.id == id)
                .ok_or_else(|| {
                    Error::ShapeMismatch(format!("JPEG: SOS component id {id} not in frame"))
                })?;
            if scan.iter().any(|&(i, _, _)| i == idx) {
                return jpeg_err(format!("component id {id} twice in one scan"));
            }
            // Only the table this scan type uses must be defined; the
            // other nibble is padding in progressive scans.
            if ss == 0 && self.dc_tables[td].is_none() {
                return jpeg_err("SOS references an undefined DC Huffman table");
            }
            if ss > 0 && self.ac_tables[ta].is_none() {
                return jpeg_err("SOS references an undefined AC Huffman table");
            }
            if self.quant[frame.components[idx].quant_id].is_none() {
                return jpeg_err("component references an undefined quantization table");
            }
            scan.push((idx, td, ta));
        }

        // Successive-approximation state transitions: an initial scan
        // (Ah=0) may cover each coefficient once; a refinement scan
        // must continue exactly where the previous scan left off.
        {
            let frame = self.frame.as_mut().unwrap();
            for &(idx, _, _) in &scan {
                let comp = &mut frame.components[idx];
                if ss == 0 {
                    if ah == 0 {
                        if comp.dc_next_ah != -1 {
                            return jpeg_err("duplicate progressive DC initial scan");
                        }
                    } else if comp.dc_next_ah != ah as i16 {
                        return jpeg_err(
                            "progressive DC refinement scan out of order (no matching initial scan)",
                        );
                    }
                    comp.dc_next_ah = al as i16;
                    if ah == 0 {
                        comp.dc_pred = 0;
                    }
                } else {
                    for k in ss..=se {
                        if ah == 0 {
                            if comp.ac_next_ah[k] != -1 {
                                return jpeg_err(
                                    "duplicate progressive AC initial scan for a coefficient band",
                                );
                            }
                        } else if comp.ac_next_ah[k] != ah as i16 {
                            return jpeg_err(
                                "progressive AC refinement scan out of order (no matching initial scan)",
                            );
                        }
                        comp.ac_next_ah[k] = al as i16;
                    }
                }
            }
        }

        // MCU geometry: interleaved (DC only) steps by the largest
        // sampling factors; a single-component scan is block raster
        // order over that component's own block grid.
        let interleaved = ns > 1;
        let frame = self.frame.as_ref().unwrap();
        let (mcus_x, mcus_y) = if interleaved {
            (
                frame.width.div_ceil(8 * frame.h_max),
                frame.height.div_ceil(8 * frame.v_max),
            )
        } else {
            let c = &frame.components[scan[0].0];
            (c.pw.div_ceil(8), c.ph.div_ceil(8))
        };
        let comp_hv: Vec<(usize, usize)> = frame.components.iter().map(|c| (c.h, c.v)).collect();

        let mut reader = BitReader::new(bytes, entropy_start);
        let mut eobrun: usize = 0;
        let mut rst_expected = 0u8;
        for mcu in 0..mcus_x * mcus_y {
            if self.restart_interval > 0 && mcu > 0 && mcu % self.restart_interval == 0 {
                reader.expect_restart(rst_expected)?;
                rst_expected = (rst_expected + 1) % 8;
                eobrun = 0;
                let frame = self.frame.as_mut().unwrap();
                for &(idx, _, _) in &scan {
                    frame.components[idx].dc_pred = 0;
                }
            }
            let (mx, my) = (mcu % mcus_x, mcu / mcus_x);
            for &(idx, td, ta) in &scan {
                let (bh, bv) = if interleaved { comp_hv[idx] } else { (1, 1) };
                for by in 0..bv {
                    for bx in 0..bh {
                        let (block_x, block_y) = (mx * bh + bx, my * bv + by);
                        self.decode_block_progressive(
                            &mut reader,
                            idx,
                            block_x,
                            block_y,
                            td,
                            ta,
                            ss,
                            se,
                            ah,
                            al,
                            &mut eobrun,
                        )?;
                    }
                }
            }
        }
        Ok((reader.pos, reader.marker))
    }

    fn coeff_block(&mut self, comp_idx: usize, block_x: usize, block_y: usize) -> &mut [i32; 64] {
        let comp = &mut self.frame.as_mut().unwrap().components[comp_idx];
        let i = block_y * comp.blocks_x + block_x;
        &mut comp.coeffs[i]
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block_progressive(
        &mut self,
        reader: &mut BitReader,
        comp_idx: usize,
        block_x: usize,
        block_y: usize,
        td: usize,
        ta: usize,
        ss: usize,
        se: usize,
        ah: u8,
        al: u8,
        eobrun: &mut usize,
    ) -> Result<()> {
        if ss == 0 {
            // DC scan.
            if ah == 0 {
                let cat = reader.decode(self.dc_tables[td].as_ref().unwrap())? as u32;
                if cat > 15 {
                    return jpeg_err(format!("bad DC category {cat}"));
                }
                let diff = reader.receive_extend(cat)?;
                let comp = &mut self.frame.as_mut().unwrap().components[comp_idx];
                comp.dc_pred = comp.dc_pred.checked_add(diff).ok_or_else(|| {
                    Error::ShapeMismatch("JPEG: DC coefficient out of range".into())
                })?;
                let value = comp.dc_pred.checked_mul(1i32 << al).ok_or_else(|| {
                    Error::ShapeMismatch("JPEG: DC coefficient out of range".into())
                })?;
                let i = block_y * comp.blocks_x + block_x;
                comp.coeffs[i][0] = value;
            } else {
                // DC refinement: one bit, set into the coefficient
                // (bitwise OR is correct for negative values too:
                // the initial scan stored the value shifted left).
                let bit = reader.get_bits(1)?;
                if bit == 1 {
                    self.coeff_block(comp_idx, block_x, block_y)[0] |= 1i32 << al;
                }
            }
            return Ok(());
        }
        if ah == 0 {
            self.decode_ac_first(reader, comp_idx, block_x, block_y, ta, ss, se, al, eobrun)
        } else {
            self.decode_ac_refine(reader, comp_idx, block_x, block_y, ta, ss, se, al, eobrun)
        }
    }

    /// AC initial scan for one block (T.81 F.10): like a sequential
    /// AC decode restricted to the band `ss..=se`, with decoded
    /// magnitudes shifted left by `Al`, except that EOB is run-length
    /// coded across blocks (`eobrun` carries across blocks; restarts
    /// reset it in the caller).
    #[allow(clippy::too_many_arguments)]
    fn decode_ac_first(
        &mut self,
        reader: &mut BitReader,
        comp_idx: usize,
        block_x: usize,
        block_y: usize,
        ta: usize,
        ss: usize,
        se: usize,
        al: u8,
        eobrun: &mut usize,
    ) -> Result<()> {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let mut k = ss;
        while k <= se {
            let rs = reader.decode(self.ac_tables[ta].as_ref().unwrap())?;
            let (run, size) = ((rs >> 4) as usize, rs & 0x0F);
            if size == 0 {
                if run == 15 {
                    k += 16; // ZRL
                    if k > se + 1 {
                        return jpeg_err("AC run past end of progressive band");
                    }
                    continue;
                }
                // EOB run: 2^run blocks, plus `run` appended bits;
                // this block is the first of the run.
                let mut run_len = 1usize << run;
                if run > 0 {
                    run_len += reader.get_bits(run as u32)? as usize;
                }
                *eobrun = run_len - 1;
                break;
            }
            let value = reader.receive_extend(size as u32)?;
            k += run;
            if k > se {
                return jpeg_err("AC run past end of progressive band");
            }
            self.coeff_block(comp_idx, block_x, block_y)[k] = value
                .checked_mul(1i32 << al)
                .ok_or_else(|| Error::ShapeMismatch("JPEG: AC coefficient out of range".into()))?;
            k += 1;
        }
        Ok(())
    }

    /// AC refinement scan for one block (T.81 F.12). Run lengths count
    /// only still-zero coefficients; already-nonzero coefficients in
    /// the band each consume a correction bit, emitted after the
    /// RS/sign (or EOB/ZRL) code that terminates the run they were
    /// skipped over. Newly nonzero coefficients become `+/- 2^Al`.
    #[allow(clippy::too_many_arguments)]
    fn decode_ac_refine(
        &mut self,
        reader: &mut BitReader,
        comp_idx: usize,
        block_x: usize,
        block_y: usize,
        ta: usize,
        ss: usize,
        se: usize,
        al: u8,
        eobrun: &mut usize,
    ) -> Result<()> {
        let p1 = 1i32 << al;
        // Correction bit for one already-nonzero coefficient.
        fn refine(coeff: &mut i32, bit: u32, p1: i32) {
            if bit == 1 && *coeff & p1 == 0 {
                *coeff += if *coeff > 0 { p1 } else { -p1 };
            }
        }
        if *eobrun > 0 {
            let block = self.coeff_block(comp_idx, block_x, block_y);
            for coeff in &mut block[ss..=se] {
                if *coeff != 0 {
                    let bit = reader.get_bits(1)?;
                    refine(coeff, bit, p1);
                }
            }
            *eobrun -= 1;
            return Ok(());
        }
        let mut k = ss;
        while k <= se {
            let rs = reader.decode(self.ac_tables[ta].as_ref().unwrap())?;
            let (run, size) = ((rs >> 4) as usize, rs & 0x0F);
            if size == 0 && run < 15 {
                // EOB run; correction bits for the remaining nonzero
                // coefficients of this block follow the EOB code.
                let mut run_len = 1usize << run;
                if run > 0 {
                    run_len += reader.get_bits(run as u32)? as usize;
                }
                let block = self.coeff_block(comp_idx, block_x, block_y);
                for coeff in &mut block[k..=se] {
                    if *coeff != 0 {
                        let bit = reader.get_bits(1)?;
                        refine(coeff, bit, p1);
                    }
                }
                *eobrun = run_len - 1;
                break;
            }
            if size > 1 {
                return jpeg_err(format!(
                    "bad AC coefficient size {size} in progressive refinement scan (must be 0 or 1)"
                ));
            }
            // ZRL (size 0, run 15): skip 16 zero coefficients.
            // Otherwise: skip `run` zero coefficients, then place a
            // newly nonzero coefficient at the next zero position.
            // The sign bit comes right after the RS code, before the
            // correction bits of skipped nonzero coefficients.
            let new_value = if size == 1 {
                if reader.get_bits(1)? == 1 {
                    p1
                } else {
                    -p1
                }
            } else {
                0
            };
            let mut zeros_left = if size == 0 { 16 } else { run };
            let block = self.coeff_block(comp_idx, block_x, block_y);
            loop {
                if k > se {
                    return jpeg_err("AC run past end of progressive band");
                }
                if block[k] != 0 {
                    let bit = reader.get_bits(1)?;
                    let coeff = &mut block[k];
                    refine(coeff, bit, p1);
                    k += 1;
                    continue;
                }
                if zeros_left == 0 {
                    // Placement position (new coefficient only; ZRL
                    // breaks below as soon as its 16th zero is used).
                    block[k] = new_value;
                    k += 1;
                    break;
                }
                zeros_left -= 1;
                k += 1;
                if size == 0 && zeros_left == 0 {
                    break; // ZRL complete; later nonzero correction
                           // bits belong to the next RS code.
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<GrayImage> {
        let mut frame = match self.frame.take() {
            Some(f) => f,
            None => return jpeg_err("no SOF marker (no image frame)"),
        };
        if frame.progressive {
            if frame.components.iter().any(|c| c.dc_next_ah < 0) {
                return jpeg_err("truncated progressive JPEG: not all components have a DC scan");
            }
            // Dequantize + IDCT the accumulated coefficients into
            // sample planes, then share the grayscale conversion.
            let basis = idct_basis();
            for comp in &mut frame.components {
                let quant = match self.quant[comp.quant_id] {
                    Some(q) => q,
                    None => {
                        return jpeg_err("component references an undefined quantization table")
                    }
                };
                comp.plane_w = comp.blocks_x * 8;
                comp.plane = vec![0u8; comp.plane_w * comp.blocks_y * 8];
                for by in 0..comp.blocks_y {
                    for bx in 0..comp.blocks_x {
                        let coeffs = comp.coeffs[by * comp.blocks_x + bx];
                        let mut block = [0f32; 64];
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            block[ZIGZAG[k]] = coeff as f32 * quant[k] as f32;
                        }
                        idct_to_plane(
                            &block,
                            &basis,
                            &mut comp.plane,
                            comp.plane_w,
                            bx * 8,
                            by * 8,
                        );
                    }
                }
            }
        } else if frame.components.iter().any(|c| !c.scanned) {
            return jpeg_err("truncated file: not all components were scanned");
        }
        let (w, h) = (frame.width, frame.height);
        let sample = |comp: &Component, x: usize, y: usize| -> f32 {
            let sx = (x * comp.h / frame.h_max).min(comp.pw - 1);
            let sy = (y * comp.v / frame.v_max).min(comp.ph - 1);
            comp.plane[sy * comp.plane_w + sx] as f32
        };
        let mut pixels = vec![0.0f32; w * h];
        if frame.components.len() == 1 {
            let comp = &frame.components[0];
            for y in 0..h {
                for x in 0..w {
                    pixels[y * w + x] = sample(comp, x, y) / 255.0;
                }
            }
        } else {
            let ids: Vec<u8> = frame.components.iter().map(|c| c.id).collect();
            let rgb = ids == [b'R', b'G', b'B'] || self.adobe_transform == Some(0);
            for y in 0..h {
                for x in 0..w {
                    let a = sample(&frame.components[0], x, y);
                    let b = sample(&frame.components[1], x, y);
                    let c = sample(&frame.components[2], x, y);
                    let (r, g, bl) = if rgb {
                        (a, b, c)
                    } else {
                        // JFIF YCbCr -> RGB.
                        let cb = b - 128.0;
                        let cr = c - 128.0;
                        (
                            a + 1.402 * cr,
                            a - 0.344_136 * cb - 0.714_136 * cr,
                            a + 1.772 * cb,
                        )
                    };
                    let gray = 0.299 * r.clamp(0.0, 255.0)
                        + 0.587 * g.clamp(0.0, 255.0)
                        + 0.114 * bl.clamp(0.0, 255.0);
                    pixels[y * w + x] = (gray / 255.0).clamp(0.0, 1.0);
                }
            }
        }
        Ok(apply_exif_orientation(
            GrayImage::new(w, h, pixels)?,
            self.orientation,
        ))
    }
}

// ------------------------------------------------------------------ IDCT

/// `basis[x][u] = (C_u / 2) * cos((2x+1) * u * pi / 16)`, `C_0 = 1/sqrt(2)`.
fn idct_basis() -> [[f32; 8]; 8] {
    let mut basis = [[0f32; 8]; 8];
    for (x, row) in basis.iter_mut().enumerate() {
        for (u, slot) in row.iter_mut().enumerate() {
            let cu = if u == 0 {
                std::f32::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            *slot = 0.5 * cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    basis
}

/// Inverse DCT of one dequantized block, +128 level shift, clamped to
/// bytes, written into `plane` at block offset `(ox, oy)`.
fn idct_to_plane(
    block: &[f32; 64],
    basis: &[[f32; 8]; 8],
    plane: &mut [u8],
    plane_w: usize,
    ox: usize,
    oy: usize,
) {
    let nonzero: Vec<(usize, usize, f32)> = (0..64)
        .filter(|&i| block[i] != 0.0)
        .map(|i| (i % 8, i / 8, block[i])) // (u, v, coeff)
        .collect();
    let mut out = [0f32; 64];
    if nonzero.len() <= 8 {
        // Sparse: sum the basis outer products of the few coefficients.
        for &(u, v, coeff) in &nonzero {
            for y in 0..8 {
                let row = coeff * basis[y][v];
                for x in 0..8 {
                    out[y * 8 + x] += row * basis[x][u];
                }
            }
        }
    } else {
        // Separable: rows (over u) then columns (over v).
        let mut tmp = [0f32; 64];
        for v in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0f32;
                for u in 0..8 {
                    sum += block[v * 8 + u] * basis[x][u];
                }
                tmp[v * 8 + x] = sum;
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0f32;
                for v in 0..8 {
                    sum += tmp[v * 8 + x] * basis[y][v];
                }
                out[y * 8 + x] = sum;
            }
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let v = (out[y * 8 + x] + 128.0).round().clamp(0.0, 255.0);
            plane[(oy + y) * plane_w + ox + x] = v as u8;
        }
    }
}
