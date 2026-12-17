//! Baseline JPEG decoder (own, std-only) — images to grayscale for the CNN.
//!
//! Supported: sequential Huffman JPEG (SOF0 baseline, SOF1 extended
//! sequential), 8-bit samples, 1 component (grayscale) or 3 components
//! (YCbCr, or RGB when the component ids are `R`/`G`/`B` or an Adobe
//! APP14 segment says transform 0); chroma subsampling via per-component
//! sampling factors (4:4:4, 4:2:2, 4:2:0, 4:1:1 and any other H/V in
//! 1..=4), standard or custom (optimized) Huffman tables, 8- or 16-bit
//! quantization tables, restart intervals (DRI/RSTn), and interleaved or
//! single-component scans. APPn/COM segments are skipped.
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
//! wrong: progressive JPEG (SOF2), lossless (SOF3), arithmetic coding
//! (SOF9-SOF11/SOF13-SOF15, DAC), 12-bit (or any non-8-bit) samples,
//! 4-component CMYK/YCCK, height 0 (DNL), and hierarchical frames.
//! EXIF orientation is ignored (pixels are returned as stored), as are
//! embedded colour profiles. A scan that ends exactly at a complete MCU
//! boundary without EOI is accepted. Corrupt or truncated input returns
//! an error — this module never panics on bad input.

use crate::error::{Error, Result};
use crate::image::GrayImage;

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

/// Decode a baseline JPEG to grayscale, pixels normalized to `0.0..=1.0`.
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
    scanned: bool,
    dc_pred: i32,
}

struct Frame {
    width: usize,
    height: usize,
    h_max: usize,
    v_max: usize,
    components: Vec<Component>,
}

struct Decoder {
    quant: [Option<[u16; 64]>; 4],
    dc_tables: [Option<HuffTable>; 4],
    ac_tables: [Option<HuffTable>; 4],
    frame: Option<Frame>,
    restart_interval: usize,
    adobe_transform: Option<u8>,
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
                    self.parse_sof(body)?;
                }
                0xC2 => {
                    return jpeg_err(
                        "progressive JPEG (SOF2) is not supported; \
                         re-save as baseline JPEG or convert to PNG",
                    )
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

    fn parse_sof(&mut self, body: &[u8]) -> Result<()> {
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
            });
        }
        for comp in &mut components {
            comp.pw = (width * comp.h).div_ceil(h_max);
            comp.ph = (height * comp.v).div_ceil(v_max);
        }
        self.frame = Some(Frame {
            width,
            height,
            h_max,
            v_max,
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
        let frame = match self.frame.as_mut() {
            Some(f) => f,
            None => return jpeg_err("SOS marker before SOF"),
        };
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
                "spectral-selection / successive-approximation scan \
                 (progressive JPEG) is not supported",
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
        frame.components[comp_idx].dc_pred += diff;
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

    fn finish(&mut self) -> Result<GrayImage> {
        let frame = match self.frame.take() {
            Some(f) => f,
            None => return jpeg_err("no SOF marker (no image frame)"),
        };
        if frame.components.iter().any(|c| !c.scanned) {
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
        GrayImage::new(w, h, pixels)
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
