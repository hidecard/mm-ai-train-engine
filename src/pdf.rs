//! PDF text extraction for simple, text-based PDFs — std only, no crates.
//!
//! [`extract_text`] scans the file for `stream`/`endstream` objects,
//! decompresses `FlateDecode` streams with [`crate::inflate::unzlib`]
//! (uncompressed streams are read as-is), and interprets the text-showing
//! operators of each content stream:
//!
//! - `Tj`, `TJ` (a large negative spacing number in the array becomes a
//!   space), `'` and `"` show text;
//! - `Td`, `TD`, `T*`, `Tm` and `ET` start a new line;
//! - literal strings `(...)` with the escapes `\( \) \\ \n \r \t \b \f`,
//!   octal `\101` and backslash-newline continuation, and hex strings
//!   `<486578>` are decoded.
//!
//! Text bytes are decoded as UTF-8 when they are valid UTF-8 (so a UTF-8
//! Myanmar string round-trips), as UTF-16BE when they carry a `FE FF`
//! byte-order mark or are clearly zero-padded ASCII, and otherwise as
//! Latin-1 with the usual WinAnsi mapping for bytes `0x80..=0x9F`.
//!
//! ## Honest limits
//!
//! This is a training-data extractor, not a full PDF renderer:
//!
//! - **No OCR.** Scanned/image-only PDFs contain no text operators and
//!   produce a descriptive error, not empty text.
//! - **No ToUnicode CMap / custom font encodings.** Fonts that map glyph
//!   codes through a CMap (common for subsetted embedded fonts) can yield
//!   garbled or missing text; the bytes are decoded as described above.
//! - **No object streams or xref streams** (`/Type /ObjStm`, `/Type
//!   /XRef`): content hidden inside them is not read. Most generators
//!   still keep page content streams as plain objects, which are read.
//! - **No decryption.** A file whose trailer/catalog references
//!   `/Encrypt` is rejected with a clear error.
//! - Filters other than `FlateDecode` (e.g. `DCTDecode` images,
//!   `ASCII85Decode`) are skipped, as are image/metadata/font streams.
//! - Layout is approximate: line breaks come from positioning operators,
//!   reading order is stream order, and multi-column pages are not
//!   reordered.

use crate::error::{Error, Result};
use crate::inflate;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(format!("pdf: {}", msg.into())))
}

/// Extract the text of a PDF held in memory. See the module docs for what
/// is and is not supported; a PDF with no extractable text is an error
/// describing the likely reason, never an empty string.
pub fn extract_text(bytes: &[u8]) -> Result<String> {
    // The header may be preceded by a little junk in real-world files;
    // the spec's own readers search the first 1024 bytes.
    let head = &bytes[..bytes.len().min(1024)];
    if find(head, b"%PDF-").is_none() {
        return err("not a PDF file (no %PDF- header in the first 1024 bytes)");
    }
    if find(bytes, b"/Encrypt").is_some() {
        return err(
            "encrypted PDF (/Encrypt present): decryption is not supported; \
             remove the password/encryption first",
        );
    }

    let mut pages: Vec<String> = Vec::new();
    let mut streams_seen = 0usize;
    let mut decode_failures = 0usize;
    // Cumulative cap across streams: inflate caps each stream, but
    // many streams in one file must not expand without bound.
    const MAX_TOTAL_STREAM_BYTES: usize = 64 * 1024 * 1024;
    let mut total_stream_bytes = 0usize;
    let mut total_text_bytes = 0usize;

    for stream in find_streams(bytes) {
        streams_seen += 1;
        if stream.skip {
            continue;
        }
        let data = match stream.filter {
            Filter::None => stream.data.to_vec(),
            Filter::Flate => match inflate::unzlib(stream.data) {
                Ok(data) => data,
                // A few producers write raw DEFLATE without the zlib
                // wrapper; accept that too before giving up.
                Err(_) => match inflate::inflate(stream.data) {
                    Ok(data) => data,
                    Err(_) => {
                        decode_failures += 1;
                        continue;
                    }
                },
            },
            Filter::Other => continue,
        };
        total_stream_bytes += data.len();
        if total_stream_bytes > MAX_TOTAL_STREAM_BYTES {
            return err(format!(
                "content streams expand past the {} MiB safety cap",
                MAX_TOTAL_STREAM_BYTES / (1024 * 1024)
            ));
        }
        // Content streams show text inside BT..ET. Requiring a text
        // operator keeps binary font/image data that slipped past the
        // dictionary checks from producing garbage.
        if !looks_like_content(&data) {
            continue;
        }
        let text = extract_from_content(&data);
        total_text_bytes += text.len();
        if total_text_bytes > MAX_TOTAL_STREAM_BYTES {
            return err(format!(
                "extracted text exceeds the {} MiB safety cap",
                MAX_TOTAL_STREAM_BYTES / (1024 * 1024)
            ));
        }
        if !text.trim().is_empty() {
            pages.push(text);
        }
    }

    let text = normalize(&pages.join("\n"));
    if text.is_empty() {
        let mut msg = String::from(
            "no extractable text found: this is likely a scanned/image-only PDF \
             (no OCR is performed), or its text uses an unsupported font \
             encoding/ToUnicode CMap, or its content lives in object/xref streams",
        );
        if streams_seen == 0 {
            msg.push_str("; the file contains no stream objects at all");
        }
        if decode_failures > 0 {
            msg.push_str(&format!(
                "; {decode_failures} FlateDecode stream(s) failed to decompress"
            ));
        }
        return err(msg);
    }
    Ok(text)
}

/// Read a PDF file and extract its text; see [`extract_text`].
pub fn extract_text_from_file(path: impl AsRef<std::path::Path>) -> Result<String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|e| Error::ShapeMismatch(format!("pdf: cannot read {}: {e}", path.display())))?;
    extract_text(&bytes).map_err(|e| Error::ShapeMismatch(format!("{}: {e}", path.display())))
}

// ---------------------------------------------------------------------------
// Stream scanning
// ---------------------------------------------------------------------------

#[derive(PartialEq)]
enum Filter {
    None,
    Flate,
    Other,
}

struct Stream<'a> {
    data: &'a [u8],
    filter: Filter,
    /// Image/metadata/font/object/xref stream: not page content.
    skip: bool,
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Find every `stream`…`endstream` object. The dictionary just before the
/// `stream` keyword decides the filter and whether it is page content at
/// all. `/Length`, when present and sane, slices the data exactly (binary
/// stream data may itself contain the bytes `endstream`); otherwise the
/// data runs to the next `endstream` minus its trailing end-of-line.
fn find_streams(bytes: &[u8]) -> Vec<Stream<'_>> {
    let mut streams = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = find(&bytes[search_from..], b"stream") {
        let kw = search_from + rel;
        // Not the "stream" inside "endstream", and the keyword must be
        // followed by CRLF or LF (a lone CR is tolerated).
        if kw >= 3 && &bytes[kw - 3..kw] == b"end" {
            search_from = kw + 6;
            continue;
        }
        let after = kw + 6;
        let data_start = if bytes[after..].starts_with(b"\r\n") {
            after + 2
        } else if bytes.get(after) == Some(&b'\n') || bytes.get(after) == Some(&b'\r') {
            after + 1
        } else {
            search_from = after;
            continue;
        };

        // Dictionary window: back to the previous object/stream end,
        // capped so a huge file does not make this quadratic in practice.
        let dict_start = {
            let floor = kw.saturating_sub(8192);
            let window = &bytes[floor..kw];
            let boundary = [b"endobj".as_slice(), b"endstream".as_slice()]
                .iter()
                .filter_map(|marker| rfind(window, marker).map(|p| p + marker.len()))
                .max()
                .unwrap_or(0);
            floor + boundary
        };
        let dict = &bytes[dict_start..kw];

        let endstream = find(&bytes[data_start..], b"endstream").map(|p| data_start + p);
        let data_end = match (dict_length(dict), endstream) {
            (Some(len), _) if len <= bytes.len() - data_start => data_start + len,
            (_, Some(end)) => {
                // The EOL before endstream is not part of the data.
                let mut end = end;
                if end > data_start && bytes[end - 1] == b'\n' {
                    end -= 1;
                    if end > data_start && bytes[end - 1] == b'\r' {
                        end -= 1;
                    }
                } else if end > data_start && bytes[end - 1] == b'\r' {
                    end -= 1;
                }
                end
            }
            (_, None) => bytes.len(),
        };

        streams.push(Stream {
            data: &bytes[data_start..data_end],
            filter: dict_filter(dict),
            skip: dict_is_not_content(dict),
        });
        search_from = endstream.map(|e| e + 9).unwrap_or(bytes.len());
        if search_from >= bytes.len() {
            break;
        }
    }
    streams
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

/// `/Length 1234` from a stream dictionary (direct integer only; an
/// indirect `/Length 5 0 R` returns `None` and the caller falls back to
/// scanning for `endstream`).
fn dict_length(dict: &[u8]) -> Option<usize> {
    let pos = find(dict, b"/Length")? + "/Length".len();
    let rest = &dict[pos..];
    // "/Length1" (embedded font programs) is a different key.
    if rest.first().is_some_and(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let mut i = 0;
    while i < rest.len() && rest[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    while i < rest.len() && rest[i].is_ascii_digit() {
        i += 1;
    }
    if start == i {
        return None;
    }
    // Indirect reference "5 0 R": the number is an object id, not a length.
    let tail = &rest[i..];
    let mut j = 0;
    while j < tail.len() && tail[j].is_ascii_whitespace() {
        j += 1;
    }
    if j < tail.len() && tail[j].is_ascii_digit() {
        return None;
    }
    std::str::from_utf8(&rest[start..i]).ok()?.parse().ok()
}

fn dict_filter(dict: &[u8]) -> Filter {
    if find(dict, b"/FlateDecode").is_some()
        || find(dict, b"/Fl").is_some_and(|p| {
            // Abbreviated /Fl must not be the start of a longer name.
            match dict.get(p + 3) {
                None => true,
                Some(b) => !b.is_ascii_alphanumeric(),
            }
        })
    {
        Filter::Flate
    } else if find(dict, b"/Filter").is_some() {
        Filter::Other
    } else {
        Filter::None
    }
}

fn dict_is_not_content(dict: &[u8]) -> bool {
    const MARKERS: &[&[u8]] = &[
        b"/Subtype/Image",
        b"/Subtype /Image",
        b"/Type/ObjStm",
        b"/Type /ObjStm",
        b"/Type/XRef",
        b"/Type /XRef",
        b"/Type/Metadata",
        b"/Type /Metadata",
        b"/Length1", // embedded font program
    ];
    MARKERS.iter().any(|marker| find(dict, marker).is_some())
}

fn looks_like_content(data: &[u8]) -> bool {
    find(data, b"BT").is_some()
        && (find(data, b"Tj").is_some()
            || find(data, b"TJ").is_some()
            || find(data, b"'").is_some()
            || find(data, b"\"").is_some())
}

// ---------------------------------------------------------------------------
// Content-stream interpretation
// ---------------------------------------------------------------------------

enum Operand {
    Str(Vec<u8>),
    Num(f64),
    Array(Vec<Operand>),
    Other,
}

/// TJ spacing numbers are in thousandths of a unit of text space and are
/// subtracted from the advance: a large negative number means a wide gap,
/// i.e. a word space. -120 (0.12 em) is a common extractor threshold.
const TJ_SPACE_THRESHOLD: f64 = -120.0;

fn extract_from_content(data: &[u8]) -> String {
    let mut out = String::new();
    let mut stack: Vec<Operand> = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let byte = data[i];
        match byte {
            b'%' => {
                // Comment to end of line.
                while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
                    i += 1;
                }
            }
            b'(' => {
                let (string, next) = parse_literal_string(data, i);
                stack.push(Operand::Str(string));
                i = next;
            }
            b'<' => {
                if data.get(i + 1) == Some(&b'<') {
                    i += 2; // inline-image dictionary start
                } else {
                    let (string, next) = parse_hex_string(data, i);
                    stack.push(Operand::Str(string));
                    i = next;
                }
            }
            b'>' => {
                i += if data.get(i + 1) == Some(&b'>') { 2 } else { 1 };
            }
            b'[' => {
                let (array, next) = parse_array(data, i, 0);
                stack.push(Operand::Array(array));
                i = next;
            }
            b']' => i += 1,
            b'/' => {
                // Name object: consume it as a placeholder operand.
                i += 1;
                while i < data.len() && !is_delimiter(data[i]) {
                    i += 1;
                }
                stack.push(Operand::Other);
            }
            _ if byte.is_ascii_whitespace() => i += 1,
            _ => {
                // A bare word: number, boolean/null, or an operator.
                let start = i;
                while i < data.len() && !is_delimiter(data[i]) {
                    i += 1;
                }
                if start == i {
                    // Stray delimiter (')', '{', '}'): skip it.
                    // Without this the loop never advances.
                    i += 1;
                    continue;
                }
                let word = &data[start..i];
                if let Ok(text) = std::str::from_utf8(word) {
                    if let Ok(number) = text.parse::<f64>() {
                        stack.push(Operand::Num(number));
                        continue;
                    }
                }
                apply_operator(word, &stack, &mut out);
                stack.clear();
            }
        }
    }
    out
}

fn is_delimiter(byte: u8) -> bool {
    byte.is_ascii_whitespace()
        || matches!(
            byte,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

fn apply_operator(op: &[u8], stack: &[Operand], out: &mut String) {
    match op {
        b"Tj" => {
            if let Some(Operand::Str(bytes)) = stack.last() {
                out.push_str(&decode_text_bytes(bytes));
            }
        }
        b"TJ" => {
            if let Some(Operand::Array(items)) = stack.last() {
                for item in items {
                    match item {
                        Operand::Str(bytes) => out.push_str(&decode_text_bytes(bytes)),
                        Operand::Num(spacing)
                            if *spacing <= TJ_SPACE_THRESHOLD
                                && !out.is_empty()
                                && !out.ends_with([' ', '\n']) =>
                        {
                            out.push(' ');
                        }
                        _ => {}
                    }
                }
            }
        }
        // ' and " move to the next line and show the string (" also takes
        // word/character spacing operands before the string).
        b"'" | b"\"" => {
            push_newline(out);
            if let Some(Operand::Str(bytes)) = stack.last() {
                out.push_str(&decode_text_bytes(bytes));
            }
        }
        b"Td" | b"TD" | b"T*" | b"Tm" | b"ET" => push_newline(out),
        _ => {}
    }
}

fn push_newline(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

/// Parse `(...)` starting at `start` (the `(`); returns the decoded bytes
/// and the index just past the closing `)`. Parentheses nest; escapes
/// follow PDF 32000-1 §7.3.4.2. Unterminated strings run to end of data.
fn parse_literal_string(data: &[u8], start: usize) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut depth = 1usize;
    let mut i = start + 1;
    while i < data.len() {
        match data[i] {
            b'\\' => {
                i += 1;
                let Some(&esc) = data.get(i) else { break };
                match esc {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0c),
                    b'(' | b')' | b'\\' => out.push(esc),
                    b'\n' => {} // line continuation
                    b'\r' => {
                        if data.get(i + 1) == Some(&b'\n') {
                            i += 1;
                        }
                    }
                    b'0'..=b'7' => {
                        let mut value = (esc - b'0') as u32;
                        for _ in 0..2 {
                            match data.get(i + 1) {
                                Some(&next @ b'0'..=b'7') => {
                                    value = value * 8 + (next - b'0') as u32;
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                        out.push(value as u8);
                    }
                    other => out.push(other),
                }
                i += 1;
            }
            b'(' => {
                depth += 1;
                out.push(b'(');
                i += 1;
            }
            b')' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return (out, i);
                }
                out.push(b')');
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    (out, i)
}

/// Parse `<...>` starting at `start` (the `<`); whitespace is ignored and
/// an odd final nibble is padded with 0.
fn parse_hex_string(data: &[u8], start: usize) -> (Vec<u8>, usize) {
    let mut nibbles: Vec<u8> = Vec::new();
    let mut i = start + 1;
    while i < data.len() && data[i] != b'>' {
        if let Some(value) = (data[i] as char).to_digit(16) {
            nibbles.push(value as u8);
        }
        i += 1;
    }
    if nibbles.len() % 2 == 1 {
        nibbles.push(0);
    }
    let bytes = nibbles
        .chunks_exact(2)
        .map(|pair| (pair[0] << 4) | pair[1])
        .collect();
    (bytes, (i + 1).min(data.len()))
}

/// Parse `[...]` starting at `start`; collects string/number operands
/// (nested arrays are flattened). Returns the items and the index just
/// past the closing `]`.
fn parse_array(data: &[u8], start: usize, depth: usize) -> (Vec<Operand>, usize) {
    // Depth cap: `[[[[...` must not recurse until the stack
    // overflows. Past the cap, skip to the matching ']' (bracket
    // counting only; the content is malformed anyway) and yield
    // nothing.
    if depth > 64 {
        let mut level = 0usize;
        let mut i = start;
        while i < data.len() {
            match data[i] {
                b'[' => level += 1,
                b']' => {
                    level -= 1;
                    if level == 0 {
                        return (Vec::new(), i + 1);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        return (Vec::new(), i);
    }
    let mut items = Vec::new();
    let mut i = start + 1;
    while i < data.len() {
        match data[i] {
            b']' => return (items, i + 1),
            b'(' => {
                let (string, next) = parse_literal_string(data, i);
                items.push(Operand::Str(string));
                i = next;
            }
            b'<' if data.get(i + 1) != Some(&b'<') => {
                let (string, next) = parse_hex_string(data, i);
                items.push(Operand::Str(string));
                i = next;
            }
            b'[' => {
                let (nested, next) = parse_array(data, i, depth + 1);
                items.extend(nested);
                i = next;
            }
            byte if byte.is_ascii_whitespace() => i += 1,
            _ => {
                let word_start = i;
                while i < data.len() && !is_delimiter(data[i]) {
                    i += 1;
                }
                if word_start == i {
                    i += 1; // stray delimiter such as '/'
                    continue;
                }
                if let Ok(number) =
                    std::str::from_utf8(&data[word_start..i]).map(|t| t.parse::<f64>())
                {
                    if let Ok(number) = number {
                        items.push(Operand::Num(number));
                    }
                }
            }
        }
    }
    (items, i)
}

// ---------------------------------------------------------------------------
// Text byte decoding
// ---------------------------------------------------------------------------

/// Decode shown-text bytes: UTF-16BE with BOM (or zero-padded ASCII),
/// else UTF-8 when valid, else Latin-1 with WinAnsi high-byte mapping.
/// Control characters other than newline/tab are dropped: without a
/// ToUnicode CMap they are unmapped glyph codes (e.g. ligatures), and
/// they only pollute training text.
fn decode_text_bytes(bytes: &[u8]) -> String {
    let decoded = if bytes.starts_with(&[0xfe, 0xff]) {
        decode_utf16be(&bytes[2..])
    } else if bytes.len() >= 4
        && bytes.len() % 2 == 0
        && bytes
            .chunks_exact(2)
            .all(|pair| pair[0] == 0 && (0x20..0x7f).contains(&pair[1]))
    {
        decode_utf16be(bytes)
    } else if let Ok(text) = std::str::from_utf8(bytes) {
        text.to_string()
    } else {
        bytes.iter().map(|&byte| winansi_char(byte)).collect()
    };
    decoded
        .chars()
        .filter_map(|c| match c {
            '\r' => Some('\n'),
            '\n' | '\t' => Some(c),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

fn decode_utf16be(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| ((pair[0] as u16) << 8) | pair[1] as u16)
        .collect();
    String::from_utf16_lossy(&units)
}

/// WinAnsiEncoding for the bytes where it differs from Latin-1
/// (0x80..=0x9F); everything else is the Latin-1 character of that byte.
fn winansi_char(byte: u8) -> char {
    match byte {
        0x80 => '\u{20ac}',
        0x82 => '\u{201a}',
        0x83 => '\u{0192}',
        0x84 => '\u{201e}',
        0x85 => '\u{2026}',
        0x86 => '\u{2020}',
        0x87 => '\u{2021}',
        0x88 => '\u{02c6}',
        0x89 => '\u{2030}',
        0x8a => '\u{0160}',
        0x8b => '\u{2039}',
        0x8c => '\u{0152}',
        0x8e => '\u{017d}',
        0x91 => '\u{2018}',
        0x92 => '\u{2019}',
        0x93 => '\u{201c}',
        0x94 => '\u{201d}',
        0x95 => '\u{2022}',
        0x96 => '\u{2013}',
        0x97 => '\u{2014}',
        0x98 => '\u{02dc}',
        0x99 => '\u{2122}',
        0x9a => '\u{0161}',
        0x9b => '\u{203a}',
        0x9c => '\u{0153}',
        0x9e => '\u{017e}',
        0x9f => '\u{0178}',
        _ => byte as char,
    }
}

/// Trim trailing spaces per line, collapse 3+ newlines to a blank line,
/// and trim the whole result.
fn normalize(text: &str) -> String {
    let mut out = String::new();
    let mut blank_run = 0usize;
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !out.is_empty() {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(line);
        }
    }
    out.trim().to_string()
}
