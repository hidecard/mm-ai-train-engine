//! Loading training data from files: CSV and JSONL.
//!
//! Both parsers are written from scratch on top of std (no csv/serde_json
//! crates), consistent with the rest of the engine.
//!
//! - **CSV**: header row required; you choose feature columns and a label
//!   column (classification) or target columns (regression) by name.
//!   Quoted fields (with embedded commas and `""` escapes) are supported.
//! - **JSONL**: one JSON object per line with numeric records:
//!   `{"features": [..], "label": n}` for classification or
//!   `{"features": [..], "target": [..]}` (or a single number) for
//!   regression. Text records (`{"text": ..}`,
//!   `{"question": .., "answer": ..}`) are loaded by
//!   [`text_documents_from_jsonl_str`] for the tiny GPT (`train-text`);
//!   the numeric loaders reject them with a pointer to that command.
//!
//! SQLite databases are read by [`crate::sqlite`] and PDF text is
//! extracted by [`crate::pdf`] (both feed the same training paths).
//! Other SQL databases: `SELECT` the feature/label columns and export
//! CSV/JSONL, then train. See README.

use std::path::Path;

use crate::data::Dataset;
use crate::error::{Error, Result};

fn fmt_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}

// --------------------------------------------------------------------- CSV

/// Parse CSV text into records of string fields (header included as the
/// first record). Handles quoted fields, embedded commas/newlines inside
/// quotes, `""` quote escapes, and CRLF line endings.
fn parse_csv(text: &str) -> Result<Vec<Vec<String>>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut record: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut chars = text.chars().peekable();
    let mut in_quotes = false;
    let mut field_quoted = false;
    // Tracked incrementally: checking `field.trim().is_empty()` on
    // every quote is quadratic on a long field full of quotes.
    let mut field_has_non_ws = false;

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
        } else if c == '"' && !field_has_non_ws && !field_quoted {
            in_quotes = true;
            field_quoted = true;
            field.clear();
        } else if c == ',' {
            record.push(finish_field(&field, field_quoted));
            field.clear();
            field_quoted = false;
            field_has_non_ws = false;
        } else if c == '\n' || c == '\r' {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            record.push(finish_field(&field, field_quoted));
            field.clear();
            field_quoted = false;
            field_has_non_ws = false;
            // Skip completely empty lines.
            if !(record.len() == 1 && record[0].is_empty()) {
                records.push(std::mem::take(&mut record));
            } else {
                record.clear();
            }
        } else {
            if !c.is_whitespace() {
                field_has_non_ws = true;
            }
            field.push(c);
        }
    }
    if in_quotes {
        return fmt_err("csv: unterminated quoted field");
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(finish_field(&field, field_quoted));
        if !(record.len() == 1 && record[0].is_empty()) {
            records.push(record);
        }
    }
    Ok(records)
}

fn finish_field(field: &str, quoted: bool) -> String {
    if quoted {
        field.to_string()
    } else {
        field.trim().to_string()
    }
}

fn column_index(header: &[String], name: &str) -> Result<usize> {
    header.iter().position(|h| h == name).ok_or_else(|| {
        Error::ShapeMismatch(format!(
            "csv: column {name:?} not found; header is {header:?}"
        ))
    })
}

fn parse_number(value: &str, line: usize, column: &str) -> Result<f32> {
    let parsed: f32 = value.parse().map_err(|_| {
        Error::ShapeMismatch(format!(
            "csv line {line}: column {column:?} value {value:?} is not a number"
        ))
    })?;
    if !parsed.is_finite() {
        return fmt_err(format!(
            "csv line {line}: column {column:?} value {value:?} is not finite"
        ));
    }
    Ok(parsed)
}

pub(crate) fn csv_rows(
    text: &str,
    feature_cols: &[&str],
    other_cols: &[&str],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<String>>)> {
    if feature_cols.is_empty() {
        return fmt_err("csv: at least one feature column is required");
    }
    let records = parse_csv(text)?;
    if records.len() < 2 {
        return fmt_err("csv: need a header row and at least one data row");
    }
    let header = &records[0];
    let feature_idx: Vec<usize> = feature_cols
        .iter()
        .map(|c| column_index(header, c))
        .collect::<Result<_>>()?;
    let other_idx: Vec<usize> = other_cols
        .iter()
        .map(|c| column_index(header, c))
        .collect::<Result<_>>()?;

    let mut inputs = Vec::new();
    let mut others = Vec::new();
    for (row, record) in records.iter().enumerate().skip(1) {
        let line = row + 1; // 1-based, header is line 1
        if record.len() != header.len() {
            return fmt_err(format!(
                "csv line {line}: expected {} fields, got {}",
                header.len(),
                record.len()
            ));
        }
        let mut features = Vec::with_capacity(feature_idx.len());
        for (col, &idx) in feature_cols.iter().zip(&feature_idx) {
            features.push(parse_number(&record[idx], line, col)?);
        }
        inputs.push(features);
        others.push(other_idx.iter().map(|&idx| record[idx].clone()).collect());
    }
    Ok((inputs, others))
}

/// Classification dataset from CSV text: numeric `feature_cols` plus an
/// integer `label_col` (class id, `0..num_classes`).
pub fn classification_from_csv_str(
    text: &str,
    feature_cols: &[&str],
    label_col: &str,
) -> Result<Dataset> {
    let (inputs, others) = csv_rows(text, feature_cols, &[label_col])?;
    let mut labels = Vec::with_capacity(others.len());
    for (row, other) in others.iter().enumerate() {
        let line = row + 2;
        let raw = &other[0];
        let label: usize = raw.parse().map_err(|_| {
            Error::ShapeMismatch(format!(
                "csv line {line}: label column {label_col:?} value {raw:?} \
                 is not a non-negative integer class id"
            ))
        })?;
        labels.push(label);
    }
    Dataset::classification(inputs, labels)
}

/// Regression dataset from CSV text: numeric `feature_cols` and numeric
/// `target_cols`.
pub fn regression_from_csv_str(
    text: &str,
    feature_cols: &[&str],
    target_cols: &[&str],
) -> Result<Dataset> {
    if target_cols.is_empty() {
        return fmt_err("csv: at least one target column is required");
    }
    let (inputs, others) = csv_rows(text, feature_cols, target_cols)?;
    let mut targets = Vec::with_capacity(others.len());
    for (row, other) in others.iter().enumerate() {
        let line = row + 2;
        let mut target = Vec::with_capacity(target_cols.len());
        for (col, raw) in target_cols.iter().zip(other) {
            target.push(parse_number(raw, line, col)?);
        }
        targets.push(target);
    }
    Dataset::regression(inputs, targets)
}

/// Classification dataset from a CSV file. See [`classification_from_csv_str`].
pub fn classification_from_csv(
    path: impl AsRef<Path>,
    feature_cols: &[&str],
    label_col: &str,
) -> Result<Dataset> {
    let text = std::fs::read_to_string(path)?;
    classification_from_csv_str(&text, feature_cols, label_col)
}

/// Regression dataset from a CSV file. See [`regression_from_csv_str`].
pub fn regression_from_csv(
    path: impl AsRef<Path>,
    feature_cols: &[&str],
    target_cols: &[&str],
) -> Result<Dataset> {
    let text = std::fs::read_to_string(path)?;
    regression_from_csv_str(&text, feature_cols, target_cols)
}

// -------------------------------------------------------------------- JSONL

/// Minimal JSON value (own parser; enough for numeric training records,
/// with clear errors on anything malformed).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    depth: usize,
}

/// Maximum JSON nesting depth. Without a cap, `[[[[...` recurses
/// until the stack overflows (an abort, not an error); real records
/// and model files nest a handful of levels.
const MAX_JSON_DEPTH: usize = 128;

impl JsonParser<'_> {
    fn err<T>(&self, msg: &str) -> Result<T> {
        fmt_err(format!(
            "jsonl line {}: {msg} (at byte {})",
            self.line, self.pos
        ))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        self.skip_ws();
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            self.err(&format!("expected {:?}", byte as char))
        }
    }

    fn parse_value(&mut self) -> Result<Json> {
        self.skip_ws();
        match self.peek() {
            Some(b'{' | b'[') => {
                if self.depth >= MAX_JSON_DEPTH {
                    return self.err("JSON nested too deeply");
                }
                self.depth += 1;
                let value = if self.peek() == Some(b'{') {
                    self.parse_object()
                } else {
                    self.parse_array()
                };
                self.depth -= 1;
                value
            }
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", Json::Bool(true)),
            Some(b'f') => self.parse_literal("false", Json::Bool(false)),
            Some(b'n') => self.parse_literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => self.err("unexpected character"),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(value)
        } else {
            self.err("invalid literal")
        }
    }

    fn parse_number(&mut self) -> Result<Json> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.err("digit required after decimal point");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.err("digit required in exponent");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::ShapeMismatch("jsonl: invalid number".into()))?;
        let value: f64 = raw
            .parse()
            .map_err(|_| Error::ShapeMismatch(format!("jsonl: invalid number {raw:?}")))?;
        if !value.is_finite() {
            return self.err("number is not finite");
        }
        Ok(Json::Num(value))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let byte = match self.peek() {
                Some(b) => b,
                None => return self.err("unterminated string"),
            };
            self.pos += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let esc = self.peek().ok_or_else(|| {
                        Error::ShapeMismatch(format!(
                            "jsonl line {}: unterminated escape",
                            self.line
                        ))
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let ch = self.parse_unicode_escape()?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return self.err("invalid string escape"),
                    }
                }
                _ => out.push(byte),
            }
        }
        String::from_utf8(out)
            .map_err(|_| Error::ShapeMismatch("jsonl: string is not valid UTF-8".into()))
    }

    fn parse_hex4(&mut self) -> Result<u32> {
        if self.pos + 4 > self.bytes.len() {
            return self.err("truncated \\u escape");
        }
        let raw = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| Error::ShapeMismatch("jsonl: invalid \\u escape".into()))?;
        let value = u32::from_str_radix(raw, 16)
            .map_err(|_| Error::ShapeMismatch("jsonl: invalid \\u escape".into()))?;
        self.pos += 4;
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char> {
        let first = self.parse_hex4()?;
        if (0xD800..0xDC00).contains(&first) {
            // High surrogate: expect a following \uDC00..\uDFFF.
            if self.bytes[self.pos..].starts_with(b"\\u") {
                self.pos += 2;
                let second = self.parse_hex4()?;
                if (0xDC00..0xE000).contains(&second) {
                    let code = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                    return char::from_u32(code).ok_or_else(|| {
                        Error::ShapeMismatch("jsonl: invalid surrogate pair".into())
                    });
                }
            }
            return self.err("unpaired high surrogate in \\u escape");
        }
        char::from_u32(first)
            .ok_or_else(|| Error::ShapeMismatch("jsonl: invalid \\u escape".into()))
    }

    fn parse_array(&mut self) -> Result<Json> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return self.err("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return self.err("object keys must be strings");
            }
            let key = self.parse_string()?;
            self.expect(b':')?;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(entries));
                }
                _ => return self.err("expected ',' or '}' in object"),
            }
        }
    }
}

pub(crate) fn parse_json_document(text: &str) -> Result<Json> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
        line: 1,
        depth: 0,
    };
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != text.len() {
        return fmt_err("json: trailing characters after JSON value");
    }
    Ok(value)
}

fn parse_json_line(line: &str, line_no: usize) -> Result<Json> {
    let mut parser = JsonParser {
        bytes: line.as_bytes(),
        pos: 0,
        line: line_no,
        depth: 0,
    };
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != line.len() {
        return fmt_err(format!(
            "jsonl line {line_no}: trailing characters after JSON value"
        ));
    }
    Ok(value)
}

pub(crate) fn object_field<'a>(obj: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn number_array(value: &Json, line: usize, field: &str) -> Result<Vec<f32>> {
    match value {
        Json::Arr(items) => {
            if items.is_empty() {
                return fmt_err(format!("jsonl line {line}: {field:?} must be non-empty"));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Json::Num(n) if n.is_finite() => out.push(*n as f32),
                    _ => {
                        return fmt_err(format!(
                            "jsonl line {line}: {field:?} must contain only numbers"
                        ))
                    }
                }
            }
            Ok(out)
        }
        _ => fmt_err(format!(
            "jsonl line {line}: {field:?} must be an array of numbers"
        )),
    }
}

struct JsonlRecord {
    features: Vec<f32>,
    label: Option<usize>,
    target: Option<Vec<f32>>,
}

fn jsonl_records(text: &str) -> Result<Vec<JsonlRecord>> {
    let mut records = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_no = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let value = parse_json_line(line, line_no)?;
        let obj = match &value {
            Json::Obj(entries) => entries,
            _ => {
                return fmt_err(format!(
                    "jsonl line {line_no}: each line must be a JSON object"
                ))
            }
        };
        // Text records cannot train the numeric MLP; point at train-text
        // instead of failing with a confusing missing-field error.
        if object_field(obj, "features").is_none()
            && (object_field(obj, "text").is_some()
                || object_field(obj, "question").is_some()
                || object_field(obj, "answer").is_some())
        {
            return fmt_err(format!(
                "jsonl line {line_no}: this is a text record \
                 ({{\"text\":..}} / {{\"question\":..,\"answer\":..}}); \
                 train it with `mm-ai-train train-text`, not the numeric \
                 `train` command"
            ));
        }
        let features = match object_field(obj, "features") {
            Some(v) => number_array(v, line_no, "features")?,
            None => return fmt_err(format!("jsonl line {line_no}: missing \"features\" array")),
        };
        let label = match object_field(obj, "label") {
            Some(Json::Num(n)) if *n >= 0.0 && n.fract() == 0.0 && *n <= usize::MAX as f64 => {
                Some(*n as usize)
            }
            Some(_) => {
                return fmt_err(format!(
                    "jsonl line {line_no}: \"label\" must be a non-negative integer"
                ))
            }
            None => None,
        };
        let target = match object_field(obj, "target") {
            Some(Json::Num(n)) if n.is_finite() => Some(vec![*n as f32]),
            Some(v @ Json::Arr(_)) => Some(number_array(v, line_no, "target")?),
            Some(_) => {
                return fmt_err(format!(
                    "jsonl line {line_no}: \"target\" must be a number or array of numbers"
                ))
            }
            None => None,
        };
        records.push(JsonlRecord {
            features,
            label,
            target,
        });
    }
    if records.is_empty() {
        return fmt_err("jsonl: no records found");
    }
    Ok(records)
}

/// Classification dataset from JSONL text, one
/// `{"features": [..], "label": n}` object per line.
pub fn classification_from_jsonl_str(text: &str) -> Result<Dataset> {
    let records = jsonl_records(text)?;
    let mut inputs = Vec::with_capacity(records.len());
    let mut labels = Vec::with_capacity(records.len());
    for (index, record) in records.into_iter().enumerate() {
        match record.label {
            Some(label) => {
                inputs.push(record.features);
                labels.push(label);
            }
            None => return fmt_err(format!("jsonl record {}: missing \"label\"", index + 1)),
        }
    }
    Dataset::classification(inputs, labels)
}

/// Regression dataset from JSONL text, one
/// `{"features": [..], "target": [..]}` (or `"target": number`) per line.
pub fn regression_from_jsonl_str(text: &str) -> Result<Dataset> {
    let records = jsonl_records(text)?;
    let mut inputs = Vec::with_capacity(records.len());
    let mut targets = Vec::with_capacity(records.len());
    for (index, record) in records.into_iter().enumerate() {
        match record.target {
            Some(target) => {
                inputs.push(record.features);
                targets.push(target);
            }
            None => return fmt_err(format!("jsonl record {}: missing \"target\"", index + 1)),
        }
    }
    Dataset::regression(inputs, targets)
}

/// Classification dataset from a JSONL file. See [`classification_from_jsonl_str`].
pub fn classification_from_jsonl(path: impl AsRef<Path>) -> Result<Dataset> {
    let text = std::fs::read_to_string(path)?;
    classification_from_jsonl_str(&text)
}

/// Regression dataset from a JSONL file. See [`regression_from_jsonl_str`].
pub fn regression_from_jsonl(path: impl AsRef<Path>) -> Result<Dataset> {
    let text = std::fs::read_to_string(path)?;
    regression_from_jsonl_str(&text)
}

/// Header column names of CSV text (first record).
pub fn csv_columns(text: &str) -> Result<Vec<String>> {
    let records = parse_csv(text)?;
    records
        .into_iter()
        .next()
        .ok_or_else(|| Error::ShapeMismatch("csv: empty file, no header row".into()))
}

/// Classification dataset from CSV text with **string** class labels
/// (e.g. `label` column containing `cat` / `dog`). Returns the dataset and
/// the class names in order of first appearance; label ids index into that
/// list. Numeric labels also work and come back as their string forms.
pub fn classification_from_csv_str_labeled(
    text: &str,
    feature_cols: &[&str],
    label_col: &str,
) -> Result<(Dataset, Vec<String>)> {
    let (inputs, others) = csv_rows(text, feature_cols, &[label_col])?;
    let mut class_names: Vec<String> = Vec::new();
    let mut labels = Vec::with_capacity(others.len());
    for other in &others {
        let raw = other[0].trim().to_string();
        if raw.is_empty() {
            return fmt_err(format!("csv: empty value in label column {label_col:?}"));
        }
        let id = match class_names.iter().position(|c| *c == raw) {
            Some(id) => id,
            None => {
                class_names.push(raw);
                class_names.len() - 1
            }
        };
        labels.push(id);
    }
    if class_names.len() < 2 {
        return fmt_err(format!(
            "csv: label column {label_col:?} has only {} class(es), need at least 2",
            class_names.len()
        ));
    }
    Ok((Dataset::classification(inputs, labels)?, class_names))
}

/// Classification dataset + class names from a CSV file with string labels.
/// See [`classification_from_csv_str_labeled`].
pub fn classification_from_csv_labeled(
    path: impl AsRef<Path>,
    feature_cols: &[&str],
    label_col: &str,
) -> Result<(Dataset, Vec<String>)> {
    let text = std::fs::read_to_string(path)?;
    classification_from_csv_str_labeled(&text, feature_cols, label_col)
}

/// Just the numeric feature rows from CSV text (for prediction on new data
/// that has no label column yet).
pub fn csv_feature_rows(text: &str, feature_cols: &[&str]) -> Result<Vec<Vec<f32>>> {
    let (inputs, _) = csv_rows(text, feature_cols, &[])?;
    Ok(inputs)
}

// ------------------------------------------------------------- text JSONL

/// The Q&A template the tiny GPT is trained and chatted with. Training
/// documents are `Question: ...\nAnswer: ...` followed by `<eos>`;
/// chat prompts are the same text up to `Answer:`.
pub fn format_qa(question: &str, answer: &str) -> String {
    format!("Question: {}\nAnswer: {}", question.trim(), answer.trim())
}

/// The chat prompt for one question (see [`format_qa`]).
pub fn qa_prompt(question: &str) -> String {
    format!("Question: {}\nAnswer:", question.trim())
}

/// Text training documents from JSONL text. Each line is either
/// `{"text": "..."}` (kept as-is) or
/// `{"question": "...", "answer": "..."}` (formatted with [`format_qa`]).
/// The caller appends `<eos>` after each document.
pub fn text_documents_from_jsonl_str(text: &str) -> Result<Vec<String>> {
    let mut documents = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_no = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let value = parse_json_line(line, line_no)?;
        let obj = match &value {
            Json::Obj(entries) => entries,
            _ => {
                return fmt_err(format!(
                    "jsonl line {line_no}: each line must be a JSON object"
                ))
            }
        };
        let get_str = |name: &str| -> Result<Option<String>> {
            match object_field(obj, name) {
                Some(Json::Str(s)) => Ok(Some(s.clone())),
                Some(_) => fmt_err(format!("jsonl line {line_no}: {name:?} must be a string")),
                None => Ok(None),
            }
        };
        if let Some(text) = get_str("text")? {
            if text.trim().is_empty() {
                return fmt_err(format!("jsonl line {line_no}: \"text\" is empty"));
            }
            documents.push(text);
        } else if object_field(obj, "question").is_some() || object_field(obj, "answer").is_some() {
            let question = get_str("question")?.ok_or_else(|| {
                Error::ShapeMismatch(format!(
                    "jsonl line {line_no}: Q&A record needs \"question\""
                ))
            })?;
            let answer = get_str("answer")?.ok_or_else(|| {
                Error::ShapeMismatch(format!("jsonl line {line_no}: Q&A record needs \"answer\""))
            })?;
            if question.trim().is_empty() || answer.trim().is_empty() {
                return fmt_err(format!(
                    "jsonl line {line_no}: \"question\" and \"answer\" must be non-empty"
                ));
            }
            documents.push(format_qa(&question, &answer));
        } else {
            return fmt_err(format!(
                "jsonl line {line_no}: text record needs {{\"text\": ..}} or \
                 {{\"question\": .., \"answer\": ..}}"
            ));
        }
    }
    if documents.is_empty() {
        return fmt_err("jsonl: no text documents found");
    }
    Ok(documents)
}

/// One text training document, keeping the Q&A boundary so callers can
/// mask the prompt out of the training loss.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextDocument {
    Text(String),
    Qa { question: String, answer: String },
}

impl TextDocument {
    /// The full training text (Q&A formatted with [`format_qa`]).
    pub fn text(&self) -> String {
        match self {
            TextDocument::Text(text) => text.clone(),
            TextDocument::Qa { question, answer } => format_qa(question, answer),
        }
    }
}

/// Like [`text_documents_from_jsonl_str`] but keeps Q&A records split.
pub fn text_records_from_jsonl_str(text: &str) -> Result<Vec<TextDocument>> {
    let mut documents = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_no = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let value = parse_json_line(line, line_no)?;
        let obj = match &value {
            Json::Obj(e) => e,
            _ => {
                return fmt_err(format!(
                    "jsonl line {line_no}: each line must be a JSON object"
                ))
            }
        };
        let get_str = |name: &str| -> Result<Option<String>> {
            match object_field(obj, name) {
                Some(Json::Str(s)) => Ok(Some(s.clone())),
                Some(_) => fmt_err(format!("jsonl line {line_no}: {name:?} must be a string")),
                None => Ok(None),
            }
        };
        if let Some(text) = get_str("text")? {
            if text.trim().is_empty() {
                return fmt_err(format!("jsonl line {line_no}: \"text\" is empty"));
            }
            documents.push(TextDocument::Text(text));
        } else if object_field(obj, "question").is_some() || object_field(obj, "answer").is_some() {
            let question = get_str("question")?.ok_or_else(|| {
                Error::ShapeMismatch(format!(
                    "jsonl line {line_no}: Q&A record needs \"question\""
                ))
            })?;
            let answer = get_str("answer")?.ok_or_else(|| {
                Error::ShapeMismatch(format!("jsonl line {line_no}: Q&A record needs \"answer\""))
            })?;
            if question.trim().is_empty() || answer.trim().is_empty() {
                return fmt_err(format!(
                    "jsonl line {line_no}: \"question\" and \"answer\" must be non-empty"
                ));
            }
            documents.push(TextDocument::Qa { question, answer });
        } else {
            return fmt_err(format!("jsonl line {line_no}: text record needs {{\"text\": ..}} or {{\"question\": .., \"answer\": ..}}"));
        }
    }
    if documents.is_empty() {
        return fmt_err("jsonl: no text documents found");
    }
    Ok(documents)
}

/// Text training documents from a JSONL file.
/// See [`text_documents_from_jsonl_str`].
pub fn text_documents_from_jsonl(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    text_documents_from_jsonl_str(&text)
}
