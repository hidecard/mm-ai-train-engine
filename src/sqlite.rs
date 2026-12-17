//! Reading SQLite database files (own std-only parser).
//!
//! This module reads the real SQLite file format directly — no SQLite
//! library, no external crates — so a `.db` / `.sqlite` file can be used as
//! a training-data source the same way CSV and JSONL are (see
//! [`crate::formats`]).
//!
//! What is implemented:
//!
//! - The 100-byte database header: magic, page size (including the
//!   `1 => 65536` encoding), reserved space per page, text encoding.
//!   Only UTF-8 databases are supported; UTF-16 databases are rejected
//!   with a clear error.
//! - Table b-trees: interior pages (`0x05`) and leaf pages (`0x0D`),
//!   cell pointer arrays, varints, and the record format with every
//!   serial type (NULL, 1/2/3/4/6/8-byte integers, float64, the `0`/`1`
//!   constants, text, blob).
//! - Overflow pages for payloads too large to fit on a leaf page,
//!   using the file format's usable-size math.
//! - The schema, read from `sqlite_master` (root page 1). Column names
//!   are parsed out of each table's `CREATE TABLE` statement, handling
//!   quoted identifiers (`"…"`, `` `…` ``, `[…]`), column types and
//!   constraints, and table-level constraints (`PRIMARY KEY (…)`,
//!   `UNIQUE (…)`, `CHECK (…)`, `FOREIGN KEY (…)`, `CONSTRAINT …`).
//! - `INTEGER PRIMARY KEY` columns (the rowid alias, whether declared
//!   on the column or as a single-column table constraint) are stored
//!   as NULL in the record; the value is filled in from the rowid.
//!   `INT PRIMARY KEY` and `INTEGER PRIMARY KEY DESC` are *not* rowid
//!   aliases in SQLite and are not filled in.
//!
//! Deliberate limits (all reported as descriptive errors, never panics):
//!
//! - **WAL / journal files are ignored.** Only the main database file is
//!   read, so rows that exist solely in a `-wal` sidecar are not seen.
//!   Checkpoint/close the database first if that matters.
//! - `WITHOUT ROWID` tables and virtual tables are listed by
//!   [`Database::tables`] (virtual tables are not even listed) but
//!   [`Database::read_table`] rejects them: they are stored as index
//!   b-trees, which this reader does not walk.
//! - SQLite-internal tables (`sqlite_sequence`, `sqlite_stat1`, …) are
//!   excluded from [`Database::tables`]; they can still be read by name
//!   with [`Database::read_table`] if asked for explicitly.
//! - `VIRTUAL` generated columns are not stored in records, so they are
//!   omitted from the column list (keeping columns aligned with row
//!   values). `STORED` generated columns are stored and included.
//! - Records written before an `ALTER TABLE … ADD COLUMN` are shorter
//!   than the column list; missing trailing values are padded with the
//!   column's literal `DEFAULT` when it is a simple literal (number,
//!   string, blob, `TRUE`/`FALSE`/`NULL`), otherwise NULL. Expression
//!   defaults such as `CURRENT_TIMESTAMP` are not evaluated.
//! - Values are returned as stored. Column affinity is not re-applied,
//!   so e.g. a whole number in a `REAL` column may come back as
//!   [`Value::Integer`]. Text values that are not valid UTF-8 are an
//!   error rather than being lossily decoded.
//! - Deleted rows (freeblocks / freelist pages) are not returned.
//! - A zero-length file is a valid empty SQLite database and opens as
//!   one with no tables.
//!
//! Every offset, length, page number and varint taken from the file is
//! bounds-checked: malformed or truncated input produces an
//! [`crate::error::Error`], never a panic, an out-of-bounds read, or an
//! unbounded allocation/loop (b-tree and overflow chains are checked
//! for cycles and excessive depth).

use std::collections::HashSet;
use std::path::Path;

use crate::error::{Error, Result};

fn sqlite_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(format!("sqlite: {}", msg.into())))
}

/// One stored value from a table row.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

/// A table found in the database schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableInfo {
    pub name: String,
    pub columns: Vec<String>,
    pub root_page: u32,
}

/// An opened SQLite database file, held in memory.
pub struct Database {
    bytes: Vec<u8>,
    page_size: usize,
    /// Page size minus the reserved space at the end of each page.
    usable_size: usize,
    page_count: u32,
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Database")
            .field("page_size", &self.page_size)
            .field("page_count", &self.page_count)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

/// One row of `sqlite_master`.
struct SchemaEntry {
    kind: String,
    name: String,
    root_page: u32,
    sql: Option<String>,
}

impl Database {
    /// Open and validate a SQLite database file.
    ///
    /// Only the main file is read; `-wal` / `-journal` sidecars are
    /// ignored (see the module docs).
    pub fn open(path: impl AsRef<Path>) -> Result<Database> {
        let bytes = std::fs::read(path.as_ref())?;
        Database::from_bytes(bytes)
    }

    /// Validate database file contents already held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Database> {
        // A zero-length file is a valid, empty SQLite database.
        if bytes.is_empty() {
            return Ok(Database {
                bytes,
                page_size: 512,
                usable_size: 512,
                page_count: 0,
            });
        }
        if bytes.len() < 100 {
            return sqlite_err(format!(
                "file is {} bytes, shorter than the 100-byte SQLite header (truncated?)",
                bytes.len()
            ));
        }
        if &bytes[0..16] != b"SQLite format 3\0" {
            return sqlite_err("not a SQLite database file (bad header magic)");
        }
        let raw_page_size = u16::from_be_bytes([bytes[16], bytes[17]]);
        let page_size = match raw_page_size {
            1 => 65536usize,
            n if (512..=32768).contains(&(n as usize)) && (n as usize).is_power_of_two() => {
                n as usize
            }
            n => {
                return sqlite_err(format!(
                    "invalid page size {n} in header (expected a power of two, 512..=65536)"
                ))
            }
        };
        // File format write/read versions: 1 = legacy, 2 = WAL. Both are
        // read the same way here (the WAL sidecar itself is ignored).
        for (offset, what) in [(18usize, "write"), (19usize, "read")] {
            if !matches!(bytes[offset], 1 | 2) {
                return sqlite_err(format!(
                    "unsupported file format {what} version {}",
                    bytes[offset]
                ));
            }
        }
        let reserved = bytes[20] as usize;
        if reserved >= page_size {
            return sqlite_err(format!(
                "reserved space per page ({reserved}) is not smaller than the page size ({page_size})"
            ));
        }
        let usable_size = page_size - reserved;
        if usable_size < 64 {
            return sqlite_err(format!(
                "usable page size {usable_size} is too small (reserved space {reserved} of {page_size})"
            ));
        }
        let encoding = u32::from_be_bytes([bytes[56], bytes[57], bytes[58], bytes[59]]);
        match encoding {
            1 => {} // UTF-8
            2 => {
                return sqlite_err(
                    "database text encoding is UTF-16le; only UTF-8 databases are supported",
                )
            }
            3 => {
                return sqlite_err(
                    "database text encoding is UTF-16be; only UTF-8 databases are supported",
                )
            }
            other => return sqlite_err(format!("unknown text encoding {other} in header")),
        }
        let schema_format = u32::from_be_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
        if schema_format > 4 {
            return sqlite_err(format!(
                "unsupported schema format {schema_format} (expected 1..=4)"
            ));
        }
        if bytes.len() % page_size != 0 {
            return sqlite_err(format!(
                "file is {} bytes, not a whole number of {page_size}-byte pages (truncated?)",
                bytes.len()
            ));
        }
        let page_count = bytes.len() / page_size;
        let header_pages = u32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if header_pages as usize > page_count {
            return sqlite_err(format!(
                "header says the database has {header_pages} pages but the file holds only {page_count} (truncated?)"
            ));
        }
        Ok(Database {
            bytes,
            page_size,
            usable_size,
            page_count: page_count as u32,
        })
    }

    /// List the user tables in schema order.
    ///
    /// Views, indexes, triggers, virtual tables and SQLite-internal
    /// tables (`sqlite_*`) are excluded. `WITHOUT ROWID` tables are
    /// listed but cannot be read (see [`Database::read_table`]).
    /// Column names are parsed from the `CREATE TABLE` statement; if a
    /// statement cannot be parsed the table is still listed, with an
    /// empty column list, and [`Database::read_table`] reports the
    /// parse error for that table.
    pub fn tables(&self) -> Result<Vec<TableInfo>> {
        let mut out = Vec::new();
        for entry in self.schema_entries()? {
            if entry.kind != "table" || is_internal_table(&entry.name) {
                continue;
            }
            let columns = match &entry.sql {
                Some(sql) => match parse_create_table(sql) {
                    Ok(parsed) if parsed.virtual_table => continue,
                    Ok(parsed) => parsed.columns.iter().map(|c| c.name.clone()).collect(),
                    Err(_) => Vec::new(),
                },
                None => Vec::new(),
            };
            out.push(TableInfo {
                name: entry.name,
                columns,
                root_page: entry.root_page,
            });
        }
        Ok(out)
    }

    /// Read a whole table: column names plus every row, in rowid order.
    ///
    /// Every row has exactly `columns.len()` values (short records from
    /// before an `ADD COLUMN` are padded, see the module docs). The
    /// table name match is exact first, then ASCII case-insensitive,
    /// like SQLite identifiers.
    pub fn read_table(&self, name: &str) -> Result<(Vec<String>, Vec<Vec<Value>>)> {
        let entries = self.schema_entries()?;
        let entry = entries
            .iter()
            .find(|e| e.kind == "table" && e.name == name)
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.kind == "table" && e.name.eq_ignore_ascii_case(name))
            });
        let entry = match entry {
            Some(entry) => entry,
            None => {
                if let Some(other) = entries.iter().find(|e| e.name.eq_ignore_ascii_case(name)) {
                    return sqlite_err(format!("{name:?} is a {}, not a table", other.kind));
                }
                let available: Vec<&str> = entries
                    .iter()
                    .filter(|e| e.kind == "table" && !is_internal_table(&e.name))
                    .map(|e| e.name.as_str())
                    .collect();
                return sqlite_err(format!(
                    "no table named {name:?} (tables: {})",
                    if available.is_empty() {
                        "none".to_string()
                    } else {
                        available.join(", ")
                    }
                ));
            }
        };
        let sql = match &entry.sql {
            Some(sql) => sql,
            None => {
                return sqlite_err(format!(
                    "table {:?} has no CREATE TABLE statement in the schema",
                    entry.name
                ))
            }
        };
        let parsed = parse_create_table(sql)
            .map_err(|e| Error::ShapeMismatch(format!("table {:?}: {e}", entry.name)))?;
        if parsed.virtual_table {
            return sqlite_err(format!(
                "table {:?} is a virtual table; virtual tables are not supported",
                entry.name
            ));
        }
        if parsed.without_rowid {
            return sqlite_err(format!(
                "table {:?} is a WITHOUT ROWID table; only rowid tables are supported",
                entry.name
            ));
        }
        if entry.root_page == 0 {
            return sqlite_err(format!(
                "table {:?} has no root page (virtual table?)",
                entry.name
            ));
        }
        let raw_rows = self.read_table_btree(entry.root_page)?;
        let columns: Vec<String> = parsed.columns.iter().map(|c| c.name.clone()).collect();
        let mut rows = Vec::with_capacity(raw_rows.len());
        for (rowid, mut values) in raw_rows {
            if values.len() > parsed.columns.len() {
                values.truncate(parsed.columns.len());
            }
            while values.len() < parsed.columns.len() {
                let missing = &parsed.columns[values.len()];
                values.push(missing.default.clone());
            }
            for (i, column) in parsed.columns.iter().enumerate() {
                if column.rowid_alias && values[i] == Value::Null {
                    values[i] = Value::Integer(rowid);
                }
            }
            rows.push(values);
        }
        Ok((columns, rows))
    }

    /// Read `sqlite_master` (the schema table rooted at page 1).
    fn schema_entries(&self) -> Result<Vec<SchemaEntry>> {
        if self.page_count == 0 {
            return Ok(Vec::new());
        }
        let rows = self.read_table_btree(1)?;
        let mut entries = Vec::with_capacity(rows.len());
        for (_rowid, values) in rows {
            let text = |i: usize, what: &str| -> Result<String> {
                match values.get(i) {
                    Some(Value::Text(s)) => Ok(s.clone()),
                    other => sqlite_err(format!(
                        "corrupt schema: {what} is {other:?}, expected text"
                    )),
                }
            };
            let kind = text(0, "object type")?;
            let name = text(1, "object name")?;
            // values[2] is tbl_name, not needed here.
            let root_page = match values.get(3) {
                Some(Value::Integer(n)) if *n >= 0 && *n <= u32::MAX as i64 => *n as u32,
                other => {
                    return sqlite_err(format!(
                        "corrupt schema: root page of {name:?} is {other:?}, expected a non-negative integer"
                    ))
                }
            };
            let sql = match values.get(4) {
                Some(Value::Text(s)) => Some(s.clone()),
                Some(Value::Null) | None => None,
                other => {
                    return sqlite_err(format!(
                        "corrupt schema: sql of {name:?} is {other:?}, expected text or NULL"
                    ))
                }
            };
            entries.push(SchemaEntry {
                kind,
                name,
                root_page,
                sql,
            });
        }
        Ok(entries)
    }

    /// The usable part of one page (page size minus reserved space).
    fn page(&self, page_no: u32) -> Result<&[u8]> {
        if page_no == 0 || page_no > self.page_count {
            return sqlite_err(format!(
                "page number {page_no} is out of range (database has {} pages)",
                self.page_count
            ));
        }
        let start = (page_no as usize - 1) * self.page_size;
        Ok(&self.bytes[start..start + self.usable_size])
    }

    /// Walk a table b-tree, returning `(rowid, values)` in rowid order.
    fn read_table_btree(&self, root_page: u32) -> Result<Vec<(i64, Vec<Value>)>> {
        let mut rows = Vec::new();
        let mut visited = HashSet::new();
        self.visit_table_page(root_page, 0, &mut visited, &mut rows)?;
        Ok(rows)
    }

    fn visit_table_page(
        &self,
        page_no: u32,
        depth: usize,
        visited: &mut HashSet<u32>,
        rows: &mut Vec<(i64, Vec<Value>)>,
    ) -> Result<()> {
        if depth > 100 {
            return sqlite_err(format!(
                "table b-tree is deeper than 100 levels at page {page_no} (corrupt?)"
            ));
        }
        if !visited.insert(page_no) {
            return sqlite_err(format!(
                "page {page_no} is referenced twice in one table b-tree (corrupt?)"
            ));
        }
        let page = self.page(page_no)?;
        // Page 1 starts with the 100-byte database header; its b-tree
        // page header follows it. Cell offsets are still relative to
        // the start of the page.
        let header_at = if page_no == 1 { 100 } else { 0 };
        if header_at + 8 > page.len() {
            return sqlite_err(format!("page {page_no} is too small for a b-tree header"));
        }
        let page_type = page[header_at];
        let header_len = match page_type {
            0x05 => 12, // table interior
            0x0D => 8,  // table leaf
            0x02 | 0x0A => {
                return sqlite_err(format!(
                    "page {page_no} is an index b-tree page (WITHOUT ROWID or virtual table?), not a table b-tree"
                ))
            }
            other => {
                return sqlite_err(format!(
                    "page {page_no} has unknown b-tree page type 0x{other:02X} (corrupt?)"
                ))
            }
        };
        if header_at + header_len > page.len() {
            return sqlite_err(format!("page {page_no} is too small for a b-tree header"));
        }
        let cell_count = u16::from_be_bytes([page[header_at + 3], page[header_at + 4]]) as usize;
        let ptr_array_at = header_at + header_len;
        let ptr_array_end = ptr_array_at + 2 * cell_count;
        if ptr_array_end > page.len() {
            return sqlite_err(format!(
                "page {page_no} claims {cell_count} cells, whose pointer array does not fit the page (corrupt?)"
            ));
        }
        let mut cell_offsets = Vec::with_capacity(cell_count);
        let mut seen_offsets = HashSet::new();
        for i in 0..cell_count {
            let at = ptr_array_at + 2 * i;
            let offset = u16::from_be_bytes([page[at], page[at + 1]]) as usize;
            if offset < ptr_array_end || offset >= page.len() {
                return sqlite_err(format!(
                    "cell {i} on page {page_no} points at offset {offset}, outside the cell content area (corrupt?)"
                ));
            }
            // A valid page never points two cells at one offset;
            // accepting duplicates lets a small page amplify into
            // many copies of one large payload.
            if !seen_offsets.insert(offset) {
                return sqlite_err(format!(
                    "page {page_no} points two cells at offset {offset} (corrupt?)"
                ));
            }
            cell_offsets.push(offset);
        }

        if page_type == 0x05 {
            // Interior page: each cell is a 4-byte child page number and
            // a varint rowid key; the header holds the rightmost child.
            // Visiting children left-to-right yields rowid order.
            let mut children = Vec::with_capacity(cell_count + 1);
            for offset in cell_offsets {
                if offset + 4 > page.len() {
                    return sqlite_err(format!(
                        "interior cell at offset {offset} on page {page_no} is truncated"
                    ));
                }
                let child = u32::from_be_bytes([
                    page[offset],
                    page[offset + 1],
                    page[offset + 2],
                    page[offset + 3],
                ]);
                // Validate the rowid key varint even though traversal
                // order does not need its value.
                read_varint(page, offset + 4)?;
                children.push(child);
            }
            let rightmost = u32::from_be_bytes([
                page[header_at + 8],
                page[header_at + 9],
                page[header_at + 10],
                page[header_at + 11],
            ]);
            children.push(rightmost);
            for child in children {
                self.visit_table_page(child, depth + 1, visited, rows)?;
            }
            return Ok(());
        }

        // Leaf page: each cell is payload-length varint, rowid varint,
        // payload (maybe spilling to overflow pages).
        for offset in cell_offsets {
            let (payload_len, pos) = read_varint(page, offset)?;
            let (rowid, pos) = read_varint(page, pos)?;
            let payload_len = usize::try_from(payload_len).map_err(|_| {
                Error::ShapeMismatch(format!(
                    "sqlite: cell on page {page_no} claims an impossibly large payload ({payload_len} bytes)"
                ))
            })?;
            if payload_len > self.bytes.len() {
                return sqlite_err(format!(
                    "cell on page {page_no} claims a {payload_len}-byte payload, larger than the whole {}-byte file (corrupt?)",
                    self.bytes.len()
                ));
            }
            let inline_len = self.inline_payload_len(payload_len)?;
            if pos + inline_len > page.len() {
                return sqlite_err(format!(
                    "cell at offset {offset} on page {page_no} runs past the end of the page (corrupt?)"
                ));
            }
            let mut payload = page[pos..pos + inline_len].to_vec();
            if payload_len > inline_len {
                let overflow_at = pos + inline_len;
                if overflow_at + 4 > page.len() {
                    return sqlite_err(format!(
                        "cell at offset {offset} on page {page_no} has no room for its overflow page number (corrupt?)"
                    ));
                }
                let first_overflow = u32::from_be_bytes([
                    page[overflow_at],
                    page[overflow_at + 1],
                    page[overflow_at + 2],
                    page[overflow_at + 3],
                ]);
                self.read_overflow(
                    first_overflow,
                    payload_len - inline_len,
                    visited,
                    &mut payload,
                )?;
            }
            let values = parse_record(&payload)?;
            rows.push((rowid as i64, values));
        }
        Ok(())
    }

    /// How many payload bytes of a table-leaf cell stay on the leaf page.
    ///
    /// File-format math, with `U` = usable page size: if the payload
    /// `P <= U - 35` it all fits. Otherwise
    /// `M = ((U - 12) * 32 / 255) - 23` and `K = M + (P - M) % (U - 4)`;
    /// `K` bytes stay inline when `K <= U - 35`, else `M` bytes do, and
    /// the rest goes to overflow pages.
    fn inline_payload_len(&self, payload_len: usize) -> Result<usize> {
        let usable = self.usable_size;
        let max_inline = usable.checked_sub(35).ok_or_else(|| {
            Error::ShapeMismatch(format!(
                "sqlite: usable page size {usable} is too small for table cells"
            ))
        })?;
        if payload_len <= max_inline {
            return Ok(payload_len);
        }
        let min_inline = ((usable - 12) * 32 / 255).checked_sub(23).ok_or_else(|| {
            Error::ShapeMismatch(format!(
                "sqlite: usable page size {usable} is too small for overflow payloads"
            ))
        })?;
        let candidate = min_inline + (payload_len - min_inline) % (usable - 4);
        Ok(if candidate <= max_inline {
            candidate
        } else {
            min_inline
        })
    }

    /// Append `remaining` payload bytes from an overflow page chain.
    ///
    /// Each overflow page starts with the 4-byte next page number
    /// (0 on the last page) followed by `usable - 4` payload bytes.
    fn read_overflow(
        &self,
        first_page: u32,
        mut remaining: usize,
        visited: &mut HashSet<u32>,
        payload: &mut Vec<u8>,
    ) -> Result<()> {
        let mut page_no = first_page;
        while remaining > 0 {
            if page_no == 0 {
                return sqlite_err(format!(
                    "overflow chain ended with {remaining} payload bytes still missing (corrupt?)"
                ));
            }
            if !visited.insert(page_no) {
                return sqlite_err(format!(
                    "overflow page {page_no} is referenced twice (corrupt?)"
                ));
            }
            let page = self.page(page_no)?;
            if page.len() < 4 {
                return sqlite_err(format!("overflow page {page_no} is too small"));
            }
            let next = u32::from_be_bytes([page[0], page[1], page[2], page[3]]);
            let take = remaining.min(page.len() - 4);
            payload.extend_from_slice(&page[4..4 + take]);
            remaining -= take;
            if remaining == 0 && next != 0 {
                return sqlite_err(format!(
                    "overflow chain continues to page {next} after the payload is complete (corrupt?)"
                ));
            }
            page_no = next;
        }
        Ok(())
    }
}

fn is_internal_table(name: &str) -> bool {
    // `get` rather than slicing: the name may not be ASCII.
    name.get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("sqlite_"))
}

/// Read a SQLite varint: up to 9 bytes, 7 bits each for the first eight
/// (high bit = continue), all 8 bits of the ninth.
fn read_varint(bytes: &[u8], mut pos: usize) -> Result<(u64, usize)> {
    let mut value: u64 = 0;
    for i in 0..9 {
        let byte = *bytes.get(pos).ok_or_else(|| {
            Error::ShapeMismatch(
                "sqlite: varint runs past the end of its page (truncated?)".to_string(),
            )
        })?;
        pos += 1;
        if i == 8 {
            value = (value << 8) | byte as u64;
        } else {
            value = (value << 7) | (byte & 0x7F) as u64;
            if byte & 0x80 == 0 {
                break;
            }
            if i == 7 {
                // Eight continuation bytes seen; the ninth (if any) is
                // handled by the i == 8 arm on the next iteration.
                continue;
            }
        }
    }
    Ok((value, pos))
}

/// Decode one record payload into values.
fn parse_record(payload: &[u8]) -> Result<Vec<Value>> {
    if payload.is_empty() {
        return sqlite_err("record payload is empty (corrupt?)");
    }
    let (header_len, mut pos) = read_varint(payload, 0)?;
    let header_len = usize::try_from(header_len).map_err(|_| {
        Error::ShapeMismatch("sqlite: record header is impossibly large".to_string())
    })?;
    if header_len < pos || header_len > payload.len() {
        return sqlite_err(format!(
            "record header length {header_len} does not fit its {}-byte payload (corrupt?)",
            payload.len()
        ));
    }
    let mut serial_types = Vec::new();
    while pos < header_len {
        let (serial_type, next) = read_varint(payload, pos)?;
        if next > header_len {
            return sqlite_err("record header varint overruns the header (corrupt?)");
        }
        serial_types.push(serial_type);
        pos = next;
    }
    let mut body = header_len;
    let mut values = Vec::with_capacity(serial_types.len());
    for serial_type in serial_types {
        let len = match serial_type {
            0 | 8 | 9 => 0,
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            5 => 6,
            6 | 7 => 8,
            10 | 11 => {
                return sqlite_err(format!(
                    "record uses reserved serial type {serial_type} (corrupt?)"
                ))
            }
            n if n % 2 == 0 => usize::try_from((n - 12) / 2).map_err(|_| {
                Error::ShapeMismatch("sqlite: blob value is impossibly large".to_string())
            })?,
            n => usize::try_from((n - 13) / 2).map_err(|_| {
                Error::ShapeMismatch("sqlite: text value is impossibly large".to_string())
            })?,
        };
        if body + len > payload.len() {
            return sqlite_err(format!(
                "record value of {len} bytes runs past its {}-byte payload (corrupt?)",
                payload.len()
            ));
        }
        let raw = &payload[body..body + len];
        let value = match serial_type {
            0 => Value::Null,
            8 => Value::Integer(0),
            9 => Value::Integer(1),
            1..=6 => {
                // Big-endian two's complement, sign-extended.
                let mut n: i64 = if raw[0] & 0x80 != 0 { -1 } else { 0 };
                for &byte in raw {
                    n = (n << 8) | byte as i64;
                }
                Value::Integer(n)
            }
            7 => {
                let mut bits = [0u8; 8];
                bits.copy_from_slice(raw);
                Value::Real(f64::from_bits(u64::from_be_bytes(bits)))
            }
            n if n % 2 == 0 => Value::Blob(raw.to_vec()),
            _ => Value::Text(String::from_utf8(raw.to_vec()).map_err(|_| {
                Error::ShapeMismatch(
                    "sqlite: text value is not valid UTF-8 (database encoding is UTF-8)"
                        .to_string(),
                )
            })?),
        };
        values.push(value);
        body += len;
    }
    if body != payload.len() {
        return sqlite_err(format!(
            "record has {} trailing bytes after its values (corrupt?)",
            payload.len() - body
        ));
    }
    Ok(values)
}

// ------------------------------------------------------- CREATE TABLE parsing

struct ColumnDef {
    name: String,
    rowid_alias: bool,
    /// Literal `DEFAULT` used to pad records older than the column.
    default: Value,
    type_is_integer: bool,
    column_primary_key: bool,
    primary_key_desc: bool,
}

struct ParsedTable {
    columns: Vec<ColumnDef>,
    without_rowid: bool,
    virtual_table: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    /// Bare word (keyword or unquoted identifier), original case.
    Word(String),
    /// Quoted identifier: `"…"`, `` `…` `` or `[…]`.
    Ident(String),
    /// String literal `'…'`.
    Str(String),
    /// Blob literal `X'…'`.
    Blob(Vec<u8>),
    /// Numeric literal, original text.
    Number(String),
    Punct(char),
}

impl Token {
    fn word_upper(&self) -> Option<String> {
        match self {
            Token::Word(w) => Some(w.to_ascii_uppercase()),
            _ => None,
        }
    }

    fn is_word(&self, keyword: &str) -> bool {
        self.word_upper().as_deref() == Some(keyword)
    }

    fn identifier(&self) -> Option<&str> {
        match self {
            Token::Word(w) | Token::Ident(w) => Some(w),
            _ => None,
        }
    }
}

fn tokenize_sql(sql: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = sql.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '-' && chars.get(i + 1) == Some(&'-') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && chars.get(i + 1) == Some(&'*') {
            let start = i;
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            if i + 1 >= chars.len() {
                return sqlite_err(format!(
                    "unterminated /* comment in CREATE TABLE statement at character {start}"
                ));
            }
            i += 2;
        } else if c == '"' || c == '`' {
            // Quoted identifier; a doubled quote is an escaped quote.
            let mut name = String::new();
            i += 1;
            loop {
                match chars.get(i) {
                    None => {
                        return sqlite_err(
                            "unterminated quoted identifier in CREATE TABLE statement",
                        )
                    }
                    Some(&ch) if ch == c => {
                        if chars.get(i + 1) == Some(&c) {
                            name.push(c);
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    Some(&ch) => {
                        name.push(ch);
                        i += 1;
                    }
                }
            }
            tokens.push(Token::Ident(name));
        } else if c == '[' {
            let mut name = String::new();
            i += 1;
            loop {
                match chars.get(i) {
                    None => {
                        return sqlite_err("unterminated [identifier] in CREATE TABLE statement")
                    }
                    Some(']') => {
                        i += 1;
                        break;
                    }
                    Some(&ch) => {
                        name.push(ch);
                        i += 1;
                    }
                }
            }
            tokens.push(Token::Ident(name));
        } else if c == '\'' {
            let mut text = String::new();
            i += 1;
            loop {
                match chars.get(i) {
                    None => {
                        return sqlite_err("unterminated string literal in CREATE TABLE statement")
                    }
                    Some('\'') => {
                        if chars.get(i + 1) == Some(&'\'') {
                            text.push('\'');
                            i += 2;
                        } else {
                            i += 1;
                            break;
                        }
                    }
                    Some(&ch) => {
                        text.push(ch);
                        i += 1;
                    }
                }
            }
            tokens.push(Token::Str(text));
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(|ch| ch.is_ascii_digit()))
        {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
            {
                // Keep an exponent sign inside the number: 1e-5.
                if (chars[i] == 'e' || chars[i] == 'E')
                    && matches!(chars.get(i + 1), Some('+') | Some('-'))
                {
                    i += 1;
                }
                i += 1;
            }
            tokens.push(Token::Number(chars[start..i].iter().collect()));
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '$')
            {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            // Blob literal X'…' — only when the quote is adjacent.
            if word.eq_ignore_ascii_case("x") && chars.get(i) == Some(&'\'') {
                i += 1;
                let hex_start = i;
                while i < chars.len() && chars[i] != '\'' {
                    i += 1;
                }
                if i >= chars.len() {
                    return sqlite_err("unterminated blob literal in CREATE TABLE statement");
                }
                let hex: String = chars[hex_start..i].iter().collect();
                i += 1;
                if hex.len() % 2 != 0 {
                    return sqlite_err(format!(
                        "blob literal X'{hex}' has an odd number of hex digits"
                    ));
                }
                let mut blob = Vec::with_capacity(hex.len() / 2);
                let hex_chars: Vec<char> = hex.chars().collect();
                for pair in hex_chars.chunks(2) {
                    let text: String = pair.iter().collect();
                    let byte = u8::from_str_radix(&text, 16).map_err(|_| {
                        Error::ShapeMismatch(format!(
                            "sqlite: blob literal X'{hex}' is not valid hex"
                        ))
                    })?;
                    blob.push(byte);
                }
                tokens.push(Token::Blob(blob));
            } else {
                tokens.push(Token::Word(word));
            }
        } else {
            tokens.push(Token::Punct(c));
            i += 1;
        }
    }
    Ok(tokens)
}

/// Index of the `)` matching the `(` at `open`, if any.
fn matching_paren(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, token) in tokens.iter().enumerate().skip(open) {
        match token {
            Token::Punct('(') => depth += 1,
            Token::Punct(')') => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split tokens on commas that are not nested in parentheses.
fn split_top_level(tokens: &[Token]) -> Vec<&[Token]> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        match token {
            Token::Punct('(') => depth += 1,
            Token::Punct(')') => depth = depth.saturating_sub(1),
            Token::Punct(',') if depth == 0 => {
                parts.push(&tokens[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&tokens[start..]);
    parts
}

/// Words in `tokens` that sit at parenthesis depth 0, with their index.
fn top_level_words(tokens: &[Token]) -> Vec<(usize, String)> {
    let mut words = Vec::new();
    let mut depth = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        match token {
            Token::Punct('(') => depth += 1,
            Token::Punct(')') => depth = depth.saturating_sub(1),
            _ if depth == 0 => {
                if let Some(word) = token.word_upper() {
                    words.push((i, word));
                }
            }
            _ => {}
        }
    }
    words
}

fn has_word_pair(words: &[(usize, String)], first: &str, second: &str) -> Option<usize> {
    words.windows(2).find_map(|pair| {
        if pair[0].1 == first && pair[1].1 == second {
            Some(pair[1].0)
        } else {
            None
        }
    })
}

/// The literal value of a `DEFAULT …` clause, if it is a simple literal.
/// Expression defaults yield NULL (they are not evaluated).
fn default_literal(rest: &[Token]) -> Value {
    let words = top_level_words(rest);
    let Some(&(default_at, _)) = words.iter().find(|(_, w)| w == "DEFAULT") else {
        return Value::Null;
    };
    literal_value(&rest[default_at + 1..]).unwrap_or(Value::Null)
}

fn literal_value(tokens: &[Token]) -> Option<Value> {
    // Unwrap DEFAULT ((((...)))) iteratively with a depth cap:
    // recursing per paren overflows the stack on a crafted schema.
    let mut tokens = tokens;
    let mut depth = 0usize;
    while matches!(tokens.first(), Some(Token::Punct('('))) {
        depth += 1;
        if depth > 128 {
            return None;
        }
        let close = matching_paren(tokens, 0)?;
        tokens = &tokens[1..close];
    }
    match tokens.first()? {
        Token::Str(s) => Some(Value::Text(s.clone())),
        Token::Blob(b) => Some(Value::Blob(b.clone())),
        Token::Number(n) => parse_number_literal(n, false),
        Token::Punct('-') => match tokens.get(1) {
            Some(Token::Number(n)) => parse_number_literal(n, true),
            _ => None,
        },
        Token::Punct('+') => match tokens.get(1) {
            Some(Token::Number(n)) => parse_number_literal(n, false),
            _ => None,
        },
        Token::Punct('(') => None, // unreachable: unwrapped above
        Token::Word(w) => match w.to_ascii_uppercase().as_str() {
            "TRUE" => Some(Value::Integer(1)),
            "FALSE" => Some(Value::Integer(0)),
            "NULL" => Some(Value::Null),
            _ => None,
        },
        _ => None,
    }
}

fn parse_number_literal(text: &str, negate: bool) -> Option<Value> {
    let cleaned: String = text.chars().filter(|&c| c != '_').collect();
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        let n = i64::from_str_radix(hex, 16).ok()?;
        // -i64::MIN overflows; fall back to Real for that one value.
        return Some(match if negate { n.checked_neg() } else { Some(n) } {
            Some(v) => Value::Integer(v),
            None => Value::Real(-(n as f64)),
        });
    }
    if let Ok(n) = cleaned.parse::<i64>() {
        return Some(match if negate { n.checked_neg() } else { Some(n) } {
            Some(v) => Value::Integer(v),
            None => Value::Real(-(n as f64)),
        });
    }
    let x = cleaned.parse::<f64>().ok()?;
    Some(Value::Real(if negate { -x } else { x }))
}

/// Columns named by a table-level `PRIMARY KEY (…)` constraint, as
/// `(name, is_desc)` pairs, if this definition is such a constraint.
fn table_primary_key(definition: &[Token]) -> Option<Vec<(String, bool)>> {
    let words = top_level_words(definition);
    let key_at = has_word_pair(&words, "PRIMARY", "KEY")?;
    let open = definition
        .iter()
        .enumerate()
        .skip(key_at + 1)
        .find(|(_, t)| **t == Token::Punct('('))
        .map(|(i, _)| i)?;
    let close = matching_paren(definition, open)?;
    let mut columns = Vec::new();
    for item in split_top_level(&definition[open + 1..close]) {
        let name = item.first().and_then(|t| t.identifier())?;
        let desc = item.iter().any(|t| t.is_word("DESC"));
        columns.push((name.to_string(), desc));
    }
    Some(columns)
}

fn is_table_constraint(definition: &[Token]) -> bool {
    let Some(first) = definition.first().and_then(|t| t.word_upper()) else {
        return false; // quoted identifier: a column
    };
    let second = definition.get(1).and_then(|t| t.word_upper());
    match first.as_str() {
        "CONSTRAINT" => true,
        "PRIMARY" => second.as_deref() == Some("KEY"),
        "UNIQUE" | "CHECK" => definition.get(1) == Some(&Token::Punct('(')),
        "FOREIGN" => second.as_deref() == Some("KEY"),
        _ => false,
    }
}

fn parse_column_definition(definition: &[Token]) -> Result<Option<ColumnDef>> {
    let name = definition
        .first()
        .and_then(|t| t.identifier())
        .ok_or_else(|| {
            Error::ShapeMismatch(format!(
                "sqlite: cannot parse column definition starting with {:?} in CREATE TABLE statement",
                definition.first()
            ))
        })?
        .to_string();
    let rest = &definition[1..];
    let words = top_level_words(rest);

    // Generated columns: [GENERATED ALWAYS] AS (expr) [STORED|VIRTUAL].
    // VIRTUAL (the default) columns are not stored in records, so they
    // are omitted to keep columns aligned with row values.
    if words.iter().any(|(_, w)| w == "AS") {
        let stored = words.iter().any(|(_, w)| w == "STORED");
        if !stored {
            return Ok(None);
        }
    }

    // Declared type: the words between the name and the first column
    // constraint, ignoring parenthesised sizes like VARCHAR(10).
    const CONSTRAINT_WORDS: &[&str] = &[
        "PRIMARY",
        "NOT",
        "NULL",
        "UNIQUE",
        "CHECK",
        "DEFAULT",
        "COLLATE",
        "REFERENCES",
        "GENERATED",
        "AS",
        "CONSTRAINT",
        "AUTOINCREMENT",
        "ON",
    ];
    let mut type_words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < rest.len() {
        match &rest[i] {
            Token::Punct('(') => match matching_paren(rest, i) {
                Some(close) => i = close + 1,
                None => break,
            },
            Token::Word(w) => {
                let upper = w.to_ascii_uppercase();
                if CONSTRAINT_WORDS.contains(&upper.as_str()) {
                    break;
                }
                type_words.push(upper);
                i += 1;
            }
            Token::Ident(w) => {
                type_words.push(w.to_ascii_uppercase());
                i += 1;
            }
            _ => break,
        }
    }
    // Only the exact type name INTEGER makes a PRIMARY KEY column the
    // rowid alias; INT, BIGINT, "INTEGER UNSIGNED" etc. do not.
    let type_is_integer = type_words == ["INTEGER"];

    let primary_key_at = has_word_pair(&words, "PRIMARY", "KEY");
    let primary_key_desc = primary_key_at
        .and_then(|at| rest.get(at + 1))
        .is_some_and(|t| t.is_word("DESC"));

    Ok(Some(ColumnDef {
        name,
        rowid_alias: false, // resolved once table constraints are known
        default: default_literal(rest),
        type_is_integer,
        column_primary_key: primary_key_at.is_some(),
        primary_key_desc,
    }))
}

fn parse_create_table(sql: &str) -> Result<ParsedTable> {
    let tokens = tokenize_sql(sql)?;
    let mut pos = 0usize;
    let expect_word = |tokens: &[Token], pos: &mut usize, keyword: &str| -> Result<()> {
        if tokens.get(*pos).is_some_and(|t| t.is_word(keyword)) {
            *pos += 1;
            Ok(())
        } else {
            sqlite_err(format!(
                "expected {keyword} in CREATE TABLE statement, found {:?}",
                tokens.get(*pos)
            ))
        }
    };
    expect_word(&tokens, &mut pos, "CREATE")?;
    if tokens
        .get(pos)
        .is_some_and(|t| t.is_word("TEMP") || t.is_word("TEMPORARY"))
    {
        pos += 1;
    }
    let virtual_table = tokens.get(pos).is_some_and(|t| t.is_word("VIRTUAL"));
    if virtual_table {
        pos += 1;
    }
    expect_word(&tokens, &mut pos, "TABLE")?;
    if tokens.get(pos).is_some_and(|t| t.is_word("IF")) {
        pos += 1;
        expect_word(&tokens, &mut pos, "NOT")?;
        expect_word(&tokens, &mut pos, "EXISTS")?;
    }
    // Table name, possibly schema-qualified.
    if tokens.get(pos).and_then(|t| t.identifier()).is_none() {
        return sqlite_err(format!(
            "expected a table name in CREATE TABLE statement, found {:?}",
            tokens.get(pos)
        ));
    }
    pos += 1;
    if tokens.get(pos) == Some(&Token::Punct('.')) {
        pos += 1;
        if tokens.get(pos).and_then(|t| t.identifier()).is_none() {
            return sqlite_err("expected a table name after '.' in CREATE TABLE statement");
        }
        pos += 1;
    }
    if virtual_table {
        // The parenthesised part holds module arguments, not columns.
        return Ok(ParsedTable {
            columns: Vec::new(),
            without_rowid: false,
            virtual_table: true,
        });
    }
    if tokens.get(pos) != Some(&Token::Punct('(')) {
        return sqlite_err(format!(
            "expected '(' starting the column list in CREATE TABLE statement, found {:?}",
            tokens.get(pos)
        ));
    }
    let open = pos;
    let close = matching_paren(&tokens, open).ok_or_else(|| {
        Error::ShapeMismatch("sqlite: unbalanced parentheses in CREATE TABLE statement".to_string())
    })?;
    let tail_words = top_level_words(&tokens[close + 1..]);
    let without_rowid = has_word_pair(&tail_words, "WITHOUT", "ROWID").is_some();

    let mut columns: Vec<ColumnDef> = Vec::new();
    let mut table_pk: Option<Vec<(String, bool)>> = None;
    for definition in split_top_level(&tokens[open + 1..close]) {
        if definition.is_empty() {
            return sqlite_err("empty column definition in CREATE TABLE statement");
        }
        if is_table_constraint(definition) {
            if let Some(pk) = table_primary_key(definition) {
                table_pk = Some(pk);
            }
            continue;
        }
        if let Some(column) = parse_column_definition(definition)? {
            columns.push(column);
        }
    }
    if columns.is_empty() {
        return sqlite_err("CREATE TABLE statement declares no stored columns");
    }
    // SQLite's default SQLITE_MAX_COLUMN is 2000. Beyond that, the
    // row-padding in read_table (rows x columns) amplifies badly.
    if columns.len() > 2000 {
        return sqlite_err(format!(
            "CREATE TABLE statement declares {} columns (limit 2000)",
            columns.len()
        ));
    }

    // Resolve the rowid alias: a single INTEGER PRIMARY KEY column,
    // declared on the column (but not DESC) or as a one-column table
    // constraint. WITHOUT ROWID tables have no rowid alias.
    if !without_rowid {
        let mut alias: Option<usize> = None;
        for (i, column) in columns.iter().enumerate() {
            if column.column_primary_key && column.type_is_integer && !column.primary_key_desc {
                if alias.is_some() {
                    return sqlite_err(
                        "CREATE TABLE statement declares more than one INTEGER PRIMARY KEY column",
                    );
                }
                alias = Some(i);
            }
        }
        if alias.is_none() {
            if let Some(pk) = &table_pk {
                if pk.len() == 1 && !pk[0].1 {
                    alias = columns
                        .iter()
                        .position(|c| c.type_is_integer && c.name.eq_ignore_ascii_case(&pk[0].0));
                }
            }
        }
        if let Some(i) = alias {
            columns[i].rowid_alias = true;
        }
    }

    Ok(ParsedTable {
        columns,
        without_rowid,
        virtual_table: false,
    })
}
