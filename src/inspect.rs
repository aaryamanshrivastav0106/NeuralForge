type TensorDescriptor = (DtypeInfo, Vec<u64>, (u64, u64));
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;

const MAX_FILE_BYTES: u64 = 1024 * 1024 * 1024 * 1024; // 1 TiB
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB
const MAX_TENSORS: usize = 100_000;
const MAX_SHAPE_RANK: usize = 16;
const MAX_KEY_BYTES: usize = 1_024;
const MAX_DTYPE_BYTES: usize = 32;
const MAX_METADATA_KEYS: usize = 1_024;
const MAX_METADATA_VALUE_BYTES: usize = 1024 * 1024; // 1 MiB
const MAX_TRACKED_SHAPES: usize = 4_096;
const MAX_REPORTED_SHAPES: usize = 32;
const MAX_TRACKED_GROUPS: usize = 4_096;
const MAX_REPORTED_GROUPS: usize = 128;
const MAX_REPORTED_TENSORS: usize = 32;
const MAX_DISPLAY_NAME_CHARS: usize = 128;
const MAX_PREFIX_CHARS: usize = 96;
const HASH_BUF_SIZE: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DtypeInfo {
    name: &'static str,
    byte_width: u64,
    storage_class: &'static str,
}

#[derive(Default)]
struct DistStats {
    tensors: usize,
    elements: u64,
    bytes: u64,
}

#[derive(Default)]
struct GroupStats {
    tensors: usize,
    elements: u64,
    bytes: u64,
    dtypes: BTreeSet<&'static str>,
}

struct TensorRecord {
    name: String,
    layer_prefix: String,
    dtype: &'static str,
    storage_class: &'static str,
    shape: Vec<u64>,
    elements: u64,
    bytes: u64,
    data_offsets: (u64, u64),
}

struct HeaderSummary {
    has_metadata: bool,
    metadata_key_count: usize,
    tensor_count: usize,
    total_elements: u64,
    total_tensor_bytes: u64,
    dtype_stats: BTreeMap<&'static str, DistStats>,
    dtype_meta: BTreeMap<&'static str, DtypeInfo>,
    storage_stats: BTreeMap<&'static str, DistStats>,
    rank_counts: BTreeMap<usize, usize>,
    shape_counts: HashMap<Vec<u64>, (usize, u64)>,
    shape_tracking_capped: bool,
    min_rank: Option<usize>,
    max_rank: Option<usize>,
    min_tensor_elements: Option<u64>,
    max_tensor_elements: Option<u64>,
    zero_element_tensors: usize,
    scalar_tensors: usize,
    layer_groups: BTreeMap<String, GroupStats>,
    layer_groups_tracking_capped: bool,
    untracked_layer_group_tensors: usize,
    largest_tensors: Vec<TensorRecord>,
}

impl HeaderSummary {
    fn new() -> Self {
        Self {
            has_metadata: false,
            metadata_key_count: 0,
            tensor_count: 0,
            total_elements: 0,
            total_tensor_bytes: 0,
            dtype_stats: BTreeMap::new(),
            dtype_meta: BTreeMap::new(),
            storage_stats: BTreeMap::new(),
            rank_counts: BTreeMap::new(),
            shape_counts: HashMap::new(),
            shape_tracking_capped: false,
            min_rank: None,
            max_rank: None,
            min_tensor_elements: None,
            max_tensor_elements: None,
            zero_element_tensors: 0,
            scalar_tensors: 0,
            layer_groups: BTreeMap::new(),
            layer_groups_tracking_capped: false,
            untracked_layer_group_tensors: 0,
            largest_tensors: Vec::new(),
        }
    }
}

struct HeaderParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> HeaderParser<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self, String> {
        let src =
            std::str::from_utf8(bytes).map_err(|_| "safetensors header is not valid UTF-8")?;
        Ok(Self { bytes, src, pos: 0 })
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err("malformed JSON syntax in safetensors header".into())
        }
    }

    fn read_hex4(&mut self) -> Result<u16, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "invalid Unicode escape in header".to_string())?;
        if end > self.bytes.len() {
            return Err("truncated Unicode escape in header".into());
        }
        let slice = &self.bytes[self.pos..end];
        if !slice.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid Unicode escape in header".into());
        }
        let text = &self.src[self.pos..end];
        let val = u16::from_str_radix(text, 16)
            .map_err(|_| "invalid Unicode escape in header".to_string())?;
        self.pos = end;
        Ok(val)
    }

    fn decode_escape(&mut self) -> Result<char, String> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| "unterminated escape sequence in header".to_string())?;
        self.pos += 1;
        match b {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let code = self.read_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    self.expect_byte(b'\\')?;
                    self.expect_byte(b'u')?;
                    let low = self.read_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err("invalid UTF-16 surrogate pair in header".into());
                    }
                    let scalar =
                        0x10000u32 + (((code - 0xD800) as u32) << 10) + ((low - 0xDC00) as u32);
                    char::from_u32(scalar)
                        .ok_or_else(|| "invalid Unicode scalar in header".to_string())
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err("unexpected low UTF-16 surrogate in header".into())
                } else {
                    char::from_u32(code as u32)
                        .ok_or_else(|| "invalid Unicode scalar in header".to_string())
                }
            }
            _ => Err("invalid JSON escape sequence in header".into()),
        }
    }

    fn parse_string_inner(
        &mut self,
        mut out: Option<&mut String>,
        max_bytes: usize,
    ) -> Result<(), String> {
        self.expect_byte(b'"')?;
        let mut run_start = self.pos;
        let mut decoded_len: usize = 0;
        loop {
            let b = self
                .bytes
                .get(self.pos)
                .copied()
                .ok_or_else(|| "unterminated JSON string in header".to_string())?;
            if b == b'"' {
                let slice = &self.src[run_start..self.pos];
                decoded_len
                    .checked_add(slice.len())
                    .filter(|&n| n <= max_bytes)
                    .ok_or_else(|| "JSON string in header exceeds maximum length".to_string())?;
                if let Some(buf) = &mut out {
                    buf.push_str(slice);
                }
                self.pos += 1;
                return Ok(());
            } else if b == b'\\' {
                let slice = &self.src[run_start..self.pos];
                decoded_len = decoded_len
                    .checked_add(slice.len())
                    .filter(|&n| n <= max_bytes)
                    .ok_or_else(|| "JSON string in header exceeds maximum length".to_string())?;
                if let Some(buf) = &mut out {
                    buf.push_str(slice);
                }
                self.pos += 1;
                let ch = self.decode_escape()?;
                decoded_len = decoded_len
                    .checked_add(ch.len_utf8())
                    .filter(|&n| n <= max_bytes)
                    .ok_or_else(|| "JSON string in header exceeds maximum length".to_string())?;
                if let Some(buf) = &mut out {
                    buf.push(ch);
                }
                run_start = self.pos;
            } else if b < 0x20 {
                return Err("unescaped control character in header string".into());
            } else {
                self.pos += 1;
            }
        }
    }

    fn parse_string(&mut self, max_bytes: usize) -> Result<String, String> {
        let mut out = String::new();
        self.parse_string_inner(Some(&mut out), max_bytes)?;
        Ok(out)
    }

    fn skip_string(&mut self, max_bytes: usize) -> Result<(), String> {
        self.parse_string_inner(None, max_bytes)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let first = self
            .peek()
            .ok_or_else(|| "expected non-negative integer in header".to_string())?;
        if first == b'0' {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("leading zero in JSON integer".into());
            }
            return Ok(0);
        }
        if !first.is_ascii_digit() {
            return Err("expected non-negative integer in header".into());
        }
        let mut val: u64 = 0;
        while let Some(b) = self.peek() {
            if !b.is_ascii_digit() {
                break;
            }
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as u64))
                .ok_or_else(|| "integer overflow in header".to_string())?;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_shape(&mut self) -> Result<Vec<u64>, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut dims = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(dims);
        }
        loop {
            if dims.len() >= MAX_SHAPE_RANK {
                return Err("tensor shape rank exceeds maximum".into());
            }
            dims.push(self.parse_u64()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(dims);
                }
                _ => return Err("expected ',' or ']' in tensor shape".into()),
            }
        }
    }

    fn parse_offsets(&mut self) -> Result<(u64, u64), String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let start = self.parse_u64()?;
        self.skip_ws();
        self.expect_byte(b',')?;
        self.skip_ws();
        let end = self.parse_u64()?;
        self.skip_ws();
        self.expect_byte(b']')?;
        Ok((start, end))
    }

    fn parse_metadata(&mut self) -> Result<usize, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(0);
        }
        let mut keys = HashSet::new();
        loop {
            if keys.len() >= MAX_METADATA_KEYS {
                return Err("metadata key count exceeds maximum".into());
            }
            let key = self.parse_string(MAX_KEY_BYTES)?;
            if !keys.insert(key) {
                return Err("duplicate key in __metadata__".into());
            }
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            // Validate JSON string syntax strictly without retaining metadata values.
            self.skip_string(MAX_METADATA_VALUE_BYTES)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(keys.len());
                }
                _ => return Err("expected ',' or '}' in __metadata__".into()),
            }
        }
    }

    fn parse_tensor_descriptor(&mut self) -> Result<TensorDescriptor, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut dtype: Option<DtypeInfo> = None;
        let mut shape: Option<Vec<u64>> = None;
        let mut offsets: Option<(u64, u64)> = None;
        let mut first = true;
        loop {
            if self.peek() == Some(b'}') {
                if !first {
                    return Err("trailing comma in tensor descriptor".into());
                }
                self.pos += 1;
                break;
            }
            first = false;
            let field = self.parse_string(MAX_KEY_BYTES)?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match field.as_str() {
                "dtype" => {
                    if dtype.is_some() {
                        return Err("duplicate dtype field in tensor descriptor".into());
                    }
                    let raw = self.parse_string(MAX_DTYPE_BYTES)?;
                    dtype = Some(parse_dtype(&raw)?);
                }
                "shape" => {
                    if shape.is_some() {
                        return Err("duplicate shape field in tensor descriptor".into());
                    }
                    shape = Some(self.parse_shape()?);
                }
                "data_offsets" => {
                    if offsets.is_some() {
                        return Err("duplicate data_offsets field in tensor descriptor".into());
                    }
                    offsets = Some(self.parse_offsets()?);
                }
                _ => return Err("unexpected field in tensor descriptor".into()),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in tensor descriptor".into()),
            }
        }
        Ok((
            dtype.ok_or_else(|| "missing dtype field in tensor descriptor".to_string())?,
            shape.ok_or_else(|| "missing shape field in tensor descriptor".to_string())?,
            offsets.ok_or_else(|| "missing data_offsets field in tensor descriptor".to_string())?,
        ))
    }
}

fn parse_dtype(raw: &str) -> Result<DtypeInfo, String> {
    let info = match raw {
        "BOOL" => DtypeInfo {
            name: "BOOL",
            byte_width: 1,
            storage_class: "bool",
        },
        "U8" => DtypeInfo {
            name: "U8",
            byte_width: 1,
            storage_class: "unsigned_int",
        },
        "I8" => DtypeInfo {
            name: "I8",
            byte_width: 1,
            storage_class: "signed_int",
        },
        "F8_E5M2" => DtypeInfo {
            name: "F8_E5M2",
            byte_width: 1,
            storage_class: "float",
        },
        "F8_E4M3" => DtypeInfo {
            name: "F8_E4M3",
            byte_width: 1,
            storage_class: "float",
        },
        "F8_E8M0" => DtypeInfo {
            name: "F8_E8M0",
            byte_width: 1,
            storage_class: "float",
        },
        "U16" => DtypeInfo {
            name: "U16",
            byte_width: 2,
            storage_class: "unsigned_int",
        },
        "I16" => DtypeInfo {
            name: "I16",
            byte_width: 2,
            storage_class: "signed_int",
        },
        "F16" => DtypeInfo {
            name: "F16",
            byte_width: 2,
            storage_class: "float",
        },
        "BF16" => DtypeInfo {
            name: "BF16",
            byte_width: 2,
            storage_class: "float",
        },
        "U32" => DtypeInfo {
            name: "U32",
            byte_width: 4,
            storage_class: "unsigned_int",
        },
        "I32" => DtypeInfo {
            name: "I32",
            byte_width: 4,
            storage_class: "signed_int",
        },
        "F32" => DtypeInfo {
            name: "F32",
            byte_width: 4,
            storage_class: "float",
        },
        "U64" => DtypeInfo {
            name: "U64",
            byte_width: 8,
            storage_class: "unsigned_int",
        },
        "I64" => DtypeInfo {
            name: "I64",
            byte_width: 8,
            storage_class: "signed_int",
        },
        "F64" => DtypeInfo {
            name: "F64",
            byte_width: 8,
            storage_class: "float",
        },
        "C64" => DtypeInfo {
            name: "C64",
            byte_width: 8,
            storage_class: "complex",
        },
        _ => return Err("unsupported or invalid tensor dtype".into()),
    };
    Ok(info)
}

fn checked_shape_elements(shape: &[u64]) -> Result<u64, String> {
    let mut elements: u64 = 1;
    for &dim in shape {
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| "tensor shape element count overflow".to_string())?;
    }
    Ok(elements)
}

fn sanitize_display(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    let mut truncated = false;
    let keep = max_chars.saturating_sub(3);
    for ch in text.chars() {
        let safe = if ch.is_control() { '?' } else { ch };
        if count < max_chars {
            out.push(safe);
            count += 1;
        } else {
            truncated = true;
            break;
        }
    }
    if truncated {
        if max_chars >= 3 {
            let trimmed: String = out.chars().take(keep).collect();
            return format!("{trimmed}...");
        }
        return out;
    }
    out
}

fn extract_layer_prefix(name: &str) -> String {
    let sep = if name.contains('.') {
        '.'
    } else if name.contains('/') {
        '/'
    } else {
        return "(root)".to_string();
    };
    let parts: Vec<&str> = name.split(sep).collect();
    if let Some(idx) = parts
        .iter()
        .position(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return sanitize_display(&parts[..=idx].join(&sep.to_string()), MAX_PREFIX_CHARS);
    }
    if parts.len() >= 2 {
        let prefix = parts[..parts.len() - 1].join(&sep.to_string());
        if prefix.is_empty() {
            "(root)".to_string()
        } else {
            sanitize_display(&prefix, MAX_PREFIX_CHARS)
        }
    } else {
        "(root)".to_string()
    }
}

fn byte_share(part: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let raw = part as f64 / total as f64;
    if raw.is_finite() {
        ((raw * 1_000_000.0).round() / 1_000_000.0).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn push_largest(top: &mut Vec<TensorRecord>, candidate: TensorRecord) {
    if top.len() < MAX_REPORTED_TENSORS {
        top.push(candidate);
        top.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        return;
    }
    let should_replace = top.last().is_some_and(|last| {
        candidate.bytes > last.bytes
            || (candidate.bytes == last.bytes && candidate.name < last.name)
    });
    if should_replace {
        top.pop();
        top.push(candidate);
        top.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    }
}

fn parse_and_validate_header(header_bytes: &[u8], data_len: u64) -> Result<HeaderSummary, String> {
    let mut parser = HeaderParser::new(header_bytes)?;
    parser.skip_ws();
    parser.expect_byte(b'{')?;
    parser.skip_ws();

    let mut summary = HeaderSummary::new();
    let mut seen_keys = HashSet::new();
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut first = true;

    loop {
        if parser.peek() == Some(b'}') {
            if !first {
                return Err("trailing comma in safetensors header".into());
            }
            parser.pos += 1;
            break;
        }
        first = false;
        let key = parser.parse_string(MAX_KEY_BYTES)?;
        if key.is_empty() {
            return Err("empty key in safetensors header".into());
        }
        if !seen_keys.insert(key.clone()) {
            return Err("duplicate key in safetensors header".into());
        }
        parser.skip_ws();
        parser.expect_byte(b':')?;
        parser.skip_ws();

        if key == "__metadata__" {
            summary.has_metadata = true;
            summary.metadata_key_count = parser.parse_metadata()?;
        } else {
            if summary.tensor_count >= MAX_TENSORS {
                return Err("tensor count exceeds maximum".into());
            }
            let (dtype, shape, (start, end)) = parser.parse_tensor_descriptor()?;
            if end < start {
                return Err("tensor data_offsets end precedes start".into());
            }
            if end > data_len {
                return Err("tensor data_offsets exceed file data length".into());
            }
            let elements = checked_shape_elements(&shape)?;
            let expected_bytes = elements
                .checked_mul(dtype.byte_width)
                .ok_or_else(|| "tensor byte size overflow".to_string())?;
            let span_bytes = end - start;
            if span_bytes != expected_bytes {
                return Err("tensor data_offsets length does not match shape and dtype".into());
            }

            summary.tensor_count += 1;
            summary.total_elements = summary
                .total_elements
                .checked_add(elements)
                .ok_or_else(|| "total element count overflow".to_string())?;
            summary.total_tensor_bytes = summary
                .total_tensor_bytes
                .checked_add(span_bytes)
                .ok_or_else(|| "total tensor byte count overflow".to_string())?;

            let d_entry = summary.dtype_stats.entry(dtype.name).or_default();
            d_entry.tensors += 1;
            d_entry.elements = d_entry
                .elements
                .checked_add(elements)
                .ok_or_else(|| "dtype element count overflow".to_string())?;
            d_entry.bytes = d_entry
                .bytes
                .checked_add(span_bytes)
                .ok_or_else(|| "dtype byte count overflow".to_string())?;
            summary.dtype_meta.entry(dtype.name).or_insert(dtype);

            let s_entry = summary
                .storage_stats
                .entry(dtype.storage_class)
                .or_default();
            s_entry.tensors += 1;
            s_entry.elements = s_entry
                .elements
                .checked_add(elements)
                .ok_or_else(|| "storage class element count overflow".to_string())?;
            s_entry.bytes = s_entry
                .bytes
                .checked_add(span_bytes)
                .ok_or_else(|| "storage class byte count overflow".to_string())?;

            let rank = shape.len();
            *summary.rank_counts.entry(rank).or_insert(0) += 1;
            summary.min_rank = Some(summary.min_rank.map_or(rank, |m| m.min(rank)));
            summary.max_rank = Some(summary.max_rank.map_or(rank, |m| m.max(rank)));
            summary.min_tensor_elements = Some(
                summary
                    .min_tensor_elements
                    .map_or(elements, |m| m.min(elements)),
            );
            summary.max_tensor_elements = Some(
                summary
                    .max_tensor_elements
                    .map_or(elements, |m| m.max(elements)),
            );
            if elements == 0 {
                summary.zero_element_tensors += 1;
            }
            if rank == 0 {
                summary.scalar_tensors += 1;
            }

            if let Some(existing) = summary.shape_counts.get_mut(&shape) {
                existing.0 += 1;
            } else if summary.shape_counts.len() < MAX_TRACKED_SHAPES {
                summary.shape_counts.insert(shape.clone(), (1, elements));
            } else {
                summary.shape_tracking_capped = true;
            }

            let prefix = extract_layer_prefix(&key);
            if let Some(group) = summary.layer_groups.get_mut(&prefix) {
                group.tensors += 1;
                group.elements = group
                    .elements
                    .checked_add(elements)
                    .ok_or_else(|| "layer group element count overflow".to_string())?;
                group.bytes = group
                    .bytes
                    .checked_add(span_bytes)
                    .ok_or_else(|| "layer group byte count overflow".to_string())?;
                group.dtypes.insert(dtype.name);
            } else if summary.layer_groups.len() < MAX_TRACKED_GROUPS {
                let mut group = GroupStats {
                    tensors: 1,
                    elements,
                    bytes: span_bytes,
                    dtypes: BTreeSet::new(),
                };
                group.dtypes.insert(dtype.name);
                summary.layer_groups.insert(prefix.clone(), group);
            } else {
                summary.layer_groups_tracking_capped = true;
                summary.untracked_layer_group_tensors += 1;
            }

            let maybe_largest = summary.largest_tensors.len() < MAX_REPORTED_TENSORS
                || summary
                    .largest_tensors
                    .last()
                    .is_some_and(|last| span_bytes >= last.bytes);
            if maybe_largest {
                push_largest(
                    &mut summary.largest_tensors,
                    TensorRecord {
                        name: sanitize_display(&key, MAX_DISPLAY_NAME_CHARS),
                        layer_prefix: prefix,
                        dtype: dtype.name,
                        storage_class: dtype.storage_class,
                        shape,
                        elements,
                        bytes: span_bytes,
                        data_offsets: (start, end),
                    },
                );
            }

            spans.push((start, end));
        }

        parser.skip_ws();
        match parser.peek() {
            Some(b',') => {
                parser.pos += 1;
                parser.skip_ws();
            }
            Some(b'}') => {
                parser.pos += 1;
                break;
            }
            _ => return Err("expected ',' or '}' in safetensors header".into()),
        }
    }

    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("unexpected trailing bytes after safetensors header JSON".into());
    }

    // Verify contiguous non-overlapping coverage of the entire tensor data buffer.
    spans.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut cursor: u64 = 0;
    for (start, end) in spans {
        if start < cursor {
            return Err("overlapping tensor data_offsets detected".into());
        }
        if start > cursor {
            return Err("gap detected in tensor data_offsets".into());
        }
        cursor = end;
    }
    if cursor != data_len {
        return Err("trailing unreferenced bytes after tensor data".into());
    }

    Ok(summary)
}

fn finish_hex(hasher: Sha256) -> String {
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        write!(&mut hex, "{byte:02x}").unwrap();
    }
    hex
}

fn build_report(
    summary: HeaderSummary,
    file_bytes: u64,
    header_bytes: u64,
    data_bytes: u64,
    sha256: String,
) -> Value {
    let mut dtype_distribution = Map::new();
    let mut int_dtypes = Vec::new();
    let mut signed_int_tensors = 0usize;
    let mut unsigned_int_tensors = 0usize;
    let mut total_int_elements = 0u64;
    let mut total_int_bytes = 0u64;

    for (name, stats) in &summary.dtype_stats {
        let meta = summary.dtype_meta[name];
        if meta.storage_class == "signed_int" {
            signed_int_tensors += stats.tensors;
            total_int_elements += stats.elements;
            total_int_bytes += stats.bytes;
            int_dtypes.push(*name);
        } else if meta.storage_class == "unsigned_int" {
            unsigned_int_tensors += stats.tensors;
            total_int_elements += stats.elements;
            total_int_bytes += stats.bytes;
            int_dtypes.push(*name);
        }
        dtype_distribution.insert(
            (*name).to_string(),
            json!({
                "tensors": stats.tensors,
                "elements": stats.elements,
                "bytes": stats.bytes,
                "byte_share": byte_share(stats.bytes, data_bytes),
                "element_bytes": meta.byte_width,
                "storage_class": meta.storage_class,
            }),
        );
    }

    let mut storage_distribution = Map::new();
    for (class, stats) in &summary.storage_stats {
        storage_distribution.insert(
            (*class).to_string(),
            json!({
                "tensors": stats.tensors,
                "elements": stats.elements,
                "bytes": stats.bytes,
                "byte_share": byte_share(stats.bytes, data_bytes),
            }),
        );
    }

    let total_int_tensors = signed_int_tensors + unsigned_int_tensors;

    let mut rank_distribution = Map::new();
    for (rank, count) in &summary.rank_counts {
        rank_distribution.insert(rank.to_string(), json!(count));
    }

    let mut shapes_vec: Vec<(Vec<u64>, usize, u64)> = summary
        .shape_counts
        .into_iter()
        .map(|(shape, (count, elements))| (shape, count, elements))
        .collect();
    shapes_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let unique_shapes_tracked = shapes_vec.len();
    let top_shapes_truncated =
        shapes_vec.len() > MAX_REPORTED_SHAPES || summary.shape_tracking_capped;
    shapes_vec.truncate(MAX_REPORTED_SHAPES);
    let top_shapes: Vec<Value> = shapes_vec
        .into_iter()
        .map(|(shape, tensors, elements)| {
            json!({
                "shape": shape,
                "tensors": tensors,
                "elements": elements,
            })
        })
        .collect();

    let mut groups_vec: Vec<(String, GroupStats)> = summary.layer_groups.into_iter().collect();
    groups_vec.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then_with(|| a.0.cmp(&b.0)));
    let layer_group_count = groups_vec.len();
    let layer_groups_truncated =
        groups_vec.len() > MAX_REPORTED_GROUPS || summary.layer_groups_tracking_capped;
    groups_vec.truncate(MAX_REPORTED_GROUPS);
    let layer_groups: Vec<Value> = groups_vec
        .into_iter()
        .map(|(prefix, g)| {
            let dtypes: Vec<&str> = g.dtypes.iter().copied().collect();
            json!({
                "prefix": prefix,
                "tensors": g.tensors,
                "elements": g.elements,
                "bytes": g.bytes,
                "dtypes": dtypes,
            })
        })
        .collect();

    let largest_tensors_truncated = summary.tensor_count > summary.largest_tensors.len();
    let largest_tensors: Vec<Value> = summary
        .largest_tensors
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "layer_prefix": t.layer_prefix,
                "dtype": t.dtype,
                "storage_class": t.storage_class,
                "shape": t.shape,
                "elements": t.elements,
                "bytes": t.bytes,
                "data_offsets": [t.data_offsets.0, t.data_offsets.1],
            })
        })
        .collect();

    json!({
        "format": "safetensors",
        "schema_version": 1,
        "file_bytes": file_bytes,
        "header_bytes": header_bytes,
        "data_bytes": data_bytes,
        "sha256": sha256,
        "metadata": {
            "present": summary.has_metadata,
            "key_count": summary.metadata_key_count,
        },
        "tensor_count": summary.tensor_count,
        "total_elements": summary.total_elements,
        "total_tensor_bytes": summary.total_tensor_bytes,
        "dtype_distribution": dtype_distribution,
        "storage_distribution": storage_distribution,
        "integer_storage": {
            "has_integer_storage": total_int_tensors > 0,
            "signed_int_tensors": signed_int_tensors,
            "unsigned_int_tensors": unsigned_int_tensors,
            "total_int_tensors": total_int_tensors,
            "total_int_elements": total_int_elements,
            "total_int_bytes": total_int_bytes,
            "byte_share": byte_share(total_int_bytes, data_bytes),
            "dtypes": int_dtypes,
        },
        "shape_summary": {
            "unique_shapes_tracked": unique_shapes_tracked,
            "shape_tracking_capped": summary.shape_tracking_capped,
            "top_shapes_truncated": top_shapes_truncated,
            "min_rank": summary.min_rank,
            "max_rank": summary.max_rank,
            "min_tensor_elements": summary.min_tensor_elements,
            "max_tensor_elements": summary.max_tensor_elements,
            "zero_element_tensors": summary.zero_element_tensors,
            "scalar_tensors": summary.scalar_tensors,
            "rank_distribution": rank_distribution,
            "top_shapes": top_shapes,
        },
        "layer_group_count": layer_group_count,
        "layer_groups_tracking_capped": summary.layer_groups_tracking_capped,
        "untracked_layer_group_tensors": summary.untracked_layer_group_tensors,
        "layer_groups_truncated": layer_groups_truncated,
        "layer_groups": layer_groups,
        "largest_tensors_truncated": largest_tensors_truncated,
        "largest_tensors": largest_tensors,
        "limits": {
            "max_file_bytes": MAX_FILE_BYTES,
            "max_header_bytes": MAX_HEADER_BYTES,
            "max_tensors": MAX_TENSORS,
            "max_shape_rank": MAX_SHAPE_RANK,
            "max_key_bytes": MAX_KEY_BYTES,
            "max_metadata_keys": MAX_METADATA_KEYS,
            "max_metadata_value_bytes": MAX_METADATA_VALUE_BYTES,
            "max_tracked_shapes": MAX_TRACKED_SHAPES,
            "max_reported_shapes": MAX_REPORTED_SHAPES,
            "max_tracked_groups": MAX_TRACKED_GROUPS,
            "max_reported_groups": MAX_REPORTED_GROUPS,
            "max_reported_tensors": MAX_REPORTED_TENSORS,
            "max_display_name_chars": MAX_DISPLAY_NAME_CHARS,
            "max_prefix_chars": MAX_PREFIX_CHARS,
        },
    })
}

/// Inspect a local Safetensors weight file without loading tensor weights into memory.
///
/// Validates the bounded JSON header (rejecting duplicate keys, unknown dtypes,
/// invalid shapes/overflow, gaps, overlaps, and trailing bytes), summarizes tensor
/// distributions and layer prefixes, and computes a streaming whole-file SHA-256.
pub fn inspect(path: &Path) -> Result<Value, String> {
    let mut file = File::open(path).map_err(|e| format!("unable to open file ({:?})", e.kind()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("unable to read file metadata ({:?})", e.kind()))?;
    if !meta.is_file() {
        return Err("expected a regular safetensors file".into());
    }
    let file_size = meta.len();
    if file_size < 8 {
        return Err("safetensors file too small: missing 8-byte header length".into());
    }
    if file_size > MAX_FILE_BYTES {
        return Err("safetensors file exceeds maximum supported size".into());
    }

    let mut hasher = Sha256::new();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("failed to read header length ({:?})", e.kind()))?;
    hasher.update(&len_buf[..]);

    let header_len = u64::from_le_bytes(len_buf);
    if header_len < 2 {
        return Err("safetensors header length is too small".into());
    }
    if header_len > MAX_HEADER_BYTES {
        return Err("safetensors header exceeds maximum allowed size".into());
    }
    let header_end = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header length overflow".to_string())?;
    if header_end > file_size {
        return Err("safetensors header length exceeds file size".into());
    }
    let data_len = file_size - header_end;

    let mut header_buf = vec![0u8; header_len as usize];
    file.read_exact(&mut header_buf)
        .map_err(|e| format!("failed to read safetensors header ({:?})", e.kind()))?;
    hasher.update(&header_buf[..]);

    let summary = parse_and_validate_header(&header_buf, data_len)?;
    drop(header_buf);

    let mut streamed_data_bytes: u64 = 0;
    let mut buf = vec![0u8; HASH_BUF_SIZE];
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("failed to read safetensors data ({:?})", e.kind())),
        };
        streamed_data_bytes = streamed_data_bytes
            .checked_add(n as u64)
            .ok_or_else(|| "file size overflow".to_string())?;
        if streamed_data_bytes > data_len {
            return Err("safetensors file grew during inspection".into());
        }
        hasher.update(&buf[..n]);
    }
    if streamed_data_bytes != data_len {
        return Err("safetensors file truncated during inspection".into());
    }

    let sha256 = finish_hex(hasher);
    Ok(build_report(
        summary, file_size, header_len, data_len, sha256,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "neuralforge_inspect_test_{}_{}_{}.safetensors",
                std::process::id(),
                id,
                tag
            ));
            std::fs::write(&path, bytes).expect("write test fixture");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn build_safetensors(header: &[u8], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + header.len() + data.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header);
        out.extend_from_slice(data);
        out
    }

    fn expected_sha256(bytes: &[u8]) -> String {
        let mut hex = String::with_capacity(64);
        for b in Sha256::digest(bytes) {
            write!(&mut hex, "{b:02x}").unwrap();
        }
        hex
    }

    #[test]
    fn valid_mixed_dtypes_integer_storage_grouping_and_sha256() {
        let header = br#"{
            "__metadata__": {"author": "secret_author_value", "source": "/secret/local/path"},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [12, 28]},
            "model.layers.0.scale": {"dtype": "I8", "shape": [4], "data_offsets": [0, 4]},
            "model.layers.1.flags": {"dtype": "U8", "shape": [2], "data_offsets": [4, 6]},
            "lm_head.weight": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [6, 10]},
            "scalar.one": {"dtype": "F16", "shape": [], "data_offsets": [10, 12]},
            "empty.buf": {"dtype": "F32", "shape": [0, 4], "data_offsets": [28, 28]}
        }   "#;
        let data = [7u8; 28];
        let raw = build_safetensors(header, &data);
        let file = TempFile::new("valid_mixed", &raw);

        let report = inspect(file.path()).expect("valid fixture should inspect");
        assert_eq!(report["format"], "safetensors");
        assert_eq!(report["file_bytes"], raw.len() as u64);
        assert_eq!(report["header_bytes"], header.len() as u64);
        assert_eq!(report["data_bytes"], 28);
        assert_eq!(report["sha256"], expected_sha256(&raw));
        assert_eq!(report["metadata"], json!({"present": true, "key_count": 2}));
        assert_eq!(report["tensor_count"], 6);
        assert_eq!(report["total_elements"], 13);
        assert_eq!(report["total_tensor_bytes"], 28);

        assert_eq!(report["storage_distribution"]["float"]["tensors"], 4);
        assert_eq!(report["storage_distribution"]["float"]["bytes"], 22);
        assert_eq!(report["storage_distribution"]["signed_int"]["tensors"], 1);
        assert_eq!(report["storage_distribution"]["unsigned_int"]["tensors"], 1);

        assert_eq!(report["integer_storage"]["has_integer_storage"], true);
        assert_eq!(report["integer_storage"]["signed_int_tensors"], 1);
        assert_eq!(report["integer_storage"]["unsigned_int_tensors"], 1);
        assert_eq!(report["integer_storage"]["total_int_tensors"], 2);
        assert_eq!(report["integer_storage"]["total_int_elements"], 6);
        assert_eq!(report["integer_storage"]["total_int_bytes"], 6);
        assert_eq!(report["integer_storage"]["dtypes"], json!(["I8", "U8"]));

        assert_eq!(report["shape_summary"]["scalar_tensors"], 1);
        assert_eq!(report["shape_summary"]["zero_element_tensors"], 1);
        assert_eq!(report["shape_summary"]["min_rank"], 0);
        assert_eq!(report["shape_summary"]["max_rank"], 2);
        assert_eq!(report["shape_summary"]["min_tensor_elements"], 0);
        assert_eq!(report["shape_summary"]["max_tensor_elements"], 4);
        assert_eq!(
            report["shape_summary"]["rank_distribution"],
            json!({"0": 1, "1": 2, "2": 3})
        );

        assert_eq!(report["layer_group_count"], 5);
        assert_eq!(report["layer_groups_truncated"], false);
        assert_eq!(report["layer_groups"][0]["prefix"], "model.layers.0");
        assert_eq!(report["layer_groups"][0]["tensors"], 2);
        assert_eq!(report["layer_groups"][0]["bytes"], 20);
        assert_eq!(report["layer_groups"][0]["dtypes"], json!(["F32", "I8"]));

        let rendered = report.to_string();
        assert!(!rendered.contains("secret_author_value"));
        assert!(!rendered.contains("/secret/local/path"));
        assert!(!rendered.contains("\"author\""));
        assert!(!rendered.contains("neuralforge_inspect_test_"));
        assert!(!rendered.contains("valid_mixed"));
        let lower = rendered.to_ascii_lowercase();
        assert!(!lower.contains("quantiz"));
        assert!(!lower.contains("quality"));
    }

    #[test]
    fn valid_empty_header_zero_data() {
        let raw = build_safetensors(b"{}", &[]);
        let file = TempFile::new("empty_valid", &raw);
        let report = inspect(file.path()).expect("empty header with zero data is valid");
        assert_eq!(report["tensor_count"], 0);
        assert_eq!(report["total_elements"], 0);
        assert_eq!(report["total_tensor_bytes"], 0);
        assert_eq!(
            report["metadata"],
            json!({"present": false, "key_count": 0})
        );
        assert_eq!(report["integer_storage"]["has_integer_storage"], false);
        assert_eq!(report["shape_summary"]["min_rank"], Value::Null);
        assert_eq!(report["shape_summary"]["max_rank"], Value::Null);
        assert_eq!(report["sha256"], expected_sha256(&raw));
    }

    #[test]
    fn rejects_corrupt_lengths_and_non_file() {
        let too_short = TempFile::new("too_short", &[1, 2, 3]);
        assert!(inspect(too_short.path()).is_err());

        let zero_len = TempFile::new("zero_len", &0u64.to_le_bytes());
        assert!(inspect(zero_len.path()).is_err());

        let one_len = TempFile::new("one_len", &[1, 0, 0, 0, 0, 0, 0, 0, b'{']);
        assert!(inspect(one_len.path()).is_err());

        let mut past_eof = (100u64).to_le_bytes().to_vec();
        past_eof.extend_from_slice(b"{}");
        let past_eof_file = TempFile::new("past_eof", &past_eof);
        assert!(inspect(past_eof_file.path()).is_err());

        let mut too_big_hdr = (MAX_HEADER_BYTES + 1).to_le_bytes().to_vec();
        too_big_hdr.extend_from_slice(b"{}");
        let too_big_file = TempFile::new("too_big_hdr", &too_big_hdr);
        assert!(inspect(too_big_file.path()).is_err());

        assert!(inspect(&std::env::temp_dir()).is_err());

        let missing = std::env::temp_dir().join("neuralforge_definitely_missing_999999.st");
        let err = inspect(&missing).unwrap_err();
        assert!(!err.contains("neuralforge_definitely_missing_999999"));
    }

    #[test]
    fn rejects_offsets_gaps_overlaps_and_trailing_bytes() {
        let cases: &[(&str, &[u8], &[u8])] = &[
            (
                "reversed",
                br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#,
                &[0u8; 8],
            ),
            (
                "wrong_span",
                br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                &[0u8; 4],
            ),
            (
                "gap",
                br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
                &[0u8; 12],
            ),
            (
                "overlap",
                br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
                &[0u8; 12],
            ),
            (
                "trailing_data",
                br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                &[0u8; 8],
            ),
            (
                "offset_past_eof",
                br#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
                &[0u8; 8],
            ),
            ("empty_with_data", b"{}", &[0u8; 4]),
        ];

        for (tag, hdr, data) in cases {
            let file = TempFile::new(tag, &build_safetensors(hdr, data));
            assert!(inspect(file.path()).is_err(), "expected failure for {tag}");
        }
    }

    #[test]
    fn rejects_duplicate_keys_and_malformed_json() {
        let cases: &[(&str, &[u8], &[u8])] = &[
            (
                "dup_tensor",
                br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                &[0u8; 2],
            ),
            (
                "dup_escaped_tensor",
                br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"\u0061":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                &[0u8; 2],
            ),
            (
                "dup_metadata",
                br#"{"__metadata__":{"k":"1","k":"2"}}"#,
                &[],
            ),
            (
                "dup_field",
                br#"{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            (
                "unknown_field",
                br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":1}}"#,
                &[0u8; 1],
            ),
            (
                "missing_offsets",
                br#"{"a":{"dtype":"U8","shape":[1]}}"#,
                &[],
            ),
            (
                "non_string_metadata",
                br#"{"__metadata__":{"k":123}}"#,
                &[],
            ),
            ("trailing_garbage", b"{} x", &[]),
            (
                "trailing_comma",
                br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},}"#,
                &[0u8; 1],
            ),
            ("bad_utf8", b"{\xff}", &[]),
            (
                "lone_surrogate",
                br#"{"__metadata__":{"k":"\uD800"}}"#,
                &[],
            ),
            (
                "neg_shape",
                br#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            (
                "float_shape",
                br#"{"a":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            (
                "leading_zero_offset",
                br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[00,1]}}"#,
                &[0u8; 1],
            ),
        ];

        for (tag, hdr, data) in cases {
            let file = TempFile::new(tag, &build_safetensors(hdr, data));
            assert!(inspect(file.path()).is_err(), "expected failure for {tag}");
        }
    }

    #[test]
    fn rejects_invalid_dtype_and_shape_overflow() {
        let cases: &[(&str, &[u8])] = &[
            (
                "bad_dtype_q4",
                br#"{"a":{"dtype":"Q4_K_M","shape":[1],"data_offsets":[0,1]}}"#,
            ),
            (
                "bad_dtype_case",
                br#"{"a":{"dtype":"f32","shape":[1],"data_offsets":[0,4]}}"#,
            ),
            (
                "shape_mul_overflow",
                br#"{"a":{"dtype":"U8","shape":[4294967296,4294967296],"data_offsets":[0,0]}}"#,
            ),
            (
                "byte_mul_overflow",
                br#"{"a":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}}"#,
            ),
            (
                "zero_after_overflow",
                br#"{"a":{"dtype":"U8","shape":[18446744073709551615,2,0],"data_offsets":[0,0]}}"#,
            ),
            (
                "empty_key",
                br#"{"":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
            ),
            (
                "too_many_dims",
                br#"{"a":{"dtype":"U8","shape":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"data_offsets":[0,1]}}"#,
            ),
        ];

        for (tag, hdr) in cases {
            let file = TempFile::new(tag, &build_safetensors(hdr, &[]));
            assert!(inspect(file.path()).is_err(), "expected failure for {tag}");
        }
    }

    #[test]
    fn caps_reported_groups_shapes_and_tensors() {
        let mut entries = Vec::new();
        let mut offset = 0usize;
        for i in 0..135usize {
            let dim = if i < 35 { i + 1 } else { 1 };
            let end = offset + dim;
            entries.push(format!(
                "\"g{i}.w\":{{\"dtype\":\"U8\",\"shape\":[{dim}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        let header = format!("{{{}}}", entries.join(","));
        let data = vec![0u8; offset];
        let file = TempFile::new("caps", &build_safetensors(header.as_bytes(), &data));

        let report = inspect(file.path()).expect("capped fixture should inspect");
        assert_eq!(report["tensor_count"], 135);
        assert_eq!(report["layer_group_count"], 135);
        assert_eq!(report["layer_groups_truncated"], true);
        assert_eq!(report["layer_groups"].as_array().unwrap().len(), 128);
        assert_eq!(report["largest_tensors_truncated"], true);
        assert_eq!(report["largest_tensors"].as_array().unwrap().len(), 32);
        assert_eq!(report["shape_summary"]["unique_shapes_tracked"], 35);
        assert_eq!(report["shape_summary"]["top_shapes_truncated"], true);
        assert_eq!(
            report["shape_summary"]["top_shapes"]
                .as_array()
                .unwrap()
                .len(),
            32
        );
    }

    #[test]
    fn verifies_all_accepted_dtypes() {
        let dtypes = [
            ("BOOL", 1u64, "bool"),
            ("U8", 1, "unsigned_int"),
            ("I8", 1, "signed_int"),
            ("F8_E5M2", 1, "float"),
            ("F8_E4M3", 1, "float"),
            ("F8_E8M0", 1, "float"),
            ("U16", 2, "unsigned_int"),
            ("I16", 2, "signed_int"),
            ("F16", 2, "float"),
            ("BF16", 2, "float"),
            ("U32", 4, "unsigned_int"),
            ("I32", 4, "signed_int"),
            ("F32", 4, "float"),
            ("U64", 8, "unsigned_int"),
            ("I64", 8, "signed_int"),
            ("F64", 8, "float"),
            ("C64", 8, "complex"),
        ];
        let mut entries = Vec::new();
        let mut offset = 0u64;
        for (name, width, _) in dtypes {
            let end = offset + width;
            entries.push(format!(
                "\"t.{name}\":{{\"dtype\":\"{name}\",\"shape\":[],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        let header = format!("{{{}}}", entries.join(","));
        let data = vec![0u8; offset as usize];
        let file = TempFile::new("all_dtypes", &build_safetensors(header.as_bytes(), &data));

        let report = inspect(file.path()).expect("all accepted dtypes should succeed");
        assert_eq!(report["tensor_count"], dtypes.len());
        assert_eq!(report["total_tensor_bytes"], offset);
        for (name, width, class) in dtypes {
            assert_eq!(report["dtype_distribution"][name]["element_bytes"], width);
            assert_eq!(report["dtype_distribution"][name]["storage_class"], class);
        }
        assert_eq!(report["integer_storage"]["signed_int_tensors"], 4);
        assert_eq!(report["integer_storage"]["unsigned_int_tensors"], 4);
        assert_eq!(report["integer_storage"]["total_int_tensors"], 8);
    }
}
