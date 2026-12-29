# Safetensors Inspection Module (`src/inspect.rs`)

Offline, read-only Safetensors weight file inspector for NeuralForge. Uses only `std`, `serde_json`, and `sha2`.

## Public API

```rust
pub fn inspect(path: &std::path::Path) -> Result<serde_json::Value, String>
```

- Opens `path` read-only and verifies it is a regular file via the open handle metadata.
- Never loads tensor weight data into memory.
- Reads the 8-byte little-endian header length and bounded UTF-8 JSON header, validates structure strictly, drops the header buffer, then streams remaining data in 64 KiB chunks to compute a whole-file lowercase hex SHA-256.
- Verifies streamed byte count matches the header-declared data length to catch concurrent truncation or growth.
- Never includes filesystem paths or `__metadata__` keys/values in returned JSON or error strings.

## Validation Rules

Header parsing uses a strict, bounded RFC 8259 parser rather than `serde_json::Value` deserialization so duplicate keys and malformed syntax cannot be silently overwritten:

- File size must be between `8` bytes and `MAX_FILE_BYTES` (1 TiB).
- Header length must be between `2` bytes and `MAX_HEADER_BYTES` (16 MiB), and `8 + header_len <= file_size`.
- Root JSON value must be an object with no trailing non-whitespace bytes (trailing ASCII space padding is permitted).
- Duplicate keys are rejected at top level (including Unicode-escape equivalents like `"a"` and `"\u0061"`), inside `__metadata__`, and inside tensor descriptors.
- Empty top-level keys are rejected.
- `__metadata__`, if present, must be a JSON object mapping unique string keys to JSON strings. Values are validated syntactically and discarded without retaining them in memory or output.
- Each tensor descriptor must contain exactly `"dtype"`, `"shape"`, and `"data_offsets"` (no missing or unexpected fields).
- `"shape"` must be an array of non-negative `u64` integers with rank `<= 16`; no leading zeros, negative values, or floats.
- Shape element product and `elements * element_bytes` are checked for `u64` overflow left-to-right (including pathological zero-after-overflow shapes).
- `"data_offsets"` must be `[start, end]` with `start <= end`, `end <= data_len`, and `end - start == elements * element_bytes`.
- Sorted across all tensors, offsets must cover `0..data_len` contiguously with no overlaps, no gaps, and no trailing unreferenced bytes.

## Accepted Dtypes

| Dtype | Bytes | Storage Class |
| --- | ---: | --- |
| `BOOL` | 1 | `bool` |
| `U8` | 1 | `unsigned_int` |
| `I8` | 1 | `signed_int` |
| `F8_E5M2`, `F8_E4M3`, `F8_E8M0` | 1 | `float` |
| `U16` | 2 | `unsigned_int` |
| `I16` | 2 | `signed_int` |
| `F16`, `BF16` | 2 | `float` |
| `U32` | 4 | `unsigned_int` |
| `I32` | 4 | `signed_int` |
| `F32` | 4 | `float` |
| `U64` | 8 | `unsigned_int` |
| `I64` | 8 | `signed_int` |
| `F64` | 8 | `float` |
| `C64` | 8 | `complex` |

Any other dtype string (including lowercase variants or custom tags) is rejected.

## Output Contract

Returns a `serde_json::Value` object with:

- `format`: `"safetensors"`
- `schema_version`: `1`
- `file_bytes`, `header_bytes`, `data_bytes`: `u64`
- `sha256`: 64-character lowercase hex digest of the entire file
- `metadata`: `{ "present": bool, "key_count": usize }` (no metadata keys or values)
- `tensor_count`, `total_elements`, `total_tensor_bytes`
- `dtype_distribution`: map of dtype name to `{ "tensors", "elements", "bytes", "byte_share", "element_bytes", "storage_class" }`
- `storage_distribution`: map of storage class (`bool`, `complex`, `float`, `signed_int`, `unsigned_int`) to `{ "tensors", "elements", "bytes", "byte_share" }`
- `integer_storage`: `{ "has_integer_storage", "signed_int_tensors", "unsigned_int_tensors", "total_int_tensors", "total_int_elements", "total_int_bytes", "byte_share", "dtypes" }` — reflects literal tensor storage dtypes only; makes no claim about quantization method or model quality
- `shape_summary`: `{ "unique_shapes_tracked", "shape_tracking_capped", "top_shapes_truncated", "min_rank", "max_rank", "min_tensor_elements", "max_tensor_elements", "zero_element_tensors", "scalar_tensors", "rank_distribution", "top_shapes" }`
- `layer_group_count`, `layer_groups_tracking_capped`, `untracked_layer_group_tensors`, `layer_groups_truncated`, `layer_groups` (array sorted by bytes descending, then prefix ascending; each entry `{ "prefix", "tensors", "elements", "bytes", "dtypes" }`)
- `largest_tensors_truncated`, `largest_tensors` (array sorted by bytes descending, then name ascending; each entry `{ "name", "layer_prefix", "dtype", "storage_class", "shape", "elements", "bytes", "data_offsets" }`)
- `limits`: object documenting all active resource and reporting caps

### Layer Prefix Grouping

- Detects `.` (or `/` if no `.` is present) as delimiter; names without either are grouped under `"(root)"`.
- If a segment consists solely of ASCII digits, the prefix includes segments through the first numeric segment (e.g., `model.layers.0.self_attn.q_proj.weight` -> `model.layers.0`).
- Otherwise, drops the final segment (e.g., `lm_head.weight` -> `lm_head`, `model.embed_tokens.weight` -> `model.embed_tokens`).
- Displayed names and prefixes replace control characters with `?` and are truncated cleanly on UTF-8 char boundaries.

## Resource Bounds

| Constant | Value |
| --- | ---: |
| `MAX_FILE_BYTES` | 1 TiB |
| `MAX_HEADER_BYTES` | 16 MiB |
| `MAX_TENSORS` | 100,000 |
| `MAX_SHAPE_RANK` | 16 |
| `MAX_KEY_BYTES` | 1,024 |
| `MAX_DTYPE_BYTES` | 32 |
| `MAX_METADATA_KEYS` | 1,024 |
| `MAX_METADATA_VALUE_BYTES` | 1 MiB |
| `MAX_TRACKED_SHAPES` | 4,096 |
| `MAX_REPORTED_SHAPES` | 32 |
| `MAX_TRACKED_GROUPS` | 4,096 |
| `MAX_REPORTED_GROUPS` | 128 |
| `MAX_REPORTED_TENSORS` | 32 |
| `MAX_DISPLAY_NAME_CHARS` | 128 |
| `MAX_PREFIX_CHARS` | 96 |
| `HASH_BUF_SIZE` | 64 KiB |

## Tests

Unit tests in `src/inspect.rs` (`#[cfg(test)] mod tests`) cover:

1. `valid_mixed_dtypes_integer_storage_grouping_and_sha256` — mixed dtypes, out-of-order offsets, trailing header spaces, scalar and zero-element tensors, integer storage summary, prefix grouping, SHA-256 verification, privacy checks (no metadata values/keys, no temp path, no quantization/quality terms).
2. `valid_empty_header_zero_data` — empty `{}` header with zero-byte payload.
3. `rejects_corrupt_lengths_and_non_file` — truncated files, header lengths `< 2`, past EOF, `> MAX_HEADER_BYTES`, directory path, missing path (no path echoed in error).
4. `rejects_offsets_gaps_overlaps_and_trailing_bytes` — reversed offsets, dtype/shape length mismatch, gap, overlap, trailing unreferenced bytes, past-EOF offset, empty header with non-empty data.
5. `rejects_duplicate_keys_and_malformed_json` — duplicate tensor keys (literal and Unicode-escaped), duplicate metadata keys, duplicate/unknown/missing descriptor fields, non-string metadata values, trailing garbage/commas, invalid UTF-8, lone UTF-16 surrogate, negative/float shape dims, leading zero integer.
6. `rejects_invalid_dtype_and_shape_overflow` — unsupported/lowercase dtypes, element and byte multiplication overflow, zero-after-overflow, empty key, rank exceeding cap.
7. `caps_reported_groups_shapes_and_tensors` — verifies truncation flags and exact caps for `layer_groups` (128), `largest_tensors` (32), and `top_shapes` (32).
8. `verifies_all_accepted_dtypes` — verifies byte widths and storage classes for all 17 accepted dtypes.

## CLI Integration

Run via:

```sh
neuralforge inspect <file.safetensors | file.gguf>
```

`neuralforge inspect` reads the first 4 bytes to auto-detect GGUF (`b"GGUF"` -> `model_ops::inspect_gguf`) vs SafeTensors (`inspect::inspect`).

## Limitations

- Single-file inspection only; does not resolve or aggregate multi-shard `.index.json` manifests or split GGUF shards.
- Sub-byte packed SafeTensors dtypes (such as `F4`, `F6_E2M3`, `F6_E3M2`) are rejected because only byte-aligned SafeTensors dtypes are implemented here (GGUF `Q2_K`..`Q8_K` and `IQ*` quantization types are supported in `inspect_gguf`).
- `integer_storage` reports literal header dtype storage only (`I8`/`I16`/`I32`/`I64`/`U8`/`U16`/`U32`/`U64`); it cannot distinguish quantized weights from integer buffers, scales, or masks and makes no quality claims.
- Tensor names and layer prefixes are retained (sanitized and length-capped) to support prefix grouping; callers operating on sensitive internal tensor naming should account for that.
- When unique shapes or layer prefixes exceed `MAX_TRACKED_SHAPES` / `MAX_TRACKED_GROUPS` (4,096 each), additional distinct entries are not tracked and the corresponding `*_tracking_capped` / `*_truncated` flags are set.
- Because the JSON header is strictly validated with bounded syntax and no trailing commas, non-standard JSON extensions are rejected.
