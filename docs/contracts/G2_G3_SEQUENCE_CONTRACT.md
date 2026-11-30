# G2-G3 Sequence Integration Contract

## Status

Proposed integration contract pending confirmation
against the G2 implementation.

## Vocabulary

Format: AIVORA-VOCAB-01.

Version: 1.

Capacity: 128.

PAD identifier: 0.

UNK identifier: 1.

Learned identifiers begin at 2.

Unassigned identifiers must never be emitted.

Token identities are represented by their exact bytes.

The vocabulary is fitted exclusively on training data.

## Sequence representation

Each source fragment produces 1024 token positions.

Sequences shorter than 1024 tokens are padded on the right.

Sequences longer than 1024 tokens retain the first
512 tokens and the last 512 tokens.

Unknown retained tokens map to UNK.

Unknown tokens remain valid sequence positions.

Padding positions do not participate in valid windows.

## Convolution window semantics

Kernel width: 3.

Possible window count: 1022.

A window is valid only when all its positions represent
retained source tokens from the same contiguous segment.

For truncated sequences, window indices 510 and 511
are invalid using zero-based indexing.

A fragment with fewer than three tokens has no valid
convolution window.

## Proposed Parquet schema

| Field | Arrow type |
| --- | --- |
| pair_hash | string |
| source_file | string |
| source_row | int64 |
| split | string |
| y | uint8 |
| code1_ids | fixed_size_list<uint8>[1024] |
| code2_ids | fixed_size_list<uint8>[1024] |
| code1_window_mask | fixed_size_list<bool>[1022] |
| code2_window_mask | fixed_size_list<bool>[1022] |
| code1_original_tokens | uint32 |
| code2_original_tokens | uint32 |
| code1_retained_tokens | uint16 |
| code2_retained_tokens | uint16 |
| code1_truncated | bool |
| code2_truncated | bool |

All fields are non-nullable.

Window mask value true denotes a valid window.

Only token identifiers and convolution window masks
are supplied as sequence model inputs.

Other fields are retained for provenance and validation.

## Population invariants

Primary population: 111329 pairs.

Sensitivity population: 111230 pairs.

Sequence records must preserve the numerical dataset
source identities, labels and partition assignments.

Sensitivity sequences must reuse the corresponding
primary representations.

No failed pair may be silently removed.

## Integration requirements

G2 must provide the production vocabulary loader,
canonical encoder and window mask implementation.

G3 persists and validates the outputs of that implementation.

Independent Python encoding is not a production substitute.

The synthetic fixtures define expected boundary behavior
but do not constitute successful Rust encoder validation.

Final acceptance requires actual G2 integration tests.

## Freeze status

Dataset freeze remains pending.

Model training has not started.
