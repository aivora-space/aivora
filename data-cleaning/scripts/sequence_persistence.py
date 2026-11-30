import pyarrow as pa
import pyarrow.parquet as pq


CAPACITY = 128
PAD_ID = 0
UNK_ID = 1

SEQUENCE_LENGTH = 1024
WINDOW_COUNT = 1022
KERNEL_WIDTH = 3

SIDES = ("code1", "code2")

SPLITS = ("train", "validation", "test")


def fixed_list(dtype, length):
    return pa.list_(
        pa.field("item", dtype, nullable=False),
        length,
    )


SCHEMA = pa.schema([
    pa.field("pair_hash", pa.string(), nullable=False),
    pa.field("source_file", pa.string(), nullable=False),
    pa.field("source_row", pa.int64(), nullable=False),
    pa.field("split", pa.string(), nullable=False),
    pa.field("y", pa.uint8(), nullable=False),
    pa.field(
        "code1_ids",
        fixed_list(pa.uint8(), SEQUENCE_LENGTH),
        nullable=False,
    ),
    pa.field(
        "code2_ids",
        fixed_list(pa.uint8(), SEQUENCE_LENGTH),
        nullable=False,
    ),
    pa.field(
        "code1_window_mask",
        fixed_list(pa.bool_(), WINDOW_COUNT),
        nullable=False,
    ),
    pa.field(
        "code2_window_mask",
        fixed_list(pa.bool_(), WINDOW_COUNT),
        nullable=False,
    ),
    pa.field(
        "code1_original_tokens",
        pa.uint32(),
        nullable=False,
    ),
    pa.field(
        "code2_original_tokens",
        pa.uint32(),
        nullable=False,
    ),
    pa.field(
        "code1_retained_tokens",
        pa.uint16(),
        nullable=False,
    ),
    pa.field(
        "code2_retained_tokens",
        pa.uint16(),
        nullable=False,
    ),
    pa.field(
        "code1_truncated",
        pa.bool_(),
        nullable=False,
    ),
    pa.field(
        "code2_truncated",
        pa.bool_(),
        nullable=False,
    ),
])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_fragment(
    ids,
    mask,
    original,
    retained,
    truncated,
    assigned_ids,
):
    require(
        type(original) is int
        and 0 < original <= 65536,
        "Invalid original token count",
    )

    require(
        type(retained) is int
        and retained == min(original, SEQUENCE_LENGTH),
        "Invalid retained token count",
    )

    require(
        type(truncated) is bool
        and truncated == (original > SEQUENCE_LENGTH),
        "Invalid truncation metadata",
    )

    require(
        len(ids) == SEQUENCE_LENGTH,
        "Invalid sequence length",
    )

    require(
        len(mask) == WINDOW_COUNT,
        "Invalid window mask length",
    )

    allowed = set(assigned_ids) | {UNK_ID}

    require(
        all(
            type(value) is int
            and value in allowed
            and 0 < value < CAPACITY
            for value in ids[:retained]
        ),
        "Invalid retained token identifier",
    )

    require(
        all(
            type(value) is int
            and value == PAD_ID
            for value in ids[retained:]
        ),
        "Invalid right padding",
    )

    for index, valid in enumerate(mask):
        expected = (
            index + KERNEL_WIDTH <= retained
        )

        if truncated and index in (510, 511):
            expected = False

        require(
            type(valid) is bool
            and valid == expected,
            f"Invalid convolution window {index}",
        )


def validate_record(record, assigned_ids):
    require(
        set(record) == set(SCHEMA.names),
        "Invalid sequence record fields",
    )

    digest = record["pair_hash"]

    require(
        type(digest) is str
        and len(digest) == 64
        and all(
            character in "0123456789abcdef"
            for character in digest
        ),
        "Invalid pair fingerprint",
    )

    require(
        type(record["source_file"]) is str
        and bool(record["source_file"]),
        "Invalid source file",
    )

    require(
        type(record["source_row"]) is int
        and record["source_row"] > 0,
        "Invalid source row",
    )

    require(
        record["split"] in SPLITS,
        "Invalid partition",
    )

    require(
        type(record["y"]) is int
        and record["y"] in (0, 1),
        "Invalid label",
    )

    for side in SIDES:
        validate_fragment(
            record[f"{side}_ids"],
            record[f"{side}_window_mask"],
            record[f"{side}_original_tokens"],
            record[f"{side}_retained_tokens"],
            record[f"{side}_truncated"],
            assigned_ids,
        )


def make_table(records, assigned_ids):
    require(
        all(
            type(value) is int
            and 2 <= value < CAPACITY
            for value in assigned_ids
        ),
        "Invalid vocabulary assignment",
    )

    identities = set()
    pair_hashes = set()

    for record in records:
        validate_record(record, assigned_ids)

        identity = (
            record["source_file"],
            record["source_row"],
        )

        require(
            identity not in identities,
            "Duplicate source identity",
        )

        require(
            record["pair_hash"] not in pair_hashes,
            "Duplicate pair fingerprint",
        )

        identities.add(identity)
        pair_hashes.add(record["pair_hash"])

    return pa.Table.from_pylist(
        records,
        schema=SCHEMA,
    )


def write_batch(writer, records, assigned_ids):
    table = make_table(
        records,
        assigned_ids,
    )

    writer.write_table(table)

    return table.num_rows


def verify_parquet(path, assigned_ids):
    source = pq.ParquetFile(path)

    require(
        source.schema_arrow.equals(SCHEMA),
        "Unexpected Parquet schema",
    )

    seen = set()
    pair_hashes = set()
    rows = 0

    for batch in source.iter_batches(
        batch_size=1000,
    ):
        for record in batch.to_pylist():
            validate_record(
                record,
                assigned_ids,
            )

            identity = (
                record["source_file"],
                record["source_row"],
            )

            require(
                identity not in seen,
                "Duplicate persisted source identity",
            )

            require(
                record["pair_hash"] not in pair_hashes,
                "Duplicate persisted pair fingerprint",
            )

            seen.add(identity)
            pair_hashes.add(record["pair_hash"])

            rows += 1

    require(
        rows == source.metadata.num_rows,
        "Persisted row count mismatch",
    )

    return rows
