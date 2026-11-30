import json
import subprocess
import tempfile
import time

from collections import Counter, OrderedDict
from pathlib import Path

import pyarrow.parquet as pq

from canonical_feature_client import (
    sha256_file,
    source_hash,
)

from canonical_token_client import (
    CanonicalTokenClient,
    fingerprint,
)

from canonical_sequence_client import (
    CanonicalSequenceClient,
)

from sequence_persistence import (
    SCHEMA,
    write_batch,
    verify_parquet,
    validate_fragment,
    require,
)

ROOT = Path(__file__).resolve().parents[2]

ENGINE = ROOT / "feature-extraction/aivora-sovereign-engine"

RELEASE = ENGINE / "target/release"

BASE = ROOT / "data-cleaning/data/canonical/v2"

COHORTS = BASE / "cohorts"

VOCABULARY = BASE / "native_vocabulary"

OUTPUT = BASE / "sequences"

TOKEN_BINARY = RELEASE / "aivora-token-extractor"

SEQUENCE_BINARY = RELEASE / "aivora-sequence-extractor"

SPLITS = ("train", "validation", "test")

SIDES = ("code1", "code2")

IDENTITY = (
    "pair_hash",
    "source_file",
    "source_row",
    "split",
    "y",
)

EXPECTED = {
    "primary": {
        "train": 92253,
        "validation": 9579,
        "test": 9497,
    },
    "sensitivity": {
        "train": 92253,
        "validation": 9510,
        "test": 9467,
    },
}

BATCH_SIZE = 250

CACHE_ENTRIES = 32768


def read_json(path):
    return json.loads(path.read_text())


def identity(record):
    return (
        record["pair_hash"],
        record["source_file"],
        record["source_row"],
        record["split"],
        int(record["y"] if "y" in record else record["similar"]),
    )


class VerifiedCache:

    def __init__(self):
        self.values = OrderedDict()
        self.hits = 0
        self.evictions = 0

    def get(self, key):
        if key not in self.values:
            return None

        self.hits += 1

        self.values.move_to_end(key)

        return self.values[key]

    def put(self, key, value):
        while len(self.values) >= CACHE_ENTRIES:
            self.values.popitem(last=False)
            self.evictions += 1

        self.values[key] = value


def verify_sequence(response, tokens, mapping, assigned):

    original = len(tokens)

    retained_tokens = (
        tokens
        if original <= 1024
        else tokens[:512] + tokens[-512:]
    )

    expected_ids = [
        mapping.get(token, 1)
        for token in retained_tokens
    ]

    expected_ids.extend(
        [0] * (1024 - len(expected_ids))
    )

    require(
        response["ids"] == expected_ids,
        "Canonical token identifier parity failure",
    )

    require(
        response["original_tokens"] == original,
        "Original token count mismatch",
    )

    validate_fragment(
        response["ids"],
        response["window_mask"],
        response["original_tokens"],
        response["retained_tokens"],
        response["truncated"],
        assigned,
    )


def encode_fragment(
    row,
    side,
    token_client,
    sequence_client,
    mapping,
    assigned,
    cache,
):
    source = row[side]

    exact = row[f"{side}_sha256"]

    normalized = row[f"{side}_normalized_sha256"]

    count = row[f"{side}_tokens"]

    require(
        source_hash(source) == exact,
        "Source fingerprint mismatch",
    )

    key = (
        token_client.binary_sha256,
        sequence_client.binary_sha256,
        sequence_client.vocabulary_digest,
        exact,
        normalized,
        count,
    )

    cached = cache.get(key)

    if cached is not None:
        return cached

    tokens = token_client.extract(
        source,
        expected_exact=exact,
        expected_normalized=normalized,
        expected_count=count,
    )

    require(
        fingerprint(tokens) == normalized,
        "Normalized fingerprint mismatch",
    )

    response = sequence_client.extract(
        source,
        expected_exact=exact,
        expected_count=count,
    )

    verify_sequence(
        response,
        tokens,
        mapping,
        assigned,
    )

    compact = {
        "ids": bytes(response["ids"]),
        "mask": bytes(response["window_mask"]),
        "original": response["original_tokens"],
        "retained": response["retained_tokens"],
        "truncated": response["truncated"],
        "unknown": response["unknown_tokens"],
    }

    cache.put(key, compact)

    return compact


def cohort_identities(path, split):
    result = set()

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1000,
        columns=[
            "pair_hash",
            "source_file",
            "source_row",
            "similar",
        ],
    ):
        for record in batch.to_pylist():
            record["split"] = split
            key = identity(record)

            require(
                key not in result,
                "Duplicate cohort identity",
            )

            result.add(key)

    return result


def record_from_pair(
    row,
    token_client,
    sequence_client,
    mapping,
    assigned,
    cache,
    stats,
):
    record = {
        name: row[name]
        for name in IDENTITY
        if name != "y"
    }

    label = row["y"] if "y" in row else row["similar"]

    require(label in (0, 1), "Invalid cohort label")

    record["y"] = int(label)

    for side in SIDES:
        result = encode_fragment(
            row,
            side,
            token_client,
            sequence_client,
            mapping,
            assigned,
            cache,
        )

        record[f"{side}_ids"] = list(result["ids"])

        record[f"{side}_window_mask"] = [
            bool(value)
            for value in result["mask"]
        ]

        record[f"{side}_original_tokens"] = result["original"]

        record[f"{side}_retained_tokens"] = result["retained"]

        record[f"{side}_truncated"] = result["truncated"]

        stats["fragments"] += 1

        stats["original_tokens"] += result["original"]

        stats["retained_tokens"] += result["retained"]

        stats["discarded_tokens"] += (
            result["original"] - result["retained"]
        )

        stats["padding_tokens"] += (
            1024 - result["retained"]
        )

        stats["unknown_tokens"] += result["unknown"]

        stats["truncated_fragments"] += int(
            result["truncated"]
        )

        valid_windows = sum(result["mask"])

        stats["valid_windows"] += valid_windows

        stats["invalid_windows"] += 1022 - valid_windows

        stats["fragments_without_valid_windows"] += int(
            valid_windows == 0
        )

    stats["pairs"] += 1

    stats["truncated_pairs"] += int(
        record["code1_truncated"]
        or record["code2_truncated"]
    )

    return record


def verify_identity_order(source, output, split):

    left = pq.read_table(
        source,
        columns=[
            "pair_hash",
            "source_file",
            "source_row",
            "similar",
        ],
    )

    right = pq.read_table(
        output,
        columns=list(IDENTITY),
    )

    expected = [
        identity(dict(row, split=split))
        for row in left.to_pylist()
    ]

    require(
        expected
        == [identity(row) for row in right.to_pylist()],
        "Persisted cohort identity or order mismatch",
    )


def main():
    started = time.perf_counter()

    require(
        not OUTPUT.exists(),
        "Sequence output already exists",
    )

    cohort_manifest_path = COHORTS / "cohort_manifest.json"

    evidence = (
        ROOT
        / "docs/evidence/g3/cohorts/cohort_manifest.json"
    )

    require(
        sha256_file(cohort_manifest_path)
        == sha256_file(evidence),
        "Cohort manifest integrity failure",
    )

    cohort_manifest = read_json(cohort_manifest_path)

    require(
        cohort_manifest["status"] == "passed",
        "Invalid cohort manifest status",
    )

    vocabulary_path = VOCABULARY / "vocabulary.json"

    vocabulary_manifest_path = (
        VOCABULARY / "native_vocabulary_manifest.json"
    )

    vocabulary_manifest = read_json(
        vocabulary_manifest_path
    )

    require(
        vocabulary_manifest["status"] == "passed"
        and vocabulary_manifest["identifier_parity"] is True
        and vocabulary_manifest["frequency_parity"] is True,
        "Native vocabulary validation missing",
    )

    require(
        sha256_file(vocabulary_path)
        == vocabulary_manifest["vocabulary_sha256"],
        "Native vocabulary file mismatch",
    )

    vocabulary = read_json(vocabulary_path)

    require(
        vocabulary["sha256"]
        == vocabulary_manifest["vocabulary_digest"],
        "Native vocabulary digest mismatch",
    )

    mapping = {
        bytes.fromhex(entry["token_hex"]): entry["id"]
        for entry in vocabulary["entries"]
    }

    assigned = frozenset(mapping.values())

    require(
        len(mapping) == 81
        and assigned == frozenset(range(2, 83)),
        "Unexpected vocabulary assignment",
    )

    input_hashes = {}

    for cohort in EXPECTED:
        for split in SPLITS:
            path = COHORTS / f"{cohort}_{split}.parquet"

            actual = sha256_file(path)

            require(
                actual
                == cohort_manifest[cohort][split]["output_sha256"],
                "Cohort fingerprint mismatch",
            )

            require(
                pq.ParquetFile(path).metadata.num_rows
                == EXPECTED[cohort][split],
                "Cohort row count mismatch",
            )

            input_hashes[path] = actual

    token_hash = sha256_file(TOKEN_BINARY)

    sequence_hash = sha256_file(SEQUENCE_BINARY)

    report = {
        "status": "passed",
        "protocol": "AIVORA-SEQUENCES-01",
        "base_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "cargo_lock_sha256": sha256_file(
            ENGINE / "Cargo.lock"
        ),
        "token_binary_sha256": token_hash,
        "sequence_binary_sha256": sequence_hash,
        "vocabulary_sha256": sha256_file(vocabulary_path),
        "vocabulary_digest": vocabulary["sha256"],
        "cohort_manifest_sha256": sha256_file(
            cohort_manifest_path
        ),
        "native_vocabulary_manifest_sha256": sha256_file(
            vocabulary_manifest_path
        ),
        "implementation_sha256": {
            name: sha256_file(
                Path(__file__).with_name(name)
            )
            for name in (
                Path(__file__).name,
                "canonical_sequence_client.py",
                "canonical_token_client.py",
                "canonical_feature_client.py",
                "sequence_persistence.py",
            )
        },
        "cache_entry_limit": CACHE_ENTRIES,
        "batch_size": BATCH_SIZE,
        "dataset_frozen": False,
        "training_started": False,
        "splits": {},
    }

    with tempfile.TemporaryDirectory(
        prefix=".sequences-",
        dir=BASE,
    ) as temporary:

        destination = Path(temporary) / "results"

        destination.mkdir()

        for split in SPLITS:
            primary_input = COHORTS / f"primary_{split}.parquet"

            sensitivity_input = (
                COHORTS / f"sensitivity_{split}.parquet"
            )

            sensitivity_keys = cohort_identities(
                sensitivity_input,
                split,
            )

            primary_output = (
                destination / f"sequences_primary_{split}.parquet"
            )

            sensitivity_output = (
                destination / f"sequences_sensitivity_{split}.parquet"
            )

            stats = Counter()

            cache = VerifiedCache()

            sensitivity_rows = 0

            seen_sensitivity = set()

            with (
                CanonicalTokenClient(TOKEN_BINARY) as token_client,
                CanonicalSequenceClient(
                    SEQUENCE_BINARY,
                    vocabulary_path,
                    vocabulary["sha256"],
                    assigned,
                ) as sequence_client,
                pq.ParquetWriter(
                    primary_output,
                    SCHEMA,
                    compression="zstd",
                ) as primary_writer,
                pq.ParquetWriter(
                    sensitivity_output,
                    SCHEMA,
                    compression="zstd",
                ) as sensitivity_writer,
            ):

                require(
                    token_client.binary_sha256 == token_hash
                    and sequence_client.binary_sha256 == sequence_hash,
                    "Worker binary identity mismatch",
                )

                for batch in pq.ParquetFile(
                    primary_input
                ).iter_batches(batch_size=BATCH_SIZE):

                    primary_records = []

                    sensitivity_records = []

                    for row in batch.to_pylist():

                        require(
                            "split" not in row
                            or row["split"] == split,
                            "Incorrect cohort partition",
                        )

                        row["split"] = split

                        record = record_from_pair(
                            row,
                            token_client,
                            sequence_client,
                            mapping,
                            assigned,
                            cache,
                            stats,
                        )

                        primary_records.append(record)

                        key = identity(record)

                        if key in sensitivity_keys:
                            require(
                                key not in seen_sensitivity,
                                "Duplicate sensitivity record",
                            )

                            seen_sensitivity.add(key)

                            sensitivity_records.append(record)

                    write_batch(
                        primary_writer,
                        primary_records,
                        assigned,
                    )

                    if sensitivity_records:
                        sensitivity_rows += write_batch(
                            sensitivity_writer,
                            sensitivity_records,
                            assigned,
                        )

                    if (
                        stats["pairs"] % 5000 == 0
                        or stats["pairs"] == EXPECTED["primary"][split]
                    ):
                        print(
                            split,
                            f"{stats['pairs']:,}",
                            f"/ {EXPECTED['primary'][split]:,}",
                            flush=True,
                        )

                token_requests = token_client.requests

                sequence_requests = sequence_client.requests

            require(
                stats["pairs"] == EXPECTED["primary"][split],
                "Primary row count mismatch",
            )

            require(
                sensitivity_rows == EXPECTED["sensitivity"][split],
                "Sensitivity row count mismatch",
            )

            require(
                seen_sensitivity == sensitivity_keys,
                "Sensitivity cohort mismatch",
            )

            require(
                stats["fragments"] == 2 * stats["pairs"],
                "Fragment accounting mismatch",
            )

            require(
                token_requests == sequence_requests
                and token_requests + cache.hits == stats["fragments"],
                "Worker request accounting mismatch",
            )

            require(
                stats["retained_tokens"]
                + stats["discarded_tokens"]
                == stats["original_tokens"],
                "Token accounting mismatch",
            )

            require(
                stats["retained_tokens"]
                + stats["padding_tokens"]
                == 1024 * stats["fragments"],
                "Padding accounting mismatch",
            )

            require(
                stats["valid_windows"]
                + stats["invalid_windows"]
                == 1022 * stats["fragments"],
                "Window accounting mismatch",
            )

            require(
                verify_parquet(primary_output, assigned)
                == stats["pairs"],
                "Primary Parquet verification failed",
            )

            require(
                verify_parquet(sensitivity_output, assigned)
                == sensitivity_rows,
                "Sensitivity Parquet verification failed",
            )

            verify_identity_order(
                primary_input,
                primary_output,
                split,
            )

            verify_identity_order(
                sensitivity_input,
                sensitivity_output,
                split,
            )

            report["splits"][split] = {
                "primary_rows": stats["pairs"],
                "sensitivity_rows": sensitivity_rows,
                "primary_output_sha256": sha256_file(
                    primary_output
                ),
                "sensitivity_output_sha256": sha256_file(
                    sensitivity_output
                ),
                "statistics": dict(stats),
                "token_requests": token_requests,
                "sequence_requests": sequence_requests,
                "cache_hits": cache.hits,
                "cache_evictions": cache.evictions,
                "exact_identifier_parity": True,
                "identity_order_parity": True,
            }

            print(
                split,
                "SEQUENCE_EXTRACTION=PASS",
                flush=True,
            )

        for path, digest in input_hashes.items():
            require(
                sha256_file(path) == digest,
                "Input cohort changed during extraction",
            )

        require(
            sha256_file(TOKEN_BINARY) == token_hash
            and sha256_file(SEQUENCE_BINARY) == sequence_hash,
            "Worker binary changed during extraction",
        )

        require(
            sha256_file(vocabulary_path)
            == report["vocabulary_sha256"],
            "Vocabulary changed during extraction",
        )

        report["elapsed_seconds"] = round(
            time.perf_counter() - started,
            6,
        )

        report["operational_failures"] = 0

        (
            destination / "sequence_manifest.json"
        ).write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        destination.rename(OUTPUT)

    print(json.dumps(report, indent=4))

    print("CANONICAL_SEQUENCE_EXTRACTION=PASS")


if __name__ == "__main__":
    main()
