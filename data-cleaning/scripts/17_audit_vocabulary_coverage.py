import importlib
import json
import tempfile
import time

from collections import Counter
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


vocabulary_module = importlib.import_module(
    "16_build_training_vocabulary"
)

TokenCache = vocabulary_module.TokenCache

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data-cleaning/data/canonical/v2"

COHORTS = DATA / "cohorts"
VOCABULARY = DATA / "vocabulary"
OUTPUT = DATA / "vocabulary_coverage"

ENGINE = (
    ROOT
    / "feature-extraction/aivora-sovereign-engine"
)

BINARY = (
    ENGINE
    / "target/release/aivora-token-extractor"
)

EVIDENCE = ROOT / "docs/evidence/g3"

SPLITS = ("train", "validation", "test")
SIDES = ("code1", "code2")

MAX_SEQUENCE_LENGTH = 1024
SEGMENT_LENGTH = 512
KERNEL_WIDTH = 3

EXPECTED_COUNTS = {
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


def load_json(path):
    return json.loads(path.read_text())


def identity(row):
    return (
        row["source_file"],
        row["source_row"],
    )


def expected_window_count(length):
    assert length > 0

    if length <= MAX_SEQUENCE_LENGTH:
        return max(
            0,
            length - KERNEL_WIDTH + 1,
        )

    return 2 * (
        SEGMENT_LENGTH - KERNEL_WIDTH + 1
    )


def measure_fragment(tokens, vocabulary):
    count = len(tokens)

    unknown = sum(
        token not in vocabulary
        for token in tokens
    )

    truncated = count > MAX_SEQUENCE_LENGTH

    retained = (
        tokens[:SEGMENT_LENGTH]
        + tokens[-SEGMENT_LENGTH:]
        if truncated
        else tokens
    )

    retained_unknown = sum(
        token not in vocabulary
        for token in retained
    )

    windows = expected_window_count(count)

    return Counter({
        "fragment_occurrences": 1,
        "original_tokens": count,
        "unknown_tokens": unknown,
        "fragments_with_unknown": int(unknown > 0),
        "truncated_fragments": int(truncated),
        "retained_tokens": len(retained),
        "retained_unknown_tokens": retained_unknown,
        "discarded_tokens": count - len(retained),
        "discarded_unknown_tokens": (
            unknown - retained_unknown
        ),
        "padding_positions": (
            MAX_SEQUENCE_LENGTH - len(retained)
        ),
        "valid_windows_expected": windows,
        "invalid_windows_expected": (
            MAX_SEQUENCE_LENGTH - KERNEL_WIDTH + 1
            - windows
        ),
        "fragments_without_valid_window": int(
            windows == 0
        ),
        "seam_windows_expected": (
            KERNEL_WIDTH - 1
            if truncated else 0
        ),
    })


def finalize_statistics(counter):
    result = dict(sorted(counter.items()))

    assert (
        result["original_tokens"]
        == result["retained_tokens"]
        + result["discarded_tokens"]
    )

    assert (
        result["unknown_tokens"]
        == result["retained_unknown_tokens"]
        + result["discarded_unknown_tokens"]
    )

    assert (
        result["retained_tokens"]
        + result["padding_positions"]
        == result["fragment_occurrences"]
        * MAX_SEQUENCE_LENGTH
    )

    assert (
        result["valid_windows_expected"]
        + result["invalid_windows_expected"]
        == result["fragment_occurrences"]
        * (MAX_SEQUENCE_LENGTH - KERNEL_WIDTH + 1)
    )

    assert (
        result["fragment_occurrences"]
        == result["pairs"] * 2
    )

    result["unknown_token_rate"] = (
        result["unknown_tokens"]
        / result["original_tokens"]
    )

    result["vocabulary_coverage"] = (
        1.0 - result["unknown_token_rate"]
    )

    result["retained_unknown_token_rate"] = (
        result["retained_unknown_tokens"]
        / result["retained_tokens"]
    )

    result["truncated_fragment_rate"] = (
        result["truncated_fragments"]
        / result["fragment_occurrences"]
    )

    result["truncated_pair_rate"] = (
        result["truncated_pairs"]
        / result["pairs"]
    )

    return result


def audit_split(
    split,
    vocabulary,
    cohort_manifest,
    binary_hash,
):
    started = time.perf_counter()

    paths = {
        cohort: COHORTS / f"{cohort}_{split}.parquet"
        for cohort in ("primary", "sensitivity")
    }

    for cohort, path in paths.items():
        assert sha256_file(path) == (
            cohort_manifest[cohort][split]["output_sha256"]
        )

    sensitivity = pq.read_table(
        paths["sensitivity"],
        columns=["source_file", "source_row"],
    )

    sensitivity_ids = {
        identity(row)
        for row in sensitivity.to_pylist()
    }

    assert len(sensitivity_ids) == (
        sensitivity.num_rows
    )

    counters = {
        "primary": Counter(),
        "sensitivity": Counter(),
    }

    cache = TokenCache()

    columns = [
        "source_file",
        "source_row",
        "similar",
    ]

    for side in SIDES:
        columns.extend([
            side,
            f"{side}_sha256",
            f"{side}_normalized_sha256",
            f"{side}_tokens",
        ])

    seen = set()
    retained_seen = set()

    primary = pq.ParquetFile(paths["primary"])

    with CanonicalTokenClient(BINARY) as client:
        assert client.binary_sha256 == binary_hash

        for batch in primary.iter_batches(
            batch_size=1000,
            columns=columns,
        ):
            for row in batch.to_pylist():
                key = identity(row)

                assert key not in seen
                seen.add(key)

                assert row["similar"] in (0, 1)

                pair = Counter()

                for side in SIDES:
                    code = row[side]

                    exact = row[f"{side}_sha256"]

                    normalized = row[
                        f"{side}_normalized_sha256"
                    ]

                    count = row[f"{side}_tokens"]

                    assert source_hash(code) == exact

                    cache_key = (
                        binary_hash,
                        exact,
                    )

                    tokens = cache.get(cache_key)

                    if tokens is None:
                        tokens = client.extract(
                            code,
                            expected_exact=exact,
                            expected_normalized=normalized,
                            expected_count=count,
                        )

                        cache.put(cache_key, tokens)
                    else:
                        assert len(tokens) == count

                        assert (
                            fingerprint(tokens)
                            == normalized
                        )

                    pair.update(
                        measure_fragment(
                            tokens,
                            vocabulary,
                        )
                    )

                pair["pairs"] = 1

                pair["pairs_with_unknown"] = int(
                    pair["unknown_tokens"] > 0
                )

                pair["truncated_pairs"] = int(
                    pair["truncated_fragments"] > 0
                )

                pair["positive_pairs"] = int(
                    row["similar"] == 1
                )

                pair["negative_pairs"] = int(
                    row["similar"] == 0
                )

                counters["primary"].update(pair)

                if key in sensitivity_ids:
                    counters["sensitivity"].update(pair)

                    retained_seen.add(key)

            processed = counters["primary"]["pairs"]

            if (
                processed % 10000 == 0
                or processed == primary.metadata.num_rows
            ):
                print(
                    split,
                    f"{processed:,}/"
                    f"{primary.metadata.num_rows:,}",
                    flush=True,
                )

        rust_requests = client.requests

    assert retained_seen == sensitivity_ids

    assert (
        rust_requests + cache.hits
        == counters["primary"]["fragment_occurrences"]
    )

    result = {}

    for cohort, counter in counters.items():
        assert counter["pairs"] == (
            EXPECTED_COUNTS[cohort][split]
        )

        result[cohort] = finalize_statistics(counter)

        assert sha256_file(paths[cohort]) == (
            cohort_manifest[cohort][split]["output_sha256"]
        )

    if split == "train":
        assert (
            result["primary"]
            == result["sensitivity"]
        )

    result["operations"] = {
        "rust_requests": rust_requests,
        "cache_hits": cache.hits,
        "cache_evictions": cache.evictions,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }

    return result


def main():
    started = time.perf_counter()

    if OUTPUT.exists():
        raise RuntimeError(
            "Coverage output already exists"
        )

    cohort_path = COHORTS / "cohort_manifest.json"

    vocab_path = (
        VOCABULARY / "vocabulary_manifest.json"
    )

    assert sha256_file(cohort_path) == sha256_file(
        EVIDENCE / "cohorts/cohort_manifest.json"
    )

    assert sha256_file(vocab_path) == sha256_file(
        EVIDENCE / "vocabulary/vocabulary_manifest.json"
    )

    cohort_manifest = load_json(cohort_path)
    vocab_manifest = load_json(vocab_path)

    assert cohort_manifest["status"] == "passed"
    assert vocab_manifest["status"] == "passed"

    assert vocab_manifest["source_partition"] == "train"

    assert vocab_manifest["validation_used_for_fit"] is False
    assert vocab_manifest["test_used_for_fit"] is False

    vocabulary_path = VOCABULARY / "vocabulary.json"

    vocabulary_hash = sha256_file(vocabulary_path)

    assert vocabulary_hash == (
        vocab_manifest["vocabulary_sha256"]
    )

    artifact = load_json(vocabulary_path)

    assert artifact["format"] == "AIVORA-VOCAB-01"
    assert artifact["version"] == 1
    assert artifact["capacity"] == 128
    assert artifact["pad_id"] == 0
    assert artifact["unk_id"] == 1

    vocabulary = {
        bytes.fromhex(entry["token_hex"])
        for entry in artifact["entries"]
    }

    assert len(vocabulary) == 81

    binary_hash = sha256_file(BINARY)

    assert binary_hash == (
        vocab_manifest["binary_sha256"]
    )

    reports = {
        split: audit_split(
            split,
            vocabulary,
            cohort_manifest,
            binary_hash,
        )
        for split in SPLITS
    }

    train = reports["train"]["primary"]

    assert train["original_tokens"] == 23238754
    assert train["unknown_tokens"] == 0

    for split in SPLITS:
        for cohort in ("primary", "sensitivity"):
            measured = reports[split][cohort]

            previous = (
                cohort_manifest[cohort][split]["statistics"]
            )

            assert measured["truncated_fragments"] == (
                previous["cnn_truncated_fragments"]
            )

            assert measured["truncated_pairs"] == (
                previous["cnn_truncated_pairs"]
            )

            assert measured["fragments_without_valid_window"] == (
                previous["cnn_fragments_without_valid_window"]
            )

    assert sha256_file(vocabulary_path) == vocabulary_hash

    assert sha256_file(BINARY) == binary_hash

    report = {
        "status": "passed",
        "stage": "G3.8.1",
        "vocabulary_sha256": vocabulary_hash,
        "binary_sha256": binary_hash,
        "cohort_manifest_sha256": sha256_file(
            cohort_path
        ),
        "vocabulary_manifest_sha256": sha256_file(
            vocab_path
        ),
        "implementation_sha256": sha256_file(
            Path(__file__)
        ),
        "vocabulary_modified": False,
        "sequence_length": MAX_SEQUENCE_LENGTH,
        "kernel_width": KERNEL_WIDTH,
        "window_counts_are_expected": True,
        "g2_encoder_validated": False,
        "dataset_frozen": False,
        "training_started": False,
        "splits": reports,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".vocabulary-coverage-",
        dir=OUTPUT.parent,
    ) as temporary:
        destination = Path(temporary) / "results"

        destination.mkdir()

        path = (
            destination
            / "vocabulary_coverage_report.json"
        )

        path.write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            ) + "\n"
        )

        destination.rename(OUTPUT)

    print(json.dumps(report, indent=4))

    print("VOCABULARY_COVERAGE=PASS")


if __name__ == "__main__":
    main()
