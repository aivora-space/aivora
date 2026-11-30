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
    MEMORY_BYTES,
    STACK_BYTES,
    TIMEOUT_SECONDS,
)

from canonical_token_client import (
    CanonicalTokenClient,
    fingerprint,
)


ROOT = Path(__file__).resolve().parents[2]

ENGINE = ROOT / "feature-extraction/aivora-sovereign-engine"

BINARY = (
    ENGINE
    / "target/release/aivora-token-extractor"
)

COHORTS = (
    ROOT
    / "data-cleaning/data/canonical/v2/cohorts"
)

OUTPUT = (
    ROOT
    / "data-cleaning/data/canonical/v2/vocabulary"
)

VOCABULARY_FORMAT = "AIVORA-VOCAB-01"

CAPACITY = 128
PAD_ID = 0
UNK_ID = 1

CACHE_ENTRIES = 32768
CACHE_BYTES = 128 * 1024 * 1024

BATCH_SIZE = 1000

SIDES = ("code1", "code2")


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def rank_tokens(frequencies):
    return sorted(
        frequencies.items(),
        key=lambda item: (-item[1], item[0]),
    )


def make_vocabulary(frequencies):
    ranked = rank_tokens(frequencies)

    selected = ranked[:CAPACITY - 2]

    return {
        "format": VOCABULARY_FORMAT,
        "version": 1,
        "capacity": CAPACITY,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "entries": [
            {
                "id": index,
                "token_hex": token.hex(),
            }
            for index, (token, _) in enumerate(
                selected, start=2
            )
        ],
    }


class TokenCache:

    def __init__(self):
        self.values = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.evictions = 0
        self.peak_bytes = 0

    def get(self, key):
        if key not in self.values:
            return None

        self.hits += 1

        self.values.move_to_end(key)

        return self.values[key][0]

    def put(self, key, tokens):
        size = (
            256
            + sum(len(token) + 64 for token in tokens)
        )

        if size > CACHE_BYTES:
            return

        while self.values and (
            len(self.values) >= CACHE_ENTRIES
            or self.bytes + size > CACHE_BYTES
        ):
            _, (_, previous_size) = (
                self.values.popitem(last=False)
            )

            self.bytes -= previous_size
            self.evictions += 1

        self.values[key] = (tokens, size)

        self.bytes += size

        self.peak_bytes = max(
            self.peak_bytes,
            self.bytes,
        )


def main():
    started = time.perf_counter()

    if OUTPUT.exists():
        raise RuntimeError(
            "Vocabulary output already exists; "
            "refusing overwrite"
        )

    manifest_path = COHORTS / "cohort_manifest.json"

    evidence_path = (
        ROOT
        / "docs/evidence/g3/cohorts/cohort_manifest.json"
    )

    assert (
        sha256_file(manifest_path)
        == sha256_file(evidence_path)
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    assert manifest["status"] == "passed"

    train = COHORTS / "primary_train.parquet"

    expected = manifest["primary"]["train"]

    assert (
        sha256_file(train)
        == expected["output_sha256"]
    )

    binary_hash = sha256_file(BINARY)

    source = pq.ParquetFile(train)

    assert source.metadata.num_rows == 92253

    columns = []

    for side in SIDES:
        columns.extend([
            side,
            f"{side}_sha256",
            f"{side}_normalized_sha256",
            f"{side}_tokens",
        ])

    frequencies = Counter()
    unique_fragments = set()

    cache = TokenCache()

    pairs = 0
    fragments = 0
    total_tokens = 0

    with CanonicalTokenClient(BINARY) as client:

        assert client.binary_sha256 == binary_hash

        for batch in source.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
        ):
            for row in batch.to_pylist():

                for side in SIDES:
                    code = row[side]

                    exact = row[f"{side}_sha256"]

                    normalized = row[
                        f"{side}_normalized_sha256"
                    ]

                    count = row[f"{side}_tokens"]

                    assert source_hash(code) == exact

                    unique_fragments.add(exact)

                    key = (binary_hash, exact)

                    tokens = cache.get(key)

                    if tokens is None:
                        tokens = client.extract(
                            code,
                            expected_exact=exact,
                            expected_normalized=normalized,
                            expected_count=count,
                        )

                        cache.put(key, tokens)
                    else:
                        assert len(tokens) == count
                        assert fingerprint(tokens) == normalized

                    frequencies.update(tokens)

                    fragments += 1
                    total_tokens += len(tokens)

                pairs += 1

            if pairs % 10000 == 0 or pairs == 92253:
                print(
                    f"{pairs:,}/92,253",
                    "TOKENS:", total_tokens,
                    "UNIQUE_TYPES:", len(frequencies),
                    flush=True,
                )

        rust_requests = client.requests

    assert pairs == 92253
    assert fragments == 184506
    assert len(unique_fragments) == 24194

    assert (
        rust_requests + cache.hits == fragments
    )

    assert sum(frequencies.values()) == total_tokens

    ranked = rank_tokens(frequencies)

    vocabulary = make_vocabulary(frequencies)

    entries = vocabulary["entries"]

    assert len(entries) <= 126

    assert [entry["id"] for entry in entries] == list(
        range(2, 2 + len(entries))
    )

    selected = {
        bytes.fromhex(entry["token_hex"])
        for entry in entries
    }

    assert len(selected) == len(entries)

    retained_tokens = sum(
        frequencies[token]
        for token in selected
    )

    unknown_tokens = total_tokens - retained_tokens

    assert retained_tokens + unknown_tokens == total_tokens

    assert vocabulary == make_vocabulary(
        Counter(dict(reversed(ranked)))
    )

    assert sha256_file(BINARY) == binary_hash

    assert (
        sha256_file(train)
        == expected["output_sha256"]
    )

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".vocabulary-",
        dir=OUTPUT.parent,
    ) as temporary:

        destination = Path(temporary) / "results"
        destination.mkdir()

        vocabulary_path = destination / "vocabulary.json"

        write_json(
            vocabulary_path,
            vocabulary,
        )

        frequency_path = (
            destination / "token_frequencies.json"
        )

        write_json(
            frequency_path,
            [
                {
                    "rank": index,
                    "token_hex": token.hex(),
                    "frequency": count,
                    "selected": token in selected,
                }
                for index, (token, count)
                in enumerate(ranked, start=1)
            ],
        )

        report = {
            "status": "passed",
            "base_git_revision": revision,
            "format": VOCABULARY_FORMAT,
            "version": 1,
            "token_protocol": "TOKENS-01",
            "binary_sha256": binary_hash,
            "cargo_lock_sha256": sha256_file(
                ENGINE / "Cargo.lock"
            ),
            "rust_source_sha256": sha256_file(
                ENGINE
                / "apps/aivora-extractor/src/bin"
                / "aivora-token-extractor.rs"
            ),
            "implementation_sha256": {
                name: sha256_file(
                    Path(__file__).with_name(name)
                )
                for name in (
                    Path(__file__).name,
                    "canonical_token_client.py",
                    "canonical_feature_client.py",
                )
            },
            "cohort_manifest_sha256": sha256_file(
                manifest_path
            ),
            "training_input_sha256": (
                expected["output_sha256"]
            ),
            "source_partition": "train",
            "source_cohort": "primary",
            "counting_unit": "token_occurrence",
            "count_repeated_fragments": True,
            "fit_truncation_enabled": False,
            "validation_used_for_fit": False,
            "test_used_for_fit": False,
            "ranking_policy": (
                "frequency_descending_then_bytes_ascending"
            ),
            "capacity": CAPACITY,
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "selected_token_types": len(entries),
            "unused_token_slots": (
                CAPACITY - 2 - len(entries)
            ),
            "unique_observed_token_types": len(frequencies),
            "training_pairs": pairs,
            "fragment_occurrences": fragments,
            "unique_exact_fragments": len(unique_fragments),
            "total_token_occurrences": total_tokens,
            "selected_token_occurrences": retained_tokens,
            "unknown_token_occurrences": unknown_tokens,
            "token_occurrence_coverage": (
                retained_tokens / total_tokens
            ),
            "unknown_token_rate": (
                unknown_tokens / total_tokens
            ),
            "rust_requests": rust_requests,
            "cache_hits": cache.hits,
            "cache_evictions": cache.evictions,
            "cache_entry_limit": CACHE_ENTRIES,
            "cache_estimated_byte_limit": CACHE_BYTES,
            "cache_peak_estimated_bytes": cache.peak_bytes,
            "memory_bytes": MEMORY_BYTES,
            "stack_bytes": STACK_BYTES,
            "request_timeout_seconds": TIMEOUT_SECONDS,
            "operational_failures": 0,
            "vocabulary_sha256": sha256_file(
                vocabulary_path
            ),
            "frequency_report_sha256": sha256_file(
                frequency_path
            ),
            "dataset_frozen": False,
            "training_started": False,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

        write_json(
            destination / "vocabulary_manifest.json",
            report,
        )

        destination.rename(OUTPUT)

    print(json.dumps(report, indent=4))

    print("TRAINING_VOCABULARY=PASS")


if __name__ == "__main__":
    main()
