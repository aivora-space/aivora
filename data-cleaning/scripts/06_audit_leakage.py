import json
import hashlib

from pathlib import Path
from itertools import combinations

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data-cleaning/data/interim/poolc_syntax_v2"
OUTPUT = ROOT / "data-cleaning/reports/validation_v2"

SPLITS = ("train", "validation", "test")

COLUMNS = [
    "similar",
    "pair_hash",
    "code1_group",
    "code2_group",
    "code1_sha256",
    "code2_sha256",
    "code1_normalized_sha256",
    "code2_normalized_sha256",
    "code1_bytes",
    "code2_bytes",
    "code1_tokens",
    "code2_tokens",
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def combined_set(table, a, b):
    return set(table[a].to_pylist()) | set(table[b].to_pylist())


def combined_array(table, a, b):
    return np.concatenate([
        table[a].to_numpy(),
        table[b].to_numpy(),
    ])


def percentiles(values):
    return {
        f"p{p}": float(np.percentile(values, p))
        for p in (50, 95, 99, 100)
    }


def load_split(split, manifest):
    path = INPUT / f"validated_{split}.parquet"

    expected = manifest["splits"][split]["output_sha256"]

    if sha256_file(path) != expected:
        raise RuntimeError(f"{split}: SHA-256 mismatch")

    table = pq.read_table(path, columns=COLUMNS)

    groups = combined_set(
        table, "code1_group", "code2_group"
    )

    exact = combined_set(
        table, "code1_sha256", "code2_sha256"
    )

    normalized = combined_set(
        table,
        "code1_normalized_sha256",
        "code2_normalized_sha256",
    )

    pairs = set(table["pair_hash"].to_pylist())

    tokens = combined_array(
        table, "code1_tokens", "code2_tokens"
    )

    sizes = combined_array(
        table, "code1_bytes", "code2_bytes"
    )

    labels = table["similar"].to_numpy()

    if any(table[name].null_count for name in COLUMNS):
        raise RuntimeError(f"{split}: null values")

    if set(labels.tolist()) != {0, 1}:
        raise RuntimeError(f"{split}: invalid classes")

    if len(pairs) != table.num_rows:
        raise RuntimeError(f"{split}: duplicate pair hashes")

    if np.any(tokens <= 0):
        raise RuntimeError(f"{split}: empty tokens")

    if np.any(sizes > 65536) or np.any(sizes <= 0):
        raise RuntimeError(f"{split}: invalid byte count")

    truncated = tokens > 1024

    truncated_pairs = (
        (table["code1_tokens"].to_numpy() > 1024)
        | (table["code2_tokens"].to_numpy() > 1024)
    )

    return {
        "table": table,
        "groups": groups,
        "exact": exact,
        "normalized": normalized,
        "pairs": pairs,
        "statistics": {
            "pairs": table.num_rows,
            "negative_pairs": int(np.sum(labels == 0)),
            "positive_pairs": int(np.sum(labels == 1)),
            "unique_groups": len(groups),
            "unique_exact_fragments": len(exact),
            "unique_normalized_fragments": len(normalized),
            "token_percentiles": percentiles(tokens),
            "byte_percentiles": percentiles(sizes),
            "cnn_truncated_fragments": int(truncated.sum()),
            "cnn_truncated_fragment_rate": float(truncated.mean()),
            "cnn_truncated_pairs": int(truncated_pairs.sum()),
            "cnn_truncated_pair_rate": float(truncated_pairs.mean()),
            "cnn_fragments_without_valid_window": int(
                np.sum(tokens < 3)
            ),
        },
    }


def overlap_pairs(table, hashes):
    a = table["code1_normalized_sha256"].to_pylist()
    b = table["code2_normalized_sha256"].to_pylist()

    return sum(
        x in hashes or y in hashes
        for x, y in zip(a, b)
    )


def main():
    manifest = json.loads(
        (INPUT / "validation_manifest.json").read_text()
    )

    datasets = {
        split: load_split(split, manifest)
        for split in SPLITS
    }

    intersections = {}
    hard_leakage = False

    for a, b in combinations(SPLITS, 2):
        left = datasets[a]
        right = datasets[b]

        result = {
            "shared_groups": len(
                left["groups"] & right["groups"]
            ),
            "shared_exact_hashes": len(
                left["exact"] & right["exact"]
            ),
            "shared_pair_hashes": len(
                left["pairs"] & right["pairs"]
            ),
            "shared_normalized_hashes": len(
                left["normalized"] & right["normalized"]
            ),
            "affected_pairs_in_first_split": overlap_pairs(
                left["table"], right["normalized"]
            ),
            "affected_pairs_in_second_split": overlap_pairs(
                right["table"], left["normalized"]
            ),
        }

        intersections[f"{a}_vs_{b}"] = result

        if any(
            result[key] != 0
            for key in (
                "shared_groups",
                "shared_exact_hashes",
                "shared_pair_hashes",
            )
        ):
            hard_leakage = True

    report = {
        "status": (
            "failed" if hard_leakage else "passed"
        ),
        "total_pairs": sum(
            datasets[s]["table"].num_rows
            for s in SPLITS
        ),
        "statistics": {
            s: datasets[s]["statistics"]
            for s in SPLITS
        },
        "intersections": intersections,
        "normalized_overlap_policy": "report_and_sensitivity",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / "leakage_report.json"

    path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=4))

    if hard_leakage:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
