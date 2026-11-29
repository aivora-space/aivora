import json

from pathlib import Path
from collections import Counter

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/interim/poolc_exact_v1"
VALIDATED = ROOT / "data-cleaning/data/interim/poolc_syntax_v2"
OUTPUT = ROOT / "data-cleaning/reports/validation_v2"

SPLITS = ("train", "validation", "test")


def length_bucket(size):
    for limit in (256, 512, 1024, 2048, 4096, 8192, 16384, 65536):
        if size <= limit:
            return f"le_{limit}"

    return "over_65536"


def analyze_split(split):
    source = pq.read_table(
        INPUT / f"clean_{split}.parquet",
        columns=[
            "pair_hash",
            "similar",
            "code1_bytes",
            "code2_bytes",
        ],
    )

    validated = pq.read_table(
        VALIDATED / f"validated_{split}.parquet",
        columns=[
            "pair_hash",
            "code1_group",
            "code2_group",
        ],
    )

    accepted = set(
        validated["pair_hash"].to_pylist()
    )

    group_a = validated["code1_group"].to_pylist()
    group_b = validated["code2_group"].to_pylist()

    fragment_frequency = Counter(group_a + group_b)

    pair_frequency = Counter()

    for a, b in zip(group_a, group_b):
        pair_frequency.update({a, b})

    lengths = {}

    for row in source.to_pylist():
        size = max(
            row["code1_bytes"],
            row["code2_bytes"],
        )

        bucket = length_bucket(size)

        if bucket not in lengths:
            lengths[bucket] = Counter()

        counts = lengths[bucket]

        counts["total"] += 1

        if row["pair_hash"] in accepted:
            counts["accepted"] += 1
        else:
            counts["rejected"] += 1

            counts[
                f"rejected_class_{row['similar']}"
            ] += 1

    for counts in lengths.values():
        counts["rejection_rate"] = (
            counts["rejected"] / counts["total"]
        )

    frequencies = np.array(
        list(fragment_frequency.values())
    )

    return {
        "pairs": validated.num_rows,
        "groups": len(fragment_frequency),
        "fragment_frequency_by_group": dict(
            sorted(fragment_frequency.items())
        ),
        "pair_frequency_by_group": dict(
            sorted(pair_frequency.items())
        ),
        "group_frequency_summary": {
            "minimum": int(frequencies.min()),
            "median": float(np.median(frequencies)),
            "maximum": int(frequencies.max()),
        },
        "rejections_by_max_fragment_bytes": lengths,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    report = {
        split: analyze_split(split)
        for split in SPLITS
    }

    content = json.dumps(report, indent=4)

    (OUTPUT / "dataset_statistics.json").write_text(
        content,
        encoding="utf-8",
    )

    for split, result in report.items():
        print(json.dumps({
            "split": split,
            "pairs": result["pairs"],
            "groups": result["groups"],
            "group_frequency_summary":
                result["group_frequency_summary"],
            "rejections_by_max_fragment_bytes":
                result["rejections_by_max_fragment_bytes"],
        }, indent=4))


if __name__ == "__main__":
    main()
