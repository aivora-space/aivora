import json
import random
import hashlib

from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data-cleaning/data/interim/poolc_syntax_v2/validated_train.parquet"
OUTPUT = ROOT / "data-cleaning/data/audit/label_review_v2"
REPORTS = ROOT / "data-cleaning/reports/validation_v2"

SEED = 42
SAMPLES_PER_CLASS = 50


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    table = pq.read_table(
        INPUT,
        columns=[
            "pair_hash",
            "code1",
            "code2",
            "similar",
        ],
    )

    rows = sorted(
        table.to_pylist(),
        key=lambda row: row["pair_hash"],
    )

    rng = random.Random(SEED)

    selected = []

    for label in (0, 1):
        population = [
            row for row in rows
            if row["similar"] == label
        ]

        selected.extend(
            rng.sample(population, SAMPLES_PER_CLASS)
        )

    rng.shuffle(selected)

    review = []
    answer_key = []

    for index, row in enumerate(selected, start=1):
        review_id = f"R{index:03d}"

        review.append({
            "review_id": review_id,
            "code1": row["code1"],
            "code2": row["code2"],
            "surface_similarity": None,
            "shared_objective": None,
            "ambiguous": None,
            "notes": "",
        })

        answer_key.append({
            "review_id": review_id,
            "pair_hash": row["pair_hash"],
            "poolc_label": row["similar"],
        })

    review_path = OUTPUT / "review_blind.json"
    key_path = OUTPUT / "answer_key.json"

    review_path.write_text(
        json.dumps(review, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    key_path.write_text(
        json.dumps(answer_key, indent=2),
        encoding="utf-8",
    )

    manifest = {
        "status": "prepared_pending_human_review",
        "split": "train",
        "seed": SEED,
        "total_pairs": len(selected),
        "samples_per_class": SAMPLES_PER_CLASS,
        "required_reviewers": 2,
        "completed_reviewers": 0,
        "labels_modified": False,
        "review_sha256": hashlib.sha256(
            review_path.read_bytes()
        ).hexdigest(),
        "answer_key_sha256": hashlib.sha256(
            key_path.read_bytes()
        ).hexdigest(),
    }

    content = json.dumps(manifest, indent=4)

    (REPORTS / "label_audit_manifest.json").write_text(
        content,
        encoding="utf-8",
    )

    print(content)


if __name__ == "__main__":
    main()
