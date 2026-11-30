import hashlib
import json
import subprocess
import tempfile
import time

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data-cleaning/data"

EXACT = DATA / "interim/poolc_exact_v1"
COVERAGE = DATA / "canonical/v2/coverage"
OUTPUT = DATA / "canonical/v2/cohorts"
HISTORICAL = DATA / "interim/poolc_syntax_v2"

REPORTS = ROOT / "data-cleaning/reports/validation_v2"

EVIDENCE = ROOT / "docs/evidence/g3/coverage"

SPLITS = ("train", "validation", "test")

EXPECTED_EXACT = {
    "train": 99991,
    "validation": 10686,
    "test": 10870,
}

SIDES = ("code1", "code2")

NORMALIZED = (
    "code1_normalized_sha256",
    "code2_normalized_sha256",
)


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=4, allow_nan=False)
        + chr(10),
        encoding="utf-8",
    )


def identity(row):
    return row["source_file"], row["source_row"]


def identity_index(table):
    rows = table.select([
        "source_file",
        "source_row",
    ]).to_pylist()

    result = {}

    for index, row in enumerate(rows):
        key = identity(row)

        assert isinstance(key[0], str) and key[0]
        assert type(key[1]) is int and key[1] >= 0
        assert key not in result

        result[key] = index

    return result


def labels(table):
    return dict(sorted(Counter(
        str(value)
        for value in table["similar"].to_pylist()
    ).items()))


def combined_set(table, first, second):
    return (
        set(table[first].to_pylist())
        | set(table[second].to_pylist())
    )


def normalized_hashes(table):
    return combined_set(table, *NORMALIZED)


def percentiles(values):
    return {
        f"p{p}": float(np.percentile(values, p))
        for p in (50, 95, 99, 100)
    }


def summarize(table):
    tokens = np.concatenate([
        table["code1_tokens"].to_numpy(),
        table["code2_tokens"].to_numpy(),
    ])

    sizes = np.concatenate([
        table["code1_bytes"].to_numpy(),
        table["code2_bytes"].to_numpy(),
    ])

    truncated = tokens > 1024

    truncated_pairs = (
        (table["code1_tokens"].to_numpy() > 1024)
        | (table["code2_tokens"].to_numpy() > 1024)
    )

    return {
        "pairs": table.num_rows,
        "labels": labels(table),
        "unique_groups": len(combined_set(
            table, "code1_group", "code2_group"
        )),
        "unique_exact_fragments": len(combined_set(
            table, "code1_sha256", "code2_sha256"
        )),
        "unique_normalized_fragments": len(
            normalized_hashes(table)
        ),
        "token_percentiles": percentiles(tokens),
        "byte_percentiles": percentiles(sizes),
        "cnn_truncated_fragments": int(truncated.sum()),
        "cnn_truncated_fragment_rate": float(
            truncated.mean()
        ),
        "cnn_truncated_pairs": int(
            truncated_pairs.sum()
        ),
        "cnn_truncated_pair_rate": float(
            truncated_pairs.mean()
        ),
        "cnn_fragments_without_valid_window": int(
            np.sum(tokens < 3)
        ),
    }


def validate_cohort(table):
    assert set(labels(table)) == {"0", "1"}

    required = [
        "source_file",
        "source_row",
        "similar",
        "pair_hash",
        "code1_group",
        "code2_group",
    ]

    for side in SIDES:
        required.extend([
            f"{side}_sha256",
            f"{side}_normalized_sha256",
            f"{side}_bytes",
            f"{side}_tokens",
            f"{side}_ast_nodes",
            f"{side}_ast_depth",
        ])

    for field in required:
        assert table[field].null_count == 0, field

    assert len(identity_index(table)) == table.num_rows

    assert (
        len(set(table["pair_hash"].to_pylist()))
        == table.num_rows
    )

    for side in SIDES:
        sizes = table[f"{side}_bytes"].to_numpy()
        tokens = table[f"{side}_tokens"].to_numpy()
        nodes = table[f"{side}_ast_nodes"].to_numpy()
        depths = table[f"{side}_ast_depth"].to_numpy()

        assert np.all((sizes > 0) & (sizes <= 65536))
        assert np.all((tokens > 0) & (tokens <= sizes))
        assert np.all((nodes >= 2) & (nodes <= 65536))
        assert np.all((depths >= 1) & (depths <= 256))
        assert np.all(depths < nodes)


def build_primary(split, coverage_report, destination):
    exact_path = EXACT / f"clean_{split}.parquet"

    coverage_path = (
        COVERAGE / f"coverage_{split}.parquet"
    )

    candidate_path = (
        DATA / "candidates/poolc_v2"
        / f"candidate_{split}.parquet"
    )

    expected = coverage_report["splits"][split]

    assert (
        sha256_file(coverage_path)
        == expected["output_sha256"]
    )

    assert (
        sha256_file(candidate_path)
        == expected["input_sha256"]
    )

    exact_hash = sha256_file(exact_path)

    exact = pq.read_table(exact_path)
    coverage = pq.read_table(coverage_path)

    candidate = pq.read_table(
        candidate_path,
        columns=[
            "source_file",
            "source_row",
            "code1_group",
            "code2_group",
            "similar",
            "pair_id",
        ],
    )

    assert exact.num_rows == EXPECTED_EXACT[split]

    coverage_index = identity_index(coverage)
    candidate_index = identity_index(candidate)

    assert set(coverage_index) == set(candidate_index)
    assert len(identity_index(exact)) == exact.num_rows

    coverage_rows = coverage.to_pylist()
    candidate_rows = candidate.to_pylist()

    retained_indices = []
    measurements = []
    rejection_counts = Counter()

    rejected_path = (
        destination / f"rejected_{split}.jsonl"
    )

    with rejected_path.open("w") as rejected_file:

        for position, row in enumerate(exact.to_pylist()):
            key = identity(row)

            assert key in coverage_index

            audited = coverage_rows[
                coverage_index[key]
            ]

            original = candidate_rows[
                candidate_index[key]
            ]

            assert audited["split"] == split

            for field in (
                "similar",
                "pair_id",
                "code1_group",
                "code2_group",
            ):
                assert row[field] == original[field]

            assert row["similar"] == audited["similar"]
            assert row["pair_id"] == audited["pair_id"]

            for side in SIDES:
                raw = row[side].encode("utf-8")

                digest = hashlib.sha256(raw).hexdigest()

                assert digest == row[f"{side}_sha256"]
                assert digest == audited[f"{side}_sha256"]

                assert (
                    len(raw)
                    == row[f"{side}_bytes"]
                    == audited[f"{side}_bytes"]
                )

            status = audited["pair_status"]

            if status == "operational_failure":
                raise RuntimeError(
                    "Unresolved operational failure"
                )

            if status == "incompatible":
                rejection_counts[status] += 1

                rejected_file.write(json.dumps({
                    "source_file": key[0],
                    "source_row": key[1],
                    "pair_hash": row["pair_hash"],
                    "similar": row["similar"],
                    "code1_error": audited["code1_error_code"],
                    "code2_error": audited["code2_error_code"],
                }) + chr(10))

                continue

            assert status == "compatible"

            assert all(
                audited[f"{side}_status"] == "compatible"
                for side in SIDES
            )

            retained_indices.append(position)
            measurements.append(audited)

    primary = exact.take(
        pa.array(retained_indices, type=pa.int64())
    )

    for side in SIDES:
        for suffix, dtype in (
            ("tokens", pa.int64()),
            ("normalized_sha256", pa.string()),
            ("ast_nodes", pa.int64()),
            ("ast_depth", pa.int64()),
        ):
            field = f"{side}_{suffix}"

            primary = primary.append_column(
                field,
                pa.array(
                    [row[field] for row in measurements],
                    type=dtype,
                ),
            )

    validate_cohort(primary)

    assert (
        primary.num_rows
        + sum(rejection_counts.values())
        == exact.num_rows
    )

    assert sha256_file(exact_path) == exact_hash

    output_path = (
        destination / f"primary_{split}.parquet"
    )

    pq.write_table(
        primary,
        output_path,
        compression="zstd",
    )

    assert pq.read_table(output_path).equals(primary)

    report = {
        "input_pairs": exact.num_rows,
        "retained_pairs": primary.num_rows,
        "rejected_pairs": sum(rejection_counts.values()),
        "rejection_counts": dict(rejection_counts),
        "exact_input_sha256": exact_hash,
        "coverage_input_sha256": sha256_file(coverage_path),
        "output_sha256": sha256_file(output_path),
        "rejections_sha256": sha256_file(rejected_path),
        "statistics": summarize(primary),
    }

    print(
        split,
        "EXACT:", exact.num_rows,
        "PRIMARY:", primary.num_rows,
        "REJECTED:", report["rejected_pairs"],
        flush=True,
    )

    return primary, report


def affected_pairs(table, hashes):
    first = table[NORMALIZED[0]].to_pylist()
    second = table[NORMALIZED[1]].to_pylist()

    return sum(
        a in hashes or b in hashes
        for a, b in zip(first, second)
    )


def audit_leakage(tables, strict_normalized=False):
    sets = {}

    for split, table in tables.items():
        validate_cohort(table)

        sets[split] = {
            "groups": combined_set(
                table, "code1_group", "code2_group"
            ),
            "exact": combined_set(
                table, "code1_sha256", "code2_sha256"
            ),
            "pairs": set(table["pair_hash"].to_pylist()),
            "normalized": normalized_hashes(table),
            "identities": set(identity_index(table)),
        }

    intersections = {}

    for first, second in combinations(SPLITS, 2):
        left = sets[first]
        right = sets[second]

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
            "shared_source_identities": len(
                left["identities"] & right["identities"]
            ),
            "affected_pairs_in_first_split": affected_pairs(
                tables[first], right["normalized"]
            ),
            "affected_pairs_in_second_split": affected_pairs(
                tables[second], left["normalized"]
            ),
        }

        for field in (
            "shared_groups",
            "shared_exact_hashes",
            "shared_pair_hashes",
            "shared_source_identities",
        ):
            assert result[field] == 0, (first, second, field)

        if strict_normalized:
            assert result["shared_normalized_hashes"] == 0

        intersections[f"{first}_vs_{second}"] = result

    return intersections


def sensitivity_partition(table, seen):
    if not seen:
        return table, table.slice(0, 0)

    forbidden = pa.array(
        sorted(seen),
        type=pa.string(),
    )

    excluded = pc.or_(
        pc.is_in(table[NORMALIZED[0]], value_set=forbidden),
        pc.is_in(table[NORMALIZED[1]], value_set=forbidden),
    )

    return (
        table.filter(pc.invert(excluded)),
        table.filter(excluded),
    )


def build_sensitivity(primary, destination):
    tables = {}
    reports = {}
    seen = set()

    for split in SPLITS:
        table = primary[split]

        retained, rejected = sensitivity_partition(
            table, seen
        )

        validate_cohort(retained)

        hashes = normalized_hashes(retained)

        assert not hashes.intersection(seen)

        seen.update(hashes)

        assert (
            retained.num_rows + rejected.num_rows
            == table.num_rows
        )

        path = (
            destination / f"sensitivity_{split}.parquet"
        )

        pq.write_table(
            retained,
            path,
            compression="zstd",
        )

        assert pq.read_table(path).equals(retained)

        exclusions_path = (
            destination / f"excluded_{split}.jsonl"
        )

        with exclusions_path.open("w") as file:
            for row in rejected.select([
                "source_file",
                "source_row",
                "pair_hash",
                "similar",
                *NORMALIZED,
            ]).to_pylist():
                file.write(json.dumps(row) + chr(10))

        tables[split] = retained

        reports[split] = {
            "input_pairs": table.num_rows,
            "retained_pairs": retained.num_rows,
            "excluded_pairs": rejected.num_rows,
            "input_labels": labels(table),
            "retained_labels": labels(retained),
            "excluded_labels": labels(rejected),
            "output_sha256": sha256_file(path),
            "exclusions_sha256": sha256_file(exclusions_path),
            "statistics": summarize(retained),
        }

        print(
            split,
            "SENSITIVITY:", retained.num_rows,
            "EXCLUDED:", rejected.num_rows,
            flush=True,
        )

    assert tables["train"].equals(primary["train"])

    return tables, reports


def compare_historical(split, primary, historical_report):
    path = HISTORICAL / f"validated_{split}.parquet"

    expected = historical_report["splits"][split]

    assert (
        sha256_file(path)
        == expected["input_sha256"]
    )

    old = pq.read_table(path)

    old_index = identity_index(old)
    new_index = identity_index(primary)

    old_rows = old.select([
        "pair_hash",
        "similar",
        "code1_tokens",
        "code2_tokens",
        *NORMALIZED,
    ]).to_pylist()

    new_rows = primary.select([
        "pair_hash",
        "similar",
        "code1_tokens",
        "code2_tokens",
        *NORMALIZED,
    ]).to_pylist()

    shared = old_index.keys() & new_index.keys()

    changed_tokens = 0
    changed_normalized = 0
    changed_pairs = 0

    for key in shared:
        previous = old_rows[old_index[key]]
        current = new_rows[new_index[key]]

        assert previous["pair_hash"] == current["pair_hash"]
        assert previous["similar"] == current["similar"]

        changed = False

        for side in SIDES:
            field = f"{side}_tokens"

            if previous[field] != current[field]:
                changed_tokens += 1
                changed = True

            field = f"{side}_normalized_sha256"

            if previous[field] != current[field]:
                changed_normalized += 1
                changed = True

        changed_pairs += int(changed)

    return {
        "historical_pairs": old.num_rows,
        "canonical_pairs": primary.num_rows,
        "shared_records": len(shared),
        "historical_only_records": len(
            old_index.keys() - new_index.keys()
        ),
        "canonical_only_records": len(
            new_index.keys() - old_index.keys()
        ),
        "changed_token_count_occurrences": changed_tokens,
        "changed_normalized_hash_occurrences": (
            changed_normalized
        ),
        "shared_pairs_with_measurement_changes": changed_pairs,
    }


def main():
    started = time.perf_counter()

    if OUTPUT.exists():
        raise RuntimeError(
            "Cohort output already exists; refusing overwrite"
        )

    coverage_report = load_json(
        COVERAGE / "coverage_report.json"
    )

    assert (
        sha256_file(COVERAGE / "coverage_report.json")
        == sha256_file(EVIDENCE / "coverage_report.json")
    )

    assert coverage_report["status"] == "completed"

    assert (
        coverage_report["overall_pairs"]["operational_failures"]
        == 0
    )

    historical_report = load_json(
        REPORTS / "sensitivity_report.json"
    )

    assert historical_report["status"] == "passed"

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
        prefix=".cohorts-",
        dir=OUTPUT.parent,
    ) as temporary:

        destination = Path(temporary) / "results"
        destination.mkdir()

        primary = {}
        primary_reports = {}

        for split in SPLITS:
            table, report = build_primary(
                split,
                coverage_report,
                destination,
            )

            primary[split] = table
            primary_reports[split] = report

        primary_leakage = audit_leakage(primary)

        sensitivity, sensitivity_reports = (
            build_sensitivity(primary, destination)
        )

        sensitivity_leakage = audit_leakage(
            sensitivity,
            strict_normalized=True,
        )

        comparison = {
            split: compare_historical(
                split,
                primary[split],
                historical_report,
            )
            for split in SPLITS
        }

        total_primary = sum(
            table.num_rows
            for table in primary.values()
        )

        total_sensitivity = sum(
            table.num_rows
            for table in sensitivity.values()
        )

        assert sum(
            EXPECTED_EXACT.values()
        ) == 121547

        result = {
            "status": "passed",
            "base_git_revision": revision,
            "implementation_sha256": sha256_file(
                Path(__file__)
            ),
            "coverage_report_sha256": sha256_file(
                COVERAGE / "coverage_report.json"
            ),
            "historical_sensitivity_report_sha256": (
                sha256_file(
                    REPORTS / "sensitivity_report.json"
                )
            ),
            "protocol": "EXTRACTOR-01",
            "row_identity": [
                "source_file",
                "source_row",
            ],
            "primary_policy": "canonical_compatible_exact_clean",
            "normalized_overlap_policy": (
                "report_and_sensitivity"
            ),
            "sensitivity_policy": (
                "train_then_validation_then_test"
            ),
            "primary_cohort_modified_by_sensitivity": False,
            "total_exact_clean_pairs": 121547,
            "total_primary_pairs": total_primary,
            "total_compatibility_rejections": (
                121547 - total_primary
            ),
            "total_sensitivity_pairs": total_sensitivity,
            "total_sensitivity_exclusions": (
                total_primary - total_sensitivity
            ),
            "primary": primary_reports,
            "sensitivity": sensitivity_reports,
            "primary_leakage": primary_leakage,
            "sensitivity_leakage": sensitivity_leakage,
            "historical_comparison": comparison,
            "dataset_frozen": False,
            "training_started": False,
            "elapsed_seconds": round(
                time.perf_counter() - started, 6
            ),
        }

        write_json(
            destination / "cohort_manifest.json",
            result,
        )

        destination.rename(OUTPUT)

    print(json.dumps(result, indent=4))
    print("CANONICAL_COHORTS=PASS")


if __name__ == "__main__":
    main()
