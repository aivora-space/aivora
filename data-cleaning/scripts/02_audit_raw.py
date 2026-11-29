import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports" / "dataset_manifest.json"
OUTPUT = ROOT / "reports" / "raw_audit.json"

BATCH_SIZE = 5_000
LIMIT_BYTES = 65_536

COLUMNS = [
    "code1", "code2", "similar", "pair_id",
    "question_pair_id", "code1_group", "code2_group",
]


def inspect_row(a, b, label, g1, g2):
    issues = set()
    sizes = []

    if label not in (0, 1):
        issues.add("invalid_label")
    if g1 is None or g2 is None:
        issues.add("missing_group")

    for name, code in (("code1", a), ("code2", b)):
        if code is None:
            issues.add(name + "_null")
            sizes.append(0)
            continue

        if not code.strip():
            issues.add(name + "_blank")

        size = len(code.encode("utf-8", errors="strict"))
        sizes.append(size)
        if size > LIMIT_BYTES:
            issues.add(name + "_over_64KiB")

    return issues, sizes


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = sorted(
        (f for f in manifest["files"] if "rows" in f),
        key=lambda f: f["source_path"],
    )

    if not files or len(files) != manifest["train_file_count"]:
        raise RuntimeError("Inventario de archivos inconsistente.")

    labels = Counter()
    nulls = Counter({name: 0 for name in COLUMNS})
    groups = Counter()
    issues = Counter()
    relations = Counter()
    max_bytes = [0, 0]
    total = 0
    flagged_rows = 0
    file_counts = []

    for number, entry in enumerate(files, start=1):
        path = ROOT / entry["local_path"]
        print(
            f"[{number}/{len(files)}] {entry['source_path']}",
            flush=True,
        )

        with path.open("rb") as stream:
            actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"El hash cambió: {path}")

        file_rows = 0
        with pq.ParquetFile(path) as parquet:
            schema = parquet.schema_arrow
            missing = set(COLUMNS) - set(schema.names)
            if missing:
                raise RuntimeError(f"Faltan columnas: {sorted(missing)}")

            for name in ("code1", "code2"):
                if not pyarrow.types.is_string(schema.field(name).type):
                    raise RuntimeError(f"Tipo inesperado en {name}")
            for name in ("similar", "code1_group", "code2_group"):
                if not pyarrow.types.is_integer(schema.field(name).type):
                    raise RuntimeError(f"Tipo inesperado en {name}")

            for batch in parquet.iter_batches(
                batch_size=BATCH_SIZE, columns=COLUMNS
            ):
                for name in COLUMNS:
                    index = batch.schema.get_field_index(name)
                    nulls[name] += batch.column(index).null_count

                data = batch.to_pydict()
                rows = zip(
                    data["code1"], data["code2"], data["similar"],
                    data["code1_group"], data["code2_group"],
                )

                for a, b, label, g1, g2 in rows:
                    labels[str(label)] += 1

                    for group in (g1, g2):
                        if group is not None:
                            groups[group] += 1

                    relation = (
                        "missing_group" if g1 is None or g2 is None
                        else "same_group" if g1 == g2
                        else "different_groups"
                    )
                    relations[f"{label}:{relation}"] += 1

                    row_issues, sizes = inspect_row(a, b, label, g1, g2)
                    issues.update(row_issues)
                    flagged_rows += bool(row_issues)
                    for index in (0, 1):
                        max_bytes[index] = max(max_bytes[index], sizes[index])

                file_rows += batch.num_rows

        if file_rows != entry["rows"]:
            raise RuntimeError(f"Conteo inesperado en {path}")

        total += file_rows
        file_counts.append({
            "source_path": entry["source_path"],
            "rows_scanned": file_rows,
        })
        print(f"  Acumulado: {total:,} filas", flush=True)

    if total != manifest["train_rows_from_metadata"]:
        raise RuntimeError("El total escaneado no coincide con el inventario.")

    report = {
        "stage": "raw_audit_only_not_cleaned",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "revision": manifest["source"]["revision"],
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "pyarrow": pyarrow.__version__,
        "batch_size": BATCH_SIZE,
        "diagnostic_limit_bytes": LIMIT_BYTES,
        "rows_scanned": total,
        "label_counts": dict(sorted(labels.items())),
        "null_counts": dict(nulls),
        "unique_groups": len(groups),
        "group_ids": sorted(groups),
        "group_occurrences": {
            str(group): count for group, count in sorted(groups.items())
        },
        "label_group_relation_counts": dict(sorted(relations.items())),
        "rows_with_initial_flags": flagged_rows,
        "initial_flag_counts": dict(sorted(issues.items())),
        "max_bytes": dict(zip(("code1", "code2"), max_bytes)),
        "files": file_counts,
        "not_checked_yet": [
            "exact_duplicates",
            "conflicting_pair_labels",
            "normalized_duplicates",
            "parser_and_tokenizer_compatibility",
            "historical_overlap",
            "cross_split_leakage",
        ],
    }

    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(OUTPUT)

    print("\nAUDITORÍA INICIAL COMPLETADA")
    for key in (
        "rows_scanned", "label_counts", "unique_groups", "null_counts",
        "label_group_relation_counts", "rows_with_initial_flags",
        "initial_flag_counts", "max_bytes",
    ):
        print(f"{key}: {report[key]}")
    print(f"Reporte: {OUTPUT}")


if __name__ == "__main__":
    main()
