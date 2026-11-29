import argparse
import csv
import hashlib
import io
import json
import math
import platform
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
BATCH_SIZE = 2_000
LIMIT_BYTES = 65_536
HISTORY_SHA256 = "66da6e71710a6eac7e9c92c1f3586500752c4e7c59660cf6e69fb88fe5582c25"
EXTRA_FIELDS = [
    pa.field("code1_sha256", pa.string()),
    pa.field("code2_sha256", pa.string()),
    pa.field("pair_hash", pa.string()),
    pa.field("code1_bytes", pa.int64()),
    pa.field("code2_bytes", pa.int64()),
]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def contained_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError(f"Ruta fuera de data-cleaning: {name}")
    return path


def pair_digest(h1, h2):
    return hashlib.sha256(b"".join(sorted((bytes.fromhex(h1), bytes.fromhex(h2))))).hexdigest()


def load_history(path):
    path = Path(path)
    outer_hash = digest(path)
    nested_name = "proyecto_final_CNN/poolc_prepared.zip"
    with zipfile.ZipFile(path) as outer:
        if outer.namelist().count(nested_name) == 1:
            payload = outer.read(nested_name)
            source_kind = "nested_zip"
        elif outer.namelist().count("poolc_prepared/train.csv") == 1:
            payload = path.read_bytes()
            source_kind = "prepared_zip"
        else:
            raise RuntimeError("El ZIP no contiene el histórico esperado.")
    payload_hash = hashlib.sha256(payload).hexdigest()
    if payload_hash != HISTORY_SHA256:
        raise RuntimeError("El histórico no coincide con el ZIP verificado para este protocolo.")
    csv.field_size_limit(sys.maxsize)
    all_hashes = set()
    all_pairs = set()
    per_split_hashes = {}
    per_split_groups = {}
    report = {"source_filename": path.name, "source_sha256": outer_hash,
              "source_kind": source_kind, "prepared_zip_sha256": payload_hash,
              "splits": {}}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for split, expected_rows in zip(SPLITS, (2_100, 450, 450)):
            name = f"poolc_prepared/{split}.csv"
            if archive.namelist().count(name) != 1:
                raise RuntimeError(f"Entrada histórica ausente o repetida: {name}")
            data = archive.read(name)
            rows = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
            labels = Counter()
            hashes = set()
            groups = set()
            count = 0
            for row in rows:
                if row["partition"] != split or row["similar"] not in ("0", "1"):
                    raise RuntimeError("Etiqueta o partición histórica inválida.")
                if not row["code1"].strip() or not row["code2"].strip():
                    raise RuntimeError("El histórico contiene código vacío.")
                h1 = hashlib.sha256(row["code1"].encode("utf-8")).hexdigest()
                h2 = hashlib.sha256(row["code2"].encode("utf-8")).hexdigest()
                legacy_pair = "|".join(sorted((h1, h2)))
                if (row["hash1"], row["hash2"], row["pair_hash"]) != (h1, h2, legacy_pair):
                    raise RuntimeError("Un hash histórico no coincide con el texto.")
                key = pair_digest(h1, h2)
                if key in all_pairs:
                    raise RuntimeError("El histórico contiene un par duplicado.")
                all_pairs.add(key)
                hashes.update((h1, h2))
                groups.update((int(row["code1_group"]), int(row["code2_group"])))
                labels[row["similar"]] += 1
                count += 1
            if count != expected_rows or dict(labels) != {"0": expected_rows // 2, "1": expected_rows // 2}:
                raise RuntimeError("Los conteos históricos no coinciden con la revisión verificada.")
            per_split_hashes[split] = hashes
            per_split_groups[split] = groups
            all_hashes.update(hashes)
            report["splits"][split] = {
                "rows": count, "label_counts": dict(labels), "groups": len(groups),
                "unique_snippets": len(hashes), "csv_sha256": hashlib.sha256(data).hexdigest(),
            }
    for left, right in combinations(SPLITS, 2):
        if per_split_hashes[left] & per_split_hashes[right] or per_split_groups[left] & per_split_groups[right]:
            raise RuntimeError("El histórico contiene intersecciones entre particiones.")
    report.update({"rows": len(all_pairs), "unique_snippets": len(all_hashes),
                   "snippet_sha256": sorted(all_hashes)})
    return all_hashes, report


def inspect_row(row, split, index, assignment):
    reasons = []
    label = row["similar"]
    if type(label) is not int or label not in (0, 1):
        reasons.append("invalid_label")
    groups = (row["code1_group"], row["code2_group"])
    if any(type(group) is not int for group in groups):
        reasons.append("missing_or_invalid_group")
    else:
        if any(assignment.get(str(group)) != split for group in groups):
            raise RuntimeError("Un candidato contradice la asignación de grupos congelada.")
    hashes = []
    sizes = []
    for field in ("code1", "code2"):
        text = row[field]
        h = None
        size = None
        if text is None:
            reasons.append(f"{field}_null")
        elif not isinstance(text, str):
            reasons.append(f"{field}_not_string")
        else:
            try:
                raw = text.encode("utf-8", errors="strict")
                h = hashlib.sha256(raw).hexdigest()
                size = len(raw)
                if not text.strip():
                    reasons.append(f"{field}_blank")
                if size > LIMIT_BYTES:
                    reasons.append(f"{field}_over_64KiB")
            except UnicodeEncodeError:
                reasons.append(f"{field}_invalid_utf8")
        hashes.append(h)
        sizes.append(size)
    return {
        "index": index, "split": split, "source_file": row["source_file"],
        "source_row": row["source_row"], "label": label, "groups": groups,
        "hashes": hashes, "bytes": sizes,
        "pair_hash": pair_digest(*hashes) if all(hashes) else None,
        "reasons": reasons, "evidence": {},
    }


def location(row):
    return {key: row[key] for key in ("split", "source_file", "source_row")}


def filter_rows(records, history):
    label_sets = defaultdict(set)
    for rows in records.values():
        for row in rows:
            if row["pair_hash"] and type(row["label"]) is int and row["label"] in (0, 1):
                label_sets[row["pair_hash"]].add(row["label"])
    conflicts = {key for key, labels in label_sets.items() if len(labels) > 1}
    earlier = {}
    for split in SPLITS:
        representatives = {}
        retained_hashes = {}
        for row in sorted(records[split], key=lambda item: (item["source_file"], item["source_row"])):
            if row["pair_hash"] in conflicts:
                row["reasons"].append("conflicting_pair_labels")
            if row["reasons"]:
                continue
            key = row["pair_hash"]
            if key in representatives:
                row["reasons"].append("duplicate_pair")
                row["evidence"]["representative"] = location(representatives[key])
                continue
            representatives[key] = row
            historical_hits = sorted(set(row["hashes"]) & history)
            if split != "train" and historical_hits:
                row["reasons"].append("historical_snippet_overlap")
                row["evidence"]["historical_hashes"] = historical_hits
                continue
            shared = sorted(set(row["hashes"]) & earlier.keys())
            if shared:
                row["reasons"].append("cross_split_snippet_overlap")
                row["evidence"]["earlier_occurrences"] = [
                    {"sha256": h, **earlier[h]} for h in shared
                ]
                continue
            for h in row["hashes"]:
                retained_hashes.setdefault(h, location(row))
        earlier.update(retained_hashes)
    return conflicts


def percentiles(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"count": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {"count": len(values), "min": values[0], "max": values[-1],
            **{name: values[math.ceil(q * len(values)) - 1]
               for name, q in (("p50", .5), ("p95", .95), ("p99", .99))}}


def summarize(rows):
    group_counts = Counter(g for row in rows for g in row["groups"] if type(g) is int)
    return {
        "rows": len(rows), "label_counts": dict(sorted(Counter(str(row["label"]) for row in rows).items())),
        "groups": len(group_counts), "group_occurrences": dict(sorted(group_counts.items())),
        "unique_snippets": len({h for row in rows for h in row["hashes"] if h}),
        "bytes_per_snippet_occurrence": percentiles(size for row in rows for size in row["bytes"]),
    }


def overlaps(records, history):
    hashes = {s: {h for row in records[s] for h in row["hashes"] if h} for s in SPLITS}
    groups = {s: {g for row in records[s] for g in row["groups"] if type(g) is int} for s in SPLITS}
    return {
        "between_splits": {
            f"{left}__{right}": {"exact_snippets": len(hashes[left] & hashes[right]),
                                  "groups": len(groups[left] & groups[right])}
            for left, right in combinations(SPLITS, 2)
        },
        "historical_exact_snippets": {s: len(hashes[s] & history) for s in SPLITS},
    }


def main(historical_zip, root=ROOT):
    root = Path(root).resolve()
    candidate_path = root / "reports/candidate_manifest.json"
    assignment_path = root / "config/group_assignment.json"
    destination = root / "data/interim/poolc_exact_v1"
    report_destination = root / "reports/cleaning_v1"
    if destination.exists() or report_destination.exists():
        raise RuntimeError("Ya existe una salida de limpieza v1; no se sobrescribió.")
    manifest = read_json(candidate_path)
    frozen = read_json(assignment_path)
    if manifest["stage"] != "candidates_before_cleaning" or set(manifest["splits"]) != set(SPLITS):
        raise RuntimeError("El manifiesto no corresponde a los candidatos esperados.")
    if manifest["assignment_sha256"] != digest(assignment_path) or manifest["protocol"] != frozen:
        raise RuntimeError("La asignación de grupos cambió respecto al muestreo.")
    input_hashes = {"candidate_manifest": digest(candidate_path), "group_assignment": digest(assignment_path)}
    history, history_report = load_history(historical_zip)
    print(f"Histórico verificado: {history_report['rows']:,} pares; {len(history):,} fragmentos únicos", flush=True)
    records = {}
    source_paths = {}
    schema = None
    provenance = set()
    required = {"code1", "code2", "similar", "pair_id", "question_pair_id",
                "code1_group", "code2_group", "source_file", "source_row"}
    for split in SPLITS:
        entry = manifest["splits"][split]
        path = contained_path(root, entry["path"])
        if digest(path) != entry["sha256"]:
            raise RuntimeError(f"El hash del candidato cambió: {split}")
        source_paths[split] = path
        records[split] = []
        with pq.ParquetFile(path) as parquet:
            current = parquet.schema_arrow.remove_metadata()
            if not required.issubset(current.names) or set(current.names) & {f.name for f in EXTRA_FIELDS}:
                raise RuntimeError("Columnas ausentes o columnas de limpieza preexistentes.")
            for name in ("code1", "code2", "source_file"):
                if not pa.types.is_string(current.field(name).type):
                    raise RuntimeError(f"Tipo inesperado en {name}.")
            for name in ("similar", "code1_group", "code2_group", "source_row"):
                if not pa.types.is_integer(current.field(name).type):
                    raise RuntimeError(f"Tipo inesperado en {name}.")
            if schema is None:
                schema = current
            elif not schema.equals(current):
                raise RuntimeError("Los candidatos tienen esquemas diferentes.")
            index = 0
            for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                for row in batch.to_pylist():
                    key = (row["source_file"], row["source_row"])
                    if not key[0] or type(key[1]) is not int or key[1] < 0 or key in provenance:
                        raise RuntimeError("Procedencia ausente, inválida o repetida.")
                    provenance.add(key)
                    records[split].append(inspect_row(row, split, index, frozen["assignment"]))
                    index += 1
        if index != entry["rows"]:
            raise RuntimeError(f"Conteo inesperado: {split}")
        print(f"{split}: {index:,} candidatos examinados", flush=True)
    before = overlaps(records, history)
    conflicts = filter_rows(records, history)
    retained = {s: [r for r in records[s] if not r["reasons"]] for s in SPLITS}
    after = overlaps(retained, history)
    if any(any(values.values()) for values in after["between_splits"].values()):
        raise RuntimeError("Persisten intersecciones exactas o de grupos.")
    if any(after["historical_exact_snippets"][s] for s in ("validation", "test")):
        raise RuntimeError("Persiste contaminación histórica en validación o prueba.")
    if any(len({r["pair_hash"] for r in retained[s]}) != len(retained[s]) for s in SPLITS):
        raise RuntimeError("Persisten pares duplicados.")
    missing_classes = [s for s in SPLITS if {r["label"] for r in retained[s]} != {0, 1}]
    report = {
        "stage": "exact_cleaning_blocked" if missing_classes else "exact_cleaning_complete_pending_representation",
        "ready_for_training": False, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": frozen["revision"], "inputs_sha256": input_hashes,
        "script_sha256": digest(Path(__file__)), "python": platform.python_version(), "pyarrow": pa.__version__,
        "policy": {"version": "poolc_exact_cleaning_v1", "max_utf8_bytes": LIMIT_BYTES,
                   "snippet_hash": "SHA-256 of original UTF-8 bytes",
                   "pair_hash": "SHA-256 of concatenated sorted 32-byte snippet digests",
                   "conflict_scope": "all hashable candidate pairs across three splits with binary labels",
                   "duplicate_order": ["source_file", "source_row"], "split_precedence": list(SPLITS),
                   "filter_order": ["content_and_global_conflicts", "within_split_duplicates",
                                    "historical_overlap", "cross_split_overlap"],
                   "historical_scope": "all three historical splits excluded from new validation and test",
                   "refill": False, "text_transformations": None,
                   "length_percentiles": "nearest rank, both snippet occurrences per pair"},
        "global_conflicting_pairs": len(conflicts), "splits_missing_classes": missing_classes,
        "remaining_checks": ["frozen_parser_compatibility", "frozen_lexer_nonempty_tokens",
                             "normalized_token_overlap_and_sensitivity", "token_lengths_and_cnn_truncation",
                             "common_cohort_freeze", "human_label_review_or_declared_unavailability"],
        "splits": {},
    }
    for split in SPLITS:
        rejected = [r for r in records[split] if r["reasons"]]
        first_reasons = sorted({r["reasons"][0] for r in rejected})
        report["splits"][split] = {
            "before": summarize(records[split]), "after": summarize(retained[split]), "rejected": len(rejected),
            "reason_counts": dict(Counter(reason for r in rejected for reason in r["reasons"])),
            "primary_reason_counts": dict(Counter(r["reasons"][0] for r in rejected)),
            "rejected_by_label": dict(Counter(str(r["label"]) for r in rejected)),
            "rejected_by_primary_reason": {reason: summarize([r for r in rejected if r["reasons"][0] == reason])
                                           for reason in first_reasons},
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cleaning-", dir=destination.parent) as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        output_schema = pa.schema(list(schema) + EXTRA_FIELDS)
        artifacts = {}
        for split in SPLITS:
            filename = f"clean_{split}.parquet"
            metadata = {r["index"]: r for r in retained[split]}
            written = 0
            with pq.ParquetFile(source_paths[split]) as parquet, pq.ParquetWriter(
                ready / filename, output_schema, compression="zstd"
            ) as writer:
                index = 0
                for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                    rows = []
                    for row in batch.to_pylist():
                        info = metadata.get(index)
                        if info is not None:
                            row.update(dict(zip((f.name for f in EXTRA_FIELDS),
                                                (*info["hashes"], info["pair_hash"], *info["bytes"]))))
                            rows.append(row)
                        index += 1
                    if rows:
                        writer.write_table(pa.Table.from_pylist(rows, schema=output_schema))
                        written += len(rows)
            if written != len(retained[split]) or digest(source_paths[split]) != manifest["splits"][split]["sha256"]:
                raise RuntimeError("La escritura no coincide o la entrada cambió durante el proceso.")
            artifacts[filename] = {"sha256": digest(ready / filename), "bytes": (ready / filename).stat().st_size,
                                   "rows": written, "path": (destination / filename).relative_to(root).as_posix()}
        with (ready / "rejection_log.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for split in SPLITS:
                for row in records[split]:
                    if row["reasons"]:
                        item = {**location(row), "candidate_row": row["index"], "label": row["label"],
                                "pair_hash": row["pair_hash"], "snippet_sha256": row["hashes"],
                                "bytes": row["bytes"], "primary_reason": row["reasons"][0],
                                "reasons": row["reasons"], "evidence": row["evidence"]}
                        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(ready / "historical_manifest.json", history_report)
        write_json(ready / "leakage_report.json", {"before": before, "after": after,
                   "scope": "exact UTF-8 snippet hashes and group identifiers; normalized overlap pending"})
        for filename in ("rejection_log.jsonl", "historical_manifest.json", "leakage_report.json"):
            artifacts[filename] = {"sha256": digest(ready / filename), "bytes": (ready / filename).stat().st_size}
        report["artifacts"] = artifacts
        if digest(candidate_path) != input_hashes["candidate_manifest"] or digest(assignment_path) != input_hashes["group_assignment"]:
            raise RuntimeError("Un manifiesto cambió durante la limpieza.")
        write_json(ready / "cleaning_manifest.json", report)
        ready.rename(destination)
    with tempfile.TemporaryDirectory(prefix=".cleaning-report-", dir=report_destination.parent) as temp:
        staged = Path(temp) / "ready"
        staged.mkdir()
        for filename in ("cleaning_manifest.json", "historical_manifest.json", "leakage_report.json", "rejection_log.jsonl"):
            shutil.copyfile(destination / filename, staged / filename)
        staged.rename(report_destination)
    print("\nLIMPIEZA EXACTA BLOQUEADA" if missing_classes else "\nLIMPIEZA EXACTA COMPLETADA")
    for split in SPLITS:
        values = report["splits"][split]
        print(f"{split}: {values['after']['rows']:,} conservados; {values['rejected']:,} descartados; clases: {values['after']['label_counts']}")
        print(f"  Motivos principales: {values['primary_reason_counts']}")
    print(f"Pares con etiquetas contradictorias: {len(conflicts):,}")
    print(f"Intersecciones exactas finales: {after['between_splits']}")
    print(f"Coincidencias históricas finales: {after['historical_exact_snippets']}")
    print("Listo para entrenar: NO; faltan parser, lexer y cohorte común.")
    print(f"Reporte: {report_destination / 'cleaning_manifest.json'}")
    if missing_classes:
        raise SystemExit("Alguna partición perdió una clase. Revisar el reporte antes de continuar.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical-zip", type=Path, required=True)
    args = parser.parse_args()
    main(args.historical_zip)



