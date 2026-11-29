import hashlib
import json
import platform
import random
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 5_000
SEED = 42
QUOTAS = {
    "train": {0: 50_000, 1: 50_000},
    "validation": {0: 7_500, 1: 7_500},
    "test": {0: 7_500, 1: 7_500},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assign_groups(group_ids):
    ids = sorted(group_ids)
    if len(ids) != len(set(ids)) or any(type(g) is not int for g in ids):
        raise RuntimeError("La lista de grupos debe contener enteros únicos.")
    shuffled = np.random.Generator(np.random.PCG64(SEED)).permutation(ids)
    n_train = len(ids) * 70 // 100
    n_validation = len(ids) * 15 // 100
    blocks = {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_validation],
        "test": shuffled[n_train + n_validation:],
    }
    if any(len(values) == 0 for values in blocks.values()):
        raise RuntimeError("No hay grupos suficientes para las tres particiones.")
    return {
        str(int(group)): split
        for split, values in blocks.items()
        for group in values
    }


def main():
    manifest_path = ROOT / "reports" / "dataset_manifest.json"
    audit_path = ROOT / "reports" / "raw_audit.json"
    assignment_path = ROOT / "config" / "group_assignment.json"
    report_path = ROOT / "reports" / "candidate_manifest.json"
    destination = ROOT / "data" / "candidates" / "poolc_v2"

    manifest = read_json(manifest_path)
    audit = read_json(audit_path)
    manifest_hash = sha256(manifest_path)

    if audit["stage"] != "raw_audit_only_not_cleaned":
        raise RuntimeError("No se encontró una auditoría inicial válida.")
    if audit["manifest_sha256"] != manifest_hash:
        raise RuntimeError("La auditoría corresponde a otro manifiesto.")
    if audit["revision"] != manifest["source"]["revision"]:
        raise RuntimeError("La revisión del dataset no coincide.")
    if audit["rows_scanned"] != manifest["train_rows_from_metadata"]:
        raise RuntimeError("El total de la auditoría no coincide.")
    if audit["unique_groups"] != len(audit["group_ids"]):
        raise RuntimeError("El inventario de grupos no coincide.")
    if destination.exists():
        raise RuntimeError(f"Ya existe una muestra en {destination}; no se sobrescribió.")

    assignment = assign_groups(audit["group_ids"])
    group_counts = dict(Counter(assignment.values()))
    frozen = {
        "protocol_version": "poolc_candidates_v1",
        "revision": manifest["source"]["revision"],
        "manifest_sha256": manifest_hash,
        "audit_sha256": sha256(audit_path),
        "seed": SEED,
        "group_rng": "NumPy PCG64",
        "group_order": "ascending_integer",
        "group_percentages": {"train": 70, "validation": 15, "test": 15},
        "group_counts": group_counts,
        "reservoir_rng": "Python random.Random shared across buckets",
        "quotas_per_class": QUOTAS,
        "batch_size": BATCH_SIZE,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
        "script_sha256": sha256(Path(__file__)),
        "assignment": dict(sorted(assignment.items(), key=lambda item: int(item[0]))),
    }
    frozen = json.loads(json.dumps(frozen))
    if assignment_path.exists():
        if read_json(assignment_path) != frozen:
            raise RuntimeError("La partición existente usa otra configuración o entradas.")
    else:
        save_json(assignment_path, frozen)

    files = sorted(
        (entry for entry in manifest["files"] if "rows" in entry),
        key=lambda entry: entry["source_path"],
    )
    if not files or len(files) != manifest["train_file_count"]:
        raise RuntimeError("Inventario de archivos inconsistente.")

    buckets = {(split, label): [] for split in QUOTAS for label in (0, 1)}
    seen = Counter({key: 0 for key in buckets})
    cross_split = Counter()
    rng = random.Random(SEED)
    schema = None
    scanned = 0

    print(f"Grupos por partición: {group_counts}", flush=True)
    for number, entry in enumerate(files, start=1):
        path = ROOT / entry["local_path"]
        print(f"[{number}/{len(files)}] {entry['source_path']}", flush=True)
        if sha256(path) != entry["sha256"]:
            raise RuntimeError(f"El hash cambió: {path}")
        file_rows = 0
        with pq.ParquetFile(path) as parquet:
            current = parquet.schema_arrow.remove_metadata()
            if schema is None:
                schema = current
                if {"source_file", "source_row"} & set(schema.names):
                    raise RuntimeError("Las columnas de procedencia ya existen.")
            elif not schema.equals(current):
                raise RuntimeError("Los esquemas de los archivos son diferentes.")

            for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                data = batch.to_pydict()
                for index in range(batch.num_rows):
                    label = data["similar"][index]
                    g1 = data["code1_group"][index]
                    g2 = data["code2_group"][index]
                    if label not in (0, 1):
                        raise RuntimeError("Se encontró una etiqueta inválida.")
                    s1 = assignment.get(str(g1))
                    s2 = assignment.get(str(g2))
                    if s1 is None or s2 is None:
                        raise RuntimeError("Se encontró un grupo ausente de la auditoría.")
                    if s1 != s2:
                        cross_split[str(label)] += 1
                        continue

                    key = (s1, label)
                    seen[key] += 1
                    bucket = buckets[key]
                    quota = QUOTAS[s1][label]
                    position = len(bucket) if len(bucket) < quota else rng.randrange(seen[key])
                    if position < quota:
                        row = {name: values[index] for name, values in data.items()}
                        row["source_file"] = entry["source_path"]
                        row["source_row"] = file_rows + index
                        if len(bucket) < quota:
                            bucket.append(row)
                        else:
                            bucket[position] = row
                file_rows += batch.num_rows

        if file_rows != entry["rows"]:
            raise RuntimeError(f"Conteo inesperado: {path}")
        scanned += file_rows
        print(f"  Filas recorridas: {scanned:,}", flush=True)

    if scanned != audit["rows_scanned"]:
        raise RuntimeError("El total recorrido no coincide con la auditoría.")
    if sum(seen.values()) + sum(cross_split.values()) != scanned:
        raise RuntimeError("Los conteos de elegibilidad no coinciden.")
    if any(not bucket for bucket in buckets.values()):
        raise RuntimeError("Alguna partición no tiene ambas clases.")

    output_schema = schema.append(pa.field("source_file", pa.string()))
    output_schema = output_schema.append(pa.field("source_row", pa.int64()))
    report = {
        "stage": "candidates_before_cleaning",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": frozen,
        "assignment_sha256": sha256(assignment_path),
        "rows_scanned": scanned,
        "cross_split_by_label": dict(cross_split),
        "splits": {},
        "not_checked_yet": [
            "exact_duplicates", "conflicting_pair_labels",
            "cross_split_snippet_overlap", "normalized_duplicates",
            "historical_overlap", "parser_and_tokenizer_compatibility",
        ],
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sampling-", dir=destination.parent) as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        for split in QUOTAS:
            rows = buckets[(split, 0)] + buckets[(split, 1)]
            rows.sort(key=lambda row: (row["source_file"], row["source_row"]))
            filename = f"candidate_{split}.parquet"
            path = ready / filename
            pq.write_table(pa.Table.from_pylist(rows, schema=output_schema), path, compression="zstd")
            report["splits"][split] = {
                "path": (destination / filename).relative_to(ROOT).as_posix(),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "rows": len(rows),
                "eligible_by_label": {str(y): seen[(split, y)] for y in (0, 1)},
                "sampled_by_label": {str(y): len(buckets[(split, y)]) for y in (0, 1)},
                "shortfall_by_label": {
                    str(y): QUOTAS[split][y] - len(buckets[(split, y)]) for y in (0, 1)
                },
            }
        save_json(ready / "candidate_manifest.json", report)
        ready.rename(destination)
    save_json(report_path, report)

    print("\nPARTICIÓN Y MUESTREO COMPLETADOS")
    print(f"Grupos: {group_counts}")
    print(f"Pares entre particiones excluidos: {dict(cross_split)}")
    for split, values in report["splits"].items():
        print(f"{split}: {values['rows']:,} pares; clases: {values['sampled_by_label']}")
        print(f"  Déficit respecto a la cuota: {values['shortfall_by_label']}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()



