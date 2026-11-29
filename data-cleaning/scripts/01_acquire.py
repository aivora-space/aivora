"""Descarga una revisión fija de PoolC y registra su inventario."""

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "PoolC/1-fold-clone-detection-600k-5fold"
SOURCE = ROOT / "config" / "dataset_source.json"
REPORT = ROOT / "reports" / "dataset_manifest.json"

REQUIRED_COLUMNS = {
    "code1", "code2", "similar",
    "code1_group", "code2_group",
}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    api = HfApi()

    # Resolver main solo la primera vez; después reutilizar el commit.
    if SOURCE.exists():
        source = json.loads(SOURCE.read_text(encoding="utf-8"))
    else:
        revision = api.dataset_info(REPO).sha
        source = {
            "repo_id": REPO,
            "revision": revision,
            "resolved_at_utc": datetime.now(timezone.utc).isoformat(),
            "primary_source_split": "train",
            "reserved_official_split": "val",
        }
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise RuntimeError("No se obtuvo un commit SHA válido.")
        save_json(SOURCE, source)

    if source["repo_id"] != REPO:
        raise RuntimeError("La configuración corresponde a otro dataset.")

    revision = source["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("La revisión debe ser un SHA completo.")

    info = api.dataset_info(
        REPO, revision=revision, files_metadata=True
    )
    remote_files = {item.rfilename: item for item in info.siblings}

    pattern = re.compile(r"data/train-(\d+)-of-(\d+)\.parquet")
    train_files = sorted(
        name for name in remote_files if pattern.fullmatch(name)
    )
    if not train_files:
        raise RuntimeError("No se encontraron los archivos de train.")

    matches = [pattern.fullmatch(name) for name in train_files]
    totals = {int(match.group(2)) for match in matches}
    indices = [int(match.group(1)) for match in matches]
    if (
        len(totals) != 1
        or indices != list(range(next(iter(totals))))
    ):
        raise RuntimeError("La lista de archivos de train está incompleta.")

    raw = ROOT / "data" / "raw" / "poolc" / revision
    raw.mkdir(parents=True, exist_ok=True)

    names = train_files.copy()
    if "dataset_infos.json" in remote_files:
        names.append("dataset_infos.json")

    print(f"Revisión: {revision}", flush=True)
    print(f"Archivos train: {len(train_files)}", flush=True)

    records = []
    total_rows = 0

    for name in names:
        print(f"\nDescargando/verificando: {name}", flush=True)
        path = Path(hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=revision,
            filename=name,
            local_dir=raw,
        ))

        size = path.stat().st_size
        expected_size = remote_files[name].size
        if expected_size is not None and size != expected_size:
            raise RuntimeError(f"Tamaño incorrecto: {name}")

        record = {
            "source_path": name,
            "local_path": path.relative_to(ROOT).as_posix(),
            "bytes": size,
            "sha256": sha256(path),
        }

        if name in train_files:
            with pq.ParquetFile(path) as parquet:
                schema = parquet.schema_arrow
                missing = REQUIRED_COLUMNS - set(schema.names)
                if missing:
                    raise RuntimeError(f"Columnas faltantes: {missing}")
                record["rows"] = parquet.metadata.num_rows
                record["schema"] = str(schema)
                total_rows += record["rows"]
            print(f"Filas: {record['rows']:,}", flush=True)

        records.append(record)

    save_json(REPORT, {
        "stage": "acquisition_only_not_cleaned",
        "source": source,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("huggingface_hub", "pyarrow", "numpy")
        },
        "train_file_count": len(train_files),
        "train_rows_from_metadata": total_rows,
        "files": records,
    })

    print("\nADQUISICIÓN COMPLETADA")
    print(f"Archivos train: {len(train_files)}")
    print(f"Filas originales: {total_rows:,}")
    print(f"Reporte: {REPORT}")


if __name__ == "__main__":
    main()
