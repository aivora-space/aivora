import hashlib
import json
import sys
from pathlib import Path

import pytest

from resource_probe import package_inventory, isolated_probe
from reporting import report_bundle
from selection_freeze import prepare_review, REQUIRED_INPUTS
from transport import NativeTransport
from selection import select

from test_integration_pipeline import (
    campaign,
    segmentation_policy,
)

from test_scientific_framework import (
    candidate,
    policy,
)

from analysis_pipeline import analyze


def test_package_inventory(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"1234")
    (tmp_path / "manifest.json").write_bytes(b"{}")

    result = package_inventory(tmp_path)

    assert result["total_bytes"] == 6
    assert len(result["files"]) == 2

    entries = {
        row["path"]: row for row in result["files"]
    }

    assert entries["model.bin"]["sha256"] == (
        hashlib.sha256(b"1234").hexdigest()
    )


def test_package_rejects_symlinks(tmp_path):
    original = tmp_path / "original"
    original.write_text("data")

    (tmp_path / "alias").symlink_to(original)

    with pytest.raises(ValueError):
        package_inventory(tmp_path)


def test_empty_package(tmp_path):
    with pytest.raises(ValueError):
        package_inventory(tmp_path)


def test_isolated_probe():
    result = isolated_probe(
        [sys.executable, "-c", "print('fixture')"]
    )

    assert result["status"] == "ok"
    assert result["peak_rss_bytes"] > 0
    assert result["stdout_bytes"] == len(b"fixture\n")
    assert result["timed_out"] is False


def test_isolated_probe_timeout():
    result = isolated_probe(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout=0.15,
    )

    assert result["status"] == "error"
    assert result["timed_out"] is True
    assert result["peak_rss_bytes"] is None


def test_isolated_probe_failure():
    result = isolated_probe(
        [sys.executable, "-c", "raise SystemExit(7)"]
    )

    assert result["status"] == "error"
    assert result["returncode"] == 7


def test_transport_stderr(tmp_path):
    log = tmp_path / "stderr.log"

    code = (
        "import sys;"
        "print('diagnostic', file=sys.stderr, flush=True);"
        "sys.stdin.readline();"
        "print('{}', flush=True)"
    )

    with NativeTransport(
        [sys.executable, "-u", "-c", code],
        timeout=2,
        stderr_path=log,
    ) as client:
        assert client.exchange(b"{}\n") == b"{}\n"

    assert log.read_text().strip() == "diagnostic"


def test_report_bundle(tmp_path):
    records, _, metadata, _, thresholds = campaign()

    analysis, _ = analyze(
        records,
        metadata,
        thresholds,
        segmentation_policy(),
        replicates=100,
    )

    config = policy()
    config["models"] = ["E01", "E02"]

    candidates = [
        candidate("E01"),
        candidate("E02"),
    ]

    selection = select(candidates, config)

    output = report_bundle(
        tmp_path / "synthetic",
        analysis,
        candidates,
        selection,
        synthetic=True,
    )

    report = json.loads(
        (output / "analysis.json").read_text()
    )

    assert report["evidence_origin"] == "synthetic_fixture"

    assert "SYNTHETIC FIXTURE" in (
        output / "quality.svg"
    ).read_text()

    for line in (output / "artifacts.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)

        assert hashlib.sha256(
            (output / name).read_bytes()
        ).hexdigest() == digest


def fixture_selection():
    return {
        "split": "primary_validation",
        "test_used": False,
        "selection_frozen": False,
        "test_access_authorized": False,
        "winner": "E01",
    }


def test_selection_review_is_not_authorization(tmp_path):
    evidence = {}

    for name in REQUIRED_INPUTS:
        path = tmp_path / f"{name}.fixture"
        path.write_text(name)
        evidence[name] = path

    document = prepare_review(
        fixture_selection(),
        evidence,
        tmp_path / "selection_draft.json",
    )

    assert document["official_selection"] is None
    assert document["approvals"] == []
    assert document["test_access_authorized"] is False
    assert document["selection_frozen"] is False
    assert len(document["evidence"]) == len(REQUIRED_INPUTS)


def test_review_rejects_missing_evidence(tmp_path):
    with pytest.raises(ValueError):
        prepare_review(
            fixture_selection(),
            {},
            tmp_path / "selection.json",
        )


def test_review_rejects_test_authorization(tmp_path):
    selection = fixture_selection()
    selection["test_access_authorized"] = True

    with pytest.raises(ValueError):
        prepare_review(
            selection,
            {},
            tmp_path / "selection.json",
        )
