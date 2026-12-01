import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LEDGER = RUNS / "compute_ledger.json"

POLICY = json.loads(
    (ROOT / "config/experiment_policy.json").read_text()
)

MAXIMUM = POLICY["maximum_compute_seconds"]
RESERVED = POLICY["reserved_finalization_seconds"]
MEMORY_TARGET = POLICY["resources"]["host_memory_target_bytes"]

BASELINES = {
    "E01": {"C": 1.0},
    "E02": {
        "n_estimators": 64,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_samples_leaf": 20,
    },
    "E03": {
        "learning_rate": 0.001,
        "weight_decay": 0.0,
    },
    "E04": {"C": 1.0},
    "E05": {
        "n_estimators": 64,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_samples_leaf": 20,
    },
    "E06": {
        "learning_rate": 0.001,
        "weight_decay": 0.0,
    },
    "E07": {"C": 1.0},
    "E08": {
        "n_estimators": 64,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_samples_leaf": 20,
    },
    "E09": {
        "learning_rate": 0.001,
        "weight_decay": 0.0,
    },
    "E10": {
        "learning_rate": 0.001,
        "weight_decay": 0.0,
    },
}


def family_for(model):
    for family, details in POLICY["families"].items():
        if model in details["models"]:
            return family

    raise ValueError("Unknown model")


def save_ledger(ledger):
    temporary = LEDGER.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(ledger, indent=2, allow_nan=False) + "\n"
    )

    temporary.replace(LEDGER)


def load_ledger():
    if LEDGER.exists():
        ledger = json.loads(LEDGER.read_text())
    else:
        ledger = {
            "schema_version": 1,
            "initial_setup_compute_seconds": 60.0,
            "runs": [],
        }

    for run in ledger["runs"]:
        if run["status"] == "running":
            raise RuntimeError(
                "Interrupted run detected. "
                "Resolve its process and budget before resuming."
            )

    return ledger


def consumed(ledger):
    return (
        ledger["initial_setup_compute_seconds"]
        + sum(r["charged_seconds"] for r in ledger["runs"])
    )


def process_memory(pid):
    try:
        parent = psutil.Process(pid)
        processes = [parent] + parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0

    total = 0

    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass

    return total


def terminate(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    process.wait()


def execute(ledger, model, config_id, config, seed):
    family = family_for(model)

    timeout = POLICY["families"][family]["timeout_seconds"]

    run_id = f"{model}-{config_id}-seed{seed}"

    previous = [
        r for r in ledger["runs"]
        if r["run_id"] == run_id
    ]

    directory = RUNS / run_id

    if previous:
        run = previous[-1]

        if (
            run["status"] == "completed"
            and run["configuration"] == config
            and (directory / "result.json").is_file()
        ):
            print("REUSE", run_id, flush=True)
            return True

        print("PREVIOUS_FAILED_OR_INCOMPATIBLE", run_id)
        return False

    if len(ledger["runs"]) >= POLICY["maximum_planned_fits"]:
        print("FIT_LIMIT_REACHED")
        return False

    available = MAXIMUM - RESERVED - consumed(ledger)

    if available < timeout + 2:
        print("BUDGET_LIMIT_REACHED", run_id)
        return False

    if directory.exists():
        raise RuntimeError(
            f"Unregistered run directory: {directory}"
        )

    record = {
        "run_id": run_id,
        "model": model,
        "family": family,
        "configuration": config,
        "seed": seed,
        "timeout_seconds": timeout,
        "status": "running",
        "charged_seconds": timeout + 2,
    }

    ledger["runs"].append(record)

    save_ledger(ledger)

    command = [
        sys.executable,
        "-u",
        str(ROOT / "src/train.py"),
        "--model", model,
        "--seed", str(seed),
        "--config", json.dumps(config),
        "--output", str(directory),
    ]

    logfile = RUNS / f"{run_id}.log"

    start = time.monotonic()

    process = None
    peak_rss = 0
    status = "failed"

    print("START", run_id, "TIMEOUT", timeout, flush=True)

    try:
        with logfile.open("w") as stream:
            process = subprocess.Popen(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            record["pid"] = process.pid
            save_ledger(ledger)

            while process.poll() is None:
                elapsed = time.monotonic() - start

                peak_rss = max(
                    peak_rss,
                    process_memory(process.pid),
                )

                if elapsed >= timeout:
                    status = "timeout"
                    terminate(process)
                    break

                if peak_rss > MEMORY_TARGET:
                    status = "memory_limit"
                    terminate(process)
                    break

                time.sleep(0.2)

            if process.returncode == 0:
                result_path = directory / "result.json"

                if result_path.is_file():
                    result = json.loads(result_path.read_text())

                    if (
                        result["status"] == "completed"
                        and result["model"] == model
                        and result["seed"] == seed
                        and result["configuration"] == config
                    ):
                        status = "completed"

    finally:
        if process is not None:
            terminate(process)

        elapsed = time.monotonic() - start

        record.update({
            "status": status,
            "charged_seconds": elapsed,
            "peak_sampled_rss_bytes": peak_rss,
            "returncode": (
                process.returncode
                if process is not None
                else None
            ),
        })

        save_ledger(ledger)

        print(
            "END", run_id,
            status,
            "SECONDS", round(elapsed, 3),
            "TOTAL_BUDGET_USED", round(consumed(ledger), 3),
            flush=True,
        )

    return status == "completed"


def summary(ledger):
    print("========== COMPUTE LEDGER ==========")

    for run in ledger["runs"]:
        line = [
            run["run_id"],
            run["status"],
            f"{run['charged_seconds']:.3f}s",
        ]

        result_path = (
            RUNS / run["run_id"] / "result.json"
        )

        if (
            run["status"] == "completed"
            and result_path.is_file()
        ):
            result = json.loads(result_path.read_text())

            line.extend([
                f"AP={result['metrics']['average_precision']:.6f}",
                f"F1@0.5={result['metrics']['f1']:.6f}",
                f"EPOCHS={result['details'].get('epochs_completed', '-')}",
            ])

        print(" ".join(line))

    print("TOTAL_FITS", len(ledger["runs"]))
    print("COMPUTE_SECONDS_USED", consumed(ledger))
    print("COMPUTE_SECONDS_REMAINING", MAXIMUM - consumed(ledger))
    print("FINALIZATION_SECONDS_RESERVED", RESERVED)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "operation",
        choices=["baseline", "summary"],
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(BASELINES),
        default=sorted(BASELINES),
    )

    args = parser.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)

    with (RUNS / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        ledger = load_ledger()

        if args.operation == "baseline":
            for model in args.models:
                success = execute(
                    ledger,
                    model,
                    "baseline",
                    BASELINES[model],
                    POLICY["exploration_seed"],
                )

                if not success:
                    summary(ledger)
                    raise SystemExit(1)

        summary(ledger)


if __name__ == "__main__":
    main()
