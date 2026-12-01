import argparse
import fcntl
import hashlib
import json
import math
import statistics

from controller import (
    ROOT,
    RUNS,
    POLICY,
    BASELINES,
    family_for,
    load_ledger,
    execute,
    summary,
    consumed,
)

GRID_PATH = ROOT / "config/hpo_grid.json"

GRID = json.loads(GRID_PATH.read_text())

REPORT = RUNS / "hpo_report.json"

MODELS = sorted(BASELINES)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    temporary.replace(path)


def validate_grid():
    require(GRID["exploration_seed"] == 42, "Invalid exploration seed")

    require(
        GRID["confirmation_seeds"] == POLICY["confirmation_seeds"],
        "Seed policy mismatch",
    )

    require(
        GRID["maximum_finalists"] == POLICY["maximum_finalists"],
        "Finalist policy mismatch",
    )

    require(
        GRID["ranking_metric"] == POLICY["selection_metric"],
        "Metric policy mismatch",
    )

    require(POLICY["test_access"] is False, "Invalid test policy")

    fits = 0
    exploratory = 0

    for model in MODELS:
        family = family_for(model)
        configs = GRID[family]

        require(
            configs["baseline"] == BASELINES[model],
            f"Baseline mismatch: {model}",
        )

        require(
            len(configs)
            <= POLICY["families"][family]["maximum_configurations"],
            "Configuration limit exceeded",
        )

        unique = {
            json.dumps(c, sort_keys=True)
            for c in configs.values()
        }

        require(len(unique) == len(configs), "Duplicate configuration")

        exploratory += len(configs)
        fits += len(configs)

        if family != "lr":
            fits += (
                GRID["maximum_finalists"]
                * (len(GRID["confirmation_seeds"]) - 1)
            )

    require(exploratory == 64, "Exploration count mismatch")
    require(fits == 92, "Fit population mismatch")
    require(fits <= POLICY["maximum_planned_fits"], "Fit limit")

    return exploratory, fits


def result_for(ledger, model, config_id, seed):
    run_id = f"{model}-{config_id}-seed{seed}"

    matches = [
        entry for entry in ledger["runs"]
        if entry["run_id"] == run_id
    ]

    require(len(matches) == 1, f"Missing or duplicate run: {run_id}")

    entry = matches[0]

    require(entry["status"] == "completed", f"Incomplete run: {run_id}")

    directory = RUNS / run_id

    result = json.loads(
        (directory / "result.json").read_text()
    )

    require(result["status"] == "completed", "Invalid result status")
    require(result["model"] == model, "Invalid model identity")
    require(result["seed"] == seed, "Invalid seed identity")

    require(
        result["configuration"] == GRID[family_for(model)][config_id],
        "Configuration mismatch",
    )

    require(result["training_rows"] == 92253, "Training population mismatch")
    require(result["validation_rows"] == 9579, "Validation population mismatch")

    score = result["metrics"]["average_precision"]

    require(
        math.isfinite(score) and 0 <= score <= 1,
        "Invalid validation AP",
    )

    return result


def complexity_key(model, config_id):
    family = family_for(model)
    config = GRID[family][config_id]

    if family == "gb":
        return (
            config["n_estimators"]
            * (2 ** (config["max_depth"] + 1) - 1)
        )

    return 0


def rank_exploration(ledger, model):
    family = family_for(model)

    ranking = []

    for config_id in GRID[family]:
        result = result_for(
            ledger, model, config_id, 42
        )

        ranking.append({
            "configuration_id": config_id,
            "average_precision": result["metrics"]["average_precision"],
            "complexity_proxy": complexity_key(model, config_id),
        })

    ranking.sort(
        key=lambda item: (
            -item["average_precision"],
            item["complexity_proxy"],
            item["configuration_id"],
        )
    )

    return ranking


def run_or_stop(ledger, model, config_id, seed):
    success = execute(
        ledger,
        model,
        config_id,
        GRID[family_for(model)][config_id],
        seed,
    )

    if not success:
        summary(ledger)
        raise RuntimeError(
            f"Experiment interrupted: {model}/{config_id}/{seed}"
        )


def confirm(ledger, model, finalists):
    family = family_for(model)

    ranking = []

    seeds = (
        [42] if family == "lr"
        else GRID["confirmation_seeds"]
    )

    for config_id in finalists:
        scores = []

        for seed in seeds:
            if seed != 42:
                run_or_stop(
                    ledger, model, config_id, seed
                )

            result = result_for(
                ledger, model, config_id, seed
            )

            scores.append(
                result["metrics"]["average_precision"]
            )

        ranking.append({
            "configuration_id": config_id,
            "configuration": GRID[family][config_id],
            "seeds": seeds,
            "validation_ap": scores,
            "mean_ap": statistics.mean(scores),
            "std_ap": (
                statistics.stdev(scores)
                if len(scores) > 1
                else 0.0
            ),
            "complexity_proxy": complexity_key(model, config_id),
        })

    ranking.sort(
        key=lambda item: (
            -item["mean_ap"],
            item["complexity_proxy"],
            item["configuration_id"],
        )
    )

    return ranking


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "operation",
        choices=["plan", "run"],
    )

    args = parser.parse_args()

    exploration_count, total_count = validate_grid()

    print("EXPLORATORY_FITS", exploration_count)
    print("CONFIRMATION_FITS", total_count - exploration_count)
    print("TOTAL_PLANNED_FITS", total_count)
    print("MAXIMUM_COMPUTE_SECONDS", POLICY["maximum_compute_seconds"])

    if args.operation == "plan":
        print("G4_HPO_PLAN=PASS")
        return

    RUNS.mkdir(parents=True, exist_ok=True)

    with (RUNS / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        ledger = load_ledger()

        report = {
            "schema_version": 1,
            "status": "running",
            "grid_sha256": hashlib.sha256(
                GRID_PATH.read_bytes()
            ).hexdigest(),
            "models": {},
        }

        atomic_json(REPORT, report)

        for model in MODELS:
            run_or_stop(
                ledger, model, "baseline", 42
            )

        for model in MODELS:
            family = family_for(model)

            for config_id in GRID[family]:
                if config_id != "baseline":
                    run_or_stop(
                        ledger, model, config_id, 42
                    )

            ranking = rank_exploration(
                ledger, model
            )

            report["models"][model] = {
                "exploration": ranking,
            }

            atomic_json(REPORT, report)

            print(
                "EXPLORATION_COMPLETE",
                model,
                json.dumps(ranking[0]),
                flush=True,
            )

        for model in MODELS:
            family = family_for(model)

            exploration = report["models"][model]["exploration"]

            count = (
                1 if family == "lr"
                else GRID["maximum_finalists"]
            )

            finalists = [
                row["configuration_id"]
                for row in exploration[:count]
            ]

            ranking = confirm(
                ledger, model, finalists
            )

            report["models"][model]["confirmation"] = ranking

            atomic_json(REPORT, report)

            print(
                "CONFIRMATION_COMPLETE",
                model,
                json.dumps(ranking[0]),
                flush=True,
            )

        require(len(ledger["runs"]) == total_count, "Incomplete fit population")

        require(
            all(r["status"] == "completed" for r in ledger["runs"]),
            "Failed experiment detected",
        )

        report["status"] = "completed"
        report["completed_fits"] = total_count
        report["charged_compute_seconds"] = consumed(ledger)

        atomic_json(REPORT, report)

        summary(ledger)

        print("G4_HPO=PASS")


if __name__ == "__main__":
    main()
