#!/usr/bin/env python3
"""Run matched bounded-Gaussian and nonlinear-hotspot localization jobs."""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import paired_gaussian_sigmoid_rlpinn as paired
import run_nonlinear_gate_campaign as completed_reference
import sparse_nonlinear_gate_rlpinn as sparse_shape


HERE = Path(__file__).resolve()
LOCALISATION_ROOT = HERE.parents[1]
DEFAULT_OUTPUT_ROOT = LOCALISATION_ROOT / "repro_runs" / "three_way_hotspot_shape_10seed_20261013"
REFERENCE_ROOT = paired.DEFAULT_OUT
METHODS = (
    paired.BOUNDED_SINGLE_GAUSSIAN_METHOD,
    paired.BOUNDED_DOUBLE_GAUSSIAN_METHOD,
    paired.HOTSPOT_SHAPE_METHOD,
)
MAX_WORKERS = 8
NOTIFYME_URL = "https://www.nextgenaischool.in/api/notifyme/send"
STOP_SIGNAL: int | None = None
EXPERIMENT_NAME = "matched three-way per-neuron localization comparison"
CONFIG_OVERRIDES: dict[str, Any] | None = None


def request_stop(signum: int, _frame: Any) -> None:
    global STOP_SIGNAL
    STOP_SIGNAL = signum


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path: Path, payload: Any) -> None:
    paired.write_json(path, payload)


def job_key(method: str, seed: int) -> str:
    return f"{method}/seed_{seed}"


def snapshot(root: Path, method: str, seed: int, attempt: int) -> dict[str, Any]:
    seed_dir = root / method / f"seed_{seed}"
    progress = read_json(seed_dir / "progress.json", {})
    summary = read_json(seed_dir / "summary.json", {})
    completed = max(
        int(progress.get("completed_epochs", 0)),
        int(summary.get("completed_through_epoch", 0)),
    )
    status = progress.get("status", summary.get("status", "queued"))
    if summary.get("status") == "completed" and completed >= paired.MILESTONES[-1]:
        status = "completed"
    return {
        "method": method,
        "seed": seed,
        "status": status,
        "completed_epochs": completed,
        "attempt": attempt,
        "latest_chunk_epochs_per_second": progress.get("latest_chunk_epochs_per_second"),
        "rate_probe_epochs_per_second": (progress.get("rate_probe") or summary.get("rate_probe") or {}).get("epochs_per_second"),
        "last_error": progress.get("last_error"),
        "updated_at": progress.get("updated_at"),
    }


def write_state(
    root: Path,
    seeds: list[int],
    attempts: dict[str, int],
    queued: list[tuple[str, int]],
    active: dict[Any, tuple[str, int]],
    failures: list[dict[str, Any]],
    status: str,
    *,
    error: str | None = None,
) -> dict[str, Any]:
    jobs = {
        method: {str(seed): snapshot(root, method, seed, attempts.get(job_key(method, seed), 0)) for seed in seeds}
        for method in METHODS
    }
    rates = [
        float(job["rate_probe_epochs_per_second"] or job["latest_chunk_epochs_per_second"])
        for method_jobs in jobs.values()
        for job in method_jobs.values()
        if job["rate_probe_epochs_per_second"] or job["latest_chunk_epochs_per_second"]
    ]
    unfinished = [job for method_jobs in jobs.values() for job in method_jobs.values() if job["status"] != "completed"]
    remaining_epochs = sum(max(0, paired.MILESTONES[-1] - job["completed_epochs"]) for job in unfinished)
    worker_rate = statistics.median(rates) if rates else None
    eta = remaining_epochs / max(worker_rate * min(len(unfinished), MAX_WORKERS), 1e-9) if worker_rate and unfinished else None
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    payload: dict[str, Any] = {
        "project": "MTP/LPINNs",
        "experiment": EXPERIMENT_NAME,
        "status": status,
        "controller_pid": os.getpid(),
        "controller_heartbeat_at": now,
        "workers": MAX_WORKERS,
        "worker_cap": MAX_WORKERS,
        "active_jobs": [
            {"method": method, "seed": seed, "attempt": attempts.get(job_key(method, seed), 0)}
            for method, seed in active.values()
        ],
        "pending_jobs": [{"method": method, "seed": seed} for method, seed in queued],
        "jobs": jobs,
        "seeds": seeds,
        "milestones": list(paired.MILESTONES),
        "method_order": list(METHODS),
        "median_measured_epochs_per_second_per_worker": worker_rate,
        "estimated_total_remaining_seconds": eta,
        "attempts": attempts,
        "failures": failures,
        "updated_at": now,
    }
    if error:
        payload["error"] = error
    write_json(root / "run_state.json", payload)
    return payload


def build_comparison(root: Path, seeds: list[int]) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    for epoch in paired.MILESTONES:
        by_method: dict[str, Any] = {}
        for method in METHODS:
            rows = []
            for seed in seeds:
                history = read_json(root / method / f"seed_{seed}" / "summary.json", {}).get("history", [])
                row = next((item for item in history if int(item.get("optimizer_epoch", -1)) == epoch), None)
                if row:
                    rows.append({
                        "seed": seed,
                        "legacy_validation_current_unweighted_mse": float(row["legacy_validation_current_unweighted_mse"]),
                        "legacy_validation_best_unweighted_mse": float(row["legacy_validation_best_unweighted_mse"]),
                        "potential_current_rmse_100pt_0_to_1p8": float(row["potential_current_rmse_100pt_0_to_1p8"]),
                        "potential_best_rmse_100pt_0_to_1p8": float(row["potential_best_rmse_100pt_0_to_1p8"]),
                    })
            by_method[method] = {
                "n": len(rows),
                "median_current_validation_mse": statistics.median([row["legacy_validation_current_unweighted_mse"] for row in rows]) if rows else None,
                "median_current_potential_rmse": statistics.median([row["potential_current_rmse_100pt_0_to_1p8"] for row in rows]) if rows else None,
                "per_seed": rows,
            }
        stages[str(epoch)] = by_method
    return {
        "project": "MTP/LPINNs",
        "seeds": seeds,
        "milestones": list(paired.MILESTONES),
        "comparison_metrics": {
            "validation_mse": "original RL-PINN historical 16-u by 41-state validation grid",
            "potential_rmse": "100 equally spaced points over phi in [0,1.8]",
        },
        "methods": list(METHODS),
        "stages": stages,
        "historical_reference_root_read_only": str(REFERENCE_ROOT),
    }


def notifyme(status: str, root: Path, detail: str) -> str | None:
    token = os.environ.get("NOTIFYME_BEARER_TOKEN")
    if not token:
        return "NOTIFYME_BEARER_TOKEN was unavailable to the controller"
    payload = json.dumps({
        "title": f"MTP LPINNs - {EXPERIMENT_NAME} {status.title()}",
        "body": (
            "Project: MTP/LPINNs\n"
            f"Task: {EXPERIMENT_NAME}\n"
            f"Status: {status}\n"
            f"Summary: {detail}\n"
            f"Error summary: {'None' if status == 'completed' else detail}\n"
            f"Artifacts: {root}"
        ),
        "actionType": "open_history",
    }).encode()
    request = Request(
        NOTIFYME_URL,
        data=payload,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    last_error = None
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=20) as response:
                if 200 <= response.status < 300:
                    return None
                last_error = f"HTTP {response.status}"
        except (URLError, TimeoutError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < 3:
            time.sleep(attempt)
    return last_error or "unknown notification error"


def run_campaign(root: Path, workers: int, resume: bool) -> int:
    seeds, milestones = completed_reference.load_reference_manifest(REFERENCE_ROOT)
    if milestones != list(paired.MILESTONES):
        raise ValueError(f"reference checkpoints do not match requested run: {milestones}")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    supervisor_files = {"controller.pid", "controller.launchd.log", "controller.launchd.err.log"}
    existing_campaign_files = (
        [path for path in root.iterdir() if path.name not in supervisor_files]
        if root.exists() else []
    )
    if existing_campaign_files and not resume:
        raise FileExistsError(f"refusing to overwrite existing campaign: {root}")
    if resume and not (root / "run_state.json").is_file():
        raise FileNotFoundError(f"cannot resume campaign without run_state.json: {root}")
    root.mkdir(parents=True, exist_ok=True)

    config_path = root / "config.json"
    if resume:
        config = read_json(config_path, {})
        if config.get("seeds") != seeds or config.get("milestones") != milestones or config.get("methods") != list(METHODS):
            raise ValueError("resume configuration mismatch for seeds, milestones, or methods")
        old_state = read_json(root / "run_state.json", {})
        attempts = {str(key): int(value) for key, value in old_state.get("attempts", {}).items()}
        failures = list(old_state.get("failures", []))
        # A controller restart is not a worker failure. Requeue active jobs from
        # their latest checkpoints without consuming one of the three worker retries.
        for job in old_state.get("active_jobs", []):
            key = job_key(str(job["method"]), int(job["seed"]))
            if key in attempts:
                attempts[key] = max(0, attempts[key] - 1)
    else:
        attempts = {job_key(method, seed): 0 for seed in seeds for method in METHODS}
        failures: list[dict[str, Any]] = []
        config = {
            "project": "MTP/LPINNs",
            "experiment": EXPERIMENT_NAME,
            "methods": list(METHODS),
            "seeds": seeds,
            "milestones": milestones,
            "workers": workers,
            "worker_cap": MAX_WORKERS,
            "execution": "one shared pool with up to eight workers and continuous queue refill",
            "reference_root": str(REFERENCE_ROOT),
            "reference_arms_read_only": True,
            "gaussian_width_definition": "full width is 2 sigma",
            "single_gaussian": {
                "center_fraction_domain": [0.05, 0.95],
                "learnable_full_width_fraction_domain": [0.005, 0.40],
                "initial_full_width_fraction_domain": 0.20,
            },
            "double_gaussian": {
                "both_center_fraction_domain": [0.05, 0.95],
                "minimum_center_separation_fraction_domain": 0.30,
                "learnable_full_width_fraction_domain_per_hotspot": [0.005, 0.20],
                "initial_full_width_fraction_domain_per_hotspot": 0.10,
                "aggregation": "smooth union 1-(1-G1)*(1-G2)",
            },
            "nonlinear_hotspot_gate": {
                "architecture": "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid",
                "application": "separate Bx16 gate for each of six fields and V, multiplied after the first hidden affine activation",
                "activity_budget_per_neuron": 0.50,
                "coverage_floor_per_input": 5.0,
                "profile_rule": {
                    "shape_probe": "65 point u grid at median Sigma and Va contexts, plus 65 point phi grid over [0,1.8]",
                    "minimum_positive_variation": sparse_shape.HOTSPOT_MIN_RISE,
                    "minimum_negative_variation": sparse_shape.HOTSPOT_MIN_FALL,
                    "minimum_profile_peak": sparse_shape.HOTSPOT_MIN_PEAK,
                    "maximum_profile_trough": sparse_shape.HOTSPOT_MAX_TROUGH,
                    "shape_penalty_weight": sparse_shape.HOTSPOT_SHAPE_WEIGHT,
                    "smoothness_penalty_weight": sparse_shape.HOTSPOT_SMOOTHNESS_WEIGHT,
                },
            },
            "optimizer": "Adam, lr=1e-4, matched original RL-PINN",
            "device": "cpu",
            "threads_per_worker": 1,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if CONFIG_OVERRIDES:
            config.update(CONFIG_OVERRIDES)
        write_json(config_path, config)

    for method in METHODS:
        for seed in seeds:
            seed_dir = root / method / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            if not (seed_dir / "progress.json").exists():
                write_json(seed_dir / "progress.json", {"method": method, "seed": seed, "status": "queued", "completed_epochs": 0})

    queue = []
    for seed in seeds:
        for method in METHODS:
            state = snapshot(root, method, seed, attempts.get(job_key(method, seed), 0))
            if state["status"] != "completed" or state["completed_epochs"] < paired.MILESTONES[-1]:
                queue.append((method, seed))

    active: dict[Any, tuple[str, int]] = {}
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    write_state(root, seeds, attempts, queue, active, failures, "running")
    print(
        f"Campaign started: {len(METHODS)} methods x {len(seeds)} matched seeds; "
        f"{len(queue)} jobs queued; {workers} workers; milestones={milestones}; output={root}",
        flush=True,
    )
    last_progress_log = 0.0
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while queue or active:
                if STOP_SIGNAL is not None:
                    for process in getattr(pool, "_processes", {}).values():
                        process.terminate()
                    raise InterruptedError(f"received signal {STOP_SIGNAL}")
                while queue and len(active) < workers:
                    method, seed = queue.pop(0)
                    key = job_key(method, seed)
                    attempts[key] = attempts.get(key, 0) + 1
                    attempt = attempts[key]
                    progress_path = root / method / f"seed_{seed}" / "progress.json"
                    progress = read_json(progress_path, {"method": method, "seed": seed})
                    progress.update({"status": "running", "attempt": attempt, "last_error": None})
                    write_json(progress_path, progress)
                    future = pool.submit(paired.run_seed, method, seed, str(root), attempt)
                    active[future] = (method, seed)

                done, _ = wait(set(active), timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    method, seed = active.pop(future)
                    key = job_key(method, seed)
                    try:
                        result = future.result()
                        if result.get("status") != "completed" or int(result.get("completed_through_epoch", 0)) < paired.MILESTONES[-1]:
                            raise RuntimeError(f"worker returned incomplete result: {result.get('status')}, epoch={result.get('completed_through_epoch')}")
                        print(f"Completed {method} seed={seed} through {paired.MILESTONES[-1]} epochs", flush=True)
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {exc}"
                        progress_path = root / method / f"seed_{seed}" / "progress.json"
                        progress = read_json(progress_path, {"method": method, "seed": seed})
                        progress.update({"status": "retrying" if attempts[key] < 3 else "failed", "last_error": message})
                        write_json(progress_path, progress)
                        if attempts[key] < 3:
                            queue.append((method, seed))
                            print(f"Retrying {method} seed={seed} after attempt {attempts[key]}/3: {message}", flush=True)
                        else:
                            failures.append({"method": method, "seed": seed, "attempts": attempts[key], "error": message})
                            write_json(root / method / f"seed_{seed}" / "failure.json", {
                                "method": method,
                                "seed": seed,
                                "attempts": attempts[key],
                                "error": message,
                                "traceback": traceback.format_exc(),
                                "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                            })
                            print(f"Failed {method} seed={seed} after three attempts: {message}", flush=True)

                state = write_state(root, seeds, attempts, queue, active, failures, "running")
                now = time.monotonic()
                if now - last_progress_log >= 120:
                    print(
                        f"Pool update: active={len(active)}/{workers}, queued={len(queue)}, "
                        f"median_rate={state['median_measured_epochs_per_second_per_worker']}, "
                        f"remaining_eta_seconds={state['estimated_total_remaining_seconds']}",
                        flush=True,
                    )
                    last_progress_log = now

        for method in METHODS:
            paired.aggregate_method(root, method, seeds)
        comparison = build_comparison(root, seeds)
        write_json(root / "comparison.json", comparison)
        overall_status = "failed" if failures else "completed"
        summary = {
            "project": "MTP/LPINNs",
            "experiment": EXPERIMENT_NAME,
            "status": overall_status,
            "started_at": started_at,
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seeds": seeds,
            "milestones": milestones,
            "failures": failures,
            "comparison_path": str(root / "comparison.json"),
        }
        write_json(root / "summary.json", summary)
        state = write_state(root, seeds, attempts, [], {}, failures, overall_status)
        state["started_at"] = started_at
        state["finished_at"] = summary["finished_at"]
        write_json(root / "run_state.json", state)
        detail = (
            f"All {len(METHODS) * len(seeds)} matched seed-method jobs reached {milestones[-1]} epochs. "
            f"Artifacts and comparison: {root}."
        )
        if failures:
            detail = f"{len(failures)} seed-method jobs failed after retries: {failures}. Artifacts: {root}."
        notification_error = notifyme(overall_status, root, detail)
        if notification_error:
            state["notifyme_error"] = notification_error
            write_json(root / "run_state.json", state)
            print(f"NotifyMe delivery failed: {notification_error}", flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        terminal_status = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) or STOP_SIGNAL is not None else "failed"
        state = write_state(root, seeds, attempts, queue, active, failures, terminal_status, error=f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc()
        write_json(root / "run_state.json", state)
        if terminal_status != "interrupted":
            notification_error = notifyme(terminal_status, root, f"{type(exc).__name__}: {exc}; artifacts={root}")
            if notification_error:
                state["notifyme_error"] = notification_error
                write_json(root / "run_state.json", state)
        if terminal_status == "interrupted":
            return 75
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    return run_campaign(args.output_root.resolve(), args.workers, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
