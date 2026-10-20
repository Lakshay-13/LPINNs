#!/usr/bin/env python3
"""Run a paired ten-seed sparse nonlinear-gate campaign against saved arms."""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import paired_gaussian_sigmoid_rlpinn as paired
import run_nonlinear_gate_campaign as reference
import sparse_nonlinear_gate_rlpinn as sparse_neural_gate


HERE = Path(__file__).resolve()
LOCALISATION_ROOT = HERE.parents[1]
METHOD = paired.SPARSE_NONLINEAR_METHOD
DEFAULT_REFERENCE_ROOT = reference.DEFAULT_REFERENCE_ROOT
DEFAULT_OUTPUT_ROOT = LOCALISATION_ROOT / "repro_runs" / "sparse_nonlinear_activity025_coverage2_10seed_20261010"
MAX_WORKERS = 8
NOTIFYME_URL = "https://www.nextgenaischool.in/api/notifyme/send"
STOP_SIGNAL: int | None = None


def request_stop(signum: int, _frame: Any) -> None:
    global STOP_SIGNAL
    STOP_SIGNAL = signum


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path: Path, payload: Any) -> None:
    paired.write_json(path, payload)


def run_one(
    seed: int,
    output_root: str,
    attempt: int,
    activity_budget: float,
    coverage_floor: float,
) -> dict[str, Any]:
    # Apply run-specific constraint values inside the worker so this also works
    # with multiprocessing start methods that spawn a fresh interpreter.
    sparse_neural_gate.ACTIVITY_BUDGET = float(activity_budget)
    sparse_neural_gate.COVERAGE_FLOOR = float(coverage_floor)
    sparse_neural_gate.SparseNonlinearNeuralGateEnv.gate_architecture = (
        "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid; "
        f"activity <= {activity_budget:g}, coverage >= {coverage_floor:g}"
    )
    return paired.run_seed(METHOD, seed, output_root, attempt=attempt)


def seed_snapshot(output_root: Path, seed: int) -> dict[str, Any]:
    seed_dir = output_root / METHOD / f"seed_{seed}"
    progress = read_json(seed_dir / "progress.json", {})
    summary = read_json(seed_dir / "summary.json", {})
    completed = max(
        int(progress.get("completed_epochs", 0)),
        int(summary.get("completed_through_epoch", 0)),
    )
    status = progress.get("status", summary.get("status", "queued"))
    if summary.get("status") == "completed" and completed >= paired.MILESTONES[-1]:
        status = "completed"
    probe = progress.get("rate_probe") or summary.get("rate_probe") or {}
    rate = probe.get("epochs_per_second") or progress.get("latest_chunk_epochs_per_second")
    return {
        "status": status,
        "completed_epochs": completed,
        "attempt": progress.get("attempt"),
        "epochs_per_second": float(rate) if rate else None,
        "updated_at": progress.get("updated_at"),
        "last_error": progress.get("last_error"),
    }


def write_state(
    output_root: Path,
    seeds: list[int],
    workers: int,
    status: str,
    attempts: dict[str, int],
    errors: dict[str, list[str]],
    active: dict[int, int],
    pending: list[tuple[int, int]],
    activity_budget: float,
    coverage_floor: float,
    *,
    error: str | None = None,
) -> dict[str, Any]:
    jobs = {str(seed): seed_snapshot(output_root, seed) for seed in seeds}
    unfinished = [row for row in jobs.values() if row["status"] != "completed"]
    rates = [row["epochs_per_second"] for row in jobs.values() if row.get("epochs_per_second")]
    median_rate = statistics.median(rates) if rates else None
    remaining_epochs = sum(max(0, paired.MILESTONES[-1] - row["completed_epochs"]) for row in unfinished)
    eta = (
        remaining_epochs / max(median_rate * min(workers, len(unfinished)), 1e-9)
        if median_rate and unfinished else (0.0 if not unfinished else None)
    )
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    payload: dict[str, Any] = {
        "project": "MTP/LPINNs",
        "experiment": (
            "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid with "
            f"activity budget {activity_budget:g} and coverage floor {coverage_floor:g}"
        ),
        "activity_budget": activity_budget,
        "coverage_floor": coverage_floor,
        "status": status,
        "method": METHOD,
        "controller_pid": os.getpid(),
        "controller_heartbeat_at": now,
        "workers": workers,
        "worker_cap": MAX_WORKERS,
        "device": "cpu",
        "seeds": seeds,
        "milestones": list(paired.MILESTONES),
        "jobs": jobs,
        "active_jobs": [{"seed": seed, "attempt": attempt} for seed, attempt in active.items()],
        "pending_jobs": [{"seed": seed, "attempt": attempt} for seed, attempt in pending],
        "attempts": attempts,
        "recent_worker_errors": errors,
        "median_measured_epochs_per_second_per_worker": median_rate,
        "estimated_total_remaining_seconds": eta,
        "updated_at": now,
    }
    if error:
        payload["error"] = error
    write_json(output_root / "run_state.json", payload)
    return payload


def notifyme(status: str, output_root: Path, detail: str) -> str | None:
    token = os.environ.get("NOTIFYME_BEARER_TOKEN")
    if not token:
        return "NOTIFYME_BEARER_TOKEN was unavailable to the controller"
    payload = json.dumps({
        "title": f"MTP LPINNs - Sparse Nonlinear Gate {status.title()}",
        "body": (
            "Project: MTP/LPINNs\n"
            "Task: Ten-seed sparse nonlinear sigmoid-gate localization comparison\n"
            f"Status: {status}\n"
            f"Summary: {detail}\n"
            f"Error summary: {'None' if status == 'completed' else detail}\n"
            f"Artifacts: {output_root}"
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


def run_campaign(args: argparse.Namespace) -> int:
    reference_root = args.reference_root.resolve()
    output_root = args.output_root.resolve()
    seeds, milestones = reference.load_reference_manifest(reference_root)
    launcher_files = {"controller.log", "controller.err.log", "controller.pid"}
    exists_with_data = output_root.exists() and any(path.name not in launcher_files for path in output_root.iterdir())
    if exists_with_data and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory without --resume: {output_root}")
    if args.resume and not exists_with_data:
        raise FileNotFoundError(f"cannot resume missing output directory: {output_root}")

    if args.resume:
        config = read_json(output_root / "config.json", {})
        expected_rules = config.get("sparsity_rules", {})
        for key, expected in (("method", METHOD), ("seeds", seeds), ("milestones", milestones), ("reference_run_root", str(reference_root))):
            if config.get(key) != expected:
                raise ValueError(f"resume configuration mismatch for {key}")
        if expected_rules.get("per_neuron_mean_gate_activity_upper_bound") != args.activity_budget:
            raise ValueError("resume configuration mismatch for activity budget")
        if expected_rules.get("per_input_sum_of_gate_probabilities_lower_bound") != args.coverage_floor:
            raise ValueError("resume configuration mismatch for coverage floor")
        state = read_json(output_root / "run_state.json", {})
        attempts = {str(key): int(value) for key, value in state.get("attempts", {}).items()}
        errors = {str(key): list(value) for key, value in state.get("recent_worker_errors", {}).items()}
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        attempts = {str(seed): 0 for seed in seeds}
        errors = {str(seed): [] for seed in seeds}
        config = {
            "project": "MTP/LPINNs",
            "experiment": (
                "paired ten-seed sparse nonlinear sigmoid-gate localization versus saved Gaussian, "
                "affine-sigmoid, and nonlinear-sigmoid arms"
            ),
            "method": METHOD,
            "targets": "all six PINN field networks and global potential network V",
            "gate_architecture": "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid",
            "gate_application": "multiply each Bx16 gate matrix into the corresponding first hidden activations; raw inputs and later layers are unchanged",
            "sparsity_rules": {
                "per_neuron_mean_gate_activity_upper_bound": args.activity_budget,
                "per_input_sum_of_gate_probabilities_lower_bound": args.coverage_floor,
                "activity_penalty_weight": sparse_neural_gate.ACTIVITY_PENALTY_WEIGHT,
                "coverage_penalty_weight": sparse_neural_gate.COVERAGE_PENALTY_WEIGHT,
                "activity_penalty": f"mean_j relu(mean_x(g[x,j]) - {args.activity_budget:g})^2",
                "coverage_penalty": f"mean_x relu({args.coverage_floor:g} - sum_j(g[x,j]))^2",
                "activity_probe": "current full RL-PINN collocation input batch for all six fields",
                "potential_probe": "fixed uniform 101-point phi grid over [0,1.8]",
            },
            "gate_training": "end-to-end with original RL-PINN objective plus the two configured soft-constraint penalties",
            "seeds": seeds,
            "seed_manifest_source": str(reference_root / "config.json"),
            "milestones": milestones,
            "device": "cpu",
            "threads_per_worker": 1,
            "workers": args.workers,
            "worker_cap": MAX_WORKERS,
            "rate_probe_seconds_per_seed": paired.RATE_PROBE_SECONDS,
            "optimizer": "Adam, lr=1e-4, matched to prior campaigns",
            "reference_run_root": str(reference_root),
            "reference_arms_read_only": [*paired.METHODS, "nonlinear_tanh_sigmoid_both"],
            "source": str(HERE),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        write_json(output_root / "config.json", config)
        for seed in seeds:
            seed_dir = output_root / METHOD / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            write_json(seed_dir / "progress.json", {"method": METHOD, "seed": seed, "status": "queued", "completed_epochs": 0, "attempt": 0})

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    pending = [(seed, attempts.get(str(seed), 0) + 1) for seed in seeds if seed_snapshot(output_root, seed)["status"] != "completed"]
    active: dict[Any, tuple[int, int]] = {}
    failures: list[dict[str, Any]] = []
    write_state(
        output_root, seeds, args.workers, "running", attempts, errors, {}, pending,
        args.activity_budget, args.coverage_floor,
    )
    pool = ProcessPoolExecutor(max_workers=args.workers)
    last_update = 0.0
    try:
        while pending or active:
            if STOP_SIGNAL is not None:
                raise InterruptedError(f"received signal {STOP_SIGNAL}")
            while pending and len(active) < args.workers:
                seed, attempt = pending.pop(0)
                attempts[str(seed)] = attempt
                progress_path = output_root / METHOD / f"seed_{seed}" / "progress.json"
                progress = read_json(progress_path, {"method": METHOD, "seed": seed})
                progress.update({"status": "running", "attempt": attempt, "last_error": None})
                write_json(progress_path, progress)
                active[pool.submit(
                    run_one, seed, str(output_root), attempt,
                    args.activity_budget, args.coverage_floor,
                )] = (seed, attempt)
            done, _ = wait(set(active), timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                seed, attempt = active.pop(future)
                try:
                    result = future.result()
                    if result.get("status") != "completed" or int(result.get("completed_through_epoch", 0)) < milestones[-1]:
                        raise RuntimeError(f"worker returned incomplete result: {result.get('status')} at {result.get('completed_through_epoch')}")
                    print(f"[{METHOD} seed={seed}] completed through {milestones[-1]:,}", flush=True)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    errors.setdefault(str(seed), []).append(error)
                    if attempt < 3:
                        progress_path = output_root / METHOD / f"seed_{seed}" / "progress.json"
                        progress = read_json(progress_path, {"method": METHOD, "seed": seed})
                        progress.update({"status": "retrying", "attempt": attempt, "last_error": error})
                        write_json(progress_path, progress)
                        pending.insert(0, (seed, attempt + 1))
                        print(f"[{METHOD} seed={seed}] attempt {attempt}/3 failed; retrying: {error}", flush=True)
                    else:
                        failure = {"method": METHOD, "seed": seed, "attempts": attempt, "error": error}
                        failures.append(failure)
                        write_json(output_root / METHOD / f"seed_{seed}" / "failure.json", {
                            **failure,
                            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                            "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        })
                        progress_path = output_root / METHOD / f"seed_{seed}" / "progress.json"
                        progress = read_json(progress_path, {"method": METHOD, "seed": seed})
                        progress.update({"status": "failed", "attempt": attempt, "last_error": error})
                        write_json(progress_path, progress)
                        print(f"[{METHOD} seed={seed}] failed after 3 attempts: {error}", flush=True)
            if time.monotonic() - last_update >= 15 or done:
                write_state(
                    output_root, seeds, args.workers, "running", attempts, errors,
                    {seed: attempt for seed, attempt in active.values()}, pending,
                    args.activity_budget, args.coverage_floor,
                )
                last_update = time.monotonic()
        pool.shutdown(wait=True, cancel_futures=True)
        final_status = "failed" if failures else "completed"
        finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
        summary = {
            "project": "MTP/LPINNs",
            "status": final_status,
            "method": METHOD,
            "seeds": seeds,
            "milestones": milestones,
            "failures": failures,
            "reference_run_root": str(reference_root),
            "finished_at": finished_at,
        }
        write_json(output_root / "summary.json", summary)
        state = write_state(
            output_root, seeds, args.workers, final_status, attempts, errors, {}, [],
            args.activity_budget, args.coverage_floor,
            error=("; ".join(f["error"] for f in failures) if failures else None),
        )
        state["started_at"] = now
        state["finished_at"] = finished_at
        state["failures"] = failures
        write_json(output_root / "run_state.json", state)
        detail = (
            f"All ten sparse nonlinear-gate seeds completed at 100k, 500k, 1M, and 3M "
            f"with activity budget {args.activity_budget:g} and coverage floor {args.coverage_floor:g}. "
            f"Results are under {output_root}."
            if final_status == "completed"
            else f"Sparse nonlinear-gate campaign failed: {failures}; artifacts: {output_root}."
        )
        notify_error = notifyme(final_status, output_root, detail)
        if notify_error:
            state["notifyme_error"] = notify_error
            write_json(output_root / "run_state.json", state)
            print(f"NotifyMe delivery failed: {notify_error}", flush=True)
        print(json.dumps({"status": final_status, "seeds": seeds, "failures": failures, "output_root": str(output_root)}, indent=2), flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) or STOP_SIGNAL is not None else "failed"
        error = f"{type(exc).__name__}: {exc}"
        write_state(
            output_root, seeds, args.workers, status, attempts, errors,
            {seed: attempt for seed, attempt in active.values()}, pending,
            args.activity_budget, args.coverage_floor, error=error,
        )
        notify_error = notifyme("failed", output_root, error)
        if notify_error:
            print(f"NotifyMe delivery failed: {notify_error}", flush=True)
        raise


def main() -> int:
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--activity-budget", type=float, default=sparse_neural_gate.ACTIVITY_BUDGET)
    parser.add_argument("--coverage-floor", type=float, default=sparse_neural_gate.COVERAGE_FLOOR)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}")
    if not 0.0 <= args.activity_budget <= 1.0:
        raise ValueError("--activity-budget must be between 0 and 1")
    if not 0.0 <= args.coverage_floor <= 16.0:
        raise ValueError("--coverage-floor must be between 0 and 16")
    if not paired.gaussian_base.BASELINE_SUMMARY.is_file() or not paired.gaussian_base.LOCALISATION_SUMMARY.is_file():
        raise FileNotFoundError("read-only historical baseline/localization references are missing")
    if not (paired.gaussian_base.RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data missing under {paired.gaussian_base.RL_PINN_ROOT}")
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
