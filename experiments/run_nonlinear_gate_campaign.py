#!/usr/bin/env python3
"""Run the matched 10-seed nonlinear-gate arm and compare it to saved arms."""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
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

neural_gate = paired.neural_gate


HERE = Path(__file__).resolve()
LOCALISATION_ROOT = HERE.parents[1]
DEFAULT_REFERENCE_ROOT = LOCALISATION_ROOT / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
DEFAULT_OUTPUT_ROOT = LOCALISATION_ROOT / "repro_runs" / "nonlinear_tanh_sigmoid_10seed_rlpinn_20261007"
DEFAULT_RESULTS_ROOT = LOCALISATION_ROOT / "results" / "nonlinear_tanh_sigmoid_10seed_20261007"
METHOD = "nonlinear_tanh_sigmoid_both"
MAX_WORKERS = 8
NOTIFYME_URL = "https://www.nextgenaischool.in/api/notifyme/send"
STOP_SIGNAL: int | None = None


def request_stop(signum: int, _frame: Any) -> None:
    global STOP_SIGNAL
    STOP_SIGNAL = signum


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_reference_manifest(reference_root: Path) -> tuple[list[int], list[int]]:
    config = read_json(reference_root / "config.json")
    summary = read_json(reference_root / "summary.json", {})
    state = read_json(reference_root / "run_state.json", {})
    if state.get("status") != "completed" or summary.get("status") != "completed" or summary.get("failures"):
        raise RuntimeError(f"Reference Gaussian/affine-sigmoid campaign is not cleanly completed: {reference_root}")
    seeds = [int(seed) for seed in config["seeds"]]
    milestones = [int(epoch) for epoch in config["milestones"]]
    if len(seeds) != 10 or milestones != list(paired.MILESTONES):
        raise RuntimeError("Reference campaign does not match the expected ten seeds and four checkpoints.")
    for method in paired.METHODS:
        aggregate = read_json(reference_root / method / "summary.json", {})
        if aggregate.get("status") != "completed" or aggregate.get("seeds_completed") != seeds:
            raise RuntimeError(f"Reference arm {method} is incomplete or out of order.")
        for seed in seeds:
            seed_dir = reference_root / method / f"seed_{seed}"
            seed_summary = read_json(seed_dir / "summary.json", {})
            if seed_summary.get("status") != "completed" or int(seed_summary.get("completed_through_epoch", 0)) < milestones[-1]:
                raise RuntimeError(f"Reference seed is incomplete: {method} seed={seed}")
            for epoch in milestones:
                if not (seed_dir / f"checkpoint_{epoch:07d}.pt").is_file():
                    raise RuntimeError(f"Reference checkpoint missing: {method} seed={seed} epoch={epoch}")
    return seeds, milestones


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
    rate_probe = progress.get("rate_probe") or summary.get("rate_probe") or {}
    rate = rate_probe.get("epochs_per_second") or progress.get("latest_chunk_epochs_per_second")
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
    *,
    error: str | None = None,
) -> dict[str, Any]:
    jobs = {str(seed): seed_snapshot(output_root, seed) for seed in seeds}
    unfinished = [jobs[str(seed)] for seed in seeds if jobs[str(seed)]["status"] != "completed"]
    rates = [job["epochs_per_second"] for job in jobs.values() if job.get("epochs_per_second")]
    median_rate = statistics.median(rates) if rates else None
    remaining_epochs = sum(max(0, paired.MILESTONES[-1] - job["completed_epochs"]) for job in unfinished)
    eta = (
        remaining_epochs / max(median_rate * min(workers, len(unfinished)), 1e-9)
        if median_rate and unfinished else (0.0 if not unfinished else None)
    )
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = {
        "project": "MTP/LPINNs",
        "experiment": "Dense(32)-tanh-Dense-sigmoid gates on six fields and global V",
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
    paired.write_json(output_root / "run_state.json", payload)
    return payload


def run_one(seed: int, output_root: str, attempt: int) -> dict[str, Any]:
    return paired.run_seed(METHOD, seed, output_root, attempt=attempt)


def notifyme(status: str, output_root: Path, detail: str) -> str | None:
    token = os.environ.get("NOTIFYME_BEARER_TOKEN")
    if not token:
        return "NOTIFYME_BEARER_TOKEN was not available to the controller"
    payload = json.dumps({
        "title": f"MTP LPINNs - Nonlinear Gate Run {status.title()}",
        "body": (
            "Project: MTP/LPINNs\n"
            "Task: Ten-seed nonlinear sigmoid-gate localization comparison\n"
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


def ensure_no_duplicate_controller(output_root: Path) -> None:
    previous = read_json(output_root / "run_state.json", {})
    pid = int(previous.get("controller_pid") or 0)
    if previous.get("status") == "running" and pid and pid != os.getpid():
        result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False)
        if "run_nonlinear_gate_campaign.py" in result.stdout:
            raise RuntimeError(f"controller PID {pid} is already active for {output_root}")


def run_campaign(args: argparse.Namespace) -> int:
    reference_root = args.reference_root.resolve()
    output_root = args.output_root.resolve()
    results_root = args.results_root.resolve()
    seeds, milestones = load_reference_manifest(reference_root)
    launcher_logs = {"controller.log", "controller.err.log"}
    output_exists = output_root.exists() and any(path.name not in launcher_logs for path in output_root.iterdir())
    if output_exists and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory without --resume: {output_root}")
    if args.resume and not output_exists:
        raise FileNotFoundError(f"cannot resume missing output directory: {output_root}")

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if args.resume:
        ensure_no_duplicate_controller(output_root)
        config = read_json(output_root / "config.json")
        for expected, key in (
            (seeds, "seeds"),
            (milestones, "milestones"),
            (METHOD, "method"),
            (neural_gate_width(), "context_width"),
            (str(reference_root), "reference_run_root"),
        ):
            configured_value = config.get(key)
            if key == "context_width" and configured_value is None:
                # Campaign configs written before this resume check stored the
                # width under gate_initialization rather than at the top level.
                configured_value = config.get("gate_initialization", {}).get(key)
            if configured_value != expected:
                raise ValueError(f"resume configuration mismatch for {key}")
        state = read_json(output_root / "run_state.json", {})
        attempts = {str(k): int(v) for k, v in state.get("attempts", {}).items()}
        errors = {str(k): list(v) for k, v in state.get("recent_worker_errors", {}).items()}
        config.setdefault("resume_history", []).append({"requested_at": now, "previous_status": state.get("status")})
        paired.write_json(output_root / "config.json", config)
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        attempts = {str(seed): 0 for seed in seeds}
        errors: dict[str, list[str]] = {str(seed): [] for seed in seeds}
        config = {
            "project": "MTP/LPINNs",
            "experiment": "paired 10-seed nonlinear neural localization versus saved Gaussian and affine-sigmoid arms",
            "method": METHOD,
            "targets": "all six PINN field networks and global potential network V",
            "gate_architecture": "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid; one 16-score gate per input batch row",
            "gate_application": "multiply Bx16 gate probabilities into the first hidden activations; leave raw inputs, later layers, PDE, boundary transform, and objective unchanged",
            "gate_training": "end-to-end with original RL-PINN losses; no added gate loss; all gate parameters remain trainable",
            "gate_initialization": {"context_width": neural_gate_width(), "output_weight_std": 0.01, "output_bias": 2.0},
            "additional_gate_parameters": {"per_field_network": 656, "potential_network": 592, "six_fields_plus_V": 4528},
            "seeds": seeds,
            "seed_manifest_source": str(reference_root / "config.json"),
            "milestones": milestones,
            "device": "cpu",
            "threads_per_worker": 1,
            "workers": args.workers,
            "worker_cap": MAX_WORKERS,
            "rate_probe_seconds_per_seed": paired.RATE_PROBE_SECONDS,
            "optimizer": "Adam, lr=1e-4, matching the paired Gaussian/affine-sigmoid runs",
            "warmup_epochs": paired.gaussian_base.WARMUP_EPOCHS,
            "reference_run_root": str(reference_root),
            "reference_arms_read_only": list(paired.METHODS),
            "source": str(HERE),
            "results_root": str(results_root),
            "created_at": now,
        }
        paired.write_json(output_root / "config.json", config)
        for seed in seeds:
            seed_dir = output_root / METHOD / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            paired.write_json(seed_dir / "progress.json", {
                "method": METHOD,
                "seed": seed,
                "status": "queued",
                "completed_epochs": 0,
                "attempt": 0,
            })

    pending: list[tuple[int, int]] = []
    for seed in seeds:
        snapshot = seed_snapshot(output_root, seed)
        if snapshot["status"] != "completed":
            pending.append((seed, attempts.get(str(seed), 0) + 1))
    active: dict[Any, tuple[int, int]] = {}
    failures: list[dict[str, Any]] = []
    start_at = now
    write_state(output_root, seeds, args.workers, "running", attempts, errors, {}, pending)
    pool = ProcessPoolExecutor(max_workers=args.workers)
    last_update = 0.0
    try:
        while pending or active:
            if STOP_SIGNAL is not None:
                for process in getattr(pool, "_processes", {}).values():
                    process.terminate()
                raise InterruptedError(f"received signal {STOP_SIGNAL}")
            while pending and len(active) < args.workers:
                seed, attempt = pending.pop(0)
                attempts[str(seed)] = attempt
                progress_path = output_root / METHOD / f"seed_{seed}" / "progress.json"
                progress = read_json(progress_path, {"method": METHOD, "seed": seed})
                progress.update({"status": "running", "attempt": attempt, "last_error": None})
                paired.write_json(progress_path, progress)
                future = pool.submit(run_one, seed, str(output_root), attempt)
                active[future] = (seed, attempt)
            if not active:
                break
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
                        paired.write_json(progress_path, progress)
                        pending.insert(0, (seed, attempt + 1))
                        print(f"[{METHOD} seed={seed}] attempt {attempt}/3 failed; retrying from checkpoint: {error}", flush=True)
                    else:
                        failure = {"method": METHOD, "seed": seed, "attempts": attempt, "error": error}
                        failures.append(failure)
                        paired.write_json(output_root / METHOD / f"seed_{seed}" / "failure.json", {
                            **failure,
                            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                            "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        })
                        progress_path = output_root / METHOD / f"seed_{seed}" / "progress.json"
                        progress = read_json(progress_path, {"method": METHOD, "seed": seed})
                        progress.update({"status": "failed", "attempt": attempt, "last_error": error})
                        paired.write_json(progress_path, progress)
                        print(f"[{METHOD} seed={seed}] failed after 3 attempts: {error}", flush=True)
            now_mono = time.monotonic()
            if now_mono - last_update >= 30 or done:
                write_state(output_root, seeds, args.workers, "running", attempts, errors, {seed: attempt for seed, attempt in active.values()}, pending)
                last_update = now_mono
        pool.shutdown(wait=True, cancel_futures=True)
        final_status = "failed" if failures else ("interrupted" if STOP_SIGNAL is not None else "training_completed")
        training_summary = {
            "project": "MTP/LPINNs",
            "status": "failed" if failures else "completed" if final_status == "training_completed" else "interrupted",
            "method": METHOD,
            "seeds": seeds,
            "milestones": milestones,
            "failures": failures,
            "reference_run_root": str(reference_root),
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        paired.write_json(output_root / "summary.json", training_summary)
        report_status = "completed" if final_status == "training_completed" else final_status
        write_state(output_root, seeds, args.workers, report_status, attempts, errors, {}, pending)
        if final_status == "training_completed":
            plot_script = HERE.with_name("plot_nonlinear_gate_comparison.py")
            completed_plot = subprocess.run(
                [sys.executable, str(plot_script), "--reference-root", str(reference_root), "--run-root", str(output_root), "--output-dir", str(results_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            (output_root / "comparison_plot.stdout.log").write_text(completed_plot.stdout, encoding="utf-8")
            (output_root / "comparison_plot.stderr.log").write_text(completed_plot.stderr, encoding="utf-8")
            if completed_plot.returncode != 0:
                final_status = "analysis_failed"
                error = f"comparison graph/report generator exited {completed_plot.returncode}: {completed_plot.stderr[-4000:]}"
                training_summary["analysis_error"] = error
                paired.write_json(output_root / "summary.json", training_summary)
                write_state(output_root, seeds, args.workers, final_status, attempts, errors, {}, [], error=error)
                notify_error = notifyme("failed", output_root, error)
                if notify_error:
                    print(f"NotifyMe delivery failed: {notify_error}", flush=True)
                print(error, file=sys.stderr, flush=True)
                return 1
            training_summary["comparison_report"] = str(results_root / "RESULTS.md")
            training_summary["comparison_plot"] = str(results_root / "threeway_potential_curves.png")
            paired.write_json(output_root / "summary.json", training_summary)
        state = write_state(output_root, seeds, args.workers, "completed" if final_status == "training_completed" else final_status, attempts, errors, {}, [])
        state["started_at"] = start_at
        state["finished_at"] = training_summary["finished_at"]
        state["failures"] = failures
        paired.write_json(output_root / "run_state.json", state)
        detail = (
            f"All 10 nonlinear-gate seeds completed at 100k, 500k, 1M, and 3M; comparison report and graphs are at {results_root}."
            if final_status == "training_completed"
            else f"Nonlinear gate run ended with status {final_status}; failures: {failures}; artifacts: {output_root}."
        )
        notify_error = notifyme("completed" if final_status == "training_completed" else "failed", output_root, detail)
        if notify_error:
            state["notifyme_error"] = notify_error
            paired.write_json(output_root / "run_state.json", state)
            print(f"NotifyMe delivery failed: {notify_error}", flush=True)
        print(json.dumps({"status": final_status, "seeds": seeds, "failures": failures, "output_root": str(output_root), "results_root": str(results_root)}, indent=2), flush=True)
        return 1 if failures or final_status != "training_completed" else 0
    except BaseException as exc:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) or STOP_SIGNAL is not None else "failed"
        error = f"{type(exc).__name__}: {exc}"
        write_state(output_root, seeds, args.workers, status, attempts, errors, {seed: attempt for seed, attempt in active.values()}, pending, error=error)
        notify_error = notifyme("failed", output_root, error)
        if notify_error:
            print(f"NotifyMe delivery failed: {notify_error}", flush=True)
        raise


def neural_gate_width() -> int:
    return neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH


def main() -> int:
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}")
    if not paired.gaussian_base.BASELINE_SUMMARY.is_file() or not paired.gaussian_base.LOCALISATION_SUMMARY.is_file():
        raise FileNotFoundError("read-only historical baseline/localization references are missing")
    if not (paired.gaussian_base.RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data missing under {paired.gaussian_base.RL_PINN_ROOT}")
    return run_campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
