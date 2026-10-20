#!/usr/bin/env python3
"""Paired 10-seed, both-target Gaussian versus neural-sigmoid RL-PINN run."""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import shutil
import statistics
import subprocess
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import torch

import minimal_k2_gaussian_rlpinn as gaussian_base
import neural_gate_rlpinn as neural_gate
import sparse_nonlinear_gate_rlpinn as sparse_neural_gate


HERE = Path(__file__).resolve()
DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "paired_gaussian_sigmoid_10seed_rlpinn_20261005"
SEED_MASTER = 20261005
N_SEEDS = 10
MAX_WORKERS = 8
RATE_PROBE_SECONDS = 3.0
CHECKPOINT_EVERY = 10_000
MILESTONES = (100_000, 500_000, 1_000_000, 3_000_000)
METHODS = ("gaussian_both", "neural_sigmoid_both")
SPARSE_NONLINEAR_METHOD = "sparse_nonlinear_tanh_sigmoid_both"
BOUNDED_SINGLE_GAUSSIAN_METHOD = "bounded_single_gaussian_both"
BOUNDED_DOUBLE_GAUSSIAN_METHOD = "bounded_double_gaussian_both"
HOTSPOT_SHAPE_METHOD = "nonlinear_hotspot_shape_both"
NOTIFYME_URL = "https://www.nextgenaischool.in/api/notifyme/send"
REQUESTED_STOP_SIGNAL: int | None = None

# Fixed-size records let multi-million-epoch runs retain every loss value
# without keeping histories in RAM or repeatedly rewriting giant CSV/JSON files.
LOSS_RECORD_DTYPE = np.dtype([
    ("optimizer_epoch", "<i4"),
    ("train_loss", "<f4"),
    ("valid_loss", "<f4"),
])


def request_graceful_stop(signum: int, _frame: Any) -> None:
    global REQUESTED_STOP_SIGNAL
    REQUESTED_STOP_SIGNAL = signum


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def random_seeds() -> list[int]:
    return random.Random(SEED_MASTER).sample(range(10_000, 1_000_000_000), N_SEEDS)


def configure_worker() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def make_env(method: str) -> Any:
    device = torch.device("cpu")
    if method in {
        "overlap_allowed_k2_both",
        "inverse_gaussian_flanks_both",
        "gaussian_envelope_only_both",
        "nonlinear_fourier_hotspot_both",
        "nonlinear_local_prominence_both",
        "nonlinear_fourier_local_prominence_both",
    }:
        import localization_gate_ideas
        return localization_gate_ideas.make_env(method)
    if method == BOUNDED_SINGLE_GAUSSIAN_METHOD:
        return gaussian_base.BoundedHotspotGaussianEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT), device=device, hotspot_count=1,
        )
    if method == BOUNDED_DOUBLE_GAUSSIAN_METHOD:
        return gaussian_base.BoundedHotspotGaussianEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT), device=device, hotspot_count=2,
        )
    if method == HOTSPOT_SHAPE_METHOD:
        return sparse_neural_gate.HotspotSparseNonlinearNeuralGateEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT),
            device=device,
            gate_potential=True,
            context_width=neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH,
        )
    if method == "gaussian_both":
        return gaussian_base.TorchHoloEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT),
            device=device,
            localization_target="both",
            localization_kernel="gaussian",
        )
    if method == "neural_sigmoid_both":
        return neural_gate.NeuralGateEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT),
            device=device,
            gate_potential=True,
        )
    if method == "nonlinear_tanh_sigmoid_both":
        return neural_gate.NonlinearNeuralGateEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT),
            device=device,
            gate_potential=True,
            context_width=neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH,
        )
    if method == SPARSE_NONLINEAR_METHOD:
        return sparse_neural_gate.SparseNonlinearNeuralGateEnv(
            cinns_path=str(gaussian_base.RL_PINN_ROOT),
            device=device,
            gate_potential=True,
            context_width=neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH,
        )
    raise ValueError(f"unknown method {method!r}")


def evaluate(method: str, env: Any, epoch: int, started_at: float) -> dict[str, Any]:
    if method in {
        "overlap_allowed_k2_both",
        "inverse_gaussian_flanks_both",
        "gaussian_envelope_only_both",
        "nonlinear_fourier_hotspot_both",
        "nonlinear_local_prominence_both",
        "nonlinear_fourier_local_prominence_both",
    }:
        import localization_gate_ideas
        return localization_gate_ideas.evaluate(method, env, epoch, started_at)
    if method in {BOUNDED_SINGLE_GAUSSIAN_METHOD, BOUNDED_DOUBLE_GAUSSIAN_METHOD}:
        row = gaussian_base.evaluate(env, epoch, started_at)
        row["hotspot_centers_by_potential_neuron"] = env.V.hotspot_centers().detach().cpu().numpy().tolist()
        row["hotspot_widths_by_potential_neuron"] = env.V.hotspot_sigmas().detach().cpu().numpy().tolist()
        return row
    if method == HOTSPOT_SHAPE_METHOD:
        return sparse_neural_gate.evaluate_hotspot_shape(env, epoch, started_at)
    if method == "gaussian_both":
        row = gaussian_base.evaluate(env, epoch, started_at)
        if hasattr(env.V, "mu") and hasattr(env.V, "sigma"):
            row["hotspot_centers_by_potential_neuron"] = env.V.mu.detach().cpu().numpy().tolist()
            row["hotspot_widths_by_potential_neuron"] = (
                env.V.sigma.detach().abs().clamp(env.V.sigma_min, env.V.sigma_max).cpu().numpy().tolist()
            )
        return row
    if method == SPARSE_NONLINEAR_METHOD:
        return sparse_neural_gate.evaluate(env, epoch, started_at)
    return neural_gate.evaluate(env, epoch, started_at)


def timed_rate_probe(env: Any, seconds: float = RATE_PROBE_SECONDS) -> dict[str, Any]:
    started = time.perf_counter()
    epochs = 0

    def track_and_stop(solver: Any) -> None:
        nonlocal epochs
        env._track_full_best_state(solver)
        epochs += 1
        if time.perf_counter() - started >= seconds:
            solver._stop_training = True

    env.solver.fit(max_epochs=100_000, callbacks=[track_and_stop], tqdm_file=None)
    elapsed = time.perf_counter() - started
    rate = epochs / max(elapsed, 1e-9)
    return {
        "requested_seconds": seconds,
        "measured_seconds": elapsed,
        "probe_epochs": epochs,
        "epochs_per_second": rate,
        "updates_per_second": rate,
    }


def latest_checkpoint(seed_dir: Path) -> Path | None:
    path = seed_dir / "checkpoint_latest.pt"
    return path if path.is_file() else None


def write_seed_summary(
    seed_dir: Path,
    *,
    method: str,
    seed: int,
    status: str,
    completed: int,
    started_at: float,
    history: list[dict[str, Any]],
    rate_probe: dict[str, Any] | None,
    parameter_count: int | None,
    error: str | None = None,
) -> None:
    payload = {
        "project": "MTP/LPINNs",
        "method": method,
        "target": "both",
        "seed": int(seed),
        "status": status,
        "completed_through_epoch": int(completed),
        "requested_milestones": list(MILESTONES),
        "elapsed_sec": max(0.0, time.time() - started_at),
        "epochs_per_second_including_setup_and_evaluation": (
            max(0, completed - gaussian_base.WARMUP_EPOCHS)
            / max(time.time() - started_at, 1e-9)
        ),
        "rate_probe": rate_probe,
        "trainable_parameters": parameter_count,
        "full_loss_history": {
            "file": "loss_history.bin",
            "records": int(completed),
            "cadence": "every optimizer epoch",
            "record_schema": "int32 epoch, float32 train loss, float32 validation loss (NaN if unavailable)",
        },
        "history": history,
    }
    if error is not None:
        payload["error"] = error
    write_json(seed_dir / "summary.json", payload)


def _copy_checkpoint(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


class LossHistoryWriter:
    """Durably append every epoch loss and reconcile it with restart checkpoints."""

    def __init__(self, seed_dir: Path, checkpoint_epoch: int = 0):
        self.path = seed_dir / "loss_history.bin"
        self.metadata_path = seed_dir / "loss_history.json"
        self.metric_cursor = 0
        self.last_epoch = int(checkpoint_epoch)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            recorded = self.path.stat().st_size // LOSS_RECORD_DTYPE.itemsize
            keep = int(checkpoint_epoch)
            if recorded < keep:
                raise RuntimeError(
                    f"checkpoint is at epoch {checkpoint_epoch}, but loss history contains only {recorded} records: {self.path}"
                )
            if keep:
                with self.path.open("rb") as handle:
                    handle.seek((keep - 1) * LOSS_RECORD_DTYPE.itemsize)
                    last_record = np.frombuffer(handle.read(LOSS_RECORD_DTYPE.itemsize), dtype=LOSS_RECORD_DTYPE)
                if len(last_record) != 1 or int(last_record[0]["optimizer_epoch"]) != keep:
                    raise RuntimeError(f"loss history does not align with checkpoint epoch {keep}: {self.path}")
            # A killed worker may leave a partial trailing record or complete
            # records from the last uncheckpointed chunk. Both are discarded.
            with self.path.open("r+b") as handle:
                handle.truncate(keep * LOSS_RECORD_DTYPE.itemsize)
                handle.flush()
                os.fsync(handle.fileno())
        elif checkpoint_epoch:
            raise RuntimeError(
                f"checkpoint is at epoch {checkpoint_epoch}, but the full loss history is missing: {self.path}"
            )
        self._write_metadata()

    def _write_metadata(self) -> None:
        write_json(self.metadata_path, {
            "format": "raw little-endian structured records",
            "file": self.path.name,
            "dtype": {name: str(LOSS_RECORD_DTYPE[name]) for name in LOSS_RECORD_DTYPE.names or ()},
            "record_bytes": LOSS_RECORD_DTYPE.itemsize,
            "records_saved": self.last_epoch,
            "epoch_range": [1, self.last_epoch] if self.last_epoch else [],
            "train_loss_cadence": "every optimizer epoch",
            "valid_loss": "NaN when the solver does not evaluate validation loss each epoch",
            "checkpoint_reconciliation": "records beyond the latest restored checkpoint are truncated before resuming",
        })

    def append_solver_metrics(self, env: Any, expected_end_epoch: int) -> int:
        metrics = env.solver.metrics_history
        train_values = metrics.get("train_loss", [])
        valid_values = metrics.get("valid_loss", [])
        new_train = train_values[self.metric_cursor:]
        if not new_train:
            if expected_end_epoch != self.last_epoch:
                raise RuntimeError(
                    f"expected losses through epoch {expected_end_epoch}, only have {self.last_epoch}"
                )
            return 0

        count = len(new_train)
        first_epoch = self.last_epoch + 1
        end_epoch = self.last_epoch + count
        if end_epoch != int(expected_end_epoch):
            raise RuntimeError(
                f"loss history gap: appended {count} epochs through {end_epoch}, "
                f"but training reports {expected_end_epoch}"
            )
        records = np.empty(count, dtype=LOSS_RECORD_DTYPE)
        records["optimizer_epoch"] = np.arange(first_epoch, end_epoch + 1, dtype=np.int32)
        records["train_loss"] = [float(value.item() if hasattr(value, "item") else value) for value in new_train]
        new_valid = valid_values[self.metric_cursor:self.metric_cursor + count]
        records["valid_loss"] = np.nan
        if len(new_valid) == count:
            records["valid_loss"] = [float(value.item() if hasattr(value, "item") else value) for value in new_valid]

        with self.path.open("ab") as handle:
            records.tofile(handle)
            handle.flush()
            os.fsync(handle.fileno())
        self.metric_cursor += count
        self.last_epoch = end_epoch
        self._write_metadata()
        return count


def run_seed(method: str, seed: int, output_root: str, attempt: int = 1) -> dict[str, Any]:
    configure_worker()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    root = Path(output_root)
    seed_dir = root / method / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    progress_path = seed_dir / "progress.json"
    summary_path = seed_dir / "summary.json"
    prior_summary = read_json(summary_path, {})
    prior_progress = read_json(progress_path, {})
    prior_elapsed = float(prior_progress.get("elapsed_sec", prior_summary.get("elapsed_sec", 0.0)))
    started_at = time.time() - prior_elapsed
    write_json(progress_path, {
        **prior_progress,
        "method": method,
        "seed": seed,
        "status": "running",
        "attempt": attempt,
        "last_error": None,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    env = make_env(method)
    history = list(prior_summary.get("history", []))
    rate_probe = prior_summary.get("rate_probe")
    checkpoint = latest_checkpoint(seed_dir)

    if checkpoint is None:
        loss_writer = LossHistoryWriter(seed_dir)
        env.reset()
        completed = gaussian_base.WARMUP_EPOCHS
        loss_writer.append_solver_metrics(env, completed)
        row = evaluate(method, env, completed, started_at)
        history.append(row)
        gaussian_base.save_checkpoint(env, seed_dir / "checkpoint_latest.pt", completed)
        write_seed_summary(
            seed_dir, method=method, seed=seed, status="running", completed=completed,
            started_at=started_at, history=history, rate_probe=rate_probe,
            parameter_count=gaussian_base.count_parameters(env),
        )
        print(f"[{method} seed={seed}] warmup epoch={completed}", flush=True)
    else:
        completed = gaussian_base.load_checkpoint(env, checkpoint)
        loss_writer = LossHistoryWriter(seed_dir, checkpoint_epoch=completed)
        print(f"[{method} seed={seed}] resumed epoch={completed}", flush=True)

    if rate_probe is None and completed < MILESTONES[-1]:
        rate_probe = timed_rate_probe(env)
        completed += int(rate_probe["probe_epochs"])
        loss_writer.append_solver_metrics(env, completed)
        rate_probe.update({
            "start_epoch": completed - int(rate_probe["probe_epochs"]),
            "end_epoch": completed,
            "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        gaussian_base.save_checkpoint(env, seed_dir / "checkpoint_latest.pt", completed)
        write_json(seed_dir / "rate_probe.json", rate_probe)
        write_seed_summary(
            seed_dir, method=method, seed=seed, status="running", completed=completed,
            started_at=started_at, history=history, rate_probe=rate_probe,
            parameter_count=gaussian_base.count_parameters(env),
        )
        write_json(progress_path, {
            "method": method,
            "seed": seed,
            "status": "running",
            "attempt": attempt,
            "completed_epochs": completed,
            "latest_chunk_epochs_per_second": rate_probe["epochs_per_second"],
            "rate_probe": rate_probe,
            "elapsed_sec": max(0.0, time.time() - started_at),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        print(
            f"[{method} seed={seed}] rate_probe={rate_probe['epochs_per_second']:.2f} epochs/s "
            f"({rate_probe['probe_epochs']} updates / {rate_probe['measured_seconds']:.2f}s)",
            flush=True,
        )

    completed_targets = {int(row["optimizer_epoch"]) for row in history}
    if completed in MILESTONES and completed not in completed_targets:
        row = evaluate(method, env, completed, started_at)
        history.append(row)
        completed_targets.add(completed)
        _copy_checkpoint(
            seed_dir / "checkpoint_latest.pt",
            seed_dir / f"checkpoint_{completed:07d}.pt",
        )
        write_seed_summary(
            seed_dir, method=method, seed=seed, status="running", completed=completed,
            started_at=started_at, history=history, rate_probe=rate_probe,
            parameter_count=gaussian_base.count_parameters(env),
        )
    if completed >= MILESTONES[-1]:
        if MILESTONES[-1] not in completed_targets:
            row = evaluate(method, env, MILESTONES[-1], started_at)
            history.append(row)
            _copy_checkpoint(
                seed_dir / "checkpoint_latest.pt",
                seed_dir / f"checkpoint_{MILESTONES[-1]:07d}.pt",
            )
        write_seed_summary(
            seed_dir, method=method, seed=seed, status="completed", completed=MILESTONES[-1],
            started_at=started_at, history=history, rate_probe=rate_probe,
            parameter_count=gaussian_base.count_parameters(env),
        )
        write_json(progress_path, {
            "method": method, "seed": seed, "status": "completed", "attempt": attempt,
            "completed_epochs": MILESTONES[-1], "rate_probe": rate_probe,
            "elapsed_sec": max(0.0, time.time() - started_at),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        return read_json(summary_path)

    while completed < MILESTONES[-1]:
        next_target = next(target for target in MILESTONES if target > completed)
        next_chunk = min(((completed // CHECKPOINT_EVERY) + 1) * CHECKPOINT_EVERY, next_target)
        delta = next_chunk - completed
        if delta <= 0:
            raise RuntimeError(f"non-positive training chunk at epoch {completed}")
        for group in env.optimizer.param_groups:
            group["lr"] = gaussian_base.BASE_LR
        chunk_started = time.perf_counter()
        env._fit_with_full_best_tracking(max_epochs=delta)
        chunk_elapsed = time.perf_counter() - chunk_started
        loss_writer.append_solver_metrics(env, next_chunk)
        completed = next_chunk
        chunk_rate = delta / max(chunk_elapsed, 1e-9)
        gaussian_base.save_checkpoint(env, seed_dir / "checkpoint_latest.pt", completed)

        is_milestone = completed in MILESTONES
        row = None
        if is_milestone:
            row = evaluate(method, env, completed, started_at)
            if completed not in completed_targets:
                history.append(row)
                completed_targets.add(completed)
            _copy_checkpoint(
                seed_dir / "checkpoint_latest.pt",
                seed_dir / f"checkpoint_{completed:07d}.pt",
            )

        write_json(progress_path, {
            "method": method,
            "seed": seed,
            "status": "completed" if completed >= MILESTONES[-1] else "running",
            "attempt": attempt,
            "completed_epochs": completed,
            "latest_chunk_epochs_per_second": chunk_rate,
            "average_epochs_per_second": max(0, completed - gaussian_base.WARMUP_EPOCHS) / max(time.time() - started_at, 1e-9),
            "rate_probe": rate_probe,
            "elapsed_sec": max(0.0, time.time() - started_at),
            "latest_milestone": row,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        write_seed_summary(
            seed_dir, method=method, seed=seed,
            status="completed" if completed >= MILESTONES[-1] else "running",
            completed=completed, started_at=started_at, history=history,
            rate_probe=rate_probe, parameter_count=gaussian_base.count_parameters(env),
        )
        if is_milestone:
            print(
                f"[{method} seed={seed}] epoch={completed} chunk_rate={chunk_rate:.2f} epochs/s "
                f"current_mse={row['legacy_validation_current_unweighted_mse']:.6g} "
                f"potential_rmse={row['potential_current_rmse_100pt_0_to_1p8']:.6g}",
                flush=True,
            )

    return read_json(summary_path)


def run_seed_job(method: str, seed: int, output_root: str, attempt: int) -> dict[str, Any]:
    """Run one attempt; the parent retries even if a worker process disappears."""
    return run_seed(method, seed, output_root, attempt=attempt)


def stage_snapshot(output_root: Path, method: str, seeds: list[int]) -> dict[str, Any]:
    jobs = {}
    for seed in seeds:
        seed_dir = output_root / method / f"seed_{seed}"
        progress = read_json(seed_dir / "progress.json", {})
        summary = read_json(seed_dir / "summary.json", {})
        jobs[str(seed)] = {
            "status": progress.get("status", summary.get("status", "queued")),
            "completed_epochs": int(progress.get("completed_epochs", summary.get("completed_through_epoch", 0))),
            "attempt": progress.get("attempt"),
            "last_error": progress.get("last_error"),
            "rate_probe_epochs_per_second": (progress.get("rate_probe") or summary.get("rate_probe") or {}).get("epochs_per_second"),
            "latest_chunk_epochs_per_second": progress.get("latest_chunk_epochs_per_second"),
            "updated_at": progress.get("updated_at"),
        }
    return jobs


def _estimate_eta(state: dict[str, Any], seeds: list[int], workers: int) -> tuple[float | None, float | None]:
    stage_etas = []
    all_rates = []
    fallback_rate = None
    for method in METHODS:
        jobs = state["jobs"].get(method, {})
        remaining = 0
        stage_rates = []
        pending_jobs = 0
        for seed in seeds:
            job = jobs.get(str(seed), {})
            done = int(job.get("completed_epochs", 0))
            if job.get("status") != "completed":
                pending_jobs += 1
                remaining += max(0, MILESTONES[-1] - done)
            rate = job.get("rate_probe_epochs_per_second") or job.get("latest_chunk_epochs_per_second")
            if rate and float(rate) > 0:
                stage_rates.append(float(rate))
        if stage_rates:
            fallback_rate = statistics.median(stage_rates)
            all_rates.extend(stage_rates)
        if not remaining:
            continue
        per_worker = fallback_rate
        if per_worker is None:
            return None, None
        stage_etas.append(remaining / max(per_worker * min(workers, pending_jobs), 1e-9))
    if not stage_etas:
        return 0.0, statistics.median(all_rates) if all_rates else None
    return sum(stage_etas), statistics.median(all_rates) if all_rates else fallback_rate


def write_run_state(
    output_root: Path,
    seeds: list[int],
    workers: int,
    status: str,
    active_method: str | None,
    *,
    supervisor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    jobs = {method: stage_snapshot(output_root, method, seeds) for method in METHODS}
    state = {
        "project": "MTP/LPINNs",
        "status": status,
        "active_method": active_method,
        "stage_order": list(METHODS),
        "workers_per_stage": workers,
        "worker_cap": MAX_WORKERS,
        "seeds": seeds,
        "milestones": list(MILESTONES),
        "jobs": jobs,
        "controller_pid": os.getpid(),
        "controller_heartbeat_at": now,
        "controller_started_at": os.environ.get("MTP_CONTROLLER_STARTED_AT"),
        "execution_mode": os.environ.get("MTP_EXECUTION_MODE", "direct"),
        "controller_log": str(output_root / "controller.log"),
        "controller_error_log": str(output_root / "controller.err.log"),
        "updated_at": now,
    }
    if supervisor:
        state["supervisor"] = supervisor
    eta, per_worker = _estimate_eta(state, seeds, workers)
    state["median_measured_epochs_per_second_per_worker"] = per_worker
    state["estimated_total_remaining_seconds"] = eta
    write_json(output_root / "run_state.json", state)
    return state


def _set_job_progress(output_root: Path, method: str, seed: int, *, status: str, attempt: int, error: str | None = None) -> None:
    path = output_root / method / f"seed_{seed}" / "progress.json"
    progress = read_json(path, {"method": method, "seed": seed, "completed_epochs": 0})
    progress.update({
        "method": method,
        "seed": seed,
        "status": status,
        "attempt": attempt,
        "last_error": error,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    write_json(path, progress)


def run_method_pool(
    output_root: Path,
    method: str,
    seeds: list[int],
    workers: int,
    failures: list[dict[str, Any]],
    attempts_by_method: dict[str, dict[str, int]],
    errors_by_method: dict[str, dict[str, list[str]]],
) -> None:
    """Run bounded batches and retry failed jobs in a fresh pool up to 3 times."""
    remaining = list(seeds)
    last_console_update = 0.0
    while remaining:
        batch, remaining = remaining[:workers], remaining[workers:]
        attempt_for_batch: dict[int, int] = {}
        successful: set[int] = set()
        batch_errors: dict[int, str] = {}
        batch_tracebacks: dict[int, str] = {}
        for seed in batch:
            key = str(seed)
            attempt = attempts_by_method[method].get(key, 0) + 1
            attempts_by_method[method][key] = attempt
            attempt_for_batch[seed] = attempt
            _set_job_progress(output_root, method, seed, status="running", attempt=attempt)

        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(batch))) as pool:
                futures = {
                    pool.submit(run_seed_job, method, seed, str(output_root), attempt_for_batch[seed]): seed
                    for seed in batch
                }
                pending = set(futures)
                while pending:
                    if REQUESTED_STOP_SIGNAL is not None:
                        for process in getattr(pool, "_processes", {}).values():
                            process.terminate()
                        raise InterruptedError(f"received signal {REQUESTED_STOP_SIGNAL}")
                    done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                    for future in done:
                        seed = futures[future]
                        try:
                            future.result()
                            successful.add(seed)
                        except Exception as exc:
                            batch_errors[seed] = f"{type(exc).__name__}: {exc}"
                            batch_tracebacks[seed] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                    supervisor = {
                        "attempts_by_method": attempts_by_method,
                        "recent_worker_errors": errors_by_method,
                        "batch_seeds": batch,
                    }
                    state = write_run_state(
                        output_root, seeds, workers, "running", method, supervisor=supervisor,
                    )
                    now = time.monotonic()
                    if now - last_console_update >= 120:
                        completed_jobs = sum(
                            job["status"] == "completed"
                            for job in state["jobs"][method].values()
                        )
                        rates = [
                            job["rate_probe_epochs_per_second"]
                            for job in state["jobs"][method].values()
                            if job.get("rate_probe_epochs_per_second")
                        ]
                        rate_note = f"median worker rate={statistics.median(rates):.2f} epochs/s" if rates else "rate probes pending"
                        print(
                            f"[{method}] complete={completed_jobs}/{len(seeds)}; {rate_note}; "
                            f"remaining_estimate_sec={state['estimated_total_remaining_seconds']}",
                            flush=True,
                        )
                        last_console_update = now
        except InterruptedError:
            raise
        except Exception as exc:
            # Pool creation/shutdown errors may invalidate every unfinished task in this batch.
            for seed in batch:
                if seed not in successful:
                    batch_errors.setdefault(seed, f"{type(exc).__name__}: {exc}")
                    batch_tracebacks.setdefault(seed, "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

        retry = []
        for seed in batch:
            if seed in successful:
                continue
            attempt = attempt_for_batch[seed]
            error = batch_errors.get(seed, "worker ended without a result")
            error_list = errors_by_method[method].setdefault(str(seed), [])
            error_list.append(error)
            if attempt < 3:
                _set_job_progress(output_root, method, seed, status="retrying", attempt=attempt, error=error)
                retry.append(seed)
                print(f"[{method} seed={seed}] attempt {attempt}/3 failed; retrying from its latest checkpoint: {error}", flush=True)
            else:
                _set_job_progress(output_root, method, seed, status="failed", attempt=attempt, error=error)
                failure = {"method": method, "seed": seed, "attempts": attempt, "error": error, "errors": error_list}
                failures.append(failure)
                write_json(output_root / method / f"seed_{seed}" / "failure.json", {
                    **failure,
                    "traceback": batch_tracebacks.get(seed),
                    "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                })
                print(f"[{method} seed={seed}] failed after 3 attempts: {error}", flush=True)

        if retry:
            backoff = min(2 ** max(0, min(attempt_for_batch[s] for s in retry) - 1), 10)
            time.sleep(backoff)
            remaining = retry + remaining


def run_interleaved_remaining_pool(
    output_root: Path,
    seeds: list[int],
    workers: int,
    failures: list[dict[str, Any]],
    attempts_by_method: dict[str, dict[str, int]],
    errors_by_method: dict[str, dict[str, list[str]]],
) -> None:
    """Resume unfinished Gaussian jobs while filling spare workers with sigmoid jobs."""
    pending_jobs: list[tuple[str, int]] = []
    for method in METHODS:
        for seed in seeds:
            progress = read_json(
                output_root / method / f"seed_{seed}" / "progress.json", {}
            )
            completed = int(progress.get("completed_epochs", 0))
            if progress.get("status") == "completed" and completed >= MILESTONES[-1]:
                continue
            pending_jobs.append((method, seed))

    if not pending_jobs:
        return

    active: dict[Any, tuple[str, int, int]] = {}
    last_console_update = 0.0
    with ProcessPoolExecutor(max_workers=min(workers, len(pending_jobs))) as pool:
        while pending_jobs or active:
            if REQUESTED_STOP_SIGNAL is not None:
                for process in getattr(pool, "_processes", {}).values():
                    process.terminate()
                raise InterruptedError(f"received signal {REQUESTED_STOP_SIGNAL}")

            while pending_jobs and len(active) < workers:
                method, seed = pending_jobs.pop(0)
                key = str(seed)
                attempt = attempts_by_method[method].get(key, 0) + 1
                attempts_by_method[method][key] = attempt
                _set_job_progress(output_root, method, seed, status="running", attempt=attempt)
                future = pool.submit(run_seed_job, method, seed, str(output_root), attempt)
                active[future] = (method, seed, attempt)

            if not active:
                continue
            done, _ = wait(set(active), timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                method, seed, attempt = active.pop(future)
                key = str(seed)
                try:
                    future.result()
                    print(f"[{method} seed={seed}] completed through {MILESTONES[-1]}", flush=True)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    error_list = errors_by_method[method].setdefault(key, [])
                    error_list.append(error)
                    if attempt < 3:
                        _set_job_progress(
                            output_root, method, seed, status="retrying", attempt=attempt, error=error
                        )
                        pending_jobs.insert(0, (method, seed))
                        print(
                            f"[{method} seed={seed}] attempt {attempt}/3 failed; "
                            f"retrying from its latest checkpoint: {error}",
                            flush=True,
                        )
                    else:
                        _set_job_progress(
                            output_root, method, seed, status="failed", attempt=attempt, error=error
                        )
                        failure = {
                            "method": method,
                            "seed": seed,
                            "attempts": attempt,
                            "error": error,
                            "errors": error_list,
                        }
                        failures.append(failure)
                        write_json(
                            output_root / method / f"seed_{seed}" / "failure.json",
                            {
                                **failure,
                                "traceback": "".join(
                                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                                ),
                                "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                            },
                        )
                        print(f"[{method} seed={seed}] failed after 3 attempts: {error}", flush=True)

            state = write_run_state(
                output_root,
                seeds,
                workers,
                "running",
                "interleaved",
                supervisor={
                    "attempts_by_method": attempts_by_method,
                    "recent_worker_errors": errors_by_method,
                    "active_jobs": [
                        {"method": method, "seed": seed, "attempt": attempt}
                        for method, seed, attempt in active.values()
                    ],
                    "pending_jobs": len(pending_jobs),
                    "batch_seeds": [seed for _, seed, _ in active.values()],
                },
            )
            now = time.monotonic()
            if now - last_console_update >= 120:
                active_counts = {
                    method: sum(job["status"] == "completed" for job in state["jobs"][method].values())
                    for method in METHODS
                }
                print(
                    f"[interleaved] active={len(active)}/{workers}; "
                    f"completed={active_counts}; pending={len(pending_jobs)}; "
                    f"remaining_estimate_sec={state['estimated_total_remaining_seconds']}",
                    flush=True,
                )
                last_console_update = now


def aggregate_method(output_root: Path, method: str, seeds: list[int]) -> dict[str, Any]:
    results = []
    for seed in seeds:
        row = read_json(output_root / method / f"seed_{seed}" / "summary.json")
        if row:
            results.append(row)
    payload = {
        "project": "MTP/LPINNs",
        "method": method,
        "target": "both",
        "status": "completed" if len(results) == len(seeds) and all(r.get("status") == "completed" for r in results) else "partial",
        "seeds_expected": seeds,
        "seeds_completed": [int(r["seed"]) for r in results if r.get("status") == "completed"],
        "results": results,
    }
    write_json(output_root / method / "summary.json", payload)
    return payload


def metric_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def build_comparison(output_root: Path, seeds: list[int]) -> dict[str, Any]:
    by_method = {
        method: {
            int(row["seed"]): row
            for row in aggregate_method(output_root, method, seeds)["results"]
        }
        for method in METHODS
    }
    stages = {}
    for epoch in MILESTONES:
        paired = []
        for seed in seeds:
            mode_rows = {}
            for method in METHODS:
                result = by_method[method].get(seed, {})
                row = next((item for item in result.get("history", []) if int(item.get("optimizer_epoch", -1)) == epoch), None)
                mode_rows[method] = row
            gaussian, sigmoid = mode_rows["gaussian_both"], mode_rows["neural_sigmoid_both"]
            if gaussian is None or sigmoid is None:
                continue
            pair = {"seed": seed}
            metric_keys = {
                "potential_current_rmse": "potential_current_rmse_100pt_0_to_1p8",
                "potential_best_rmse": "potential_best_rmse_100pt_0_to_1p8",
                "legacy_current_unweighted_mse": "legacy_validation_current_unweighted_mse",
                "legacy_best_unweighted_mse": "legacy_validation_best_unweighted_mse",
            }
            for name, key in metric_keys.items():
                g_value, s_value = float(gaussian[key]), float(sigmoid[key])
                pair[f"gaussian_{name}"] = g_value
                pair[f"neural_sigmoid_{name}"] = s_value
                pair[f"sigmoid_minus_gaussian_{name}"] = s_value - g_value
            paired.append(pair)
        metrics = {}
        for metric in (
            "potential_current_rmse",
            "potential_best_rmse",
            "legacy_current_unweighted_mse",
            "legacy_best_unweighted_mse",
        ):
            g_values = [row[f"gaussian_{metric}"] for row in paired]
            s_values = [row[f"neural_sigmoid_{metric}"] for row in paired]
            differences = [row[f"sigmoid_minus_gaussian_{metric}"] for row in paired]
            metrics[metric] = {
                "gaussian": metric_stats(g_values),
                "neural_sigmoid": metric_stats(s_values),
                "paired_sigmoid_minus_gaussian": metric_stats(differences),
                "neural_sigmoid_lower_count": sum(s < g for s, g in zip(s_values, g_values)),
            }
        stages[str(epoch)] = {"n_paired_seeds": len(paired), "metrics": metrics, "per_seed": paired}
    throughput = {}
    for method in METHODS:
        rows = list(by_method[method].values())
        probes = [float(row["rate_probe"]["epochs_per_second"]) for row in rows if row.get("rate_probe")]
        means = [float(row["epochs_per_second_including_setup_and_evaluation"]) for row in rows if row.get("epochs_per_second_including_setup_and_evaluation") is not None]
        throughput[method] = {
            "rate_probe_epochs_per_second_per_worker": metric_stats(probes),
            "end_to_end_epochs_per_second_per_worker": metric_stats(means),
            "per_seed": [
                {
                    "seed": int(row["seed"]),
                    "rate_probe_epochs_per_second": (row.get("rate_probe") or {}).get("epochs_per_second"),
                    "end_to_end_epochs_per_second": row.get("epochs_per_second_including_setup_and_evaluation"),
                }
                for row in sorted(rows, key=lambda item: int(item["seed"]))
            ],
        }
    return {
        "project": "MTP/LPINNs",
        "comparison": "paired original single-Gaussian localization vs neural sigmoid input gate; both arms localize all six fields and V",
        "seeds": seeds,
        "milestones": list(MILESTONES),
        "lower_is_better": ["potential RMSE", "legacy validation unweighted MSE"],
        "throughput": throughput,
        "stages": stages,
    }


def notifyme(status: str, output_root: Path, detail: str) -> str | None:
    token = os.environ.get("NOTIFYME_BEARER_TOKEN")
    if not token:
        return "NOTIFYME_BEARER_TOKEN was not available to the run process"
    title = "MTP LPINNs - 10-Seed Localization Comparison " + ("Complete" if status == "completed" else status.title())
    body = (
        "Project: MTP/LPINNs\n"
        "Task: Paired 10-seed Gaussian versus neural sigmoid localization run\n"
        f"Status: {status}\n"
        f"Summary: {detail}\n"
        f"Artifacts: {output_root}"
    )
    payload = json.dumps({"title": title, "body": body, "actionType": "open_history"}).encode()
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--interleave-remaining",
        action="store_true",
        help="resume unfinished Gaussian and neural-sigmoid seeds in one shared worker pool",
    )
    return parser.parse_args()


def ensure_no_duplicate_controller(output_root: Path) -> dict[str, Any]:
    previous = read_json(output_root / "run_state.json", {})
    pid = int(previous.get("controller_pid") or 0)
    if previous.get("status") == "running" and pid and pid != os.getpid():
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
        if "paired_gaussian_sigmoid_rlpinn.py" in result.stdout:
            raise RuntimeError(f"controller PID {pid} is already active for this output directory")
    return previous


def main() -> int:
    signal.signal(signal.SIGTERM, request_graceful_stop)
    signal.signal(signal.SIGINT, request_graceful_stop)
    args = parse_args()
    workers = int(args.workers)
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}")
    if not gaussian_base.BASELINE_SUMMARY.is_file() or not gaussian_base.LOCALISATION_SUMMARY.is_file():
        raise FileNotFoundError("read-only historical baseline/localization summaries are missing")
    if not (gaussian_base.RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {gaussian_base.RL_PINN_ROOT}")

    output_root = args.output_root.resolve()
    output_exists = output_root.exists() and any(output_root.iterdir())
    if output_exists and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory without --resume: {output_root}")
    if args.resume and not output_exists:
        raise FileNotFoundError(f"cannot resume missing or empty output directory: {output_root}")

    previous_state = ensure_no_duplicate_controller(output_root) if args.resume else {}
    controller_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    os.environ["MTP_CONTROLLER_STARTED_AT"] = controller_started_at

    if args.resume:
        config = read_json(output_root / "config.json")
        seeds = [int(seed) for seed in config["seeds"]]
        for expected, key in ((list(MILESTONES), "milestones"),):
            if config.get(key) != expected:
                raise ValueError(f"resume configuration mismatch for {key}")
        config["workers_per_stage"] = workers
        config["resume_requested_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        config.setdefault("resume_history", []).append({
            "requested_at": config["resume_requested_at"],
            "previous_status": previous_state.get("status"),
            "previous_controller_pid": previous_state.get("controller_pid"),
            "previous_controller_heartbeat_at": previous_state.get("controller_heartbeat_at"),
            "reason": (
                "Resume from latest per-seed checkpoints using one shared interleaved worker pool."
                if args.interleave_remaining
                else "Resume from latest per-seed recovery checkpoints."
            ),
        })
        if args.interleave_remaining:
            config["resume_schedule_policy"] = (
                "Finish unfinished Gaussian jobs while using remaining worker slots for neural-sigmoid jobs; "
                "then fill freed slots from the same queue, never exceeding the shared worker cap."
            )
        write_json(output_root / "config.json", config)
    else:
        seeds = random_seeds()
        output_root.mkdir(parents=True, exist_ok=True)
        config = {
            "project": "MTP/LPINNs",
            "experiment": "paired 10-seed original Gaussian versus neural sigmoid localization",
            "comparison_target": "both: all six field networks and global potential network V",
            "gaussian_arm": "original one-Gaussian localization from TorchHoloEnv, target=both, kernel=gaussian",
            "neural_sigmoid_arm": "one affine sigmoid gate per first hidden layer, applied to six fields and V, trained end-to-end through the original losses",
            "matched_conditions": ["same ten seed values", "same RL-PINN equations and data", "same CPU device", "same Adam learning rate", "same total optimizer epoch endpoints"],
            "seed_generation": {"method": "Python random.Random(master).sample without replacement", "master_seed": SEED_MASTER, "range": [10_000, 999_999_999]},
            "seeds": seeds,
            "milestones": list(MILESTONES),
            "checkpoint_and_progress_cadence": {"milestone_checkpoints": list(MILESTONES), "recovery_checkpoint_every_epochs": CHECKPOINT_EVERY},
            "workers_per_stage": workers,
            "worker_cap": MAX_WORKERS,
            "stage_order": list(METHODS),
            "stage_policy": "Run all Gaussian seeds to 3M first, then all neural sigmoid seeds to 3M; no more than the configured worker count is active.",
            "threads_per_worker": 1,
            "device": "cpu",
            "rate_probe_seconds_per_seed": RATE_PROBE_SECONDS,
            "rate_metrics": ["3-second concurrent rate probe", "per-10k chunk rate", "end-to-end mean epochs/s"],
            "optimizer": "Adam, lr=1e-4, betas=(0.9, 0.999), matching TorchHoloEnv",
            "warmup_epochs": gaussian_base.WARMUP_EPOCHS,
            "historical_references_read_only": [str(gaussian_base.BASELINE_SUMMARY), str(gaussian_base.LOCALISATION_SUMMARY)],
            "source": str(HERE),
        }
        write_json(output_root / "config.json", config)

    for method in METHODS:
        (output_root / method).mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            seed_dir = output_root / method / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            if not (seed_dir / "progress.json").exists():
                write_json(seed_dir / "progress.json", {"method": method, "seed": seed, "status": "queued", "completed_epochs": 0})

    failures = []
    start_time = datetime.now().astimezone().isoformat(timespec="seconds")
    old_supervisor = previous_state.get("supervisor", {})
    attempts_by_method = old_supervisor.get("attempts_by_method", {})
    errors_by_method = old_supervisor.get("recent_worker_errors", {})
    for method in METHODS:
        attempts_by_method.setdefault(method, {})
        errors_by_method.setdefault(method, {})
    supervisor = {
        "attempts_by_method": attempts_by_method,
        "recent_worker_errors": errors_by_method,
        "controller_restart_count": len(config.get("resume_history", [])),
    }
    write_run_state(
        output_root,
        seeds,
        workers,
        "running",
        "interleaved" if args.interleave_remaining else METHODS[0],
        supervisor=supervisor,
    )
    try:
        if args.interleave_remaining:
            print(
                f"Starting interleaved resume: unfinished Gaussian jobs first, then neural-sigmoid jobs; "
                f"{workers} shared workers, endpoints={list(MILESTONES)}",
                flush=True,
            )
            run_interleaved_remaining_pool(
                output_root,
                seeds,
                workers,
                failures,
                attempts_by_method,
                errors_by_method,
            )
            for index, method in enumerate(METHODS):
                method_summary = aggregate_method(output_root, method, seeds)
                print(
                    f"Finished {method}: {len(method_summary['seeds_completed'])}/{len(seeds)} seeds through "
                    f"{MILESTONES[-1]} epochs",
                    flush=True,
                )
                write_run_state(
                    output_root,
                    seeds,
                    workers,
                    "running",
                    METHODS[index + 1] if index + 1 < len(METHODS) else None,
                    supervisor=supervisor,
                )
        else:
            for method in METHODS:
                print(f"Starting {method}: {len(seeds)} seeds, {workers} workers, endpoints={list(MILESTONES)}", flush=True)
                run_method_pool(
                    output_root, method, seeds, workers, failures,
                    attempts_by_method, errors_by_method,
                )
                method_summary = aggregate_method(output_root, method, seeds)
                print(
                    f"Finished {method}: {len(method_summary['seeds_completed'])}/{len(seeds)} seeds through "
                    f"{MILESTONES[-1]} epochs",
                    flush=True,
                )
                write_run_state(
                    output_root,
                    seeds,
                    workers,
                    "running",
                    None if method == METHODS[-1] else METHODS[METHODS.index(method) + 1],
                    supervisor=supervisor,
                )

        comparison = build_comparison(output_root, seeds)
        write_json(output_root / "comparison.json", comparison)
        overall_status = "failed" if failures else "completed"
        result_payload = {
            "project": "MTP/LPINNs",
            "status": overall_status,
            "started_at": start_time,
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seeds": seeds,
            "milestones": list(MILESTONES),
            "failures": failures,
            "comparison_path": str(output_root / "comparison.json"),
        }
        write_json(output_root / "summary.json", result_payload)
        final_state = write_run_state(output_root, seeds, workers, overall_status, None, supervisor=supervisor)
        final_state["failures"] = failures
        final_state["started_at"] = start_time
        final_state["finished_at"] = result_payload["finished_at"]
        write_json(output_root / "run_state.json", final_state)
        detail = (
            f"All 20 seed-method jobs completed with four checkpoints per seed. Results and paired metrics: {output_root}. "
            f"Seeds: {seeds}. Median measured worker rates: "
            f"Gaussian={comparison['throughput']['gaussian_both']['rate_probe_epochs_per_second_per_worker']['median']}, "
            f"neural sigmoid={comparison['throughput']['neural_sigmoid_both']['rate_probe_epochs_per_second_per_worker']['median']} epochs/s."
        )
        if failures:
            detail = f"Run ended with {len(failures)} failed seed jobs after retries. Error summary: {failures}. Artifacts: {output_root}."
        notify_error = notifyme(overall_status, output_root, detail)
        if notify_error:
            final_state["notifyme_error"] = notify_error
            write_json(output_root / "run_state.json", final_state)
            print(f"NotifyMe delivery failed: {notify_error}", flush=True)
        print(json.dumps({"status": overall_status, "seeds": seeds, "failures": failures, "output_root": str(output_root)}, indent=2), flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        terminal_status = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) or REQUESTED_STOP_SIGNAL is not None else "failed"
        state = write_run_state(output_root, seeds, workers, terminal_status, None, supervisor=supervisor)
        state.update({
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        write_json(output_root / "run_state.json", state)
        notify_error = notifyme(terminal_status, output_root, f"Error: {type(exc).__name__}: {exc}. Artifacts: {output_root}.")
        if notify_error:
            state["notifyme_error"] = notify_error
            write_json(output_root / "run_state.json", state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
