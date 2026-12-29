"""Local eight-worker NeXDE campaign using the pilot's hard initial condition."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import signal
import shutil
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import benchmark_nexde_hard_ic as pilot
import numpy as np

c = pilot.campaign
ROOT = c.PROJECT_ROOT / "hard_ic_3d_5eq_2methods_1m_10seed_20261229"
FORMAT = "periodic-fourier-ic-v1"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jobs():
    # Start costly cases early, letting the shorter jobs fill the last slots.
    order = (4, 0, 3, 2, 1)
    return [dict(equation=c.EQUATIONS[i], method=method, seed=seed)
            for i in order for seed in c.SEEDS for method in reversed(pilot.METHODS)]


def identity(job, source, version):
    return dict(**job, format=FORMAT, backend="nexde", nexde_version=version,
                reference_sha256=checksum(source), learning_rate=c.LEARNING_RATE)


def save_checkpoint(out, trainer, rngs, meta, elapsed, metrics):
    """Keep the last two committed states and all three milestone states."""
    step = trainer.iteration
    name = f"checkpoint_{step:09d}.npz"
    payload = {"metadata": json.dumps(meta, sort_keys=True), "step": step,
               "rng": json.dumps({k: v.bit_generator.state for k, v in rngs.items()}),
               "elapsed": elapsed, "validation": json.dumps(metrics, allow_nan=False)}
    for key, arrays in (("parameter", trainer.model.host_parameters()), ("m", trainer.m), ("v", trainer.v)):
        for i, array in enumerate(arrays):
            if not np.isfinite(array).all():
                raise FloatingPointError(f"Non-finite {key}_{i} at {step}")
            payload[f"{key}_{i}"] = array
    temp = out / (name + ".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(out / name)
    c.atomic_json(out / "latest.json", {"step": step, "checkpoint": name,
                                       "sha256": checksum(out / name), "updated_at": c.now_iso()})
    for old in sorted(out.glob("checkpoint_*.npz"))[:-2]:
        if int(old.stem.split("_")[-1]) not in c.MILESTONES:
            old.unlink()


def restore(path, trainer, rngs, meta):
    with np.load(path, allow_pickle=False) as state:
        if json.loads(state["metadata"].item()) != meta:
            raise ValueError("Checkpoint identity or reference changed")
        arrays = {}
        for key in ("parameter", "m", "v"):
            group = tuple(state[f"{key}_{i}"] for i in range(len(trainer.model.parameters)))
            for a, b in zip(group, trainer.model.parameters, strict=True):
                if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all():
                    raise ValueError(f"Invalid {key} in {path}")
            arrays[key] = group
        trainer.model.parameters = arrays["parameter"]
        trainer.m, trainer.v = arrays["m"], arrays["v"]
        trainer.iteration = int(state["step"])
        saved = json.loads(state["rng"].item())
        for k, rng in rngs.items():
            rng.bit_generator.state = saved[k]
        return float(state["elapsed"]), json.loads(state["validation"].item())


def validate(model, ref, equation, step):
    mean, scale, _ = c._output_statistics(ref, equation)
    low = np.array([0, 0, 0, ref["times"][0]], dtype=np.float32)
    high = np.array([ref["extent"]] * 3 + [ref["times"][-1]], dtype=np.float32)
    result = pilot.fourier._evaluate_nexde(model, ref, mean, scale, low, high)
    result["optimizer_step"] = step
    return result


def write_validation(out, records):
    temp = out / "validation_history.tmp"
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["optimizer_step", "rmse", "relative_l2",
                                                    "validation_points"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(out / "validation_history.csv")
    c.atomic_json(out / "milestones.json",
                  {str(r["optimizer_step"]): r for r in records if r["optimizer_step"] in c.MILESTONES})


def train(root, job, source, expected_hash, budget=c.MAX_STEPS, interval=c.CHECKPOINT_EVERY):
    out = c.job_dir(root, job)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        equation = job["equation"]
        ref = c._load_reference(equation, job["seed"])
        rngs = {}
        trainer, sample, version = pilot._build(equation, job["method"], job["seed"], ref,
                                                True, source, sampler=rngs)
        meta = identity(job, Path(ref["path"]), version)
        if meta["reference_sha256"] != expected_hash:
            raise ValueError("Reference checksum changed")
        latest = c.read_json(out / "latest.json")
        history = out / "loss_history.bin"
        prior, records = 0., []
        if latest:
            path = out / latest["checkpoint"]
            if checksum(path) != latest["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch at {path}")
            prior, records = restore(path, trainer, rngs, meta)
            if trainer.iteration != latest["step"] or trainer.iteration > budget:
                raise ValueError("Invalid checkpoint iteration")
        start = trainer.iteration
        if c._history_count(history, start) != start:
            raise ValueError("History shorter than checkpoint")
        initial_error = pilot.check_initial(trainer.model, ref, equation)
        began = last = time.monotonic()
        previous = start
        buf = np.empty(c.HISTORY_FLUSH_EVERY, dtype=c.HISTORY_DTYPE)
        n = 0

        def progress(status, step, rate=None):
            c.atomic_json(out / "progress.json", {**job, "status": status, "completed_steps": step,
                          "backend": "nexde", "steps_per_second": rate, "updated_at": c.now_iso(),
                          "pid": os.getpid(), "resumed_from": start, "max_initial_error": initial_error})

        progress("running", start)
        with history.open("ab") as log:
            for step in range(start + 1, budget + 1):
                # _build prepared the first batch. After restore, RNGs point to the next batch.
                if step > 1:
                    trainer.replace_terms(sample())
                pde, periodic = map(float, trainer._measure_terms(trainer.terms))
                total = float(trainer.step())
                if not math.isfinite(total) or not math.isclose(total, pde + 10 * periodic,
                                                              rel_tol=2e-5, abs_tol=1e-6):
                    raise FloatingPointError(f"Invalid objective at step {step}: {total}, {pde}, {periodic}")
                buf[n] = (step, total, pde, periodic, 0., 0., 0.)
                n += 1
                milestone = step in c.MILESTONES or step == budget
                checkpoint = step % interval == 0 or milestone
                if n < len(buf) and not checkpoint and step % c.PROGRESS_EVERY:
                    continue
                buf[:n].tofile(log)
                log.flush()
                n = 0
                now = time.monotonic()
                progress("running", step, (step - previous) / (now - last))
                previous, last = step, now
                pause = (root / "STOP_REQUESTED").exists() and step < budget
                if checkpoint or pause:
                    os.fsync(log.fileno())
                    if checkpoint:
                        records.append(validate(trainer.model, ref, equation, step))
                    if milestone:
                        initial_error = pilot.check_initial(trainer.model, ref, equation)
                    save_checkpoint(out, trainer, rngs, meta, prior + time.monotonic() - began, records)
                    write_validation(out, records)
                    if pause:
                        progress("paused", step)
                        return "paused"
        if not records or records[-1]["optimizer_step"] != budget or c._history_count(history, budget) != budget:
            raise ValueError("Missing final validation or history")
        write_validation(out, records)
        summary = dict(**meta, status="completed", completed_steps=budget, elapsed_seconds=prior + time.monotonic() - began,
                       history_file=str(history), history_records=budget, reference_file=ref["path"],
                       final_metrics=records[-1], max_initial_error=initial_error,
                       milestones=c.read_json(out / "milestones.json"))
        c.atomic_json(out / "summary.json", summary)
        progress("completed", budget)
        return "completed"


def configuration(source, workers):
    base = c.campaign_config(workers)
    for key in ("double_gaussian", "raw_navier_stokes_data", "created_at"):
        base.pop(key)
    base.update(experiment=FORMAT, methods=list(pilot.METHODS), planned_jobs=len(jobs()),
                planned_optimizer_steps=c.MAX_STEPS * len(jobs()), nexde_source=str(source),
                hard_initial="Periodic grid interpolant + (1-exp(-tau))*network, tau in [0,1]. "
                             "Only the unobserved NS-CH pressure is unconstrained.",
                objective="normalized PDE MSE + 10 * periodic MSE")
    base["history"]["expected_total_bytes"] = base["planned_optimizer_steps"] * c.HISTORY_DTYPE.itemsize
    base["checkpoints"] = dict(full_resume_every_steps=c.CHECKPOINT_EVERY,
                               retained_milestones=list(c.MILESTONES), rolling_states=2)
    base["training"].update(initial_data_batch=0, validation_every=c.CHECKPOINT_EVERY)
    for key in ("rar_candidates", "rar_anchors", "rar_refresh_every"):
        base["training"].pop(key)
    base["reference_hashes"] = {str(c.reference_path(e, s)): checksum(c.reference_path(e, s))
                                for e in c.EQUATIONS for s in c.SEEDS}
    return base


def run(root, source, workers):
    config = configuration(source, workers)
    path = root / "campaign_config.json"
    if path.exists():
        if config != c.read_json(path):
            raise ValueError("Refusing to mix campaign configurations or reference data")
    else:
        if any(root.glob("*/*/seed_*")):
            raise ValueError("Unidentified run directory")
        if shutil.disk_usage(root).free < config["history"]["expected_total_bytes"] + 2_000_000_000:
            raise OSError("Insufficient space for histories and checkpoints")
        c.atomic_json(path, config)
    stop = root / "STOP_REQUESTED"

    def request_stop(*_):
        stop.touch()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    planned = jobs()
    queued = []
    for job in planned:
        out = c.job_dir(root, job)
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "summary.json").exists():
            queued.append(job)
        else:
            s = c.read_json(out / "summary.json")
            if s["status"] != "completed" or s["completed_steps"] != c.MAX_STEPS or s["format"] != FORMAT:
                raise ValueError(f"Invalid completed job {out}")
    active, failures = {}, []
    attempts = {c.job_key(**job): 0 for job in planned}

    def report(status):
        state = c.write_campaign_state(root, planned, attempts, active, failures, status, [])
        print(c.now_iso(), status, "complete", state["completed_jobs"], "active", len(active),
              "queued", state["queued_jobs"], "failed", len(failures),
              "steps/s", state["aggregate_active_steps_per_second"], flush=True)
        return state

    last_report = 0.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        while active or (queued and not stop.exists()):
            while queued and len(active) < workers and not stop.exists():
                job = queued.pop(0)
                attempts[c.job_key(**job)] += 1
                digest = config["reference_hashes"][str(c.reference_path(job["equation"], job["seed"]))]
                active[pool.submit(train, root, job, source, digest, c.MAX_STEPS, c.CHECKPOINT_EVERY)] = job
            if time.monotonic() - last_report >= 10:
                report("pausing" if stop.exists() else "running")
                last_report = time.monotonic()
            if not active:
                break
            done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for task in done:
                job = active.pop(task)
                try:
                    task.result()
                except BrokenProcessPool:
                    # The supervisor restarts the entire pool after an abrupt process exit.
                    raise
                except Exception as exc:
                    key = c.job_key(**job)
                    traceback.print_exc()
                    error = dict(job=key, error=repr(exc), attempt=attempts[key], updated_at=c.now_iso())
                    c.atomic_json(c.job_dir(root, job) / f"failure_{time.time_ns()}.json", error)
                    if attempts[key] < c.MAX_RETRIES and isinstance(exc, (OSError, TimeoutError)):
                        queued.append(job)
                    else:
                        failures.append(error)
    result = report("paused" if stop.exists() else "failed" if failures else "completed")
    if result["completed_jobs"] == len(planned):
        (root / "COMPLETED").write_text(c.now_iso() + "\n")
    elif failures:
        (root / "FAILED").write_text(c.now_iso() + "\n")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--nexde-source", type=Path, default=c.DEFAULT_NEXDE_SOURCE)
    parser.add_argument("--workers", type=int, choices=range(1, c.MAX_WORKERS + 1), default=c.MAX_WORKERS)
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(root, args.nexde_source.resolve(), args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
