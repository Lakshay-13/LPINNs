"""One ordered, restartable queue for the 13-method NeXDE comparison."""

import argparse
import csv
import fcntl
import json
import math
import multiprocessing as mp
import os
import shutil
import signal
import statistics
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import nexde
import numpy as np
import run_nexde_hard_ic as old
from matrix_3d import KS, METHODS, SpatialProblem, c
from matrix_holo import FILES, HISTORY, HoloProblem

VERSION = "nexde-matrix-1"
ORDER = tuple(c.EQUATIONS[i] for i in (1, 3, 2, 0, 4)) + ("HOLO",)
PRIOR = c.PROJECT_ROOT / "hard_ic_3d_5eq_2methods_1m_10seed_20261229"


def target(job):
    return 3_000_000 if job["equation"] == "HOLO" else 1_000_000


def dtype(job):
    return HISTORY if job["equation"] == "HOLO" else c.HISTORY_DTYPE


def plan():
    for eq in ORDER:
        for seed in c.SEEDS[:3] if eq == "HOLO" else c.SEEDS:
            for method in METHODS:
                reuse = eq not in ("HOLO", KS) and method in old.pilot.METHODS
                yield {"equation": eq, "method": method, "seed": seed}, reuse


def time_pilot(case):
    root, job = case
    holo = job["equation"] == "HOLO"
    p = HoloProblem(job, root / "Data") if holo else SpatialProblem(job)
    for _ in range(4):
        p.step()
    n = 40 if holo else 100
    start = time.monotonic()
    for _ in range(n):
        row = p.step()
    seconds = time.monotonic() - start
    p.check()
    return {
        **job,
        "iterations": n,
        "seconds": seconds,
        "steps_per_second": n / seconds,
        "loss": row[1],
        "pid": os.getpid(),
    }


def pilot_rates(root):
    out = root / "checks" / "rates.jsonl"
    if out.exists() or (root / "campaign_config.json").exists():
        raise FileExistsError("Use a fresh pilot directory to avoid replacing timings")
    out.parent.mkdir(parents=True, exist_ok=True)
    cases = [
        (root, {"equation": eq, "method": m, "seed": seed})
        for seed in c.SEEDS[:3]
        for eq in ORDER
        for m in METHODS
    ]
    temp = out.with_suffix(".tmp")
    with (
        ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as pool,
        temp.open("w") as f,
    ):
        for row in pool.map(time_pilot, cases):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
    load_rates(temp)
    temp.replace(out)


def load_rates(file):
    rates = defaultdict(list)
    for line in file.read_text().splitlines():
        r = json.loads(line)
        speed = r["steps_per_second"]
        if speed <= 0 or not math.isfinite(speed):
            raise ValueError("Invalid timing measurement")
        rates[r["equation"], r["method"]].append(speed)
    if any(len(rates[eq, m]) != 3 for eq in ORDER for m in METHODS):
        raise ValueError("Incomplete pilot matrix")
    return {eq: {m: statistics.median(rates[eq, m]) for m in METHODS} for eq in ORDER}


def setup(root):
    if nexde.__version__ != "0.15.1" or Path(nexde.__file__).resolve().parents[1] != root / "runtime":
        raise RuntimeError("Launch from the versioned runtime directory")
    hashes = c.read_json(root / "source_sha256.json")
    prior_hashes = c.read_json(PRIOR / "source_sha256.json")
    if any(hashes.get(f"runtime/{path}") != digest for path, digest in prior_hashes.items()):
        raise ValueError("Runtime and prior control sources differ")
    for path, digest in hashes.items():
        if old.checksum(root / path) != digest:
            raise ValueError(f"Snapshot mismatch {path}")
    refs = c.read_json(PRIOR / "campaign_config.json")["reference_hashes"]
    for path, digest in refs.items():
        if old.checksum(Path(path)) != digest:
            raise ValueError(f"Trajectory changed {path}")
    inputs = {f: old.checksum(root / "Data" / f) for f in FILES}
    rates = load_rates(root / "checks/rates.jsonl")
    jobs, reused = [], []
    for job, reuse in plan():
        if reuse:
            folder = c.job_dir(PRIOR, job)
            summary = c.read_json(folder / "summary.json")
            latest = c.read_json(folder / "latest.json")
            src = str(c.reference_path(job["equation"], job["seed"]))
            if (
                not all(summary[k] == v for k, v in job.items())
                or summary["reference_sha256"] != refs[src]
                or summary["status"] != "completed"
                or summary["completed_steps"] != target(job)
                or summary["nexde_version"] != nexde.__version__
                or summary["backend"] != "nexde"
                or latest["step"] != target(job)
                or old.checksum(folder / latest["checkpoint"]) != latest["sha256"]
                or (folder / "loss_history.bin").stat().st_size != target(job) * dtype(job).itemsize
            ):
                raise ValueError(f"Invalid reusable fit {folder}")
            reused.append(dict(**job, path=str(folder), checkpoint_digest=latest["sha256"]))
        else:
            jobs.append(job)
    if len(jobs) != 609 or len(reused) != 80 or len({c.job_key(**j) for j in jobs}) != 609:
        raise ValueError("Unexpected benchmark coverage")
    # Seed interleaving avoids giving the first eight slots to eight copies of a single method.
    jobs.sort(
        key=lambda j: (
            ORDER.index(j["equation"]),
            c.SEEDS.index(j["seed"]) // 2,
            rates[j["equation"]][j["method"]],
        )
    )
    config = {
        "format": VERSION,
        "backend": "nexde",
        "nexde_version": nexde.__version__,
        "workers": 8,
        "methods": list(METHODS),
        "problem_order": list(ORDER),
        "steps_3d": 1000000,
        "steps_holo": 3000000,
        "seeds_3d": list(c.SEEDS),
        "seeds_holo": list(c.SEEDS[:3]),
        "stages": [*c.MILESTONES, 3000000],
        "tasks": jobs,
        "reused": reused,
        "planned_jobs": len(jobs),
        "planned_optimizer_steps": sum(map(target, jobs)),
        "expected_history_bytes": sum(dtype(j).itemsize * target(j) for j in jobs),
        "history_3d": c.HISTORY_DTYPE.descr,
        "history_holo": HISTORY.descr,
        "reference_hashes": refs,
        "holo_inputs": inputs,
        "source_hash": old.checksum(root / "source_sha256.json"),
        "pilot_rates": rates,
    }
    config = json.loads(json.dumps(config))
    path = root / "campaign_config.json"
    if path.is_file():
        if config != c.read_json(path):
            raise RuntimeError("Incompatible config or inputs")
    else:
        if any(root.glob("*/*/seed_*")):
            raise ValueError("Refusing unidentifiable job directories")
        if shutil.disk_usage(root).free < config["expected_history_bytes"] + 12 * 1024**3:
            raise OSError("Insufficient space")
        c.atomic_json(path, config)
    return config


def checkpoint(out, problem, meta, elapsed, records):
    # NeXDE parameters and Adam moments use the same format for all equations.
    trainer = problem.trainer
    step = trainer.iteration
    name = f"checkpoint_{step:09d}.npz"
    payload = {
        "metadata": json.dumps(meta, sort_keys=True),
        "step": step,
        "elapsed": elapsed,
        "rng": json.dumps({k: v.bit_generator.state for k, v in problem.rngs.items()}),
        "validation": json.dumps(records, allow_nan=False),
        "anchors": problem.anchors if problem.anchors is not None else np.array([]),
    }
    for key, arrays in (("parameter", trainer.model.host_parameters()), ("m", trainer.m), ("v", trainer.v)):
        for i, param in enumerate(arrays):
            if not np.isfinite(param).all():
                raise FloatingPointError(f"Nonfinite {key} {i} at {step}")
            payload[f"{key}_{i}"] = param
    tmp = out / (name + ".tmp")
    with tmp.open("wb") as fp:
        np.savez(fp, **payload)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(out / name)
    c.atomic_json(
        out / "latest.json",
        {"step": step, "checkpoint": name, "sha256": old.checksum(out / name), "updated_at": c.now_iso()},
    )
    for p in sorted(out.glob("checkpoint_*.npz"))[:-2]:
        if int(p.stem.split("_")[-1]) not in (*c.MILESTONES, 3000000):
            p.unlink()


def recover(out, problem, meta, budget):
    latest = c.read_json(out / "latest.json")
    if not latest:
        if any(out.glob("checkpoint_*.npz")):
            raise ValueError("Checkpoint pointer missing")
        return 0.0, []
    path = out / latest["checkpoint"]
    if old.checksum(path) != latest["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch {path}")
    prior, records = old.restore(path, problem.trainer, problem.rngs, meta)
    if latest["step"] != problem.trainer.iteration or latest["step"] > budget:
        raise ValueError("Invalid checkpoint step")
    with np.load(path, allow_pickle=False) as data:
        if data["anchors"].size:
            problem.anchors = data["anchors"].copy()
            if isinstance(problem, HoloProblem):
                problem.trainer.replace_terms(problem.terms())
    return prior, records


def write_validation(out, records):
    if not records:
        return
    tmp = out / "validation.tmp"
    with tmp.open("w", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[k for k, v in records[0].items() if not isinstance(v, list)],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(out / "validation_history.csv")
    c.atomic_json(
        out / "milestones.json",
        {str(r["optimizer_step"]): r for r in records if r["optimizer_step"] in (*c.MILESTONES, 3000000)},
    )


def train(root, job, source_hash, budget=None, interval=c.CHECKPOINT_EVERY):
    out = c.job_dir(root, job)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        is_holo = job["equation"] == "HOLO"
        budget = budget or target(job)
        problem = HoloProblem(job, root / "Data") if is_holo else SpatialProblem(job)
        trainer = problem.trainer
        meta = dict(
            **job,
            backend="nexde",
            nexde_version=nexde.__version__,
            format=VERSION,
            source_hash=source_hash,
            lr=trainer.lr,
            reference_sha256=(
                {f: old.checksum(root / "Data" / f) for f in FILES}
                if is_holo
                else old.checksum(Path(problem.ref["path"]))
            ),
        )
        prior, records = recover(out, problem, meta, budget)
        start = trainer.iteration
        hist = out / "loss_history.bin"
        expected = start * dtype(job).itemsize
        if expected and (not hist.exists() or hist.stat().st_size < expected):
            raise ValueError("History shorter than committed model state")
        if hist.exists():
            with hist.open("r+b") as f:
                if start:
                    f.seek(expected - dtype(job).itemsize)
                    if np.fromfile(f, dtype=dtype(job), count=1)[0][0] != start:
                        raise ValueError("Invalid history tail")
                f.truncate(expected)
        block = np.empty(c.HISTORY_FLUSH_EVERY, dtype(job))
        n = 0
        previous = start
        began = last = time.monotonic()

        def progress(status, step, rate=None):
            elapsed = prior + time.monotonic() - began
            c.atomic_json(
                out / "progress.json",
                dict(
                    **job,
                    status=status,
                    completed_steps=step,
                    target_steps=budget,
                    backend="nexde",
                    steps_per_second=rate,
                    mean_steps_per_second=step / max(elapsed, 1e-6),
                    elapsed_seconds=elapsed,
                    max_condition_error=problem.initial_error,
                    pid=os.getpid(),
                    resumed_from=start,
                    updated_at=c.now_iso(),
                ),
            )

        progress("running", start)
        with hist.open("ab") as fp:
            for step in range(start + 1, budget + 1):
                row = problem.step()
                if row[0] != step or not all(map(math.isfinite, row)):
                    raise FloatingPointError(f"Invalid history row at {step}")
                block[n] = row
                n += 1
                save = step % interval == 0 or step == budget or step in c.MILESTONES
                if n < len(block) and not save and step - start != 100:
                    continue
                if not np.isfinite(block["total_loss"][:n]).all():
                    raise FloatingPointError("Loss exceeds history precision")
                block[:n].tofile(fp)
                n = 0
                fp.flush()
                pause = (root / "STOP_REQUESTED").exists() and step < budget
                if save or pause:
                    os.fsync(fp.fileno())
                    if save:
                        if step in c.MILESTONES or step == budget:
                            problem.check()
                        records.append(problem.validate())
                    checkpoint(out, problem, meta, prior + time.monotonic() - began, records)
                    write_validation(out, records)
                now = time.monotonic()
                progress("paused" if pause else "running", step, (step - previous) / (now - last))
                if pause:
                    return "paused"
                last, previous = now, step
        if hist.stat().st_size != budget * dtype(job).itemsize or records[-1]["optimizer_step"] != budget:
            raise ValueError("Incomplete job outputs")
        write_validation(out, records)
        elapsed = prior + time.monotonic() - began
        c.atomic_json(
            out / "summary.json",
            dict(
                **meta,
                status="completed",
                completed_steps=budget,
                history_records=budget,
                elapsed_seconds=elapsed,
                steps_per_second=budget / elapsed,
                max_condition_error=problem.initial_error,
                final_metrics=records[-1],
                milestones=c.read_json(out / "milestones.json"),
            ),
        )
        progress("completed", budget, budget / elapsed)
        return "completed"


def run(root):
    config = setup(root)
    queued, completed, active, failures = [], [], {}, []
    stop = root / "STOP_REQUESTED"

    def pause(*_):
        stop.touch()

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    for job in config["tasks"]:
        out = c.job_dir(root, job)
        s = c.read_json(out / "summary.json")
        if s:
            latest = c.read_json(out / "latest.json")
            if (
                s["status"] != "completed"
                or s["source_hash"] != config["source_hash"]
                or s["completed_steps"] != target(job)
                or latest["step"] != target(job)
                or old.checksum(out / latest["checkpoint"]) != latest["sha256"]
                or (out / "loss_history.bin").stat().st_size != target(job) * dtype(job).itemsize
            ):
                raise ValueError(f"Invalid completed fit {out}")
            completed.append(job)
        else:
            queued.append(job)

    def report(status):
        snapshots = []
        for job in active.values():
            info = c.read_json(c.job_dir(root, job) / "progress.json", {})
            snapshots.append({**job, **info})
        rates = [s.get("steps_per_second") or 0 for s in snapshots]
        state = {
            "status": status,
            "updated_at": c.now_iso(),
            "pid": os.getpid(),
            "active_jobs": snapshots,
            "planned_jobs": len(config["tasks"]),
            "completed_jobs": len(completed),
            "queued_jobs": len(queued),
            "failed_jobs": len(failures),
            "failures": failures,
            "workers": 8,
            "backend": "nexde",
            "completed_by_equation": Counter(j["equation"] for j in completed),
            "completed_steps": sum(map(target, completed))
            + sum(s.get("completed_steps", 0) for s in snapshots),
            "planned_steps": config["planned_optimizer_steps"],
            "aggregate_active_steps_per_second": sum(rates),
        }
        c.atomic_json(root / "run_state.json", state)
        print(
            state["updated_at"],
            status,
            "completed",
            len(completed),
            "active",
            len(active),
            "queued",
            len(queued),
            "failures",
            len(failures),
            "steps/s",
            round(sum(rates), 1),
            flush=True,
        )

    last = 0.0
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as pool:
        while active or queued and not stop.exists():
            while queued and len(active) < 8 and not stop.exists():
                if queued[0]["equation"] == "HOLO" and any(
                    j["equation"] != "HOLO" for j in active.values()
                ):
                    break
                job = queued.pop(0)
                active[pool.submit(train, root, job, config["source_hash"])] = job
            if time.monotonic() - last >= 15:
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    stop.touch()
                    print("Low disk space, checkpointing before pause", flush=True)
                report("pausing" if stop.exists() else "running")
                last = time.monotonic()
            if not active:
                break
            done, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
            for task in done:
                job = active.pop(task)
                try:
                    result = task.result()
                    if result == "completed":
                        completed.append(job)
                except BrokenProcessPool:
                    raise
                except Exception as exc:  # noqa: BLE001 - record worker exceptions with the job identity
                    traceback.print_exc()
                    out = c.job_dir(root, job)
                    errors = sorted(out.glob("failure_*.json"))
                    error = dict(**job, reason=repr(exc), attempt=len(errors) + 1, time=c.now_iso())
                    c.atomic_json(out / f"failure_{time.time_ns()}.json", error)
                    if isinstance(exc, (OSError, TimeoutError)) and len(errors) < 2:
                        queued.insert(0, job)
                    else:
                        failures.append(error)
                        if len(failures) >= 3:
                            stop.touch()
    status = "failed" if failures else "paused" if stop.exists() else "completed"
    if status == "completed" and len(completed) != 609:
        raise RuntimeError("Not all jobs accounted for")
    report(status)
    (root / status.upper()).write_text(c.now_iso() + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--pilot", action="store_true", help="Run short timings only before freezing the campaign"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.pilot:
            pilot_rates(root)
        else:
            raise SystemExit(run(root))
