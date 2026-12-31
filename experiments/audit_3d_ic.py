"""Read-only replay of the 3D soft and hard IC campaigns at 1M steps.

Requires PyTorch, NumPy and the locally archived campaign runtime. Only
use with the trusted local runtime and model files. No optimization runs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
N = 1_000_000


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def history(path):
    data = np.memmap(path, mode="r", dtype=[("step", "<i4"), ("loss", "<f4", (6,))])
    if len(data) != N or not np.array_equal(data["step"], np.arange(1, N + 1)):
        raise ValueError(f"History length or order mismatch in {path}")
    if not np.isfinite(data["loss"]).all():
        raise ValueError(f"Nonfinite loss in {path}")
    # Compare both on-disk conventions in blocks to account for backend switches.
    x = data["loss"].reshape(-1, 1000, 6).mean(axis=1, dtype=np.float64)
    obj, pde, bc, ic, gate, grad = x.T
    extra = obj - pde - gate - grad
    mismatch = np.abs(extra[:, None] - (bc + ic)[:, None] * [10., 100.])
    last = x[-10:].mean(0)
    return dict(loss_10k=last[0], pde_10k=last[1], loss_at_start=x[0, 0],
                blocks_scaled_100=int((mismatch[:, 1] < mismatch[:, 0]).sum()),
                blocks_unexplained=int((mismatch.min(1) > 2e-5 * np.abs(obj) + 1e-6).sum()),
                ic_column_max=float(np.max(np.abs(ic))))


def load_parameters(folder, model, adapter, hard, job):
    pt = folder / "model_1000000.pt"
    if not hard and pt.is_file():
        state = torch.load(pt, map_location="cpu", weights_only=True)
        assert state["step"] == N and all(state[k] == v for k, v in job.items())
        model.load_state_dict(state["model"], strict=True)
        return "PyTorch"
    if hard:
        latest = read(folder / "latest.json")
        file = folder / "checkpoint_001000000.npz"
        assert latest["step"] == N and latest["checkpoint"] == file.name
        assert latest["sha256"] == digest(file)
    else:
        file = folder / "model_1000000_nexde.npz"
    with np.load(file, allow_pickle=False) as data:
        if hard:
            meta = json.loads(data["metadata"].item())
            assert int(data["step"]) == N and all(meta[k] == v for k, v in job.items())
            assert meta["reference_sha256"] == read(folder / "summary.json")["reference_sha256"]
        names, flags = adapter._torch_parameter_layout(model)
        weights = dict(model.named_parameters())
        prefix = "parameter_" if "parameter_0" in data else "arr_"
        assert set(names) == set(weights)
        for i, (name, flip) in enumerate(zip(names, flags, strict=True)):
            value = data[f"{prefix}{i}"]
            if hard:
                for key in ("m", "v"):
                    moment = data[f"{key}_{i}"]
                    assert moment.shape == value.shape and np.isfinite(moment).all()
            if flip:
                value = value.T
            assert tuple(weights[name].shape) == value.shape and np.isfinite(value).all()
            weights[name].copy_(torch.from_numpy(value))
    return "NeXDE"


def predict_nodes(model, unit, times, initial, hard):
    """Independent PyTorch replay. The Fourier interpolant equals the IC at grid nodes."""
    channels = initial.shape[-1]
    gate = model.gate_profile(unit)
    one = torch.ones((len(unit), 1))
    xyz = unit * 2 - 1
    out = []
    for tau in times:
        x = torch.cat((xyz, one * (2 * float(tau) - 1)), dim=1)
        a = model.fc1(x)
        if model.laaf1 is not None:
            a *= model.laaf1.exp()
        a = model.fc2(a.tanh() * gate)
        if model.laaf2 is not None:
            a *= model.laaf2.exp()
        value = model.fc_out(a.tanh())[:, :channels] * model.output_scale[:channels]
        if hard:
            value = initial + float(-np.expm1(-tau)) * value
        else:
            value = value + model.output_mean[:channels]
        out.append(value.numpy())
    return np.stack(out), gate.std(0).numpy()


def scores(pred, y):
    err = pred.astype(np.float64) - y
    if not np.isfinite(err).all():
        raise ValueError("Non-finite prediction")
    mse = np.mean(err ** 2, axis=(-1, -2))
    sample = err.reshape(21, 32, 32, 32, -1)[:, ::4, ::4, ::4]
    target = y.astype(np.float64)
    future = err[1:]
    energy = np.mean(target[1:]**2)
    # Channel standard deviations from the IC only.
    scale = np.maximum(target[0].std(0), 1e-8)
    result = dict(replay_rmse=np.sqrt(np.mean(sample**2)),
                  sample_future_rmse=np.sqrt(np.mean(sample[1:]**2)),
                  initial_rmse=np.sqrt(mse[0]), initial_max=np.max(np.abs(err[0])),
                  full_future_rmse=np.sqrt(mse[1:].mean()), last_rmse=np.sqrt(mse[-1]),
                  full_all_rmse=np.sqrt(mse.mean()),
                  scaled_future_rmse=np.sqrt(np.mean((future / scale)**2)),
                  relative_future_l2=np.sqrt(np.mean(mse[1:]) / energy) if energy > 0 else np.nan,
                  movement=np.sqrt(np.mean((pred[1:] - target[0])**2)),
                  mean_drift_max=np.abs(future.mean(axis=1)).max())
    return result, np.sqrt(mse), np.sqrt(np.mean(future**2, axis=(0, 1)))


def validate_history(folder, summary):
    with (folder / "validation_history.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = [int(x["optimizer_step"]) for x in rows]
    errors = [float(x["rmse"]) for x in rows]
    assert np.isfinite(errors).all() and steps[-1] == N
    assert abs(errors[-1] - summary["final_metrics"]["rmse"]) < 1e-9
    return dict(validation_count=len(steps), regular_validation=steps == list(range(10000, N+1, 10000)),
                best_grid_rmse=min(errors), best_grid_step=steps[np.argmin(errors)])


def grid(n):
    axis = torch.arange(n, dtype=torch.float32) / n
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)


@torch.no_grad()
def run(soft, hard, out):
    out.mkdir(parents=True, exist_ok=True)
    runtime = hard / "runtime"
    sources = read(hard / "source_sha256.json")
    assert all(digest(runtime / path) == sha for path, sha in sources.items())
    sys.path.insert(0, str(runtime))
    import complex_3d_gate_campaign as c
    import nexde_3d_campaign_adapter as adapter

    configs = [read(root / "campaign_config.json") for root in (soft, hard)]
    for root, cfg, count in zip((soft, hard), configs, (500, 100), strict=True):
        state = read(root / "run_state.json")
        assert state["completed_jobs"] == count and state["failed_jobs"] == 0
        assert len(list(root.glob("*/*/seed_*/summary.json"))) == count
        assert (root / "COMPLETED").exists()
        assert cfg["seeds"] == configs[0]["seeds"] and cfg["equations"] == configs[0]["equations"]
        assert len(set(cfg["seeds"])) == 10
    rows, temporal, channels = [], [], []
    unit = grid(32)
    for eq in configs[0]["equations"]:
        for seed in configs[0]["seeds"]:
            ref_file = hard.parent / "reference_trajectories_3d" / eq / f"seed_{seed}.npz"
            sha = digest(ref_file)
            assert configs[1]["reference_hashes"][str(ref_file)] == sha
            with np.load(ref_file, allow_pickle=False) as ref:
                assert int(ref["seed"]) == seed
                a, t, length = ref["fields"], ref["time"], float(ref["spatial_extent"])
                traj = int(ref["source_trajectory_id"]) if "source_trajectory_id" in ref else None
            assert a.shape[:4] == (21, 32, 32, 32) and np.isfinite(a).all()
            assert t[0] == 0 and np.all(np.diff(t) > 0)
            target = a.reshape(21, -1, a.shape[-1])
            mu, scale, dim = c._output_statistics({"fields": a}, eq)
            tau = t / t[-1]
            for root, cfg, regime in zip((soft, hard, None), (*configs, {"methods": ["persistence", "constant"]}),
                                         ("soft", "hard", "control"), strict=True):
                for method in cfg["methods"]:
                    job = dict(equation=eq, seed=seed, method=method)
                    key = dict(**job, regime=regime)
                    row = dict(**key, trajectory=traj)
                    if root:
                        folder = root / eq / method / f"seed_{seed}"
                        summary = read(folder / "summary.json")
                        assert all(summary[k] == v for k, v in job.items())
                        assert summary["completed_steps"] == summary["history_records"] == N
                        assert summary["status"] == "completed" and Path(summary["reference_file"]) == ref_file
                        assert summary["final_metrics"]["validation_points"] == 21 * 512
                        if root == hard:
                            assert summary["reference_sha256"] == sha
                            row["recorded_max_ic"] = summary["max_initial_error"]
                        model = c.GatePINN(eq, method, np.zeros(4, np.float32),
                                           np.array([length]*3 + [t[-1]], np.float32), mu, scale, dim)
                        row["backend"] = load_parameters(folder, model, adapter, root == hard, job)
                        pred, variability = predict_nodes(model, unit, tau, torch.from_numpy(target[0]), root == hard)
                        row["parameter_count"] = sum(p.numel() for p in model.parameters())
                        if model.gate is not None:
                            row["gate_spatial_sd"] = np.mean(variability)
                            row["flat_gate_count_sd_lt_001"] = int((variability < .01).sum())
                        row.update(history(folder / "loss_history.bin"))
                        row.update(validate_history(folder, summary))
                        row["seconds"] = summary["elapsed_seconds"]
                        for step in (100000, 500000, N):
                            row[f"rmse_{step}"] = summary["milestones"][str(step)]["rmse"]
                        assert row["rmse_1000000"] == summary["final_metrics"]["rmse"]
                    else:
                        baseline = target[0] if method == "persistence" else target[0].mean(0, dtype=np.float64)
                        pred = np.broadcast_to(baseline, target.shape)
                    metrics, across_time, per_channel = scores(pred, target)
                    row.update(metrics)
                    if root:
                        row["replay_abs_diff"] = abs(row["rmse_1000000"] - row["replay_rmse"])
                    if eq == "compressible_ns_3d":
                        for i, field in enumerate(("density", "pressure")):
                            row[f"nonpositive_{field}_fraction"] = np.mean(pred[1:, :, i] <= 0)
                            row[f"minimum_{field}"] = np.min(pred[1:, :, i])
                    rows.append(row)
                    temporal.extend(dict(**key, time_index=i, time=t[i], rmse=r) for i, r in enumerate(across_time))
                    channels.extend(dict(**key, channel=i, rmse=r) for i, r in enumerate(per_channel))
            print(eq, seed, "replayed", len(rows), flush=True)
    write_csv(out / "time_rmse.csv", temporal)
    write_csv(out / "channel_rmse.csv", channels)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(out / "audit_per_seed.csv", [{k: row.get(k) for k in columns} for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("soft", type=Path)
    parser.add_argument("hard", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.soft.resolve(), args.hard.resolve(), args.out.resolve())
