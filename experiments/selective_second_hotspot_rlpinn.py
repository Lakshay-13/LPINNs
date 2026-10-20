#!/usr/bin/env python3
"""Test a weak, learnable second Gaussian hotspot nested around RL-PINN K=1."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

from minimal_k2_gaussian_rlpinn import (  # noqa: E402
    BASE_LR,
    INITIAL_SIGMA,
    MILESTONES,
    RL_PINN_ROOT,
    SEEDS,
    SIGMA_MAX,
    SIGMA_MIN,
    WARMUP_EPOCHS,
    WIDTH,
    TwoHotspotLocalizedMLP,
    build_solver,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
    write_json,
    _read_baseline_rows,
    _read_single_localization_rows,
    _reference_stats,
)
from env_wrapper import TorchHoloEnv  # noqa: E402

GAMMA_INIT = -3.0
DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "selective_second_hotspot_rlpinn_20261004"


class SelectiveSecondHotspotMLP(TwoHotspotLocalizedMLP):
    """K=2 smooth-union gate whose second Gaussian starts near-off."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.gamma = nn.Parameter(torch.full((self.mu.shape[0],), GAMMA_INIT))

    def reset_localization_parameters(self) -> None:
        super().reset_localization_parameters()
        with torch.no_grad():
            self.gamma.fill_(GAMMA_INIT)

    def _gate(self, coordinate: torch.Tensor) -> torch.Tensor:
        sigma = self.sigma.abs().clamp(self.sigma_min, self.sigma_max).view(1, -1, 2)
        mu = self.mu.view(1, -1, 2)
        z = (coordinate.unsqueeze(-1) - mu) / sigma
        bumps = torch.exp(-0.5 * z.square())
        g1, g2 = bumps[..., 0], bumps[..., 1]
        alpha = torch.sigmoid(self.gamma).view(1, -1)
        return 1.0 - (1.0 - g1) * (1.0 - alpha * g2)


class SelectiveSecondHotspotEnv(TorchHoloEnv):
    """Original RL-PINN system with a K1-nested trainable K2 gate."""

    def __init__(self, *, cinns_path: str, device: torch.device):
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        rng_state = torch.random.get_rng_state()
        second_hotspot_nets = []
        for original in original_nets:
            net = SelectiveSecondHotspotMLP(
                n_input_units=3,
                hidden_units=(WIDTH, WIDTH),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
                initial_sigma=INITIAL_SIGMA,
                sigma_min=SIGMA_MIN,
                sigma_max=SIGMA_MAX,
            ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            second_hotspot_nets.append(net)
        # Preserve the random stream used by the historical K1 reset/init.
        torch.random.set_rng_state(rng_state)
        self.nets = second_hotspot_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=BASE_LR, foreach=False)
        build_solver(self)


def _residual_mse(env: SelectiveSecondHotspotEnv, *, training: bool) -> float:
    generator = env.train_generator if training else env.valid_generator
    u, sigma, va = generator.get_examples()
    residuals = env._solver_residuals(
        u.to(env.device), sigma.to(env.device), va.to(env.device), best=False
    )
    values = [float((residual.square()).mean().item()) for residual in residuals if residual is not None]
    return float(sum(values) / len(values)) if values else 1e9


def evaluate(env: SelectiveSecondHotspotEnv, epoch: int, started: float) -> dict[str, Any]:
    train_mse = _residual_mse(env, training=True)
    valid_mse = _residual_mse(env, training=False)
    best_valid_mse = float(env._compute_unweighted_loss(best=True))
    phi, potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)
    alpha_by_field = [torch.sigmoid(net.gamma.detach()).cpu().numpy() for net in env.nets]
    centers_by_field = [net.mu.detach().cpu().numpy() for net in env.nets]
    widths_by_field = [net.sigma.detach().abs().clamp(SIGMA_MIN, SIGMA_MAX).cpu().numpy() for net in env.nets]
    active_distances = [
        np.abs(centers[:, 1] - centers[:, 0])[alpha > 0.5]
        for centers, alpha in zip(centers_by_field, alpha_by_field)
    ]
    active_distances = np.concatenate(active_distances) if active_distances else np.asarray([])
    all_alpha = np.concatenate(alpha_by_field)
    return {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "training_unweighted_residual_mse_on_train_generator": train_mse,
        "validation_unweighted_residual_mse_on_fixed_validation_generator": valid_mse,
        "validation_best_unweighted_residual_mse": best_valid_mse,
        "alpha_mean": float(np.mean(all_alpha)),
        "alpha_median": float(np.median(all_alpha)),
        "alpha_fraction_above_0p5": float(np.mean(all_alpha > 0.5)),
        "alpha_by_field_neuron": [values.tolist() for values in alpha_by_field],
        "active_second_hotspot_distance_median": (
            float(np.median(active_distances)) if active_distances.size else None
        ),
        "hotspot_centers_by_field_neuron": [centers.tolist() for centers in centers_by_field],
        "hotspot_widths_by_field_neuron": [widths.tolist() for widths in widths_by_field],
        "potential_current_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((potential - theory) ** 2))),
        "potential_best_rmse_100pt_0_to_1p8": float(np.sqrt(np.mean((best_potential - theory) ** 2))),
        "potential_grid": np.asarray(phi).tolist(),
    }


def run_seed(seed: int, output_root: Path) -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    seed_everything(seed)
    device = torch.device("cpu")
    arm_dir = output_root / f"seed_{seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = SelectiveSecondHotspotEnv(cinns_path=str(RL_PINN_ROOT), device=device)
    history: list[dict[str, Any]] = []
    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        completed = load_checkpoint(env, existing[-1])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            history = json.loads(summary_path.read_text(encoding="utf-8")).get("history", [])
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed}] resumed from epoch={completed}", flush=True)
    else:
        env.reset()
        completed = WARMUP_EPOCHS
        row = evaluate(env, completed, started)
        history.append(row)
        save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
        write_json(arm_dir / "summary.json", {
            "seed": seed,
            "device": str(device),
            "status": "running",
            "trainable_parameters": count_parameters(env),
            "history": history,
        })
        print(f"[seed={seed}] epoch={completed} val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g}", flush=True)

    try:
        for milestone in MILESTONES:
            if milestone <= completed:
                continue
            for group in env.optimizer.param_groups:
                group["lr"] = BASE_LR
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            row = evaluate(env, completed, started)
            history.append(row)
            save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            result_summary = {
                "seed": seed,
                "device": str(device),
                "status": "running" if completed < MILESTONES[-1] else "ok",
                "trainable_parameters": count_parameters(env),
                "history": history,
            }
            write_json(arm_dir / "summary.json", result_summary)
            write_json(arm_dir / "progress.json", {"completed_epochs": completed, "latest": row})
            print(
                f"[seed={seed}] epoch={completed} train_mse={row['training_unweighted_residual_mse_on_train_generator']:.6g} "
                f"val_mse={row['validation_unweighted_residual_mse_on_fixed_validation_generator']:.6g} "
                f"alpha_med={row['alpha_median']:.4f} active={row['alpha_fraction_above_0p5']:.3f}",
                flush=True,
            )
        result = {
            "seed": seed,
            "status": "ok",
            "device": str(device),
            "trainable_parameters": count_parameters(env),
            "elapsed_sec": time.time() - started,
            "history": history,
        }
        write_json(arm_dir / "summary.json", result)
        (arm_dir / "progress.json").unlink(missing_ok=True)
        (arm_dir / "failure.json").unlink(missing_ok=True)
        return result
    except Exception as exc:
        write_json(arm_dir / "failure.json", {
            "seed": seed,
            "status": "failed",
            "completed_epochs": completed,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "elapsed_sec": time.time() - started,
        })
        raise


def run_seed_with_retry(seed: int, output_root: Path) -> dict[str, Any]:
    last_error = None
    for attempt in range(1, 4):
        try:
            return run_seed(seed, output_root)
        except Exception as exc:
            last_error = exc
            print(f"[seed={seed}] attempt={attempt}/3 failed: {exc!r}", flush=True)
            if attempt < 3:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    stages = {}
    for epoch in (50_000, 100_000):
        baseline = _read_baseline_rows(epoch)
        single = _read_single_localization_rows(epoch)
        single_by_seed = {int(row["seed"]): row for row in single}
        candidate = {
            int(result["seed"]): next(
                (row for row in result["history"] if row["optimizer_epoch"] == epoch), None
            )
            for result in results
        }
        candidate = {seed: row for seed, row in candidate.items() if row is not None}
        values = [row["validation_unweighted_residual_mse_on_fixed_validation_generator"] for row in candidate.values()]
        paired = []
        for seed, row in sorted(candidate.items()):
            reference = single_by_seed.get(seed)
            reference_mse = float(reference["current_unweighted"]) if reference else None
            candidate_mse = float(row["validation_unweighted_residual_mse_on_fixed_validation_generator"])
            paired.append({
                "seed": seed,
                "selective_k2_validation_mse": candidate_mse,
                "single_gaussian_same_seed_validation_mse": reference_mse,
                "selective_k2_over_single_ratio": candidate_mse / max(reference_mse, 1e-15) if reference_mse is not None else None,
                "alpha_median": row["alpha_median"],
                "alpha_fraction_above_0p5": row["alpha_fraction_above_0p5"],
            })
        stages[str(epoch)] = {
            "selective_k2_n": len(values),
            "selective_k2_validation_mse_median": statistics.median(values) if values else None,
            "selective_k2_training_mse_median": statistics.median(
                row["training_unweighted_residual_mse_on_train_generator"] for row in candidate.values()
            ) if candidate else None,
            "alpha_median_across_seeds": statistics.median(row["alpha_median"] for row in candidate.values()) if candidate else None,
            "active_neuron_fraction_median": statistics.median(row["alpha_fraction_above_0p5"] for row in candidate.values()) if candidate else None,
            "baseline_no_localization": _reference_stats(baseline) if baseline else None,
            "single_pinn_gaussian": _reference_stats(single) if single else None,
            "paired_vs_single_gaussian": paired,
        }
    return {
        "project": "MTP/LPINNs",
        "status": "ok" if all(result["status"] == "ok" for result in results) else "partial",
        "gate": "G=1-(1-G1)*(1-sigmoid(gamma_i)*G2), gamma_i starts at -3",
        "comparison_metric": "Unweighted mean squared holographic residuals on train and fixed validation generators",
        "historical_results_read_only": True,
        "stages": stages,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def smoke_test() -> None:
    seed_everything(1)
    env = SelectiveSecondHotspotEnv(cinns_path=str(RL_PINN_ROOT), device=torch.device("cpu"))
    assert all(tuple(net.mu.shape) == (WIDTH, 2) for net in env.nets)
    assert all(torch.allclose(torch.sigmoid(net.gamma), torch.full_like(net.gamma, torch.sigmoid(torch.tensor(GAMMA_INIT)))) for net in env.nets)
    expected_first_centers = torch.linspace(0.0, 1.0, WIDTH)
    for net in env.nets:
        assert torch.allclose(net.mu[:, 0].detach().cpu(), expected_first_centers)
        assert torch.allclose(net.sigma.detach().cpu(), torch.full((WIDTH, 2), INITIAL_SIGMA))
        assert torch.all((net.mu[:, 1] - net.mu[:, 0]).abs() >= 2.0 * INITIAL_SIGMA - 1e-6)
    sample = torch.linspace(0.0, 1.0, 11).reshape(-1, 1)
    net = env.nets[0]
    sigma = net.sigma.detach().abs().clamp(SIGMA_MIN, SIGMA_MAX)
    single_gate = torch.exp(-0.5 * ((sample - net.mu[:, 0].detach()) / sigma[:, 0]).square())
    nested_gate = net._gate(sample)
    assert float((nested_gate - single_gate).abs().max().detach()) <= float(torch.sigmoid(torch.tensor(GAMMA_INIT))) + 1e-6
    output = env.nets[0](torch.cat((sample, torch.zeros_like(sample), torch.zeros_like(sample)), dim=1))
    assert tuple(output.shape) == (11, 1)
    env.reset()
    row = evaluate(env, WARMUP_EPOCHS, time.time())
    print(json.dumps({
        "status": "smoke_ok",
        "networks": len(env.nets),
        "trainable_parameters": count_parameters(env),
        "initial_alpha": float(torch.sigmoid(torch.tensor(GAMMA_INIT))),
        "training_mse": row["training_unweighted_residual_mse_on_train_generator"],
        "validation_mse": row["validation_unweighted_residual_mse_on_fixed_validation_generator"],
    }), flush=True)


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return 0
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    if not (RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "project": "MTP/LPINNs",
        "experiment": "K1-nested learned-strength second Gaussian hotspot on original RL-PINN",
        "gate": "G=1-(1-G1)*(1-sigmoid(gamma_i)*G2)",
        "gamma_initial": GAMMA_INIT,
        "alpha_initial": float(torch.sigmoid(torch.tensor(GAMMA_INIT))),
        "second_hotspot_initialization": "same sigma as hotspot one; center shifted by half the unit interval, at least 2 sigma away",
        "first_hotspot_and_dense_initialization": "preserve K1 initialization/random stream for paired seeds",
        "other_changes": "none; original inputs, dense layers, equations, losses, optimizer, CPU device",
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "milestones": list(MILESTONES),
        "reference_baseline": str(RL_PINN_ROOT / "logs/results/baseline/summary.json"),
        "reference_single_localization": str(RL_PINN_ROOT / "logs/results/localisation/summary.json"),
        "historical_references_read_only": True,
        "source": str(HERE),
    }
    write_json(output_root / "config.json", config)
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {executor.submit(run_seed_with_retry, seed, output_root): seed for seed in args.seeds}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"seed": seed, "error": repr(exc)})
    results.sort(key=lambda row: int(row["seed"]))
    comparison = build_comparison(results) if results else {}
    payload = {
        "config": config,
        "status": "failed" if failures else ("ok" if len(results) == len(args.seeds) else "partial"),
        "results": results,
        "failures": failures,
        "comparison": comparison,
    }
    write_json(output_root / "summary.json", payload)
    write_json(output_root / "comparison.json", comparison)
    print(json.dumps({"status": payload["status"], "comparison": comparison}, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
