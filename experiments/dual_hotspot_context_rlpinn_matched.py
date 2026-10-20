#!/usr/bin/env python3
"""Parameter-matched RL-PINN comparison with calibrated K=2 context probes."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import sys

HERE = Path(__file__).resolve()
MTP_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(MTP_ROOT / "rl-pinn"))

from dual_hotspot_context_rlpinn import (
    HERE,
    MTP_ROOT,
    RL_PINN_ROOT,
    DualHotspotContextEnv,
    DualHotspotPatchMLP,
    SolverWithAdditionalLoss,
    TorchHoloEnv,
    choose_device,
    count_parameters,
    evaluate,
    fit_chunk,
    save_checkpoint,
    seed_everything,
    write_json,
)
from env_wrapper import LocalizedMLP  # noqa: E402


DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "dual_hotspot_context_rlpinn_20261003_matched"


def build_solver(env: TorchHoloEnv) -> None:
    env.solver = SolverWithAdditionalLoss(
        ode_system=env.equations,
        conditions=env.conditions,
        t_min=env.delta,
        t_max=1.0,
        yago_data=env.yago_data,
        optim_state=env.optim_state,
        device=env.device,
        train_generator=env.train_generator,
        valid_generator=env.valid_generator,
        optimizer=env.optimizer,
        nets=env.nets,
        n_batches_valid=0,
        eq_param_index=(),
    )


class MatchedSingleHotspotEnv(TorchHoloEnv):
    def __init__(self, *, width: int, cinns_path: str, device: torch.device):
        self.field_width = int(width)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _setup_pde(self) -> None:
        TorchHoloEnv._setup_pde(self)
        width = self.field_width
        self.nets = [
            LocalizedMLP(
                n_input_units=3,
                hidden_units=(width, width),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
            ).to(self.device).float()
            for _ in range(6)
        ]
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=1e-4, foreach=False)
        build_solver(self)


class StandardizedDualHotspotEnv(DualHotspotContextEnv):
    def _setup_pde(self) -> None:
        # Reuse the paper's generators, conditions, hard transforms, global V,
        # and auxiliary-data solver, then replace only the six field networks.
        TorchHoloEnv._setup_pde(self)
        xi = torch.stack((self.Sigma_uh_all, self.Va_uh_all), dim=1)
        context_mean = xi.mean(dim=0)
        context_std = xi.std(dim=0, unbiased=False).clamp_min(1e-8)
        self.nets = [
            DualHotspotPatchMLP(
                context_mean=context_mean,
                context_std=context_std,
                context_scaling="standardize",
                seed=self.hotspot_seed + index,
            ).to(self.device).float()
            for index in range(6)
        ]

        groups: list[dict[str, Any]] = [
            {"params": list(self.V.parameters()), "lr": 1e-4, "lr_scale": 1.0, "weight_decay": 0.0}
        ]
        for net in self.nets:
            dense, geometry, context = net.parameter_groups()
            groups.extend(
                (
                    {"params": dense, "lr": 1e-4, "lr_scale": 1.0, "weight_decay": 0.0},
                    {"params": geometry, "lr": 1e-5, "lr_scale": 0.1, "weight_decay": 0.0},
                    {"params": context, "lr": 1e-4, "lr_scale": 1.0, "weight_decay": 0.0},
                )
            )
        self.optimizer = torch.optim.Adam(groups, lr=1e-4, foreach=False)
        build_solver(self)


def single_hotspot_total(width: int) -> int:
    # Six [3 -> w -> w -> 1] field nets, one mu and sigma per first-layer
    # neuron, plus the unchanged 865-parameter global VPhi network.
    return 6 * (width * width + 8 * width + 1) + 865


def matched_width(candidate_parameters: int, requested: int | None) -> tuple[int, int]:
    if requested is not None:
        count = single_hotspot_total(requested)
        if abs(count - candidate_parameters) / candidate_parameters > 0.03:
            raise ValueError(
                f"--b0-width={requested} gives {count} parameters, outside ±3% of {candidate_parameters}"
            )
        return requested, count
    candidates = [(abs(single_hotspot_total(width) - candidate_parameters), width) for width in range(4, 129)]
    _, width = min(candidates)
    count = single_hotspot_total(width)
    if abs(count - candidate_parameters) / candidate_parameters > 0.03:
        raise ValueError("no single-hotspot width matches the candidate within ±3%")
    return width, count


def parameter_breakdown(env: TorchHoloEnv) -> dict[str, int]:
    v_count = sum(p.numel() for p in env.V.parameters())
    if isinstance(env, StandardizedDualHotspotEnv):
        dense = geometry = context = 0
        for net in env.nets:
            dense_group, geometry_group, context_group = net.parameter_groups()
            dense += sum(p.numel() for p in dense_group)
            geometry += sum(p.numel() for p in geometry_group)
            context += sum(p.numel() for p in context_group)
        return {
            "field_dense": dense,
            "hotspot_geometry": geometry,
            "context_encoder_and_readouts": context,
            "global_VPhi": v_count,
            "total": dense + geometry + context + v_count,
        }
    field = sum(p.numel() for net in env.nets for p in net.parameters())
    return {"field_networks_and_localization": field, "global_VPhi": v_count, "total": field + v_count}


def evaluate_matched(env: TorchHoloEnv, epoch: int, elapsed: float) -> dict[str, Any]:
    row = evaluate(env, epoch, elapsed)
    phi, predicted, theory = env.get_potential_curve(best=True)
    max_identifiable_phi = float(torch.max(env.solver.yago_Phi).detach().cpu().item())
    mask = np.asarray(phi) <= max_identifiable_phi
    row["identifiable_phi_range"] = [0.0, max_identifiable_phi]
    row["potential_rmse_identifiable"] = (
        float(np.sqrt(np.mean((np.asarray(predicted)[mask] - np.asarray(theory)[mask]) ** 2)))
        if bool(mask.any())
        else None
    )
    row["A_Sigma_Phi_yago_mse"] = {
        "A": float(torch.mean((env.solver.get_solution(copy=False, best=True)(
            env.solver.yago_u.reshape(-1), env.solver.Sigma_uh_fixed.reshape(-1), env.solver.Va_uh_fixed.reshape(-1)
        )[4].reshape(-1, 1) - env.solver.yago_A) ** 2).detach().cpu().item()),
        "Sigma": float(torch.mean((env.solver.get_solution(copy=False, best=True)(
            env.solver.yago_u.reshape(-1), env.solver.Sigma_uh_fixed.reshape(-1), env.solver.Va_uh_fixed.reshape(-1)
        )[3].reshape(-1, 1) - env.solver.yago_Sigma) ** 2).detach().cpu().item()),
        "Phi": float(torch.mean((env.solver.get_solution(copy=False, best=True)(
            env.solver.yago_u.reshape(-1), env.solver.Sigma_uh_fixed.reshape(-1), env.solver.Va_uh_fixed.reshape(-1)
        )[5].reshape(-1, 1) - env.solver.yago_Phi) ** 2).detach().cpu().item()),
    }
    return row


def make_env(arm: str, seed: int, b0_width: int, device: torch.device) -> TorchHoloEnv:
    if arm == "single_matched":
        return MatchedSingleHotspotEnv(width=b0_width, cinns_path=str(RL_PINN_ROOT), device=device)
    if arm == "dual_context":
        return StandardizedDualHotspotEnv(seed=seed, cinns_path=str(RL_PINN_ROOT), device=device)
    raise ValueError(f"unknown arm: {arm}")


def run_arm(
    arm: str,
    *,
    seed: int,
    b0_width: int,
    epochs: int,
    milestones: list[int],
    device: torch.device,
    output_root: Path,
    base_lr: float,
) -> dict[str, Any]:
    seed_everything(seed)
    arm_dir = output_root / f"seed_{seed}" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "requested_epochs": epochs,
        "status": "failed",
        "device": str(device),
    }
    try:
        env = make_env(arm, seed, b0_width, device)
        result["parameter_breakdown"] = parameter_breakdown(env)
        result["trainable_parameters"] = count_parameters(env)
        env.reset()
        completed = 50
        history = [evaluate_matched(env, completed, time.time() - started)]
        save_checkpoint(env, arm_dir / "checkpoint_000050.pt", completed)
        write_json(arm_dir / "progress.json", {"arm": arm, "completed_epochs": completed, "latest": history[-1]})
        print(f"[seed={seed} {arm}] epoch=50 pde_mse={history[-1]['unweighted_pde_mse']:.6g}", flush=True)

        checkpoints = sorted({min(int(m), epochs) for m in milestones if int(m) > completed} | {epochs})
        for milestone in checkpoints:
            delta = milestone - completed
            if delta <= 0:
                continue
            fit_chunk(env, delta, base_lr)
            completed = milestone
            row = evaluate_matched(env, completed, time.time() - started)
            history.append(row)
            save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            write_json(arm_dir / "progress.json", {"arm": arm, "completed_epochs": completed, "latest": row})
            print(
                f"[seed={seed} {arm}] epoch={completed} pde_mse={row['unweighted_pde_mse']:.6g} "
                f"V_rmse_ident={row['potential_rmse_identifiable']:.6g} "
                f"elapsed={row['elapsed_sec'] / 3600:.2f}h",
                flush=True,
            )

        result.update(
            {
                "status": "ok",
                "elapsed_sec": time.time() - started,
                "history": history,
                "final": history[-1],
            }
        )
    except Exception as exc:
        result.update({"error": repr(exc), "traceback": traceback.format_exc(), "elapsed_sec": time.time() - started})
        print(f"[seed={seed} {arm}] FAILED: {exc!r}", flush=True)
    write_json(arm_dir / "summary.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arms", nargs="+", choices=("single_matched", "dual_context"), default=("single_matched", "dual_context"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 19, 23))
    parser.add_argument("--epochs", type=int, default=100_000)
    parser.add_argument("--milestones", nargs="+", type=int, default=(25_000, 50_000, 75_000, 100_000))
    parser.add_argument("--base-lr", type=float, default=1e-4)
    parser.add_argument("--b0-width", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.epochs < 51:
        raise ValueError("--epochs must include at least one optimizer epoch after warmup")
    if not RL_PINN_ROOT.joinpath("Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {RL_PINN_ROOT}")
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    # The standardized K=2 candidate has 8,119 trainable parameters. Find the
    # closest single-hotspot width instead of relying on a hand estimate.
    candidate_count = count_parameters(
        StandardizedDualHotspotEnv(seed=args.seeds[0], cinns_path=str(RL_PINN_ROOT), device=device)
    )
    width, matched_count = matched_width(candidate_count, args.b0_width)
    candidate_summary = {
        "total": candidate_count,
        "six_field_nets": 6,
        "hidden_width": 16,
        "context_dim": 8,
        "hotspots_per_neuron": 2,
    }
    baseline_summary = {"total": matched_count, "six_field_nets": 6, "hidden_width": width}
    config = {
        "project": "MTP/LPINNs",
        "benchmark": "RL-PINN holographic Einstein-Klein-Gordon inverse system",
        "equations": "seven coupled first-order residual channels in u",
        "arms": list(args.arms),
        "seeds": list(args.seeds),
        "epochs_per_arm": args.epochs,
        "warmup_epochs": 50,
        "milestones": list(args.milestones),
        "device": str(device),
        "base_learning_rate": args.base_lr,
        "learning_rate_schedule": "fixed within each optimizer group; independent of total epochs",
        "candidate_context_scaling": "population z-score over the 41 training-state pairs",
        "candidate_context_optimizer": "Adam; context/readouts at 1x base LR; weight_decay=0; geometry at 0.1x",
        "candidate_loss": "unchanged seven unweighted EKG residual channels plus unchanged exponentially decayed A/Sigma/Phi auxiliary loss and hard transforms",
        "candidate_architecture": "K=2 Gaussian soft-union hotspots over u; bump+ramp local patches; separate per-field context MLP; raw [u,Sigma,Va] remains in fc_in; global VPhi remains unconditioned",
        "parameter_counts": {"candidate": candidate_summary, "matched_single_hotspot": baseline_summary},
        "parameter_match_relative_difference": abs(candidate_count - matched_count) / candidate_count,
        "unmatched_published_reference": 3175,
        "source": str(Path(__file__).resolve()),
        "rl_pinn_checkout": str(RL_PINN_ROOT),
    }
    write_json(output_root / "config.json", config)
    print(json.dumps(config["parameter_counts"], indent=2), flush=True)
    print("Candidate optimizer: Adam; dense/context=1e-4, geometry=1e-5; weight decay=0", flush=True)

    results = []
    for seed in args.seeds:
        for arm in args.arms:
            result = run_arm(
                arm,
                seed=seed,
                b0_width=width,
                epochs=args.epochs,
                milestones=args.milestones,
                device=device,
                output_root=output_root,
                base_lr=args.base_lr,
            )
            results.append(result)
            write_json(output_root / "summary.json", {"config": config, "results": results})
    failed = [row for row in results if row["status"] != "ok"]
    write_json(
        output_root / "summary.json",
        {"config": config, "status": "failed" if failed else "ok", "results": results},
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
