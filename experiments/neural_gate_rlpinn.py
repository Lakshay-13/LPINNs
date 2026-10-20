#!/usr/bin/env python3
"""Train a one-layer input-conditioned sigmoid gate on the original RL-PINN."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import minimal_k2_gaussian_rlpinn as base


HERE = Path(__file__).resolve()
DEFAULT_OUT = HERE.parents[1] / "repro_runs" / "neural_sigmoid_gate_rlpinn_20261005"
DEFAULT_OUT_BOTH = HERE.parents[1] / "repro_runs" / "neural_sigmoid_gate_both_rlpinn_20261005"
GATE_BIAS_INIT = 2.0
RATE_PROBE_SECONDS = 3.0
NONLINEAR_GATE_CONTEXT_WIDTH = 32
NONLINEAR_GATE_OUTPUT_INIT_STD = 0.01


class InputConditionedGateMLP(base.LocalizedMLP):
    """Original field MLP with one input-to-neuron sigmoid gate head."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        input_width = self.fc_in.in_features
        hidden_width = self.fc_in.out_features
        del self.mu
        del self.sigma
        self.gate_weight = nn.Parameter(torch.zeros(hidden_width, input_width))
        self.gate_bias = nn.Parameter(torch.full((hidden_width,), GATE_BIAS_INIT))

    def reset_localization_parameters(self) -> None:
        with torch.no_grad():
            self.gate_weight.zero_()
            self.gate_bias.fill_(GATE_BIAS_INIT)

    def gate_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(F.linear(x.float(), self.gate_weight, self.gate_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        hidden = self.actv(self.fc_in(x))
        hidden = hidden * self.gate_probabilities(x)
        for layer in self.hidden_layers:
            hidden = self.actv(layer(hidden))
        return self.fc_out(hidden).float()


class InputConditionedGateVPhi(nn.Module):
    """Add a learned phi-to-neuron sigmoid gate to the first V hidden layer."""

    def __init__(self, original: nn.Module):
        super().__init__()
        # Reuse the already-constructed dense layers so their initialization is
        # identical to the ungated VPhi in the matched field-only experiment.
        self.fc1 = original.fc1
        self.fc2 = original.fc2
        self.fc3 = original.fc3
        self.fc4 = original.fc4
        self.fc5 = original.fc5
        input_width = self.fc1.in_features
        hidden_width = self.fc1.out_features
        self.gate_weight = nn.Parameter(torch.zeros(hidden_width, input_width))
        self.gate_bias = nn.Parameter(torch.full((hidden_width,), GATE_BIAS_INIT))

    def gate_probabilities(self, phi: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(F.linear(phi.float(), self.gate_weight, self.gate_bias))

    def reset_localization_parameters(self) -> None:
        with torch.no_grad():
            self.gate_weight.zero_()
            self.gate_bias.fill_(GATE_BIAS_INIT)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        phi = phi.float()
        hidden = F.silu(self.fc1(phi))
        hidden = hidden * self.gate_probabilities(phi)
        hidden = F.silu(self.fc2(hidden))
        hidden = F.silu(self.fc3(hidden))
        hidden = F.silu(self.fc4(hidden))
        return self.fc5(hidden).float()


class NonlinearGateHead(nn.Module):
    """Dense(context) -> tanh -> dense(neurons) -> sigmoid gate head."""

    def __init__(self, input_width: int, output_width: int, context_width: int = NONLINEAR_GATE_CONTEXT_WIDTH):
        super().__init__()
        self.context_weight = nn.Parameter(torch.empty(context_width, input_width))
        self.context_bias = nn.Parameter(torch.empty(context_width))
        self.output_weight = nn.Parameter(torch.empty(output_width, context_width))
        self.output_bias = nn.Parameter(torch.empty(output_width))

    def reset_parameters(self) -> None:
        # The standard PINN layers are reset first by TorchHoloEnv.reset(); keep
        # these gate parameters outside nn.Linear so their initialization does
        # not shift the matched backbone initialization of later networks.
        with torch.no_grad():
            nn.init.xavier_uniform_(self.context_weight)
            nn.init.zeros_(self.context_bias)
            nn.init.normal_(self.output_weight, mean=0.0, std=NONLINEAR_GATE_OUTPUT_INIT_STD)
            nn.init.constant_(self.output_bias, GATE_BIAS_INIT)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        context = torch.tanh(F.linear(inputs.float(), self.context_weight, self.context_bias))
        return torch.sigmoid(F.linear(context, self.output_weight, self.output_bias))

    def parameter_snapshot(self) -> dict[str, list[list[float]] | list[float]]:
        return {
            "context_weight": self.context_weight.detach().cpu().numpy().tolist(),
            "context_bias": self.context_bias.detach().cpu().numpy().tolist(),
            "output_weight": self.output_weight.detach().cpu().numpy().tolist(),
            "output_bias": self.output_bias.detach().cpu().numpy().tolist(),
        }


class InputConditionedNonlinearGateMLP(InputConditionedGateMLP):
    """Field MLP with a learned nonlinear point-to-neuron gate head."""

    def __init__(self, *, context_width: int = NONLINEAR_GATE_CONTEXT_WIDTH, **kwargs: Any):
        super().__init__(**kwargs)
        input_width = self.fc_in.in_features
        hidden_width = self.fc_in.out_features
        del self.gate_weight
        del self.gate_bias
        self.gate_head = NonlinearGateHead(input_width, hidden_width, context_width)

    def reset_localization_parameters(self) -> None:
        self.gate_head.reset_parameters()

    def gate_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate_head(x)

    def gate_parameter_snapshot(self) -> dict[str, list[list[float]] | list[float]]:
        return self.gate_head.parameter_snapshot()


class InputConditionedNonlinearGateVPhi(nn.Module):
    """Potential network with the same nonlinear point-to-neuron gate head."""

    def __init__(self, original: nn.Module, *, context_width: int = NONLINEAR_GATE_CONTEXT_WIDTH):
        super().__init__()
        self.fc1 = original.fc1
        self.fc2 = original.fc2
        self.fc3 = original.fc3
        self.fc4 = original.fc4
        self.fc5 = original.fc5
        self.gate_head = NonlinearGateHead(self.fc1.in_features, self.fc1.out_features, context_width)

    def gate_probabilities(self, phi: torch.Tensor) -> torch.Tensor:
        return self.gate_head(phi)

    def reset_localization_parameters(self) -> None:
        self.gate_head.reset_parameters()

    def gate_parameter_snapshot(self) -> dict[str, list[list[float]] | list[float]]:
        return self.gate_head.parameter_snapshot()

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        phi = phi.float()
        hidden = F.silu(self.fc1(phi))
        hidden = hidden * self.gate_probabilities(phi)
        hidden = F.silu(self.fc2(hidden))
        hidden = F.silu(self.fc3(hidden))
        hidden = F.silu(self.fc4(hidden))
        return self.fc5(hidden).float()


class NeuralGateEnv(base.TorchHoloEnv):
    """RL-PINN equations with learned sigmoid gates on fields and optionally V."""

    field_gate_type = InputConditionedGateMLP
    potential_gate_type = InputConditionedGateVPhi
    gate_architecture = "affine input -> sigmoid"

    def __init__(self, *, cinns_path: str, device: torch.device, gate_potential: bool = False):
        self.gate_potential = bool(gate_potential)
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            localization_target="pinn",
            localization_kernel="gaussian",
        )

    def _make_field_gate(self, **kwargs: Any) -> nn.Module:
        return self.field_gate_type(**kwargs)

    def _make_potential_gate(self, original: nn.Module) -> nn.Module:
        return self.potential_gate_type(original)

    def _setup_pde(self) -> None:
        # Keep the original model construction and dense-layer initialization;
        # replace each selected network's first-layer localization gate.
        base.TorchHoloEnv._setup_pde(self)
        original_nets = self.nets
        if self.gate_potential:
            self.V = self._make_potential_gate(self.V).to(self.device).float()
        rng_state = torch.random.get_rng_state()
        gated_nets = []
        for original in original_nets:
            net = self._make_field_gate(
                n_input_units=3,
                hidden_units=(base.WIDTH, base.WIDTH),
                n_output_units=1,
                actv=nn.Softplus,
                coord_index=0,
                coord_min=0.0,
                coord_max=1.0,
                kernel="gaussian",
                initial_sigma=base.INITIAL_SIGMA,
                sigma_min=base.SIGMA_MIN,
                sigma_max=base.SIGMA_MAX,
            ).to(self.device).float()
            net.fc_in.load_state_dict(original.fc_in.state_dict())
            net.hidden_layers.load_state_dict(original.hidden_layers.state_dict())
            net.fc_out.load_state_dict(original.fc_out.state_dict())
            gated_nets.append(net)
        torch.random.set_rng_state(rng_state)
        self.nets = gated_nets
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=base.BASE_LR, foreach=False)
        base.build_solver(self)

    def timed_rate_probe(self, seconds: float) -> tuple[int, float, float]:
        """Measure actual optimizer epochs/s for a short uninterrupted window."""
        started = time.perf_counter()
        completed = 0

        def track_and_stop(solver: Any) -> None:
            nonlocal completed
            self._track_full_best_state(solver)
            completed += 1
            if time.perf_counter() - started >= seconds:
                solver._stop_training = True

        self.solver.fit(max_epochs=100_000, callbacks=[track_and_stop], tqdm_file=None)
        elapsed = time.perf_counter() - started
        return completed, completed / max(elapsed, 1e-9), elapsed


class NonlinearNeuralGateEnv(NeuralGateEnv):
    """RL-PINN with Dense(32)-tanh-Dense-sigmoid gates on fields and V."""

    field_gate_type = InputConditionedNonlinearGateMLP
    potential_gate_type = InputConditionedNonlinearGateVPhi
    gate_architecture = "dense(input,32) -> tanh -> dense(32,16) -> sigmoid"

    def __init__(
        self,
        *,
        cinns_path: str,
        device: torch.device,
        gate_potential: bool = True,
        context_width: int = NONLINEAR_GATE_CONTEXT_WIDTH,
    ):
        self.context_width = int(context_width)
        if self.context_width < 1:
            raise ValueError("context_width must be positive")
        super().__init__(cinns_path=cinns_path, device=device, gate_potential=gate_potential)

    def _make_field_gate(self, **kwargs: Any) -> nn.Module:
        return self.field_gate_type(context_width=self.context_width, **kwargs)

    def _make_potential_gate(self, original: nn.Module) -> nn.Module:
        return self.potential_gate_type(original, context_width=self.context_width)


def evaluate(env: NeuralGateEnv, epoch: int, started: float) -> dict[str, Any]:
    current_legacy = float(env._compute_unweighted_loss(best=False))
    best_legacy = float(env._compute_unweighted_loss(best=True))
    phi, current_potential, theory = env.get_potential_curve(best=False)
    _, best_potential, _ = env.get_potential_curve(best=True)
    current_potential_rmse = float(np.sqrt(np.mean((current_potential - theory) ** 2)))
    best_potential_rmse = float(np.sqrt(np.mean((best_potential - theory) ** 2)))

    # Save a reproducible view of each gate on u at median physical parameters.
    u = torch.linspace(0.0, 1.0, 51, device=env.device)
    sigma = torch.full_like(u, float(torch.median(env.Sigma_uh_all).item()))
    va = torch.full_like(u, float(torch.median(env.Va_uh_all).item()))
    gate_inputs = torch.stack((u, sigma, va), dim=1)
    with torch.no_grad():
        profiles = [net.gate_probabilities(gate_inputs).T.cpu().numpy().tolist() for net in env.nets]
    gate_parameters = [
        net.gate_parameter_snapshot()
        if hasattr(net, "gate_parameter_snapshot")
        else {
            "gate_weight": net.gate_weight.detach().cpu().numpy().tolist(),
            "gate_bias": net.gate_bias.detach().cpu().numpy().tolist(),
        }
        for net in env.nets
    ]
    row = {
        "optimizer_epoch": int(epoch),
        "elapsed_sec": float(time.time() - started),
        "gate_architecture": getattr(env, "gate_architecture", "affine input -> sigmoid"),
        "legacy_validation_current_unweighted_mse": current_legacy,
        "legacy_validation_best_unweighted_mse": best_legacy,
        "potential_current_rmse_100pt_0_to_1p8": current_potential_rmse,
        "potential_best_rmse_100pt_0_to_1p8": best_potential_rmse,
        "potential_grid": np.asarray(phi).tolist(),
        "gate_profiles_by_field_neuron_at_median_parameters": profiles,
        "gate_parameters_by_field_network": gate_parameters,
    }
    if hasattr(env.V, "gate_probabilities"):
        phi_context = torch.linspace(0.0, 1.8, 51, device=env.device).reshape(-1, 1)
        with torch.no_grad():
            row["gate_profiles_by_potential_neuron_at_phi"] = (
                env.V.gate_probabilities(phi_context).T.cpu().numpy().tolist()
            )
        row["gate_parameters_by_potential_network"] = (
            env.V.gate_parameter_snapshot()
            if hasattr(env.V, "gate_parameter_snapshot")
            else {
                "gate_weight": env.V.gate_weight.detach().cpu().numpy().tolist(),
                "gate_bias": env.V.gate_bias.detach().cpu().numpy().tolist(),
            }
        )
    return row


def _save_seed_summary(
    arm_dir: Path,
    *,
    seed: int,
    status: str,
    end_epoch: int,
    history: list[dict[str, Any]],
    rate_probe: dict[str, Any] | None,
    gate_potential: bool = False,
) -> None:
    base.write_json(arm_dir / "summary.json", {
        "seed": seed,
        "gate_mode": (
            "one_layer_sigmoid_input_gate_on_fields_and_potential"
            if gate_potential else "one_layer_sigmoid_input_gate"
        ),
        "device": "cpu",
        "status": status,
        "completed_through_epoch": int(history[-1]["optimizer_epoch"]) if history else 0,
        "requested_stage_end_epoch": int(end_epoch),
        "rate_probe": rate_probe,
        "trainable_parameters": None,
        "history": history,
    })


def milestones_through(end_epoch: int) -> tuple[int, ...]:
    return tuple(range(10_000, int(end_epoch) + 1, 10_000))


def run_seed(seed: int, output_root: Path, end_epoch: int, gate_potential: bool = False) -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    base.seed_everything(seed)
    device = torch.device("cpu")
    arm_dir = output_root / f"seed_{seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = NeuralGateEnv(cinns_path=str(base.RL_PINN_ROOT), device=device, gate_potential=gate_potential)
    history: list[dict[str, Any]] = []
    rate_probe: dict[str, Any] | None = None

    existing = sorted(arm_dir.glob("checkpoint_*.pt"))
    if existing:
        completed = base.load_checkpoint(env, existing[-1])
        summary_path = arm_dir / "summary.json"
        if summary_path.is_file():
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            history = saved.get("history", [])
            rate_probe = saved.get("rate_probe")
            prior_elapsed = max((float(row.get("elapsed_sec", 0.0)) for row in history), default=0.0)
            started = time.time() - prior_elapsed
        if not any(row.get("optimizer_epoch") == completed for row in history):
            history.append(evaluate(env, completed, started))
        print(f"[seed={seed}] resumed from epoch={completed}", flush=True)
    else:
        env.reset()
        completed = base.WARMUP_EPOCHS
        warmup = evaluate(env, completed, started)
        history.append(warmup)
        base.save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
        _save_seed_summary(
            arm_dir, seed=seed, status="running", end_epoch=end_epoch,
            history=history, rate_probe=None, gate_potential=gate_potential,
        )
        print(f"[seed={seed}] epoch={completed} warmup_mse={warmup['legacy_validation_current_unweighted_mse']:.6g}", flush=True)

        probe_start_epoch = completed
        probe_epochs, probe_rate, probe_elapsed = env.timed_rate_probe(RATE_PROBE_SECONDS)
        completed += probe_epochs
        rate_probe = {
            "requested_seconds": RATE_PROBE_SECONDS,
            "measured_seconds": probe_elapsed,
            "start_epoch": probe_start_epoch,
            "probe_epochs": probe_epochs,
            "end_epoch": completed,
            "epochs_per_second": probe_rate,
            "updates_per_second": probe_rate,
        }
        row = evaluate(env, completed, started)
        history.append(row)
        base.save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
        base.write_json(arm_dir / "rate_probe.json", rate_probe)
        base.write_json(arm_dir / "progress.json", {
            "completed_epochs": completed,
            "rate_probe": rate_probe,
            "latest": row,
        })
        _save_seed_summary(
            arm_dir, seed=seed, status="running", end_epoch=end_epoch,
            history=history, rate_probe=rate_probe, gate_potential=gate_potential,
        )
        print(
            f"[seed={seed}] 3s_rate_probe={probe_rate:.2f} epochs/s ({probe_epochs} epochs in {rate_probe['measured_seconds']:.2f}s)",
            flush=True,
        )

    try:
        for milestone in milestones_through(end_epoch):
            if milestone <= completed or milestone > end_epoch:
                continue
            for group in env.optimizer.param_groups:
                group["lr"] = base.BASE_LR
            env._fit_with_full_best_tracking(max_epochs=milestone - completed)
            completed = milestone
            row = evaluate(env, completed, started)
            history.append(row)
            base.save_checkpoint(env, arm_dir / f"checkpoint_{completed:06d}.pt", completed)
            phase_complete = completed >= end_epoch
            seed_status = "ok" if phase_complete and end_epoch >= base.TOTAL_EPOCHS else "phase_complete" if phase_complete else "running"
            _save_seed_summary(
                arm_dir, seed=seed, status=seed_status, end_epoch=end_epoch,
                history=history, rate_probe=rate_probe, gate_potential=gate_potential,
            )
            base.write_json(arm_dir / "progress.json", {
                "completed_epochs": completed,
                "latest": row,
                "rate_probe": rate_probe,
            })
            print(
                f"[seed={seed}] epoch={completed} legacy_mse={row['legacy_validation_current_unweighted_mse']:.6g} "
                f"best={row['legacy_validation_best_unweighted_mse']:.6g} "
                f"V_RMSE={row['potential_current_rmse_100pt_0_to_1p8']:.6g}",
                flush=True,
            )
        result = {
            "seed": seed,
            "gate_mode": (
                "one_layer_sigmoid_input_gate_on_fields_and_potential"
                if gate_potential else "one_layer_sigmoid_input_gate"
            ),
            "status": "phase_complete" if end_epoch < base.TOTAL_EPOCHS else "ok",
            "completed_through_epoch": completed,
            "requested_stage_end_epoch": end_epoch,
            "device": str(device),
            "trainable_parameters": base.count_parameters(env),
            "rate_probe": rate_probe,
            "history": history,
        }
        summary_payload = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
        summary_payload["trainable_parameters"] = result["trainable_parameters"]
        base.write_json(arm_dir / "summary.json", summary_payload)
        (arm_dir / "progress.json").unlink(missing_ok=True)
        (arm_dir / "failure.json").unlink(missing_ok=True)
        return result
    except Exception as exc:
        base.write_json(arm_dir / "failure.json", {
            "seed": seed,
            "status": "failed",
            "completed_epochs": completed,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "elapsed_sec": time.time() - started,
        })
        raise


def run_seed_with_retry(seed: int, output_root: Path, end_epoch: int, gate_potential: bool = False) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return run_seed(seed, output_root, end_epoch, gate_potential=gate_potential)
        except Exception as exc:
            last_error = exc
            print(f"[seed={seed}] attempt={attempt}/3 failed: {exc!r}", flush=True)
            if attempt < 3:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def build_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    for epoch in (50_000, 100_000, 300_000):
        baseline_rows = base._read_baseline_rows(epoch)
        single_rows = base._read_single_localization_rows(epoch)
        local_by_seed = {}
        for result in results:
            row = next((item for item in result["history"] if item["optimizer_epoch"] == epoch), None)
            if row is not None:
                local_by_seed[int(result["seed"])] = row
        single_by_seed = {int(row["seed"]): row for row in single_rows}
        local_mse = [float(row["legacy_validation_current_unweighted_mse"]) for row in local_by_seed.values()]
        local_best = [float(row["legacy_validation_best_unweighted_mse"]) for row in local_by_seed.values()]
        paired = []
        for seed, row in sorted(local_by_seed.items()):
            single = single_by_seed.get(seed)
            local_value = float(row["legacy_validation_current_unweighted_mse"])
            paired.append({
                "seed": seed,
                "neural_gate_current_unweighted_mse": local_value,
                "neural_gate_best_unweighted_mse": float(row["legacy_validation_best_unweighted_mse"]),
                "single_gaussian_same_seed_current_mse": float(single["current_unweighted"]) if single else None,
                "neural_gate_over_single_gaussian_current_ratio": (
                    local_value / max(float(single["current_unweighted"]), 1e-15) if single else None
                ),
            })
        baseline_stats = base._reference_stats(baseline_rows) if baseline_rows else None
        stages[str(epoch)] = {
            "neural_gate_n": len(local_mse),
            "neural_gate_current_mse_median": statistics.median(local_mse) if local_mse else None,
            "neural_gate_best_mse_median": statistics.median(local_best) if local_best else None,
            "neural_gate_over_baseline_median_ratio": (
                statistics.median(local_mse) / max(baseline_stats["current_unweighted_mse_median"], 1e-15)
                if local_mse and baseline_stats else None
            ),
            "baseline_no_localization": baseline_stats,
            "single_pinn_gaussian": base._reference_stats(single_rows) if single_rows else None,
            "paired_neural_gate_vs_single_gaussian": paired,
        }
    return {
        "project": "MTP/LPINNs",
        "comparison_metric": "TorchHoloEnv._compute_unweighted_loss on the historical 16-u by 41-state validation grid",
        "potential_metric": "RMSE against V_or on the historical 100-point [0, 1.8] grid",
        "historical_results_read_only": True,
        "historical_sources": [str(base.BASELINE_SUMMARY), str(base.LOCALISATION_SUMMARY)],
        "stages": stages,
    }


def build_both_gaussian_comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the new both-network sigmoid gate with archived both-Gaussian runs."""
    historical_root = base.RL_PINN_ROOT / "logs/results/localisation/long/runs"
    suffixes = {100_000: "100k", 500_000: "500k", 1_000_000: "1000k"}
    seed_results = {int(result["seed"]): result for result in results}
    stages: dict[str, Any] = {}
    for epoch, suffix in suffixes.items():
        gaussian_by_seed = {}
        for seed in sorted(seed_results):
            path = historical_root / f"both_gaussian_{suffix}_rep_{seed}" / "summary.json"
            if not path.is_file():
                continue
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("target") != "both" or saved.get("kernel") != "gaussian" or int(saved.get("epochs", -1)) != epoch:
                raise ValueError(f"Unexpected archived comparator metadata in {path}")
            prediction = np.asarray(saved["potential"]["current"], dtype=np.float64)
            theory = np.asarray(saved["potential"]["theory"], dtype=np.float64)
            gaussian_by_seed[seed] = {
                "current_unweighted_mse": float(saved["current_unweighted"]),
                "potential_rmse": float(np.sqrt(np.mean((prediction - theory) ** 2))),
            }
        per_seed = []
        for seed, result in sorted(seed_results.items()):
            gate_row = next((row for row in result["history"] if int(row["optimizer_epoch"]) == epoch), None)
            gaussian_row = gaussian_by_seed.get(seed)
            if gate_row is None:
                continue
            item = {
                "seed": seed,
                "sigmoid_both_current_unweighted_mse": float(gate_row["legacy_validation_current_unweighted_mse"]),
                "sigmoid_both_potential_rmse": float(gate_row["potential_current_rmse_100pt_0_to_1p8"]),
                "both_gaussian_current_unweighted_mse": gaussian_row["current_unweighted_mse"] if gaussian_row else None,
                "both_gaussian_potential_rmse": gaussian_row["potential_rmse"] if gaussian_row else None,
            }
            per_seed.append(item)
        gate_rmse = [row["sigmoid_both_potential_rmse"] for row in per_seed]
        gauss_rmse = [row["both_gaussian_potential_rmse"] for row in per_seed if row["both_gaussian_potential_rmse"] is not None]
        gate_mse = [row["sigmoid_both_current_unweighted_mse"] for row in per_seed]
        gauss_mse = [row["both_gaussian_current_unweighted_mse"] for row in per_seed if row["both_gaussian_current_unweighted_mse"] is not None]
        stages[str(epoch)] = {
            "n_sigmoid_gate": len(gate_rmse),
            "n_both_gaussian": len(gauss_rmse),
            "sigmoid_gate_potential_rmse_mean": statistics.mean(gate_rmse) if gate_rmse else None,
            "sigmoid_gate_potential_rmse_sample_sd": statistics.stdev(gate_rmse) if len(gate_rmse) > 1 else None,
            "both_gaussian_potential_rmse_mean": statistics.mean(gauss_rmse) if gauss_rmse else None,
            "both_gaussian_potential_rmse_sample_sd": statistics.stdev(gauss_rmse) if len(gauss_rmse) > 1 else None,
            "sigmoid_gate_current_unweighted_mse_mean": statistics.mean(gate_mse) if gate_mse else None,
            "both_gaussian_current_unweighted_mse_mean": statistics.mean(gauss_mse) if gauss_mse else None,
            "per_seed": per_seed,
        }
    return {
        "comparison": "input-conditioned sigmoid gates on both PINN fields and V versus archived single-Gaussian gates on both targets",
        "metric_note": "potential RMSE is measured against V_or on the same 100-point [0, 1.8] grid; historical files were read-only",
        "historical_target": "both",
        "historical_kernel": "gaussian",
        "stages": stages,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--end-epoch", type=int, default=100_000)
    parser.add_argument("--gate-potential", action="store_true", help="apply a learned sigmoid gate to V's first hidden layer too")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = (args.output_root or (DEFAULT_OUT_BOTH if args.gate_potential else DEFAULT_OUT)).resolve()
    if args.end_epoch < 10_000 or args.end_epoch % 10_000:
        raise ValueError("--end-epoch must be a positive multiple of 10000")
    output_exists = output_root.exists() and any(output_root.iterdir())
    if output_exists and not args.resume:
        raise FileExistsError(f"refusing to overwrite non-empty output directory without --resume: {output_root}")
    if args.resume and not output_exists:
        raise FileNotFoundError(f"cannot resume missing or empty output directory: {output_root}")
    if not (base.RL_PINN_ROOT / "Data/Curve_sofT_case3of5.csv").is_file():
        raise FileNotFoundError(f"RL-PINN data not found under {base.RL_PINN_ROOT}")
    if not base.BASELINE_SUMMARY.is_file() or not base.LOCALISATION_SUMMARY.is_file():
        raise FileNotFoundError("historical baseline or localization summary is missing")
    output_root.mkdir(parents=True, exist_ok=True)
    planned_total_epochs = max(base.TOTAL_EPOCHS, args.end_epoch)
    config = {
        "project": "MTP/LPINNs",
        "experiment": (
            "one-layer input-conditioned sigmoid gates on the six PINN field MLPs and global potential network V"
            if args.gate_potential else "one-layer input-conditioned sigmoid gate on the original RL-PINN system"
        ),
        "gate_architecture": (
            "per field MLP, affine 3-to-16 sigmoid head, plus a global V affine 1-to-16 sigmoid head"
            if args.gate_potential else "per field MLP, one affine 3-to-16 map followed by sigmoid; gate matrix has shape [input_points, 16]"
        ),
        "gate_application": (
            "multiply sigmoid probabilities into the first hidden activations of each PINN field MLP and V; raw inputs and later layers remain unchanged"
            if args.gate_potential else "elementwise multiply the probability vector into first-hidden-layer activations; raw PINN inputs and global V remain unchanged"
        ),
        "gate_initialization": {"weight": 0.0, "bias": GATE_BIAS_INIT, "initial_probability": float(torch.sigmoid(torch.tensor(GATE_BIAS_INIT)).item())},
        "gate_training": "end-to-end through the original PDE and boundary-condition losses; no extra gate loss; gates remain trainable throughout",
        "gate_potential": bool(args.gate_potential),
        "localization_centers_or_widths": "none; gates are learned directly from the three PINN inputs",
        "device": "cpu",
        "threads_per_worker": 1,
        "seeds": list(args.seeds),
        "workers": int(args.workers),
        "rate_probe_seconds_per_seed": RATE_PROBE_SECONDS,
        "warmup_epochs": base.WARMUP_EPOCHS,
        "planned_total_epochs": planned_total_epochs,
        "initial_stage_end_epoch": args.end_epoch if not args.resume else None,
        "milestones": list(milestones_through(planned_total_epochs)),
        "optimizer": "Adam, lr=1e-4, betas=(0.9,0.999), matching TorchHoloEnv",
        "baseline_reference": str(base.BASELINE_SUMMARY),
        "single_localization_reference": str(base.LOCALISATION_SUMMARY),
        "reference_files_are_read_only": True,
        "source": str(HERE),
        "rl_pinn_checkout": str(base.RL_PINN_ROOT),
    }
    config_path = output_root / "config.json"
    if args.resume:
        old = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("project", "experiment", "seeds", "source", "planned_total_epochs", "gate_potential"):
            old_value = old.get(key, False if key == "gate_potential" else None)
            if old_value != config.get(key):
                raise ValueError(f"resume configuration mismatch for {key}")
        config = old
    else:
        base.write_json(config_path, config)

    base.write_json(output_root / "run_state.json", {
        "status": "running",
        "stage_end_epoch": args.end_epoch,
        "resume": bool(args.resume),
        "seeds": list(args.seeds),
    })
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {
            executor.submit(run_seed_with_retry, seed, output_root, args.end_epoch, args.gate_potential): seed
            for seed in args.seeds
        }
        for future in as_completed(futures):
            seed = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"seed": seed, "error": repr(exc)})
    results.sort(key=lambda row: int(row["seed"]))
    comparisons = build_both_gaussian_comparison(results) if args.gate_potential and results else None
    status = "failed" if failures else (
        "phase_complete" if len(results) == len(args.seeds) and args.end_epoch < planned_total_epochs
        else "ok" if len(results) == len(args.seeds) else "partial"
    )
    if not args.gate_potential:
        comparisons = build_comparison(results) if results else {}
    payload = {
        "config": config,
        "status": status,
        "completed_through_epoch": min((int(row.get("completed_through_epoch", 0)) for row in results), default=0),
        "requested_stage_end_epoch": args.end_epoch,
        "results": results,
        "failures": failures,
        "stage_comparisons": comparisons,
    }
    base.write_json(output_root / "summary.json", payload)
    base.write_json(output_root / "comparison.json", comparisons)
    base.write_json(output_root / "run_state.json", {
        "status": status,
        "stage_end_epoch": args.end_epoch,
        "resume": bool(args.resume),
        "seeds": list(args.seeds),
        "failed_seeds": failures,
    })
    print(json.dumps({"status": status, "completed_through_epoch": payload["completed_through_epoch"]}, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
