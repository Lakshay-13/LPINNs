#!/usr/bin/env python3
"""Three follow-up localization ideas with matched controls and ablations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import minimal_k2_gaussian_rlpinn as gaussian
import neural_gate_rlpinn as neural_gate
import sparse_nonlinear_gate_rlpinn as sparse_gate


OVERLAP_K2 = "overlap_allowed_k2_both"
INVERSE_FLANKS = "inverse_gaussian_flanks_both"
ENVELOPE_CONTROL = "gaussian_envelope_only_both"
FOURIER_ONLY = "nonlinear_fourier_hotspot_both"
PROMINENCE_ONLY = "nonlinear_local_prominence_both"
FOURIER_PROMINENCE = "nonlinear_fourier_local_prominence_both"
METHODS = (OVERLAP_K2, INVERSE_FLANKS, ENVELOPE_CONTROL, FOURIER_ONLY, PROMINENCE_ONLY, FOURIER_PROMINENCE)

FLANK_CENTER_BOUNDS = (0.05, 0.95)
FLANK_INNER_FULL_WIDTH_BOUNDS = (0.01, 0.20)
FLANK_ENVELOPE_FULL_WIDTH_BOUNDS = (0.30, 1.00)
FLANK_INITIAL_INNER_FULL_WIDTH = 0.10
FLANK_INITIAL_ENVELOPE_FULL_WIDTH = 0.80
LOCAL_PROMINENCE_TARGET = 0.12
LOCAL_PROMINENCE_WEIGHT = 2.0
LOCAL_PROMINENCE_RADII = (2, 4, 8)
FOURIER_HARMONICS = (1, 2)


def _logit_fraction(value: float, low: float, high: float) -> float:
    fraction = min(max((value - low) / (high - low), 1e-6), 1.0 - 1e-6)
    return float(torch.logit(torch.tensor(fraction)))


class EnvelopeGate(nn.Module):
    """Learn one bounded center and an envelope width for each hidden neuron."""

    def __init__(self, neurons: int, coord_max: float, initial_full_width: float = FLANK_INITIAL_ENVELOPE_FULL_WIDTH):
        super().__init__()
        self.neurons = int(neurons)
        self.coord_max = float(coord_max)
        positions = (torch.arange(neurons, dtype=torch.float32) + 0.5) / neurons
        self.center_logits = nn.Parameter(torch.logit(positions))
        lo, hi = FLANK_ENVELOPE_FULL_WIDTH_BOUNDS
        self.width_logits = nn.Parameter(torch.full((neurons,), _logit_fraction(initial_full_width, lo, hi)))

    def reset_parameters(self) -> None:
        with torch.no_grad():
            positions = (torch.arange(self.neurons, device=self.center_logits.device, dtype=self.center_logits.dtype) + 0.5) / self.neurons
            self.center_logits.copy_(torch.logit(positions))
            self.width_logits.fill_(_logit_fraction(FLANK_INITIAL_ENVELOPE_FULL_WIDTH, *FLANK_ENVELOPE_FULL_WIDTH_BOUNDS))

    def centers_fraction(self) -> torch.Tensor:
        low, high = FLANK_CENTER_BOUNDS
        return low + (high - low) * self.center_logits.sigmoid()

    def widths_fraction(self) -> torch.Tensor:
        low, high = FLANK_ENVELOPE_FULL_WIDTH_BOUNDS
        return low + (high - low) * self.width_logits.sigmoid()

    def forward(self, coordinate: torch.Tensor) -> torch.Tensor:
        x = coordinate.float().reshape(-1, 1) / self.coord_max
        center = self.centers_fraction().reshape(1, -1)
        sigma = (self.widths_fraction() / 2.0).reshape(1, -1)
        return torch.exp(-0.5 * ((x - center) / sigma).square())

    def parameter_snapshot(self) -> dict[str, Any]:
        return {
            "center_fraction": self.centers_fraction().detach().cpu().tolist(),
            "envelope_full_width_fraction": self.widths_fraction().detach().cpu().tolist(),
        }


class InverseGaussianFlankGate(EnvelopeGate):
    """A broad Gaussian envelope multiplied by one minus a narrow Gaussian."""

    def __init__(self, neurons: int, coord_max: float):
        super().__init__(neurons, coord_max)
        self.inner_width_logits = nn.Parameter(torch.full(
            (neurons,), _logit_fraction(
                FLANK_INITIAL_INNER_FULL_WIDTH, *FLANK_INNER_FULL_WIDTH_BOUNDS
            ),
        ))

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            self.inner_width_logits.fill_(_logit_fraction(
                FLANK_INITIAL_INNER_FULL_WIDTH, *FLANK_INNER_FULL_WIDTH_BOUNDS
            ))

    def inner_widths_fraction(self) -> torch.Tensor:
        low, high = FLANK_INNER_FULL_WIDTH_BOUNDS
        return low + (high - low) * self.inner_width_logits.sigmoid()

    def forward(self, coordinate: torch.Tensor) -> torch.Tensor:
        x = coordinate.float().reshape(-1, 1) / self.coord_max
        center = self.centers_fraction().reshape(1, -1)
        outer_sigma = (self.widths_fraction() / 2.0).reshape(1, -1)
        inner_width = self.inner_widths_fraction()
        inner_sigma = (inner_width / 2.0).reshape(1, -1)
        distance = x - center
        envelope = torch.exp(-0.5 * (distance / outer_sigma).square())
        notch = 1.0 - torch.exp(-0.5 * (distance / inner_sigma).square())
        alpha = (inner_sigma / outer_sigma).square().squeeze(0).clamp_min(1e-8)
        q = alpha / (1.0 + alpha)
        analytic_max = q.pow(alpha) / (1.0 + alpha)
        return (envelope * notch) / analytic_max.reshape(1, -1).clamp_min(1e-6)

    def parameter_snapshot(self) -> dict[str, Any]:
        snapshot = super().parameter_snapshot()
        centers = self.centers_fraction()
        inner_sigma = self.inner_widths_fraction() / 2.0
        outer_sigma = self.widths_fraction() / 2.0
        alpha = (inner_sigma / outer_sigma).square().clamp_min(1e-8)
        offset = inner_sigma * (2.0 * torch.log1p(1.0 / alpha)).sqrt()
        snapshot.update({
            "inner_full_width_fraction": self.inner_widths_fraction().detach().cpu().tolist(),
            "left_flank_peak_fraction": (centers - offset).detach().cpu().tolist(),
            "right_flank_peak_fraction": (centers + offset).detach().cpu().tolist(),
        })
        return snapshot


class FlankLocalizedMLP(nn.Module):
    def __init__(self, original: nn.Module, gate_type: type[EnvelopeGate], *, coord_max: float):
        super().__init__()
        for name in ("fc_in", "hidden_layers", "fc_out", "actv", "coord_index"):
            setattr(self, name, getattr(original, name))
        self.localization_gate = gate_type(self.fc_in.out_features, coord_max)

    def reset_localization_parameters(self) -> None:
        self.localization_gate.reset_parameters()

    def gate_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        coordinate = x[..., self.coord_index:self.coord_index + 1].float()
        return self.localization_gate(coordinate)

    def gate_parameter_snapshot(self) -> dict[str, Any]:
        return self.localization_gate.parameter_snapshot()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.actv(self.fc_in(x.float())) * self.gate_probabilities(x)
        for layer in self.hidden_layers:
            hidden = self.actv(layer(hidden))
        return self.fc_out(hidden).float()


class FlankLocalizedVPhi(nn.Module):
    def __init__(self, original: nn.Module, gate_type: type[EnvelopeGate], *, coord_max: float):
        super().__init__()
        for name in ("fc_in", "hidden_layers", "fc_out", "actv", "coord_index"):
            setattr(self, name, getattr(original, name))
        self.localization_gate = gate_type(self.fc_in.out_features, coord_max)

    def reset_localization_parameters(self) -> None:
        self.localization_gate.reset_parameters()

    def gate_probabilities(self, phi: torch.Tensor) -> torch.Tensor:
        return self.localization_gate(phi.float())

    def gate_parameter_snapshot(self) -> dict[str, Any]:
        return self.localization_gate.parameter_snapshot()

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        hidden = self.actv(self.fc_in(phi.float())) * self.gate_probabilities(phi)
        for layer in self.hidden_layers:
            hidden = self.actv(layer(hidden))
        return self.fc_out(hidden).float()


class FlankGateEnv(gaussian.TorchHoloEnv):
    def __init__(self, *, cinns_path: str, device: torch.device, inverse: bool):
        self.inverse = bool(inverse)
        self.gate_type = InverseGaussianFlankGate if inverse else EnvelopeGate
        super().__init__(cinns_path=cinns_path, device=device, localization_target="both", localization_kernel="gaussian")

    def _setup_pde(self) -> None:
        gaussian.TorchHoloEnv._setup_pde(self)
        originals, original_v = self.nets, self.V
        rng_state = torch.random.get_rng_state()
        self.nets = [
            FlankLocalizedMLP(net, self.gate_type, coord_max=1.0).to(self.device).float()
            for net in originals
        ]
        self.V = FlankLocalizedVPhi(original_v, self.gate_type, coord_max=1.8).to(self.device).float()
        torch.random.set_rng_state(rng_state)
        params = list(self.V.parameters())
        for net in self.nets:
            params.extend(net.parameters())
        self.optimizer = torch.optim.Adam(params, lr=gaussian.BASE_LR, foreach=False)
        gaussian.build_solver(self)


class FourierGateHead(neural_gate.NonlinearGateHead):
    """Tanh-sigmoid head with learnable first and second coordinate harmonics."""

    def __init__(self, input_width: int, output_width: int, context_width: int, coord_max: float):
        super().__init__(input_width, output_width, context_width)
        self.coord_max = float(coord_max)
        self.fourier_weight = nn.Parameter(torch.zeros(context_width, 2 * len(FOURIER_HARMONICS)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.xavier_uniform_(self.context_weight)
            nn.init.zeros_(self.fourier_weight)
            nn.init.zeros_(self.context_bias)
            nn.init.normal_(self.output_weight, mean=0.0, std=neural_gate.NONLINEAR_GATE_OUTPUT_INIT_STD)
            nn.init.constant_(self.output_bias, neural_gate.GATE_BIAS_INIT)

    def fourier_features(self, inputs: torch.Tensor) -> torch.Tensor:
        normalized = inputs[..., 0] / self.coord_max
        features = []
        for harmonic in FOURIER_HARMONICS:
            phase = 2.0 * math.pi * harmonic * normalized
            features.extend((torch.sin(phase), torch.cos(phase)))
        return torch.stack(features, dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        raw = F.linear(inputs.float(), self.context_weight, self.context_bias)
        periodic = F.linear(self.fourier_features(inputs), self.fourier_weight)
        context = torch.tanh(raw + periodic)
        return torch.sigmoid(F.linear(context, self.output_weight, self.output_bias))

    def parameter_snapshot(self) -> dict[str, Any]:
        result = super().parameter_snapshot()
        result["fourier_weight"] = self.fourier_weight.detach().cpu().numpy().tolist()
        result["fourier_harmonics"] = list(FOURIER_HARMONICS)
        return result


class FourierNonlinearGateMLP(neural_gate.InputConditionedNonlinearGateMLP):
    def __init__(self, *, context_width: int = neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH, **kwargs: Any):
        super().__init__(context_width=context_width, **kwargs)
        self.gate_head = FourierGateHead(
            self.fc_in.in_features, self.fc_in.out_features, context_width, coord_max=1.0,
        )


class FourierNonlinearGateVPhi(neural_gate.InputConditionedNonlinearGateVPhi):
    def __init__(self, original: nn.Module, *, context_width: int = neural_gate.NONLINEAR_GATE_CONTEXT_WIDTH):
        super().__init__(original, context_width=context_width)
        self.gate_head = FourierGateHead(
            self.fc1.in_features, self.fc1.out_features, context_width, coord_max=1.8,
        )


class FourierHotspotEnv(sparse_gate.HotspotSparseNonlinearNeuralGateEnv):
    field_gate_type = FourierNonlinearGateMLP
    potential_gate_type = FourierNonlinearGateVPhi
    gate_architecture = (
        "Dense(P,32) plus zero-initialized sin/cos harmonics 1-2 -> tanh -> Dense(32,16) -> sigmoid"
    )


def _local_prominence(profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    peaks = []
    troughs = []
    for radius in LOCAL_PROMINENCE_RADII:
        center = profile[radius:-radius]
        left = profile[:-2 * radius]
        right = profile[2 * radius:]
        peaks.append(center - torch.maximum(left, right))
        troughs.append(torch.minimum(left, right) - center)
    max_peak = torch.cat(peaks, dim=0).amax(dim=0)
    max_trough = torch.cat(troughs, dim=0).amax(dim=0)
    peak_loss = F.relu(LOCAL_PROMINENCE_TARGET - max_peak).square().mean()
    trough_loss = F.relu(LOCAL_PROMINENCE_TARGET - max_trough).square().mean()
    return peak_loss + trough_loss, torch.stack((max_peak.mean(), max_trough.mean()))


class LocalProminenceSolver(sparse_gate.HotspotShapeSolver):
    def additional_loss(self, residuals: torch.Tensor, funcs: list[torch.Tensor], coords: list[torch.Tensor]):
        loss = super().additional_loss(residuals, funcs, coords)
        terms = []
        diagnostics = []
        for net in self.env.nets:
            for profile_inputs in self.env.prominence_profile_inputs:
                term, detail = _local_prominence(net.gate_probabilities(profile_inputs))
                terms.append(term)
                diagnostics.append(detail)
        term, detail = _local_prominence(self.env.V.gate_probabilities(self.env.v_regularization_probe))
        terms.append(term)
        diagnostics.append(detail)
        local_loss = torch.stack(terms).mean()
        detail = torch.stack(diagnostics).mean(dim=0)
        self.latest_local_prominence_constraint = float(local_loss.detach().cpu())
        self.latest_local_peak_prominence = float(detail[0].detach().cpu())
        self.latest_local_trough_prominence = float(detail[1].detach().cpu())
        return loss + LOCAL_PROMINENCE_WEIGHT * local_loss


class LocalProminenceHotspotEnv(sparse_gate.HotspotSparseNonlinearNeuralGateEnv):
    gate_architecture = (
        "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid; local peak and trough prominence penalties"
    )

    def _setup_pde(self) -> None:
        super()._setup_pde()
        count = min(self.Sigma_uh_all.numel(), self.Va_uh_all.numel())
        sigma = self.Sigma_uh_all[:count]
        va = self.Va_uh_all[:count]
        order = torch.argsort(sigma)
        quantile_indices = torch.tensor(
            [round(0.1 * (count - 1)), round(0.5 * (count - 1)), round(0.9 * (count - 1))],
            device=self.device, dtype=torch.long,
        )
        selected = order[quantile_indices]
        contexts = torch.stack((sigma[selected], va[selected]), dim=1).detach()
        u = torch.linspace(0.0, 1.0, sparse_gate.HOTSPOT_PROFILE_POINTS, device=self.device).reshape(-1, 1)
        self.prominence_contexts = contexts.detach().cpu().numpy().tolist()
        self.prominence_profile_inputs = [
            torch.cat((u, context.reshape(1, 2).expand(u.shape[0], -1)), dim=1).detach()
            for context in contexts
        ]
        self.solver = LocalProminenceSolver(
            ode_system=self.equations,
            conditions=self.conditions,
            t_min=self.delta,
            t_max=1.0,
            yago_data=self.yago_data,
            optim_state=self.optim_state,
            device=self.device,
            train_generator=self.train_generator,
            valid_generator=self.valid_generator,
            optimizer=self.optimizer,
            nets=self.nets,
            n_batches_valid=0,
            eq_param_index=(),
            env=self,
        )


class FourierLocalProminenceEnv(FourierHotspotEnv):
    gate_architecture = (
        "Dense(P,32) plus sin/cos harmonics 1-2 -> tanh -> Dense(32,16) -> sigmoid; "
        "local peak and trough prominence penalties"
    )

    def _setup_pde(self) -> None:
        super()._setup_pde()
        # Reuse the same held-out physical contexts and gate-profile grid as the
        # local-prominence-only arm.
        context_count = min(self.Sigma_uh_all.numel(), self.Va_uh_all.numel())
        order = torch.argsort(self.Sigma_uh_all[:context_count])
        indices = torch.tensor(
            [round(0.1 * (context_count - 1)), round(0.5 * (context_count - 1)), round(0.9 * (context_count - 1))],
            device=self.device, dtype=torch.long,
        )
        selected = order[indices]
        contexts = torch.stack((self.Sigma_uh_all[selected], self.Va_uh_all[selected]), dim=1).detach()
        u = torch.linspace(0.0, 1.0, sparse_gate.HOTSPOT_PROFILE_POINTS, device=self.device).reshape(-1, 1)
        self.prominence_contexts = contexts.detach().cpu().numpy().tolist()
        self.prominence_profile_inputs = [
            torch.cat((u, context.reshape(1, 2).expand(u.shape[0], -1)), dim=1).detach()
            for context in contexts
        ]
        self.solver = LocalProminenceSolver(
            ode_system=self.equations,
            conditions=self.conditions,
            t_min=self.delta,
            t_max=1.0,
            yago_data=self.yago_data,
            optim_state=self.optim_state,
            device=self.device,
            train_generator=self.train_generator,
            valid_generator=self.valid_generator,
            optimizer=self.optimizer,
            nets=self.nets,
            n_batches_valid=0,
            eq_param_index=(),
            env=self,
        )


class OverlapAllowedK2Env(gaussian.BoundedHotspotGaussianEnv):
    def __init__(self, *, cinns_path: str, device: torch.device):
        # Keep the old K=2 initialization exactly (0.60 domain separation),
        # while allowing the learned centers to approach or coincide.
        super().__init__(
            cinns_path=cinns_path,
            device=device,
            hotspot_count=2,
            min_separation_fraction=0.0,
            initial_center_separation_fraction=0.60,
        )


def make_env(method: str) -> Any:
    device = torch.device("cpu")
    root = str(gaussian.RL_PINN_ROOT)
    if method == OVERLAP_K2:
        return OverlapAllowedK2Env(cinns_path=root, device=device)
    if method == INVERSE_FLANKS:
        return FlankGateEnv(cinns_path=root, device=device, inverse=True)
    if method == ENVELOPE_CONTROL:
        return FlankGateEnv(cinns_path=root, device=device, inverse=False)
    if method == FOURIER_ONLY:
        return FourierHotspotEnv(cinns_path=root, device=device, gate_potential=True)
    if method == PROMINENCE_ONLY:
        return LocalProminenceHotspotEnv(cinns_path=root, device=device, gate_potential=True)
    if method == FOURIER_PROMINENCE:
        return FourierLocalProminenceEnv(cinns_path=root, device=device, gate_potential=True)
    raise ValueError(f"unknown localization gate ideas method: {method!r}")


def _add_truncated_potential_rmse(row: dict[str, Any], env: Any) -> None:
    phi, current, theory = env.get_potential_curve(best=False)
    _, best, _ = env.get_potential_curve(best=True)
    mask = np.asarray(phi) <= 1.6
    row["potential_current_rmse_0_to_1p6"] = float(np.sqrt(np.mean((np.asarray(current)[mask] - np.asarray(theory)[mask]) ** 2)))
    row["potential_best_rmse_0_to_1p6"] = float(np.sqrt(np.mean((np.asarray(best)[mask] - np.asarray(theory)[mask]) ** 2)))


def evaluate(method: str, env: Any, epoch: int, started: float) -> dict[str, Any]:
    if method == OVERLAP_K2:
        row = gaussian.evaluate(env, epoch, started)
        row["hotspot_centers_by_potential_neuron"] = env.V.hotspot_centers().detach().cpu().numpy().tolist()
        row["hotspot_widths_by_potential_neuron"] = env.V.hotspot_sigmas().detach().cpu().numpy().tolist()
        row["minimum_center_separation_fraction"] = 0.0
    elif method in {INVERSE_FLANKS, ENVELOPE_CONTROL}:
        row = neural_gate.evaluate(env, epoch, started)
        row["gate_function"] = "E(x) * (1 - G_inner(x)), normalized to unit peak" if method == INVERSE_FLANKS else "learnable Gaussian envelope E(x)"
        row["gate_bounds"] = {
            "center_fraction": list(FLANK_CENTER_BOUNDS),
            "envelope_full_width_fraction": list(FLANK_ENVELOPE_FULL_WIDTH_BOUNDS),
            "inner_full_width_fraction": list(FLANK_INNER_FULL_WIDTH_BOUNDS) if method == INVERSE_FLANKS else None,
        }
    else:
        row = sparse_gate.evaluate_hotspot_shape(env, epoch, started)
        row["fourier_harmonics"] = list(FOURIER_HARMONICS) if method in {FOURIER_ONLY, FOURIER_PROMINENCE} else []
        row["local_prominence_target"] = LOCAL_PROMINENCE_TARGET if method in {PROMINENCE_ONLY, FOURIER_PROMINENCE} else None
        row["local_prominence_weight"] = LOCAL_PROMINENCE_WEIGHT if method in {PROMINENCE_ONLY, FOURIER_PROMINENCE} else None
        if hasattr(env, "prominence_contexts"):
            row["local_prominence_contexts_sigma_va"] = env.prominence_contexts
            row["mean_local_peak_prominence"] = getattr(env.solver, "latest_local_peak_prominence", None)
            row["mean_local_trough_prominence"] = getattr(env.solver, "latest_local_trough_prominence", None)
            row["local_prominence_constraint"] = getattr(env.solver, "latest_local_prominence_constraint", None)
    _add_truncated_potential_rmse(row, env)
    return row
