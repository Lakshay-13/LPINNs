#!/usr/bin/env python3
"""Nonlinear sigmoid localization with per-neuron activity and point coverage bounds."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

import minimal_k2_gaussian_rlpinn as base
import neural_gate_rlpinn as neural_gate


ACTIVITY_BUDGET = 0.25
COVERAGE_FLOOR = 2.0
ACTIVITY_PENALTY_WEIGHT = 100.0
COVERAGE_PENALTY_WEIGHT = 100.0
V_PROBE_COUNT = 101
HOTSPOT_ACTIVITY_BUDGET = 0.5
HOTSPOT_COVERAGE_FLOOR = 5.0
HOTSPOT_PROFILE_POINTS = 65
HOTSPOT_MIN_RISE = 0.50
HOTSPOT_MIN_FALL = 0.50
HOTSPOT_MIN_PEAK = 0.65
HOTSPOT_MAX_TROUGH = 0.20
HOTSPOT_SHAPE_WEIGHT = 10.0
HOTSPOT_SMOOTHNESS_WEIGHT = 0.5


def _constraint_terms(
    gate: torch.Tensor,
    activity_budget: float = ACTIVITY_BUDGET,
    coverage_floor: float = COVERAGE_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Penalize mean per-neuron activity above the budget and point coverage below K."""
    activity = F.relu(gate.mean(dim=0) - activity_budget).square().mean()
    coverage = F.relu(coverage_floor - gate.sum(dim=1)).square().mean()
    return activity, coverage


class SparseConstraintSolver(base.SolverWithAdditionalLoss):
    """Keep the original Yago loss and add differentiable gate-budget penalties."""

    def __init__(self, *args: Any, env: SparseNonlinearNeuralGateEnv, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.env = env

    def additional_loss(self, residuals: torch.Tensor, funcs: list[torch.Tensor], coords: list[torch.Tensor]):
        loss = super().additional_loss(residuals, funcs, coords)
        field_inputs = torch.stack([coord.detach().reshape(-1) for coord in coords[:3]], dim=1).float()
        activity_terms = []
        coverage_terms = []
        for net in self.env.nets:
            activity, coverage = _constraint_terms(net.gate_probabilities(field_inputs))
            activity_terms.append(activity)
            coverage_terms.append(coverage)

        v_gate = self.env.V.gate_probabilities(self.env.v_regularization_probe)
        activity, coverage = _constraint_terms(v_gate)
        activity_terms.append(activity)
        coverage_terms.append(coverage)

        activity_loss = torch.stack(activity_terms).mean()
        coverage_loss = torch.stack(coverage_terms).mean()
        self.latest_activity_constraint = float(activity_loss.detach().cpu())
        self.latest_coverage_constraint = float(coverage_loss.detach().cpu())
        return loss + ACTIVITY_PENALTY_WEIGHT * activity_loss + COVERAGE_PENALTY_WEIGHT * coverage_loss


class SparseNonlinearNeuralGateEnv(neural_gate.NonlinearNeuralGateEnv):
    """Dense-tanh-dense-sigmoid gates constrained to be sparse but collectively covering."""

    gate_architecture = "dense(input,32) -> tanh -> dense(32,16) -> sigmoid; activity <= 0.25, coverage >= 2"

    def _setup_pde(self) -> None:
        super()._setup_pde()
        self.v_regularization_probe = torch.linspace(
            0.0, 1.8, V_PROBE_COUNT, device=self.device, dtype=torch.float32
        ).reshape(-1, 1)
        self.solver = SparseConstraintSolver(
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


def _field_probe_inputs(env: SparseNonlinearNeuralGateEnv) -> torch.Tensor:
    parameter_count = min(env.Sigma_uh_all.numel(), env.Va_uh_all.numel())
    sigma = env.Sigma_uh_all[:parameter_count].to(env.device).reshape(1, -1)
    va = env.Va_uh_all[:parameter_count].to(env.device).reshape(1, -1)
    u = torch.linspace(0.0, 1.0, 101, device=env.device, dtype=torch.float32).reshape(-1, 1)
    u_grid = u.expand(-1, parameter_count)
    sigma_grid = sigma.expand(u.shape[0], -1)
    va_grid = va.expand(u.shape[0], -1)
    return torch.stack((u_grid.reshape(-1), sigma_grid.reshape(-1), va_grid.reshape(-1)), dim=1)


def gate_diagnostics(
    env: SparseNonlinearNeuralGateEnv,
    activity_budget: float = ACTIVITY_BUDGET,
    coverage_floor: float = COVERAGE_FLOOR,
) -> dict[str, Any]:
    field_inputs = _field_probe_inputs(env)
    gates: list[torch.Tensor] = [net.gate_probabilities(field_inputs) for net in env.nets]
    gates.append(env.V.gate_probabilities(env.v_regularization_probe))
    per_gate = []
    activity_values = []
    coverage_masses = []
    coverage_violations = []
    with torch.no_grad():
        for index, gate in enumerate(gates):
            neuron_means = gate.mean(dim=0)
            row_mass = gate.sum(dim=1)
            activity, coverage = _constraint_terms(gate, activity_budget, coverage_floor)
            per_gate.append({
                "network": "V" if index == len(gates) - 1 else f"field_{index + 1}",
                "mean_gate_probability": float(gate.mean().cpu()),
                "max_neuron_mean_gate_probability": float(neuron_means.max().cpu()),
                "neurons_over_activity_budget": int((neuron_means > ACTIVITY_BUDGET).sum().cpu()),
                "mean_gate_mass_per_input": float(row_mass.mean().cpu()),
                "fraction_inputs_below_coverage_floor": float((row_mass < COVERAGE_FLOOR).float().mean().cpu()),
                "activity_constraint_loss": float(activity.cpu()),
                "coverage_constraint_loss": float(coverage.cpu()),
            })
            activity_values.append(float(gate.mean().cpu()))
            coverage_masses.append(float(row_mass.mean().cpu()))
            coverage_violations.append(float((row_mass < COVERAGE_FLOOR).float().mean().cpu()))
    return {
        "sparsity_activity_budget_per_neuron": activity_budget,
        "sparsity_coverage_floor_per_input": coverage_floor,
        "sparsity_activity_penalty_weight": ACTIVITY_PENALTY_WEIGHT,
        "sparsity_coverage_penalty_weight": COVERAGE_PENALTY_WEIGHT,
        "sparsity_mean_gate_probability_across_networks": float(np.mean(activity_values)),
        "sparsity_mean_gate_mass_per_input_across_networks": float(np.mean(coverage_masses)),
        "sparsity_mean_coverage_violation_fraction_across_networks": float(np.mean(coverage_violations)),
        "sparsity_by_network": per_gate,
    }


def evaluate(env: SparseNonlinearNeuralGateEnv, epoch: int, started: float) -> dict[str, Any]:
    row = neural_gate.evaluate(env, epoch, started)
    row.update(gate_diagnostics(env))
    return row


def _hotspot_shape_terms(gate_profile: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Require each neuron profile to rise to a peak and fall into a lower-activity zone."""
    differences = gate_profile[1:] - gate_profile[:-1]
    rise = F.relu(differences).sum(dim=0)
    fall = F.relu(-differences).sum(dim=0)
    peak = gate_profile.amax(dim=0)
    trough = gate_profile.amin(dim=0)
    second_difference = gate_profile[2:] - 2.0 * gate_profile[1:-1] + gate_profile[:-2]
    loss = (
        F.relu(HOTSPOT_MIN_RISE - rise).square().mean()
        + F.relu(HOTSPOT_MIN_FALL - fall).square().mean()
        + F.relu(HOTSPOT_MIN_PEAK - peak).square().mean()
        + F.relu(trough - HOTSPOT_MAX_TROUGH).square().mean()
    )
    smoothness = second_difference.square().mean()
    return loss, {
        "rise_per_neuron": rise,
        "fall_per_neuron": fall,
        "peak_per_neuron": peak,
        "trough_per_neuron": trough,
        "smoothness": smoothness,
    }


class HotspotShapeSolver(SparseConstraintSolver):
    """Add per-neuron non-monotone hotspot-shape constraints to the sparse gate loss."""

    def additional_loss(self, residuals: torch.Tensor, funcs: list[torch.Tensor], coords: list[torch.Tensor]):
        loss = base.SolverWithAdditionalLoss.additional_loss(self, residuals, funcs, coords)
        field_inputs = torch.stack([coord.detach().reshape(-1) for coord in coords[:3]], dim=1).float()
        activity_terms = []
        coverage_terms = []
        shape_terms = []
        smoothness_terms = []
        profile_details = []

        for net in self.env.nets:
            activity, coverage = _constraint_terms(
                net.gate_probabilities(field_inputs),
                self.env.activity_budget,
                self.env.coverage_floor,
            )
            activity_terms.append(activity)
            coverage_terms.append(coverage)
            shape, detail = _hotspot_shape_terms(net.gate_probabilities(self.env.shape_profile_inputs))
            shape_terms.append(shape)
            smoothness_terms.append(detail["smoothness"])
            profile_details.append(detail)

        v_activity, v_coverage = _constraint_terms(
            self.env.V.gate_probabilities(self.env.v_regularization_probe),
            self.env.activity_budget,
            self.env.coverage_floor,
        )
        activity_terms.append(v_activity)
        coverage_terms.append(v_coverage)
        v_shape, v_detail = _hotspot_shape_terms(
            self.env.V.gate_probabilities(self.env.v_regularization_probe)
        )
        shape_terms.append(v_shape)
        smoothness_terms.append(v_detail["smoothness"])
        profile_details.append(v_detail)

        activity_loss = torch.stack(activity_terms).mean()
        coverage_loss = torch.stack(coverage_terms).mean()
        shape_loss = torch.stack(shape_terms).mean()
        smoothness_loss = torch.stack(smoothness_terms).mean()
        self.latest_activity_constraint = float(activity_loss.detach().cpu())
        self.latest_coverage_constraint = float(coverage_loss.detach().cpu())
        self.latest_hotspot_shape_constraint = float(shape_loss.detach().cpu())
        self.latest_hotspot_smoothness = float(smoothness_loss.detach().cpu())
        return (
            loss
            + ACTIVITY_PENALTY_WEIGHT * activity_loss
            + COVERAGE_PENALTY_WEIGHT * coverage_loss
            + HOTSPOT_SHAPE_WEIGHT * shape_loss
            + HOTSPOT_SMOOTHNESS_WEIGHT * smoothness_loss
        )


class HotspotSparseNonlinearNeuralGateEnv(SparseNonlinearNeuralGateEnv):
    """Nonlinear sigmoid gates explicitly trained for per-neuron peaked profiles."""

    activity_budget = HOTSPOT_ACTIVITY_BUDGET
    coverage_floor = HOTSPOT_COVERAGE_FLOOR
    gate_architecture = (
        "Dense(P,32) -> tanh -> Dense(32,16) -> sigmoid; "
        "per-neuron rise/fall and peak/trough profile penalties"
    )

    def _setup_pde(self) -> None:
        super()._setup_pde()
        context = torch.stack((
            torch.median(self.Sigma_uh_all).detach().expand(HOTSPOT_PROFILE_POINTS),
            torch.median(self.Va_uh_all).detach().expand(HOTSPOT_PROFILE_POINTS),
        ), dim=1)
        u_grid = torch.linspace(
            0.0, 1.0, HOTSPOT_PROFILE_POINTS, device=self.device, dtype=torch.float32
        ).reshape(-1, 1)
        self.shape_profile_inputs = torch.cat((u_grid, context), dim=1)
        self.solver = HotspotShapeSolver(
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


def hotspot_shape_diagnostics(env: HotspotSparseNonlinearNeuralGateEnv) -> dict[str, Any]:
    profiles = [net.gate_probabilities(env.shape_profile_inputs) for net in env.nets]
    profiles.append(env.V.gate_probabilities(env.v_regularization_probe))
    networks = []
    with torch.no_grad():
        for index, profile in enumerate(profiles):
            _, detail = _hotspot_shape_terms(profile)
            networks.append({
                "network": "V" if index == len(profiles) - 1 else f"field_{index + 1}",
                "mean_peak_probability": float(detail["peak_per_neuron"].mean().cpu()),
                "mean_trough_probability": float(detail["trough_per_neuron"].mean().cpu()),
                "neurons_meeting_rise_target": int((detail["rise_per_neuron"] >= HOTSPOT_MIN_RISE).sum().cpu()),
                "neurons_meeting_fall_target": int((detail["fall_per_neuron"] >= HOTSPOT_MIN_FALL).sum().cpu()),
                "neurons_meeting_peak_target": int((detail["peak_per_neuron"] >= HOTSPOT_MIN_PEAK).sum().cpu()),
                "neurons_meeting_trough_target": int((detail["trough_per_neuron"] <= HOTSPOT_MAX_TROUGH).sum().cpu()),
                "mean_positive_variation": float(detail["rise_per_neuron"].mean().cpu()),
                "mean_negative_variation": float(detail["fall_per_neuron"].mean().cpu()),
            })
    return {
        "hotspot_shape_rule": {
            "minimum_positive_variation": HOTSPOT_MIN_RISE,
            "minimum_negative_variation": HOTSPOT_MIN_FALL,
            "minimum_peak_probability": HOTSPOT_MIN_PEAK,
            "maximum_trough_probability": HOTSPOT_MAX_TROUGH,
            "shape_penalty_weight": HOTSPOT_SHAPE_WEIGHT,
            "smoothness_penalty_weight": HOTSPOT_SMOOTHNESS_WEIGHT,
            "profile_points": HOTSPOT_PROFILE_POINTS,
        },
        "hotspot_shape_by_network": networks,
    }


def evaluate_hotspot_shape(env: HotspotSparseNonlinearNeuralGateEnv, epoch: int, started: float) -> dict[str, Any]:
    row = neural_gate.evaluate(env, epoch, started)
    row.update(gate_diagnostics(env, env.activity_budget, env.coverage_floor))
    row.update(hotspot_shape_diagnostics(env))
    return row
