"""Regression checks for the 3D IC audit, using synthetic fields only."""

import numpy as np
import pandas as pd
import pytest
import torch

import audit_3d_ic as audit
import plot_3d_ic as plot
from check_3d_constraints import ks_check
from check_3d_gradients import interpolate


def test_future_metric_excludes_initial_and_includes_unseen_nodes():
    y = np.zeros((21, 32**3, 1))
    pred = y.copy()
    pred[0, :, 0] = 2
    pred[1:, 1, 0] = 1
    row, time, channels = audit.scores(pred, y)
    assert row["sample_future_rmse"] == 0
    assert np.isnan(row["relative_future_l2"])
    assert row["replay_rmse"] == pytest.approx(2 / np.sqrt(21))
    assert row["full_future_rmse"] == pytest.approx(1 / np.sqrt(32**3))
    assert time[0] == 2
    assert channels[0] == pytest.approx(row["full_future_rmse"])
    pred[2, 1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        audit.scores(pred, y)


@pytest.mark.parametrize("weight", [10, 100])
def test_history_recognizes_both_component_scales(tmp_path, monkeypatch, weight):
    monkeypatch.setattr(audit, "N", 1000)
    path = tmp_path / "history.bin"
    records = np.zeros(1000, dtype="i4,6f4")
    records["f0"] = np.arange(1, 1001)
    records["f1"][:] = [3 + weight, 3, .25, .75, 0, 0]
    records.tofile(path)
    result = audit.history(path)
    assert result["blocks_unexplained"] == 0
    assert result["blocks_scaled_100"] == int(weight == 100)
    records["f0"][0] = 2
    records.tofile(path)
    with pytest.raises(ValueError, match="order"):
        audit.history(path)


def test_ks_cross_partial_and_mean():
    n = 12
    x = 2 * np.pi * np.arange(n) / n
    y = np.cos(x[:, None, None] + x[None, :, None]) * np.ones((n, n, n))
    result = ks_check(np.stack([y, y, y]), .1, 2 * np.pi)
    assert result["mixed_derivatives_rms"] == pytest.approx(np.sqrt(2))
    assert result["mean_term"] == pytest.approx(.5)
    assert result["reference_mean_change"] == 0


def test_torch_lift_value_and_derivative():
    n = 8
    x = torch.arange(n, dtype=torch.float64) / n
    data = (torch.cos(2 * torch.pi * x[:, None, None]) +
            torch.sin(4 * torch.pi * x[None, :, None]) + torch.cos(n * torch.pi * x[None, None, :]))
    p = torch.tensor([[.15, .27, .39]], dtype=torch.float64, requires_grad=True)
    y = interpolate(p, data[..., None])[0, 0]
    expected = (torch.cos(2 * torch.pi * p[0, 0]) + torch.sin(4 * torch.pi * p[0, 1]) +
                torch.cos(n * torch.pi * p[0, 2]))
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(torch.autograd.grad(y, p)[0], torch.autograd.grad(expected, p)[0])


def test_ranking_before_rounding_and_incomplete_seed():
    rows = []
    for i, (regime, method) in enumerate([*plot.COLUMNS, *plot.CONTROLS]):
        for seed in range(10):
            val = 1 + i * 1e-8 + seed * 1e-7
            rows.append(dict(regime=regime, method=method, equation="pde", seed=seed,
                             rmse_100000=val, rmse_500000=val, rmse_1000000=val,
                             full_future_rmse=val, last_rmse=val))
    data = pd.DataFrame(rows)
    stats = plot.summarize(data)
    x = stats[stats.metric == "rmse_1000000"]
    assert x["rank"].tolist() == list(range(1, 13))
    assert x.sd.iloc[0] == pytest.approx(np.std(np.arange(10) * 1e-7, ddof=1))
    with pytest.raises(ValueError, match="Incomplete"):
        plot.summarize(data.iloc[1:])
