"""Queue and restart checks for the local NeXDE hard-IC campaign."""

import json

import numpy as np
import pytest

pytest.importorskip("complex_3d_gate_campaign", reason="Local 3D campaign workspace required")
pytest.importorskip("nexde_3d_campaign_adapter", reason="Local NeXDE adapters required")
import run_nexde_hard_ic as runner


def test_matched_queue():
    planned = runner.jobs()
    assert len(planned) == 100
    assert {(j["equation"], j["method"], j["seed"]) for j in planned} == {
        (eq, method, seed)
        for eq in runner.c.EQUATIONS
        for method in ("vanilla_pinn", "fourier_nonlinear_hotspot")
        for seed in runner.c.SEEDS
    }


@pytest.mark.parametrize("method", runner.pilot.METHODS)
def test_exact_resume_and_integrity(tmp_path, method):
    c = runner.c
    eq, seed = "gray_scott_3d", c.SEEDS[0]
    reference = c.reference_path(eq, seed)
    if not reference.is_file() or not (c.DEFAULT_NEXDE_SOURCE / "nexde").is_dir():
        pytest.skip("Requires the local 3D reference and NeXDE source tree")
    job = dict(equation=eq, method=method, seed=seed)
    args = (job, c.DEFAULT_NEXDE_SOURCE, runner.checksum(reference))
    direct, paused = tmp_path / "direct", tmp_path / "paused"
    assert runner.train(direct, *args, budget=6, interval=3) == "completed"
    paused.mkdir()
    stop = paused / "STOP_REQUESTED"
    stop.touch()
    assert runner.train(paused, *args, budget=6, interval=3) == "paused"
    stop.unlink()
    a, b = c.job_dir(direct, job), c.job_dir(paused, job)
    with (b / "loss_history.bin").open("ab") as log:
        log.write(b"partial")
    assert runner.train(paused, *args, budget=6, interval=3) == "completed"
    for filename in ("loss_history.bin", "validation_history.csv"):
        assert (a / filename).read_bytes() == (b / filename).read_bytes()
    checkpoint = json.loads((b / "latest.json").read_text())["checkpoint"]
    with np.load(a / checkpoint) as x, np.load(b / checkpoint) as y:
        assert x.files == y.files
        for name in x.files:
            if name != "elapsed":
                np.testing.assert_array_equal(x[name], y[name])
    with (b / checkpoint).open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Checkpoint checksum mismatch"):
        runner.train(paused, *args, budget=6, interval=3)
