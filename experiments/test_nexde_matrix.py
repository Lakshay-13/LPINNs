"""Regression checks for the 3D and HOLO NeXDE matrix."""

from pathlib import Path

import numpy as np
import pytest

nx = pytest.importorskip("nexde")
if not hasattr(nx, "FourierGatedMLP"):
    pytest.skip("Requires project NeXDE Fourier extension", allow_module_level=True)
pytest.importorskip("complex_3d_gate_campaign")
pytest.importorskip("nexde_3d_campaign_adapter")

import run_nexde_matrix as runner
from matrix_3d import KS, METHODS, SpatialProblem, c, pilot
from matrix_gates import NEW, AdaptiveJets, JetPlan
from matrix_holo import FILES, HoloJets, HoloModel, HoloProblem

DATA = Path(__file__).resolve().parents[2] / "rl-pinn" / "Data"
GRAY = "gray_scott_3d"


def job(eq, method):
    if eq == "HOLO":
        if not all((DATA / name).is_file() for name in FILES):
            pytest.skip("Local HOLO data required")
    elif not c.reference_path(eq, c.SEEDS[0]).is_file():
        pytest.skip("Local trajectory required")
    return {"method": method, "equation": eq, "seed": c.SEEDS[0]}


def test_coverage():
    rows = list(runner.plan())
    assert len(rows) == len({tuple(sorted(j.items())) for j, _ in rows}) == 689
    assert len(METHODS) == 13
    assert sum(runner.target(j) for j, reuse in rows if not reuse) == 687_000_000
    assert len([j for j, r in rows if r]) == 80
    assert all(not r for j, r in rows if j["equation"] in (KS, "HOLO"))
    assert runner.ORDER[:2] == (GRAY, "cahn_hilliard_3d")
    assert runner.ORDER[-1] == "HOLO"
    assert {j["seed"] for j, r in rows if j["equation"] == "HOLO"} == set(c.SEEDS[:3])


@pytest.mark.parametrize("method", pilot.METHODS)
@pytest.mark.parametrize("eq", [eq for eq in c.EQUATIONS if eq != KS])
def test_reusable_control(eq, method):
    p = SpatialProblem(job(eq, method))
    prior, sample, _ = pilot._build(
        eq, method, c.SEEDS[0], p.ref, True, Path(nx.__file__).resolve().parents[1]
    )
    for i in range(2):
        if i:
            prior.replace_terms(sample())
        parts = prior._measure_terms(prior.terms)
        row = p.step()
        np.testing.assert_allclose(row[1:4], [prior.step(), *parts], rtol=1e-6, atol=1e-7)
        for a, b in zip(prior.model.parameters, p.trainer.model.parameters, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("method", METHODS)
def test_logged_gradient(method):
    t = SpatialProblem(job(GRAY, method)).trainer
    params = t.model.parameters
    loss, grad = nx.Trainer._loss_and_gradient(t, params)
    penalty = t.penalty(params)
    if penalty is not None:
        loss += penalty[0]
        grad = tuple(a + b for a, b in zip(grad, penalty[1], strict=True))
    current, blocks = t._loss_and_gradient(params)
    assert current == pytest.approx(loss)
    for a, b in zip(grad, blocks, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)


def check_pullback(bound, parameters, rng):
    params = tuple(p.astype("d") for p in parameters)
    jet, tape = bound.forward(params)
    adj = rng.normal(size=jet.shape)
    grads = bound.pullback(adj, tape)
    for _ in range(3):
        direction = [rng.normal(size=p.shape) * 0.1 for p in params]
        expected = sum((d * g).sum() for d, g in zip(direction, grads, strict=True))

        def loss(eps, direction=direction):
            par = tuple(p + eps * d for p, d in zip(params, direction, strict=True))
            return (bound.forward(par, retain=False)[0] * adj).sum()

        eps = 1.0e-6
        np.testing.assert_allclose((loss(eps) - loss(-eps)) / (2 * eps), expected, rtol=4e-6, atol=1.0e-6)


@pytest.mark.parametrize("method", NEW)
def test_spatial_reverse(method):
    model = SpatialProblem(job(GRAY, method)).trainer.model
    rng = np.random.default_rng(23)
    plan = JetPlan.from_derivatives([(0, 0, 1, 1), (2, 2, 2, 2, 2)], 4)
    bound = AdaptiveJets(model, rng.uniform(-1, 1, (3, 4)), plan)
    check_pullback(bound, model.parameters, rng)


@pytest.mark.parametrize("method", ("vanilla_pinn", "full_adaptive", "double_gaussian_k2", "laaf_pinn"))
def test_holo_reverse(method):
    model = HoloModel(method, 72)
    plan = JetPlan.from_derivatives([(0, 0)], 3)
    rng = np.random.default_rng(388)
    bound = HoloJets(model, rng.random((5, 3)), plan)
    check_pullback(bound, model.parameters, rng)


@pytest.mark.parametrize("method", METHODS)
def test_holo_loss_and_boundaries(method):
    p = HoloProblem(job("HOLO", method), DATA)
    t = p.trainer
    parts = t._measure_terms(t.terms)
    row = p.step()
    np.testing.assert_allclose(row[2:4], [parts[0], np.exp(-0.001) * parts[1]], rtol=1e-5)
    p.check()
    assert p.initial_error < 2e-6


@pytest.mark.parametrize(
    "eq,method",
    [(GRAY, "full_adaptive"), (KS, "rar_pinn"), ("HOLO", "rar_pinn"), ("HOLO", "full_adaptive")],
)
def test_restart(tmp_path, monkeypatch, eq, method):
    j = job(eq, method)
    monkeypatch.setattr(c, "RAR_REFRESH_EVERY", 2)
    direct, paused = tmp_path / "direct", tmp_path / "paused"
    for path in [direct, paused]:
        path.mkdir()
        if eq == "HOLO":
            (path / "Data").symlink_to(DATA, target_is_directory=True)

    def run(path):
        return runner.train(path, j, "test", budget=6, interval=2)

    assert run(direct) == "completed"
    stop = paused / "STOP_REQUESTED"
    stop.touch()
    assert run(paused) == "paused"
    stop.unlink()
    a, b = c.job_dir(direct, j), c.job_dir(paused, j)
    with (b / "loss_history.bin").open("ab") as f:
        f.write(b"partial")
    assert run(paused) == "completed"
    for name in ("loss_history.bin", "validation_history.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    checkpoint = c.read_json(b / "latest.json")["checkpoint"]
    with np.load(a / checkpoint) as x, np.load(b / checkpoint) as y:
        for k in x.files:
            if k != "elapsed":
                np.testing.assert_array_equal(x[k], y[k])
    with (b / checkpoint).open("ab") as stream:
        stream.write(b"broken")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run(paused)


def test_ks_centering():
    from matrix_3d import ks_residual

    model = SpatialProblem(job(KS, "vanilla_pinn")).trainer.model
    x = np.random.default_rng(7).uniform(-1, 1, (8, 4)).astype("f")
    x[:, 3] = 0.0
    u = nx.field(0)
    residual, _ = ks_residual(u, 4.0, 2.0, 8, 4)
    actual = nx.residual_values(model, x, (residual,))[0]
    derivatives = [u.d(3)] + [u.d(*([i] * k)) for k in (1, 2, 4) for i in range(3)]
    du = np.asarray(nx.residual_values(model, x, tuple(derivatives)))
    energy = 0.125 * np.sum(du[1:4] ** 2, axis=0)
    expected = du[0] + du[4:7].sum(axis=0) / 4 + du[7:].sum(axis=0) / 16 + energy - energy[-4:].mean()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_holo_against_autodiff():
    import torch
    import torch.nn.functional as F

    p = HoloProblem(job("HOLO", "vanilla_pinn"), DATA)
    model = p.trainer.model
    x = p.cloud[::127]
    u, s, a = torch.tensor(x, requires_grad=True).T

    def diff(y, z=u):
        return torch.autograd.grad(y.sum(), z, create_graph=True)[0]

    def network(i, inputs, activation=F.softplus):
        params = [torch.tensor(model.parameters[j]) for j in model.blocks[i]]
        for k in range(0, len(params) - 2, 2):
            inputs = activation(inputs @ params[k] + params[k + 1])
        return (inputs @ params[-2] + params[-1]).flatten()

    vs, va, vp, sigma, A, phi = [network(i, torch.stack((u, s, a), dim=1)) for i in range(6)]
    va = a + (1 - torch.exp(1 - u)) * va
    vp = 1 + (1 - torch.exp(-u)) * vp
    phi = (1 - torch.exp(-u)) * phi
    sigma = 1 + (s - 1) * u + (1 - torch.exp(u * (1 - u))) * sigma
    A = 1 - u + (1 - torch.exp(u * (1 - u))) * A
    v = network(6, phi[:, None], F.silu)
    vf = diff(v, phi)
    values = torch.stack([vs, va, vp, sigma, A, phi, v, vf])
    expected = torch.stack(
        [values, *[torch.stack([diff(y) for y in values]), torch.stack([diff(diff(y)) for y in values])]]
    )
    jets = HoloJets(model, x, JetPlan.from_derivatives([(0, 0)], 3))
    actual = jets.forward(model.parameters, retain=False)[0]
    np.testing.assert_allclose(actual, expected.detach().numpy().transpose(0, 2, 1), rtol=2e-4, atol=4e-6)
