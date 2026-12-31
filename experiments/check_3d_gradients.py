"""Differentiate the archived hard-IC model independently in PyTorch.

Checks every seed for each equation and architecture without stepping
either optimizer. Spatial derivatives include the real Nyquist cosine.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from audit_3d_ic import load_parameters, read, write_csv


def interpolate(points, values):
    n = values.shape[0]
    axis = torch.arange(n, dtype=points.dtype) / n
    freq = 2 * torch.pi * torch.arange(1, n // 2, dtype=points.dtype)
    angles = axis[:, None] * freq
    weights = []
    for x in points.T:
        phase = x[:, None] * freq
        mid = phase.cos() @ angles.cos().T + phase.sin() @ angles.sin().T
        nyquist = (x[:, None] * (n * torch.pi)).cos() * (axis * (n * torch.pi)).cos()
        weights.append((1 + 2 * mid + nyquist) / n)
    a, b, c = weights
    return torch.einsum("bi,bj,bk,ijkc->bc", a, b, c, values)


class Trial:
    def __init__(self, net, fields):
        self.net = net
        self.ic = torch.tensor(fields[0], dtype=torch.float64)

    def predict_physical(self, x):
        unit = x / self.net.bounds_high
        lift = interpolate(unit[:, :3], self.ic)
        factor = -torch.expm1(-unit[:, 3:4])
        y = self.net(x) * self.net.output_scale
        n = lift.shape[1]
        return torch.cat([lift + factor * y[:, :n], y[:, n:]], dim=1)


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)


def main(root, out):
    runtime = root / "runtime"
    sys.path.insert(0, str(runtime))
    import run_nexde_hard_ic as runner
    import benchmark_nexde_hard_ic as pilot
    from nexde.solver import residual_values
    from dataclasses import replace

    c = runner.c
    rows = []
    for eq in c.EQUATIONS:
        for job in (j for j in runner.jobs() if j["equation"] == eq):
            seed, method = job["seed"], job["method"]
            ref = c._load_reference(eq, seed)
            mu, scale, dim = c._output_statistics(ref, eq)
            upper = np.array([ref["extent"]] * 3 + [ref["times"][-1]], dtype=np.float32)
            folder = c.job_dir(root, job)
            doc = read(folder / "summary.json")
            streams = {}
            trainer, _, version = pilot._build(eq, method, seed, ref, True, runtime, sampler=streams)
            meta = runner.identity(job, Path(ref["path"]), version)
            runner.restore(folder / "checkpoint_001000000.npz", trainer, streams, meta)
            rng = np.random.default_rng(751)
            x = rng.uniform(-.9, .9, size=(12, 4)).astype("f4")
            term = replace(trainer.terms[0], points=x)
            trainer.replace_terms((term,))
            actual = np.stack(residual_values(trainer.model, x, term.residual), axis=1).reshape(len(x), -1)
            loss, grads = trainer.loss_and_gradient()

            model = c.GatePINN(eq, method, np.zeros(4, dtype="f4"), upper, mu, scale, dim)
            with torch.no_grad():
                load_parameters(folder, model, pilot.other, True, job)
            model.double()
            coords = torch.tensor((x.astype(float) + 1) * upper * .5, requires_grad=True)
            expected = c.physics_residual(Trial(model, ref["fields"]), eq, coords, ref,
                                          torch.tensor(c._loss_scales(ref, eq), dtype=torch.float64))
            expected = expected / np.sqrt(expected.shape[1])
            objective = expected.square().sum(dim=1).mean()
            objective.backward()
            names, transpose = pilot.other._torch_parameter_layout(model)
            parameters = dict(model.named_parameters())
            grad_torch = [parameters[k].grad.numpy().T if flip else parameters[k].grad.numpy()
                          for k, flip in zip(names, transpose, strict=True)]
            a = np.concatenate([g.ravel() for g in grads])
            b = np.concatenate([g.ravel() for g in grad_torch])
            rows.append(dict(**job, nexde_loss=loss, torch_loss=objective.item(),
                             residual_rel_l2=rel(actual, expected.detach().numpy()),
                             gradient_rel_l2=rel(a, b), version=doc["nexde_version"]))
            print(eq, method, seed, rows[-1]["residual_rel_l2"], rows[-1]["gradient_rel_l2"], flush=True)
    assert len(rows) == 100
    write_csv(out / "autograd_check.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
