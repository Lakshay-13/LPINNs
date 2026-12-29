"""Check interpolation and all constraint derivatives without accessing T7."""

import numpy as np
import pytest

from nexde_periodic_ic import PeriodicGrid, _BoundInitial


def test_fourier_nodes_and_periodic_seam():
    data = np.random.default_rng(1).normal(size=(8, 8, 8, 3))
    grid = PeriodicGrid(data)
    axis = np.arange(8) * 0.25 - 1
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    values = grid.derivatives(xyz, [()])[0]
    np.testing.assert_allclose(values, data.reshape(-1, 3), atol=1e-13)
    faces = np.array([[-1., 0.1, 0.2], [1., 0.1, 0.2]])
    partials = grid.derivatives(faces, [(), (0,), (0, 1, 1), (0, 0, 0, 0)])
    np.testing.assert_allclose(partials[:, 0], partials[:, 1], atol=1e-9)


def test_spatial_derivatives_off_grid():
    axis = np.arange(12) / 6 - 1
    wave = np.pi * np.array([2, -3, 4])
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    data = np.cos(xyz @ wave)
    grid = PeriodicGrid(data[..., None])
    x = np.random.default_rng(2).uniform(-1, 1, size=(16, 3))
    keys = [(), (0,), (1, 2), (0, 0, 0), (1, 1, 2, 2), (0, 0, 0, 0)]
    expected = [np.prod(wave[list(key)]) * np.cos(x @ wave + len(key)*np.pi/2) for key in keys]
    np.testing.assert_allclose(grid.derivatives(x, keys)[:, :, 0], expected, atol=1e-9)


def test_time_chain_rule_latent_pressure_and_adjoint():
    rng = np.random.default_rng(7)
    grid = PeriodicGrid(np.ones((8, 8, 8, 4)))
    points = rng.uniform(-1, 1, (15, 4))
    points[0, 3] = -1
    keys = ((), (0,), (3,), (0, 3), (0, 0, 2, 2))
    transform = _BoundInitial(grid, points, keys)
    jet, direction, adjoint = rng.normal(size=(3, len(keys), len(points), 5))
    output = transform.forward(jet)
    np.testing.assert_allclose(output[0, 0, :4], 1)
    np.testing.assert_array_equal(output[:, :, 4], jet[:, :, 4])
    e = np.exp(-(points[:, 3:4] + 1) / 2)
    for i, j in ((2, 0), (3, 1)):
        expected = (1-e) * jet[i, :, :4] + e/2 * jet[j, :, :4]
        np.testing.assert_allclose(output[i, :, :4], expected)
    lhs = np.vdot(transform.forward(jet + direction) - output, adjoint)
    rhs = np.vdot(direction, transform.pullback(adjoint))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)


def test_unsupported_inputs():
    with pytest.raises(ValueError, match="even"):
        PeriodicGrid(np.zeros((7, 7, 7, 1)))
    grid = PeriodicGrid(np.zeros((8, 8, 8, 1)))
    with pytest.raises(ValueError, match="first-order"):
        _BoundInitial(grid, np.ones((1, 4)), ((), (3,), (3, 3)))
