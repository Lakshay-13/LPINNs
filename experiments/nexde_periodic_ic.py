"""Periodic grid initial conditions for the campaign's CPU NeXDE models.

Coordinates are in [-1, 1]. The hard output for each observed channel is
the normalized initial interpolant plus (1 - exp(-tau)) times the raw network,
where tau is elapsed time divided by the physical duration. Any remaining
outputs (e.g. latent pressure) pass through unchanged.
"""

from functools import lru_cache

import numpy as np


class PeriodicGrid:
    """Tensor product Fourier interpolation, using the real Nyquist cosine."""

    def __init__(self, grid):
        grid = np.asarray(grid, dtype=np.float64)
        if grid.ndim != 4 or len(set(grid.shape[:3])) != 1 or not np.isfinite(grid).all():
            raise ValueError("Expected finite (n, n, n, channels) data")
        n = grid.shape[0]
        if n < 2 or n % 2:
            raise ValueError("This interpolant requires an even spatial grid size")
        self.n, self.channels = n, grid.shape[-1]
        self.values = np.ascontiguousarray(grid.reshape(n, -1))
        # For even n, k=0 and k=n/2 have no sine partner.
        self.omega = np.pi * np.arange(n // 2 + 1)
        angles = self.omega[:, None] * (2 * np.arange(n) / n)
        self.basis = np.vstack((np.cos(angles), np.sin(angles[1:-1]))) * (2 / n)
        self.basis[[0, n // 2]] *= 0.5

    def derivatives(self, points, keys):
        """Evaluate the requested normalized spatial partials, including mixed ones."""
        n, c, b = self.n, self.channels, len(points)
        orders = [tuple(key.count(i) for i in range(3)) for key in keys]
        max_order = max(map(max, orders))
        phase = (points[:, :3].T.astype(np.float64) + 1)[:, :, None] * self.omega
        cs, sn = np.cos(phase), np.sin(phase)
        matrices = []
        for order in range(max_order + 1):
            trig = np.concatenate((cs, sn[:, :, 1:-1]), axis=2)
            matrices.append(trig @ self.basis)
            cs, sn = -sn * self.omega, cs * self.omega
        wx, wy, wz = np.stack(matrices, axis=1)
        # Contract one axis at a time and reuse lower-order partial results.
        x = (wx.reshape(-1, n) @ self.values).reshape(max_order + 1, b, n, n * c)
        pairs = sorted(set((i, j) for i, j, _ in orders))
        xy = {(i, j): (wy[j, :, None, :] @ x[i]).reshape(b, n, c) for i, j in pairs}
        return np.stack([(wz[k, :, None, :] @ xy[i, j])[:, 0] for i, j, k in orders])


class _BoundInitial:
    """NeXDE output transform and its transpose for first-order-in-time PDEs."""

    def __init__(self, grid, points, keys):
        if any(key.count(3) > 1 for key in keys):
            raise ValueError("This constraint supports first-order time derivatives only")
        self.channels = grid.channels
        self.spatial = [i for i, key in enumerate(keys) if 3 not in key]
        self.time = [i for i, key in enumerate(keys) if 3 in key]
        self.lower = [keys.index(keys[i][:-1]) for i in self.time]
        self.lift = grid.derivatives(points, [keys[i] for i in self.spatial]).astype(points.dtype)
        tau = (points[:, 3:4] + 1) * 0.5
        self.factor = -np.expm1(-tau)
        self.slope = 0.5 * np.exp(-tau)

    def forward(self, jet):
        c = self.channels
        out = jet.copy()
        out[:, :, :c] *= self.factor
        out[self.spatial, :, :c] += self.lift
        if self.time:
            out[self.time, :, :c] += self.slope * jet[self.lower, :, :c]
        return out

    def pullback(self, adjoint):
        c = self.channels
        out = adjoint.copy()
        out[:, :, :c] *= self.factor
        if self.time:
            out[self.lower, :, :c] += self.slope * adjoint[self.time, :, :c]
        return out


class PeriodicInitialMixin:
    """Bind the same transform for training, diagnostics and prediction."""

    def __init__(self, *args, initial_grid, **kwargs):
        super().__init__(*args, **kwargs)
        grid = PeriodicGrid(initial_grid)
        if self.backend.kind != "numpy" or self.hard_constraints or grid.channels > self.output_dimensions:
            raise ValueError("Expected unconstrained CPU model with enough output channels")

        # NeXDE binds each batch once for training and again to measure its terms.
        # Reuse only exact matches, never a stale lift after random resampling.
        @lru_cache(maxsize=2)
        def bind(data, dtype, keys):
            points = np.frombuffer(data, dtype=dtype).reshape(-1, 4)
            return _BoundInitial(grid, points, keys)

        self._bind_initial = bind

    def _output_transform(self, points, plan, fields=None):
        return self._bind_initial(points.tobytes(), points.dtype, plan.keys)

    def _checkpoint_spec(self):
        raise NotImplementedError("Use the hard IC campaign checkpoint with its initial grid")
