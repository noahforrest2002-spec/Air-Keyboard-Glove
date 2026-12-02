"""Hand orientation -> relative mouse motion."""

from __future__ import annotations

import math


class OneEuroFilter:
    """Casiez et al. 2012: low lag when moving fast, low jitter when still."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: float) -> float:
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def yaw_pitch(q) -> tuple[float, float]:
    """(w, x, y, z) quaternion -> (yaw about z, pitch about y), radians."""
    w, x, y, z = q
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return yaw, pitch


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class CursorController:
    """Filtered yaw/pitch changes -> pixels, with a simple acceleration curve and a clutch."""

    def __init__(self, gain: float = 800.0, accel: float = 0.5, min_cutoff: float = 1.0,
                 beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.gain, self.accel = gain, accel
        self.f_yaw = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.f_pitch = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.prev: tuple[float, float] | None = None
        self.clutch = False
        self._rem = [0.0, 0.0]  # sub-pixel remainder

    def update(self, t: float, quat) -> tuple[int, int]:
        yaw, pitch = yaw_pitch(quat)
        if self.prev is not None:
            yaw = self.prev[0] + _wrap(yaw - self.prev[0])  # keep continuous across +-pi
        fy, fp = self.f_yaw(t, yaw), self.f_pitch(t, pitch)
        if self.prev is None or self.clutch:
            self.prev = (fy, fp)
            return 0, 0
        d = (fy - self.prev[0], fp - self.prev[1])
        self.prev = (fy, fp)
        speed = math.hypot(*d) * 100  # rad/s at 100 Hz
        g = self.gain * (1 + self.accel * speed)
        out = []
        for i in range(2):
            v = d[i] * g + self._rem[i]
            px = round(v)
            self._rem[i] = v - px
            out.append(px)
        return out[0], out[1]
