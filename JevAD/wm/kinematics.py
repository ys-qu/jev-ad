"""
Kinematic bicycle model of highway-env (highway_env/vehicle/kinematics.py: Vehicle.step), re-implemented so that
trajectories can be integrated from predicted controls without the simulator.

Per substep dt, with controls (a, delta):
    beta     = arctan(tan(delta) / 2)
    position += speed * [cos(heading + beta), sin(heading + beta)] * dt
    heading  += speed * sin(beta) / (LENGTH / 2) * dt
    speed    += a * dt
Recorded rows use the simulator's velocity property: speed * [cos(heading), sin(heading)].

Keyframes: controls over T substeps are approximated by K knots with linear interpolation (least-squares fit).
"""
import numpy as np

LENGTH = 5.0
MAX_SPEED, MIN_SPEED = 40.0, -40.0


def integrate(x, y, heading, speed, controls, dt=0.05):
    """controls [T, N, 2] (acceleration, steering) for N vehicles -> rows [T, N, 6]: x, y, vx, vy, heading, speed.
    x, y, heading, speed: [N] start states. Speed limits are applied as in Vehicle.clip_actions."""
    x, y, h, v = (np.array(a, dtype=np.float64).copy() for a in (x, y, heading, speed))
    out = np.empty((controls.shape[0], len(x), 6))
    for k in range(controls.shape[0]):
        a = controls[k, :, 0].astype(np.float64).copy()
        a = np.where(v > MAX_SPEED, np.minimum(a, MAX_SPEED - v), a)
        a = np.where(v < MIN_SPEED, np.maximum(a, MIN_SPEED - v), a)
        beta = np.arctan(0.5 * np.tan(controls[k, :, 1].astype(np.float64)))
        x = x + v * np.cos(h + beta) * dt
        y = y + v * np.sin(h + beta) * dt
        h = h + v * np.sin(beta) / (LENGTH / 2) * dt
        v = v + a * dt
        out[k] = np.stack([x, y, v * np.cos(h), v * np.sin(h), h, v], 1)
    return out


def hat_basis(T, K):
    """[T, K] linear-interpolation weights of K uniformly spaced knots over substeps 0..T-1."""
    knots = np.linspace(0, T - 1, K)
    B = np.zeros((T, K))
    for t in range(T):
        j = min(np.searchsorted(knots, t, side="right") - 1, K - 2)
        w = (t - knots[j]) / (knots[j + 1] - knots[j])
        B[t, j], B[t, j + 1] = 1 - w, w
    return B


def fit_keyframes(controls, K):
    """controls [T, ...] -> knots [K, ...] (least squares) and the reconstruction [T, ...]."""
    T = controls.shape[0]
    B = hat_basis(T, K)
    flat = controls.reshape(T, -1).astype(np.float64)
    knots, *_ = np.linalg.lstsq(B, flat, rcond=None)
    return knots.reshape((K,) + controls.shape[1:]), (B @ knots).reshape(controls.shape)
