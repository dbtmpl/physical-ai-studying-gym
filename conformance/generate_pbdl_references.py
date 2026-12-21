"""Standalone Python/NumPy/SciPy reference generator for PBDL labs (Checks 27 to 30).

Merges the "pbdl" section directly into conformance/fixtures/references.json so
conformance/__tests__/parity.test.ts verifies 30/30 solver parity checks without
requiring heavy external simulators.

Run via:
  conformance/.venv/bin/python conformance/generate_pbdl_references.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "references.json"


def step_burgers(u: np.ndarray, a: np.ndarray | None, dx: float, dt: float, nu: float, lf_alpha: float = 0.9, conv_scale: float = 1.0) -> np.ndarray:
    n = len(u)
    nxt = np.zeros(n, dtype=np.float64)
    f = 0.5 * conv_scale * u * u
    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    for i in range(1, n - 1):
        f_r = 0.5 * (f[i] + f[i + 1]) - 0.5 * lf_alpha * (u[i + 1] - u[i])
        f_l = 0.5 * (f[i - 1] + f[i]) - 0.5 * lf_alpha * (u[i] - u[i - 1])
        conv = -(f_r - f_l) * inv_dx
        diff = nu * (u[i + 1] - 2.0 * u[i] + u[i - 1]) * inv_dx2
        force = a[i] if a is not None else 0.0
        nxt[i] = u[i] + dt * (conv + diff + force)
    return nxt


def build_check27_burgers_adjoint() -> dict[str, Any]:
    n = 16
    t_steps = 12
    dx = 2.0 / (n - 1)
    dt = 0.03
    nu = 0.015
    ew = 0.04
    lf_alpha = 0.9
    conv_scale = 1.0
    x = np.linspace(-1.0, 1.0, n)
    u0 = np.where((np.arange(n) == 0) | (np.arange(n) == n - 1), 0.0, 0.8 * np.exp(-((x + 0.2) / 0.3) ** 2))
    u_target = np.where((np.arange(n) == 0) | (np.arange(n) == n - 1), 0.0, 0.7 * np.exp(-((x - 0.25) / 0.28) ** 2))
    actions = np.zeros((t_steps, n), dtype=np.float64)
    for t in range(t_steps):
        for i in range(1, n - 1):
            actions[t, i] = 0.12 * math.sin(0.4 * t + 0.35 * i)

    def eval_rollout(acts: np.ndarray) -> tuple[np.ndarray, float]:
        u = u0.copy()
        eff = 0.0
        for t in range(t_steps):
            u = step_burgers(u, acts[t], dx, dt, nu, lf_alpha, conv_scale)
            eff += float(np.sum(acts[t, 1:-1] ** 2))
        term = 0.5 * float(np.sum((u[1:-1] - u_target[1:-1]) ** 2))
        return u, term + 0.5 * ew * eff

    u_final, loss = eval_rollout(actions)
    eps = 1e-6
    probes = [[0, 3], [3, 7], [7, 10], [11, 5]]
    fd_grads = []
    for t, i in probes:
        ap = actions.copy()
        am = actions.copy()
        ap[t, i] += eps
        am[t, i] -= eps
        _, lp = eval_rollout(ap)
        _, lm = eval_rollout(am)
        fd_grads.append((lp - lm) / (2.0 * eps))

    return {
        "n": n,
        "t_steps": t_steps,
        "dt": dt,
        "nu": nu,
        "effort_weight": ew,
        "lf_alpha": lf_alpha,
        "conv_scale": conv_scale,
        "u0": u0.tolist(),
        "u_target": u_target.tolist(),
        "actions": actions.tolist(),
        "u_final": u_final.tolist(),
        "loss": loss,
        "probes": probes,
        "fd_grads": fd_grads,
    }


def build_check28_hig_svd() -> dict[str, Any]:
    J = np.array([
        [3.1, 0.4, -0.2, 0.15, 0.05, -0.02],
        [0.5, 2.4, 0.3, -0.1, 0.02, 0.01],
        [-0.3, 0.2, 0.85, 0.12, -0.04, 0.03],
        [0.2, -0.15, 0.1, 0.22, 0.01, 0.01],
        [-0.1, 0.08, -0.05, 0.02, 0.008, -0.002],
        [0.05, -0.03, 0.04, -0.01, 0.001, 1e-5],
        [1.1, 0.8, 0.15, 0.05, 0.01, 0.0],
        [-0.7, 0.6, -0.25, 0.09, -0.02, 0.005],
    ], dtype=np.float64)
    dy = np.array([0.5, -0.3, 0.8, -0.2, 0.4, 0.15, -0.6, 0.25], dtype=np.float64)
    tau = 0.02
    U, s, Vt = linalg.svd(J, full_matrices=False)
    ut_dy = U.T @ dy

    w_trunc = np.where(s >= tau, 1.0 / np.sqrt(np.maximum(s, 1e-30)), 0.0)
    w_clamp = 1.0 / np.sqrt(np.maximum(s, tau))
    dx_trunc = Vt.T @ (w_trunc * ut_dy)
    dx_clamp = Vt.T @ (w_clamp * ut_dy)

    return {
        "J": J.tolist(),
        "dy": dy.tolist(),
        "tau": tau,
        "singular_values": s.tolist(),
        "dx_trunc": dx_trunc.tolist(),
        "dx_clamp": dx_clamp.tolist(),
    }


def build_check29_cconv() -> dict[str, Any]:
    radius = 0.22
    kernel = np.array([
        [0.24, -0.18, 0.31, -0.09],
        [-0.12, 0.42, 0.15, 0.28],
        [-0.36, -0.07, -0.29, 0.19],
        [0.14, -0.25, 0.08, -0.33],
    ], dtype=np.float64)
    pts = np.array([
        [0.14 + (i % 4) * 0.06, 0.16 + (i // 4) * 0.06] for i in range(16)
    ], dtype=np.float64)

    def window(r: float) -> float:
        if r >= radius:
            return 0.0
        q = r / radius
        return (1.0 - q * q) ** 3

    def disk_to_cube(dx: float, dy: float) -> tuple[float, float]:
        x, y = dx / radius, dy / radius
        r2 = x * x + y * y
        if r2 > 1.0:
            inv = 1.0 / math.sqrt(r2)
            x *= inv
            y *= inv
        if x == 0.0 and y == 0.0:
            return 0.0, 0.0
        rad = math.hypot(x, y)
        max_c = max(abs(x), abs(y))
        s = rad / max_c if max_c > 1e-12 else 1.0
        return x * s, y * s

    def sample_bilerp(k: np.ndarray, u: float, v: float) -> float:
        gx = min(3.0, max(0.0, (u + 1.0) * 1.5))
        gy = min(3.0, max(0.0, (v + 1.0) * 1.5))
        i0 = min(2, int(math.floor(gx)))
        j0 = min(2, int(math.floor(gy)))
        fx, fy = gx - i0, gy - j0
        return (
            (k[j0, i0] * (1.0 - fx) + k[j0, i0 + 1] * fx) * (1.0 - fy)
            + (k[j0 + 1, i0] * (1.0 - fx) + k[j0 + 1, i0 + 1] * fx) * fy
        )

    eff_anti = 0.5 * (kernel - kernel[::-1, ::-1])
    fx = np.zeros(len(pts))
    fy = np.zeros(len(pts))
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            dx = pts[j, 0] - pts[i, 0]
            dy = pts[j, 1] - pts[i, 1]
            r = math.hypot(dx, dy)
            if 1e-9 < r < radius:
                w = window(r)
                u, v = disk_to_cube(dx, dy)
                fx[i] += 0.25 * w * sample_bilerp(eff_anti, u, v)
                fy[i] += 0.25 * w * sample_bilerp(eff_anti, v, u)

    probes = [[0.05, -0.07], [-0.11, 0.04], [0.14, 0.14]]
    return {
        "radius": radius,
        "window_samples": [window(r) for r in [0.0, 0.08, 0.15, 0.22]],
        "map_probes": probes,
        "map_outputs": [list(disk_to_cube(dx, dy)) for dx, dy in probes],
        "particles": pts.tolist(),
        "kernel": kernel.tolist(),
        "fx_anti": fx.tolist(),
        "fy_anti": fy.tolist(),
        "net_momentum_err": float(math.hypot(np.sum(fx), np.sum(fy))),
    }


def build_check30_realnvp_w2() -> dict[str, Any]:
    layers = [
        {"mask": 0, "wScale": 0.62, "bScale": -0.18, "wShift": 0.78, "bShift": 0.12, "biasPush": 0.48},
        {"mask": 1, "wScale": -0.54, "bScale": 0.14, "wShift": -0.92, "bShift": -0.08, "biasPush": -0.26},
        {"mask": 0, "wScale": 0.48, "bScale": 0.22, "wShift": -0.66, "bShift": 0.16, "biasPush": 0.34},
        {"mask": 1, "wScale": 0.58, "bScale": -0.12, "wShift": 0.84, "bShift": -0.14, "biasPush": -0.18},
    ]

    def st(ly: dict[str, Any], v: float) -> tuple[float, float]:
        s = 0.65 * math.tanh(ly["wScale"] * v + ly["bScale"])
        t = ly["wShift"] * math.tanh(0.85 * v + ly["bShift"]) + ly["biasPush"] * (v * v * 0.25)
        return s, t

    def fwd(z: list[float]) -> tuple[list[float], float]:
        x0, x1 = z[0], z[1]
        ld = 0.0
        for ly in layers:
            if ly["mask"] == 0:
                s, t = st(ly, x0)
                x1 = x1 * math.exp(s) + t
            else:
                s, t = st(ly, x1)
                x0 = x0 * math.exp(s) + t
            ld += s
        return [x0, x1], ld

    z0 = [0.65, -0.42]
    x0, ld_analytic = fwd(z0)
    eps = 1e-6
    xp, _ = fwd([z0[0] + eps, z0[1]])
    xm, _ = fwd([z0[0] - eps, z0[1]])
    yp, _ = fwd([z0[0], z0[1] + eps])
    ym, _ = fwd([z0[0], z0[1] - eps])
    J = np.array([
        [(xp[0] - xm[0]) / (2.0 * eps), (yp[0] - ym[0]) / (2.0 * eps)],
        [(xp[1] - xm[1]) / (2.0 * eps), (yp[1] - ym[1]) / (2.0 * eps)],
    ])
    ld_fd = float(math.log(abs(np.linalg.det(J))))

    a = np.array([-1.2, -0.4, 0.3, 0.9, 1.5, 2.1], dtype=np.float64)
    b = np.array([-0.8, -0.5, 0.1, 0.6, 1.2, 2.5], dtype=np.float64)
    w2 = float(math.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2)))

    return {
        "z0": z0,
        "x0": x0,
        "log_abs_det_j": ld_analytic,
        "log_abs_det_j_fd": ld_fd,
        "w2_samples_a": a.tolist(),
        "w2_samples_b": b.tolist(),
        "w2_exact": w2,
    }


def main() -> None:
    payload = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    payload["pbdl"] = {
        "burgers_adjoint": build_check27_burgers_adjoint(),
        "hig_svd": build_check28_hig_svd(),
        "cconv_momentum": build_check29_cconv(),
        "realnvp_w2": build_check30_realnvp_w2(),
    }
    FIXTURES_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Merged pbdl section (Checks 27..30) into {FIXTURES_PATH}")


if __name__ == "__main__":
    main()
