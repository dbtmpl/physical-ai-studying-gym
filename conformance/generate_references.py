"""Python Reference Conformance Generator for Physical AI Studying Gym.

Generates deterministic ground-truth numerical reference fixtures across all 6
pillars using real scientific Python libraries:
  - NVIDIA PhysicsNeMo (PointwiseCalibrator split conformal)
  - cfd_lab (weighted_conformal, spatial_queries, globe_flare_hybrid)
  - drifting_gen (drift_gaussian_score, B_eff kernel ESS)
  - NVIDIA Warp (wp.HashGrid CPU kernel & 5x5x5 vs 3x3x3 cube-sphere geometry)
  - Google DeepMind MuJoCo (2-link planar manipulator M, bias, Jacobian)
  - SciPy / SymPy / scikit-learn / NumPy (PDEs, ODEs, DARE LQR, compressible CFD,
    Sod Riemann, Thwaites BL, Q4 FEM, Matérn-5/2 GP, Mohr, Newmark-beta,
    SO(3)/SLERP, SE(2) EKF & Pose-Graph GN, Hertz/Cattaneo-Mindlin, INT8 SQNR)

Run via:
  PYTHONPATH="$PHYSICSNEMO_SRC:$CFD_LAB_SRC:$DRIFTING_GEN_SRC" \\
    conformance/.venv/bin/python conformance/generate_references.py
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import physicsnemo
from physicsnemo.experimental.uq.conformal import AbsoluteErrorScore, PointwiseCalibrator
import scipy
from scipy import integrate, linalg, optimize, sparse, stats
from scipy.sparse import linalg as splinalg
from scipy.spatial.transform import Rotation, Slerp
import sklearn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
import sympy as sp
import torch
import warp as wp

from cfd_lab.globe_flare_hybrid import Rotor37IdealGasDecoder
from cfd_lab.spatial_queries import UniformHashGrid128
from cfd_lab.weighted_conformal import effective_sample_size, weighted_conformal_quantile
from drifting_gen.kernels import drift_gaussian_score, exp_anneal_sigma


OUT_PATH = Path(__file__).resolve().parent / "fixtures" / "references.json"


# ---------------------------------------------------------------------------
# Deterministic input-stream PRNG matching TS seeded test fixtures
# (Used ONLY to reconstruct identical synthetic input streams for TS functions
# that generate their own noisy inputs internally, e.g. SE(2) EKF / Pose-Graph)
# ---------------------------------------------------------------------------

def _mulberry32(seed: int):
    a_state = seed & 0xFFFFFFFF

    def js_imul(x: int, y: int) -> int:
        x32 = ctypes.c_int32(x & 0xFFFFFFFF).value
        y32 = ctypes.c_int32(y & 0xFFFFFFFF).value
        return ctypes.c_int32(x32 * y32).value

    def rng() -> float:
        nonlocal a_state
        a_state = (a_state + 0x6D2B79F5) & 0xFFFFFFFF
        a_s = ctypes.c_int32(a_state).value
        t = js_imul(a_s ^ (a_state >> 15), 1 | a_s)
        t_u = t & 0xFFFFFFFF
        t = (t + js_imul(t ^ (t_u >> 7), 61 | t)) ^ t
        t_u = t & 0xFFFFFFFF
        res = (t_u ^ (t_u >> 14)) & 0xFFFFFFFF
        return res / 4294967296.0

    return rng


def _seeded_normal(rng) -> float:
    u1 = max(1e-12, rng())
    u2 = rng()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _wrap_angle(rad: float) -> float:
    a = (rad + math.pi) % (2.0 * math.pi)
    if a < 0.0:
        a += 2.0 * math.pi
    return a - math.pi


# ---------------------------------------------------------------------------
# Warp CPU kernel for 5x5x5 HashGrid first-K negative-octant check
# ---------------------------------------------------------------------------

@wp.kernel
def _warp_hashgrid_first_k_kernel(
    grid: wp.uint64,
    pts: wp.array(dtype=wp.vec3),
    query_pt: wp.vec3,
    radius: float,
    max_k: int,
    out_indices: wp.array(dtype=int),
    out_count: wp.array(dtype=int),
):
    tid = wp.tid()
    if tid == 0:
        q = wp.hash_grid_query(grid, query_pt, radius)
        idx = int(0)
        cnt = int(0)
        while wp.hash_grid_query_next(q, idx):
            d = wp.length(pts[idx] - query_pt)
            if d <= radius:
                if cnt < max_k:
                    out_indices[cnt] = idx
                    cnt += 1
                else:
                    break
        out_count[0] = cnt


# ---------------------------------------------------------------------------
# Fixture Builders
# ---------------------------------------------------------------------------

def build_physicsnemo_conformal() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    cases = []
    for n_cal, alpha in [(120, 0.10), (50, 0.15)]:
        preds = rng.normal(0.0, 1.0, size=(n_cal, 1))
        errs = rng.gamma(shape=2.0, scale=0.05, size=(n_cal, 1))
        targets = preds + errs

        cal = PointwiseCalibrator(AbsoluteErrorScore(), alpha=alpha)
        for i in range(n_cal):
            cal.update(
                torch.tensor(preds[i], dtype=torch.float64),
                torch.tensor(targets[i], dtype=torch.float64),
            )
        predictor = cal.finalize()
        q_hat = float(predictor.thresholds.item())

        # Empirical coverage on 1000 held-out samples with same error law
        test_preds = rng.normal(0.0, 1.0, size=(1000, 1))
        test_targets = test_preds + rng.gamma(shape=2.0, scale=0.05, size=(1000, 1))
        cov_hits = 0
        for j in range(1000):
            lo, hi = predictor.predict_interval(torch.tensor(test_preds[j], dtype=torch.float64))
            if float(lo.item()) <= float(test_targets[j, 0]) <= float(hi.item()):
                cov_hits += 1
        covered = cov_hits / 1000.0

        cases.append({
            "n_cal": n_cal,
            "alpha": alpha,
            "residuals": errs[:, 0].tolist(),
            "q_hat": q_hat,
            "empirical_coverage": float(covered),
        })
    return {"cases": cases}


def build_weighted_conformal() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n_cal = 120
    xy = np.column_stack([
        rng.normal(0.0, 0.36, size=n_cal),
        rng.normal(0.0, 0.32, size=n_cal),
    ])
    # Matching TS residual structure: 0.045 + 0.16*r^2 + noise
    r2 = np.sum(xy**2, axis=1)
    residuals = 0.045 + 0.16 * r2 + 0.025 * np.abs(rng.normal(0.0, 1.0, size=n_cal))
    cloud = [{"x": float(xy[i, 0]), "y": float(xy[i, 1]), "residual": float(residuals[i])} for i in range(n_cal)]

    alpha = 0.10
    sigma_shift = 0.38
    cov = (sigma_shift**2) * np.eye(2)
    p_train = stats.multivariate_normal(mean=[0.0, 0.0], cov=cov)

    cases = []
    for name, tx, ty in [("finite_shift", 0.32, 0.18), ("abstain_inf", 1.80, 0.0)]:
        p_test = stats.multivariate_normal(mean=[tx, ty], cov=cov)
        # Exact density ratio p_test(x) / p_train(x) via scipy.stats.multivariate_normal
        log_ratio = np.clip(p_test.logpdf(xy) - p_train.logpdf(xy), -40.0, 40.0)
        cal_weights = np.exp(log_ratio)
        w_test = float(np.exp(min(40.0, p_test.logpdf([tx, ty]) - p_train.logpdf([tx, ty]))))

        scores_t = torch.tensor(residuals, dtype=torch.float64)
        weights_t = torch.tensor(cal_weights, dtype=torch.float64)
        q_hat = float(weighted_conformal_quantile(scores_t, weights_t, w_test, alpha).item())
        ess = effective_sample_size(weights_t)
        p_inf = w_test / (float(cal_weights.sum()) + w_test)

        cases.append({
            "name": name,
            "test_x": tx,
            "test_y": ty,
            "alpha": alpha,
            "sigma_shift": sigma_shift,
            "q_hat": None if math.isinf(q_hat) else q_hat,
            "is_inf": math.isinf(q_hat),
            "ess": ess,
            "test_mass_prob": p_inf,
            "fallback_triggered": ess < 30.0,
        })

    return {"cloud": cloud, "cases": cases}


def build_drifting_gen() -> dict[str, Any]:
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 0.8, size=(12, 2))
    y_pos = rng.normal([1.2, -0.4], 0.3, size=(16, 2))
    y_neg = x.copy()

    cases = []
    for sigma, mask_self in [(0.35, False), (0.35, True), (0.12, True)]:
        v = drift_gaussian_score(
            torch.tensor(x, dtype=torch.float64),
            torch.tensor(y_pos, dtype=torch.float64),
            torch.tensor(y_neg, dtype=torch.float64),
            sigma=sigma,
            mask_self=mask_self,
        )
        cases.append({
            "sigma": sigma,
            "mask_self": mask_self,
            "v_field": v.numpy().tolist(),
        })

    # B_eff(sigma) = B / (1 + rho_sigma^2)^D with rho_sigma = tanh(sigma^-2)
    s_sym = sp.Symbol("s", positive=True)
    B_sym, D_sym = sp.symbols("B D", positive=True)
    rho_expr = sp.tanh(1 / s_sym**2)
    beff_expr = B_sym / (1 + rho_expr**2) ** D_sym
    ess_cases = []
    for B_val, sig_val, D_val in [(256, 0.5, 2), (256, 1.5, 2), (256, 3.81, 24)]:
        rho_num = float(rho_expr.subs(s_sym, sig_val).evalf())
        beff_num = float(beff_expr.subs({B_sym: B_val, s_sym: sig_val, D_sym: D_val}).evalf())
        ess_cases.append({
            "B": B_val,
            "sigma": sig_val,
            "dim": D_val,
            "rho_sigma": rho_num,
            "b_eff": beff_num,
        })

    anneal_sigma = exp_anneal_sigma(step=8000, total_steps=16000, sigma_hi=4.0, sigma_lo=0.1, anneal_frac=0.8)
    return {
        "x": x.tolist(),
        "y_pos": y_pos.tolist(),
        "y_neg": y_neg.tolist(),
        "cases": cases,
        "ess_cases": ess_cases,
        "anneal_sigma_step8000": anneal_sigma,
    }


def build_spatial_queries_and_warp() -> dict[str, Any]:
    wp.init()
    radius = 1.0
    # Analytical 5x5x5 vs 3x3x3 cube-sphere fill fractions via SymPy
    r_sym = sp.Symbol("r", positive=True)
    v_sphere = sp.Rational(4, 3) * sp.pi * r_sym**3
    v_fine5 = (sp.Rational(5, 2) * r_sym) ** 3
    v_coarse3 = (3 * r_sym) ** 3
    fine5_fill = float((v_sphere / v_fine5).evalf())
    coarse3_fill = float((v_sphere / v_coarse3).evalf())
    rejection_ratio = float((v_coarse3 / v_fine5).evalf())

    # 3D uniform lattice inside [-1.6, 1.6]^3 to test cfd_lab UniformHashGrid128 & Warp wp.HashGrid
    grid_1d = np.linspace(-1.55, 1.55, 17)
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pts_3d = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float64)
    query_3d = np.array([[0.05, 0.05, 0.05]], dtype=np.float64)

    hg_fine5 = UniformHashGrid128(pts_3d, radius=radius, grid_dim=128, cell_size_factor=0.5)
    hg_coarse3 = UniformHashGrid128(pts_3d, radius=radius, grid_dim=128, cell_size_factor=1.0)
    unlim_5, lim_5, nbrs_5 = hg_fine5.query_counts_and_first_k(query_3d, max_points=32, return_neighbors=True)
    unlim_3, lim_3, _ = hg_coarse3.query_counts_and_first_k(query_3d, max_points=32, return_neighbors=False)

    assert nbrs_5 is not None
    picked_5 = pts_3d[nbrs_5[0]] - query_3d[0]
    bias_cfd_lab = picked_5.mean(axis=0)

    # Real NVIDIA Warp CPU HashGrid with cell_size = 0.5 * radius
    p_wp = wp.array(pts_3d.astype(np.float32), dtype=wp.vec3, device="cpu")
    wp_grid = wp.HashGrid(128, 128, 128, device="cpu")
    wp_grid.build(p_wp, radius=0.5 * radius)
    max_k = 32
    out_idx = wp.zeros(max_k, dtype=int, device="cpu")
    out_cnt = wp.zeros(1, dtype=int, device="cpu")
    wp.launch(
        _warp_hashgrid_first_k_kernel,
        dim=1,
        inputs=[
            wp_grid.id,
            p_wp,
            wp.vec3(float(query_3d[0, 0]), float(query_3d[0, 1]), float(query_3d[0, 2])),
            float(radius),
            max_k,
            out_idx,
            out_cnt,
        ],
        device="cpu",
    )
    cnt_wp = int(out_cnt.numpy()[0])
    idx_wp = out_idx.numpy()[:cnt_wp]
    bias_warp = (pts_3d[idx_wp] - query_3d[0]).mean(axis=0)

    return {
        "radius": radius,
        "fine5_fill_frac": fine5_fill,
        "coarse3_fill_frac": coarse3_fill,
        "rejection_ratio": rejection_ratio,
        "stencil_half_fine5": hg_fine5.stencil_half,
        "stencil_half_coarse3": hg_coarse3.stencil_half,
        "scan_unlimited_fine5": int(unlim_5[0]),
        "scan_unlimited_coarse3": int(unlim_3[0]),
        "empirical_scan_ratio": float(unlim_3[0] / max(1, unlim_5[0])),
        "cfd_lab_bias_3d": bias_cfd_lab.tolist(),
        "warp_version": wp.__version__,
        "warp_first_k_count": cnt_wp,
        "warp_bias_3d": bias_warp.tolist(),
    }


def build_scipy_foundations() -> dict[str, Any]:
    # 1. 1D Poisson -u'' = f on N=64 intervals (63 interior nodes) with scipy.sparse.linalg.spsolve
    n_int = 64
    n_in = n_int - 1
    dx = 1.0 / n_int
    inv_dx2 = 1.0 / (dx * dx)
    x0 = 0.42
    amp = 1.0
    u_left = 0.1
    u_right = -0.2
    sigma_dirac = 0.035

    x_in = np.arange(1, n_int) * dx
    rhs = (amp * 6.0) / (math.sqrt(2.0 * math.pi) * sigma_dirac) * np.exp(
        -0.5 * ((x_in - x0) / sigma_dirac) ** 2
    ) + amp * 2.5 * np.sin(7.0 * math.pi * x_in)

    b = rhs.copy()
    b[0] += inv_dx2 * u_left
    b[-1] += inv_dx2 * u_right
    diags = [
        np.full(n_in - 1, -inv_dx2),
        np.full(n_in, 2.0 * inv_dx2),
        np.full(n_in - 1, -inv_dx2),
    ]
    A_sp = sparse.diags(diags, offsets=[-1, 0, 1], format="csc")
    u_in = splinalg.spsolve(A_sp, b)
    u_full = np.concatenate([[u_left], u_in, [u_right]])

    # 2. Nonlinear pendulum via scipy.integrate.solve_ivp(..., method="DOP853")
    omega = 2.5
    q0, p0 = 1.1, 0.0
    dt = 0.01
    steps = 200
    t_end = dt * steps

    def pend_ode(_t, y):
        return [y[1], -(omega**2) * math.sin(y[0])]

    sol = integrate.solve_ivp(
        pend_ode,
        (0.0, t_end),
        [q0, p0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    q_ref, p_ref = float(sol.y[0, -1]), float(sol.y[1, -1])
    energy_ref = 0.5 * p0**2 + (omega**2) * (1.0 - math.cos(q0))

    # 3. 4x4 Discrete Algebraic Riccati Equation via scipy.linalg.solve_discrete_are
    dt_lqr = 0.02
    h2 = 0.5 * dt_lqr * dt_lqr
    A_di = np.array([
        [1.0, 0.0, dt_lqr, 0.0],
        [0.0, 1.0, 0.0, dt_lqr],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    B_di = np.array([
        [h2, 0.0],
        [0.0, h2],
        [dt_lqr, 0.0],
        [0.0, dt_lqr],
    ])
    Q_di = np.diag([4.0, 4.0, 1.4, 1.4])
    R_di = np.diag([0.5, 0.5])
    P_di = linalg.solve_discrete_are(A_di, B_di, Q_di, R_di)
    K_di = linalg.solve(R_di + B_di.T @ P_di @ B_di, B_di.T @ P_di @ A_di)

    mc, mp, l_cp, g_cp = 1.0, 0.2, 0.5, 9.81
    Ac = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -(mp / mc) * g_cp, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, ((mc + mp) * g_cp) / (mc * l_cp), 0.0],
    ])
    Bc = np.array([[0.0], [1.0 / mc], [0.0], [-1.0 / (mc * l_cp)]])
    A_cp = np.eye(4) + dt_lqr * Ac + 0.5 * (dt_lqr**2) * (Ac @ Ac)
    B_cp = dt_lqr * Bc + 0.5 * (dt_lqr**2) * (Ac @ Bc)
    Q_cp = np.diag([2.0, 0.4, 12.0, 1.0])
    R_cp = np.array([[0.2]])
    P_cp = linalg.solve_discrete_are(A_cp, B_cp, Q_cp, R_cp)
    K_cp = linalg.solve(R_cp + B_cp.T @ P_cp @ B_cp, B_cp.T @ P_cp @ A_cp)

    # 4. Hardware Roofline Ridge Points
    l4_ridge = 121e12 / 300e9
    h100_ridge = 989e12 / 3350e9

    return {
        "poisson_1d": {
            "x0": x0,
            "impulse_amp": amp,
            "u_left": u_left,
            "u_right": u_right,
            "mg_iter": 20,
            "u_exact": u_full.tolist(),
        },
        "pendulum_dop853": {
            "omega": omega,
            "q0": q0,
            "p0": p0,
            "dt": dt,
            "steps": steps,
            "q_final": q_ref,
            "p_final": p_ref,
            "energy": energy_ref,
        },
        "dare_4x4": {
            "dt": dt_lqr,
            "double_integrator": {
                "P": P_di.tolist(),
                "K": K_di.tolist(),
            },
            "cart_pole": {
                "P": P_cp.tolist(),
                "K": K_cp.tolist(),
            },
        },
        "roofline": {
            "l4_ridge": l4_ridge,
            "h100_ridge": h100_ridge,
            "l4_at_100": min(121.0, (100.0 * 300.0) / 1000.0),
            "h100_at_500": min(989.0, (500.0 * 3350.0) / 1000.0),
        },
    }


def build_cfd_references() -> dict[str, Any]:
    # 1. SymPy 2D Laplace Green's monopole & dipole + cfd_lab Rotor37IdealGasDecoder
    qx, qy, fx, fy, nx_s, ny_s, eps_s = sp.symbols("qx qy fx fy nx ny eps", real=True)
    rx, ry = qx - fx, qy - fy
    r_soft = sp.sqrt(rx**2 + ry**2 + eps_s**2)
    g_mono_sym = -sp.log(r_soft) / (2 * sp.pi)
    # Dipole: dG/dn_source = grad_source G_mono . n = -grad_target G_mono . n = (r . n) / (2 pi (r^2 + eps^2))
    g_dip_sym = sp.diff(g_mono_sym, fx) * nx_s + sp.diff(g_mono_sym, fy) * ny_s
    g_mono_fn = sp.lambdify((qx, qy, fx, fy, eps_s), g_mono_sym, "numpy")
    g_dip_fn = sp.lambdify((qx, qy, fx, fy, nx_s, ny_s, eps_s), sp.simplify(g_dip_sym), "numpy")

    eps_val = 0.02
    dipole_weight = 0.35
    # Generate sample boundary faces matching CadFace schema
    rng = np.random.default_rng(123)
    n_faces = 18
    thetas = np.linspace(0.0, 2.0 * np.pi, n_faces, endpoint=False)
    dth = (2.0 * np.pi) / n_faces
    faces = []
    for i, th0 in enumerate(thetas):
        th1 = th0 + dth
        x1, y1 = 0.4 * math.cos(th0), 0.15 * math.sin(th0)
        x2, y2 = 0.4 * math.cos(th1), 0.15 * math.sin(th1)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        nx_v, ny_v = dy / length, -dx / length
        strength = 0.6 + 0.8 * math.exp(-((mx + 0.25) / 0.25) ** 2)
        faces.append({
            "id": i,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "mx": mx, "my": my, "nx": nx_v, "ny": ny_v,
            "length": length, "strength": strength,
        })

    q_pt = [0.65, 0.35]
    mono_sum = sum(
        f["strength"] * f["length"] * float(g_mono_fn(q_pt[0], q_pt[1], f["mx"], f["my"], eps_val))
        for f in faces
    )
    dip_sum = sum(
        f["strength"] * f["length"] * float(g_dip_fn(q_pt[0], q_pt[1], f["mx"], f["my"], f["nx"], f["ny"], eps_val))
        for f in faces
    )
    total_pot = mono_sum + dipole_weight * dip_sum

    # Verify cfd_lab Rotor37IdealGasDecoder ideal-gas roundtrip
    dec = Rotor37IdealGasDecoder()
    p_train = rng.uniform(9e4, 1.8e5, size=(64, 1))
    t_train = rng.uniform(280.0, 360.0, size=(64, 1))
    d_train = p_train / (287.058 * t_train)
    train_dpt = np.hstack([d_train, p_train, t_train])
    dec.fit([train_dpt])
    rt_err = float(np.max(np.abs(dec.decode_np(dec.encode_np(train_dpt)) - train_dpt) / train_dpt))

    # 2. SymPy + scipy.optimize.brentq Area-Mach & Rankine-Hugoniot
    M_sym, g_sym = sp.symbols("M gamma", positive=True)
    area_expr = (1 / M_sym) * ((2 / (g_sym + 1)) * (1 + ((g_sym - 1) / 2) * M_sym**2)) ** ((g_sym + 1) / (2 * (g_sym - 1)))
    gamma_air = 1.4
    area_fn = sp.lambdify(M_sym, area_expr.subs(g_sym, gamma_air), "numpy")

    area_mach_cases = []
    for target_a in [1.5, 2.5, 4.0]:
        m_sub = optimize.brentq(lambda m: float(area_fn(m)) - target_a, 1e-4, 1.0 - 1e-9, xtol=1e-13)
        m_sup = optimize.brentq(lambda m: float(area_fn(m)) - target_a, 1.0 + 1e-9, 12.0, xtol=1e-13)
        area_mach_cases.append({
            "target_ratio": target_a,
            "m_subsonic": float(m_sub),
            "m_supersonic": float(m_sup),
        })

    # SymPy Rankine-Hugoniot expressions
    rho_ratio_expr = ((g_sym + 1) * M_sym**2) / (2 + (g_sym - 1) * M_sym**2)
    p_ratio_expr = 1 + (2 * g_sym / (g_sym + 1)) * (M_sym**2 - 1)
    t_ratio_expr = p_ratio_expr / rho_ratio_expr
    m2_expr = sp.sqrt((1 + ((g_sym - 1) / 2) * M_sym**2) / (g_sym * M_sym**2 - (g_sym - 1) / 2))
    p0_ratio_expr = (rho_ratio_expr ** (g_sym / (g_sym - 1))) * ((1 / p_ratio_expr) ** (1 / (g_sym - 1)))

    rh_cases = []
    for m1 in [1.6, 2.2, 3.0]:
        subs = {M_sym: m1, g_sym: gamma_air}
        rh_cases.append({
            "mach1": m1,
            "mach2": float(m2_expr.subs(subs).evalf()),
            "density_ratio": float(rho_ratio_expr.subs(subs).evalf()),
            "pressure_ratio": float(p_ratio_expr.subs(subs).evalf()),
            "temp_ratio": float(t_ratio_expr.subs(subs).evalf()),
            "stagnation_pressure_ratio": float(p0_ratio_expr.subs(subs).evalf()),
        })

    # 3. Analytical Poiseuille Parabola for D2Q9 LBM
    ny = 24
    tau = 0.85
    body_force_x = 6e-5
    nu_lbm = (1.0 / 3.0) * (tau - 0.5)
    y_bot, y_top = 0.5, ny - 1.5
    H = y_top - y_bot
    u_max_exact = (body_force_x * H * H) / (8.0 * nu_lbm)
    y_idx = np.arange(1, ny - 1, dtype=np.float64)
    u_poiseuille = (body_force_x / (2.0 * nu_lbm)) * (y_idx - y_bot) * (y_top - y_idx)

    # 4. Burgers Rankine-Hugoniot shock speed & Sod Shock-Tube exact Riemann via scipy.optimize.brentq
    u_L, u_R, x_jump, t_burgers = 1.2, 0.2, 0.2, 0.5
    burgers_speed = 0.5 * (u_L + u_R)
    burgers_x_shock = x_jump + burgers_speed * t_burgers

    # Exact Sod Riemann solver via scipy.optimize.brentq
    rho_L, u_L_sod, p_L = 1.0, 0.0, 1.0
    rho_R, u_R_sod, p_R = 0.125, 0.0, 0.1
    g = 1.4
    c_L = math.sqrt(g * p_L / rho_L)
    c_R = math.sqrt(g * p_R / rho_R)
    g1 = (g - 1.0) / (2.0 * g)
    g2 = (g + 1.0) / (2.0 * g)
    g3 = (2.0 * g) / (g - 1.0)
    g4 = 2.0 / (g - 1.0)
    g5 = 2.0 / (g + 1.0)
    g6 = (g - 1.0) / (g + 1.0)

    def f_wave(p, rho_k, p_k, c_k):
        if p > p_k:
            A = g5 / rho_k
            B = g6 * p_k
            return (p - p_k) * math.sqrt(A / (p + B))
        return g4 * c_k * ((p / p_k) ** g1 - 1.0)

    p_star = optimize.brentq(
        lambda p: f_wave(p, rho_L, p_L, c_L) + f_wave(p, rho_R, p_R, c_R) + (u_R_sod - u_L_sod),
        1e-5,
        2.0,
        xtol=1e-13,
    )
    u_star = 0.5 * (u_L_sod + u_R_sod) + 0.5 * (f_wave(p_star, rho_R, p_R, c_R) - f_wave(p_star, rho_L, p_L, c_L))
    s_shock = u_R_sod + c_R * math.sqrt(g2 * (p_star / p_R) + g1)
    c_star_L = c_L * ((p_star / p_L) ** g1)
    s_head = u_L_sod - c_L
    s_tail = u_star - c_star_L

    t_sod = 0.2
    x0_sod = 0.5
    x_sod = np.linspace(0.05, 0.95, 37)
    rho_sod, u_sod, p_sod = [], [], []
    for xi in x_sod:
        s = (xi - x0_sod) / t_sod
        if s <= u_star:
            if s <= s_head:
                rho_sod.append(rho_L); u_sod.append(u_L_sod); p_sod.append(p_L)
            elif s > s_tail:
                rho_sod.append(rho_L * (p_star / p_L) ** (1.0 / g)); u_sod.append(u_star); p_sod.append(p_star)
            else:
                u_fan = g5 * (c_L + 0.5 * (g - 1.0) * u_L_sod + s)
                c_fan = g5 * (c_L + 0.5 * (g - 1.0) * (u_L_sod - s))
                rho_sod.append(rho_L * (c_fan / c_L) ** g4)
                u_sod.append(u_fan)
                p_sod.append(p_L * (c_fan / c_L) ** g3)
        else:
            if s >= s_shock:
                rho_sod.append(rho_R); u_sod.append(u_R_sod); p_sod.append(p_R)
            else:
                pr = p_star / p_R
                rho_sod.append(rho_R * ((pr + g6) / (g6 * pr + 1.0)))
                u_sod.append(u_star)
                p_sod.append(p_star)

    # 5. Thwaites Howarth linear-deceleration separation via scipy.integrate.quad + brentq
    def thwaites_lambda(x_over_l: float) -> float:
        ue_x = 1.0 - x_over_l
        integral, _ = integrate.quad(lambda xi: (1.0 - xi) ** 5, 0.0, x_over_l, epsabs=1e-13, epsrel=1e-13)
        theta_sq_norm = 0.45 * integral / (ue_x**6)
        return -theta_sq_norm  # dUe/dx = -1

    x_sep_quad = optimize.brentq(lambda x: thwaites_lambda(x) + 0.09, 0.01, 0.30, xtol=1e-13)
    x_sep_closed = 1.0 - (2.2 ** (-1.0 / 6.0))

    return {
        "globe": {
            "faces": faces,
            "query": q_pt,
            "eps": eps_val,
            "dipole_weight": dipole_weight,
            "monopole_value": mono_sum,
            "dipole_value": dip_sum,
            "potential_value": total_pot,
            "rotor37_ideal_gas_rt_rel_err": rt_err,
        },
        "compressible": {
            "gamma": gamma_air,
            "area_mach_cases": area_mach_cases,
            "rankine_hugoniot_cases": rh_cases,
        },
        "poiseuille_d2q9": {
            "nx": 48,
            "ny": ny,
            "tau": tau,
            "body_force_x": body_force_x,
            "steps": 3200,
            "nu": nu_lbm,
            "u_max_exact": u_max_exact,
            "u_analytical": u_poiseuille.tolist(),
        },
        "burgers": {
            "u_L": u_L,
            "u_R": u_R,
            "x_jump": x_jump,
            "t_final": t_burgers,
            "shock_speed": burgers_speed,
            "x_shock": burgers_x_shock,
        },
        "sod_exact": {
            "t": t_sod,
            "gamma": g,
            "x": x_sod.tolist(),
            "p_star": float(p_star),
            "u_star": float(u_star),
            "shock_pos": float(x0_sod + s_shock * t_sod),
            "contact_pos": float(x0_sod + u_star * t_sod),
            "rho": rho_sod,
            "u": u_sod,
            "p": p_sod,
        },
        "thwaites_howarth": {
            "x_sep_quad": float(x_sep_quad),
            "x_sep_closed": float(x_sep_closed),
            "lambda_at_010": float(thwaites_lambda(0.10)),
        },
    }


def build_cad_and_solid_mechanics() -> dict[str, Any]:
    # 1. Q4 plane-stress 8x8 stiffness matrix via independent 2x2 Gauss-Legendre + eigvalsh
    E_q4, nu_q4, thick_q4, dx_q4, dy_q4 = 210000.0, 0.3, 2.0, 1.5, 1.0
    c = E_q4 / (1.0 - nu_q4 * nu_q4)
    D_mat = np.array([
        [c, c * nu_q4, 0.0],
        [c * nu_q4, c, 0.0],
        [0.0, 0.0, c * 0.5 * (1.0 - nu_q4)],
    ])
    gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
    K0 = np.zeros((8, 8), dtype=np.float64)
    det_j = 0.25 * dx_q4 * dy_q4
    for xi in gp:
        for eta in gp:
            dNdxi = np.array([-0.25 * (1 - eta), 0.25 * (1 - eta), 0.25 * (1 + eta), -0.25 * (1 + eta)])
            dNdeta = np.array([-0.25 * (1 - xi), -0.25 * (1 + xi), 0.25 * (1 + xi), 0.25 * (1 - xi)])
            B = np.zeros((3, 8), dtype=np.float64)
            for a in range(4):
                dNdx = dNdxi[a] * (2.0 / dx_q4)
                dNdy = dNdeta[a] * (2.0 / dy_q4)
                B[0, 2 * a] = dNdx
                B[1, 2 * a + 1] = dNdy
                B[2, 2 * a] = dNdy
                B[2, 2 * a + 1] = dNdx
            K0 += (B.T @ D_mat @ B) * det_j * thick_q4
    eig_q4 = np.linalg.eigvalsh(0.5 * (K0 + K0.T))

    # 2. Matérn-5/2 GP via sklearn + scipy.stats.norm Expected Improvement
    x_train = np.array([0.08, 0.24, 0.48, 0.68, 0.91])
    y_train = np.array([0.42, 0.29, 0.56, 0.24, 0.44])
    x_test = np.linspace(0.05, 0.95, 19)
    ls, sig_std, noise_var, xi_ei = 0.16, 0.35, 1e-7, 0.01

    kernel = ConstantKernel(sig_std**2, constant_value_bounds="fixed") * Matern(
        length_scale=ls, length_scale_bounds="fixed", nu=2.5
    )
    gp_model = GaussianProcessRegressor(kernel=kernel, alpha=noise_var, optimizer=None)
    gp_model.fit(x_train[:, None], y_train)
    mu_gp, std_gp = gp_model.predict(x_test[:, None], return_std=True)
    f_min = float(np.min(y_train))

    ei_gp = np.zeros_like(mu_gp)
    mask = std_gp > 1e-12
    imp = f_min - mu_gp[mask] - xi_ei
    z = imp / std_gp[mask]
    ei_gp[mask] = np.maximum(0.0, imp * stats.norm.cdf(z) + std_gp[mask] * stats.norm.pdf(z))

    # 3. Mohr's Circle & 3D von Mises via numpy.linalg.eigvalsh
    sxx, syy, txy, theta_deg, hydro_p, nu_m = 85.0, -35.0, 42.0, 30.0, 20.0, 0.3
    szz_base = nu_m * (sxx + syy)  # plane_strain
    sx_eff, sy_eff, sz_eff = sxx - hydro_p, syy - hydro_p, szz_base - hydro_p
    sigma_2d = np.array([[sx_eff, txy], [txy, sy_eff]])
    eig_2d = np.linalg.eigvalsh(sigma_2d)  # ascending
    sigma_3d = np.array([
        [sx_eff, txy, 0.0],
        [txy, sy_eff, 0.0],
        [0.0, 0.0, sz_eff],
    ])
    s_mean = np.trace(sigma_3d) / 3.0
    dev = sigma_3d - s_mean * np.eye(3)
    j2 = 0.5 * float(np.sum(dev * dev))
    von_mises = math.sqrt(3.0 * j2)
    th_rad = math.radians(theta_deg)
    n_vec = np.array([math.cos(th_rad), math.sin(th_rad)])
    m_vec = np.array([-math.sin(th_rad), math.cos(th_rad)])
    traction = sigma_2d @ n_vec
    sigma_n = float(n_vec @ traction)
    tau_n = float(m_vec @ traction)

    # 4. Timoshenko Cantilever Analytical Deflection (plane strain)
    L_c, h_c, E_c, nu_c, P_c = 100.0, 10.0, 210000.0, 0.499, 1000.0
    Ep = E_c / (1.0 - nu_c**2)
    I_c = (h_c**3) / 12.0
    G_c = E_c / (2.0 * (1.0 + nu_c))
    kappa_c = 5.0 / 6.0
    delta_timoshenko = (P_c * L_c**3) / (3.0 * Ep * I_c) + (P_c * L_c) / (kappa_c * G_c * h_c)

    # 5. Wierzbicki-Abramowicz (1983) super-folding crush mechanics
    b_w, t_w, sigma0_w, rho_w = 60.0, 1.5, 320.0, 7850.0
    mp_w = 0.25 * sigma0_w * t_w**2
    H_w = 0.99 * (b_w ** (2.0 / 3.0)) * (t_w ** (1.0 / 3.0))
    pm_kn = (13.06 * sigma0_w * (t_w ** (5.0 / 3.0)) * (b_w ** (1.0 / 3.0))) / 1000.0
    sea_w = pm_kn / (rho_w * 4.0 * (b_w * 1e-3) * (t_w * 1e-3))

    # 6. Newmark-beta (beta=1/4, gamma=1/2) 10-mass elastic wave chain via scipy.linalg.solve_banded
    n_mass, m_w, k_w, dt_w, steps_w = 10, 1.0, 400.0, 0.005, 100
    idx_m = np.arange(n_mass, dtype=np.float64)
    u = 0.08 * np.exp(-0.45 * (idx_m - 2.0) ** 2)
    v = np.where((idx_m >= 1) & (idx_m <= 3), 0.6 * np.exp(-0.5 * (idx_m - 2.0) ** 2), 0.0)

    # Stiffness matrix K_chain (fixed left wall, free right end)
    K_chain = np.diag(np.where(idx_m == n_mass - 1, k_w, 2.0 * k_w))
    for i in range(n_mass - 1):
        K_chain[i, i + 1] = -k_w
        K_chain[i + 1, i] = -k_w

    def wave_energy(u_vec, v_vec):
        return 0.5 * m_w * float(np.dot(v_vec, v_vec)) + 0.5 * float(u_vec @ K_chain @ u_vec)

    beta_nm, gamma_nm = 0.25, 0.5
    M_eff = m_w * np.eye(n_mass) + beta_nm * (dt_w**2) * K_chain
    # Banded representation (1 upper, 1 lower diagonal)
    ab = np.zeros((3, n_mass))
    ab[0, 1:] = np.diag(M_eff, 1)
    ab[1, :] = np.diag(M_eff, 0)
    ab[2, :-1] = np.diag(M_eff, -1)

    e0_wave = wave_energy(u, v)
    a_acc = -(K_chain @ u) / m_w
    for _ in range(steps_w):
        u_pred = u + dt_w * v + (dt_w**2) * (0.5 - beta_nm) * a_acc
        v_pred = v + dt_w * (1.0 - gamma_nm) * a_acc
        rhs = -(K_chain @ u_pred)
        a_next = linalg.solve_banded((1, 1), ab, rhs)
        u = u_pred + beta_nm * (dt_w**2) * a_next
        v = v_pred + gamma_nm * dt_w * a_next
        a_acc = a_next
    e_final_wave = wave_energy(u, v)

    return {
        "q4_stiffness": {
            "E": E_q4, "nu": nu_q4, "thickness": thick_q4, "dx": dx_q4, "dy": dy_q4,
            "K0": K0.tolist(),
            "eigenvalues": eig_q4.tolist(),
        },
        "matern52_gp": {
            "x_train": x_train.tolist(),
            "y_train": y_train.tolist(),
            "x_test": x_test.tolist(),
            "lengthscale": ls,
            "noise_var": noise_var,
            "signal_std": sig_std,
            "xi": xi_ei,
            "mean": mu_gp.tolist(),
            "std": std_gp.tolist(),
            "ei": ei_gp.tolist(),
            "log_marginal_likelihood": float(gp_model.log_marginal_likelihood_value_),
        },
        "mohr_circle": {
            "input": {
                "sigmaXx": sxx, "sigmaYy": syy, "tauXy": txy,
                "thetaDeg": theta_deg, "hydrostaticP": hydro_p,
                "mode": "plane_strain", "nu": nu_m,
            },
            "sigma1": float(eig_2d[1]),
            "sigma2": float(eig_2d[0]),
            "center": 0.5 * (sx_eff + sy_eff),
            "radius": 0.5 * float(eig_2d[1] - eig_2d[0]),
            "sigma_n": sigma_n,
            "tau_n": tau_n,
            "J2": j2,
            "von_mises": von_mises,
        },
        "timoshenko_cantilever": {
            "input": {
                "length": L_c, "thickness": h_c, "youngModulus": E_c,
                "nu": nu_c, "tipLoad": P_c, "nx": 12, "ny": 4,
            },
            "analytical_tip_deflection": delta_timoshenko,
        },
        "wierzbicki_crush": {
            "input": {
                "widthMm": b_w, "thicknessMm": t_w,
                "flowStressMpa": sigma0_w, "densityKgM3": rho_w,
            },
            "plastic_moment_mp": mp_w,
            "fold_half_wavelength_h": H_w,
            "mean_crush_force_kn": pm_kn,
            "sea_kj_per_kg": sea_w,
        },
        "wave_chain_newmark": {
            "input": {"numMasses": n_mass, "mass": m_w, "stiffness": k_w, "dt": dt_w, "steps": steps_w},
            "initial_energy": e0_wave,
            "final_energy": e_final_wave,
            "u_final": u.tolist(),
            "v_final": v.tolist(),
        },
    }


def build_robotics_and_edge() -> dict[str, Any]:
    # 1. scipy.spatial.transform.Rotation (ZYX Euler, Rodrigues, SLERP)
    phi, theta, psi = 0.42, -0.31, 1.15
    R_zyx = Rotation.from_euler("ZYX", [psi, theta, phi], degrees=False).as_matrix()

    rotvec = np.array([0.35, -0.62, 0.48])
    R_rod = Rotation.from_rotvec(rotvec).as_matrix()

    # Scalar-first [w, x, y, z] -> SciPy scalar-last [x, y, z, w]
    q0_wxyz = np.array([0.88, 0.25, -0.31, 0.26])
    q0_wxyz /= np.linalg.norm(q0_wxyz)
    q1_wxyz = np.array([-0.42, 0.65, 0.35, -0.52])  # negative dot -> shortest arc flips
    q1_wxyz /= np.linalg.norm(q1_wxyz)

    r_key = Rotation.from_quat([
        [q0_wxyz[1], q0_wxyz[2], q0_wxyz[3], q0_wxyz[0]],
        [q1_wxyz[1], q1_wxyz[2], q1_wxyz[3], q1_wxyz[0]],
    ])
    slerp = Slerp([0.0, 1.0], r_key)
    t_slerp = 0.37
    r_interp = slerp([t_slerp])[0]
    q_xyzw = r_interp.as_quat()
    q_slerp_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    R_slerp = r_interp.as_matrix()

    # 2. SE(2) EKF Joseph-update reference (using NumPy linear algebra)
    num_steps, dt = 42, 0.25
    sigma_v, sigma_w = 0.14, 0.08
    sigma_r, sigma_b = 0.12, 0.05
    update_stride, chi2_thresh = 2, 5.99146
    outlier_step, outlier_spike = 20, 2.6
    rng_ekf = _mulberry32(4501)

    landmarks = np.array([[1.5, 2.3], [4.4, 2.5], [4.6, -1.3], [1.4, -1.4]])
    true_pose = np.array([0.0, 0.0, 0.15])
    est_pose = np.array([0.0, 0.0, 0.15])
    P = np.diag([0.02, 0.02, 0.01])
    Rm = np.diag([sigma_r**2, sigma_b**2])

    sum_sq_err = 0.0
    rejected_count = 0
    max_nis = 0.0
    for k in range(num_steps):
        t_k = k * dt
        v_cmd = 1.25
        w_cmd = 0.58 * math.sin(0.32 * t_k) + 0.36
        true_pose = np.array([
            true_pose[0] + v_cmd * dt * math.cos(true_pose[2]),
            true_pose[1] + v_cmd * dt * math.sin(true_pose[2]),
            _wrap_angle(true_pose[2] + w_cmd * dt),
        ])
        v_meas = v_cmd + sigma_v * _seeded_normal(rng_ekf)
        w_meas = w_cmd + sigma_w * _seeded_normal(rng_ekf)

        c, s = math.cos(est_pose[2]), math.sin(est_pose[2])
        est_pose = np.array([
            est_pose[0] + v_meas * dt * c,
            est_pose[1] + v_meas * dt * s,
            _wrap_angle(est_pose[2] + w_meas * dt),
        ])
        F = np.array([[1.0, 0.0, -v_meas * dt * s], [0.0, 1.0, v_meas * dt * c], [0.0, 0.0, 1.0]])
        dt2 = dt * dt
        Q = np.array([
            [dt2 * c * c * sigma_v**2 + 1e-5, dt2 * c * s * sigma_v**2, 0.0],
            [dt2 * c * s * sigma_v**2, dt2 * s * s * sigma_v**2 + 1e-5, 0.0],
            [0.0, 0.0, dt2 * sigma_w**2 + 1e-6],
        ])
        P = F @ P @ F.T + Q

        if k % update_stride == 0:
            dists = np.linalg.norm(landmarks - true_pose[:2], axis=1)
            lm = landmarks[int(np.argmin(dists))]
            dx_t, dy_t = lm[0] - true_pose[0], lm[1] - true_pose[1]
            r_true = math.hypot(dx_t, dy_t)
            b_true = _wrap_angle(math.atan2(dy_t, dx_t) - true_pose[2])
            z_r = r_true + sigma_r * _seeded_normal(rng_ekf)
            z_b = _wrap_angle(b_true + sigma_b * _seeded_normal(rng_ekf))
            if k == outlier_step:
                z_r += outlier_spike
                z_b = _wrap_angle(z_b + 0.45)

            dx, dy = lm[0] - est_pose[0], lm[1] - est_pose[1]
            q_val = max(1e-6, dx * dx + dy * dy)
            r_hat = math.sqrt(q_val)
            b_hat = _wrap_angle(math.atan2(dy, dx) - est_pose[2])
            H = np.array([[-dx / r_hat, -dy / r_hat, 0.0], [dy / q_val, -dx / q_val, -1.0]])
            S = H @ P @ H.T + Rm
            nu = np.array([z_r - r_hat, _wrap_angle(z_b - b_hat)])
            nis = float(nu @ np.linalg.solve(S, nu))
            max_nis = max(max_nis, nis)
            if nis > chi2_thresh:
                rejected_count += 1
            else:
                K = np.linalg.solve(S.T, (P @ H.T).T).T
                est_pose = np.array([
                    est_pose[0] + K[0] @ nu,
                    est_pose[1] + K[1] @ nu,
                    _wrap_angle(est_pose[2] + K[2] @ nu),
                ])
                I_KH = np.eye(3) - K @ H
                P = I_KH @ P @ I_KH.T + K @ Rm @ K.T
                P = 0.5 * (P + P.T)

        pos_err = math.hypot(est_pose[0] - true_pose[0], est_pose[1] - true_pose[1])
        sum_sq_err += pos_err**2

    ekf_ref = {
        "final_est_pose": est_pose.tolist(),
        "final_P": P.tolist(),
        "rmse_pos_m": math.sqrt(sum_sq_err / num_steps),
        "rejected_count": rejected_count,
        "max_nis": max_nis,
    }

    # 3. 16-Pose Pose-Graph Gauss-Newton via scipy.linalg.solve
    coords_pg = np.array([
        [0.0, 0.0], [1.5, 0.0], [3.0, 0.0], [4.5, 0.0],
        [6.0, 0.0], [6.0, 1.33], [6.0, 2.67], [6.0, 4.0],
        [4.5, 4.0], [3.0, 4.0], [1.5, 4.0], [0.0, 4.0],
        [0.0, 3.0], [0.0, 2.0], [0.0, 1.0], [0.0, 0.35],
    ])
    n_poses = len(coords_pg)
    true_poses_pg = np.zeros((n_poses, 3))
    true_poses_pg[:, :2] = coords_pg
    for i in range(n_poses):
        nxt = coords_pg[(i + 1) % n_poses]
        true_poses_pg[i, 2] = math.atan2(nxt[1] - coords_pg[i, 1], nxt[0] - coords_pg[i, 0])

    def rel_2d(a, b):
        ca, sa = math.cos(a[2]), math.sin(a[2])
        dx, dy = b[0] - a[0], b[1] - a[1]
        return np.array([ca * dx + sa * dy, -sa * dx + ca * dy, _wrap_angle(b[2] - a[2])])

    def comp_2d(a, rel):
        ca, sa = math.cos(a[2]), math.sin(a[2])
        return np.array([a[0] + ca * rel[0] - sa * rel[1], a[1] + sa * rel[0] + ca * rel[1], _wrap_angle(a[2] + rel[2])])

    def solve_pg_case(enable_false_loop: bool, use_huber: bool):
        rng_pg = _mulberry32(4502)
        odom_poses = [true_poses_pg[0].copy()]
        edges = []
        for i in range(n_poses - 1):
            rt = rel_2d(true_poses_pg[i], true_poses_pg[i + 1])
            rn = np.array([
                rt[0] + 0.025 * _seeded_normal(rng_pg) + 0.03,
                rt[1] + 0.02 * _seeded_normal(rng_pg),
                _wrap_angle(rt[2] + 0.045 + 0.008 * _seeded_normal(rng_pg)),
            ])
            odom_poses.append(comp_2d(odom_poses[i], rn))
            edges.append((i, i + 1, rn, np.array([65.0, 65.0, 110.0])))

        edges.append((15, 0, rel_2d(true_poses_pg[15], true_poses_pg[0]), np.array([140.0, 140.0, 180.0])))
        if enable_false_loop:
            edges.append((4, 12, np.array([0.2, -0.15, math.pi]), np.array([160.0, 160.0, 140.0])))

        est = np.array(odom_poses, dtype=np.float64)
        dim = n_poses * 3
        huber_delta = 1.2
        costs = []
        for it in range(11):
            H = np.zeros((dim, dim), dtype=np.float64)
            b = np.zeros(dim, dtype=np.float64)
            cost = 0.0
            e0 = np.array([est[0, 0] - true_poses_pg[0, 0], est[0, 1] - true_poses_pg[0, 1], _wrap_angle(est[0, 2] - true_poses_pg[0, 2])])
            H[:3, :3] += 1e4 * np.eye(3)
            b[:3] += 1e4 * e0
            cost += 0.5 * 1e4 * float(np.dot(e0, e0))

            for fi, ti, meas, info in edges:
                xi, xj = est[fi], est[ti]
                ci, si = math.cos(xi[2]), math.sin(xi[2])
                dx, dy = xj[0] - xi[0], xj[1] - xi[1]
                err = np.array([ci * dx + si * dy - meas[0], -si * dx + ci * dy - meas[1], _wrap_angle(_wrap_angle(xj[2] - xi[2]) - meas[2])])
                mah_sq = float(np.sum(info * err * err))
                r_norm = math.sqrt(mah_sq)
                w = 1.0
                if use_huber and it > 0 and r_norm > huber_delta:
                    w = (huber_delta / r_norm) * min(1.0, (2.5 * huber_delta) / r_norm)
                cost += 0.5 * w * mah_sq
                A_j = np.array([[-ci, -si, -si * dx + ci * dy], [si, -ci, -ci * dx - si * dy], [0.0, 0.0, -1.0]])
                B_j = np.array([[ci, si, 0.0], [-si, ci, 0.0], [0.0, 0.0, 1.0]])
                W_mat = np.diag(w * info)
                i0, j0 = fi * 3, ti * 3
                b[i0 : i0 + 3] += A_j.T @ W_mat @ err
                b[j0 : j0 + 3] += B_j.T @ W_mat @ err
                H[i0 : i0 + 3, i0 : i0 + 3] += A_j.T @ W_mat @ A_j
                H[i0 : i0 + 3, j0 : j0 + 3] += A_j.T @ W_mat @ B_j
                H[j0 : j0 + 3, i0 : i0 + 3] += B_j.T @ W_mat @ A_j
                H[j0 : j0 + 3, j0 : j0 + 3] += B_j.T @ W_mat @ B_j

            H += 1e-6 * np.eye(dim)
            costs.append(cost)
            if it == 10:
                break
            delta_x = linalg.solve(H, -b, assume_a="sym")
            for p in range(n_poses):
                est[p, 0] += delta_x[p * 3]
                est[p, 1] += delta_x[p * 3 + 1]
                est[p, 2] = _wrap_angle(est[p, 2] + delta_x[p * 3 + 2])

        ate = math.sqrt(float(np.mean(np.sum((est[:, :2] - true_poses_pg[:, :2]) ** 2, axis=1))))
        return {
            "enable_false_loop_edge": enable_false_loop,
            "use_huber": use_huber,
            "est_poses": est.tolist(),
            "iteration_costs": costs,
            "ate_true_m": ate,
        }

    # 4. DeepMind MuJoCo 2-Link Planar Manipulator Dynamics
    mj_xml = """
    <mujoco model="two_link_planar">
      <option gravity="0 -9.81 0" integrator="Euler" timestep="0.001"/>
      <worldbody>
        <body name="link1" pos="0 0 0">
          <joint name="j1" type="hinge" axis="0 0 1" pos="0 0 0"/>
          <inertial pos="0.225 0 0" mass="2.0" diaginertia="0.005 0.035 0.035"/>
          <body name="link2" pos="0.45 0 0">
            <joint name="j2" type="hinge" axis="0 0 1" pos="0 0 0"/>
            <inertial pos="0.19 0 0" mass="1.5" diaginertia="0.003 0.018 0.018"/>
            <site name="ee" pos="0.38 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mj_model = mujoco.MjModel.from_xml_string(mj_xml)
    mj_data = mujoco.MjData(mj_model)
    ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee")

    mujoco_cases = []
    for q1, q2, qd1, qd2 in [(0.65, -0.85, 1.4, -2.1), (-0.4, 1.15, -0.9, 1.7)]:
        mj_data.qpos[:] = [q1, q2]
        mj_data.qvel[:] = [qd1, qd2]
        mujoco.mj_forward(mj_model, mj_data)
        M_mj = np.zeros((2, 2))
        mujoco.mj_fullM(mj_model, mj_data, M_mj)
        bias_mj = mj_data.qfrc_bias.copy()
        jacp = np.zeros((3, 2))
        jacr = np.zeros((3, 2))
        mujoco.mj_jacSite(mj_model, mj_data, jacp, jacr, ee_id)
        mujoco_cases.append({
            "q1": q1, "q2": q2, "qd1": qd1, "qd2": qd2,
            "M": M_mj.tolist(),
            "bias": bias_mj.tolist(),
            "J": jacp[:2, :].tolist(),
            "ee_pos": mj_data.site_xpos[ee_id][:2].tolist(),
        })

    # 5. Hertzian contact & Cattaneo-Mindlin partial slip
    fn_c, r_c, e_c, ft_c, mu_c = 18.0, 0.014, 420_000.0, 4.2, 0.55
    a_hertz = ((3.0 * fn_c * r_c) / (4.0 * e_c)) ** (1.0 / 3.0)
    delta_hertz = (a_hertz**2) / r_c
    p0_hertz = (3.0 * fn_c) / (2.0 * math.pi * a_hertz**2)
    stick_ratio = (1.0 - ft_c / (mu_c * fn_c)) ** (1.0 / 3.0)
    c_cm = a_hertz * stick_ratio
    q_r_half_c = mu_c * p0_hertz * (
        math.sqrt(1.0 - ((0.5 * c_cm) / a_hertz) ** 2)
        - stick_ratio * math.sqrt(1.0 - 0.5**2)
    )

    # 6. NumPy Affine INT8 Quantizer + SQNR (dB)
    rng_q = np.random.default_rng(2026)
    vals_q = rng_q.laplace(loc=0.0, scale=0.65, size=512)
    vals_q[[17, 89, 173, 261, 355, 449]] = [13.8, -15.4, 17.2, -12.9, 16.1, -18.0]
    clip_min, clip_max = -6.0, 8.5
    scale_q = (clip_max - clip_min) / 255.0
    zp_q = int(np.clip(np.round(-128.0 - clip_min / scale_q), -128, 127))
    q_int = np.clip(np.round(vals_q / scale_q + zp_q), -128, 127)
    dq_q = (q_int - zp_q) * scale_q
    mse_q = float(np.mean((vals_q - dq_q) ** 2))
    sqnr_q = float(10.0 * np.log10(np.sum(vals_q**2) / np.sum((vals_q - dq_q) ** 2)))
    clipped_q = int(np.sum((vals_q < clip_min) | (vals_q > clip_max)))

    return {
        "rotation_3d": {
            "euler_zyx": {"phi": phi, "theta": theta, "psi": psi, "R": R_zyx.tolist()},
            "rodrigues": {"phi": rotvec.tolist(), "R": R_rod.tolist()},
            "slerp": {
                "q0_wxyz": q0_wxyz.tolist(),
                "q1_wxyz": q1_wxyz.tolist(),
                "t": t_slerp,
                "q_wxyz": q_slerp_wxyz.tolist(),
                "R": R_slerp.tolist(),
            },
        },
        "se2_ekf": ekf_ref,
        "pose_graph_gn": [
            solve_pg_case(enable_false_loop=False, use_huber=False),
            solve_pg_case(enable_false_loop=True, use_huber=True),
        ],
        "mujoco_two_link": mujoco_cases,
        "hertz_cattaneo_mindlin": {
            "normal_force_n": fn_c,
            "radius_m": r_c,
            "effective_modulus_pa": e_c,
            "tangential_force_n": ft_c,
            "friction_mu": mu_c,
            "contact_radius_m": a_hertz,
            "indentation_depth_m": delta_hertz,
            "peak_pressure_pa": p0_hertz,
            "stick_radius_m": c_cm,
            "shear_traction_at_half_c": q_r_half_c,
        },
        "int8_quantizer": {
            "values": vals_q.tolist(),
            "clip_min": clip_min,
            "clip_max": clip_max,
            "scale": scale_q,
            "zero_point": zp_q,
            "mse": mse_q,
            "sqnr_db": sqnr_q,
            "clipped_count": clipped_q,
        },
    }


def main() -> None:
    versions = {
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sympy": sp.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "warp": wp.__version__,
        "physicsnemo": getattr(physicsnemo, "__version__", "2.4.0a0"),
        "cfd_lab": importlib.metadata.version("cfd_lab") if _has_dist("cfd_lab") else "0.0.1",
        "drifting_gen": "local",
    }

    payload = {
        "meta": {
            "versions": versions,
        },
        "physicsnemo_conformal": build_physicsnemo_conformal(),
        "weighted_conformal": build_weighted_conformal(),
        "drifting_gen": build_drifting_gen(),
        "spatial_queries_warp": build_spatial_queries_and_warp(),
        "scipy_foundations": build_scipy_foundations(),
        "cfd": build_cfd_references(),
        "cad_solid": build_cad_and_solid_mechanics(),
        "robotics_edge": build_robotics_and_edge(),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


def _has_dist(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
