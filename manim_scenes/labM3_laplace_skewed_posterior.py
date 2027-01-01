from manim import *
import numpy as np


class LaplaceSkewedPosterior3D(ThreeDScene):
    """HD 3D Laplace approximation fitting a symmetric Gaussian dome to a skewed logistic posterior."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-46 * DEGREES, zoom=0.84)

        axes = ThreeDAxes(
            x_range=[-2.2, 3.4, 1.4],
            y_range=[-2.2, 3.4, 1.4],
            z_range=[0.0, 1.15, 0.5],
            x_length=5.2,
            y_length=5.2,
            z_length=3.2,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 0.68)

        # Camera-facing (billboard) 3D axis labels placed in open space
        x_lbl = Text("Weight w₁", font_size=20, color="#38bdf8", weight=BOLD)
        x_lbl.move_to(axes.c2p(3.95, -0.35, 0.0))
        y_lbl = Text("Weight w₂", font_size=20, color="#38bdf8", weight=BOLD)
        y_lbl.move_to(axes.c2p(-0.45, -2.85, 0.0))
        z_lbl = Text("Posterior p(w | D)", font_size=20, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.28))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        # Clean HUD swap helper (always removes from both scene and fixed_in_frame list)
        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=25, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=18, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        # Prior: broad symmetric Gaussian centered at (0, 0)
        def prior_z(w1: float, w2: float) -> float:
            return float(0.88 * np.exp(-0.22 * (w1 * w1 + w2 * w2)))

        # Unnormalized log-posterior: Gaussian prior * logistic sigmoid likelihoods creating cliff near origin + heavy outer tail
        def log_post(w1: float, w2: float) -> float:
            lp_prior = -0.22 * (w1 * w1 + w2 * w2)
            s1 = -np.logaddexp(0.0, -(2.4 * w1 + 0.6 * w2 - 0.6))
            s2 = -np.logaddexp(0.0, -(0.6 * w1 + 2.4 * w2 - 0.6))
            s3 = -np.logaddexp(0.0, -(1.6 * w1 + 1.6 * w2 - 1.1))
            return float(lp_prior + s1 + s2 + s3)

        # Find w_MAP numerically on grid
        grid_w = np.linspace(-1.5, 3.0, 91)
        best_lp = -1e9
        w_map = np.array([1.0, 1.0])
        for a in grid_w:
            for b in grid_w:
                val = log_post(a, b)
                if val > best_lp:
                    best_lp = val
                    w_map = np.array([a, b])

        # Local numerical Hessian H = -nabla^2 ln p(w_MAP)
        eps = 1e-3
        f0 = log_post(w_map[0], w_map[1])
        h11 = -(log_post(w_map[0] + eps, w_map[1]) - 2 * f0 + log_post(w_map[0] - eps, w_map[1])) / (eps * eps)
        h22 = -(log_post(w_map[0], w_map[1] + eps) - 2 * f0 + log_post(w_map[0], w_map[1] - eps)) / (eps * eps)
        h12 = -(
            log_post(w_map[0] + eps, w_map[1] + eps)
            - log_post(w_map[0] + eps, w_map[1] - eps)
            - log_post(w_map[0] - eps, w_map[1] + eps)
            + log_post(w_map[0] - eps, w_map[1] - eps)
        ) / (4 * eps * eps)
        H_mat = np.array([[h11, h12], [h12, h22]])
        S_N = np.linalg.inv(H_mat)

        peak_h = 0.96

        def post_z(w1: float, w2: float) -> float:
            return float(peak_h * np.exp(log_post(w1, w2) - f0))

        def laplace_z(w1: float, w2: float) -> float:
            d = np.array([w1 - w_map[0], w2 - w_map[1]])
            return float(peak_h * np.exp(-0.5 * (d @ H_mat @ d)))

        prior_surf = Surface(
            lambda w1, w2: axes.c2p(w1, w2, prior_z(w1, w2)),
            u_range=[-2.0, 3.2],
            v_range=[-2.0, 3.2],
            resolution=(24, 24),
            fill_color="#1d4ed8",
            fill_opacity=0.52,
            stroke_color="#93c5fd",
            stroke_width=0.55,
        )

        # Orange sigmoid likelihood ramp sweeping across negative flank
        sigmoid_ramp = Surface(
            lambda w1, w2: axes.c2p(w1, w2, 0.85 / (1.0 + np.exp(-(1.8 * (w1 + w2) - 0.8)))),
            u_range=[-2.0, 3.2],
            v_range=[-2.0, 3.2],
            resolution=(14, 14),
            fill_color="#f97316",
            fill_opacity=0.30,
            stroke_color="#fdba74",
            stroke_width=0.5,
        )

        post_surf = Surface(
            lambda w1, w2: axes.c2p(w1, w2, post_z(w1, w2)),
            u_range=[-2.0, 3.2],
            v_range=[-2.0, 3.2],
            resolution=(24, 24),
            fill_color="#0284c7",
            fill_opacity=0.74,
            stroke_color="#7dd3fc",
            stroke_width=0.55,
        )

        # Beat 1 (0.0 - 2.5s): Prior -> sweep sigmoid ramp -> morph into asymmetric posterior
        show_hud(
            "Laplace Approximation: Local Gaussian at Peak Curvature",
            "1. True Logistic Posterior: Skewed & Non-Gaussian",
            "#38bdf8",
        )
        self.add(prior_surf)
        self.play(FadeIn(sigmoid_ramp), run_time=0.7)
        self.play(
            Transform(prior_surf, post_surf),
            FadeOut(sigmoid_ramp),
            run_time=1.4,
            rate_func=smooth,
        )
        self.wait(0.4)

        # Beat 2 (2.5 - 5.3s): Drop emerald Dot3D cleanly ON TOP of w_MAP + orthogonal orange osculating arcs
        show_hud(
            "Laplace Approximation: Local Gaussian at Peak Curvature",
            "2. Peak Curvature Hessian H = -∇² ln p(w_MAP)",
            "#fb923c",
        )

        dot_r = 0.09
        map_pt = axes.c2p(w_map[0], w_map[1], peak_h) + OUT * (dot_r + 0.04)
        map_dot = Dot3D(map_pt, radius=dot_r, color="#22c55e")
        map_lbl = Text("w_MAP", font_size=19, color="#4ade80", weight=BOLD)
        map_lbl.move_to(map_pt + OUT * 0.34 + RIGHT * 0.45)

        eigvals, eigvecs = np.linalg.eigh(H_mat)
        arc_ts = np.linspace(-0.85, 0.85, 44)
        arcs = VGroup()
        for k in range(2):
            vec = eigvecs[:, k]
            pts = []
            for t in arc_ts:
                w = w_map + t * vec
                z_val = peak_h * np.exp(-0.5 * eigvals[k] * t * t)
                pts.append(axes.c2p(w[0], w[1], z_val) + OUT * 0.05)
            arcs.add(VMobject(color="#fb923c", stroke_width=4.5).set_points_as_corners(pts))

        self.play(FadeIn(map_dot), run_time=0.7)
        self.add_fixed_orientation_mobjects(map_lbl)
        self.play(Create(arcs), run_time=1.5)
        self.wait(0.6)

        # Beat 3 (5.3 - 8.5s): Bloom symmetric purple wireframe Gaussian Surface + 2-sigma ellipse S_N = H^-1 on z=0
        show_hud(
            "Laplace Approximation: Local Gaussian at Peak Curvature",
            "3. Laplace Dome q(w) = N(w_MAP, H⁻¹): Tight Peak Fit, Tail Mismatch",
            "#c084fc",
        )

        laplace_surf = Surface(
            lambda w1, w2: axes.c2p(w1, w2, laplace_z(w1, w2) + 0.015),
            u_range=[-2.0, 3.2],
            v_range=[-2.0, 3.2],
            resolution=(22, 22),
            fill_color="#9333ea",
            fill_opacity=0.34,
            stroke_color="#e9d5ff",
            stroke_width=1.05,
        )

        # 2-sigma covariance ellipse of S_N = H^-1 on z = 0
        s_vals, s_vecs = np.linalg.eigh(S_N)
        ts_e = np.linspace(0, TAU, 80)
        ell_pts = []
        for t in ts_e:
            offset = 2.0 * (
                np.sqrt(s_vals[0]) * np.cos(t) * s_vecs[:, 0]
                + np.sqrt(s_vals[1]) * np.sin(t) * s_vecs[:, 1]
            )
            w = w_map + offset
            ell_pts.append(axes.c2p(w[0], w[1], 0.01))
        cov_ellipse = VMobject(color="#c084fc", stroke_width=4.0).set_points_smoothly(ell_pts)

        drop_line = DashedLine(
            axes.c2p(w_map[0], w_map[1], peak_h),
            axes.c2p(w_map[0], w_map[1], 0.01),
            color="#22c55e",
            stroke_width=2.2,
        )

        self.play(FadeIn(laplace_surf), Create(drop_line), Create(cov_ellipse), run_time=2.0)
        self.wait(1.0)
