from manim import *
import numpy as np


class GaussianSliceVsShadow3D(ThreeDScene):
    """HD 3D correlated bivariate Gaussian contrasting marginal shadow projection with Schur conditional slice."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-52 * DEGREES, zoom=0.84)

        axes = ThreeDAxes(
            x_range=[-3.0, 3.0, 1.5],
            y_range=[-3.0, 3.0, 1.5],
            z_range=[0.0, 1.15, 0.5],
            x_length=5.2,
            y_length=5.2,
            z_length=3.2,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 0.65)

        # Camera-facing (billboard) 3D axis labels placed in open space
        x_lbl = Text("Altitude x₁", font_size=20, color="#38bdf8", weight=BOLD)
        x_lbl.move_to(axes.c2p(3.55, -0.40, 0.0))
        y_lbl = Text("Drift x₂", font_size=20, color="#fb923c", weight=BOLD)
        y_lbl.move_to(axes.c2p(-0.30, -3.55, 0.0))
        z_lbl = Text("Density p(x₁, x₂)", font_size=20, color="#e2e8f0", weight=BOLD)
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
            t = Text(title_str, font_size=26, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        rho = 0.70
        inv_1m = 1.0 / (1.0 - rho * rho)

        def joint_z(x1: float, x2: float) -> float:
            q = (x1 * x1 - 2.0 * rho * x1 * x2 + x2 * x2) * inv_1m
            return float(0.95 * np.exp(-0.5 * q))

        # 3D Gaussian surface (sits cleanly above z = 0)
        gauss_surf = Surface(
            lambda x1, x2: axes.c2p(x1, x2, joint_z(x1, x2)),
            u_range=[-2.8, 2.8],
            v_range=[-2.8, 2.8],
            resolution=(24, 24),
            fill_color="#2563eb",
            fill_opacity=0.66,
            stroke_color="#94a3b8",
            stroke_width=0.55,
        )

        # 1-sigma and 2-sigma contour ellipses on z = 0
        def contour_ellipse(radius: float, color: str):
            a = radius * np.sqrt(1.0 + rho)
            b = radius * np.sqrt(1.0 - rho)
            ang = 45.0 * DEGREES
            ts = np.linspace(0, TAU, 80)
            pts = []
            for t in ts:
                u, v = a * np.cos(t), b * np.sin(t)
                x1 = u * np.cos(ang) - v * np.sin(ang)
                x2 = u * np.sin(ang) + v * np.cos(ang)
                pts.append(axes.c2p(x1, x2, 0.01))
            return VMobject(color=color, stroke_width=2.2).set_points_smoothly(pts)

        ell_1 = contour_ellipse(1.0, "#60a5fa")
        ell_2 = contour_ellipse(2.0, "#3b82f6")

        # Vertical back-wall grid at x2 = 3.0
        back_wall = Surface(
            lambda x1, z: axes.c2p(x1, 3.0, z),
            u_range=[-3.0, 3.0],
            v_range=[0.0, 1.08],
            resolution=(6, 4),
            fill_color="#1e293b",
            fill_opacity=0.32,
            stroke_color="#475569",
            stroke_width=0.7,
        )

        self.add(gauss_surf, ell_1, ell_2, back_wall)

        # Beat 1 (0.0 - 2.6s): Project slate rays parallel to x2 onto back wall -> wide dashed marginal
        show_hud(
            "Correlated 2D Gaussian (ρ = 0.70): Shadow vs. Slice",
            "1. Marginal p(x₁): Full Shadow Projection (σ² = 1.00)",
            "#cbd5e1",
        )

        xs = np.linspace(-2.9, 2.9, 100)
        marg_pts = [axes.c2p(x1, 2.97, 0.68 * np.exp(-0.5 * x1 * x1)) for x1 in xs]
        marg_curve = DashedVMobject(
            VMobject(color="#cbd5e1", stroke_width=3.8).set_points_as_corners(marg_pts),
            num_dashes=30,
        )

        ray_xs = [-1.6, -0.8, 0.0, 0.8, 1.6]
        rays = VGroup(
            *[
                Line(
                    axes.c2p(rx, rho * rx, joint_z(rx, rho * rx) + 0.02),
                    axes.c2p(rx, 2.97, 0.68 * np.exp(-0.5 * rx * rx)),
                    color="#94a3b8",
                    stroke_width=1.8,
                    stroke_opacity=0.75,
                )
                for rx in ray_xs
            ]
        )

        self.play(Create(rays), Create(marg_curve), run_time=1.8)
        self.wait(0.8)

        # Beat 2 (2.6 - 5.8s): Sweep translucent orange cutting plane to x2 = 1.0 + purple intersection bell
        show_hud(
            "Correlated 2D Gaussian (ρ = 0.70): Shadow vs. Slice",
            "2. Slicing at x₂ = 1.0 Carves a Shifted, Narrower Bell",
            "#fb923c",
        )

        cut_plane_start = Surface(
            lambda x1, z: axes.c2p(x1, -2.5, z),
            u_range=[-3.0, 3.0],
            v_range=[0.0, 1.08],
            resolution=(4, 4),
            fill_color="#f97316",
            fill_opacity=0.28,
            stroke_color="#fdba74",
            stroke_width=0.9,
        )
        cut_plane_end = Surface(
            lambda x1, z: axes.c2p(x1, 1.0, z),
            u_range=[-3.0, 3.0],
            v_range=[0.0, 1.08],
            resolution=(4, 4),
            fill_color="#f97316",
            fill_opacity=0.28,
            stroke_color="#fdba74",
            stroke_width=0.9,
        )

        slice_raw_pts = [axes.c2p(x1, 1.0, joint_z(x1, 1.0)) + OUT * 0.03 for x1 in xs]
        slice_raw = VMobject(color="#c084fc", stroke_width=6.0).set_points_as_corners(slice_raw_pts)

        # Renormalized conditional p(x1 | x2 = 1): mean = rho = 0.70, var = 1 - rho^2 = 0.51
        cond_var = 1.0 - rho * rho
        cond_peak = 0.68 / np.sqrt(cond_var)  # ~0.952
        slice_norm_pts = [
            axes.c2p(x1, 1.0, cond_peak * np.exp(-0.5 * ((x1 - rho) ** 2) / cond_var)) + OUT * 0.03
            for x1 in xs
        ]
        slice_norm = VMobject(color="#c084fc", stroke_width=6.0).set_points_as_corners(slice_norm_pts)

        self.play(FadeOut(rays), FadeIn(cut_plane_start), run_time=0.5)
        self.play(Transform(cut_plane_start, cut_plane_end), run_time=1.1, rate_func=smooth)
        self.play(Create(slice_raw), run_time=0.7)
        self.play(Transform(slice_raw, slice_norm), run_time=0.9, rate_func=smooth)

        # Beat 3 (5.8 - 8.5s): Glide purple copy onto back wall beside dashed marginal shadow
        show_hud(
            "Correlated 2D Gaussian (ρ = 0.70): Shadow vs. Slice",
            "3. Conditional p(x₁ | x₂ = 1): Shifted Mean & σ² = 1 - ρ² = 0.51",
            "#c084fc",
        )

        wall_cond_pts = [
            axes.c2p(x1, 2.95, cond_peak * np.exp(-0.5 * ((x1 - rho) ** 2) / cond_var))
            for x1 in xs
        ]
        wall_cond = VMobject(color="#c084fc", stroke_width=5.5).set_points_as_corners(wall_cond_pts)

        shift_arrow = Arrow3D(
            axes.c2p(0.0, 2.92, 0.74),
            axes.c2p(rho, 2.92, 0.74),
            color="#22c55e",
        )

        self.play(
            TransformFromCopy(slice_raw, wall_cond),
            FadeIn(shift_arrow),
            run_time=1.5,
            rate_func=smooth,
        )
        self.wait(1.0)
