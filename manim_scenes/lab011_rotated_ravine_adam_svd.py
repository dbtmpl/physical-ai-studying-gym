from manim import *
import numpy as np


class RotatedRavineAdamSvd3D(ThreeDScene):
    """HD 3D rotated stiff loss canyon contrasting GD, diagonal Adam, and SVD/HIG preconditioning."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-44 * DEGREES, zoom=0.78)

        axes = ThreeDAxes(
            x_range=[-2.4, 2.4, 1.2],
            y_range=[-2.4, 2.4, 1.2],
            z_range=[0.0, 4.4, 1.4],
            x_length=5.0,
            y_length=5.0,
            z_length=3.0,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 1.08)

        # Camera-facing (billboard) 3D axis labels placed in open dark space
        x_lbl = Text("State x₁", font_size=20, color="#38bdf8", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.85, -0.35, 0.0))
        y_lbl = Text("State x₂", font_size=20, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(-0.40, -2.95, 0.0))
        z_lbl = Text("Loss L(x)", font_size=20, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 5.15))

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
            s = Text(sub_str, font_size=18, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        phi_rad = 36.0 * DEGREES
        c, s = np.cos(phi_rad), np.sin(phi_rad)
        R = np.array([[c, s], [-s, c]])  # rotates world (x1, x2) into canyon (u_slow, u_steep)
        lam_slow = 0.22
        lam_steep = 3.52  # 16:1 curvature ratio
        H = R.T @ np.diag([lam_slow, lam_steep]) @ R

        z_lift = 0.12

        def loss_tilted(x1: float, x2: float) -> float:
            u = c * x1 + s * x2
            v = -s * x1 + c * x2
            return float(min(z_lift + 0.5 * (lam_slow * u * u + lam_steep * v * v), 3.35))

        def loss_iso(x1: float, x2: float) -> float:
            return float(min(z_lift + 0.5 * 0.72 * (x1 * x1 + x2 * x2), 3.35))

        tilted_surf = Surface(
            lambda x1, x2: axes.c2p(x1, x2, loss_tilted(x1, x2)),
            u_range=[-2.2, 2.2],
            v_range=[-2.2, 2.2],
            resolution=(22, 22),
            fill_color="#1e40af",
            fill_opacity=0.64,
            stroke_color="#94a3b8",
            stroke_width=0.55,
        )

        iso_surf = Surface(
            lambda x1, x2: axes.c2p(x1, x2, loss_iso(x1, x2)),
            u_range=[-2.2, 2.2],
            v_range=[-2.2, 2.2],
            resolution=(22, 22),
            fill_color="#0ea5e9",
            fill_opacity=0.64,
            stroke_color="#bae6fd",
            stroke_width=0.55,
        )

        star_r = 0.09
        star_pt = axes.c2p(0.0, 0.0, z_lift) + OUT * (star_r + 0.03)
        star_dot = Dot3D(star_pt, radius=star_r, color="#22c55e")
        star_lbl = Text("x*", font_size=19, color="#4ade80", weight=BOLD)
        star_lbl.move_to(axes.c2p(0.32, 0.25, z_lift + 0.48))

        self.add(tilted_surf, star_dot)
        self.add_fixed_orientation_mobjects(star_lbl)

        # Simulate GD (oscillating wall-to-wall) and Diagonal Adam (axis-aligned stair-step deflection)
        x0 = np.array([-1.9, 1.3], dtype=float)
        ball_r = 0.09
        ball_offset = OUT * (ball_r + 0.03)
        path_offset = OUT * 0.04

        # GD with lr near stability limit 2/lam_steep ~ 0.568 -> lr = 0.525 causes sharp wall-to-wall zig-zag
        x_gd = x0.copy()
        gd_raw = [axes.c2p(x_gd[0], x_gd[1], loss_tilted(x_gd[0], x_gd[1]))]
        for _ in range(18):
            g = H @ x_gd
            x_gd = x_gd - 0.525 * g
            gd_raw.append(axes.c2p(x_gd[0], x_gd[1], loss_tilted(x_gd[0], x_gd[1])))

        # Diagonal Adam
        x_ad = x0.copy()
        m = np.zeros(2)
        v = np.zeros(2)
        ad_raw = [axes.c2p(x_ad[0], x_ad[1], loss_tilted(x_ad[0], x_ad[1]))]
        for t in range(1, 20):
            g = H @ x_ad
            m = 0.55 * m + 0.45 * g
            v = 0.85 * v + 0.15 * (g * g)
            m_hat = m / (1.0 - 0.55 ** t)
            v_hat = v / (1.0 - 0.85 ** t)
            x_ad = x_ad - 0.24 * m_hat / (np.sqrt(v_hat) + 1e-6)
            ad_raw.append(axes.c2p(x_ad[0], x_ad[1], loss_tilted(x_ad[0], x_ad[1])))

        gd_path = VMobject(color="#ef4444", stroke_width=3.8).set_points_as_corners([pt + path_offset for pt in gd_raw])
        ad_path = VMobject(color="#f97316", stroke_width=3.8).set_points_as_corners([pt + path_offset for pt in ad_raw])

        gd_ball_path = VMobject().set_points_as_corners([pt + ball_offset for pt in gd_raw])
        ad_ball_path = VMobject().set_points_as_corners([pt + ball_offset for pt in ad_raw])

        gd_ball = Sphere(radius=ball_r, color="#ef4444").set_color("#ef4444").move_to(gd_raw[0] + ball_offset)
        ad_ball = Sphere(radius=ball_r, color="#f97316").set_color("#f97316").move_to(ad_raw[0] + ball_offset)

        # Surface-hugging axis-aligned orange cross at Adam start so it never stabs through the canyon wall
        arm_d = np.linspace(-0.42, 0.42, 12)
        cross_h = VMobject(color="#fb923c", stroke_width=3.2).set_points_as_corners(
            [axes.c2p(x0[0] + d, x0[1], loss_tilted(x0[0] + d, x0[1])) + OUT * 0.06 for d in arm_d]
        )
        cross_v = VMobject(color="#fb923c", stroke_width=3.2).set_points_as_corners(
            [axes.c2p(x0[0], x0[1] + d, loss_tilted(x0[0], x0[1] + d)) + OUT * 0.06 for d in arm_d]
        )
        adam_cross = VGroup(cross_h, cross_v)

        leg = VGroup(
            Text("GD: wall-to-wall ricochet", font_size=16, color="#ef4444"),
            Text("Adam: axis-aligned deflection", font_size=16, color="#f97316"),
            Text("GN / HIG: direct radial descent", font_size=16, color="#22c55e"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).to_corner(DR, buff=0.30)
        self.add_fixed_in_frame_mobjects(leg)

        # Beat 1 (0.0 - 3.2s): Release GD and Adam from (-1.9, 1.3)
        show_hud(
            "Tilted Stiff Ravine (φ = 36°): Coupled Physical Scales",
            "1. GD Ricochets & Diagonal Adam Deflects Off the 36° Trench",
            "#fb923c",
        )
        self.add(gd_ball, ad_ball)
        self.play(
            FadeIn(adam_cross),
            Create(gd_path, rate_func=linear),
            Create(ad_path, rate_func=linear),
            MoveAlongPath(gd_ball, gd_ball_path, rate_func=linear),
            MoveAlongPath(ad_ball, ad_ball_path, rate_func=linear),
            run_time=2.8,
        )
        self.wait(0.4)

        # Beat 2 (3.2 - 6.4s): Draw purple eigenvector arrows + transform tilted canyon into isotropic bowl
        show_hud(
            "Tilted Stiff Ravine (φ = 36°): Coupled Physical Scales",
            "2. SVD / HIG Preconditioning: Rotate R(36°) + Rescale Σ⁻¹/²",
            "#38bdf8",
        )

        eig_slow = Arrow3D(
            axes.c2p(0, 0, z_lift) + OUT * 0.20,
            axes.c2p(1.5 * c, 1.5 * s, loss_tilted(1.5 * c, 1.5 * s)) + OUT * 0.20,
            color="#c084fc",
        )
        eig_steep = Arrow3D(
            axes.c2p(0, 0, z_lift) + OUT * 0.20,
            axes.c2p(-0.9 * s, 0.9 * c, loss_tilted(-0.9 * s, 0.9 * c)) + OUT * 0.20,
            color="#c084fc",
        )

        self.play(
            FadeOut(gd_path),
            FadeOut(ad_path),
            FadeOut(gd_ball),
            FadeOut(ad_ball),
            FadeOut(adam_cross),
            FadeIn(eig_slow),
            FadeIn(eig_steep),
            run_time=0.9,
        )
        self.play(
            Transform(tilted_surf, iso_surf),
            run_time=2.0,
            rate_func=smooth,
        )
        self.wait(0.3)

        # Beat 3 (6.4 - 9.0s): Roll emerald GN/HIG sphere straight down radial line into x*, morph back
        show_hud(
            "Tilted Stiff Ravine (φ = 36°): Coupled Physical Scales",
            "3. Preconditioned GN / HIG Rolls Straight Into x*",
            "#22c55e",
        )
        gn_r = 0.10
        gn_offset = OUT * (gn_r + 0.03)
        ts = np.linspace(0.0, 1.0, 26)
        iso_gn_raw = [
            axes.c2p((1.0 - t) * x0[0], (1.0 - t) * x0[1], loss_iso((1.0 - t) * x0[0], (1.0 - t) * x0[1]))
            for t in ts
        ]
        tilted_gn_raw = [
            axes.c2p((1.0 - t) * x0[0], (1.0 - t) * x0[1], loss_tilted((1.0 - t) * x0[0], (1.0 - t) * x0[1]))
            for t in ts
        ]
        gn_path = VMobject(color="#22c55e", stroke_width=4.5).set_points_as_corners([pt + path_offset for pt in iso_gn_raw])
        gn_path_tilted = VMobject(color="#22c55e", stroke_width=4.5).set_points_as_corners(
            [pt + path_offset for pt in tilted_gn_raw]
        )
        gn_ball_path = VMobject().set_points_as_corners([pt + gn_offset for pt in iso_gn_raw])
        gn_ball = Sphere(radius=gn_r, color="#22c55e").set_color("#22c55e").move_to(iso_gn_raw[0] + gn_offset)

        tilted_back = Surface(
            lambda x1, x2: axes.c2p(x1, x2, loss_tilted(x1, x2)),
            u_range=[-2.2, 2.2],
            v_range=[-2.2, 2.2],
            resolution=(22, 22),
            fill_color="#1e40af",
            fill_opacity=0.64,
            stroke_color="#94a3b8",
            stroke_width=0.55,
        )

        self.add(gn_ball)
        self.play(
            Create(gn_path),
            MoveAlongPath(gn_ball, gn_ball_path),
            run_time=1.0,
            rate_func=smooth,
        )
        self.play(
            Transform(tilted_surf, tilted_back),
            Transform(gn_path, gn_path_tilted),
            FadeOut(eig_slow),
            FadeOut(eig_steep),
            run_time=0.9,
            rate_func=smooth,
        )
        self.wait(0.8)
