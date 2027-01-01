from manim import *
import numpy as np


class Se3GravityTiltDrift3D(ThreeDScene):
    """HD 3D gravity-tilt coupling during VIO camera blackout causing cubic lateral position drift."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=65 * DEGREES, theta=-56 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[0, 6.0, 1.5],
            y_range=[-1.5, 3.0, 1.5],
            z_range=[-1.2, 2.2, 1.0],
            x_length=5.8,
            y_length=4.4,
            z_length=3.0,
            axis_config={"color": "#64748b", "stroke_width": 2.2},
        ).shift(DOWN * 0.65 + LEFT * 0.30)

        # Camera-facing (billboard) 3D axis labels in open dark space
        x_lbl = Text("x (forward)", font_size=19, color="#cbd5e1", weight=BOLD)
        x_lbl.move_to(axes.c2p(6.45, -0.25, 0.0))
        y_lbl = Text("y (lateral)", font_size=19, color="#cbd5e1", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.25, 3.35, 0.0))
        z_lbl = Text("z (up)", font_size=19, color="#cbd5e1", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.48))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        # Clean fixed-in-frame HUD helper (removes from both scene and fixed-in-frame list)
        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=26, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.09)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        # Blackout zone floor slab x in [1.4, 5.6] on z = -1.0 (cleanly below trajectories and ellipsoids)
        blackout_slab = Surface(
            lambda u, v: axes.c2p(u, v, -1.0),
            u_range=[1.4, 5.6],
            v_range=[-1.3, 2.8],
            resolution=(4, 4),
            fill_color="#ef4444",
            fill_opacity=0.14,
            stroke_color="#f87171",
            stroke_width=0.8,
        )
        blackout_lbl = Text("Red floor: Camera Blackout Zone", font_size=15, color="#f87171")
        blackout_lbl.to_corner(DR, buff=0.25)
        self.add(blackout_slab)
        self.add_fixed_in_frame_mobjects(blackout_lbl)

        def make_triad(pos_xyz, roll_rad: float, body_color: str) -> Group:
            p0 = axes.c2p(*pos_xyz)
            c, s = np.cos(roll_rad), np.sin(roll_rad)
            dx = np.array([0.45, 0.0, 0.0])
            dy = np.array([0.0, 0.45 * c, 0.45 * s])
            dz = np.array([0.0, -0.45 * s, 0.45 * c])
            ax_x = Line3D(p0, axes.c2p(*(pos_xyz + dx)), color=body_color, thickness=0.025)
            ax_y = Line3D(p0, axes.c2p(*(pos_xyz + dy)), color=body_color, thickness=0.025)
            ax_z = Line3D(p0, axes.c2p(*(pos_xyz + dz)), color=body_color, thickness=0.025)
            hub = Sphere(radius=0.075, color=body_color).set_color(body_color).move_to(p0)
            return Group(ax_x, ax_y, ax_z, hub)

        # Beat 1: Straight level flight x: 0.2 -> 1.4
        show_hud(
            "3D Gravity-Tilt Coupling & Cubic VIO Blackout Drift",
            "1. Camera locked: true +g z_world cancels subtracted −g z_est",
            "#38bdf8",
        )
        start_pos = np.array([0.2, 0.0, 0.6])
        entry_pos = np.array([1.4, 0.0, 0.6])
        true_path_pre = Line3D(axes.c2p(*start_pos), axes.c2p(*entry_pos), color="#cbd5e1", thickness=0.022)
        true_triad = make_triad(start_pos, 0.0, "#e2e8f0")
        est_triad = make_triad(start_pos, 0.0, "#34d399")
        true_triad_entry = make_triad(entry_pos, 0.0, "#e2e8f0")
        est_triad_entry = make_triad(entry_pos, 0.0, "#34d399")

        g_up = Arrow3D(
            axes.c2p(*entry_pos),
            axes.c2p(*(entry_pos + np.array([0.0, 0.0, 0.95]))),
            color="#38bdf8",
            thickness=0.022,
            height=0.18,
            base_radius=0.05,
        )
        g_down = Arrow3D(
            axes.c2p(*entry_pos),
            axes.c2p(*(entry_pos + np.array([0.0, 0.0, -0.95]))),
            color="#94a3b8",
            thickness=0.022,
            height=0.18,
            base_radius=0.05,
        )

        self.play(FadeIn(true_triad), FadeIn(est_triad), run_time=0.6)
        self.play(
            Create(true_path_pre),
            Transform(true_triad, true_triad_entry),
            Transform(est_triad, est_triad_entry),
            run_time=1.0,
            rate_func=linear,
        )
        self.play(FadeIn(g_up), FadeIn(g_down), run_time=0.6)

        # Beat 2: Enter blackout -> gyro bias tilts frame -> gravity leak -> cubic lateral drift
        show_hud(
            "3D Gravity-Tilt Coupling & Cubic VIO Blackout Drift",
            "2. Blackout drift: Δp_g = (1/6) g b_g Δt³   (2σ ESKF ellipsoids)",
            "#f87171",
        )
        leak_badge = Text("Gravity leak: Δa_y = g·b_g·Δt   (blue +g, orange −g_est, red residual)", font_size=15, color="#fb923c")
        leak_badge.to_corner(DL, buff=0.25)
        self.add_fixed_in_frame_mobjects(leak_badge)

        # True straight path during blackout
        true_end_pos = np.array([5.4, 0.0, 0.6])
        true_path_post = Line3D(axes.c2p(*entry_pos), axes.c2p(*true_end_pos), color="#94a3b8", thickness=0.022)
        true_triad_end = make_triad(true_end_pos, 0.0, "#e2e8f0")

        # Cubic belief curve y(s) = 2.45 * s^3 for s in [0, 1] over x in [1.4, 5.4]
        s_vals = np.linspace(0.0, 1.0, 48)
        cubic_pts = [axes.c2p(1.4 + 4.0 * s, 2.45 * (s ** 3), 0.6 - 0.15 * (s ** 2)) for s in s_vals]
        belief_curve = VMobject(color="#f87171", stroke_width=4.5)
        belief_curve.set_points_smoothly(cubic_pts)

        # Tilted drone & vector triangle at end of blackout
        end_pos = np.array([5.4, 2.45, 0.45])
        tilt_rad = 22.0 * DEGREES
        tilted_triad = make_triad(end_pos, tilt_rad, "#f87171")

        # Gravity vector triangle at end_pos: +g z_world (blue up), -g z_est (orange tilted), horizontal leak (coral)
        g_len = 1.05
        p_end = axes.c2p(*end_pos)
        p_top = axes.c2p(*(end_pos + np.array([0.0, 0.0, g_len])))
        leak_tip = end_pos + np.array([0.0, g_len * np.sin(tilt_rad) * 1.45, 0.0])
        p_leak = axes.c2p(*leak_tip)

        vec_true_up = Arrow3D(p_end, p_top, color="#38bdf8", thickness=0.022, height=0.18, base_radius=0.05)
        vec_est_sub = Arrow3D(p_top, p_leak, color="#fb923c", thickness=0.022, height=0.18, base_radius=0.05)
        vec_leak = Arrow3D(p_end, p_leak, color="#f87171", thickness=0.030, height=0.22, base_radius=0.065)

        # Three swelling 2-sigma ESKF covariance ellipsoids along the belief curve
        ellipsoids = Group()
        for frac, rx, ry, rz in [(0.38, 0.16, 0.24, 0.14), (0.68, 0.26, 0.44, 0.22), (0.96, 0.36, 0.68, 0.28)]:
            cx = 1.4 + 4.0 * frac
            cy = 2.45 * (frac ** 3)
            cz = 0.6 - 0.15 * (frac ** 2)
            ell = Surface(
                lambda u, v, cx=cx, cy=cy, cz=cz, rx=rx, ry=ry, rz=rz: axes.c2p(
                    cx + rx * np.sin(u) * np.cos(v),
                    cy + ry * np.sin(u) * np.sin(v),
                    cz + rz * np.cos(u),
                ),
                u_range=[0.05, PI - 0.05],
                v_range=[0, TAU],
                resolution=(10, 16),
                fill_color="#fb923c",
                fill_opacity=0.20,
                stroke_color="#fdba74",
                stroke_width=0.4,
            )
            ellipsoids.add(ell)

        self.play(
            FadeOut(g_up),
            FadeOut(g_down),
            Create(true_path_post),
            Transform(true_triad, true_triad_end),
            Create(belief_curve),
            Transform(est_triad, tilted_triad),
            FadeIn(ellipsoids),
            run_time=2.8,
            rate_func=smooth,
        )
        self.play(Create(vec_true_up), Create(vec_est_sub), Create(vec_leak), run_time=1.0)
        self.wait(1.4)

        # Beat 3: Clean reset for seamless loop
        self.remove(leak_badge)
        self.remove_fixed_in_frame_mobjects(leak_badge)
        self.play(
            FadeOut(true_path_pre),
            FadeOut(true_path_post),
            FadeOut(belief_curve),
            FadeOut(ellipsoids),
            FadeOut(vec_true_up),
            FadeOut(vec_est_sub),
            FadeOut(vec_leak),
            FadeOut(true_triad),
            FadeOut(est_triad),
            run_time=1.0,
        )
        self.wait(0.3)
