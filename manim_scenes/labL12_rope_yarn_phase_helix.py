from manim import *
import numpy as np


class RopeYarnPhaseHelix3D(ThreeDScene):
    """3D multi-frequency RoPE helices and YaRN slow-band wavelength stretching."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=65 * DEGREES, theta=-68 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[0.0, 8.0, 2.0],
            y_range=[-1.4, 1.4, 0.7],
            z_range=[-1.4, 1.4, 0.7],
            x_length=7.0,
            y_length=3.2,
            z_length=3.2,
            axis_config={"color": "#64748b", "stroke_width": 1.6},
        ).shift(DOWN * 0.55)

        x_lbl = Text("Position m (0 → 32k)", font_size=17, color="#94a3b8", weight=BOLD)
        x_lbl.move_to(axes.c2p(7.6, -1.65, -1.65))
        y_lbl = Text("cos(m·θ)", font_size=17, color="#94a3b8", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, -1.95, -0.25))
        z_lbl = Text("sin(m·θ)", font_size=17, color="#94a3b8", weight=BOLD)
        z_lbl.move_to(axes.c2p(-0.35, 0.0, 1.82))
        train_lbl = Text("L_train = 4k", font_size=16, color="#e2e8f0", weight=BOLD)
        train_lbl.move_to(axes.c2p(2.15, 0.0, 1.92))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl, train_lbl)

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

        # Glass boundary plane at X = 2.0 (L_train = 4k)
        train_plane = Surface(
            lambda u, v: axes.c2p(2.0, u, v),
            u_range=[-1.35, 1.35],
            v_range=[-1.35, 1.35],
            resolution=(4, 4),
            fill_color="#f8fafc",
            fill_opacity=0.14,
            stroke_color="#cbd5e1",
            stroke_width=1.0,
        )

        r_fast = 0.48
        r_slow = 1.10
        theta_train = 110.0 * DEGREES  # Slow band angle at X = 2.0 (4k)
        omega_slow = theta_train / 2.0
        omega_fast = 5.0 * TAU / 2.0  # 5 full coils in X in [0, 2.0]

        # Seen training sector [0, 110 deg] along X in [0, 2.0]
        seen_sector = Surface(
            lambda x, ang: axes.c2p(x, r_slow * np.cos(ang), r_slow * np.sin(ang)),
            u_range=[0.0, 2.0],
            v_range=[0.0, theta_train],
            resolution=(6, 10),
            fill_color="#10b981",
            fill_opacity=0.20,
            stroke_color="#34d399",
            stroke_width=0.4,
        )

        # Unseen OOD sector [110 deg, 360 deg] along X in [2.0, 8.0]
        ood_sector = Surface(
            lambda x, ang: axes.c2p(x, r_slow * np.cos(ang), r_slow * np.sin(ang)),
            u_range=[2.0, 8.0],
            v_range=[theta_train, TAU],
            resolution=(10, 14),
            fill_color="#ef4444",
            fill_opacity=0.18,
            stroke_color="#f87171",
            stroke_width=0.35,
        )

        self.add(train_plane, seen_sector, ood_sector)

        legend = VGroup(
            Text("Cyan: Fast Band (λ < 4k)", font_size=14, color="#38bdf8"),
            Text("Green/Red: Slow Band (λ > 4k)", font_size=14, color="#10b981"),
            Text("Plane: L_train = 4k", font_size=14, color="#cbd5e1"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).to_corner(DL, buff=0.26)
        self.add_fixed_in_frame_mobjects(legend)

        # Beat 1 (0.0-2.5s): Trace coaxial fast & slow helices from X = 0 to X = 2.0
        show_hud(
            "1. RoPE Inside Training Window (0 → 4k)",
            "Fast band completes 5 full coils while slow band sweeps only 110 deg",
            "#10b981",
        )

        fast_train = ParametricFunction(
            lambda x: axes.c2p(x, r_fast * np.cos(omega_fast * x), r_fast * np.sin(omega_fast * x)),
            t_range=[0.0, 2.0, 0.02],
            color="#38bdf8",
            stroke_width=3.2,
        )
        slow_train = ParametricFunction(
            lambda x: axes.c2p(x, r_slow * np.cos(omega_slow * x), r_slow * np.sin(omega_slow * x)),
            t_range=[0.0, 2.0, 0.04],
            color="#10b981",
            stroke_width=4.8,
        )

        self.play(Create(fast_train), Create(slow_train), run_time=2.0, rate_func=linear)
        self.wait(0.5)

        # Beat 2 (2.5-5.5s): Extend X = 2.0 -> 8.0 under Unscaled RoPE (slow enters red OOD sector)
        show_hud(
            "2. Unscaled RoPE Extrapolation (4k → 32k)",
            "Slow band drifts past 110 deg into unseen red OOD rotation phases",
            "#f87171",
        )

        fast_ext = ParametricFunction(
            lambda x: axes.c2p(x, r_fast * np.cos(omega_fast * x), r_fast * np.sin(omega_fast * x)),
            t_range=[2.0, 8.0, 0.025],
            color="#38bdf8",
            stroke_width=3.0,
        )
        slow_ood = ParametricFunction(
            lambda x: axes.c2p(x, r_slow * np.cos(omega_slow * x), r_slow * np.sin(omega_slow * x)),
            t_range=[2.0, 8.0, 0.05],
            color="#ef4444",
            stroke_width=5.2,
        )

        self.play(Create(fast_ext), Create(slow_ood), run_time=2.3, rate_func=smooth)
        self.wait(0.7)

        # Beat 3 (5.5-8.2s): Morph outer slow helix via YaRN ramp interpolation back inside [0, 110 deg]
        show_hud(
            "3. YaRN Frequency Ramp Interpolation",
            "Slow band is stretched back inside 110 deg while fast local band stays crisp",
            "#38bdf8",
        )

        # YaRN scales slow frequency by 1/4 so X in [0, 8.0] sweeps [0, 110 deg] smoothly
        omega_yarn = theta_train / 8.0
        slow_yarn_1 = ParametricFunction(
            lambda x: axes.c2p(x, r_slow * np.cos(omega_yarn * x), r_slow * np.sin(omega_yarn * x)),
            t_range=[0.0, 2.0, 0.04],
            color="#10b981",
            stroke_width=5.0,
        )
        slow_yarn_2 = ParametricFunction(
            lambda x: axes.c2p(x, r_slow * np.cos(omega_yarn * x), r_slow * np.sin(omega_yarn * x)),
            t_range=[2.0, 8.0, 0.05],
            color="#10b981",
            stroke_width=5.2,
        )
        self.play(
            Transform(slow_train, slow_yarn_1),
            Transform(slow_ood, slow_yarn_2),
            run_time=1.9,
            rate_func=smooth,
        )
        self.wait(0.8)

        # Beat 4 (8.2-9.0s): Retract extension smoothly for loop reset
        self.play(FadeOut(fast_ext), FadeOut(fast_train), FadeOut(slow_train), FadeOut(slow_ood), run_time=0.7)
        self.wait(0.1)
