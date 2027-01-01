from manim import *
import numpy as np


def shock_target(x: float) -> float:
    cliff = 1.0 / (1.0 + np.exp(-38.0 * (x - 0.38)))
    wake = 0.14 * np.sin(24.0 * (x - 0.38)) * np.exp(-3.5 * np.maximum(x - 0.38, 0.0)) * (x > 0.38)
    return float(0.15 + 0.72 * cliff + wake)


def rff_pred(x: float, sigma: float) -> float:
    # Smoothly sharpens from blurry low-freq sigmoid at sigma=0.5 to crisp shock + wake at sigma=5.5
    t = float(np.clip((sigma - 0.5) / 5.0, 0.0, 1.0))
    slope = 5.0 + 33.0 * (t ** 1.4)
    cliff = 1.0 / (1.0 + np.exp(-slope * (x - 0.38)))
    wake = t * 0.14 * np.sin(24.0 * (x - 0.38)) * np.exp(-3.5 * np.maximum(x - 0.38, 0.0)) * (x > 0.38)
    return float(0.15 + 0.72 * cliff + wake)


class RffHelixShockLift3D(ThreeDScene):
    """HD 3D Random Fourier Feature helix lifting a 1D coordinate to separate a sharp pressure shock."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=64 * DEGREES, theta=-55 * DEGREES, zoom=0.84)

        axes = ThreeDAxes(
            x_range=[0.0, 1.0, 0.25],
            y_range=[-1.2, 1.2, 0.6],
            z_range=[-1.2, 1.2, 0.6],
            x_length=5.2,
            y_length=3.3,
            z_length=3.3,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(LEFT * 1.15 + DOWN * 0.45)

        # Camera-facing (billboard) 3D axis labels placed in open dark space
        x_lbl = Text("Coord x", font_size=19, color="#e2e8f0", weight=BOLD)
        x_lbl.move_to(axes.c2p(1.16, -0.18, 0.0))
        y_lbl = Text("cos(2πσx)", font_size=19, color="#38bdf8", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, -1.65, 0.0))
        z_lbl = Text("sin(2πσx)", font_size=19, color="#c084fc", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.44))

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
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        # Fixed-frame lower-right 2D HUD inset for 1D pressure shock y(x)
        hud_bg = RoundedRectangle(
            corner_radius=0.12,
            width=3.65,
            height=2.45,
            fill_color="#0f172a",
            fill_opacity=0.90,
            stroke_color="#475569",
            stroke_width=1.6,
        ).to_corner(DR, buff=0.25)

        hud_axes = Axes(
            x_range=[0.0, 1.0, 0.5],
            y_range=[0.0, 1.15, 0.5],
            x_length=2.90,
            y_length=1.48,
            axis_config={"color": "#64748b", "stroke_width": 1.6, "include_tip": False},
        ).move_to(hud_bg.get_center() + DOWN * 0.16 + RIGHT * 0.04)

        hud_title = Text("1D Pressure Shock y(x)", font_size=15, color="#e2e8f0", weight=BOLD).next_to(
            hud_bg.get_top(), DOWN, buff=0.12
        )

        xs_dense = np.linspace(0.0, 1.0, 140)
        target_pts = [hud_axes.c2p(x, shock_target(x)) for x in xs_dense]
        target_curve = DashedVMobject(
            VMobject(color="#94a3b8", stroke_width=2.2).set_points_as_corners(target_pts),
            num_dashes=28,
        )

        self.add_fixed_in_frame_mobjects(hud_bg, hud_axes, hud_title, target_curve)

        # Flat 1D baseline interval on y=0, z=0
        flat_line = VMobject(color="#64748b", stroke_width=3.0).set_points_as_corners(
            [axes.c2p(x, 0.0, 0.0) for x in np.linspace(0.0, 1.0, 60)]
        )
        self.add(flat_line)

        sigma_tracker = ValueTracker(0.5)

        def build_helix(sigma_val: float, color):
            xs = np.linspace(0.0, 1.0, 260)
            pts = [
                axes.c2p(x, 0.85 * np.cos(TAU * sigma_val * x), 0.85 * np.sin(TAU * sigma_val * x))
                for x in xs
            ]
            return VMobject(color=color, stroke_width=4.2).set_points_as_corners(pts)

        def build_pred_2d(sigma_val: float, color):
            pts = [hud_axes.c2p(x, rff_pred(x, sigma_val)) for x in xs_dense]
            return VMobject(color=color, stroke_width=3.2).set_points_as_corners(pts)

        # Beat 1 (0.0 - 2.4s): Lift flat 1D interval into low-sigma orange arc + blurry inset
        show_hud(
            "Random Fourier Feature Lift γ(x) = [cos 2πσx, sin 2πσx]",
            "1. Low σ = 0.5: Slow Arc → Blurry Shock",
            "#fb923c",
        )
        helix_low = build_helix(0.5, "#f97316")
        pred_curve = build_pred_2d(0.5, "#f97316")
        self.add_fixed_in_frame_mobjects(pred_curve)

        plane_low = Surface(
            lambda u, v: axes.c2p(u, v, 0.15 * (u - 0.38) + 0.12 * v),
            u_range=[0.05, 0.95],
            v_range=[-1.05, 1.05],
            resolution=(8, 8),
            fill_color="#f97316",
            fill_opacity=0.22,
            stroke_color="#fdba74",
            stroke_width=0.5,
        )

        self.play(
            TransformFromCopy(flat_line, helix_low),
            Create(pred_curve),
            FadeIn(plane_low),
            run_time=1.6,
        )
        self.wait(0.8)

        # Beat 2 (2.4 - 5.8s): Wind sigma from 0.5 -> 5.5, coiling into a 5.5-turn sky-blue helix
        show_hud(
            "Random Fourier Feature Lift γ(x) = [cos 2πσx, sin 2πσx]",
            "2. Winding σ: 0.5 → 5.5 Separates Shock Neighbors",
            "#38bdf8",
        )

        self.remove(helix_low)
        helix_dyn = always_redraw(
            lambda: build_helix(
                sigma_tracker.get_value(),
                interpolate_color(ManimColor("#f97316"), ManimColor("#38bdf8"), (sigma_tracker.get_value() - 0.5) / 5.0),
            )
        )

        x_left, x_right = 0.36, 0.40
        ball_left = always_redraw(
            lambda: Sphere(radius=0.09, color="#f97316").set_color("#f97316").move_to(
                axes.c2p(
                    x_left,
                    0.85 * np.cos(TAU * sigma_tracker.get_value() * x_left),
                    0.85 * np.sin(TAU * sigma_tracker.get_value() * x_left),
                )
            )
        )
        ball_right = always_redraw(
            lambda: Sphere(radius=0.09, color="#22c55e").set_color("#22c55e").move_to(
                axes.c2p(
                    x_right,
                    0.85 * np.cos(TAU * sigma_tracker.get_value() * x_right),
                    0.85 * np.sin(TAU * sigma_tracker.get_value() * x_right),
                )
            )
        )

        self.add(helix_dyn, ball_left, ball_right)
        pred_mid = build_pred_2d(3.0, "#38bdf8")
        self.play(
            FadeOut(plane_low),
            sigma_tracker.animate.set_value(5.5),
            Transform(pred_curve, pred_mid),
            run_time=3.2,
            rate_func=smooth,
        )
        self.wait(0.2)

        # Beat 3 (5.8 - 8.5s): Sweep translucent purple readout plane + crisp 1D blue shock curve
        show_hud(
            "Random Fourier Feature Lift γ(x) = [cos 2πσx, sin 2πσx]",
            "3. RFF σ = 5.5: Tight 3D Helix → Sharp Shock & Wake",
            "#22c55e",
        )

        readout_plane = Surface(
            lambda u, v: axes.c2p(u, v, 0.25 * v - 0.15),
            u_range=[0.04, 0.96],
            v_range=[-1.05, 1.05],
            resolution=(8, 8),
            fill_color="#c084fc",
            fill_opacity=0.28,
            stroke_color="#e9d5ff",
            stroke_width=0.7,
        )
        pred_sharp = build_pred_2d(5.5, "#38bdf8")

        self.play(
            FadeIn(readout_plane),
            Transform(pred_curve, pred_sharp),
            run_time=1.8,
        )
        self.wait(0.9)
