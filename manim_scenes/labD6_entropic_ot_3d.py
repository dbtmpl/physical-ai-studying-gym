from manim import *
import numpy as np


def binary_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


class EntropicOTBowl3D(ThreeDScene):
    """HD 3D visualization contrasting flat linear OT (tau = 0), warm Entropic OT (tau = 0.45), and cooled OT (tau = 0.12)."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES, zoom=0.82)

        # Keep z_range strictly >= 0 so the (x, y) base plane and axes sit cleanly BELOW every surface!
        axes = ThreeDAxes(
            x_range=[0.0, 1.0, 0.5],
            y_range=[0.0, 1.0, 0.5],
            z_range=[0.0, 2.2, 0.5],
            x_length=4.6,
            y_length=4.6,
            z_length=3.2,
            axis_config={"color": "#94a3b8", "stroke_width": 2.4},
        ).shift(DOWN * 0.85)

        # Birkhoff slice [0, 1]^2 base square at z = 0
        base_corners = [
            axes.c2p(0.0, 0.0, 0.0),
            axes.c2p(1.0, 0.0, 0.0),
            axes.c2p(1.0, 1.0, 0.0),
            axes.c2p(0.0, 1.0, 0.0),
        ]
        base_square = Polygon(
            *base_corners,
            color="#334155",
            fill_color="#1e293b",
            fill_opacity=0.28,
            stroke_width=1.8,
        )

        # Camera-facing (billboard) 3D axis labels so text is NEVER sideways or upside down
        x_lbl = Text("P(A0 → B0)", font_size=22, color="#60a5fa", weight=BOLD)
        x_lbl.move_to(axes.c2p(1.18, -0.10, 0.0))
        y_lbl = Text("P(A1 → B1)", font_size=22, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(1.32, 0.52, -0.05))
        z_lbl = Text("Objective", font_size=22, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.38))

        c0_dot = Dot3D(axes.c2p(0.0, 0.0, 0.0), radius=0.075, color="#22c55e")
        c1_dot = Dot3D(axes.c2p(1.0, 1.0, 0.0), radius=0.075, color="#22c55e")
        c0_lbl = Text("Corner Π₁", font_size=17, color="#4ade80")
        c0_lbl.move_to(axes.c2p(-0.16, -0.14, 0.0))
        c1_lbl = Text("Corner Π₂", font_size=17, color="#4ade80")
        c1_lbl.move_to(axes.c2p(1.16, 1.12, 0.0))

        self.add(axes, base_square, c0_dot, c1_dot)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl, c0_lbl, c1_lbl)

        # Helper to cleanly swap fixed-in-frame HUD headers (MUST call self.remove so old text never falls into 3D!)
        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=28, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.22)
            s = Text(sub_str, font_size=20, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        def obj_val(u: float, v: float, tilt: float, tau: float) -> float:
            # Shifted cleanly above z = 0.25 so the entire surface floats above the base plane
            linear = 1.10 + tilt * (u - 0.5) + tilt * (v - 0.5)
            ent = binary_entropy(u) + binary_entropy(v)  # in [0, 2*ln(2) ~ 1.386]
            return float(np.clip(linear - tau * (ent - 1.386), 0.18, 2.12))

        def make_surface(tilt: float, tau: float, fill_color: str):
            def fn(u, v):
                return axes.c2p(u, v, obj_val(u, v, tilt, tau))

            return Surface(
                fn,
                u_range=[0.04, 0.96],
                v_range=[0.04, 0.96],
                resolution=(22, 22),
                fill_color=fill_color,
                fill_opacity=0.80,
                stroke_color="#cbd5e1",
                stroke_width=0.55,
            )

        marble_r = 0.11

        def opt_coords(tilt: float, tau: float):
            if tau <= 1e-4:
                p = 0.04 if tilt > 0 else 0.96
            else:
                p = 1.0 / (1.0 + np.exp(tilt / tau))
                p = float(np.clip(p, 0.04, 0.96))
            z = obj_val(p, p, tilt, tau)
            # Place marble cleanly ON TOP of surface (+OUT * (radius + 0.03) in world space)
            surf_pt = axes.c2p(p, p, z)
            marble_pt = surf_pt + OUT * (marble_r + 0.03)
            base_pt = axes.c2p(p, p, 0.0)
            return marble_pt, surf_pt, base_pt

        # Beat 1: Flat tilted tray (tau = 0, tilt = +0.75 -> corner Π₁)
        show_hud(
            "1. Linear OT (τ = 0): Flat Tilted Tray",
            "Minimum locks onto sharp corner Π₁: zero gradient for small shifts",
            "#fb923c",
        )
        surf = make_surface(0.75, 0.0, "#2563eb")
        m_pt, s_pt, b_pt = opt_coords(0.75, 0.0)
        marble = Sphere(radius=marble_r, color="#f97316").set_color("#f97316")
        marble.move_to(m_pt)
        drop_line = DashedLine(b_pt, s_pt, color="#f97316", stroke_width=2.2)

        self.play(Create(surf), FadeIn(marble), Create(drop_line), run_time=1.0)
        self.wait(0.7)

        # Beat 2: Tilt reverses across a distance tie -> marble snaps discontinuously to Π₂
        show_hud(
            "2. Crossing a Distance Tie (τ = 0)",
            "Minimum snaps abruptly from Π₁ to Π₂ (discontinuous jump)",
            "#f87171",
        )
        surf_neg = make_surface(-0.75, 0.0, "#2563eb")
        m_pt2, s_pt2, b_pt2 = opt_coords(-0.75, 0.0)
        drop_line2 = DashedLine(b_pt2, s_pt2, color="#f97316", stroke_width=2.2)
        self.play(
            Transform(surf, surf_neg),
            marble.animate.move_to(m_pt2),
            Transform(drop_line, drop_line2),
            run_time=0.85,
            rate_func=rush_into,
        )
        self.wait(0.8)

        # Beat 3: Subtracting τH(P) bends flat tray into smooth strictly convex bowl (tau = 0.45)
        show_hud(
            "3. Entropic OT (τ = 0.45): Smooth Convex Bowl",
            "Subtracting τH(P) lifts the edges -> unique smooth interior minimum",
            "#38bdf8",
        )
        bowl_neg = make_surface(-0.75, 0.45, "#0ea5e9")
        m_pt3, s_pt3, b_pt3 = opt_coords(-0.75, 0.45)
        drop_line3 = DashedLine(b_pt3, s_pt3, color="#f97316", stroke_width=2.2)
        self.play(
            Transform(surf, bowl_neg),
            marble.animate.move_to(m_pt3),
            Transform(drop_line, drop_line3),
            run_time=1.2,
        )
        self.wait(0.5)

        # Beat 4: Tilt smoothly through tie (0.0 -> +0.75) -> marble glides continuously through (0.5, 0.5)
        show_hud(
            "4. Smooth Glide Across the Tie (τ = 0.45)",
            "At an exact tie the bowl settles at (0.5, 0.5) -> finite gradients",
            "#34d399",
        )
        bowl_tie = make_surface(0.0, 0.45, "#0ea5e9")
        m_tie, s_tie, b_tie = opt_coords(0.0, 0.45)
        drop_tie = DashedLine(b_tie, s_tie, color="#f97316", stroke_width=2.2)
        self.play(
            Transform(surf, bowl_tie),
            marble.animate.move_to(m_tie),
            Transform(drop_line, drop_tie),
            run_time=1.1,
            rate_func=smooth,
        )
        self.wait(0.5)

        bowl_pos = make_surface(0.75, 0.45, "#0ea5e9")
        m_pos, s_pos, b_pos = opt_coords(0.75, 0.45)
        drop_pos = DashedLine(b_pos, s_pos, color="#f97316", stroke_width=2.2)
        self.play(
            Transform(surf, bowl_pos),
            marble.animate.move_to(m_pos),
            Transform(drop_line, drop_pos),
            run_time=1.0,
            rate_func=smooth,
        )

        # Beat 5: Cooling temperature τ = 0.45 -> 0.12 tightens Cost Gap back toward corner Π₁
        show_hud(
            "5. Cooling Temperature (τ = 0.45 → 0.12)",
            "Flatter bowl pulls minimum back toward corner Π₁, shrinking Cost Gap",
            "#a78bfa",
        )
        bowl_cool = make_surface(0.75, 0.12, "#6366f1")
        m_cool, s_cool, b_cool = opt_coords(0.75, 0.12)
        drop_cool = DashedLine(b_cool, s_cool, color="#f97316", stroke_width=2.2)
        self.play(
            Transform(surf, bowl_cool),
            marble.animate.move_to(m_cool),
            Transform(drop_line, drop_cool),
            run_time=1.2,
            rate_func=smooth,
        )
        self.wait(0.9)
