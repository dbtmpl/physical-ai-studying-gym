from manim import *
import numpy as np


def u_swirl(x: float, y: float) -> np.ndarray:
    """Counter-rotating divergence-free double-vortex field (div u_swirl = 0)."""
    r1_sq = (x + 0.7) ** 2 + y ** 2 + 0.22
    r2_sq = (x - 0.7) ** 2 + y ** 2 + 0.22
    vx = 0.95 * y / r1_sq - 0.95 * y / r2_sq
    vy = -0.95 * (x + 0.7) / r1_sq + 0.95 * (x - 0.7) / r2_sq
    return np.array([vx, vy], dtype=float)


def grad_p(x: float, y: float) -> np.ndarray:
    """Curl-free radial volume-leak field: source at (-0.5, +0.5), sink at (+0.6, -0.5)."""
    rs_sq = (x + 0.5) ** 2 + (y - 0.5) ** 2 + 0.24
    rd_sq = (x - 0.6) ** 2 + (y + 0.5) ** 2 + 0.24
    vx = 0.72 * (x + 0.5) / rs_sq - 0.72 * (x - 0.6) / rd_sq
    vy = 0.72 * (y - 0.5) / rs_sq - 0.72 * (y + 0.5) / rd_sq
    return np.array([vx, vy], dtype=float)


def u_raw(x: float, y: float) -> np.ndarray:
    return u_swirl(x, y) + grad_p(x, y)


def build_vector_panel(field_fn, color, axes_length: float = 4.2, grid_n: int = 7, show_cores: str = "both") -> VGroup:
    """Construct a crisp 2D coordinate panel with vector arrows and RK2 streamlines."""
    ax = Axes(
        x_range=[-2.2, 2.2, 1.1],
        y_range=[-2.2, 2.2, 1.1],
        x_length=axes_length,
        y_length=axes_length,
        axis_config={"color": "#475569", "stroke_width": 1.6, "include_tip": False},
    )
    x_lbl = Text("x", font_size=18, color="#94a3b8", weight=BOLD).next_to(ax.x_axis.get_end(), RIGHT, buff=0.08)
    y_lbl = Text("y", font_size=18, color="#94a3b8", weight=BOLD).next_to(ax.y_axis.get_end(), UP, buff=0.08)

    arrows = VGroup()
    xs = np.linspace(-1.85, 1.85, grid_n)
    ys = np.linspace(-1.85, 1.85, grid_n)
    max_len = 0.34 * (axes_length / 4.4)
    for x in xs:
        for y in ys:
            v = field_fn(x, y)
            mag = float(np.linalg.norm(v))
            if mag < 1e-4:
                continue
            unit = v / mag
            scaled = min(mag * 0.24, max_len)
            p0 = ax.c2p(x, y)
            p1 = ax.c2p(x + unit[0] * scaled * 1.15, y + unit[1] * scaled * 1.15)
            arr = Arrow(
                p0,
                p1,
                buff=0,
                color=color,
                stroke_width=2.1,
                max_tip_length_to_length_ratio=0.35,
                max_stroke_width_to_length_ratio=8.0,
            )
            arrows.add(arr)

    streams = VGroup()
    if show_cores in ("swirl", "both"):
        seeds = [
            (-0.7, 0.45), (-0.7, 0.95), (-0.7, -0.55),
            (0.7, 0.45), (0.7, 0.95), (0.7, -0.55),
            (0.0, 0.2), (0.0, -0.8),
        ]
    else:
        seeds = [
            (-0.5 + 0.28 * np.cos(a), 0.5 + 0.28 * np.sin(a))
            for a in np.linspace(0, TAU, 8, endpoint=False)
        ]

    for sx, sy in seeds:
        pts = []
        px, py = sx, sy
        dt = 0.08
        for _ in range(28):
            if abs(px) > 2.15 or abs(py) > 2.15:
                break
            pts.append(ax.c2p(px, py))
            v1 = field_fn(px, py)
            n1 = np.linalg.norm(v1)
            if n1 < 0.05:
                break
            v1 = v1 / max(n1, 0.8)
            mx, my = px + 0.5 * dt * v1[0], py + 0.5 * dt * v1[1]
            v2 = field_fn(mx, my)
            n2 = np.linalg.norm(v2)
            if n2 < 0.05:
                break
            v2 = v2 / max(n2, 0.8)
            px += dt * v2[0]
            py += dt * v2[1]
        if len(pts) >= 4:
            curve = VMobject(color=color, stroke_width=2.0, stroke_opacity=0.68)
            curve.set_points_smoothly(pts)
            streams.add(curve)

    markers = VGroup()
    if show_cores in ("swirl", "both"):
        v_left = Circle(radius=0.14 * (axes_length / 4.4), color="#f97316", stroke_width=2.5).move_to(ax.c2p(-0.7, 0.0))
        v_right = Circle(radius=0.14 * (axes_length / 4.4), color="#38bdf8", stroke_width=2.5).move_to(ax.c2p(0.7, 0.0))
        markers.add(v_left, v_right)
    if show_cores in ("leak", "both"):
        src_halo = Circle(radius=0.34 * (axes_length / 4.4), color="#ef4444", fill_color="#ef4444", fill_opacity=0.22, stroke_width=2.0).move_to(ax.c2p(-0.5, 0.5))
        snk_halo = Circle(radius=0.28 * (axes_length / 4.4), color="#fb7185", fill_color="#fb7185", fill_opacity=0.16, stroke_width=1.8).move_to(ax.c2p(0.6, -0.5))
        src_lbl = Text("+", font_size=18, color="#fca5a5", weight=BOLD).move_to(ax.c2p(-0.5, 0.5))
        snk_lbl = Text("-", font_size=20, color="#fca5a5", weight=BOLD).move_to(ax.c2p(0.6, -0.5))
        markers.add(src_halo, snk_halo, src_lbl, snk_lbl)

    return VGroup(ax, x_lbl, y_lbl, markers, streams, arrows)


class HelmholtzLerayProjection2D(Scene):
    """HD 2D Helmholtz-Hodge decomposition and Leray projection removing divergence leaks from Flow Matching."""

    def construct(self):
        self.camera.background_color = "#0b1020"

        # Beat 1: Corrupted 2-NFE Flow Matching u_raw = u_swirl + grad p
        hud1_t = Text("1. Raw 2-NFE Flow Matching: u = u_swirl + ∇p", font_size=26, color="#f8fafc", weight=BOLD)
        hud1_t.to_edge(UP, buff=0.22)
        hud1_s = Text("Sharp eddies return, but fake sources (+) and sinks (-) leak ‖∇·u‖₂ = 0.42", font_size=18, color="#fb923c")
        hud1_s.next_to(hud1_t, DOWN, buff=0.09)
        hud1 = VGroup(hud1_t, hud1_s)

        raw_panel = build_vector_panel(u_raw, color="#f59e0b", axes_length=4.5, grid_n=7, show_cores="both")
        raw_panel.shift(DOWN * 0.42)

        self.play(FadeIn(hud1), Create(raw_panel[0]), FadeIn(raw_panel[1:4]), run_time=0.65)
        self.play(Create(raw_panel[4]), FadeIn(raw_panel[5]), run_time=1.35)
        self.wait(0.85)

        # Beat 2: Split into Solenoidal Pu (left) + Curl-Free Leak grad p (right)
        hud2_t = Text("2. Helmholtz-Hodge Decomposition: u = Pu + ∇p", font_size=26, color="#f8fafc", weight=BOLD)
        hud2_t.to_edge(UP, buff=0.22)
        hud2_s = Text("Splits any flow orthogonally into divergence-free swirls plus a curl-free leak", font_size=18, color="#93c5fd")
        hud2_s.next_to(hud2_t, DOWN, buff=0.09)
        hud2 = VGroup(hud2_t, hud2_s)

        swirl_panel = build_vector_panel(u_swirl, color="#10b981", axes_length=3.7, grid_n=7, show_cores="swirl")
        swirl_panel.move_to(LEFT * 3.15 + DOWN * 0.35)
        swirl_lbl = Text("Solenoidal Pu (∇·u = 0)", font_size=19, color="#34d399", weight=BOLD).next_to(swirl_panel, DOWN, buff=0.22)

        leak_panel = build_vector_panel(grad_p, color="#ef4444", axes_length=3.7, grid_n=7, show_cores="leak")
        leak_panel.move_to(RIGHT * 3.15 + DOWN * 0.35)
        leak_lbl = Text("Curl-Free Leak ∇Δ⁻¹(∇·u)", font_size=19, color="#f87171", weight=BOLD).next_to(leak_panel, DOWN, buff=0.22)

        plus_sign = Text("+", font_size=36, color="#f8fafc", weight=BOLD).move_to(DOWN * 0.35)

        self.play(
            FadeOut(hud1),
            FadeIn(hud2),
            FadeOut(raw_panel),
            FadeIn(swirl_panel, shift=LEFT * 0.4),
            FadeIn(swirl_lbl),
            FadeIn(plus_sign),
            FadeIn(leak_panel, shift=RIGHT * 0.4),
            FadeIn(leak_lbl),
            run_time=1.25,
            rate_func=smooth,
        )
        self.wait(1.5)

        # Beat 3: Subtract and fade out red grad p leak, expand clean emerald vortex field
        hud3_t = Text("3. Leray Projection: Pu = u - ∇Δ⁻¹(∇·u)", font_size=26, color="#f8fafc", weight=BOLD)
        hud3_t.to_edge(UP, buff=0.22)
        hud3_s = Text("Fast Poisson step erases only the volume leak · K41 swirls stay intact", font_size=18, color="#38bdf8")
        hud3_s.next_to(hud3_t, DOWN, buff=0.09)
        hud3 = VGroup(hud3_t, hud3_s)

        badge_clean = Text("‖∇·Pu‖₂ = 0.000 · Incompressible Eddies Intact", font_size=20, color="#10b981", weight=BOLD)
        badge_clean.to_edge(DOWN, buff=0.26)

        minus_sign = Text("-", font_size=40, color="#ef4444", weight=BOLD).move_to(DOWN * 0.35)
        self.play(ReplacementTransform(plus_sign, minus_sign), FadeOut(hud2), FadeIn(hud3), run_time=0.45)
        self.play(
            FadeOut(leak_panel, shift=RIGHT * 0.7),
            FadeOut(leak_lbl),
            FadeOut(minus_sign),
            FadeOut(swirl_lbl),
            swirl_panel.animate.scale(1.18).move_to(DOWN * 0.28),
            FadeIn(badge_clean),
            run_time=1.25,
            rate_func=smooth,
        )
        self.wait(1.2)
