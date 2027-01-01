from manim import *
import numpy as np


def lorentz_pt(eta: float, phi: float) -> np.ndarray:
    """Return (x1, x2, x0) on upper Lorentz hyperboloid sheet."""
    return np.array([np.sinh(eta) * np.cos(phi), np.sinh(eta) * np.sin(phi), np.cosh(eta)])


def stereo_project(p: np.ndarray) -> np.ndarray:
    """Stereographic projection from apex (0, 0, -1) onto x0 = 0 Poincare disk."""
    denom = p[2] + 1.0
    return np.array([p[0] / denom, p[1] / denom, 0.0])


def lorentz_inner(a: np.ndarray, b: np.ndarray) -> float:
    return float(-a[2] * b[2] + a[0] * b[0] + a[1] * b[1])


def lorentz_dist(a: np.ndarray, b: np.ndarray) -> float:
    val = max(-lorentz_inner(a, b), 1.0)
    return float(np.arccosh(val))


def lorentz_geodesic_points(a: np.ndarray, b: np.ndarray, n: int = 28):
    """Exact geodesic on the Lorentz hyperboloid between a and b."""
    d = lorentz_dist(a, b)
    if d < 1e-4:
        return [a, b]
    pts = []
    sinh_d = np.sinh(d)
    for t in np.linspace(0.0, 1.0, n):
        p = (np.sinh((1.0 - t) * d) * a + np.sinh(t * d) * b) / sinh_d
        pts.append(p)
    return pts


class LorentzPoincareIsometry3D(ThreeDScene):
    """HD 3D stereographic isometry from the unbounded Lorentz hyperboloid sheet to the Poincare unit disk."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=68 * DEGREES, theta=-50 * DEGREES, zoom=0.78)

        axes = ThreeDAxes(
            x_range=[-2.6, 2.6, 1.3],
            y_range=[-2.6, 2.6, 1.3],
            z_range=[-1.2, 3.4, 1.0],
            x_length=5.2,
            y_length=5.2,
            z_length=4.0,
            axis_config={"color": "#94a3b8", "stroke_width": 2.0},
        ).shift(DOWN * 0.78)

        x1_lbl = Text("x₁", font_size=21, color="#60a5fa", weight=BOLD)
        x1_lbl.move_to(axes.c2p(2.92, 0.0, 0.0))
        x2_lbl = Text("x₂", font_size=21, color="#c084fc", weight=BOLD)
        x2_lbl.move_to(axes.c2p(0.0, 2.92, 0.0))
        x0_lbl = Text("x₀", font_size=21, color="#e2e8f0", weight=BOLD)
        x0_lbl.move_to(axes.c2p(0.0, 0.0, 3.70))

        # (1) Translucent Minkowski light cone x0 = sqrt(x1^2 + x2^2)
        light_cone = Surface(
            lambda r, a: axes.c2p(r * np.cos(a), r * np.sin(a), r),
            u_range=[0.05, 2.45],
            v_range=[0, TAU],
            resolution=(12, 22),
            fill_color="#64748b",
            fill_opacity=0.12,
            stroke_color="#64748b",
            stroke_width=0.4,
            stroke_opacity=0.25,
        )

        # (2) Upper Lorentz hyperboloid sheet
        hyperboloid = Surface(
            lambda eta, a: axes.c2p(np.sinh(eta) * np.cos(a), np.sinh(eta) * np.sin(a), np.cosh(eta)),
            u_range=[0.0, 1.75],
            v_range=[0, TAU],
            resolution=(18, 26),
            fill_color="#7c3aed",
            fill_opacity=0.46,
            stroke_color="#a78bfa",
            stroke_width=0.45,
        )

        # (3) Flat Poincare unit disk |x| < 1 on x0 = 0 plane
        disk_rim = ParametricFunction(
            lambda a: axes.c2p(np.cos(a), np.sin(a), 0.0),
            t_range=[0, TAU, 0.1],
            color="#0ea5e9",
            stroke_width=3.2,
        )
        disk_rim.set_fill("#0ea5e9", opacity=0.22)

        apex_3d = axes.c2p(0.0, 0.0, -1.0)
        apex_dot = Dot3D(apex_3d, radius=0.08, color="#f8fafc")
        apex_lbl = Text("Apex (-1, 0, 0)", font_size=18, color="#f8fafc", weight=BOLD)
        apex_lbl.move_to(axes.c2p(1.25, -0.55, -1.05))

        def sheet_pt(p_lor: np.ndarray, lift: float = 0.08):
            return axes.c2p(*p_lor) + OUT * lift

        def disk_pt(p_disk: np.ndarray, lift: float = 0.08):
            return axes.c2p(*p_disk) + OUT * lift

        # Fixed anchor L(p2) and moving L(p1)
        p2_lor = lorentz_pt(0.75, 2.45)
        p2_disk = stereo_project(p2_lor)
        dot_l2 = Dot3D(sheet_pt(p2_lor, 0.09), radius=0.085, color="#c084fc")
        dot_p2 = Dot3D(disk_pt(p2_disk, 0.08), radius=0.075, color="#c084fc")
        ray2 = DashedLine(apex_3d, axes.c2p(*p2_lor), color="#facc15", stroke_width=1.8, dash_length=0.12)

        eta_tracker = ValueTracker(0.60)
        phi1 = 0.35

        def get_dynamic_group():
            eta = eta_tracker.get_value()
            p1_lor = lorentz_pt(eta, phi1)
            p1_disk = stereo_project(p1_lor)

            dot_l1 = Dot3D(sheet_pt(p1_lor, 0.10), radius=0.095, color="#f97316")
            dot_p1 = Dot3D(disk_pt(p1_disk, 0.085), radius=0.08, color="#fb923c")
            ray1 = DashedLine(apex_3d, axes.c2p(*p1_lor), color="#facc15", stroke_width=2.0, dash_length=0.12)

            geo_lor_pts = lorentz_geodesic_points(p2_lor, p1_lor, n=24)
            geo_lor = VMobject(color="#22d3ee", stroke_width=4.0)
            geo_lor.set_points_smoothly([sheet_pt(q, 0.04) for q in geo_lor_pts])

            geo_disk = VMobject(color="#38bdf8", stroke_width=3.6)
            geo_disk.set_points_smoothly([disk_pt(stereo_project(q), 0.02) for q in geo_lor_pts])

            return Group(ray1, geo_lor, geo_disk, dot_l1, dot_p1)

        dyn_group = always_redraw(get_dynamic_group)

        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=25, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.09)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        # Beat 1: Reveal sheet, disk, and projection rays
        show_hud(
            "1. Lorentz Hyperboloid ↔ Poincare Unit Disk",
            "-x₀² + x₁² + x₂² = -1  mapped via  Π(x₀, x) = x / (x₀ + 1)",
            "#38bdf8",
        )

        self.add(axes)
        self.add_fixed_orientation_mobjects(x1_lbl, x2_lbl, x0_lbl, apex_lbl)
        self.play(
            FadeIn(light_cone),
            Create(disk_rim),
            FadeIn(apex_dot),
            FadeIn(apex_lbl),
            run_time=1.0,
        )
        self.play(
            FadeIn(hyperboloid),
            Create(ray2),
            FadeIn(dot_l2),
            FadeIn(dot_p2),
            FadeIn(dyn_group),
            run_time=1.3,
        )
        self.wait(0.6)

        # Beat 2: Glide L(p1) smoothly up the unbounded hyperboloid (eta: 0.6 -> 1.72)
        show_hud(
            "2. Unfolding Rim Crowding with Exact Isometry",
            "Disk rim 1 - |x|² → 0 unfolds smoothly up the unbounded 3D sheet",
            "#fbbf24",
        )

        rim_callout = Text("Disk rim: 1 - |x|² → 0", font_size=19, color="#fbbf24", weight=BOLD)
        rim_callout.to_corner(DL, buff=0.35)

        def make_dist_badge():
            eta = eta_tracker.get_value()
            d = lorentz_dist(p2_lor, lorentz_pt(eta, phi1))
            txt = Text(f"d_Lorentz = d_Poincare = {d:.2f} (Δ = 0)", font_size=19, color="#10b981", weight=BOLD)
            txt.to_corner(DR, buff=0.35)
            return txt

        dist_badge = always_redraw(make_dist_badge)
        self.add_fixed_in_frame_mobjects(rim_callout, dist_badge)

        self.begin_ambient_camera_rotation(rate=0.065)
        self.play(
            eta_tracker.animate.set_value(1.72),
            run_time=3.5,
            rate_func=smooth,
        )
        self.wait(0.7)

        # Beat 3: Glide smoothly back to eta = 0.60 and hold
        self.stop_ambient_camera_rotation()
        self.play(
            eta_tracker.animate.set_value(0.60),
            run_time=1.2,
            rate_func=smooth,
        )
        self.wait(0.5)
