from manim import *
import numpy as np


def d_circle(x: float, y: float) -> float:
    return float(np.hypot(x + 0.65, y) - 0.62)


def d_round_box(x: float, y: float) -> float:
    px = abs(x - 0.65) - 0.52
    py = abs(y) - 0.44
    outside = np.hypot(max(px, 0.0), max(py, 0.0))
    inside = min(max(px, py), 0.0)
    return float(outside + inside)


def phi_smin(x: float, y: float, k: float) -> float:
    d1 = d_circle(x, y)
    d2 = d_round_box(x, y)
    if k <= 1e-5:
        return min(d1, d2)
    h = float(np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0))
    return float(d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h))


def grad_phi(x: float, y: float, k: float, eps: float = 1e-3):
    gx = (phi_smin(x + eps, y, k) - phi_smin(x - eps, y, k)) / (2.0 * eps)
    gy = (phi_smin(x, y + eps, k) - phi_smin(x, y - eps, k)) / (2.0 * eps)
    return float(gx), float(gy)


def extract_zero_contour_segments(k: float, nx: int = 56, ny: int = 42):
    """Marching-squares segment extractor for phi_smin(x, y, k) = 0 (handles disconnected and merged topologies cleanly)."""
    xs = np.linspace(-1.9, 1.9, nx)
    ys = np.linspace(-1.3, 1.3, ny)
    vals = np.array([[phi_smin(x, y, k) for x in xs] for y in ys])

    segments = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = vals[j, i]
            v10 = vals[j, i + 1]
            v11 = vals[j + 1, i + 1]
            v01 = vals[j + 1, i]
            corners = [
                (xs[i], ys[j], v00),
                (xs[i + 1], ys[j], v10),
                (xs[i + 1], ys[j + 1], v11),
                (xs[i], ys[j + 1], v01),
            ]
            edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
            pts = []
            for a, b in edges:
                xa, ya, va = corners[a]
                xb, yb, vb = corners[b]
                if (va < 0.0) != (vb < 0.0):
                    t = -va / (vb - va + 1e-12)
                    pts.append((xa + t * (xb - xa), ya + t * (yb - ya)))
            if len(pts) == 2:
                segments.append((pts[0], pts[1]))
            elif len(pts) == 4:
                segments.append((pts[0], pts[1]))
                segments.append((pts[2], pts[3]))
    return segments


class SdfSminEikonal3D(ThreeDScene):
    """HD 3D SDF height surface z = phi(x, y) comparing hard min vs polynomial smooth-min Eikonal breakdown."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[-2.2, 2.2, 1.1],
            y_range=[-1.6, 1.6, 0.8],
            z_range=[-0.9, 1.6, 0.5],
            x_length=5.0,
            y_length=3.6,
            z_length=3.0,
            axis_config={"color": "#64748b", "stroke_width": 2.2},
        ).shift(DOWN * 0.72)

        # Camera-facing (billboard) 3D axis labels in open dark space (well clear of surface)
        x_lbl = Text("x", font_size=22, color="#cbd5e1", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.48, -0.15, 0.0))
        y_lbl = Text("y", font_size=22, color="#cbd5e1", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.15, 2.15, 0.0))
        z_lbl = Text("z = φ(x, y)", font_size=21, color="#38bdf8", weight=BOLD)
        z_lbl.move_to(axes.c2p(-1.35, -0.55, 2.08))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        # Translucent zero-level slicing plane z = 0
        zero_plane = Surface(
            lambda u, v: axes.c2p(u, v, 0.0),
            u_range=[-2.1, 2.1],
            v_range=[-1.5, 1.5],
            resolution=(4, 4),
            fill_color="#94a3b8",
            fill_opacity=0.14,
            stroke_color="#64748b",
            stroke_width=0.5,
        )
        self.add(zero_plane)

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

        legend = Text(
            "Blue: φ < 0 (inside)   Green: ‖∇φ‖ = 1   Red: ‖∇φ‖ < 1 (Eikonal violation)",
            font_size=15,
            color="#cbd5e1",
        )
        legend.to_edge(DOWN, buff=0.20)
        self.add_fixed_in_frame_mobjects(legend)

        def make_sdf_surface(k: float) -> Surface:
            surf = Surface(
                lambda u, v: axes.c2p(u, v, float(np.clip(phi_smin(u, v, k), -0.85, 1.25))),
                u_range=[-2.0, 2.0],
                v_range=[-1.45, 1.45],
                resolution=(26, 20),
                fill_color="#34d399",
                fill_opacity=0.76,
                stroke_color="#0f172a",
                stroke_width=0.45,
            )
            # Color each vertex directly (Manim v0.22 Surface uses vertex colors, not submobjects)
            red_rgba = np.array([0.96, 0.28, 0.28, 0.94])
            blue_rgba = np.array([0.22, 0.74, 0.97, 0.84])
            green_rgba = np.array([0.20, 0.83, 0.60, 0.78])
            vertex_colors = np.zeros((len(surf.points), 4), dtype=float)
            for idx, pt in enumerate(surf.points):
                c = axes.p2c(pt)
                ux, vy = float(c[0]), float(c[1])
                z_val = phi_smin(ux, vy, k)
                gx, gy = grad_phi(ux, vy, k)
                gnorm = float(np.hypot(gx, gy))
                if k > 0.05 and abs(gnorm - 1.0) > 0.05:
                    vertex_colors[idx] = red_rgba
                elif z_val < 0.0:
                    vertex_colors[idx] = blue_rgba
                else:
                    vertex_colors[idx] = green_rgba
            surf.set_vertex_colors(vertex_colors)
            return surf

        def make_zero_contour(k: float) -> VGroup:
            segs = extract_zero_contour_segments(k)
            grp = VGroup()
            for (x0, y0), (x1, y1) in segs:
                line = Line(
                    axes.c2p(x0, y0, 0.025),
                    axes.c2p(x1, y1, 0.025),
                    color="#22d3ee",
                    stroke_width=4.2,
                )
                grp.add(line)
            return grp

        def make_medial_ridge(k: float) -> VMobject:
            ys = np.linspace(-1.35, 1.35, 36)
            pts = []
            for y in ys:
                x_lo, x_hi = -0.4, 0.4
                for _ in range(10):
                    xm = 0.5 * (x_lo + x_hi)
                    if d_circle(xm, y) < d_round_box(xm, y):
                        x_lo = xm
                    else:
                        x_hi = xm
                xm = 0.5 * (x_lo + x_hi)
                pts.append(axes.c2p(xm, y, float(np.clip(phi_smin(xm, y, k) + 0.04, -0.80, 1.25))))
            ridge = VMobject(color="#f8fafc" if k < 0.05 else "#fca5a5", stroke_width=3.6)
            ridge.set_points_smoothly(pts)
            return ridge

        def make_grad_marker(px: float, py: float, k: float, color: str) -> Group:
            z0 = phi_smin(px, py, k)
            gx, gy = grad_phi(px, py, k)
            gnorm = float(np.hypot(gx, gy))
            scale = 0.55
            dot_r = 0.075
            base_pt = axes.c2p(px, py, z0) + OUT * (dot_r + 0.03)
            tip_pt = axes.c2p(px + gx * scale, py + gy * scale, z0 + gnorm * 0.42) + OUT * (dot_r + 0.03)
            dot = Sphere(radius=dot_r, color=color).set_color(color).move_to(base_pt)
            arrow = Arrow3D(start=base_pt, end=tip_pt, color=color, thickness=0.025, height=0.20, base_radius=0.06)
            return Group(dot, arrow)

        # Beat 1: Hard union (k = 0.0)
        show_hud(
            "3D SDF Cones & Smooth-Min Eikonal Breakdown",
            "1. Hard min (k = 0): exact 45° cone slope  ‖∇φ‖ = 1.00",
            "#34d399",
        )
        surf = make_sdf_surface(0.0)
        contour = make_zero_contour(0.0)
        ridge = make_medial_ridge(0.0)
        grad_m = make_grad_marker(-1.15, -0.55, 0.0, "#34d399")

        self.begin_ambient_camera_rotation(rate=0.06)
        self.play(FadeIn(surf), Create(contour), Create(ridge), FadeIn(grad_m), run_time=1.3)
        self.wait(1.3)

        # Beat 2: Morph to polynomial smooth-min k = 0.65 (wide unmistakable Eikonal violation band)
        k_blend = 0.65
        surf_smin = make_sdf_surface(k_blend)
        contour_smin = make_zero_contour(k_blend)
        ridge_smin = make_medial_ridge(k_blend)
        grad_smin = make_grad_marker(-0.02, 0.35, k_blend, "#ef4444")

        gx_s, gy_s = grad_phi(-0.02, 0.35, k_blend)
        gnorm_s = float(np.hypot(gx_s, gy_s))
        show_hud(
            "3D SDF Cones & Smooth-Min Eikonal Breakdown",
            f"2. Poly smin (k = {k_blend:.2f}): flattened medial ridge  ‖∇φ‖ = {gnorm_s:.2f} < 1",
            "#f87171",
        )

        self.play(
            Transform(surf, surf_smin),
            ReplacementTransform(contour, contour_smin),
            Transform(ridge, ridge_smin),
            Transform(grad_m, grad_smin),
            run_time=2.4,
            rate_func=smooth,
        )
        self.wait(1.3)

        # Beat 3: Morph back to hard union for seamless loop
        surf_reset = make_sdf_surface(0.0)
        contour_reset = make_zero_contour(0.0)
        ridge_reset = make_medial_ridge(0.0)
        grad_reset = make_grad_marker(-1.15, -0.55, 0.0, "#34d399")

        show_hud(
            "3D SDF Cones & Smooth-Min Eikonal Breakdown",
            "3. Returning to hard min: sharp crease restores  ‖∇φ‖ = 1.00",
            "#34d399",
        )

        self.play(
            Transform(surf, surf_reset),
            ReplacementTransform(contour_smin, contour_reset),
            Transform(ridge, ridge_reset),
            Transform(grad_m, grad_reset),
            run_time=1.8,
            rate_func=smooth,
        )
        self.stop_ambient_camera_rotation()
        self.wait(0.4)
