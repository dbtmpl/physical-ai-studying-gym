from manim import *
import numpy as np


def rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class EwaGaussianSplatting3D(ThreeDScene):
    """HD 3D Gaussian ellipsoids projected onto a 2D image screen via EWA splatting."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=68 * DEGREES, theta=-72 * DEGREES, zoom=0.84)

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

        z_shift = np.array([0.0, 0.0, -0.35])

        # Pinhole camera apex and 2D image screen
        cam_apex = np.array([-2.9, 0.0, 0.0]) + z_shift
        x_screen = -1.25
        s_half = 1.12

        apex_dot = Sphere(radius=0.08, color="#f8fafc").set_color("#f8fafc").move_to(cam_apex)
        screen_corners = [
            np.array([x_screen, -s_half, -s_half]) + z_shift,
            np.array([x_screen, s_half, -s_half]) + z_shift,
            np.array([x_screen, s_half, s_half]) + z_shift,
            np.array([x_screen, -s_half, s_half]) + z_shift,
        ]
        frustum = Group()
        for c in screen_corners:
            frustum.add(Line3D(cam_apex, c, color="#38bdf8", thickness=0.015).set_opacity(0.55))
        for i in range(4):
            frustum.add(Line3D(screen_corners[i], screen_corners[(i + 1) % 4], color="#e2e8f0", thickness=0.018))

        # Translucent 2D image plane with subtle grid
        screen_plane = Surface(
            lambda u, v: np.array([x_screen, u, v]) + z_shift,
            u_range=[-s_half, s_half],
            v_range=[-s_half, s_half],
            resolution=(8, 8),
            fill_color="#e2e8f0",
            fill_opacity=0.14,
            stroke_color="#94a3b8",
            stroke_width=0.6,
        )
        screen_lbl = Text("2D Image Plane (u, v): depth-sorted front-to-back (#1 → #2 → #3)", font_size=15, color="#e2e8f0")
        screen_lbl.to_corner(DL, buff=0.25)

        cam_lbl = Text("Camera", font_size=18, color="#f8fafc", weight=BOLD)
        cam_lbl.move_to(cam_apex + np.array([0.0, 0.0, -0.55]))

        self.add(apex_dot, frustum, screen_plane)
        self.add_fixed_orientation_mobjects(cam_lbl)
        self.add_fixed_in_frame_mobjects(screen_lbl)

        def make_ellipsoid(center, scales, rot_mat, color: str, opacity: float = 0.72):
            return Surface(
                lambda u, v: center
                + rot_mat
                @ np.array([
                    scales[0] * np.sin(u) * np.cos(v),
                    scales[1] * np.sin(u) * np.sin(v),
                    scales[2] * np.cos(u),
                ]),
                u_range=[0.05, PI - 0.05],
                v_range=[0, TAU],
                resolution=(14, 20),
                fill_color=color,
                fill_opacity=opacity,
                stroke_color="#0f172a",
                stroke_width=0.35,
            )

        # Three 3D Gaussians in world space
        c1 = np.array([0.45, -0.35, 0.22]) + z_shift
        R1 = rot_matrix(0.35, 0.45, 0.55)
        s1_a = np.array([0.42, 0.24, 0.28])
        s1_b = np.array([0.56, 0.22, 0.26])

        c2 = np.array([1.45, 0.18, 0.05]) + z_shift
        R2 = rot_matrix(-0.4, 0.25, -0.3)
        s2 = np.array([0.36, 0.52, 0.26])

        c3 = np.array([2.45, 0.45, -0.18]) + z_shift
        R3 = rot_matrix(0.2, -0.5, 0.4)
        s3 = np.array([0.44, 0.34, 0.50])

        g1 = make_ellipsoid(c1, s1_a, R1, "#38bdf8", 0.74)
        g2 = make_ellipsoid(c2, s2, R2, "#34d399", 0.68)
        g3 = make_ellipsoid(c3, s3, R3, "#fb923c", 0.68)

        lbl1 = Text("#1", font_size=18, color="#38bdf8", weight=BOLD).move_to(c1 + np.array([0.0, 0.0, 0.75]))
        lbl2 = Text("#2", font_size=18, color="#34d399", weight=BOLD).move_to(c2 + np.array([0.0, 0.0, 0.72]))
        lbl3 = Text("#3", font_size=18, color="#fb923c", weight=BOLD).move_to(c3 + np.array([0.0, 0.0, 0.80]))

        # Principal scale arrows on g1
        p_arrows = Group(
            Arrow3D(c1, c1 + R1 @ np.array([s1_a[0] * 1.5, 0, 0]), color="#f8fafc", thickness=0.018, height=0.14, base_radius=0.04),
            Arrow3D(c1, c1 + R1 @ np.array([0, s1_a[1] * 1.6, 0]), color="#bae6fd", thickness=0.018, height=0.14, base_radius=0.04),
            Arrow3D(c1, c1 + R1 @ np.array([0, 0, s1_a[2] * 1.6]), color="#7dd3fc", thickness=0.018, height=0.14, base_radius=0.04),
        )

        self.begin_ambient_camera_rotation(rate=0.045)

        # Beat 1: Show 3D ellipsoids and stretch g1 along s1
        show_hud(
            "3D Gaussian Ellipsoids → 2D Screen via EWA Splatting",
            "1. 3D World Ellipsoids: Σ = R S Sᵀ Rᵀ  (det Σ > 0)",
            "#38bdf8",
        )
        self.add_fixed_orientation_mobjects(lbl1, lbl2, lbl3)
        self.play(FadeIn(g1), FadeIn(g2), FadeIn(g3), FadeIn(p_arrows), run_time=1.0)
        g1_stretched = make_ellipsoid(c1, s1_b, R1, "#38bdf8", 0.74)
        self.play(Transform(g1, g1_stretched), FadeOut(p_arrows), run_time=1.2, rate_func=smooth)

        # Beat 2: Perspective projection rays + 2D EWA splats stamped cleanly in front of image plane
        def project_point(pt):
            t = (x_screen - cam_apex[0]) / (pt[0] - cam_apex[0])
            return cam_apex + t * (pt - cam_apex)

        def make_screen_splat(center, scales, rot_mat, color: str, x_offset: float):
            pts_2d = []
            for u in np.linspace(0.2, PI - 0.2, 8):
                for v in np.linspace(0, TAU, 14, endpoint=False):
                    p3 = center + rot_mat @ np.array([
                        scales[0] * np.sin(u) * np.cos(v),
                        scales[1] * np.sin(u) * np.sin(v),
                        scales[2] * np.cos(u),
                    ])
                    p2 = project_point(p3)
                    pts_2d.append(p2[1:])
            arr = np.array(pts_2d)
            mu = arr.mean(axis=0)
            cov = np.cov(arr.T)
            vals, vecs = np.linalg.eigh(cov)
            rads = 1.85 * np.sqrt(np.maximum(vals, 1e-4))
            disk = Surface(
                lambda r, ang: np.array([
                    x_screen + x_offset,
                    mu[0] + r * (rads[0] * np.cos(ang) * vecs[0, 0] + rads[1] * np.sin(ang) * vecs[0, 1]),
                    mu[1] + r * (rads[0] * np.cos(ang) * vecs[1, 0] + rads[1] * np.sin(ang) * vecs[1, 1]),
                ]),
                u_range=[0.02, 1.0],
                v_range=[0, TAU],
                resolution=(3, 24),
                fill_color=color,
                fill_opacity=0.82,
                stroke_color="#f8fafc",
                stroke_width=1.8,
            )
            return disk

        # Distinct positive x_offsets above screen_plane so zero z-fighting occurs
        splat3 = make_screen_splat(c3, s3, R3, "#fb923c", 0.022)
        splat2 = make_screen_splat(c2, s2, R2, "#34d399", 0.046)
        splat1 = make_screen_splat(c1, s1_b, R1, "#38bdf8", 0.070)

        proj_rays = Group(
            DashedLine(cam_apex, c1, color="#38bdf8", stroke_width=2.2, dash_length=0.1),
            DashedLine(cam_apex, c2, color="#34d399", stroke_width=2.2, dash_length=0.1),
            DashedLine(cam_apex, c3, color="#fb923c", stroke_width=2.2, dash_length=0.1),
        )

        show_hud(
            "3D Gaussian Ellipsoids → 2D Screen via EWA Splatting",
            "2. EWA Projection: Σ′ = J W Σ Wᵀ Jᵀ  onto 2D image plane",
            "#e2e8f0",
        )

        self.play(Create(proj_rays), run_time=1.0)
        self.play(FadeIn(splat3), FadeIn(splat2), FadeIn(splat1), run_time=1.5, rate_func=smooth)
        self.wait(0.6)

        # Beat 3: Glowing yellow pixel ray through overlapping splats #1 -> #2 -> #3
        show_hud(
            "3D Gaussian Ellipsoids → 2D Screen via EWA Splatting",
            "3. Depth-sorted alpha blend: C = Σ cᵢ α′ᵢ Tᵢ",
            "#fbbf24",
        )

        ray_dir = c2 - cam_apex
        ray_dir = ray_dir / np.linalg.norm(ray_dir)
        ray_seg1 = Line3D(cam_apex, cam_apex + 3.4 * ray_dir, color="#fbbf24", thickness=0.028)
        ray_seg2 = Line3D(cam_apex + 3.4 * ray_dir, cam_apex + 5.7 * ray_dir, color="#fbbf24", thickness=0.018).set_opacity(0.45)

        self.play(Create(ray_seg1), Create(ray_seg2), run_time=1.3)
        self.wait(1.0)

        # Reset for loop
        self.play(
            FadeOut(proj_rays),
            FadeOut(splat1),
            FadeOut(splat2),
            FadeOut(splat3),
            FadeOut(ray_seg1),
            FadeOut(ray_seg2),
            Transform(g1, make_ellipsoid(c1, s1_a, R1, "#38bdf8", 0.74)),
            run_time=1.0,
        )
        self.stop_ambient_camera_rotation()
        self.wait(0.2)
