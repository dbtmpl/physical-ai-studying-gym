from manim import *
import numpy as np


class LssFrustumBevSplat3D(ThreeDScene):
    """3D Lift-Splat-Shoot camera frustum unprojection, BEV splat smear, and LiDAR sharpening."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES, zoom=0.82)
        self.begin_ambient_camera_rotation(rate=2.5 * DEGREES)

        axes = ThreeDAxes(
            x_range=[0.0, 7.0, 1.0],
            y_range=[-3.2, 3.2, 1.6],
            z_range=[0.0, 2.2, 1.1],
            x_length=6.4,
            y_length=4.8,
            z_length=2.3,
            axis_config={"color": "#334155", "stroke_width": 1.2},
        ).shift(DOWN * 0.60)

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

        # Ground BEV grid in XY plane (Z = 0)
        bev_grid = Group()
        for gx in np.linspace(0.0, 7.0, 8):
            bev_grid.add(Line3D(axes.c2p(gx, -3.0, 0.0), axes.c2p(gx, 3.0, 0.0), color="#334155", thickness=0.006))
        for gy in np.linspace(-3.0, 3.0, 7):
            bev_grid.add(Line3D(axes.c2p(0.0, gy, 0.0), axes.c2p(7.0, gy, 0.0), color="#334155", thickness=0.006))

        # Green ego triangle at (0, 0, 0)
        ego = Polygon(
            axes.c2p(0.45, 0.0, 0.02),
            axes.c2p(-0.15, 0.28, 0.02),
            axes.c2p(-0.15, -0.28, 0.02),
            color="#22c55e",
            fill_color="#22c55e",
            fill_opacity=0.85,
            stroke_width=1.5,
        )

        # Red wireframe GT 3D vehicle box at X in [3.4, 4.6], Y in [-0.7, 0.7], Z in [0, 1.1]
        def wireframe_box(x0, x1, y0, y1, z0, z1, color="#ef4444"):
            corners = [
                (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
            ]
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            return Group(*[
                Line3D(axes.c2p(*corners[a]), axes.c2p(*corners[b]), color=color, thickness=0.015)
                for a, b in edges
            ])

        gt_box = wireframe_box(3.4, 4.6, -0.7, 0.7, 0.0, 1.1, color="#ef4444")

        # Vertical 2D camera image plane at X = 1.0 (4x3 grid) + frustum edges from (0,0,0.6)
        cam_origin = np.array([0.0, 0.0, 0.6])
        img_plane = VGroup()
        ys_img = np.linspace(-0.7, 0.7, 5)
        zs_img = np.linspace(0.15, 1.15, 4)
        for iy in range(4):
            for iz in range(3):
                is_car = iy in (1, 2) and iz in (0, 1)
                poly = Polygon(
                    axes.c2p(1.0, ys_img[iy], zs_img[iz]),
                    axes.c2p(1.0, ys_img[iy + 1], zs_img[iz]),
                    axes.c2p(1.0, ys_img[iy + 1], zs_img[iz + 1]),
                    axes.c2p(1.0, ys_img[iy], zs_img[iz + 1]),
                    color="#38bdf8" if is_car else "#64748b",
                    fill_color="#38bdf8" if is_car else "#1e293b",
                    fill_opacity=0.65 if is_car else 0.28,
                    stroke_width=1.2,
                )
                img_plane.add(poly)

        frustum = Group()
        for cy in [-0.7, 0.7]:
            for cz in [0.15, 1.15]:
                ray_dir = np.array([1.0, cy, cz]) - cam_origin
                p_far = cam_origin + 6.8 * ray_dir
                frustum.add(Line3D(axes.c2p(*cam_origin), axes.c2p(*p_far), color="#e2e8f0", thickness=0.008).set_opacity(0.45))

        # Upright camera-facing 3D labels in open dark space
        ego_lbl = Text("Ego", font_size=16, color="#4ade80", weight=BOLD)
        ego_lbl.move_to(axes.c2p(-0.45, -0.75, 0.15))
        cam_lbl = Text("Image Plane", font_size=16, color="#94a3b8", weight=BOLD)
        cam_lbl.move_to(axes.c2p(1.0, 0.0, 1.55))
        gt_lbl = Text("GT Vehicle", font_size=16, color="#fca5a5", weight=BOLD)
        gt_lbl.move_to(axes.c2p(4.0, 0.0, 1.48))
        bev_lbl = Text("BEV Grid (Z = 0)", font_size=16, color="#94a3b8", weight=BOLD)
        bev_lbl.move_to(axes.c2p(6.4, -3.45, 0.0))

        self.add(bev_grid, ego, gt_box, img_plane, frustum)
        self.add_fixed_orientation_mobjects(ego_lbl, cam_lbl, gt_lbl, bev_lbl)

        # Beat 1 (0.0-2.5s): Shoot 5 diverging viewing rays + wide Gaussian depth dots (sigma_d = 2.8)
        show_hud(
            "1. Lift: Camera Frustum Unprojection",
            "Pixels project outward along rays with wide monocular depth uncertainty (σ_d = 2.8)",
            "#38bdf8",
        )

        ray_targets = [(-0.26, 0.42), (-0.13, 0.62), (0.0, 0.55), (0.13, 0.62), (0.26, 0.42)]
        rays = Group()
        wide_dots = Group()
        depths = np.linspace(1.8, 6.4, 9)
        d_star = 3.8

        for ry, rz in ray_targets:
            dvec = np.array([1.0, ry, rz]) - cam_origin
            p_end = cam_origin + 6.6 * dvec
            rays.add(Line3D(axes.c2p(*cam_origin), axes.c2p(*p_end), color="#38bdf8", thickness=0.008).set_opacity(0.55))
            for d in depths:
                p = cam_origin + d * dvec
                if p[2] < 0.08:
                    continue
                prob = float(np.exp(-0.5 * ((d - d_star) / 1.55) ** 2))
                wide_dots.add(
                    Dot3D(axes.c2p(*p), radius=0.032 + 0.036 * prob, color="#38bdf8").set_opacity(0.30 + 0.65 * prob)
                )

        self.play(FadeIn(rays), FadeIn(wide_dots), run_time=1.8)
        self.wait(0.7)

        # Beat 2 (2.5-5.2s): Splat vertical drop lines onto Z = 0 BEV grid -> radial blue smear
        show_hud(
            "2. Splat: Monocular Radial BEV Smear",
            "Vertical sum-pooling spreads wide depth uncertainty behind the true vehicle",
            "#38bdf8",
        )

        drop_lines = VGroup()
        for ry, rz in ray_targets[::2]:
            dvec = np.array([1.0, ry, rz]) - cam_origin
            for d in [2.6, 3.8, 5.0, 6.1]:
                p = cam_origin + d * dvec
                if p[2] > 0.08:
                    drop_lines.add(
                        DashedVMobject(
                            Line(axes.c2p(*p), axes.c2p(p[0], p[1], 0.02), color="#38bdf8", stroke_width=1.6),
                            num_dashes=5,
                        )
                    )

        # Radially smeared blue BEV cells from X=2.2 to X=6.6
        smear_cells = VGroup()
        for cx in [2.4, 3.2, 4.0, 4.8, 5.6, 6.3]:
            half_w = 0.28 * cx
            intensity = float(np.exp(-0.5 * ((cx - 4.0) / 1.7) ** 2))
            cell = Polygon(
                axes.c2p(cx - 0.36, -half_w, 0.02),
                axes.c2p(cx + 0.36, -half_w, 0.02),
                axes.c2p(cx + 0.36, half_w, 0.02),
                axes.c2p(cx - 0.36, half_w, 0.02),
                color="#38bdf8",
                fill_color="#0ea5e9",
                fill_opacity=0.22 + 0.38 * intensity,
                stroke_width=0.6,
            )
            smear_cells.add(cell)

        self.play(Create(drop_lines), FadeIn(smear_cells), run_time=1.8)
        self.wait(0.9)

        # Beat 3 (5.2-8.2s): Golden 3D LiDAR hits on front L-bumper + tighten depth sigma_d = 0.5 -> crisp emerald BEV box
        show_hud(
            "3. Sharp Depth α(d | u) + LiDAR Fusion",
            "Active LiDAR hits anchor range & collapse smear into a crisp BEV box",
            "#10b981",
        )

        lidar_pts = Group()
        for ly in np.linspace(-0.68, 0.68, 7):
            for lz in [0.25, 0.65, 0.95]:
                lidar_pts.add(Dot3D(axes.c2p(3.4, ly, lz), radius=0.048, color="#f59e0b"))
        for lx in np.linspace(3.55, 4.5, 5):
            for lz in [0.35, 0.8]:
                lidar_pts.add(Dot3D(axes.c2p(lx, -0.7, lz), radius=0.046, color="#f59e0b"))

        sharp_dots = Group()
        for ry, rz in ray_targets:
            dvec = np.array([1.0, ry, rz]) - cam_origin
            for d in [3.55, 3.85, 4.15]:
                p = cam_origin + d * dvec
                sharp_dots.add(Dot3D(axes.c2p(*p), radius=0.06, color="#10b981"))

        crisp_bev = Polygon(
            axes.c2p(3.42, -0.68, 0.03),
            axes.c2p(4.58, -0.68, 0.03),
            axes.c2p(4.58, 0.68, 0.03),
            axes.c2p(3.42, 0.68, 0.03),
            color="#34d399",
            fill_color="#10b981",
            fill_opacity=0.68,
            stroke_width=2.0,
        )

        self.play(
            FadeIn(lidar_pts),
            FadeOut(drop_lines),
            ReplacementTransform(wide_dots, sharp_dots),
            ReplacementTransform(smear_cells, crisp_bev),
            run_time=1.8,
            rate_func=smooth,
        )
        self.wait(1.2)

        # Beat 4 (8.2-9.5s): Reset cleanly for loop
        self.play(
            FadeOut(rays),
            FadeOut(sharp_dots),
            FadeOut(lidar_pts),
            FadeOut(crisp_bev),
            run_time=1.1,
        )
        self.wait(0.2)
