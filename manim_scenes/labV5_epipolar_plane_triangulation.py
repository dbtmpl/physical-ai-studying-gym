from manim import *
import numpy as np


class EpipolarPlaneTriangulation3D(ThreeDScene):
    """3D epipolar plane geometry and narrow-baseline triangulation uncertainty blowup."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=58 * DEGREES, theta=-65 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[-2.5, 2.5, 1.0],
            y_range=[0.0, 6.5, 1.5],
            z_range=[-1.5, 2.2, 1.0],
            x_length=5.4,
            y_length=5.8,
            z_length=3.0,
            axis_config={"color": "#475569", "stroke_width": 1.4},
        ).shift(DOWN * 0.58)

        x_lbl = Text("Baseline x", font_size=17, color="#94a3b8", weight=BOLD)
        x_lbl.move_to(axes.c2p(3.05, 0.0, 0.0))
        y_lbl = Text("Depth Z", font_size=17, color="#94a3b8", weight=BOLD)
        y_lbl.move_to(axes.c2p(1.25, 6.85, -0.45))
        z_lbl = Text("Elevation", font_size=17, color="#94a3b8", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.55))

        o1 = np.array([-1.4, 0.0, 0.0])
        o2_wide = np.array([1.4, 0.0, 0.0])
        p_3d = np.array([0.2, 5.2, 1.1])

        o1_lbl = Text("O₁", font_size=17, color="#38bdf8", weight=BOLD)
        o1_lbl.move_to(axes.c2p(-1.4, -0.45, -0.35))
        p_lbl = Text("P", font_size=18, color="#34d399", weight=BOLD)
        p_lbl.move_to(axes.c2p(-0.15, 5.2, 1.72))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl, o1_lbl, p_lbl)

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

        def make_img_plane(center_x: float, color: str):
            # Wireframe image plane at y = 1.05 in front of camera
            w = 0.56
            h = 0.48
            pts = [
                axes.c2p(center_x - w, 1.05, -h + 0.15),
                axes.c2p(center_x + w, 1.05, -h + 0.15),
                axes.c2p(center_x + w, 1.05, h + 0.15),
                axes.c2p(center_x - w, 1.05, h + 0.15),
            ]
            return Polygon(*pts, color=color, fill_color=color, fill_opacity=0.14, stroke_width=1.8)

        cam1_dot = Dot3D(axes.c2p(*o1), radius=0.075, color="#38bdf8")
        cam1_plane = make_img_plane(-1.4, "#38bdf8")
        p_sphere = Sphere(radius=0.10, resolution=(10, 10)).set_color("#10b981").move_to(axes.c2p(*p_3d))

        cam2_x = ValueTracker(1.4)

        cam2_dot = always_redraw(lambda: Dot3D(axes.c2p(cam2_x.get_value(), 0.0, 0.0), radius=0.075, color="#f59e0b"))
        cam2_plane = always_redraw(lambda: make_img_plane(cam2_x.get_value(), "#f59e0b"))
        baseline_seg = always_redraw(
            lambda: Line3D(axes.c2p(*o1), axes.c2p(cam2_x.get_value(), 0.0, 0.0), color="#f8fafc", thickness=0.02)
        )

        legend = VGroup(
            Text("Cyan: Camera O₁  |  Amber: Camera O₂", font_size=14, color="#cbd5e1"),
            Text("Green: Scene Point P & Depth Diamond σ_Z", font_size=14, color="#10b981"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).to_corner(DL, buff=0.26)
        self.add_fixed_in_frame_mobjects(legend)

        self.add(cam1_dot, cam1_plane, cam2_dot, cam2_plane, baseline_seg, p_sphere)

        # Beat 1 (0.0-3.0s): Ray O1->P + violet epipolar plane + cyan 1D epipolar line l2 on Pi2
        show_hud(
            "1. 3D Epipolar Plane & 1D Search Line",
            "Plane span(O₁, O₂, P) restricts stereo matching onto 1D line l₂ = F·x₁",
            "#c084fc",
        )

        ray1 = Line3D(axes.c2p(*o1), axes.c2p(*p_3d), color="#38bdf8", thickness=0.018)
        # Pixel x1 where ray O1->P pierces y = 1.05
        t_pi1 = 1.05 / p_3d[1]
        x1_pt = o1 + t_pi1 * (p_3d - o1)
        x1_dot = Dot3D(axes.c2p(*x1_pt), radius=0.055, color="#38bdf8")

        epi_plane = Polygon(
            axes.c2p(*o1),
            axes.c2p(*o2_wide),
            axes.c2p(*p_3d),
            color="#a855f7",
            fill_color="#a855f7",
            fill_opacity=0.28,
            stroke_width=1.4,
        )

        # Epipolar line l2 on plane y = 1.05: intersect plane(O1, O2, P) with y = 1.05
        def proj_onto_pi2(s: float):
            q = o1 + s * (p_3d - o1)
            t = 1.05 / q[1]
            return o2_wide + t * (q - o2_wide)

        l2_start = proj_onto_pi2(0.42)
        l2_end = proj_onto_pi2(1.45)
        l2_line = Line3D(axes.c2p(*l2_start), axes.c2p(*l2_end), color="#38bdf8", thickness=0.026)

        cand_s = ValueTracker(0.55)
        cand_dot_3d = always_redraw(lambda: Dot3D(axes.c2p(*(o1 + cand_s.get_value() * (p_3d - o1))), radius=0.055, color="#c084fc"))
        cand_dot_l2 = always_redraw(lambda: Dot3D(axes.c2p(*proj_onto_pi2(cand_s.get_value())), radius=0.055, color="#38bdf8"))

        self.play(Create(ray1), FadeIn(x1_dot), run_time=0.8)
        self.play(FadeIn(epi_plane), Create(l2_line), FadeIn(cand_dot_3d), FadeIn(cand_dot_l2), run_time=0.9)
        self.play(cand_s.animate.set_value(1.25), run_time=0.7)
        self.play(cand_s.animate.set_value(1.0), run_time=0.6)

        # Beat 2 (3.0-5.5s): Pixel jitter wedges + compact emerald depth diamond at wide B = 2.8
        show_hud(
            "2. Wide Baseline Triangulation (B = 2.8)",
            "Viewing rays cross steeply -> compact emerald depth uncertainty σ_Z",
            "#10b981",
        )

        def make_ray2():
            o2 = np.array([cam2_x.get_value(), 0.0, 0.0])
            return Line3D(axes.c2p(*o2), axes.c2p(*p_3d), color="#f59e0b", thickness=0.018)

        def make_diamond():
            b = max(0.35, cam2_x.get_value() - o1[0])
            # Depth uncertainty scales inversely with baseline B: sigma_Z ~ Z^2 / (f * B)
            half_z = float(np.clip(0.95 / b, 0.30, 2.2))
            half_x = 0.18
            color = "#10b981" if b > 1.5 else ("#f59e0b" if b > 0.9 else "#ef4444")
            pts = [
                axes.c2p(p_3d[0], p_3d[1] - half_z, p_3d[2]),
                axes.c2p(p_3d[0] + half_x, p_3d[1], p_3d[2] + 0.08),
                axes.c2p(p_3d[0], p_3d[1] + half_z, p_3d[2]),
                axes.c2p(p_3d[0] - half_x, p_3d[1], p_3d[2] - 0.08),
            ]
            return Polygon(*pts, color=color, fill_color=color, fill_opacity=0.45, stroke_width=2.8)

        def make_wedge(cam_pos, col):
            dvec = p_3d - cam_pos
            dvec_n = dvec / np.linalg.norm(dvec)
            perp = np.cross(dvec_n, np.array([0.0, 0.0, 1.0]))
            perp /= np.linalg.norm(perp)
            p_l = p_3d + 0.16 * perp
            p_r = p_3d - 0.16 * perp
            return Polygon(
                axes.c2p(*cam_pos), axes.c2p(*p_l), axes.c2p(*p_r),
                color=col, fill_color=col, fill_opacity=0.14, stroke_width=0.6,
            )

        ray2_dyn = always_redraw(make_ray2)
        diamond_dyn = always_redraw(make_diamond)
        wedge1 = make_wedge(o1, "#38bdf8")
        wedge2_dyn = always_redraw(lambda: make_wedge(np.array([cam2_x.get_value(), 0.0, 0.0]), "#f59e0b"))

        self.play(
            FadeOut(epi_plane),
            FadeOut(l2_line),
            FadeOut(cand_dot_3d),
            FadeOut(cand_dot_l2),
            FadeIn(ray2_dyn),
            FadeIn(wedge1),
            FadeIn(wedge2_dyn),
            FadeIn(diamond_dyn),
            run_time=1.2,
        )
        self.wait(1.2)

        # Beat 3 (5.5-8.3s): Slide Camera 2 inward (B: 2.8 -> 0.45) -> razor-thin rays & coral-red depth blowup
        show_hud(
            "3. Narrow Baseline Depth Blowup (B = 0.45)",
            "Razor-thin ray angle stretches σ_Z ∝ Z² / (f·B) along the viewing axis",
            "#ef4444",
        )

        self.play(cam2_x.animate.set_value(-0.95), run_time=2.0, rate_func=smooth)
        self.wait(0.8)

        # Beat 4 (8.3-9.5s): Slide Camera 2 smoothly back to wide baseline B = 2.8 for seamless loop
        self.play(cam2_x.animate.set_value(1.4), FadeOut(wedge1), FadeOut(wedge2_dyn), FadeOut(diamond_dyn), FadeOut(ray2_dyn), FadeOut(ray1), FadeOut(x1_dot), run_time=1.1)
        self.wait(0.1)
