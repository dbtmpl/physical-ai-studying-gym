from manim import *
import numpy as np


class KernelParaboloidLift3D(ThreeDScene):
    """HD 3D Mercer kernel lift transforming concentric 2D rings onto a separable 3D paraboloid."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=10 * DEGREES, theta=-90 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[-1.6, 1.6, 0.8],
            y_range=[-1.6, 1.6, 0.8],
            z_range=[0.0, 2.5, 0.8],
            x_length=4.8,
            y_length=4.8,
            z_length=3.3,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 0.98)

        # Camera-facing (billboard) 3D axis labels so text stays upright during camera tilt
        x_lbl = Text("x₁", font_size=21, color="#38bdf8", weight=BOLD)
        x_lbl.move_to(axes.c2p(1.88, -0.18, 0.0))
        y_lbl = Text("x₂", font_size=21, color="#38bdf8", weight=BOLD)
        y_lbl.move_to(axes.c2p(-0.22, -1.95, 0.0))
        z_lbl = Text("z = x₁² + x₂²", font_size=20, color="#c084fc", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.95))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl)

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

        # Deterministic concentric rings: 10 inner orange (r ~ 0.45), 14 outer sky-blue (r ~ 1.15)
        rng = np.random.default_rng(42)
        inner_xy = []
        for k in range(10):
            ang = TAU * k / 10.0 + rng.uniform(-0.12, 0.12)
            rad = 0.45 + rng.uniform(-0.08, 0.08)
            inner_xy.append((rad * np.cos(ang), rad * np.sin(ang)))

        outer_xy = []
        for k in range(14):
            ang = TAU * k / 14.0 + rng.uniform(-0.10, 0.10)
            rad = 1.15 + rng.uniform(-0.09, 0.09)
            outer_xy.append((rad * np.cos(ang), rad * np.sin(ang)))

        z_lift = 0.06
        flat_mesh = Surface(
            lambda x1, x2: axes.c2p(x1, x2, z_lift),
            u_range=[-1.45, 1.45],
            v_range=[-1.45, 1.45],
            resolution=(18, 18),
            fill_color="#1e293b",
            fill_opacity=0.58,
            stroke_color="#64748b",
            stroke_width=0.65,
        )

        parab_mesh = Surface(
            lambda x1, x2: axes.c2p(x1, x2, min(z_lift + x1 * x1 + x2 * x2, 2.40)),
            u_range=[-1.45, 1.45],
            v_range=[-1.45, 1.45],
            resolution=(18, 18),
            fill_color="#1e293b",
            fill_opacity=0.58,
            stroke_color="#64748b",
            stroke_width=0.65,
        )

        dot_r = 0.08
        dot_offset = OUT * (dot_r + 0.03)
        inner_dots = Group(
            *[Dot3D(axes.c2p(x, y, z_lift) + dot_offset, radius=dot_r, color="#f97316") for x, y in inner_xy]
        )
        outer_dots = Group(
            *[Dot3D(axes.c2p(x, y, z_lift) + dot_offset, radius=dot_r, color="#38bdf8") for x, y in outer_xy]
        )

        self.add(flat_mesh, inner_dots, outer_dots)

        # Beat 1 (0.0 - 2.1s): Sweep red trial line across 2D plane failing to separate rings
        show_hud(
            "Mercer Kernel Lift: φ(x₁, x₂) = (x₁, x₂, x₁² + x₂²)",
            "1. 2D Input Space: No Straight Line Separates Concentric Rings",
            "#fb923c",
        )
        trial_line = Line(
            axes.c2p(-1.5, -1.1, z_lift) + OUT * 0.06,
            axes.c2p(1.5, -0.2, z_lift) + OUT * 0.06,
            color="#ef4444",
            stroke_width=4.2,
        )
        trial_line_end = Line(
            axes.c2p(-1.5, 0.6, z_lift) + OUT * 0.06,
            axes.c2p(1.5, 1.1, z_lift) + OUT * 0.06,
            color="#ef4444",
            stroke_width=4.2,
        )
        self.play(Create(trial_line), run_time=0.6)
        self.play(Transform(trial_line, trial_line_end), run_time=1.1, rate_func=there_and_back)
        self.play(FadeOut(trial_line), run_time=0.4)

        # Beat 2 (2.1 - 5.2s): Tilt camera to 3D while bending mesh into z = x1^2 + x2^2 + lifting dots
        show_hud(
            "Mercer Kernel Lift: φ(x₁, x₂) = (x₁, x₂, x₁² + x₂²)",
            "2. Lifting Onto z = x₁² + x₂² Separates Outer Rim From Inner Bowl",
            "#38bdf8",
        )

        lift_anims = [Transform(flat_mesh, parab_mesh)]
        for dot, (x, y) in zip(inner_dots, inner_xy):
            lift_anims.append(dot.animate.move_to(axes.c2p(x, y, z_lift + x * x + y * y) + dot_offset))
        for dot, (x, y) in zip(outer_dots, outer_xy):
            lift_anims.append(dot.animate.move_to(axes.c2p(x, y, min(z_lift + x * x + y * y, 2.40)) + dot_offset))

        self.add_fixed_orientation_mobjects(z_lbl)
        self.move_camera(
            phi=64 * DEGREES,
            theta=-48 * DEGREES,
            zoom=0.80,
            added_anims=lift_anims,
            run_time=2.8,
            rate_func=smooth,
        )
        self.wait(0.3)

        # Beat 3 (5.2 - 8.5s): Slide flat emerald hyperplane at z = 0.78 + glowing intersection ring + 2D margin
        show_hud(
            "Mercer Kernel Lift: φ(x₁, x₂) = (x₁, x₂, x₁² + x₂²)",
            "3. Flat Hyperplane in φ-Space → Circular 2D Margin",
            "#22c55e",
        )

        z_cut = z_lift + 0.72
        r_cut = np.sqrt(0.72)

        sep_plane = Surface(
            lambda x1, x2: axes.c2p(x1, x2, z_cut),
            u_range=[-1.45, 1.45],
            v_range=[-1.45, 1.45],
            resolution=(8, 8),
            fill_color="#22c55e",
            fill_opacity=0.32,
            stroke_color="#86efac",
            stroke_width=0.7,
        )

        ring_3d_pts = [axes.c2p(r_cut * np.cos(t), r_cut * np.sin(t), z_cut) + OUT * 0.02 for t in np.linspace(0, TAU, 80)]
        ring_3d = VMobject(color="#4ade80", stroke_width=5.5).set_points_smoothly(ring_3d_pts)

        ring_2d_pts = [axes.c2p(r_cut * np.cos(t), r_cut * np.sin(t), 0.01) for t in np.linspace(0, TAU, 80)]
        ring_2d = VMobject(color="#22c55e", stroke_width=4.5).set_points_smoothly(ring_2d_pts)

        proj_lines = VGroup(
            *[
                DashedLine(
                    axes.c2p(r_cut * np.cos(a), r_cut * np.sin(a), z_cut),
                    axes.c2p(r_cut * np.cos(a), r_cut * np.sin(a), 0.01),
                    color="#4ade80",
                    stroke_width=1.8,
                )
                for a in np.linspace(0, TAU, 8, endpoint=False)
            ]
        )

        self.play(FadeIn(sep_plane), Create(ring_3d), run_time=1.2)
        self.play(Create(proj_lines), TransformFromCopy(ring_3d, ring_2d), run_time=1.2)
        self.wait(0.9)
