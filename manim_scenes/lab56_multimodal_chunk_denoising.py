from manim import *
import numpy as np


class MultimodalChunkDenoising3D(ThreeDScene):
    """3D multimodal score landscape and receding-horizon diffusion chunk denoising."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=50 * DEGREES, theta=-65 * DEGREES, zoom=0.82)
        self.begin_ambient_camera_rotation(rate=3 * DEGREES)

        axes = ThreeDAxes(
            x_range=[0.0, 4.0, 1.0],
            y_range=[-2.2, 2.2, 1.1],
            z_range=[0.0, 1.5, 0.5],
            x_length=5.6,
            y_length=4.4,
            z_length=2.4,
            axis_config={"color": "#64748b", "stroke_width": 1.8},
        ).shift(DOWN * 0.60)

        x_lbl = Text("Forward x", font_size=18, color="#94a3b8", weight=BOLD)
        x_lbl.move_to(axes.c2p(4.45, -0.35, 0.0))
        y_lbl = Text("Lateral y", font_size=18, color="#94a3b8", weight=BOLD)
        y_lbl.move_to(axes.c2p(-0.20, -2.62, 0.0))
        z_lbl = Text("Density p(a | o)", font_size=18, color="#cbd5e1", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.72))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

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

        active_badges = []

        def set_badges(items):
            if active_badges:
                self.remove(*active_badges)
                self.remove_fixed_in_frame_mobjects(*active_badges)
                active_badges.clear()
            if not items:
                return
            grp = VGroup(*[Text(txt, font_size=16, color=col) for txt, col in items])
            grp.arrange(DOWN, aligned_edge=LEFT, buff=0.10)
            grp.to_corner(DL, buff=0.30)
            self.add_fixed_in_frame_mobjects(grp)
            active_badges.append(grp)

        def ridge_y(x: float, sign: float = 1.0) -> float:
            return sign * 1.15 * np.sin(np.pi * x / 4.0)

        def density(x: float, y: float) -> float:
            y_l = ridge_y(x, 1.0)
            y_r = ridge_y(x, -1.0)
            env = 0.25 + 0.75 * np.sin(np.pi * x / 4.0)
            g_l = np.exp(-((y - y_l) ** 2) / (2.0 * 0.30**2))
            g_r = np.exp(-((y - y_r) ** 2) / (2.0 * 0.30**2))
            obs = np.exp(-((x - 2.0) ** 2 + y**2) / (2.0 * 0.48**2))
            return float(np.clip(1.05 * env * (g_l + g_r) * (1.0 - 0.92 * obs), 0.0, 1.35))

        landscape = Surface(
            lambda u, v: axes.c2p(u, v, density(u, v)),
            u_range=[0.0, 4.0],
            v_range=[-2.1, 2.1],
            resolution=(24, 20),
            fill_color="#0ea5e9",
            fill_opacity=0.52,
            stroke_color="#38bdf8",
            stroke_width=0.7,
        )

        # Obstacle cylinder scaled to axis units at (x=2.0, y=0.0)
        sx = np.linalg.norm(axes.c2p(1.0, 0.0, 0.0) - axes.c2p(0.0, 0.0, 0.0))
        sz = np.linalg.norm(axes.c2p(0.0, 0.0, 1.0) - axes.c2p(0.0, 0.0, 0.0))
        obstacle = Cylinder(
            radius=0.42 * sx,
            height=1.1 * sz,
            direction=OUT,
            resolution=(16, 4),
            fill_color="#ef4444",
            fill_opacity=0.48,
            stroke_color="#fca5a5",
            stroke_width=0.8,
        ).move_to(axes.c2p(2.0, 0.0, 0.55))

        self.add(landscape, obstacle)

        # Beat 1 (0.0-2.5s): Dashed red MSE mean curve colliding into cylinder
        show_hud(
            "1. Multimodal Action Landscape: MSE Mode-Averaging Trap",
            "MSE Mean E[a | o] averages Left & Right branches straight into the obstacle",
            "#f87171",
        )
        mse_pts = [axes.c2p(x, 0.0, density(x, 0.0)) + OUT * 0.08 for x in np.linspace(0.05, 1.60, 20)]
        mse_path = DashedVMobject(
            VMobject(color="#ef4444", stroke_width=4.5).set_points_as_corners(mse_pts),
            num_dashes=14,
        )
        pulse_r = 0.13
        pulse = Sphere(radius=pulse_r, resolution=(10, 10)).set_color("#ef4444").set_opacity(0.85)
        pulse.move_to(axes.c2p(1.56, 0.0, density(1.56, 0.0)) + OUT * (pulse_r + 0.04))

        self.play(Create(mse_path), run_time=1.3)
        self.play(FadeIn(pulse, scale=0.3), run_time=0.4)
        self.play(pulse.animate.scale(1.8).set_opacity(0.0), run_time=0.6)
        self.remove(pulse)
        self.wait(0.2)

        # Beat 2 (2.5-6.0s): 32-step Gaussian noise ribbon denoised onto Left ridge
        rng = np.random.default_rng(7)
        xs = np.linspace(0.1, 3.9, 32)
        noise_y = rng.normal(0.0, 0.55, size=32)
        noise_z = np.clip(0.92 + rng.normal(0.0, 0.16, size=32), 0.50, 1.38)

        clean_y = np.array([ridge_y(x, 1.0) for x in xs])
        clean_z = np.array([density(x, y) for x, y in zip(xs, clean_y)])

        dot_r = 0.045

        def make_ribbon(alpha: float, color: str, width: float = 3.5):
            ys = (1.0 - alpha) * noise_y + alpha * clean_y
            zs = (1.0 - alpha) * noise_z + alpha * clean_z
            pts = [axes.c2p(x, y, z) + OUT * (dot_r + 0.03) for x, y, z in zip(xs, ys, zs)]
            curve = VMobject(color=color, stroke_width=width).set_points_smoothly(pts)
            dots = Group(*[Dot3D(p, radius=dot_r, color=color) for p in pts[::2]])
            return Group(curve, dots)

        # Score field arrows pointing from valley toward Left ridge
        score_arrows = Group()
        for x_s in [0.9, 1.6, 2.4, 3.1]:
            p0 = axes.c2p(x_s, 0.25, 0.58)
            p1 = axes.c2p(x_s, ridge_y(x_s, 1.0) * 0.85, density(x_s, ridge_y(x_s, 1.0)) + 0.12)
            score_arrows.add(Arrow3D(p0, p1, color="#38bdf8", thickness=0.014, base_radius=0.045))

        show_hud(
            "2. DDIM Chunk Denoising (Tp = 32)",
            "Score ∇ log p pulls a noisy 32-step chunk onto one coherent Left ridge",
            "#38bdf8",
        )

        ribbon = make_ribbon(0.0, "#a855f7", width=3.0)
        mid_ribbon = make_ribbon(0.45, "#c084fc", width=3.4)
        clean_ribbon = make_ribbon(1.0, "#10b981", width=4.2)

        self.play(FadeOut(mse_path), FadeIn(ribbon), FadeIn(score_arrows), run_time=0.8)
        self.play(Transform(ribbon, mid_ribbon), run_time=1.0, rate_func=smooth)
        self.play(Transform(ribbon, clean_ribbon), FadeOut(score_arrows), run_time=1.3, rate_func=smooth)

        set_badges([("Denoised Chunk (Tp = 32)", "#10b981")])
        self.wait(0.4)

        # Beat 3 (6.0-8.0s): Highlight first 8 waypoints in bright gold (Executed Slice Ta = 8)
        show_hud(
            "3. Receding-Horizon Execution (Ta = 8)",
            "Execute only the first Ta = 8 steps, then replan fresh from new observations",
            "#f59e0b",
        )

        exec_r = 0.062
        exec_pts = [axes.c2p(xs[i], clean_y[i], clean_z[i]) + OUT * (exec_r + 0.04) for i in range(8)]
        exec_curve = VMobject(color="#f59e0b", stroke_width=7.5).set_points_smoothly(exec_pts)
        exec_dots = Group(*[Dot3D(p, radius=exec_r, color="#fbbf24") for p in exec_pts])
        exec_group = Group(exec_curve, exec_dots)

        set_badges([
            ("Executed Slice (Ta = 8)", "#fbbf24"),
            ("Denoised Chunk (Tp = 32)", "#10b981"),
        ])

        self.play(
            ribbon.animate.set_opacity(0.35),
            Create(exec_curve),
            FadeIn(exec_dots),
            run_time=1.2,
        )
        self.wait(0.8)

        # Beat 4 (8.0-9.0s): Smooth reset for seamless loop
        set_badges([])
        self.play(FadeOut(ribbon), FadeOut(exec_group), run_time=0.9)
        self.wait(0.1)
