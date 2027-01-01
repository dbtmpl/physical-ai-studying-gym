from manim import *
import numpy as np


class PfOdeSpacetime3D(ThreeDScene):
    """HD 3D space-time tube contrasting jagged Reverse Score SDE paths vs smooth Probability Flow ODE streamlines."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=64 * DEGREES, theta=-44 * DEGREES, zoom=0.78)

        axes = ThreeDAxes(
            x_range=[-3.0, 3.0, 1.5],
            y_range=[-3.0, 3.0, 1.5],
            z_range=[0.0, 1.1, 0.25],
            x_length=5.4,
            y_length=5.4,
            z_length=3.5,
            axis_config={"color": "#94a3b8", "stroke_width": 2.1},
        ).shift(DOWN * 0.80)

        x_lbl = Text("x₁", font_size=22, color="#60a5fa", weight=BOLD)
        x_lbl.move_to(axes.c2p(3.35, 0.0, 0.0))
        y_lbl = Text("x₂", font_size=22, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, 3.35, 0.0))
        z_lbl = Text("t (1 = noise → 0 = data)", font_size=19, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.24))

        # Two data clusters at t = 0: c0 = (-1.5, -1.0) blue, c1 = (+1.5, +1.0) orange
        c0 = np.array([-1.5, -1.0])
        c1 = np.array([1.5, 1.0])

        # 5 horizontal time-marginal density contour rings p_t(x)
        marginal_slices = VGroup()
        t_levels = [1.0, 0.75, 0.50, 0.25, 0.0]
        for t in t_levels:
            z_draw = t + (0.015 if t == 0.0 else 0.0)
            if t >= 0.70:
                r = 1.65 + 0.55 * t
                ring = ParametricFunction(
                    lambda a, r=r, z=z_draw: axes.c2p(r * np.cos(a), r * np.sin(a), z),
                    t_range=[0, TAU, 0.12],
                    color="#94a3b8" if t == 1.0 else "#a78bfa",
                    stroke_width=2.2,
                    stroke_opacity=0.58,
                )
                ring.set_fill("#6366f1", opacity=0.08)
                marginal_slices.add(ring)
            else:
                mix = 1.0 - t / 0.70
                r_lobe = 0.42 + 0.85 * (t / 0.70)
                m0 = mix * c0
                m1 = mix * c1
                ring0 = ParametricFunction(
                    lambda a, m=m0, r=r_lobe, z=z_draw: axes.c2p(m[0] + r * np.cos(a), m[1] + r * np.sin(a), z),
                    t_range=[0, TAU, 0.15],
                    color="#38bdf8" if t > 0 else "#2563eb",
                    stroke_width=2.4 if t == 0 else 1.8,
                    stroke_opacity=0.88 if t == 0 else 0.58,
                )
                ring0.set_fill("#2563eb", opacity=0.18 if t == 0 else 0.08)
                ring1 = ParametricFunction(
                    lambda a, m=m1, r=r_lobe, z=z_draw: axes.c2p(m[0] + r * np.cos(a), m[1] + r * np.sin(a), z),
                    t_range=[0, TAU, 0.15],
                    color="#fb923c" if t > 0 else "#f97316",
                    stroke_width=2.4 if t == 0 else 1.8,
                    stroke_opacity=0.88 if t == 0 else 0.58,
                )
                ring1.set_fill("#f97316", opacity=0.18 if t == 0 else 0.08)
                marginal_slices.add(ring0, ring1)

        c0_dot = Dot3D(axes.c2p(c0[0], c0[1], 0.0) + OUT * 0.08, radius=0.085, color="#3b82f6")
        c1_dot = Dot3D(axes.c2p(c1[0], c1[1], 0.0) + OUT * 0.08, radius=0.085, color="#f97316")
        c0_lbl = Text("c₀ (data)", font_size=18, color="#60a5fa", weight=BOLD)
        c0_lbl.move_to(axes.c2p(c0[0] - 0.85, c0[1] - 0.65, 0.06))
        c1_lbl = Text("c₁ (data)", font_size=18, color="#fb923c", weight=BOLD)
        c1_lbl.move_to(axes.c2p(c1[0] + 0.90, c1[1] + 0.60, 0.06))

        # Grey inward Tweedie score arrows on t = 0.50 plane
        score_arrows = Group()
        for ang in np.linspace(0, TAU, 6, endpoint=False):
            p_out = np.array([2.15 * np.cos(ang), 2.15 * np.sin(ang)])
            target = c0 * 0.45 if np.dot(p_out, c0) > 0 else c1 * 0.45
            vec = target - p_out
            vec = vec / (np.linalg.norm(vec) + 1e-6) * 0.55
            arr = Arrow3D(
                start=axes.c2p(p_out[0], p_out[1], 0.50),
                end=axes.c2p(p_out[0] + vec[0], p_out[1] + vec[1], 0.50),
                color="#94a3b8",
                thickness=0.015,
            )
            score_arrows.add(arr)
        score_lbl = Text("∇ log p_t(x)", font_size=18, color="#cbd5e1", weight=BOLD)
        score_lbl.move_to(axes.c2p(2.20, 2.65, 0.58))

        self.add(axes, marginal_slices, c0_dot, c1_dot, score_arrows)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl, c0_lbl, c1_lbl, score_lbl)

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

        # Build 6 paired trajectories: jagged SDE vs smooth PF-ODE
        rng = np.random.default_rng(7)
        n_steps = 44
        ts = np.linspace(1.0, 0.0, n_steps)
        starts = [
            (np.array([-1.9, -0.3]), c0, 0),
            (np.array([-0.7, -1.8]), c0, 0),
            (np.array([-1.2, 0.9]), c0, 0),
            (np.array([1.9, 0.3]), c1, 1),
            (np.array([0.8, 1.8]), c1, 1),
            (np.array([1.3, -0.8]), c1, 1),
        ]

        sde_curves = VGroup()
        ode_curves = VGroup()
        for idx, (x_start, x_end, cluster) in enumerate(starts):
            ode_pts = []
            sde_pts = []
            jitter_acc = np.zeros(2)
            for k, t in enumerate(ts):
                s = 1.0 - t
                blend = 3 * s * s - 2 * s * s * s
                base_xy = (1.0 - blend) * x_start + blend * (x_end + np.array([0.18 * np.cos(idx), 0.18 * np.sin(idx)]))
                z_pt = t + (0.04 if t == 0.0 else 0.0)
                ode_pts.append(axes.c2p(base_xy[0], base_xy[1], z_pt))

                envelope = np.sin(np.pi * t)
                if 0 < k < n_steps - 1:
                    jitter_acc = 0.45 * jitter_acc + rng.normal(0.0, 0.28, size=2)
                else:
                    jitter_acc = np.zeros(2)
                sde_xy = base_xy + envelope * jitter_acc
                sde_pts.append(axes.c2p(sde_xy[0], sde_xy[1], z_pt))

            sde_color = "#f59e0b" if cluster == 0 else "#a855f7"
            ode_color = "#06b6d4" if cluster == 0 else "#fb923c"

            sde_vm = VMobject(color=sde_color, stroke_width=2.8)
            sde_vm.set_points_as_corners(sde_pts)
            sde_curves.add(sde_vm)

            ode_vm = VMobject(color=ode_color, stroke_width=3.6)
            ode_vm.set_points_smoothly(ode_pts)
            ode_curves.add(ode_vm)

        # Beat 1: Jagged Brownian Score-SDE paths descend from t=1 to t=0
        show_hud(
            "1. Reverse Score SDE: Stochastic Brownian Kicks",
            "Random thermal noise makes paths zig-zag · Curvature = 6.51",
            "#fb923c",
        )

        self.begin_ambient_camera_rotation(rate=0.04)

        sde_beads = Group(*[
            Sphere(radius=0.08, resolution=(8, 8), color="#f59e0b" if i < 3 else "#c084fc")
            .set_color("#f59e0b" if i < 3 else "#c084fc")
            .move_to(sde_curves[i].get_start())
            for i in range(6)
        ])
        self.play(FadeIn(sde_beads), run_time=0.35)
        self.play(
            *[Create(sde_curves[i]) for i in range(6)],
            *[MoveAlongPath(sde_beads[i], sde_curves[i]) for i in range(6)],
            run_time=2.55,
            rate_func=linear,
        )
        self.wait(0.55)

        # Beat 2: Untangle jagged SDE paths into smooth PF-ODE streamlines
        show_hud(
            "2. Probability Flow ODE: ½ Score Drift, Zero Noise",
            "Exact same time marginals p_t(x) · Curvature drops to 1.10",
            "#38bdf8",
        )

        self.play(
            FadeOut(sde_beads),
            *[ReplacementTransform(sde_curves[i], ode_curves[i]) for i in range(6)],
            run_time=2.1,
            rate_func=smooth,
        )
        self.wait(0.45)

        # Beat 3: Glowing sample beads glide smoothly down PF-ODE streamlines
        ode_beads = Group(*[
            Sphere(radius=0.085, resolution=(8, 8), color="#38bdf8" if i < 3 else "#fb923c")
            .set_color("#38bdf8" if i < 3 else "#fb923c")
            .move_to(ode_curves[i].get_start())
            for i in range(6)
        ])
        self.play(FadeIn(ode_beads), run_time=0.25)
        self.play(
            *[MoveAlongPath(ode_beads[i], ode_curves[i]) for i in range(6)],
            run_time=1.8,
            rate_func=smooth,
        )
        self.stop_ambient_camera_rotation()
        self.wait(0.9)
