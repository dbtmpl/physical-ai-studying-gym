from manim import *
import numpy as np


def rosenbrock_u(x1: float, x2: float) -> float:
    return float(0.35 * x1 * x1 + 2.2 * (x2 - 0.45 * x1 * x1) ** 2)


def rosenbrock_grad(x1: float, x2: float) -> np.ndarray:
    diff = x2 - 0.45 * x1 * x1
    du_dx1 = 0.70 * x1 - 3.96 * x1 * diff
    du_dx2 = 4.4 * diff
    return np.array([du_dx1, du_dx2], dtype=float)


def canyon_z(x1: float, x2: float) -> float:
    """Shift canyon cleanly above z = 0 so the base (x1, x2) axes sit below the surface."""
    return 0.38 + min(rosenbrock_u(x1, x2), 4.10)


class HmcCanyon3D(ThreeDScene):
    """HD 3D visualization contrasting Random-Walk MH bouncing off canyon walls vs Symplectic HMC gliding smoothly."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-54 * DEGREES, zoom=0.76)

        axes = ThreeDAxes(
            x_range=[-2.2, 2.2, 1.1],
            y_range=[-0.8, 3.8, 1.0],
            z_range=[0.0, 5.8, 1.0],
            x_length=5.4,
            y_length=5.2,
            z_length=3.6,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 0.95)

        x_lbl = Text("x₁", font_size=22, color="#60a5fa", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.50, 0.0, 0.0))
        y_lbl = Text("x₂", font_size=22, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, 4.25, 0.0))
        z_lbl = Text("U(x) = -ln p(x)", font_size=20, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 6.20))

        def canyon_fn(u, v):
            return axes.c2p(u, v, canyon_z(u, v))

        canyon = Surface(
            canyon_fn,
            u_range=[-2.1, 2.1],
            v_range=[-0.6, 3.0],
            resolution=(24, 24),
            fill_color="#2563eb",
            fill_opacity=0.58,
            stroke_color="#60a5fa",
            stroke_width=0.5,
        )

        # Glowing valley floor and two equipotential contour curves floating slightly above surface
        valley_curve = ParametricFunction(
            lambda t: axes.c2p(t, 0.45 * t * t, canyon_z(t, 0.45 * t * t)) + OUT * 0.03,
            t_range=[-2.0, 2.0, 0.08],
            color="#38bdf8",
            stroke_width=3.5,
        )
        rim_inner = ParametricFunction(
            lambda t: axes.c2p(t, 0.45 * t * t + 0.42, canyon_z(t, 0.45 * t * t + 0.42)) + OUT * 0.03,
            t_range=[-1.9, 1.9, 0.1],
            color="#7dd3fc",
            stroke_width=1.6,
            stroke_opacity=0.65,
        )
        rim_outer = ParametricFunction(
            lambda t: axes.c2p(t, 0.45 * t * t - 0.42, canyon_z(t, 0.45 * t * t - 0.42)) + OUT * 0.03,
            t_range=[-1.9, 1.9, 0.1],
            color="#7dd3fc",
            stroke_width=1.6,
            stroke_opacity=0.65,
        )

        self.add(axes, canyon, valley_curve, rim_inner, rim_outer)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=27, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.09)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        def ball_pos(x1: float, x2: float, radius: float):
            return axes.c2p(x1, x2, canyon_z(x1, x2)) + OUT * (radius + 0.04)

        # Beat 1: Random-Walk MH bouncing off canyon walls near left bend
        show_hud(
            "1. Random-Walk Metropolis: Blind Isotropic Hops",
            "Steep canyon walls cause repeated rejections and slow drift",
            "#fb923c",
        )

        self.begin_ambient_camera_rotation(rate=0.05)

        rw_r = 0.11
        rw_start = np.array([-1.50, 1.0125])
        rw_ball = Sphere(radius=rw_r, color="#f59e0b").set_color("#f59e0b")
        rw_ball.move_to(ball_pos(rw_start[0], rw_start[1], rw_r))
        self.play(FadeIn(rw_ball), run_time=0.4)

        rw_proposals = [
            (np.array([-1.18, 1.48]), False),
            (np.array([-1.78, 0.56]), False),
            (np.array([-1.34, 0.82]), True),
            (np.array([-0.96, 1.28]), False),
            (np.array([-1.65, 0.42]), False),
            (np.array([-1.18, 0.64]), True),
            (np.array([-0.78, 1.15]), False),
        ]

        cur_pos = rw_start.copy()
        rw_lines = VGroup()
        rw_marks = []
        for prop, accepted in rw_proposals:
            p_cur = ball_pos(cur_pos[0], cur_pos[1], rw_r)
            p_prop = ball_pos(prop[0], prop[1], rw_r)
            hop_line = Line(p_cur, p_prop, color="#f59e0b" if accepted else "#ef4444", stroke_width=2.6)
            if accepted:
                self.play(Create(hop_line), rw_ball.animate.move_to(p_prop), run_time=0.38)
                rw_lines.add(hop_line)
                cur_pos = prop.copy()
            else:
                x_mark = Text("✕", font_size=22, color="#ef4444", weight=BOLD)
                x_mark.move_to(p_prop + OUT * 0.22)
                self.add_fixed_orientation_mobjects(x_mark)
                self.play(Create(hop_line), rw_ball.animate.move_to(p_prop), FadeIn(x_mark), run_time=0.22)
                self.play(rw_ball.animate.move_to(p_cur), FadeOut(hop_line), run_time=0.20)
                rw_marks.append(x_mark)

        self.wait(0.3)

        # Beat 2: Symplectic HMC gliding smoothly along the curved canyon
        show_hud(
            "2. Symplectic HMC: H(x, v) = U(x) + ½‖v‖²",
            "Leapfrog momentum glides around the bend: ΔH ≈ 0.004 · 99% Accept",
            "#34d399",
        )

        # Exact symplectic leapfrog trajectory staying strictly inside canyon domain
        q = np.array([-1.50, 1.0125], dtype=float)
        v = np.array([0.85, -1.35], dtype=float)
        dt = 0.035
        n_sub = 3
        n_ticks = 22
        hmc_pts = [q.copy()]
        for _ in range(n_ticks):
            for _ in range(n_sub):
                v = v - 0.5 * dt * rosenbrock_grad(q[0], q[1])
                q = q + dt * v
                v = v - 0.5 * dt * rosenbrock_grad(q[0], q[1])
            hmc_pts.append(q.copy())

        hmc_r = 0.12
        hmc_3d_ball = [ball_pos(pt[0], pt[1], hmc_r) for pt in hmc_pts]
        hmc_3d_trail = [axes.c2p(pt[0], pt[1], canyon_z(pt[0], pt[1])) + OUT * 0.06 for pt in hmc_pts]

        hmc_ball = Sphere(radius=hmc_r, color="#10b981").set_color("#10b981")
        hmc_ball.move_to(hmc_3d_ball[0])

        v0_end = ball_pos(hmc_pts[0][0] + 0.45, hmc_pts[0][1] - 0.65, hmc_r) + OUT * 0.12
        mom_arrow = Arrow3D(start=hmc_3d_ball[0], end=v0_end, color="#34d399", thickness=0.024)
        v0_lbl = Text("v₀", font_size=22, color="#34d399", weight=BOLD)
        v0_lbl.move_to(v0_end + OUT * 0.28)
        self.add_fixed_orientation_mobjects(v0_lbl)

        self.play(
            FadeOut(rw_ball),
            FadeOut(rw_lines),
            *[FadeOut(m) for m in rw_marks],
            FadeIn(hmc_ball),
            Create(mom_arrow),
            FadeIn(v0_lbl),
            run_time=0.6,
        )
        if rw_marks:
            self.remove(*rw_marks)
            self.remove_fixed_orientation_mobjects(*rw_marks)

        hmc_trail = VMobject(color="#10b981", stroke_width=4.5)
        hmc_trail.set_points_smoothly(hmc_3d_trail)
        hmc_ball_path = VMobject()
        hmc_ball_path.set_points_smoothly(hmc_3d_ball)
        tick_dots = Group(*[Dot3D(p + OUT * 0.02, radius=0.045, color="#6ee7b7") for p in hmc_3d_trail[1::2]])

        self.play(
            FadeOut(mom_arrow),
            FadeOut(v0_lbl),
            Create(hmc_trail),
            MoveAlongPath(hmc_ball, hmc_ball_path),
            LaggedStart(*[FadeIn(d, scale=0.6) for d in tick_dots], lag_ratio=0.08),
            run_time=3.0,
            rate_func=smooth,
        )
        self.remove(v0_lbl)
        self.remove_fixed_orientation_mobjects(v0_lbl)

        self.stop_ambient_camera_rotation()
        self.wait(1.0)
