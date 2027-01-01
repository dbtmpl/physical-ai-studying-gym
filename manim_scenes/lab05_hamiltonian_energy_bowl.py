from manim import *
import numpy as np


class HamiltonianEnergyBowl3D(ThreeDScene):
    """HD 3D Hamiltonian energy bowl contrasting Forward Euler, Backward Euler, and Störmer-Verlet."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[-2.8, 2.8, 1.4],
            y_range=[-2.8, 2.8, 1.4],
            z_range=[0.0, 4.4, 1.4],
            x_length=5.2,
            y_length=5.2,
            z_length=3.3,
            axis_config={"color": "#94a3b8", "stroke_width": 2.2},
        ).shift(DOWN * 0.90)

        # Camera-facing (billboard) 3D axis labels placed in open dark space
        x_lbl = Text("Position q", font_size=20, color="#38bdf8", weight=BOLD)
        x_lbl.move_to(axes.c2p(3.25, -0.35, 0.0))
        y_lbl = Text("Momentum p", font_size=20, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.65, 4.35, 0.0))
        z_lbl = Text("Energy H", font_size=20, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 5.25))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        # Clean HUD swap helper (always removes from both scene and fixed_in_frame list)
        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=26, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=19, color=sub_color)
            s.next_to(t, DOWN, buff=0.10)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        # Paraboloid bowl H(q, p) = 0.5 * (q^2 + p^2) in polar coordinates, lifted slightly so base axes stay cleanly below
        z_lift = 0.08
        bowl = Surface(
            lambda r, th: axes.c2p(
                r * np.cos(th),
                r * np.sin(th),
                min(z_lift + 0.5 * r * r, 4.18),
            ),
            u_range=[0.04, 2.82],
            v_range=[0.0, TAU],
            resolution=(20, 32),
            fill_color="#1e3a8a",
            fill_opacity=0.52,
            stroke_color="#94a3b8",
            stroke_width=0.55,
        )

        r0 = 1.8
        h0 = z_lift + 0.5 * r0 * r0  # 1.70
        ring_pts = [
            axes.c2p(r0 * np.cos(t), r0 * np.sin(t), h0) + OUT * 0.03
            for t in np.linspace(0, TAU, 96)
        ]
        level_ring = VMobject(color="#22c55e", stroke_width=4.5).set_points_smoothly(ring_pts)

        floor_pts = [axes.c2p(r0 * np.cos(t), r0 * np.sin(t), 0.0) for t in np.linspace(0, TAU, 96)]
        floor_ring = DashedVMobject(
            VMobject(color="#475569", stroke_width=2.0).set_points_smoothly(floor_pts),
            num_dashes=32,
        )

        start_r = 0.10
        start_sphere = Sphere(radius=start_r, color="#f8fafc").set_color("#f8fafc")
        start_sphere.move_to(axes.c2p(r0, 0.0, h0) + OUT * (start_r + 0.03))

        # Beat 1 (0.0 - 1.8s): Show bowl, ring, spawn white start sphere and pulse H0 ring
        show_hud(
            "Hamiltonian Energy Bowl H(q, p) = ½(p² + ω²q²)",
            "1. True Frictionless Orbit: Constant Energy Ring H = H₀",
            "#22c55e",
        )
        self.add(bowl, floor_ring)
        self.play(Create(level_ring), FadeIn(start_sphere), run_time=1.0)
        self.play(Indicate(level_ring, color="#4ade80", scale_factor=1.03), run_time=0.8)

        # Compute 28-step trajectories (omega = 1, dt = 0.168)
        dt = 0.168
        n_steps = 28
        ball_r = 0.09
        ball_offset = OUT * (ball_r + 0.03)
        path_offset = OUT * 0.035

        def surf_pt(q_val: float, p_val: float):
            return axes.c2p(q_val, p_val, min(z_lift + 0.5 * (q_val * q_val + p_val * p_val), 4.18))

        # Forward Euler (climbs bowl to H > 3.5)
        q, p = r0, 0.0
        fwd_raw = [surf_pt(q, p)]
        for _ in range(n_steps):
            qn = q + dt * p
            pn = p - dt * q
            q, p = qn, pn
            fwd_raw.append(surf_pt(q, p))

        # Backward Euler (drains inward toward origin)
        q, p = r0, 0.0
        bwd_raw = [surf_pt(q, p)]
        denom = 1.0 + dt * dt
        for _ in range(n_steps):
            qn = (q + dt * p) / denom
            pn = (p - dt * q) / denom
            q, p = qn, pn
            bwd_raw.append(surf_pt(q, p))

        # Störmer-Verlet (stays locked on H0 ring)
        q, p = r0, 0.0
        ver_raw = [surf_pt(q, p)]
        for _ in range(n_steps):
            p_half = p - 0.5 * dt * q
            qn = q + dt * p_half
            pn = p_half - 0.5 * dt * qn
            q, p = qn, pn
            ver_raw.append(surf_pt(q, p))

        fwd_path = VMobject(color="#ef4444", stroke_width=4.0).set_points_as_corners([pt + path_offset for pt in fwd_raw])
        bwd_path = VMobject(color="#f97316", stroke_width=4.0).set_points_as_corners([pt + path_offset for pt in bwd_raw])
        ver_path = VMobject(color="#22c55e", stroke_width=4.5).set_points_as_corners([pt + path_offset for pt in ver_raw])

        fwd_ball_path = VMobject().set_points_as_corners([pt + ball_offset for pt in fwd_raw])
        bwd_ball_path = VMobject().set_points_as_corners([pt + ball_offset for pt in bwd_raw])
        ver_ball_path = VMobject().set_points_as_corners([pt + ball_offset for pt in ver_raw])

        fwd_ball = Sphere(radius=ball_r, color="#ef4444").set_color("#ef4444").move_to(fwd_raw[0] + ball_offset)
        bwd_ball = Sphere(radius=ball_r, color="#f97316").set_color("#f97316").move_to(bwd_raw[0] + ball_offset)
        ver_ball = Sphere(radius=ball_r, color="#22c55e").set_color("#22c55e").move_to(ver_raw[0] + ball_offset)

        # Fixed-frame legend for Beat 2
        leg_fwd = Text("Fwd Euler: ΔH > 0", font_size=17, color="#ef4444")
        leg_bwd = Text("Bwd Euler: ΔH < 0", font_size=17, color="#f97316")
        leg_ver = Text("Verlet: H ≈ H₀", font_size=17, color="#22c55e")
        legend = VGroup(leg_fwd, leg_bwd, leg_ver).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        legend.to_corner(DR, buff=0.35)

        show_hud(
            "Hamiltonian Energy Bowl H(q, p) = ½(p² + ω²q²)",
            "2. Explicit Drift vs. Implicit Damping vs. Symplectic Orbit",
            "#38bdf8",
        )
        self.add_fixed_in_frame_mobjects(legend)

        # Beat 2 (1.8 - 5.6s): Trace all three 28-step trajectories simultaneously
        self.add(fwd_ball, bwd_ball, ver_ball)
        self.play(
            FadeOut(start_sphere),
            Create(fwd_path, rate_func=linear),
            Create(bwd_path, rate_func=linear),
            Create(ver_path, rate_func=linear),
            MoveAlongPath(fwd_ball, fwd_ball_path, rate_func=linear),
            MoveAlongPath(bwd_ball, bwd_ball_path, rate_func=linear),
            MoveAlongPath(ver_ball, ver_ball_path, rate_func=linear),
            run_time=3.8,
        )

        # Beat 3 (5.6 - 8.5s): Drop vertical projection lines onto z = 0 showing phase-space area
        def make_drop(pt3d, color):
            q_val, p_val, _ = axes.p2c(pt3d)
            return DashedLine(pt3d, axes.c2p(q_val, p_val, 0.0), color=color, stroke_width=2.2)

        drops = VGroup(
            make_drop(fwd_raw[-1], "#ef4444"),
            make_drop(bwd_raw[-1], "#f97316"),
            make_drop(ver_raw[-1], "#22c55e"),
        )

        # Phase-space area patches on z = 0 around final (q, p) states
        def patch_at(pt3d, scale_a, scale_b, shear, color):
            qc, pc, _ = axes.p2c(pt3d)
            base = np.array([[-0.22, -0.22], [0.22, -0.22], [0.22, 0.22], [-0.22, 0.22]])
            mat = np.array([[scale_a, shear], [0.0, scale_b]])
            pts = [axes.c2p(qc + v[0], pc + v[1], 0.01) for v in (base @ mat.T)]
            return Polygon(*pts, color=color, fill_color=color, fill_opacity=0.48, stroke_width=2.2)

        fwd_patch = patch_at(fwd_raw[-1], 1.55, 1.55, 0.0, "#ef4444")
        bwd_patch = patch_at(bwd_raw[-1], 0.62, 0.62, 0.0, "#f97316")
        ver_patch = patch_at(ver_raw[-1], 1.0, 1.0, 0.45, "#22c55e")

        show_hud(
            "Hamiltonian Energy Bowl H(q, p) = ½(p² + ω²q²)",
            "3. Verlet: det J = 1.00 (Equal-Area Shear vs. Swollen / Shrunken Patches)",
            "#22c55e",
        )

        self.play(
            Create(drops),
            FadeIn(fwd_patch),
            FadeIn(bwd_patch),
            FadeIn(ver_patch),
            run_time=1.8,
        )
        self.wait(1.0)
