from manim import *
import numpy as np


class LoraDoraSubspace3D(ThreeDScene):
    """LoRA low-rank affine subspace and DoRA magnitude-direction decomposition."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=64 * DEGREES, theta=-42 * DEGREES, zoom=0.84)
        self.begin_ambient_camera_rotation(rate=2 * DEGREES)

        axes = ThreeDAxes(
            x_range=[-1.8, 1.8, 0.9],
            y_range=[-1.8, 1.8, 0.9],
            z_range=[-1.8, 1.8, 0.9],
            x_length=4.6,
            y_length=4.6,
            z_length=4.0,
            axis_config={"color": "#475569", "stroke_width": 1.6},
        ).shift(DOWN * 0.55)

        x_lbl = Text("w₁", font_size=20, color="#94a3b8", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.48, -0.22, -0.18))
        y_lbl = Text("w₂", font_size=20, color="#94a3b8", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, 2.28, 0.0))
        z_lbl = Text("w₃", font_size=20, color="#94a3b8", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.06))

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
            grp = VGroup(*[Text(txt, font_size=15, color=col) for txt, col in items])
            grp.arrange(DOWN, aligned_edge=LEFT, buff=0.09)
            grp.to_corner(DL, buff=0.30)
            self.add_fixed_in_frame_mobjects(grp)
            active_badges.append(grp)

        # Unit sphere S^2 in axis coordinates
        sphere = Surface(
            lambda u, v: axes.c2p(
                np.cos(u) * np.sin(v),
                np.sin(u) * np.sin(v),
                np.cos(v),
            ),
            u_range=[0, TAU],
            v_range=[0.05, PI - 0.05],
            resolution=(18, 12),
            fill_color="#38bdf8",
            fill_opacity=0.14,
            stroke_color="#38bdf8",
            stroke_width=0.45,
        )
        self.add(sphere)

        # Frozen base weight W0 on S^2
        w0 = np.array([0.70, 0.70, 0.14])
        w0 = w0 / np.linalg.norm(w0)
        origin = axes.c2p(0.0, 0.0, 0.0)
        w0_tip = axes.c2p(*w0)

        w0_arrow = Arrow3D(origin, w0_tip, color="#e2e8f0", thickness=0.024, base_radius=0.06)
        w0_dot = Dot3D(w0_tip, radius=0.055, color="#f8fafc")
        self.add(w0_arrow, w0_dot)

        set_badges([("Frozen Base W₀ (on S²)", "#e2e8f0")])

        # Beat 1 (0.0-2.2s): Flash ambient cloud of full fine-tune vectors, then collapse to tilted gold 2D plane
        show_hud(
            "1. Full Fine-Tune vs Low-Rank Subspace",
            "Full Fine-Tune ΔW (rank d) spans all ambient dimensions around W₀",
            "#cbd5e1",
        )

        rng = np.random.default_rng(11)
        cloud = Group()
        for _ in range(18):
            dvec = rng.uniform(-0.85, 0.85, size=3)
            p_end = axes.c2p(*(w0 + dvec))
            cloud.add(Line3D(w0_tip, p_end, color="#94a3b8", thickness=0.008).set_opacity(0.45))

        # Orthonormal basis for tilted low-rank plane passing through W0
        b1 = np.array([-0.55, 0.75, 0.36])
        b1 /= np.linalg.norm(b1)
        b2 = np.array([-0.25, -0.35, 0.90])
        b2 = b2 - np.dot(b2, b1) * b1
        b2 /= np.linalg.norm(b2)

        lora_plane = Surface(
            lambda u, v: axes.c2p(*(w0 + u * b1 + v * b2)),
            u_range=[-0.85, 0.85],
            v_range=[-0.75, 0.75],
            resolution=(8, 8),
            fill_color="#f59e0b",
            fill_opacity=0.30,
            stroke_color="#fbbf24",
            stroke_width=0.7,
        )
        basis_a1 = Arrow3D(w0_tip, axes.c2p(*(w0 + 0.65 * b1)), color="#fbbf24", thickness=0.015, base_radius=0.045)
        basis_a2 = Arrow3D(w0_tip, axes.c2p(*(w0 + 0.65 * b2)), color="#fbbf24", thickness=0.015, base_radius=0.045)

        self.play(FadeIn(cloud), run_time=0.7)
        self.wait(0.4)

        show_hud(
            "2. LoRA Low-Rank Subspace (W₀ + B·A)",
            "LoRA restricts ΔW onto a flat rank-r plane, coupling length & direction",
            "#fbbf24",
        )

        self.play(FadeOut(cloud), FadeIn(lora_plane), FadeIn(basis_a1), FadeIn(basis_a2), run_time=1.0)

        # Beat 2 (2.2-5.2s): Orange LoRA update arrow sliding in plane -> resultant W0 + B·A stretches off S^2
        t_val = ValueTracker(0.0)

        def current_w():
            t = t_val.get_value()
            u = 0.72 * t
            v = 0.52 * np.sin(0.5 * PI * t) + 0.28 * t
            return w0 + u * b1 + v * b2

        def make_delta_line():
            w = current_w()
            if np.linalg.norm(w - w0) < 1e-3:
                return Line3D(w0_tip, w0_tip + np.array([1e-3, 0.0, 0.0]), color="#f97316", thickness=0.022).set_opacity(0.0)
            return Line3D(w0_tip, axes.c2p(*w), color="#f97316", thickness=0.022)

        delta_line = always_redraw(make_delta_line)
        res_line = always_redraw(
            lambda: Line3D(origin, axes.c2p(*current_w()), color="#fb923c", thickness=0.024)
        )
        res_dot = always_redraw(
            lambda: Dot3D(axes.c2p(*current_w()), radius=0.06, color="#fb923c")
        )

        set_badges([
            ("LoRA: W₀ + B·A couples length & direction", "#fb923c"),
            ("Frozen Base W₀ (on S²)", "#e2e8f0"),
        ])

        self.add(delta_line, res_line, res_dot)
        self.play(t_val.animate.set_value(1.0), run_time=2.3, rate_func=smooth)
        self.wait(0.6)

        # Beat 3 (5.2-8.0s): DoRA decomposition -> project radially onto S^2 + great circle arc + emerald magnitude m
        w_final = current_w()
        v_unit = w_final / np.linalg.norm(w_final)
        v_unit_pt = axes.c2p(*v_unit)
        w_final_pt = axes.c2p(*w_final)
        dora_mag_pt = axes.c2p(*(1.48 * v_unit))

        show_hud(
            "3. DoRA Magnitude-Direction Decomposition",
            "DoRA decouples unit Direction V / ‖V‖ on S² from radial Magnitude m",
            "#38bdf8",
        )

        # Great-circle arc on S^2 from w0 to v_unit
        arc_pts = []
        for s in np.linspace(0.0, 1.0, 24):
            vec = (1.0 - s) * w0 + s * v_unit
            vec = vec / np.linalg.norm(vec)
            arc_pts.append(axes.c2p(*vec))
        great_arc = VMobject(color="#38bdf8", stroke_width=5.5).set_points_smoothly(arc_pts)

        proj_ray = DashedVMobject(
            Line(w_final_pt, v_unit_pt, color="#38bdf8", stroke_width=3.0),
            num_dashes=8,
        )
        dir_arrow = Arrow3D(origin, v_unit_pt, color="#38bdf8", thickness=0.024, base_radius=0.055)
        mag_arrow = Arrow3D(v_unit_pt, dora_mag_pt, color="#10b981", thickness=0.026, base_radius=0.065)

        set_badges([
            ("DoRA: m · (V / ‖V‖) scales radially", "#10b981"),
            ("LoRA: W₀ + B·A couples length & direction", "#fb923c"),
            ("Frozen Base W₀ (on S²)", "#e2e8f0"),
        ])

        self.play(Create(proj_ray), Create(great_arc), FadeIn(dir_arrow), run_time=1.2)
        self.play(FadeIn(mag_arrow), run_time=0.9)
        self.wait(0.7)

        # Beat 4 (8.0-9.0s): Retract back to W0 for seamless loop
        set_badges([("Frozen Base W₀ (on S²)", "#e2e8f0")])
        self.play(
            FadeOut(proj_ray),
            FadeOut(great_arc),
            FadeOut(dir_arrow),
            FadeOut(mag_arrow),
            t_val.animate.set_value(0.0),
            run_time=0.9,
        )
        self.remove(delta_line, res_line, res_dot)
        self.wait(0.1)
