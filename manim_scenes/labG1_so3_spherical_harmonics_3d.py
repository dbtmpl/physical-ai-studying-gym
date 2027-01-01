from manim import *
import numpy as np


def make_quadrupole_orbital(scale: float = 1.32) -> Group:
    """Build 4-lobe degree-2 spherical harmonic Y_{2,1}(r_hat) ~ sin(theta)cos(theta)cos(phi)."""
    lobes = Group()
    quadrants = [
        (0.02, PI / 2 - 0.02, -PI / 2 + 0.02, PI / 2 - 0.02, "#2563eb"),
        (PI / 2 + 0.02, PI - 0.02, PI / 2 + 0.02, 3 * PI / 2 - 0.02, "#2563eb"),
        (0.02, PI / 2 - 0.02, PI / 2 + 0.02, 3 * PI / 2 - 0.02, "#ef4444"),
        (PI / 2 + 0.02, PI - 0.02, -PI / 2 + 0.02, PI / 2 - 0.02, "#ef4444"),
    ]
    for u0, u1, v0, v1, color in quadrants:
        def lobe_fn(u, v):
            r = scale * 2.0 * abs(np.sin(u) * np.cos(u) * np.cos(v))
            return np.array([
                r * np.sin(u) * np.cos(v),
                r * np.sin(u) * np.sin(v),
                r * np.cos(u),
            ])

        surf = Surface(
            lobe_fn,
            u_range=[u0, u1],
            v_range=[v0, v1],
            resolution=(14, 14),
            fill_color=color,
            fill_opacity=0.72,
            stroke_color="#e2e8f0",
            stroke_width=0.35,
        )
        lobes.add(surf)
    return lobes


def make_bent_molecule() -> Group:
    """3-atom bent molecule triad at the origin."""
    o_pos = np.array([0.0, 0.0, 0.0])
    h1_pos = np.array([0.52, 0.0, 0.40])
    h2_pos = np.array([-0.52, 0.0, 0.40])
    atom_o = Sphere(radius=0.14, color="#f8fafc").set_color("#f8fafc").move_to(o_pos)
    atom_h1 = Sphere(radius=0.10, color="#38bdf8").set_color("#38bdf8").move_to(h1_pos)
    atom_h2 = Sphere(radius=0.10, color="#38bdf8").set_color("#38bdf8").move_to(h2_pos)
    b1 = Line3D(o_pos, h1_pos, color="#cbd5e1", thickness=0.028)
    b2 = Line3D(o_pos, h2_pos, color="#cbd5e1", thickness=0.028)
    return Group(b1, b2, atom_o, atom_h1, atom_h2)


def make_voxel_cage(half: float = 1.32) -> VGroup:
    """Coarse 3D cubic voxel wireframe cage."""
    cage = VGroup()
    pts = [-half, 0.0, half]
    for a in pts:
        for b in pts:
            cage.add(Line(np.array([-half, a, b]), np.array([half, a, b]), color="#ef4444", stroke_width=1.5, stroke_opacity=0.60))
            cage.add(Line(np.array([a, -half, b]), np.array([a, half, b]), color="#ef4444", stroke_width=1.5, stroke_opacity=0.60))
            cage.add(Line(np.array([a, b, -half]), np.array([a, b, half]), color="#ef4444", stroke_width=1.5, stroke_opacity=0.60))
    return cage


class So3SphericalHarmonics3D(ThreeDScene):
    """HD 3D visualization of continuous SO(3) steerable spherical harmonics Y_2(r_hat) vs voxel grid blur."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES, zoom=0.82)

        axes = ThreeDAxes(
            x_range=[-1.8, 1.8, 0.9],
            y_range=[-1.8, 1.8, 0.9],
            z_range=[-1.8, 1.8, 0.9],
            x_length=4.4,
            y_length=4.4,
            z_length=4.4,
            axis_config={"color": "#94a3b8", "stroke_width": 1.9},
        ).shift(LEFT * 1.55 + DOWN * 0.45)

        origin = axes.c2p(0, 0, 0)
        x_lbl = Text("x", font_size=21, color="#60a5fa", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.05, 0.0, 0.0))
        y_lbl = Text("y", font_size=21, color="#c084fc", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, 2.05, 0.0))
        z_lbl = Text("z", font_size=21, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.05))

        # Faint wireframe unit sphere S^2
        unit_sphere = Surface(
            lambda u, v: origin + 1.32 * np.array([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)]),
            u_range=[0.05, PI - 0.05],
            v_range=[0, TAU],
            resolution=(10, 16),
            fill_color="#94a3b8",
            fill_opacity=0.04,
            stroke_color="#94a3b8",
            stroke_width=0.7,
            stroke_opacity=0.25,
        )

        orbital = make_quadrupole_orbital(scale=1.32).shift(origin)
        molecule = make_bent_molecule().shift(origin)
        steerable_group = Group(orbital, molecule)

        self.add(axes, unit_sphere, steerable_group)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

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

        # Right-side Wigner D^(2)(R) panel (fixed in frame)
        wigner_eq = Text("Y₂(R⁻¹r̂) = D⁽²⁾(R) Y₂(r̂)", font_size=19, color="#38bdf8", weight=BOLD)
        wigner_eq.move_to(np.array([4.35, 1.35, 0]))

        phase = ValueTracker(0.0)
        m_labels = ["-2", "-1", "0", "+1", "+2"]
        bar_base_y = -0.35
        bar_x0 = 3.25
        bar_dx = 0.56

        meter_axis = Line(
            np.array([bar_x0 - 0.35, bar_base_y, 0]),
            np.array([bar_x0 + 4 * bar_dx + 0.35, bar_base_y, 0]),
            color="#64748b",
            stroke_width=1.8,
        )
        m_texts = VGroup(*[
            Text(lbl, font_size=16, color="#cbd5e1").move_to(np.array([bar_x0 + i * bar_dx, bar_base_y - 1.15, 0]))
            for i, lbl in enumerate(m_labels)
        ])
        m_caption = Text("Wigner D⁽²⁾(R) coeffs (m)", font_size=16, color="#94a3b8").move_to(
            np.array([bar_x0 + 2 * bar_dx, bar_base_y - 1.52, 0])
        )
        self.add_fixed_in_frame_mobjects(wigner_eq, meter_axis, m_texts, m_caption)

        def build_wigner_bars():
            t = phase.get_value()
            vals = [
                0.75 * np.sin(2 * t) * np.sin(t * 0.5 + 0.4),
                0.85 * np.cos(t),
                0.65 * np.sin(t) * np.cos(t * 0.5),
                0.88 * np.sin(t + 0.5),
                0.72 * np.cos(2 * t - 0.3) * np.sin(t * 0.5 + 0.3),
            ]
            bars = VGroup()
            for i, val in enumerate(vals):
                h = max(abs(val) * 0.86, 0.06)
                col = "#2563eb" if val >= 0 else "#ef4444"
                rect = Rectangle(
                    width=0.34,
                    height=h,
                    fill_color=col,
                    fill_opacity=0.88,
                    stroke_color="#f8fafc",
                    stroke_width=0.8,
                )
                y_pos = bar_base_y + h / 2 if val >= 0 else bar_base_y - h / 2
                rect.move_to(np.array([bar_x0 + i * bar_dx, y_pos, 0]))
                bars.add(rect)
            return bars

        wigner_bars = always_redraw(build_wigner_bars)
        self.add_fixed_in_frame_mobjects(wigner_bars)

        # Beat 1: Coarse 3D cubic voxel grid snapping clumsily under 37 deg tilt
        show_hud(
            "1. 3D Voxel Grid: Cubic Angle Aliasing",
            "Off-axis 37° tilt forces discrete grid snapping and resampling blur",
            "#f87171",
        )
        voxel_cage = make_voxel_cage(half=1.32).shift(origin)
        self.play(FadeIn(voxel_cage), run_time=0.45)
        self.play(
            Rotate(steerable_group, angle=37 * DEGREES, axis=np.array([1, 1, 0]), about_point=origin),
            phase.animate.set_value(0.65),
            run_time=0.85,
            rate_func=smooth,
        )
        self.play(voxel_cage.animate.scale(1.06).set_color("#fca5a5"), run_time=0.25)
        self.play(voxel_cage.animate.scale(1 / 1.06).set_color("#ef4444"), run_time=0.25)
        self.play(
            FadeOut(voxel_cage),
            Rotate(steerable_group, angle=-37 * DEGREES, axis=np.array([1, 1, 0]), about_point=origin),
            phase.animate.set_value(0.0),
            run_time=0.6,
        )

        # Beat 2: Smooth continuous SO(3) steering via Wigner D^(2)(R)
        show_hud(
            "2. SO(3) Spherical Harmonic Y₂(r̂): Exact Steering",
            "Continuous 3D rotation via Wigner D⁽²⁾(R) · Grid Alias Err = 0.000",
            "#34d399",
        )

        self.play(
            Rotate(steerable_group, angle=55 * DEGREES, axis=np.array([1, 1, 0]), about_point=origin),
            phase.animate.set_value(1.1),
            run_time=1.0,
            rate_func=smooth,
        )
        self.play(
            Rotate(steerable_group, angle=360 * DEGREES, axis=OUT, about_point=origin),
            phase.animate.set_value(1.1 + TAU),
            run_time=3.5,
            rate_func=linear,
        )

        # Beat 3: Settle back to canonical pose
        self.play(
            Rotate(steerable_group, angle=-55 * DEGREES, axis=np.array([1, 1, 0]), about_point=origin),
            phase.animate.set_value(TAU),
            run_time=0.95,
            rate_func=smooth,
        )
        self.wait(0.6)
