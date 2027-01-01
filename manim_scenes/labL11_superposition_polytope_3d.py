from manim import *
import numpy as np


def square_antiprism_vertices():
    """Return 8 unit vectors forming a symmetric square antiprism, rotated so F0 = (0, 0, 1)."""
    # Standard square antiprism with equal edge lengths:
    # h = sqrt(sqrt(2) / (4 + sqrt(2))) ~= 0.5111, r = sqrt(1 - h^2) ~= 0.8595
    h = np.sqrt(np.sqrt(2.0) / (4.0 + np.sqrt(2.0)))
    r = np.sqrt(1.0 - h * h)
    verts = []
    for k in range(4):
        ang = k * np.pi / 2.0
        verts.append(np.array([r * np.cos(ang), r * np.sin(ang), h]))
    for k in range(4):
        ang = k * np.pi / 2.0 + np.pi / 4.0
        verts.append(np.array([r * np.cos(ang), r * np.sin(ang), -h]))
    verts = np.array(verts)

    # Rotate so verts[0] maps to north pole (0, 0, 1)
    v0 = verts[0]
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(v0, target)
    sin_a = np.linalg.norm(axis)
    cos_a = float(np.dot(v0, target))
    if sin_a > 1e-6:
        axis /= sin_a
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        R = np.eye(3) + sin_a * K + (1.0 - cos_a) * (K @ K)
        verts = (R @ verts.T).T
    return verts


def match_vertices_greedy(starts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Reorder targets so each start maps to a nearby target without crossing the origin."""
    used = set()
    ordered = np.zeros_like(targets)
    # Keep F0 at north pole matched to (0, 0, 1)
    for i, s in enumerate(starts):
        best_j = None
        best_dot = -2.0
        for j, t in enumerate(targets):
            if j in used:
                continue
            d = float(np.dot(s, t))
            if d > best_dot:
                best_dot = d
                best_j = j
        used.add(best_j)
        ordered[i] = targets[best_j]
    return ordered


class SuperpositionPolytope3D(ThreeDScene):
    """3D superposition polytope packing and ReLU interference threshold cap."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=62 * DEGREES, theta=-38 * DEGREES, zoom=0.84)
        self.begin_ambient_camera_rotation(rate=6 * DEGREES)

        axes = ThreeDAxes(
            x_range=[-1.3, 1.3, 0.65],
            y_range=[-1.3, 1.3, 0.65],
            z_range=[-1.3, 1.3, 0.65],
            x_length=4.4,
            y_length=4.4,
            z_length=4.0,
            axis_config={"color": "#475569", "stroke_width": 1.6},
        ).shift(DOWN * 0.52)

        x_lbl = Text("Neuron 1", font_size=17, color="#94a3b8", weight=BOLD)
        x_lbl.move_to(axes.c2p(1.62, 0.0, 0.0))
        y_lbl = Text("Neuron 2", font_size=17, color="#94a3b8", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.0, 1.62, 0.0))
        z_lbl = Text("Neuron 3", font_size=17, color="#94a3b8", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.56))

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

        sphere = Surface(
            lambda u, v: axes.c2p(
                np.cos(u) * np.sin(v),
                np.sin(u) * np.sin(v),
                np.cos(v),
            ),
            u_range=[0, TAU],
            v_range=[0.05, PI - 0.05],
            resolution=(16, 12),
            fill_color="#94a3b8",
            fill_opacity=0.14,
            stroke_color="#64748b",
            stroke_width=0.45,
        )
        self.add(sphere)

        origin = axes.c2p(0.0, 0.0, 0.0)

        def make_vec_group(vecs, color="#38bdf8"):
            grp = Group()
            for v in vecs:
                tip = axes.c2p(*v)
                grp.add(Arrow3D(origin, tip, color=color, thickness=0.02, base_radius=0.05))
                grp.add(Dot3D(tip, radius=0.055, color=color))
            return grp

        # Beat 1 (0.0-2.2s): M = 3 orthogonal axes -> M = 6 signed octahedron
        show_hud(
            "1. Orthogonal Feature Packing (D = 3)",
            "M = 3 orthogonal features (90 deg, pairwise overlap = 0.00)",
            "#38bdf8",
        )

        pos_axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        neg_axes = -pos_axes
        v3_grp = make_vec_group(pos_axes, "#38bdf8")
        v3_neg_grp = make_vec_group(neg_axes, "#38bdf8")

        octa_verts = np.vstack([pos_axes, neg_axes])
        octa_edges = Group()
        for i in range(6):
            for j in range(i + 1, 6):
                if abs(np.dot(octa_verts[i], octa_verts[j])) < 0.1:
                    octa_edges.add(Line3D(axes.c2p(*octa_verts[i]), axes.c2p(*octa_verts[j]), color="#38bdf8", thickness=0.01))

        self.play(FadeIn(v3_grp), run_time=0.8)
        self.wait(0.3)

        show_hud(
            "2. Signed Axes Limit (M = 2D = 6)",
            "ReLU clips negative dot products: 6 signed axes keep >= 90 deg (0.00 leakage)",
            "#38bdf8",
        )

        self.play(FadeIn(v3_neg_grp), FadeIn(octa_edges), run_time=0.9)
        self.wait(0.2)

        # Beat 2 (2.2-5.5s): Inject 2 gold vectors & relax all 8 into Square Antiprism
        extra_init = np.array([
            [0.577, 0.577, 0.577],
            [-0.577, -0.577, -0.577],
        ])
        extra_grp = make_vec_group(extra_init, "#f59e0b")
        self.play(FadeIn(extra_grp), run_time=0.6)

        antiprism_verts = square_antiprism_vertices()
        init_8 = np.vstack([pos_axes, neg_axes, extra_init])
        matched_targets = match_vertices_greedy(init_8, antiprism_verts)

        # Edges of square antiprism (connect pairs with dot > 0.15, i.e., nearest neighbors)
        anti_edges = Group()
        for i in range(8):
            for j in range(i + 1, 8):
                if np.dot(antiprism_verts[i], antiprism_verts[j]) > 0.15:
                    anti_edges.add(
                        Line3D(axes.c2p(*antiprism_verts[i]), axes.c2p(*antiprism_verts[j]), color="#a855f7", thickness=0.012)
                    )

        show_hud(
            "3. Overcomplete Superposition (M = 8 > 2D)",
            "Square Antiprism packs 8 features at 74.9 deg (positive overlap = +0.26)",
            "#c084fc",
        )

        # Smooth spherical relaxation of all 8 unit vectors from initial positions to Square Antiprism
        relax_t = ValueTracker(0.0)

        def relaxed_vecs():
            t = relax_t.get_value()
            grp = Group()
            for v_start, v_end in zip(init_8, matched_targets):
                v = (1.0 - t) * v_start + t * v_end
                n = np.linalg.norm(v)
                v = v / n if n > 1e-4 else v_end
                tip = axes.c2p(*v)
                grp.add(Line3D(origin, tip, color="#38bdf8", thickness=0.02))
                grp.add(Dot3D(tip, radius=0.055, color="#38bdf8"))
            return grp

        self.remove(v3_grp, v3_neg_grp, extra_grp)
        relax_grp = always_redraw(relaxed_vecs)
        self.add(relax_grp)
        self.play(
            FadeOut(octa_edges),
            relax_t.animate.set_value(1.0),
            run_time=1.4,
            rate_func=smooth,
        )
        self.remove(relax_grp)
        anti_vecs = make_vec_group(antiprism_verts, "#38bdf8")
        self.add(anti_vecs)
        self.play(FadeIn(anti_edges), run_time=0.5)
        self.wait(0.7)

        # Beat 3 (5.5-8.3s): Activate top feature F0 = (0,0,1) + sweep emerald ReLU threshold plane to z = 0.45
        show_hud(
            "4. ReLU Bias Threshold Filters Crosstalk",
            "Active F₀ stays above threshold z = 0.45 while +0.26 neighbor leakage is clipped",
            "#10b981",
        )

        f0_tip = axes.c2p(*antiprism_verts[0])
        f0_arrow = Arrow3D(origin, f0_tip, color="#10b981", thickness=0.03, base_radius=0.075)
        f0_dot = Dot3D(f0_tip, radius=0.085, color="#34d399")
        f0_lbl = Text("Active F₀", font_size=17, color="#34d399", weight=BOLD)
        f0_lbl.move_to(axes.c2p(0.0, 1.05, 1.32))
        self.add_fixed_orientation_mobjects(f0_lbl)

        # Horizontal ReLU threshold disk at z_proj = 0.45
        r_cap = np.sqrt(max(0.05, 1.0 - 0.45**2))
        relu_plane = Surface(
            lambda u, v: axes.c2p(v * np.cos(u), v * np.sin(u), 0.45),
            u_range=[0, TAU],
            v_range=[0.0, 1.15],
            resolution=(18, 4),
            fill_color="#10b981",
            fill_opacity=0.38,
            stroke_color="#34d399",
            stroke_width=0.7,
        )
        cap_ring = ParametricFunction(
            lambda t: axes.c2p(r_cap * np.cos(t), r_cap * np.sin(t), 0.45),
            t_range=[0, TAU],
            color="#34d399",
            stroke_width=3.5,
        )

        relu_plane_start = relu_plane.copy().shift(
            axes.c2p(0, 0, -0.35) - axes.c2p(0, 0, 0.45)
        ).set_opacity(0.0)

        self.add(relu_plane_start)
        self.play(
            FadeIn(f0_arrow),
            FadeIn(f0_dot),
            anti_vecs.animate.set_opacity(0.28),
            anti_edges.animate.set_opacity(0.28),
            Transform(relu_plane_start, relu_plane),
            Create(cap_ring),
            run_time=1.5,
        )
        self.wait(1.1)

        # Beat 4 (8.3-9.5s): Dissolve plane and reset cleanly
        self.remove(f0_lbl)
        self.remove_fixed_orientation_mobjects(f0_lbl)
        self.play(
            FadeOut(relu_plane_start),
            FadeOut(cap_ring),
            FadeOut(f0_arrow),
            FadeOut(f0_dot),
            FadeOut(anti_edges),
            FadeOut(anti_vecs),
            run_time=1.0,
        )
        self.wait(0.2)
