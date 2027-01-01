from manim import *
import numpy as np


def make_mini_cube(center, rot_or_mat: np.ndarray, size: float, color: str) -> Group:
    corners_local = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float) * (size * 0.5)
    pts = [center + rot_or_mat @ v for v in corners_local]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    grp = Group()
    for i, j in edges:
        grp.add(Line3D(pts[i], pts[j], color=color, thickness=0.018))
    return grp


def rodrigues_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([
        [0, -a[2], a[1]],
        [a[2], 0, -a[0]],
        [-a[1], a[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


class So3TangentRodrigues3D(ThreeDScene):
    """HD curved SO(3) manifold vs flat tangent space so(3): Euclidean shear vs Rodrigues exp map."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-45 * DEGREES, zoom=0.84)

        # Clean fixed-in-frame HUD helper (removes from both scene and fixed-in-frame list)
        active_hud = []

        def show_hud(title_str: str, sub_str: str, sub_color: str):
            if active_hud:
                self.remove(*active_hud)
                self.remove_fixed_in_frame_mobjects(*active_hud)
                active_hud.clear()
            t = Text(title_str, font_size=26, color="#f8fafc", weight=BOLD)
            t.to_edge(UP, buff=0.20)
            s = Text(sub_str, font_size=18, color=sub_color)
            s.next_to(t, DOWN, buff=0.09)
            self.add_fixed_in_frame_mobjects(t, s)
            active_hud.extend([t, s])

        R_sph = 2.05
        shift_z = -1.25
        pole = np.array([0.0, 0.0, R_sph + shift_z])

        # Curved SO(3) hemisphere
        manifold = Surface(
            lambda u, v: np.array([
                R_sph * np.sin(u) * np.cos(v),
                R_sph * np.sin(u) * np.sin(v),
                R_sph * np.cos(u) + shift_z,
            ]),
            u_range=[0.04, 1.32],
            v_range=[0, TAU],
            resolution=(14, 28),
            fill_color="#38bdf8",
            fill_opacity=0.26,
            stroke_color="#7dd3fc",
            stroke_width=0.5,
        )

        # Flat tangent plane so(3) touching north pole R_k = I
        tangent_plane = Surface(
            lambda u, v: np.array([u, v, R_sph + shift_z]),
            u_range=[-1.25, 1.25],
            v_range=[-1.25, 1.25],
            resolution=(6, 6),
            fill_color="#a78bfa",
            fill_opacity=0.18,
            stroke_color="#c4b5fd",
            stroke_width=0.6,
        )

        dot_r = 0.075
        pole_dot = Sphere(radius=dot_r, color="#f8fafc").set_color("#f8fafc").move_to(pole + OUT * (dot_r + 0.02))
        pole_cube = make_mini_cube(pole + np.array([0.0, 0.0, 0.32]), np.eye(3), 0.34, "#f8fafc")
        pole_lbl = Text("R_k = I", font_size=18, color="#f8fafc", weight=BOLD)
        pole_lbl.move_to(pole + np.array([-0.55, 0.45, 0.45]))

        lbl_so3 = Text("Purple plane: so(3) tangent space at R_k", font_size=15, color="#c4b5fd").to_corner(DL, buff=0.25)
        lbl_SO3 = Text("Blue dome: curved SO(3) manifold", font_size=15, color="#38bdf8").to_corner(DR, buff=0.25)

        self.add(manifold, tangent_plane, pole_dot, pole_cube)
        self.add_fixed_orientation_mobjects(pole_lbl)
        self.add_fixed_in_frame_mobjects(lbl_so3, lbl_SO3)
        self.begin_ambient_camera_rotation(rate=0.045)

        # Beat 1: Flat Euclidean step off the manifold + sheared orange cube
        show_hud(
            "SO(3) Manifold vs Flat Tangent Space so(3)",
            "1. Flat Euclidean step M − η∇L: leaves SO(3) and shears rigid cube",
            "#fb923c",
        )
        euc_start = pole + OUT * (dot_r + 0.02)
        euc_tip = pole + np.array([1.55, 0.35, 0.16])
        euc_arrow = Arrow3D(euc_start, euc_tip, color="#fb923c", thickness=0.024, height=0.20, base_radius=0.058)
        shear_mat = np.array([
            [1.38, 0.55, 0.0],
            [0.0, 0.72, 0.22],
            [0.0, 0.0, 0.85],
        ])
        euc_cube_start = make_mini_cube(pole + np.array([0.0, 0.0, 0.32]), np.eye(3), 0.34, "#fb923c")
        euc_cube_sheared = make_mini_cube(euc_tip + np.array([0.0, 0.0, 0.28]), shear_mat, 0.34, "#fb923c")

        self.play(Create(euc_arrow), FadeIn(euc_cube_start), run_time=0.8)
        self.play(Transform(euc_cube_start, euc_cube_sheared), run_time=1.3, rate_func=smooth)
        self.wait(0.6)

        # Beat 2: Tangent twist vector phi in so(3) wraps cleanly onto curved SO(3) geodesic via Rodrigues exp
        show_hud(
            "SO(3) Manifold vs Flat Tangent Space so(3)",
            "2. Lie update exp([φ]×) R_k: wraps so(3) onto rigid geodesic (‖RᵀR − I‖ = 0)",
            "#34d399",
        )

        arc_theta = 0.88
        az = -0.85
        tan_dir = np.array([np.cos(az), np.sin(az), 0.0])
        arc_len = R_sph * arc_theta

        # Straight rod lifted slightly above tangent plane -> bends down cleanly onto geodesic arc above manifold
        n_seg = 28
        straight_pts = [pole + OUT * 0.035 + (s * arc_len) * tan_dir for s in np.linspace(0, 1, n_seg)]
        geodesic_pts = [
            np.array([
                (R_sph + 0.035) * np.sin(s * arc_theta) * np.cos(az),
                (R_sph + 0.035) * np.sin(s * arc_theta) * np.sin(az),
                (R_sph + 0.035) * np.cos(s * arc_theta) + shift_z,
            ])
            for s in np.linspace(0, 1, n_seg)
        ]

        rod = VMobject(color="#34d399", stroke_width=5.5)
        rod.set_points_smoothly(straight_pts)
        geodesic_curve = VMobject(color="#34d399", stroke_width=5.5)
        geodesic_curve.set_points_smoothly(geodesic_pts)

        # Rigid green cube rotating cleanly onto geodesic endpoint
        rot_axis = np.array([-np.sin(az), np.cos(az), 0.0])
        R_target = rodrigues_rot(rot_axis, arc_theta)
        end_surf = np.array([
            R_sph * np.sin(arc_theta) * np.cos(az),
            R_sph * np.sin(arc_theta) * np.sin(az),
            R_sph * np.cos(arc_theta) + shift_z,
        ])
        end_normal = (end_surf - np.array([0.0, 0.0, shift_z])) / R_sph
        green_cube = make_mini_cube(pole + np.array([0.0, 0.0, 0.32]), np.eye(3), 0.34, "#34d399")
        green_cube_end = make_mini_cube(end_surf + 0.32 * end_normal, R_target, 0.34, "#34d399")
        target_dot = Sphere(radius=0.08, color="#34d399").set_color("#34d399").move_to(end_surf + (0.08 + 0.025) * end_normal)

        self.play(Create(rod), FadeIn(green_cube), run_time=0.9)
        self.play(
            Transform(rod, geodesic_curve),
            Transform(green_cube, green_cube_end),
            FadeIn(target_dot),
            run_time=2.2,
            rate_func=smooth,
        )
        self.wait(1.1)

        # Beat 3: Clean reset for seamless loop
        self.play(
            FadeOut(euc_arrow),
            FadeOut(euc_cube_start),
            FadeOut(rod),
            FadeOut(green_cube),
            FadeOut(target_dot),
            run_time=1.0,
        )
        self.stop_ambient_camera_rotation()
        self.wait(0.2)
