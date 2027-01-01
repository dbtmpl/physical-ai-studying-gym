from manim import *
import numpy as np


class VonMisesRadialReturn3D(ThreeDScene):
    """HD 3D principal stress space: von Mises yield cylinder, sigma_3 = 0 plane-stress ellipse, and J2 radial return."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=64 * DEGREES, theta=-38 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[-2.2, 2.2, 1.1],
            y_range=[-2.2, 2.2, 1.1],
            z_range=[-2.2, 2.2, 1.1],
            x_length=4.4,
            y_length=4.4,
            z_length=4.2,
            axis_config={"color": "#64748b", "stroke_width": 2.2},
        ).shift(DOWN * 0.55)

        # Camera-facing (billboard) 3D axis labels in open dark space
        x_lbl = Text("σ₁", font_size=24, color="#cbd5e1", weight=BOLD)
        x_lbl.move_to(axes.c2p(2.68, -0.15, 0.0))
        y_lbl = Text("σ₂", font_size=24, color="#cbd5e1", weight=BOLD)
        y_lbl.move_to(axes.c2p(0.15, 2.82, 0.0))
        z_lbl = Text("σ₃", font_size=24, color="#cbd5e1", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 2.50))

        self.add(axes)
        self.add_fixed_orientation_mobjects(x_lbl, y_lbl, z_lbl)

        # Clean fixed-in-frame HUD helper (removes from both scene and fixed-in-frame list)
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

        # Orthonormal basis around hydrostatic axis u = (1, 1, 1)/sqrt(3)
        u_hat = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        e1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
        e2 = np.cross(u_hat, e1)
        R_cyl = 0.95

        # Von Mises cylinder surface
        cyl = Surface(
            lambda t, ang: axes.c2p(*(t * u_hat + R_cyl * (np.cos(ang) * e1 + np.sin(ang) * e2))),
            u_range=[-2.1, 2.1],
            v_range=[0, TAU],
            resolution=(14, 28),
            fill_color="#a78bfa",
            fill_opacity=0.28,
            stroke_color="#c4b5fd",
            stroke_width=0.5,
        )

        # Hydrostatic diagonal line
        hydro_line = DashedLine(
            axes.c2p(-1.95, -1.95, -1.95),
            axes.c2p(1.95, 1.95, 1.95),
            color="#38bdf8",
            stroke_width=3.5,
            dash_length=0.12,
        )

        # Horizontal plane-stress slice sigma_3 = 0
        slice_plane = Surface(
            lambda s1, s2: axes.c2p(s1, s2, 0.0),
            u_range=[-1.95, 1.95],
            v_range=[-1.95, 1.95],
            resolution=(4, 4),
            fill_color="#94a3b8",
            fill_opacity=0.12,
            stroke_color="#64748b",
            stroke_width=0.5,
        )

        # Tilted plane-stress ellipse: s1^2 - s1*s2 + s2^2 = sigma_y^2 = (3/2) * R_cyl^2
        sigma_y = np.sqrt(1.5) * R_cyl
        ellipse_pts = []
        for ang in np.linspace(0, TAU, 80):
            u_p = np.sqrt(2.0) * sigma_y * np.cos(ang)
            v_p = np.sqrt(2.0 / 3.0) * sigma_y * np.sin(ang)
            s1 = (u_p + v_p) / np.sqrt(2.0)
            s2 = (u_p - v_p) / np.sqrt(2.0)
            ellipse_pts.append(axes.c2p(s1, s2, 0.02))
        plane_ellipse = VMobject(color="#c084fc", stroke_width=5.0)
        plane_ellipse.set_points_smoothly(ellipse_pts)

        ellipse_lbl = Text("σ₃ = 0 slice: 2D plane-stress yield ellipse", font_size=16, color="#c084fc")
        ellipse_lbl.to_corner(DL, buff=0.25)

        self.begin_ambient_camera_rotation(rate=0.045)

        # Beat 1: Cylinder + hydrostatic glide + sigma_3 = 0 ellipse
        show_hud(
            "3D von Mises Yield Cylinder & J₂ Radial Return",
            "1. Hydrostatic axis (σ₁ = σ₂ = σ₃, J₂ = 0) stays elastic forever",
            "#38bdf8",
        )
        stress_dot = Sphere(radius=0.09, color="#38bdf8").set_color("#38bdf8")
        stress_dot.move_to(axes.c2p(0.6, 0.6, 0.6))

        self.play(FadeIn(cyl), Create(hydro_line), FadeIn(stress_dot), run_time=1.0)
        self.add_fixed_in_frame_mobjects(ellipse_lbl)
        self.play(
            FadeIn(slice_plane),
            Create(plane_ellipse),
            stress_dot.animate.move_to(axes.c2p(-1.1, -1.1, -1.1)),
            run_time=1.5,
            rate_func=smooth,
        )

        # Beat 2: Elastic trial stress shoots outside cylinder (upper-left open space), then J2 radial return projects orthogonally
        p_center = 0.25 * u_hat
        trial_dir = -0.30 * e1 + 0.954 * e2
        trial_dir = trial_dir / np.linalg.norm(trial_dir)
        r_trial = 1.72
        sig_trial = p_center + r_trial * trial_dir
        sig_return = p_center + (R_cyl + 0.04) * trial_dir  # slight outward offset so dot sits cleanly on wall

        # Deviatoric disk normal to (1,1,1) at p_center
        dev_disk = Surface(
            lambda r, ang: axes.c2p(*(p_center + r * (np.cos(ang) * e1 + np.sin(ang) * e2))),
            u_range=[0.02, R_cyl],
            v_range=[0, TAU],
            resolution=(4, 24),
            fill_color="#34d399",
            fill_opacity=0.22,
            stroke_color="#34d399",
            stroke_width=0.6,
        )

        trial_arrow = Arrow3D(
            start=axes.c2p(*p_center),
            end=axes.c2p(*sig_trial),
            color="#fb923c",
            thickness=0.022,
            height=0.20,
            base_radius=0.055,
        )
        trial_dot = Sphere(radius=0.095, color="#fb923c").set_color("#fb923c")
        trial_dot.move_to(axes.c2p(*sig_trial))

        show_hud(
            "3D von Mises Yield Cylinder & J₂ Radial Return",
            "2. Elastic trial stress pierces yield wall (σ_vM > σ_y)",
            "#fb923c",
        )

        self.play(
            stress_dot.animate.move_to(axes.c2p(*p_center)),
            FadeIn(dev_disk),
            run_time=0.8,
        )
        self.play(Create(trial_arrow), FadeIn(trial_dot), run_time=1.0)
        self.wait(0.4)

        # J2 Radial Return arrow from sig_trial -> sig_return
        ret_arrow = Arrow3D(
            start=axes.c2p(*sig_trial),
            end=axes.c2p(*sig_return),
            color="#34d399",
            thickness=0.028,
            height=0.22,
            base_radius=0.065,
        )
        ret_dot = Sphere(radius=0.095, color="#34d399").set_color("#34d399")
        ret_dot.move_to(axes.c2p(*sig_return))

        show_hud(
            "3D von Mises Yield Cylinder & J₂ Radial Return",
            "3. J₂ Radial Return: s ← (σ_y / σ_vM) s   (det F_p = 1)",
            "#34d399",
        )

        self.play(Create(ret_arrow), Transform(trial_dot, ret_dot), run_time=1.4, rate_func=smooth)
        self.wait(1.0)

        # Beat 3: Relax back inside elastic core for clean loop
        self.play(
            FadeOut(trial_arrow),
            FadeOut(ret_arrow),
            FadeOut(dev_disk),
            FadeOut(trial_dot),
            stress_dot.animate.move_to(axes.c2p(0.6, 0.6, 0.6)),
            run_time=1.2,
            rate_func=smooth,
        )
        self.stop_ambient_camera_rotation()
        self.wait(0.3)
