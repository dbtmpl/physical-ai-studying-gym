from manim import *
import numpy as np


def sod_density(x: float, t: float) -> float:
    """Exact self-similar 1D Euler Sod shock tube density rho(x, t) for gamma = 1.4."""
    if t <= 1e-4:
        return 1.0 if x < 0.5 else 0.125
    xi = (x - 0.5) / t
    c_l = np.sqrt(1.4)
    u_star = 0.92745
    rho_star_l = 0.42632
    rho_star_r = 0.26557
    c_star_l = np.sqrt(1.4 * 0.30313 / rho_star_l)
    s_head = -c_l
    s_tail = u_star - c_star_l
    s_shock = 1.75216

    if xi <= s_head:
        return 1.0
    elif xi < s_tail:
        val = (2.0 / 2.4) - (0.4 / (2.4 * c_l)) * xi
        return float(max(val, 0.05) ** 5.0)
    elif xi < u_star:
        return rho_star_l
    elif xi < s_shock:
        return rho_star_r
    else:
        return 0.125


class SodRiemannSpacetime3D(ThreeDScene):
    """HD 3D space-time PDE surface of the three-wave Sod shock tube (rarefaction fan, contact, shock)."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=60 * DEGREES, theta=-66 * DEGREES, zoom=0.80)

        axes = ThreeDAxes(
            x_range=[0.0, 1.0, 0.25],
            y_range=[0.0, 0.32, 0.08],
            z_range=[0.0, 1.15, 0.25],
            x_length=5.6,
            y_length=4.8,
            z_length=3.1,
            axis_config={"color": "#94a3b8", "stroke_width": 2.1},
        ).shift(DOWN * 0.80)

        x_lbl = Text("x (tube)", font_size=20, color="#60a5fa", weight=BOLD)
        x_lbl.move_to(axes.c2p(1.14, 0.0, 0.0))
        t_lbl = Text("t (time)", font_size=20, color="#c084fc", weight=BOLD)
        t_lbl.move_to(axes.c2p(1.22, 0.15, 0.0))
        t_edge_arrow = Arrow3D(
            start=axes.c2p(1.06, 0.02, 0.0),
            end=axes.c2p(1.06, 0.26, 0.0),
            color="#c084fc",
            thickness=0.014,
        )
        z_lbl = Text("Density ρ(x, t)", font_size=20, color="#e2e8f0", weight=BOLD)
        z_lbl.move_to(axes.c2p(0.0, 0.0, 1.32))

        self.add(axes, t_edge_arrow)
        self.add_fixed_orientation_mobjects(x_lbl, t_lbl, z_lbl)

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

        # Beat 1: Initial step profile rho(x, 0) along front edge t = 0 + burst flash
        show_hud(
            "1. 1D Euler Sod Shock Tube: Diaphragm Burst at x = 0.5",
            "High-density left gas (ρ = 1.0) meets low-density right gas (ρ = 0.125)",
            "#fb923c",
        )

        t0_pts = [axes.c2p(x, 0.0, sod_density(x, 0.0)) + OUT * 0.02 for x in np.linspace(0.0, 1.0, 80)]
        init_curve = VMobject(color="#f8fafc", stroke_width=4.0)
        init_curve.set_points_as_corners(t0_pts)

        burst_dot = Dot3D(axes.c2p(0.5, 0.0, 0.0) + OUT * 0.11, radius=0.10, color="#f97316")
        self.play(Create(init_curve), FadeIn(burst_dot, scale=1.6), run_time=1.0)
        self.play(burst_dot.animate.scale(0.65).set_color("#fbbf24"), run_time=0.45)
        self.wait(0.35)

        # Build floor characteristic rays on z = 0 from (0.5, 0) to t_max = 0.24
        t_max = 0.24
        fan_rays = VGroup()
        for slope in np.linspace(-1.183, -0.070, 5):
            x_end = np.clip(0.5 + slope * t_max, 0.02, 0.98)
            fan_rays.add(Line(axes.c2p(0.5, 0.0, 0.01), axes.c2p(x_end, t_max, 0.01), color="#38bdf8", stroke_width=2.2))

        contact_ray = DashedLine(
            axes.c2p(0.5, 0.0, 0.01),
            axes.c2p(0.5 + 0.92745 * t_max, t_max, 0.01),
            color="#a855f7",
            stroke_width=2.8,
            dash_length=0.12,
        )
        shock_ray = Line(
            axes.c2p(0.5, 0.0, 0.01),
            axes.c2p(0.5 + 1.75216 * t_max, t_max, 0.01),
            color="#f97316",
            stroke_width=4.2,
        )
        conv_rays = VGroup(
            Line(axes.c2p(0.65, 0.0, 0.01), axes.c2p(0.5 + 1.75216 * 0.086, 0.086, 0.01), color="#fbbf24", stroke_width=1.6, stroke_opacity=0.72),
            Line(axes.c2p(0.80, 0.0, 0.01), axes.c2p(0.5 + 1.75216 * 0.171, 0.171, 0.01), color="#fbbf24", stroke_width=1.6, stroke_opacity=0.72),
        )
        all_rays = VGroup(fan_rays, contact_ray, shock_ray, conv_rays)

        sod_surface = Surface(
            lambda x, t: axes.c2p(x, t, sod_density(x, t)),
            u_range=[0.0, 1.0],
            v_range=[0.005, t_max],
            resolution=(38, 14),
            fill_color="#0ea5e9",
            fill_opacity=0.66,
            stroke_color="#bae6fd",
            stroke_width=0.4,
        )

        tau_tracker = ValueTracker(0.005)

        def make_slice_curve():
            tau = tau_tracker.get_value()
            xs = np.linspace(0.0, 1.0, 72)
            pts = [axes.c2p(x, tau, sod_density(x, tau)) + OUT * 0.04 for x in xs]
            c = VMobject(color="#ffffff", stroke_width=4.2)
            c.set_points_as_corners(pts)
            return c

        live_slice = always_redraw(make_slice_curve)
        self.add(live_slice)

        # Beat 2: Sweep white slice forward while growing characteristic rays & extruding 3D surface
        show_hud(
            "2. Space-Time Characteristic Fan & Three-Wave Extrusion",
            "Blue rarefaction rays fan left · purple contact drifts · orange shock races right",
            "#38bdf8",
        )

        self.begin_ambient_camera_rotation(rate=0.065)
        self.play(
            tau_tracker.animate.set_value(t_max),
            Create(all_rays),
            Create(sod_surface),
            run_time=4.0,
            rate_func=linear,
        )

        # Beat 3: Highlight final tau = 0.24 slice with camera-facing wave tags cleanly above the ridge
        self.stop_ambient_camera_rotation()
        show_hud(
            "3. Three Distinct Physical Waves at t = 0.24",
            "Smooth Rarefaction Ramp · Sharp Contact Step · Steep Shock Cliff",
            "#34d399",
        )

        tag_fan = Text("Rarefaction Fan", font_size=19, color="#38bdf8", weight=BOLD)
        tag_fan.move_to(axes.c2p(0.32, t_max + 0.02, 1.12))
        tag_contact = Text("Contact", font_size=19, color="#c084fc", weight=BOLD)
        tag_contact.move_to(axes.c2p(0.72, t_max + 0.02, 0.68))
        tag_shock = Text("Shock", font_size=19, color="#f97316", weight=BOLD)
        tag_shock.move_to(axes.c2p(0.95, t_max + 0.02, 0.45))

        self.add_fixed_orientation_mobjects(tag_fan, tag_contact, tag_shock)
        self.play(
            FadeIn(tag_fan),
            FadeIn(tag_contact),
            FadeIn(tag_shock),
            run_time=0.7,
        )
        self.wait(1.2)
