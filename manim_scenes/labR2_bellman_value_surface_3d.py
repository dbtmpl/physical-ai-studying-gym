from manim import *
import numpy as np


ROWS, COLS = 4, 4
GOAL = (0, 3)
HAZARD = (1, 3)
WALLS = {(1, 1), (2, 1)}
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U, D, L, R
PERP = {
    (-1, 0): [(0, -1), (0, 1)],
    (1, 0): [(0, -1), (0, 1)],
    (0, -1): [(-1, 0), (1, 0)],
    (0, 1): [(-1, 0), (1, 0)],
}


def step_cell(r: int, c: int, dr: int, dc: int):
    nr, nc = r + dr, c + dc
    if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS or (nr, nc) in WALLS:
        return (r, c)
    return (nr, nc)


def run_value_iteration(n_iters: int = 16, gamma: float = 0.90, step_r: float = -0.04):
    V = np.zeros((ROWS, COLS), dtype=float)
    V[GOAL] = 1.0
    V[HAZARD] = -1.0
    history = [(V.copy(), {}, 1.0)]

    for _ in range(n_iters):
        V_next = V.copy()
        policy = {}
        max_delta = 0.0
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) in WALLS or (r, c) == GOAL or (r, c) == HAZARD:
                    continue
                best_q = -1e9
                best_a = ACTIONS[0]
                for a in ACTIONS:
                    p_states = [(0.80, step_cell(r, c, a[0], a[1]))]
                    for pa in PERP[a]:
                        p_states.append((0.10, step_cell(r, c, pa[0], pa[1])))
                    q = sum(p * (step_r + gamma * V[ns]) for p, ns in p_states)
                    if q > best_q:
                        best_q = q
                        best_a = a
                V_next[r, c] = best_q
                policy[(r, c)] = best_a
                max_delta = max(max_delta, abs(best_q - V[r, c]))
        V = V_next
        history.append((V.copy(), policy, max_delta))
    return history


class BellmanValueSurface3D(ThreeDScene):
    """HD 3D Bellman value iteration landscape contracting to V*(s) on the 4x4 slippery warehouse grid."""

    def construct(self):
        self.camera.background_color = "#0b1020"
        self.set_camera_orientation(phi=58 * DEGREES, theta=-52 * DEGREES, zoom=0.78)

        history = run_value_iteration(16)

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

        legend = Text("Goal +1.0 (green)   Hazard −1.0 (red)   Walls (slate)   Optimal path (gold)", font_size=15, color="#94a3b8")
        legend.to_edge(DOWN, buff=0.20)
        self.add_fixed_in_frame_mobjects(legend)

        # Grid coordinate mapping: col c -> x, row r -> y (row 0 at back/top +y, row 3 at front -y)
        tile_w = 0.90
        gap = 1.06
        z_scale = 1.30
        z_base = -0.35

        def grid_xy(r: int, c: int):
            x = (c - 1.5) * gap
            y = (1.5 - r) * gap
            return x, y

        def val_color(v: float) -> str:
            if v >= 0.45:
                return "#38bdf8"
            if v >= 0.10:
                return "#0ea5e9"
            if v >= -0.10:
                return "#3b82f6"
            return "#fb7185"

        def make_grid_prisms(V_mat: np.ndarray) -> Group:
            grp = Group()
            for r in range(ROWS):
                for c in range(COLS):
                    x, y = grid_xy(r, c)
                    if (r, c) in WALLS:
                        p = Prism(dimensions=[tile_w, tile_w, 0.92])
                        p.set_fill("#334155", opacity=0.92)
                        p.set_stroke("#64748b", width=1.0)
                        p.move_to(np.array([x, y, z_base + 0.46]))
                        grp.add(p)
                        continue

                    v = float(V_mat[r, c])
                    h = max(abs(v) * z_scale, 0.08)
                    z_mid = z_base + ((0.5 * h) if v >= 0 else (-0.5 * h))
                    if (r, c) == GOAL:
                        col = "#10b981"
                    elif (r, c) == HAZARD:
                        col = "#ef4444"
                    else:
                        col = val_color(v)

                    p = Prism(dimensions=[tile_w, tile_w, h])
                    p.set_fill(col, opacity=0.84)
                    p.set_stroke("#0f172a", width=0.8)
                    p.move_to(np.array([x, y, z_mid]))
                    grp.add(p)
            return grp

        def make_policy_arrows(V_mat: np.ndarray, policy: dict) -> Group:
            arr_grp = Group()
            for r in range(ROWS):
                for c in range(COLS):
                    if (r, c) not in policy:
                        continue
                    x, y = grid_xy(r, c)
                    v = float(V_mat[r, c])
                    h = max(abs(v) * z_scale, 0.08)
                    dr, dc = policy[(r, c)]
                    dx_a = dc * 0.34
                    dy_a = -dr * 0.34
                    z_top = z_base + (h if v >= 0 else 0.02) + 0.10
                    start = np.array([x - dx_a * 0.45, y - dy_a * 0.45, z_top])
                    end = np.array([x + dx_a * 0.55, y + dy_a * 0.55, z_top])
                    arr_grp.add(Arrow3D(start, end, color="#f8fafc", thickness=0.018, height=0.14, base_radius=0.045))
            return arr_grp

        # Reference z = 0 wireframe outline around grid (cleanly shows positive vs negative bars without opaque slicing)
        floor = Surface(
            lambda u, v: np.array([u, v, z_base - 0.01]),
            u_range=[-2.25, 2.25],
            v_range=[-2.25, 2.25],
            resolution=(4, 4),
            fill_color="#1e293b",
            fill_opacity=0.14,
            stroke_color="#475569",
            stroke_width=0.7,
        )
        self.add(floor)

        # Camera-facing (billboard) 3D labels in open dark space around the grid
        gx, gy = grid_xy(*GOAL)
        hx, hy = grid_xy(*HAZARD)
        sx, sy = grid_xy(3, 0)
        goal_lbl = Text("Goal +1", font_size=18, color="#34d399", weight=BOLD).move_to(np.array([gx + 0.72, gy + 0.35, z_base + z_scale + 0.20]))
        haz_lbl = Text("Hazard −1", font_size=18, color="#f87171", weight=BOLD).move_to(np.array([hx + 0.92, hy, z_base - 0.45]))
        start_lbl = Text("Start", font_size=18, color="#fbbf24", weight=BOLD).move_to(np.array([sx - 0.78, sy - 0.35, z_base + 0.22]))
        self.add_fixed_orientation_mobjects(goal_lbl, haz_lbl, start_lbl)

        self.begin_ambient_camera_rotation(rate=0.04)

        # Beat 1: Flat k = 0 initialization
        show_hud(
            "3D Bellman Value Landscape Contraction (4×4 Grid)",
            "Bellman Backup k = 0   max |ΔV| = 1.00   (γ = 0.90)",
            "#e2e8f0",
        )
        V0, pol0, _ = history[0]
        prisms = make_grid_prisms(V0)
        cur_arrows = None
        self.play(FadeIn(prisms), run_time=0.9)
        self.wait(0.7)

        # Beat 2: Synchronous Bellman backups k = 1, 2, 4, 8, 14
        for k_step, dur in [(1, 0.85), (2, 0.85), (4, 0.9), (8, 0.9), (14, 1.0)]:
            Vk, polk, delta_k = history[k_step]
            next_prisms = make_grid_prisms(Vk)
            next_arrows = make_policy_arrows(Vk, polk)
            is_final = k_step == 14
            hud_txt = (
                f"Bellman Backup k = {k_step}   max |ΔV| = {delta_k:.2f} → V*(s)"
                if is_final
                else f"Bellman Backup k = {k_step}   max |ΔV| = {delta_k:.2f}   (γ = 0.90)"
            )
            show_hud(
                "3D Bellman Value Landscape Contraction (4×4 Grid)",
                hud_txt,
                "#34d399" if is_final else "#38bdf8",
            )

            if cur_arrows is None:
                self.play(Transform(prisms, next_prisms), FadeIn(next_arrows), run_time=dur, rate_func=smooth)
                cur_arrows = next_arrows
            else:
                self.play(Transform(prisms, next_prisms), Transform(cur_arrows, next_arrows), run_time=dur, rate_func=smooth)

        # Beat 3: Highlight optimal golden uphill path from start (3, 0) around walls to Goal (0, 3)
        V14 = history[14][0]
        path_cells = [(3, 0), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3)]
        path_pts = []
        for (r, c) in path_cells:
            x, y = grid_xy(r, c)
            v = float(V14[r, c])
            z_top = z_base + max(v * z_scale, 0.08) + 0.28
            path_pts.append(np.array([x, y, z_top]))
        gold_path = VMobject(color="#fbbf24", stroke_width=6.0)
        gold_path.set_points_smoothly(path_pts)

        self.play(Create(gold_path), run_time=1.0)
        self.wait(0.8)

        # Reset smoothly to k = 0 for loop
        reset_prisms = make_grid_prisms(V0)
        self.play(FadeOut(gold_path), FadeOut(cur_arrows), Transform(prisms, reset_prisms), run_time=1.0, rate_func=smooth)
        self.stop_ambient_camera_rotation()
        self.wait(0.2)
