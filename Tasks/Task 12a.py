"""
Task 12a — Dynamic model of a white-light beam through a triangular prism (BK7)

- Interactive sliders for apex angle α and angle of incidence θ_i (both in degrees).
- Uses BK7 crown-glass Sellmeier dispersion to split white light into colours.
- Draws the incident ray, refraction inside the prism, and the dispersed outgoing bundle.
- GUI-only; no file saving.

Geometry convention (2D cross-section):
- Isosceles prism with apex angle α; apex at (0, +H), base from (-B, -H) to (B, -H), with B = H * tan(α/2).
- Left face is segment from (-B, -H) to (0, +H); right face from (0, +H) to (B, -H).
- θ_i is measured with respect to the outward normal of the left face; positive when rotating clockwise from that normal (i.e., slightly downward like the example).

Optics relations (per face):
- Snell: n1 sin i = n2 sin r. For the prism interior, let n1=1 (air), n2=n(λ) at the first face; then at the second face, swap.
- For a prism, the interior angles satisfy r1 + r2 = α. The external emergence angle i2 then follows from sin i2 = n sin r2 (if not TIR).
- Ray deflection: δ = i1 + i2 − α (not directly used for drawing here, but printed for reference).
"""

import math
from typing import Tuple, List, Optional

print("[Task 12a] Module loaded (dynamic prism model)")


# ---------- Dispersion (BK7 crown glass; wavelengths in nm) ----------

def n_bk7(lambda_nm: float) -> float:
    """Return refractive index n for BK7 at wavelength (nm) using Sellmeier.

    Coefficients from refractiveindex.info (as shown in the task slides):
      n^2(λ) = 1 + sum_k (a_k λ^2) / (λ^2 - b_k), with λ in microns.
    """
    x = float(lambda_nm) / 1000.0  # microns
    a = (1.03961212, 0.231792344, 1.01046945)
    b = (0.00600069867, 0.0200179144, 103.560653)
    y = 0.0
    for ak, bk in zip(a, b):
        y += ak * (x * x) / (x * x - bk)
    return math.sqrt(1.0 + y)


# ---------- Colour mapping (wavelength to RGB in [0,1]) ----------

def wavelength_to_rgb_nm(wavelength_nm: float, gamma: float = 0.8) -> Tuple[float, float, float]:
    w = wavelength_nm
    if w < 380 or w > 780:
        return (0.0, 0.0, 0.0)
    if 380 <= w < 440:
        r, g, b = -(w - 440) / (440 - 380), 0.0, 1.0
    elif 440 <= w < 490:
        r, g, b = 0.0, (w - 440) / (490 - 440), 1.0
    elif 490 <= w < 510:
        r, g, b = 0.0, 1.0, -(w - 510) / (510 - 490)
    elif 510 <= w < 580:
        r, g, b = (w - 510) / (580 - 510), 1.0, 0.0
    elif 580 <= w < 645:
        r, g, b = 1.0, -(w - 645) / (645 - 580), 0.0
    else:  # 645–780
        r, g, b = 1.0, 0.0, 0.0

    if 380 <= w < 420:
        s = 0.3 + 0.7 * (w - 380) / (420 - 380)
    elif 420 <= w <= 700:
        s = 1.0
    else:
        s = 0.3 + 0.7 * (780 - w) / (780 - 700)

    r = (r * s) ** gamma
    g = (g * s) ** gamma
    b = (b * s) ** gamma
    return (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))


# ---------- Geometry helpers ----------

def line_intersection(p: Tuple[float, float], v: Tuple[float, float],
                      q: Tuple[float, float], w: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """Intersection of lines p + t v and q + u w. Returns (t, u) or None if parallel."""
    px, py = p
    vx, vy = v
    qx, qy = q
    wx, wy = w
    det = vx * (-wy) - vy * (-wx)
    if abs(det) < 1e-12:
        return None
    # Solve for t,u in 2x2: p + t v = q + u w
    # Using Cramer's rule
    t = ((qx - px) * (-wy) - (qy - py) * (-wx)) / det
    u = ((qx - px) * (-vy) - (qy - py) * (-vx)) / det
    return (t, u)


def unit(v: Tuple[float, float]) -> Tuple[float, float]:
    x, y = v
    m = math.hypot(x, y) or 1.0
    return (x / m, y / m)


# ---------- Plotting ----------

def _ensure_interactive_backend():
    try:
        import matplotlib as mpl
        mpl.use("TkAgg")  # Prefer Tk on Windows
    except Exception:
        pass


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def plot_task12a():
    if not _has_matplotlib():
        print("[Task 12a] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    # Scene constants
    H = 1.0  # half-height (apex at +H, base at -H)
    alpha0 = 45.0  # deg
    theta_i0 = 7.0  # deg

    # Sampling of visible wavelengths (denser for smoother rainbow)
    lambdas = np.linspace(380.0, 780.0, 321)  # ~1.25 nm step

    # Figure
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=False)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    fig.subplots_adjust(bottom=0.25)

    # Sliders (α and θ_i) under the plot
    ax_alpha = fig.add_axes([0.15, 0.12, 0.70, 0.03])
    ax_theta = fig.add_axes([0.15, 0.06, 0.70, 0.03])
    s_alpha = Slider(ax_alpha, r"$\alpha$ (deg)", 10.0, 80.0, valinit=alpha0, valstep=0.1)
    s_theta = Slider(ax_theta, r"$\theta_i$ (deg)", 0.0, 25.0, valinit=theta_i0, valstep=0.1)

    # Slider styling (dark theme + readable labels/values)
    def _style_slider(sl, color="#4FC3F7"):
        try:
            sl.ax.set_facecolor("#111111")
            for spine in sl.ax.spines.values():
                spine.set_color("#666666")
            sl.label.set_color("white")
            sl.label.set_fontsize(11)
            sl.valtext.set_color("white")
            sl.valtext.set_fontsize(11)
            # Newer Matplotlib attributes (best-effort)
            if hasattr(sl, "track"):
                sl.track.set_color("#333333")
            if hasattr(sl, "poly"):
                sl.poly.set_color(color)
            if hasattr(sl, "handle"):
                try:
                    sl.handle.set_facecolor("white")
                    sl.handle.set_edgecolor(color)
                except Exception:
                    pass
        except Exception:
            pass

    _style_slider(s_alpha, color="#F48FB1")  # pink-ish for alpha
    _style_slider(s_theta, color="#81D4FA")  # light blue for theta

    # Artists to update
    tri_lines = []  # prism outline
    inc_line = None
    normal1_line = None
    normal2_line = None
    inside_line = None
    out_lines: List = []

    def draw_scene(alpha_deg: float, theta_i_deg: float):
        nonlocal tri_lines, inc_line, normal1_line, normal2_line, inside_line, out_lines
        # Clear previous artists
        ax.cla()
        ax.set_facecolor("black")

        # Build prism geometry from α
        beta = math.radians(alpha_deg) / 2.0
        # Ensure apex angle equals α: half-apex angle = atan(B/(2H)) => B = 2H tan(α/2)
        B = 2.0 * H * math.tan(beta)
        apex = (0.0, +H)
        left = (-B, -H)
        right = (B, -H)

        # Draw prism
        lw = 1.5
        tri_lines = [
            ax.plot([left[0], right[0]], [left[1], right[1]], color="white", lw=lw)[0],
            ax.plot([right[0], apex[0]], [right[1], apex[1]], color="white", lw=lw)[0],
            ax.plot([apex[0], left[0]], [apex[1], left[1]], color="white", lw=lw)[0],
        ]

        # Face normals (outward from glass to air), from geometry
        t1 = unit((apex[0] - left[0], apex[1] - left[1]))
        t2 = unit((right[0] - apex[0], right[1] - apex[1]))
        N1 = (-t1[1], t1[0])
        N2 = (-t2[1], t2[0])
        phi_N1 = math.atan2(N1[1], N1[0])
        phi_N2 = math.atan2(N2[1], N2[0])

        # Entry point along left face
        t_hit = 0.55
        p_entry = (apex[0] * (1 - t_hit) + left[0] * t_hit,
                   apex[1] * (1 - t_hit) + left[1] * t_hit)

        # Incident ray: other side of normal
        i1 = math.radians(theta_i_deg)
        phi_in = phi_N1 + math.pi + i1
        V_in = (math.cos(phi_in), math.sin(phi_in))

        # Draw incident ray
        L_pre = 2.2
        p_in_start = (p_entry[0] - L_pre * V_in[0], p_entry[1] - L_pre * V_in[1])
        inc_line = ax.plot([p_in_start[0], p_entry[0]], [p_in_start[1], p_entry[1]],
                           color="lightgray", lw=1.6)[0]

        # Entry normal (dashed)
        n_len = 0.8
        p_n1_a = (p_entry[0] - n_len * N1[0], p_entry[1] - n_len * N1[1])
        p_n1_b = (p_entry[0] + n_len * N1[0], p_entry[1] + n_len * N1[1])
        normal1_line = ax.plot([p_n1_a[0], p_n1_b[0]], [p_n1_a[1], p_n1_b[1]],
                               color="#aaaaaa", lw=1.0, ls="--", alpha=0.8)[0]

        # Refraction helpers
        def safe_arcsin(x: float) -> float:
            return math.asin(max(-1.0, min(1.0, x)))

        out_lines = []
        inside_seg_drawn = False
        for lam in list(lambdas)[::-1]:
            n = n_bk7(float(lam))
            r1 = safe_arcsin(math.sin(i1) / n)
            phi_inside = phi_N1 + math.pi + r1
            V_inside = (math.cos(phi_inside), math.sin(phi_inside))

            # Intersect with right face
            e2 = (right[0] - apex[0], right[1] - apex[1])
            res = line_intersection(p_entry, V_inside, apex, e2)
            if res is None:
                continue
            t_ray, u_edge = res
            if t_ray <= 0 or u_edge < 0 or u_edge > 1:
                continue
            p_exit = (p_entry[0] + t_ray * V_inside[0], p_entry[1] + t_ray * V_inside[1])

            if not inside_seg_drawn:
                inside_line = ax.plot([p_entry[0], p_exit[0]], [p_entry[1], p_exit[1]],
                                      color="#888888", lw=1.3)[0]
                inside_seg_drawn = True

            r2 = math.radians(alpha_deg) - r1
            s = n * math.sin(r2)
            if s > 1.0:
                continue
            i2 = safe_arcsin(s)
            phi_out = phi_N2 - i2
            V_out = (math.cos(phi_out), math.sin(phi_out))

            L_out = 3.2
            p_out_end = (p_exit[0] + L_out * V_out[0], p_exit[1] + L_out * V_out[1])
            color = wavelength_to_rgb_nm(float(lam))
            out_lines.append(ax.plot([p_exit[0], p_out_end[0]], [p_exit[1], p_out_end[1]],
                                     color=color, lw=1.0, solid_capstyle="round")[0])

        if inside_seg_drawn:
            p_exit_for_normal = p_exit
            p_n2_a = (p_exit_for_normal[0] - n_len * N2[0], p_exit_for_normal[1] - n_len * N2[1])
            p_n2_b = (p_exit_for_normal[0] + n_len * N2[0], p_exit_for_normal[1] + n_len * N2[1])
            normal2_line = ax.plot([p_n2_a[0], p_n2_b[0]], [p_n2_a[1], p_n2_b[1]],
                                   color="#aaaaaa", lw=1.0, ls="--", alpha=0.8)[0]

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-2.6, 2.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"θ_i = {theta_i_deg:.1f}°, α = {alpha_deg:.1f}°", color="white")

    # Initial draw
    draw_scene(alpha0, theta_i0)

    # Slider callback
    def on_change(_):
        draw_scene(s_alpha.val, s_theta.val)
        fig.canvas.draw_idle()

    s_alpha.on_changed(on_change)
    s_theta.on_changed(on_change)

    print("[Task 12a] Opening prism model window (use sliders for α and θ_i)...")
    plt.show(block=True)


if __name__ == "__main__":
    print("[Task 12a] Starting script...")
    plot_task12a()
