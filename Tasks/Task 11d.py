"""
Task 11d — Rainbow arcs at sea level for different solar elevations

- Physically coloured primary and secondary rainbow arcs.
- Solar elevation α choices (deg) -> four subplots like the example (5°, 20°, 30°, 40°).
- Geometry: directions v on the cone around the antisolar vector a (altitude = −α)
  with half-angle ε_min(λ). Only points with altitude > 0 (z > 0) are drawn.
- Project to a screen perpendicular to the antisolar azimuth (perspective x=1 plane),
  so the horizon is a straight horizontal line (z/x = 0).
GUI-only; no file saving.
"""

import math
from typing import Tuple, List

print("[Task 11d] Module loaded (sea-level rainbow arcs)")

# ---------- Optics core ----------

def snell_r(i: float, n: float) -> float:
    s = math.sin(i) / n
    if s > 1:
        s = 1.0
    elif s < -1:
        s = -1.0
    return math.asin(s)

def epsilon_primary(theta: float, n: float) -> float:
    return 4 * snell_r(theta, n) - 2 * theta

def epsilon_secondary(theta: float, n: float) -> float:
    return math.pi - 6 * snell_r(theta, n) + 2 * theta

def theta_star(n: float, p: int) -> float:
    # Closed-form stationary θ* for order p
    if p == 1:
        x = (4.0 - n * n) / 3.0
    else:
        x = (9.0 - n * n) / 8.0
    x = max(0.0, min(1.0, x))
    return math.asin(math.sqrt(x))

def n_of_f(freq_thz: float) -> float:
    # (n^2 - 1)^(-2) = 1.731 - 0.261 (f/1e15)^2  with f in Hz
    f = float(freq_thz) * 1e12
    rhs = 1.731 - 0.261 * (f / 1e15) ** 2
    if rhs <= 0:
        return float("nan")
    t = rhs ** -0.5
    return math.sqrt(1.0 + t)

# ---------- Colour helpers ----------

def wavelength_nm_from_thz(freq_thz: float) -> float:
    # λ (nm) = c/f with c ≈ 299792.458 km/s
    return 299_792.458 / float(freq_thz)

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
    return (max(0.0, min(1.0, r)),
            max(0.0, min(1.0, g)),
            max(0.0, min(1.0, b)))

# ---------- Sky geometry and projection ----------

def _normalize(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    x, y, z = v
    m = math.sqrt(x*x + y*y + z*z) or 1.0
    return (x/m, y/m, z/m)

def _basis_perp_to(a: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    # Build orthonormal frame (u, w) ⟂ a
    ax, ay, az = a
    # Pick a helper not parallel to a
    if abs(az) < 0.9:
        hx, hy, hz = 0.0, 0.0, 1.0
    else:
        hx, hy, hz = 0.0, 1.0, 0.0
    # u = normalize(h × a)
    ux = hy*az - hz*ay
    uy = hz*ax - hx*az
    uz = hx*ay - hy*ax
    u = _normalize((ux, uy, uz))
    # w = a × u
    wx = ay*u[2] - az*u[1]
    wy = az*u[0] - ax*u[2]
    wz = ax*u[1] - ay*u[0]
    w = _normalize((wx, wy, wz))
    return u, w

def ring_points_screen(alpha_deg: float, epsilon_rad: float, n_pts: int = 1500) -> List[Tuple[float, float]]:
    # Antisolar direction (altitude −α) along +x azimuth
    el = -math.radians(alpha_deg)
    a = _normalize((math.cos(el), 0.0, math.sin(el)))  # unit axis
    u, w = _basis_perp_to(a)

    pts: List[Tuple[float, float]] = []
    for k in range(n_pts):
        t = 2*math.pi * k / (n_pts - 1)
        ct, st = math.cos(t), math.sin(t)
        # Point on cone
        vx = a[0]*math.cos(epsilon_rad) + (u[0]*ct + w[0]*st)*math.sin(epsilon_rad)
        vy = a[1]*math.cos(epsilon_rad) + (u[1]*ct + w[1]*st)*math.sin(epsilon_rad)
        vz = a[2]*math.cos(epsilon_rad) + (u[2]*ct + w[2]*st)*math.sin(epsilon_rad)
        # Visible above horizon and facing the screen (x > 0)
        if vz <= 0 or vx <= 1e-6:
            pts.append((float("nan"), float("nan")))
            continue
        # Perspective projection onto plane x = 1
        Y = vy / vx
        Z = vz / vx
        pts.append((Y, Z))
    return pts

# ---------- Plot ----------

def _ensure_interactive_backend():
    try:
        import matplotlib as mpl
        mpl.use("TkAgg")  # prefer TkAgg on Windows
    except Exception:
        pass

def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False

def plot_task11d():
    if not _has_matplotlib():
        print("[Task 11d] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    # Wavelength sampling (dense for smooth colour bands)
    lambdas_nm = np.linspace(380.0, 740.0, 121)  # ~3 nm step, blue drawn last
    # Frequencies from wavelengths
    freqs_thz = 299_792.458 / lambdas_nm

    # Compute ε_min for primary and secondary for each λ
    eps_primary = []
    eps_secondary = []
    colors = []
    for f_thz, lam in zip(freqs_thz, lambdas_nm):
        n = n_of_f(float(f_thz))
        if n != n:  # skip NaNs
            continue
        t1 = theta_star(n, 1)
        t2 = theta_star(n, 2)
        eps_primary.append(epsilon_primary(t1, n))
        eps_secondary.append(epsilon_secondary(t2, n))
        colors.append(wavelength_to_rgb_nm(float(lam)))

    # Fixed angles for first three panels
    fixed_alphas = [5.0, 20.0, 30.0]
    alpha0 = 40.0  # initial value for interactive panel

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=False)
    # Leave space at the bottom for the slider (beneath the whole grid)
    fig.subplots_adjust(bottom=0.18)
    axes = axes.ravel()

    # ---- Draw the three fixed panels ----
    for ax, alpha in zip(axes[:3], fixed_alphas):
        ax.axhline(0.0, color="k", linewidth=1.1, alpha=0.7)

        # Draw primary and secondary (red drawn first; blue last to sit on top)
        for (eps, col) in zip(eps_primary[::-1], colors[::-1]):
            pts = ring_points_screen(alpha, eps, n_pts=1600)
            seg: List[Tuple[float, float]] = []
            for x, y in pts:
                if x == x and y == y:
                    seg.append((x, y))
                elif seg:
                    xs, ys = zip(*seg)
                    ax.plot(xs, ys, color=col, linewidth=2.0)
                    seg = []
            if seg:
                xs, ys = zip(*seg)
                ax.plot(xs, ys, color=col, linewidth=2.0)

        for (eps, col) in zip(eps_secondary[::-1], colors[::-1]):
            pts = ring_points_screen(alpha, eps, n_pts=1600)
            seg: List[Tuple[float, float]] = []
            for x, y in pts:
                if x == x and y == y:
                    seg.append((x, y))
                elif seg:
                    xs, ys = zip(*seg)
                    ax.plot(xs, ys, color=col, linewidth=1.8)
                    seg = []
            if seg:
                xs, ys = zip(*seg)
                ax.plot(xs, ys, color=col, linewidth=1.8)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-0.1, 1.4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Solar angle α={alpha:.0f}°")

    # ---- Interactive panel (bottom-right) with slider below figure ----
    ax_int = axes[3]
    ax_int.axhline(0.0, color="k", linewidth=1.1, alpha=0.7)

    def _line_data(alpha_deg: float, eps: float, n_pts: int = 800):
        pts = ring_points_screen(alpha_deg, eps, n_pts=n_pts)
        xs, ys = zip(*pts)
        return xs, ys

    prim_lines = []
    for eps, col in zip(eps_primary[::-1], colors[::-1]):  # red first, blue last
        xs, ys = _line_data(alpha0, eps, n_pts=800)
        ln, = ax_int.plot(xs, ys, color=col, linewidth=2.0)
        prim_lines.append(ln)

    sec_lines = []
    for eps, col in zip(eps_secondary[::-1], colors[::-1]):
        xs, ys = _line_data(alpha0, eps, n_pts=800)
        ln, = ax_int.plot(xs, ys, color=col, linewidth=1.8)
        sec_lines.append(ln)

    ax_int.set_aspect("equal", adjustable="box")
    ax_int.set_xlim(-2.2, 2.2)
    ax_int.set_ylim(-0.1, 1.4)
    ax_int.set_xticks([])
    ax_int.set_yticks([])
    ax_int.set_title(f"Solar angle α={alpha0:.0f}° (interactive)")

    # Add a slider centered under the entire grid (not overlapping any axes)
    slider_ax = fig.add_axes([0.15, 0.06, 0.70, 0.04])
    s_alpha = Slider(slider_ax, "α (deg)", valmin=0.0, valmax=45.0, valinit=alpha0, valstep=0.1)

    def _on_alpha_change(val):
        a = float(s_alpha.val)
        for ln, eps in zip(prim_lines, eps_primary[::-1]):
            xs, ys = _line_data(a, eps, n_pts=800)
            ln.set_data(xs, ys)
        for ln, eps in zip(sec_lines, eps_secondary[::-1]):
            xs, ys = _line_data(a, eps, n_pts=800)
            ln.set_data(xs, ys)
        ax_int.set_title(f"Solar angle α={a:.1f}° (interactive)")
        fig.canvas.draw_idle()

    s_alpha.on_changed(_on_alpha_change)

    fig.suptitle("Primary and secondary rainbows at sea level for different solar elevations", y=0.99)
    print("[Task 11d] Opening plot window (use the bottom slider to change α)...")
    import matplotlib.pyplot as plt  # reimport for show in some backends
    plt.show(block=True)


if __name__ == "__main__":
    print("[Task 11d] Starting script...")
    plot_task11d()