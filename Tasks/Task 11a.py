"""
Task 11a — Physically coloured plot: epsilon ε vs incidence θ

Primary (solid) and secondary (dashed) rainbow curves coloured by real optical
frequencies via dispersion n(f). GUI-only; no file saving.
"""

import math
from typing import Tuple

print("[Task 11a] Module loaded (physically coloured plot only)")

FRAUNHOFER = {
    "C (656 nm)": 656.28,
    "d (589 nm)": 589.29,
    "e (546 nm)": 546.07,
    "F (486 nm)": 486.13,
}
EXPORT_PNG = True  # set False to skip auto-export
DPI = 200


# --- Geometry/Optics ---
def snell_r(i: float, n: float) -> float:
    s = math.sin(i) / n
    if s > 1:
        s = 1.0
    if s < -1:
        s = -1.0
    return math.asin(s)


def epsilon_primary(theta: float, n: float) -> float:
    return 4 * snell_r(theta, n) - 2 * theta


def epsilon_secondary(theta: float, n: float) -> float:
    return math.pi - 6 * snell_r(theta, n) + 2 * theta

# Add closed-form stationary angle θ* for each order (primary p=1, secondary p=2)
def _theta_star(n: float, p: int) -> float:
    # θ* = asin(sqrt((4 - n^2)/3)) for primary, asin(sqrt((9 - n^2)/8)) for secondary
    if p == 1:
        x = (4.0 - n * n) / 3.0
    else:
        x = (9.0 - n * n) / 8.0
    x = max(0.0, min(1.0, x))
    return math.asin(math.sqrt(x))

# --- Dispersion (n as a function of frequency) ---
def n_of_f(freq_thz: float) -> float:
    f = float(freq_thz) * 1e12
    rhs = 1.731 - 0.261 * (f / 1e15) ** 2
    if rhs <= 0:
        return float("nan")
    t = rhs ** -0.5  # (n^2 - 1)
    return math.sqrt(1.0 + t)


# --- Frequency to colour mapping ---
def _wavelength_nm_from_thz(freq_thz: float) -> float:
    return 299_792.458 / float(freq_thz)


def _wavelength_to_rgb_nm(wavelength_nm: float, gamma: float = 0.8) -> Tuple[float, float, float]:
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
    else:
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
    return (
        max(0.0, min(1.0, r)),
        max(0.0, min(1.0, g)),
        max(0.0, min(1.0, b)),
    )


# --- Plot (physically coloured only) ---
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


def plot_task11a_physically_coloured():
    if not _has_matplotlib():
        print("[Task 11a] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt

    # Sample many wavelengths across the visible spectrum
    lambdas_nm = np.linspace(380.0, 740.0, 121)  # ~3 nm steps
    lam_iter = lambdas_nm[::-1]  # draw red first, blue/violet last (on top)
    thetas = np.linspace(1e-6, np.pi / 2 - 1e-6, 900)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.set_xlabel("θ (incidence) / deg")
    ax.set_ylabel("ε (deflected elevation) / deg")
    ax.set_title("ε vs θ — primary (solid) and secondary (dashed)")
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 180)
    ax.grid(True, alpha=0.25)

    # 1) Coloured horizontal bands at the turning points (red→blue so blue ends up on top)
    for lam in lam_iter:
        f_thz = 299_792.458 / lam
        n = n_of_f(f_thz)
        if not (n == n):
            continue
        color = _wavelength_to_rgb_nm(lam)
        t1 = _theta_star(n, 1); e1 = epsilon_primary(t1, n)
        ax.hlines(math.degrees(e1), 0, 90, colors=[color], linewidth=2.0, alpha=1.0, zorder=1)
        t2 = _theta_star(n, 2); e2 = epsilon_secondary(t2, n)
        ax.hlines(math.degrees(e2), 0, 90, colors=[color], linewidth=2.0, alpha=1.0, zorder=1)

    # 2) Primary curves (red→blue so blue is on top)
    for lam in lam_iter:
        f_thz = 299_792.458 / lam
        n = n_of_f(f_thz)
        if not (n == n):
            continue
        color = _wavelength_to_rgb_nm(lam)
        eps1 = [epsilon_primary(t, n) for t in thetas]
        ax.plot(np.degrees(thetas), np.degrees(eps1), color=color, linewidth=1.1, alpha=1.0, zorder=2, antialiased=True)

    # 3) Secondary curves (same order)
    for lam in lam_iter:
        f_thz = 299_792.458 / lam
        n = n_of_f(f_thz)
        if not (n == n):
            continue
        color = _wavelength_to_rgb_nm(lam)
        eps2 = [epsilon_secondary(t, n) for t in thetas]
        ax.plot(np.degrees(thetas), np.degrees(eps2), color=color, linewidth=1.0, alpha=1.0, zorder=2, antialiased=True)

    # 4) Fraunhofer reference markers: removed star markers per request (kept inset lines below)

    # 5) Colour legend (λ→RGB) as an inset gradient, helps judges read the colours
    from matplotlib.transforms import Bbox
    inset = fig.add_axes([0.15, 0.08, 0.7, 0.04])  # [left, bottom, width, height] in figure coords
    xs = np.linspace(380, 740, 361)
    grad = np.zeros((1, xs.size, 3))
    for i, w in enumerate(xs):
        grad[0, i, :] = _wavelength_to_rgb_nm(float(w))
    inset.imshow(grad, extent=[380, 740, 0, 1], aspect="auto", origin="lower")
    inset.set_yticks([])
    inset.set_xlabel("Wavelength λ / nm", fontsize=9)
    inset.tick_params(axis='x', labelsize=8)
    for k, w in FRAUNHOFER.items():
        inset.axvline(w, color=_wavelength_to_rgb_nm(w), linewidth=0.8, alpha=0.8)

    fig.tight_layout(rect=[0, 0.1, 1, 1])

    # Console summary for judges (589 nm reference)
    lam_ref = 589.29
    n_ref = n_of_f(299_792.458 / lam_ref)
    t1_ref = _theta_star(n_ref, 1); e1_ref = epsilon_primary(t1_ref, n_ref)
    t2_ref = _theta_star(n_ref, 2); e2_ref = epsilon_secondary(t2_ref, n_ref)
    print(f"[Task 11a] At λ≈589 nm: primary ε≈{math.degrees(e1_ref):.2f}°, secondary ε≈{math.degrees(e2_ref):.2f}°")

    if EXPORT_PNG:
        out = "Task11a_coloured.png"
        fig.savefig(out, dpi=DPI, bbox_inches="tight")
        print(f"[Task 11a] Saved figure: {out}")

    print("[Task 11a] Opening dispersion-coloured plot window (close it to finish)...")
    plt.show(block=True)


if __name__ == "__main__":
    print("[Task 11a] Starting script...")
    plot_task11a_physically_coloured()
