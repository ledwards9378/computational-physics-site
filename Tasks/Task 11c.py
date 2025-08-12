"""
Task 11c — Refraction angle of single and double rainbows

Recreates the figure showing the internal refraction angle φ at the rainbow
turning point versus frequency for the primary and secondary rainbows, along
with the critical angle for total internal reflection. Points are coloured by
their corresponding wavelength across the visible.
GUI-only; no file saving.
"""

import math
from typing import Tuple

print("[Task 11c] Module loaded (φ vs frequency)")


# --- Geometry/Optics ---
def snell_r(i: float, n: float) -> float:
    s = math.sin(i) / n
    if s > 1:
        s = 1.0
    if s < -1:
        s = -1.0
    return math.asin(s)


def theta_star(n: float, p: int) -> float:
    """Stationary incidence angle θ* (outside) for order p.

    p=1: sin^2 θ* = (4 - n^2)/3
    p=2: sin^2 θ* = (9 - n^2)/8
    Returns θ* in radians.
    """
    if p == 1:
        x = (4.0 - n * n) / 3.0
    else:
        x = (9.0 - n * n) / 8.0
    x = max(0.0, min(1.0, x))
    return math.asin(math.sqrt(x))


# --- Dispersion (n as a function of frequency) ---
def n_of_f(freq_thz: float) -> float:
    # (n^2 - 1)^(-2) = 1.731 - 0.261 * (f/1e15)^2
    f = float(freq_thz) * 1e12
    rhs = 1.731 - 0.261 * (f / 1e15) ** 2
    if rhs <= 0:
        return float("nan")
    t = rhs ** -0.5
    return math.sqrt(1.0 + t)


# --- Wavelength/frequency/colour helpers ---
def wavelength_nm_from_thz(freq_thz: float) -> float:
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


# --- Plot ---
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


def plot_task11c():
    if not _has_matplotlib():
        print("[Task 11c] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt

    freqs_thz = np.linspace(405.0, 790.0, 240)

    phi1_list = []  # primary φ = r(θ*, n)
    phi2_list = []  # secondary φ = r(θ*, n)
    phic_list = []  # critical angle φ_c = asin(1/n)
    colors = []

    for f_thz in freqs_thz:
        n = n_of_f(f_thz)
        if not (n == n):
            phi1_list.append(float("nan"))
            phi2_list.append(float("nan"))
            phic_list.append(float("nan"))
            colors.append((0, 0, 0))
            continue
        t1 = theta_star(n, 1)
        t2 = theta_star(n, 2)
        r1 = snell_r(t1, n)
        r2 = snell_r(t2, n)
        phi1_list.append(math.degrees(r1))
        phi2_list.append(math.degrees(r2))
        phic_list.append(math.degrees(math.asin(1.0 / n)))
        lam_nm = wavelength_nm_from_thz(f_thz)
        colors.append(wavelength_to_rgb_nm(lam_nm))

    fig, ax = plt.subplots()

    # Critical angle (black line)
    ax.plot(freqs_thz, phic_list, color="black", linewidth=2.0, label="Critical angle")

    # Primary and secondary as coloured points with red/blue overlays
    ax.plot(freqs_thz, phi1_list, color="red", linewidth=1.0, label="Primary")
    ax.scatter(freqs_thz, phi1_list, c=colors, s=26, marker="o", edgecolors="none")

    ax.plot(freqs_thz, phi2_list, color="blue", linewidth=1.0, label="Secondary")
    ax.scatter(freqs_thz, phi2_list, c=colors, s=26, marker="o", edgecolors="none")

    # Axes, title, grid
    ax.set_xlabel("Frequency /THz")
    ax.set_ylabel("φ /deg")
    ax.set_title("Refraction angle of single and double rainbows")
    ax.grid(True, alpha=0.3)

    # Optional y-limits to resemble the example
    ax.set_ylim(39.0, 49.0)

    # Annotation about losses
    ax.text(480, 46.8, "Loss at each internal reflection, since φ is less than the\n"
            "critical angle for total internal reflection",
            ha="left", va="center")

    ax.legend(loc="center right")
    fig.tight_layout()

    # Print quick ranges
    def _rng(vals):
        v = [x for x in vals if x == x]
        return (min(v), max(v)) if v else (float("nan"), float("nan"))
    p1_min, p1_max = _rng(phi1_list)
    p2_min, p2_max = _rng(phi2_list)
    pc_min, pc_max = _rng(phic_list)
    print(f"[Task 11c] φ_primary range: {p1_min:.2f}°–{p1_max:.2f}°; φ_secondary: {p2_min:.2f}°–{p2_max:.2f}°; φ_crit: {pc_min:.2f}°–{pc_max:.2f}°")

    print("[Task 11c] Opening plot window (close it to finish)...")
    plt.show(block=True)


if __name__ == "__main__":
    print("[Task 11c] Starting script...")
    plot_task11c()
