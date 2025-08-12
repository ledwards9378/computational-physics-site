"""
Task 11b — Rainbow radii vs frequency (physically coloured by wavelength)

Computes the primary and secondary rainbow elevations at the turning points (ε_min)
for the visible spectrum using dispersion n(f), and plots ε_min vs frequency, with
points coloured by their corresponding wavelength.
GUI-only; no file saving.
"""

import math
from typing import Tuple

print("[Task 11b] Module loaded (ε_min vs frequency)")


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


def theta_star(n: float, p: int) -> float:
    # Closed-form stationary incidence angle inside drop
    # θ* = asin(sqrt((4 - n^2)/3)) for primary, asin(sqrt((9 - n^2)/8)) for secondary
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


def freq_thz_from_wavelength_nm(lam_nm: float) -> float:
    return 299_792.458 / float(lam_nm)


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


def plot_task11b():
    if not _has_matplotlib():
        print("[Task 11b] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt

    # Frequency sweep (THz) across the visible; colours still mapped by corresponding wavelength
    freqs_thz = np.linspace(405.0, 790.0, 200)  # ~2 THz steps

    e1_list = []
    e2_list = []
    colors = []

    for f_thz in freqs_thz:
        n = n_of_f(f_thz)
        if not (n == n):
            e1_list.append(float("nan"))
            e2_list.append(float("nan"))
            colors.append((0, 0, 0))
            continue
        t1 = theta_star(n, 1)
        t2 = theta_star(n, 2)
        e1 = math.degrees(epsilon_primary(t1, n))
        e2 = math.degrees(epsilon_secondary(t2, n))
        e1_list.append(e1)
        e2_list.append(e2)
        lam_nm = wavelength_nm_from_thz(f_thz)
        colors.append(wavelength_to_rgb_nm(lam_nm))

    fig, ax = plt.subplots()

    # Plot as coloured scatter for clarity
    ax.scatter(freqs_thz, e1_list, c=colors, s=14, marker="o", edgecolors="none")
    ax.scatter(freqs_thz, e2_list, c=colors, s=14, marker="o", edgecolors="none")

    # Light guide lines for context
    ax.plot(freqs_thz, e1_list, color="k", alpha=0.25, linewidth=1)
    ax.plot(freqs_thz, e2_list, color="k", alpha=0.25, linewidth=1)

    ax.set_xlabel("Frequency f / THz")
    ax.set_ylabel("ε_min / deg")
    ax.set_title("Task 11b: Rainbow ε_min vs frequency (coloured by λ)")
    ax.grid(True, alpha=0.3)

    # No observational bands per request

    # Print quick ranges
    e1_min, e1_max = (min([v for v in e1_list if v == v]), max([v for v in e1_list if v == v]))
    e2_min, e2_max = (min([v for v in e2_list if v == v]), max([v for v in e2_list if v == v]))
    print(f"[Task 11b] Primary ε_min range: {e1_min:.2f}° to {e1_max:.2f}°")
    print(f"[Task 11b] Secondary ε_min range: {e2_min:.2f}° to {e2_max:.2f}°")

    # Inline labels placed near the middle of the plot
    try:
        finite_idx = [i for i, v in enumerate(e1_list) if v == v]
        if finite_idx:
            idx_mid = finite_idx[len(finite_idx) // 2]
            x_mid = freqs_thz[idx_mid]
            y1_mid = e1_list[idx_mid]
            y2_mid = e2_list[idx_mid]
            # Primary: a bit to the right
            ax.text(x_mid + 20.0, y1_mid + 0.15, "Primary rainbow", va="bottom", ha="left")
            # Secondary: a little up and to the left
            ax.text(x_mid - 20.0, y2_mid + 0.35, "Secondary rainbow", va="bottom", ha="right")
    except Exception:
        pass
    fig.tight_layout()
    print("[Task 11b] Opening plot window (close it to finish)...")
    plt.show(block=True)


if __name__ == "__main__":
    print("[Task 11b] Starting script...")
    plot_task11b()
