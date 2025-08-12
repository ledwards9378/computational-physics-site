"""
Task 12b — Prism transmission and deflection graphs

Recreate the figures:
- θ_t (emergence angle at exit face, wrt exit-face normal) vs θ_i (incidence angle wrt entry-face normal)
- δ = θ_i + θ_t − α vs θ_i
- Family of δ(θ_i) curves for multiple apex angles α

Using BK7 crown glass (Sellmeier dispersion). GUI-only; no file saving.
"""
import math
from typing import Tuple, List

print("[Task 12b] Module loaded (prism θ_t and δ plots)")

# ---------- Dispersion: BK7 Sellmeier (λ in nm) ----------
def n_bk7(lambda_nm: float) -> float:
    x = float(lambda_nm) / 1000.0  # microns
    a = (1.03961212, 0.231792344, 1.01046945)
    b = (0.00600069867, 0.0200179144, 103.560653)
    y = 0.0
    for ak, bk in zip(a, b):
        y += ak * (x * x) / (x * x - bk)
    return math.sqrt(1.0 + y)

def lambda_nm_from_thz(freq_thz: float) -> float:
    # λ(nm) = c/f with c ≈ 299792.458 nm·THz
    return 299_792.458 / float(freq_thz)

# ---------- Geometry relations ----------
def safe_arcsin(x: float) -> float:
    if x > 1.0:
        x = 1.0
    if x < -1.0:
        x = -1.0
    return math.asin(x)

def theta_t_from_theta_i(theta_i: float, n: float, alpha: float) -> float:
    """
    θ_i, θ_t, α in radians.
    sin θ_t = sqrt(n^2 − sin^2 θ_i) sin α − sin θ_i cos α
    Returns NaN if transmission is not possible (TIR at exit).
    """
    s_i = math.sin(theta_i)
    under = max(0.0, n * n - s_i * s_i)
    term = math.sqrt(under) * math.sin(alpha) - s_i * math.cos(alpha)
    if abs(term) > 1.0:
        return float("nan")
    return safe_arcsin(term)

def theta_i_min_for_transmission(n: float, alpha: float) -> float:
    """
    Minimum θ_i (radians, wrt first-face normal) for which the ray can emerge (no TIR at exit).
    Condition: r2 ≤ arcsin(1/n), with r2 = α − r1 and r1 = arcsin(sin θ_i / n).
    Solve for θ_i at equality -> θ_i,min = arcsin(n sin(α − arcsin(1/n))).
    If α ≤ arcsin(1/n), transmission is possible for all θ_i ≥ 0 -> return 0.
    """
    crit = math.asin(1.0 / n)
    if alpha <= crit:
        return 0.0
    r1_min = alpha - crit
    s = n * math.sin(r1_min)
    s = min(1.0, max(0.0, s))
    return safe_arcsin(s)

# ---------- Plot helpers ----------
def _ensure_interactive_backend():
    try:
        import matplotlib as mpl
        mpl.use("TkAgg")
    except Exception:
        pass

def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False

def plot_task12b(alpha_deg: float = 45.0, freq_thz: float = 542.5):
    if not _has_matplotlib():
        print("[Task 12b] matplotlib not installed. Install with: py -m pip install matplotlib")
        return
    _ensure_interactive_backend()
    import numpy as np
    import matplotlib.pyplot as plt

    # Setup parameters
    alpha = math.radians(alpha_deg)
    lam_nm = lambda_nm_from_thz(freq_thz)
    n = n_bk7(lam_nm)

    # Domain for θ_i (deg)
    theta_i_min = theta_i_min_for_transmission(n, alpha)  # radians
    theta_i_deg_min = math.degrees(theta_i_min)
    theta_i_deg = np.linspace(max(0.0, theta_i_deg_min), 85.0, 700)
    theta_i = np.radians(theta_i_deg)

    # θ_t and δ for the chosen α and f
    theta_t = np.array([theta_t_from_theta_i(ti, n, alpha) for ti in theta_i])
    delta = theta_i + theta_t - alpha  # radians
    theta_t_deg = np.degrees(theta_t)
    delta_deg = np.degrees(delta)

    # Figure with two panels (θ_t vs θ_i, δ vs θ_i)
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), constrained_layout=True)

    # θ_t vs θ_i
    ax1.plot(theta_i_deg, theta_t_deg, color="tab:blue", linewidth=1.8)
    ax1.axvline(theta_i_deg_min, color="red", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Angle of incidence θ_i /deg")
    ax1.set_ylabel("Transmission angle θ_t /deg")
    ax1.set_title(f"θ_t vs θ_i (α={alpha_deg:.0f}°, f={freq_thz:.1f} THz; λ≈{lam_nm:.1f} nm)")
    ax1.grid(True, alpha=0.3)

    # δ vs θ_i
    ax2.plot(theta_i_deg, delta_deg, color="tab:blue", linewidth=1.8)
    ax2.axvline(theta_i_deg_min, color="red", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Angle of incidence θ_i /deg")
    ax2.set_ylabel("Deflection angle δ /deg")
    ax2.set_title(f"δ = θ_i + θ_t − α (α={alpha_deg:.0f}°, f={freq_thz:.1f} THz; θ_i,min≈{theta_i_deg_min:.3f}°)")
    ax2.grid(True, alpha=0.3)

    # Family of δ(θ_i) for many α values (same f)
    fig2, ax3 = plt.subplots(figsize=(8, 6), constrained_layout=True)
    alphas = list(range(10, 85, 5))  # 10°,15°,...,80°
    try:
        import matplotlib.pyplot as plt2
        cmap = plt2.cm.turbo
    except Exception:
        import matplotlib.pyplot as plt2
        cmap = plt2.cm.viridis
    for k, a_deg in enumerate(alphas):
        a = math.radians(a_deg)
        n_k = n  # same frequency, same n(λ)
        ti_min_k = math.degrees(theta_i_min_for_transmission(n_k, a))
        ti_deg_k = np.linspace(max(0.0, ti_min_k), 85.0, 600)
        ti_k = np.radians(ti_deg_k)
        tt_k = np.array([theta_t_from_theta_i(ti, n_k, a) for ti in ti_k])
        dd_k = np.degrees(ti_k + tt_k - a)
        color = cmap(k / (len(alphas) - 1))
        ax3.plot(ti_deg_k, dd_k, color=color, linewidth=1.6, label=f"α={a_deg}°")

    ax3.set_xlabel("Angle of incidence θ_i /deg")
    ax3.set_ylabel("Deflection angle δ /deg")
    ax3.set_title(f"Deflection angle δ vs θ_i (f={freq_thz:.1f} THz)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="center right", ncol=1, fontsize=9, framealpha=0.9)

    print(f"[Task 12b] Using α={alpha_deg}°, f={freq_thz} THz (λ≈{lam_nm:.1f} nm), n≈{n:.5f}")
    print(f"[Task 12b] θ_i,min for transmission ≈ {theta_i_deg_min:.3f}° (vertical red dashed line)")

    print("[Task 12b] Opening plots...")
    plt.show(block=True)

# Entry point
if __name__ == "__main__":
    print("[Task 12b] Starting script...")
    plot_task12b()
