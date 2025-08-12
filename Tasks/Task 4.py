import numpy as np
import matplotlib.pyplot as plt
try:
    from scipy.optimize import minimize_scalar
except Exception:
    minimize_scalar = None

def time_function_two_media(x, c1, c2, y1=1.0, y2=1.0, L=2.0):
    """
    Calculate travel time for light path through two media.
    
    Parameters:
    x: position where light crosses the boundary (0 ≤ x ≤ L)
    c1: wave speed in medium 1 (upper medium)
    c2: wave speed in medium 2 (lower medium)
    y1: height in medium 1
    y2: height in medium 2
    L: total horizontal distance
    
    Returns:
    Total travel time
    """
    # Distance in medium 1: from (0, y1) to (x, 0)
    d1 = np.sqrt(x**2 + y1**2)
    
    # Distance in medium 2: from (x, 0) to (L, -y2)
    d2 = np.sqrt((L - x)**2 + y2**2)
    
    # Total travel time
    time = d1/c1 + d2/c2
    
    return time

print("Snell's Law Demonstration (two-media time minimization)")
print("=" * 64)

def _read_float(prompt: str, default: float) -> float:
    try:
        s = input(f"{prompt} [default {default}]: ").strip()
        return float(s) if s else float(default)
    except Exception:
        return float(default)

# Wave speeds (provide defaults; press Enter to accept)
c1 = _read_float("Wave speed in medium 1 (upper)", 345.0)
c2 = _read_float("Wave speed in medium 2 (lower)", 230.0)

# Parameters
y1 = 1.0  # Height in medium 1
y2 = 1.0  # Height in medium 2  
L = 2.0   # Total horizontal distance

def t_total(xi: float) -> float:
    return time_function_two_media(xi, c1, c2, y1, y2, L)

# Search range, exclude exact endpoints to avoid sqrt degeneracy
x = np.linspace(0.01, L - 0.01, 2000)
if minimize_scalar is not None:
    res = minimize_scalar(t_total, bounds=(1e-6, L - 1e-6), method='bounded', options={"xatol": 1e-12})
    x_min = float(res.x)
    min_time = float(res.fun)
else:
    # Fallback: dense grid search
    times_dense = [t_total(xi) for xi in x]
    idx = int(np.argmin(times_dense))
    x_min = float(x[idx])
    min_time = float(times_dense[idx])
times = [t_total(xi) for xi in x]

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(x, times, 'b-', linewidth=2, label=f'Travel time (c₁={c1}, c₂={c2})')
plt.axvline(x_min, color='r', ls='--', lw=1.2, alpha=0.6)
plt.plot(x_min, min_time, 'ro', markersize=8, label=f'Minimum at x={x_min:.3f}')
plt.xlabel('Position x (m)')
plt.ylabel('Travel time (s)')
plt.title('Travel Time vs Position - Demonstrating Snell\'s Law', fontweight='bold', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend()

# Calculate angles at minimum time point for Snell's law verification
theta = np.arcsin(np.clip(x_min / np.hypot(x_min, y1), -1.0, 1.0))  # angle in medium 1
phi = np.arcsin(np.clip((L - x_min) / np.hypot(L - x_min, y2), -1.0, 1.0))  # angle in medium 2

# Verify Snell's law: sin(theta)/c1 = sin(phi)/c2
ratio1 = np.sin(theta) / c1
ratio2 = np.sin(phi) / c2
difference = float(abs(ratio1 - ratio2))
rel = difference / max(abs(ratio1), abs(ratio2), 1e-12)

print(f"\nSnell's Law Verification:")
print(f"Angle of incidence (θ): {np.degrees(theta):.3f}°")
print(f"Angle of refraction (φ): {np.degrees(phi):.3f}°")
print(f"sin(θ)/c₁ = {ratio1:.8f}")
print(f"sin(φ)/c₂ = {ratio2:.8f}")
print(f"abs diff = {difference:.3e}, rel diff = {rel:.3e}")

# Also show the Snell check on the plot
text = (f"sinθ/c₁ = {ratio1:.6f}\n"
    f"sinφ/c₂ = {ratio2:.6f}\n"
    f"Δ = {difference:.1e} (rel {rel:.1e})")

xytext_x = min(x_min + 0.15, L - 0.1)
xytext_y = min_time + 0.05 * (max(times) - min(times))
plt.text(xytext_x, xytext_y, text, fontsize=10,
    bbox=dict(facecolor='white', alpha=0.7))

plt.tight_layout()
plt.show()
