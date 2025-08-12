import numpy as np
import matplotlib.pyplot as plt
try:
    from scipy.optimize import minimize_scalar
except Exception:
    minimize_scalar = None

# Geometry (single medium; n only scales time and cancels for the minimizer)
L = 10.0  # m
y = 3.0   # m


def optical_length(x):
    """Path length in a uniform medium (∝ time)."""
    return np.hypot(x, y) + np.hypot(L - x, y)


if minimize_scalar is not None:
    # High-precision minimization (Brent)
    res = minimize_scalar(optical_length, bounds=(0.0, L), method='bounded', options={'xatol': 1e-12})
    x_min = float(res.x)
    L_min = float(res.fun)
else:
    # Fallback: dense grid search
    xs = np.linspace(0.0, L, 5001)
    vals = optical_length(xs)
    i = int(np.argmin(vals))
    x_min = float(xs[i])
    L_min = float(vals[i])

# Discrete curve for plot
x_values = np.linspace(0, L, 1200)
t_values = optical_length(x_values)  # proportional to time

plt.figure(figsize=(10, 6))
plt.plot(x_values, t_values, 'b-', linewidth=2)
plt.xlabel('x (m)')
plt.ylabel('Optical path length (arbitrary units)')
plt.title('Fermat principle: reflection off a flat mirror (uniform medium)')
plt.grid(True, alpha=0.3)

plt.plot(x_min, optical_length(x_min), 'ro', ms=8, label=f'min at x={x_min:.5f} m')
plt.axvline(L/2, color='gray', ls='--', lw=1.4, label=f'symmetry x=L/2={L/2:.2f} m')
plt.legend()

"""Angle verification via dot products with the surface normal (±x̂)."""
# Vectors from strike point S=(x*,0) towards A and B
v1 = np.array([x_min, -y])  # from A(y>0) to S(x,0)
v2 = np.array([-(L - x_min), -y])  # from B to S (incoming from right reflects to left)
nhat = np.array([1.0, 0.0])  # surface normal (horizontal) for vertical mirror

def angle_to_normal(v):
    v = v / (np.linalg.norm(v) + 1e-15)
    # angle between v and ±nhat -> use abs of dot
    c = abs(np.clip(np.dot(v, nhat), -1.0, 1.0))
    return np.degrees(np.arccos(c))

theta1 = angle_to_normal(v1)
theta2 = angle_to_normal(v2)

annot = (f"x* = {x_min:.6f} m\n"
         f"L* = {L_min:.6f} (arb)\n"
         f"θ_inc = {theta1:.4f}°, θ_ref = {theta2:.4f}°\n"
         f"|Δθ| = {abs(theta1 - theta2):.2e}°")
plt.text(0.02, 0.98, annot, transform=plt.gca().transAxes, va='top', ha='left',
         bbox=dict(facecolor='white', alpha=0.85))

plt.tight_layout()
plt.show()

print("Fermat reflection (uniform medium):")
print(f"  L = {L} m, y = {y} m")
print(f"  Minimizer x* = {x_min:.8f} m, optical length = {L_min:.8f} (arb)")
print(f"  Angle check: θ_inc = {theta1:.6f}°, θ_ref = {theta2:.6f}°, Δθ = {abs(theta1-theta2):.3e}°")
