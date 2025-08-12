import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Data: [u(cm), v(cm), 1/u (1/cm), 1/v (1/cm)]
data = np.array([
    [20, 65.5, 0.05, 0.015],
    [25, 40, 0.04, 0.025],
    [30, 31, 0.033, 0.032],
    [35, 27, 0.029, 0.037],
    [40, 25, 0.025, 0.04],
    [45, 23.1, 0.022, 0.043],
    [50, 21.5, 0.02, 0.047],
    [55, 20.5, 0.018, 0.049],
])

u = data[:, 0]
v = data[:, 1]
inv_u = data[:, 2]
inv_v = data[:, 3]

# Assume reading uncertainty ≈ ±0.5 cm for u and v -> propagate to 1/u and 1/v
du = np.full_like(u, 0.5)
dv = np.full_like(v, 0.5)
d_inv_u = du / (u**2)
d_inv_v = dv / (v**2)

# Weighted linear regression y = a x + b using 1/σ^2 weights (σ for y)
w = 1.0 / (d_inv_v**2)
X = np.vstack([inv_u, np.ones_like(inv_u)]).T
WX = X * w[:, None]
beta = np.linalg.lstsq(WX.T @ X, WX.T @ inv_v, rcond=None)[0]
slope, intercept = beta[0], beta[1]
fit = slope * inv_u + intercept

# Covariance estimate for parameters
res = inv_v - fit
chi2 = np.sum((res / d_inv_v)**2)
dof = len(inv_u) - 2
sigma2 = chi2 / dof
cov = sigma2 * np.linalg.inv(WX.T @ X)
dslope, dintercept = np.sqrt(np.diag(cov))

# Focal length from intercept (1/v = -1/u + 1/f -> intercept = 1/f if slope ≈ -1)
f_cm = 1.0 / intercept
df_cm = dintercept / (intercept**2)

fig = plt.figure(figsize=(8.2, 7.2))
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.35)
ax = fig.add_subplot(gs[0])
ax_res = fig.add_subplot(gs[1], sharex=ax)

# Main fit plot with error bars
ax.errorbar(inv_u, inv_v, yerr=d_inv_v, xerr=d_inv_u, fmt='o', color='#1f77b4', ecolor='#7fb3d5', capsize=3, label='Data ±σ')
ax.plot(inv_u, fit, color='#e74c3c', lw=2, label='Weighted fit')
ax.set_xlabel('1/u (1/cm)')
ax.set_ylabel('1/v (1/cm)')
ax.set_title('Thin lens: 1/v vs 1/u (weighted fit)')
ax.grid(True, alpha=0.3)
ax.legend(loc='best')

text = (f"Slope a = {slope:.3f} ± {dslope:.3f}\n"
    f"Intercept b = {intercept:.4f} ± {dintercept:.4f} (1/cm)\n"
    f"Estimated f = 1/b = {f_cm:.2f} ± {df_cm:.2f} cm\n"
    f"χ²/dof = {chi2:.2f}/{dof} = {chi2/dof:.2f}")
ax.text(0.02, 0.98, text, transform=ax.transAxes, ha='left', va='top', fontsize=10,
    bbox=dict(facecolor='white', alpha=0.8))

# Residuals plot
ax_res.axhline(0.0, color='k', lw=1)
ax_res.errorbar(inv_u, res, yerr=d_inv_v, fmt='o', color='#34495e', ecolor='#95a5a6', capsize=3)
ax_res.set_xlabel('1/u (1/cm)')
ax_res.set_ylabel('residual')
ax_res.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
