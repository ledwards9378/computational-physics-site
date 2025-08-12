import numpy as np
import matplotlib.pyplot as plt


def n_water_empirical(freq_thz):
	"""
	Empirical water dispersion used in the competition brief:
	  (n^2 - 1)^(-2) = 1.731 - 0.261 * (f / 1e15)^2, f in Hz.
	Returns n for vectorized freq_thz (THz). Invalid domain -> NaN.
	"""
	f_hz = np.asarray(freq_thz, dtype=float) * 1e12
	rhs = 1.731 - 0.261 * (f_hz / 1e15) ** 2
	out = np.full_like(rhs, np.nan, dtype=float)
	m = rhs > 0
	out[m] = np.sqrt((rhs[m] ** -0.5) + 1.0)
	return out


def wavelength_nm_from_thz(freq_thz):
	# λ (nm) = c/f, with c ≈ 299792.458 nm·THz
	return 299_792.458 / np.asarray(freq_thz, dtype=float)


def wavelength_to_rgb_nm(w):
	# Minimal wavelength→RGB (same scheme as other tasks)
	w = float(w)
	if w < 380 or w > 780:
		return (0.5, 0.5, 0.5)
	if 380 <= w < 440:
		r, g, b = -(w - 440) / 60, 0.0, 1.0
	elif 440 <= w < 490:
		r, g, b = 0.0, (w - 440) / 50, 1.0
	elif 490 <= w < 510:
		r, g, b = 0.0, 1.0, -(w - 510) / 20
	elif 510 <= w < 580:
		r, g, b = (w - 510) / 70, 1.0, 0.0
	elif 580 <= w < 645:
		r, g, b = 1.0, -(w - 645) / 65, 0.0
	else:
		r, g, b = 1.0, 0.0, 0.0
	return (max(0, min(1, r)), max(0, min(1, g)), max(0, min(1, b)))


def main():
	# Frequency sweep and mask to nominal visible band via λ
	f_thz = np.linspace(400.0, 800.0, 600)
	n = n_water_empirical(f_thz)
	lam_nm = wavelength_nm_from_thz(f_thz)
	visible = (lam_nm >= 405.0) & (lam_nm <= 790.0) & np.isfinite(n)

	# Colors by λ
	colors = [wavelength_to_rgb_nm(l) for l in lam_nm]

	fig, ax = plt.subplots(figsize=(9, 5.5))
	ax.grid(True, alpha=0.3)
	ax.set_xlabel("Frequency f (THz)")
	ax.set_ylabel("Refractive index n (water, 20°C assumed)")
	ax.set_title("Water refractive index vs frequency (empirical model)")

	# Plot colored scatter in visible, muted outside
	ax.scatter(f_thz[~visible], n[~visible], s=10, c="#bbbbbb", alpha=0.4, label="out of visible")
	ax.scatter(f_thz[visible], n[visible], s=18, c=[colors[i] for i in np.where(visible)[0]], label="visible 405–790 nm")

	# Twin x-axis for wavelength
	ax2 = ax.twiny()
	ax2.set_xlim(ax.get_xlim())
	# Choose tick positions corresponding to round wavelengths
	wl_ticks = np.array([780, 700, 650, 600, 550, 500, 450, 405])
	f_ticks = 299_792.458 / wl_ticks
	ax2.set_xticks(f_ticks)
	ax2.set_xticklabels([f"{w:.0f} nm" for w in wl_ticks])
	ax2.set_xlabel("Wavelength λ (nm)")

	# Console checks at classic wavelengths
	for lam in [405, 486.1, 589, 650, 790]:
		f = 299_792.458 / lam
		print(f"λ={lam:6.1f} nm  f={f:7.2f} THz -> n≈{n_water_empirical(f):.6f}")

	fig.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()
