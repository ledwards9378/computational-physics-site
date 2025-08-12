import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# Debug controls
DEBUG = True
_LAST_DEBUG = {}  # populated by make_anamorphic_image()

# Circle (mirror top image) parameters
RADIUS = 1.0
CENTER_X = 0.0
CENTER_Y = 0.0

# Fan/sector controls for the printed anamorph
ARC_DEG = 160
RADIUS_FACTOR = 3.0
# Place the fan below the circle (like the example). Set to False for above.
FAN_BELOW = True
# Auto-zoom axes to content bounds (circle + anamorph)
AUTO_ZOOM = True
# Use inverse mapping with bilinear sampling for smoother output
USE_INVERSE = True

def import_image():
    """Open a file dialog and load an image as RGBA numpy array."""
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select an image file",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff *.tif"),
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    if not file_path:
        # Try to fall back to a bundled sample if available
        try:
            fallback = Image.open("your_image.jpg.jpg").convert('RGBA')
            if DEBUG: print("[DEBUG] No file selected. Using bundled sample 'your_image.jpg.jpg'.")
            return np.array(fallback)
        except Exception:
            if DEBUG: print("[DEBUG] No file selected and no bundled sample found.")
            return None
    try:
        img = Image.open(file_path).convert('RGBA')
        if DEBUG: print(f"[DEBUG] Loaded image: {file_path}, size={img.size}")
        return np.array(img)
    except Exception as e:
        print(f"[DEBUG] Failed to load image: {e}")
        return None

def compute_image_extent(img_array, radius):
    """
    Compute the extent [left, right, bottom, top] to fit the image
    entirely inside the circle (inscribed square strategy).
    """
    if img_array is None or radius <= 0:
        if DEBUG: print("[DEBUG] compute_image_extent: no image or radius <= 0")
        return None

    h, w = img_array.shape[:2]
    aspect = w / max(1, h)

    # Max square that fits inside the circle (side = diameter / sqrt(2))
    max_side = (2 * radius) / np.sqrt(2) * 0.95  # 95% margin
    if max_side <= 0:
        if DEBUG: print("[DEBUG] compute_image_extent: max_side <= 0")
        return None

    if aspect >= 1.0:
        img_w = max_side
        img_h = max_side / aspect
    else:
        img_h = max_side
        img_w = max_side * aspect

    extent = [
        CENTER_X - img_w / 2.0,
        CENTER_X + img_w / 2.0,
        CENTER_Y - img_h / 2.0,
        CENTER_Y + img_h / 2.0,
    ]
    if DEBUG:
        print(f"[DEBUG] extent for circle R={radius}: {extent} (w={img_w:.3f}, h={img_h:.3f})")
    return extent

# Geometric test mapping (kept for reference, not used)
def transform_coordinates_vectorized(X, Y, R):
    eps = 1e-12
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    R = float(R)

    with np.errstate(divide='ignore', invalid='ignore'):
        alpha = 0.5 * np.arctan2(Y, X)
        cos2a = np.cos(2.0 * alpha)
        k = X / cos2a

        sina = np.sin(alpha)
        cosa = np.cos(alpha)

        denom = (k / R) - cosa + (X / Y) * sina
        y = (k * sina) / denom
        x = X * (y / Y)

    valid = np.isfinite(x) & np.isfinite(y) & (np.abs(denom) > eps) & (np.abs(cos2a) > eps)
    x[~valid] = np.nan
    y[~valid] = np.nan
    return x, y, valid

# --- Mapping under test ---
def transform_virtual_to_plane(X, Y, R):
    """
    Attempted cylindrical mapping (orthographic eye along +y).
    Returns x_map, y_map, valid mask.
    """
    R = float(R)
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)

    with np.errstate(invalid='ignore'):
        yM = np.sqrt(np.maximum(0.0, R*R - X*X))

    valid = np.isfinite(yM) & (np.abs(X) <= R) & (Y <= yM)

    R2 = R * R
    s2 = (2.0 * X * yM) / R2
    c2 = (2.0 * X * X - R2) / R2

    # March from the mirror along the reflected ray towards the plane.
    # Physically correct signs: P = M - t * d, with d = (-s2, c2)
    t = (yM - Y)
    x_map = X + t * (s2)
    y_map = yM - t * (c2)

    # Optional orientation tweak: flip vertically so the fan sits below the circle
    if FAN_BELOW:
        y_map = -y_map

    x_map = np.where(valid, x_map, np.nan)
    y_map = np.where(valid, y_map, np.nan)
    return x_map, y_map, valid

def make_anamorphic_image(obj_rgba, extent, radius, oversample=1.6,
                          arc_deg=ARC_DEG, radius_factor=RADIUS_FACTOR,
                          method: str = None, max_size: int = 2200):
    """
    Create the printed anamorphic image for a cylindrical mirror.
    method: 'forward' (splat) or 'inverse' (bilinear). If None, picks based on USE_INVERSE.
    max_size: soft cap for longer dimension of the output image.

    Also fills _LAST_DEBUG with progress info and a sparse point cloud to plot (forward path).
    """
    if method is None:
        method = 'inverse' if USE_INVERSE else 'forward'
    _LAST_DEBUG.clear()

    if obj_rgba is None:
        if DEBUG: print("[DEBUG] make_anamorphic_image: obj_rgba is None")
        return None, None
    if radius <= 0 or extent is None:
        if DEBUG: print(f"[DEBUG] make_anamorphic_image: radius={radius} extent={extent}")
        return None, None

    h, w = obj_rgba.shape[:2]
    Xv = np.linspace(extent[0], extent[1], int(max(4, w * oversample)), dtype=np.float64)
    Yv = np.linspace(extent[2], extent[3], int(max(4, h * oversample)), dtype=np.float64)
    XX, YY = np.meshgrid(Xv, Yv)

    # Fetch colors (nearest)
    sx = (XX - extent[0]) / max(1e-12, (extent[1] - extent[0])) * (w - 1)
    sy = (YY - extent[2]) / max(1e-12, (extent[3] - extent[2])) * (h - 1)
    sx_i = np.clip(np.rint(sx).astype(int), 0, w - 1)
    sy_i = np.clip(np.rint(sy).astype(int), 0, h - 1)
    src_rgba = obj_rgba[sy_i, sx_i]

    # Mirror mapping
    x_map, y_map, valid = transform_virtual_to_plane(XX, YY, radius)
    valid_count = int(np.count_nonzero(valid))
    if DEBUG:
        print(f"[DEBUG] grid={XX.shape}, valid(before crop)={valid_count}")

    if valid_count == 0:
        _LAST_DEBUG.update({'pts_x': np.array([]), 'pts_y': np.array([]), 'why': 'no valid mapping'})
        return None, None

    # Optional sector + radius cropping (adaptive center)
    phi = np.arctan2(y_map, x_map)
    m = np.isfinite(phi) & np.isfinite(x_map) & np.isfinite(y_map) & valid
    if np.any(m):
        sin_mean = np.nanmean(np.sin(phi[m]))
        cos_mean = np.nanmean(np.cos(phi[m]))
        phi0 = np.arctan2(sin_mean, cos_mean)
    else:
        phi0 = -0.5 * np.pi
    dphi = (phi - phi0 + np.pi) % (2*np.pi) - np.pi
    if arc_deg is not None:
        half = np.deg2rad(np.clip(float(arc_deg), 0.0, 180.0)) / 2.0
        valid_tmp = valid & (np.abs(dphi) <= half)
        if np.count_nonzero(valid_tmp) > 0:
            valid = valid_tmp

    r = np.hypot(x_map, y_map)
    if radius_factor is not None:
        valid &= (r <= radius * float(radius_factor))

    valid_count2 = int(np.count_nonzero(valid))
    if DEBUG:
        print(f"[DEBUG] valid(after crop)={valid_count2}")

    if valid_count2 == 0:
        idx = np.flatnonzero(np.isfinite(x_map) & np.isfinite(y_map))
        if idx.size:
            pick = idx[::max(1, idx.size // 5000)]
            _LAST_DEBUG.update({'pts_x': x_map.flat[pick], 'pts_y': y_map.flat[pick],
                                'why': 'cropping removed all'})
        else:
            _LAST_DEBUG.update({'pts_x': np.array([]), 'pts_y': np.array([]),
                                'why': 'mapping produced NaNs'})
        return None, None

    # Bounding box of the valid region
    xmin = float(np.nanmin(x_map[valid])); xmax = float(np.nanmax(x_map[valid]))
    ymin = float(np.nanmin(y_map[valid])); ymax = float(np.nanmax(y_map[valid]))
    if DEBUG:
        print(f"[DEBUG] bbox: x[{xmin:.3f},{xmax:.3f}] y[{ymin:.3f},{ymax:.3f}]")

    if not np.isfinite([xmin, xmax, ymin, ymax]).all() or xmax <= xmin or ymax <= ymin:
        if DEBUG: print("[DEBUG] invalid bbox -> abort")
        return None, None

    # Output resolution (cap to max_size, preserve aspect)
    scale_x = (xmax - xmin) / max(1e-12, (extent[1] - extent[0]))
    scale_y = (ymax - ymin) / max(1e-12, (extent[3] - extent[2]))
    out_w = int(np.clip(scale_x * w, 1, 12000))
    out_h = int(np.clip(scale_y * h, 1, 12000))
    if max(out_w, out_h) > max_size:
        s = max_size / max(out_w, out_h)
        out_w = max(1, int(round(out_w * s)))
        out_h = max(1, int(round(out_h * s)))
    if DEBUG:
        print(f"[DEBUG] output size (target): {out_w}x{out_h}")

    if method == 'forward':
        # Rasterize (forward splat)
        px = np.rint((x_map - xmin) / (xmax - xmin) * (out_w - 1)).astype(int)
        py = np.rint((ymax - y_map) / (ymax - ymin) * (out_h - 1)).astype(int)

        out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        vmask = valid & (px >= 0) & (px < out_w) & (py >= 0) & (py < out_h)
        filled = int(np.count_nonzero(vmask))
        if DEBUG:
            print(f"[DEBUG] splat pixels written: {filled}")

        if filled == 0:
            idx = np.flatnonzero(valid)
            pick = idx[::max(1, idx.size // 5000)]
            _LAST_DEBUG.update({'pts_x': x_map.flat[pick], 'pts_y': y_map.flat[pick],
                                'why': 'no pixels survived raster bounds'})
            return None, [xmin, xmax, ymin, ymax]

        out[py[vmask], px[vmask]] = src_rgba[vmask]

        idx = np.flatnonzero(valid)
        pick = idx[::max(1, idx.size // 5000)]
        _LAST_DEBUG.update({'pts_x': x_map.flat[pick], 'pts_y': y_map.flat[pick], 'why': 'ok'})
        return out, [xmin, xmax, ymin, ymax]

    # --- Inverse mapping with bilinear sampling ---
    def newton_inverse_row(x_row, y_row, iters=5):
        if FAN_BELOW:
            y_nf = -y_row
        else:
            y_nf = y_row
        eps = 1e-9
        theta = np.clip(np.arctan2(x_row, np.maximum(y_nf, eps)), -np.pi/2 + 1e-3, np.pi/2 - 1e-3)
        sin_t = np.sin(theta); cos_t = np.cos(theta)
        sin2 = np.sin(2.0 * theta); cos2 = np.cos(2.0 * theta)
        dx0 = x_row - (radius * sin_t)
        dy0 = y_nf - (radius * cos_t)
        t = np.maximum(0.0, dx0 * sin2 + dy0 * cos2)

        for _ in range(iters):
            sin_t = np.sin(theta); cos_t = np.cos(theta)
            sin2 = np.sin(2.0 * theta); cos2 = np.cos(2.0 * theta)
            F1 = radius * sin_t + t * sin2 - x_row
            F2 = radius * cos_t + t * cos2 - y_nf
            a = radius * cos_t + 2.0 * t * cos2
            b = sin2
            c = -radius * sin_t - 2.0 * t * sin2
            d = cos2
            det = a * d - b * c
            good = np.abs(det) > 1e-10
            d_theta = np.zeros_like(theta)
            d_t = np.zeros_like(t)
            d_theta[good] = (-d[good] * F1[good] + b[good] * F2[good]) / det[good]
            d_t[good] = (c[good] * F1[good] - a[good] * F2[good]) / det[good]
            theta = np.clip(theta + d_theta, -np.pi/2 + 1e-4, np.pi/2 - 1e-4)
            t = np.maximum(0.0, t + d_t)

        Xv = radius * np.sin(theta)
        yM = radius * np.cos(theta)
        Yv = yM - t
        res = np.hypot(F1, F2)
        ok = np.isfinite(Xv) & np.isfinite(Yv) & (np.abs(Xv) <= radius + 1e-6) & (Yv <= yM + 1e-6)
        ok &= res < 1e-3 * (1.0 + np.hypot(x_row, y_nf))
        return Xv, Yv, ok

    # Build output grid
    xs = np.linspace(xmin, xmax, out_w, dtype=np.float64)
    ys = np.linspace(ymax, ymin, out_h, dtype=np.float64)
    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)

    xs_grid, ys_grid = np.meshgrid(xs, ys)
    phi0 = (-0.5 * np.pi) if FAN_BELOW else (0.5 * np.pi)
    phi = np.arctan2(ys_grid, xs_grid)
    dphi = (phi - phi0 + np.pi) % (2*np.pi) - np.pi
    sector_mask = np.ones_like(phi, dtype=bool)
    if arc_deg is not None:
        half = np.deg2rad(np.clip(float(arc_deg), 0.0, 180.0)) / 2.0
        sector_mask &= (np.abs(dphi) <= half)
    rmask = np.hypot(xs_grid, ys_grid) <= radius * float(radius_factor)
    solve_mask = sector_mask & rmask

    # Bilinear sampler helper
    def bilinear_sample(Xv, Yv):
        nonlocal obj_rgba, extent, w, h
        sx = (Xv - extent[0]) / max(1e-12, (extent[1] - extent[0])) * (w - 1)
        sy = (Yv - extent[2]) / max(1e-12, (extent[3] - extent[2])) * (h - 1)
        i0 = np.floor(sx).astype(int); j0 = np.floor(sy).astype(int)
        i1 = np.clip(i0 + 1, 0, w - 1); j1 = np.clip(j0 + 1, 0, h - 1)
        i0 = np.clip(i0, 0, w - 1); j0 = np.clip(j0, 0, h - 1)
        fx = sx - i0; fy = sy - j0
        c00 = obj_rgba[j0, i0].astype(np.float64)
        c10 = obj_rgba[j0, i1].astype(np.float64)
        c01 = obj_rgba[j1, i0].astype(np.float64)
        c11 = obj_rgba[j1, i1].astype(np.float64)
        w00 = (1 - fx) * (1 - fy)
        w10 = fx * (1 - fy)
        w01 = (1 - fx) * fy
        w11 = fx * fy
        outc = (c00 * w00[..., None] + c10 * w10[..., None] +
                c01 * w01[..., None] + c11 * w11[..., None])
        return np.clip(outc, 0, 255).astype(np.uint8)

    # Solve row by row to reduce memory
    for yi in range(out_h):
        mask_row = solve_mask[yi]
        if not np.any(mask_row):
            continue
        x_row = xs[mask_row]
        y_row = np.full_like(x_row, ys[yi])
        Xv, Yv, ok = newton_inverse_row(x_row, y_row, iters=5)
        ok &= (Xv >= extent[0]) & (Xv <= extent[1]) & (Yv >= extent[2]) & (Yv <= extent[3])
        if not np.any(ok):
            continue
        colors = bilinear_sample(Xv, Yv)
        out_row = np.zeros((mask_row.sum(), 4), dtype=np.uint8)
        out_row[ok] = colors[ok]
        out[yi, mask_row] = out_row

    return out, [xmin, xmax, ymin, ymax]

def draw_axes(ax, xr=(-5, 5), yr=(-7, 3)):
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.axhline(0, color='k', linewidth=1)
    ax.axvline(0, color='k', linewidth=1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Cylindrical Mirror Anamorphosis • R = {RADIUS}')

def draw_scene():
    """Draw the circle, image inside it, and the (debuggable) anamorphic image."""
    fig, ax = plt.subplots(figsize=(9, 7))
    draw_axes(ax)

    circle = plt.Circle((CENTER_X, CENTER_Y), RADIUS, fill=False, color='blue', linewidth=2, zorder=3)
    ax.add_patch(circle)

    img_array = import_image()

    extent = compute_image_extent(img_array, RADIUS)
    if img_array is not None and extent is not None and RADIUS > 0:
        ax.imshow(img_array, extent=extent, alpha=0.95, zorder=4, interpolation='nearest')
    else:
        if DEBUG: print("[DEBUG] Skipping inner image (no image or radius <= 0).")

    ana_img = None
    ana_extent = None
    if img_array is not None and extent is not None and RADIUS > 0:
        ana_img, ana_extent = make_anamorphic_image(
            img_array, extent, RADIUS, oversample=1.6, arc_deg=ARC_DEG, radius_factor=RADIUS_FACTOR,
            method='inverse' if USE_INVERSE else 'forward'
        )
        if ana_img is not None and ana_extent is not None:
            # Draw anamorph first so optional debug points don't cover it completely
            ax.imshow(ana_img, extent=ana_extent, alpha=1.0, zorder=2, interpolation='nearest')
        else:
            if DEBUG: print("[DEBUG] No anamorphic raster produced.")

    # Auto-zoom to content (circle + anamorphic image) with a small margin
    if AUTO_ZOOM:
        xmin = CENTER_X - RADIUS
        xmax = CENTER_X + RADIUS
        ymin = CENTER_Y - RADIUS
        ymax = CENTER_Y + RADIUS
        if ana_img is not None and ana_extent is not None:
            xmin = min(xmin, float(ana_extent[0])); xmax = max(xmax, float(ana_extent[1]))
            ymin = min(ymin, float(ana_extent[2])); ymax = max(ymax, float(ana_extent[3]))
        # Add 8% margin of the larger span
        span_x = max(1e-6, xmax - xmin)
        span_y = max(1e-6, ymax - ymin)
        pad = 0.08 * max(span_x, span_y)
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)

    # Overlay sparse points only if we didn't render a raster (to avoid hiding it)
    if (ana_img is None or ana_extent is None):
        if _LAST_DEBUG.get('pts_x') is not None and _LAST_DEBUG.get('pts_x').size:
            ax.scatter(_LAST_DEBUG['pts_x'], _LAST_DEBUG['pts_y'],
                       s=2, c='red', alpha=0.6, zorder=5, label='mapped pts')
            ax.legend(loc='upper left')
            if DEBUG: print(f"[DEBUG] Plotted {_LAST_DEBUG['pts_x'].size} debug points ({_LAST_DEBUG.get('why')}).")
        else:
            if DEBUG: print("[DEBUG] No debug points to plot.")

    plt.show()

if __name__ == "__main__":
    draw_scene()