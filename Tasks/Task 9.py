import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog
from matplotlib.widgets import Slider  # NEW

# ----------------- Config -----------------
MIRROR_RADIUS = 0.5        # spherical convex mirror radius (plot uses right semicircle)
MOVE_STEP = 0.03           # arrow-key step
OBJECT_SCALE = 0.24        # width of object in world units (was 0.18; slightly larger now)
OBJECT_SCALE_MIN = 0.08    # NEW: slider min
OBJECT_SCALE_MAX = 0.50    # NEW: slider max

# Virtual image renderer (inside the mirror)
VIRT_GRID = 360            # output grid size (pixels per side) for the virtual image
SAMPLE_DENS = 1.0          # 1.0 = sample at roughly image pixel rate; lower = faster
SHOW_VIRTUAL = True        # toggle virtual image overlay

# Precompute mirror curve once
THETA = np.linspace(-np.pi/2, np.pi/2, 400)
MIRROR_X = MIRROR_RADIUS * np.cos(THETA)
MIRROR_Y = MIRROR_RADIUS * np.sin(THETA)

# ----------------- Image I/O -----------------
def import_image():
    """Open a file dialog and return an RGBA numpy array (or None)."""
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Select an image file",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff *.tif"),
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg;*.jpeg"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not path:
        return None
    img = Image.open(path).convert("RGBA")
    img.thumbnail((220, 220), Image.Resampling.LANCZOS)  # keep decent resolution
    return np.asarray(img)

# ----------------- Plot helpers -----------------
def setup_plot(ax):
    ax.clear()
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Reflection in a convex mirror")

def draw_mirror(ax):
    """Right semicircle of radius R centered at origin, plus center marker."""
    ax.plot(MIRROR_X, MIRROR_Y, color="royalblue", linewidth=2, zorder=10)
    ax.plot(0, 0, "o", color="crimson", ms=7, zorder=11)  # center C

def draw_object(ax, img, x0, y0):
    """Draw the object image centered at (x0,y0). Returns (y_top, extent)."""
    if img is None:
        ax.text(0.75, 0.0, "No image selected", color="red", ha="center", va="center", fontsize=14)
        return None, None
    h, w = img.shape[0], img.shape[1]
    half_w = OBJECT_SCALE / 2.0
    half_h = OBJECT_SCALE * (h / w) / 2.0
    extent = [x0 - half_w, x0 + half_w, y0 - half_h, y0 + half_h]
    # Matplotlib shows array row 0 at the TOP by default -> make this explicit
    ax.imshow(img, extent=extent, origin='upper', zorder=9, interpolation="bilinear")
    ax.text(x0, y0 + half_h + 0.04, "Object", ha="center", va="bottom", color="black", fontsize=11)
    return extent[3], extent  # y_top, extent

def clip_to_frame(x0, y0, dx, dy, x_min=0.0, x_max=1.5, y_min=-0.5, y_max=0.5):
    """Clip a ray segment starting at (x0,y0) with direction (dx,dy) to axes bounds."""
    ts = []
    if dx > 0: ts.append((x_max - x0) / dx)
    if dx < 0: ts.append((x_min - x0) / dx)
    if dy > 0: ts.append((y_max - y0) / dy)
    if dy < 0: ts.append((y_min - y0) / dy)
    t = min([t for t in ts if t >= 0], default=0.0)
    return x0 + t*dx, y0 + t*dy

# ----------------- Rays (for teaching) -----------------
def draw_rays(ax, obj_x, obj_y_top):
    """
    Draw:
      - center ray (object -> center C)
      - horizontal ray (object top -> mirror)
      - reflected ray using vector reflection at mirror hit point
      - dashed backward extension (virtual origin hint)
    """
    if abs(obj_y_top) >= MIRROR_RADIUS:
        return

    # 1) Center ray (object top -> center)
    ax.plot([obj_x, 0], [obj_y_top, 0], "--", color="orange", lw=1.6, alpha=0.9, zorder=8)

    # 2) Horizontal ray from object top to mirror intersection
    x_m = np.sqrt(MIRROR_RADIUS**2 - obj_y_top**2)  # intersection x at same y
    ax.plot([obj_x, x_m], [obj_y_top, obj_y_top], "-", color="purple", lw=1.6, alpha=0.9, zorder=8)

    # Hit point on the mirror
    ax.plot([x_m], [obj_y_top], "o", color="royalblue", ms=7, zorder=12)

    # 3) Reflect the incoming horizontal ray about the local normal
    v_in = np.array([x_m - obj_x, 0.0], dtype=float)
    v_in /= np.linalg.norm(v_in)
    n = np.array([x_m, obj_y_top], dtype=float); n /= np.linalg.norm(n)  # outward normal
    v_out = v_in - 2.0 * np.dot(v_in, n) * n  # reflection

    # Forward reflected segment
    x_f, y_f = clip_to_frame(x_m, obj_y_top, v_out[0], v_out[1])
    ax.plot([x_m, x_f], [obj_y_top, y_f], "-", color="purple", lw=1.6, alpha=0.9, zorder=8)

    # Backward dashed extension (virtual origin behind mirror)
    x_b, y_b = clip_to_frame(x_m, obj_y_top, -v_out[0], -v_out[1])
    ax.plot([x_m, x_b], [obj_y_top, y_b], "--", color="purple", lw=1.2, alpha=0.8, zorder=7)

# ----------------- Virtual image transform (convex mirror) -----------------
def _convex_virtual_from_object_xy(x, y, R):
    """
    Vectorized mapping using the geometry from the brief (convex mirror):
        α = 1/2 atan(y/x)
        k = x / cos(2α)
        Y = (k sin α) / (k/R − cos α + (x/y) sin α)
        X = x Y / y
    Handles the on-axis case (y≈0) via the mirror equation.
    Returns (X, Y) with NaNs where invalid.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.full_like(x, np.nan)
    Y = np.full_like(y, np.nan)

    # On-axis (y≈0): use mirror equation (paraxial along axis)
    eps = 1e-9
    on_axis = np.abs(y) < eps
    if np.any(on_axis):
        # u is measured from vertex at x = R
        u = x[on_axis] - R
        f = -R / 2.0
        # 1/u + 1/v = 1/f  =>  v = 1 / (1/f - 1/u)
        v = 1.0 / (1.0 / f - 1.0 / u)
        X[on_axis] = R + v
        Y[on_axis] = 0.0

    # Off-axis: use the given formula
    off = ~on_axis
    if np.any(off):
        xo = x[off]; yo = y[off]
        alpha = 0.5 * np.arctan2(yo, xo)
        ca = np.cos(2.0 * alpha)
        sa = np.sin(alpha)
        denom = (xo / np.maximum(ca, eps)) / R - np.cos(alpha) + (xo / yo) * sa
        # avoid division by zero
        denom = np.where(np.abs(denom) < eps, np.nan, denom)
        Y_off = ((xo / np.maximum(ca, eps)) * sa) / denom
        X_off = xo * Y_off / yo
        X[off] = X_off
        Y[off] = Y_off

    # Restrict to inside the mirror disk (virtual space)
    mask = (X >= 0) & (X <= R) & (np.abs(Y) <= R) & (X**2 + Y**2 <= R**2 + 1e-9)
    X[~mask] = np.nan
    Y[~mask] = np.nan
    return X, Y

def _splat_rgba(X, Y, rgba, R, grid_n):
    """
    Bilinear forward 'splat' of samples (X,Y) with colors rgba into a grid in [0,R]x[-R,R].
    Returns (H,W,4) float in [0,1].
    """
    H = grid_n
    W = grid_n
    # Normalized coords to grid index space
    gx = (X / R) * (W - 1)
    gy = ((Y + R) / (2 * R)) * (H - 1)
    # Valid samples
    valid = (~np.isnan(gx)) & (~np.isnan(gy))
    if not np.any(valid):
        return np.zeros((H, W, 4), dtype=float)
    gx = gx[valid]; gy = gy[valid]
    cols = rgba[valid]

    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    wx = gx - x0; wy = gy - y0
    w00 = (1 - wx) * (1 - wy)
    w10 = wx * (1 - wy)
    w01 = (1 - wx) * wy
    w11 = wx * wy

    acc = np.zeros((H, W, 4), dtype=float)
    wacc = np.zeros((H, W), dtype=float)

    np.add.at(acc, (y0, x0), cols * w00[:, None])
    np.add.at(acc, (y0, x1), cols * w10[:, None])
    np.add.at(acc, (y1, x0), cols * w01[:, None])
    np.add.at(acc, (y1, x1), cols * w11[:, None])

    np.add.at(wacc, (y0, x0), w00)
    np.add.at(wacc, (y0, x1), w10)
    np.add.at(wacc, (y1, x0), w01)
    np.add.at(wacc, (y1, x1), w11)

    wacc = np.maximum(wacc, 1e-8)
    out = acc / wacc[..., None]
    out = np.clip(out, 0, 1)
    return out

def render_virtual_image(ax, img_rgba, extent, R, grid_n=VIRT_GRID, sample_dens=SAMPLE_DENS):
    """
    Forward-map the object rectangle into virtual-image coordinates (inside mirror)
    and rasterize to an RGBA image drawn with imshow.
    """
    if img_rgba is None or not SHOW_VIRTUAL:
        return

    # Prepare a sampling grid over the object extent (downsampled for speed)
    x0, x1, y0, y1 = extent[0], extent[1], extent[2], extent[3]
    h, w = img_rgba.shape[:2]
    # choose sample grid proportional to object pixels and SAMPLE_DENS
    sx = max(8, int(w * sample_dens))
    sy = max(8, int(h * sample_dens))
    xs = np.linspace(x0, x1, sx)
    ys = np.linspace(y0, y1, sy)
    XX, YY = np.meshgrid(xs, ys)
    # sample colors from the object image
    u = ((XX - x0) / (x1 - x0) * (w - 1)).round().astype(int)
    # IMPORTANT: flip vertically because image row 0 is at the TOP
    v = ((y1 - YY) / (y1 - y0) * (h - 1)).round().astype(int)
    rgba = img_rgba[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)] / 255.0

    # Map to virtual coordinates
    Xv, Yv = _convex_virtual_from_object_xy(XX, YY, R)

    # Rasterize inside the mirror
    virt = _splat_rgba(Xv.ravel(), Yv.ravel(), rgba.reshape(-1, 4), R, grid_n)
    ax.imshow(virt, extent=[0, R, -R, R], origin="lower", zorder=6, interpolation="bilinear")

# ----------------- Scene -----------------
def draw_scene(ax, img, obj_pos):
    setup_plot(ax)
    draw_mirror(ax)
    y_top, extent = draw_object(ax, img, obj_pos[0], obj_pos[1])
    if y_top is not None:
        draw_rays(ax, obj_pos[0], y_top)
        render_virtual_image(ax, img, extent, MIRROR_RADIUS)
    ax.figure.canvas.draw_idle()

# ----------------- Main -----------------
fig, ax = plt.subplots(figsize=(8, 5))
# Make room at the bottom for the slider
plt.subplots_adjust(bottom=0.22)  # NEW

object_img = import_image()
if object_img is None:
    print("No image selected. Close the window to exit.")
obj_x, obj_y = 0.85, 0.0

def on_key(event):
    global obj_x, obj_y
    if object_img is None:
        return
    if event.key == "left" and obj_x - MOVE_STEP > 0.05:
        obj_x -= MOVE_STEP
    elif event.key == "right" and obj_x + MOVE_STEP < 1.45:
        obj_x += MOVE_STEP
    elif event.key == "up" and obj_y + MOVE_STEP < 0.45:
        obj_y += MOVE_STEP
    elif event.key == "down" and obj_y - MOVE_STEP > -0.45:
        obj_y -= MOVE_STEP
    else:
        return
    draw_scene(ax, object_img, (obj_x, obj_y))

# NEW: Slider to control object size (OBJECT_SCALE)
ax_size = plt.axes([0.15, 0.08, 0.7, 0.05])  # [left, bottom, width, height]
size_slider = Slider(
    ax=ax_size,
    label="Object width (world units)",
    valmin=OBJECT_SCALE_MIN,
    valmax=OBJECT_SCALE_MAX,
    valinit=OBJECT_SCALE,
    valstep=0.005,
)

def on_size_change(val):
    global OBJECT_SCALE
    OBJECT_SCALE = float(val)
    draw_scene(ax, object_img, (obj_x, obj_y))

size_slider.on_changed(on_size_change)  # NEW

draw_scene(ax, object_img, (obj_x, obj_y))
fig.canvas.mpl_connect("key_press_event", on_key)
plt.show()
