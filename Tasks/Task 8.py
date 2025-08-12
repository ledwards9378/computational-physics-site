# Concave spherical mirror — physically correct real-image mapping
# - Exact two-ray construction: horizontal ray -> mirror -> reflect, and the center ray through (0,0)
# - Interactive (arrow keys move object)
# - Colour-safe rasterizer: linear RGB + premultiplied alpha, opaque output
# - Optional landmarks overlay to prove the inversion (T,B,L,R)
#
# IMPORTANT: The mapping is unchanged from your working version.
#            Only the y-grid creation in map_object_to_image_points is flipped (top->bottom)
#            so image rows pair with the correct physical y.

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# ----------------------------- Parameters -----------------------------
R = 1.0                     # mirror radius
AX_PAD = 0.15               # axis padding in units of R
OBJ_MAX_PX = 180            # resize longest side of object (speed)
MOVE_STEP = 0.05            # arrow key step in world units
OUT_W_TARGET = 420          # width of rendered real-image canvas (px)

# Debug toggles
NEAREST_SPLAT_DEBUG = False     # True -> nearest-neighbour splat (no blending)
DEBUG_LANDMARKS = False          # True -> draw T,B,L,R markers to show inversion

# ---------------------------- Utilities -------------------------------
def load_rgba_image_via_dialog():
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Select an image file",
        filetypes=[("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff *.tif")]
    )
    if not path: return None
    im = Image.open(path).convert('RGBA')
    w, h = im.size
    if max(w, h) > OBJ_MAX_PX:
        if w >= h:
            new_w = OBJ_MAX_PX
            new_h = max(1, int(round(h * (OBJ_MAX_PX / w))))
        else:
            new_h = OBJ_MAX_PX
            new_w = max(1, int(round(w * (OBJ_MAX_PX / h))))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.array(im)

def draw_mirror(ax):
    th = np.linspace(np.pi/2, 3*np.pi/2, 400)
    xs = R * np.cos(th); ys = R * np.sin(th)
    ax.plot(xs, ys, color='royalblue', lw=2.0)
    ax.plot(0, 0, 'ro', ms=7)  # center (0,0) only (no focus dot)

def set_axes(ax):
    lim = 1.0 + AX_PAD
    ax.set_xlim(-lim*R, lim*R)
    ax.set_ylim(-lim*R, lim*R)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Concave spherical mirror — real image from exact geometry')

def principal_rays_overlay(ax, Px, Py):
    # Horizontal ray to mirror point S; reflect via v_out = v_in - 2(v_in·n̂)n̂
    if abs(Py) < R:
        Sx = -np.sqrt(max(0.0, R*R - Py*Py))
        ax.plot([Px, Sx], [Py, Py], 'r-', lw=1.8, alpha=0.85)  # incident horizontal
        nx, ny = Sx / R, Py / R
        vin = np.array([-1.0, 0.0])
        dot = vin[0]*nx + vin[1]*ny
        vout = vin - 2.0*dot*np.array([nx, ny])
        L = 1.4 * R
        ax.plot([Sx, Sx + L*vout[0]], [Py, Py + L*vout[1]], 'r--', lw=1.5, alpha=0.85)
    # Center ray
    if abs(Px) > 1e-9:
        s = Py / Px
        x_line = np.linspace(-1.2*R, 1.2*R, 2)
        ax.plot(x_line, s*x_line, 'g--', lw=1.5, alpha=0.85)

# ---------------------- Mapping (unchanged geometry) -------------------
def map_object_to_image_points(obj_rgba, x_left, x_right, y_bottom, y_top):
    """
    Vectorized mapping from object pixel centers (x,y) to real-image points (X,Y).
    Exact two-ray construction:
      S = (-sqrt(R^2 - y^2), y), normal n̂ = S/R, reflect horizontal incident,
      slope m = v_out_y / v_out_x; center ray slope s = y/x.
      Intersection: X = (m*Sx - y)/(m - s), Y = s*X.

    Note on row-to-world y pairing:
      The numpy image array has row 0 at the TOP of the image.
      To keep pixel rows aligned with physical y, build y-grid from TOP -> BOTTOM
      so row 0 corresponds to y_top.
    """
    h, w = obj_rgba.shape[:2]
    xs = np.linspace(x_left, x_right, w, dtype=np.float64)
    ys = np.linspace(y_top, y_bottom, h, dtype=np.float64)  # FIX: top -> bottom
    XX, YY = np.meshgrid(xs, ys)  # shape (h, w)

    COLORS = obj_rgba.reshape(h*w, 4)

    eps = 1e-9
    valid = (np.abs(YY) < R - 1e-9) & (np.abs(XX) > eps)

    Sx = np.zeros_like(XX)
    Sx[valid] = -np.sqrt(np.maximum(0.0, R*R - YY[valid]*YY[valid]))

    nx = np.zeros_like(XX); ny = np.zeros_like(YY)
    nx[valid] = Sx[valid] / R
    ny[valid] = YY[valid] / R

    vinx = -1.0; viny = 0.0
    dot = vinx*nx + viny*ny
    vout_x = vinx - 2.0*dot*nx
    vout_y = viny - 2.0*dot*ny

    m = np.zeros_like(XX)
    good = valid & (np.abs(vout_x) > 1e-12)
    m[good] = vout_y[good] / vout_x[good]

    s = np.zeros_like(XX)
    s[valid] = YY[valid] / XX[valid]

    denom = (m - s)
    good &= (np.abs(denom) > 1e-12)

    Ximg = np.full_like(XX, np.nan, dtype=np.float64)
    Yimg = np.full_like(YY, np.nan, dtype=np.float64)
    Ximg[good] = (m[good]*Sx[good] - YY[good]) / denom[good]
    Yimg[good] = s[good] * Ximg[good]

    flat_good = np.isfinite(Ximg) & np.isfinite(Yimg) & good
    return (Ximg.flatten(), Yimg.flatten(), COLORS, flat_good.flatten())

def image_point_for_pixel(Px, Py):
    """Single-point mapping (for markers)."""
    if abs(Py) >= R - 1e-9 or abs(Px) < 1e-12:
        return np.nan, np.nan
    Sx = -np.sqrt(max(0.0, R*R - Py*Py))
    nx, ny = Sx / R, Py / R
    vin = np.array([-1.0, 0.0])
    dot = vin[0]*nx + vin[1]*ny
    vout = vin - 2.0*dot*np.array([nx, ny])
    if abs(vout[0]) < 1e-12:
        return np.nan, np.nan
    m = vout[1] / vout[0]
    s = Py / Px
    if abs(m - s) < 1e-12:
        return np.nan, np.nan
    Xi = (m*Sx - Py) / (m - s)
    Yi = s * Xi
    return float(Xi), float(Yi)

# ------------------------- Colour-safe rasterizer ----------------------
def _srgb_to_linear(u8):
    x = u8.astype(np.float64) / 255.0
    a = 0.055
    return np.where(x <= 0.04045, x/12.92, ((x + a)/(1+a))**2.4)

def _linear_to_srgb(lin):
    a = 0.055; x = np.clip(lin, 0.0, 1.0)
    sr = np.where(x <= 0.0031308, 12.92*x, (1+a)*(x**(1/2.4)) - a)
    return np.clip(np.rint(sr*255.0), 0, 255).astype(np.uint8)

def splat_rasterize_coloursafe(X, Y, COLORS, valid_mask, out_w=OUT_W_TARGET, pad_frac=0.06):
    """
    Forward bilinear splat with linear-RGB premultiplied accumulation.
    Output alpha is forced opaque where any hit lands (no faded look).
    Orientation: y-up (use origin='lower' when drawing).
    """
    Xv = X[valid_mask]; Yv = Y[valid_mask]; Cv = COLORS[valid_mask]
    if Xv.size == 0: return None, None

    xmin, xmax = np.nanmin(Xv), np.nanmax(Xv)
    ymin, ymax = np.nanmin(Yv), np.nanmax(Yv)
    if not np.isfinite([xmin, xmax, ymin, ymax]).all(): return None, None
    if xmax - xmin < 1e-9 or ymax - ymin < 1e-9: return None, None

    dx = xmax - xmin; dy = ymax - ymin
    xmin -= pad_frac*dx; xmax += pad_frac*dx
    ymin -= pad_frac*dy; ymax += pad_frac*dy
    out_w = int(max(80, out_w))
    out_h = int(max(80, round(out_w * (ymax - ymin) / (xmax - xmin))))

    px = (Xv - xmin) / (xmax - xmin) * (out_w - 1)
    py = (Yv - ymin) / (ymax - ymin) * (out_h - 1)

    if NEAREST_SPLAT_DEBUG:
        xi = np.clip(np.rint(px).astype(int), 0, out_w - 1)
        yi = np.clip(np.rint(py).astype(int), 0, out_h - 1)
        out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        out[yi, xi] = Cv
        out[..., 3] = 255
        return out, [xmin, xmax, ymin, ymax]

    x0 = np.floor(px).astype(np.int64); y0 = np.floor(py).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, out_w - 1); y1 = np.clip(y0 + 1, 0, out_h - 1)
    x0 = np.clip(x0, 0, out_w - 1); y0 = np.clip(y0, 0, out_h - 1)
    wx = px - x0; wy = py - y0
    w00 = (1 - wx) * (1 - wy); w10 = wx * (1 - wy)
    w01 = (1 - wx) * wy;       w11 = wx * wy

    Cv = Cv.astype(np.float64)
    a = Cv[:, 3] / 255.0
    keep = a > 0
    if not np.any(keep): return None, None
    a = a[keep]; rgb_lin = _srgb_to_linear(Cv[keep, :3])

    Aacc = np.zeros((out_h, out_w), dtype=np.float64)
    Racc = np.zeros_like(Aacc); Gacc = np.zeros_like(Aacc); Bacc = np.zeros_like(Aacc)

    def add_corner(weights, xi, yi):
        w = weights[keep] * a
        idx = (yi[keep] * out_w + xi[keep]).astype(np.int64)
        np.add.at(Aacc.ravel(), idx, w)
        np.add.at(Racc.ravel(), idx, w * rgb_lin[:, 0])
        np.add.at(Gacc.ravel(), idx, w * rgb_lin[:, 1])
        np.add.at(Bacc.ravel(), idx, w * rgb_lin[:, 2])

    add_corner(w00, x0, y0); add_corner(w10, x1, y0)
    add_corner(w01, x0, y1); add_corner(w11, x1, y1)

    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    hit = Aacc > 1e-12
    if np.any(hit):
        r_lin = np.zeros_like(Aacc); g_lin = np.zeros_like(Aacc); b_lin = np.zeros_like(Aacc)
        r_lin[hit] = Racc[hit] / Aacc[hit]
        g_lin[hit] = Gacc[hit] / Aacc[hit]
        b_lin[hit] = Bacc[hit] / Aacc[hit]
        out[..., 0] = _linear_to_srgb(r_lin)
        out[..., 1] = _linear_to_srgb(g_lin)
        out[..., 2] = _linear_to_srgb(b_lin)
        out[..., 3][hit] = 255
    return out, [xmin, xmax, ymin, ymax]

# ----------------------------- Landmarks -------------------------------
def image_point_for_pixel_no_check(x, y):
    Xi, Yi = image_point_for_pixel(x, y)
    return Xi, Yi

def draw_landmarks(ax, xL, xR, yB, yT):
    """
    Mark four object landmarks and their images:
      T (top-mid), B (bottom-mid), L (left-mid), R (right-mid).
    Expected: T↔bottom image, B↔top image, L↔right image, R↔left image.
    """
    pts = {
        'T': (0.5*(xL+xR), yT),
        'B': (0.5*(xL+xR), yB),
        'L': (xL, 0.5*(yB+yT)),
        'R': (xR, 0.5*(yB+yT)),
    }
    colors = {'T':'crimson', 'B':'navy', 'L':'darkorange', 'R':'purple'}

    # Object marks
    for k,(x,y) in pts.items():
        ax.plot([x],[y], marker='o', ms=6, color=colors[k], zorder=5)
        ax.text(x, y+0.04*R, k, color=colors[k], ha='center', va='bottom', fontsize=10, zorder=6)

    # Image marks
    for k,(x,y) in pts.items():
        Xi, Yi = image_point_for_pixel_no_check(x, y)
        if np.isfinite(Xi) and np.isfinite(Yi):
            ax.plot([Xi],[Yi], marker='*', ms=10, mfc=colors[k], mec='k', zorder=6)
            ax.text(Xi, Yi-0.05*R, f"{k}'", color=colors[k], ha='center', va='top', fontsize=10, zorder=6)

# ----------------------------- Main app -------------------------------
def main():
    img = load_rgba_image_via_dialog()
    if img is None:
        print("No image selected. Exiting.")
        return

    # Initial object placement
    h_in, w_in = img.shape[:2]
    obj_w = 0.35 * R
    obj_h = obj_w * (h_in / w_in)
    obj_cx = 0.40 * R
    obj_cy = 0.00

    fig, ax = plt.subplots(figsize=(9, 7))

    def redraw():
        nonlocal obj_cx, obj_cy
        ax.cla(); set_axes(ax); draw_mirror(ax)

        obj_cx = float(np.clip(obj_cx, 0.05*R + obj_w/2, 1.0*R - obj_w/2))
        obj_cy = float(np.clip(obj_cy, -R + obj_h/2, R - obj_h/2))

        xL = obj_cx - obj_w/2; xR = obj_cx + obj_w/2
        yB = obj_cy - obj_h/2; yT = obj_cy + obj_h/2
        ax.imshow(img, extent=[xL, xR, yB, yT], alpha=0.98, zorder=3, interpolation='nearest')
        ax.text(obj_cx, yT + 0.06*R, 'Object', color='crimson', fontsize=12, ha='center', fontweight='bold')

        X, Y, COLORS, valid = map_object_to_image_points(img, xL, xR, yB, yT)
        real_rgba, extent = splat_rasterize_coloursafe(X, Y, COLORS, valid, out_w=OUT_W_TARGET)
        if real_rgba is not None and extent is not None:
            ax.imshow(real_rgba, extent=extent, origin='lower', alpha=1.0, zorder=2, interpolation='nearest')
            ax.text((extent[0]+extent[1])/2, extent[3] + 0.04*R, 'Real image (full geometry)',
                    color='darkgreen', fontsize=11, ha='center', fontweight='bold')

        Px = obj_cx; Py = obj_cy + obj_h/2
        principal_rays_overlay(ax, Px, Py)

        if DEBUG_LANDMARKS:
            draw_landmarks(ax, xL, xR, yB, yT)

        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal obj_cx, obj_cy
        if event.key == 'left':   obj_cx -= MOVE_STEP
        elif event.key == 'right':obj_cx += MOVE_STEP
        elif event.key == 'up':   obj_cy += MOVE_STEP
        elif event.key == 'down': obj_cy -= MOVE_STEP
        else: return
        redraw()

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.figtext(0.02, 0.02, 'Controls: Arrow keys to move the object', fontsize=10, style='italic')
    redraw()
    plt.show()

if __name__ == "__main__":
    main()