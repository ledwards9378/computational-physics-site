import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog
from matplotlib.widgets import Slider

# File dialog to select image
root = tk.Tk()
root.withdraw()
img_path = filedialog.askopenfilename(
    title="Select an image file",
    filetypes=[("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff *.tif")]
)
if not img_path:
    print("No image selected.")
    exit()

# Load and process image
img = Image.open(img_path)
if img.mode != 'RGBA':
    img = img.convert('RGBA')

# Resize image for display
MAX_SIZE = 150
img.thumbnail((MAX_SIZE, MAX_SIZE), Image.Resampling.LANCZOS)
img_array = np.array(img)

# Setup matplotlib figure
fig, ax = plt.subplots(figsize=(12, 8))
plt.subplots_adjust(bottom=0.22)

# Simulation parameters
FOCAL_INIT = 2
IMG_WIDTH = 0.8
# Zoom out and shift left for more right-side visibility
PLOT_XLIM = (-8, 12)
PLOT_YLIM = (-5, 5)

# Slider for focal length
ax_focal = plt.axes([0.25, 0.08, 0.5, 0.04])
slider_focal = Slider(ax_focal, 'Focal Length', 0.3, 2.5, valinit=FOCAL_INIT, valstep=0.01)

# Quality slider to control render resolution (performance vs smoothness)
ax_quality = plt.axes([0.25, 0.03, 0.5, 0.035])
slider_quality = Slider(ax_quality, 'Quality', 0.4, 1.2, valinit=0.7, valstep=0.05)

# Object position
img_x = 1.5  # initial x position (right of lens)
img_y = 0.0  # initial y position (center)

def bilinear_sample_image(img, x, y):
    """Vectorized bilinear sampling of RGBA image at fractional coords x,y."""
    h, w = img.shape[:2]
    inb = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    # Clamp indices for safe gather
    x0 = np.floor(np.clip(x, 0, w - 1)).astype(int)
    y0 = np.floor(np.clip(y, 0, h - 1)).astype(int)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    dx = (x - x0).astype(np.float64)
    dy = (y - y0).astype(np.float64)
    c00 = img[y0, x0].astype(np.float64)
    c10 = img[y0, x1].astype(np.float64)
    c01 = img[y1, x0].astype(np.float64)
    c11 = img[y1, x1].astype(np.float64)
    c0 = c00 * (1.0 - dx)[..., None] + c10 * dx[..., None]
    c1 = c01 * (1.0 - dx)[..., None] + c11 * dx[..., None]
    out = c0 * (1.0 - dy)[..., None] + c1 * dy[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Zero out-of-bounds
    if out.ndim == 3:
        out[~inb] = 0
    return out

def draw_lens_and_focal_points(ax, f):
    """Draw the lens and focal points"""
    lens = patches.Ellipse((0, 0), 0.2, 3.5, edgecolor='blue', facecolor='none', linewidth=2)
    ax.add_patch(lens)
    ax.plot([0, 0], [-1.75, 1.75], color='blue', linewidth=2)
    ax.plot([f, -f], [0, 0], marker='*', color='blue', markersize=15, linestyle='None')
    ax.text(f, -0.35, 'F', ha='center', fontsize=13, color='blue', fontweight='bold')
    ax.text(-f, -0.35, 'F', ha='center', fontsize=13, color='blue', fontweight='bold')

def draw_ray_tracing(ax, img_x, img_y, img_height, f):
    """Draw the two principal rays"""
    obj_top_y = img_y + img_height/2
    if img_x != 0:
        ray1_slope = obj_top_y / img_x
        x_left, x_right = PLOT_XLIM
        y_left, y_right = ray1_slope * x_left, ray1_slope * x_right
        # Solid red line: from left to object top
        ax.plot([x_left, img_x], [y_left, obj_top_y], 'r-', linewidth=1.5, alpha=0.7)
        # Dotted red line: from object top to right edge
        ax.plot([img_x, x_right], [obj_top_y, y_right], 'r--', linewidth=1.5, alpha=0.7)
    # Solid green line: from object top to lens (x=0)
    ax.plot([img_x, 0], [obj_top_y, obj_top_y], 'g-', linewidth=1.5, alpha=0.7)
    if f != 0:
        # Solid green line: from lens (x=0) to focal point left (x=-f)
        ax.plot([0, -f], [obj_top_y, 0], 'g-', linewidth=1.5, alpha=0.7)
        # Dotted green line: from lens (x=0) extending right
        # Find slope from lens to focal point left
        focal_slope = (0 - obj_top_y) / (-f - 0)
        # Start at lens (x=0, y=obj_top_y), extend to right edge
        x_right = PLOT_XLIM[1]
        y_right = obj_top_y + focal_slope * (x_right - 0)
        ax.plot([0, x_right], [obj_top_y, y_right], 'g--', linewidth=1.5, alpha=0.7)



def redraw(event=None):
    global img_x, img_y

    ax.clear()
    ax.set_xlim(*PLOT_XLIM)
    ax.set_ylim(*PLOT_YLIM)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Lens at x = 0')
    ax.set_xticks(np.arange(PLOT_XLIM[0], PLOT_XLIM[1]+1, 1))
    ax.set_yticks(np.arange(PLOT_YLIM[0], PLOT_YLIM[1]+1, 1))
    ax.grid(True, alpha=0.3)

    f = slider_focal.val
    draw_lens_and_focal_points(ax, f)

    img_height = IMG_WIDTH * img_array.shape[0] / img_array.shape[1]
    # Restrict object to focal range (between lens and focal point)
    min_x = IMG_WIDTH/2  # Closest to lens
    max_x = f - IMG_WIDTH/2  # Just before focal point
    min_y = PLOT_YLIM[0] + img_height/2
    max_y = PLOT_YLIM[1] - img_height/2

    img_x = np.clip(img_x, min_x, max_x)
    img_y = np.clip(img_y, min_y, max_y)

    # Display original object
    extent_obj = [img_x - IMG_WIDTH/2, img_x + IMG_WIDTH/2,
                  img_y - img_height/2, img_y + img_height/2]
    ax.imshow(img_array, extent=extent_obj, alpha=0.95, zorder=2)
    ax.text(img_x, img_y + img_height/2 + 0.15, 'Object',
            color='red', fontsize=14, ha='center', fontweight='bold')
    # --- Step 1: Calculate and draw the output box (virtual image) using forward equations ---
    # Get the four corners of the object in physical coordinates
    obj_corners = [
        (img_x - IMG_WIDTH/2, img_y - img_height/2),  # bottom left
        (img_x + IMG_WIDTH/2, img_y - img_height/2),  # bottom right
        (img_x + IMG_WIDTH/2, img_y + img_height/2),  # top right
        (img_x - IMG_WIDTH/2, img_y + img_height/2),  # top left
    ]
    # Apply forward lens equations to each corner
    f = slider_focal.val
    output_corners = []
    for x_obj, y_obj in obj_corners:
        # Correct forward mapping for virtual image (object between lens and focal point)
        # Thin lens equation: x_img = f * x_obj / (f - x_obj)
        if (f - x_obj) != 0:
            X = (f * x_obj) / (f - x_obj)
        else:
            X = np.inf
        # Magnification
        if x_obj != 0:
            M = X / x_obj
            Y = y_obj * M
        else:
            Y = np.inf
        output_corners.append((X, Y))
    # If all corners are finite, render a high-res virtual image (no green box or dots)
    if all(np.isfinite(c[0]) and np.isfinite(c[1]) for c in output_corners):
        corners = np.array(output_corners)
        xmin = float(np.min(corners[:, 0])); xmax = float(np.max(corners[:, 0]))
        ymin = float(np.min(corners[:, 1])); ymax = float(np.max(corners[:, 1]))
        # Estimate scale relative to object size to set output resolution
        out_w_phys = max(1e-6, xmax - xmin)
        out_h_phys = max(1e-6, ymax - ymin)
        in_w_pix = img_array.shape[1]; in_h_pix = img_array.shape[0]
        # Approximate horizontal scale factor using width ratio; oversample a bit for smoothness
        scale_x = out_w_phys / max(1e-6, IMG_WIDTH)
        q = float(slider_quality.val)
        n_pixels_x = int(np.clip(q * in_w_pix * scale_x * 1.25, 200, 1600))
        n_pixels_y = max(1, int(round(n_pixels_x * (out_h_phys / out_w_phys))) )
        X_grid = np.linspace(xmin, xmax, n_pixels_x)
        Y_grid = np.linspace(ymin, ymax, n_pixels_y)
        XX, YY = np.meshgrid(X_grid, Y_grid)
        # Inverse lens equations (match corrected forward equations)
        # Given (X, Y) in image space, find (x_obj, y_obj) in object space
        # x_obj = f * X / (f + X)
        # M = X / x_obj
        # y_obj = Y / M
        f_val = f
        with np.errstate(divide='ignore', invalid='ignore'):
            x_obj = np.where(np.abs(f_val + XX) < 1e-6, np.inf, (f_val * XX) / (f_val + XX))
            M = np.where(x_obj != 0, XX / x_obj, np.inf)
            y_obj = np.where(M != 0, YY / M, np.inf)
        # Map (x_obj, y_obj) to image pixel coordinates
        h_in, w_in = img_array.shape[:2]
        x_pixel = ((x_obj - img_x) / IMG_WIDTH + 0.5) * w_in
        y_pixel = ((img_y - y_obj) / img_height + 0.5) * h_in
        # Create the transformed image (vectorized)
        transformed_img = bilinear_sample_image(img_array, x_pixel, y_pixel)
        # Display the transformed image inside the output box with bilinear display interpolation
        interp_mode = 'nearest' if q <= 0.6 else 'bilinear'
        ax.imshow(transformed_img, extent=[xmin, xmax, ymin, ymax], origin='lower', alpha=0.98, zorder=1, interpolation=interp_mode)
        # Add label for virtual image above the output box
        label_x = 0.5 * (xmin + xmax)
        label_y = ymax + 0.15
        ax.text(label_x, label_y, 'Virtual Image', color='green', fontsize=14, ha='center', fontweight='bold')

    # --- Step 3: Compute and annotate u, f, v (virtual), m (no center dot/label) ---
    u = img_x
    v = (f * u) / (f - u)  # virtual image position on the right (x>0)
    m = v / u
    info = f"u={u:.2f}, f={f:.2f}, v={v:.2f} (virtual), m={m:.2f}"
    ax.text(0.02, 0.98, info, transform=ax.transAxes, va='top', ha='left',
        fontsize=11, bbox=dict(facecolor='white', alpha=0.7))
    # ...existing code...

    draw_ray_tracing(ax, img_x, img_y, img_height, f)
    fig.canvas.draw_idle()

def on_key(event):
    global img_x, img_y
    step = 0.1
    f = slider_focal.val
    img_height = IMG_WIDTH * img_array.shape[0] / img_array.shape[1]
    # Match movement limits to redraw (object between lens and focal point)
    min_x = IMG_WIDTH/2  # Closest to lens
    max_x = f - IMG_WIDTH/2  # Just before focal point
    min_y = PLOT_YLIM[0] + img_height/2
    max_y = PLOT_YLIM[1] - img_height/2
    movement = {
        'left': (-step, 0),
        'right': (step, 0),
        'up': (0, step),
        'down': (0, -step)
    }
    if event.key in movement:
        dx, dy = movement[event.key]
        img_x = np.clip(img_x + dx, min_x, max_x)
        img_y = np.clip(img_y + dy, min_y, max_y)
        redraw()

slider_focal.on_changed(redraw)
slider_quality.on_changed(redraw)
fig.canvas.mpl_connect('key_press_event', on_key)
plt.figtext(0.02, 0.02, 'Controls: Arrow keys to move object, Focal length slider to adjust lens', 
            fontsize=10, style='italic')
redraw()
plt.show()