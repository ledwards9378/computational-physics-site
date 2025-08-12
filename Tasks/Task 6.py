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
plt.subplots_adjust(bottom=0.18)

# Simulation parameters
FOCAL_INIT = 1.2
IMG_WIDTH = 0.8
PLOT_XLIM = (-6, 6)
PLOT_YLIM = (-3.5, 3.5)

# Slider for focal length
ax_focal = plt.axes([0.25, 0.05, 0.5, 0.04])
slider_focal = Slider(ax_focal, 'Focal Length', 0.3, 2.5, valinit=FOCAL_INIT, valstep=0.01)

# Object position
img_x = 1.5  # initial x position (right of lens)
img_y = 0.0  # initial y position (center)

def bilinear_interpolate(img, x, y):
    """Perform bilinear interpolation at coordinates (x, y)"""
    h, w = img.shape[:2]
    if x < 0 or x >= w-1 or y < 0 or y >= h-1:
        return np.array([0, 0, 0, 0])  # transparent
    x0, y0 = int(x), int(y)
    x1, y1 = x0 + 1, y0 + 1
    dx, dy = x - x0, y - y0
    x1 = min(x1, w-1)
    y1 = min(y1, h-1)
    c00 = img[y0, x0].astype(float)
    c01 = img[y1, x0].astype(float)
    c10 = img[y0, x1].astype(float)
    c11 = img[y1, x1].astype(float)
    c0 = c00 * (1 - dx) + c10 * dx
    c1 = c01 * (1 - dx) + c11 * dx
    c = c0 * (1 - dy) + c1 * dy
    return c.astype(np.uint8)

def transform_image_inverse_mapping(
    img_array, f, img_x, img_y, img_width_obj, img_height_obj,
    output_size, x_min, x_max, y_min, y_max
):
    """
    Transforms the image using a physically accurate inverse mapping based on thin lens equations.
    This version correctly maps physical coordinates to the object's local pixel space.
    """
    h_out, w_out = output_size
    h_in, w_in = img_array.shape[:2]
    transformed = np.zeros((h_out, w_out, 4), dtype=np.uint8)

    # Define the physical grid for the entire output area (the "screen" for the real image)
    x_real_grid = np.linspace(x_min, x_max, w_out)
    y_real_grid = np.linspace(y_min, y_max, h_out)
    X_phys, Y_phys = np.meshgrid(x_real_grid, y_real_grid)

    # Mirror the Y coordinates of the output grid to flip the final image across the x-axis
    Y_phys = -Y_phys

    # --- Physically Correct Inverse Mapping ---
    # 1. For each pixel (X,Y) on the output screen, find its corresponding source x-coordinate.
    with np.errstate(divide='ignore', invalid='ignore'):
        x_src = np.where(np.abs(X_phys + f) < 1e-6, np.inf, (X_phys * f) / (X_phys + f))

    # 2. Use the magnification relationship (Y/y = -X/x) to find the source y-coordinate.
    # The negative sign in the denominator provides the necessary physical inversion.
    with np.errstate(divide='ignore', invalid='ignore'):
        y_src = np.where(np.abs(X_phys) < 1e-6, np.inf, (Y_phys * x_src) / -X_phys)

    # 3. Convert the physical source coordinates (x_src, y_src) to the object's local pixel coordinates.
    # This is the crucial step that correctly handles position and orientation.
    x_pixel = ((x_src - img_x) / img_width_obj + 0.5) * w_in
    y_pixel = ((img_y - y_src) / img_height_obj + 0.5) * h_in
    # --- End of Correction ---

    # Sample the source image for each output pixel
    for i in range(h_out):
        for j in range(w_out):
            pixel_value = bilinear_interpolate(img_array, x_pixel[i, j], y_pixel[i, j])
            transformed[i, j] = pixel_value

    return transformed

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
        ax.plot([x_left, x_right], [y_left, y_right], 'r--', linewidth=1.5, alpha=0.7)
    ax.plot([img_x, 0], [obj_top_y, obj_top_y], 'g--', linewidth=1.5, alpha=0.7)
    if f != 0:
        focal_slope = (0 - obj_top_y) / (-f - 0)
        y_at_left_edge = obj_top_y + focal_slope * (PLOT_XLIM[0] - 0)
        ax.plot([0, PLOT_XLIM[0]], [obj_top_y, y_at_left_edge], 'g--', linewidth=1.5, alpha=0.7)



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
    min_x = f + IMG_WIDTH/2
    max_x = PLOT_XLIM[1] - IMG_WIDTH/2
    min_y = PLOT_YLIM[0] + img_height/2
    max_y = PLOT_YLIM[1] - img_height/2

    img_x = np.clip(img_x, min_x, max_x)
    img_y = np.clip(img_y, min_y, max_y)

    # Display original object
    extent_obj = [img_x - IMG_WIDTH/2, img_x + IMG_WIDTH/2,
                  img_y - img_height/2, img_y + img_height/2]
    ax.imshow(img_array, extent=extent_obj, alpha=0.95)
    ax.text(img_x, img_y + img_height/2 + 0.15, 'Object',
            color='red', fontsize=14, ha='center', fontweight='bold')

    # Compute thin-lens quantities
    u = img_x  # object distance (x>0 to the right of lens)
    if u > f:
        v = - (f * u) / (u - f)  # image distance (real image at x<0)
        m = -v / u               # magnification (negative = inverted)

        # --- Real Image Rendering (left side only when u>f) ---
        x_min_real, x_max_real = PLOT_XLIM[0], 0
        y_min_real, y_max_real = PLOT_YLIM
        output_size = (400, int(400 * (y_max_real - y_min_real) / (x_max_real - x_min_real)))

        transformed_img = transform_image_inverse_mapping(
            img_array, f, img_x, img_y, IMG_WIDTH, img_height,
            output_size=output_size, x_min=x_min_real, x_max=x_max_real,
            y_min=y_min_real, y_max=y_max_real
        )

        real_extent = [x_min_real, x_max_real, y_min_real, y_max_real]
        ax.imshow(transformed_img, extent=real_extent, alpha=0.95, origin='lower')


        # Annotation box with u, f, v, m
        info = f"u={u:.2f}, f={f:.2f}, v={v:.2f}, m={m:.2f}"
        ax.text(0.02, 0.98, info, transform=ax.transAxes, va='top', ha='left',
                fontsize=11, bbox=dict(facecolor='white', alpha=0.7))
    else:
        # No real image case: indicate where the virtual image would be (to the right)
        ax.text(0.02, 0.98, f"u={u:.2f}, f={f:.2f} → no real image (u ≤ f)",
                transform=ax.transAxes, va='top', ha='left', fontsize=11,
                bbox=dict(facecolor='white', alpha=0.7))

    draw_ray_tracing(ax, img_x, img_y, img_height, f)
    plt.draw()

def on_key(event):
    global img_x, img_y
    step = 0.1
    f = slider_focal.val
    img_height = IMG_WIDTH * img_array.shape[0] / img_array.shape[1]
    min_x = f + IMG_WIDTH/2
    max_x = PLOT_XLIM[1] - IMG_WIDTH/2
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
fig.canvas.mpl_connect('key_press_event', on_key)
plt.figtext(0.02, 0.02, 'Controls: Arrow keys to move object, Focal length slider to adjust lens', 
            fontsize=10, style='italic')
redraw()
plt.show()