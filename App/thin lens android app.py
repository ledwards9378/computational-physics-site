# optic_sim_pillow_vectorized_fixed.py
# Kivy + Pillow + NumPy vectorised lens simulator (Real & Virtual images)
# Dependencies: kivy, pillow, numpy
# Test on desktop with: python3 optic_sim_pillow_vectorized_fixed.py
# Then package with Buildozer for Android.

import os
import io
import time
import numpy as np
from PIL import Image, ImageDraw
from kivy.app import App
from kivy.lang import Builder
from kivy.clock import Clock
from kivy.uix.boxlayout import BoxLayout
from kivy.properties import StringProperty, NumericProperty, BooleanProperty
from kivy.uix.popup import Popup
from kivy.uix.filechooser import FileChooserIconView
from kivy.metrics import dp

KV = '''
<MainUI>:
    orientation: 'vertical'
    padding: dp(6)
    spacing: dp(6)

    BoxLayout:
        size_hint_y: None
        height: dp(48)
        spacing: dp(6)

        Label:
            text: 'Optic Lab — Lens Simulator'
            font_size: '18sp'
            bold: True
            halign: 'left'
            valign: 'middle'
        Button:
            text: 'Open image'
            size_hint_x: None
            width: dp(110)
            on_release: root.open_filechooser()
        Spinner:
            id: mode_spinner
            text: root.mode
            values: ['Real Image', 'Virtual Image']
            size_hint_x: None
            width: dp(140)
            on_text: root.set_mode(self.text)
        ToggleButton:
            id: grid_toggle
            text: 'Grid'
            state: 'down' if root.show_grid else 'normal'
            on_state: root.toggle_grid(self.state == 'down')
            size_hint_x: None
            width: dp(80)
        Button:
            text: 'Save PNG'
            size_hint_x: None
            width: dp(100)
            on_release: root.save_current_png()
        Button:
            text: 'Reset'
            size_hint_x: None
            width: dp(80)
            on_release: root.reset_view()

    BoxLayout:
        spacing: dp(6)

        FloatLayout:
            id: image_area
            size_hint_x: 0.75
            canvas.before:
                Color:
                    rgba: (0.98,0.98,1,1)
                Rectangle:
                    pos: self.pos
                    size: self.size
            Image:
                id: png_view
                size_hint: 1, 1
                pos_hint: {'x': 0, 'y': 0}
                allow_stretch: True
                keep_ratio: True
                source: root.current_png
                nocache: True

        BoxLayout:
            orientation: 'vertical'
            size_hint_x: 0.25
            padding: dp(6)
            spacing: dp(6)

            Label:
                text: 'Controls'
                size_hint_y: None
                height: dp(30)
                bold: True

            BoxLayout:
                size_hint_y: None
                height: dp(36)
                spacing: dp(6)
                Label:
                    text: 'Focal (f)'
                    size_hint_x: None
                    width: dp(80)
                Slider:
                    id: focal_slider
                    min: 0.3
                    max: 2.5
                    value: root.focal
                    on_value: root.focal = self.value
            Label:
                id: focal_label
                text: 'f = {:.2f}'.format(root.focal)
                size_hint_y: None
                height: dp(20)

            Label:
                text: 'Object width (relative)'
                size_hint_y: None
                height: dp(20)
            Slider:
                id: obj_slider
                min: 0.2
                max: 1.5
                value: root.obj_width
                on_value: root.obj_width = self.value
            Label:
                id: obj_label
                text: 'width = {:.2f}'.format(root.obj_width)
                size_hint_y: None
                height: dp(20)

            Label:
                text: 'Touch & drag inside the image to move the object'
                font_size: '12sp'
                size_hint_y: None
                height: dp(44)

            BoxLayout:
                size_hint_y: None
                height: dp(36)
                spacing: dp(6)
                Button:
                    text: 'Export params'
                    on_release: root.export_params()
                Button:
                    text: 'Help'
                    on_release: root.show_help()

<FileChooserPopup>:
    id: chooser_popup
    title: 'Pick an image'
    size_hint: 0.95, 0.95
    auto_dismiss: False
    BoxLayout:
        orientation: 'vertical'
        FileChooserIconView:
            id: filechooser
            filters: ['*.png','*.jpg','*.jpeg','*.bmp','*.tiff','*.tif']
            multiselect: False
        BoxLayout:
            size_hint_y: None
            height: dp(44)
            spacing: dp(6)
            Button:
                text: 'Cancel'
                on_release: root.dismiss()
            Button:
                text: 'Open'
                on_release: root.select(filechooser.path, filechooser.selection)
'''

class FileChooserPopup(Popup):
    select_cb = None
    def select(self, path, selection):
        if selection:
            filepath = selection[0]
            if self.select_cb:
                self.select_cb(filepath)
            self.dismiss()

class MainUI(BoxLayout):
    current_png = StringProperty('')
    mode = StringProperty('Real Image')
    focal = NumericProperty(1.2)
    obj_width = NumericProperty(0.8)
    show_grid = BooleanProperty(True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.img_array = None
        self.img_pil = None
        self.img_fname = None
        self.obj_x = 1.5
        self.obj_y = 0.0
        self._touching = False
        self.render_pending = False
        self._tmp_png = os.path.join(os.getcwd(), 'tmp_optic_render.png')
        # placeholder png
        blank = Image.new('RGBA', (1200, 700), (245,245,250,255))
        blank.save(self._tmp_png)
        self.current_png = self._tmp_png
        Clock.schedule_once(self._first_render, 0.12)

    def _first_render(self, dt):
        self.render_figure()

    def open_filechooser(self):
        popup = FileChooserPopup()
        popup.select_cb = self.load_image
        popup.open()

    def load_image(self, filepath):
        try:
            im = Image.open(filepath).convert('RGBA')
        except Exception as e:
            print("Error loading:", e)
            return
        maxdim = 480
        im.thumbnail((maxdim, maxdim), Image.Resampling.LANCZOS)
        self.img_pil = im
        self.img_array = np.array(im)
        self.img_fname = filepath
        self.obj_x = 1.5
        self.obj_y = 0.0
        self.render_figure()

    def set_mode(self, text):
        self.mode = text
        if self.mode == 'Real Image':
            self.focal = 1.2
            self.obj_x = self.focal + 0.6
        else:
            self.focal = 1.8
            self.obj_x = 1.2
        # update slider UI values (these assignments will trigger property handlers)
        try:
            self.ids.mode_spinner.text = self.mode
            self.ids.focal_slider.value = self.focal
        except Exception:
            pass
        self.render_figure()

    def toggle_grid(self, show):
        self.show_grid = show
        self.render_figure()

    # property handlers (called as on_<prop>(self, instance, value))
    def on_focal(self, instance, value):
        try:
            fv = float(value)
        except Exception:
            return
        if hasattr(self, 'ids') and 'focal_label' in self.ids:
            self.ids.focal_label.text = f"f = {fv:.2f}"
        # schedule a render (debounced)
        self.render_figure_debounced()

    def on_obj_width(self, instance, value):
        try:
            wv = float(value)
        except Exception:
            return
        if hasattr(self, 'ids') and 'obj_label' in self.ids:
            self.ids.obj_label.text = f"width = {wv:.2f}"
        self.render_figure_debounced()

    def reset_view(self):
        self.obj_x = 1.5
        self.obj_y = 0.0
        self.focal = 1.2
        # slider assignments will trigger the property handlers to update labels and render
        try:
            self.ids.focal_slider.value = self.focal
            self.ids.obj_slider.value = self.obj_width
        except Exception:
            pass
        self.render_figure()

    def export_params(self):
        out = {
            'mode': self.mode,
            'focal': float(self.focal),
            'obj_width': float(self.obj_width),
            'obj_x': float(self.obj_x),
            'obj_y': float(self.obj_y),
            'source_image': self.img_fname or '',
        }
        fn = os.path.join(os.getcwd(), 'optic_params.txt')
        with open(fn, 'w') as f:
            for k,v in out.items():
                f.write(f"{k}: {v}\n")
        popup = Popup(title='Exported', content=BoxLayout(), size_hint=(0.6, 0.2))
        popup.content.add_widget(BoxLayout())
        popup.open()

    def save_current_png(self):
        if not os.path.exists(self._tmp_png):
            return
        fn = os.path.join(os.getcwd(), f"optic_snapshot_{int(time.time()*1000)}.png")
        try:
            Image.open(self._tmp_png).save(fn)
            print("Saved:", fn)
        except Exception as e:
            print("Save failed:", e)

    def show_help(self):
        help_txt = ("Controls:\n"
                    "- Open image: load PNG/JPG/TIFF\n"
                    "- Mode: Real Image (real image on left) or Virtual Image (virtual on right)\n"
                    "- Drag on the image to move the object in physical space\n"
                    "- Use sliders to change focal length and object width\n"
                    "- Save PNG to export current view")
        popup = Popup(title='Help', size_hint=(0.9, 0.6))
        from kivy.uix.label import Label
        popup.content = Label(text=help_txt)
        popup.open()

    def render_figure_debounced(self, dt=0.06):
        if self.render_pending:
            return
        self.render_pending = True
        Clock.schedule_once(self._do_render, dt)

    def _do_render(self, dt):
        self.render_pending = False
        self.render_figure()

    # ---------------- Rendering (Pillow) ----------------
    def render_figure(self):
        canvas_w, canvas_h = 1200, 700
        bg = (248, 249, 255, 255)
        img = Image.new('RGBA', (canvas_w, canvas_h), bg)
        draw = ImageDraw.Draw(img, 'RGBA')

        PLOT_XLIM = (-8.0, 12.0)
        PLOT_YLIM = (-5.0, 5.0)

        def phys_to_px(x, y):
            x0, x1 = PLOT_XLIM
            y0, y1 = PLOT_YLIM
            px = int((x - x0) / (x1 - x0) * canvas_w)
            py = int((1.0 - (y - y0) / (y1 - y0)) * canvas_h)
            return px, py

        if self.show_grid:
            for xi in range(int(PLOT_XLIM[0]), int(PLOT_XLIM[1]) + 1):
                xpx, _ = phys_to_px(xi, PLOT_YLIM[0])
                draw.line([(xpx,0),(xpx,canvas_h)], fill=(225,225,235,255), width=1)
            for yi in range(int(PLOT_YLIM[0]), int(PLOT_YLIM[1]) + 1):
                _, ypx = phys_to_px(PLOT_XLIM[0], yi)
                draw.line([(0,ypx),(canvas_w,ypx)], fill=(225,225,235,255), width=1)

        f = float(self.focal)
        lens_w_phys = 0.2
        lens_h_phys = 3.5
        left_top = phys_to_px(-lens_w_phys/2, lens_h_phys/2)
        right_bot = phys_to_px(lens_w_phys/2, -lens_h_phys/2)
        draw.ellipse([left_top, right_bot], outline=(36,90,255,255), width=3)
        lx1 = phys_to_px(0, -1.75); lx2 = phys_to_px(0, 1.75)
        draw.line([lx1, lx2], fill=(36,90,255,255), width=3)
        for fx in (f, -f):
            px, py = phys_to_px(fx, 0)
            r = 7
            draw.ellipse([(px-r,py-r),(px+r,py+r)], fill=(36,90,255,255))
            draw.text((px-6, py+10), "F", fill=(36,90,255,255))

        if self.img_array is None:
            draw.text((canvas_w//2 - 140, canvas_h//2 - 10), "Open an image to start", fill=(120,120,120,255))
            img.save(self._tmp_png)
            self.current_png = self._tmp_png
            return

        img_arr = self.img_array
        h_in, w_in = img_arr.shape[:2]
        img_w_phys = float(self.obj_width)
        img_h_phys = img_w_phys * (h_in / w_in)
        x0 = self.obj_x - img_w_phys/2
        x1 = self.obj_x + img_w_phys/2
        y0 = self.obj_y - img_h_phys/2
        y1 = self.obj_y + img_h_phys/2
        p0 = phys_to_px(x0, y1)
        p1 = phys_to_px(x1, y0)
        tw = abs(p1[0] - p0[0]); th = abs(p1[1] - p0[1])
        if tw < 2: tw = 2
        if th < 2: th = 2
        thumb = self.img_pil.resize((tw, th), Image.Resampling.LANCZOS)
        img.paste(thumb, p0, mask=thumb)
        label_px = phys_to_px(self.obj_x, self.obj_y + img_h_phys/2 + 0.15)
        draw.text(label_px, "Object", fill=(200,40,40,255))

        # Rays (simple)
        obj_top_y = self.obj_y + img_h_phys/2
        x_left_phys = PLOT_XLIM[0]; x_right_phys = PLOT_XLIM[1]
        if self.obj_x != 0:
            slope = obj_top_y / self.obj_x
            pA = phys_to_px(x_left_phys, slope * x_left_phys)
            pB = phys_to_px(x_right_phys, slope * x_right_phys)
            draw.line([pA, pB], fill=(200,60,60,200), width=2)
        p_obj_top = phys_to_px(self.obj_x, obj_top_y)
        p_lens = phys_to_px(0, obj_top_y)
        draw.line([p_obj_top, p_lens], fill=(60,180,80,200), width=2)
        if f != 0:
            focal_slope = (0 - obj_top_y) / (-f - 0)
            p_left_ext = phys_to_px(x_left_phys, obj_top_y + focal_slope * (x_left_phys - 0))
            draw.line([p_lens, p_left_ext], fill=(60,180,80,200), width=2)

        # --------- Vectorised transforms (physically accurate) ----------
        if self.mode == 'Real Image':
            x_min_real, x_max_real = PLOT_XLIM[0], 0.0
            y_min_real, y_max_real = PLOT_YLIM[0], PLOT_YLIM[1]
            out_w = 360
            out_h = int(out_w * (y_max_real - y_min_real) / (x_max_real - x_min_real))
            transformed = transform_image_inverse_mapping_general_vectorized(
                img_arr, f, self.obj_x, self.obj_y, img_w_phys, img_h_phys,
                output_size=(out_h, out_w),
                x_min=x_min_real, x_max=x_max_real, y_min=y_min_real, y_max=y_max_real
            )
            pil_trans = Image.fromarray(transformed).convert('RGBA')
            top_left_px = phys_to_px(x_min_real, y_max_real)
            img.paste(pil_trans, (top_left_px[0], top_left_px[1]), pil_trans)
            try:
                x_real_center = -(f * self.obj_x) / (self.obj_x - f)
            except:
                x_real_center = x_min_real
            y_real_center = (self.obj_y / self.obj_x) * x_real_center if self.obj_x != 0 else 0
            center_px = phys_to_px(x_real_center, y_real_center - img_h_phys)
            draw.text(center_px, "Real Image", fill=(10,140,10,255))
        else:
            corners = [
                (self.obj_x - img_w_phys/2, self.obj_y - img_h_phys/2),
                (self.obj_x + img_w_phys/2, self.obj_y - img_h_phys/2),
                (self.obj_x + img_w_phys/2, self.obj_y + img_h_phys/2),
                (self.obj_x - img_w_phys/2, self.obj_y + img_h_phys/2),
            ]
            out_corners = []
            for (x_obj, y_obj) in corners:
                if (f - x_obj) != 0:
                    X = (f * x_obj) / (f - x_obj)
                else:
                    X = np.inf
                if x_obj != 0:
                    M = X / x_obj
                    Y = y_obj * M
                else:
                    Y = np.inf
                out_corners.append((X, Y))
            finite = all(np.isfinite(xx) and np.isfinite(yy) for xx, yy in out_corners)
            if finite:
                xs = [c[0] for c in out_corners]; ys = [c[1] for c in out_corners]
                xmin, xmax = min(xs), max(xs); ymin, ymax = min(ys), max(ys)
                poly_px = [phys_to_px(xc, yc) for xc, yc in out_corners]
                draw.line(poly_px + [poly_px[0]], fill=(10,150,10,255), width=2)
                if xmax - xmin > 1e-6 and ymax - ymin > 1e-6:
                    out_w = 250
                    out_h = max(2, int(out_w * (ymax - ymin) / (xmax - xmin)))
                    transformed = transform_virtual_inverse_mapping_vectorized(
                        img_arr, f, self.obj_x, self.obj_y, img_w_phys, img_h_phys,
                        output_size=(out_h, out_w), x_min=xmin, x_max=xmax, y_min=ymin, y_max=ymax
                    )
                    pil_trans = Image.fromarray(transformed).convert('RGBA')
                    top_left_px = phys_to_px(xmin, ymax)
                    img.paste(pil_trans, (top_left_px[0], top_left_px[1]), pil_trans)
                    draw.text((top_left_px[0] + pil_trans.width//2, top_left_px[1] - 18), "Virtual Image", fill=(10,140,10,255))

        img.save(self._tmp_png)
        self.current_png = self._tmp_png

    # ------------- Touch handling -------------
    def on_touch_down(self, touch):
        img = self.ids.get('png_view', None)
        if img and img.collide_point(*touch.pos):
            self._touching = True
            self._update_obj_from_touch(touch)
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if self._touching:
            self._update_obj_from_touch(touch)
            return True
        img = self.ids.get('png_view', None)
        if img and img.collide_point(*touch.pos):
            self._touching = True
            self._update_obj_from_touch(touch)
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if self._touching:
            self._touching = False
            self.render_figure_debounced(0.02)
            return True
        return super().on_touch_up(touch)

    def _update_obj_from_touch(self, touch):
        img_widget = self.ids.png_view
        px, py = img_widget.pos
        pw, ph = img_widget.size

        # ---- DEBUG: print touch + widget info ----
        try:
            print(f"[DEBUG] touch.pos={touch.pos}, img.pos={px,py}, img.size={pw,ph}, mode={self.mode}")
        except Exception as e:
            print("DEBUG print failed:", e)
        # -------------------------------------------

        if not (px <= touch.x <= px + pw and py <= touch.y <= py + ph):
            # optional debug
            print("[DEBUG] touch outside image bounds")
            return

        nx = (touch.x - px) / pw
        ny = (touch.y - py) / ph
        PLOT_XLIM = (-8.0, 12.0)
        PLOT_YLIM = (-5.0, 5.0)
        phys_x = PLOT_XLIM[0] + nx * (PLOT_XLIM[1] - PLOT_XLIM[0])
        phys_y = PLOT_YLIM[0] + (1.0 - ny) * (PLOT_YLIM[1] - PLOT_YLIM[0])

        if self.mode == 'Real Image':
            min_x = self.focal + 0.1 + self.obj_width/2
            max_x = PLOT_XLIM[1] - self.obj_width/2
        else:
            min_x = self.obj_width/2
            max_x = max(0.5, self.focal - 0.1 - self.obj_width/2)
        # clamp and show debug info for resulting phys coords
        new_x = float(np.clip(phys_x, min_x, max_x))
        new_y = float(np.clip(phys_y, PLOT_YLIM[0] + 0.05, PLOT_YLIM[1] - 0.05))
        print(f"[DEBUG] phys click -> ({phys_x:.3f}, {phys_y:.3f}) clamped -> ({new_x:.3f}, {new_y:.3f})")

        self.obj_x = new_x
        self.obj_y = new_y
        self.render_figure_debounced(0.02)

# ---------------- Vectorised transform functions ----------------
def transform_image_inverse_mapping_general_vectorized(
    img_array, f, img_x, img_y, img_width_obj, img_height_obj,
    output_size, x_min, x_max, y_min, y_max
):
    h_out, w_out = output_size
    h_in, w_in = img_array.shape[:2]

    x_real_grid = np.linspace(x_min, x_max, w_out)
    y_real_grid = np.linspace(y_min, y_max, h_out)
    X_phys, Y_phys = np.meshgrid(x_real_grid, y_real_grid)

    # flip y because image coords vs phys coords
    Y_phys = -Y_phys

    with np.errstate(divide='ignore', invalid='ignore'):
        x_src = np.where(np.abs(X_phys + f) < 1e-9, np.inf, (X_phys * f) / (X_phys + f))
    with np.errstate(divide='ignore', invalid='ignore'):
        y_src = np.where(np.abs(X_phys) < 1e-9, np.inf, (Y_phys * x_src) / -X_phys)

    x_pixel = ((x_src - img_x) / img_width_obj + 0.5) * (w_in - 1)
    y_pixel = ((img_y - y_src) / img_height_obj + 0.5) * (h_in - 1)

    # mask invalid (NaN/Inf) locations before casting to int
    mask_valid = np.isfinite(x_pixel) & np.isfinite(y_pixel)

    x_pixel_safe = np.where(mask_valid, x_pixel, -1.0)
    y_pixel_safe = np.where(mask_valid, y_pixel, -1.0)

    # Prepare indices for bilinear interpolation (safe: no NaN/Inf)
    x0 = np.floor(x_pixel_safe).astype(np.int64)
    y0 = np.floor(y_pixel_safe).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w_in - 1)
    y1 = np.clip(y0 + 1, 0, h_in - 1)
    x0c = np.clip(x0, 0, w_in - 1)
    y0c = np.clip(y0, 0, h_in - 1)

    dx = (x_pixel_safe - x0)[..., None]
    dy = (y_pixel_safe - y0)[..., None]

    # sample corners
    c00 = img_array[y0c, x0c].astype(np.float32)
    c10 = img_array[y0c, x1].astype(np.float32)
    c01 = img_array[y1, x0c].astype(np.float32)
    c11 = img_array[y1, x1].astype(np.float32)

    c0 = c00 * (1 - dx) + c10 * dx
    c1 = c01 * (1 - dx) + c11 * dx
    c = c0 * (1 - dy) + c1 * dy

    # handle NaNs / inf by setting alpha zero
    c[~mask_valid] = np.array([0, 0, 0, 0], dtype=np.float32)

    return np.clip(c, 0, 255).astype(np.uint8)

def transform_virtual_inverse_mapping_vectorized(
    img_array, f, img_x, img_y, img_width_obj, img_height_obj,
    output_size, x_min, x_max, y_min, y_max
):
    h_out, w_out = output_size
    h_in, w_in = img_array.shape[:2]

    x_img_grid = np.linspace(x_min, x_max, w_out)
    y_img_grid = np.linspace(y_min, y_max, h_out)
    X_img, Y_img = np.meshgrid(x_img_grid, y_img_grid)

    with np.errstate(divide='ignore', invalid='ignore'):
        x_obj = np.where(np.abs(f + X_img) < 1e-9, np.inf, (f * X_img) / (f + X_img))
    with np.errstate(divide='ignore', invalid='ignore'):
        M = np.where(x_obj != 0, X_img / x_obj, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        y_obj = np.where(M != 0, Y_img / M, np.inf)

    x_pixel = ((x_obj - img_x) / img_width_obj + 0.5) * (w_in - 1)
    y_pixel = ((img_y - y_obj) / img_height_obj + 0.5) * (h_in - 1)

    # mask invalid before casting
    mask_valid = np.isfinite(x_pixel) & np.isfinite(y_pixel)
    x_pixel_safe = np.where(mask_valid, x_pixel, -1.0)
    y_pixel_safe = np.where(mask_valid, y_pixel, -1.0)

    x0 = np.floor(x_pixel_safe).astype(np.int64)
    y0 = np.floor(y_pixel_safe).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w_in - 1)
    y1 = np.clip(y0 + 1, 0, h_in - 1)
    x0c = np.clip(x0, 0, w_in - 1)
    y0c = np.clip(y0, 0, h_in - 1)

    dx = (x_pixel_safe - x0)[..., None]
    dy = (y_pixel_safe - y0)[..., None]

    c00 = img_array[y0c, x0c].astype(np.float32)
    c10 = img_array[y0c, x1].astype(np.float32)
    c01 = img_array[y1, x0c].astype(np.float32)
    c11 = img_array[y1, x1].astype(np.float32)

    c0 = c00 * (1 - dx) + c10 * dx
    c1 = c01 * (1 - dx) + c11 * dx
    c = c0 * (1 - dy) + c1 * dy

    c[~mask_valid] = np.array([0,0,0,0], dtype=np.float32)

    return np.clip(c, 0, 255).astype(np.uint8)

# ---------------- App bootstrap ----------------
class OpticSimApp(App):
    def build(self):
        Builder.load_string(KV)
        return MainUI()

if __name__ == '__main__':
    OpticSimApp().run()
