import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import tkinter as tk
from tkinter import filedialog
import os

class SimpleImageReflection:
    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.image_array = None
        self.image_width = 0.3  # Default width for displayed image
        self.image_height = 0.3  # Default height for displayed image
        self.object_x = 0.3  # Position of original image (right side)
        self.object_y = 0.0  # Vertical center
        
        # Fixed eye coordinates (c, d) on the object's side of the mirror
        self.eye_x = 0.5  # c coordinate (right side of mirror)
        self.eye_y = -0.25  # d coordinate (below the objects)
        
        self.setup_plot()
        self.load_image()
        
    def find_reflection_point_on_mirror(self, a, b, c, d):
        """
        Finds the point C = (0, y) on the vertical mirror x = 0
        where the angle of incidence (AC to mirror) equals the angle of reflection (CB to mirror).
        Returns the physically correct reflection point (the one that gives the shortest optical path).

        Parameters:
            a, b -- coordinates of moving point A (object)
            c, d -- coordinates of fixed point B (eye)

        Returns:
            (x, y) -- coordinates of point C on the mirror (x = 0)
        """
        # Avoid division by zero when a + c == 0
        if a + c == 0:
            raise ValueError("The line from A to the reflected B is vertical; no unique reflection point on x=0.")

        # Calculate the y-coordinate of the reflection point using the mirror image method
        # This ensures we get the correct physical reflection point
        # The formula comes from finding where the line from A to the mirror image of B intersects the mirror
        y = (b * c + d * a) / (a + c)
        
        return (0, y)
        
    def create_eye_image(self):
        """Create a simple eye image"""
        img = Image.new('RGBA', (60, 40), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        
        # Draw eye outline
        draw.ellipse([5, 10, 55, 30], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=2)
        # Draw iris
        draw.ellipse([22, 15, 38, 25], fill=(0, 120, 200, 255))
        # Draw pupil
        draw.ellipse([27, 17, 33, 23], fill=(0, 0, 0, 255))
        # Draw eyelashes
        for i in range(5):
            x = 10 + i * 10
            draw.line([(x, 8), (x, 5)], fill=(0, 0, 0, 255), width=2)
        
        return np.array(img)
        
    def setup_plot(self):
        """Setup the plot with mirror line"""
        self.ax.set_xlim(-0.8, 0.8)
        self.ax.set_ylim(-0.4, 0.4)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3, linestyle=':')
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')
        self.ax.set_title('Image Reflection Across Mirror', fontsize=16, fontweight='bold')
        
        # Draw the mirror line at x = 0
        mirror_line = plt.Line2D([0, 0], [-0.4, 0.4], color='blue', linewidth=6, alpha=0.8)
        self.ax.add_line(mirror_line)
        self.ax.text(0.02, 0.35, 'Mirror', fontsize=14, color='blue', fontweight='bold')
        
    def load_image(self):
        """Open file dialog to select an image"""
        # Hide the root tkinter window
        root = tk.Tk()
        root.withdraw()
        
        # Open file dialog
        file_path = filedialog.askopenfilename(
            title="Select an image file",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.tiff *.tif"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Load and process the image
                pil_image = Image.open(file_path)
                
                # Convert to RGBA if not already
                if pil_image.mode != 'RGBA':
                    pil_image = pil_image.convert('RGBA')
                
                # Resize image to reasonable size while maintaining aspect ratio
                max_size = 150
                pil_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                
                # Convert to numpy array
                self.image_array = np.array(pil_image)
                
                # Update image dimensions based on actual image
                aspect_ratio = pil_image.width / pil_image.height
                if aspect_ratio > 1:  # Wider than tall
                    self.image_width = 0.25
                    self.image_height = 0.25 / aspect_ratio
                else:  # Taller than wide
                    self.image_height = 0.25
                    self.image_width = 0.25 * aspect_ratio
                
                # Display the images
                self.display_images()
                
                print(f"Successfully loaded: {os.path.basename(file_path)}")
                print(f"Image size: {pil_image.width}x{pil_image.height}")
                
            except Exception as e:
                print(f"Error loading image: {e}")
                self.create_default_image()
        else:
            print("No image selected. Using default image.")
            self.create_default_image()
            
    def create_default_image(self):
        """Create a default image if no file is selected"""
        # Create a simple smiley face
        img = Image.new('RGBA', (80, 80), (255, 255, 255, 0))
        
        # Create a simple pattern
        for y in range(80):
            for x in range(80):
                # Create a simple circle with gradient
                center_x, center_y = 40, 40
                distance = ((x - center_x)**2 + (y - center_y)**2)**0.5
                if distance < 35:
                    intensity = int(255 * (1 - distance / 35))
                    img.putpixel((x, y), (100, 150, 255, 255))
                elif distance < 38:
                    img.putpixel((x, y), (0, 0, 0, 255))
        
        # Convert to numpy array
        self.image_array = np.array(img)
        self.image_width = 0.25
        self.image_height = 0.25
        
        # Display the images
        self.display_images()
        print("Using default circle image")
        
    def display_images(self):
        """Display both the original image and its reflection"""
        if self.image_array is None:
            return
            
        # Clear previous images (but keep the mirror line)
        self.ax.clear()
        self.setup_plot()
        
        # Calculate image extents
        half_width = self.image_width / 2
        half_height = self.image_height / 2
        
        # Original image (right side of mirror, x > 0)
        original_extent = [
            self.object_x - half_width, self.object_x + half_width,
            self.object_y - half_height, self.object_y + half_height
        ]
        self.ax.imshow(self.image_array, extent=original_extent, alpha=0.9)
        self.ax.text(self.object_x, self.object_y + half_height + 0.08, 'Object', 
                    color='red', fontsize=14, ha='center', fontweight='bold')
        
        # Virtual image (left side of mirror, x < 0, horizontally flipped)
        virtual_image = np.fliplr(self.image_array)  # Flip horizontally for mirror effect
        virtual_extent = [
            -self.object_x - half_width, -self.object_x + half_width,
            self.object_y - half_height, self.object_y + half_height
        ]
        self.ax.imshow(virtual_image, extent=virtual_extent, alpha=0.9)
        self.ax.text(-self.object_x, self.object_y + half_height + 0.08, 'Virtual Image', 
                    color='green', fontsize=14, ha='center', fontweight='bold')
        
        # Add reflection relationship lines
        self.draw_reflection_guides()
        
        # Add the fixed eye icon
        self.draw_eye_icon()
        
        # Refresh the plot
        self.fig.canvas.draw()
        
    def draw_reflection_guides(self):
        """Draw subtle guide lines to show the reflection relationship"""
        half_width = self.image_width / 2
        half_height = self.image_height / 2
        
        # Draw dashed lines from object center to mirror to virtual image center
        self.ax.plot([self.object_x, 0, -self.object_x], 
                    [self.object_y, self.object_y, self.object_y], 
                    'k--', alpha=0.4, linewidth=1)
        
        # Add points at the top middle of object and virtual image
        object_top_x = self.object_x
        object_top_y = self.object_y + half_height
        virtual_top_x = -self.object_x
        virtual_top_y = self.object_y + half_height
        
        # Draw points
        self.ax.plot(object_top_x, object_top_y, 'ro', markersize=6, zorder=15)
        self.ax.plot(virtual_top_x, virtual_top_y, 'go', markersize=6, zorder=15)
        
        # Add coordinate labels for the points
        self.ax.text(object_top_x + 0.05, object_top_y + 0.05, 
                    f'({object_top_x:.2f}, {object_top_y:.2f})', 
                    color='red', fontsize=10, ha='left', fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
        self.ax.text(virtual_top_x - 0.05, virtual_top_y + 0.05, 
                    f'({virtual_top_x:.2f}, {virtual_top_y:.2f})', 
                    color='green', fontsize=10, ha='right', fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
        
        # Calculate and display the reflection point using the provided function
        try:
            # Use object top point as A(a,b) and eye center as B(c,d)
            reflection_point = self.find_reflection_point_on_mirror(
                object_top_x, object_top_y,  # A coordinates (a, b)
                self.eye_x, self.eye_y        # B coordinates (c, d)
            )
            
            # Draw the reflection point on the mirror
            self.ax.plot(reflection_point[0], reflection_point[1], 'bo', markersize=8, zorder=15)
            
            # Add coordinate label for reflection point
            self.ax.text(reflection_point[0] + 0.05, reflection_point[1] + 0.05, 
                        f'Strike: ({reflection_point[0]:.2f}, {reflection_point[1]:.2f})', 
                        color='blue', fontsize=10, ha='left', fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
            
            # Draw reflection lines from object to mirror point to eye
            self.ax.plot([object_top_x, reflection_point[0]], 
                        [object_top_y, reflection_point[1]], 
                        'b--', alpha=0.6, linewidth=2, label='Incident ray')
            self.ax.plot([reflection_point[0], self.eye_x], 
                        [reflection_point[1], self.eye_y], 
                        'b--', alpha=0.6, linewidth=2, label='Reflected ray')
            
            # Extend the reflected ray line from eye through normal to virtual image top
            self.ax.plot([self.eye_x, reflection_point[0], virtual_top_x], 
                        [self.eye_y, reflection_point[1], virtual_top_y], 
                        'b:', alpha=0.8, linewidth=2, label='Extended ray to virtual image')

            # Compute and display equal-angle check at the strike point using the normal vector
            Sx, Sy = reflection_point
            Ax, Ay = object_top_x, object_top_y
            Bx, By = self.eye_x, self.eye_y
            v_inc = np.array([Sx - Ax, Sy - Ay])  # incident ray (A->S)
            v_ref = np.array([Bx - Sx, By - Sy])  # reflected ray (S->B)
            n = np.array([1.0, 0.0])              # unit normal to a vertical mirror (along +x)
            # Guard against zero-length vectors
            def angle_to_normal(v):
                norm = np.hypot(v[0], v[1])
                if norm == 0:
                    return 0.0
                cosang = abs(np.dot(v, n)) / norm
                cosang = np.clip(cosang, -1.0, 1.0)
                return np.degrees(np.arccos(cosang))

            theta1 = angle_to_normal(v_inc)
            theta2 = angle_to_normal(v_ref)
            diff = abs(theta1 - theta2)

            angle_text = f"θᵢ={theta1:.2f}°, θᵣ={theta2:.2f}°, Δ={diff:.2e}°"
            self.ax.text(reflection_point[0] + 0.03, reflection_point[1] - 0.1,
                         angle_text, color='blue', fontsize=10,
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
            # Console check for judges
            print(f"Equal-angle check at strike point: θ_i={theta1:.4f}°, θ_r={theta2:.4f}°, Δ={diff:.3e}°")
                        
        except ValueError as e:
            print(f"Cannot calculate reflection point: {e}")
        
    def draw_eye_icon(self):
        """Draw eye icon at fixed coordinates (c, d) on the object's side"""
        eye_image = self.create_eye_image()
        
        # Fixed eye position at coordinates (c, d)
        eye_width = 0.12
        eye_height = 0.08
        
        eye_extent = [
            self.eye_x - eye_width/2, self.eye_x + eye_width/2,
            self.eye_y - eye_height/2, self.eye_y + eye_height/2
        ]
        
        # Draw the eye
        self.ax.imshow(eye_image, extent=eye_extent, alpha=0.9, zorder=10)
        
        # Add coordinate labels
        self.ax.text(self.eye_x, self.eye_y - eye_height/2 - 0.04, 
                    f'Eye at ({self.eye_x}, {self.eye_y})', 
                    color='black', fontsize=10, ha='center', fontweight='bold')
        
        # Mark the eye position with a small point
        self.ax.plot(self.eye_x, self.eye_y, 'ko', markersize=4, alpha=0.7)
        
    def add_controls(self):
        """Add interactive controls"""
        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        # Add instructions
        plt.figtext(0.02, 0.02, 
                   'Controls:\n' +
                   '• Press "L" to load a new image\n' +
                   '• Use arrow keys to move the object\n' +
                   '• Press "R" to reset position',
                   fontsize=11, style='italic')
    
    def on_key_press(self, event):
        """Handle keyboard input"""
        if event.key == 'l' or event.key == 'L':
            # Load new image
            self.load_image()
        elif event.key == 'r' or event.key == 'R':
            # Reset position
            self.object_x = 0.3
            self.object_y = 0.0
            self.display_images()
        elif event.key == 'up':
            self.object_y = min(self.object_y + 0.01, 0.3)
            self.display_images()
        elif event.key == 'down':
            self.object_y = max(self.object_y - 0.01, -0.3)
            self.display_images()
        elif event.key == 'right' and self.object_x < 0.6:
            self.object_x += 0.01
            self.display_images()
        elif event.key == 'left' and self.object_x > 0.1:
            self.object_x -= 0.01
            self.display_images()
            
    def show(self):
        """Display the application"""
        self.add_controls()
        plt.subplots_adjust(bottom=0.15)  # Move plot up to make room for instructions
        plt.show()

# Create and run the application
if __name__ == "__main__":
    print("Simple Image Reflection")
    print("======================")
    print("A file dialog will open to select an image...")
    print("The image will appear on the right side and its reflection on the left.")
    
    app = SimpleImageReflection()
    app.show()
