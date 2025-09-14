import json
import tkinter as tk
from tkinter import Tk, Canvas, Entry, Text, Button, PhotoImage, Label, Frame, messagebox
from tkinter import ttk
from pathlib import Path
import os
import Detectionwithsize as ds
import Size
import roi
from PIL import Image, ImageTk
import cv2
import torch
from ultralytics import YOLO
import numpy as np
import time

def load_product_requirements():
    """Load product requirements from JSON file"""
    requirements_path = os.path.join('.', 'product_requirements.json')
    try:
        with open(requirements_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        # Default configuration if file is missing
        return {
            "allowed_products": ["Nuts", "Bolts"],
            "product_sizes": {
                "Nuts": ["30 mm", "50 mm"],
                "Bolts": ["25 mm", "40 mm"]
            }
        }

PRODUCT_REQUIREMENTS = load_product_requirements()

class CVISApplication(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CVIS Application")
        self.geometry("1126x739")
        self.configure(bg="#FFFFFF")
        self.resizable(False, False)
        
        # Path setup for assets
        self.output_path = Path(__file__).parent
        self.assets_path = {
            "main": self.output_path / "assets" / "frame0",
            "specification": self.output_path / "assets" / "frame1",
            "calibration1": self.output_path / "assets" / "frame2",
            "calibration2": self.output_path / "assets" / "frame3"
        }
        
        # Create asset directories if they don't exist
        for path in self.assets_path.values():
            os.makedirs(path, exist_ok=True)
        
        # Dictionary to store all frames
        self.frames = {}
        
        # Create and configure the container
        self.container = tk.Frame(self)
        self.container.pack(side="top", fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)
        
        # Create all frames
        frame_classes = (
            CameraPreviewFrame, 
            SpecificationFrame, 
            CalibrationFrame1, 
            CalibrationFrame2
        )
        
        for F in frame_classes:
            frame = F(self.container, self)
            self.frames[F.__name__] = frame
            frame.grid(row=0, column=0, sticky="nsew")
        
        # Show initial frame
        self.show_frame("CameraPreviewFrame")
    
    def show_frame(self, frame_name):
        """Show the specified frame and update button highlighting"""
        frame = self.frames[frame_name]
        frame.tkraise()
        
        # Update button highlighting in all frames
        for f in self.frames.values():
            f.update_button_highlights(frame_name)
    
    def relative_to_assets(self, frame_type, path):
        """Get the relative path to an asset for a specific frame"""
        return self.assets_path[frame_type] / Path(path)

class BaseFrame(tk.Frame):
    """Base frame with common elements for all frames"""
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        
        # Create canvas
        self.canvas = Canvas(
            self,
            bg="#FFFFFF",
            height=739,
            width=1126,
            bd=0,
            highlightthickness=0,
            relief="ridge"
        )
        self.canvas.place(x=0, y=0)
        
        # Try to load background image (blue gradient)
        try:
            self.bg_image = PhotoImage(
                file=controller.relative_to_assets("main", "image_1.png")
            )
            self.bg = self.canvas.create_image(
                563.0,
                369.0,
                image=self.bg_image
            )
        except:
            # Fallback if image not found
            self.canvas.create_rectangle(0, 0, 1126, 739, fill="#0047AB")
        
        # Try to load logo
        try:
            self.logo_image = PhotoImage(
                file=controller.relative_to_assets("main", "image_2.png")
            )
            self.logo = self.canvas.create_image(
                181.0,
                65.0,
                image=self.logo_image
            )
        except:
            pass
        
        # Create CVIS title
        self.canvas.create_text(
            37.0,
            6.0,
            anchor="nw",
            text="CVIS",
            fill="#000000",
            font=("Montserrat Bold", 96 * -1)
        )
        
        # Create navigation buttons
        self.create_navigation_buttons()
    
    def create_navigation_buttons(self):
        """Create the navigation buttons on the left side"""
        self.button_data = [
            {
                "name": "camera_preview", 
                "command": lambda: self.controller.show_frame("CameraPreviewFrame"),
                "y": 130.0,
                "text": "Camera Preview",
                "frame": "CameraPreviewFrame"
            },
            {
                "name": "specification", 
                "command": lambda: self.controller.show_frame("SpecificationFrame"),
                "y": 222.0,
                "text": "Specification",
                "frame": "SpecificationFrame"
            },
            {
                "name": "calibrate", 
                "command": lambda: self.controller.show_frame("CalibrationFrame1"),
                "y": 314.0,
                "text": "Calibration",
                "frame": "CalibrationFrame"
            }
        ]
        
        # Create a mapping of which frames should highlight which buttons
        self.frame_to_button_map = {
            "CameraPreviewFrame": "CameraPreviewFrame",
            "SpecificationFrame": "SpecificationFrame",
            "CalibrationFrame1": "CalibrationFrame",
            "CalibrationFrame2": "CalibrationFrame"
        }
        
        self.button_images = {}  # Dictionary to store both normal and active states
        self.buttons = {}
        
        for btn in self.button_data:
            try:
                # Load both normal and active button images
                normal_image = PhotoImage(
                    file=self.controller.relative_to_assets("main", f"{btn['name']}_normal.png")
                )
                active_image = PhotoImage(
                    file=self.controller.relative_to_assets("main", f"{btn['name']}_active.png")
                )
                
                # Store images in a dictionary
                self.button_images[btn['frame']] = {
                    "normal": normal_image,
                    "active": active_image
                }
                
                # Create button with the normal image
                button = Button(
                    self,
                    image=normal_image,
                    borderwidth=0,
                    highlightthickness=0,
                    command=btn["command"],
                    relief="flat"
                )
                
            except Exception as e:
                print(f"Error loading button images for {btn['name']}: {e}")
                # Fallback if image not found
                button = Button(
                    self,
                    text=btn["text"],
                    borderwidth=0,
                    highlightthickness=0,
                    command=btn["command"],
                    relief="flat",
                    bg="#333333",
                    fg="#FFFFFF",
                    font=("Montserrat Medium", 16),
                    activebackground="#0066CC",
                    activeforeground="#FFFFFF"
                )
            
            button.place(
                x=0.0,
                y=btn["y"],
                width=362.0,
                height=92.0
            )
            
            # Store button with its frame identifier
            self.buttons[btn["frame"]] = {
                "button": button,
                "normal_image": self.button_images[btn['frame']]["normal"],
                "active_image": self.button_images[btn['frame']]["active"]
            }
    
    def update_button_highlights(self, current_frame):
        """Update the highlighting of buttons based on the current frame"""
        # Get the button ID that should be highlighted for this frame
        button_to_highlight = self.frame_to_button_map.get(current_frame)
        
        # Update each button's appearance
        for btn_id, btn_data in self.buttons.items():
            button = btn_data["button"]
            
            # Check if this button should be highlighted
            is_current = (btn_id == button_to_highlight)
            
            # Update button image
            try:
                if is_current:
                    button.config(image=btn_data["active_image"])
                else:
                    button.config(image=btn_data["normal_image"])
            except Exception as e:
                print(f"Error updating button image for {btn_id}: {e}")

    def show_notification(self, notification_type):
        """
        Show notification based on type at the top center of the screen
        Possible types: 'product', 'size'
        """
        try:
            # Try to load specific notification image
            notification_image = PhotoImage(
                file=self.controller.relative_to_assets("main", f"{notification_type}.png")
            )
            
            # Create a top-level window for notification
            notification_window = tk.Toplevel(self)
            notification_window.overrideredirect(True)  # Remove window decorations
            
            # Position at top center
            screen_width = notification_window.winfo_screenwidth()
            window_width = notification_image.width()
            
            x_position = (screen_width - window_width) // 2
            y_position = 20  # 20 pixels from top
            
            notification_window.geometry(f'+{x_position}+{y_position}')
            
            # Ensure window stays on top
            notification_window.attributes('-topmost', True)
            
            # Create label with image
            notification_label = tk.Label(
                notification_window, 
                image=notification_image, 
                bg='white'
            )
            notification_label.image = notification_image  # Keep a reference
            notification_label.pack()
            
            # Auto-dismiss after 2 seconds
            notification_window.after(2000, notification_window.destroy)
        
        except Exception as e:
            print(f"Notification error: {e}")
            # Fallback text-based notification at top
            notification_window = tk.Toplevel(self)
            notification_window.overrideredirect(True)
            notification_window.attributes('-topmost', True)
            
            msg = "Invalid Product" if notification_type == 'product' else 'Invalid Size'
            label = tk.Label(
                notification_window, 
                text=msg,
                font=("Arial", 14),
                padx=20,
                pady=10,
                bg='white'
            )
            label.pack()
            
            # Position at top center
            screen_width = notification_window.winfo_screenwidth()
            window_width = 200  # Approximate width
            x_position = (screen_width - window_width) // 2
            notification_window.geometry(f'+{x_position}+20')
            
            notification_window.after(2000, notification_window.destroy)

    def validate_product_specification(self, product, size):
        """
        Validate product and size against requirements
        Returns True if valid, else shows appropriate notification
        """
        # Check product validity
        if product not in PRODUCT_REQUIREMENTS.get("allowed_products", []):
            self.show_notification('product')
            return False
        
        # Check size validity for the specific product
        allowed_sizes = PRODUCT_REQUIREMENTS["product_sizes"].get(product, [])
        if size not in allowed_sizes:
            self.show_notification('size')
            return False
        
        return True

'''class NotificationMixin:
    def __init__(self, *args, **kwargs):
        # Load product requirements
        self.product_requirements = load_product_requirements()
        
        # Notification setup method
        self.setup_notification_overlay()
    
    def setup_notification_overlay(self):
        """Create a notification overlay that can be used across frames"""
        self.notification_overlay = tk.Toplevel(self)
        self.notification_overlay.withdraw()  # Hide initially
        self.notification_overlay.overrideredirect(True)  # Removes window decorations
        self.notification_overlay.configure(bg='white')
        
        # Notification image label
        self.notification_label = tk.Label(self.notification_overlay)
        self.notification_label.pack()
    
    def show_notification(self, notification_type):
        """
        Show notification based on type
        Possible types: 'product', 'size'
        """
        try:
            # Try to load specific notification image
            notification_image = PhotoImage(
                file=self.controller.relative_to_assets("main", f"{notification_type}.png")
            )
            
            # Update notification label
            self.notification_label.config(image=notification_image)
            self.notification_label.image = notification_image
            
            # Position the notification
            screen_width = self.winfo_screenwidth()
            screen_height = self.winfo_screenheight()
            window_width = notification_image.width()
            window_height = notification_image.height()
            
            x = (screen_width - window_width) // 2
            y = (screen_height - window_height) // 2
            
            self.notification_overlay.geometry(f'{window_width}x{window_height}+{x}+{y}')
            
            # Show and auto-dismiss
            self.notification_overlay.deiconify()
            self.after(2000, self.notification_overlay.withdraw)  # Hide after 2 seconds
        
        except Exception as e:
            print(f"Notification error: {e}")
            # Fallback text-based notification
            tk.messagebox.showwarning("Notification", 
                f"{'Invalid Product' if notification_type == 'product' else 'Invalid Size'}")
    
    def validate_product_specification(self, product, size):
        """
        Validate product and size against requirements
        Returns True if valid, else shows appropriate notification
        """
        # Check product validity
        if product not in self.product_requirements.get("allowed_products", []):
            self.show_notification('product')
            return False
        
        # Check size validity for the specific product
        allowed_sizes = self.product_requirements["product_sizes"].get(product, [])
        if size not in allowed_sizes:
            self.show_notification('size')
            return False
        
        return True'''
class NotificationMixin:
    def __init__(self, *args, **kwargs):
        # Load product requirements
        self.product_requirements = load_product_requirements()
        
        # Notification setup method
        self.setup_notification_overlay()
    
    def setup_notification_overlay(self):
        """Create a notification overlay that can be used across frames"""
        self.notification_overlay = tk.Toplevel(self)
        self.notification_overlay.withdraw()  # Hide initially
        self.notification_overlay.overrideredirect(True)  # No window decorations
        self.notification_overlay.attributes('-topmost', True)  # Ensure it appears on top
        self.notification_overlay.geometry('+500+300')  # Default position
        self.notification_label = tk.Label(self.notification_overlay)
        self.notification_label.pack()
    
    def show_notification(self, notification_type):
        """Show notification based on type ('product' or 'size')"""
        try:
            # Try to load image
            img_path = self.controller.relative_to_assets("main", f"{notification_type}.png")
            if not os.path.exists(img_path):
                raise FileNotFoundError
            
            # Create new window each time to ensure it appears
            self.notification_overlay = tk.Toplevel(self)
            self.notification_overlay.overrideredirect(True)
            self.notification_overlay.attributes('-topmost', True)
            
            # Load image
            img = Image.open(img_path)
            photo = ImageTk.PhotoImage(img)
            
            label = tk.Label(self.notification_overlay, image=photo)
            label.image = photo  # Keep reference
            label.pack()
            
            # Center the window
            self.notification_overlay.update_idletasks()
            width = self.notification_overlay.winfo_width()
            height = self.notification_overlay.winfo_height()
            x = (self.winfo_screenwidth() - width) // 2
            y = (self.winfo_screenheight() - height) // 2
            self.notification_overlay.geometry(f'+{x}+{y}')
            
            # Auto-close after 2 seconds
            self.notification_overlay.after(2000, self.notification_overlay.destroy)
            
        except Exception as e:
            print(f"Notification error: {e}")
            # Fallback to simple messagebox
            messagebox.showwarning(
                "Notification", 
                "Invalid Product" if notification_type == "product" else "Invalid Size"
            )    
    def validate_product_specification(self, product, size):
        """Validate product and size against requirements"""
        # Check product validity
        if product not in PRODUCT_REQUIREMENTS.get("allowed_products", []):
            self.show_notification('product')  # This should trigger the popup
            return False
        
        # Check size validity
        allowed_sizes = PRODUCT_REQUIREMENTS["product_sizes"].get(product, [])
        if size not in allowed_sizes:
            self.show_notification('size')  # This should trigger the popup
            return False
        
        return True
    

class CameraPreviewFrame(BaseFrame):
    """Main camera preview frame with object detection"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        self.controller = controller
        self.cam, self.system, self.cam_list = ds.initialize_camera()
        
        # Initialize UI elements
        self.setup_ui()
        
        # Load model and configurations
        self.model = YOLO(os.path.join('.', 'runs', 'detect', 'train28', 'weights', 'last.pt')).to('cpu')
        self.roi_config = roi.load_roi_config() or roi.select_roi(cap=cv2.VideoCapture(0))
        self.pixels_per_mm = Size.load_calibration_config() or Size.calibrate_system(cap=cv2.VideoCapture(0)) or 10.0
        
        # Notification control
        self.last_notification_time = 0
        self.notification_cooldown = 3  # seconds
        
        # Start camera feed
        self.update_camera_frame()

    def setup_ui(self):
        """Initialize all UI elements"""
        try:
            self.placeholder_image = PhotoImage(
                file=self.controller.relative_to_assets("main", "image_3.png")
            )
            self.placeholder_height = self.placeholder_image.height()
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder = self.canvas.create_image(745.0, 327.0, image=self.placeholder_image)
        except:
            self.placeholder_height, self.placeholder_width = 400, 400
            self.canvas.create_rectangle(545, 127, 945, 527, fill="#777777", outline="")
        
        self.camera_label = Label(self)
        self.camera_label.place(
            x=745 - self.placeholder_width//2,
            y=327 - self.placeholder_height//2,
            width=self.placeholder_width,
            height=self.placeholder_height
        )

    def validate_object(self, class_name, width_mm, specified_product, specified_size):
        """Validate detected object against specifications"""
        if not all([specified_product, specified_size]):
            return True, None
        
        try:
            target_size = float(specified_size.split()[0])
        except:
            return True, None
        
        # Product type validation
        if (specified_product == "Nuts" and class_name == "Bolts") or \
           (specified_product == "Bolts" and class_name == "Nuts"):
            return False, 'product'
        
        # Size validation
        if class_name == "Nuts" and not (target_size-1 <= width_mm <= target_size+1):
            return False, 'size'
        if class_name == "Bolts" and (width_mm < 25 or width_mm > 40):
            return False, 'size'
        
        return True, None

    def update_camera_frame(self):
        if self.cam is None:
            return
            
        frame = ds.capture_frame(self.cam)
        if frame is None:
            return
            
        # Get current specifications
        spec_frame = self.controller.frames["SpecificationFrame"]
        specified_product = spec_frame.product_var.get()
        specified_size = spec_frame.size_var.get()
        
        # Process detections
        with torch.no_grad():
            results = self.model(frame)[0]
        
        current_time = time.time()
        show_notification = None
        
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, confidence, class_id = r
            if confidence < 0.45:
                continue
                
            class_name = results.names[int(class_id)]
            width_mm = (x2 - x1) / self.pixels_per_mm if self.pixels_per_mm > 0 else 0
            
            # Validate object
            is_valid, notification_type = self.validate_object(
                class_name, width_mm, specified_product, specified_size
            )
            
            # Set notification if invalid
            if not is_valid and notification_type and show_notification is None:
                show_notification = notification_type
            
            # Draw bounding box and label
            color = (0, 0, 255) if not is_valid else (0, 255, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{class_name} {confidence:.2f} {width_mm:.1f}mm"
            cv2.putText(frame, label, (int(x1), int(y1) - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Show notification if needed
        if show_notification and current_time - self.last_notification_time > self.notification_cooldown:
            self.show_notification(show_notification)
            self.last_notification_time = current_time
        
        # Display frame
        frame = cv2.cvtColor(cv2.resize(
            frame, 
            (int(self.placeholder_height * frame.shape[1]/frame.shape[0]), self.placeholder_height)
        ), cv2.COLOR_BGR2RGB)
        
        photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
        self.camera_label.config(image=photo)
        self.camera_label.image = photo
        
        self.after(33, self.update_camera_frame)

    def on_close(self):
        if self.cam is not None:
            self.cam.EndAcquisition()
            self.cam.DeInit()
            self.cam_list.Clear()
            self.system.ReleaseInstance()
class SpecificationFrame(BaseFrame):
    """Product specification frame with custom dropdown menus"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Product specification title
        self.canvas.create_text(
            579.0,
            65.0,
            anchor="nw",
            text="Specify the product detail",
            fill="#FFFFFF",
            font=("Montserrat Medium", 24 * -1)
        )
        
        # Product selection section
        self.canvas.create_text(
            428.0,
            180.0,
            anchor="nw",
            text="Select the product",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Custom style for dropdown
        style = ttk.Style()
        style.theme_use('default')
        style.configure(
            "Custom.TCombobox", 
            background="#FFFFFF", 
            foreground="#000000",
            fieldbackground="#FFFFFF",
            font=("Montserrat Medium", 12)
        )
        style.map(
            "Custom.TCombobox",
            background=[('readonly', '#FFFFFF')],
            fieldbackground=[('readonly', '#FFFFFF')]
        )
        
        # Product dropdown variables
        self.product_var = tk.StringVar(self)
        
        # Product dropdown menu
        self.product_dropdown = ttk.Combobox(
            self, 
            textvariable=self.product_var,
            values=["Nuts", "Bolts"],
            state="readonly",
            style="Custom.TCombobox",
            width=25
        )
        self.product_dropdown.set("Select Product")
        self.product_dropdown.place(
            x=450, 
            y=225, 
            width=200, 
            height=40
        )
        self.product_dropdown.bind("<<ComboboxSelected>>", self.update_size_options)
        
        # Size selection section
        self.canvas.create_text(
            428.0,
            350.0,
            anchor="nw",
            text="Select the size",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Size dropdown variables
        self.size_var = tk.StringVar(self)
        
        # Size dropdown menu
        self.size_dropdown = ttk.Combobox(
            self, 
            textvariable=self.size_var,
            state="disabled",
            style="Custom.TCombobox",
            width=25
        )
        self.size_dropdown.set("Select Product First")
        self.size_dropdown.place(
            x=450, 
            y=395, 
            width=200, 
            height=40
        )
    
    def update_size_options(self, *args):
        """Update size dropdown based on selected product"""
        product = self.product_var.get()
            
        # Enable the size dropdown
        self.size_dropdown.config(state="readonly")
            
        # Set size options based on product using the dynamically loaded requirements
        self.size_dropdown['values'] = PRODUCT_REQUIREMENTS.get("product_sizes", {}).get(product, [])
            
        # Reset size selection
        self.size_dropdown.set("Select Size")

    def proceed_to_next_frame(self):
        product = self.product_var.get()
        size = self.size_var.get()
        
        # Validate before proceeding
        if self.validate_product_specification(product, size):
            # Proceed to next frame or perform next action
            pass

class CalibrationFrame1(BaseFrame):
    """First calibration frame for ROI selection"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        self.controller = controller
        self.cam, self.system, self.cam_list = roi.initialize_camera()
        
        # Get the placeholder image dimensions
        try:
            self.placeholder_image = PhotoImage(
                file=controller.relative_to_assets("calibration1", "image_3.png")
            )
            self.placeholder_height = self.placeholder_image.height()
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder = self.canvas.create_image(
                745.0,
                327.0,
                image=self.placeholder_image
            )
        except:
            # Fallback if image not found - use default dimensions (400x400)
            self.placeholder_height = 400
            self.placeholder_width = 400
            self.canvas.create_rectangle(545, 127, 945, 527, fill="#777777", outline="")
        
        # Create a label for the live camera feed
        self.camera_label = Label(self)
        self.camera_label.place(
            x=745 - self.placeholder_width//2,
            y=327 - self.placeholder_height//2,
            width=self.placeholder_width,
            height=self.placeholder_height
        )
        
        # Create instruction text
        self.canvas.create_text(
            423.0,
            633.0,
            anchor="nw",
            text="1/2, Click 4 points for Marking the Region of interest",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Try to load instruction image
        try:
            self.instruction_image = PhotoImage(
                file=controller.relative_to_assets("calibration1", "image_4.png")
            )
            self.instruction = self.canvas.create_image(
                688.0,
                646.0,
                image=self.instruction_image
            )
        except:
            pass
        
        # Try to load next button
        try:
            self.next_button_image = PhotoImage(
                file=controller.relative_to_assets("calibration1", "button_5.png")
            )
            self.next_button = Button(
                self,
                image=self.next_button_image,
                borderwidth=0,
                highlightthickness=0,
                command=self.on_next,
                relief="flat"
            )
            self.next_button.place(
                x=993.0,
                y=612.0,
                width=96.0,
                height=66.0
            )
        except:
            # Fallback if image not found
            self.next_button = Button(
                self,
                text="Next",
                borderwidth=0,
                highlightthickness=0,
                command=self.on_next,
                relief="flat",
                bg="#0066CC",
                fg="#FFFFFF",
                font=("Montserrat Medium", 16)
            )
            self.next_button.place(
                x=993.0,
                y=612.0,
                width=96.0,
                height=66.0
            )
        
        # Start updating the camera frame
        self.update_camera_frame()

    def update_camera_frame(self):
        if self.cam is not None:
            frame = roi.capture_frame(self.cam)
            if frame is not None:
                # Resize the frame to match the placeholder height while maintaining aspect ratio
                height = self.placeholder_height
                aspect_ratio = frame.shape[1] / frame.shape[0]  # width/height
                width = int(height * aspect_ratio)
                frame = cv2.resize(frame, (width, height))
                
                # Convert the frame for display
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                photo = ImageTk.PhotoImage(image=image)
                self.camera_label.config(image=photo)
                self.camera_label.image = photo
        
        self.after(33, self.update_camera_frame)  # Update every 33ms (~30 FPS)

    def on_next(self):
        # Open a new window for ROI selection
        self.controller.show_frame("CalibrationFrame2")

    def on_close(self):
        if self.cam is not None:
            if self.cam.IsStreaming():
                self.cam.EndAcquisition()
                print("Camera acquisition ended")
            self.cam.DeInit()
            print("Camera deinitialized")
        if self.cam_list is not None:
            self.cam_list.Clear()
            print("Camera list cleared")
        if self.system is not None:
            self.system.ReleaseInstance()
            print("System instance released")

class CalibrationFrame2(BaseFrame):
    """Second calibration frame for system calibration"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        self.controller = controller
        self.cam, self.system, self.cam_list = roi.initialize_camera()
        
        # Get the placeholder image dimensions
        try:
            self.placeholder_image = PhotoImage(
                file=controller.relative_to_assets("calibration2", "image_3.png")
            )
            self.placeholder_height = self.placeholder_image.height()
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder = self.canvas.create_image(
                745.0,
                327.0,
                image=self.placeholder_image
            )
        except:
            # Fallback if image not found - use default dimensions (400x400)
            self.placeholder_height = 400
            self.placeholder_width = 400
            self.canvas.create_rectangle(545, 127, 945, 527, fill="#777777", outline="")
        
        # Create a label for the live camera feed
        self.camera_label = Label(self)
        self.camera_label.place(
            x=745 - self.placeholder_width//2,
            y=327 - self.placeholder_height//2,
            width=self.placeholder_width,
            height=self.placeholder_height
        )
        
        # Create instruction text
        self.canvas.create_text(
            423.0,
            633.0,
            anchor="nw",
            text="2/2, Measure 15 cm using a scale",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Try to load instruction image
        try:
            self.instruction_image = PhotoImage(
                file=controller.relative_to_assets("calibration2", "image_4.png")
            )
            self.instruction = self.canvas.create_image(
                693.0,
                645.0,
                image=self.instruction_image
            )
        except:
            pass
        
        # Try to load finish button
        try:
            self.finish_button_image = PhotoImage(
                file=controller.relative_to_assets("calibration2", "button_5.png")
            )
            self.finish_button = Button(
                self,
                image=self.finish_button_image,
                borderwidth=0,
                highlightthickness=0,
                command=self.on_finish,
                relief="flat"
            )
            self.finish_button.place(
                x=998.0,
                y=612.0,
                width=96.0,
                height=66.0
            )
        except:
            # Fallback if image not found
            self.finish_button = Button(
                self,
                text="Finish",
                borderwidth=0,
                highlightthickness=0,
                command=self.on_finish,
                relief="flat",
                bg="#0066CC",
                fg="#FFFFFF",
                font=("Montserrat Medium", 16)
            )
            self.finish_button.place(
                x=998.0,
                y=612.0,
                width=96.0,
                height=66.0
            )
        
        # Variables for calibration
        self.start_point = None
        self.end_point = None
        
        # Bind mouse events
        self.camera_label.bind("<Button-1>", self.on_mouse_down)
        self.camera_label.bind("<B1-Motion>", self.on_mouse_drag)
        self.camera_label.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        # Start updating the camera frame
        self.update_camera_frame()

    def update_camera_frame(self):
        if self.cam is not None:
            frame = roi.capture_frame(self.cam)
            if frame is not None:
                # Apply ROI transformation if available
                if hasattr(self.controller.frames["CalibrationFrame1"], "roi_config"):
                    roi_config = self.controller.frames["CalibrationFrame1"].roi_config
                    if roi_config is not None:
                        frame = roi.apply_roi(frame, roi_config)
                
                # Draw the calibration line if points are selected
                if self.start_point and self.end_point:
                    cv2.line(frame, self.start_point, self.end_point, (0, 255, 0), 2)
                
                # Resize the frame to match the placeholder height while maintaining aspect ratio
                height = self.placeholder_height
                aspect_ratio = frame.shape[1] / frame.shape[0]  # width/height
                width = int(height * aspect_ratio)
                frame = cv2.resize(frame, (width, height))
                
                # Convert the frame for display
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                photo = ImageTk.PhotoImage(image=image)
                self.camera_label.config(image=photo)
                self.camera_label.image = photo
        
        self.after(33, self.update_camera_frame)  # Update every 33ms (~30 FPS)

    def on_mouse_down(self, event):
        self.start_point = (event.x, event.y)

    def on_mouse_drag(self, event):
        self.end_point = (event.x, event.y)

    def on_mouse_up(self, event):
        self.end_point = (event.x, event.y)
        if self.start_point and self.end_point:
            # Calculate the length in pixels
            length_px = np.linalg.norm(np.array(self.end_point) - np.array(self.start_point))
            print(f"Measured length: {length_px:.2f} pixels")
            
            # Calculate pixels per mm
            known_length_mm = 150  # 15 cm
            pixels_per_mm = length_px / known_length_mm
            print(f"Calibration result: {pixels_per_mm:.2f} pixels per mm")
            
            # Save calibration
            Size.save_calibration(pixels_per_mm)

    def on_finish(self):
        self.controller.show_frame("CameraPreviewFrame")

    def on_close(self):
        if self.cam is not None:
            if self.cam.IsStreaming():
                self.cam.EndAcquisition()
                print("Camera acquisition ended")
            self.cam.DeInit()
            print("Camera deinitialized")
        if self.cam_list is not None:
            self.cam_list.Clear()
            print("Camera list cleared")
        if self.system is not None:
            self.system.ReleaseInstance()
            print("System instance released")

if __name__ == "__main__":
    app = CVISApplication()
    try:
        app.mainloop()
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Attempt to close camera resources if they're still open
        for frame in app.frames.values():
            if hasattr(frame, 'on_close'):
                try:
                    frame.on_close()
                except Exception as close_error:
                    print(f"Error closing frame resources: {close_error}")