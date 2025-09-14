# --- START OF FILE test.py ---
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE' # SET THIS FIRST!

import json
import tkinter as tk
from tkinter import Tk, Canvas, Entry, Text, Button, PhotoImage, Label, Frame, messagebox
from tkinter import ttk
from pathlib import Path
import time
import threading
import queue
import gc # For garbage collection during cleanup

# Attempt imports with error handling for FLIR SDK
try:
    import PySpin
except ImportError:
    PySpin = None
    print("*******************************************************")
    print("PySpin library not found. FLIR Camera will not function.")
    print("Please install the Spinnaker SDK.")
    print("*******************************************************")

# Attempt other potentially conflicting imports early
try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
except ImportError as e:
     print(f"ERROR: Missing essential library (cv2, numpy, or Pillow): {e}")
     # Optionally exit here if these are critical
     # exit()

# Attempt PyTorch/Ultralytics imports
try:
    import torch
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    print("WARNING: torch or ultralytics not found. Detection features will be disabled.")
    YOLO_AVAILABLE = False
    YOLO = None # Define YOLO as None if not available
    torch = None # Define torch as None if not available

# Import helper functions (assuming they are in the same directory)
try:
    import Detectionwithsize as ds
    import Size
    import roi
except ImportError as e:
     print(f"ERROR: Could not import helper modules (Detectionwithsize, Size, roi): {e}")
     # Optionally exit
     # exit()


# --- Configuration Loading ---

def load_product_requirements():
    """Load product requirements from JSON file"""
    requirements_path = Path(__file__).parent / 'product_requirements.json'
    try:
        with open(requirements_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print("WARNING: product_requirements.json not found. Using defaults.")
        # Fallback default configuration
        return {
            "allowed_products": ["Nuts", "Bolts"],
            "product_sizes": {
                "Nuts": ["25 mm", "15 mm"],
                "Bolts": ["25 mm", "40 mm"]
            }
        }
    except json.JSONDecodeError:
        print("ERROR: product_requirements.json is not valid JSON. Using defaults.")
        # Fallback default configuration
        return {
            "allowed_products": ["Nuts", "Bolts"],
            "product_sizes": {
                "Nuts": ["25 mm", " mm"],
                "Bolts": ["25 mm", "40 mm"]
            }
        }

PRODUCT_REQUIREMENTS = load_product_requirements()

# Forward declare frame classes before CVISApplication if defined later
class BaseFrame(tk.Frame): pass
class CameraPreviewFrame(BaseFrame): pass
class SpecificationFrame(BaseFrame): pass
class CalibrationFrame1(BaseFrame): pass
class CalibrationFrame2(BaseFrame): pass

# --- Main Application Class ---
class CVISApplication(tk.Tk):
    def __init__(self):
        super().__init__()

        # Check for PySpin before proceeding
        if PySpin is None:
             messagebox.showerror("Error", "PySpin library not found.\nFLIR Camera support is disabled.\nPlease install the Spinnaker SDK.")
             # Don't immediately destroy, allow running without camera potentially
             # self.destroy()
             # return # Important if destroying

        self.title("CVIS Application")
        self.geometry("1126x739")
        self.configure(bg="#FFFFFF")
        self.resizable(False, False)

        # --- Path setup for assets ---
        self.output_path = Path(__file__).parent
        self.assets_path = {
            "main": self.output_path / "assets" / "frame0",
            "specification": self.output_path / "assets" / "frame1",
            "calibration1": self.output_path / "assets" / "frame2",
            "calibration2": self.output_path / "assets" / "frame3"
        }
        for path in self.assets_path.values():
            os.makedirs(path, exist_ok=True) # Ensure directories exist

        # --- Centralized Camera and Configuration ---
        self.cam = None
        self.system = None
        self.cam_list = None
        self.camera_initialized = False
        self.roi_config = None
        self.pixels_per_mm = None
        self.yolo_model = None # Initialize model var

        # Attempt initialization and loading
        self._initialize_camera() # Initialize camera centrally
        self._load_initial_configs() # Load ROI and Size configs
        self._load_yolo_model() # Load YOLO model

        # --- Frame Management ---
        self.frames = {}
        self.container = tk.Frame(self)
        self.container.pack(side="top", fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        # Define frame classes
        frame_classes = (
            CameraPreviewFrame,
            SpecificationFrame,
            CalibrationFrame1,
            CalibrationFrame2
        )

        for F in frame_classes:
            try:
                frame = F(self.container, self) # Pass controller (self) to each frame
                self.frames[F.__name__] = frame
                frame.grid(row=0, column=0, sticky="nsew")
            except Exception as e:
                print(f"FATAL ERROR: Failed to initialize frame {F.__name__}: {e}")
                import traceback
                traceback.print_exc()
                messagebox.showerror("Initialization Error", f"Failed to create frame: {F.__name__}\n{e}")
                # Decide if we should exit or just disable the frame
                # For now, let's try to continue but the app might be broken
                # self.destroy()
                # return

        # --- Initial Setup ---
        self.show_frame("CameraPreviewFrame")
        self.protocol("WM_DELETE_WINDOW", self.on_close) # Handle window close

    def _initialize_camera(self):
        """Initialize the FLIR camera centrally using Detectionwithsize logic."""
        if PySpin is None: return
        try:
            self.cam, self.system, self.cam_list = ds.initialize_camera()
            if self.cam:
                self.camera_initialized = True
                print("Central camera initialization successful.")
            else:
                print("Central camera initialization failed (ds.initialize_camera returned None).")
                self.camera_initialized = False
        except Exception as e:
            print(f"ERROR during central camera initialization: {e}")
            messagebox.showerror("Camera Error", f"Error initializing camera:\n{e}")
            self.camera_initialized = False

    def _load_initial_configs(self):
        """Load ROI and Size calibration configurations."""
        self.roi_config = roi.load_roi_config()
        self.pixels_per_mm = Size.load_calibration_config()
        if self.roi_config: print("Loaded initial ROI config.")
        else: print("No initial ROI config found.")
        if self.pixels_per_mm: print(f"Loaded initial Size config: {self.pixels_per_mm:.3f} px/mm")
        else: print("No initial Size config found.")

    def _load_yolo_model(self):
        """Load the YOLO model once if available."""
        if not YOLO_AVAILABLE: return # Skip if torch/ultralytics not imported

        try:
            model_path_train30 = self.output_path / 'runs' / 'detect' / 'train30' / 'weights' / 'last.pt'
            model_path_to_load = None
            if model_path_train30.exists(): model_path_to_load = model_path_train30
            # Add other paths if needed

            if model_path_to_load:
                 print(f"Attempting to load YOLO model from: {model_path_to_load}")
                 self.yolo_model = YOLO(model_path_to_load).to('cpu')
                 print(f"YOLO model loaded successfully on CPU")
            else:
                 print(f"ERROR: YOLO model not found at expected paths:\n - {model_path_train30}")
                 messagebox.showerror("Model Error", "YOLO model file (.pt) not found in expected 'runs' directories.")
        except Exception as e:
            print(f"ERROR loading YOLO model: {e}")
            messagebox.showerror("Model Error", f"Failed to load YOLO model:\n{e}")

    # --- Getters and Setters for shared resources ---
    def get_camera(self): return self.cam if self.camera_initialized else None
    def get_roi_config(self): return self.roi_config
    def set_roi_config(self, config):
        self.roi_config = config
        roi.save_roi_config(config)
    def get_pixels_per_mm(self): return self.pixels_per_mm
    def set_pixels_per_mm(self, value):
        if value is not None and isinstance(value, (int, float)) and value > 0:
            self.pixels_per_mm = float(value)
            Size.save_calibration_config(self.pixels_per_mm)
        else: print(f"Warning: Attempted to set invalid pixels_per_mm: {value}")
    def get_yolo_model(self): return self.yolo_model

    def show_frame(self, frame_name):
        """Show the specified frame and call activate/deactivate methods."""
        if frame_name not in self.frames:
             print(f"ERROR: Frame '{frame_name}' not found.")
             return
        frame_to_show = self.frames[frame_name]

        currently_visible_frame = None
        for f in self.frames.values():
             if f.winfo_ismapped():
                  currently_visible_frame = f
                  break

        if currently_visible_frame and currently_visible_frame != frame_to_show:
             if hasattr(currently_visible_frame, 'deactivate'):
                 currently_visible_frame.deactivate()

        if hasattr(frame_to_show, 'activate'): frame_to_show.activate()
        frame_to_show.tkraise()

        for f_instance in self.frames.values():
            if hasattr(f_instance, 'update_button_highlights'):
                 f_instance.update_button_highlights(frame_name)

    def relative_to_assets(self, frame_type, path):
        """Get the relative path to an asset for a specific frame type"""
        base_asset_path = self.assets_path.get(frame_type, self.assets_path.get("main"))
        if base_asset_path is None: base_asset_path = self.output_path / "assets" / "frame0"
        return base_asset_path / Path(path)

    def on_close(self):
        """Handle application closing: stop threads and release camera resources robustly."""
        print("Closing application...")

        # --- 1. Stop All Activity and Threads ---
        print("Deactivating all frames and stopping threads...")
        active_frame_deactivated = False
        for f in self.frames.values():
            if f.winfo_ismapped():
                if hasattr(f, 'deactivate'): f.deactivate()
                active_frame_deactivated = True
                break
        if not active_frame_deactivated: print("Warning: Could not find active frame to deactivate.")

        # Join threads from all frames that might have them
        for frame_name, frame_instance in self.frames.items():
            thread_attr_name = None
            if isinstance(frame_instance, CameraPreviewFrame): thread_attr_name = 'processing_thread'
            elif isinstance(frame_instance, CalibrationFrame2): thread_attr_name = 'display_thread' # Use the correct name
            # Add elif for CalibrationFrame1 if it gets threaded

            if thread_attr_name and hasattr(frame_instance, thread_attr_name):
                 thread_obj = getattr(frame_instance, thread_attr_name)
                 if thread_obj and thread_obj.is_alive():
                     print(f"Waiting for {frame_name}'s thread ({thread_attr_name}) to join...")
                     thread_obj.join(timeout=1.5)
                     if thread_obj.is_alive(): print(f"Warning: {frame_name}'s thread did not join in time.")
                     else: print(f"{frame_name}'s thread joined.")

        # --- 2. Release Camera Resources (Order is CRITICAL) ---
        print("Attempting to release camera resources...")
        if self.camera_initialized and self.cam and PySpin:
            try:
                if self.cam.IsValid() and self.cam.IsStreaming():
                    print("Ending acquisition...")
                    self.cam.EndAcquisition()
            except Exception as e: print(f"Error ending acquisition: {e}")
            try:
                 if self.cam.IsValid():
                      print("Deinitializing camera...")
                      self.cam.DeInit()
                      print("Camera DeInitialized.")
            except Exception as e: print(f"Error during DeInit: {e}")

        # --- 3. Clear Camera Object Reference ---
        if hasattr(self, 'cam'):
             print("Removing self.cam reference...")
             self.cam = None

        # --- 4. Clear Camera List ---
        if self.cam_list and PySpin:
            try:
                if self.cam_list.GetSize() > 0:
                     print(f"Clearing camera list...")
                     self.cam_list.Clear()
                     print("Camera list cleared.")
            except Exception as e: print(f"Error clearing camera list: {e}")
            finally: self.cam_list = None

        # --- 5. Force Garbage Collection ---
        print("Forcing garbage collection...")
        collected_count = gc.collect()
        print(f"Garbage collection ran, collected {collected_count} objects.")

        # --- 6. Release System Instance LAST ---
        if self.system and PySpin:
            try:
                print("Releasing system instance...")
                if self.system.IsInUse(): self.system.ReleaseInstance()
                print("System instance released.")
            except PySpin.SpinnakerException as e:
                if e.errorcode == -1004: print("Spinnaker error -1004 occurred: System indicates camera reference still held.")
                else: print(f"Spinnaker error releasing system instance: {e} (Code: {e.errorcode})")
            except Exception as e: print(f"General error releasing system instance: {e}")
            finally: self.system = None
        else: print("System instance already None or PySpin not available.")

        # --- 7. Destroy Tkinter Window ---
        print("Destroying Tkinter window...")
        self.destroy()
        print("Application exit process complete.")

# --- END OF CVISApplication Class ---


# --- Base Frame Class ---
class BaseFrame(tk.Frame):
    # (Keep BaseFrame class as previously defined - includes canvas, background, logo, title, navigation buttons, show_notification, activate/deactivate/stop_processing placeholders)
    """Base frame with common elements for all frames"""
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller # Store reference to the main app

        # Create canvas
        self.canvas = Canvas(
            self, bg="#FFFFFF", height=739, width=1126,
            bd=0, highlightthickness=0, relief="ridge"
        )
        self.canvas.place(x=0, y=0)

        # Load background
        try:
            self.bg_image = PhotoImage(file=controller.relative_to_assets("main", "image_1.png"))
            self.bg = self.canvas.create_image(563.0, 369.0, image=self.bg_image)
        except tk.TclError:
             print("Warning: Could not load background image. Using fallback color.")
             self.canvas.create_rectangle(0, 0, 1126, 739, fill="#0047AB", outline="")
        except Exception as e:
            print(f"Error loading background image: {e}")
            self.canvas.create_rectangle(0, 0, 1126, 739, fill="#0047AB", outline="")


        # Load logo
        try:
            self.logo_image = PhotoImage(file=controller.relative_to_assets("main", "image_2.png"))
            self.logo = self.canvas.create_image(181.0, 65.0, image=self.logo_image)
        except tk.TclError:
             print("Warning: Could not load logo image.")
        except Exception as e:
             print(f"Error loading logo image: {e}")


        # Create CVIS title
        self.canvas.create_text(
            37.0, 6.0, anchor="nw", text="CVIS", fill="#000000", font=("Montserrat Bold", 96 * -1)
        )

        # Create navigation buttons
        self.create_navigation_buttons()

    def create_navigation_buttons(self):
        """Create the navigation buttons on the left side"""
        self.button_data = [
            {"name": "camera_preview", "command": lambda: self.controller.show_frame("CameraPreviewFrame"), "y": 130.0, "text": "Camera Preview", "frame": "CameraPreviewFrame"},
            {"name": "specification", "command": lambda: self.controller.show_frame("SpecificationFrame"), "y": 222.0, "text": "Specification", "frame": "SpecificationFrame"},
            {"name": "calibrate", "command": lambda: self.controller.show_frame("CalibrationFrame1"), "y": 314.0, "text": "Calibration", "frame": "CalibrationFrame"}
        ]

        self.frame_to_button_map = {
            "CameraPreviewFrame": "CameraPreviewFrame",
            "SpecificationFrame": "SpecificationFrame",
            "CalibrationFrame1": "CalibrationFrame",
            "CalibrationFrame2": "CalibrationFrame"
        }

        self.button_images = {}
        self.buttons = {}

        for btn in self.button_data:
            button_widget = None
            normal_img, active_img = None, None
            try:
                normal_img_path = self.controller.relative_to_assets("main", f"{btn['name']}_normal.png")
                active_img_path = self.controller.relative_to_assets("main", f"{btn['name']}_active.png")
                if normal_img_path.exists() and active_img_path.exists():
                    normal_img = PhotoImage(file=normal_img_path)
                    active_img = PhotoImage(file=active_img_path)
                    self.button_images[btn['frame']] = {"normal": normal_img, "active": active_img}

                    button_widget = Button(
                        self, image=normal_img, borderwidth=0, highlightthickness=0,
                        command=btn["command"], relief="flat"
                    )
                else:
                     print(f"Warning: Button image(s) not found for {btn['name']}.")
                     raise tk.TclError # Force fallback

            except tk.TclError: # Catch file not found or other Tk image errors
                 if button_widget is None: # If image loading failed at any point
                     print(f"Using text fallback for button {btn['name']}.")
                     button_widget = Button(
                         self, text=btn["text"], borderwidth=1, highlightthickness=0,
                         command=btn["command"], relief="raised", bg="#DDDDDD", fg="#000000",
                         font=("Montserrat Medium", 14), activebackground="#0066CC", activeforeground="#FFFFFF",
                         padx=10, pady=10
                     )
            except Exception as e:
                 print(f"Error loading button images for {btn['name']}: {e}")
                 # Ensure fallback if unknown error
                 if button_widget is None:
                      button_widget = Button(self, text=btn["text"], command=btn["command"]) # Basic fallback


            if button_widget: # If a button was created (image or text)
                button_widget.place(x=0.0, y=btn["y"], width=362.0, height=92.0)
                # Store even if images are None for consistent highlighting logic
                self.buttons[btn["frame"]] = {
                    "button": button_widget,
                    "normal_image": normal_img,
                    "active_image": active_img
                }
            else:
                 print(f"ERROR: Failed to create button for {btn['name']}")


    def update_button_highlights(self, current_frame_name):
        """Update the highlighting of buttons based on the current frame"""
        button_to_highlight_id = self.frame_to_button_map.get(current_frame_name)

        for btn_id, btn_data in self.buttons.items():
            button = btn_data.get("button")
            if not button: continue # Skip if button creation failed

            is_current = (btn_id == button_to_highlight_id)

            try:
                # Check if images were successfully loaded and stored
                if btn_data.get("normal_image") and btn_data.get("active_image"):
                     img = btn_data["active_image"] if is_current else btn_data["normal_image"]
                     button.config(image=img)
                else: # Text button fallback styling
                     button.config(relief="sunken" if is_current else "raised",
                                   bg="#005090" if is_current else "#DDDDDD", # Dark blue when active
                                   fg="#FFFFFF" if is_current else "#000000")
            except Exception as e:
                # Catch potential errors if button was destroyed or image became invalid
                print(f"Error updating button style for {btn_id}: {e}")


    def show_notification(self, notification_type):
        """Show image-based notification popup ('product' or 'size')."""
        try:
            img_path = self.controller.relative_to_assets("main", f"{notification_type}.png")
            if not img_path.exists():
                raise FileNotFoundError(f"Notification image not found: {img_path}")

            # Create a Toplevel window each time
            notification_window = tk.Toplevel(self)
            notification_window.overrideredirect(True) # No borders/title bar
            notification_window.attributes('-topmost', True) # Stay on top
            notification_window.config(bg='white', borderwidth=1, relief='solid') # Optional border

            img = Image.open(img_path)
            photo = ImageTk.PhotoImage(img)

            label = tk.Label(notification_window, image=photo, bg='white')
            label.image = photo # Keep a reference!
            label.pack(padx=10, pady=10)

            # Center the popup relative to the main window
            self.controller.update_idletasks()
            main_x = self.controller.winfo_x()
            main_y = self.controller.winfo_y()
            main_w = self.controller.winfo_width()
            main_h = self.controller.winfo_height()

            # Use reqwidth/reqheight after packing the label
            notification_window.update_idletasks() # Ensure geometry is updated
            popup_w = notification_window.winfo_reqwidth()
            popup_h = notification_window.winfo_reqheight()

            x = main_x + (main_w // 2) - (popup_w // 2)
            y = main_y + (main_h // 2) - (popup_h // 2)
            notification_window.geometry(f'+{x}+{y}')

            # Auto-close after 2 seconds
            notification_window.after(2000, notification_window.destroy)

        except Exception as e:
            print(f"Notification error: {e}")
            # Fallback to simple messagebox if image loading fails
            messagebox.showwarning(
                "Validation Error",
                "Invalid Product Detected" if notification_type == "product" else "Invalid Size Detected",
                parent=self # Associate with the main window
            )

    # Placeholder methods for activation/deactivation, can be overridden by subclasses
    def activate(self): pass
    def deactivate(self): pass
    def stop_processing(self): pass # For frames with threads


# --- CameraPreviewFrame Class ---
class CameraPreviewFrame(BaseFrame):
    # (Keep CameraPreviewFrame class as previously defined - includes threading for detection)
    """Main camera preview frame with object detection"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        self.cam = None # Get camera on activate
        self.model = None # Get model on activate

        # --- Threading Setup ---
        self.results_queue = queue.Queue(maxsize=2) # Limit queue size
        self.stop_event = threading.Event()
        self.processing_thread = None
        self.is_active = False

        # --- UI Elements ---
        self.placeholder_image = None # Keep reference
        self.placeholder_width = 640 # Default/fallback
        self.placeholder_height = 480 # Default/fallback
        self.camera_label = None
        self.setup_ui()

        # --- Detection State ---
        self.last_notification_time = 0
        self.notification_cooldown = 3 # seconds

    def setup_ui(self):
        """Initialize UI elements, especially the camera label."""
        placeholder_center_x = 745.0
        placeholder_center_y = 327.0

        try:
            asset_path = self.controller.relative_to_assets("main", "image_3.png")
            self.placeholder_image = PhotoImage(file=asset_path)
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder_height = self.placeholder_image.height()
            self.canvas.create_image(placeholder_center_x, placeholder_center_y, image=self.placeholder_image, tags="cam_placeholder")
            print(f"Loaded placeholder image ({self.placeholder_width}x{self.placeholder_height})")
        except Exception as e:
             print(f"Warning: Could not load camera placeholder image: {e}. Using default size.")
             # Use default width/height
             x1 = placeholder_center_x - self.placeholder_width / 2
             y1 = placeholder_center_y - self.placeholder_height / 2
             x2 = placeholder_center_x + self.placeholder_width / 2
             y2 = placeholder_center_y + self.placeholder_height / 2
             self.canvas.create_rectangle(x1, y1, x2, y2, fill="#777777", outline="", tags="cam_placeholder")

        self.camera_label = Label(self, background="#555555")
        self.camera_label.place(
            x=placeholder_center_x - self.placeholder_width / 2,
            y=placeholder_center_y - self.placeholder_height / 2,
            width=self.placeholder_width,
            height=self.placeholder_height
        )

    def activate(self):
        """Start processing thread and GUI updates when frame becomes active."""
        if self.is_active: return
        print(f"Activating {self.__class__.__name__}")
        self.is_active = True
        self.stop_event.clear()

        self.cam = self.controller.get_camera() # Get latest camera status
        self.model = self.controller.get_yolo_model() # Get latest model status

        if not self.cam:
             print("Camera not available in CameraPreviewFrame.")
             try:
                 error_img = Image.new('RGB', (self.placeholder_width, self.placeholder_height), color = 'darkred')
                 from PIL import ImageDraw
                 draw = ImageDraw.Draw(error_img)
                 draw.text((10, 10), "CAMERA NOT AVAILABLE", fill="white")
                 photo = ImageTk.PhotoImage(image=error_img)
                 if self.camera_label: self.camera_label.config(image=photo); self.camera_label.image = photo
             except Exception as e: print(f"Error showing camera unavailable message: {e}")
             return # Don't start thread if no camera

        # Only start thread if YOLO model is also available
        if not self.model and YOLO_AVAILABLE: # Check YOLO_AVAILABLE flag too
            print("YOLO model not loaded in CameraPreviewFrame.")
            try:
                 error_img = Image.new('RGB', (self.placeholder_width, self.placeholder_height), color = 'darkblue')
                 from PIL import ImageDraw
                 draw = ImageDraw.Draw(error_img)
                 draw.text((10, 10), "DETECTION MODEL NOT LOADED", fill="white")
                 photo = ImageTk.PhotoImage(image=error_img)
                 if self.camera_label: self.camera_label.config(image=photo); self.camera_label.image = photo
            except Exception as e: print(f"Error showing model unavailable message: {e}")
            # Decide if you want to show feed without detection or return
            # For now, let's allow feed without detection if model failed but camera works
            # return # Uncomment this to prevent feed if model fails

        # Start processing thread
        if self.processing_thread is None or not self.processing_thread.is_alive():
            print("Starting processing thread...")
            self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.processing_thread.start()
        else:
             print("Processing thread already running.")

        self._update_gui_frame() # Start the GUI update loop


    def deactivate(self):
        """Signal processing thread to stop when frame becomes inactive."""
        if not self.is_active: return
        print(f"Deactivating {self.__class__.__name__}")
        self.is_active = False
        self.stop_event.set()


    def stop_processing(self):
        """Called by controller during application close."""
        self.is_active = False # Ensure loops stop trying to schedule
        self.stop_event.set() # Signal the thread


    def _processing_loop(self):
        """Background thread for camera capture, processing, and detection."""
        print("DEBUG: Processing loop started.")
        while not self.stop_event.is_set():
            if not self.cam:
                time.sleep(0.5); continue

            start_time = time.time()
            # Get current configurations safely
            roi_config = self.controller.get_roi_config()
            pixels_per_mm = self.controller.get_pixels_per_mm()
            spec_frame = self.controller.frames.get("SpecificationFrame")
            specified_product, specified_size = None, None
            if spec_frame:
                 product_sel = spec_frame.product_var.get()
                 size_sel = spec_frame.size_var.get()
                 if product_sel != "Select Product": specified_product = product_sel
                 if size_sel != "Select Size" and size_sel != "Select Product First": specified_size = size_sel

            # Capture Frame
            frame_raw = ds.capture_frame(self.cam)
            if frame_raw is None: time.sleep(0.1); continue

            # Warp Frame
            frame_to_process = frame_raw
            if roi_config:
                 try:
                     warped_frame, _ = roi.warp_frame(frame_raw, roi_config)
                     if warped_frame is not None and warped_frame.size > 0: frame_to_process = warped_frame
                     # else: use frame_raw
                 except Exception as e: print(f"Error during warping: {e}")

            # Object Detection & Drawing
            detections_frame = frame_to_process.copy()
            notification_needed = None
            # Check model existence and necessary libraries again
            if self.model and YOLO_AVAILABLE and torch:
                 try:
                      with torch.no_grad(): results = self.model(detections_frame)[0]
                      for r in results.boxes.data.tolist():
                           x1, y1, x2, y2, confidence, class_id = r
                           if confidence < 0.45: continue
                           class_name = results.names[int(class_id)]
                           width_px = x2 - x1
                           width_mm = (width_px / pixels_per_mm) if pixels_per_mm and pixels_per_mm > 0 else 0
                           is_valid, validation_type = self.validate_object(class_name, width_mm, specified_product, specified_size)
                           if not is_valid and validation_type and notification_needed is None: notification_needed = validation_type
                           color = (0, 0, 255) if not is_valid else (0, 255, 0)
                           cv2.rectangle(detections_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                           label = f"{class_name} {confidence:.2f} {width_mm:.1f}mm"
                           cv2.putText(detections_frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                 except Exception as e: print(f"Error during detection/processing: {e}")
            # else: # Optional: Draw "Detection Disabled" or similar
            #     cv2.putText(detections_frame, "Detection OFF", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


            # Prepare frame for display
            try:
                 h, w = detections_frame.shape[:2]
                 if w <= 0 or h <= 0: continue # Skip if frame is invalid
                 scale = min(self.placeholder_width / w, self.placeholder_height / h)
                 new_w, new_h = int(w * scale), int(h * scale)
                 frame_display = cv2.resize(detections_frame, (new_w, new_h))
                 frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)

                 # Put result in Queue
                 if self.results_queue.full():
                     try: self.results_queue.get_nowait()
                     except queue.Empty: pass
                 self.results_queue.put((frame_rgb, notification_needed))
            except Exception as e: print(f"Error preparing frame for display: {e}")

            time.sleep(0.02) # Slightly longer sleep might help stability
        print("DEBUG: Processing loop ended.")


    def _update_gui_frame(self):
        """Update the camera_label with the latest processed frame from the queue."""
        if not self.is_active: return

        try:
            frame_rgb, notification_needed = self.results_queue.get_nowait()
            img = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=img)
            if self.camera_label:
                 self.camera_label.config(image=photo)
                 self.camera_label.image = photo # Keep reference!

            current_time = time.time()
            if notification_needed and (current_time - self.last_notification_time > self.notification_cooldown):
                self.show_notification(notification_needed)
                self.last_notification_time = current_time
        except queue.Empty: pass # Normal if processing is slower
        except Exception as e: print(f"Error updating GUI frame: {e}")

        if self.is_active: self.after(33, self._update_gui_frame) # Aim for ~30 FPS GUI


    def validate_object(self, class_name, width_mm, specified_product, specified_size):
        """Validate detected object against specifications with tolerance."""
        if not specified_product or not specified_size: return True, None
        try: target_size = float(specified_size.split()[0])
        except: return True, None # Treat as valid if spec size is weird

        # Product Type Validation (simplified)
        if specified_product.lower() not in class_name.lower():
             # Be careful: "Nut" is in "Nuts", but "Bolt" is not in "Nuts"
             if (specified_product == "Nuts" and "bolt" in class_name.lower()) or \
                (specified_product == "Bolts" and "nut" in class_name.lower()):
                  return False, 'product'

        # Size Validation
        min_allowed = target_size - 5.0
        max_allowed = target_size + 5.0
        if not (min_allowed <= width_mm <= max_allowed): return False, 'size'

        return True, None


# --- SpecificationFrame Class ---
class SpecificationFrame(BaseFrame):
    # (Keep SpecificationFrame as previously defined - handles dropdowns)
    """Product specification frame with custom dropdown menus"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)

        # Title
        self.canvas.create_text( 579.0, 65.0, anchor="nw", text="Specify the product detail", fill="#FFFFFF", font=("Montserrat Medium", 24 * -1))
        # Product Section
        self.canvas.create_text( 428.0, 180.0, anchor="nw", text="Select the product", fill="#FFFFFF", font=("Montserrat Medium", 18 * -1))

        # Style for Combobox
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Custom.TCombobox", fieldbackground="#FFFFFF", background="#FFFFFF", foreground="#000000", arrowcolor = "#000000", font=("Montserrat Medium", 12))

        # Product Dropdown
        self.product_var = tk.StringVar(self)
        allowed_products = PRODUCT_REQUIREMENTS.get("allowed_products", ["N/A"])
        self.product_dropdown = ttk.Combobox( self, textvariable=self.product_var, values=allowed_products, state="readonly", style="Custom.TCombobox", width=25, font=("Montserrat Medium", 12))
        self.product_dropdown.set("Select Product")
        self.product_dropdown.place(x=450, y=225, width=250, height=40)
        self.product_dropdown.bind("<<ComboboxSelected>>", self.update_size_options)

        # Size Section
        self.canvas.create_text( 428.0, 350.0, anchor="nw", text="Select the size", fill="#FFFFFF", font=("Montserrat Medium", 18 * -1))
        # Size Dropdown
        self.size_var = tk.StringVar(self)
        self.size_dropdown = ttk.Combobox( self, textvariable=self.size_var, state="disabled", style="Custom.TCombobox", width=25, font=("Montserrat Medium", 12))
        self.size_dropdown.set("Select Product First")
        self.size_dropdown.place(x=450, y=395, width=250, height=40)

    def update_size_options(self, event=None):
        product = self.product_var.get()
        if product == "Select Product":
             self.size_dropdown.set("Select Product First")
             self.size_dropdown.config(state="disabled", values=[])
             return
        self.size_dropdown.config(state="readonly")
        size_options = PRODUCT_REQUIREMENTS.get("product_sizes", {}).get(product, ["N/A"])
        self.size_dropdown['values'] = size_options
        self.size_dropdown.set("Select Size")

    def get_specifications(self):
        product = self.product_var.get() if self.product_var.get() != "Select Product" else None
        size = self.size_var.get() if self.size_var.get() != "Select Size" else None
        return product, size


# --- CalibrationFrame1 Class ---
class CalibrationFrame1(BaseFrame):
    # (Keep CalibrationFrame1 as previously defined - handles ROI point selection)
    """First calibration frame for ROI selection integrated into Tkinter."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        self.cam = None # Get camera on activate
        self.roi_points = []
        self.current_frame_raw = None
        self.is_active = False
        self.placeholder_image = None
        self.instruction_image_ref = None
        self.placeholder_width = 640
        self.placeholder_height = 480
        self.camera_label = None
        self.instruction_text_id = None
        self.next_button = None
        self.next_button_image_enabled = None
        self.setup_ui()
        if self.camera_label: self.camera_label.bind("<Button-1>", self.on_mouse_click)

    def setup_ui(self):
        placeholder_center_x = 745.0; placeholder_center_y = 327.0
        try:
            asset_path = self.controller.relative_to_assets("calibration1", "image_3.png")
            self.placeholder_image = PhotoImage(file=asset_path)
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder_height = self.placeholder_image.height()
            self.canvas.create_image(placeholder_center_x, placeholder_center_y, image=self.placeholder_image, tags="cam_placeholder")
        except Exception as e:
            print(f"Warning: Could not load calibration1 placeholder image: {e}. Using default size.")
            x1,y1,x2,y2 = placeholder_center_x - self.placeholder_width/2, placeholder_center_y - self.placeholder_height/2, placeholder_center_x + self.placeholder_width/2, placeholder_center_y + self.placeholder_height/2
            self.canvas.create_rectangle(x1, y1, x2, y2, fill="#777777", outline="", tags="cam_placeholder")
        self.camera_label = Label(self, background="#555555")
        self.camera_label.place(x=placeholder_center_x - self.placeholder_width/2, y=placeholder_center_y - self.placeholder_height/2, width=self.placeholder_width, height=self.placeholder_height)
        self.instruction_text_id = self.canvas.create_text( 423.0, 633.0, anchor="nw", text="1/2: Click 4 points on the camera feed...", fill="#FFFFFF", font=("Montserrat Medium", 16 * -1))
        try:
            self.instruction_image_ref = PhotoImage(file=self.controller.relative_to_assets("calibration1", "image_4.png"))
            self.canvas.create_image(688.0, 646.0, image=self.instruction_image_ref)
        except Exception: self.instruction_image_ref = None
        try:
             img_path = self.controller.relative_to_assets("calibration1", "button_5.png")
             self.next_button_image_enabled = PhotoImage(file=img_path)
             self.next_button = Button( self, image=self.next_button_image_enabled, borderwidth=0, highlightthickness=0, command=self.on_next, relief="flat", state="disabled")
        except Exception as e:
             print(f"Warning: Could not load next button image for Calibration1: {e}. Using text fallback.")
             self.next_button = Button( self, text="Next", command=self.on_next, state="disabled", font=("Montserrat Medium", 16), bg="#CCCCCC", fg="#777777")
        if self.next_button: self.next_button.place(x=993.0, y=612.0, width=96.0, height=66.0)

    def activate(self):
        if self.is_active: return
        print(f"Activating {self.__class__.__name__}")
        self.is_active = True
        self.cam = self.controller.get_camera()
        self.roi_points = []
        self.current_frame_raw = None
        self.update_instruction_text()
        if self.cam: self._update_display_frame()
        else: print("Camera not available in CalibrationFrame1.") # Show error on label if needed

    def deactivate(self):
        if not self.is_active: return
        print(f"Deactivating {self.__class__.__name__}")
        self.is_active = False

    def _update_display_frame(self):
        if not self.is_active or not self.cam: return
        frame = ds.capture_frame(self.cam)
        if frame is None:
            if self.is_active: self.after(100, self._update_display_frame)
            return
        self.current_frame_raw = frame.copy()
        frame_display = frame.copy()
        frame_to_show = np.zeros((self.placeholder_height, self.placeholder_width, 3), dtype=np.uint8)
        h_orig, w_orig = frame_display.shape[:2]
        if w_orig > 0 and h_orig > 0:
            scale = min(self.placeholder_width / w_orig, self.placeholder_height / h_orig)
            eff_w, eff_h = int(w_orig * scale), int(h_orig * scale)
            try:
                frame_display_resized = cv2.resize(frame_display, (eff_w, eff_h))
                pad_x = (self.placeholder_width - eff_w) // 2
                pad_y = (self.placeholder_height - eff_h) // 2
                frame_to_show = cv2.copyMakeBorder(frame_display_resized, pad_y, self.placeholder_height - eff_h - pad_y, pad_x, self.placeholder_width - eff_w - pad_x, cv2.BORDER_CONSTANT, value=(0,0,0))
                if self.roi_points:
                    points_to_draw = [(int(p[0]*scale)+pad_x, int(p[1]*scale)+pad_y) for p in self.roi_points]
                    for i, disp_pt in enumerate(points_to_draw):
                         cv2.circle(frame_to_show, disp_pt, 5, (0, 255, 0), -1)
                         cv2.putText(frame_to_show, str(i + 1), (disp_pt[0] + 10, disp_pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    if len(points_to_draw) > 1:
                        pts = np.array(points_to_draw, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame_to_show, [pts], isClosed=(len(points_to_draw)==4), color=(0, 255, 0), thickness=2)
            except Exception as e: print(f"Error during resize/draw in Calib1 update: {e}")
        try:
            frame_rgb = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=img)
            if self.camera_label: self.camera_label.config(image=photo); self.camera_label.image = photo
        except Exception as e: print(f"Error updating Calib1 Tkinter label: {e}")
        if self.is_active: self.after(50, self._update_display_frame)

    def on_mouse_click(self, event):
        if not self.is_active or len(self.roi_points)>=4 or self.current_frame_raw is None: return
        label_w=self.camera_label.winfo_width(); label_h=self.camera_label.winfo_height()
        if label_w<=1 or label_h<=1: return
        orig_h, orig_w = self.current_frame_raw.shape[:2]
        if orig_w<=0 or orig_h<=0: return
        scale = min(label_w/orig_w, label_h/orig_h)
        if scale<=0: return
        displayed_w=int(orig_w*scale); displayed_h=int(orig_h*scale)
        pad_x=(label_w-displayed_w)//2; pad_y=(label_h-displayed_h)//2
        if not (pad_x <= event.x < pad_x+displayed_w and pad_y <= event.y < pad_y+displayed_h): return
        img_x=event.x-pad_x; img_y=event.y-pad_y
        orig_click_x=int(img_x/scale); orig_click_y=int(img_y/scale)
        orig_click_x=max(0,min(orig_w-1,orig_click_x)); orig_click_y=max(0,min(orig_h-1,orig_click_y))
        self.roi_points.append((orig_click_x, orig_click_y))
        print(f"ROI Pt {len(self.roi_points)}: Orig({orig_click_x},{orig_click_y}), Disp({event.x},{event.y})")
        self.update_instruction_text()

    def update_instruction_text(self):
        num_points = len(self.roi_points)
        text = f"1/2: Click point {num_points+1} of 4..." if num_points<4 else "1/2: ROI points selected. Press Next."
        state = "disabled" if num_points<4 else "normal"
        if self.next_button:
             self.next_button.config(state=state)
             if not self.next_button_image_enabled: self.next_button.config(bg=("#CCCCCC" if state=="disabled" else "#007bff"), fg=("#777777" if state=="disabled" else "#FFFFFF"))
        if self.instruction_text_id:
             try: self.canvas.itemconfig(self.instruction_text_id, text=text)
             except tk.TclError: pass

    def on_next(self):
        if len(self.roi_points)==4:
            try:
                 center_x = sum(p[0] for p in self.roi_points)/4; center_y = sum(p[1] for p in self.roi_points)/4
                 sorted_angles = sorted(self.roi_points, key=lambda p: np.arctan2(p[1]-center_y, p[0]-center_x))
                 min_sum_idx = np.argmin([(p[0]+p[1]) for p in sorted_angles])
                 ordered_points_list = sorted_angles[min_sum_idx:] + sorted_angles[:min_sum_idx]
                 final_points_list = [list(map(int, p)) for p in ordered_points_list]
                 roi_config = {"points": final_points_list}
                 self.controller.set_roi_config(roi_config)
                 print("ROI config saved:", final_points_list)
                 self.controller.show_frame("CalibrationFrame2")
            except Exception as e:
                 print(f"Error ordering ROI points: {e}")
                 messagebox.showerror("Error", "Could not order ROI points.", parent=self)
        else: messagebox.showwarning("Calibration", "Please select 4 points.", parent=self)


# --- START OF CalibrationFrame2 Class ---

# --- START OF REVISED CalibrationFrame2 Class ---

class CalibrationFrame2(BaseFrame):
    """Second calibration frame for size calibration (threaded, enhanced error handling)."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        self.cam = None

        # --- State & Threading ---
        self.start_point_warp = None
        self.end_point_warp = None
        self.current_warped_frame = None
        self.measured_pixels = 0.0
        self.known_length_mm = 150.0
        self.is_active = False
        self.display_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.display_thread = None
        self.warp_lock = threading.Lock()
        self.points_lock = threading.Lock()

        # --- UI ---
        self.placeholder_image = None
        self.instruction_image_ref = None
        self.placeholder_width = 640
        self.placeholder_height = 480
        self.camera_label = None
        self.instruction_text_id = None
        self.finish_button = None
        self.finish_button_image_enabled = None

        self.setup_ui()

        if self.camera_label:
            self.camera_label.bind("<Button-1>", self.on_mouse_down)
            self.camera_label.bind("<B1-Motion>", self.on_mouse_drag)
            self.camera_label.bind("<ButtonRelease-1>", self.on_mouse_up)
        else:
             print("ERROR: camera_label not created in Calib2 setup_ui.")


    def setup_ui(self):
        # (Setup UI elements identical to the previous version - ensuring buttons store image refs)
        placeholder_center_x = 745.0; placeholder_center_y = 327.0
        try:
            asset_path = self.controller.relative_to_assets("calibration2", "image_3.png")
            self.placeholder_image = PhotoImage(file=asset_path)
            self.placeholder_width = self.placeholder_image.width()
            self.placeholder_height = self.placeholder_image.height()
            self.canvas.create_image(placeholder_center_x, placeholder_center_y, image=self.placeholder_image, tags="cam_placeholder")
        except Exception as e:
            print(f"Warning: Could not load calib2 placeholder image: {e}. Using default size.")
            x1,y1,x2,y2 = placeholder_center_x-self.placeholder_width/2, placeholder_center_y-self.placeholder_height/2, placeholder_center_x+self.placeholder_width/2, placeholder_center_y+self.placeholder_height/2
            self.canvas.create_rectangle(x1, y1, x2, y2, fill="#777777", outline="", tags="cam_placeholder")
        self.camera_label = Label(self, background="#555555")
        self.camera_label.place(x=placeholder_center_x-self.placeholder_width/2, y=placeholder_center_y-self.placeholder_height/2, width=self.placeholder_width, height=self.placeholder_height)
        self.instruction_text_id = self.canvas.create_text( 423.0, 633.0, anchor="nw", text=f"2/2: Initializing...", fill="#FFFFFF", font=("Montserrat Medium", 16 * -1))
        try:
            self.instruction_image_ref = PhotoImage(file=self.controller.relative_to_assets("calibration2", "image_4.png"))
            self.canvas.create_image(693.0, 645.0, image=self.instruction_image_ref)
        except Exception: self.instruction_image_ref = None
        try:
            img_path = self.controller.relative_to_assets("calibration2", "button_5.png")
            self.finish_button_image_enabled = PhotoImage(file=img_path)
            self.finish_button = Button(self, image=self.finish_button_image_enabled, borderwidth=0, highlightthickness=0, command=self.on_finish, relief="flat", state="disabled")
        except Exception as e:
             print(f"Warning: Could not load finish button image for Calib2: {e}. Using text fallback.")
             self.finish_button = Button(self, text="Finish", command=self.on_finish, state="disabled", font=("Montserrat Medium", 16), bg="#CCCCCC", fg="#777777")
        if self.finish_button: self.finish_button.place(x=998.0, y=612.0, width=96.0, height=66.0)

    def activate(self):
        if self.is_active: return
        print(f"Activating {self.__class__.__name__}")
        self.is_active = True
        self.stop_event.clear()
        self.cam = self.controller.get_camera()
        with self.points_lock: self.start_point_warp, self.end_point_warp, self.measured_pixels = None, None, 0.0
        with self.warp_lock: self.current_warped_frame = None
        self.update_instruction_text()
        if self.finish_button:
             self.finish_button.config(state="disabled")
             if not self.finish_button_image_enabled: self.finish_button.config(bg="#CCCCCC", fg="#777777")
        if not self.controller.get_roi_config():
             messagebox.showwarning("Calibration", "ROI not set. Complete Step 1 first.", parent=self)
             self.is_active = False; return
        if self.cam:
             if not self.display_thread or not self.display_thread.is_alive():
                 print("Starting Calib2 display thread...")
                 self.display_thread = threading.Thread(target=self._display_loop, daemon=True)
                 self.display_thread.start()
             self._update_gui()
        else: print("Camera not available in CalibrationFrame2.") # Show error on label if needed

    def deactivate(self):
        if not self.is_active: return
        print(f"Deactivating {self.__class__.__name__}")
        self.is_active = False
        self.stop_event.set()

    def stop_processing(self):
         self.is_active = False
         self.stop_event.set()

    def _display_loop(self):
        print("DEBUG: Calib2 display loop started.")
        while not self.stop_event.is_set():
            if not self.cam: time.sleep(0.5); continue

            try: # Wrap main loop iteration in try-except
                # --- Capture ---
                frame_raw = ds.capture_frame(self.cam)
                if frame_raw is None: time.sleep(0.1); continue

                # --- Warp ---
                roi_config = self.controller.get_roi_config()
                warped_frame_local, warp_error = None, False
                if roi_config:
                    try:
                        warped_frame_local, _ = roi.warp_frame(frame_raw, roi_config)
                        if warped_frame_local is None or warped_frame_local.size == 0: warp_error = True; warped_frame_local = None
                    except Exception as e: print(f"ERROR Calib2 Loop (Warp): {e}"); warp_error = True; warped_frame_local = None
                else: warp_error = True

                # --- Update shared warp frame safely ---
                with self.warp_lock: self.current_warped_frame = warped_frame_local.copy() if warped_frame_local is not None else None

                # --- Decide display source ---
                frame_display_source = warped_frame_local if not warp_error else frame_raw.copy()
                if warp_error: cv2.putText(frame_display_source, "ROI/Warp Error!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                # --- Prepare frame for display (resize, pad, draw) ---
                frame_to_show = np.zeros((self.placeholder_height, self.placeholder_width, 3), dtype=np.uint8)
                src_h, src_w = frame_display_source.shape[:2]
                if src_w > 0 and src_h > 0:
                    scale = min(self.placeholder_width/src_w, self.placeholder_height/src_h)
                    new_w, new_h = int(src_w*scale), int(src_h*scale)
                    try:
                        resized_frame = cv2.resize(frame_display_source, (new_w, new_h), interpolation=cv2.INTER_LINEAR) # Use interpolation
                        pad_x = (self.placeholder_width-new_w)//2; pad_y = (self.placeholder_height-new_h)//2
                        frame_to_show = cv2.copyMakeBorder(resized_frame, pad_y, self.placeholder_height-new_h-pad_y, pad_x, self.placeholder_width-new_w-pad_x, cv2.BORDER_CONSTANT, value=(0,0,0))

                        # --- Draw measurement line safely ---
                        start_pt, end_pt, pixels = None, None, 0.0
                        with self.points_lock: start_pt, end_pt, pixels = self.start_point_warp, self.end_point_warp, self.measured_pixels
                        if start_pt and end_pt and not warp_error: # Only draw if warp was successful
                             try:
                                 start_disp = (int(start_pt[0]*scale)+pad_x, int(start_pt[1]*scale)+pad_y)
                                 end_disp = (int(end_pt[0]*scale)+pad_x, int(end_pt[1]*scale)+pad_y)
                                 cv2.line(frame_to_show, start_disp, end_disp, (0, 255, 0), 2)
                                 mid_x = (start_disp[0]+end_disp[0])//2; mid_y = (start_disp[1]+end_disp[1])//2
                                 cv2.putText(frame_to_show, f"{pixels:.1f} px", (mid_x+5, mid_y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                             except Exception as draw_e: print(f"ERROR Calib2 Loop (Draw Line): {draw_e}")

                    except Exception as prep_e: print(f"ERROR Calib2 Loop (Resize/Pad): {prep_e}")

                # --- Convert and Queue ---
                try:
                     frame_rgb = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGB)
                     if self.display_queue.full():
                         try: self.display_queue.get_nowait()
                         except queue.Empty: pass
                     self.display_queue.put(frame_rgb)
                except Exception as queue_e: print(f"ERROR Calib2 Loop (Convert/Queue): {queue_e}")

            except Exception as loop_e: # Catch unexpected errors in the loop iteration
                 print(f"ERROR Calib2 Loop (Outer): {loop_e}")
                 import traceback
                 traceback.print_exc() # Print full traceback for debugging

            time.sleep(0.05) # Approx 20 FPS processing
        print("DEBUG: Calib2 display loop ended.")

    def _update_gui(self):
        """Update the Tkinter label from the queue."""
        if not self.is_active: return
        try:
            frame_rgb = self.display_queue.get_nowait()
            img = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=img)
            if self.camera_label:
                 self.camera_label.config(image=photo)
                 self.camera_label.image = photo # Keep reference!
            else:
                 print("ERROR Calib2 GUI Update: camera_label is None.")
        except queue.Empty: pass
        except tk.TclError as tk_e: # Catch errors if window/widget is destroyed
             print(f"Warning: Tkinter error during Calib2 GUI update (likely window closed): {tk_e}")
             self.is_active = False # Stop trying to update
             return # Don't reschedule
        except Exception as e: print(f"Error updating Calib2 GUI: {e}")

        if self.is_active: self.after(50, self._update_gui)

# --- In class CalibrationFrame2 ---
    def _map_display_to_warp(self, event_x, event_y): # Takes event_x, event_y
         """Maps click coordinates on the label to coordinates on the original warped frame."""
         with self.warp_lock: current_warp = self.current_warped_frame
         if current_warp is None: return None
         try:
             label_w=self.camera_label.winfo_width(); label_h=self.camera_label.winfo_height()
             if label_w<=1 or label_h<=1: return None
             warp_h, warp_w = current_warp.shape[:2]
             if warp_w<=0 or warp_h<=0: return None
             scale = min(label_w/warp_w, label_h/warp_h)
             if scale<=0: return None
             displayed_w=int(warp_w*scale); displayed_h=int(warp_h*scale)
             pad_x=(label_w-displayed_w)//2; pad_y=(label_h-displayed_h)//2

             # Check click is within displayed warped image area
             # Use event_x and event_y parameters here, NOT event.x/event.y
             if not (pad_x <= event_x < pad_x+displayed_w and pad_y <= event_y < pad_y+displayed_h):
                  # ^^^^ Ensure you are using event_x, event_y ^^^^
                  return None

             # Map click relative to image top-left back to original warped coordinates
             # Use event_x and event_y parameters here, NOT event.x/event.y
             img_x=event_x-pad_x; img_y=event_y-pad_y
             # ^^^^ Ensure you are using event_x, event_y ^^^^

             warp_x=int(img_x/scale); warp_y=int(img_y/scale)
             warp_x=max(0,min(warp_w-1,warp_x)); warp_y=max(0,min(warp_h-1,warp_y))
             return (warp_x, warp_y)
         except Exception as map_e:
             print(f"Error during coordinate mapping: {map_e}")
             return None

    def on_mouse_down(self, event: tk.Event): # Added type hint
        """Start measuring the reference object on the warped frame."""
        if not self.is_active: return
        # Map click coordinates to the coordinates on the (potentially) warped frame
        warp_coords = self._map_display_to_warp(event.x, event.y)

        if warp_coords:
            # If click is valid and mappable
            with self.points_lock: # Lock for thread safety
                self.start_point_warp = warp_coords
                self.end_point_warp = warp_coords # Initialize end point for dragging
                self.measured_pixels = 0.0 # Reset measurement
            # Update UI (safe in main thread)
            if self.finish_button:
                self.finish_button.config(state="disabled") # Disable finish while measuring
                if not self.finish_button_image_enabled:
                    self.finish_button.config(bg="#CCCCCC", fg="#777777")
            self.update_instruction_text("Dragging...") # User feedback
        else:
            # If click is invalid (outside image, warp failed, etc.)
            # Ensure no drag operation starts
            with self.points_lock: # Lock for thread safety
                self.start_point_warp = None
                self.end_point_warp = None
                # measured_pixels remains 0.0

# --- In class CalibrationFrame2 ---

    def on_mouse_drag(self, event: tk.Event): # Added type hint
        """Update measurement line endpoint during drag."""
        if not self.is_active: return # Ignore if frame not active

        start_pt = None
        # Correctly read start_pt within the lock on a separate line
        with self.points_lock:
            start_pt = self.start_point_warp

        # Only proceed if a valid drag operation was started
        if start_pt is None: return

        # Map current mouse coordinates to the warped frame coordinates
        warp_coords = self._map_display_to_warp(event.x, event.y) # Uses event.x

        # Update shared end point and recalculate measured pixels safely
        with self.points_lock: # Lock for thread safety
            # Update the end point if the current mapping is valid
            if warp_coords:
                self.end_point_warp = warp_coords
            # else: self.end_point_warp retains its value from the last valid mapping

            # Recalculate pixel distance using the potentially updated endpoint
            if self.end_point_warp: # Check if we have a valid endpoint
                 try:
                     # Use numpy for distance calculation
                     point1 = np.array(start_pt)
                     point2 = np.array(self.end_point_warp)
                     self.measured_pixels = np.linalg.norm(point2 - point1)
                 except Exception as e:
                      print(f"Error calculating distance in drag: {e}")
                      self.measured_pixels = 0.0 # Reset on error
            else:
                 # If end point became invalid somehow (shouldn't happen easily here)
                 self.measured_pixels = 0.0

        # Note: The actual drawing of the updated line happens in the
        # background thread (_display_loop) using the updated
        # self.start_point_warp, self.end_point_warp, and self.measured_pixels

    def on_mouse_up(self, event: tk.Event): # Added type hint
        """Finalize measurement and calculate pixels_per_mm."""
        if not self.is_active: return # Ignore if frame not active

        start_pt = None
        with self.points_lock: # Safely read the starting point
            start_pt = self.start_point_warp

        # Only proceed if a valid drag operation was started
        if start_pt is None: return

        # Get the final coordinates where the mouse button was released
        warp_coords = self._map_display_to_warp(event.x, event.y)

        final_pixels = 0.0 # Local variable to store result for UI update
        with self.points_lock: # Lock for thread safety when updating shared state
            # Use the mapped release point if valid, otherwise use the last valid drag point
            if warp_coords:
                self.end_point_warp = warp_coords
            # else: self.end_point_warp retains its value from the last valid on_mouse_drag

            # Final pixel distance calculation
            if self.end_point_warp: # Check if we have a valid endpoint
                 try:
                     # Use numpy for distance calculation
                     point1 = np.array(start_pt)
                     point2 = np.array(self.end_point_warp)
                     self.measured_pixels = np.linalg.norm(point2 - point1)
                     final_pixels = self.measured_pixels # Store result for logic below
                 except Exception as e:
                      print(f"Error calculating distance on mouse up: {e}")
                      final_pixels = 0.0
                      # Invalidate measurement fully on error
                      self.start_point_warp = None
                      self.end_point_warp = None
                      self.measured_pixels = 0.0
            else:
                 # If drag never reached a valid point or start was somehow invalid
                 self.start_point_warp = None # Cancel measurement
                 final_pixels = 0.0

        # --- Update UI based on final result (Done outside the lock) ---
        if final_pixels > 1.0: # Threshold for a valid measurement length
            pixels_per_mm = final_pixels / self.known_length_mm
            print(f"Calibration: Measured {final_pixels:.2f} px for {self.known_length_mm} mm -> {pixels_per_mm:.3f} px/mm")
            self.controller.set_pixels_per_mm(pixels_per_mm) # Save the value via controller

            # Enable Finish button
            if self.finish_button:
                 self.finish_button.config(state="normal")
                 if not self.finish_button_image_enabled: # Style text button
                      self.finish_button.config(bg="#28a745", fg="#FFFFFF") # Green for success
            self.update_instruction_text(f"Calibration done: {pixels_per_mm:.3f} px/mm. Press Finish.")
        else:
             # Reset measurement state fully if too small or failed
             with self.points_lock:
                  self.start_point_warp = None
                  self.end_point_warp = None
                  self.measured_pixels = 0.0
             # Disable Finish button
             if self.finish_button:
                  self.finish_button.config(state="disabled")
                  if not self.finish_button_image_enabled: # Style text button
                       self.finish_button.config(bg="#CCCCCC", fg="#777777")

             # Provide feedback based on why it failed
             if final_pixels > 0 : # Measured something, but too small
                 self.update_instruction_text("Measurement too small. Try again.")
             else: # Measurement failed completely (e.g., invalid clicks)
                 self.update_instruction_text("Measurement failed. Try again.")


    def update_instruction_text(self, text=None):
         if text is None:
              text = f"2/2: Place {self.known_length_mm}mm ref. Click & drag."
              current_calib = self.controller.get_pixels_per_mm()
              if current_calib is not None: text += f" (Cur: {current_calib:.3f} px/mm)"
         if self.instruction_text_id:
              try: self.canvas.itemconfig(self.instruction_text_id, text=text)
              except tk.TclError: pass

    def on_finish(self):
        if self.controller.get_pixels_per_mm() is None:
             messagebox.showwarning("Calibration Incomplete", "Please perform the size calibration first.", parent=self)
             return
        print("Finishing calibration.")
        self.controller.show_frame("CameraPreviewFrame")

# --- END OF REVISED CalibrationFrame2 Class ---
# --- END OF CalibrationFrame2 Class ---


# --- Main Execution ---
if __name__ == "__main__":
    # Set environment variable externally if OMP error persists:
    # In PowerShell: $env:KMP_DUPLICATE_LIB_OK="TRUE"
    # Then run: python test.py

    app = CVISApplication()

    # Check if essential components initialized before starting mainloop
    proceed = True
    if PySpin is None and messagebox.askyesno("Confirm", "PySpin (FLIR SDK) not found.\nCamera features will be disabled.\nContinue anyway?"):
        print("Proceeding without camera support.")
    elif PySpin is None:
         proceed = False
         print("Exiting because PySpin library is missing.")
    elif not app.camera_initialized and not messagebox.askyesno("Confirm", "Camera initialization failed.\nContinue without camera support?"):
        proceed = False
        print("Exiting due to camera initialization failure.")

    if proceed:
        try:
            app.mainloop()
        except Exception as e:
            print(f"An unexpected error occurred in the main loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
             # Note: Cleanup is now primarily handled by app.on_close via window protocol WM_DELETE_WINDOW
             print("Application mainloop finished or exited via error.")
    else:
         # If we decided not to proceed, explicitly destroy the (partially created) app window
         try:
              app.destroy()
         except tk.TclError:
              pass # Window might already be gone
         print("Application startup aborted.")


# --- END OF FILE test.py ---