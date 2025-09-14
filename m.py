import tkinter as tk
from tkinter import Tk, Canvas, Entry, Text, Button, PhotoImage, Label, Frame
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
            "calibration2": self.output_path / "assets" / "frame3",
            "logs": self.output_path / "assets" / "frame4"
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
            CalibrationFrame2, 
            LogsFrame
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
                "name": "button_1", 
                "command": lambda: self.controller.show_frame("CameraPreviewFrame"),
                "y": 130.0,
                "text": "Camera Preview",
                "frame": "CameraPreviewFrame"
            },
            {
                "name": "button_2", 
                "command": lambda: self.controller.show_frame("SpecificationFrame"),
                "y": 222.0,
                "text": "Specification",
                "frame": "SpecificationFrame"
            },
            {
                "name": "button_3", 
                "command": lambda: self.controller.show_frame("CalibrationFrame1"),
                "y": 314.0,
                "text": "Calibration",
                "frame": "CalibrationFrame"  # Changed from list to string
            },
            {
                "name": "button_4", 
                "command": lambda: self.controller.show_frame("LogsFrame"),
                "y": 406.0,
                "text": "Logs",
                "frame": "LogsFrame"
            }
        ]
        
        # Create a mapping of which frames should highlight which buttons
        self.frame_to_button_map = {
            "CameraPreviewFrame": "CameraPreviewFrame",
            "SpecificationFrame": "SpecificationFrame",
            "CalibrationFrame1": "CalibrationFrame",  # Both calibration frames map to the same button
            "CalibrationFrame2": "CalibrationFrame",
            "LogsFrame": "LogsFrame"
        }
        
        self.button_images = []  # Keep references to prevent garbage collection
        self.buttons = {}
        
        for btn in self.button_data:
            try:
                # Try to load button image
                button_image = PhotoImage(
                    file=self.controller.relative_to_assets("main", f"{btn['name']}.png")
                )
                self.button_images.append(button_image)
                
                button = Button(
                    self,
                    image=button_image,
                    borderwidth=0,
                    highlightthickness=0,
                    command=btn["command"],
                    relief="flat"
                )
                
                # Create active/highlighted button image
                highlighted_image = self.create_highlighted_button(btn["text"])
                self.button_images.append(highlighted_image)
                
            except:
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
            
            # Add hover effects
            button.bind("<Enter>", lambda event, b=button: self.on_enter(event, b))
            button.bind("<Leave>", lambda event, b=button: self.on_leave(event, b))
            
            # Store both normal and active states
            self.buttons[btn["frame"]] = {
                "button": button,
                "normal_bg": "#333333",
                "highlighted_bg": "#0066CC",  # Highlighted color
                "normal_fg": "#FFFFFF",
                "highlighted_fg": "#FFFFFF",
                "text": btn["text"]
            }
    
    def on_enter(self, event, button):
        """Change button color on hover"""
        button.config(bg="#0066CC", fg="#FFFFFF")
    
    def on_leave(self, event, button):
        """Revert button color on leave"""
        button.config(bg="#333333", fg="#FFFFFF")
    
    def update_button_highlights(self, current_frame):
        """Update the highlighting of buttons based on the current frame"""
        # Get the button ID that should be highlighted for this frame
        button_to_highlight = self.frame_to_button_map.get(current_frame)
        
        # Update each button's appearance
        for btn_id, btn_data in self.buttons.items():
            button = btn_data["button"]
            
            # Check if this button should be highlighted
            is_current = (btn_id == button_to_highlight)
            
            # Update button styling
            try:
                if is_current:
                    button.config(
                        bg=btn_data["highlighted_bg"],
                        fg=btn_data["highlighted_fg"]
                    )
                else:
                    button.config(
                        bg=btn_data["normal_bg"],
                        fg=btn_data["normal_fg"]
                    )
            except:
                pass  # Skip if configuration fails

class CameraPreviewFrame(BaseFrame):
    """Main camera preview frame with object detection"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        self.controller = controller
        self.cam, self.system, self.cam_list = ds.initialize_camera()
        
        # Get the placeholder image dimensions
        try:
            self.placeholder_image = PhotoImage(
                file=controller.relative_to_assets("main", "image_3.png")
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
        
        # Load YOLO model
        self.model = YOLO(os.path.join('.', 'runs', 'detect', 'train28', 'weights', 'last.pt')).to('cpu')
        print("YOLO model loaded successfully on CPU")
        
        # Load ROI configuration
        self.roi_config = roi.load_roi_config()
        if self.roi_config is None:
            print("No ROI configuration found. Please select ROI points...")
            self.roi_config = roi.select_roi(cap=cv2.VideoCapture(0))
            if self.roi_config is None:
                print("No ROI selected, using full frame.")
        
        # Load calibration
        self.pixels_per_mm = Size.load_calibration_config()
        if self.pixels_per_mm is None:
            print("No calibration found. Starting calibration process...")
            self.pixels_per_mm = Size.calibrate_system(cap=cv2.VideoCapture(0))
            if self.pixels_per_mm is None:
                self.pixels_per_mm = 10.0  # Default fallback value
                print(f"Calibration skipped, using default value: {self.pixels_per_mm:.2f} pixels per mm")
        
        print(f"Using calibration value: {self.pixels_per_mm:.2f} pixels per mm")
        
        # Try to load status display image
        try:
            self.status_image = PhotoImage(
                file=controller.relative_to_assets("main", "image_4.png")
            )
            self.status = self.canvas.create_image(
                745.0,
                645.0,
                image=self.status_image
            )
        except:
            # Fallback if image not found
            self.canvas.create_rectangle(545, 600, 945, 690, fill="#555555", outline="")
        
        # Create product count displays
        self.canvas.create_text(
            448.0,
            633.0,
            anchor="nw",
            text="Nut",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            816.0,
            633.0,
            anchor="nw",
            text="Bolt",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            622.0,
            633.0,
            anchor="nw",
            text="00",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            1021.0,
            633.0,
            anchor="nw",
            text="00",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Start updating the camera frame
        self.update_camera_frame()

    def update_camera_frame(self):
        if self.cam is not None:
            frame = ds.capture_frame(self.cam)
            if frame is not None:
                # Perform object detection with YOLO
                with torch.no_grad():  # Disable gradient calculation for inference
                    results = self.model(frame)[0]
                
                # Draw detection results on the frame
                threshold = 0.45  # Confidence threshold
                for r in results.boxes.data.tolist():
                    x1, y1, x2, y2, confidence, class_id = r
                    
                    if confidence > threshold:
                        # Get class name
                        class_name = results.names[int(class_id)]
                        
                        # Calculate size if calibration is available
                        width_pixels = x2 - x1
                        height_pixels = y2 - y1
                        if self.pixels_per_mm > 0:
                            width_mm = width_pixels / self.pixels_per_mm
                            height_mm = height_pixels / self.pixels_per_mm
                            size_text = f"{width_mm:.1f}x{height_mm:.1f}mm"
                        else:
                            size_text = f"{width_pixels:.1f}x{height_pixels:.1f}px"
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        
                        # Draw label with confidence and size
                        label = f"{class_name} {confidence:.2f} {size_text}"
                        cv2.putText(frame, label, (int(x1), int(y1) - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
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

    def on_close(self):
        if self.cam is not None:
            self.cam.EndAcquisition()
            self.cam.DeInit()
            self.cam_list.Clear()
            self.system.ReleaseInstance()

class SpecificationFrame(BaseFrame):
    """Product specification frame (based on gui1.py)"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Create specification title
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
        
        # Try to load product selection image
        try:
            self.product_image = PhotoImage(
                file=controller.relative_to_assets("specification", "image_3.png")
            )
            self.product = self.canvas.create_image(
                550.0,
                245.0,
                image=self.product_image
            )
        except:
            # Fallback if image not found
            self.canvas.create_rectangle(450, 225, 650, 265, fill="#555555", outline="")
        
        self.canvas.create_text(
            455.0,
            234.0,
            anchor="nw",
            text="Nut",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Try to load product dropdown button
        try:
            self.product_dropdown_image = PhotoImage(
                file=controller.relative_to_assets("specification", "image_5.png")
            )
            self.product_dropdown = self.canvas.create_image(
                640.5,
                245.0,
                image=self.product_dropdown_image
            )
        except:
            pass
        
        # Size selection section
        self.canvas.create_text(
            428.0,
            350.0,
            anchor="nw",
            text="Select the size",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Try to load size selection image
        try:
            self.size_image = PhotoImage(
                file=controller.relative_to_assets("specification", "image_4.png")
            )
            self.size = self.canvas.create_image(
                550.0,
                415.0,
                image=self.size_image
            )
        except:
            # Fallback if image not found
            self.canvas.create_rectangle(450, 395, 650, 435, fill="#555555", outline="")
        
        self.canvas.create_text(
            455.0,
            404.0,
            anchor="nw",
            text="00.0 mm",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        # Try to load size dropdown button
        try:
            self.size_dropdown_image = PhotoImage(
                file=controller.relative_to_assets("specification", "image_6.png")
            )
            self.size_dropdown = self.canvas.create_image(
                640.5,
                415.0,
                image=self.size_dropdown_image
            )
        except:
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

class LogsFrame(BaseFrame):
    """Logs frame (based on gui4.py)"""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Create log display area
        self.log_text = Text(
            self,
            width=50,
            height=20,
            font=("Montserrat Medium", 12),
            bg="#333333",
            fg="#FFFFFF",
            bd=0
        )
        self.log_text.place(x=400, y=150)
        self.log_text.insert("end", "System started\n")
        self.log_text.insert("end", "Camera initialized\n")
        self.log_text.insert("end", "Loading measurement settings\n")
        self.log_text.insert("end", "Calibration parameters loaded\n")
        self.log_text.insert("end", "Ready to detect objects\n")
        self.log_text.insert("end", "Detected Nut - 10mm\n")
        self.log_text.insert("end", "Detected Bolt - 8mm\n")
        self.log_text.config(state='disabled')  # Make read-only
        
        # Try to load status display image
        try:
            self.status_image = PhotoImage(
                file=controller.relative_to_assets("logs", "image_4.png")
            )
            self.status = self.canvas.create_image(
                745.0,
                645.0,
                image=self.status_image
            )
        except:
            # Fallback if image not found
            self.canvas.create_rectangle(545, 600, 945, 690, fill="#555555", outline="")
        
        # Create product count displays
        self.canvas.create_text(
            448.0,
            633.0,
            anchor="nw",
            text="Nut",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            816.0,
            633.0,
            anchor="nw",
            text="Bolt",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            622.0,
            633.0,
            anchor="nw",
            text="00",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )
        
        self.canvas.create_text(
            1021.0,
            633.0,
            anchor="nw",
            text="00",
            fill="#FFFFFF",
            font=("Montserrat Medium", 18 * -1)
        )

if __name__ == "__main__":
    app = CVISApplication()
    app.mainloop()