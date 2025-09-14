'''import cv2
import numpy as np
import time
import json
import os
import PySpin  # FLIR Spinnaker SDK
import roi  # Import the roi module

SIZE_CONFIG_FILE = "size_config.json"

def initialize_flir_camera():
    """Initialize FLIR camera using PySpin"""
    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    if cam_list.GetSize() == 0:
        print("No FLIR cameras detected.")
        system.ReleaseInstance()
        return None, None, None
    
    cam = cam_list.GetByIndex(0)
    cam.Init()
    
    # Configure camera for color acquisition
    try:
        node_map = cam.GetNodeMap()
        pixel_format_node = PySpin.CEnumerationPtr(node_map.GetNode('PixelFormat'))
        if pixel_format_node and pixel_format_node.IsWritable():
            color_formats = ['RGB8', 'YUV422_8', 'YCbCr422_8', 'BayerRG8', 'BayerGB8', 'BayerBG8', 'BayerGR8']
            for format_name in color_formats:
                try:
                    format_entry = pixel_format_node.GetEntryByName(format_name)
                    if format_entry and format_entry.IsReadable():
                        pixel_format_node.SetIntValue(format_entry.GetValue())
                        print(f"Camera set to {format_name} format")
                        break
                except PySpin.SpinnakerException:
                    continue
    except Exception as e:
        print(f"Error configuring camera: {e}")
    
    cam.BeginAcquisition()
    return cam, system, cam_list

def capture_flir_frame(cam):
    """Capture and convert frame from FLIR camera"""
    try:
        image_result = cam.GetNextImage(1000)
        if image_result.IsIncomplete():
            print(f"Image incomplete with status {image_result.GetImageStatus()}")
            return None

        frame = image_result.GetNDArray()
        pixel_format_name = image_result.GetPixelFormatName()
        
        # Convert based on pixel format
        if pixel_format_name == 'RGB8':
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif pixel_format_name in ['YUV422_8', 'YCbCr422_8']:
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR)
        elif 'Bayer' in pixel_format_name:
            if 'BayerRG' in pixel_format_name:
                frame = cv2.cvtColor(frame, cv2.COLOR_BayerRG2BGR)
            elif 'BayerGB' in pixel_format_name:
                frame = cv2.cvtColor(frame, cv2.COLOR_BayerGB2BGR)
            elif 'BayerGR' in pixel_format_name:
                frame = cv2.cvtColor(frame, cv2.COLOR_BayerGR2BGR)
            elif 'BayerBG' in pixel_format_name:
                frame = cv2.cvtColor(frame, cv2.COLOR_BayerBG2BGR)
        elif len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        image_result.Release()
        return frame
    except PySpin.SpinnakerException as ex:
        print(f"Error: {ex}")
        return None

def load_calibration_config():
    """Load calibration value from JSON file if available"""
    if os.path.exists(SIZE_CONFIG_FILE):
        try:
            with open(SIZE_CONFIG_FILE, "r") as f:
                config = json.load(f)
            print(f"Loaded calibration value from {SIZE_CONFIG_FILE}")
            return config.get("pixels_per_mm", 10.0)
        except Exception as e:
            print(f"Error loading calibration config: {e}")
    return 10.0  # Default fallback

def save_calibration_config(pixels_per_mm):
    """Save the calibration value to a JSON file"""
    config = {"pixels_per_mm": pixels_per_mm}
    try:
        with open(SIZE_CONFIG_FILE, "w") as f:
            json.dump(config, f)
        print(f"Calibration value saved to {SIZE_CONFIG_FILE}: {pixels_per_mm}")
    except Exception as e:
        print(f"Error saving calibration config: {e}")

def enhance_image(img):
    """Pre-process the image to better detect edges"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    return blurred

def calculate_size(img, bbox, pixels_per_mm=None):
    """Calculate object size in millimeters"""
    if pixels_per_mm is None:
        pixels_per_mm = load_calibration_config()

    x1, y1, x2, y2 = [int(coord) for coord in bbox[:4]]
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return 0, 0
        
    processed = enhance_image(roi)
    height_px = y2 - y1
    width_px = x2 - x1
    
    width_mm = width_px / pixels_per_mm
    height_mm = height_px / pixels_per_mm
    
    return width_mm, height_mm

def calibrate_system(cam, known_size_mm=150.0):
    """Calibrate using a reference object of known size with FLIR camera"""
    print(f"CALIBRATION MODE: Place a reference object of exactly {known_size_mm}mm width")
    print("Press 'c' to capture calibration image or 'q' to skip calibration")
    
    # Load existing ROI configuration
    roi_config = roi.load_roi_config()
    if roi_config is None:
        print("No ROI configuration found. Please select ROI first.")
        roi_config = roi.select_roi(cap=cv2.VideoCapture(0))
    
    pixels_per_mm = load_calibration_config()
    
    while True:
        frame = capture_flir_frame(cam)
        if frame is None:
            continue
        
        # Apply perspective correction to ROI
        warped_roi, transform_matrix = roi.warp_frame(frame, roi_config)
        
        height, width = warped_roi.shape[:2]
        cv2.putText(warped_roi, "Place reference object and press 'c'", (30, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow('Calibration', warped_roi)
        
        key = cv2.waitKey(1)
        if key == ord('c'):
            print("Click and drag to measure reference object")
            temp_frame = warped_roi.copy()
            ref_points = []
            
            def mouse_callback(event, x, y, flags, param):
                nonlocal temp_frame, ref_points, pixels_per_mm
                if event == cv2.EVENT_LBUTTONDOWN:
                    ref_points = [(x, y)]
                    temp_frame = warped_roi.copy()
                elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON and ref_points:
                    temp_frame = warped_roi.copy()
                    cv2.line(temp_frame, ref_points[0], (x, y), (0, 255, 0), 2)
                elif event == cv2.EVENT_LBUTTONUP and ref_points:
                    ref_points.append((x, y))
                    cv2.line(temp_frame, ref_points[0], ref_points[1], (0, 255, 0), 2)
                    
                    distance_px = np.sqrt((ref_points[1][0] - ref_points[0][0])**2 + 
                                          (ref_points[1][1] - ref_points[0][1])**2)
                    
                    if distance_px > 0:
                        pixels_per_mm = distance_px / known_size_mm
                        cv2.putText(temp_frame, f"Calibration: {pixels_per_mm:.2f} px/mm", 
                                    (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            cv2.setMouseCallback('Calibration', mouse_callback)
            
            while len(ref_points) < 2:
                cv2.imshow('Calibration', temp_frame)
                if cv2.waitKey(1) == ord('q'):
                    break
            
            if len(ref_points) == 2:
                distance_px = np.sqrt((ref_points[1][0] - ref_points[0][0])**2 + 
                                      (ref_points[1][1] - ref_points[0][1])**2)
                pixels_per_mm = distance_px / known_size_mm
                print(f"System calibrated: {pixels_per_mm:.2f} pixels per mm")
                save_calibration_config(pixels_per_mm)
                break
        
        elif key == ord('q'):
            break
    
    cv2.destroyWindow('Calibration')
    return pixels_per_mm

def main():
    """Main function for FLIR camera size measurement"""
    # Initialize FLIR camera
    camera_resources = initialize_flir_camera()
    if camera_resources[0] is None:
        print("Failed to initialize FLIR camera")
        return
        
    cam, system, cam_list = camera_resources
    
    # Load existing ROI configuration
    roi_config = roi.load_roi_config()
    if roi_config is None:
        print("No ROI configuration found. Please select ROI first.")
        roi_config = roi.select_roi(cap=cv2.VideoCapture(0))
    
    try:
        # Calibrate or load existing calibration
        pixels_per_mm = calibrate_system(cam)
        print(f"Using calibration value: {pixels_per_mm:.2f} pixels per mm")
        
        # Main measurement loop
        while True:
            frame = capture_flir_frame(cam)
            if frame is None:
                continue
            
            # Apply perspective correction to ROI
            warped_roi, transform_matrix = roi.warp_frame(frame, roi_config)
            
            # Create a test bounding box in the center (for demonstration)
            height, width = warped_roi.shape[:2]
            center_x, center_y = width // 2, height // 2
            box_width, box_height = width // 4, height // 4
            bbox = [center_x - box_width//2, center_y - box_height//2, 
                    center_x + box_width//2, center_y + box_height//2]
            
            # Draw the test bounding box
            cv2.rectangle(warped_roi, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Calculate and display size
            obj_width, obj_height = calculate_size(warped_roi, bbox, pixels_per_mm)
            label = f"Size: {obj_width:.1f}x{obj_height:.1f}mm"
            cv2.putText(warped_roi, label, (bbox[0], bbox[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(warped_roi, f"Calibration: {pixels_per_mm:.2f} px/mm", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.imshow("FLIR Size Measurement", warped_roi)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                pixels_per_mm = calibrate_system(cam)
                
    finally:
        # Clean up resources
        cv2.destroyAllWindows()
        if cam is not None and cam.IsStreaming():
            cam.EndAcquisition()
        if cam is not None:
            cam.DeInit()
        if cam_list is not None:
            cam_list.Clear()
        if system is not None:
            system.ReleaseInstance()

if __name__ == "__main__":
    main()'''

# --- START OF FILE Size.py ---

import cv2
import numpy as np
# import time # No longer needed here
import json
import os
# import PySpin # No longer needed here
# import roi  # roi import might not be needed here anymore

from pathlib import Path # Use Pathlib

SIZE_CONFIG_FILE = Path(__file__).parent / "size_config.json" # Use Path object

# REMOVED: initialize_flir_camera() - Handled centrally
# REMOVED: capture_flir_frame() - Handled centrally
# REMOVED: calibrate_system() - Logic integrated into CalibrationFrame2

def load_calibration_config():
    """Load calibration value (pixels_per_mm) from JSON file if available."""
    if SIZE_CONFIG_FILE.exists():
        try:
            with open(SIZE_CONFIG_FILE, "r") as f:
                config = json.load(f)
                value = config.get("pixels_per_mm")
                if isinstance(value, (int, float)) and value > 0:
                     # print(f"Loaded calibration value from {SIZE_CONFIG_FILE}")
                     return float(value)
                else:
                     print(f"Warning: Invalid 'pixels_per_mm' value in {SIZE_CONFIG_FILE}.")
                     return None # Return None if invalid value
        except (json.JSONDecodeError, IOError, TypeError) as e:
            print(f"Error loading calibration config from {SIZE_CONFIG_FILE}: {e}")
    return None # Return None if file not found or error

def save_calibration_config(pixels_per_mm):
    """Save the calibration value (pixels_per_mm) to a JSON file."""
    if not isinstance(pixels_per_mm, (int, float)) or pixels_per_mm <= 0:
         print(f"Error: Invalid pixels_per_mm value for saving: {pixels_per_mm}")
         return False

    config = {"pixels_per_mm": float(pixels_per_mm)}
    try:
        with open(SIZE_CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=4) # Add indent
        print(f"Calibration value saved to {SIZE_CONFIG_FILE}: {pixels_per_mm:.3f}")
        return True
    except (IOError, TypeError) as e:
        print(f"Error saving calibration config to {SIZE_CONFIG_FILE}: {e}")
        return False

# Function enhance_image remains useful
def enhance_image(img):
    """Pre-process the image (grayscale, CLAHE, blur)"""
    if img is None or img.size == 0: return None
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif len(img.shape) == 2:
        gray = img # Already grayscale
    else:
        print("Warning: Unexpected image format in enhance_image.")
        return None

    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        return blurred
    except Exception as e:
        print(f"Error during image enhancement: {e}")
        return gray # Fallback to grayscale

# Function calculate_size remains useful
def calculate_size(img, bbox, pixels_per_mm):
    """
    Calculate object size in millimeters based on bounding box.
    Assumes img is the frame where bbox coordinates are valid (e.g., the warped frame).
    Returns (width_mm, height_mm) or (0, 0) on error.
    """
    if img is None or bbox is None or pixels_per_mm is None or pixels_per_mm <= 0:
        # print("Warning: Invalid input to calculate_size.")
        return 0, 0

    try:
        x1, y1, x2, y2 = [int(coord) for coord in bbox[:4]]

        # Basic check for valid coordinates relative to image dimensions
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x1 >= x2 or y1 >= y2: # Check if box has valid area
             # print("Warning: Bounding box has zero or negative size.")
             return 0, 0

        # We don't necessarily need the ROI or enhancement here,
        # just the pixel dimensions from the bounding box.
        width_px = x2 - x1
        height_px = y2 - y1

        width_mm = width_px / pixels_per_mm
        height_mm = height_px / pixels_per_mm

        return width_mm, height_mm

    except Exception as e:
        print(f"Error calculating size: {e}")
        return 0, 0


# REMOVED: main() block

# --- END OF FILE Size.py ---