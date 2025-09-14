'''import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['KMP_AFFINITY'] = 'disabled'
import PySpin
import cv2
import numpy as np
import json

# File to store ROI coordinates
ROI_CONFIG_FILE = "roi_config.json"

def initialize_camera():
    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    if cam_list.GetSize() == 0:
        print("No FLIR cameras detected.")
        system.ReleaseInstance()
        return None, None, None
    
    cam = cam_list.GetByIndex(0)
    cam.Init()
    
    # Check if the camera is already streaming
    if not cam.IsStreaming():
        cam.BeginAcquisition()
        print("FLIR Camera Initialized and Acquisition Started")
    else:
        print("FLIR Camera is already streaming")
    
    return cam, system, cam_list

def capture_frame(cam):
    try:
        image_result = cam.GetNextImage(1000)  # Added timeout value of 1000ms
        if image_result.IsIncomplete():
            print(f"Image incomplete with status {image_result.GetImageStatus()}")
            return None

        frame = image_result.GetNDArray()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        image_result.Release()
        return frame
    except PySpin.SpinnakerException as ex:
        print(f"Error: {ex}")
        return None

def select_roi(cam=None, cap=None):
    """
    Select ROI on the frame. Can use either a FLIR camera or an OpenCV capture device.
    """
    print("ROI SELECTION: Click 4 points to define the conveyor belt region")
    
    # Capture a frame for selection
    frame = None
    if cam is not None:
        frame = capture_frame(cam)
    elif cap is not None and cap.isOpened():
        ret, frame = cap.read()
        
    if frame is None:
        print("Error: Could not read frame during ROI selection.")
        return None

    selection_frame = frame.copy()
    points = []

    def mouse_callback(event, x, y, flags, param):
        nonlocal points, selection_frame
        
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            selection_frame = frame.copy()
            
            for i, pt in enumerate(points):
                cv2.circle(selection_frame, pt, 5, (0, 255, 0), -1)
                cv2.putText(selection_frame, str(i+1), (pt[0]+10, pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if len(points) > 1:
                for i in range(len(points) - 1):
                    cv2.line(selection_frame, points[i], points[i+1], (0, 255, 0), 2)

                if len(points) == 4:
                    cv2.line(selection_frame, points[3], points[0], (0, 255, 0), 2)
                    cv2.putText(selection_frame, "Press ENTER to confirm or ESC to reset", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.namedWindow("Select Conveyor Belt Region")
    cv2.setMouseCallback("Select Conveyor Belt Region", mouse_callback)
    
    while True:
        cv2.imshow("Select Conveyor Belt Region", selection_frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 13 and len(points) == 4:  # ENTER key
            break
        elif key == 27:  # ESC key
            points = []
            selection_frame = frame.copy()

    cv2.destroyWindow("Select Conveyor Belt Region")
    
    if len(points) == 4:
        points_list = [(int(x), int(y)) for x, y in points]
        roi_config = {"points": points_list}
        with open(ROI_CONFIG_FILE, 'w') as f:
            json.dump(roi_config, f)
        print(f"ROI configuration saved to {ROI_CONFIG_FILE}")
        return roi_config

    return None

def load_roi_config():
    """
    Load ROI configuration from the saved JSON file.
    Returns None if configuration file doesn't exist.
    """
    if os.path.exists(ROI_CONFIG_FILE):
        try:
            with open(ROI_CONFIG_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Error loading ROI configuration: {e}")
            return None
    else:
        print(f"ROI configuration file {ROI_CONFIG_FILE} not found.")
        return None

def draw_roi(frame, roi_config):
    """
    Draw ROI polygon on the frame
    """
    if roi_config and 'points' in roi_config:
        points = roi_config['points']
        roi_frame = frame.copy()
        
        # Draw the polygon
        pts = np.array(points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(roi_frame, [pts], True, (0, 255, 0), 2)
        
        # Add corner numbers
        for i, pt in enumerate(points):
            cv2.circle(roi_frame, pt, 5, (0, 255, 0), -1)
            cv2.putText(roi_frame, str(i+1), (pt[0]+10, pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        return roi_frame
    return frame

def warp_frame(frame, roi_config):
    """
    Apply perspective transform to get a top-down view of the ROI
    """
    if roi_config and 'points' in roi_config:
        points = np.array(roi_config['points'], dtype=np.float32)
        
        # Get width and height of the ROI in the original image
        rect = cv2.minAreaRect(points.astype(np.int32))
        width, height = rect[1]
        
        # Ensure width is larger than height for a proper orientation
        if height > width:
            width, height = height, width
            
        # Define the destination points for the perspective transform
        dst_points = np.array([
            [0, 0],
            [width-1, 0],
            [width-1, height-1],
            [0, height-1]
        ], dtype=np.float32)
        
        # Get the perspective transform matrix
        transform_matrix = cv2.getPerspectiveTransform(points, dst_points)
        
        # Warp the image
        warped = cv2.warpPerspective(frame, transform_matrix, (int(width), int(height)))
        
        return warped, transform_matrix
    
    return frame, None

if __name__ == "__main__":
    # Initialize camera with proper acquisition
    cam, system, cam_list = initialize_camera()
    
    if cam is None:
        print("Failed to initialize camera")
        exit()

    try:
        print("\n== ROI CALIBRATION TOOL ==")
        print("Running roi.py directly - will force recalibration.")
        print("Select 4 points to define the conveyor belt region.")
        roi_config = select_roi(cam=cam)

        if roi_config:
            print("New ROI calibration saved successfully.")
        else:
            print("ROI calibration canceled or failed.")
    finally:
        # Clean up resources in correct order
        print("Cleaning up resources...")
        
        if cam is not None:
            try:
                # End acquisition before deinitializing
                if cam.IsStreaming():
                    cam.EndAcquisition()
                    print("Camera acquisition ended")
                
                cam.DeInit()
                print("Camera deinitialized")
            except Exception as e:
                print(f"Error deinitializing camera: {e}")
            
        if cam_list is not None:
            # Explicitly delete camera reference before clearing list
            del cam
            cam_list.Clear()
            print("Camera list cleared")
            
        if system is not None:
            try:
                system.ReleaseInstance()
                print("System instance released")
            except Exception as e:
                print(f"Error releasing system instance: {e}")
        
        cv2.destroyAllWindows()'''

# --- START OF FILE roi.py ---

import os
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'True' # Usually needed for YOLO/torch, keep if necessary
# os.environ['KMP_AFFINITY'] = 'disabled'
# import PySpin # No longer needed here
import cv2
import numpy as np
import json
from pathlib import Path # Use Pathlib

# File to store ROI coordinates
ROI_CONFIG_FILE = Path(__file__).parent / "roi_config.json" # Use Path object

# REMOVED: initialize_camera() - Now handled by CVISApplication/ds
# REMOVED: capture_frame() - Now handled by CVISApplication/ds
# REMOVED: select_roi() - Logic integrated into CalibrationFrame1

def load_roi_config():
    """
    Load ROI configuration from the saved JSON file.
    Returns None if configuration file doesn't exist or is invalid.
    """
    if ROI_CONFIG_FILE.exists():
        try:
            with open(ROI_CONFIG_FILE, 'r') as f:
                config = json.load(f)
                # Basic validation: check if 'points' key exists and has 4 points
                if isinstance(config, dict) and 'points' in config and isinstance(config['points'], list) and len(config['points']) == 4:
                     # Further check if points are lists/tuples of numbers (optional)
                     if all(isinstance(p, list) and len(p) == 2 and all(isinstance(coord, (int, float)) for coord in p) for p in config['points']):
                          return config
                     else:
                          print(f"Warning: Invalid point format in {ROI_CONFIG_FILE}. Ignoring.")
                          return None
                else:
                     print(f"Warning: Invalid structure in {ROI_CONFIG_FILE}. Ignoring.")
                     return None
        except (json.JSONDecodeError, IOError, TypeError) as e:
            print(f"Error loading ROI configuration from {ROI_CONFIG_FILE}: {e}")
            return None
    else:
        # print(f"ROI configuration file {ROI_CONFIG_FILE} not found.") # Less verbose
        return None

def save_roi_config(roi_config):
    """
    Save the ROI configuration dictionary to the JSON file.
    """
    if not roi_config or 'points' not in roi_config:
         print("Error: Invalid ROI config provided for saving.")
         return False
    try:
        with open(ROI_CONFIG_FILE, 'w') as f:
            json.dump(roi_config, f, indent=4) # Add indent for readability
        print(f"ROI configuration saved to {ROI_CONFIG_FILE}")
        return True
    except (IOError, TypeError) as e:
        print(f"Error saving ROI configuration to {ROI_CONFIG_FILE}: {e}")
        return False


def draw_roi(frame, roi_config):
    """
    Draw ROI polygon on the frame. (Can still be useful for debugging/display)
    """
    if roi_config and 'points' in roi_config:
        points = roi_config['points']
        # Check if points are valid before drawing
        if isinstance(points, list) and len(points) == 4:
             try:
                 roi_frame = frame.copy()
                 # Draw the polygon
                 pts = np.array(points, np.int32)
                 pts = pts.reshape((-1, 1, 2))
                 cv2.polylines(roi_frame, [pts], True, (0, 255, 0), 2)
                 # Add corner numbers (optional)
                 # for i, pt in enumerate(points):
                 #     cv2.circle(roi_frame, tuple(map(int, pt)), 5, (0, 255, 0), -1)
                 #     cv2.putText(roi_frame, str(i+1), (int(pt[0])+10, int(pt[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                 return roi_frame
             except Exception as e:
                 print(f"Error drawing ROI: {e}")
                 return frame # Return original on error
        else:
            print("Warning: Invalid points in roi_config for drawing.")
            return frame # Return original if points are invalid
    return frame # Return original if no config


def warp_frame(frame, roi_config):
    """
    Apply perspective transform to get a top-down view of the ROI.
    Returns (warped_image, transform_matrix) or (None, None) on failure.
    """
    if frame is None:
        print("Error: Cannot warp a None frame.")
        return None, None
    if not roi_config or 'points' not in roi_config:
        # print("Warning: No ROI config provided for warping.") # Can be noisy
        return frame, None # Return original frame if no ROI

    points = roi_config['points']
    if not isinstance(points, list) or len(points) != 4:
         print("Error: Invalid points in roi_config for warping.")
         return frame, None # Return original frame


    try:
        np_points = np.array(points, dtype=np.float32)

        # Calculate width and height for the destination image
        # Use distance between points for better width/height calculation
        width_a = np.linalg.norm(np_points[0] - np_points[1]) # Top edge
        width_b = np.linalg.norm(np_points[3] - np_points[2]) # Bottom edge
        max_width = max(int(width_a), int(width_b))

        height_a = np.linalg.norm(np_points[0] - np_points[3]) # Left edge
        height_b = np.linalg.norm(np_points[1] - np_points[2]) # Right edge
        max_height = max(int(height_a), int(height_b))

        if max_width <= 0 or max_height <= 0:
            print("Error: Calculated warped dimensions are invalid.")
            return None, None

        # Define the destination points for the perspective transform
        # Ensure consistent orientation (e.g., width > height if desired)
        # If you want a specific orientation, you might need to swap width/height
        # and adjust dst_points accordingly. Here we use calculated max dimensions.
        dst_points = np.array([
            [0, 0],                     # Top-left
            [max_width - 1, 0],         # Top-right
            [max_width - 1, max_height - 1], # Bottom-right
            [0, max_height - 1]         # Bottom-left
        ], dtype=np.float32)

        # Get the perspective transform matrix
        transform_matrix = cv2.getPerspectiveTransform(np_points, dst_points)

        # Warp the image
        warped = cv2.warpPerspective(frame, transform_matrix, (max_width, max_height))

        return warped, transform_matrix

    except Exception as e:
        print(f"Error during perspective transform: {e}")
        return None, None # Return None on error

# REMOVED: main() block - No longer needed for standalone execution in this context

# --- END OF FILE roi.py ---