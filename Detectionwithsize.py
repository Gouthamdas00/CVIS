# --- START OF FILE Detectionwithsize.py ---

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True' # Keep if needed for YOLO/torch
# Force PyTorch to use CPU only before importing anything (Good practice)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Import PySpin carefully
try:
    import PySpin
except ImportError:
    PySpin = None
    # No print here, handled in main app

import cv2
import numpy as np
# import time # Not needed here anymore
# import roi # Not needed here anymore

# Keep this as the reference implementation for initializing the camera
def initialize_camera():
    """Initialize FLIR camera using PySpin. Returns (cam, system, cam_list) or (None, None, None)."""
    if PySpin is None:
        print("PySpin not available in Detectionwithsize.initialize_camera")
        return None, None, None

    system = None
    cam_list = None
    cam = None
    try:
        system = PySpin.System.GetInstance()
        cam_list = system.GetCameras()
        num_cameras = cam_list.GetSize()

        if num_cameras == 0:
            print("Detectionwithsize: No FLIR cameras detected.")
            if cam_list: cam_list.Clear()
            if system: system.ReleaseInstance()
            return None, None, None

        print(f"Detectionwithsize: Found {num_cameras} camera(s). Using index 0.")
        cam = cam_list.GetByIndex(0)
        cam.Init() # Initialize camera

        # --- Configure Camera ---
        try:
            node_map = cam.GetNodeMap()
            # Set Acquisition Mode Continuous
            node_acq_mode = PySpin.CEnumerationPtr(node_map.GetNode('AcquisitionMode'))
            if PySpin.IsAvailable(node_acq_mode) and PySpin.IsWritable(node_acq_mode):
                node_acq_mode_continuous = node_acq_mode.GetEntryByName('Continuous')
                if PySpin.IsAvailable(node_acq_mode_continuous) and PySpin.IsReadable(node_acq_mode_continuous):
                    node_acq_mode.SetIntValue(node_acq_mode_continuous.GetValue())
                    print("Acquisition mode set to Continuous.")

            # Try setting Pixel Format (more robust)
            node_pixel_format = PySpin.CEnumerationPtr(node_map.GetNode('PixelFormat'))
            if PySpin.IsAvailable(node_pixel_format) and PySpin.IsWritable(node_pixel_format):
                # Prefer RGB8 if available for direct use with OpenCV/PIL
                node_pixel_format_rgb8 = PySpin.CEnumEntryPtr(node_pixel_format.GetEntryByName('RGB8Packed')) # Some FLIR models use RGB8Packed
                if not PySpin.IsAvailable(node_pixel_format_rgb8) or not PySpin.IsReadable(node_pixel_format_rgb8):
                    node_pixel_format_rgb8 = PySpin.CEnumEntryPtr(node_pixel_format.GetEntryByName('RGB8'))

                if PySpin.IsAvailable(node_pixel_format_rgb8) and PySpin.IsReadable(node_pixel_format_rgb8):
                    node_pixel_format.SetIntValue(node_pixel_format_rgb8.GetValue())
                    print("Pixel format set to RGB8 (or Packed).")
                else:
                    # Fallback: Try BayerRG8 if RGB8 not found (requires debayering later)
                    node_pixel_format_bayerRG8 = PySpin.CEnumEntryPtr(node_pixel_format.GetEntryByName('BayerRG8'))
                    if PySpin.IsAvailable(node_pixel_format_bayerRG8) and PySpin.IsReadable(node_pixel_format_bayerRG8):
                         node_pixel_format.SetIntValue(node_pixel_format_bayerRG8.GetValue())
                         print("Pixel format set to BayerRG8 (requires debayering).")
                    else:
                         # Add more fallbacks if needed (e.g., BayerGB8, Mono8)
                         node_pixel_format_mono8 = PySpin.CEnumEntryPtr(node_pixel_format.GetEntryByName('Mono8'))
                         if PySpin.IsAvailable(node_pixel_format_mono8) and PySpin.IsReadable(node_pixel_format_mono8):
                             node_pixel_format.SetIntValue(node_pixel_format_mono8.GetValue())
                             print("Pixel format set to Mono8.")
                         else:
                            print("Could not set pixel format to RGB8, BayerRG8 or Mono8. Using default.")

            # Optional: Disable Trigger Mode if necessary
            # node_trigger_mode = PySpin.CEnumerationPtr(node_map.GetNode('TriggerMode'))
            # if PySpin.IsAvailable(node_trigger_mode) and PySpin.IsWritable(node_trigger_mode):
            #     node_trigger_mode_off = node_trigger_mode.GetEntryByName('Off')
            #     if PySpin.IsAvailable(node_trigger_mode_off) and PySpin.IsReadable(node_trigger_mode_off):
            #         node_trigger_mode.SetIntValue(node_trigger_mode_off.GetValue())
            #         print("Trigger mode set to Off.")

            # --- Safely Print Current Pixel Format (Fix for Error 1) ---
            try:
                current_format_entry = PySpin.CEnumEntryPtr(node_pixel_format.GetCurrentEntry()) # Cast to specific type
                # Use PySpin helper functions for safer checks
                if PySpin.IsAvailable(current_format_entry) and PySpin.IsReadable(current_format_entry):
                    print(f"Current pixel format: {current_format_entry.GetSymbolic()}")
                else:
                    print("Could not read current pixel format (entry not available/readable).")
            except PySpin.SpinnakerException as e:
                 print(f"Spinnaker error getting current pixel format symbolic: {e}")
            except AttributeError:
                 print("AttributeError getting current pixel format (maybe GetCurrentEntry returned None or unexpected type).")
            # --- End Safely Print ---


        except PySpin.SpinnakerException as spin_ex:
            print(f"Spinnaker Exception during camera configuration: {spin_ex}")
        except Exception as e:
            print(f"General Error during camera configuration: {e}")
            # If the error was "'IEnumEntry' object has no attribute 'IsReadable'", this means
            # the PySpin check functions might not be working as expected, or the object type is different.
            # We caught it above now, so the program should continue.
        # --- End Configuration ---

        cam.BeginAcquisition() # Start acquisition
        print("Detectionwithsize: FLIR Camera Initialized and Acquisition Started.")
        return cam, system, cam_list

    except PySpin.SpinnakerException as spin_ex:
        print(f"Spinnaker Error during initialization: {spin_ex}")
        if cam: cam.DeInit()
        if cam_list: cam_list.Clear()
        if system: system.ReleaseInstance()
        return None, None, None
    except Exception as e:
        print(f"General Error during initialization: {e}")
        if cam: cam.DeInit()
        if cam_list: cam_list.Clear()
        if system: system.ReleaseInstance()
        return None, None, None


# Keep this as the reference implementation for capturing frames
def capture_frame(cam):
    """Capture and convert frame from FLIR camera. Returns BGR frame or None."""
    if cam is None or not cam.IsValid():
        # print("DEBUG capture_frame: Camera object is None or invalid.") # DEBUG
        return None
    if not cam.IsStreaming():
        # print("DEBUG capture_frame: Camera is not streaming.") # DEBUG
        return None

    try:
        image_result = cam.GetNextImage(1000) # Timeout 1000ms

        if image_result.IsIncomplete():
            status = image_result.GetImageStatus()
            # print(f"DEBUG capture_frame: Image incomplete. Status: {status} ({PySpin.ImageStatus_Name[status]})") # DEBUG
            image_result.Release()
            return None

        # --- NEW CONVERSION LOGIC (Fix for Error 2) ---
        frame = None
        try:
            pixel_format = image_result.GetPixelFormat()
            pixel_format_name = image_result.GetPixelFormatName()
            # print(f"DEBUG capture_frame: Captured format: {pixel_format_name} ({pixel_format})") # DEBUG - Can be noisy

            # Get the image data as a NumPy array FIRST
            # This is crucial for newer PySpin versions
            frame_data = image_result.GetNDArray()
            if frame_data is None:
                print("ERROR capture_frame: GetNDArray() returned None.")
                image_result.Release()
                return None

            # Now perform color conversion using OpenCV based on the pixel format
            if pixel_format == PySpin.PixelFormat_RGB8Packed or pixel_format == PySpin.PixelFormat_RGB8:
                # print("DEBUG capture_frame: Converting RGB8/Packed to BGR...") # DEBUG - Noisy
                frame = cv2.cvtColor(frame_data, cv2.COLOR_RGB2BGR)
            elif pixel_format == PySpin.PixelFormat_BGR8: # If camera outputs BGR directly
                 # print("DEBUG capture_frame: Format is BGR8 (no conversion needed).") # DEBUG - Noisy
                 frame = frame_data # No conversion needed
            elif pixel_format == PySpin.PixelFormat_BayerRG8:
                # print("DEBUG capture_frame: Converting BayerRG8 to BGR...") # DEBUG - Noisy
                frame = cv2.cvtColor(frame_data, cv2.COLOR_BayerRG2BGR)
            elif pixel_format == PySpin.PixelFormat_BayerGB8:
                # print("DEBUG capture_frame: Converting BayerGB8 to BGR...") # DEBUG - Noisy
                frame = cv2.cvtColor(frame_data, cv2.COLOR_BayerGB2BGR)
            elif pixel_format == PySpin.PixelFormat_BayerGR8:
                # print("DEBUG capture_frame: Converting BayerGR8 to BGR...") # DEBUG - Noisy
                frame = cv2.cvtColor(frame_data, cv2.COLOR_BayerGR2BGR)
            elif pixel_format == PySpin.PixelFormat_BayerBG8:
                 # print("DEBUG capture_frame: Converting BayerBG8 to BGR...") # DEBUG - Noisy
                 frame = cv2.cvtColor(frame_data, cv2.COLOR_BayerBG2BGR)
            elif pixel_format == PySpin.PixelFormat_Mono8:
                # print("DEBUG capture_frame: Converting Mono8 to BGR...") # DEBUG - Noisy
                frame = cv2.cvtColor(frame_data, cv2.COLOR_GRAY2BGR)
            # Add other formats like YUV if needed
            # elif pixel_format == PySpin.PixelFormat_YUV422Packed: # Example
            #     print("DEBUG capture_frame: Converting YUV422Packed to BGR...") # DEBUG
            #     frame = cv2.cvtColor(frame_data, cv2.COLOR_YUV2BGR_YUYV) # Check correct YUV code
            else:
                print(f"WARNING capture_frame: Unsupported pixel format {pixel_format_name}. Cannot convert to BGR.")
                # Decide what to do: return None or raw frame_data? Returning None for consistency.
                image_result.Release()
                return None

        except cv2.error as cv_err:
             print(f"ERROR capture_frame: OpenCV conversion failed: {cv_err}")
             frame = None # Ensure frame is None on error
        except Exception as conv_e:
             print(f"ERROR capture_frame: Unexpected error during GetNDArray/conversion: {conv_e}")
             frame = None # Ensure frame is None on error
        # --- End NEW CONVERSION LOGIC ---

        image_result.Release() # Release the PySpin image object

        if frame is not None:
            # print(f"DEBUG capture_frame: Conversion successful. Frame shape: {frame.shape}, dtype: {frame.dtype}") # DEBUG - Noisy
            return frame.copy() # Return a copy
        else:
            # Error message already printed above if conversion failed
            # print("ERROR capture_frame: Frame is None after conversion attempt.") # DEBUG
            return None

    except PySpin.SpinnakerException as ex:
        if ex.errorcode == -1011: # SPINNAKER_ERR_TIMEOUT
             # print("DEBUG capture_frame: GetNextImage timed out (-1011).") # DEBUG - Can be noisy
             pass # Timeout is expected sometimes, don't flood logs
        else:
            print(f"ERROR capture_frame SpinnakerException: {ex} (Code: {ex.errorcode})") # Log other Spinnaker errors
        return None
    except Exception as e:
         print(f"ERROR capture_frame Unexpected error: {e}") # DEBUG
         import traceback
         traceback.print_exc() # Print full traceback for unexpected errors
         return None

# REMOVED: main() function - No longer needed for standalone execution

# --- END OF FILE Detectionwithsize.py ---