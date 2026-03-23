import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_image_for_display(image_path):
    """
    Loads an image for display (RGB).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb

def normalize_image_for_cam(img_rgb):
    """
    Normalizes a float image (0-1) for Grad-CAM.
    """
    img_float = np.float32(img_rgb) / 255.0
    return img_float

def save_output_image(img_rgb, cam_overlay, output_path):
    """
    Saves the original image and CAM side-by-side or overlay.
    """
    # cam_overlay is RGB
    # Convert to BGR
    img_bgr = cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR)
    
    # Check if float and convert to uint8 [0, 255]
    if img_bgr.dtype == np.float32 or img_bgr.dtype == np.float64:
        img_bgr = (img_bgr * 255).astype(np.uint8)
        
    cv2.imwrite(output_path, img_bgr)
    print(f"Saved visualization to {output_path}")
