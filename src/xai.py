import numpy as np
import cv2
import torch

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    HAS_GRAD_CAM = True
except ImportError:
    HAS_GRAD_CAM = False
    print("Warning: 'pytorch-gradcam' not found. XAI visualizations will be disabled.")

class WasteExplainer:
    """
    Explainable AI Module using Grad-CAM.
    Visualizes where the model is looking.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layers = [target_layer]
        self.cam = None
        if HAS_GRAD_CAM:
            self.cam = GradCAM(model=self.model, target_layers=self.target_layers)

    def explain(self, input_tensor, original_image):
        """
        Generates a Grad-CAM heatmap.
        """
        if not self.cam:
            return original_image # Return original image if XAI not available

        # Generate CAM
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=None)
        grayscale_cam = grayscale_cam[0, :]
        
        # Overlay heatmap on original image
        visualization = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
        
        return visualization
