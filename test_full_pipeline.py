
import os
import torch
import numpy as np
import cv2
import uuid
from PIL import Image
from torchvision import transforms
import torchvision.models as models

from src.model import WasteClassifier
from src.reasoning import MaterialReasoner, DisposalReasoner
from src.ocr import OCRScanner
from src.xai import WasteExplainer
from src.imagenet_mapping import get_imagenet_label

def test_pipeline():
    print("--- Starting Pipeline Test ---")
    try:
        # Setup
        device = torch.device("cpu")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Init Modules
        print("Init Modules...")
        ocr_scanner = OCRScanner()
        material_reasoner = MaterialReasoner()
        disposal_reasoner = DisposalReasoner()
        
        # Init Models
        print("Init Expert...")
        expert_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        expert_model.eval()
        
        print("Init WasteModel...")
        model = WasteClassifier(num_classes=6)
        # Skip loading weights for test
        model.eval()
        
        # Mock Input
        print("Mock Input...")
        img = Image.new('RGB', (300, 300), color='red')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # 1. Predict
        print("Predicting...")
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        
        # 2. Expert
        print("Expert Check...")
        outputs_exp = expert_model(img_tensor)
        
        # 3. OCR
        print("OCR Check...")
        try:
            txt = ocr_scanner.scan_text(img)
            print(f"OCR Text: {txt}")
        except Exception as e:
            print(f"OCR Error: {e}")
            
        # 4. XAI
        print("XAI Check...")
        target_layer = model.model.layer4[-1]
        explainer = WasteExplainer(model, target_layer)
        
        img_resized = img.resize((224, 224))
        img_float = np.float32(img_resized) / 255.0
        
        print("Generating Heatmap...")
        heatmap = explainer.explain(img_tensor, img_float)
        print(f"Heatmap Shape: {heatmap.shape}, Type: {heatmap.dtype}")
        
        # 5. Save
        print("Saving Heatmap...")
        cv2.imwrite("test_heatmap.jpg", heatmap)
        print("Done!")
        
    except Exception as e:
        print(f"CRITICAL PIPELINE ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
