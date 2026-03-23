import os
import json
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
print(f"DEBUG: API Key present: {bool(api_key)}")
if api_key:
    print(f"DEBUG: API Key length: {len(api_key)}")
    print(f"DEBUG: API Key start: {api_key[:4]}...")

import torch
import torchvision.transforms as transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template, url_for
import torchvision.models as models
import numpy as np
import cv2
import uuid
import logging
import pytesseract

from src.model import WasteClassifier
from src.reasoning import MaterialReasoner, DisposalReasoner
from src.ocr import OCRScanner
from src.xai import WasteExplainer
from src.imagenet_mapping import get_imagenet_label
from src.gemini_agent import GeminiAgent

# Setup App
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Device Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

classes = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']

# --- Modules ---
ocr_scanner = OCRScanner() # Will warn if Tesseract missing
material_reasoner = MaterialReasoner()
disposal_reasoner = DisposalReasoner()
gemini_agent = GeminiAgent()

# --- Models ---
# --- Models ---
print("Initializing Waste Model...")

# Load Classes Dynamically
classes_file = "classes.json"
if os.path.exists(classes_file):
    with open(classes_file, 'r') as f:
        classes = json.load(f)
        print(f"Loaded classes from {classes_file}: {classes}")
else:
    print("Warning: classes.json not found. Using default 6 classes.")
    classes = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']

# --- Model Initialization Logic ---
def init_model(num_classes):
    """Loads the best available model (EfficientNet > ResNet > Untrained)"""
    
    # Priority 1: EfficientNet
    eff_path = "models/efficientnet_b0_wastesense.pth"
    if os.path.exists(eff_path):
        print(f"✅ Loading EfficientNet-B0 from {eff_path}")
        model = WasteClassifier(num_classes=num_classes, model_name='efficientnet_b0')
        try:
            model.load_state_dict(torch.load(eff_path, map_location=device))
            return model
        except Exception as e:
            print(f"❌ Failed to load EfficientNet weights: {e}")

    # Priority 2: Standard ResNet
    resnet_path = "model.pth"
    if os.path.exists(resnet_path):
        print(f"✅ Loading ResNet18 from {resnet_path}")
        model = WasteClassifier(num_classes=num_classes, model_name='resnet18')
        try:
            model.load_state_dict(torch.load(resnet_path, map_location=device))
            return model
        except Exception as e:
           print(f"❌ Failed to load ResNet weights: {e}")

    # Fallback: Untrained ResNet (Standard ImageNet)
    print("⚠️ No custom weights found. Using standard ResNet18 (ImageNet).")
    return WasteClassifier(num_classes=num_classes, model_name='resnet18')

model = init_model(len(classes))
model.to(device)
model.eval()

# --- Expert Model (ImageNet) ---
print("Initializing Expert Model (ImageNet)...")
expert_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
expert_model.to(device)
expert_model.eval()

@app.route('/')
def index():
    return render_template('index.html')

# --- Helper: Remove Black Borders (Smart Crop) ---
def remove_black_borders(img):
    try:
        # Convert to numpy
        img_np = np.array(img)
        # Convert to grayscale
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        # Threshold to separate black borders
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the largest contour (the actual image)
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            # Crop if the area is significant
            if w > 50 and h > 50:
                print(f"Smart Crop: keeping region {x},{y},{w},{h}")
                return img.crop((x, y, x+w, y+h))
    except Exception as e:
        print(f"Smart Crop Error: {e}")
    return img

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        print("DEBUG: Processing Request")
        # Preprocess
        # Reset file pointer if needed or just open directly
        img = Image.open(file).convert('RGB')
        
        # APPLY SMART CROP to remove black screenshot borders
        img = remove_black_borders(img)
        
        print("DEBUG: Image Loaded")
        
        # 1. Main Model Prediction
        img_tensor = transform(img).unsqueeze(0).to(device)
        print("DEBUG: Tensor Prepared")
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            class_name = classes[predicted.item()]
            conf_score = confidence.item()
            print(f"DEBUG: Main Pred: {class_name}")
            
            # 2. Expert Model Check (ImageNet)
            expert_outputs = expert_model(img_tensor)
            expert_probs = torch.nn.functional.softmax(expert_outputs, dim=1)
            expert_conf, expert_pred = torch.max(expert_probs, 1)
            expert_idx = expert_pred.item()
            print(f"DEBUG: Expert ID: {expert_idx}")
            
            # Check mapping
            fallback_label = get_imagenet_label(expert_idx)
            
            # HYBRID LOGIC: Override if Expert maps to a known waste type
            if fallback_label:
                print(f"DEBUG: Override -> {fallback_label}")
                class_name = fallback_label
                if expert_conf.item() > conf_score:
                     conf_score = expert_conf.item()

        # OCR Execution
        ocr_text = "None"
        ocr_keywords = []
        try:
             # Just strict check to avoid confusion
             print("DEBUG: Starting OCR")
             ocr_text = ocr_scanner.scan_text(img)
             ocr_keywords = ocr_scanner.extract_keywords(ocr_text)
             print(f"OCR found: {ocr_keywords}")
        except Exception as e:
             print(f"OCR Failed (Ignored): {e}")

        # Reasoning
        print("DEBUG: Reasoning")
        material_info = material_reasoner.infer_material(class_name, ocr_keywords)
        action_info = disposal_reasoner.determine_disposal(material_info, conf_score)

        # XAI (Grad-CAM)
        heatmap_filename = f"heatmap_{uuid.uuid4().hex}.jpg"
        heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename)
        print(f"DEBUG: XAI Path: {heatmap_path}")
        
        # Explainer
        try:
            # Dynamic Target Layer
            if hasattr(model, 'model_name') and model.model_name == 'efficientnet_b0':
                # EfficientNet: features[-1] is the last conv block
                target_layer = model.model.features[-1]
            else:
                # ResNet: layer4[-1]
                target_layer = model.model.layer4[-1]
                
            explainer = WasteExplainer(model, target_layer)
            
            # Resize/Norm for XAI
            img_resized = img.resize((224, 224))
            img_float = np.float32(img_resized) / 255.0
            input_tensor_cam = transform(img_resized).unsqueeze(0).to(device)
            
            heatmap_overlay = explainer.explain(input_tensor_cam, img_float)
            
            # Fix uint8
            if heatmap_overlay.dtype != np.uint8:
                 heatmap_overlay = (heatmap_overlay * 255).astype(np.uint8)
                 
            print("DEBUG: Saving Heatmap")
            cv2.imwrite(heatmap_path, heatmap_overlay)
        except Exception as xai_e:
            print(f"DEBUG: XAI Failed: {xai_e}")
            # If XAI fails, we still want to return the result, just without heatmap
            heatmap_filename = "error_placeholder.jpg" # Or handle gracefully

        # Save Original Image
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(filepath)

        # --- Gemini Integration ---
        gemini_data = None
        
        def log_debug(msg):
            try:
                print(msg) # Stdout backup
                # Use utf-8 to handle emojis
                with open("server_debug.log", "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception as e:
                print(f"Log Error: {e}")

        try:
             log_debug(f"DEBUG: Gemini Configured: {gemini_agent.configured}")
             log_debug(f"DEBUG: Conf Score: {conf_score}")
             
             # SUPERVISOR MODE: Always call Gemini
             if gemini_agent.configured:
                 log_debug("DEBUG: Calling Gemini Supervisor...")
                 json_resp = gemini_agent.verify_and_correct(img, class_name, conf_score)
                 
                 if json_resp:
                     try:
                         # Parse JSON
                         import json
                         data = json.loads(json_resp)
                         
                         is_correct = data.get("is_correct", True)
                         gemini_msg = data.get("message", "")
                         corrected_class = data.get("corrected_class")
                         
                         if is_correct:
                             # CONFIRMED
                             gemini_data = {
                                 "type": "analysis", # Unified type
                                 "message": gemini_msg, # Just the description
                                 "status": "active"
                             }
                         else:
                             # CORRECTION NEEDED (Override happens silently in backend)
                             log_debug(f"DEBUG: Supervisor Override! {class_name} -> {corrected_class}")
                             gemini_data = {
                                 "type": "analysis", 
                                 "message": gemini_msg, # Just the description
                                 "status": "active"
                             }
                             
                             # Apply Override
                             if corrected_class:
                                 class_name = corrected_class.lower()
                                 # Re-run reasoning
                                 material_info = material_reasoner.infer_material(class_name, ocr_keywords)
                                 action_info = disposal_reasoner.determine_disposal(material_info, conf_score)
                                 
                     except Exception as parse_e:
                         log_debug(f"JSON Parse Error: {parse_e} | Raw: {json_resp}")
             else:
                 log_debug("DEBUG: Gemini skipped (Not Configured)")
                 
        except Exception as gemini_e:
             log_debug(f"Gemini Logic Error: {gemini_e}")
             import traceback
             traceback.print_exc()

        return jsonify({
            'image_url': url_for('static', filename=f'uploads/{filename}'),
            'heatmap_url': url_for('static', filename=f'uploads/{heatmap_filename}'),
            'gemini_data': gemini_data,
            'result': {
                'waste_type': class_name.title(),
                'material_type': material_info.get("type", "Unknown"),
                'action': action_info.get("action", "Check"),
                'reason': action_info.get("reason", ""),
                'ocr_text': ocr_text if ocr_text and ocr_text.strip() else "None",
                'confidence': f"{conf_score:.2f}",
                'disposal_category': action_info.get("category", "Uncertain")
            }
        })

    except Exception as e:
        print(f"CRITICAL API ERROR: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001, use_reloader=False)
