import argparse
import sys
import os
import torch
import json
import torch.nn.functional as F
import logging
from PIL import Image

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler(sys.stdout)
    ]
)


# Import Project Modules
print("Importing WasteClassifier...")
from src.model import WasteClassifier
print("Importing transform...")
from src.dataset import get_transforms
print("Importing OCR...")
from src.ocr import OCRScanner
print("Importing Reasoning...")
from src.reasoning import MaterialReasoner, DisposalReasoner
print("Importing XAI...")
from src.xai import WasteExplainer
print("Importing Utils...")
from src.utils import load_image_for_display, normalize_image_for_cam, save_output_image


print("Imports completed.")

def main():
    print("Entering main()...")
    try:
        parser = argparse.ArgumentParser(description="WasteSense AI - Smart Waste Classification System")
        parser.add_argument("--image", type=str, required=True, help="Path to the image file")
        parser.add_argument("--model", type=str, default=None, help="Path to saved model weights")
        parser.add_argument("--output", type=str, default="output.json", help="Path to save output JSON")
        
        args = parser.parse_args()
        
        image_path = args.image
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            sys.exit(1)

        print(f"Processing image: {image_path}")

        # 1. Initialize Modules
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        # Model
        print("Initializing Model...")
        model = WasteClassifier(num_classes=6)
        if args.model and os.path.exists(args.model):
            model.load_state_dict(torch.load(args.model, map_location=device))
            print(f"Loaded model weights from {args.model}")
        else:
            print("Warning: No model weights provided. Using random weights (for testing pipeline).")
        
        model.to(device)
        model.eval()

        # OCR
        print("Initializing OCR...")
        ocr = OCRScanner()
        
        # Reasoners
        mat_reasoner = MaterialReasoner()
        disp_reasoner = DisposalReasoner()

        # 2. Vision Pipeline (CNN)
        print("Running Vision Pipeline...")
        # Transform image
        transform = get_transforms(is_train=False)
        pil_img = Image.open(image_path).convert('RGB')
        input_tensor = transform(pil_img).unsqueeze(0).to(device) # Add batch dim

        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probs, 1)
            
        predicted_class_idx = pred_idx.item()
        confidence_score = confidence.item()
        
        classes = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']
        predicted_label = classes[predicted_class_idx]
        
        print(f"Vision Prediction: {predicted_label} ({confidence_score:.2%})")

        # 3. Reading Pipeline (OCR)
        print("Running OCR Pipeline...")
        ocr_keywords = ocr.scan(image_path)
        print(f"OCR Keywords: {ocr_keywords}")

        # 4. Reasoning Pipeline
        print("Running Reasoning Pipeline...")
        attributes = mat_reasoner.infer_material(predicted_label, ocr_keywords)
        attributes["keywords"] = ocr_keywords # Add keywords to attributes for DisposalReasoner
        
        disposal_decision = disp_reasoner.determine_disposal(attributes, confidence_score)

        # 5. Explanation (XAI)
        print("Running XAI Pipeline...")
        # Only run XAI if we have a valid prediction (or just always for demo)
        # For XAI, we need the target layer. For ResNet18, typically layer4[-1]
        target_layer = model.model.layer4[-1]
        explainer = WasteExplainer(model, target_layer)
        
        # Prepare image for XAI (numpy float 0-1)
        img_rgb = load_image_for_display(image_path)
        img_float = normalize_image_for_cam(img_rgb)
        
        heatmap_overlay = explainer.explain(input_tensor, img_float)
        
        # Save Heatmap
        heatmap_path = f"heatmap_{os.path.basename(image_path)}"
        save_output_image(img_rgb, heatmap_overlay, heatmap_path)

        # 6. Final Output
        final_output = {
            "summary": {
                "waste_type": attributes["material"],
                "material_type": attributes["type"],
                "disposal_category": disposal_decision["category"],
                "recommended_action": disposal_decision["action"],
                "confidence_score": f"{confidence_score:.1%}"
            },
            "explanation": {
                "visual_reasoning": f"Model focused on features shown in {heatmap_path}",
                "logic_reasoning": disposal_decision["reason"],
                "ocr_context": f"Detected text: {ocr_keywords}" if ocr_keywords else "No relevant text detected."
            },
            "debug": {
                "predicted_class_raw": predicted_label,
                "attributes": str(attributes)
            }
        }

        print("--- Final Decision ---")
        print(json.dumps(final_output, indent=2))
        
        with open(args.output, 'w') as f:
            json.dump(final_output, f, indent=2)
        print(f"Output saved to {args.output}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"CRITICAL FAILURE: {e}")


if __name__ == '__main__':
    main()
