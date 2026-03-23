
import sys
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

def diagnose(img_path):
    print(f"Diagnosing: {img_path}")
    
    # Init Expert
    expert = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    expert.eval()
    
    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        img = Image.open(img_path).convert('RGB')
        t = transform(img).unsqueeze(0)
        
        out = expert(t)
        probs = torch.nn.functional.softmax(out, dim=1)
        top5_conf, top5_pred = torch.topk(probs, 5)
        
        print("\n--- TOP 5 PREDICTIONS ---")
        for i in range(5):
            idx = top5_pred[0][i].item()
            conf = top5_conf[0][i].item()
            print(f"ID: {idx}, Confidence: {conf:.4f}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        diagnose(sys.argv[1])
    else:
        print("Usage: python diagnose_image.py <path>")
