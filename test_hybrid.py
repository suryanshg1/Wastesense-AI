
import torch
import torchvision.models as models
from src.imagenet_mapping import get_imagenet_label

def test_hybrid():
    print("Testing Hybrid Logic...")
    try:
        # 1. Load Expert Model
        print("Loading ImageNet Expert...")
        expert_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        expert_model.eval()
        print("Expert Loaded.")
        
        # 2. Mock Prediction
        # Create a dummy input tensor (batch, 3, 224, 224)
        x = torch.randn(1, 3, 224, 224)
        
        # 3. Predict
        print("Running Inference...")
        outputs = expert_model(x)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        idx = pred.item()
        
        print(f"Predicted ID: {idx}, Conf: {conf.item()}")
        
        # 4. Check Mapping
        label = get_imagenet_label(idx)
        print(f"Mapped Label: {label}")
        
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_hybrid()
