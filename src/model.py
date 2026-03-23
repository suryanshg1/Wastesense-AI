import torch
import torch.nn as nn
from torchvision import models

class WasteClassifier(nn.Module):
    """
    Waste Classifier using Transfer Learning with ResNet18.
    Classes: Glass, Paper, Cardboard, Plastic, Metal, Trash
    """
    def __init__(self, num_classes=6, pretrained=True, model_name='resnet18'):
        super(WasteClassifier, self).__init__()
        self.model_name = model_name
        
        if model_name == 'efficientnet_b0':
            # EfficientNet B0 Setup
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.model = models.efficientnet_b0(weights=weights)
            
            # EfficientNet's classifier is a Sequential:
            # (0): Dropout
            # (1): Linear
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_ftrs, num_classes)
            
        else:
            # Default: ResNet18
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)
            
            # Replace the final fully connected layer
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        return self.model(x)

    def predict_with_imagenet(self, x):
        """
        Returns (waste_logits, imagenet_idx)
        Hack: We need to reconstruct the original FC to get ImageNet classes? 
        Actually, since we overwrote self.model.fc, we lost the original ImageNet head.
        
        Solution: efficient hybrid approach.
        We will just re-instantiate a temporary standard ResNet for this check if needed,
        OR better: Just add a second head.
        """
        # Since we overwrote FC, we can't easily get ImageNet preds from *this* instance.
        # We will handle this in app.py by loading a second vanilla model for fallback.
        return self.forward(x)

    def forward(self, x):
        return self.model(x)

def get_model(device='cpu'):
    model = WasteClassifier()
    model = model.to(device)
    return model
