
import os
import torch
from torchvision import datasets, transforms
import numpy as np

class WasteDataset(datasets.ImageFolder):
    """
    Standard ImageFolder but ensuring our specific class order and allowing access to weights.
    Expected structure:
    root/
      cardboard/
      glass/
      ...
    """
    def __init__(self, root, transform=None, target_classes=None):
        super().__init__(root, transform=transform)
        # self.classes are the folders found (e.g. ['glass', 'paper'])
        # target_classes are the fixed list (e.g. ['battery', 'cardboard', 'glass'...])
        
        self.target_classes = target_classes
        self.class_remapping = None
        
        if target_classes:
            print(f"Enforcing Target Classes: {target_classes}")
            self.class_remapping = {}
            for i, cls_name in enumerate(self.classes):
                if cls_name in target_classes:
                    self.class_remapping[i] = target_classes.index(cls_name)
                else:
                    print(f"Warning: Folder '{cls_name}' not in target classes. Ignoring.")
            
            # Update self.classes to match target for consistency in external usage
            # But keep original for internal ImageFolder logic? No, ImageFolder uses valid indices 
            # We must handle __getitem__ remapping
            
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
            
        if self.class_remapping:
            # Remap folder index -> Fixed target index
            final_target = self.class_remapping.get(target, -1)
            # If -1 (ignored class), we can't really ignore it here easily unless we filter samples.
            # Assuming all user folders are valid.
            return sample, final_target
            
        return sample, target

    def get_weights(self):
        """
        Calculate weights for WeightedRandomSampler.
        """
        targets = []
        for _, t in self.samples:
            if self.class_remapping:
                targets.append(self.class_remapping.get(t, 0))
            else:
                targets.append(t)
                
        targets = np.array(targets)
        # Use target_classes length if available
        num_classes = len(self.target_classes) if self.target_classes else len(self.classes)
        class_counts = np.bincount(targets, minlength=num_classes)
        
        print(f"Class Counts: {dict(zip(self.target_classes if self.target_classes else self.classes, class_counts))}")
        
        # Avoid div by zero
        class_weights = []
        for c in class_counts:
             class_weights.append(1.0 / c if c > 0 else 0.0)
             
        class_weights = np.array(class_weights)
        sample_weights = class_weights[targets]
        return torch.from_numpy(sample_weights).float()

def get_transforms(is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
