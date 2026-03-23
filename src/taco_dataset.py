
import os
import torch
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from src.taco_mapping import get_supercategory

class TacoDataset(Dataset):
    """
    Custom Dataset for TACO (COCO-Format).
    Maps 60 TACO classes to 10 WasteSense classes.
    """
    def __init__(self, root_dir, ann_file, transform=None, classes=None):
        self.root_dir = root_dir
        self.coco = COCO(ann_file)
        self.transform = transform
        
        # Valid WasteSense classes (indices 0-9)
        if classes is None:
             self.classes = ["battery", "cardboard", "clothes", "glass", "metal", "organic", "paper", "plastic", "shoes", "trash"]
        else:
             self.classes = classes
             
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # Load all image IDs
        self.ids = list(self.coco.imgs.keys())
        
        # Filter valid images (must have at least one valid annotation)
        self.valid_ids = []
        self.targets = [] # For weighting
        
        print("Filtering TACO dataset...")
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            anns = self.coco.loadAnns(ann_ids)
            
            # Find the largest object in the image to be the main label
            valid_ann = None
            max_area = 0
            
            for ann in anns:
                # Map category ID to SUPER NAME
                cat_id = ann['category_id']
                super_name = get_supercategory(cat_id)
                
                # Check if this maps to a class we care about
                if super_name in self.class_to_idx:
                     if ann['area'] > max_area:
                         max_area = ann['area']
                         valid_ann = super_name
                         
            if valid_ann:
                # Validate file existence
                img_info = self.coco.loadImgs(img_id)[0]
                path = os.path.join(self.root_dir, img_info['file_name'])
                if os.path.exists(path):
                    self.valid_ids.append((img_id, self.class_to_idx[valid_ann]))
                    self.targets.append(self.class_to_idx[valid_ann])
                
        print(f"TACO Dataset: Keep {len(self.valid_ids)}/{len(self.ids)} images with valid mappings and existing files.")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, index):
        img_id, label_idx = self.valid_ids[index]
        
        # Load Image
        img_info = self.coco.loadImgs(img_id)[0]
        path = os.path.join(self.root_dir, img_info['file_name'])
        
        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            # Should not happen given init check, but strict safety
            print(f"Error loading {path}: {e}")
            image = Image.new('RGB', (224, 224))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label_idx

    def get_weights(self):
        """Standard weighting for imbalanced datasets"""
        targets = np.array(self.targets)
        class_counts = np.bincount(targets, minlength=len(self.classes))
        
        # Avoid division by zero
        class_weights = []
        for c in class_counts:
            if c > 0:
                class_weights.append(1.0 / c)
            else:
                class_weights.append(0.0)
        
        class_weights = np.array(class_weights)
        sample_weights = class_weights[targets]
        return torch.from_numpy(sample_weights).float()
