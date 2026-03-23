import os
import numpy as np
from PIL import Image

def create_dummy_data(root_dir='data/raw'):
    classes = ['glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash']
    
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
        
    print(f"Creating dummy data in {root_dir}...")
    
    for cls in classes:
        cls_dir = os.path.join(root_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        
        # Create 2 dummy images per class
        for i in range(2):
            # Create a random image
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(os.path.join(cls_dir, f'{cls}_{i}.jpg'))
            
    print("Dummy data creation complete.")

if __name__ == "__main__":
    create_dummy_data()
