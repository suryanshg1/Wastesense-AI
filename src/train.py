
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from tqdm import tqdm
from src.model import WasteClassifier
from src.dataset import WasteDataset, get_transforms

# Parameters
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
DATA_DIR = "data/raw"
MODEL_SAVE_PATH = "model.pth"


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    loop = tqdm(loader, desc="Training")
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        loop.set_postfix(loss=loss.item())
        
    return running_loss / len(loader), correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    # 1. Dataset & Split
    full_dataset = WasteDataset(DATA_DIR, transform=get_transforms(is_train=True))
    
    # We use the whole dataset for training since user wants to maximize performance on this data
    # But usually we split. Let's do 90/10 split validation just to see progress.
    # 2. Data Preparation
    print("Preparing Data...")

    # Load Target Classes (Standard of Truth)
    TARGET_CLASSES = ["battery", "cardboard", "clothes", "glass", "metal", "organic", "paper", "plastic", "shoes", "trash"]
    
    # A. User Data
    try:
        user_dataset = WasteDataset(
            root='data/raw', 
            transform=get_transforms(is_train=True),
            target_classes=TARGET_CLASSES
        )
        print(f"User Data: {len(user_dataset)} images")
    except Exception as e:
        print(f"Warning: Could not load User Data: {e}")
        user_dataset = None

    # B. TACO Data
    from src.taco_dataset import TacoDataset
    try:
        taco_dataset = TacoDataset(
            root_dir='TACO/data',
            ann_file='TACO/data/annotations.json',
            transform=get_transforms(is_train=True),
            classes=TARGET_CLASSES
        )
        print(f"TACO Data: {len(taco_dataset)} images")
    except Exception as e:
        print(f"Warning: Could not load TACO Data: {e}")
        taco_dataset = None
        
    if not user_dataset and not taco_dataset:
        print("Error: No datasets found!")
        return

    # Combine
    datasets_list = []
    if user_dataset: datasets_list.append(user_dataset)
    if taco_dataset: datasets_list.append(taco_dataset)
    
    full_dataset = torch.utils.data.ConcatDataset(datasets_list)
    # Patch classes attribute for later use
    full_dataset.classes = TARGET_CLASSES
    
    print(f"Total Training Images: {len(full_dataset)}")
    
    # Split
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    print("Calculating Class Weights for Imbalance (Combined)...")
    # We must construct the full weights vector
    full_weights_list = []
    
    if user_dataset:
        full_weights_list.append(user_dataset.get_weights())
    if taco_dataset:
        full_weights_list.append(taco_dataset.get_weights())
        
    full_weights = torch.cat(full_weights_list)
    
    # Extract weights for training indices
    train_indices = train_dataset.indices
    train_weights = full_weights[train_indices]
    
    SAMPLES_PER_EPOCH = len(train_dataset) # Or fixed value like 10000
    
    sampler = WeightedRandomSampler(
        weights=train_weights,
        num_samples=SAMPLES_PER_EPOCH,
        replacement=True
    )
    
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    
    
    # 3. Model Setup (num_classes=10)
    MODEL_NAME = 'efficientnet_b0'
    MODEL_SAVE_PATH = f"models/{MODEL_NAME}_combined.pth"
    os.makedirs("models", exist_ok=True)
    
    print(f"Initializing {MODEL_NAME} for {len(full_dataset.classes)} classes: {full_dataset.classes}")
    # Initialize EfficientNet
    model = WasteClassifier(num_classes=len(full_dataset.classes), pretrained=True, model_name=MODEL_NAME)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    # EfficientNet often benefits from slightly lower LR or AdamW
    optimizer = optim.Adam(model.parameters(), lr=0.0003) 
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # 4. Train Loop
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        loss, acc = train_one_epoch(model, loader, criterion, optimizer, device)
        print(f"Loss: {loss:.4f} - Acc: {acc:.4f}")
        scheduler.step()
        
    # 5. Save
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    # Save classes mapping for App
    import json
    with open('classes.json', 'w') as f:
        json.dump(full_dataset.classes, f)
    print("Classes saved to classes.json")
    
    # 6. Evaluation (Confusion Matrix)
    print("\n--- Evaluating Model ---")
    model.eval()
    all_preds = []
    all_labels = []
    
    # Use validation set for evaluation
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    from sklearn.metrics import confusion_matrix, classification_report
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np

    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=full_dataset.classes))
    
    # Optional: Plot
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=full_dataset.classes, yticklabels=full_dataset.classes, cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'Confusion Matrix ({MODEL_NAME})')
        plt.savefig('confusion_matrix.png')
        print("Confusion Matrix saved as confusion_matrix.png")
    except Exception as e:
        print(f"Could not save plot: {e}")

if __name__ == "__main__":
    main()
