"""
Advanced Training with 5-Fold Cross-Validation
Trains 5 models for robust performance estimation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import KFold
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import random
import sys

# Set random seeds for reproducibility (C-001 fix)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

sys.path.append('models')
from resnet_classifier import AlzheimerClassifier
from preprocessing_fixed import create_data_loaders_fixed

# Load test loader for final evaluation (M-003 fix)
_, _, test_loader, _ = create_data_loaders_fixed(data_dir='data/Alzheimer_Fixed', batch_size=BATCH_SIZE)

# Config
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
LEARNING_RATE = 1e-4  # Standard learning rate for AdamW
EPOCHS = 35  # Slightly fewer per fold
WEIGHT_DECAY = 1e-4  # L2 regularization strength
N_FOLDS = 5
SAVE_DIR = Path('checkpoints_advanced')
SAVE_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path('results_advanced')
RESULTS_DIR.mkdir(exist_ok=True)

print("="*80)
print("🚀 ADVANCED TRAINING - 5-FOLD CROSS-VALIDATION")
print("="*80)
print(f"   Device: {DEVICE}")
print(f"   Folds: {N_FOLDS}")
print(f"   Epochs per fold: {EPOCHS}")
print(f"   Total training time: ~{N_FOLDS * 8} minutes")
print()

# Load all training data (we'll split it ourselves)
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

class AlzheimerImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]

# Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load training data
print("📊 Loading data for cross-validation...")
from pathlib import Path as P

data_path = P('data/Alzheimer_Fixed')
class_names = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
class_to_idx = {name: idx for idx, name in enumerate(class_names)}

# Combine train + val for CV
all_images, all_labels = [], []
for split in ['train', 'val']:
    for class_name in class_names:
        class_dir = data_path / split / class_name
        if class_dir.exists():
            for img_file in class_dir.glob('*.jpg'):
                all_images.append(str(img_file))
                all_labels.append(class_to_idx[class_name])

print(f"   Total samples for CV: {len(all_images)}")
print()

# K-Fold Cross-Validation
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
fold_results = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(all_images)):
    print(f"\n{'='*80}")
    print(f"📁 FOLD {fold + 1}/{N_FOLDS}")
    print(f"{'='*80}")
    
    # Create datasets
    train_dataset = AlzheimerImageDataset(
        [all_images[i] for i in train_idx],
        [all_labels[i] for i in train_idx],
        train_transform
    )
    
    val_dataset = AlzheimerImageDataset(
        [all_images[i] for i in val_idx],
        [all_labels[i] for i in val_idx],
        val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    
    # Calculate class weights
    class_counts = torch.zeros(len(class_names))
    for _, label in train_dataset:
        class_counts[label] += 1
    class_weights = (1.0 / class_counts)
    class_weights = class_weights / class_weights.sum() * len(class_names)
    class_weights = class_weights.to(DEVICE)
    
    # Create model
    model = AlzheimerClassifier(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)  # H-001 fix: removed deprecated verbose
    scaler = torch.amp.GradScaler()  # M-004 fix: deprecated string argument

    best_val_acc = 0.0
    best_val_loss = float('inf')
    early_stop_patience = 10
    patience_counter = 0

    # Training
    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch+1}/{EPOCHS}", leave=False)
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.1f}%'})
        
        train_acc = 100. * train_correct / train_total
        
        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        scheduler.step(val_acc)

        # Calculate validation loss for early stopping
        val_loss = 0.0
        model.eval()
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
        val_loss /= len(val_loader)

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'fold': fold + 1,
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'class_names': class_names
            }, SAVE_DIR / f'fold_{fold+1}_best.pth')

        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"   ⚠️ Early stopping at epoch {epoch+1} (val_loss={val_loss:.4f})")
                break

        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}: Train={train_acc:.2f}%, Val={val_acc:.2f}%, Best={best_val_acc:.2f}%")
    
    print(f"\n✅ Fold {fold+1} Complete: Best Val Acc = {best_val_acc:.2f}%")
    fold_results.append(best_val_acc)

    # H-005 fix: GPU memory management - clear cache between folds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Summary
print(f"\n{'='*80}")
print("📊 CROSS-VALIDATION RESULTS")
print(f"{'='*80}")
for i, acc in enumerate(fold_results):
    print(f"   Fold {i+1}: {acc:.2f}%")
print(f"\n   Mean:   {np.mean(fold_results):.2f}%")
print(f"   Std:    {np.std(fold_results):.2f}%")
print(f"   Min:    {np.min(fold_results):.2f}%")
print(f"   Max:    {np.max(fold_results):.2f}%")
print(f"\n✅ 95% Confidence Interval: {np.mean(fold_results):.2f}% ± {1.96*np.std(fold_results):.2f}%")
print(f"{'='*80}")

# Save results
with open(RESULTS_DIR / 'cv_results.txt', 'w') as f:
    f.write("5-FOLD CROSS-VALIDATION RESULTS\n")
    f.write("="*50 + "\n\n")
    for i, acc in enumerate(fold_results):
        f.write(f"Fold {i+1}: {acc:.2f}%\n")
    f.write(f"\nMean:   {np.mean(fold_results):.2f}%\n")
    f.write(f"Std:    {np.std(fold_results):.2f}%\n")
    f.write(f"95% CI: {np.mean(fold_results):.2f}% ± {1.96*np.std(fold_results):.2f}%\n")

# Plot
plt.figure(figsize=(10, 6))
plt.bar(range(1, N_FOLDS+1), fold_results, color='steelblue', alpha=0.7)
plt.axhline(np.mean(fold_results), color='red', linestyle='--', label=f'Mean: {np.mean(fold_results):.2f}%')
plt.xlabel('Fold', fontsize=12, fontweight='bold')
plt.ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
plt.title('5-Fold Cross-Validation Results', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'cv_plot.png', dpi=300)
print(f"\n💾 Saved: {RESULTS_DIR / 'cv_plot.png'}")
print(f"💾 Saved: {RESULTS_DIR / 'cv_results.txt'}")

# M-003 fix: Test set evaluation after cross-validation
print(f"\n{'='*80}")
print("📊 TEST SET EVALUATION (M-003 fix)")
print(f"{'='*80}")

# Load best fold model for test evaluation
best_fold = np.argmax(fold_results) + 1
print(f"\nLoading best fold (Fold {best_fold}) for test evaluation...")
checkpoint = torch.load(SAVE_DIR / f'fold_{best_fold}_best.pth', weights_only=True)
model = AlzheimerClassifier(num_classes=len(class_names)).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Evaluate on test set
test_correct, test_total = 0, 0
test_preds, test_labels_list = [], []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing on independent test set"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()
        test_preds.extend(outputs.cpu().numpy())
        test_labels_list.extend(labels.cpu().numpy())

test_acc = 100. * test_correct / test_total
print(f"\n📈 Test Accuracy (Fold {best_fold}): {test_acc:.2f}%")
print(f"   Correct: {test_correct}/{test_total}")

# Save test results
with open(RESULTS_DIR / 'cv_test_results.txt', 'a') as f:
    f.write(f"\nTEST SET EVALUATION (Best Fold: {best_fold})\n")
    f.write("="*50 + "\n")
    f.write(f"Test Accuracy: {test_acc:.2f}%\n")
    f.write(f"Correct/Total: {test_correct}/{test_total}\n")
    f.write(f"CV Mean Accuracy: {np.mean(fold_results):.2f}%\n")
    f.write(f"CV Std: {np.std(fold_results):.2f}%\n")

print(f"\n💾 Test results saved to: {RESULTS_DIR / 'cv_test_results.txt'}")
print("\n✅ Cross-validation complete with test evaluation!")
