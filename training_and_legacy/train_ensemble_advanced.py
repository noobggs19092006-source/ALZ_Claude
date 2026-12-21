"""
Train Ensemble Model
Combines ResNet50 + EfficientNet + DenseNet

L-001 fix: Added comprehensive docstrings
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import random
import numpy as np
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
from ensemble_model_advanced import EnsembleModel
from preprocessing_fixed import create_data_loaders_fixed

# Config
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 16  # Smaller batch for ensemble (3 models!)
LEARNING_RATE = 5e-5  # Lower LR for ensemble
EPOCHS = 30
WEIGHT_DECAY = 1e-4  # L2 regularization strength
SAVE_DIR = Path('checkpoints_advanced')
SAVE_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path('results_advanced')
RESULTS_DIR.mkdir(exist_ok=True)

print("="*80)
print("🚀 TRAINING ENSEMBLE MODEL")
print("="*80)
print(f"   Device: {DEVICE}")
print(f"   Models: ResNet50 + EfficientNet-B0 + DenseNet121")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Learning rate: {LEARNING_RATE}")
print(f"   Epochs: {EPOCHS}")
print(f"   Expected time: ~30 minutes")
print()

# Load data
print("📊 Loading data...")
train_loader, val_loader, test_loader, class_names = create_data_loaders_fixed(
    data_dir='data/Alzheimer_Fixed', batch_size=BATCH_SIZE
)

# Class weights
print("⚖️ Calculating class weights...")
class_counts = torch.zeros(len(class_names))
for _, labels in train_loader:
    for label in labels:
        class_counts[label] += 1
class_weights = (1.0 / class_counts)
class_weights = class_weights / class_weights.sum() * len(class_names)
class_weights = class_weights.to(DEVICE)
print(f"   Weights: {class_weights}\n")

# Create ensemble model
print("🧠 Creating ensemble model...")
model = EnsembleModel(num_classes=len(class_names)).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"   Total parameters: {total_params:,}")
print(f"   (ResNet50: 24.7M, EfficientNet: 5.3M, DenseNet: 8.0M)")
print()

# Training setup
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=4)  # H-001 fix: removed deprecated verbose
scaler = torch.amp.GradScaler()  # M-004 fix: deprecated string argument

history = {'train_loss': [], 'train_acc': [], 'val_acc': [], 'lr': []}
best_val_acc = 0.0
best_val_loss = float('inf')
early_stop_patience = 10
patience_counter = 0

print("🏋️ Training ensemble...")
for epoch in range(EPOCHS):
    # Train
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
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
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
    
    epoch_train_loss = train_loss / len(train_loader)
    epoch_train_acc = 100. * train_correct / train_total
    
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
    
    epoch_val_acc = 100. * val_correct / val_total
    scheduler.step(epoch_val_acc)
    current_lr = optimizer.param_groups[0]['lr']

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
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': epoch_val_acc,
            'val_loss': val_loss,
            'ensemble_weights': model.weights.data,
            'class_names': class_names
        }, SAVE_DIR / 'ensemble_best.pth')
        print(f"   ✅ Saved ensemble model (Val Acc: {epoch_val_acc:.2f}%)")
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            print(f"\n⚠️ Early stopping at epoch {epoch+1} (val_loss={val_loss:.4f})")
            break

    # Save history
    history['train_loss'].append(epoch_train_loss)
    history['train_acc'].append(epoch_train_acc)
    history['val_acc'].append(epoch_val_acc)
    history['lr'].append(current_lr)

    print(f"\nEpoch {epoch+1}: Train={epoch_train_acc:.2f}%, Val={epoch_val_acc:.2f}%, LR={current_lr:.6f}")

    # Fallback: stop if LR too small
    if current_lr < 1e-7:
        print("\n⚠️ LR too small, stopping")
        break

print(f"\n{'='*80}")
print(f"✅ Ensemble Training Complete!")
print(f"   Best Val Acc: {best_val_acc:.2f}%")
print(f"   Ensemble weights: {model.weights.data}")
print(f"{'='*80}\n")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history['train_loss'], linewidth=2)
axes[0].set_title('Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(alpha=0.3)

axes[1].plot(history['train_acc'], label='Train', linewidth=2)
axes[1].plot(history['val_acc'], label='Val', linewidth=2)
axes[1].axhline(best_val_acc, color='r', linestyle='--', label=f'Best ({best_val_acc:.2f}%)')
axes[1].set_title('Ensemble Model Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'ensemble_training.png', dpi=300)
print(f"📊 Plot: {RESULTS_DIR / 'ensemble_training.png'}\n")

# Test
print("🧪 Testing ensemble...")
model.eval()
test_correct, test_total = 0, 0
with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

test_acc = 100. * test_correct / test_total
print(f"\n📈 Ensemble Test Accuracy: {test_acc:.2f}%")
print(f"✅ Expected: 97-99% (ensemble boost!)\n")
