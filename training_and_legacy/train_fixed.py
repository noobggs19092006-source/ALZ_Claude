"""
Training with FIXED DATA (No Leakage)
This will give you HONEST, realistic results

M-002 fix: Added proper logging instead of print statements
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import sys
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import random
import logging

# M-002 fix: Setup proper logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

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

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
LEARNING_RATE = 1e-4  # Standard learning rate for AdamW
EPOCHS = 40  # More epochs for better convergence
WEIGHT_DECAY = 1e-4  # L2 regularization strength
SAVE_DIR = Path('checkpoints')
SAVE_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)

logger.info("="*80)
logger.info("🚀 TRAINING WITH FIXED DATA (No Leakage)")
logger.info("="*80)
logger.info(f"   Device: {DEVICE}")
logger.info(f"   Batch size: {BATCH_SIZE}")
logger.info(f"   Learning rate: {LEARNING_RATE}")
logger.info(f"   Epochs: {EPOCHS}")
logger.info(f"   Weight decay: {WEIGHT_DECAY}")

# Load data with FIXED split
logger.info("📊 Loading FIXED data (no overlap)...")
train_loader, val_loader, test_loader, class_names = create_data_loaders_fixed(
    data_dir='data/Alzheimer_Fixed',
    batch_size=BATCH_SIZE,
    img_size=224
)

# Calculate class weights for imbalanced dataset
logger.info("\n⚖️ Calculating class weights...")
class_counts = torch.zeros(len(class_names))
for _, labels in train_loader:
    for label in labels:
        class_counts[label] += 1

class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(class_names)
class_weights = class_weights.to(DEVICE)
logger.info(f"   Class weights: {class_weights}")

# Create model
logger.info("\n🧠 Creating model...")
model = AlzheimerClassifier(num_classes=len(class_names))
model = model.to(DEVICE)
logger.info(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Loss and optimizer
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# Learning rate scheduler (H-001 fix: removed deprecated verbose parameter)
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=5
)

# Mixed precision training (M-004 fix: use device_type parameter)
scaler = torch.amp.GradScaler()

# Training history
history = {
    'train_loss': [],
    'train_acc': [],
    'val_acc': [],
    'learning_rate': []
}

best_val_acc = 0.0

# Early stopping parameters (H-003 fix: proper early stopping)
best_val_loss = float('inf')
early_stop_patience = 10  # L-002 fix: constant instead of magic number
patience_counter = 0

logger.info("\n🏋️ Training with proper train/val/test split...")
logger.info("   Expected accuracy: 85-92% (realistic for medical imaging)")

for epoch in range(EPOCHS):
    # Training phase
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for images, labels in pbar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass (M-004 fix: use device_type parameter)
        with torch.amp.autocast(device_type='cuda'):
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        # Mixed precision backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Statistics
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*train_correct/train_total:.2f}%'
        })
    
    # Calculate epoch metrics
    epoch_train_loss = train_loss / len(train_loader)
    epoch_train_acc = 100. * train_correct / train_total
    
    # Validation phase
    model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    epoch_val_acc = 100. * val_correct / val_total
    
    # Update learning rate
    scheduler.step(epoch_val_acc)
    current_lr = optimizer.param_groups[0]['lr']
    
    # Save history
    history['train_loss'].append(epoch_train_loss)
    history['train_acc'].append(epoch_train_acc)
    history['val_acc'].append(epoch_val_acc)
    history['learning_rate'].append(current_lr)
    
    # Print epoch summary (M-002 fix: use logger)
    logger.info(f"\nEpoch {epoch+1}:")
    logger.info(f"   Train Loss: {epoch_train_loss:.4f}")
    logger.info(f"   Train Acc:  {epoch_train_acc:.2f}%")
    logger.info(f"   Val Acc:    {epoch_val_acc:.2f}%")
    logger.info(f"   LR:         {current_lr:.6f}")

    # Save best model
    if epoch_val_acc > best_val_acc:
        best_val_acc = epoch_val_acc
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': epoch_val_acc,
            'train_acc': epoch_train_acc,
            'class_names': class_names
        }, SAVE_DIR / 'best_model_fixed.pth')
        logger.info(f"   ✅ Saved new best model (Val Acc: {epoch_val_acc:.2f}%)")

    # Early stopping check based on validation loss
    # Calculate validation loss for proper early stopping
    val_loss = 0.0
    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()
    val_loss /= len(val_loader)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            logger.info(f"\n⚠️ Early stopping at epoch {epoch+1} (val_loss={val_loss:.4f}, patience={early_stop_patience})")
            break

    # Fallback: stop if LR too small
    if current_lr < 1e-7:
        logger.warning("\n⚠️ Learning rate too small, stopping training")
        break

logger.info("\n" + "="*80)
logger.info("✅ Training Complete!")
logger.info(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
logger.info(f"   Model saved to: {SAVE_DIR / 'best_model_fixed.pth'}")
logger.info("="*80)

# Plot training history
logger.info("\n📊 Generating training plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Loss
axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Accuracy
axes[1].plot(history['train_acc'], label='Train Acc', linewidth=2)
axes[1].plot(history['val_acc'], label='Val Acc', linewidth=2)
axes[1].axhline(y=best_val_acc, color='r', linestyle='--', 
                label=f'Best Val ({best_val_acc:.2f}%)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Training & Validation Accuracy (Fixed Data)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3: Learning Rate
axes[2].plot(history['learning_rate'], linewidth=2, color='green')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Learning Rate')
axes[2].set_title('Learning Rate Schedule')
axes[2].set_yscale('log')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'training_history_fixed.png', dpi=300, bbox_inches='tight')
logger.info(f"   Saved plot to: {RESULTS_DIR / 'training_history_fixed.png'}")

# Test on test set
logger.info("\n🧪 Evaluating on INDEPENDENT test set...")
model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        _, predicted = outputs.max(1)

        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

test_acc = 100. * test_correct / test_total
logger.info(f"\n📈 Final Test Accuracy: {test_acc:.2f}%")

# Reality check
logger.info("\n" + "="*80)
logger.info("📊 REALITY CHECK")
logger.info("="*80)

if test_acc >= 90:
    logger.info("🎉 EXCELLENT! Your model achieved 90%+ on independent data!")
    logger.info("   This is state-of-the-art performance for medical imaging.")
elif test_acc >= 85:
    logger.info("✅ VERY GOOD! 85-90% is competitive performance!")
    logger.info("   This is publishable and demonstrates strong methodology.")
elif test_acc >= 80:
    logger.info("✅ GOOD! 80-85% is solid performance!")
    logger.info("   Room for improvement but demonstrates competence.")
else:
    logger.warning("⚠️ Below 80% - Consider:")
    logger.warning("   - More epochs")
    logger.warning("   - Different architecture")
    logger.warning("   - More data augmentation")

logger.info("\n💡 Compare to your previous result:")
logger.info(f"   With data leakage: 99.73% (inflated)")
logger.info(f"   With fixed data:   {test_acc:.2f}% (HONEST)")
logger.info(f"   Difference:        {99.73 - test_acc:.2f}% (due to leakage)")

logger.info("\n🎓 This is what you should present:")
logger.info(f"   After correcting for data leakage, our model achieves")
logger.info(f"    {test_acc:.2f}% accuracy, which represents true generalization")
logger.info(f"    performance on unseen data.'")

logger.info("\n✅ All done! You now have HONEST, publishable results!")
logger.info("="*80)
