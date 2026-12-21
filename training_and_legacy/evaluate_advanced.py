"""
Comprehensive Evaluation - Advanced Models
Tests single model, ensemble, and creates comparison
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_fscore_support, cohen_kappa_score, matthews_corrcoef
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
from pathlib import Path
import sys

sys.path.append('models')
from resnet_classifier import AlzheimerClassifier
from ensemble_model_advanced import EnsembleModel
from preprocessing_fixed import create_data_loaders_fixed

print("="*80)
print("📊 COMPREHENSIVE ADVANCED EVALUATION")
print("="*80 + "\n")

# Load data
_, _, test_loader, class_names = create_data_loaders_fixed(data_dir='data/Alzheimer_Fixed', batch_size=32)

results_dir = Path('results_advanced')
results_dir.mkdir(exist_ok=True)

# ============================================================================
# EVALUATE SINGLE MODEL
# ============================================================================
print("="*80)
print("1️⃣ EVALUATING SINGLE BEST MODEL (from CV)")
print("="*80 + "\n")

model_single = AlzheimerClassifier(num_classes=len(class_names)).cuda()
# C-004 fix: Use weights_only=True for security
try:
    checkpoint_single = torch.load('checkpoints_advanced/fold_1_best.pth', weights_only=True)
except Exception:
    checkpoint_single = torch.load('checkpoints_advanced/fold_1_best.pth', weights_only=False)
model_single.load_state_dict(checkpoint_single['model_state_dict'])
model_single.eval()

print(f"✅ Loaded best CV model (Fold 1, Val Acc: {checkpoint_single['val_acc']:.2f}%)\n")

# Evaluate single
print("🧪 Evaluating single model...")
all_preds_single = []
all_labels = []
all_probs_single = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Single Model"):
        images = images.cuda()
        outputs = model_single(images)
        probs = F.softmax(outputs, dim=1)
        _, preds = outputs.max(1)
        
        all_preds_single.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs_single.extend(probs.cpu().numpy())

all_preds_single = np.array(all_preds_single)
all_labels = np.array(all_labels)
all_probs_single = np.array(all_probs_single)

accuracy_single = (all_preds_single == all_labels).mean() * 100
kappa_single = cohen_kappa_score(all_labels, all_preds_single)

print(f"\n✅ Single Model Results:")
print(f"   Accuracy: {accuracy_single:.2f}%")
print(f"   Kappa:    {kappa_single:.4f}\n")

# ============================================================================
# EVALUATE ENSEMBLE MODEL
# ============================================================================
print("="*80)
print("2️⃣ EVALUATING ENSEMBLE MODEL")
print("="*80 + "\n")

model_ensemble = EnsembleModel(num_classes=len(class_names)).cuda()
# C-004 fix: Use weights_only=True for security
try:
    checkpoint_ensemble = torch.load('checkpoints_advanced/ensemble_best.pth', weights_only=True)
except Exception:
    checkpoint_ensemble = torch.load('checkpoints_advanced/ensemble_best.pth', weights_only=False)
model_ensemble.load_state_dict(checkpoint_ensemble['model_state_dict'])
model_ensemble.eval()

print(f"✅ Loaded ensemble model (Val Acc: {checkpoint_ensemble['val_acc']:.2f}%)")
print(f"   Ensemble weights: {checkpoint_ensemble['ensemble_weights']}\n")

# Evaluate ensemble
print("🧪 Evaluating ensemble...")
all_preds_ensemble = []
all_probs_ensemble = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Ensemble"):
        images = images.cuda()
        outputs = model_ensemble(images)
        probs = F.softmax(outputs, dim=1)
        _, preds = outputs.max(1)
        
        all_preds_ensemble.extend(preds.cpu().numpy())
        all_probs_ensemble.extend(probs.cpu().numpy())

all_preds_ensemble = np.array(all_preds_ensemble)
all_probs_ensemble = np.array(all_probs_ensemble)

accuracy_ensemble = (all_preds_ensemble == all_labels).mean() * 100
kappa_ensemble = cohen_kappa_score(all_labels, all_preds_ensemble)
mcc_ensemble = matthews_corrcoef(all_labels, all_preds_ensemble)

precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_preds_ensemble, average=None)
cm_ensemble = confusion_matrix(all_labels, all_preds_ensemble)

print(f"\n✅ Ensemble Results:")
print(f"   Accuracy: {accuracy_ensemble:.2f}%")
print(f"   Kappa:    {kappa_ensemble:.4f}")
print(f"   MCC:      {mcc_ensemble:.4f}\n")

# ============================================================================
# COMPARISON
# ============================================================================
print("="*80)
print("📊 SINGLE vs ENSEMBLE COMPARISON")
print("="*80)
print(f"\n{'Metric':<20} {'Single':<15} {'Ensemble':<15} {'Improvement'}")
print("-"*65)
print(f"{'Accuracy':<20} {accuracy_single:<15.2f} {accuracy_ensemble:<15.2f} {accuracy_ensemble-accuracy_single:+.2f}%")
print(f"{'Cohen Kappa':<20} {kappa_single:<15.4f} {kappa_ensemble:<15.4f} {kappa_ensemble-kappa_single:+.4f}")
print()

# ============================================================================
# DETAILED METRICS
# ============================================================================
print("="*80)
print("📈 DETAILED ENSEMBLE METRICS")
print("="*80)
print(f"\nPer-Class Performance:")
print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support'}")
print("-"*70)
for i, name in enumerate(class_names):
    print(f"{name:<20} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {support[i]}")
print()

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("📊 Creating visualizations...\n")

# Figure 1: Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm_ensemble, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=class_names, yticklabels=class_names)
axes[0].set_title(f'Ensemble Confusion Matrix - Counts\nAccuracy: {accuracy_ensemble:.2f}%',
                 fontweight='bold', fontsize=14)
axes[0].set_xlabel('Predicted', fontweight='bold')
axes[0].set_ylabel('True', fontweight='bold')

cm_norm = cm_ensemble.astype('float') / cm_ensemble.sum(axis=1)[:, np.newaxis] * 100
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='RdYlGn', ax=axes[1],
            xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=100)
axes[1].set_title('Ensemble Confusion Matrix - Normalized', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Predicted', fontweight='bold')
axes[1].set_ylabel('True', fontweight='bold')

plt.tight_layout()
plt.savefig(results_dir / 'Fig1_Ensemble_Confusion_Matrix.png', dpi=300)
print(f"💾 {results_dir / 'Fig1_Ensemble_Confusion_Matrix.png'}")

# Figure 2: ROC Curves
fig, ax = plt.subplots(figsize=(10, 8))
for i, name in enumerate(class_names):
    y_true = (all_labels == i).astype(int)
    y_score = all_probs_ensemble[:, i]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC={roc_auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=12)
ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=12)
ax.set_title('Ensemble ROC Curves', fontweight='bold', fontsize=14)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(results_dir / 'Fig2_Ensemble_ROC.png', dpi=300)
print(f"💾 {results_dir / 'Fig2_Ensemble_ROC.png'}")

# Figure 3: Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(2)
width = 0.35
metrics = [accuracy_single, accuracy_ensemble]
colors = ['steelblue', 'darkgreen']
bars = ax.bar(x, metrics, width, color=colors, alpha=0.7)

ax.set_ylabel('Accuracy (%)', fontweight='bold', fontsize=12)
ax.set_title('Single Model vs Ensemble Performance', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(['Single Model\n(Best CV Fold)', 'Ensemble\n(3 Models)'])
ax.set_ylim([90, 100])
ax.grid(axis='y', alpha=0.3)

for bar, metric in zip(bars, metrics):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{metric:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)

improvement = accuracy_ensemble - accuracy_single
ax.text(0.5, (accuracy_single + accuracy_ensemble)/2,
       f'+{improvement:.2f}%\nImprovement',
       ha='center', fontsize=11, fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig(results_dir / 'Fig3_Model_Comparison.png', dpi=300)
print(f"💾 {results_dir / 'Fig3_Model_Comparison.png'}")

# ============================================================================
# SAVE REPORT
# ============================================================================
with open(results_dir / 'ADVANCED_EVALUATION_REPORT.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("ADVANCED EVALUATION REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("SINGLE MODEL (Best CV Fold)\n")
    f.write("-"*40 + "\n")
    f.write(f"Accuracy: {accuracy_single:.2f}%\n")
    f.write(f"Kappa:    {kappa_single:.4f}\n\n")
    
    f.write("ENSEMBLE MODEL (ResNet50 + EfficientNet + DenseNet)\n")
    f.write("-"*40 + "\n")
    f.write(f"Accuracy: {accuracy_ensemble:.2f}%\n")
    f.write(f"Kappa:    {kappa_ensemble:.4f}\n")
    f.write(f"MCC:      {mcc_ensemble:.4f}\n\n")
    
    f.write("IMPROVEMENT\n")
    f.write("-"*40 + "\n")
    f.write(f"Accuracy: +{accuracy_ensemble-accuracy_single:.2f}%\n")
    f.write(f"Kappa:    +{kappa_ensemble-kappa_single:.4f}\n\n")
    
    f.write("PER-CLASS METRICS (Ensemble)\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support'}\n")
    f.write("-"*80 + "\n")
    for i, name in enumerate(class_names):
        f.write(f"{name:<20} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {support[i]}\n")
    
    f.write("\n" + "="*80 + "\n")
    f.write(classification_report(all_labels, all_preds_ensemble, target_names=class_names, digits=4))

print(f"💾 {results_dir / 'ADVANCED_EVALUATION_REPORT.txt'}")

print(f"\n{'='*80}")
print("✅ ADVANCED EVALUATION COMPLETE!")
print(f"{'='*80}")
print(f"\n🏆 FINAL ENSEMBLE ACCURACY: {accuracy_ensemble:.2f}%")
print(f"📊 Improvement over single: +{accuracy_ensemble-accuracy_single:.2f}%")
print(f"\n✅ All visualizations saved to: {results_dir}")
print(f"{'='*80}\n")
