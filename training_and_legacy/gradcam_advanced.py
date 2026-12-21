"""
Enhanced Grad-CAM Visualization
Creates publication-quality explainability visualizations
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append('models')
from ensemble_model_advanced import EnsembleModel
from preprocessing_fixed import create_data_loaders_fixed

class GradCAM:
    """Grad-CAM implementation with proper hook management (C-002 fix)"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_forward = None
        self.hook_backward = None

        # Register hooks and store handles for removal
        self.hook_forward = target_layer.register_forward_hook(self.save_activation)
        self.hook_backward = target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Properly remove hooks to prevent memory leaks (C-002 fix)"""
        if self.hook_forward is not None:
            self.hook_forward.remove()
            self.hook_forward = None
        if self.hook_backward is not None:
            self.hook_backward.remove()
            self.hook_backward = None
    
    def generate_cam(self, input_image, target_class=None):
        # Forward pass
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination
        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy(), output

def create_gradcam_visualization(original_img, cam, prediction, confidence, true_label, class_names):
    """
    Create beautiful Grad-CAM visualization
    """
    # Resize CAM to match image
    cam_resized = cv2.resize(cam, (original_img.shape[1], original_img.shape[0]))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Superimpose
    superimposed = heatmap * 0.4 + original_img * 0.6
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].imshow(original_img.astype(np.uint8))
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(cam_resized, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Superimposed
    axes[2].imshow(superimposed)
    axes[2].set_title('Prediction: Highlighted', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Add prediction info
    pred_text = f"Predicted: {class_names[prediction]} ({confidence:.1f}%)"
    true_text = f"True: {class_names[true_label]}"
    color = 'green' if prediction == true_label else 'red'
    
    fig.suptitle(f'{pred_text} | {true_text}',
                fontsize=14, fontweight='bold', color=color)
    
    plt.tight_layout()
    return fig

def main():
    print("="*80)
    print("🔍 ENHANCED GRAD-CAM VISUALIZATION")
    print("="*80 + "\n")
    
    # Load model
    print("📥 Loading ensemble model...")
    model = EnsembleModel(num_classes=4).cuda()
    # C-004 fix: Use weights_only=True for security (requires PyTorch 2.0+)
    # If this fails due to old checkpoint format, re-save checkpoints with weights_only=True
    try:
        checkpoint = torch.load('checkpoints_advanced/ensemble_best.pth', weights_only=True)
    except Exception as e:
        print(f"⚠️ weights_only=True failed ({e}), falling back to False")
        print("   Consider re-training or re-saving checkpoints")
        checkpoint = torch.load('checkpoints_advanced/ensemble_best.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    class_names = checkpoint['class_names']
    print(f"✅ Model loaded\n")
    
    # Setup Grad-CAM for ResNet50 (first model in ensemble)
    target_layer = model.resnet50.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    # C-004 fix: Use weights_only=True for security
    # Note: If checkpoint was saved with old pickle format, may need to re-save
    
    # Load test data
    print("📊 Loading test data...")
    _, _, test_loader, _ = create_data_loaders_fixed(data_dir='data/Alzheimer_Fixed', batch_size=1)
    
    # Get samples from each class
    print("🎨 Generating Grad-CAM visualizations...\n")
    samples_per_class = 5
    class_samples = {i: [] for i in range(len(class_names))}
    
    results_dir = Path('results_advanced/gradcam_samples')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect samples
    for images, labels in test_loader:
        for i, label in enumerate(labels):
            label = label.item()
            if len(class_samples[label]) < samples_per_class:
                class_samples[label].append((images[i:i+1], label))
        
        if all(len(samples) >= samples_per_class for samples in class_samples.values()):
            break
    
    # Generate visualizations
    all_correct = 0
    all_total = 0
    
    for class_idx, samples in class_samples.items():
        print(f"📸 {class_names[class_idx]}:")
        
        for sample_idx, (image, true_label) in enumerate(samples):
            # Forward pass with Grad-CAM
            image_cuda = image.cuda()
            cam, output = gradcam.generate_cam(image_cuda)
            
            # Get prediction
            probs = F.softmax(output, dim=1)
            confidence = probs.max().item() * 100
            prediction = output.argmax(dim=1).item()
            
            # Denormalize image for visualization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_denorm = image * std + mean
            img_denorm = img_denorm.squeeze(0).permute(1, 2, 0).numpy()
            img_denorm = np.clip(img_denorm * 255, 0, 255)
            
            # Create visualization
            fig = create_gradcam_visualization(
                img_denorm, cam, prediction, confidence, true_label, class_names
            )
            
            # Save
            filename = f'{class_names[class_idx]}_sample_{sample_idx+1}.png'
            fig.savefig(results_dir / filename, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            # Stats
            all_total += 1
            if prediction == true_label:
                all_correct += 1
                print(f"   ✅ Sample {sample_idx+1}: {confidence:.1f}% confidence")
            else:
                print(f"   ❌ Sample {sample_idx+1}: Predicted {class_names[prediction]} ({confidence:.1f}%)")
        
        print()
    
    print(f"{'='*80}")
    print(f"✅ GRAD-CAM GENERATION COMPLETE!")
    print(f"{'='*80}")
    print(f"\n📊 Statistics:")
    print(f"   Total samples: {all_total}")
    print(f"   Correct: {all_correct}/{all_total} ({100*all_correct/all_total:.1f}%)")
    print(f"\n💾 Saved to: {results_dir}")
    print(f"   {len(list(results_dir.glob('*.png')))} visualizations created")
    print(f"\n{'='*80}\n")

    # C-002 fix: Clean up hooks to prevent memory leaks
    gradcam.remove_hooks()
    print("✅ Hooks properly removed - no memory leaks")

if __name__ == "__main__":
    main()
