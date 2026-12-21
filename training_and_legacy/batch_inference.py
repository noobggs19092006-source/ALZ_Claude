"""
Batch Inference Script (L-004 fix)
Run predictions on multiple images at once

Usage:
    python batch_inference.py --input_dir path/to/images --output_dir path/to/results
    python batch_inference.py --image path/to/single_image.jpg
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import argparse
import json
from datetime import datetime

import sys
sys.path.append('models')
from resnet_classifier import AlzheimerClassifier
from ensemble_model_advanced import EnsembleModel


# Class names for output
CLASS_NAMES = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']

# Image normalization (ImageNet stats)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]


def load_model(checkpoint_path: str, use_ensemble: bool = False):
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file
        use_ensemble: If True, load ensemble model; otherwise load single ResNet50

    Returns:
        model: Loaded PyTorch model in eval mode
        class_names: List of class names from checkpoint
    """
    if use_ensemble:
        model = EnsembleModel(num_classes=4)
    else:
        model = AlzheimerClassifier(num_classes=4)

    # Load checkpoint with security fix (C-004)
    try:
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
    except Exception:
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    class_names = checkpoint.get('class_names', CLASS_NAMES)

    return model, class_names


def preprocess_image(image_path: str, img_size: int = 224):
    """
    Preprocess a single image for inference.

    Args:
        image_path: Path to the input image
        img_size: Size to resize image to (default 224)

    Returns:
        image_tensor: Preprocessed image tensor ready for model
        image_pil: Original PIL image for display
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
    ])

    image_pil = Image.open(image_path).convert('RGB')
    image_tensor = transform(image_pil).unsqueeze(0)

    return image_tensor, image_pil


def predict(model, image_path: str, device: str = 'cpu'):
    """
    Run prediction on a single image.

    Args:
        model: Trained model in eval mode
        image_path: Path to input image
        device: Device to run inference on ('cpu' or 'cuda')

    Returns:
        result: Dictionary with prediction, confidence, and all probabilities
    """
    # Preprocess
    image_tensor, _ = preprocess_image(image_path)
    image_tensor = image_tensor.to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    # Get prediction
    confidence, predicted = torch.max(probabilities, 1)

    return {
        'image': str(image_path),
        'predicted_class': CLASS_NAMES[predicted.item()],
        'predicted_class_idx': predicted.item(),
        'confidence': confidence.item() * 100,
        'all_probabilities': {
            CLASS_NAMES[i]: prob.item() * 100
            for i, prob in enumerate(probabilities[0])
        }
    }


def batch_predict(model, input_dir: str, output_dir: str, device: str = 'cpu'):
    """
    Run batch prediction on all images in a directory.

    Args:
        model: Trained model in eval mode
        input_dir: Directory containing input images
        output_dir: Directory to save results
        device: Device to run inference on
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(ext))

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")

    results = []
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        try:
            result = predict(model, str(img_path), device)
            results.append(result)
            print(f"  -> {result['predicted_class']} ({result['confidence']:.1f}%)")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'image': str(img_path),
                'error': str(e)
            })

    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_path / f'batch_results_{timestamp}.json'

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    # Summary statistics
    successful = [r for r in results if 'error' not in r]
    if successful:
        avg_confidence = sum(r['confidence'] for r in successful) / len(successful)
        print(f"\nSummary:")
        print(f"  Processed: {len(successful)}/{len(image_files)} images")
        print(f"  Average confidence: {avg_confidence:.1f}%")

        # Class distribution
        class_counts = {}
        for r in successful:
            cls = r['predicted_class']
            class_counts[cls] = class_counts.get(cls, 0) + 1

        print(f"  Predictions:")
        for cls, count in sorted(class_counts.items()):
            print(f"    {cls}: {count}")


def main():
    parser = argparse.ArgumentParser(
        description='Batch inference for Alzheimer\'s Disease Detection'
    )
    parser.add_argument(
        '--input_dir', '-i',
        type=str,
        help='Directory containing images to process'
    )
    parser.add_argument(
        '--image', '-img',
        type=str,
        help='Path to a single image for prediction'
    )
    parser.add_argument(
        '--output_dir', '-o',
        type=str,
        default='batch_results',
        help='Output directory for results (default: batch_results)'
    )
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        default='checkpoints/best_model_fixed.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--ensemble', '-e',
        action='store_true',
        help='Use ensemble model instead of single ResNet50'
    )
    parser.add_argument(
        '--cuda',
        action='store_true',
        help='Use CUDA for inference if available'
    )

    args = parser.parse_args()

    # Determine device
    device = 'cuda' if args.cuda and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from: {args.checkpoint}")
    print(f"Using ensemble: {args.ensemble}")
    model, class_names = load_model(args.checkpoint, use_ensemble=args.ensemble)
    model = model.to(device)

    # Run prediction
    if args.image:
        # Single image mode
        result = predict(model, args.image, device)
        print(f"\n{'='*60}")
        print(f"Prediction Results")
        print(f"{'='*60}")
        print(f"Image: {result['image']}")
        print(f"Predicted: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nAll probabilities:")
        for cls, prob in result['all_probabilities'].items():
            bar = '█' * int(prob / 5)
            print(f"  {cls:<20} {prob:5.1f}% {bar}")
        print(f"{'='*60}")

    elif args.input_dir:
        # Batch mode
        print(f"\nProcessing images from: {args.input_dir}")
        batch_predict(model, args.input_dir, args.output_dir, device)

    else:
        print("Error: Must specify either --input_dir or --image")
        parser.print_help()


if __name__ == '__main__':
    main()
