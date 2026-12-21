"""
Custom Image Inference Script
Test the model on your own MRI images
"""

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import sys

sys.path.append('models')
from resnet_classifier import AlzheimerClassifier

# Configuration
CHECKPOINT_PATH = 'checkpoints/best_model_fixed.pth'
CLASS_NAMES = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
IMG_SIZE = 224

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

def load_model():
    """Load trained model"""
    model = AlzheimerClassifier(num_classes=4)
    checkpoint = torch.load(CHECKPOINT_PATH, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.cuda()
    return model

def predict_image(model, image_path):
    """Make prediction on single image"""
    # Load and preprocess
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).cuda()

    # Forward pass
    with torch.no_grad():
        output = model(image_tensor)
        probs = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return CLASS_NAMES[predicted.item()], confidence.item() * 100, probs[0]

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Alzheimer\'s Detection Inference')
    parser.add_argument('--image', type=str, required=True, help='Path to MRI image')
    args = parser.parse_args()

    # Load model
    print("Loading model...")
    model = load_model()
    print(f"✅ Model loaded from {CHECKPOINT_PATH}")

    # Make prediction
    print(f"\nAnalyzing: {args.image}")
    prediction, confidence, class_probs = predict_image(model, args.image)

    # Display results
    print("\n" + "="*60)
    print(f"📊 PREDICTION RESULTS")
    print("="*60)
    print(f"Predicted Class: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nClass Probabilities:")
    for i, name in enumerate(CLASS_NAMES):
        prob = class_probs[i].item() * 100
        bar = '█' * int(prob / 5)
        print(f"  {name:<20} {prob:>6.2f}% {bar}")
    print("="*60)

if __name__ == "__main__":
    main()
