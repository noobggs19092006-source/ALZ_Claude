"""
Test script for FastAPI backend
Run this after starting the server with: python -m uvicorn main:app --reload
"""

import requests
import base64
from pathlib import Path

API_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("=" * 60)
    print("Testing Health Endpoint")
    print("=" * 60)

    response = requests.get(f"{API_URL}/api/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_predict(image_path: str):
    """Test prediction endpoint"""
    print("=" * 60)
    print("Testing Prediction Endpoint")
    print("=" * 60)

    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        print("Please provide a valid test image path")
        return

    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        data = {
            'age': 72,
            'gender': 'Male',
            'comorbidities': 'Hypertension, Diabetes'
        }

        print(f"Sending image: {image_path}")
        print(f"Patient data: {data}")
        print()

        response = requests.post(f"{API_URL}/api/predict", files=files, data=data)

        print(f"Status Code: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print(f"\n✅ Prediction Successful!")
            print(f"   Predicted Class: {result['predicted_class']}")
            print(f"   Confidence: {result['confidence_percentage']}")
            print(f"\n   Medication: {result['medication']['drug_class']}")
            print(f"   Progression: {result['progression']['estimated_timeline']}")

            # Verify images are base64
            images = result['images']
            for key, img_data in images.items():
                if img_data.startswith('data:image/png;base64,'):
                    print(f"   ✓ {key.capitalize()} image: Valid base64 ({len(img_data)} chars)")
                else:
                    print(f"   ✗ {key.capitalize()} image: Invalid format")
        else:
            print(f"\n❌ Prediction Failed!")
            print(f"   Error: {response.text}")

def test_invalid_file():
    """Test with invalid file type"""
    print("\n" + "=" * 60)
    print("Testing Invalid File Type")
    print("=" * 60)

    files = {'file': ('test.txt', b'not an image', 'text/plain')}
    response = requests.post(f"{API_URL}/api/predict", files=files)

    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")

if __name__ == "__main__":
    import sys

    # Check if server is running
    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        print("✅ Backend server is running!")
        print()
    except requests.exceptions.ConnectionError:
        print("❌ Backend server is NOT running!")
        print("   Start it with: python -m uvicorn main:app --reload")
        print("   Or: cd backend && uvicorn main:app --reload --port 8000")
        sys.exit(1)

    # Run tests
    test_health()

    # Test prediction if image path provided
    if len(sys.argv) > 1:
        test_predict(sys.argv[1])
    else:
        print("To test prediction, provide an image path:")
        print(f"   python test_api.py path/to/image.jpg")
        print()

    test_invalid_file()

    print("\n" + "=" * 60)
    print("Testing Complete!")
    print("=" * 60)
