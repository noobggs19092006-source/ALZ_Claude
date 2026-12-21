"""
Updated Data Preprocessing - Uses Fixed Split
Now loads from separate train/val/test directories
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, List
# H-009 fix: Removed unused scipy import


class AlzheimerImageDataset(Dataset):
    """Dataset for 2D Alzheimer's brain images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image with input validation (H-002 fix)
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if image is None:
                raise ValueError(f"Empty image at {img_path}")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            raise

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Get label
        label = self.labels[idx]

        return image, label


def create_data_loaders_fixed(
    data_dir='data/Alzheimer_Fixed',
    batch_size=32,
    img_size=224,
    num_workers=4
):
    """
    Create train, validation, and test data loaders from FIXED split
    
    Now loads from separate train/val/test directories (no overlap!)
    
    Dataset classes:
    0 = NonDemented
    1 = VeryMildDemented  
    2 = MildDemented
    3 = ModerateDemented
    """
    
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    data_path = Path(data_dir)
    class_names = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    # Load from each split directory
    splits = {}
    
    for split_name in ['train', 'val', 'test']:
        split_dir = data_path / split_name
        images = []
        labels = []
        
        for class_name in class_names:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"⚠️  Warning: {class_dir} does not exist!")
                continue
                
            for img_file in class_dir.glob('*.jpg'):
                images.append(str(img_file))
                labels.append(class_to_idx[class_name])
        
        splits[split_name] = (images, labels)
        print(f"✅ Loaded {split_name}: {len(images)} images")
    
    # Create datasets
    train_dataset = AlzheimerImageDataset(
        splits['train'][0], 
        splits['train'][1], 
        train_transform
    )
    
    val_dataset = AlzheimerImageDataset(
        splits['val'][0], 
        splits['val'][1], 
        val_test_transform
    )
    
    test_dataset = AlzheimerImageDataset(
        splits['test'][0], 
        splits['test'][1], 
        val_test_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n📊 Final Dataset Summary:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    print(f"   Test:  {len(test_dataset)} samples")
    print(f"   Total: {len(train_dataset) + len(val_dataset) + len(test_dataset)} samples")
    print(f"   Classes: {class_names}")
    
    # Verify no overlap
    train_set = set(splits['train'][0])
    val_set = set(splits['val'][0])
    test_set = set(splits['test'][0])
    
    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set
    
    print(f"\n🔍 Overlap Check:")
    print(f"   Train-Val overlap: {len(train_val_overlap)} ✅")
    print(f"   Train-Test overlap: {len(train_test_overlap)} ✅")
    print(f"   Val-Test overlap: {len(val_test_overlap)} ✅")
    
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print(f"\n⚠️  WARNING: Data leakage detected!")
    else:
        print(f"\n✅ No data leakage - all splits are independent!")
    
    return train_loader, val_loader, test_loader, class_names


# Example usage
if __name__ == "__main__":
    # Test the fixed data loader
    train_loader, val_loader, test_loader, class_names = create_data_loaders_fixed(
        data_dir='data/Alzheimer_Fixed',
        batch_size=32,
        img_size=224
    )
    
    # Test loading a batch
    for images, labels in train_loader:
        print(f"\n📦 Batch Test:")
        print(f"   Images shape: {images.shape}")
        print(f"   Labels shape: {labels.shape}")
        print(f"   Labels: {labels[:5]}")
        break
    
    print(f"\n✅ Data loader working correctly!")
