"""
Create Proper Train/Val/Test Split
Fixes the data leakage issue
"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random
from tqdm import tqdm

def create_proper_split(
    source_dir='data/Alzheimer_s Dataset/train',
    output_dir='data/Alzheimer_Fixed',
    test_size=0.20,
    val_size=0.15,
    random_seed=42
):
    """
    Create proper train/val/test split from the train directory
    (since train and test are identical, we only use train)
    
    Args:
        source_dir: Original train directory
        output_dir: Where to save the fixed split
        test_size: Fraction for test set (0.20 = 20%)
        val_size: Fraction for validation set (0.15 = 15%)
        random_seed: For reproducibility
    """
    
    random.seed(random_seed)
    
    print("="*80)
    print("🔧 CREATING PROPER TRAIN/VAL/TEST SPLIT")
    print("="*80)
    print()
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        for class_name in ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']:
            (output_path / split / class_name).mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Source: {source_dir}")
    print(f"📂 Output: {output_dir}")
    print(f"   Test size: {test_size*100:.0f}%")
    print(f"   Val size:  {val_size*100:.0f}%")
    print(f"   Train size: {(1-test_size-val_size)*100:.0f}%")
    print()
    
    classes = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
    
    total_stats = {
        'train': 0,
        'val': 0,
        'test': 0
    }
    
    for class_name in classes:
        print(f"Processing {class_name}...")
        
        class_dir = source_path / class_name
        all_images = list(class_dir.glob('*.jpg'))
        
        print(f"   Total images: {len(all_images)}")
        
        # First split: train+val vs test
        train_val, test = train_test_split(
            all_images,
            test_size=test_size,
            random_state=random_seed
        )
        
        # Second split: train vs val
        train, val = train_test_split(
            train_val,
            test_size=val_size / (1 - test_size),
            random_state=random_seed
        )
        
        print(f"   → Train: {len(train)}")
        print(f"   → Val:   {len(val)}")
        print(f"   → Test:  {len(test)}")
        
        # Copy files
        for img_path in tqdm(train, desc=f"   Copying train", leave=False):
            shutil.copy2(img_path, output_path / 'train' / class_name / img_path.name)
        
        for img_path in tqdm(val, desc=f"   Copying val", leave=False):
            shutil.copy2(img_path, output_path / 'val' / class_name / img_path.name)
        
        for img_path in tqdm(test, desc=f"   Copying test", leave=False):
            shutil.copy2(img_path, output_path / 'test' / class_name / img_path.name)
        
        total_stats['train'] += len(train)
        total_stats['val'] += len(val)
        total_stats['test'] += len(test)
        
        print()
    
    print("="*80)
    print("✅ SPLIT COMPLETE!")
    print("="*80)
    print()
    print("📊 Final Distribution:")
    print(f"   Train: {total_stats['train']} samples ({100*total_stats['train']/6400:.1f}%)")
    print(f"   Val:   {total_stats['val']} samples ({100*total_stats['val']/6400:.1f}%)")
    print(f"   Test:  {total_stats['test']} samples ({100*total_stats['test']/6400:.1f}%)")
    print()
    print(f"💾 Data saved to: {output_dir}")
    print()
    print("🎯 Next steps:")
    print("   1. Update your data loading to use 'data/Alzheimer_Fixed'")
    print("   2. Retrain your model")
    print("   3. Expect accuracy around 85-92% (realistic!)")
    print()

if __name__ == "__main__":
    create_proper_split()
    
    print("="*80)
    print("⚠️  IMPORTANT NOTES")
    print("="*80)
    print()
    print("1. Your 99.73% was due to seeing test data during training")
    print("2. The new accuracy will be MUCH LOWER (85-92%)")
    print("3. This is NORMAL and EXPECTED for medical imaging")
    print("4. Lower accuracy is MORE HONEST and PUBLISHABLE")
    print()
    print("5. In your report, you can say:")
    print('   "We initially achieved 99.73% but discovered data')
    print('    leakage in the original dataset. After proper')
    print('    splitting, we achieved XX.XX% which represents')
    print('    true generalization performance."')
    print()
    print("   This shows:")
    print("   ✅ Critical thinking")
    print("   ✅ Scientific integrity")
    print("   ✅ Proper methodology")
    print()
