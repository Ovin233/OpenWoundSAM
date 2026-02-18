"""
Dataset Loaders for Wound Tissue Segmentation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
import torch

# Color mappings for different tissue types
# DFUTissue: RGB palette-based masks (0=Background, 1=Granulation, 2=Slough, 3=Necrotic)
DFU_PALETTE = {
    (0, 0, 0): 0,       # Background - Black
    (255, 0, 0): 1,     # Granulation - Red
    (255, 255, 0): 2,   # Slough - Yellow
    (0, 0, 255): 3,     # Necrotic - Blue (original dataset uses blue for black)
}


def rgb_to_class_index(mask_rgb):
    """
    Convert RGB mask to class indices.
    DFUTissue stores class indices as (k, k, k) - same value in all 3 channels.
    So we can just take one channel.
    Args:
        mask_rgb: (H, W, 3) RGB numpy array
    Returns:
        mask_index: (H, W) class index numpy array
    """
    # Take red channel (all channels have same value)
    mask_index = mask_rgb[:, :, 0].astype(np.int64)
    return mask_index


class WoundTissueDataset(Dataset):
    """
    Dataset for wound tissue segmentation.
    Supports both labeled (GT) and unlabeled (pseudo-labeled) data.
    """
    
    def __init__(self, data_root, split="train", transform=None, is_labeled=True):
        """
        Args:
            data_root: Root directory of the dataset
            split: 'train', 'val', or 'test'
            transform: Augmentation transforms
            is_labeled: True for GT labels, False for pseudo-labels
        """
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.is_labeled = is_labeled
        
        # Load file lists
        if "DFUTissue" in str(data_root):
            self._load_dfutissue()
        elif "woundtissue" in str(data_root):
            self._load_woundtissue()
        else:
            raise ValueError(f"Unknown dataset: {data_root}")
    
    def _load_dfutissue(self):
        """Load DFUTissue dataset structure"""
        labeled_dir = self.data_root / "Labeled"
        
        # Load train/val/test splits
        if self.split == "train":
            names_file = labeled_dir / "labeled_train_names.txt"
        elif self.split == "val":
            names_file = labeled_dir / "labeled_val_names.txt"
        else:  # test
            names_file = labeled_dir / "test_names.txt"
        
        with open(names_file, 'r') as f:
            names = [line.strip() for line in f.readlines()]
        
        # Images are in TrainVal subfolder
        self.image_dir = labeled_dir / "Padded" / "Images" / "TrainVal"
        self.mask_dir = labeled_dir / "Padded" / "Annotations" / "TrainVal"
        
        # Filter to only existing files
        self.image_names = []
        for name in names:
            img_path = self.image_dir / f"{name}.png"
            if img_path.exists():
                self.image_names.append(name)
        
        print(f"Loaded {len(self.image_names)} images from DFUTissue ({self.split})")
    
    def _load_woundtissue(self):
        """Load WoundTissue dataset (13 images)"""
        self.image_dir = self.data_root / "image"
        self.mask_dir = self.data_root / "label"
        
        # Get all images
        images = sorted(list(self.image_dir.glob("*.png")))
        self.image_names = [img.stem for img in images]
        
        print(f"Loaded {len(self.image_names)} images from WoundTissue")
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        name = self.image_names[idx]
        
        # Load image (use PIL instead of cv2)
        img_path = self.image_dir / f"{name}.png"
        if not img_path.exists():
            img_path = self.image_dir / f"{name}.jpg"
        
        # Load as RGB
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Load mask
        if self.is_labeled:
            mask_path = self.mask_dir / f"{name}.png"
            if mask_path.exists():
                # DFUTissue masks are RGB palette, need to convert
                mask_rgb = Image.open(mask_path).convert('RGB')
                mask_rgb = np.array(mask_rgb)
                mask = rgb_to_class_index(mask_rgb)
            else:
                mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.int64)
        else:
            # Pseudo-label or empty mask
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.int64)
        
        # Apply transforms (if albumentations is installed)
        if self.transform is not None:
            try:
                import albumentations as A
                if isinstance(self.transform, A.Compose):
                    augmented = self.transform(image=image, mask=mask)
                    image = augmented['image']
                    mask = augmented['mask']
            except:
                pass  # Fallback to no augmentation
        
        # Resize if needed (for SimpleSegmentationModel)
        if image.shape[0] != 256 or image.shape[1] != 256:
            from PIL import Image as PILImage
            # Resize image
            pil_img = PILImage.fromarray(image)
            pil_img = pil_img.resize((256, 256), PILImage.BILINEAR)
            image = np.array(pil_img)
            # Resize mask
            pil_mask = PILImage.fromarray(mask.astype(np.uint8))
            pil_mask = pil_mask.resize((256, 256), PILImage.NEAREST)
            mask = np.array(pil_mask).astype(np.int64)
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).long()
        
        return {
            'image': image,
            'mask': mask,
            'filename': name,
            'is_labeled': self.is_labeled
        }


def get_dataloaders(data_root, batch_size=4, num_workers=2, image_size=256, use_mps=False):
    """
    Create train/val/test dataloaders.
    """
    train_dataset = WoundTissueDataset(
        data_root=data_root,
        split="train",
        is_labeled=True
    )
    
    val_dataset = WoundTissueDataset(
        data_root=data_root,
        split="val",
        is_labeled=True
    )
    
    test_dataset = WoundTissueDataset(
        data_root=data_root,
        split="test",
        is_labeled=True
    )
    
    # Don't use pin_memory on MPS (not supported)
    pin_memory = not use_mps and torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader


# Test dataset loading
def test_dataset():
    """Test dataset loading"""
    from config import DATA_ROOT
    
    print("Testing dataset loading...")
    train_loader, val_loader, test_loader = get_dataloaders(DATA_ROOT)
    
    # Get one batch
    batch = next(iter(train_loader))
    print(f"Image batch shape: {batch['image'].shape}")
    print(f"Mask batch shape: {batch['mask'].shape}")
    print(f"Unique mask values: {torch.unique(batch['mask'])}")
    print(f"Filename: {batch['filename']}")
    
    print("\nDataset test passed!")


if __name__ == "__main__":
    test_dataset()
