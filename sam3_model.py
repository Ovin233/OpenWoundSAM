"""
SAM3/MedSAM3 Model Wrapper for Wound Tissue Segmentation
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add SAM3 to path
SAM3_ROOT = Path("/Users/ovinhuang/.openclaw/workspace/sam3")
sys.path.insert(0, str(SAM3_ROOT))


def load_sam3_model(checkpoint_path=None, device='cuda'):
    """
    Load SAM3 model from checkpoint.
    
    Args:
        checkpoint_path: Path to SAM3 checkpoint (if None, uses default from HuggingFace)
        device: Device to load model on
    
    Returns:
        model: SAM3 model
        processor: SAM3 processor
    """
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    
    print(f"Loading SAM3 model from {checkpoint_path}...")
    
    # Build model
    model = build_sam3_image_model(
        device=device,
        checkpoint_path=checkpoint_path
    )
    
    # Load processor
    processor = Sam3Processor(model)
    
    return model, processor


class SAM3SegmentationModel(nn.Module):
    """
    Wrapper for SAM3 to do multi-class wound tissue segmentation.
    Uses SAM3 as backbone + custom head for tissue classification.
    """
    
    def __init__(self, sam3_model, num_classes=5, freeze_encoder=True):
        super().__init__()
        self.sam3_model = sam3_model
        self.num_classes = num_classes
        
        # Freeze SAM3 encoder if needed
        if freeze_encoder:
            for param in self.sam3_model.image_encoder.parameters():
                param.requires_grad = False
        
        # Get encoder output dimension
        encoder_dim = 256  # SAM3 ViT-B default
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Conv2d(encoder_dim, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1)
        )
    
    def forward(self, x):
        """
        Forward pass.
        Args:
            x: (B, 3, H, W) input image
        Returns:
            logits: (B, num_classes, H, W) segmentation logits
        """
        # Get SAM3 image embeddings
        with torch.no_grad():
            image_embeddings = self.sam3_model.image_encoder(x)
        
        # Apply custom classifier
        logits = self.classifier(image_embeddings)
        
        # Upsample to original size
        logits = torch.nn.functional.interpolate(
            logits, size=(x.shape[2], x.shape[3]), 
            mode='bilinear', align_corners=False
        )
        
        return logits


def create_sam3_model(checkpoint_path, num_classes=5, device='cuda'):
    """
    Factory function to create SAM3-based segmentation model.
    """
    # Load SAM3
    sam3_model, processor = load_sam3_model(checkpoint_path, device)
    
    # Wrap with classification head
    model = SAM3SegmentationModel(sam3_model, num_classes=num_classes)
    
    return model, processor


# Test function
def test_sam3_loading():
    """Test loading SAM3 model"""
    checkpoint = "/Users/ovinhuang/.openclaw/workspace/sam3_weights/checkpoint.pt"
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        model, processor = load_sam3_model(checkpoint, device)
        print("SAM3 model loaded successfully!")
        print(f"Model: {model.__class__.__name__}")
        
        # Test forward pass
        test_input = torch.randn(1, 3, 256, 256).to(device)
        with torch.no_grad():
            output = model.image_encoder(test_input)
        print(f"Image encoder output shape: {output.shape}")
        
    except Exception as e:
        print(f"Error loading SAM3: {e}")
        print("Will use SimpleSegmentationModel as fallback")


if __name__ == "__main__":
    test_sam3_loading()
