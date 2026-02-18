"""
MedSAM3 Model with LoRA Adapters
Efficient fine-tuning with minimal parameter updates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class LoRA(nn.Module):
    """
    Low-Rank Adaptation layer.
    Injects trainable low-rank matrices into frozen pretrained weights.
    """
    
    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        
        # LoRA matrices: W + (B * A)
        # Freeze original weight, train A and B
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank
        
        # Initialize A with random values, B with zeros
        nn.init.normal_(self.lora_A, std=0.02)
        nn.init.zeros_(self.lora_B)
    
    def forward(self, x):
        """Compute LoRA modification: x @ (B @ A).T * scaling"""
        return (self.lora_B @ self.lora_A) * self.scaling


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA injection.
    Used to replace nn.Linear in ViT attention layers.
    """
    
    def __init__(self, original_linear, rank=8, alpha=16, dropout=0.1):
        super().__init__()
        self.original = original_linear
        self.original.requires_grad_(False)  # Freeze pretrained weights
        
        # LoRA adaptation
        self.lora = LoRA(
            in_features=original_linear.in_features,
            out_features=original_linear.out_features,
            rank=rank,
            alpha=alpha
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """Forward pass: original + LoRA modification"""
        return self.original(x) + self.dropout(self.lora(x))


class MedSAM3LoRA(nn.Module):
    """
    MedSAM3 with LoRA adapters for efficient fine-tuning.
    
    Architecture:
    - Image Encoder: ViT-based (frozen + LoRA)
    - Prompt Encoder: (frozen)
    - Mask Decoder: (trainable + LoRA)
    """
    
    def __init__(self, medsam_ckpt=None, rank=8, alpha=16):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        
        # Placeholder - will load actual MedSAM3
        self.image_encoder = None
        self.prompt_encoder = None
        self.mask_decoder = None
        
        if medsam_ckpt:
            self.load_medsam(medsam_ckpt)
    
    def load_medsam(self, ckpt_path):
        """
        Load MedSAM3 checkpoint and inject LoRA layers.
        """
        print(f"Loading MedSAM3 from {ckpt_path}...")
        
        # TODO: Load actual MedSAM3
        # This is a placeholder - actual implementation depends on MedSAM3's architecture
        # Typical structure:
        # - image_encoder: ViT-L/16 or ViT-B/16
        # - prompt_encoder: for points, boxes
        # - mask_decoder: transformer-based
        
        # Example of injecting LoRA into encoder:
        # for name, module in self.image_encoder.named_modules():
        #     if 'q_proj' in name or 'v_proj' in name:
        #         replace with LoRALinear(module, rank=self.rank, alpha=self.alpha)
        
        # Placeholder initialization
        self.image_encoder = nn.Identity()
        self.prompt_encoder = nn.Identity()
        self.mask_decoder = nn.Identity()
        
        print("MedSAM3 loaded with LoRA adapters")
    
    def forward(self, image, prompt=None):
        """
        Forward pass.
        
        Args:
            image: (B, 3, H, W) input image
            prompt: Optional prompt (point, box, etc.)
        
        Returns:
            logits: (B, num_classes, H, W) segmentation logits
        """
        # Extract features
        image_features = self.image_encoder(image)
        
        # Encode prompts (if any)
        if prompt is not None:
            prompt_features = self.prompt_encoder(prompt)
        else:
            prompt_features = None
        
        # Decode to mask
        logits = self.mask_decoder(image_features, prompt_features)
        
        return logits
    
    def freeze_encoder(self):
        """Freeze the image encoder (except LoRA)"""
        for name, param in self.image_encoder.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
    
    def get_trainable_params(self):
        """Get only trainable parameters (LoRA + decoder)"""
        return [p for p in self.parameters() if p.requires_grad]


def create_medsam_lora(config):
    """
    Factory function to create MedSAM3 with LoRA.
    """
    model = MedSAM3LoRA(
        medsam_ckpt=config.MEDSAM_CKPT,
        rank=config.LORA_RANK,
        alpha=config.LORA_ALPHA
    )
    
    # Freeze encoder, only train LoRA + decoder
    model.freeze_encoder()
    
    return model


# Placeholder for testing without actual MedSAM3
class SimpleSegmentationModel(nn.Module):
    """
    Simple U-Net like model for testing pipeline.
    Replace with MedSAM3 when available.
    """
    
    def __init__(self, in_channels=3, num_classes=5):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.dec2 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Output
        self.out = nn.Conv2d(64, num_classes, 1)
        
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        
        # Bottleneck
        b = self.bottleneck(p2)
        
        # Decoder
        d2 = self.up(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return self.out(d1)


def test_model():
    """Test the model architecture"""
    model = SimpleSegmentationModel(num_classes=5)
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    assert y.shape == (2, 5, 256, 256)
    print("Model test passed!")


if __name__ == "__main__":
    test_model()
