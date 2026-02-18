"""
MedSAM3 Fine-tuning for Wound Tissue Segmentation
Frozen SAM3 encoder + trainable segmentation head
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm
import argparse
import warnings
warnings.filterwarnings('ignore')

SAM3_ROOT = Path("/root/sam3")
sys.path.insert(0, str(SAM3_ROOT))

from sam3 import build_sam3_image_model


# ============ Dataset ============
class WoundDataset(Dataset):
    PALETTE = {
        0: (0, 0, 0),
        1: (0, 255, 0),
        2: (255, 0, 0),
        3: (0, 0, 255),
        4: (255, 255, 0),
    }

    def __init__(self, data_root, split='train', img_size=1024):
        self.img_size = img_size
        name_file = f"labeled_{split}_names.txt" if split != 'test' else "test_names.txt"
        path = f"{data_root}/Labeled/{name_file}"
        with open(path) as f:
            self.names = [l.strip() for l in f if l.strip()]
        self.img_dir = f"{data_root}/Labeled/Original/Images"
        self.mask_dir = f"{data_root}/Labeled/Original/Annotations"

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(f"{self.img_dir}/{name}.png").convert('RGB')
        mask = Image.open(f"{self.mask_dir}/{name}.png").convert('RGB')
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        img_np = np.array(img, dtype=np.float32) / 255.0
        mask_np = np.array(mask)

        classmask = np.zeros(mask_np.shape[:2], dtype=np.int64)
        for cid, color in self.PALETTE.items():
            classmask[np.all(mask_np == np.array(color), axis=-1)] = cid

        img_t = torch.from_numpy(img_np).permute(2, 0, 1)
        mask_t = torch.from_numpy(classmask)
        return img_t, mask_t


# ============ Segmentation Head ============
class SegHead(nn.Module):
    """Upsample SAM3 features to full resolution and predict classes."""

    def __init__(self, in_ch, num_classes=5, target_size=512):
        super().__init__()
        self.target_size = target_size
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, x):
        x = self.layers(x)
        x = F.interpolate(x, size=(self.target_size, self.target_size),
                          mode='bilinear', align_corners=False)
        return x


# ============ Loss ============
class DiceCELoss(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.nc = num_classes

    def forward(self, pred, target):
        # CE
        ce = F.cross_entropy(pred, target)
        # Dice
        pred_soft = F.softmax(pred, dim=1)
        tgt = F.one_hot(target, self.nc).permute(0, 3, 1, 2).float()
        inter = (pred_soft * tgt).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + tgt.sum(dim=(2, 3))
        dice = (2 * inter + 1e-6) / (union + 1e-6)
        return ce + (1 - dice.mean())


def compute_dice(pred, target, nc=5):
    p = F.one_hot(pred, nc).permute(0, 3, 1, 2).float()
    t = F.one_hot(target, nc).permute(0, 3, 1, 2).float()
    inter = (p * t).sum(dim=(2, 3))
    union = p.sum(dim=(2, 3)) + t.sum(dim=(2, 3))
    return ((2 * inter + 1e-6) / (union + 1e-6)).mean().item()


def compute_per_class_dice(pred, target, nc=5):
    p = F.one_hot(pred, nc).permute(0, 3, 1, 2).float()
    t = F.one_hot(target, nc).permute(0, 3, 1, 2).float()
    inter = (p * t).sum(dim=(0, 2, 3))
    union = p.sum(dim=(0, 2, 3)) + t.sum(dim=(0, 2, 3))
    return ((2 * inter + 1e-6) / (union + 1e-6)).cpu().numpy()


# ============ Feature extraction helper ============
def extract_features(backbone, imgs, device):
    """Run SAM3 backbone and return the image feature tensor."""
    # SAM3 expects 1008x1008 input (patch_size=14, img_size=1008)
    imgs_1024 = F.interpolate(imgs, size=(1008, 1008),
                              mode='bilinear', align_corners=False)
    with torch.no_grad(), torch.cuda.amp.autocast():
        feats = backbone.forward_image(imgs_1024)

    # feats may be a dict or tensor; grab the 4-D image embedding
    if isinstance(feats, dict):
        for v in feats.values():
            if isinstance(v, torch.Tensor) and v.dim() == 4:
                return v
        # fallback: first value
        return next(iter(feats.values()))
    return feats


# ============ Main ============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/root/DFUTissueSegNet/DFUTissue')
    parser.add_argument('--checkpoint', default='/root/checkpoint.pt')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    args = parser.parse_args()

    device = torch.device('cuda')
    print(f"Device: {device}")

    # ---------- Load MedSAM3 ----------
    print("Loading MedSAM3 model...")
    bpe_path = str(SAM3_ROOT / "assets" / "bpe_simple_vocab_16e6.txt.gz")

    sam3 = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=None,
        load_from_HF=False,
    )

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    # strip common prefixes
    state_dict = {k.replace("detector.", ""): v for k, v in state_dict.items()}
    missing, unexpected = sam3.load_state_dict(state_dict, strict=False)
    print(f"  missing keys:    {len(missing)}")
    print(f"  unexpected keys: {len(unexpected)}")

    sam3 = sam3.to(device).eval()
    for p in sam3.parameters():
        p.requires_grad = False

    backbone = sam3.backbone
    enc_params = sum(p.numel() for p in backbone.parameters())
    print(f"MedSAM3 encoder: {enc_params / 1e6:.1f}M params (frozen)")

    # ---------- Probe feature shape ----------
    print("Probing encoder output shape...")
    dummy = torch.randn(1, 3, 1008, 1008, device=device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        probe = backbone.forward_image(dummy)
    if isinstance(probe, dict):
        for k, v in probe.items():
            if isinstance(v, torch.Tensor):
                print(f"  key={k}  shape={v.shape}  dtype={v.dtype}")
        feat_ch = None
        for v in probe.values():
            if isinstance(v, torch.Tensor) and v.dim() == 4:
                feat_ch = v.shape[1]
                feat_h = v.shape[2]
                break
    else:
        feat_ch = probe.shape[1]
        feat_h = probe.shape[2]
        print(f"  shape={probe.shape}")

    if feat_ch is None:
        print("ERROR: could not determine feature channels")
        return

    print(f"  Using feature channels={feat_ch}, spatial={feat_h}")
    del dummy, probe
    torch.cuda.empty_cache()

    # ---------- Seg head ----------
    head = SegHead(in_ch=feat_ch, num_classes=5, target_size=args.img_size).to(device)
    head_params = sum(p.numel() for p in head.parameters())
    print(f"Seg head: {head_params / 1e3:.1f}K params (trainable)")

    # ---------- Data ----------
    train_ds = WoundDataset(args.data_root, 'train', img_size=args.img_size)
    val_ds = WoundDataset(args.data_root, 'val', img_size=args.img_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # ---------- Optimizer ----------
    criterion = DiceCELoss(num_classes=5)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    CLASSES = ['Background', 'Epithelial', 'Granulation', 'Necrotic', 'Slough']

    # ---------- Training loop ----------
    best_dice = 0
    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        head.train()
        t_loss, t_dice = 0.0, 0.0

        pbar = tqdm(train_loader, desc=f"[Train] Epoch {epoch}/{args.epochs}")
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()

            feat = extract_features(backbone, imgs, device)
            logits = head(feat.float())
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            t_loss += loss.item()
            t_dice += compute_dice(logits.argmax(1), masks)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        t_loss /= len(train_loader)
        t_dice /= len(train_loader)

        # --- Validate ---
        head.eval()
        v_dice = 0.0
        all_per_class = []

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                feat = extract_features(backbone, imgs, device)
                logits = head(feat.float())
                pred = logits.argmax(1)
                v_dice += compute_dice(pred, masks)
                all_per_class.append(compute_per_class_dice(pred, masks))

        v_dice /= len(val_loader)
        per_class = np.mean(all_per_class, axis=0)
        scheduler.step()

        cls_str = " | ".join(f"{CLASSES[i]}: {per_class[i]:.3f}" for i in range(5))
        print(f"Epoch {epoch}: Loss={t_loss:.4f}  Train Dice={t_dice:.4f}  "
              f"Val Dice={v_dice:.4f}")
        print(f"  Per-class: {cls_str}")

        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(head.state_dict(), '/root/best_medsam3_head.pth')
            print(f"  >>> Saved best model! Dice={best_dice:.4f}")

    print(f"\nTraining complete! Best Val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
