"""
Adaptive Loss Functions for Wound Tissue Segmentation
Combines: Weighted Dice + Focal + Boundary Dice + Ratio Loss
With learnable adaptive weights (Kendall et al.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLoss(nn.Module):
    """
    Adaptive Multi-Component Loss with learnable weights.
    L = exp(-s1) * Dice + exp(-s2) * Focal + exp(-s3) * Boundary + exp(-s4) * Ratio
    """
    
    def __init__(self, num_classes=5, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        
        # Learnable log(sigma) parameters (log variance for uncertainty)
        # Initialize with zeros (sigma = 1, equal weights)
        self.log_vars = nn.Parameter(torch.zeros(4))
        
        # Loss components
        self.dice_loss = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.focal_loss = FocalLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.boundary_loss = BoundaryLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ratio_loss = RatioLoss(num_classes=num_classes, ignore_index=ignore_index)
        
        # Clinical tissue ratio targets (from wound care literature)
        # Typical wound: Granulation ~60%, Slough ~20%, Necrotic ~10%, Epithelial ~10%
        self.register_buffer('target_ratios', torch.tensor([0.0, 0.6, 0.2, 0.1, 0.1]))
    
    def forward(self, logits, targets, boundary_targets=None):
        """
        Args:
            logits: Model output (B, C, H, W)
            targets: Ground truth masks (B, H, W)
            boundary_targets: Boundary masks (B, H, W), optional
        """
        # Compute individual losses
        L_dice = self.dice_loss(logits, targets)
        L_focal = self.focal_loss(logits, targets)
        L_boundary = self.boundary_loss(logits, targets) if boundary_targets is not None else torch.tensor(0.0)
        L_ratio = self.ratio_loss(logits, targets)
        
        # Adaptive weighting (Kendall et al.)
        # Weight = exp(-log_sigma), Loss term = exp(-log_sigma) * L + log_sigma
        loss_dice = torch.exp(-self.log_vars[0]) * L_dice + self.log_vars[0]
        loss_focal = torch.exp(-self.log_vars[1]) * L_focal + self.log_vars[1]
        loss_boundary = torch.exp(-self.log_vars[2]) * L_boundary + self.log_vars[2]
        loss_ratio = torch.exp(-self.log_vars[3]) * L_ratio + self.log_vars[3]
        
        total_loss = loss_dice + loss_focal + loss_boundary + loss_ratio
        
        return total_loss, {
            'dice': L_dice.item(),
            'focal': L_focal.item(),
            'boundary': L_boundary.item(),
            'ratio': L_ratio.item(),
            'total': total_loss.item()
        }


class DiceLoss(nn.Module):
    """Weighted Dice Loss for multi-class segmentation"""
    
    def __init__(self, num_classes=5, ignore_index=0, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
        
        # Inverse frequency class weights (more weight to rare classes)
        # Will be computed dynamically based on batch
        self.register_buffer('class_weights', torch.ones(num_classes))
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W) - raw logits
            targets: (B, H, W) - class indices
        """
        # Compute class weights based on inverse frequency
        if self.training:
            class_counts = torch.bincount(targets.flatten(), minlength=self.num_classes)
            class_counts[class_counts == 0] = 1  # Avoid division by zero
            weights = 1.0 / class_counts.float()
            weights = weights / weights.sum() * self.num_classes
            self.class_weights = weights
        
        # Softmax over classes
        probs = F.softmax(logits, dim=1)
        
        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        # Compute Dice per class
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Apply class weights
        dice = dice * self.class_weights.view(1, -1)
        
        # Return 1 - dice (lower is better)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, num_classes=5, ignore_index=0, alpha=0.25, gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        ce_loss = F.cross_entropy(logits, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary-aware Dice Loss.
    Uses morphological operations to extract boundaries from masks.
    """
    
    def __init__(self, num_classes=5, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
    
    def _get_boundary(self, mask):
        """
        Extract boundary using morphological dilation.
        Boundary = Dilation(mask) - Erosion(mask)
        """
        import scipy.ndimage as ndimage
        
        boundaries = []
        for b in range(mask.shape[0]):
            class_boundaries = []
            for c in range(1, self.num_classes):  # Skip background
                binary = (mask[b] == c).float()
                
                # Morphological operations
                eroded = ndimage.binary_erosion(binary.cpu().numpy()).astype(np.float32)
                dilated = ndimage.binary_dilation(binary.cpu().numpy()).astype(np.float32)
                
                boundary = torch.from_numpy(dilated - eroded).to(mask.device)
                class_boundaries.append(boundary)
            
            boundaries.append(torch.stack(class_boundaries, dim=0))
        
        return torch.stack(boundaries, dim=0)
    
    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        
        # Get boundaries
        target_boundary = self._get_boundary(targets)
        pred_boundary = self._get_boundary(targets)  # Use GT boundaries for supervision
        
        # Boundary Dice
        intersection = (probs[:, 1:] * target_boundary).sum(dim=(2, 3))
        union = probs[:, 1:].sum(dim=(2, 3)) + target_boundary.sum(dim=(2, 3))
        
        boundary_dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        
        return 1.0 - boundary_dice.mean()


class RatioLoss(nn.Module):
    """
    Tissue Proportion Loss.
    Penalizes deviations from clinically plausible tissue ratios.
    """
    
    def __init__(self, num_classes=5, ignore_index=0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        
        # Clinical targets (can be adjusted based on wound type)
        # Typical: Granulation (most), Slough, Necrotic, Epithelial
        # Background is ignored
        self.register_buffer('target_ratios', torch.tensor([0.0, 0.5, 0.25, 0.15, 0.1]))
    
    def forward(self, logits, targets):
        """
        Compute tissue ratio loss based on predicted probabilities.
        """
        probs = F.softmax(logits, dim=1)
        
        # Compute predicted ratios (mean over batch)
        batch_ratios = probs.mean(dim=(2, 3))  # (B, C)
        
        # Target ratios (broadcast to batch)
        target_ratios = self.target_ratios.unsqueeze(0).expand(batch_ratios.shape[0], -1)
        
        # MSE loss on ratios (excluding background)
        ratio_loss = F.mse_loss(batch_ratios[:, 1:], target_ratios[:, 1:])
        
        return ratio_loss


# Standalone functions for easy use
def dice_coefficient(pred, target, num_classes=5, ignore_index=0):
    """Compute Dice coefficient per class"""
    pred = pred.argmax(dim=1)
    
    # Move to CPU for computation
    pred = pred.cpu()
    target = target.cpu()
    
    dice_scores = []
    for c in range(num_classes):
        if c == ignore_index:
            continue
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_scores.append(dice.item())
    
    return dice_scores


def compute_metrics(pred, target, num_classes=5, ignore_index=0):
    """Compute segmentation metrics"""
    from sklearn.metrics import confusion_matrix
    
    # Move to CPU and convert to numpy
    pred = pred.argmax(dim=1).cpu().flatten().numpy()
    target = target.cpu().flatten().numpy()
    
    # Filter ignore index
    mask = (target != ignore_index)
    pred = pred[mask]
    target = target[mask]
    
    # Confusion matrix
    cm = confusion_matrix(target, pred, labels=list(range(num_classes)))
    
    # Per-class metrics
    metrics = {}
    for c in range(num_classes):
        if c == ignore_index:
            continue
        tp = cm[c, c] if c < cm.shape[0] else 0
        fp = cm[:, c].sum() - tp if c < cm.shape[0] else 0
        fn = cm[c, :].sum() - tp if c < cm.shape[0] else 0
        
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        metrics[f'class_{c}_precision'] = precision
        metrics[f'class_{c}_recall'] = recall
        metrics[f'class_{c}_f1'] = f1
    
    # Mean metrics
    class_precisions = [metrics[f'class_{c}_precision'] for c in range(1, num_classes)]
    class_recalls = [metrics[f'class_{c}_recall'] for c in range(1, num_classes)]
    class_f1s = [metrics[f'class_{c}_f1'] for c in range(1, num_classes)]
    
    metrics['mPrecision'] = sum(class_precisions) / len(class_precisions)
    metrics['mRecall'] = sum(class_recalls) / len(class_recalls)
    metrics['mF1'] = sum(class_f1s) / len(class_f1s)
    
    return metrics
