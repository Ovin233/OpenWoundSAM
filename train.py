"""
Training Script for Wound Tissue Segmentation with MedSAM3 + LoRA
"""

import os
import sys
import argparse
import time
from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.optim as optim
# from torch.utils.tensorboard import SummaryWriter  # Optional
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import *
from dataset import WoundTissueDataset, get_dataloaders
from model import SimpleSegmentationModel, create_medsam_lora
from loss import AdaptiveLoss, dice_coefficient, compute_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train Wound Tissue Segmentation Model")
    parser.add_argument('--data_root', type=str, default=DATA_ROOT, help='Path to dataset')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='Batch size')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE, help='Learning rate')
    parser.add_argument('--use_lora', action='store_true', help='Use LoRA (requires MedSAM3)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Save directory')
    return parser.parse_args()


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    metrics_history = {'dice': [], 'f1': []}
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Compute loss
        loss, loss_dict = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        with torch.no_grad():
            dice_scores = dice_coefficient(outputs, masks, num_classes=NUM_CLASSES)
            metrics_history['dice'].append(np.mean(dice_scores[1:]))  # Exclude background
        
        total_loss += loss.item()
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{np.mean(dice_scores[1:]):.4f}"})
    
    avg_loss = total_loss / len(train_loader)
    avg_dice = np.mean(metrics_history['dice'])
    
    return avg_loss, avg_dice


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_dice = []
    all_f1 = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Loss
            loss, _ = criterion(outputs, masks)
            total_loss += loss.item()
            
            # Metrics
            dice_scores = dice_coefficient(outputs, masks, num_classes=NUM_CLASSES)
            metrics = compute_metrics(outputs, masks, num_classes=NUM_CLASSES)
            
            all_dice.append(np.mean(dice_scores[1:]))
            all_f1.append(metrics['mF1'])
    
    avg_loss = total_loss / len(val_loader)
    avg_dice = np.mean(all_dice)
    avg_f1 = np.mean(all_f1)
    
    return avg_loss, avg_dice, avg_f1


def main():
    args = parse_args()
    
    # Setup - prefer MPS (Apple Silicon) over CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data using get_dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=0,  # Use 0 for Mac to avoid issues
        use_mps=(device.type == 'mps')
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    if args.use_lora:
        print("Using MedSAM3 + LoRA (requires checkpoint)")
        model = create_medsam_lora(globals()['config'])
    else:
        print("Using Simple Segmentation Model (for testing)")
        model = SimpleSegmentationModel(num_classes=NUM_CLASSES)
    
    model = model.to(device)
    
    # Loss and optimizer
    criterion = AdaptiveLoss(num_classes=NUM_CLASSES)
    criterion = criterion.to(device)
    
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    best_dice = 0
    history = {'train_loss': [], 'train_dice': [], 'val_loss': [], 'val_dice': [], 'val_f1': []}
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, device, epoch+1)
        
        # Validate
        val_loss, val_dice, val_f1 = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Log history
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_f1'].append(val_f1)
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}, Val F1: {val_f1:.4f}")
        
        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            save_path = save_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'dice': best_dice,
            }, save_path)
            print(f"Saved best model to {save_path}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            save_path = save_dir / f'checkpoint_epoch_{epoch+1}.pth'
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, save_path)
    
    # Save training history
    with open(save_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete! Best Dice: {best_dice:.4f}")


if __name__ == '__main__':
    main()
