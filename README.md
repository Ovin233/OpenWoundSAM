# Wound Tissue Segmentation with MedSAM3 + LoRA

## Project Structure

```
wound_sam3/
├── config.py          # Configuration parameters
├── dataset.py         # Dataset loaders
├── model.py           # MedSAM3 + LoRA model
├── loss.py            # Adaptive loss functions
├── train.py           # Training script
├── scripts/           # Utility scripts
│   └── generate_pseudo_labels.py
└── checkpoints/       # Saved models
```

## Quick Start

### 1. Environment Setup
```bash
# Install dependencies
pip install torch torchvision
pip install albumentations scikit-learn tqdm
pip install opencv-python scipy
```

### 2. Download Data
- **DFUTissue**: Cloned to `../DFUTissueSegNet/`
- **WoundTissue**: In `../woundtissue/`
- **FUSeg**: Register at https://fusc.grand-challenge.org/

### 3. Test Training
```bash
python train.py --data_root ../DFUTissueSegNet/DFUTissue --epochs 10 --batch_size 4
```

### 4. Use MedSAM3 + LoRA
```bash
python train.py --data_root ../DFUTissueSegNet/DFUTissue --epochs 100 --batch_size 2 --use_lora
```

## Data Format

### DFUTissue
- Images: RGB, 256x256 (padded)
- Masks: RGB palette-based (0=Background, 1=Granulation, 2=Slough, 3=Necrotic)

### WoundTissue
- Images: RGB
- Masks: RGBA (color-coded)

## Methodology

1. **Base Model**: MedSAM3 (Medical Vision Foundation Model)
2. **Fine-tuning**: LoRA adapters (rank=8)
3. **Loss**: Adaptive (Dice + Focal + Boundary + Ratio)
4. **Semi-Supervised**: Color Prior Pseudo-labeling + Self-Training

## Citation

If you use this code, please cite:
- MedSAM3: Jiang et al., 2026
- DFUTissue: UWM Big Data Lab
