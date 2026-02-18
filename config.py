"""
Configuration for Wound Tissue Segmentation with MedSAM3
"""

# Paths
DATA_ROOT = "/Users/ovinhuang/.openclaw/workspace/DFUTissueSegNet/DFUTissue"
WOUND_TISSUE_ROOT = "/Users/ovinhuang/woundtissue"
FUSEG_ROOT = None  # To be added when downloaded

# Model Config
MEDSAM_CKPT = "/Users/ovinhuang/.openclaw/workspace/sam3_weights/checkpoint.pt"  # SAM3 base model
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1

# Training Config
BATCH_SIZE = 4  # Adjust based on GPU memory
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2

# Data Config
IMAGE_SIZE = 1024  # MedSAM default
NUM_CLASSES = 5  # Background, Granulation, Slough, Necrotic, Epithelial

# Tissue Classes (DFUTissue)
CLASS_NAMES = [
    "Background",
    "Granulation",  # Red, moist, granular
    "Slough",       # Yellow, tan, loose
    "Necrotic",     # Black, brown, dry
    "Epithelial"    # Pink, new skin
]

# Loss Weights (Initial, will be learned adaptively)
DICE_WEIGHT = 1.0
FOCAL_WEIGHT = 1.0
BOUNDARY_WEIGHT = 0.5
RATIO_WEIGHT = 0.2

# Pseudo-labeling
PSEUDO_THRESHOLD = 0.9  # Confidence threshold for pseudo-labels
SELF_TRAINING_ROUNDS = 3

# Augmentation
AUG_PROBS = {
    "rotate": 0.5,
    "flip_h": 0.5,
    "flip_v": 0.5,
    "color_jitter": 0.3,
    "elastic": 0.2
}
