"""
Central configuration — change values here, everything else picks them up.
"""

# ── Dataset ───────────────────────────────────────────────────────────────────
DATA_ROOT   = "data/am_defects"   # root containing train/ and val/ subfolders
IMAGE_SIZE  = 512                 # resize to this before processing
NUM_CLASSES = 4
CLASS_NAMES = ["background", "porosity", "lack_of_fusion", "spatter"]
# BGR colours for mask visualisation (one per class)
CLASS_COLORS = [
    (0,   0,   0),    # background  → black
    (0,   0, 255),    # porosity    → red  (BGR)
    (255, 0,   0),    # lack_of_f.  → blue (BGR)
    (0, 255,   0),    # spatter     → green(BGR)
]

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE    = 8
NUM_EPOCHS    = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4
LR_MIN        = 1e-6           # cosine annealing floor

# DeepLabV3+ specific
FREEZE_BACKBONE_EPOCHS = 10    # freeze pretrained backbone for this many epochs

# Class weights to handle background-dominated masks (computed from synthetic data)
# Order matches CLASS_NAMES: [background, porosity, lack_of_fusion, spatter]
CLASS_WEIGHTS = [0.1, 1.5, 2.0, 1.5]

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL = "unet"   # "unet"  or  "deeplabv3plus"

# ── Inference ─────────────────────────────────────────────────────────────────
HEATMAP_ALPHA = 0.4   # mask overlay transparency

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
RESULTS_DIR = "results"
