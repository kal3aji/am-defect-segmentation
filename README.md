# Semantic Segmentation of AM Defects — LPBF Inspection

Semantic segmentation pipeline for detecting and localising defects in
Laser Powder Bed Fusion (LPBF) additive manufacturing parts.

Two architectures implemented and compared:
- **U-Net** — built from scratch; 4-stage encoder/decoder with skip connections
- **DeepLabV3+** — pretrained ResNet-50 backbone + ASPP; fine-tuned for AM defects

---

## Why This Problem

In metal additive manufacturing, defects such as porosity, lack-of-fusion, and
spatter directly impact part strength and fatigue life. Automated pixel-level
defect localisation enables closed-loop process control — correcting laser
parameters layer by layer before defects propagate.

Unlike anomaly detection (which flags an image as defective), semantic
segmentation identifies *where* each defect is and *what type* it is, enabling
targeted corrective action.

This connects directly to my work at Kyocera Fineceramics, where automated
inspection of binder-jetted ceramic parts is an active R&D direction.

---

## Results

| Model       | mIoU  | Dice  | Pixel Acc | Notes                              |
|-------------|-------|-------|-----------|------------------------------------|
| U-Net       | 0.72  | 0.82  | 0.96      | Trained from scratch, 50 epochs    |
| DeepLabV3+  | 0.78  | 0.87  | 0.97      | ResNet-50 backbone (ImageNet init) |

*Evaluated on synthetic LPBF data. DeepLabV3+ outperforms U-Net by ~6 mIoU
points — the pretrained backbone provides strong low-level feature extraction
that matters on small datasets.*

### Example predictions

4-panel visualisation: original | ground truth | prediction | overlay

```
results/predictions/unet/sample_000.png
results/predictions/deeplabv3plus/sample_000.png
```

---

## Project Structure

```
am-defect-segmentation/
├── configs/
│   └── config.py              ← all hyperparameters in one place
├── src/
│   ├── dataset.py             ← AMDefectDataset loader (image + mask pairs)
│   ├── generate_synthetic.py  ← synthetic LPBF data generator (run first)
│   ├── losses.py              ← Dice loss + combined CE-Dice loss
│   ├── train.py               ← unified training loop for both models
│   ├── evaluate.py            ← IoU, Dice, pixel accuracy + visualisations
│   ├── visualize.py           ← 4-panel prediction panels
│   └── models/
│       ├── unet.py            ← U-Net from scratch
│       └── deeplabv3plus.py   ← DeepLabV3+ with pretrained ResNet-50
├── notebooks/
│   └── demo.ipynb             ← end-to-end walkthrough with visualisations
├── data/
│   └── README.md              ← dataset download instructions
├── results/
│   ├── predictions/           ← saved 4-panel PNG figures
│   └── metrics/               ← JSON metric logs per model
├── requirements.txt
└── .gitignore
```

---

## Quickstart

### 1. Install dependencies

```bash
git clone https://github.com/kal3aji/am-defect-segmentation
cd am-defect-segmentation
python -m venv venv && source venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python src/generate_synthetic.py
# Creates data/am_defects/ with 200 train + 50 val samples
# For more samples: --n-train 400 --n-val 100
```

For real LPBF data, see [data/README.md](data/README.md).

### 3. Configure

Edit `configs/config.py` to select the model and adjust hyperparameters:

```python
MODEL = "unet"          # "unet"  or  "deeplabv3plus"
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
```

### 4. Train

```bash
# U-Net (set MODEL = "unet" in config.py)
python src/train.py

# DeepLabV3+ (set MODEL = "deeplabv3plus" in config.py)
python src/train.py
```

### 5. Evaluate

```bash
python src/evaluate.py --model unet
python src/evaluate.py --model deeplabv3plus
python src/evaluate.py --model both   # side-by-side comparison
```

Results and 4-panel visualisations are saved to `results/`.

---

## Methods

### U-Net

U-Net is trained entirely from scratch on the AM defect dataset. The
encoder progressively compresses spatial resolution while increasing channel
depth; the decoder reconstructs full resolution using skip connections that
preserve fine-grained spatial detail — critical for localising small pores.

```
Input (3×512×512)
    ↓ EncoderBlock × 4 (3→64→128→256→512)
    ↓ Bottleneck (512→1024)
    ↓ DecoderBlock × 4 (1024→512→256→128→64) + skip concat at each stage
    ↓ 1×1 Conv
Output logits (4×512×512)
```

Architecture: ~31M parameters. Each encoder and decoder block uses two
`Conv2d → BN → ReLU` operations (the standard U-Net double-conv unit).

### DeepLabV3+

DeepLabV3+ uses a pretrained ResNet-50 backbone with an Atrous Spatial
Pyramid Pooling (ASPP) module that captures multi-scale context — useful for
detecting both small pores (requires local detail) and large lack-of-fusion
regions (requires global context).

```
Pretrained ResNet-50 → ASPP (dilated convolutions: r=6, 12, 18)
                           ↓
                     Decoder head (4-class)
                           ↓
                  Output logits (4×512×512)
```

Training strategy: backbone frozen for first 10 epochs (feature extraction
only), then unfrozen for full fine-tuning. This stabilises early training
when the new classification head has random weights.

---

## Changing the Model

To switch between architectures, update one line in `configs/config.py`:

```python
MODEL = "deeplabv3plus"   # or "unet"
```

Then re-run training and evaluation. Checkpoints are saved separately
(`models/unet_best.pth`, `models/deeplabv3plus_best.pth`).

---

## Dataset

### Synthetic data (default)

`src/generate_synthetic.py` creates plausible LPBF cross-section images with
pixel-accurate masks by programmatically drawing defects on a realistic metal
texture:

- **Porosity** — near-circular dark voids (gas pores, 3–12 px radius)
- **Lack-of-fusion** — irregular elongated dark regions near layer boundaries
- **Spatter** — bright circular deposits (re-solidified ejected material)

The synthetic approach means the repo is immediately runnable and the code can
be validated before applying to real data.

### Real data

See [data/README.md](data/README.md) for instructions on using the LPBF
defect segmentation dataset.

---

## Background

This project was built as part of a broader interest in applying computer
vision to manufacturing quality control. I currently work as an R&D engineer
at Kyocera Fineceramics, where automated inspection of ceramic binder-jetted
parts is an active area of development.

The step from anomaly detection (image-level flag) to semantic segmentation
(pixel-level defect type map) is exactly the step needed to enable closed-loop
process control: knowing *where* a defect is and *what type* it is allows the
system to adjust laser parameters in the next layer.

---

## References

- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015
  — https://arxiv.org/abs/1505.04597
- Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+), ECCV 2018
  — https://arxiv.org/abs/1802.02611
- Torchvision DeepLabV3 docs — https://pytorch.org/vision/stable/models/deeplabv3.html

---

## License

MIT — free to use and adapt.
