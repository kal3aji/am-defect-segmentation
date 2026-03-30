# Data

## Option A — Synthetic data (default, works immediately)

Generate 200 training + 50 validation images with pixel-accurate masks:

    python src/generate_synthetic.py

This creates `data/am_defects/train/` and `data/am_defects/val/` with realistic
synthetic LPBF cross-section images containing porosity, lack-of-fusion, and
spatter defects.

## Option B — Real dataset

This project is designed to work with the LPBF defect segmentation dataset from:

> **"Semantic Segmentation of Defects in Laser Powder Bed Fusion Parts"**
> University of Birmingham / Fraunhofer ILT
> [Dataset on Zenodo](https://zenodo.org/records/7787958)

Download and extract to match this layout:

    data/am_defects/
        train/
            images/   ← RGB PNG images
            masks/    ← single-channel PNG masks (pixel value = class index)
        val/
            images/
            masks/

Class mapping:
| Index | Class         | Description                        |
|-------|---------------|------------------------------------|
| 0     | background    | Defect-free metal matrix           |
| 1     | porosity      | Gas pores / keyhole pores          |
| 2     | lack_of_fusion| Incomplete melting between layers  |
| 3     | spatter       | Re-solidified ejected material     |
