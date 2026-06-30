# CS F407 – AI Project Assignment II
## Drone Landing Zone Detection System

An end-to-end AI system that uses semantic segmentation, monocular depth estimation,
and a knowledge-graph-based semantic reasoning engine to autonomously identify the
safest and closest landing zone for a drone package drop.

---

## Environment Setup

### Option A – Conda (recommended)
```bash
conda env create -f config.yml
conda activate CSF407_2026_ID
```

### Option B – pip
```bash
pip install -r requirements.txt
```

---

## Project Structure

```
CSF407_Project/
├── config.yml                  # Conda environment definition
├── requirements.txt            # pip dependency list
├── README.md                   # This file
└── src/
    ├── config.py               # All constants and hyper-parameters
    ├── dataset.py              # GrazDataset – image/mask loading
    ├── model.py                # U-Net (4 encoder + 4 decoder layers)
    ├── train.py                # Training loop (Cross-Entropy + Adam)
    ├── geometry.py             # Safe-mask, candidate search, cost ranking
    ├── knowledge_graph.py      # 3-layer spreading activation graph
    ├── semantic_brain.py       # Terrain classifier + mission-config parser
    ├── utils.py                # Colour-map, I/O, drawing helpers
    ├── main.py                 # Inference entry point
    ├── mission_config.json     # Runtime package traits
    └── best_model.pth          # Trained model checkpoint
```

---

## Dataset

Download **semantics_drone_dataset_semantics_v1.1** from the
[TU Graz Semantic Drone Dataset](http://dronedataset.icg.tugraz.at/) page.

Expected layout after extraction:
```
<dataset_root>/
    original_images/          # 400 RGB aerial images
    label_images_semantic/    # Corresponding RGB annotation masks
```

---

## Training

```bash
cd src
python train.py \
    --image_dir /path/to/original_images \
    --mask_dir  /path/to/label_images_semantic \
    --epochs 50 \
    --batch 8 \
    --lr 1e-3 \
    --checkpoint best_model.pth \
    --device cuda
```

Training logs `train_loss`, `train_acc`, `train_mIoU`, `val_loss`, `val_acc`,
`val_mIoU`, and current `lr` for every epoch. The checkpoint with the lowest
validation loss is saved automatically.

---

## Inference

```bash
cd src
python main.py \
    --image ../original_images/590.jpg \
    --target_x 400 \
    --target_y 300 \
    --checkpoint best_model.pth \
    --mission_config mission_config.json \
    --device cpu \
    --stride 20
```

**Arguments**

| Argument | Required | Description |
|---|---|---|
| `--image` | Yes | Path to the input aerial image |
| `--target_x` | Yes | Target x-coordinate (0–800) |
| `--target_y` | Yes | Target y-coordinate (0–600) |
| `--checkpoint` | No | Path to `.pth` file (default: `best_model.pth`) |
| `--mission_config` | No | JSON config for package traits (default: `mission_config.json`) |
| `--device` | No | `cuda` or `cpu` (auto-detected if omitted) |
| `--stride` | No | Grid-search stride in pixels (default: 20) |

---

## Outputs

| File | Description |
|---|---|
| `output.jpg` | Input image with green bounding box at best landing zone and red star at target |
| `output_analysis.jpg` | 6-panel dashboard: Original, Segmentation, Depth Map, Safe Mask, Best Placement, Cost Breakdown |

---

## Pipeline Overview

```
Input Image
    │
    ▼
Resize to 800×600  (canonical resolution)
    │
    ├──► ANN (U-Net, 256×256 input) ──► Semantic Mask (800×600)
    │                                          │
    └──► MiDaS_small ──────────────► Depth Map (800×600, uint8)
                                               │
                                    Build Binary Safe Mask
                                    (classes 1=paved, 3=grass, 4=gravel)
                                               │
                                    Rotational Grid Search
                                    (80×80 box, slope filter ≤ 0.15)
                                               │
                               mission_config.json → Active KG Nodes
                                               │
                                    Spreading Activation Graph
                                    (terrain penalty scores)
                                               │
                              Cost = 0.4·distance + 0.2·roughness + 0.4·semantic
                                               │
                                    Best Candidate → Output Images
```

---

## Mission Configuration

Edit `mission_config.json` to set package traits at runtime:

```json
{
    "mission_id": "OP-DELTA-9",
    "package": {
        "type": "medical_vials",
        "heavy": false,
        "fragile": true,
        "valuable": true,
        "biohazard": false
    }
}
```

Active traits drive the 3-layer knowledge graph:

| Trait | Active → | Preferred Terrain |
|---|---|---|
| `fragile` + `valuable` | Soft surface needed | Grass (lowest penalty) |
| `heavy` | Hard/stable surface needed | Pavement (lowest penalty) |
| `biohazard` | Avoid contamination spread | Pavement (easiest to decontaminate) |

---

## Safe Landing Classes

| Class ID | Name | Terrain Type |
|---|---|---|
| 1 | paved-area | Pavement |
| 3 | grass | Grass |
| 4 | gravel | Dirt (same KG profile) |

---

## Sample Results

**Example 1** – Target near centre of image, `heavy` package:
- Best zone: Pavement (Cost ≈ 0.18)
- Output: `output.jpg`, `output_analysis.jpg`

**Example 2** – Target off-centre, `fragile + valuable` package:
- Best zone: Grass (lowest semantic penalty for soft landing)
- Output: `output.jpg`, `output_analysis.jpg`

---

## Hardware Used for Training

- GPU: Kaggle T4 (free tier, ~20 hrs/week)
- Epochs: 50  |  Batch size: 8  |  LR: 1e-3 (ReduceLROnPlateau, factor=0.5, patience=5)
