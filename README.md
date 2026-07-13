<div align="center">

# Diabetic Retinopathy — Dual-Branch Inference Engine

### Simultaneous disease grading + pixel-wise lesion segmentation, served through FastAPI

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50%20%2B%20U--Net-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![SMP](https://img.shields.io/badge/Segmentation_Models-PyTorch-6DB33F)](https://github.com/qubvel/segmentation_models.pytorch)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**An end-to-end operational pipeline for the medical diagnosis of Diabetic Retinopathy — a dual-branch multi-task architecture that classifies disease severity and segments retinal lesions from the same scan.**

</div>

---

## Architecture: Two Branches, One Goal

```mermaid
flowchart TD
    IN["Retinal fundus image"] --> CLS
    IN --> SEG

    subgraph B1["Classification branch — DR grading"]
        CLS["ResNet50<br/>deep residual blocks"] --> G["Severity grade<br/>(presence + degree of DR)"]
    end

    subgraph B2["Segmentation branch — lesion mapping"]
        SEG["U-Net + ResNet34 encoder"] --> M["Pixel-wise lesion masks<br/>microaneurysms · hemorrhages · exudates"]
    end

    G --> API["FastAPI /predict<br/>serves both outputs to healthcare apps"]
    M --> API
```

- **Classification (ResNet50):** deep residual blocks extract rich global features for accurate severity grading, countering vanishing gradients.
- **Segmentation (U-Net + ResNet34 encoder):** the encoder compresses spatial context; the decoder reconstructs precise lesion masks — the medical-imaging gold standard.

---

## Operational Structure

The repository is organized by MLOps stage:

| Stage | Path | Contents |
|---|---|---|
| **Training** | `training/` | `classification-resnet50.ipynb` (DR grading), `segmentation-unet.ipynb` (lesion masks), `multi-classes.ipynb` & `hybrid-seg-class.ipynb` (combined) |
| **Evaluation** | `evaluation/` | `multiclassesevaluation.ipynb` — accuracy, precision, sensitivity, F1, **Dice coefficient, IoU** |
| **Inference** | `inference/` | `AiServ.ipynb` — FastAPI + Uvicorn REST server exposing `/predict` |

---

## Getting Started

```bash
git clone https://github.com/YazanAi-Dev3/Dual-Branch-MTL-Pipeline.git
cd Dual-Branch-MTL-Pipeline
```

See [`LOCAL_SETUP.md`](LOCAL_SETUP.md) for environment configuration and launching the FastAPI server.

> **Heavy artifacts excluded:** raw `.tif` datasets and `.pth` weights are omitted to keep the repo lightweight. Place the trained `.pth` files in the root (or as configured in `AiServ.ipynb`) before launching inference.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch, Segmentation Models PyTorch (SMP) |
| Architectures | ResNet50 (grading) · U-Net + ResNet34 (segmentation) |
| Computer Vision | OpenCV, PIL, Albumentations |
| Serving | FastAPI, Uvicorn |
| Metrics | Accuracy, Precision, Sensitivity, F1, Dice, IoU |

---

## License

MIT.
