# Diabetic Retinopathy Dual-Branch Inference Engine

## Project Overview
This repository contains an End-to-End Operational Pipeline for the medical diagnosis and segmentation of Diabetic Retinopathy. It adopts a Dual-Branch multi-task learning (MTL) architecture to simultaneously classify disease severity and precisely segment retinal lesions.

This project is structured as a production-ready MLOps codebase, isolating final modeling notebooks, evaluation procedures, and the API backend, while omitting raw datasets, heavy artifacts, and experimental drafts.

## System Architecture: Dual-Branch Approach

### 1. Classification Branch (DR Grading)
*   **Backbone:** ResNet50
*   **Purpose:** Determines the presence and severity of Diabetic Retinopathy. 
*   **Rationale:** ResNet50's deep residual blocks effectively counter the vanishing gradient problem, enabling the extraction of rich, high-level global features necessary for accurate classification of the overall retinal scan.

### 2. Segmentation Branch (Lesion Segmentation)
*   **Backbone:** U-Net with ResNet34 Encoder
*   **Purpose:** Isolates and creates pixel-wise masks for specific retinal lesions (e.g., microaneurysms, hemorrhages, exudates).
*   **Rationale:** The ResNet34 encoder serves to efficiently compress spatial data to understand semantic context, while the U-Net decoder reconstructs this data to precise spatial mappings, establishing a "gold standard" approach in medical image segmentation.

## End-to-End Operational Pipeline

The repository is organized by operational stages:
*   `/training`: Core model development containing `classification-resnet50.ipynb` for DR grading, `segmentation-unet.ipynb` for lesion mapping, and multi-class/hybrid combinations.
*   `/evaluation`: Final metrics evaluation pipeline containing `multiclassesevaluation.ipynb` for validation against accuracy, precision, recall (sensitivity), F1-Score, Dice Coefficient, and IoU.
*   `/inference`: Production backend containing `AiServ.ipynb`, which implements a **FastAPI** server using `uvicorn`. This server provides a high-performance REST API (`/predict`) to serve the trained models to external healthcare applications.

## Weights & Data Acquisition

> [!IMPORTANT]
> **Heavy Artifact Exclusion:** To maintain a lightweight and agile repository, all raw training datasets (`.tif` files), large PyTorch weights (`.pth` files), and bloated experimental notebooks have been omitted from this version control repository.

To run the inference server (`AiServ.ipynb`) or evaluate the models locally, you must first acquire the weights and datasets:
1.  **Download Models:** [Placeholder: Link to Hugging Face / Google Drive for `best_unet_ddr_multiclass_finetuned.pth` and other `.pth` files]
2.  **Download Dataset:** [Placeholder: Link to Medical Data Source]
3.  **Placement:** Place the downloaded `.pth` weight files in the root directory (or as configured in `AiServ.ipynb`) before launching the FastAPI application.

## Local Setup

See the included `LOCAL_SETUP.md` for specific instructions on environment configuration and how to launch the FastAPI server using VS Code and Jupyter Notebook extensions.

## Tech Stack
*   **Deep Learning:** PyTorch, TensorFlow/Keras, Segmentation Models PyTorch (SMP)
*   **Computer Vision:** OpenCV, PIL, Albumentations
*   **Backend Serving:** FastAPI, Uvicorn
*   **Data Processing:** NumPy, Pandas

## License
Licensed under the MIT License.
