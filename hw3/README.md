# DDPM for Histopathology Image Generation (EC285 HW3)

This repository contains the PyTorch implementation of a Denoising Diffusion Probabilistic Model (DDPM) trained on histopathology tissue images for EC285 (Deep Generative Models) at UCSD.

## Model Description
The model is built using `denoising-diffusion-pytorch` with a U-Net backbone and Gaussian Diffusion process:
- **U-Net Architecture:** Base channel dimension of 64 with channel multipliers `(1, 2, 4, 8)` across four resolution levels (`64 -> 32 -> 16 -> 8`), using residual convolutional blocks with sinusoidal timestep embeddings and spatial self-attention layers (`flash_attn=False`).
- **Forward & Reverse Process:** $T = 1000$ diffusion timesteps adding Gaussian noise gradually, paired with DDIM sampling (`sampling_timesteps=250` during training checkpoints, `100` during evaluation) for faster image generation.
- **EMA & Precision:** Maintains an Exponential Moving Average (EMA) model (`ema_decay=0.995`) for inference and uses Automatic Mixed Precision (`amp=True`) during training.
- **Loss:** Mean Squared Error (MSE) noise prediction loss ($\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}[\Vert{}\epsilon - \epsilon_\theta(x_t, t)\Vert{}^2]$).

## Hyperparameters
- Input size: $64 \times 64 \times 3$ (RGB)
- U-Net base dim / mults: 64 / `(1, 2, 4, 8)`
- Batch size: 32 (with gradient accumulation every 2 steps, effective batch size = 64)
- Optimizer: Adam (`lr = 1e-4`)
- Total training steps: 5,000
- Diffusion timesteps / DDIM sampling steps: 1000 / 250 (100 for evaluation)
- EMA decay: 0.995

## Results
- **FID:** 0.0645 (lower is better)
- **IS:** 2.2965 (higher is better)

Evaluated at Step 5,000 using `pytorch-ignite` (`FID` and `InceptionScore`) with Inception-V3 on 1,024 generated images and 1,024 real histopathology images (resized via PIL bilinear interpolation to $299 \times 299$).

### Generated Samples (Training Progression)
Samples generated from Gaussian noise using the EMA model across training steps:

- **Step 1,000 (Early Training):**
![Step 1000 Samples](sample-1.png)

- **Step 3,000 (Mid Training):**
![Step 3000 Samples](sample-3.png)

- **Step 5,000 (Converged):**
![Step 5000 Samples](sample-5.png)

## How to Run

### 1. Requirements
- Python 3.8+
- PyTorch & Torchvision
- `denoising-diffusion-pytorch`
- PyTorch-Ignite
- Pillow

```bash
pip install torch torchvision denoising-diffusion-pytorch pytorch-ignite pillow
```

### 2. Dataset Setup
Download the Kaggle medical imaging dataset and place the `Histopathology` subset (5,179 images) under `data/`:
```text
data/
  Histopathology/
    *.png / *.jpg
```

### 3. Training & Evaluation
Run the training script to train the DDPM and save checkpoints and sample grids in `./results/`:
```bash
python train_diffusion.py
```

Run the evaluation script to compute FID and Inception Score on the Step 5,000 checkpoint (`./results/model-5.pt`):
```bash
python eval_fid_is.py
```

## Author
- Chia-Tung Chiang (chc302@ucsd.edu)
- Student ID: 200479066