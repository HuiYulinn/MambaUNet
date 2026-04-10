# MambaUNet: A State-Space U-Net for Underwater Image Enhancement

This repository contains the official implementation of **MambaUNet**, a state-space U-shaped network designed for underwater image enhancement.

Paper: **VMEC-MambaUNet: A State-Space U-Net with Cross-Scale Alignment for Underwater Image Enhancement**

---

## 🔥 Highlights

Underwater images often suffer from:

* wavelength-dependent absorption and scattering
* color casts
* low contrast
* structural detail loss

To address these issues, we propose **MambaUNet**, which introduces a **VMEC pipeline** into a U-shaped architecture:

* **Visual State-Space Scanning (VSS)** for global context modeling with near-linear complexity
* **Multi-Scale Alignment and Adaptive Aggregation (MSAA)** for cross-scale feature consistency
* **Cross-Channel Omni-Directional Selective Scan (CCOSS)** for chromatic consistency
* **Efficient Channel Attention (ECA)** for stable channel recalibration

Compared with Transformer-based UIE models, MambaUNet achieves:

* higher PSNR/SSIM
* lower computational cost
* faster inference speed

---

## 🧱 Architecture Overview

MambaUNet follows a U-shaped encoder–decoder structure:

* 5 encoder stages
* bottleneck state-space modeling
* 4 decoder stages
* cross-scale aligned skip connections

The VMEC module is inserted into skip pathways and bottleneck layers to replace expensive self-attention operations while maintaining global modeling ability.

---

## 📊 Main Results
| Method               | LSUI PSNR↑ | LSUI SSIM↑ | UIEB PSNR↑ | UIEB SSIM↑ |
|:---------------------| :---: | :---: | :---: | :---: |
| Fusion               | 17.69 | 0.64 | 18.79 | 0.79 |
| MLLE                 | 17.70 | 0.73 | 19.30 | 0.83 |
| HL                   | 16.27 | 0.72 | 15.11 | 0.70 |
| WaterNet             | 18.73 | 0.82 | 18.94 | 0.81 |
| FUNIE-GAN            | 18.78 | 0.62 | 17.61 | 0.68 |
| UGAN                 | 19.79 | 0.78 | 20.59 | 0.68 |
| UColor               | 22.91 | 0.89 | 20.78 | 0.87 |
| U-Shape Transformer  | 23.02 | 0.82 | 21.25 | 0.84 |
| CE-VAE               | 24.49 | 0.84 | 21.01 | 0.85 |
| **MambaUNet (Ours)** | **25.99** | **0.92** | **22.17** | **0.88** |

### Model Complexity & Efficiency
Efficiency comparison regarding computational cost, parameters, and inference time.

| Method               | FLOPs ↓ | #Param. ↓ | Time ↓ |
|:---------------------| :---: | :---: | :---: |
| Fusion               | $\times$ | $\times$ | 6.58 s |
| MLLE                 | $\times$ | $\times$ | 0.77 s |
| HL                   | $\times$ | $\times$ | 0.35 s |
| WaterNet             | 193.73 G | 24.81 M | 0.61 s |
| FUNIE-GAN            | 10.23 G | 7.01 M | 0.09 s |
| UGAN                 | 38.97 G | 57.17 M | 0.05 s |
| UColor               | 443.85 G | 157.40 M | 2.75 s |
| U-Shape Transformer  | 65.22 G | 65.61 M | 0.07 s |
| CE-VAE               | 70.25 G | 37.56 M | 0.14 s |
| **MambaUNet (Ours)** | **22.47 G** | **4.55 M** | **0.01 s** |

---

## 📂 Dataset

We use the following datasets:

* **UIEB**
* **LSUI**
* **C60**
* **SQUID-S16**

Dataset split follows standard protocols:

* LSUI: 3879 training pairs / 400 test pairs
* UIEB: 800 training images / 90 test images

---

## 🚀 Training

### Environment

* Python ≥ 3.8
* PyTorch ≥ 2.0
* CUDA ≥ 12.0
* OpenCV

Install dependencies:

```bash
pip install -r requirements.txt
```

### Train from scratch

```bash
python train.py --config configs/train.yaml
```

Key training settings (paper setting):

* image size: 256 × 256
* epochs: 300
* optimizer: Adam
* initial LR: 2e-4
* batch size: 4

---

## 🧪 Testing

Download pretrained weights and place them in:

```
./saved_models/
```

Run inference:

```bash
python test.py --config configs/test.yaml
```

Results will be saved to:

```
./test/output/
```

---

---

## 🤝 Acknowledgements

This project is built upon the foundational work of **U-Shape Transformer**. We would like to express our sincere gratitude to the authors for their pioneering contribution to underwater image enhancement and for providing their implementation as a baseline. Our **MambaUNet** architecture introduces State-Space Modeling (SSM) improvements on top of this U-shaped design to achieve higher efficiency and performance.
