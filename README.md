<div align="center">

# WGVM-UNet

### Wavelet-Gated Vision Mamba for Lightweight Medical Image Segmentation

</div>

## Overview

WGVM-UNet is a lightweight medical image segmentation network that combines
wavelet-domain feature enhancement with gated local-global modeling. The model
is designed to preserve fine lesion boundaries while capturing long-range
context with a small computational footprint.

The implementation uses the channel configuration `[8, 16, 24, 32, 48, 64]`
by default. At an input resolution of `256 x 256`, the model contains
approximately **0.165M parameters** and requires **0.076 GFLOPs**.

Experiments in the accompanying manuscript cover six public benchmarks for
skin-lesion and polyp segmentation. On ISIC 2018, WGVM-UNet achieves a DSC of
**91.34%**, demonstrating a favorable accuracy-efficiency trade-off.

## Architecture

The module names in this repository follow the terminology used in the paper:

- **WCA — Wavelet Channel Attention**: decomposes features with a one-level
  Haar wavelet transform and derives channel weights from fused low- and
  high-frequency statistics.
- **WFAM — Wavelet Frequency Attention Module**: combines pointwise and
  depthwise convolutions with WCA and a residual connection for efficient
  frequency-aware local feature extraction.
- **GSS — Global Selective Scan**: divides the feature channels into vertical
  forward, vertical backward, horizontal forward, and horizontal backward
  groups, processes them with Mamba, and restores the spatial layout.
- **GLGM — Gated Local-Global Hybrid Module**: splits the input into a local
  WFAM branch and a global GSS branch, then adaptively fuses them through a
  learned gate.
- **SCAB — Spatial Channel Attention Bridge**: refines the five encoder skip
  features using a spatial attention bridge (SAB) and a joint channel
  attention bridge (CAB).

The network also uses five-scale deep supervision with default loss weights
`[1.0, 0.4, 0.4, 0.2, 0.2]`.

## Project Structure

```text
WGVM-UNet/
├── configs/
│   └── config_setting.py
├── dataprepare/
│   ├── Prepare_ISIC2017.py
│   ├── Prepare_ISIC2018.py
│   ├── Prepare_PH2.py
│   └── Prepare_your_dataset.py
├── models/
│   └── WGVM_UNet.py
├── engine.py
├── loader.py
├── train.py
├── test.py
└── utils.py
```

## Environment

The original experiments use Python 3.8, PyTorch 1.13, and CUDA 11.7. A
compatible environment can be created as follows:

```bash
conda create -n wgvm-unet python=3.8
conda activate wgvm-unet

pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 \
  --extra-index-url https://download.pytorch.org/whl/cu117
pip install packaging timm==0.4.12
pip install causal_conv1d==1.0.0
pip install mamba_ssm==1.0.1
pip install pytorch_wavelets
pip install scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy \
  yacs tensorboardX
```

The exact `causal_conv1d` and `mamba_ssm` builds must match the installed
PyTorch and CUDA versions.

## Dataset Preparation

Preprocessing scripts are included for ISIC 2017, ISIC 2018, and PH2. Place
the source images and masks in the paths expected by the corresponding script,
then run, for example:

```bash
python dataprepare/Prepare_ISIC2018.py
```

For another binary segmentation dataset, arrange the files as follows and
adapt `dataprepare/Prepare_your_dataset.py`:

```text
your_dataset/
├── images/
│   ├── 0000.png
│   └── 0001.png
└── masks/
    ├── 0000.png
    └── 0001.png
```

Images should be 24-bit PNG files and masks should be 8-bit binary PNG files
with background value 0 and foreground value 255.

## Configuration

Edit `configs/config_setting.py` before training:

- select the dataset with `datasets`;
- set the corresponding `data_path`;
- adjust the batch size, epoch count, learning rate, and output directory when
  necessary.

The configured network name is `WGVM_UNet`.

## Training

```bash
python train.py
```

Checkpoints, logs, predictions, and evaluation outputs are written under the
configured `results/` directory.

## Testing

Set `resume_model` in `test.py` to the trained checkpoint, then run:

```bash
python test.py
```

## Checkpoint Compatibility

The public model and module names in this version are aligned with the paper.
Consequently, checkpoints saved with earlier class/module paths such as
`UltraLight_VM_UNet` or `GatedParallelHybridModule` are not directly
key-compatible. Retrain the renamed model or explicitly remap the state-dict
keys before loading an older checkpoint.

## Citation

Citation information will be added after publication. The manuscript title is:

> WGVM-UNet: Wavelet-Gated Vision Mamba for Lightweight Medical Image
> Segmentation

## Acknowledgements

This implementation builds on the open-source ecosystems of
[Mamba](https://github.com/state-spaces/mamba),
[VMamba](https://github.com/MzeroMiko/VMamba),
[VM-UNet](https://github.com/JCruan519/VM-UNet), and
[UltraLight VM-UNet](https://github.com/wurenkai/UltraLight-VM-UNet).
Please retain the repository license and acknowledge the upstream projects
when redistributing derived code.
