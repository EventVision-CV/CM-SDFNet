# CM-SDFNet

Clean training and evaluation code for the accompanying paper. This release
supports GoPro and REBlur with explicit dataset presets and the same network.
Historical checkpoint keys are mapped to the descriptive module names during strict loading.

The Python model class is `CMSDFNet`. Its components are `CGEFM` (Count-Guided
Event Feature Modulation), `SADBCT`, and the reconstruction modules. Reconstruction
is not a third proposed module. The historical `mod1_l*`, `mod2_l*`, and `mod3_l*`
checkpoint keys are mapped to `cgefm_l*`, `sadbct_l*`, and `reconstruction_l*`.

## Installation

Use Python 3.10 or newer and install a PyTorch/torchvision build suitable for your
CUDA environment. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The perceptual training loss uses torchvision's pretrained VGG19 weights. They
must be cached locally or downloaded on first training use. Evaluation does not
instantiate VGG19. No PIQ dependency is needed.

## Downloads

Processed test datasets and pretrained checkpoints are available on Baidu Netdisk.
The extraction code for all four downloads is **`2026`**.

| Dataset | Resource | File | Download | Extraction code |
|---|---|---|---|---|
| GoPro | Processed test data | `GOPRO_dataset_test.h5` | [Baidu Netdisk](https://pan.baidu.com/s/1vERCMPbsLe0xGBvd7z-dcw) | `2026` |
| REBlur | Processed test data | `REBlur_dataset_test.h5` | [Baidu Netdisk](https://pan.baidu.com/s/1fuLlgVMXmlZNEABPnOMvHw) | `2026` |
| GoPro | Pretrained model | `Gopro_best_model.pth` | [Baidu Netdisk](https://pan.baidu.com/s/1kIxLQRwiqR4o2OKSN6jIbw) | `2026` |
| REBlur | Pretrained model | `Reblur_best_model.pth` | [Baidu Netdisk](https://pan.baidu.com/s/19KaHkT5s8COqTx_9X3rl5Q) | `2026` |

Place the downloaded files in the following directories:

```text
CM-SDFNet/
├── data/
│   ├── GOPRO_dataset_test.h5
│   └── REBlur_dataset_test.h5
├── weights/
│   ├── Gopro_best_model.pth
│   └── Reblur_best_model.pth
├── train.py
└── test.py
```

The shared H5 files are already processed; they can be evaluated directly without
running `prepare.py`. These links provide the test splits, not training data.

## Data format and normalization

Each split is a merged HDF5 file with these datasets:

| Key | Shape | Type | Meaning |
|---|---|---|---|
| `blur` | `[N,H,W,3]` | uint8 | RGB blurred images |
| `sharp` | `[N,H,W,3]` | uint8 | Corresponding RGB ground truth |
| `sum` | `[N,6,H,W]` | float32 | Signed weighted event voxels |
| `cnt` | `[N,6,H,W]` | float32 | Unsigned weighted event counts |

The first three event channels describe the past and the final three describe
the future. Temporal interpolation is performed separately in each half-window.
The event contribution has a linear temporal weight from 0.1 at the window
boundary to 1.0 at its center; past polarity is negated.

Images are divided by 255. Polarity voxels use a fixed training-set P98
normalization scale: **1.89 for GoPro**, **1.01 for REBlur**. These are supplied
training-set calibration constants, not learned model parameters. The loader
uses `clamp(sum / scale, -1, 1)`. Count voxels use `clamp(log1p(cnt), 0, 1)`.
The same training-derived constant must be used for validation and testing.
The test split is never used to estimate normalization.

Training uses 256x256 random crops and synchronized horizontal/vertical flips.
Both datasets use a 90/10 image-level training/validation split, seed 10.
GoPro cropped datasets repeat each image 15 times per epoch, as in the supplied
training code; REBlur uses one crop per image. Validation uses center crops;
testing evaluates each full image once. Empty image selections and incompatible
crop sizes are rejected.

Training-only event noise keeps the original dataset presets, with probability
0.5. GoPro uses strength 1.0; REBlur uses strength 0.1 and the weaker real-event
noise preset. Noise is applied before normalization. No test-time augmentation
or noise is applied.

## Training

GoPro (250 epochs, AdamW learning rate 2e-4, weight decay 1e-3):

```bash
python train.py --dataset gopro --train-h5 data/GoPro_train.h5 --output checkpoints/gopro
```

REBlur fine-tuning (60 epochs, learning rate 1e-4, weight decay 1e-4):

```bash
python train.py --dataset reblur --train-h5 data/REBlur_train.h5 --pretrained weights/Gopro_best_model.pth --output checkpoints/reblur
```

Both use AdamW betas (0.9, 0.99), step-wise cosine decay to 1e-7, batch size 8,
and base width 48. GoPro preserves the original PSNR loss weight 0.5 plus VGG19
perceptual loss weight 0.001. REBlur preserves PSNR loss weight 0.25, perceptual
loss weight 0.001, and SSIM structure loss weight 0.5.

Add `--resume` to the same command to restore this release's latest checkpoint.
The saved dataset path, split, epoch count and batch size must match. Original
paper checkpoints can be evaluated or used as `--pretrained`; their old training
state is not treated as an interchangeable release resume checkpoint.

GoPro `best_model.pth` is selected by minimum validation loss. REBlur
`best_model.pth` is selected by maximum validation PSNR and also saves
`best_ssim_model.pth`. `latest_checkpoint.pth` stores optimizer and scheduler state.
This release provides a single-process training entry point; select a GPU with
`--device cuda:0` or `CUDA_VISIBLE_DEVICES`. It does not implement DDP.

## Evaluation

```bash
python test.py --dataset gopro --test-h5 data/GOPRO_dataset_test.h5 --checkpoint weights/Gopro_best_model.pth --output results/gopro
python test.py --dataset reblur --test-h5 data/REBlur_dataset_test.h5 --checkpoint weights/Reblur_best_model.pth --output results/reblur
```

Use a new output directory for each evaluation. Results contain per-image CSV
and summary JSON, with no visualization images. Model input is `(count, polarity,
blur)`. Images whose dimensions are not divisible by four are replicate-padded
on the right/bottom and cropped back after inference.

Validation and testing both call **`utils/metrics.py`**, migrated from the supplied
`a.py`: per-image RGB PSNR and the historical **3D Gaussian SSIM with replicated
boundaries**, no border crop, and no Y conversion. This SSIM is not interchangeable
with a conventional per-channel 2D SSIM implementation. Reported metrics are
averages over images, not averages over batches. Predictions are clipped to [0,1].
GoPro validation in the draft used a different PIQ implementation; retraining with
this release deliberately uses the requested unified evaluation protocol.

## Raw event preparation

```bash
python prepare.py --dataset gopro --input-dir raw/GoPro/train --output data/GoPro_train.h5
python prepare.py --dataset reblur --input-dir raw/REBlur/train --output data/REBlur_train.h5
```

Run separately for each split. Inputs contain `images/<frame>`,
`sharp_images/<frame>` and `events/{ts,xs,ys,ps}`. Each image carries a `timestamp`
attribute. Event timestamps must be sorted and coordinates must be valid.
Outputs refuse to overwrite existing files and use crop-oriented HDF5 chunks.

Dataset-specific policies follow the supplied preprocessing code:

- GoPro: 720x1280, discard each sequence's first/last frame, midpoint event
  windows, convert source BGR images to RGB.
- REBlur: 260x320, process all frames, fixed center +/-39562.5 timestamp units,
  crop to the first 260 image rows and preserve source RGB order.

Empty event windows are skipped. Historical float32 absolute timestamp
conversion is retained for consistency with the supplied weights. Confirm the
raw timestamp unit/color convention before preparing a different source dataset.

## Compatibility checks

```bash
python verify_checkpoints.py --checkpoints weights/Gopro_best_model.pth weights/Reblur_best_model.pth
python -m unittest test_release -v
```

`checkpoint_validation.json` records strict parameter loading, checkpoint hashes
and finite 224x224 synthetic inference for both supplied checkpoints. These checks
do not establish paper metrics: no actual dataset was supplied for full evaluation.
Local HDF5/OpenCV test limitations are recorded in `VALIDATION.md`.

The release removes diagnostic visual outputs, unused model classes, duplicate
GoPro/REBlur definitions, old experiments and local absolute paths. It retains
learned reconstruction/refinement layers required by the supplied checkpoints.
Weights and datasets are excluded from Git by default and distributed through the
links in [Downloads](#downloads). Cite the accompanying paper when using this
implementation.
