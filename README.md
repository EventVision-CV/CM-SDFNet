# CM-SDFNet

Training and testing code for CM-SDFNet on GoPro and REBlur.

## 1. Installation

Use Python 3.10 or newer and install PyTorch/torchvision for your CUDA environment.

```bash
git clone https://github.com/EventVision-CV/CM-SDFNet.git
cd CM-SDFNet
pip install -r requirements.txt
```

## 2. Download data and pretrained models

All downloads use the extraction code **`2026`**.

| Dataset | Test data | Pretrained model |
|---|---|---|
| GoPro | [GOPRO_dataset_test.h5](https://pan.baidu.com/s/1vERCMPbsLe0xGBvd7z-dcw) | [Gopro_best_model.pth](https://pan.baidu.com/s/1kIxLQRwiqR4o2OKSN6jIbw) |
| REBlur | [REBlur_dataset_test.h5](https://pan.baidu.com/s/1fuLlgVMXmlZNEABPnOMvHw) | [Reblur_best_model.pth](https://pan.baidu.com/s/19KaHkT5s8COqTx_9X3rl5Q) |

Place the test H5 files in `data/` and the model weights in `weights/`.
The downloaded test data are already processed and ready for evaluation.

## 3. Testing

GoPro:

```bash
python test.py --dataset gopro --test-h5 data/GOPRO_dataset_test.h5 --checkpoint weights/Gopro_best_model.pth --output results/gopro
```

REBlur:

```bash
python test.py --dataset reblur --test-h5 data/REBlur_dataset_test.h5 --checkpoint weights/Reblur_best_model.pth --output results/reblur
```

PSNR and SSIM results are saved in the output directory. Use a new output directory
for each run.

## 4. Training

Prepare the training H5 files with `prepare.py`. The download links above contain
test data only.

GoPro (250 epochs):

```bash
python train.py --dataset gopro --train-h5 data/GoPro_train.h5 --output checkpoints/gopro
```

REBlur (60 epochs, initialized from GoPro weights):

```bash
python train.py --dataset reblur --train-h5 data/REBlur_train.h5 --pretrained weights/Gopro_best_model.pth --output checkpoints/reblur
```

Checkpoints are saved in the specified output directory. To resume training,
append `--resume` to the same training command.
