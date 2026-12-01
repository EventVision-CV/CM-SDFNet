"""Historical a.py metric protocol, used identically for validation and testing.
RGB PSNR and 11x11x11 Gaussian SSIM with replicate padding (including color axis).
This custom 3D SSIM is not interchangeable with per-channel 2D SSIM libraries.
"""

import cv2
import numpy as np
import torch


def _generate_3d_gaussian_kernel(device):
    """Perform generate 3d gaussian kernel."""
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    kernel_3 = cv2.getGaussianKernel(11, 1.5)
    kernel_tensor = torch.tensor(np.stack([window * k for k in kernel_3], axis=0))
    conv3d = torch.nn.Conv3d(
        1,
        1,
        (11, 11, 11),
        stride=1,
        padding=(5, 5, 5),
        bias=False,
        padding_mode="replicate",
    )
    conv3d.weight.requires_grad = False
    conv3d.weight[0, 0, :, :, :] = kernel_tensor
    return conv3d.to(device)


def _3d_gaussian_calculator(img, conv3d):
    """Perform 3d gaussian calculator."""
    out = conv3d(img.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return out


def _ssim_3d(img1, img2, max_value):
    """Perform ssim 3d."""
    device = img1.device if isinstance(img1, torch.Tensor) else "cpu"
    C1 = (0.01 * max_value) ** 2
    C2 = (0.03 * max_value) ** 2
    kernel = _generate_3d_gaussian_kernel(device)
    img1 = (
        img1.float()
        if isinstance(img1, torch.Tensor)
        else torch.from_numpy(img1).float().to(device)
    )
    img2 = (
        img2.float()
        if isinstance(img2, torch.Tensor)
        else torch.from_numpy(img2).float().to(device)
    )
    mu1 = _3d_gaussian_calculator(img1, kernel)
    mu2 = _3d_gaussian_calculator(img2, kernel)
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = _3d_gaussian_calculator(img1**2, kernel) - mu1_sq
    sigma2_sq = _3d_gaussian_calculator(img2**2, kernel) - mu2_sq
    sigma12 = _3d_gaussian_calculator(img1 * img2, kernel) - mu1_mu2
    ssim_map = (
        (2 * mu1_mu2 + C1)
        * (2 * sigma12 + C2)
        / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    )
    return float(ssim_map.mean())


def _hwc(image, input_order):
    """Perform hwc."""
    if input_order not in ("CHW", "HWC"):
        raise ValueError("input_order must be CHW or HWC")
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 4:
        if image.shape[0] != 1:
            raise ValueError("Evaluate each image separately, not a whole batch")
        image = image[0]
    if input_order == "CHW":
        image = image.transpose(1, 2, 0)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel RGB image")
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite metric input")
    return image.astype(np.float64)


def _pair(prediction, target, crop_border, input_order, test_y_channel):
    """Perform pair."""
    if test_y_channel:
        raise ValueError("Published protocol evaluates RGB, not Y channel")
    if crop_border < 0:
        raise ValueError("crop_border must be nonnegative")
    a, b = [_hwc(image, input_order) for image in (prediction, target)]
    if a.shape != b.shape:
        raise ValueError("Prediction and target shapes differ")
    if crop_border:
        if 2 * crop_border >= min(a.shape[:2]):
            raise ValueError("Crop removes the whole image")
        a, b = [
            image[crop_border:-crop_border, crop_border:-crop_border]
            for image in (a, b)
        ]
    return (a, b)


def calculate_psnr(
    prediction, target, crop_border=0, input_order="CHW", test_y_channel=False
):
    """Compute the historical a.py RGB PSNR for a single image pair."""
    a, b = _pair(prediction, target, crop_border, input_order, test_y_channel)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    peak = 1.0 if a.max() <= 1 else 255.0
    return float(20 * np.log10(peak / np.sqrt(mse)))


def calculate_ssim(
    prediction, target, crop_border=0, input_order="CHW", test_y_channel=False
):
    """Compute the historical a.py RGB 3D SSIM for a single image pair."""
    a, b = _pair(prediction, target, crop_border, input_order, test_y_channel)
    peak = 1.0 if a.max() <= 1 else 255.0
    device = (
        prediction.device
        if isinstance(prediction, torch.Tensor)
        else torch.device("cpu")
    )
    return _ssim_3d(
        torch.from_numpy(a).float().to(device),
        torch.from_numpy(b).float().to(device),
        peak,
    )


def image_metrics(prediction, target):
    """Return per-image PSNR and SSIM using the shared evaluation protocol."""
    return dict(
        PSNR=calculate_psnr(prediction, target), SSIM=calculate_ssim(prediction, target)
    )
