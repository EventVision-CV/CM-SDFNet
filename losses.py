"""Original dataset-specific training objectives."""

import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from torchvision import models


class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=0.5, reduction="mean", toY=False):
        """Initialize PSNRLoss and its configuration."""
        super(PSNRLoss, self).__init__()
        assert reduction == "mean"
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        """Compute the weighted logarithmic reconstruction objective."""
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False
            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.0
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.0
            pred, target = (pred / 255.0, target / 255.0)
        assert len(pred.size()) == 4
        return (
            self.loss_weight
            * self.scale
            * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-08).mean()
        )


class PerceptualLoss(nn.Module):

    def __init__(self, feature_layer="conv5_4"):
        """Initialize PerceptualLoss and its configuration."""
        super().__init__()
        vgg19 = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        layer_map = {
            "conv1_2": 3,
            "conv2_2": 8,
            "conv3_3": 13,
            "conv4_3": 22,
            "conv5_4": 31,
        }
        if feature_layer not in layer_map:
            raise ValueError(f"Feature layer '{feature_layer}' not supported.")
        self.feature_extractor = nn.Sequential(*list(vgg19)[: layer_map[feature_layer]])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.criterion = nn.MSELoss()

    def forward(self, pred_img, gt_img):
        """Compare predicted and target VGG19 features using the original MSE objective."""
        if pred_img.shape[1] == 1:
            pred_img = pred_img.repeat(1, 3, 1, 1)
            gt_img = gt_img.repeat(1, 3, 1, 1)
        pred_feat = self.feature_extractor(pred_img)
        gt_feat = self.feature_extractor(gt_img).detach()
        loss = self.criterion(pred_feat, gt_feat)
        return loss


class GoProLoss(nn.Module):

    def __init__(self, psnr_weight=0.5, toY=False, perceptual_weight=0.001):
        """Initialize GoProLoss and its configuration."""
        super().__init__()
        self.psnr_loss = PSNRLoss(loss_weight=psnr_weight, toY=toY)
        self.perceptual_loss = PerceptualLoss()
        self.perceptual_weight = perceptual_weight

    def forward(self, pred_img, gt_img):
        """Combine GoPro reconstruction and perceptual losses."""
        rec_loss = self.psnr_loss(pred_img, gt_img)
        percep_loss = self.perceptual_loss(pred_img, gt_img)
        total_loss = rec_loss + self.perceptual_weight * percep_loss
        return (total_loss, rec_loss, percep_loss)


class SSIMLoss(nn.Module):

    def __init__(self, window_size=11, sigma=1.5, data_range=1.0):
        """Initialize SSIMLoss and its configuration."""
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range
        coords = torch.arange(window_size, dtype=torch.float32)
        coords = coords - (window_size - 1) / 2
        gaussian = torch.exp(-(coords**2) / (2 * sigma**2))
        gaussian = gaussian / gaussian.sum()
        window = torch.outer(gaussian, gaussian)
        window = window.reshape(1, 1, window_size, window_size)
        self.register_buffer("window", window)

    def forward(self, pred, target):
        """Compute the differentiable structural objective used for REBlur fine-tuning."""
        if pred.shape != target.shape:
            raise ValueError(
                f"Invalid event input or parameter: {pred.shape} vs {target.shape}"
            )
        if pred.ndim != 4:
            raise ValueError("Invalid event input or parameter: ")
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)
        channels = pred.shape[1]
        window = self.window.to(device=pred.device, dtype=pred.dtype).expand(
            channels, 1, self.window_size, self.window_size
        )
        mu_pred = F.conv2d(pred, window, groups=channels)
        mu_target = F.conv2d(target, window, groups=channels)
        mu_pred_sq = mu_pred**2
        mu_target_sq = mu_target**2
        mu_product = mu_pred * mu_target
        var_pred = (
            F.conv2d(pred * pred, window, groups=channels) - mu_pred_sq
        ).clamp_min(0.0)
        var_target = (
            F.conv2d(target * target, window, groups=channels) - mu_target_sq
        ).clamp_min(0.0)
        covariance = F.conv2d(pred * target, window, groups=channels) - mu_product
        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        numerator = (2 * mu_product + c1) * (2 * covariance + c2)
        denominator = (mu_pred_sq + mu_target_sq + c1) * (var_pred + var_target + c2)
        ssim_map = numerator / (denominator + 1e-12)
        return 1.0 - ssim_map.mean()


class REBlurLoss(nn.Module):

    def __init__(
        self, psnr_weight=0.5, toY=False, perceptual_weight=0.001, ssim_weight=0.1
    ):
        """Initialize REBlurLoss and its configuration."""
        super().__init__()
        self.psnr_loss = PSNRLoss(loss_weight=psnr_weight, toY=toY)
        self.perceptual_loss = PerceptualLoss()
        self.perceptual_weight = perceptual_weight
        self.ssim_loss = SSIMLoss()
        self.ssim_weight = ssim_weight

    def forward(self, pred_img, gt_img):
        """Combine REBlur reconstruction, perceptual and structural losses."""
        rec_loss = self.psnr_loss(pred_img, gt_img)
        percep_loss = self.perceptual_loss(pred_img, gt_img)
        ssim_loss = self.ssim_loss(pred_img, gt_img)
        total_loss = (
            rec_loss
            + self.perceptual_weight * percep_loss
            + self.ssim_weight * ssim_loss
        )
        return (total_loss, rec_loss, percep_loss)
