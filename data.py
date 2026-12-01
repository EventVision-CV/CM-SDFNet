"""Weighted/temporally interpolated event H5 data (blur, sharp, sum, cnt).
GoPro scale 1.89 and REBlur scale 1.01 are training-set P98 normalization scales.
Do not estimate normalization on the test set.
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def augment_event_voxels_ultimate(
    sum_voxel,
    cnt_voxel,
    dataset_type="gopro",
    strength=1.0,
    hot_pixel_fraction_range=None,
    hot_event_lambda_range=None,
    ba_event_fraction_range=None,
    positive_probability=None,
    future_probability=None,
    base_w=0.1,
):
    """Add signed polarity and unsigned count noise using the original temporal weights and interpolation."""
    if sum_voxel.ndim != 3:
        raise ValueError(f"Invalid event input or parameter: {tuple(sum_voxel.shape)}")
    if cnt_voxel.ndim != 3:
        raise ValueError(f"Invalid event input or parameter: {tuple(cnt_voxel.shape)}")
    if sum_voxel.shape != cnt_voxel.shape:
        raise ValueError("Invalid event input or parameter: ")
    if strength < 0:
        raise ValueError("Invalid event input or parameter: ")
    if not 0.0 <= base_w <= 1.0:
        raise ValueError("Invalid event input or parameter: ")
    C, H, W = sum_voxel.shape
    if C % 2 != 0:
        raise ValueError(f"Invalid event input or parameter: {C}。")
    half_bins = C // 2
    if half_bins < 2:
        raise ValueError("Invalid event input or parameter: ")
    if strength == 0:
        return (sum_voxel, cnt_voxel)
    device = sum_voxel.device
    sum_dtype = sum_voxel.dtype
    cnt_dtype = cnt_voxel.dtype
    slope_w = 1.0 - base_w
    dataset_type = dataset_type.lower()
    if dataset_type in {"gopro", "synthetic", "sim", "simulation"}:
        default_hot_pixel_fraction_range = (1e-05, 3e-05)
        default_hot_event_lambda_range = (6.0, 14.0)
        default_ba_event_fraction_range = (0.0002, 0.0008)
        default_positive_probability = 0.5
        default_future_probability = 0.5
    elif dataset_type in {"reblur", "real", "real_event"}:
        default_hot_pixel_fraction_range = (0.0, 1e-05)
        default_hot_event_lambda_range = (2.0, 6.0)
        default_ba_event_fraction_range = (0.0, 0.0002)
        default_positive_probability = 0.5
        default_future_probability = 0.5
    else:
        raise ValueError("Invalid event input or parameter: ")
    if hot_pixel_fraction_range is None:
        hot_pixel_fraction_range = default_hot_pixel_fraction_range
    if hot_event_lambda_range is None:
        hot_event_lambda_range = default_hot_event_lambda_range
    if ba_event_fraction_range is None:
        ba_event_fraction_range = default_ba_event_fraction_range
    if positive_probability is None:
        positive_probability = default_positive_probability
    if future_probability is None:
        future_probability = default_future_probability
    if not 0.0 <= positive_probability <= 1.0:
        raise ValueError("Invalid event input or parameter: ")
    if not 0.0 <= future_probability <= 1.0:
        raise ValueError("Invalid event input or parameter: ")
    sum_voxel = sum_voxel.clone().contiguous()
    cnt_voxel = cnt_voxel.clone().contiguous()

    def validate_range(value_range, name):
        """Validate a nonnegative, ordered two-element parameter range."""
        if len(value_range) != 2:
            raise ValueError(f"{name}Invalid event input or parameter: ")
        low = float(value_range[0])
        high = float(value_range[1])
        if low < 0:
            raise ValueError(f"{name}Invalid event input or parameter: ")
        if high < low:
            raise ValueError(f"{name}Invalid event input or parameter: ")
        return (low, high)

    hot_fraction_low, hot_fraction_high = validate_range(
        hot_pixel_fraction_range, "hot_pixel_fraction_range"
    )
    hot_lambda_low, hot_lambda_high = validate_range(
        hot_event_lambda_range, "hot_event_lambda_range"
    )
    ba_fraction_low, ba_fraction_high = validate_range(
        ba_event_fraction_range, "ba_event_fraction_range"
    )

    def sample_uniform_scalar(low, high):
        """Draw a uniform scalar from the configured parameter range."""
        if low == high:
            return float(low)
        ratio = torch.rand((), device=device, dtype=torch.float32)
        return float((low + (high - low) * ratio).item())

    def sample_poisson_count(expected_count):
        """Draw an integer count from a Poisson distribution."""
        if expected_count <= 0:
            return 0
        rate = torch.tensor(float(expected_count), device=device, dtype=torch.float32)
        return int(torch.poisson(rate).item())

    def sample_polarities(number):
        """Sample event signs using the configured positive-event probability."""
        if number <= 0:
            return torch.empty(0, device=device, dtype=torch.float32)
        random_values = torch.rand(number, device=device, dtype=torch.float32)
        return torch.where(
            random_values < positive_probability,
            torch.ones_like(random_values),
            -torch.ones_like(random_values),
        )

    def accumulate_noise_events(event_x, event_y, event_polarity):
        """Accumulate sampled noise events with matching polarity and count contributions."""
        num_events = event_x.numel()
        if num_events == 0:
            return
        is_future = (
            torch.rand(num_events, device=device, dtype=torch.float32)
            < future_probability
        )
        rel_t = torch.rand(num_events, device=device, dtype=torch.float32)
        bin_fp = rel_t * float(half_bins - 1)
        local_idx_i = bin_fp.long()
        local_idx_j = torch.clamp(local_idx_i + 1, min=0, max=half_bins - 1)
        dist_j = bin_fp - local_idx_i.float()
        dist_i = 1.0 - dist_j
        bin_offset = is_future.long() * half_bins
        idx_i = local_idx_i + bin_offset
        idx_j = local_idx_j + bin_offset
        past_phys_w = base_w + slope_w * rel_t
        future_phys_w = 1.0 - slope_w * rel_t
        phys_w = torch.where(is_future, future_phys_w, past_phys_w)
        time_sign = torch.where(
            is_future, torch.ones_like(phys_w), -torch.ones_like(phys_w)
        )
        value_sum = event_polarity * time_sign * phys_w
        value_cnt = phys_w
        spatial_index = event_y.long() * W + event_x.long()
        flat_idx_i = idx_i.long() * H * W + spatial_index
        flat_idx_j = idx_j.long() * H * W + spatial_index
        sum_voxel.view(-1).put_(
            flat_idx_i, (value_sum * dist_i).to(sum_dtype), accumulate=True
        )
        sum_voxel.view(-1).put_(
            flat_idx_j, (value_sum * dist_j).to(sum_dtype), accumulate=True
        )
        cnt_voxel.view(-1).put_(
            flat_idx_i, (value_cnt * dist_i).to(cnt_dtype), accumulate=True
        )
        cnt_voxel.view(-1).put_(
            flat_idx_j, (value_cnt * dist_j).to(cnt_dtype), accumulate=True
        )

    hot_pixel_fraction = sample_uniform_scalar(hot_fraction_low, hot_fraction_high)
    expected_hot_pixels = hot_pixel_fraction * H * W
    num_hot_pixels = sample_poisson_count(expected_hot_pixels)
    if num_hot_pixels > 0:
        hot_x = torch.randint(low=0, high=W, size=(num_hot_pixels,), device=device)
        hot_y = torch.randint(low=0, high=H, size=(num_hot_pixels,), device=device)
        hot_pixel_polarity = sample_polarities(num_hot_pixels)
        if hot_lambda_low == hot_lambda_high:
            lambda_per_pixel = torch.full(
                (num_hot_pixels,), hot_lambda_low, device=device, dtype=torch.float32
            )
        else:
            lambda_per_pixel = (
                torch.rand(num_hot_pixels, device=device, dtype=torch.float32)
                * (hot_lambda_high - hot_lambda_low)
                + hot_lambda_low
            )
        lambda_per_pixel = lambda_per_pixel * float(strength)
        event_counts = torch.poisson(lambda_per_pixel).long()
        valid_hot_mask = event_counts > 0
        if valid_hot_mask.any():
            valid_event_counts = event_counts[valid_hot_mask]
            valid_hot_x = hot_x[valid_hot_mask]
            valid_hot_y = hot_y[valid_hot_mask]
            valid_hot_polarity = hot_pixel_polarity[valid_hot_mask]
            hot_event_x = torch.repeat_interleave(valid_hot_x, valid_event_counts)
            hot_event_y = torch.repeat_interleave(valid_hot_y, valid_event_counts)
            hot_event_polarity = torch.repeat_interleave(
                valid_hot_polarity, valid_event_counts
            )
            accumulate_noise_events(hot_event_x, hot_event_y, hot_event_polarity)
    ba_event_fraction = sample_uniform_scalar(ba_fraction_low, ba_fraction_high)
    expected_ba_events = ba_event_fraction * H * W * float(strength)
    num_ba_events = sample_poisson_count(expected_ba_events)
    if num_ba_events > 0:
        ba_x = torch.randint(low=0, high=W, size=(num_ba_events,), device=device)
        ba_y = torch.randint(low=0, high=H, size=(num_ba_events,), device=device)
        ba_polarity = sample_polarities(num_ba_events)
        accumulate_noise_events(ba_x, ba_y, ba_polarity)
    return (sum_voxel, cnt_voxel)


class EventDataset(Dataset):

    def __init__(
        self,
        h5_path,
        image_indices=None,
        is_train=False,
        crop_size=256,
        dataset="gopro",
        scale=1.89,
    ):
        """Initialize EventDataset and its configuration."""
        super().__init__()
        self.h5_path = str(h5_path)
        self.dataset = dataset
        self.scale = scale
        self.h5 = None
        self.is_train = is_train
        self.crop_size = crop_size
        import h5py

        with h5py.File(self.h5_path, "r") as f:
            self.total_images = f["blur"].shape[0]
            self.H = f["blur"].shape[1]
            self.W = f["blur"].shape[2]
            if image_indices is None:
                self.image_indices = list(range(self.total_images))
            else:
                self.image_indices = image_indices
            self.num_images = len(self.image_indices)
        if self.num_images == 0:
            raise ValueError("No images selected")
        if crop_size is not None and crop_size > min(self.H, self.W):
            raise ValueError("Crop exceeds image resolution")
        if dataset not in ("gopro", "reblur") or scale <= 0:
            raise ValueError("Invalid dataset or normalization scale")
        with h5py.File(self.h5_path, "r") as f:
            if f["sharp"].shape != f["blur"].shape:
                raise ValueError("blur/sharp shapes differ")
            for key in ("sum", "cnt"):
                if f[key].shape != (self.total_images, 6, self.H, self.W):
                    raise ValueError(f"Invalid {key} shape: {f[key].shape}")
            for key in ("sum", "cnt"):
                if f[key].shape != (self.total_images, 6, self.H, self.W):
                    raise ValueError(f"Invalid {key} shape")
        if self.crop_size is None:
            self.total_samples = self.num_images
        else:
            self.total_samples = self.num_images * (
                15 if self.dataset == "gopro" else 1
            )
        print("================================")
        print("Dataset:", h5_path)
        print("Images:", self.num_images)
        print("Total samples:", self.total_samples)
        print("Crop size:", self.crop_size)
        print("================================")

    def __len__(self):
        """Return the number of available image or crop samples."""
        return self.total_samples

    def __getstate__(self):
        """Exclude open HDF5 handles when serializing a dataset worker."""
        state = self.__dict__.copy()
        state["h5"] = None
        return state

    def close(self):
        """Close the current HDF5 handle."""
        if self.h5 is not None:
            self.h5.close()
            self.h5 = None

    def _init_h5(self):
        """Lazily open the HDF5 file for this dataset instance."""
        import h5py

        if self.h5 is None:
            self.h5 = h5py.File(
                self.h5_path,
                "r",
                rdcc_nbytes=64 * 1024 * 1024,
                rdcc_nslots=10007,
                rdcc_w0=0.75,
            )

    def __getitem__(self, idx):
        """Load an aligned sample, augment training crops, and normalize events."""
        self._init_h5()
        actual_idx = idx % self.num_images
        image_idx = self.image_indices[actual_idx]
        if self.crop_size is not None:
            if self.is_train:
                y0 = random.randint(0, self.H - self.crop_size)
                x0 = random.randint(0, self.W - self.crop_size)
            else:
                y0 = (self.H - self.crop_size) // 2
                x0 = (self.W - self.crop_size) // 2
            y1 = y0 + self.crop_size
            x1 = x0 + self.crop_size
            blur_img = self.h5["blur"][image_idx, y0:y1, x0:x1, :]
            sharp_img = self.h5["sharp"][image_idx, y0:y1, x0:x1, :]
            count_map = self.h5["cnt"][image_idx, :, y0:y1, x0:x1]
            polarity_map = self.h5["sum"][image_idx, :, y0:y1, x0:x1]
        else:
            blur_img = self.h5["blur"][image_idx]
            sharp_img = self.h5["sharp"][image_idx]
            count_map = self.h5["cnt"][image_idx]
            polarity_map = self.h5["sum"][image_idx]
        B = TF.to_tensor(blur_img.astype(np.float32) / 255.0)
        GT = TF.to_tensor(sharp_img.astype(np.float32) / 255.0)
        C = torch.from_numpy(count_map.astype(np.float32))
        P = torch.from_numpy(polarity_map.astype(np.float32))
        if self.is_train and self.crop_size is not None:
            if random.random() < 0.5:
                B = TF.hflip(B)
                GT = TF.hflip(GT)
                C = TF.hflip(C)
                P = TF.hflip(P)
            if random.random() < 0.5:
                B = TF.vflip(B)
                GT = TF.vflip(GT)
                C = TF.vflip(C)
                P = TF.vflip(P)
            if random.random() < 0.5:
                P, C = augment_event_voxels_ultimate(
                    P,
                    C,
                    dataset_type=self.dataset,
                    strength=1.0 if self.dataset == "gopro" else 0.1,
                )
        P = (P / self.scale).clamp(-1, 1)
        C = torch.log1p(C).clamp(0, 1)
        return (B, C, P, GT)
