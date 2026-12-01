"""Dataset-specific raw-event preparation, preserving historical window/color policies.
GoPro: 720x1280, discard first/last frames, BGR -> RGB.
REBlur: 260x320, all frames, fixed +/-39562.5 timestamp units, preserve color.
Absolute event timestamps retain historical float32 conversion for reproducibility.
"""

import argparse
import os
import gc
import h5py
import numpy as np
import torch
from tqdm import tqdm


def events_to_symmetric_voxel_ultimate(
    xs, ys, ts, ps, t_prev, t_curr, t_next, num_bins=6, H=720, W=1280
):
    """Build six polarity/count channels using symmetric time weights and temporal interpolation."""
    device = xs.device
    num_events = xs.shape[0]
    if num_events == 0:
        return (
            torch.zeros((num_bins, H, W), device=device),
            torch.zeros((num_bins, H, W), device=device),
        )
    t_start = (t_prev + t_curr) / 2.0
    t_end = (t_curr + t_next) / 2.0
    half_bins = num_bins // 2
    base_w = 0.1
    slope_w = 1.0 - base_w
    voxel_sum = torch.zeros(num_bins, H, W, device=device)
    voxel_cnt = torch.zeros(num_bins, H, W, device=device)
    mask_past = (ts < t_curr) & (ts >= t_start)
    mask_future = (ts >= t_curr) & (ts <= t_end)

    def compute_interp_params(
        ts_sub, t_0, t_1, bin_offset, num_sub_bins, reverse_weight=False
    ):
        """Compute adjacent temporal bins, interpolation coefficients and physical weights."""
        rel_t = (ts_sub - t_0) / (t_1 - t_0 + 1e-09)
        bin_fp = rel_t * (num_sub_bins - 1)
        bin_i = bin_fp.long()
        bin_j = torch.clamp(bin_i + 1, 0, num_sub_bins - 1)
        dist_j = bin_fp - bin_i.float()
        dist_i = 1.0 - dist_j
        if not reverse_weight:
            phys_w = base_w + slope_w * rel_t
        else:
            phys_w = 1.0 - slope_w * rel_t
        return (bin_i + bin_offset, bin_j + bin_offset, dist_i, dist_j, phys_w)

    if mask_past.any():
        idx_i, idx_j, d_i, d_j, p_w = compute_interp_params(
            ts[mask_past], t_start, t_curr, 0, half_bins, False
        )
        val_sum = ps[mask_past] * -1.0 * p_w
        val_cnt = p_w
        update_voxel_fast(
            voxel_sum,
            voxel_cnt,
            ys[mask_past],
            xs[mask_past],
            idx_i,
            idx_j,
            d_i,
            d_j,
            val_sum,
            val_cnt,
        )
    if mask_future.any():
        idx_i, idx_j, d_i, d_j, p_w = compute_interp_params(
            ts[mask_future], t_curr, t_end, half_bins, half_bins, True
        )
        val_sum = ps[mask_future] * 1.0 * p_w
        val_cnt = p_w
        update_voxel_fast(
            voxel_sum,
            voxel_cnt,
            ys[mask_future],
            xs[mask_future],
            idx_i,
            idx_j,
            d_i,
            d_j,
            val_sum,
            val_cnt,
        )
    return (voxel_sum, voxel_cnt)


def update_voxel_fast(
    voxel_sum, voxel_cnt, ys, xs, idx_i, idx_j, d_i, d_j, val_sum, val_cnt
):
    """Accumulate event contributions using flattened voxel indices."""
    C, H, W = voxel_sum.shape
    base_idx = ys * W + xs
    idx_i_flat = idx_i * (H * W) + base_idx
    idx_j_flat = idx_j * (H * W) + base_idx
    voxel_sum.view(-1).put_(idx_i_flat, val_sum * d_i, accumulate=True)
    voxel_sum.view(-1).put_(idx_j_flat, val_sum * d_j, accumulate=True)
    voxel_cnt.view(-1).put_(idx_i_flat, val_cnt * d_i, accumulate=True)
    voxel_cnt.view(-1).put_(idx_j_flat, val_cnt * d_j, accumulate=True)


def process_gopro(test_dir, save_path):
    """Merge GoPro sequences, excluding boundary frames and converting source BGR images to RGB."""
    h5_files = sorted(
        [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(".h5")]
    )
    BATCH = 32
    with h5py.File(save_path, "x") as out:
        d_blur = out.create_dataset(
            "blur",
            (0, 720, 1280, 3),
            maxshape=(None, 720, 1280, 3),
            dtype=np.uint8,
            chunks=(1, 256, 256, 3),
        )
        d_sharp = out.create_dataset(
            "sharp",
            (0, 720, 1280, 3),
            maxshape=(None, 720, 1280, 3),
            dtype=np.uint8,
            chunks=(1, 256, 256, 3),
        )
        d_sum = out.create_dataset(
            "sum",
            (0, 6, 720, 1280),
            maxshape=(None, 6, 720, 1280),
            dtype=np.float32,
            chunks=(1, 6, 128, 128),
        )
        d_cnt = out.create_dataset(
            "cnt",
            (0, 6, 720, 1280),
            maxshape=(None, 6, 720, 1280),
            dtype=np.float32,
            chunks=(1, 6, 128, 128),
        )
        idx = 0
        buffer_blur, buffer_sharp, buffer_sum, buffer_cnt = ([], [], [], [])
        for h5_path in h5_files:
            print("Processing:", h5_path)
            with h5py.File(h5_path, "r") as f:
                if "sharp_images" not in f:
                    print("skip: no sharp_images")
                    continue
                ts = f["events/ts"][:]
                xs = f["events/xs"][:]
                ys = f["events/ys"][:]
                ps = np.where(f["events/ps"][:], 1, -1)
                img_keys = sorted(f["images"].keys())
                for i in tqdm(range(1, len(img_keys) - 1)):
                    blur_img = f[f"images/{img_keys[i]}"][:]
                    sharp_img = f[f"sharp_images/{img_keys[i]}"][:]
                    t_prev = f[f"images/{img_keys[i - 1]}"].attrs["timestamp"]
                    t_curr = f[f"images/{img_keys[i]}"].attrs["timestamp"]
                    t_next = f[f"images/{img_keys[i + 1]}"].attrs["timestamp"]
                    l = np.searchsorted(ts, (t_prev + t_curr) / 2)
                    r = np.searchsorted(ts, (t_curr + t_next) / 2)
                    if l >= r:
                        continue
                    xs_slice = xs[l:r]
                    ys_slice = ys[l:r]
                    ts_slice = ts[l:r]
                    ps_slice = ps[l:r]
                    xs_torch = torch.from_numpy(xs_slice).to(
                        device=device, dtype=torch.long
                    )
                    ys_torch = torch.from_numpy(ys_slice).to(
                        device=device, dtype=torch.long
                    )
                    ts_torch = torch.from_numpy(ts_slice).to(
                        device=device, dtype=torch.float32
                    )
                    ps_torch = torch.from_numpy(ps_slice).to(
                        device=device, dtype=torch.float32
                    )
                    voxel_sum, voxel_cnt = events_to_symmetric_voxel_ultimate(
                        xs_torch,
                        ys_torch,
                        ts_torch,
                        ps_torch,
                        t_prev,
                        t_curr,
                        t_next,
                        6,
                        720,
                        1280,
                    )
                    buffer_blur.append(blur_img[..., ::-1])
                    buffer_sharp.append(sharp_img[..., ::-1])
                    buffer_sum.append(voxel_sum.cpu().numpy())
                    buffer_cnt.append(voxel_cnt.cpu().numpy())
                    if len(buffer_blur) >= BATCH:
                        n = len(buffer_blur)
                        d_blur.resize((idx + n, 720, 1280, 3))
                        d_sharp.resize((idx + n, 720, 1280, 3))
                        d_sum.resize((idx + n, 6, 720, 1280))
                        d_cnt.resize((idx + n, 6, 720, 1280))
                        d_blur[idx : idx + n] = np.stack(buffer_blur)
                        d_sharp[idx : idx + n] = np.stack(buffer_sharp)
                        d_sum[idx : idx + n] = np.stack(buffer_sum)
                        d_cnt[idx : idx + n] = np.stack(buffer_cnt)
                        idx += n
                        buffer_blur.clear()
                        buffer_sharp.clear()
                        buffer_sum.clear()
                        buffer_cnt.clear()
                        gc.collect()
        if len(buffer_blur) > 0:
            n = len(buffer_blur)
            d_blur.resize((idx + n, 720, 1280, 3))
            d_sharp.resize((idx + n, 720, 1280, 3))
            d_sum.resize((idx + n, 6, 720, 1280))
            d_cnt.resize((idx + n, 6, 720, 1280))
            d_blur[idx : idx + n] = np.stack(buffer_blur)
            d_sharp[idx : idx + n] = np.stack(buffer_sharp)
            d_sum[idx : idx + n] = np.stack(buffer_sum)
            d_cnt[idx : idx + n] = np.stack(buffer_cnt)
            idx += n
    print("Completed samples:", idx)


def process_reblur(test_dir, save_path):
    """Merge REBlur sequences using the original exposure window, crop and color conventions."""
    h5_files = sorted(
        [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith(".h5")]
    )
    BATCH = 32
    with h5py.File(save_path, "x") as out:
        d_blur = out.create_dataset(
            "blur",
            (0, 260, 320, 3),
            maxshape=(None, 260, 320, 3),
            dtype=np.uint8,
            chunks=(1, 256, 256, 3),
        )
        d_sharp = out.create_dataset(
            "sharp",
            (0, 260, 320, 3),
            maxshape=(None, 260, 320, 3),
            dtype=np.uint8,
            chunks=(1, 256, 256, 3),
        )
        d_sum = out.create_dataset(
            "sum",
            (0, 6, 260, 320),
            maxshape=(None, 6, 260, 320),
            dtype=np.float32,
            chunks=(1, 6, 128, 128),
        )
        d_cnt = out.create_dataset(
            "cnt",
            (0, 6, 260, 320),
            maxshape=(None, 6, 260, 320),
            dtype=np.float32,
            chunks=(1, 6, 128, 128),
        )
        idx = 0
        buffer_blur, buffer_sharp, buffer_sum, buffer_cnt = ([], [], [], [])
        for h5_path in h5_files:
            print("Processing:", h5_path)
            with h5py.File(h5_path, "r") as f:
                if "sharp_images" not in f:
                    print("skip: no sharp_images")
                    continue
                ts = f["events/ts"][:]
                xs = f["events/xs"][:]
                ys = f["events/ys"][:]
                ps = np.where(f["events/ps"][:], 1, -1)
                img_keys = sorted(f["images"].keys())
                FRAME_INTERVAL = 79125.0
                HALF_INTERVAL = FRAME_INTERVAL / 2.0
                for i in tqdm(range(0, len(img_keys))):
                    blur_img = f[f"images/{img_keys[i]}"][:]
                    sharp_img = f[f"sharp_images/{img_keys[i]}"][:]
                    t_curr = f[f"images/{img_keys[i]}"].attrs["timestamp"]
                    t_prev = t_curr - FRAME_INTERVAL
                    t_next = t_curr + FRAME_INTERVAL
                    l = np.searchsorted(ts, t_curr - HALF_INTERVAL)
                    r = np.searchsorted(ts, t_curr + HALF_INTERVAL)
                    if l >= r:
                        print("Skipping empty event window")
                        continue
                    xs_slice = xs[l:r]
                    ys_slice = ys[l:r]
                    ts_slice = ts[l:r]
                    ps_slice = ps[l:r]
                    xs_torch = torch.from_numpy(xs_slice).to(
                        device=device, dtype=torch.long
                    )
                    ys_torch = torch.from_numpy(ys_slice).to(
                        device=device, dtype=torch.long
                    )
                    ts_torch = torch.from_numpy(ts_slice).to(
                        device=device, dtype=torch.float32
                    )
                    ps_torch = torch.from_numpy(ps_slice).to(
                        device=device, dtype=torch.float32
                    )
                    xs_torch = torch.clamp(xs_torch, 0, 319)
                    ys_torch = torch.clamp(ys_torch, 0, 259)
                    voxel_sum, voxel_cnt = events_to_symmetric_voxel_ultimate(
                        xs_torch,
                        ys_torch,
                        ts_torch,
                        ps_torch,
                        t_prev,
                        t_curr,
                        t_next,
                        6,
                        260,
                        320,
                    )
                    blur_img_cropped = blur_img[:260, :, :]
                    sharp_img_cropped = sharp_img[:260, :, :]
                    buffer_blur.append(blur_img_cropped)
                    buffer_sharp.append(sharp_img_cropped)
                    buffer_sum.append(voxel_sum.cpu().numpy())
                    buffer_cnt.append(voxel_cnt.cpu().numpy())
                    if len(buffer_blur) >= BATCH:
                        n = len(buffer_blur)
                        d_blur.resize((idx + n, 260, 320, 3))
                        d_sharp.resize((idx + n, 260, 320, 3))
                        d_sum.resize((idx + n, 6, 260, 320))
                        d_cnt.resize((idx + n, 6, 260, 320))
                        d_blur[idx : idx + n] = np.stack(buffer_blur)
                        d_sharp[idx : idx + n] = np.stack(buffer_sharp)
                        d_sum[idx : idx + n] = np.stack(buffer_sum)
                        d_cnt[idx : idx + n] = np.stack(buffer_cnt)
                        idx += n
                        buffer_blur.clear()
                        buffer_sharp.clear()
                        buffer_sum.clear()
                        buffer_cnt.clear()
                        gc.collect()
        if len(buffer_blur) > 0:
            n = len(buffer_blur)
            d_blur.resize((idx + n, 260, 320, 3))
            d_sharp.resize((idx + n, 260, 320, 3))
            d_sum.resize((idx + n, 6, 260, 320))
            d_cnt.resize((idx + n, 6, 260, 320))
            d_blur[idx : idx + n] = np.stack(buffer_blur)
            d_sharp[idx : idx + n] = np.stack(buffer_sharp)
            d_sum[idx : idx + n] = np.stack(buffer_sum)
            d_cnt[idx : idx + n] = np.stack(buffer_cnt)
            idx += n
    print("Completed samples:", idx)


def main():
    """Parse options and run the prepare workflow."""
    global device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["gopro", "reblur"], required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    device = args.device
    (process_gopro if args.dataset == "gopro" else process_reblur)(
        args.input_dir, args.output
    )


if __name__ == "__main__":
    main()
