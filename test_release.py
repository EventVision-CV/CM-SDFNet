"""Run with python -m unittest test_release -v from this directory."""

import importlib.util
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from model import CMSDFNet


class ReleaseTests(unittest.TestCase):

    def test_historical_checkpoint_names(self):
        """Strictly load historical module keys into renamed CM-SDFNet components."""
        from utils.checkpoint import load_weights

        source = CMSDFNet(3, 6, 8)
        historical = {}
        for key, value in source.state_dict().items():
            for new, old in (
                ("cgefm_l", "mod1_l"),
                ("sadbct_l", "mod2_l"),
                ("reconstruction_l", "mod3_l"),
            ):
                if key.startswith(new):
                    key = old + key[len(new) :]
                    break
            historical["module." + key] = value
        restored = CMSDFNet(3, 6, 8)
        load_weights(restored, {"model_state_dict": historical})
        for key, value in source.state_dict().items():
            torch.testing.assert_close(
                value, restored.state_dict()[key], rtol=0, atol=0
            )

    def test_forward_backward(self):
        """Verify forward backward."""
        torch.set_num_threads(2)
        model = CMSDFNet(3, 6, 8)
        output = model(
            torch.rand(2, 6, 32, 32),
            torch.randn(2, 6, 32, 32),
            torch.rand(2, 3, 32, 32),
        )
        self.assertEqual(tuple(output.shape), (2, 3, 32, 32))
        output.square().mean().backward()
        self.assertTrue(
            all(
                (
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                )
            )
        )

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "opencv-python not installed")
    def test_metrics(self):
        """Verify metrics."""
        from utils.metrics import image_metrics

        x = torch.rand(3, 24, 24)
        same = image_metrics(x, x)
        self.assertTrue(np.isinf(same["PSNR"]))
        self.assertAlmostEqual(same["SSIM"], 1.0, places=5)
        shifted = (x + 0.01).clamp(0, 1)
        result = image_metrics(shifted, x)
        self.assertTrue(0 < result["PSNR"] < 100)

    def test_dataset_schema_normalization(self):
        """Verify dataset schema normalization."""
        try:
            import h5py
        except (ImportError, ValueError) as error:
            self.skipTest(str(error))
        from data import EventDataset

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.h5"
            with h5py.File(path, "w") as file:
                file["blur"] = np.zeros((2, 32, 32, 3), np.uint8)
                file["sharp"] = np.zeros((2, 32, 32, 3), np.uint8)
                file["sum"] = np.full((2, 6, 32, 32), 1.89, np.float32)
                file["cnt"] = np.ones((2, 6, 32, 32), np.float32)
            ds = EventDataset(path, crop_size=None, dataset="gopro", scale=1.89)
            try:
                b, c, p, gt = ds[0]
                torch.testing.assert_close(p, torch.ones_like(p))
                torch.testing.assert_close(c, torch.full_like(c, np.log(2)))
            finally:
                ds.close()


if __name__ == "__main__":
    unittest.main()
