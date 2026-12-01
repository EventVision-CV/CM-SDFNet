# Validation scope

The supplied GoPro and REBlur checkpoints were loaded with `strict=True` using
the cleaned model. Both have 182 state entries and 7,497,224 trainable parameters.
Both produced finite `[1,3,224,224]` outputs for synthetic Count/Polarity/RGB inputs.
Checkpoint SHA-256 hashes are in `checkpoint_validation.json`.

Additional development checks:

- Predictions from the original model and the release model matched exactly on
  small synthetic images with each supplied checkpoint.
- The cleaned model passed forward/backward checks.
- Both dataset normalization paths passed in-memory schema checks, without
  generating or modifying any actual dataset.
- GoPro and REBlur noise augmentation outputs matched the original function
  exactly with the same seed, input and dataset-specific strength.
- RGB PSNR and 3D SSIM matched the original `a.py` on a synthetic image pair;
  numerical results are in `metric_regression.json`. OpenCV was unavailable in
  the development environment, so this isolated comparison used the equivalent
  normalized Gaussian formula for `getGaussianKernel(11,1.5)` in both versions.
  The distributed implementation requires OpenCV and uses its Gaussian kernel.
- Training/test entry points imported successfully in that isolated comparison.

Local dependency limitations: `test_release.py` skipped its native OpenCV metric
test because OpenCV was absent, and skipped its actual HDF5 fixture test because
the local h5py binary was incompatible with NumPy. These tests should be run in
the server environment after installing `requirements.txt`.

No real dataset was supplied. Full training, full test-set metrics, raw-file
preparation and real-data throughput have therefore not been validated locally.
The synthetic checks establish checkpoint/architecture compatibility; they are
not accuracy results for the accompanying paper.

Training validation now uses the requested historical test metric implementation
for both datasets, evaluated per image and averaged. In particular, this replaces
the old GoPro validation PIQ SSIM/batch-level PSNR. Consequently retraining may
select a different best checkpoint than the old validation procedure.

The raw-preparation implementation intentionally preserves historical timestamp
and dataset-specific color conventions. It uses crop-oriented H5 chunks for
efficient random crop access; storage layout does not change tensor values.
