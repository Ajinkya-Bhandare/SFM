# SFM

Structure-from-Motion pipeline: feature matching → F/E estimation → feature tracks → incremental pose recovery → GTSAM bundle adjustment → coloured point cloud (`.ply`).

`v0.ipynb` is the interactive notebook; `sfm.py` is the same pipeline as a script, driven by a YAML config.

## Running the script

```bash
python sfm.py --config config/buddha_loftr.yaml
```

With all options:

```bash
python sfm.py \
    --config config/buddha_loftr.yaml \
    --cache-dir /media/ajax/AJINKYA/sfm/cache \
    --backend jax \
    --debug-pair 11 16 \
    --check-pair 1 2 \
    --log-level INFO
```

| Argument | Default | Description |
|---|---|---|
| `--config`, `-c` | *(required)* | YAML config file |
| `--cache-dir` | `cache_dir` in config, else `./cache` | Base directory for match / F-E caches (a per-config hash subfolder is created) |
| `--backend` | `jax` | Backend for F-matrix RANSAC (`numpy` or `jax`) |
| `--debug-pair I J` | `11 16` | Image pair used for the keypoint and raw-match debug plots |
| `--check-pair I J` | `1 2` | Image pair used for the F/E sanity check vs OpenCV and the epipolar-line plot |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

### Feature detection quality

Set `feature_quality` in the YAML to `low`, `medium`, `high` or `precise`:

- `low` / `medium` / `high` take standard presets for the active detector from [`detectors/presets.py`](detectors/presets.py) (SIFT/ORB: `nfeatures` and thresholds; LoFTR: `scale_factor` and `confidence_threshold`; SuperPoint: `max_keypoints` and `keypoint_threshold`). Detector keys the preset doesn't set (e.g. `sift.matcher_type`) still come from the YAML.
- `precise` (the default if the key is missing) uses the detector's YAML section (`sift`, `orb`, `loftr`, `superpoint`) exactly as written.

The resolved settings are logged and included in the config hash, so each quality level gets its own cache/output folder.

Optional config keys read by the script: `K` (3×3 intrinsics, defaults to the calibrated K), `min_F_inliers`, `F_ransac_threshold`, `reprojection_error`, `min_pnp_points`, `min_triangulation_angle_deg`, `optimize_K`, `ba_max_iterations`, `ba_relative_error_tol`, `ba_absolute_error_tol`.

## Outputs

Everything goes to `<output_dir>/<config_hash>/`:

- `point_cloud_<sequence>_<detector>.ply`: point cloud after bundle adjustment
- `feature_tracks_<sequence>_<detector>.json`: feature tracks
- `sfm_<YYYYMMDD_HHMMSS>.log`: full log of the run. This includes output from the helper modules and GTSAM's optimizer, plus the traceback if the run fails
- Numbered debug plots, in pipeline order:
  - `01_sample_image.png`, `02_keypoints_img*.png`, `03_raw_matches_*.png`
  - `04_raw_match_count_matrix.png`, `05_F_inlier_count_matrix.png`, `06_epipolar_lines_*.png`
  - `07_track_length_histogram.png`
  - `08_reprojection_errors_before_BA.png`, `09_point_cloud_before_BA.html`
  - `10_pose_displacement_histogram.png`, `11_landmark_displacement_histogram.png`
  - `12_point_cloud_after_BA.html`, `13_cameras_and_points_after_BA.html`, `14_reprojection_errors_after_BA.png`

The 3D plots are saved as interactive Plotly `.html` files. Open them in a browser.
