# Structure from Motion with Learned Keypoints and Detectors

Course project, Northeastern University (Ajinkya Bhandare and Nishad Milind Rajhans).

An incremental Structure-from-Motion (SfM) pipeline written from scratch, used to compare four feature front ends: **SIFT**, **ORB**, **SuperPoint + LightGlue** and **LoFTR**. Every stage after matching is the same for all four, so differences in the results come from the features alone.

The pipeline takes a set of images and produces:

1. feature matches between image pairs, checked with the fundamental matrix (normalized 8-point algorithm in RANSAC);
2. feature tracks linking the same scene point across images;
3. camera poses, registered one image at a time (EPnP + triangulation, with local and global bundle adjustment);
4. a final GTSAM bundle adjustment, optionally refining the camera intrinsics;
5. a coloured 3D point cloud, the cameras, and, when the scene has ground truth, a pose-accuracy evaluation.

<p align="center">
  <img src="docs/images/eth3d_sift_vs_loftr_reconstruction.png" width="850"><br>
  <em>ETH3D courtyard reconstructed with SIFT (left) and LoFTR (right). Filled markers are registered cameras, open circles all ground-truth cameras.</em>
</p>

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Outputs and what to look at](#outputs-and-what-to-look-at)
- [Configuration reference](#configuration-reference)

## Repository layout

| Path | What it is |
|---|---|
| `sfm.py` | Main script: runs the whole pipeline for one YAML config |
| `sfm_c3vd_loftr.py` | Low-memory copy of `sfm.py`, used for C3VD + LoFTR |
| `config/` | YAML configs, one folder per dataset |
| `config_io.py` | Config loading, config hashing, lazy image loading |
| `cameras.py`, `camera_io.py` | Camera groups and intrinsics; saving cameras (JSON / NPZ / COLMAP) and evaluating them against ground truth |
| `matching.py` | Pair selection (exhaustive / sequential / retrieval / pairs file) and the HDF5 match cache |
| `detectors/` | SIFT, ORB, SuperPoint + LightGlue and LoFTR wrappers; `presets.py` holds the `low` / `medium` / `high` settings |
| `fund_mat.py`, `fund_mat_xp.py` | F / E estimation (normalized 8-point, RANSAC, Sampson distance); `_xp` runs batched RANSAC on NumPy or JAX |
| `point_tracker.py`, `landmarks.py` | Feature tracks (union-find) and landmarks |
| `geometry.py`, `incremental_ba.py` | Seed pair, triangulation, PnP registration, incremental reconstruction with local / global BA |
| `gtsam_graph_builder.py` | GTSAM factor graphs for bundle adjustment |
| `cache.py`, `sfm_utils.py`, `visualization.py` | Caches, PLY / track writers, plots |
| `streamlit_visualizer.py` | Small Streamlit app to browse folders and view `.ply` files |
| `sfm-learned-keypoints/` | Dataset loaders (ETH3D, PhotoTourism, Aachen, SQUID, C3VD, Mermaid) and their Colab notebooks; see its [README](sfm-learned-keypoints/README.md) |
| `docs/images/` | Figures used in this README |

Data (`data/`, `data_prepared/`), caches (`cache/`) and results (`outputs/`) are not stored in the repository.

## Setup

Requirements: Linux, Python 3.10, and an NVIDIA GPU for SuperPoint and LoFTR (SIFT and ORB run on the CPU). The results were produced on an Intel i9-14900HX with 32 GB of RAM and an RTX 4070 Laptop GPU (8 GB).

```bash
# 1. Create and activate a virtual environment
python3.10 -m venv ~/venvs/sfm
source ~/venvs/sfm/bin/activate

# 2. Install PyTorch (CUDA 12.6 build), then the other dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "numpy<2" opencv-python kornia transformers gtsam scipy h5py pyyaml networkx \
            joblib tqdm matplotlib plotly pandas pillow

# 3. Optional extras
pip install "jax[cuda12]"   # GPU RANSAC (the default backend); without it, pass --backend numpy
pip install pycolmap        # only needed by the Aachen loader
```

Versions used: torch 2.6 (CUDA 12.6), OpenCV 5.0, kornia 0.8.1, transformers 5.20, gtsam 4.2a9, JAX 0.6.2, NumPy 1.26, SciPy 1.14.

Pretrained weights download automatically the first time they are used: SuperPoint (`magic-leap-community/superpoint` from Hugging Face), LightGlue and LoFTR (outdoor) through kornia, and DINOv2 (`facebook/dinov2-small`) only when `matching.strategy` is `retrieval`.

## Running the pipeline

Run every command from the repository root. Each run is described by one YAML config; the script prints its progress and, at the end, the folder its results were written to.

**Basic command:**

```bash
python sfm.py --config <path/to/config.yaml>
```

**Run on a dataset scene.** Config names follow `config/<dataset>/<dataset>_<scene>_<detector>_<quality>[_<variant>].yaml`. The scene is prepared from the raw data in `data/<dataset>/` the first time it is used (see [Datasets](#running-on-the-project-datasets-eth3d-phototourism-aachen-squid-c3vd-mermaid)).

```bash
# ETH3D courtyard (38 images), SIFT, calibrated intrinsics held fixed
python sfm.py --config config/eth3d/eth3d_courtyard_sift_med.yaml

# Same scene with LoFTR
python sfm.py --config config/eth3d/eth3d_courtyard_loftr_med.yaml

# Same scene with SuperPoint + LightGlue, starting from a guessed focal length that bundle adjustment refines
python sfm.py --config config/eth3d/eth3d_courtyard_superpoint_med_Kguess.yaml

# Underwater (Mermaid, 120 images) and endoscopy (C3VD, 60 frames)
python sfm.py --config config/mermaid/mermaid_sirene_orb_med.yaml
python sfm.py --config config/c3vd/c3vd_desc_t4_a_sift_med_Kfixed.yaml
```

**Run on your own folder of images.** Copy an image-folder config (for example `config/afr/buddha_sift.yaml`), point it at your images, and run it. Images are read from `<data_root>/<dataset_name>/<sequence_name>/<paths.image_subdirectory>/`. Edit these keys:

```yaml
detector: 'SIFT'          # SIFT | ORB | SuperPoint | LOFTR
feature_quality: 'medium' # low | medium | high | precise
data_root: "/path/to/images"
dataset_name: "my_dataset"
sequence_name: "my_scene"
camera:                   # optional; without a K the focal length is guessed and refined
  cameras:
    default:
      K: [[1661.17, 0, 540], [0, 1661.17, 960], [0, 0, 1]]
```

```bash
python sfm.py --config config/afr/my_scene_sift.yaml
```

**Run without JAX, or on the CPU only:**

```bash
python sfm.py --config config/eth3d/eth3d_courtyard_sift_med.yaml --backend numpy
```

**Low-memory run (C3VD + LoFTR).** LoFTR on C3VD produces about 2.9 million verified matches and ran out of memory in `sfm.py` on a 32 GB machine. `sfm_c3vd_loftr.py` takes the same arguments, frees memory between stages, and caps the final bundle adjustment:

```bash
python sfm_c3vd_loftr.py --config config/c3vd/c3vd_desc_t4_a_loftr_med_Kfixed.yaml
python sfm_c3vd_loftr.py --config config/c3vd/c3vd_desc_t4_a_loftr_med_Kopt.yaml --final-ba-max-obs 1500000
```

The two C3VD LoFTR configs also use lighter bundle adjustment (`local_ba_window: 4`, `global_ba_every: 10`, `ba_max_iterations: 30`), and the K-optimized one tries 300 seed pairs instead of 30.

**Reproduce the report.** The report runs every front end on three scenes, once with the intrinsics held fixed and once refined:

```bash
for det in sift orb superpoint loftr; do
    python sfm.py -c config/eth3d/eth3d_courtyard_${det}_med.yaml          # K fixed
    python sfm.py -c config/eth3d/eth3d_courtyard_${det}_med_Kguess.yaml   # K from f = 1.2 max(w, h), refined
    python sfm.py -c config/mermaid/mermaid_sirene_${det}_med.yaml
    python sfm.py -c config/mermaid/mermaid_sirene_${det}_med_Kguess.yaml
done
for det in sift orb superpoint; do
    python sfm.py -c config/c3vd/c3vd_desc_t4_a_${det}_med_Kfixed.yaml     # K fixed
    python sfm.py -c config/c3vd/c3vd_desc_t4_a_${det}_med_Kopt.yaml       # K refined from the calibration
done
python sfm_c3vd_loftr.py -c config/c3vd/c3vd_desc_t4_a_loftr_med_Kfixed.yaml
python sfm_c3vd_loftr.py -c config/c3vd/c3vd_desc_t4_a_loftr_med_Kopt.yaml
```

Matches are cached per detector and scene, so the second setting reuses the first run's matches. Expect a few minutes per run for SIFT, ORB and SuperPoint, and one to two hours for LoFTR on C3VD and Mermaid.

### Command-line options

```bash
python sfm.py --config config/eth3d/eth3d_courtyard_sift_med.yaml \
    --cache-dir cache --backend jax --debug-pair 11 16 --check-pair 1 2 --log-level INFO
```

| Argument | Default | Description |
|---|---|---|
| `--config`, `-c` | *(required)* | YAML config file |
| `--cache-dir` | `cache_dir` in config, else `./cache` | Base directory for the match / F-E caches (a per-config hash subfolder is created) |
| `--backend` | `jax` | Backend for F-matrix RANSAC (`numpy` or `jax`) |
| `--debug-pair I J` | `11 16` | Image pair used for the keypoint and raw-match plots (falls back to the best-matched pair if this pair was not matched) |
| `--check-pair I J` | `1 2` | Image pair used for the F/E check against OpenCV and the epipolar-line plot |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `--final-ba-max-obs` | `1500000` | `sfm_c3vd_loftr.py` only: most observations in the final BA (`0` = no cap) |

## Outputs and what to look at

Each run writes to `outputs/<run_hash>/`. The hash covers the whole config, so every distinct config gets its own folder, and rerunning the same config overwrites it. The examples below come from the LoFTR run on ETH3D courtyard (`config/eth3d/eth3d_courtyard_loftr_med.yaml`).

```
outputs/7293f604f72ff942785cbf37f719934a/
├── point_cloud_eth3d_courtyard_LOFTR.ply        3D points with colour (189,138 points)
├── cameras_eth3d_courtyard_LOFTR.json / .npz    poses, intrinsics and evaluation for every image
├── colmap/                                      the same model in COLMAP text format
│   ├── cameras.txt  images.txt  points3D.txt
├── feature_tracks_eth3d_courtyard_LOFTR.json    which keypoints belong to which 3D point
├── config.json                                  the resolved config and its match cache
├── sfm_20261213_110820.log                      full log of the run
├── 01_sample_image.png … 14_reprojection_errors_after_BA.png   step-by-step plots (below)
└── 09/12/13_*.html                              interactive 3D views (open in a browser)
```

### Run summary (end of the log)

When the scene has ground truth, the log ends with the pose evaluation, after aligning the reconstruction to the ground truth with a similarity transform:

```
Final bundle adjustment: 37 variable + 1 fixed cams, 189138 points, 550036 obs, 100 iters (267.1s)
--- vs ground truth (38 registered images of 38 with GT) ---
ATE (camera centres): RMSE 1.1099, median 0.3209, max 5.7843 (GT units; mean GT radius 4.4274)
Relative rotation error [deg]: mean 9.251, median 0.037
Relative translation angle [deg]: mean 4.735, median 0.061
Pose AUC (registered pairs): @3=0.8734, @5=0.8845, @15=0.8941, @30=0.8965
Pose AUC (all GT pairs, unregistered = fail): @3=0.8734, @5=0.8845, @15=0.8941, @30=0.8965
Saved cameras (38/38 registered, 4 intrinsics group(s)) to .../cameras_eth3d_courtyard_LOFTR.json
Run finished. Outputs in .../outputs/7293f604f72ff942785cbf37f719934a
```

- **Registered**: how many images got a camera pose. Unregistered images count as failures in the "all GT pairs" AUC.
- **ATE**: distance between estimated and true camera centres, in ground-truth units; divide by the mean radius to compare scenes.
- **Pose AUC @ X°**: area under the curve of the fraction of image pairs whose relative rotation and translation errors are both below the threshold, normalized to 0–1 (1 = every pair is perfect).

### Cameras file

`cameras_<sequence>_<detector>.json` holds one entry per image and one per camera group (the `.npz` has the same arrays):

```json
{
  "sequence": "eth3d_courtyard", "method": "LOFTR",
  "convention": "OpenCV; w2c: x_cam = R @ X + t",
  "num_images": 38, "num_registered": 38,
  "intrinsics": [{"name": "gt_camera_1", "width": 6205, "height": 4135, "num_images": 23,
                  "K_source": "dataset", "optimized": false, "K_initial": [[...]], "K": [[...]]}, ...],
  "cameras": [{"name": "dslr_images_undistorted/DSC_0286.JPG", "camera": "gt_camera_1",
               "registered": true, "K": [[...]], "R": [[...]], "t": [...], "c2w": [[...]], "center": [...]}, ...],
  "gt_eval": {"ate_rmse": 1.11, "ate_median": 0.32, "auc": {...}, "auc_all": {...},
              "registration_rate": 1.0, "ate_per_image": [...], ...},
  "seed": [5, 6], "num_pairs_matched": 703, "num_pairs_verified": 516,
  "final_ba": {"points": 189138, "observations": 550036, ...}
}
```

### Point cloud and COLMAP model

The `.ply` file is plain ASCII (`x y z red green blue` per vertex) and opens in MeshLab, CloudCompare or Open3D (`pip install open3d`):

```bash
python -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('outputs/<run_hash>/point_cloud_eth3d_courtyard_LOFTR.ply')])"
```

`colmap/` is a standard COLMAP text model (one `PINHOLE` camera per camera group), so it can be opened in the COLMAP GUI (*File → Import model*) or loaded with `pycolmap.Reconstruction("outputs/<run_hash>/colmap")`.

### Plots

The numbered plots follow the pipeline. The most useful ones:

**Verified matches** (drawn here from the final model: 200 of the 8,583 points that images DSC_0318 and DSC_0323 share). `03_raw_matches_*.png` and `06_epipolar_lines_*.png` show matches and epipolar lines for the `--debug-pair` and `--check-pair` images.

<p align="center"><img src="docs/images/eth3d_loftr_matches.jpg" width="850"></p>

**`05_F_inlier_count_matrix.png`**: verified matches for every image pair (log scale). Bright blocks are groups of overlapping images; dark rows are images that match nothing and will not register. `04_raw_match_count_matrix.png` is the same before RANSAC.

<p align="center"><img src="docs/images/eth3d_loftr_inlier_matrix.png" width="850"></p>

**`07_track_length_histogram.png`**: how many images see each 3D point. Long tracks constrain the reconstruction better; LoFTR produces many short tracks because its keypoints are re-detected for every pair.

<p align="center"><img src="docs/images/eth3d_loftr_track_lengths.png" width="500"></p>

**`14_reprojection_errors_after_BA.png`**: reprojection error per camera (left) and over all observations (right) after the final bundle adjustment. A median below about 1 px means the model fits the images; a camera that stands out (camera 12 here) is worth checking. `08_reprojection_errors_before_BA.png` is the same before the final BA.

<p align="center"><img src="docs/images/eth3d_loftr_reprojection_after_ba.png" width="850"></p>

All plots:

| File | Shows |
|---|---|
| `01_sample_image.png` | One input image |
| `02_keypoints_img*.png`, `03_raw_matches_*.png` | Keypoints and raw matches for the `--debug-pair` images |
| `04_raw_match_count_matrix.png`, `05_F_inlier_count_matrix.png` | Match counts per pair, before and after F-RANSAC |
| `06_epipolar_lines_*.png` | Epipolar lines for the `--check-pair` images |
| `07_track_length_histogram.png` | Track lengths |
| `08_reprojection_errors_before_BA.png`, `14_reprojection_errors_after_BA.png` | Reprojection errors before and after the final BA |
| `09_point_cloud_before_BA.html`, `12_point_cloud_after_BA.html` | Interactive 3D point cloud (Plotly; open in a browser) |
| `13_cameras_and_points_after_BA.html` | Interactive 3D view of the cameras and points |
| `10_pose_displacement_histogram.png`, `11_landmark_displacement_histogram.png` | How far the final BA moved the cameras and points |

`config_hashes.tsv` in the repository root maps each config file to its run hash. ETH3D images: [ETH3D benchmark](https://www.eth3d.net/) (Schöps et al., CVPR 2017).

## Configuration reference

### Feature detection quality

Set `feature_quality` in the YAML to `low`, `medium`, `high` or `precise`:

- `low` / `medium` / `high` take standard presets for the active detector from [`detectors/presets.py`](detectors/presets.py) (SIFT/ORB: `nfeatures` and thresholds; LoFTR: `scale_factor` and `confidence_threshold`; SuperPoint: `max_keypoints` and `keypoint_threshold`). Detector keys the preset doesn't set (e.g. `sift.matcher_type`) still come from the YAML.
- `precise` (the default if the key is missing) uses the detector's YAML section (`sift`, `orb`, `loftr`, `superpoint`) exactly as written.

The resolved settings are logged and included in the config hash, so each quality level gets its own cache/output folder.

### Running on the project datasets (ETH3D, PhotoTourism, Aachen, SQUID, C3VD, Mermaid)

Instead of reading a folder of images, the script can load a scene through the dataset loaders in [`sfm-learned-keypoints/src/loaders`](sfm-learned-keypoints/src/loaders). The scene is prepared from the raw data in `data/` the first time it is used; later runs reuse the prepared copy in `data_prepared/`.

Start from the example config, which runs ETH3D `courtyard`:

```bash
python sfm.py --config config/dataset_example.yaml
```

Ready-made configs run ORB with `feature_quality: low` on one scene of each dataset:

```bash
python sfm.py --config config/eth3d/eth3d_courtyard_orb_low.yaml
python sfm.py --config config/phototourism/phototourism_reichstag_orb_low.yaml
python sfm.py --config config/aachen/aachen_day_night_orb_low.yaml
python sfm.py --config config/squid/squid_satil_orb_low.yaml
python sfm.py --config config/c3vd/c3vd_desc_t4_a_orb_low.yaml
python sfm.py --config config/mermaid/mermaid_sirene_orb_med.yaml   # Mermaid has med configs only
```

Configs are grouped by dataset: `config/<dataset>/<dataset>_<scene>_<detector>_<quality>[_<variant>].yaml` (`aachen`, `afr` (buddha, tanit), `blendedmvs`, `c3vd`, `eth3d`, `mermaid`, `phototourism`, `squid`). `config/dataset_example.yaml` is the template. Relative paths inside a config (`output_dir`, `project_dir`) are relative to the project folder, wherever the config file is.

To use another scene, copy the example and edit its `dataset:` section:

```bash
cp config/dataset_example.yaml config/phototourism/phototourism_reichstag.yaml
# then set: name: phototourism, scene: reichstag
python sfm.py --config config/phototourism/phototourism_reichstag.yaml --backend numpy
```

```yaml
dataset:
  name: eth3d            # eth3d | phototourism | aachen | squid | c3vd | mermaid
  scene: courtyard
  condition: clean       # clean | sub50 | sweep_clean | dark_1..3 | blur_1..3 | noise_1..3 | lowres_1..3
  env: local             # local | colab | auto
  data_root: null        # raw datasets; null = <project>/data
  prepared_root: null    # prepared scenes; null = <project>/data_prepared
  prepare: true          # prepare the scene from raw data if it is not prepared yet
  prepare_args: {}       # passed to the dataset's prepare()
```

Example scenes and `prepare_args` for the data currently in `data/`:

| `name` | `scene` | Useful `prepare_args` |
|---|---|---|
| `eth3d` | `courtyard`, `delivery_area`, `electro`, … (13 scenes) | none |
| `phototourism` | `reichstag`, `brandenburg_gate` | `{n_images: 60}` |
| `aachen` | any new name, e.g. `day_night` | `{n_day: 40, n_night: 10, seed: 0}` |
| `squid` | `Satil` | `{variant: raw}` for the original (distorted) photos; prepared as `Satil_raw` |
| `c3vd` | `desc_t4_a` | `{max_images: 60}` |
| `mermaid` | `sirene` (one site; any name works) | `{max_images: 120, selection: cluster}`; see [Mermaid underwater dataset](#mermaid-underwater-dataset) |

Notes:
- `condition` picks a variant of the scene: a random subset (`sub20`, `sub50`, …) or a degraded copy (`dark_2`, `blur_1`, `noise_3`, `lowres_2`, `sweep_clean`). Missing variants are created on first use. A smaller subset is the quickest way to try a scene, e.g. `condition: sub20`.
- Intrinsics: with the default `camera:` settings, every ground-truth camera of the scene gets its own K (ETH3D courtyard has 4, PhotoTourism one per image), scaled to the image size of the condition. Mermaid's photos are undistorted when prepared and use the resulting pinhole K. SQUID and C3VD have no usable intrinsics here, so K is guessed from the image size and refined by bundle adjustment unless you give one. See [Cameras and intrinsics](#cameras-and-intrinsics); the log lists every camera group and where its K came from.
- Caches and outputs are named `<dataset>_<scene>[_<condition>]`, e.g. `point_cloud_eth3d_courtyard_SIFT.ply`.
- `*.yaml` is in `.gitignore`, so new configs are not tracked by git unless added with `git add -f`.

#### Mermaid underwater dataset

Loader: [`loader_mermaid.py`](sfm-learned-keypoints/src/loaders/loader_mermaid.py). Configs: [`config/mermaid/`](config/mermaid).

```bash
python sfm.py --config config/mermaid/mermaid_sirene_sift_med.yaml    # also _orb_, _superpoint_, _loftr_
```

- What: 1244 nadir photos of a ~150 m² site (the Mermaid statue at Lion-de-Mer, Saint-Raphaël, France) taken by divers at ~18.7 m depth with natural light. One GoPro Hero 3 Silver, 3840 × 2880 px JPG, unprocessed (still distorted). Sub-millimetre to 4 mm GSD. Dataset ID `SR202204_LDM-S`.
- Source: [seal.epita.fr/mermaid_dataset](https://seal.epita.fr/mermaid_dataset/), files on SEANOE at [doi.org/10.17882/97987](https://doi.org/10.17882/97987).
- Cite as: Avanthey Loïca, Beaudoin Laurent (2023). *Mermaid Underwater Dataset*. SEANOE. https://doi.org/10.17882/97987
- License: **CC BY-NC-ND 4.0** (non-commercial, no derivatives). Do not redistribute modified images, including the undistorted copies in `data_prepared/`.

Raw files in `data/mermaid/`. The loader accepts the SEANOE record names or the download ids:

```
data/mermaid/
    107179/SR202204_LDM-S_D01/                   images SR202204_LDM-S_D01_0000 … _1243.JPG (or the zip 107179.zip)
    107177.xml                                   reference pose per image (= SR202204_LDM-S_C01_camera_poses.xml)
    SR202204_LDM-S_calibration.yaml              camera calibration from the SEANOE record (written by hand)
    107176.stl                                   3D model of the GCP network, relative scale (not used)
```

What `prepare()` does:
1. Reads the poses. `<transform>` is Metashape's 4×4 camera-to-world matrix, converted to world-to-camera.
2. Selects photos. The default is `selection: cluster`: the 120 cameras nearest the site centre, about 3 × 3 m seen from 8–12 survey passes. Photos more than ~5 frames apart rarely match (0–20 inliers), so `even` (spread over the whole survey) only works with many images. The other options are `range` (one strip: `start`, `step`) and `all`.
3. Undistorts the selected photos with the calibration (OpenCV `k1 k2 p1 p2 k3 = K1 K2 P2 P1 K3`, principal point = image centre + Cx/Cy − 0.5) and crops to valid pixels (`alpha: 0`). `max_side` downsizes.
4. Stores the undistorted pinhole K as the scene's ground-truth camera, so `camera: intrinsics: dataset` uses it. `gt/` also gets the pose covariances, the calibration and `undistortion.json`.

The scene name is free (`sirene` by default), so a second selection can be prepared next to the first, e.g. `scene: sirene_all` with `prepare_args: {selection: all}`.

These conventions were checked on real matches. With the reference poses and calibration, SIFT matches between neighbouring photos have a median epipolar error of 0.53 px. Reading the transform as world-to-camera gives 132 px, skipping undistortion 1.8 px, and dropping the principal-point offset 0.94 px.

Ground truth:

| Item | What is given | How it is used |
|---|---|---|
| Camera poses | `<transform>` 4×4 camera-to-world, plus 3×3 `rotation_covariance` and `location_covariance`, for all 1244 images | GT poses. The frame and scale are arbitrary (the BA's own frame), so they are compared after Sim(3) alignment. The covariances are kept in `gt/pose_covariances.json` (median position σ ≈ 3 mm). |
| Intrinsics | F 2334.29, Cx −12.752, Cy −16.6962, K1 −0.222446, K2 0.310621, K3 −0.0835057, P1 −0.000995472, P2 −7.8498e-05 (auto-calibration, Metashape convention) | Used to undistort. The resulting pinhole K (fx ≈ 2360 after cropping) is the GT camera. |
| GCP network | 5 GCPs (26, 28, 29, 30, 33) over ~65 m², adjusted with GaMa: σ̂₀ 13.24 mm, mean position error 17.8 mm (max 20.0 mm) | Not used yet. The GCP targets are visible in the photos, so they could be triangulated to check the reconstruction independently. |
| 3D model | Only the GCP network STL | No dense 3D ground truth. |

Caveats when reporting results:
- The poses come from a multi-view bundle adjustment of these same photos, so they are a **reference reconstruction (pseudo ground truth)**, like PhotoTourism, and not an independent measurement like ETH3D. The GCPs fix at most the frame and scale, and the delivered poses are not even in the GCP frame. Differences below ~1–2 cm are not meaningful.
- The sources disagree. The blog says 1250 images, 3840 × 2800 px and ~15 GB; the readme PDF, the pose XML and the downloaded photos agree on 1244 images at 3840 × 2880 px (3.69 GB).
- The configs use exhaustive pairs (7140 for 120 images), so every detector is matched on the same pairs.

To prepare scenes or inspect what is available without running the pipeline:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "sfm-learned-keypoints/src")
import loaders
loaders.configure("local")
for name in loaders.LOADERS:
    print(loaders.status(loaders.get_loader(name)))
scene = loaders.load_scene("eth3d", "courtyard", condition="sub50")
print(len(scene.image_paths), "images,", scene.shared_K()[1])
EOF
```

The loader notebooks in `sfm-learned-keypoints/notebooks/loaders/` do the same interactively, locally or on Colab. After editing anything in `sfm-learned-keypoints/src/`, copy the changes into the notebooks with:

```bash
python sfm-learned-keypoints/tools/sync_notebooks.py           # update the notebooks
python sfm-learned-keypoints/tools/sync_notebooks.py --check   # only report stale notebooks
```

Optional config keys read by the script: `min_F_inliers`, `F_ransac_threshold`, `reprojection_error`, `min_pnp_points`, `min_triangulation_angle_deg`, `ba_max_iterations`, `ba_relative_error_tol`, `ba_absolute_error_tol`, `max_plot_points` (points shown in the HTML plots, default 200000; the PLY keeps all), and the `camera:`, `matching:` and `pose_recovery:` sections below. The legacy keys `K` (one 3×3 K for every image) and `optimize_K` still work: they mean `camera.cameras.default.K` and `camera.optimize`.

### Cameras and intrinsics

Every image belongs to a camera group, and each group has one K. The final bundle adjustment can refine one K per group. Every key is optional:

```yaml
camera:
  grouping: auto        # auto | single | per_image | by_folder | by_size | dataset
  intrinsics: auto      # auto | config | dataset | guess
  f_scale: 1.2          # guess: f = f_scale * max(width, height), principal point at the image centre
  optimize: auto        # true | false | auto (= true when any K is a guess)
  refine_in_global_ba: false   # also refine K in the global BAs during registration (default: final BA only)
  prior_sigmas: null    # [fx, fy, skew, cx, cy] px; default 25% of f for a guess, 2% for a given K
  cameras:
    default:            # K for every group without its own entry
      K: [[1661.17, 0, 540], [0, 1661.17, 960], [0, 0, 1]]
    cam1:               # a second camera: images matching these patterns
      images: ["cam1/*", "IMG_2*.jpg"]   # fnmatch on image names (or image indices)
      fx: 1200.0        # instead of K: fx [fy] cx cy [skew]
      cx: 960.0
      cy: 540.0
      size: [1920, 1080]   # the resolution this K is for; it is scaled to the actual images
```

- `grouping` decides which images share a K (images claimed by a `cameras.<name>.images` pattern always form their own group). `auto` uses the dataset's ground-truth cameras when there are any, else one camera per sub-folder when the images sit in several folders (set `images.recursive: true` for a `cam0/`, `cam1/` layout), else a single camera. Groups are always split by image size.
- `intrinsics` picks where K comes from: `config` (the `cameras` entries), `dataset` (ground truth), `guess` (`f_scale` × longer side), or `auto` (config, then dataset, then guess, per group). Give a K and set `optimize: false` to keep it fixed. Use `intrinsics: guess` and `optimize: true` to start from 1.2 × image size and let BA estimate it.
- An entry whose name equals a group's label also sets that group's K without `images`: a folder name with `by_folder`, or `gt_camera_<id>` with `dataset`.

### Matching many images

Matching every pair does not scale (N²/2 pairs). Only selected pairs are matched. Features are detected once per image, and matches stream into an HDF5 cache (`cache/<hash>/matches_<detector>_<sequence>.h5`) that an interrupted run resumes from:

```yaml
matching:
  strategy: auto            # auto | exhaustive | sequential | retrieval | pairs_file, or a list, e.g. [retrieval, sequential]
  exhaustive_max_images: 100   # auto: exhaustive up to this many images, else retrieval (+ sequential for videos)
  num_neighbors: 20         # retrieval: most similar images matched to every image
  sequential_window: 10     # sequential: match each image with the next N
  retrieval_model: facebook/dinov2-small   # global descriptors (downloaded once), or "thumbnail" (no download)
  pairs_file: null          # one "name_a name_b" per line
  verify_batch: 512         # pairs per F-RANSAC batch
```

For large scenes, also use `pose_recovery.global_ba_growth: 1.2` instead of `global_ba_every`. It runs a global BA each time the model has grown by 20%, which is far fewer BAs than one every N cameras.

The match cache depends only on the detector, images, pair selection and F-RANSAC settings. Changing K, camera grouping, pose recovery or BA settings reuses it.
