# SFM

Structure-from-Motion pipeline: feature matching → F/E estimation → feature tracks → incremental pose recovery → GTSAM bundle adjustment → coloured point cloud (`.ply`).

`v0.ipynb` is the interactive notebook; `sfm.py` is the same pipeline as a script, driven by a YAML config.

## Running the script

```bash
python sfm.py --config config/afr/buddha_loftr.yaml
```

With all options:

```bash
python sfm.py \
    --config config/afr/buddha_loftr.yaml \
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

## Outputs

Everything goes to `<output_dir>/<run_hash>/`. The run hash covers the whole config, so every distinct config gets its own folder, and `config.json` records the config and its match cache. `config_hashes.tsv` maps config files to run hashes (the note column gives the cache hash).

- `point_cloud_<sequence>_<detector>.ply`: point cloud after bundle adjustment (RGB)
- `cameras_<sequence>_<detector>.json` / `.npz`: for every image: camera group, whether it was registered, the refined `K` and `K_initial`, and the pose (`R`, `t` with `x_cam = R X + t`, `c2w`, centre). Also each group's initial and final K, and, when the scene has ground truth, a Sim(3)-aligned pose evaluation (ATE, relative rotation/translation errors, AUC) and the focal-length error. Same layout as `dvlt.py`
- `colmap/`: COLMAP text model (`cameras.txt` with one PINHOLE camera per group, `images.txt` with 2D points, `points3D.txt` with tracks)
- `feature_tracks_<sequence>_<detector>.json`: feature tracks
- `sfm_<YYYYMMDD_HHMMSS>.log`: full log of the run. This includes output from the helper modules and GTSAM's optimizer, plus the traceback if the run fails
- Numbered debug plots, in pipeline order:
  - `01_sample_image.png`, `02_keypoints_img*.png`, `03_raw_matches_*.png`
  - `04_raw_match_count_matrix.png`, `05_F_inlier_count_matrix.png`, `06_epipolar_lines_*.png`
  - `07_track_length_histogram.png`
  - `08_reprojection_errors_before_BA.png`, `09_point_cloud_before_BA.html`
  - `10_pose_displacement_histogram.png` (camera-centre displacement), `11_landmark_displacement_histogram.png`
  - `12_point_cloud_after_BA.html`, `13_cameras_and_points_after_BA.html`, `14_reprojection_errors_after_BA.png`

The 3D plots are saved as interactive Plotly `.html` files. Open them in a browser.
