# Structure from Motion with Learned Keypoints and Detectors

Course project, Robotics, Northeastern University.
Nishad Milind Rajhans and Ajinkya Bhandare.

A controlled comparison of classical keypoint methods (SIFT, RootSIFT, ORB, AKAZE) and deep learning methods (SuperPoint, DISK, SuperGlue, LightGlue) inside one fixed Structure from Motion pipeline (hloc and COLMAP). Only the feature extraction and matching steps change between methods; verification, triangulation, and bundle adjustment stay identical.

## Repository layout

```
notebooks/
    loaders/                    one data loader notebook per dataset
        loader_eth3d.ipynb
        loader_phototourism.ipynb
        loader_aachen.ipynb
        loader_squid.ipynb
        loader_c3vd.ipynb
        (no Mermaid notebook yet: use src/loaders/loader_mermaid.py locally)
src/
    prepared_data.py            shared data format and environment settings (local / colab)
    loaders/                    the loader code used inside the loader notebooks
        __init__.py             makes the loaders importable as one package (local use)
        loader_scenes.py        load_scene(): one call that returns a scene for the pipeline
        loader_common.py
        loader_eth3d.py
        loader_phototourism.py
        loader_aachen.py
        loader_squid.py
        loader_c3vd.py
        loader_mermaid.py
tools/
    sync_notebooks.py           copies src/ into the notebooks' %%writefile cells
```

The notebooks are self-contained: each one writes the code it needs from `src/` to Colab's disk, so they can be run without cloning this repository. The files in `src/` are kept here so the code can be read and reviewed directly.

## Datasets

| Dataset | Role | Ground-truth poses |
|---|---|---|
| ETH3D | Core | Yes (laser scan) |
| PhotoTourism (IMC 2020) | Core | Yes (reference reconstruction) |
| Aachen Day-Night v1.1 | Illumination change | Day images only |
| SQUID | Underwater | No (completeness only) |
| C3VD | Medical | Yes |
| Mermaid (SEANOE) | Underwater | Yes, but a reference reconstruction (multi-view BA); photos are undistorted on prepare |

Raw data is stored in Google Drive under `sfm_project/datasets/<dataset>/`, as an extracted folder or the original archive. Each loader looks there first and downloads only when nothing is found (C3VD and Mermaid must be placed there manually; Mermaid goes in `mermaid/` together with `SR202204_LDM-S_calibration.yaml`, see the main README). Prepared scenes are saved to `sfm_project/datasets_prepared/`, where the main project notebook reads them. No data is stored in this repository.

## How to run

1. Open a loader notebook in Google Colab (a CPU runtime is enough) and run its parts in order to prepare one or more scenes.
2. Open the main project notebook, run its setup parts, and choose the prepared dataset, scene, and method to run experiments.

## Local or Colab

Every path comes from `prepared_data.configure()`. The environment is detected (Colab or not), or set with
`configure("local")` / `configure("colab")`, the `SFM_ENV` variable, or the `ENV` field in each notebook's first cell.

| | Colab | Local |
|---|---|---|
| Raw data | `/content/drive/MyDrive/sfm_project/datasets/` | `<project>/data/` |
| Prepared scenes | `/content/drive/MyDrive/sfm_project/datasets_prepared/` | `<project>/data_prepared/` |
| Archive extraction | `/content/tmp/` | `<project>/data/_tmp/` |

`<project>` is the folder that contains `sfm-learned-keypoints/`. Any path can be overridden with
`configure(data_root=..., prepared=..., tmp=...)` or the `SFM_DATA_ROOT`, `SFM_PREPARED`, `SFM_TMP` variables.
Raw folders are found under their usual names as well (`C3VD/`, `achen/Aachen-Day-Night/`,
`eth3d/multi_view_training_dslr_undistorted/`); `set_raw_dir(dataset, path)` points a dataset anywhere else.

## Using the loaders from the SfM pipeline

```python
import sys
sys.path.insert(0, "sfm-learned-keypoints/src")
import loaders

loaders.configure("local")
scene = loaders.load_scene("eth3d", "courtyard")        # prepares the scene first if needed
scene.image_paths      # image files, in order
scene.gt_poses         # {name: {"R", "t", "camera_id"}} world -> camera, or None
scene.K_per_image      # ground-truth intrinsics, scaled to the image on disk
K, source = scene.shared_K()                            # one K for the whole scene
```

`load_scene(dataset, scene, condition)` also creates the subset and degradation conditions on demand
(`sub50`, `sweep_clean`, `dark_1`, `blur_2`, `noise_3`, `lowres_1`, ...). Extra arguments go to the dataset's
`prepare()`, e.g. `n_images=60` for PhotoTourism, `variant="raw"` for SQUID or `max_images=120, selection="cluster"` for Mermaid.
`sfm.py` does this when its config has a `dataset:` section (see `config/dataset_example.yaml`).

After changing anything in `src/`, run `python tools/sync_notebooks.py` so the notebooks write the new code.
