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
src/
    prepared_data.py            shared data format, read by every notebook
    loaders/                    the loader code used inside the loader notebooks
        loader_common.py
        loader_eth3d.py
        loader_phototourism.py
        loader_aachen.py
        loader_squid.py
        loader_c3vd.py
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

Raw data is stored in Google Drive under `sfm_project/datasets/<dataset>/`, as an extracted folder or the original archive. Each loader looks there first and downloads only when nothing is found (C3VD must be placed there manually). Prepared scenes are saved to `sfm_project/datasets_prepared/`, where the main project notebook reads them. No data is stored in this repository.

## How to run

1. Open a loader notebook in Google Colab (a CPU runtime is enough) and run its parts in order to prepare one or more scenes.
2. Open the main project notebook, run its setup parts, and choose the prepared dataset, scene, and method to run experiments.
