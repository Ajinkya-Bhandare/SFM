"""Landmark colouring and per-image keypoint distance cache."""
from collections import defaultdict

import numpy as np


def assign_landmark_colors(landmarks, images):

    for landmark in landmarks:
        colors = []

        for img_id, observations in landmark.keypoints.items():
            image = images[img_id]
            h, w = image.shape[:2]

            # x, y = observations.tolist().pt
            x,y = observations
            x = int(round(x))
            y = int(round(y))

            if 0 <= x < w and 0 <= y < h:
                colors.append(image[y, x, :3])

        if colors:
            landmark.color = np.mean(colors, axis=0).astype(np.uint8)

    return landmarks


def keypoint_xy(kp):
    """(x, y) of a cv2.KeyPoint, whether stored bare or wrapped in an object array."""
    return kp


def distance_from_image_center(xy, image_shape):
    """Pixel distance of keypoint(s) (..., 2) from the image center."""
    h, w = image_shape[:2]
    center = np.array([w / 2.0, h / 2.0])
    return np.linalg.norm(np.asarray(xy, dtype=float) - center, axis=-1)


def distance_from_camera_center(X, R, t):
    """3D distance of world points (N, 3) from the camera center, with x_cam = R X + t.

    The camera center is C = -R^T t, so |X - C| = |R X + t|.
    """
    X = np.asarray(X, dtype=float).reshape(-1, 3)
    t = np.asarray(t, dtype=float).reshape(1, 3)
    return np.linalg.norm(X @ np.asarray(R, dtype=float).T + t, axis=1)


def build_keypoint_cache(landmarks, images, poses):
    """Per-image cache of every landmark keypoint.

    cache[img_id] = {
        "landmark_id": (N,) index into `landmarks` (same i as gtsam.symbol('l', i)),
        "xy":          (N, 2) keypoint pixel coordinates,
        "image_dist":  (N,) pixel distance from the image center,
        "camera_dist": (N,) 3D distance from the camera center (nan if not triangulated / no pose),
    }
    """
    ids, xys = defaultdict(list), defaultdict(list)
    for landmark_id, landmark in enumerate(landmarks):
        for img_id, kp in landmark.keypoints.items():
            ids[img_id].append(landmark_id)
            xys[img_id].append(keypoint_xy(kp))

    cache = {}
    for img_id in ids:
        landmark_id = np.array(ids[img_id])
        xy = np.array(xys[img_id], dtype=float)
        camera_dist = np.full(len(landmark_id), np.nan)
        if img_id in poses:
            R, t = poses[img_id]
            R, t = R.T, -R.T @ t
            has_pos = np.array([landmarks[i].position is not None for i in landmark_id])
            if has_pos.any():
                X = np.stack([landmarks[i].position for i in landmark_id[has_pos]])
                camera_dist[has_pos] = distance_from_camera_center(X, R, t)
        cache[img_id] = {
            "landmark_id": landmark_id,
            "xy": xy,
            "image_dist": distance_from_image_center(xy, images[img_id].shape),
            "camera_dist": camera_dist,
        }
    return cache
