"""Plotting helpers."""
import cv2
import gtsam
import numpy as np
import plotly.graph_objects as go
from matplotlib import pyplot as plt


def _finish_mpl(fig, save_path=None, show=True):
    """Save a matplotlib figure (if save_path) and show or close it."""
    if save_path is not None:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _finish_plotly(fig, save_path=None, show=True):
    """Save a plotly figure as interactive HTML (if save_path) and optionally show it."""
    if save_path is not None:
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return fig


def draw_keypoints_on_image(image: np.ndarray, keypoints: list[cv2.KeyPoint], color: tuple = (0, 255, 0)) -> np.ndarray:
    """Draw keypoints on the image."""
    return cv2.drawKeypoints(image, keypoints, None, color=color)


def plot_point_cloud(landmarks, title="GTSAM Point Cloud Colored from Image Observations", save_path=None, show=True):
    # Get point cloud from the optimized result
    point_cloud = []
    point_colors = []

    for i, landmark in enumerate(landmarks):
        idx = i
        landmark_key = gtsam.symbol('l', idx)
        point3d = landmark.position
        point_cloud.append(point3d)
        point_colors.append(landmark.color)
    point_cloud = np.array(point_cloud)
    
    point_colors = [
        "rgb({},{},{})".format(red, green, blue)
        for blue, green, red in point_colors
    ]
    cloud_figure = go.Figure(
        data=[
            go.Scatter3d(
                x=point_cloud[:, 0],
                y=point_cloud[:, 1],
                z=point_cloud[:, 2],
                mode="markers",
                marker=dict(size=2, color=point_colors, opacity=0.85),
                hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>",
            )
        ]
    )
    cloud_figure.update_layout(
        title=title,
        scene=dict(xaxis_title="X (world units)", yaxis_title="Y (world units)", zaxis_title="Z (world units)"),
        height=700,
    )
    return _finish_plotly(cloud_figure, save_path, show)


def plot_image_keypoints(images, keypoint_cache, img_id, color_by="camera_dist", cmap="turbo", s=6, ax=None):
    """Plot one image with its landmark keypoints colored by distance.

    color_by: "camera_dist" (3D distance from camera center) or "image_dist" (pixels from image center).
    """
    entry = keypoint_cache[img_id]
    dist = entry[color_by]
    valid = np.isfinite(dist)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cv2.cvtColor(images[img_id], cv2.COLOR_BGR2GRAY), cmap="gray")

    # if (~valid).any():   # untriangulated landmarks have no 3D distance
        # ax.scatter(*entry["xy"][~valid].T, c="lightgray", s=s, label="no 3D position")

    sc = ax.scatter(*entry["xy"][valid].T, c=dist[valid], cmap=cmap, s=s)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02,
                 label="Distance from camera center" if color_by == "camera_dist" else "Distance from image center [px]")
    ax.set_title(f"Image {img_id}: {valid.sum()} / {len(dist)} keypoints colored by {color_by}")
    ax.axis("off")
    plt.show()

def draw_matches(img1, keypoints1, img2, keypoints2, matches, showKeypoints=True,
                 title="Matches between Images", save_path=None, show=True):

    print(f"Number of matches: {len(matches)}")
    print(f"keypoints1 size: {len(keypoints1)}")
    print(f"keypoints2 size: {len(keypoints2)}")

    if showKeypoints:
        flags = cv2.DrawMatchesFlags_DEFAULT
    else:
        flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    img_matches = cv2.drawMatches(
        img1, 
        keypoints1, 
        img2, 
        keypoints2, 
        matches, 
        None, 
        flags=flags
    )

    fig = plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.title(f"{title} ({len(matches)} matches)")
    plt.xlabel("x (px) - left image | right image")
    plt.ylabel("y (px)")
    return _finish_mpl(fig, save_path, show)

def plot_matrix_and_histogram(matrix, title, scale_label, xlabel, ylabel, save_path=None, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # 1. Matrix heatmap
    im = axes[0].imshow(
        matrix,
        cmap="viridis",
        interpolation="nearest",
        aspect="auto"
    )

    axes[0].set_title(title)
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)

    cbar = fig.colorbar(im, ax=axes[0])
    cbar.set_label(scale_label, rotation=270, labelpad=15)

    # 2. Histogram of matrix values
    values = np.asarray(matrix).ravel()

    axes[1].hist(
        values,
        bins=30,
        color="steelblue",
        edgecolor="black",
        alpha=0.85
    )

    axes[1].set_title("Histogram of " + scale_label)
    axes[1].set_xlabel(scale_label)
    axes[1].set_ylabel("Frequency")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _finish_mpl(fig, save_path, show)

def draw_epipolar_lines(img1, img2, pts1, pts2, F, n=12, seed=1):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(pts1), min(n, len(pts1)), replace=False)
    lines2 = cv2.computeCorrespondEpilines(pts1[sel].reshape(-1, 1, 2), 1, F).reshape(-1, 3)  # in img2
    lines1 = cv2.computeCorrespondEpilines(pts2[sel].reshape(-1, 1, 2), 2, F).reshape(-1, 3)  # in img1
    out1, out2 = img1.copy(), img2.copy()
    for k, (l1, l2) in enumerate(zip(lines1, lines2)):
        color = tuple(int(c) for c in rng.integers(50, 255, 3))
        for img, l, p in ((out1, l1, pts1[sel[k]]), (out2, l2, pts2[sel[k]])):
            h, w = img.shape[:2]
            a, b, c = l
            x0, x1_ = 0, w
            y0, y1 = int(-c / b), int(-(c + a * w) / b)
            cv2.line(img, (x0, y0), (x1_, y1), color, 2)
            cv2.circle(img, tuple(int(v) for v in p), 8, color, -1)
    return out1, out2

def _camera_frustum_traces(poses, scale=0.1, color="red", cam_ids=None):
    """Build Scatter3d traces (frustum lines + center markers) for poses {cam: (R, t)}, x_cam = R X + t."""
    xs, ys, zs = [], [], []
    centers, labels = [], []
    for cam, (R, t) in poses.items():
        if cam_ids is not None and cam not in cam_ids:
            continue
        R = np.asarray(R, dtype=float).reshape(3, 3)
        t = np.asarray(t, dtype=float).reshape(3)
        C = -R.T @ t
        w, h, d = 0.5 * scale, 0.375 * scale, scale  # image-plane half extents at depth d
        corners_cam = np.array([[-w, -h, d], [w, -h, d], [w, h, d], [-w, h, d]])
        corners = (R.T @ (corners_cam - t).T).T  # camera -> world
        # apex->corner edges, then the rectangle outline
        order = [0, 1, 2, 3, 0]
        for c in corners:
            xs += [C[0], c[0], None]; ys += [C[1], c[1], None]; zs += [C[2], c[2], None]
        for a, b in zip(order[:-1], order[1:]):
            xs += [corners[a][0], corners[b][0], None]
            ys += [corners[a][1], corners[b][1], None]
            zs += [corners[a][2], corners[b][2], None]
        centers.append(C)
        labels.append(str(cam))
    centers = np.array(centers).reshape(-1, 3)
    return [
        go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=3),
                     name="camera frustums", hoverinfo="skip"),
        go.Scatter3d(x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="markers+text",
                     text=labels, textposition="top center", marker=dict(size=3, color=color),
                     name="camera centers",
                     hovertemplate="cam %{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>"),
    ]


def plot_cameras_and_points(landmarks, poses, frustum_scale=None, point_size=2, title="Cameras and Tiepoints",
                            save_path=None, show=True):
    """Plot tiepoints (colored like plot_point_cloud) with camera frustums.

    landmarks: list of Tiepoint with .position (3,) and .color (BGR).
    poses: dict {cam_idx: (R, t)} with x_cam = R @ X_world + t.
    frustum_scale: frustum depth in world units; default 5% of the scene extent.
    """
    title = f"{title} ({len(poses)} cameras, {len(landmarks)} tiepoints)"
    valid = [lm for lm in landmarks if lm.position is not None]
    pts = np.array([np.asarray(lm.position, dtype=float).reshape(3) for lm in valid])
    colors = ["rgb({},{},{})".format(r, g, b) for b, g, r in (lm.color for lm in valid)]
    if frustum_scale is None:
        centers = np.array([-np.asarray(R).reshape(3, 3).T @ np.asarray(t).reshape(3) for R, t in poses.values()])
        allp = np.vstack([pts, centers]) if len(pts) else centers
        frustum_scale = 0.05 * float(np.linalg.norm(np.percentile(allp, 95, axis=0) - np.percentile(allp, 5, axis=0)))
    fig = go.Figure(data=[
        go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                     marker=dict(size=point_size, color=colors, opacity=0.85), name="tiepoints",
                     hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>"),
        *_camera_frustum_traces(poses, scale=frustum_scale),
    ])
    fig.update_layout(title=title, scene=dict(xaxis_title="X (world units)", yaxis_title="Y (world units)",
                                              zaxis_title="Z (world units)", aspectmode="data"),
                      height=700)
    return _finish_plotly(fig, save_path, show)


def compute_reprojection_errors(landmarks, poses, K):
    """Return {cam_idx: np.ndarray of pixel errors} for every landmark observation.

    Uses landmark.position and landmark.keypoints[cam] = (x, y). Points behind the camera are skipped.
    K is one (3, 3) matrix or a {cam: (3, 3)} dict. One pass over the landmarks, then one
    vectorized projection per camera.
    """
    from geometry import _reprojection_errors
    X_by_cam, uv_by_cam = {}, {}
    for lm in landmarks:
        if lm.position is None:
            continue
        X = np.asarray(lm.position, dtype=float).reshape(3)
        for cam, uv in lm.keypoints.items():
            if cam in poses:
                X_by_cam.setdefault(cam, []).append(X)
                uv_by_cam.setdefault(cam, []).append(np.asarray(uv, dtype=float).reshape(2))
    per_cam = {}
    nan_error_count = 0
    for cam in sorted(X_by_cam):
        pose = poses[cam]
        Kc = K[cam] if isinstance(K, dict) else K
        err = _reprojection_errors(Kc, (np.asarray(pose[0], float), np.asarray(pose[1], float)),
                                   np.array(X_by_cam[cam]), np.array(uv_by_cam[cam]))
        per_cam[cam] = err[np.isfinite(err)]
        nan_error_count += np.sum(np.isnan(err))
    print(f"Number of NaN reprojection errors: {nan_error_count}")
    return per_cam


def plot_reprojection_errors(landmarks, poses, K, bins=50, clip_percentile=99.5, title=None, save_path=None, show=True):
    """Left: per-camera reprojection error (box plot + mean/RMS). Right: histogram of all errors."""
    per_cam = compute_reprojection_errors(landmarks, poses, K)
    cams = sorted(per_cam)
    all_err = np.concatenate([per_cam[c] for c in cams])
    mean = [per_cam[c].mean() for c in cams]
    rms = [np.sqrt((per_cam[c] ** 2).mean()) for c in cams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.5))
    ax1.boxplot([per_cam[c] for c in cams], showfliers=False)
    ax1.plot(range(1, len(cams) + 1), mean, "o-", label="mean")
    ax1.plot(range(1, len(cams) + 1), rms, "s--", label="RMS")
    step = max(1, len(cams) // 60)   # keep tick labels readable for hundreds of cameras
    ax1.set_xticks(range(1, len(cams) + 1, step))
    ax1.set_xticklabels(cams[::step], rotation=90)
    ax1.set_xlabel("camera"); ax1.set_ylabel("reprojection error (px)")
    ax1.set_title("Reprojection error per camera"); ax1.legend()

    hi = np.percentile(all_err, clip_percentile)
    ax2.hist(all_err[all_err <= hi], bins=bins, color="steelblue")
    ax2.axvline(all_err.mean(), color="r", ls="--", label=f"mean {all_err.mean():.2f}px")
    ax2.axvline(np.median(all_err), color="k", ls=":", label=f"median {np.median(all_err):.2f}px")
    ax2.set_xlabel("reprojection error (px)"); ax2.set_ylabel("count")
    ax2.set_title(f"All reprojection errors (N={len(all_err)}, clipped at p{clip_percentile})"); ax2.legend()
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    _finish_mpl(fig, save_path, show)
    return per_cam
