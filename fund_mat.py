import numpy as np

# F estimation (numpy or jax backend) lives in fund_mat_xp; re-exported here so
# existing `from fund_mat import ...` imports keep working. Everything below is
# plain numpy: it is tiny per-pair work with in-place edits that jax doesn't allow.
from fund_mat_xp import (  # noqa: F401
    estimate_F_ransac,
    eight_point,
    normalize_points,
    sampson_distance,
    set_backend,
)


def essential_from_fundamental(F, K1, K2=None):
    """E = K2^T F K1, projected onto the essential manifold (singular values 1,1,0)."""
    K2 = K1 if K2 is None else K2
    E = K2.T @ F @ K1
    U, _, Vt = np.linalg.svd(E)
    E = U @ np.diag([1, 1, 0]) @ Vt
    return E / np.linalg.norm(E)


def decompose_essential(E):
    """Four candidate (R, t) pairs; t is a unit vector (scale is unobservable)."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U[:, -1] *= -1
    if np.linalg.det(Vt) < 0: Vt[-1, :] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    R1, R2 = U @ W @ Vt, U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def triangulate_linear(P1, P2, x1, x2):
    """DLT triangulation of N correspondences (normalized or pixel coords with matching P). Returns (N,3)."""
    A = np.stack([x1[:, 0, None] * P1[2] - P1[0],
                  x1[:, 1, None] * P1[2] - P1[1],
                  x2[:, 0, None] * P2[2] - P2[0],
                  x2[:, 1, None] * P2[2] - P2[1]], axis=1)   # (N,4,4)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1, :]
    return X[:, :3] / X[:, 3:4]


def recover_pose(E, pts1, pts2, K, K2=None):
    """Pick the (R, t) candidate with the most points in front of both cameras (cheirality).
    K is image 1's intrinsics; K2 is image 2's (defaults to K)."""
    K2 = K if K2 is None else K2
    n1 = (np.linalg.inv(K) @ np.hstack([pts1, np.ones((len(pts1), 1))]).T).T[:, :2]
    n2 = (np.linalg.inv(K2) @ np.hstack([pts2, np.ones((len(pts2), 1))]).T).T[:, :2]
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    best = (None, None, -1)
    for R, t in decompose_essential(E):
        P2 = np.hstack([R, t[:, None]])
        X = triangulate_linear(P1, P2, n1, n2)
        z1 = X[:, 2]
        z2 = (R @ X.T + t[:, None])[2]
        count = np.sum((z1 > 0) & (z2 > 0))
        if count > best[2]:
            best = (R, t, count)
    return best
