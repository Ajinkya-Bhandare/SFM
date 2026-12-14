"""Backend-agnostic (NumPy / JAX) fundamental-matrix estimation.

Everything is written against an array module `xp` (numpy or jax.numpy) and
batched over RANSAC hypotheses, so a chunk of hypotheses is solved with one
batched SVD instead of a Python loop. Public functions take/return NumPy arrays
regardless of backend.

    set_backend("numpy")  # or "jax"
    F, mask = estimate_F_ransac(pts1, pts2, thresh=3.0)
"""
from functools import lru_cache

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)  # 8-point needs float64
    HAS_JAX = True
except ImportError:  # pragma: no cover
    HAS_JAX = False

BACKEND = "numpy"


def set_backend(name):
    global BACKEND
    if name not in ("numpy", "jax"):
        raise ValueError(f"Unknown backend {name!r}")
    if name == "jax" and not HAS_JAX:
        raise ImportError("jax is not installed")
    BACKEND = name


def _xp(backend=None):
    return jnp if (backend or BACKEND) == "jax" else np


# --------------------------------------------------------------------------- #
# Core batched kernels (pure functions of xp)
# --------------------------------------------------------------------------- #
def _normalize_batch(xp, p):
    """Hartley normalization. p: (H, k, 2) -> (H, k, 3) normalized homogeneous, (H, 3, 3) T."""
    c = p.mean(axis=-2, keepdims=True)
    d = xp.linalg.norm(p - c, axis=-1).mean(axis=-1)
    s = np.sqrt(2) / xp.maximum(d, 1e-9)  # guard against coincident samples
    z, o = xp.zeros_like(s), xp.ones_like(s)
    T = xp.stack([
        xp.stack([s, z, -s * c[..., 0, 0]], -1),
        xp.stack([z, s, -s * c[..., 0, 1]], -1),
        xp.stack([z, z, o], -1),
    ], -2)
    ph = xp.concatenate([p, xp.ones_like(p[..., :1])], axis=-1)
    return xp.einsum("hij,hkj->hki", T, ph), T


def _eight_point_batch(xp, p1, p2):
    """Normalized 8-point on H independent sets. p1, p2: (H, k, 2), k>=8 -> F (H, 3, 3)."""
    n1, T1 = _normalize_batch(xp, p1)
    n2, T2 = _normalize_batch(xp, p2)
    H, k = n1.shape[:2]
    A = xp.einsum("hni,hnj->hnij", n2, n1).reshape(H, k, 9)
    # k == 8 needs the full Vt to get the null vector; for k > 8 the thin SVD is enough
    _, _, Vt = xp.linalg.svd(A, full_matrices=(k <= 8))
    F = Vt[:, -1].reshape(H, 3, 3)
    U, S, Vt = xp.linalg.svd(F)
    S = S * xp.asarray([1.0, 1.0, 0.0])  # enforce rank 2
    F = (U * S[:, None, :]) @ Vt
    F = xp.einsum("hji,hjk,hkl->hil", T2, F, T1)  # T2^T F T1
    return F / xp.linalg.norm(F, axis=(1, 2), keepdims=True)


def _sampson_batch(xp, F, pts1, pts2):
    """Squared Sampson distance. F: (H, 3, 3); pts: (n, 2) -> (H, n)."""
    x1 = xp.concatenate([pts1, xp.ones_like(pts1[:, :1])], axis=1)
    x2 = xp.concatenate([pts2, xp.ones_like(pts2[:, :1])], axis=1)
    Fx1 = xp.einsum("hij,nj->hni", F, x1)
    Ftx2 = xp.einsum("hji,nj->hni", F, x2)
    num = xp.einsum("ni,hni->hn", x2, Fx1) ** 2
    den = Fx1[..., 0] ** 2 + Fx1[..., 1] ** 2 + Ftx2[..., 0] ** 2 + Ftx2[..., 1] ** 2
    return num / xp.maximum(den, 1e-12)


def _score_chunk(xp, pts1, pts2, samples, thresh2, valid=None):
    """Fit F on every sample set and count inliers. samples: (H, 8) int -> (counts (H,), F (H,3,3)).
    valid: optional (n,) bool; padded points (False) are never counted."""
    F = _eight_point_batch(xp, pts1[samples], pts2[samples])
    d = _sampson_batch(xp, F, pts1, pts2)
    ok = xp.isfinite(F).all(axis=(1, 2))
    inl = d < thresh2
    if valid is not None:
        inl = inl & valid[None, :]
    counts = xp.where(ok, inl.sum(axis=1), 0)
    return counts, F


@lru_cache(maxsize=None)
def _jitted_score():
    return jax.jit(lambda p1, p2, s, t2, v: _score_chunk(jnp, p1, p2, s, t2, v))


def _bucket(n):
    """Padded length for jax: powers of two, so jit compiles once per bucket, not once per pair."""
    return max(64, 1 << (int(n) - 1).bit_length())


def _padded_device_arrays(pts1, pts2):
    """Pad on the host (NumPy) to the bucket size and move to the device once per pair.

    Any *eager* jax op on a new shape compiles a kernel (seconds on GPU), so nothing shaped by
    the match count may run in jax except the jitted, bucketed scorer.
    """
    n = len(pts1)
    m = _bucket(n)
    p1 = np.zeros((m, 2)); p1[:n] = pts1
    p2 = np.zeros((m, 2)); p2[:n] = pts2
    return jnp.asarray(p1), jnp.asarray(p2), jnp.asarray(np.arange(m) < n)


def _score(backend, pts1, pts2, samples, thresh2, valid=None):
    if backend == "jax":
        counts, F = _jitted_score()(pts1, pts2, jnp.asarray(samples), thresh2, valid)
    else:
        counts, F = _score_chunk(np, pts1, pts2, samples, thresh2)
    return np.asarray(counts), np.asarray(F)


# --------------------------------------------------------------------------- #
# Public API (NumPy in, NumPy out)
# --------------------------------------------------------------------------- #
def normalize_points(pts, backend=None):
    xp = _xp(backend)
    ph, T = _normalize_batch(xp, xp.asarray(pts, dtype=float)[None])
    return np.asarray(ph[0]), np.asarray(T[0])


def eight_point(pts1, pts2, backend=None):
    """Normalized 8-point algorithm, x2^T F x1 = 0, rank 2. Returns None if degenerate."""
    xp = _xp(backend)
    F = _eight_point_batch(xp, xp.asarray(pts1, dtype=float)[None], xp.asarray(pts2, dtype=float)[None])
    F = np.asarray(F[0])
    return F if np.all(np.isfinite(F)) else None


def sampson_distance(F, pts1, pts2, backend=None):
    xp = _xp(backend)
    d = _sampson_batch(xp, xp.asarray(F, dtype=float)[None], xp.asarray(pts1, dtype=float), xp.asarray(pts2, dtype=float))
    return np.asarray(d[0])


def estimate_F_ransac(pts1, pts2, thresh=1.0, confidence=0.999, max_iters=5000,
                      seed=0, chunk=500, backend=None):
    """Batched RANSAC around the 8-point algorithm. Returns (F, inlier_mask)."""
    backend = backend or BACKEND
    xp = _xp(backend)
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    n = len(pts1)
    if n < 8:
        return None, np.zeros(n, dtype=bool)

    rng = np.random.default_rng(seed)
    if backend == "jax":
        p1, p2, valid = _padded_device_arrays(pts1, pts2)
    else:
        p1, p2, valid = pts1, pts2, None
    thresh2 = float(thresh) ** 2
    best_count, best_F = 0, None
    done, iters = 0, max_iters
    while done < iters:
        h = min(chunk, max_iters - done) if backend == "numpy" else chunk  # fixed shape -> one jit compile
        # 8 distinct indices per hypothesis (row-wise random permutation prefix)
        samples = np.argpartition(rng.random((h, n)), 7, axis=1)[:, :8]
        counts, Fs = _score(backend, p1, p2, samples, thresh2, valid)
        done += h
        b = int(np.argmax(counts))
        if counts[b] > best_count:
            best_count, best_F = int(counts[b]), Fs[b]
            w = best_count / n
            iters = min(max_iters, int(np.log(1 - confidence) / np.log(1 - w ** 8 + 1e-12)) + 1)

    if best_count < 8:
        return None, np.zeros(n, dtype=bool)
    # One-off refit on the host: tiny work, and in jax every new shape would compile a kernel.
    best_mask = sampson_distance(best_F, pts1, pts2, "numpy") < thresh2
    if best_mask.sum() < 8:
        return None, best_mask
    F = eight_point(pts1[best_mask], pts2[best_mask], "numpy")  # refit on all inliers
    if F is None:
        return None, best_mask
    return F, sampson_distance(F, pts1, pts2, "numpy") < thresh2
