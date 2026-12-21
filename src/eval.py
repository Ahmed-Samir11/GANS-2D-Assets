import time
import numpy as np
import scipy.linalg
import torch


def to_numpy_01(imgs: torch.Tensor | np.ndarray, is_tanh: bool = False) -> np.ndarray:
    """Convert (N, C, H, W) tensor/array to float32 numpy in [0, 1]."""
    arr = imgs.detach().cpu().numpy() if isinstance(imgs, torch.Tensor) else np.asarray(imgs)
    arr = arr.astype(np.float32)
    if is_tanh:
        arr = (arr + 1.0) * 0.5
    return np.clip(arr, 0.0, 1.0)


def pixel_diversity(imgs: np.ndarray, max_n: int = 64) -> float:
    """Mean pairwise L2 distance across samples (higher = less mode collapse)."""
    x = imgs[:max_n].reshape(min(len(imgs), max_n), -1)
    if len(x) < 2:
        return 0.0
    dists = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    idx = np.triu_indices(len(x), k=1)
    return float(dists[idx].mean())


def edge_sharpness(imgs: np.ndarray) -> float:
    """Mean finite-difference gradient magnitude (higher = crisper pixel-art edges)."""
    dx = np.abs(imgs[:, :, :, 1:] - imgs[:, :, :, :-1]).mean()
    dy = np.abs(imgs[:, :, 1:, :] - imgs[:, :, :-1, :]).mean()
    return float(0.5 * (dx + dy))


def background_cleanliness(imgs: np.ndarray, threshold: float = 0.85) -> float:
    """Fraction of 2px border pixels that are near-white (>= threshold)."""
    b = 2
    mask = np.zeros(imgs.shape[-2:], dtype=bool)
    mask[:b, :] = mask[-b:, :] = mask[:, :b] = mask[:, -b:] = True
    border = imgs[:, :, mask]
    gray = border.mean(axis=1) if border.ndim == 3 else border
    return float((gray >= threshold).mean())


def _compact_features(imgs: np.ndarray) -> np.ndarray:
    """Channel-pooled 4x4 spatial descriptor for dependency-free Frechet distance."""
    n, c, h, w = imgs.shape
    gh, gw = max(1, h // 4), max(1, w // 4)
    feats = []
    for img in imgs:
        blocks = [
            img[:, i * gh:(i + 1) * gh, j * gw:(j + 1) * gw].mean(axis=(1, 2))
            for i in range(4) for j in range(4)
        ]
        feats.append(np.concatenate(blocks))
    return np.asarray(feats, dtype=np.float64)


def feature_fid(real_imgs: np.ndarray, fake_imgs: np.ndarray) -> float:
    """Compact Frechet distance (0 = identical distribution). Use clean-fid for Inception FID."""
    f1 = _compact_features(real_imgs)
    f2 = _compact_features(fake_imgs)
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    eps = np.eye(f1.shape[1]) * 1e-6
    s1 = np.cov(f1, rowvar=False) + eps
    s2 = np.cov(f2, rowvar=False) + eps
    covmean = scipy.linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(max(0.0, diff @ diff + np.trace(s1 + s2 - 2.0 * covmean)))


def summarize_samples(real_01: np.ndarray, fake_01: np.ndarray, ms_per_sample: float) -> dict:
    return {
        "proxy_fid": round(feature_fid(real_01, fake_01), 4),
        "diversity": round(pixel_diversity(fake_01), 4),
        "sharpness": round(edge_sharpness(fake_01), 4),
        "bg_clean": round(background_cleanliness(fake_01), 4),
        "ms_per_sample": round(ms_per_sample, 3),
    }


def benchmark_ms_per_sample(fn, n_samples: int) -> tuple[object, float]:
    t0 = time.perf_counter()
    out = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms / max(1, n_samples)
