from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class DiscriminatorGradCAM:
    """Grad-CAM highlighting sprite regions driving a discriminator/critic score."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.acts = None
        self.grads = None
        self._h1 = target_layer.register_forward_hook(self._save_act)

    def _save_act(self, _m, _inp, out):
        # Tensor-level grad hook avoids PyTorch's inplace LeakyReLU conflict.
        self.acts = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad

    def __call__(self, img: torch.Tensor) -> tuple[np.ndarray, float]:
        self.model.zero_grad()
        x = img.clone().detach().requires_grad_(True)
        score = self.model(x).sum()
        score.backward()
        # Global-average-pool gradients over spatial dims to weight each channel.
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        hi = cam_np.max()
        if hi > 1e-8:
            cam_np = cam_np / hi
        return cam_np, float(score.item())

    def close(self) -> None:
        self._h1.remove()


@torch.inference_mode()
def latent_interpolation(gen: nn.Module, z1: torch.Tensor, z2: torch.Tensor,
                         steps: int = 8) -> torch.Tensor:
    alphas = torch.linspace(0.0, 1.0, steps, device=z1.device)
    zs = torch.stack([(1.0 - a) * z1 + a * z2 for a in alphas], dim=0)
    return gen(zs)


def project_features(features: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D PCA and t-SNE projections for style/mode-collapse inspection."""
    pca_2d = PCA(n_components=2, random_state=seed).fit_transform(features)
    perplexity = min(30, max(2, len(features) // 4))
    tsne_2d = TSNE(n_components=2, perplexity=perplexity, random_state=seed).fit_transform(features)
    return pca_2d, tsne_2d


def prompt_attribution(prompt: str, score_fn: Callable[[str], float]) -> list[tuple[str, float]]:
    """Leave-one-token-out ablation returning (token, score_drop) sorted by importance."""
    base = score_fn(prompt)
    tokens = [t for t in prompt.replace(",", " , ").split() if t != ","]
    impacts = []
    for i, tok in enumerate(tokens):
        ablated = " ".join(tokens[:i] + tokens[i + 1:])
        impacts.append((tok, float(base - score_fn(ablated))))
    impacts.sort(key=lambda item: abs(item[1]), reverse=True)
    return impacts


def compare_base_vs_lora(base_img: np.ndarray, lora_img: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-pixel absolute difference heatmap (H, W) and mean change in [0, 1]."""
    a = np.asarray(base_img, dtype=np.float32)
    b = np.asarray(lora_img, dtype=np.float32)
    if a.max() > 1.0 or b.max() > 1.0:
        a, b = a / 255.0, b / 255.0
    diff = np.abs(a - b).mean(axis=-1)
    return diff, float(diff.mean())


def analyze_failures(imgs_01: np.ndarray, realism_scores: np.ndarray,
                     bg_thresh: float = 0.70, sharp_thresh: float = 0.03,
                     real_thresh: float = 0.35) -> dict[str, list[int]]:
    """Categorize generated sprite failures into actionable buckets."""
    buckets = {
        "messy_background": [],
        "blurry_edges": [],
        "low_realism": [],
        "passed": [],
    }
    b = 2
    mask = np.zeros(imgs_01.shape[-2:], dtype=bool)
    mask[:b, :] = mask[-b:, :] = mask[:, :b] = mask[:, -b:] = True

    for i, (img, sc) in enumerate(zip(imgs_01, realism_scores)):
        bg_ok = img[:, mask].mean() >= bg_thresh
        dx = np.abs(img[:, :, 1:] - img[:, :, :-1]).mean()
        dy = np.abs(img[:, 1:, :] - img[:, :-1, :]).mean()
        sharp = 0.5 * (dx + dy)
        flagged = False
        if not bg_ok:
            buckets["messy_background"].append(i)
            flagged = True
        if sharp < sharp_thresh:
            buckets["blurry_edges"].append(i)
            flagged = True
        if sc < real_thresh:
            buckets["low_realism"].append(i)
            flagged = True
        if not flagged:
            buckets["passed"].append(i)
    return buckets
