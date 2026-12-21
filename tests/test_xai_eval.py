import numpy as np
import torch
from src.eval import pixel_diversity, edge_sharpness, background_cleanliness, feature_fid
from src.models import DCGANGenerator, DCGANDiscriminator
from src.xai import (
    DiscriminatorGradCAM, latent_interpolation, project_features,
    prompt_attribution, compare_base_vs_lora, analyze_failures,
)


def test_eval_metrics_sanity():
    rng = np.random.default_rng(0)
    real = np.ones((20, 3, 16, 16), dtype=np.float32)
    real[:, :, 4:12, 4:12] = 0.2
    fake_close = np.clip(real + rng.normal(0, 0.02, real.shape).astype(np.float32), 0, 1)
    fake_far = rng.uniform(0, 1, real.shape).astype(np.float32)

    assert feature_fid(real, fake_close) < feature_fid(real, fake_far)
    assert pixel_diversity(fake_far) > pixel_diversity(real)
    assert edge_sharpness(real) > 0
    assert background_cleanliness(real) > 0.95


def test_gradcam_and_interpolation():
    g = DCGANGenerator(16, base=16)
    d = DCGANDiscriminator(base=16)
    z = torch.randn(1, 16)
    img = g(z).detach()
    cam_tool = DiscriminatorGradCAM(d, d.features[-2])
    cam, score = cam_tool(img)
    cam_tool.close()
    assert cam.shape == (32, 32) and 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-5
    assert np.isfinite(score)

    seq = latent_interpolation(g, torch.randn(16), torch.randn(16), steps=5)
    assert seq.shape == (5, 3, 32, 32)


def test_projection_attribution_diff_and_failures():
    feats = np.random.default_rng(1).normal(size=(24, 8))
    p2, t2 = project_features(feats)
    assert p2.shape == (24, 2) and t2.shape == (24, 2)

    impacts = prompt_attribution("pixelart red sword sprite", lambda s: 1.0 if "sword" in s else 0.2)
    assert impacts[0][0] == "sword" and abs(impacts[0][1] - 0.8) < 1e-6

    a = np.zeros((16, 16, 3), dtype=np.float32)
    b = np.ones((16, 16, 3), dtype=np.float32) * 0.5
    diff, mean_d = compare_base_vs_lora(a, b)
    assert diff.shape == (16, 16) and abs(mean_d - 0.5) < 1e-6

    imgs = np.stack([np.zeros((3, 16, 16), dtype=np.float32), np.ones((3, 16, 16), dtype=np.float32)])
    buckets = analyze_failures(imgs, np.array([0.1, 0.9]), sharp_thresh=0.01)
    assert 0 in buckets["messy_background"] and 0 in buckets["low_realism"]
