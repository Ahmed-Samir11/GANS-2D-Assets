import torch
from src.data import make_loader, seed_everything, SPRITE_CLASSES
from src.models import (
    NADE, PixelCNN, ConvVAE,
    DCGANGenerator, DCGANDiscriminator,
    CGANGenerator, CGANDiscriminator,
    WGANGPGenerator, WGANGPCritic, gradient_penalty,
    build_prompt,
)


def test_dataset_modes_and_reproducibility():
    x1, y1, _ = next(iter(make_loader(n_samples=16, image_size=16, batch_size=8, seed=7, mode="rgb", shuffle=False)))
    x2, y2, _ = next(iter(make_loader(n_samples=16, image_size=16, batch_size=8, seed=7, mode="rgb", shuffle=False)))
    assert x1.shape == (8, 3, 16, 16)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)

    xb, _, _ = next(iter(make_loader(n_samples=8, image_size=16, batch_size=4, mode="binary", shuffle=False)))
    assert xb.shape == (4, 1, 16, 16)
    assert set(xb.unique().tolist()).issubset({0.0, 1.0})

    xq, _, _ = next(iter(make_loader(n_samples=8, image_size=16, batch_size=4, mode="quantized", quantize_levels=4, shuffle=False)))
    assert xq.shape == (4, 16, 16) and xq.dtype == torch.long
    assert xq.min() >= 0 and xq.max() < 4


def test_nade_likelihood_and_sample():
    seed_everything(0)
    x = (torch.rand(4, 16) > 0.5).float()
    model = NADE(input_dim=16, hidden_dim=12)
    loss, bpd = model.nll(x)
    assert torch.isfinite(loss) and bpd > 0
    s = model.sample(3)
    assert s.shape == (3, 16) and set(s.unique().tolist()).issubset({0.0, 1.0})


def test_pixelcnn_likelihood_and_sample():
    seed_everything(0)
    x = torch.randint(0, 4, (2, 8, 8))
    model = PixelCNN(num_levels=4, hidden=8, n_layers=3)
    loss, bpd = model.nll(x)
    assert torch.isfinite(loss) and bpd > 0
    s = model.sample(2, size=8)
    assert s.shape == (2, 8, 8) and s.min() >= 0 and s.max() < 4


def test_conv_vae_loss_and_sample():
    seed_everything(0)
    x = torch.rand(4, 3, 32, 32)
    model = ConvVAE(latent_dim=8)
    loss, stats = model.loss(x)
    assert torch.isfinite(loss) and stats["kl"] >= 0 and stats["recon_mse"] >= 0
    s = model.sample(3)
    assert s.shape == (3, 3, 32, 32) and 0.0 <= s.min() and s.max() <= 1.0


def test_three_gan_families():
    seed_everything(0)
    z = torch.randn(4, 16)
    labels = torch.tensor([0, 1, 2, 3])
    real = torch.rand(4, 3, 32, 32) * 2 - 1

    # DCGAN
    g1, d1 = DCGANGenerator(16, base=16), DCGANDiscriminator(base=16)
    f1 = g1(z)
    p1 = d1(f1)
    assert f1.shape == (4, 3, 32, 32) and p1.shape == (4,) and 0.0 <= p1.min() and p1.max() <= 1.0

    # cGAN
    g2, d2 = CGANGenerator(16, num_classes=len(SPRITE_CLASSES), base=16), CGANDiscriminator(len(SPRITE_CLASSES), base=16)
    f2 = g2(z, labels)
    p2 = d2(f2, labels)
    assert f2.shape == (4, 3, 32, 32) and p2.shape == (4,) and 0.0 <= p2.min() and p2.max() <= 1.0

    # WGAN-GP
    g3, c3 = WGANGPGenerator(16, base=16), WGANGPCritic(base=16)
    f3 = g3(z)
    gp = gradient_penalty(c3, real, f3.detach())
    assert f3.shape == (4, 3, 32, 32) and torch.isfinite(gp) and gp >= 0


def test_diffusion_prompt_builder():
    p = build_prompt("item", "sword", "steel blade")
    assert "pixelart" in p and "sword" in p and "steel blade" in p
