"""Deterministic CPU benchmark for all 6 compact models + XAI + Agentic RL.

Exports:
  outputs/metrics.json
  report/figures_gans/local_models_grid.png
  report/figures_gans/agentic_rl_curve.png
  report/figures_gans/xai_failure_attribution.png
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import make_loader, seed_everything, SPRITE_CLASSES
from src.models import (
    NADE, PixelCNN, ConvVAE,
    DCGANGenerator, DCGANDiscriminator,
    CGANGenerator, CGANDiscriminator,
    WGANGPGenerator, WGANGPCritic, gradient_penalty,
)
from src.eval import to_numpy_01, summarize_samples, benchmark_ms_per_sample
from src.xai import analyze_failures, prompt_attribution
from src.agent import SpriteRefinementAgent, make_discriminator_scorer

OUT_FIG = os.path.join("report", "figures_gans")
os.makedirs("outputs", exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)


def train_nade(epochs: int = 8) -> tuple[NADE, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=240, image_size=16, batch_size=32, mode="binary")
    model = NADE(input_dim=16 * 16, hidden_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    last_nll, last_bpd = 0.0, 0.0
    for _ in range(epochs):
        for xb, _, _ in loader:
            loss, bpd = model.nll(xb)
            opt.zero_grad(); loss.backward(); opt.step()
            last_nll, last_bpd = float(loss.item()), bpd
    model.eval()
    samples, ms = benchmark_ms_per_sample(lambda: model.sample(16).view(16, 1, 16, 16).numpy(), 16)
    real_01 = next(iter(loader))[0].numpy()
    rgb_real = np.repeat(real_01, 3, axis=1)
    rgb_fake = np.repeat(samples, 3, axis=1)
    stats = summarize_samples(rgb_real, rgb_fake, ms)
    stats.update({"nll_nats": round(last_nll, 2), "bpd": round(last_bpd, 4), "resolution": "16x16 bin"})
    return model, stats, rgb_fake


def train_pixelcnn(epochs: int = 6) -> tuple[PixelCNN, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=192, image_size=12, batch_size=32, mode="quantized", quantize_levels=4)
    model = PixelCNN(num_levels=4, hidden=24, n_layers=4)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    last_nll, last_bpd = 0.0, 0.0
    for _ in range(epochs):
        for xq, _, _ in loader:
            loss, bpd = model.nll(xq)
            opt.zero_grad(); loss.backward(); opt.step()
            last_nll, last_bpd = float(loss.item()), bpd
    model.eval()
    samples, ms = benchmark_ms_per_sample(lambda: model.sample(16, size=12).numpy() / 3.0, 16)
    real_01 = next(iter(loader))[0].numpy() / 3.0
    rgb_real = np.repeat(real_01[:, None], 3, axis=1)
    rgb_fake = np.repeat(samples[:, None], 3, axis=1)
    stats = summarize_samples(rgb_real, rgb_fake, ms)
    stats.update({"nll_nats_per_px": round(last_nll, 4), "bpd": round(last_bpd, 4), "resolution": "12x12 q4"})
    return model, stats, rgb_fake


def train_vae(epochs: int = 12) -> tuple[ConvVAE, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=240, image_size=32, batch_size=32, mode="rgb")
    model = ConvVAE(latent_dim=24, beta=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    last = {}
    for _ in range(epochs):
        for x, _, _ in loader:
            loss, last = model.loss(x)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    fake, ms = benchmark_ms_per_sample(lambda: model.sample(32).numpy(), 32)
    real_01 = next(iter(loader))[0].numpy()
    stats = summarize_samples(real_01, np.clip(fake, 0, 1), ms)
    stats.update({
        "recon_mse": round(last["recon_mse"], 4),
        "kl": round(last["kl"], 2),
        "bpd_ub": round(last["bpd_ub"], 4),
        "resolution": "32x32 RGB",
    })
    return model, stats, np.clip(fake, 0, 1)


def train_dcgan(epochs: int = 10) -> tuple[DCGANGenerator, DCGANDiscriminator, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=240, image_size=32, batch_size=32, mode="tanh")
    G = DCGANGenerator(latent_dim=64, base=24)
    D = DCGANDiscriminator(base=24)
    opt_g = torch.optim.Adam(G.parameters(), lr=4e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=4e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    d_loss, g_loss = 0.0, 0.0
    for _ in range(epochs):
        for real, _, _ in loader:
            b = real.size(0)
            z = torch.randn(b, 64)
            fake = G(z)
            loss_d = bce(D(real), torch.ones(b) * 0.9) + bce(D(fake.detach()), torch.zeros(b))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            loss_g = bce(D(fake), torch.ones(b))
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            d_loss, g_loss = float(loss_d.item()), float(loss_g.item())
    G.eval()
    fake, ms = benchmark_ms_per_sample(lambda: to_numpy_01(G(torch.randn(32, 64)), is_tanh=True), 32)
    real_01 = to_numpy_01(next(iter(loader))[0], is_tanh=True)
    stats = summarize_samples(real_01, fake, ms)
    stats.update({"d_loss": round(d_loss, 4), "g_loss": round(g_loss, 4), "resolution": "32x32 RGB"})
    return G, D, stats, fake


def train_cgan(epochs: int = 10) -> tuple[CGANGenerator, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=240, image_size=32, batch_size=32, mode="tanh")
    G = CGANGenerator(latent_dim=64, num_classes=len(SPRITE_CLASSES), base=24)
    D = CGANDiscriminator(num_classes=len(SPRITE_CLASSES), base=24)
    opt_g = torch.optim.Adam(G.parameters(), lr=4e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=4e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    d_loss, g_loss = 0.0, 0.0
    for _ in range(epochs):
        for real, y, _ in loader:
            b = real.size(0)
            z = torch.randn(b, 64)
            fake = G(z, y)
            loss_d = bce(D(real, y), torch.ones(b) * 0.9) + bce(D(fake.detach(), y), torch.zeros(b))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            loss_g = bce(D(fake, y), torch.ones(b))
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            d_loss, g_loss = float(loss_d.item()), float(loss_g.item())
    G.eval()
    ys = torch.arange(32) % len(SPRITE_CLASSES)
    fake, ms = benchmark_ms_per_sample(lambda: to_numpy_01(G(torch.randn(32, 64), ys), is_tanh=True), 32)
    real_01 = to_numpy_01(next(iter(loader))[0], is_tanh=True)
    stats = summarize_samples(real_01, fake, ms)
    stats.update({"d_loss": round(d_loss, 4), "g_loss": round(g_loss, 4), "resolution": "32x32 RGB"})
    return G, stats, fake


def train_wgangp(epochs: int = 10) -> tuple[WGANGPGenerator, dict, np.ndarray]:
    seed_everything(42)
    loader = make_loader(n_samples=240, image_size=32, batch_size=32, mode="tanh")
    G = WGANGPGenerator(latent_dim=64, base=24)
    C = WGANGPCritic(base=24)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(C.parameters(), lr=2e-4, betas=(0.0, 0.9))
    c_loss, g_loss = 0.0, 0.0
    for _ in range(epochs):
        for step, (real, _, _) in enumerate(loader):
            b = real.size(0)
            z = torch.randn(b, 64)
            fake = G(z)
            gp = gradient_penalty(C, real, fake.detach())
            loss_c = C(fake.detach()).mean() - C(real).mean() + 10.0 * gp
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            c_loss = float(loss_c.item())
            if step % 2 == 0:
                loss_g = -C(G(torch.randn(b, 64))).mean()
                opt_g.zero_grad(); loss_g.backward(); opt_g.step()
                g_loss = float(loss_g.item())
    G.eval()
    fake, ms = benchmark_ms_per_sample(lambda: to_numpy_01(G(torch.randn(32, 64)), is_tanh=True), 32)
    real_01 = to_numpy_01(next(iter(loader))[0], is_tanh=True)
    stats = summarize_samples(real_01, fake, ms)
    stats.update({"c_loss": round(c_loss, 4), "g_loss": round(g_loss, 4), "resolution": "32x32 RGB"})
    return G, stats, fake


def main():
    ckpt_dir = os.path.join("outputs", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print("Training 6 compact models on deterministic sprite benchmark...")
    nade_m, nade_s, nade_img = train_nade()
    print("  NADE:", nade_s)
    pcnn_m, pcnn_s, pcnn_img = train_pixelcnn()
    print("  PixelCNN:", pcnn_s)
    vae_m, vae_s, vae_img = train_vae()
    print("  ConvVAE:", vae_s)
    dcgan_g, dcgan_d, dcgan_s, dcgan_img = train_dcgan()
    print("  DCGAN:", dcgan_s)
    cgan_g, cgan_s, cgan_img = train_cgan()
    print("  cGAN:", cgan_s)
    wgan_g, wgan_s, wgan_img = train_wgangp()
    print("  WGAN-GP:", wgan_s)

    checkpoints = {
        "nade.pt": nade_m,
        "pixelcnn.pt": pcnn_m,
        "vae.pt": vae_m,
        "dcgan_g.pt": dcgan_g,
        "dcgan_d.pt": dcgan_d,
        "cgan_g.pt": cgan_g,
        "wgangp_g.pt": wgan_g,
    }
    for fname, model in checkpoints.items():
        torch.save(model.state_dict(), os.path.join(ckpt_dir, fname))
    print(f"Saved {len(checkpoints)} checkpoints to {ckpt_dir}")

    # Save 6x4 local sample grid
    rows = [
        ("NADE (16x16)", nade_img),
        ("PixelCNN (12x12)", pcnn_img),
        ("ConvVAE (32x32)", vae_img),
        ("DCGAN (32x32)", dcgan_img),
        ("cGAN (32x32)", cgan_img),
        ("WGAN-GP (32x32)", wgan_img),
    ]
    fig, axes = plt.subplots(len(rows), 6, figsize=(9, 8.5))
    for r, (name, imgs) in enumerate(rows):
        for c in range(6):
            axes[r, c].imshow(np.clip(imgs[c].transpose(1, 2, 0), 0, 1))
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, loc="left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "local_models_grid.png"), dpi=140)
    plt.close(fig)

    # Bonus Agentic RL trajectory using trained DCGAN G + D
    scorer = make_discriminator_scorer(dcgan_d)
    agent = SpriteRefinementAgent()
    def _gen(seed: int) -> np.ndarray:
        seed_everything(seed)
        return to_numpy_01(dcgan_g(torch.randn(1, 64))[0], is_tanh=True)
    res = agent.run(_gen, score_fn=scorer, steps=12, seed=7)
    steps = [h.step for h in res.history]
    rewards = [h.reward for h in res.history]
    bests = [h.best_reward for h in res.history]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    axes[0].plot(steps, rewards, "o-", label="step reward", alpha=0.8)
    axes[0].plot(steps, bests, "s--", label="best reward", linewidth=2)
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Reward [0, 1]")
    axes[0].set_title("UCB1 Agentic RL Reward Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].imshow(_gen(7).transpose(1, 2, 0)); axes[1].set_title(f"Initial (r={rewards[0]:.3f})"); axes[1].axis("off")
    axes[2].imshow(res.best_image.transpose(1, 2, 0)); axes[2].set_title(f"Refined Best (r={res.best_reward:.3f})"); axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "agentic_rl_curve.png"), dpi=140)
    plt.close(fig)

    # XAI: Failure analysis on DCGAN samples + Prompt Attribution
    scores = np.array([scorer(im) for im in dcgan_img])
    buckets = analyze_failures(dcgan_img, scores)
    bucket_counts = {k: len(v) for k, v in buckets.items()}

    prompt = "pixelart red potion sprite centered white background"
    # Transparent keyword-alignment surrogate illustrating leave-one-token-out attribution
    weights = {"pixelart": 0.22, "red": 0.14, "potion": 0.34, "sprite": 0.12, "centered": 0.08, "white": 0.06, "background": 0.04}
    impacts = prompt_attribution(prompt, lambda p: sum(w for tok, w in weights.items() if tok in p.split()))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].bar(list(bucket_counts.keys()), list(bucket_counts.values()), color=["#d9534f", "#f0ad4e", "#9467bd", "#5cb85c"])
    axes[0].set_title("DCGAN Failure Case Analysis (n=32)"); axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=15)
    toks, vals = zip(*impacts)
    axes[1].barh(list(toks)[::-1], list(vals)[::-1], color="#1f77b4")
    axes[1].set_title("Prompt Token Attribution (Leave-One-Out)")
    axes[1].set_xlabel("Score Drop When Removed")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "xai_failure_attribution.png"), dpi=140)
    plt.close(fig)

    report = {
        "benchmark_models": {
            "NADE": nade_s,
            "PixelCNN": pcnn_s,
            "ConvVAE": vae_s,
            "DCGAN": dcgan_s,
            "cGAN": cgan_s,
            "WGAN-GP": wgan_s,
        },
        "agentic_rl": {
            "initial_reward": round(rewards[0], 4),
            "best_reward": round(res.best_reward, 4),
            "gain": round(res.best_reward - rewards[0], 4),
            "steps": len(steps) - 1,
        },
        "failure_buckets": bucket_counts,
        "prompt_attribution": [(t, round(v, 3)) for t, v in impacts],
    }
    with open("outputs/metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved outputs/metrics.json and report figures.")


if __name__ == "__main__":
    main()
