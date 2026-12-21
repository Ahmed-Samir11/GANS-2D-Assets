import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """Convolutional beta-VAE for 32x32 RGB 2D game sprites."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 32, beta: float = 1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU(True),  # 16x16
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),           # 8x8
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),          # 4x4
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 128 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32, in_channels, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # Reparameterization keeps sampling differentiable w.r.t. mu and logvar.
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(z.size(0), 128, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        recon, mu, logvar = self.forward(x)
        bce = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)
        mse = F.mse_loss(recon, x)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        total = bce + self.beta * kl
        n_dims = x[0].numel()
        bpd = float(total.item() / (n_dims * math.log(2.0)))
        return total, {"recon_bce": float(bce.item()), "recon_mse": float(mse.item()),
                       "kl": float(kl.item()), "bpd_ub": bpd}

    @torch.inference_mode()
    def sample(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decode(z)
