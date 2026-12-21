import torch
import torch.nn as nn


# --- GAN #1: DCGAN (32x32 compact / 64x64 matching Juliano's notebook) ---

class DCGANGenerator(nn.Module):
    def __init__(self, latent_dim: int = 64, channels: int = 3, base: int = 32, image_size: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        layers = [
            nn.ConvTranspose2d(latent_dim, base * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(base * 4), nn.ReLU(True),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base), nn.ReLU(True),
        ]
        if image_size == 64:
            layers.extend([
                nn.ConvTranspose2d(base, base // 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base // 2), nn.ReLU(True),
                nn.ConvTranspose2d(base // 2, channels, 4, 2, 1, bias=False),
            ])
        else:
            layers.append(nn.ConvTranspose2d(base, channels, 4, 2, 1, bias=False))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.view(z.size(0), self.latent_dim, 1, 1))


class DCGANDiscriminator(nn.Module):
    def __init__(self, channels: int = 3, base: int = 32, image_size: int = 32):
        super().__init__()
        layers = [
            nn.Conv2d(channels, base, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4), nn.LeakyReLU(0.2, True),
        ]
        if image_size == 64:
            layers.extend([
                nn.Conv2d(base * 4, base * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base * 8), nn.LeakyReLU(0.2, True),
                nn.Conv2d(base * 8, 1, 4, 1, 0, bias=False),
            ])
        else:
            layers.append(nn.Conv2d(base * 4, 1, 4, 1, 0, bias=False))
        self.features = nn.Sequential(*layers[:-1])
        self.head = layers[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.features(x))).view(-1)


# --- GAN #2: Conditional GAN (cGAN, matching Juliano's 18-class setup) ---

class CGANGenerator(nn.Module):
    def __init__(self, latent_dim: int = 64, num_classes: int = 6, channels: int = 3, base: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim * 2, base * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(base * 4), nn.ReLU(True),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base), nn.ReLU(True),
            nn.ConvTranspose2d(base, channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z, self.label_emb(labels)], dim=1)
        return self.net(inp.view(z.size(0), self.latent_dim * 2, 1, 1))


class CGANDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 6, channels: int = 3, base: int = 32, image_size: int = 32):
        super().__init__()
        self.image_size = image_size
        self.label_emb = nn.Embedding(num_classes, image_size * image_size)
        self.net = nn.Sequential(
            nn.Conv2d(channels + 1, base, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        lmap = self.label_emb(labels).view(x.size(0), 1, self.image_size, self.image_size)
        return self.net(torch.cat([x, lmap], dim=1)).view(-1)


# --- GAN #3: Wasserstein GAN with Gradient Penalty (WGAN-GP) ---

class WGANGPGenerator(DCGANGenerator):
    """Generator using the same conv-transpose backbone under Wasserstein objective."""


class WGANGPCritic(nn.Module):
    """Unbounded critic using InstanceNorm (not BatchNorm) for valid gradient penalty."""

    def __init__(self, channels: int = 3, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.InstanceNorm2d(base * 2, affine=True), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.InstanceNorm2d(base * 4, affine=True), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 4, 1, 4, 1, 0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    # Enforce 1-Lipschitz continuity along straight lines between real and fake sprites.
    eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)
    interp = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    scores = critic(interp)
    grads = torch.autograd.grad(
        outputs=scores, inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True, retain_graph=True,
    )[0]
    norm = grads.flatten(1).norm(2, dim=1)
    return ((norm - 1.0) ** 2).mean()
