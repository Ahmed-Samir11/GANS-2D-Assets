import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    """Causal 2D convolution masking future pixels in raster-scan order."""

    def __init__(self, mask_type: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert mask_type in ("A", "B")
        mask = torch.ones_like(self.weight)
        _, _, kh, kw = self.weight.shape
        cy, cx = kh // 2, kw // 2
        mask[:, :, cy, cx + (mask_type == "B"):] = 0
        mask[:, :, cy + 1:, :] = 0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x, self.weight * self.mask, self.bias,
            self.stride, self.padding, self.dilation, self.groups,
        )


class PixelCNN(nn.Module):
    """Compact autoregressive PixelCNN over quantized grayscale sprites."""

    def __init__(self, num_levels: int = 4, hidden: int = 32, n_layers: int = 4):
        super().__init__()
        self.num_levels = num_levels
        layers: list[nn.Module] = [
            MaskedConv2d("A", 1, hidden, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        ]
        for _ in range(n_layers - 2):
            layers.extend([
                MaskedConv2d("B", hidden, hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        layers.append(MaskedConv2d("B", hidden, num_levels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_int: torch.Tensor) -> torch.Tensor:
        """x_int: (B, H, W) integer pixel levels -> logits (B, K, H, W)."""
        x_norm = (x_int.float() / max(1, self.num_levels - 1)).unsqueeze(1)
        return self.net(x_norm)

    def nll(self, x_int: torch.Tensor) -> tuple[torch.Tensor, float]:
        logits = self.forward(x_int)
        ce = F.cross_entropy(logits, x_int, reduction="mean")  # nats/pixel
        bpd = float(ce.item() / math.log(2.0))
        return ce, bpd

    @torch.inference_mode()
    def sample(self, n: int, size: int = 16, device: torch.device | str = "cpu",
               temperature: float = 1.0) -> torch.Tensor:
        samples = torch.zeros(n, size, size, dtype=torch.long, device=device)
        for y in range(size):
            for x in range(size):
                logits = self.forward(samples)[:, :, y, x] / max(temperature, 1e-4)
                probs = F.softmax(logits, dim=-1)
                samples[:, y, x] = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return samples
