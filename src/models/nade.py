import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NADE(nn.Module):
    """Neural Autoregressive Distribution Estimator for binary flattened vectors."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.W = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.c = nn.Parameter(torch.zeros(hidden_dim))
        self.V = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(input_dim))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.V)
        # Strictly lower-triangular mask ensures dimension i only reads x_<i.
        self.register_buffer("mask", torch.tril(torch.ones(input_dim, input_dim), diagonal=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return exact Bernoulli logits of shape (B, D) in parallel."""
        # a[b, i, h] = c[h] + sum_{j < i} x[b, j] * W[h, j]
        x_flat = x.view(x.size(0), self.input_dim)
        x_prefix = torch.einsum("bj,ij->bij", x_flat, self.mask)
        a = torch.einsum("bij,hj->bih", x_prefix, self.W) + self.c.view(1, 1, -1)
        h = torch.sigmoid(a)
        logits = torch.einsum("bih,ih->bi", h, self.V) + self.b.unsqueeze(0)
        return logits

    def nll(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Exact negative log-likelihood in nats/sample and bits/dim."""
        x_flat = x.view(x.size(0), self.input_dim)
        logits = self.forward(x_flat)
        loss = F.binary_cross_entropy_with_logits(logits, x_flat, reduction="sum") / x_flat.size(0)
        bpd = float(loss.item() / (self.input_dim * math.log(2.0)))
        return loss, bpd

    @torch.inference_mode()
    def sample(self, n: int, device: torch.device | str = "cpu") -> torch.Tensor:
        samples = torch.zeros(n, self.input_dim, device=device)
        a = self.c.unsqueeze(0).expand(n, -1).clone()
        for i in range(self.input_dim):
            h = torch.sigmoid(a)
            prob = torch.sigmoid((h * self.V[i].unsqueeze(0)).sum(dim=1) + self.b[i])
            xi = torch.bernoulli(prob)
            samples[:, i] = xi
            a = a + xi.unsqueeze(1) * self.W[:, i].unsqueeze(0)
        return samples
