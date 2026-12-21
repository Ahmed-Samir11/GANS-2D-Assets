# Plan: Core Models and Data (`feat/core-models-and-data`)

## Goal and Approach
Provide a minimal, reproducible Python package covering all **7 required generative model types**
on a unified 2D game-sprite interface while preserving compatibility with Juliano and George's
executed notebook (`GANs_project_organized_(2).ipynb`).

1. **Autoregressive (PixelCNN)** — masked 2D convolutions over quantized pixel levels for exact NLL/BPD.
2. **NADE** — Neural Autoregressive Distribution Estimator on flattened binary sprites with exact log-likelihood.
3. **VAE** — convolutional β-VAE with reparameterization trick and BCE/MSE + KL loss.
4. **GAN #1 (DCGAN)** — matches Juliano's 64×64 architecture.
5. **GAN #2 (cGAN)** — matches Juliano's 18-class conditional 64×64 architecture.
6. **GAN #3 (WGAN-GP)** — Wasserstein critic + gradient penalty for improved stability.
7. **Diffusion Model (SD + LoRA)** — lazy wrapper matching George's prompt template and LoRA config.

## Files to Create
- `src/__init__.py`
- `src/data.py` — shared sprite preprocessing + offline synthetic pixel-art generator for reproducible CPU runs.
- `src/models/__init__.py`
- `src/models/nade.py`
- `src/models/autoregressive.py`
- `src/models/vae.py`
- `src/models/gans.py`
- `src/models/diffusion.py`
- `tests/test_models.py`

## Test Strategy
Run `pytest tests/test_models.py` checking output shapes, probability/loss finiteness, gradient penalty,
deterministic seeding, and sampling ranges for every model on CPU.

## Architectural Decisions
- Keep `diffusers`, `torchvision`, and `datasets` as optional lazy imports so the core package runs on minimal CPU installs.
- Use small concise comments only on non-obvious math (autoregressive masking, gradient penalty, reparameterization).
