## Summary

Implements shared offline-reproducible sprite data loading and all 7 required generative model families (4 new + 3 aligned with Juliano/George's Colab notebook).

### Added
- `src/data.py`: deterministic `SyntheticSpriteDataset` (`rgb`, `tanh`, `binary`, `quantized` modes) matching the game-asset domain.
- `src/models/nade.py`: **NADE** with exact parallel NLL/BPD and sequential ancestral sampling.
- `src/models/autoregressive.py`: **PixelCNN** with Type-A/B causal masked convolutions and exact NLL/BPD.
- `src/models/vae.py`: **ConvVAE / β-VAE** with reparameterization trick and BCE/MSE + KL losses.
- `src/models/gans.py`: **DCGAN**, **cGAN**, and **WGAN-GP** (with `InstanceNorm2d` critic + `gradient_penalty`).
- `src/models/diffusion.py`: Lazy wrapper and metrics metadata for George's **Stable Diffusion + LoRA** pipeline.

### Tests
- `pytest tests/test_models.py -v`: **6 passed in 1.66s**.

### Plan
- See `plans/core-models-and-data.md`.
