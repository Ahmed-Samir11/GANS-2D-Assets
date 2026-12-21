# 2D Game Asset Creation — 7 Generative Models, XAI, Agentic RL & GUI

Team: **George Youssef (`20230107`)**, **Juliano Joseph (`20230108`)**, **Ahmed Samir (`20230541`)**, **Loay Medhat (`20230583`)**.

## Contents
- `GANs_project_organized_(2).ipynb` — Executed Tesla T4 Colab notebook on `Chan-Y/pixelart-98k` (**DCGAN 64×64**, **cGAN 64×64**, **Stable Diffusion + LoRA 512×512**, Grad-CAM, Latent Interpolation, PCA/t-SNE, Cross-Attention Maps, Base vs LoRA diff).
- `src/` — Minimal reproducible implementations of all 7 model families, unified evaluation metrics, XAI utilities, and the UCB1 Agentic RL refiner:
  - `src/data.py` — Deterministic offline sprite dataset loader
  - `src/models/nade.py` — **NADE** (exact NLL/BPD)
  - `src/models/autoregressive.py` — **PixelCNN** (causal masked convolutions, exact NLL/BPD)
  - `src/models/vae.py` — **ConvVAE / β-VAE**
  - `src/models/gans.py` — **DCGAN**, **cGAN**, **WGAN-GP**
  - `src/models/diffusion.py` — **Stable Diffusion + LoRA** reference wrapper
  - `src/eval.py` — `feature_fid`, `pixel_diversity`, `edge_sharpness`, `background_cleanliness`, latency
  - `src/xai.py` — Grad-CAM, Latent Interpolation, PCA/t-SNE, Prompt Attribution, Base vs LoRA diff, Failure Analysis
  - `src/agent.py` — **Bonus (+2 marks):** UCB1 Bandit Critic & Refinement Agent
- `app/gui.py` — **Bonus (+1 mark):** Tkinter desktop GUI (and optional `--gradio` mode)
- `scripts/run_experiments.py` — Reproducible CPU benchmark exporting `outputs/metrics.json` and figures
- `report/gans_project_report.tex` / `.pdf` — Formal Phase 2 & 3 LaTeX report
- `plans/` & `prs/` — Plans and PR bodies for the 5-PR workflow

## Quick Start
```bash
pytest -v
python scripts/run_experiments.py
python -m app.gui
```

## Opening the 5 PRs on GitHub
No GitHub remote is configured yet. After adding your remote:
```bash
git remote add origin https://github.com/<owner>/<repo>.git
git push origin main feat/core-models-and-data feat/xai-and-evaluation feat/bonus-agentic-rl feat/bonus-gui feat/experiments-and-report
```
Then open each PR via the GitHub REST API using the bodies in `prs/pr-*.md` (never self-merge).
