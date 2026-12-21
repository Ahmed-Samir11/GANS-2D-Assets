## Summary

Implements the **+1 bonus mark** GUI for generating 2D game sprites across models, running optional UCB1 Agentic RL refinement, visualizing Discriminator Grad-CAM, and saving PNG assets.

### Added
- `app/__init__.py`
- `app/gui.py`: zero-extra-dependency Tkinter desktop GUI (`python -m app.gui`) plus optional Gradio web UI (`--gradio`), backed by headless `generate_asset(...)`.
- `tests/test_gui.py`: smoke test covering DCGAN, cGAN, WGAN-GP, VAE, and Agentic RL refinement mode.

### Tests
- `pytest tests/test_gui.py -v`: **1 passed in 2.18s**.

### Plan
- See `plans/bonus-gui.md`.
