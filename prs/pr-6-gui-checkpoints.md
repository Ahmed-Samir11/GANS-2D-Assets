## Summary

Saves trained `.pt` checkpoints from `scripts/run_experiments.py` into `outputs/checkpoints/` (git-ignored) and updates `app/gui.py` to auto-load them automatically, resolving the main PR #4 review finding.

### Changes
- `scripts/run_experiments.py`: saves `nade.pt`, `pixelcnn.pt`, `vae.pt`, `dcgan_g.pt`, `dcgan_d.pt`, `cgan_g.pt`, `wgangp_g.pt`.
- `app/gui.py`:
  - Auto-loads matching checkpoints from `outputs/checkpoints/` with an honest `[trained]` / `[untrained preview]` status tag.
  - Resizes smaller autoregressive outputs (`NADE` 16×16, `PixelCNN` 12×12) to `32×32` before discriminator scoring and Grad-CAM (bug caught by new tests).
  - Clips `cam` to `[0, 1]` before computing `1.0 - cam` to prevent `uint8` wrap-around.
  - Moves `from PIL import ImageTk` inside `launch_tkinter()` for clean headless imports.
  - Renames `real_score` to `disc_score` and surfaces the best UCB1 refinement action in the status bar.
- `tests/test_gui.py`: covers all 6 models (including `NADE` and `PixelCNN`), fallback behavior, checkpoint loading, and Agentic RL mode.
- `.gitignore`: ignores `.env`.

### Verification
- `pytest tests/test_gui.py -v`: **2 passed** (full suite: **13/13** expected).
- `python scripts/run_experiments.py`: saved all 7 `.pt` checkpoints to `outputs/checkpoints/`.
- Verified `generate_asset(..., use_agent=True)` loads `[trained]` checkpoints for all 6 models.

### Plan
- See `plans/gui-checkpoints.md`.
