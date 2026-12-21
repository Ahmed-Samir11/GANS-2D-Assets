# Plan: Auto-Load Trained Checkpoints in GUI (`feat/gui-checkpoints`)

## Goal and Approach
Address the PR #4 review finding by saving trained `.pt` state dicts from `scripts/run_experiments.py`
into `outputs/checkpoints/` (git-ignored) and updating `app/gui.py` to auto-load them with an
honest `[trained]` vs `[untrained preview]` status indicator.

## Additional Fixes Included (from PR #4 Review)
- Clip `cam` to `[0, 1]` before computing `1.0 - cam` to prevent `uint8` wrap-around.
- Move `from PIL import ImageTk` inside `launch_tkinter()` so headless imports never require Tk.
- Rename `real_score` to `disc_score` and surface the best UCB1 refinement action in status output.
- Cover all 6 models (including `NADE` and `PixelCNN`) and checkpoint loading in `tests/test_gui.py`.

## Files to Modify
- `scripts/run_experiments.py`
- `app/gui.py`
- `tests/test_gui.py`
