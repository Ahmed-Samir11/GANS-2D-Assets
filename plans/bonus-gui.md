# Plan: Bonus GUI (`feat/bonus-gui`)

## Goal and Approach
Implement the **+1 bonus mark** GUI for generating 2D game sprites, choosing among the generative
models, optionally running the **UCB1 Agentic RL refiner**, viewing the **Grad-CAM / metrics readout**,
and exporting the resulting sprite as PNG.

## Architectural Decision
Use Python's built-in `tkinter` + `PIL` as the default launcher so the GUI runs immediately on
Windows without extra pip installs, with a clean backend helper (`generate_asset`) reusable from
an optional `--gradio` flag.

## Files to Create
- `app/__init__.py`
- `app/gui.py`
- `tests/test_gui.py`

## Test Strategy
`pytest tests/test_gui.py` exercises the headless generation pipeline (`generate_asset`) for multiple
model choices and with Agentic RL refinement enabled.
