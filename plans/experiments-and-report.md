# Plan: Experiments and LaTeX Report (`feat/experiments-and-report`)

## Goal and Approach
Run a fast, deterministic local CPU benchmark covering all 6 non-diffusion models (plus the UCB1
Agentic RL refiner and XAI analyses), export real metrics to `outputs/metrics.json` and figures
to `report/figures_gans/`, and compile the formal **Phase 2 & 3 LaTeX Report** matching the style
of `report/report.tex`.

## Files to Create
- `scripts/run_experiments.py`
- `outputs/metrics.json` (generated)
- `report/figures_gans/*.png` (new benchmark, sample, RL, and XAI figures)
- `report/gans_project_report.tex` and compiled `report/gans_project_report.pdf`
- `README.md`

## Honesty & Reproducibility
Clearly distinguish Juliano & George's executed **Tesla T4 Colab runs** on `Chan-Y/pixelart-98k`
from the **local CPU synthetic-sprite benchmark** used to verify all 6 compact architectures,
metrics, and bonus pipelines.
