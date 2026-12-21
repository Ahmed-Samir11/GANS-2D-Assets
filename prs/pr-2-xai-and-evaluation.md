## Summary

Adds the unified evaluation metrics module and the complete XAI toolkit (7 techniques total when paired with George's Cross-Attention Maps in the Colab notebook).

### Added
- `src/eval.py`: `feature_fid`, `pixel_diversity`, `edge_sharpness`, `background_cleanliness`, and latency benchmarking.
- `src/xai.py`: `DiscriminatorGradCAM` (using tensor-level gradient hooks to stay safe with inplace LeakyReLU), `latent_interpolation`, `project_features` (PCA/t-SNE), `prompt_attribution`, `compare_base_vs_lora`, and `analyze_failures`.
- `tests/test_xai_eval.py`: unit tests covering all metrics and XAI utilities.

### Tests
- `pytest tests/test_xai_eval.py -v`: **3 passed in 5.00s**.

### Plan
- See `plans/xai-and-evaluation.md`.
