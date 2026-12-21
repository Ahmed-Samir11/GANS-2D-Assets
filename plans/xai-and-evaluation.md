# Plan: XAI and Evaluation Suite (`feat/xai-and-evaluation`)

## Goal and Approach
Provide a unified, offline-reproducible evaluation module and the full **Explainable AI (XAI)** toolkit
(exceeding Phase 3's 5-technique requirement by pairing our new modules with George's Cross-Attention Maps).

### Evaluation Metrics (`src/eval.py`)
- Sample diversity (mean pairwise L2 distance — detects mode collapse)
- Sprite edge sharpness (finite-difference gradient magnitude)
- Background cleanliness (white border fraction — aligns with Phase 1 game-ready objective)
- Fréchet distance proxy (`feature_fid`) using SciPy matrix square root on normalized image descriptors
- Inference latency (`ms/sprite`)

### XAI Techniques (`src/xai.py`)
1. Discriminator Grad-CAM
2. Latent-space linear interpolation
3. PCA + t-SNE latent/feature projection
4. Prompt Attribution / leave-one-token-out ablation
5. Failure Case Analysis (categorizing blur, messy background, low realism)
6. Before vs. After LoRA pixel-difference map
7. Cross-Attention Maps (implemented in `GANs_project_organized_(2).ipynb`, cell 69)

## Test Strategy
`pytest tests/test_xai_eval.py` covering shapes, numerical bounds, monotonicity (identical vs distinct distributions for FID/diversity), Grad-CAM normalization, token ablation ranking, and failure clustering.
