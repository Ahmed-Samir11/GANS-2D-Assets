## Summary

Implements the **+2 bonus mark** task: an Agentic AI / Reinforcement Learning (UCB1 bandit) sprite critic & refinement loop.

### Added
- `src/agent.py`: `compute_reward`, `SpriteRefinementAgent` (UCB1 over `clean_bg`, `sharpen`, `resample_seed`, `contrast_boost`), and `make_discriminator_scorer`.
- `tests/test_agent.py`: unit tests verifying reward bounds, monotonic best-reward tracking, and discriminator scorer integration.

### Tests
- `pytest tests/test_agent.py -v`: **2 passed in 1.27s**.

### Plan
- See `plans/bonus-agentic-rl.md`.
