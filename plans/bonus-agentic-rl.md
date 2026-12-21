# Plan: Bonus Agentic AI / RL (`feat/bonus-agentic-rl`)

## Goal and Approach
Implement the **+2 bonus mark** requirement by combining a **UCB1 Reinforcement Learning bandit**
with an iterative **Sprite Critic & Refinement Agent**:
1. Generate a candidate sprite.
2. Score it with a multi-objective reward: discriminator realism + background cleanliness + edge sharpness.
3. Choose the next refinement action (`baseline`, `clean_bg`, `sharpen`, `resample_seed`, `threshold_bg`) using UCB1.
4. Keep the best sprite seen so far and record the full reward history for reporting.

## Files to Create
- `src/agent.py`
- `tests/test_agent.py`

## Test Strategy
`pytest tests/test_agent.py` checking reward bounds, guaranteed exploration of actions, monotonic best-reward tracking, and clean image refinement effects.
