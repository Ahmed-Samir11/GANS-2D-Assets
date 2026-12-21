import numpy as np
from src.agent import SpriteRefinementAgent, compute_reward, make_discriminator_scorer
from src.models import DCGANDiscriminator


def test_agent_improves_or_preserves_reward():
    rng = np.random.default_rng(0)

    def gen(seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        img = np.full((3, 16, 16), 0.78, dtype=np.float32)  # slightly dirty background
        img[:, 4:12, 4:12] = r.uniform(0.1, 0.6, size=(3, 8, 8)).astype(np.float32)
        return img

    agent = SpriteRefinementAgent()
    res = agent.run(gen, score_fn=lambda im: 0.7, steps=8, seed=42)
    assert res.best_image.shape == (3, 16, 16)
    assert res.best_reward >= res.history[0].reward
    assert len(res.history) == 9
    # Verify monotonic best_reward trace
    bests = [h.best_reward for h in res.history]
    assert all(bests[i] <= bests[i + 1] + 1e-8 for i in range(len(bests) - 1))


def test_compute_reward_and_disc_scorer():
    img = np.ones((3, 32, 32), dtype=np.float32)
    img[:, 8:24, 8:24] = 0.2
    r, bg, sh = compute_reward(img, 0.8)
    assert 0.0 <= r <= 1.0 and bg > 0.95 and sh > 0

    disc = DCGANDiscriminator(base=16)
    scorer = make_discriminator_scorer(disc)
    s = scorer(img)
    assert 0.0 <= s <= 1.0
