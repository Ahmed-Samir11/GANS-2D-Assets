import math
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import torch
from src.eval import background_cleanliness, edge_sharpness

ACTIONS = ("clean_bg", "sharpen", "resample_seed", "contrast_boost")


@dataclass
class AgentStep:
    step: int
    action: str
    reward: float
    best_reward: float
    realism: float
    bg_clean: float
    sharpness: float


@dataclass
class AgentResult:
    best_image: np.ndarray
    best_reward: float
    history: list[AgentStep] = field(default_factory=list)


def compute_reward(img_01: np.ndarray, realism: float) -> tuple[float, float, float]:
    """Weighted game-asset reward in [0, 1] combining realism, bg cleanliness, sharpness."""
    arr = img_01[None, ...] if img_01.ndim == 3 else img_01
    bg = background_cleanliness(arr)
    sharp = edge_sharpness(arr)
    sharp_norm = min(1.0, sharp / 0.12)
    reward = 0.45 * float(np.clip(realism, 0.0, 1.0)) + 0.35 * bg + 0.20 * sharp_norm
    return float(reward), float(bg), float(sharp)


def _apply_action(img_01: np.ndarray, action: str,
                  generate_fn: Callable[[int], np.ndarray], seed: int) -> np.ndarray:
    out = img_01.copy()
    if action == "resample_seed":
        return np.clip(generate_fn(seed), 0.0, 1.0)
    if action == "clean_bg":
        # Push near-white border-like pixels cleanly to pure white.
        gray = out.mean(axis=0, keepdims=True)
        mask = (gray > 0.72).repeat(out.shape[0], axis=0)
        out[mask] = 1.0
        return out
    if action == "sharpen":
        # Lightweight unsharp mask preserving pixel-art edges.
        padded = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="edge")
        blur = (
            padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1]
            + padded[:, 1:-1, :-2] + padded[:, 1:-1, 2:]
        ) * 0.25
        return np.clip(out + 0.6 * (out - blur), 0.0, 1.0)
    # contrast_boost
    return np.clip((out - 0.5) * 1.25 + 0.5, 0.0, 1.0)


class SpriteRefinementAgent:
    """UCB1 bandit agent that iteratively refines generated sprites against a critic."""

    def __init__(self, actions: tuple[str, ...] = ACTIONS, exploration: float = 0.35):
        self.actions = actions
        self.exploration = exploration

    def _select_action(self, counts: np.ndarray, values: np.ndarray, t: int) -> int:
        # Explore every arm once before applying the UCB1 bonus term.
        unvisited = np.where(counts == 0)[0]
        if len(unvisited) > 0:
            return int(unvisited[0])
        bonus = self.exploration * np.sqrt(math.log(t + 1.0) / counts)
        return int(np.argmax(values + bonus))

    def run(self, generate_fn: Callable[[int], np.ndarray],
            score_fn: Callable[[np.ndarray], float],
            steps: int = 10, seed: int = 0) -> AgentResult:
        counts = np.zeros(len(self.actions), dtype=np.float64)
        values = np.zeros(len(self.actions), dtype=np.float64)

        current = np.clip(generate_fn(seed), 0.0, 1.0)
        r0, bg0, sh0 = compute_reward(current, score_fn(current))
        best_img, best_reward = current.copy(), r0
        history = [AgentStep(0, "init", r0, best_reward, float(score_fn(current)), bg0, sh0)]

        for t in range(1, steps + 1):
            arm = self._select_action(counts, values, t)
            action = self.actions[arm]
            cand = _apply_action(best_img, action, generate_fn, seed + t)
            realism = float(score_fn(cand))
            reward, bg, sh = compute_reward(cand, realism)

            counts[arm] += 1.0
            values[arm] += (reward - values[arm]) / counts[arm]

            if reward >= best_reward:
                best_reward = reward
                best_img = cand.copy()
            history.append(AgentStep(t, action, reward, best_reward, realism, bg, sh))

        return AgentResult(best_image=best_img, best_reward=best_reward, history=history)


def make_discriminator_scorer(disc: torch.nn.Module, device: str = "cpu") -> Callable[[np.ndarray], float]:
    """Wrap a DCGAN discriminator as a [0, 1] realism reward function."""
    disc.eval()

    @torch.inference_mode()
    def _score(img_01: np.ndarray) -> float:
        x = torch.from_numpy((img_01 * 2.0 - 1.0).astype(np.float32)).unsqueeze(0).to(device)
        return float(disc(x).item())

    return _score
