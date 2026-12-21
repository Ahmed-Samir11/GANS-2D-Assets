import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

SPRITE_CLASSES = [
    "sword", "shield", "potion", "heart", "tree", "mushroom",
]

NOTEBOOK_CLASSES = [
    "bird", "car", "castle", "cat", "character", "dog",
    "fish", "flower", "frog", "house", "lake", "mushroom",
    "planet", "potion", "rock", "shield", "sword", "tree",
]

PALETTE = {
    "sword":    ((190, 200, 215), (120, 80, 40)),
    "shield":   ((155, 110, 55),  (210, 185, 90)),
    "potion":   ((210, 45, 65),   (165, 220, 235)),
    "heart":    ((225, 45, 75),   (255, 150, 170)),
    "tree":     ((55, 155, 65),   (115, 75, 40)),
    "mushroom": ((210, 55, 50),   (235, 225, 195)),
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _draw_sprite_16(cls_name: str, rng: np.random.Generator) -> np.ndarray:
    """Draw a deterministic 16x16 RGB pixel-art sprite with light color jitter."""
    img = np.ones((16, 16, 3), dtype=np.float32)
    c1, c2 = PALETTE[cls_name]
    jitter = rng.integers(-18, 19, size=3)
    p1 = np.clip(np.array(c1) + jitter, 0, 255) / 255.0
    p2 = np.clip(np.array(c2) + jitter // 2, 0, 255) / 255.0
    dy = int(rng.integers(-1, 2))
    dx = int(rng.integers(-1, 2))

    def put(y, x, color):
        yy, xx = y + dy, x + dx
        if 0 <= yy < 16 and 0 <= xx < 16:
            img[yy, xx] = color

    if cls_name == "sword":
        for i in range(2, 11):
            put(i, 13 - i, p1)
            put(i, 12 - i, p1)
        for j in range(3, 8):
            put(10, j, p2)
        for i in range(11, 14):
            put(i, 14 - i, p2)
    elif cls_name == "shield":
        for y in range(3, 13):
            half = 4 if y < 8 else max(1, 4 - (y - 7))
            for x in range(8 - half, 8 + half):
                put(y, x, p2 if y in (3, 7) or x in (8 - half, 7 + half) else p1)
    elif cls_name == "potion":
        for x in range(6, 10):
            put(3, x, p2)
            put(4, x, p2)
        for y in range(5, 13):
            half = 2 if y == 5 else (4 if y < 12 else 3)
            for x in range(8 - half, 8 + half):
                put(y, x, p1 if y >= 8 else p2)
    elif cls_name == "heart":
        for y in range(4, 13):
            for x in range(3, 13):
                nx, ny = (x - 7.5) / 4.2, (7.5 - y) / 4.2
                if (nx * nx + ny * ny - 0.8) ** 3 - nx * nx * (ny ** 3) <= 0:
                    put(y, x, p2 if (x < 6 and y < 7) else p1)
    elif cls_name == "tree":
        for y in range(2, 10):
            half = 2 if y < 4 else (4 if y < 8 else 3)
            for x in range(8 - half, 8 + half):
                put(y, x, p1)
        for y in range(10, 14):
            for x in range(7, 9):
                put(y, x, p2)
    else:  # mushroom
        for y in range(3, 8):
            half = 3 if y == 3 else 5
            for x in range(8 - half, 8 + half):
                spot = (y in (4, 5) and x in (5, 9))
                put(y, x, p2 if spot else p1)
        for y in range(8, 13):
            for x in range(6, 10):
                put(y, x, p2)
    return img


def _upsample_nn(img: np.ndarray, size: int) -> np.ndarray:
    h, w, _ = img.shape
    ys = (np.arange(size) * h) // size
    xs = (np.arange(size) * w) // size
    return img[np.ix_(ys, xs)]


class SyntheticSpriteDataset(Dataset):
    """Offline reproducible 2D pixel-art dataset returning (tensor, label, caption)."""

    def __init__(self, n_samples: int = 360, image_size: int = 32, seed: int = 42,
                 mode: str = "rgb", quantize_levels: int = 4):
        self.image_size = image_size
        self.mode = mode
        self.quantize_levels = quantize_levels
        rng = np.random.default_rng(seed)

        self.images = []
        self.labels = []
        self.captions = []
        for i in range(n_samples):
            label = i % len(SPRITE_CLASSES)
            cls_name = SPRITE_CLASSES[label]
            raw = _draw_sprite_16(cls_name, rng)
            up = _upsample_nn(raw, image_size)
            self.images.append(up.transpose(2, 0, 1).astype(np.float32))
            self.labels.append(label)
            self.captions.append(f"pixel art {cls_name} sprite, 2D game asset, white background")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = torch.from_numpy(self.images[idx])
        if self.mode == "binary":
            gray = img.mean(dim=0, keepdim=True)
            img = (gray < 0.85).float()  # foreground sprite silhouette = 1
        elif self.mode == "quantized":
            gray = img.mean(dim=0)
            img = torch.clamp((gray * self.quantize_levels).long(), 0, self.quantize_levels - 1)
        elif self.mode == "tanh":
            img = img * 2.0 - 1.0
        return img, self.labels[idx], self.captions[idx]


def make_loader(n_samples: int = 360, image_size: int = 32, batch_size: int = 32,
                seed: int = 42, mode: str = "rgb", shuffle: bool = True,
                quantize_levels: int = 4) -> DataLoader:
    ds = SyntheticSpriteDataset(
        n_samples=n_samples, image_size=image_size, seed=seed,
        mode=mode, quantize_levels=quantize_levels,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
