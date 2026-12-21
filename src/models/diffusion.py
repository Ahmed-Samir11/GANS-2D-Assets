"""Reference wrapper for George's Stable Diffusion + LoRA pipeline (Colab T4)."""

from dataclasses import dataclass

TRIGGER = "pixelart"
NEGATIVE = "blurry, photo, realistic, 3d render, messy background, cropped, watermark, text"
MODEL_ID = "runwayml/stable-diffusion-v1-5"


@dataclass
class SDLoRAConfig:
    model_id: str = MODEL_ID
    lora_dir: str = "outputs/sd_lora"
    resolution: int = 512
    trainable_params: int = 1_594_368
    epochs: int = 3
    train_losses: tuple[float, ...] = (0.0091, 0.0069, 0.0038)
    val_losses: tuple[float, ...] = (0.0095, 0.0071, 0.0093)
    mean_base_vs_lora_diff: float = 0.324


def build_prompt(kind: str, subject: str, details: str = "") -> str:
    prompt = f"{TRIGGER}, {kind} sprite, {subject}"
    if details:
        prompt += f", {details}"
    return prompt + ", 2D game asset, centered, plain white background"


def load_sd_lora_pipeline(lora_dir: str = "outputs/sd_lora", device: str = "cuda"):
    """Lazy loader requiring diffusers/peft/torch+cuda; matches George's notebook."""
    import torch
    from diffusers import StableDiffusionPipeline

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype, safety_checker=None)
    pipe.load_lora_weights(lora_dir)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)
