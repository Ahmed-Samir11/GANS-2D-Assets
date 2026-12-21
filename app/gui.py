"""Minimal GUI for 2D game sprite generation, XAI Grad-CAM, and Agentic RL refinement.

Run:
    python -m app.gui           # Built-in Tkinter desktop GUI (no extra deps)
    python -m app.gui --gradio  # Optional web UI if gradio is installed
"""

import argparse
import numpy as np
import torch
from PIL import Image, ImageTk

from src.agent import SpriteRefinementAgent, compute_reward, make_discriminator_scorer
from src.data import SPRITE_CLASSES, seed_everything
from src.models import (
    NADE, PixelCNN, ConvVAE,
    DCGANGenerator, DCGANDiscriminator,
    CGANGenerator, WGANGPGenerator,
)
from src.xai import DiscriminatorGradCAM

MODEL_NAMES = ("DCGAN", "cGAN", "WGAN-GP", "VAE", "NADE", "PixelCNN")


def _to_rgb_01(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    return np.clip(arr, 0.0, 1.0)


def _generate_raw(model_name: str, sprite_class: str, seed: int) -> np.ndarray:
    seed_everything(seed)
    cls_idx = SPRITE_CLASSES.index(sprite_class) if sprite_class in SPRITE_CLASSES else 0
    if model_name == "DCGAN":
        img = DCGANGenerator(64, base=16)(torch.randn(1, 64))[0].detach().numpy()
        return _to_rgb_01((img + 1.0) * 0.5)
    if model_name == "cGAN":
        lbl = torch.tensor([cls_idx])
        img = CGANGenerator(64, num_classes=len(SPRITE_CLASSES), base=16)(torch.randn(1, 64), lbl)[0].detach().numpy()
        return _to_rgb_01((img + 1.0) * 0.5)
    if model_name == "WGAN-GP":
        img = WGANGPGenerator(64, base=16)(torch.randn(1, 64))[0].detach().numpy()
        return _to_rgb_01((img + 1.0) * 0.5)
    if model_name == "VAE":
        img = ConvVAE(latent_dim=16).sample(1)[0].numpy()
        return _to_rgb_01(img)
    if model_name == "NADE":
        s = NADE(input_dim=16 * 16, hidden_dim=32).sample(1).view(16, 16).numpy()
        return _to_rgb_01(s)
    # PixelCNN
    q = PixelCNN(num_levels=4, hidden=16, n_layers=3).sample(1, size=12)[0].numpy() / 3.0
    return _to_rgb_01(q)


def generate_asset(model_name: str = "DCGAN", sprite_class: str = "sword",
                   seed: int = 42, use_agent: bool = False,
                   agent_steps: int = 6) -> dict:
    """Headless generation + optional Agentic RL refinement + Grad-CAM summary."""
    disc = DCGANDiscriminator(base=16).eval()
    scorer = make_discriminator_scorer(disc)

    if use_agent:
        agent = SpriteRefinementAgent()
        res = agent.run(
            lambda s: _generate_raw(model_name, sprite_class, s),
            score_fn=scorer, steps=agent_steps, seed=seed,
        )
        img_01 = res.best_image
        reward = res.best_reward
    else:
        img_01 = _generate_raw(model_name, sprite_class, seed)
        reward, _, _ = compute_reward(img_01, scorer(img_01))

    # Upscale to 32x32 if needed so discriminator Grad-CAM runs on any model output.
    t_img = torch.from_numpy((img_01 * 2.0 - 1.0).astype(np.float32)).unsqueeze(0)
    if t_img.shape[-1] != 32:
        t_img = torch.nn.functional.interpolate(t_img, size=(32, 32), mode="nearest")
    cam_tool = DiscriminatorGradCAM(disc, disc.features[-2])
    cam, real_score = cam_tool(t_img)
    cam_tool.close()

    pil_sprite = Image.fromarray((img_01.transpose(1, 2, 0) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST)
    heat = np.stack([cam, np.clip(cam * 0.5, 0, 1), 1.0 - cam], axis=-1)
    pil_cam = Image.fromarray((heat * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST)
    return {
        "sprite": pil_sprite,
        "gradcam": pil_cam,
        "reward": round(float(reward), 4),
        "realism": round(float(real_score), 4),
    }


def launch_tkinter() -> None:
    import tkinter as tk
    from tkinter import ttk, filedialog

    root = tk.Tk()
    root.title("2D Game Asset Generator (GANs Project)")
    model_var = tk.StringVar(value="DCGAN")
    cls_var = tk.StringVar(value="sword")
    seed_var = tk.IntVar(value=42)
    agent_var = tk.BooleanVar(value=True)
    status_var = tk.StringVar(value="Ready")
    state = {"sprite": None}

    ctrl = ttk.Frame(root, padding=10)
    ctrl.grid(row=0, column=0, sticky="w")
    ttk.Label(ctrl, text="Model:").grid(row=0, column=0)
    ttk.Combobox(ctrl, textvariable=model_var, values=MODEL_NAMES, width=12, state="readonly").grid(row=0, column=1, padx=4)
    ttk.Label(ctrl, text="Class:").grid(row=0, column=2)
    ttk.Combobox(ctrl, textvariable=cls_var, values=SPRITE_CLASSES, width=10, state="readonly").grid(row=0, column=3, padx=4)
    ttk.Label(ctrl, text="Seed:").grid(row=0, column=4)
    ttk.Entry(ctrl, textvariable=seed_var, width=6).grid(row=0, column=5, padx=4)
    ttk.Checkbutton(ctrl, text="Agentic RL Refine", variable=agent_var).grid(row=0, column=6, padx=6)

    imgs = ttk.Frame(root, padding=10)
    imgs.grid(row=1, column=0)
    lbl_sprite = ttk.Label(imgs, text="Sprite")
    lbl_sprite.grid(row=0, column=0, padx=8)
    lbl_cam = ttk.Label(imgs, text="Grad-CAM")
    lbl_cam.grid(row=0, column=1, padx=8)

    def on_generate():
        out = generate_asset(model_var.get(), cls_var.get(), int(seed_var.get()), bool(agent_var.get()))
        state["sprite"] = out["sprite"]
        tk_s = ImageTk.PhotoImage(out["sprite"])
        tk_c = ImageTk.PhotoImage(out["gradcam"])
        lbl_sprite.configure(image=tk_s, text="")
        lbl_sprite.image = tk_s
        lbl_cam.configure(image=tk_c, text="")
        lbl_cam.image = tk_c
        status_var.set(f"{model_var.get()} | reward={out['reward']:.3f} | realism={out['realism']:.3f}")

    def on_save():
        if state["sprite"] is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            state["sprite"].save(path)

    ttk.Button(ctrl, text="Generate", command=on_generate).grid(row=0, column=7, padx=4)
    ttk.Button(ctrl, text="Save PNG", command=on_save).grid(row=0, column=8, padx=4)
    ttk.Label(root, textvariable=status_var, padding=6).grid(row=2, column=0, sticky="w")
    root.mainloop()


def launch_gradio() -> None:
    import gradio as gr

    def _run(model_name, sprite_class, seed, use_agent):
        out = generate_asset(model_name, sprite_class, int(seed), bool(use_agent))
        return out["sprite"], out["gradcam"], f"reward={out['reward']:.3f}, realism={out['realism']:.3f}"

    gr.Interface(
        fn=_run,
        inputs=[
            gr.Dropdown(list(MODEL_NAMES), value="DCGAN", label="Model"),
            gr.Dropdown(SPRITE_CLASSES, value="sword", label="Class"),
            gr.Number(value=42, precision=0, label="Seed"),
            gr.Checkbox(value=True, label="Use Agentic RL Refinement"),
        ],
        outputs=[gr.Image(label="Sprite"), gr.Image(label="Grad-CAM"), gr.Textbox(label="Metrics")],
        title="2D Game Asset Generator",
    ).launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gradio", action="store_true")
    args = parser.parse_args()
    launch_gradio() if args.gradio else launch_tkinter()
