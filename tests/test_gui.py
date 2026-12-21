from app.gui import generate_asset


def test_gui_backend_models_and_agent():
    for name in ("DCGAN", "cGAN", "WGAN-GP", "VAE"):
        out = generate_asset(model_name=name, sprite_class="sword", seed=3, use_agent=False)
        assert out["sprite"].size == (192, 192)
        assert out["gradcam"].size == (192, 192)
        assert 0.0 <= out["reward"] <= 1.0

    out_agent = generate_asset(model_name="DCGAN", sprite_class="potion", seed=5, use_agent=True, agent_steps=4)
    assert out_agent["sprite"].size == (192, 192)
    assert 0.0 <= out_agent["reward"] <= 1.0
