from app.gui import MODEL_NAMES, generate_asset


def test_gui_backend_all_models_and_fallback(tmp_path):
    for name in MODEL_NAMES:
        out = generate_asset(
            model_name=name, sprite_class="sword", seed=3,
            use_agent=False, ckpt_dir=str(tmp_path),
        )
        assert out["sprite"].size == (192, 192)
        assert out["gradcam"].size == (192, 192)
        assert 0.0 <= out["reward"] <= 1.0
        assert out["loaded_checkpoint"] is False
        assert out["disc_loaded"] is False


def test_gui_backend_loads_checkpoints_and_agent(tmp_path):
    import torch
    from src.models import DCGANGenerator, DCGANDiscriminator

    torch.save(DCGANGenerator(latent_dim=64, base=24).state_dict(), tmp_path / "dcgan_g.pt")
    torch.save(DCGANDiscriminator(base=24).state_dict(), tmp_path / "dcgan_d.pt")

    out = generate_asset(
        model_name="DCGAN", sprite_class="potion", seed=5,
        use_agent=True, agent_steps=4, ckpt_dir=str(tmp_path),
    )
    assert out["loaded_checkpoint"] is True
    assert out["disc_loaded"] is True
    assert out["best_action"] != "none"
    assert out["sprite"].size == (192, 192)
    assert 0.0 <= out["reward"] <= 1.0
