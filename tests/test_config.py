from pathlib import Path

import pytest
import yaml

from src.config import load_config


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def write_course_config(path, **overrides):
    data = yaml.safe_load((CONFIG_DIR / "course.yaml").read_text())
    path.write_text(yaml.safe_dump({**data, **overrides}))
    return path


def test_mock_config_uses_cpu_and_needs_no_course_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config(CONFIG_DIR / "mock.yaml")

    assert config.profile == "mock"
    assert config.device == "cpu"
    assert config.data_root is None
    assert config.checkpoints is None
    assert config.output_root == CONFIG_DIR.parent / "results" / "mock"


@pytest.mark.parametrize(
    "profile", ["research-child", "research-parent", "competition-dev", "competition"]
)
def test_course_settings_support_all_course_profiles(profile):
    config = load_config(CONFIG_DIR / "course.yaml", profile=profile)

    assert config.profile == profile
    assert config.device == "cuda"
    assert config.feature_batch_size == 16
    assert config.data_root == CONFIG_DIR.parent / "data"
    assert config.checkpoints.supervised_vit == "IMAGENET1K_V1"
    assert config.checkpoints.clip_model == "ViT-B-16"
    assert config.checkpoints.clip_pretrained == "openai"
    assert config.prompt_template.format(label="hawk") == "a photo of a hawk"
    assert config.split_seed == 4776
    assert config.head_seed == 4777
    assert config.mask_seeds == (11, 22, 33)
    assert config.coverage == 1.0
    assert config.score == "msp"
    assert config.scope == "global"


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_course_device_selection(tmp_path, device):
    path = write_course_config(tmp_path / "course.yaml", device=device)

    assert load_config(path).device == device


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "pilot"),
        ("coverage", 0.75),
        ("coverage", True),
        ("feature_batch_size", 0),
        ("feature_batch_size", True),
        ("feature_batch_size", 8.5),
    ],
)
def test_invalid_profile_or_coverage_is_rejected_on_load(tmp_path, field, value):
    path = write_course_config(tmp_path / "course.yaml", **{field: value})

    with pytest.raises(ValueError, match=field):
        load_config(path)


def test_full_view_uses_the_same_key_for_every_mask_seed():
    config = load_config(CONFIG_DIR / "course.yaml")

    assert config.effective_mask_seed() is None
    assert [config.effective_mask_seed(seed) for seed in config.mask_seeds] == [None] * 3


@pytest.mark.parametrize("coverage", [0.25, 0.5])
def test_masked_views_preserve_the_selected_mask_seed(tmp_path, coverage):
    path = write_course_config(
        tmp_path / "course.yaml", coverage=coverage, mask_seeds=[33, 11]
    )
    config = load_config(path)

    assert config.mask_seeds == (33, 11)
    assert config.effective_mask_seed() == 33
    assert config.effective_mask_seed(11) == 11


def test_resolved_config_round_trips_from_run_directory(tmp_path):
    config = load_config(CONFIG_DIR / "course.yaml", profile="competition-dev")
    run_dir = tmp_path / "run"
    path = config.write_resolved(run_dir)

    assert path == run_dir / "resolved_config.yaml"
    assert load_config(path) == config
