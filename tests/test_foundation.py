"""Tests for Stage 0 Project Foundation."""

from pathlib import Path
import pytest
import contextbridge
from contextbridge.config import AppConfig, load_config


def test_package_metadata():
    """Verify package import and version definition."""
    assert hasattr(contextbridge, "__version__")
    assert contextbridge.__version__ == "0.1.0"


def test_default_config():
    """Verify default AppConfig initialization."""
    cfg = AppConfig()
    assert cfg.pipeline.token_budget == 1000
    assert cfg.pipeline.tokenizer == "cl100k_base"
    assert "goals" in cfg.sections
    assert "next_actions" in cfg.sections


def test_load_config_synthetic(tmp_path: Path):
    """Verify loading configuration from a synthetic YAML file."""
    config_file = tmp_path / "custom.yaml"
    config_file.write_text(
        "pipeline:\n  token_budget: 500\n  tokenizer: test_tok\nsections:\n  - goals\n",
        encoding="utf-8",
    )
    cfg = load_config(config_file)
    assert cfg.pipeline.token_budget == 500
    assert cfg.pipeline.tokenizer == "test_tok"
    assert cfg.sections == ["goals"]


def test_load_default_yaml():
    """Verify loading the project default.yaml configuration."""
    cfg_path = Path("configs/default.yaml")
    assert cfg_path.exists()
    cfg = load_config(cfg_path)
    assert cfg.pipeline.token_budget == 1000
    assert len(cfg.sections) > 0


def test_load_config_not_found(tmp_path: Path):
    """Verify error raised when config file does not exist."""
    missing_file = tmp_path / "nonexistent.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(missing_file)
