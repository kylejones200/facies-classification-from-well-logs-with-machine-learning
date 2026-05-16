"""Project paths and YAML configuration."""

from pathlib import Path
from typing import Any

import yaml

# Repository root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configuration from YAML at the project root."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        return {}
    with config_path.open() as config_file:
        return yaml.safe_load(config_file) or {}


def section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return a config section dict, or empty dict if missing or invalid."""
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}


def resolve_path(relative: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def output_root(config: dict[str, Any]) -> Path:
    """Base directory for generated artifacts (default: outputs/)."""
    output = section(config, "output")
    root = output_root_path(output)
    root.mkdir(parents=True, exist_ok=True)
    return root


def output_root_path(output: dict[str, Any]) -> Path:
    return resolve_path(output.get("root", "outputs"))


def figures_dir(config: dict[str, Any]) -> Path:
    """Directory for saved figures (outputs/figures by default)."""
    output = section(config, "output")
    path = output_root(config) / output.get("figures_dir", "figures")
    path.mkdir(parents=True, exist_ok=True)
    return path


def figure_output_path(config: dict[str, Any], stem: str) -> Path:
    """Build a figure path under the configured figures directory."""
    fmt = section(config, "output").get("figure_format", "png")
    return figures_dir(config) / f"{stem}.{fmt}"


def models_dir(config: dict[str, Any]) -> Path:
    """Directory for persisted models (outputs/models by default)."""
    output = section(config, "output")
    path = output_root(config) / output.get("models_dir", "models")
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_output_path(config: dict[str, Any]) -> Path:
    """Path to the joblib model artifact."""
    name = section(config, "model").get("joblib_model", "facies_classifier.pkl")
    return models_dir(config) / name


def predictions_dir(config: dict[str, Any]) -> Path:
    """Directory for prediction CSVs (outputs/predictions by default)."""
    output = section(config, "output")
    path = output_root(config) / output.get("predictions_dir", "predictions")
    path.mkdir(parents=True, exist_ok=True)
    return path


def predictions_output_path(config: dict[str, Any], filename: str) -> Path:
    """Path for a predictions file under outputs/predictions."""
    return predictions_dir(config) / filename
