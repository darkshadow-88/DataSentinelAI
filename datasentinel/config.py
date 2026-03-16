"""
Configuration management for DataSentinel AI.
Supports YAML config files with environment variable overrides.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path


@dataclass
class AnomalyConfig:
    enabled: bool = True
    model: str = "vae"
    input_dim: Optional[int] = None
    latent_dim: int = 32
    hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    threshold_sigma: float = 2.5
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    beta: float = 0.5  # KL divergence weight
    device: str = "auto"


@dataclass
class TextQualityConfig:
    enabled: bool = True
    min_length: int = 10
    language: str = "en"
    max_features: int = 10000
    ngram_range: tuple = (1, 2)
    ensemble_weights: List[float] = field(default_factory=lambda: [0.4, 0.35, 0.25])
    quality_threshold: float = 0.6


@dataclass
class DriftConfig:
    enabled: bool = True
    reference_window: int = 10000
    methods: List[str] = field(default_factory=lambda: ["ks", "psi", "js_divergence"])
    alert_threshold: float = 0.05
    categorical_methods: List[str] = field(default_factory=lambda: ["chi_square", "psi"])


@dataclass
class PipelineConfig:
    workers: int = 4
    batch_size: int = 1024
    null_threshold: float = 0.3
    duplicate_threshold: float = 0.05
    cardinality_zscore: float = 3.0


@dataclass
class ReportConfig:
    format: List[str] = field(default_factory=lambda: ["html", "json"])
    include_visualizations: bool = True
    output_dir: str = "reports"
    timestamp_reports: bool = True


@dataclass
class SentinelConfig:
    """Master configuration for the DataSentinel pipeline."""
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    anomaly_detection: AnomalyConfig = field(default_factory=AnomalyConfig)
    text_quality: TextQualityConfig = field(default_factory=TextQualityConfig)
    drift_detection: DriftConfig = field(default_factory=DriftConfig)
    reporting: ReportConfig = field(default_factory=ReportConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "SentinelConfig":
        """Load configuration from a YAML file."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(config_path, "r") as f:
            raw = yaml.safe_load(f)

        config = cls()
        if raw is None:
            return config

        # Map YAML sections to dataclass fields
        section_map = {
            "pipeline": (PipelineConfig, "pipeline"),
            "anomaly_detection": (AnomalyConfig, "anomaly_detection"),
            "text_quality": (TextQualityConfig, "text_quality"),
            "drift_detection": (DriftConfig, "drift_detection"),
            "reporting": (ReportConfig, "reporting"),
        }

        for yaml_key, (dc_class, attr_name) in section_map.items():
            if yaml_key in raw and isinstance(raw[yaml_key], dict):
                section_data = raw[yaml_key]
                # Apply environment variable overrides
                section_data = cls._apply_env_overrides(yaml_key, section_data)
                try:
                    setattr(config, attr_name, dc_class(**section_data))
                except TypeError as e:
                    raise ValueError(f"Invalid config for '{yaml_key}': {e}")

        return config

    @staticmethod
    def _apply_env_overrides(section: str, data: dict) -> dict:
        """Override config values with environment variables.
        
        Format: SENTINEL_{SECTION}_{KEY} e.g., SENTINEL_PIPELINE_WORKERS=8
        """
        prefix = f"SENTINEL_{section.upper()}_"
        for key, value in os.environ.items():
            if key.startswith(prefix):
                param_name = key[len(prefix):].lower()
                if param_name in data:
                    # Attempt type coercion
                    original_type = type(data[param_name])
                    try:
                        if original_type == bool:
                            data[param_name] = value.lower() in ("true", "1", "yes")
                        elif original_type == int:
                            data[param_name] = int(value)
                        elif original_type == float:
                            data[param_name] = float(value)
                        else:
                            data[param_name] = value
                    except (ValueError, TypeError):
                        pass
        return data

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config to dictionary."""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def default(cls) -> "SentinelConfig":
        """Return default configuration."""
        return cls()
