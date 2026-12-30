"""Configuration loading and validation for ContextBridge."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import yaml


@dataclass
class PipelineConfig:
    """Settings for the compression pipeline."""

    token_budget: int = 1000
    tokenizer: str = "cl100k_base"
    embedding_model: str = "BAAI/bge-small-en-v1.5"


@dataclass
class SegmentationConfig:
    """Settings for topic segmentation."""

    similarity_threshold: float = 0.4
    min_segment_size: int = 1


@dataclass
class ScoringConfig:
    """Settings for importance scoring."""

    recency_weight: float = 0.3
    frequency_weight: float = 0.2
    type_weight: float = 0.5


@dataclass
class RedundancyConfig:
    """Settings for redundancy detection and deduplication."""

    similarity_threshold: float = 0.80


@dataclass
class CompressionConfig:
    """Settings for token-budget compression."""

    token_budget: int = 1000
    section_minimums: Dict[str, int] = field(
        default_factory=lambda: {
            "current_state": 1,
            "constraint": 1,
            "next_action": 1,
        }
    )


@dataclass
class AppConfig:
    """Root configuration model for ContextBridge."""

    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    redundancy: RedundancyConfig = field(default_factory=RedundancyConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    sections: List[str] = field(default_factory=lambda: [
        "goals",
        "requirements",
        "decisions",
        "constraints",
        "completed_tasks",
        "current_state",
        "unresolved_issues",
        "dependencies",
        "next_actions",
    ])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        """Instantiate AppConfig from a dictionary."""
        pipeline_data = data.get("pipeline", {})
        pipeline = PipelineConfig(
            token_budget=pipeline_data.get("token_budget", 1000),
            tokenizer=pipeline_data.get("tokenizer", "cl100k_base"),
            embedding_model=pipeline_data.get(
                "embedding_model", "BAAI/bge-small-en-v1.5"
            ),
        )
        seg_data = data.get("segmentation", {})
        segmentation = SegmentationConfig(
            similarity_threshold=seg_data.get("similarity_threshold", 0.4),
            min_segment_size=seg_data.get("min_segment_size", 1),
        )
        score_data = data.get("scoring", {})
        scoring = ScoringConfig(
            recency_weight=score_data.get("recency_weight", 0.3),
            frequency_weight=score_data.get("frequency_weight", 0.2),
            type_weight=score_data.get("type_weight", 0.5),
        )
        red_data = data.get("redundancy", {})
        redundancy = RedundancyConfig(
            similarity_threshold=red_data.get("similarity_threshold", 0.80),
        )
        comp_data = data.get("compression", {})
        compression = CompressionConfig(
            token_budget=comp_data.get("token_budget", 1000),
            section_minimums=comp_data.get(
                "section_minimums",
                {"current_state": 1, "constraint": 1, "next_action": 1},
            ),
        )
        sections = data.get("sections", cls().sections)
        return cls(
            pipeline=pipeline,
            segmentation=segmentation,
            scoring=scoring,
            redundancy=redundancy,
            compression=compression,
            sections=sections,
        )


def load_config(config_path: Path | str) -> AppConfig:
    """Load configuration from a YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return AppConfig.from_dict(data)
