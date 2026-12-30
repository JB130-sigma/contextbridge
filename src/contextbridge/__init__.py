"""ContextBridge: Task-preserving context compression for long AI conversations."""

from contextbridge.api import app
from contextbridge.baselines import (
    BaselineResult,
    ExtractiveBaseline,
    LLMSummarizationBaseline,
    run_baselines,
)
from contextbridge.compressor import (
    CompressedContext,
    CompressionDecision,
    compress_to_budget,
    count_tokens,
)
from contextbridge.config import (
    AppConfig,
    CompressionConfig,
    RedundancyConfig,
    ScoringConfig,
    SegmentationConfig,
    load_config,
)
from contextbridge.continuation import (
    ContinuationHarness,
    ContinuationResult,
    ContinuationTask,
)
from contextbridge.embeddings import (
    BaseEmbedder,
    EmbeddingResult,
    FastEmbedder,
    SyntheticEmbedder,
    cosine_similarity,
    get_embedder,
)
from contextbridge.evaluator import (
    EvaluationDataset,
    EvaluationResult,
    ReferenceItem,
    evaluate_comparison,
    evaluate_output,
    get_sample_evaluation_dataset,
)
from contextbridge.extractor import (
    ITEM_TYPES,
    ExtractedItem,
    extract_items_from_segments,
    extract_items_from_turns,
)
from contextbridge.generator import (
    DEFAULT_SECTION_ORDER,
    SECTION_TITLES,
    ContextPack,
    generate_context_pack,
)
from contextbridge.parser import Turn, parse_json, parse_transcript
from contextbridge.pipeline import run_pipeline
from contextbridge.preprocessor import (
    PreprocessedSentence,
    PreprocessedTurn,
    ProtectedSpan,
    extract_protected_spans,
    preprocess_turn,
    preprocess_turns,
)
from contextbridge.redundancy import (
    DeduplicationResult,
    RedundancyCluster,
    detect_redundancy,
)
from contextbridge.scorer import ScoredItem, score_item, score_items
from contextbridge.segmenter import TopicSegment, segment_conversation

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "SegmentationConfig",
    "ScoringConfig",
    "RedundancyConfig",
    "CompressionConfig",
    "load_config",
    "Turn",
    "parse_json",
    "parse_transcript",
    "ProtectedSpan",
    "PreprocessedSentence",
    "PreprocessedTurn",
    "extract_protected_spans",
    "preprocess_turn",
    "preprocess_turns",
    "EmbeddingResult",
    "cosine_similarity",
    "BaseEmbedder",
    "SyntheticEmbedder",
    "FastEmbedder",
    "get_embedder",
    "TopicSegment",
    "segment_conversation",
    "ITEM_TYPES",
    "ExtractedItem",
    "extract_items_from_turns",
    "extract_items_from_segments",
    "ScoredItem",
    "score_item",
    "score_items",
    "RedundancyCluster",
    "DeduplicationResult",
    "detect_redundancy",
    "count_tokens",
    "CompressionDecision",
    "CompressedContext",
    "compress_to_budget",
    "SECTION_TITLES",
    "DEFAULT_SECTION_ORDER",
    "ContextPack",
    "generate_context_pack",
    "BaselineResult",
    "ExtractiveBaseline",
    "LLMSummarizationBaseline",
    "run_baselines",
    "ReferenceItem",
    "EvaluationDataset",
    "EvaluationResult",
    "evaluate_output",
    "evaluate_comparison",
    "get_sample_evaluation_dataset",
    "ContinuationTask",
    "ContinuationResult",
    "ContinuationHarness",
    "run_pipeline",
    "app",
]
