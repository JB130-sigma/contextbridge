"""Unified pipeline orchestrator for ContextBridge.

Connects parsing, preprocessing, embeddings, topic segmentation,
information extraction, importance scoring, redundancy deduplication,
token-budget compression, context pack generation, baselines, and evaluation.
"""

from typing import Any, Dict, List, Optional
from contextbridge.baselines import run_baselines
from contextbridge.compressor import compress_to_budget, count_tokens
from contextbridge.config import AppConfig, load_config
from contextbridge.embeddings import get_embedder
from contextbridge.evaluator import ReferenceItem, evaluate_comparison, get_sample_evaluation_dataset
from contextbridge.extractor import extract_items_from_segments
from contextbridge.generator import ContextPack, generate_context_pack
from contextbridge.parser import Turn, parse_transcript
from contextbridge.preprocessor import preprocess_turns
from contextbridge.redundancy import detect_redundancy
from contextbridge.scorer import score_items
from contextbridge.segmenter import segment_conversation


def run_pipeline(
    turns: List[Turn],
    budget: int = 1000,
    config: Optional[AppConfig] = None,
    references: Optional[List[ReferenceItem]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end ContextBridge pipeline, baselines, and evaluation."""
    cfg = config or AppConfig()

    # 1. Preprocess
    prepped = preprocess_turns(turns)
    orig_text = " ".join(t.text for t in turns)
    orig_tokens = count_tokens(orig_text)

    # 2. Embeddings
    embedder = get_embedder(cfg.pipeline.embedding_model)
    embeddings = embedder.embed_turns(prepped)

    # 3. Topic Segmentation
    segments = segment_conversation(
        turns=prepped,
        embeddings=embeddings,
        similarity_threshold=cfg.segmentation.similarity_threshold,
        min_segment_size=cfg.segmentation.min_segment_size,
    )

    # 4. Information Extraction
    extracted_items = extract_items_from_segments(segments)

    # 5. Importance Scoring
    scored_items = score_items(
        items=extracted_items,
        total_turns=len(turns),
        config=cfg.scoring,
    )

    # 6. Redundancy Detection
    dedup_result = detect_redundancy(
        scored_items=scored_items,
        embedder=embedder,
        threshold=cfg.redundancy.similarity_threshold,
    )

    # 7. Token-Budget Compression
    compressed = compress_to_budget(
        items=dedup_result.deduplicated_items,
        budget=budget,
        section_minimums=cfg.compression.section_minimums,
    )

    # 8. Context Pack Generation
    pack = generate_context_pack(compressed, original_token_count=orig_tokens)

    # 9. Baselines
    baselines = run_baselines(turns, budget=budget)

    # 10. Evaluation
    refs = references or []
    eval_results = evaluate_comparison(
        context_pack=pack,
        baselines=baselines,
        references=refs,
        original_token_count=orig_tokens,
    )

    return {
        "context_pack": pack.to_dict(),
        "context_pack_markdown": pack.to_markdown(),
        "baselines": {
            k: {
                "method_name": v.method_name,
                "text": v.text,
                "token_count": v.token_count,
                "token_budget": v.token_budget,
            }
            for k, v in baselines.items()
        },
        "evaluation": {
            k: {
                "method_name": v.method_name,
                "token_count": v.token_count,
                "compression_ratio": v.compression_ratio,
                "overall_retention": v.overall_retention,
                "category_scores": v.category_scores,
                "matched_references": v.matched_references,
                "missing_references": v.missing_references,
            }
            for k, v in eval_results.items()
        },
        "segments": [
            {
                "segment_id": s.segment_id,
                "start_turn": s.start_turn,
                "end_turn": s.end_turn,
                "label": s.label,
                "turns_count": len(s.turns),
            }
            for s in segments
        ],
        "metadata": {
            "original_tokens": orig_tokens,
            "token_budget": budget,
            "turns_count": len(turns),
            "extracted_items_count": len(extracted_items),
            "deduplicated_items_count": len(dedup_result.deduplicated_items),
            "kept_items_count": len(compressed.items),
        },
    }
