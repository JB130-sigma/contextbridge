"""Semantic representation module for ContextBridge.

Produces embeddings for turns and sentences, linked to source turn indices,
with support for open-source models (via FastEmbed) and fast synthetic embedders.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import math
from typing import Any, List, Optional, Sequence
from contextbridge.preprocessor import PreprocessedTurn


@dataclass
class EmbeddingResult:
    """Embedding representation linked to source turn and unit."""

    turn_index: int
    vector: List[float]
    unit_type: str  # "turn" or "sentence"
    sentence_index: Optional[int] = None
    text: str = ""


def cosine_similarity(vec1: Sequence[float], vec2: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class BaseEmbedder(ABC):
    """Abstract base class for turn and sentence embedders."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Compute embedding vectors for a list of text strings."""
        pass

    def embed_turns(self, turns: List[PreprocessedTurn]) -> List[EmbeddingResult]:
        """Produce embeddings for turns linked to their turn indices."""
        if not turns:
            return []
        texts = [t.normalized_text for t in turns]
        vectors = self.embed(texts)
        results: List[EmbeddingResult] = []
        for t, vec in zip(turns, vectors):
            results.append(
                EmbeddingResult(
                    turn_index=t.turn.index,
                    vector=vec,
                    unit_type="turn",
                    sentence_index=None,
                    text=t.normalized_text,
                )
            )
        return results

    def embed_sentences(self, turns: List[PreprocessedTurn]) -> List[EmbeddingResult]:
        """Produce embeddings for sentences linked to their turn and sentence indices."""
        records: List[tuple[int, int, str]] = []
        texts: List[str] = []
        for t in turns:
            for s_idx, sent in enumerate(t.sentences):
                records.append((t.turn.index, s_idx, sent.text))
                texts.append(sent.text)

        if not texts:
            return []

        vectors = self.embed(texts)
        results: List[EmbeddingResult] = []
        for (turn_idx, s_idx, txt), vec in zip(records, vectors):
            results.append(
                EmbeddingResult(
                    turn_index=turn_idx,
                    vector=vec,
                    unit_type="sentence",
                    sentence_index=s_idx,
                    text=txt,
                )
            )
        return results


class SyntheticEmbedder(BaseEmbedder):
    """Fast deterministic hashing vectorizer for testing without model downloads."""

    def __init__(self, dimension: int = 32) -> None:
        self.dimension = dimension

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = text.lower().split()
            if not tokens:
                embeddings.append(vec)
                continue
            for token in tokens:
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dimension
                sign = 1.0 if (h // self.dimension) % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            embeddings.append(vec)
        return embeddings


class FastEmbedder(BaseEmbedder):
    """Open-source ONNX-based sentence embedder using FastEmbed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors_iter = model.embed(texts)
        return [v.tolist() for v in vectors_iter]


def get_embedder(model_name: Optional[str] = None) -> BaseEmbedder:
    """Embedder factory returning FastEmbedder or SyntheticEmbedder."""
    name = (model_name or "BAAI/bge-small-en-v1.5").strip()
    if name.lower().startswith("synthetic"):
        return SyntheticEmbedder()
    try:
        return FastEmbedder(model_name=name)
    except Exception:
        return SyntheticEmbedder()
