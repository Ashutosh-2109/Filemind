"""Local embedding generation (BAAI/bge-small-en-v1.5) and optional cross-encoder reranking."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

# Official query instruction for BGE English retrieval models (applied to queries only, not passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class TextEmbedder(Protocol):
    """Protocol implemented by local neural embedders and deterministic test doubles."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class Reranker(Protocol):
    """Protocol implemented by cross-encoder rerankers."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer wrapper with L2 normalization and CUDA support."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        dimension: int = 384,
        device: str = "auto",
        batch_size: int = 32,
        query_instruction: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._requested_device = device
        self._batch_size = max(1, batch_size)
        if query_instruction is not None:
            self._query_instruction = query_instruction
        elif "bge-" in model_name.casefold():
            self._query_instruction = BGE_QUERY_INSTRUCTION
        else:
            self._query_instruction = ""
        self._model = None
        self._resolved_device: str | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            self._resolved_device = _resolve_device(self._requested_device)
        return self._resolved_device

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self._model_name, device=self.device, local_files_only=True
                )
            except OSError:
                self._model = SentenceTransformer(
                    self._model_name, device=self.device, local_files_only=False
                )
            get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension", None
            )
            detected_dim = get_dim() if callable(get_dim) else None
            if detected_dim is not None and int(detected_dim) != self._dimension:
                raise ValueError(
                    f"Model {self._model_name!r} produces {detected_dim} dims, expected {self._dimension}."
                )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document passages into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        model = self._get_model()
        vecs = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a normalized 1D float32 vector."""
        prefixed = f"{self._query_instruction}{query}" if self._query_instruction else query
        model = self._get_model()
        vec = model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vec[0], dtype=np.float32)


class CrossEncoderReranker:
    """Lazy-loading cross-encoder reranker applied only to top hybrid candidates."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._batch_size = max(1, batch_size)
        self._model = None
        self._resolved_device: str | None = None

    @property
    def device(self) -> str:
        if self._resolved_device is None:
            self._resolved_device = _resolve_device(self._requested_device)
        return self._resolved_device

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(
                    self._model_name, device=self.device, local_files_only=True
                )
            except OSError:
                self._model = CrossEncoder(
                    self._model_name, device=self.device, local_files_only=False
                )
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Compute relevance logits for (query, passage) pairs."""
        if not passages:
            return []
        model = self._get_model()
        pairs = [(query, passage) for passage in passages]
        raw = model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False)
        return [float(x) for x in raw]
