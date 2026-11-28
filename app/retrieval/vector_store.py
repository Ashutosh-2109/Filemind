"""Persistent exact-cosine vector store backed by NumPy arrays on disk.

Why NumPy instead of FAISS:
`faiss-cpu` (_swigfaiss.pyd) was blocked by Windows Application Control on this
machine. Storing normalized float32/float16 vectors in atomic `.npy` snapshots
with an explicit `int64` chunk-ID mapping avoids unsigned C-extension blocks,
requires zero extra dependencies, supports instant `remove_ids` and
`reconstruct(chunk_id)` for clustering, and searches tens/hundreds of thousands
of 384-dim chunks in milliseconds.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, Protocol, Sequence

import numpy as np


class VectorStoreMismatchError(ValueError):
    """Raised when persisted vector metadata conflicts with configured model/dimension."""


class VectorStore(Protocol):
    """Abstract interface for persistent chunk-ID vector storage."""

    @property
    def count(self) -> int: ...

    @property
    def dimension(self) -> int: ...

    def add_vectors(self, chunk_ids: Sequence[int], vectors: np.ndarray) -> None: ...

    def remove_ids(self, chunk_ids: Sequence[int]) -> int: ...

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]: ...

    def reconstruct(self, chunk_id: int) -> np.ndarray | None: ...

    def save(self) -> None: ...


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    """Write a NumPy array atomically via open file handle so '.tmp' is preserved."""
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    raw = json.dumps(payload, indent=2).encode("utf-8")
    with tmp_path.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    return vectors / safe_norms


class NumpyVectorStore:
    """Persistent chunk-ID indexed vector store using atomic `.npy` files."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        dimension: int = 384,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dtype: Literal["float32", "float16"] = "float32",
    ) -> None:
        if dimension <= 0:
            raise ValueError("Vector dimension must be positive.")
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._dimension = dimension
        self._model_name = model_name
        self._dtype = np.float16 if dtype == "float16" else np.float32
        self._dtype_name = dtype

        self._vectors_path = self.index_dir / "vectors.npy"
        self._ids_path = self.index_dir / "ids.npy"
        self._meta_path = self.index_dir / "meta.json"

        self._ids = np.empty((0,), dtype=np.int64)
        self._vectors = np.empty((0, self._dimension), dtype=self._dtype)
        self._id_to_row: dict[int, int] = {}

        self._load_if_exists()

    @property
    def count(self) -> int:
        return int(self._ids.shape[0])

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_if_exists(self) -> None:
        if not (self._meta_path.exists() and self._vectors_path.exists() and self._ids_path.exists()):
            return

        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        saved_dim = int(meta.get("embedding_dim", -1))
        saved_model = str(meta.get("embedding_model", ""))
        if saved_dim != self._dimension or saved_model != self._model_name:
            raise VectorStoreMismatchError(
                f"Persisted vector store uses ({saved_model!r}, dim={saved_dim}), "
                f"but configured ({self._model_name!r}, dim={self._dimension}). "
                "Reset and rebuild the vector index before searching."
            )

        ids = np.load(self._ids_path, allow_pickle=False)
        vectors = np.load(self._vectors_path, allow_pickle=False)
        if ids.ndim != 1 or vectors.ndim != 2 or vectors.shape[0] != ids.shape[0]:
            raise VectorStoreMismatchError("Corrupted vector store files: shape mismatch.")
        if vectors.shape[0] > 0 and vectors.shape[1] != self._dimension:
            raise VectorStoreMismatchError("Corrupted vector store files: dimension mismatch.")

        self._ids = np.ascontiguousarray(ids, dtype=np.int64)
        self._vectors = np.ascontiguousarray(vectors, dtype=self._dtype)
        self._rebuild_lookup()

    def _rebuild_lookup(self) -> None:
        self._id_to_row = {int(cid): idx for idx, cid in enumerate(self._ids.tolist())}

    def add_vectors(self, chunk_ids: Sequence[int], vectors: np.ndarray) -> None:
        """Insert or update L2-normalized vectors keyed by SQLite chunk ID."""
        if not chunk_ids:
            return

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(chunk_ids) or arr.shape[1] != self._dimension:
            raise ValueError(
                f"Expected vectors shape ({len(chunk_ids)}, {self._dimension}), got {arr.shape}."
            )
        normalized = _l2_normalize_rows(arr).astype(self._dtype, copy=False)

        new_ids: list[int] = []
        new_rows: list[np.ndarray] = []

        for cid_raw, vec in zip(chunk_ids, normalized):
            cid = int(cid_raw)
            existing_row = self._id_to_row.get(cid)
            if existing_row is not None:
                self._vectors[existing_row] = vec
            else:
                # Register placeholder index in case duplicate IDs appear within the same batch.
                self._id_to_row[cid] = len(self._ids) + len(new_ids)
                new_ids.append(cid)
                new_rows.append(vec)

        if new_ids:
            add_ids_arr = np.asarray(new_ids, dtype=np.int64)
            add_vecs_arr = np.vstack(new_rows).astype(self._dtype, copy=False)
            if self._ids.size == 0:
                self._ids = add_ids_arr
                self._vectors = add_vecs_arr
            else:
                self._ids = np.concatenate([self._ids, add_ids_arr])
                self._vectors = np.vstack([self._vectors, add_vecs_arr])

    def remove_ids(self, chunk_ids: Sequence[int]) -> int:
        """Delete vectors by chunk ID and return how many rows were removed."""
        if not chunk_ids or self._ids.size == 0:
            return 0
        target_set = {int(cid) for cid in chunk_ids}
        present_count = sum(1 for cid in target_set if cid in self._id_to_row)
        if present_count == 0:
            return 0

        keep_mask = np.asarray([int(cid) not in target_set for cid in self._ids.tolist()], dtype=bool)
        self._ids = np.ascontiguousarray(self._ids[keep_mask], dtype=np.int64)
        self._vectors = np.ascontiguousarray(self._vectors[keep_mask], dtype=self._dtype)
        self._rebuild_lookup()
        return present_count

    def reconstruct(self, chunk_id: int) -> np.ndarray | None:
        """Return a float32 copy of the stored vector for chunk_id, or None if missing."""
        row_idx = self._id_to_row.get(int(chunk_id))
        if row_idx is None:
            return None
        return np.array(self._vectors[row_idx], dtype=np.float32, copy=True)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        *,
        block_rows: int = 50_000,
    ) -> list[tuple[int, float]]:
        """Return top_k (chunk_id, cosine_similarity) pairs sorted descending."""
        if top_k <= 0 or self._ids.size == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self._dimension:
            raise ValueError(f"Expected query dim {self._dimension}, got {q.shape[0]}.")
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        total = int(self._ids.shape[0])
        k = min(top_k, total)

        # Process in row blocks so float16->float32 cast stays memory-bounded at scale.
        if total <= block_rows:
            vecs_f32 = (
                self._vectors
                if self._vectors.dtype == np.float32
                else self._vectors.astype(np.float32)
            )
            scores = vecs_f32 @ q
            if k == total:
                top_idx = np.argsort(-scores)
            else:
                part_idx = np.argpartition(-scores, k - 1)[:k]
                top_idx = part_idx[np.argsort(-scores[part_idx])]
            return [(int(self._ids[i]), float(scores[i])) for i in top_idx]

        best_scores = np.empty((0,), dtype=np.float32)
        best_ids = np.empty((0,), dtype=np.int64)
        for start in range(0, total, block_rows):
            end = min(start + block_rows, total)
            block = self._vectors[start:end]
            block_f32 = block if block.dtype == np.float32 else block.astype(np.float32)
            block_scores = block_f32 @ q
            block_k = min(k, end - start)
            part = np.argpartition(-block_scores, block_k - 1)[:block_k]
            best_scores = np.concatenate([best_scores, block_scores[part]])
            best_ids = np.concatenate([best_ids, self._ids[start:end][part]])

        final_k = min(k, best_scores.shape[0])
        final_part = np.argpartition(-best_scores, final_k - 1)[:final_k]
        sorted_local = final_part[np.argsort(-best_scores[final_part])]
        return [(int(best_ids[i]), float(best_scores[i])) for i in sorted_local]

    def save(self) -> None:
        """Persist vectors, chunk IDs, and metadata atomically to disk."""
        meta = {
            "backend": "numpy",
            "embedding_model": self._model_name,
            "embedding_dim": self._dimension,
            "dtype": self._dtype_name,
            "vector_count": self.count,
        }
        _atomic_write_npy(self._vectors_path, self._vectors)
        _atomic_write_npy(self._ids_path, self._ids)
        _atomic_write_json(self._meta_path, meta)

    def clear(self) -> None:
        """Erase in-memory and on-disk vectors (used on model change/rebuild)."""
        self._ids = np.empty((0,), dtype=np.int64)
        self._vectors = np.empty((0, self._dimension), dtype=self._dtype)
        self._id_to_row = {}
        self.save()
