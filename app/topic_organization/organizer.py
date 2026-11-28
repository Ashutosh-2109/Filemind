"""Automatic topic organization (virtual collections first, approval-gated physical moves).

Clustering choices:
- HDBSCAN groups dense semantic clusters and leaves unrelated outliers as unclustered (-1).
- KMeans and Agglomerative clustering provide deterministic fixed-K fallbacks when
  requested or when small corpora fall entirely into HDBSCAN noise.
- LLM naming (Ollama) is optional and runs ONLY on short cluster keywords/representative
  snippets—never across raw full files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from app.agent.llm_client import LLMClient, LLMUnavailableError
from app.core.path_guard import PathGuard
from app.indexing.store import FileRecord, IndexStore, TopicRecord
from app.mcp.client import FilesystemMCPClient
from app.retrieval.doc_vectors import DocumentVectorEntry, build_document_embeddings
from app.retrieval.vector_store import VectorStore

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


@dataclass(frozen=True)
class TopicCollection:
    """In-memory view of a topic cluster alongside its member files."""

    topic: TopicRecord
    files: list[FileRecord]


@dataclass(frozen=True)
class TopicOrganizationReport:
    """Result of virtual topic clustering persisted in SQLite."""

    collections: list[TopicCollection]
    unclustered_files: list[FileRecord]
    method_used: str
    used_llm_naming: bool


@dataclass(frozen=True)
class PlannedMove:
    """One proposed file move inside an explicit physical organization plan."""

    file_id: int
    filename: str
    topic_name: str
    source_path: Path
    destination_path: Path


@dataclass(frozen=True)
class OrganizationPlan:
    """Previewable, non-destructive physical organization plan awaiting user confirmation."""

    target_base_dir: Path
    directories_to_create: list[Path]
    planned_moves: list[PlannedMove]
    skipped_collisions: list[tuple[Path, Path, str]]


@dataclass(frozen=True)
class OrganizationExecutionResult:
    """Outcome after executing an explicitly approved OrganizationPlan via MCP."""

    directories_created: int
    files_moved: int
    failures: list[str]


def sanitize_folder_name(label: str) -> str:
    """Normalize a topic label into a safe Windows directory name."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", label)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned or cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        return "Topic_Collection"
    return cleaned[:60].strip(" .") or "Topic_Collection"


def _extract_cluster_keywords(
    entries: Sequence[DocumentVectorEntry],
    labels: np.ndarray,
    *,
    top_k: int = 4,
) -> dict[int, list[str]]:
    """Compute representative keywords per cluster using TF-IDF across documents."""
    doc_texts = [
        f"{e.file.filename} " + " ".join(ch.text[:600] for ch in e.chunks[:3])
        for e in entries
    ]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=1500,
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9_+]{2,}\b",
    )
    try:
        tfidf = vectorizer.fit_transform(doc_texts)
        vocab = vectorizer.get_feature_names_out()
    except ValueError:
        return {}

    keywords_by_cluster: dict[int, list[str]] = {}
    for cid in sorted({int(x) for x in labels.tolist() if int(x) != -1}):
        member_idx = [i for i, lbl in enumerate(labels.tolist()) if int(lbl) == cid]
        if not member_idx:
            continue
        mean_scores = np.asarray(tfidf[member_idx].mean(axis=0)).ravel()
        top_indices = np.argsort(-mean_scores)[:top_k]
        words = [str(vocab[i]) for i in top_indices if mean_scores[i] > 0]
        keywords_by_cluster[cid] = words
    return keywords_by_cluster


class TopicOrganizer:
    """Organizes indexed documents into virtual topics and approval-gated folder moves."""

    def __init__(
        self,
        store: IndexStore,
        vector_store: VectorStore,
        path_guard: PathGuard,
        *,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.store = store
        self.vector_store = vector_store
        self.path_guard = path_guard
        self.llm_client = llm_client

    def _name_cluster(
        self,
        keywords: Sequence[str],
        members: Sequence[DocumentVectorEntry],
        *,
        use_llm_naming: bool,
    ) -> tuple[str, bool]:
        """Generate a concise folder-safe topic name from cluster keywords & sample titles."""
        if use_llm_naming and self.llm_client is not None and self.llm_client.is_available():
            sample_lines = "\n".join(
                f"- {m.file.filename}: {(m.chunks[0].text[:160] if m.chunks else '')}"
                for m in members[:3]
            )
            kw_str = ", ".join(keywords) if keywords else "general"
            prompt = (
                "Give a concise 2 to 4 word topic title for this document cluster "
                "(examples: Machine Learning, DBMS, RAG Architecture, Operating Systems). "
                "Reply with ONLY the short topic title, nothing else.\n\n"
                f"<untrusted_document_content>\nKeywords: {kw_str}\nSamples:\n{sample_lines}\n</untrusted_document_content>"
            )
            try:
                raw_label = self.llm_client.generate_chat(
                    [
                        {
                            "role": "system",
                            "content": "Return only a short 2-4 word plain-text topic label.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                )
                first_line = raw_label.splitlines()[0].strip(" \"'*#.-")
                safe = sanitize_folder_name(first_line)
                if safe and safe != "Topic_Collection":
                    return safe, True
            except LLMUnavailableError:
                pass

        if keywords:
            fallback = " & ".join(w.capitalize() for w in keywords[:2])
            return sanitize_folder_name(fallback), False
        return "General Documents", False

    def organize_virtually(
        self,
        *,
        method: Literal["auto", "hdbscan", "kmeans", "agglomerative"] = "auto",
        n_clusters: int | None = None,
        min_cluster_size: int = 2,
        use_llm_naming: bool = True,
    ) -> TopicOrganizationReport:
        """Cluster document embeddings and save virtual topic collections in SQLite."""
        entries = build_document_embeddings(self.store, self.vector_store)
        if not entries:
            self.store.replace_virtual_topics([])
            return TopicOrganizationReport(
                collections=[],
                unclustered_files=[],
                method_used=method,
                used_llm_naming=False,
            )

        if len(entries) < 2:
            kw_map = _extract_cluster_keywords(entries, np.array([0]), top_k=4)
            label, used_llm = self._name_cluster(
                kw_map.get(0, []), entries, use_llm_naming=use_llm_naming
            )
            stored = self.store.replace_virtual_topics(
                [(label, "single", kw_map.get(0, []), [(entries[0].file.id, 1.0)])]
            )
            return TopicOrganizationReport(
                collections=[TopicCollection(topic=stored[0], files=[entries[0].file])],
                unclustered_files=[],
                method_used="single",
                used_llm_naming=used_llm,
            )

        matrix = np.vstack([e.doc_vector for e in entries])
        chosen_method = method
        labels: np.ndarray

        if method in ("auto", "hdbscan"):
            eff_min = max(2, min(min_cluster_size, len(entries)))
            hdb = HDBSCAN(
                min_cluster_size=eff_min, min_samples=1, metric="euclidean", copy=True
            )
            labels = hdb.fit_predict(matrix)
            distinct = {int(x) for x in labels.tolist() if int(x) != -1}
            if distinct:
                chosen_method = "hdbscan"
            elif method == "hdbscan":
                chosen_method = "hdbscan"
            else:
                # Fallback for tiny or uniform corpora when auto clustering finds zero dense cores.
                k = n_clusters or max(2, min(6, len(entries) // 2))
                k = min(k, len(entries))
                labels = AgglomerativeClustering(
                    n_clusters=k, metric="cosine", linkage="average"
                ).fit_predict(matrix)
                chosen_method = "agglomerative"
        elif method == "kmeans":
            k = n_clusters or max(2, min(8, len(entries) // 2))
            k = min(k, len(entries))
            labels = KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(matrix)
            chosen_method = "kmeans"
        else:
            k = n_clusters or max(2, min(8, len(entries) // 2))
            k = min(k, len(entries))
            labels = AgglomerativeClustering(
                n_clusters=k, metric="cosine", linkage="average"
            ).fit_predict(matrix)
            chosen_method = "agglomerative"

        kw_map = _extract_cluster_keywords(entries, labels, top_k=4)
        grouped: dict[int, list[DocumentVectorEntry]] = {}
        unclustered: list[FileRecord] = []

        for entry, raw_lbl in zip(entries, labels.tolist()):
            lbl = int(raw_lbl)
            if lbl == -1:
                unclustered.append(entry.file)
            else:
                grouped.setdefault(lbl, []).append(entry)

        used_llm_any = False
        used_names: set[str] = set()
        topics_payload: list[tuple[str, str, Sequence[str], Sequence[tuple[int, float]]]] = []
        files_by_topic_order: list[list[FileRecord]] = []

        for cid, members in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
            kws = kw_map.get(cid, [])
            label, used_llm = self._name_cluster(kws, members, use_llm_naming=use_llm_naming)
            used_llm_any = used_llm_any or used_llm

            # Disambiguate colliding folder names cleanly.
            unique_label = label
            suffix = 2
            while unique_label.casefold() in used_names:
                unique_label = f"{label} ({suffix})"
                suffix += 1
            used_names.add(unique_label.casefold())

            # Confidence = cosine similarity of each member to its cluster centroid.
            centroid = np.vstack([m.doc_vector for m in members]).mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-12:
                centroid = centroid / c_norm

            member_tuples: list[tuple[int, float]] = []
            member_files: list[FileRecord] = []
            for m in members:
                conf = float(np.clip(np.dot(m.doc_vector, centroid), 0.0, 1.0))
                member_tuples.append((m.file.id, conf))
                member_files.append(m.file)

            topics_payload.append((unique_label, chosen_method, kws, member_tuples))
            files_by_topic_order.append(member_files)

        stored_topics = self.store.replace_virtual_topics(topics_payload)
        collections = [
            TopicCollection(topic=rec, files=flist)
            for rec, flist in zip(stored_topics, files_by_topic_order)
        ]

        return TopicOrganizationReport(
            collections=collections,
            unclustered_files=unclustered,
            method_used=chosen_method,
            used_llm_naming=used_llm_any,
        )

    def plan_physical_organization(
        self,
        target_base_dir: str | Path,
        *,
        topic_ids: Sequence[int] | None = None,
    ) -> OrganizationPlan:
        """Build a previewable physical move plan inside PathGuard without modifying disk."""
        validated_base = self.path_guard.validate_path(
            target_base_dir,
            must_exist=False,
            allow_dir=True,
            allow_file=False,
        )
        topics = self.store.list_virtual_topics()
        if topic_ids is not None:
            allowed_ids = {int(tid) for tid in topic_ids}
            topics = [t for t in topics if t.id in allowed_ids]

        dirs_to_create: list[Path] = []
        seen_dirs: set[Path] = set()
        if not validated_base.exists():
            dirs_to_create.append(validated_base)
            seen_dirs.add(validated_base)

        planned_moves: list[PlannedMove] = []
        skipped: list[tuple[Path, Path, str]] = []
        planned_dests: set[str] = set()

        for topic in topics:
            folder_name = sanitize_folder_name(topic.name)
            topic_dir = self.path_guard.validate_path(
                validated_base / folder_name,
                must_exist=False,
                allow_dir=True,
                allow_file=False,
                allow_root_itself=False,
            )
            if not topic_dir.exists() and topic_dir not in seen_dirs:
                dirs_to_create.append(topic_dir)
                seen_dirs.add(topic_dir)

            for frec in self.store.get_files_in_topic(topic.id):
                src = self.path_guard.validate_path(
                    frec.path,
                    must_exist=True,
                    allow_dir=False,
                    allow_file=True,
                    allow_root_itself=False,
                )
                dst = self.path_guard.validate_path(
                    topic_dir / src.name,
                    must_exist=False,
                    allow_dir=False,
                    allow_file=True,
                    allow_root_itself=False,
                )
                if src == dst:
                    continue
                dst_key = str(dst).casefold()
                if dst.exists() or dst_key in planned_dests:
                    skipped.append((src, dst, "Destination file already exists or collides."))
                    continue

                planned_dests.add(dst_key)
                planned_moves.append(
                    PlannedMove(
                        file_id=frec.id,
                        filename=frec.filename,
                        topic_name=topic.name,
                        source_path=src,
                        destination_path=dst,
                    )
                )

        return OrganizationPlan(
            target_base_dir=validated_base,
            directories_to_create=dirs_to_create,
            planned_moves=planned_moves,
            skipped_collisions=skipped,
        )

    async def execute_organization_plan(
        self,
        plan: OrganizationPlan,
        mcp_client: FilesystemMCPClient,
        *,
        reason: str = "Approved topic organization",
    ) -> OrganizationExecutionResult:
        """Execute an explicitly approved OrganizationPlan via MCP and sync SQLite paths."""
        dirs_created = 0
        files_moved = 0
        failures: list[str] = []

        async with mcp_client.session() as session:
            for directory in plan.directories_to_create:
                if directory.exists():
                    continue
                try:
                    await session.create_directory(directory, reason=reason)
                    dirs_created += 1
                except Exception as exc:
                    failures.append(f"create_directory {directory}: {exc}")
                    return OrganizationExecutionResult(
                        directories_created=dirs_created,
                        files_moved=files_moved,
                        failures=failures,
                    )

            for move in plan.planned_moves:
                try:
                    await session.move_file(
                        move.source_path, move.destination_path, reason=reason
                    )
                    # Reconcile SQLite path + FTS5 filename without re-embedding!
                    st = move.destination_path.stat()
                    root_id = self._find_root_id_for_path(move.destination_path)
                    self.store.reattach_moved_file(
                        file_id=move.file_id,
                        root_id=root_id,
                        new_path=move.destination_path,
                        mtime_ns=int(st.st_mtime_ns),
                        run_id=0,
                    )
                    files_moved += 1
                except Exception as exc:
                    failures.append(f"move {move.source_path} -> {move.destination_path}: {exc}")

        return OrganizationExecutionResult(
            directories_created=dirs_created,
            files_moved=files_moved,
            failures=failures,
        )

    def _find_root_id_for_path(self, path: Path) -> int:
        resolved = path.resolve()
        for root in self.path_guard.approved_roots:
            if resolved.is_relative_to(root):
                return self.store.ensure_root(root)
        raise ValueError(f"Destination path {resolved} has no matching approved root.")
