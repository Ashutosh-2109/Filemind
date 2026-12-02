"""Interactive CLI harness for testing Filemind end-to-end on approved folders."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.agent.llm_client import OllamaClient
from app.agent.orchestrator import AgentOrchestrator
from app.core.approval import ApprovalGate
from app.core.audit_log import AuditLogger
from app.core.config import FilemindConfig, load_config
from app.core.path_guard import PathGuard
from app.filesystem.local_ops import LocalFilesystemOps
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer
from app.mcp.client import FilesystemMCPClient
from app.retrieval.embeddings import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore


def build_orchestrator(
    cfg: FilemindConfig,
    *,
    approved_roots_override: list[str] | None = None,
) -> tuple[AgentOrchestrator, IncrementalIndexer, VectorIndexSynchronizer]:
    """Assemble Filemind's full Milestone 1-4 runtime stack from config."""
    roots = approved_roots_override or list(cfg.approved_roots)
    path_guard = PathGuard(
        roots,
        blocked_dir_names=cfg.security.blocked_dir_names,
        blocked_open_extensions=cfg.security.blocked_open_extensions,
        allow_drive_roots=cfg.security.allow_drive_roots,
    )

    db_path = cfg.resolve_storage_path(cfg.storage.database_path)
    vec_dir = cfg.resolve_storage_path(cfg.storage.vector_store_dir)

    audit_logger = AuditLogger(db_path)
    approval_gate = ApprovalGate(audit_logger, read_only=cfg.security.read_only)
    local_ops = LocalFilesystemOps(path_guard, approval_gate, audit_logger)
    mcp_client = FilesystemMCPClient(
        path_guard,
        approval_gate,
        cfg.mcp,
        project_root=cfg.project_root,
    )

    store = IndexStore(db_path)
    indexer = IncrementalIndexer(
        store,
        path_guard,
        config=cfg.indexing,
        checkpoint_batch_size=cfg.indexing.checkpoint_batch_size,
    )
    embedder = SentenceTransformerEmbedder(
        cfg.retrieval.embedding_model,
        dimension=cfg.retrieval.embedding_dim,
        batch_size=cfg.indexing.embed_batch_size,
    )
    vector_store = NumpyVectorStore(
        vec_dir,
        dimension=cfg.retrieval.embedding_dim,
        model_name=cfg.retrieval.embedding_model,
        dtype=cfg.retrieval.vector_dtype,
    )
    syncer = VectorIndexSynchronizer(store, vector_store, embedder)
    reranker = (
        CrossEncoderReranker(cfg.retrieval.reranker_model)
        if cfg.retrieval.use_reranker
        else None
    )
    retriever = HybridRetriever(
        store,
        FTSKeywordSearcher(store),
        vector_store,
        embedder,
        reranker=reranker,
        min_semantic_score=cfg.retrieval.min_semantic_score,
        min_rerank_score=cfg.retrieval.min_rerank_score,
    )
    llm_client = OllamaClient(cfg.llm)

    orchestrator = AgentOrchestrator(
        store=store,
        retriever=retriever,
        path_guard=path_guard,
        approval_gate=approval_gate,
        local_ops=local_ops,
        mcp_client=mcp_client,
        llm_client=llm_client,
        default_search_limit=cfg.retrieval.default_top_k,
        max_search_limit=cfg.retrieval.max_top_k,
    )
    return orchestrator, indexer, syncer


def main() -> None:
    parser = argparse.ArgumentParser(description="Filemind interactive CLI (Milestone 4).")
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        help="Approved directory to index/search (defaults to config approved_roots or sample_corpus).",
    )
    parser.add_argument("--config", help="Optional path to YAML config file.")
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Use existing persistent SQLite/vector index without scanning on startup.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    roots = args.roots or list(cfg.approved_roots)
    if not roots:
        sample = cfg.project_root / "tests" / "fixtures" / "sample_corpus"
        roots = [str(sample)]
        print(f"[Filemind] No approved_roots configured; using sample corpus: {sample}")

    orchestrator, indexer, syncer = build_orchestrator(cfg, approved_roots_override=roots)
    if not args.skip_index:
        print("[Filemind] Running incremental index & vector sync...")
        idx_prog = indexer.index_all()
        vec_rep = syncer.sync(
            batch_size=cfg.indexing.sync_batch_size,
            save_every_batches=cfg.indexing.vector_save_interval_batches,
        )
        print(
            f"[Filemind] Indexed: {idx_prog.files_indexed}, Unchanged: {idx_prog.files_skipped_unchanged}, "
            f"Vectors added: {vec_rep.vectors_added}, Total vectors: {vec_rep.total_vectors}"
        )

    llm_ok = orchestrator.llm_client.is_available() if orchestrator.llm_client else False
    print(f"[Filemind] Local Ollama ({cfg.llm.model}): {'ONLINE' if llm_ok else 'OFFLINE (retrieval fallback active)'}")
    print("[Filemind] Type a question or command ('exit' to quit).\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Filemind.")
            break
        if user_input.casefold() in {"exit", "quit", ":q"}:
            break
        if not user_input:
            continue
        resp = orchestrator.handle_message_sync(user_input)
        print(f"\nFilemind [{resp.intent}]>\n{resp.reply}\n")


if __name__ == "__main__":
    main()
