"""Filemind Streamlit prototype UI (Milestone 6).

Run with:
    .\\.venv\\Scripts\\python.exe -m streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when Streamlit runs the script directly.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.core.approval import ApprovalDeniedError
from app.core.path_guard import PathSecurityError
from app.ui.service import WorkspaceService


@st.cache_resource
def get_workspace_service() -> WorkspaceService:
    """Keep one shared WorkspaceService across Streamlit widget reruns."""
    return WorkspaceService.from_default_config()


def _render_sidebar(service: WorkspaceService) -> None:
    st.sidebar.title("Filemind")
    st.sidebar.caption("Local-first AI file discovery & knowledge agent")

    # Safety mode badge & toggle
    ro_current = service.approval_gate.read_only
    read_only_toggle = st.sidebar.toggle(
        "Read-Only Safety Mode (Recommended)",
        value=ro_current,
        help="When enabled, all file moves, edits, copies, and Recycle Bin deletions are blocked.",
    )
    if read_only_toggle != ro_current:
        service.set_read_only(read_only_toggle)
        st.rerun()

    if service.approval_gate.read_only:
        st.sidebar.success("Policy: READ-ONLY")
    else:
        st.sidebar.warning("Policy: APPROVAL-GATED WRITES")

    st.sidebar.divider()
    st.sidebar.subheader("Approved Folders")

    current_roots = [str(r) for r in service.approved_roots]
    if current_roots:
        for idx, root in enumerate(current_roots):
            col1, col2 = st.sidebar.columns([5, 1])
            col1.code(root, language=None)
            if col2.button("X", key=f"rm_root_{idx}", help="Remove folder from approved roots"):
                updated = [r for i, r in enumerate(current_roots) if i != idx]
                service.configure_workspace(updated, read_only=service.approval_gate.read_only)
                st.rerun()
    else:
        st.sidebar.info("No approved folders configured yet.")

    with st.sidebar.form("add_folder_form", clear_on_submit=True):
        new_root = st.text_input("Add folder path", placeholder=r"C:\Users\...\Notes")
        add_sample = st.checkbox("Use built-in sample_corpus", value=False)
        submitted = st.form_submit_button("Approve Folder")
        if submitted:
            candidate = (
                str((_PROJECT_ROOT / "tests" / "fixtures" / "sample_corpus").resolve())
                if add_sample
                else new_root.strip()
            )
            if candidate:
                try:
                    updated = list(dict.fromkeys([*current_roots, candidate]))
                    service.configure_workspace(updated, read_only=service.approval_gate.read_only)
                    st.rerun()
                except PathSecurityError as exc:
                    st.sidebar.error(str(exc))

    st.sidebar.divider()
    st.sidebar.subheader("Indexing & Live Sync")

    snap = service.get_index_snapshot()
    col_start, col_pause = st.sidebar.columns(2)
    if col_start.button("Start / Resume", disabled=snap.running or not current_roots):
        service.start_indexing(background=True)
        st.rerun()
    if col_pause.button("Pause", disabled=not snap.running):
        service.pause_indexing()
        st.rerun()

    watching_now = service.watcher is not None and service.watcher.is_running
    watch_toggle = st.sidebar.toggle(
        "Live Watchdog Sync",
        value=watching_now,
        disabled=not current_roots,
    )
    if watch_toggle != watching_now:
        service.set_watcher_enabled(watch_toggle)
        st.rerun()

    stats = service.get_stats()
    st.sidebar.metric("Indexed Files", stats.indexed_files)
    st.sidebar.metric("Chunks / Vectors", f"{stats.total_chunks} ({stats.total_chunks - stats.pending_embeddings} embedded)")
    st.sidebar.caption(
        f"Job status: `{snap.status}` | Scanned: {snap.files_scanned} | "
        f"Failed: {stats.failed_files} | Needs OCR: {stats.needs_ocr_files}"
    )
    if snap.running:
        st.sidebar.progress(0.5, text=f"Processing: {snap.current_path or '...'}")

    ollama_ok = service.llm_client.is_available()
    st.sidebar.caption(
        f"Ollama (`{service.cfg.llm.model}`): {'ONLINE' if ollama_ok else 'OFFLINE (retrieval fallback)'}"
    )


def _render_chat_tab(service: WorkspaceService) -> None:
    st.subheader("Conversational File Discovery")

    for msg in service.orchestrator.state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Show explicit approval confirmation banner when a mutation or org plan is pending.
    pending_act = service.orchestrator.state.pending_action
    pending_org = service.orchestrator.state.pending_organization_plan
    if pending_act is not None or pending_org is not None:
        with st.container(border=True):
            st.warning("Explicit Confirmation Required")
            if pending_act is not None:
                st.write(f"**Operation:** `{pending_act.operation}`")
                st.write(f"**Source:** `{pending_act.source_path}`")
                if pending_act.destination_path:
                    st.write(f"**Destination:** `{pending_act.destination_path}`")
            elif pending_org is not None:
                st.write(
                    f"**Organize Topics Into:** `{pending_org.target_base_dir}` "
                    f"({len(pending_org.planned_moves)} file moves)"
                )
            c1, c2 = st.columns(2)
            if c1.button("Approve & Execute", type="primary", key="chat_confirm_btn"):
                resp = service.chat("confirm")
                st.session_state["last_chat_resp"] = resp
                st.rerun()
            if c2.button("Cancel", key="chat_cancel_btn"):
                resp = service.chat("cancel")
                st.session_state["last_chat_resp"] = resp
                st.rerun()

    prompt = st.chat_input("Ask Filemind (e.g., 'Find PDFs about DBMS', 'Open the second one')...")
    if prompt:
        resp = service.chat(prompt)
        st.session_state["last_chat_resp"] = resp
        st.rerun()

    last_resp = st.session_state.get("last_chat_resp")
    if last_resp and last_resp.previews:
        with st.expander("Document Preview from Last Turn", expanded=True):
            prev = last_resp.previews[0]
            st.caption(f"{prev.filename} | {prev.section_label or 'Excerpt'}")
            st.text(prev.content)


def _render_search_tab(service: WorkspaceService) -> None:
    st.subheader("Hybrid Search & Document Previews")
    c_query, c_mode, c_rerank = st.columns([4, 1.5, 1.5])
    query = c_query.text_input("Search query", placeholder="e.g., embeddings, RAG architecture, DBMS")
    mode = c_mode.selectbox("Mode", ["hybrid", "keyword", "semantic"])
    use_rerank = c_rerank.checkbox("Cross-Encoder Rerank", value=False)
    ext_filter = st.multiselect(
        "Filter file types",
        [".pdf", ".docx", ".pptx", ".xlsx", ".md", ".txt", ".py"],
    )

    if query.strip():
        results = service.search(
            query,
            mode=mode,  # type: ignore[arg-type]
            extensions=ext_filter,
            use_reranker=use_rerank,
            limit=10,
        )
        st.session_state["search_results"] = results

    results = st.session_state.get("search_results", [])
    col_list, col_preview = st.columns([1.2, 1])

    with col_list:
        if not results:
            st.info("Enter a query above to search indexed documents.")
        for idx, hit in enumerate(results, start=1):
            with st.container(border=True):
                sec = f" | {hit.page_or_section}" if hit.page_or_section else ""
                st.markdown(f"**[{idx}] {hit.filename}** (`{hit.ext}`{sec})")
                st.caption(f"{hit.path} | score={hit.score:.4f}")
                st.write(hit.snippet)
                b1, b2 = st.columns(2)
                if b1.button("Preview", key=f"prev_{idx}_{hit.chunk_id}"):
                    st.session_state["selected_preview"] = (hit.path, hit.page_or_section)
                if b2.button("Open in Windows", key=f"open_{idx}_{hit.chunk_id}"):
                    try:
                        res = service.open_document(hit.path, section_label=hit.page_or_section)
                        if res.opened:
                            st.success(res.message)
                        else:
                            st.error(res.message)
                    except PathSecurityError as exc:
                        st.error(str(exc))

    with col_preview:
        selected = st.session_state.get("selected_preview")
        if selected:
            target_path, sec_label = selected
            try:
                prev = service.preview_document(target_path, section_label=sec_label)
                st.markdown(f"**Preview: {prev.filename}** ({prev.section_label or 'Document'})")
                st.text_area("Excerpt", value=prev.content, height=420, disabled=True)
            except PathSecurityError as exc:
                st.error(str(exc))
        else:
            st.info("Select 'Preview' on any result to inspect its text or PDF page.")


def _render_duplicates_tab(service: WorkspaceService) -> None:
    st.subheader("Duplicate & Similar Document Detection")
    if st.button("Scan Index for Duplicates & Similar Documents"):
        exact, similar = service.get_duplicates()
        st.session_state["dup_exact"] = exact
        st.session_state["dup_similar"] = similar

    exact = st.session_state.get("dup_exact")
    similar = st.session_state.get("dup_similar")

    if exact is not None:
        st.markdown(
            f"#### Exact SHA-256 Duplicates — {len(exact.groups)} group(s), "
            f"{exact.total_reclaimable_bytes:,} reclaimable bytes"
        )
        if not exact.groups:
            st.success("No exact duplicates found.")
        for g_idx, grp in enumerate(exact.groups, start=1):
            with st.expander(f"Group {g_idx} — {len(grp.files)} identical files ({grp.file_size_bytes:,} bytes each)"):
                for f_idx, f in enumerate(grp.files):
                    c1, c2 = st.columns([4, 1])
                    c1.code(f.path, language=None)
                    if not service.approval_gate.read_only:
                        if c2.button("Move to Recycle Bin", key=f"trash_dup_{g_idx}_{f_idx}"):
                            st.session_state["confirm_trash_path"] = f.path

        confirm_path = st.session_state.get("confirm_trash_path")
        if confirm_path:
            st.warning(f"Confirm moving duplicate `{confirm_path}` to Windows Recycle Bin?")
            c_ok, c_no = st.columns(2)
            if c_ok.button("Confirm Move to Recycle Bin", type="primary"):
                try:
                    service.safe_delete_with_confirmation(confirm_path, reason="UI duplicate cleanup")
                    st.session_state.pop("confirm_trash_path", None)
                    st.success("Moved to Recycle Bin.")
                    st.rerun()
                except (ApprovalDeniedError, PathSecurityError) as exc:
                    st.error(str(exc))
            if c_no.button("Cancel Cleanup"):
                st.session_state.pop("confirm_trash_path", None)
                st.rerun()

    if similar is not None:
        st.markdown(f"#### Semantically Similar Documents ({len(similar)} pair(s))")
        if not similar:
            st.info("No high-similarity pairs found.")
        for pair in similar:
            with st.expander(
                f"{pair.file_a.filename} <-> {pair.file_b.filename} (similarity={pair.doc_similarity:.2f})"
            ):
                st.caption(f"Common terms: {', '.join(pair.common_topics) or 'semantic overlap'}")
                for ov in pair.overlapping_sections:
                    st.write(f"- **Overlap ({ov.similarity:.2f})** [{ov.section_a or 'chunk'} vs {ov.section_b or 'chunk'}]: {ov.snippet_a}")


def _render_topics_tab(service: WorkspaceService) -> None:
    st.subheader("Virtual Topic Collections & Approval-Gated Organization")
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    method = c1.selectbox("Clustering Method", ["auto", "hdbscan", "kmeans", "agglomerative"])
    k_val = c2.number_input("Clusters (KMeans/Agglom)", min_value=2, max_value=20, value=3)
    use_llm = c3.checkbox("Use Qwen 2.5 for Topic Labels", value=True)

    if st.button("Build Virtual Topic Collections (No Disk Moves)"):
        report = service.build_virtual_topics(
            method=method,  # type: ignore[arg-type]
            n_clusters=int(k_val),
            use_llm_naming=use_llm,
        )
        st.session_state["topic_report"] = report

    topics = service.store.list_virtual_topics()
    if topics:
        for t in topics:
            with st.expander(f"{t.name} ({t.doc_count} file(s) | method={t.method})"):
                st.caption(f"Keywords: {', '.join(t.keywords) if t.keywords else 'n/a'}")
                for frec in service.store.get_files_in_topic(t.id):
                    st.write(f"- **{frec.filename}** — `{frec.path}`")
    else:
        st.info("Click 'Build Virtual Topic Collections' to cluster indexed documents safely in SQLite.")

    st.divider()
    st.markdown("#### Optional Physical Organization (Requires Approval)")
    if service.approval_gate.read_only:
        st.info("Read-Only mode is active. Disable Read-Only mode in the sidebar to preview/approve physical folder moves.")
    elif topics:
        default_target = str(service.approved_roots[0] / "organized_topics") if service.approved_roots else ""
        target_dir = st.text_input("Target base directory inside approved roots", value=default_target)
        if st.button("Preview Physical Move Plan"):
            try:
                plan = service.plan_topic_moves(target_dir)
                st.session_state["ui_org_plan"] = plan
            except PathSecurityError as exc:
                st.error(str(exc))

        plan = st.session_state.get("ui_org_plan")
        if plan is not None:
            st.write(f"Planned directories: {len(plan.directories_to_create)} | Planned moves: {len(plan.planned_moves)}")
            for mv in plan.planned_moves[:20]:
                st.write(f"- `[{mv.topic_name}]` `{mv.source_path}` -> `{mv.destination_path}`")
            b1, b2 = st.columns(2)
            if b1.button("Approve & Move Files via MCP", type="primary"):
                res = service.execute_topic_moves_with_confirmation(plan)
                st.session_state.pop("ui_org_plan", None)
                st.success(f"Created {res.directories_created} directories, moved {res.files_moved} files.")
                if res.failures:
                    st.error("\n".join(res.failures))
                st.rerun()
            if b2.button("Discard Plan"):
                st.session_state.pop("ui_org_plan", None)
                st.rerun()


def _render_health_audit_tab(service: WorkspaceService) -> None:
    st.subheader("Folder Profiler, Failed Files & Security Audit Log")

    st.markdown("#### Dry-Run Folder Inventory Profiler (Read-Only)")
    if st.button("Profile Approved Folders (No Content Reads)", disabled=not service.approved_roots):
        st.session_state["profile_report"] = service.profile_workspace()
    profile = st.session_state.get("profile_report")
    if profile is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Files Seen", f"{profile.total_files_seen:,}")
        m2.metric("Indexable Supported", f"{profile.supported_files:,}")
        m3.metric("Skipped Unsupported", f"{profile.unsupported_files:,}")
        m4.metric("Est. Vectors (float16)", f"~{profile.estimated_vectors_f16_mb} MB")
        st.caption(
            f"Oversized skipped: {profile.oversized_supported_files:,} | "
            f"Cloud placeholders: {profile.cloud_placeholder_files:,} | "
            f"Blocked dirs skipped: {profile.total_dirs_blocked:,}"
        )

    st.divider()
    failed = service.get_failed_files()
    st.markdown(f"#### Flagged Files ({len(failed)})")
    if failed:
        if st.button("Retry Failed Files"):
            service.start_indexing(background=True, force_retry_failed=True)
            st.rerun()
        for f in failed:
            st.write(f"- `[{f.status}]` **{f.filename}** (retries={f.retry_count}): {f.error_message or ''} — `{f.path}`")
    else:
        st.success("No failed or OCR-pending files.")

    st.divider()
    st.markdown("#### Recent Security Audit Log")
    entries = service.get_audit_entries(limit=30)
    if entries:
        rows = [
            {
                "Time (UTC)": e.timestamp_utc,
                "Actor": e.actor,
                "Operation": e.operation,
                "Approval": e.approval_status,
                "Outcome": e.outcome,
                "Source": e.source_path,
                "Destination": e.destination_path or "",
            }
            for e in entries
        ]
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No audit entries recorded yet.")


def main() -> None:
    st.set_page_config(page_title="Filemind — Local AI File Agent", layout="wide")
    service = get_workspace_service()
    _render_sidebar(service)

    tabs = st.tabs(["Chat", "Search & Previews", "Duplicates & Similar", "Topics & Organize", "Health & Audit"])
    with tabs[0]:
        _render_chat_tab(service)
    with tabs[1]:
        _render_search_tab(service)
    with tabs[2]:
        _render_duplicates_tab(service)
    with tabs[3]:
        _render_topics_tab(service)
    with tabs[4]:
        _render_health_audit_tab(service)


if __name__ == "__main__":
    main()
