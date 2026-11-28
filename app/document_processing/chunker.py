"""Section-aware overlapping text chunker preserving page/slide/heading provenance."""

from __future__ import annotations

from app.document_processing.models import DocumentChunk, ExtractedDocument


def _choose_split_end(text: str, start: int, target_end: int) -> int:
    """Prefer paragraph, line, sentence, or whitespace boundaries before hard-cutting."""
    if target_end >= len(text):
        return len(text)

    min_split = start + max(1, (target_end - start) // 2)
    window = text[min_split:target_end]
    for separator in ("\n\n", "\n", ". ", " "):
        rel_idx = window.rfind(separator)
        if rel_idx != -1:
            return min_split + rel_idx + len(separator)
    return target_end


class SectionAwareChunker:
    """Splits extracted document segments into overlapping character windows."""

    def __init__(self, chunk_size_chars: int = 1600, chunk_overlap_chars: int = 200) -> None:
        if chunk_size_chars <= 0:
            raise ValueError("chunk_size_chars must be positive.")
        if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
            raise ValueError("chunk_overlap_chars must satisfy 0 <= overlap < chunk_size_chars.")
        self.chunk_size_chars = chunk_size_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    def chunk_document(self, extracted: ExtractedDocument) -> list[DocumentChunk]:
        """Chunk each ExtractedSegment separately so provenance never blurs across sections."""
        chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for segment in extracted.segments:
            text = segment.text
            n = len(text)
            if n == 0:
                continue

            start = 0
            while start < n:
                raw_end = min(start + self.chunk_size_chars, n)
                end = _choose_split_end(text, start, raw_end)
                piece = text[start:end].strip()
                if piece:
                    chunks.append(
                        DocumentChunk(
                            chunk_index=chunk_idx,
                            page_or_section=segment.section_label,
                            char_start=start,
                            char_end=end,
                            text=piece,
                        )
                    )
                    chunk_idx += 1

                if end >= n:
                    break

                # Guarantee strictly forward progress even if whitespace trimming shifts bounds.
                next_start = max(start + 1, end - self.chunk_overlap_chars)
                start = next_start

        return chunks
