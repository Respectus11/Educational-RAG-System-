"""Multi-format document loading and structure-aware recursive chunking."""

from pathlib import Path
from pypdf import PdfReader

from rag.models import Chunk, Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def load_documents(docs_dir: Path | str) -> list[Document]:
    """Load all supported (.txt, .md, .pdf) documents recursively from docs_dir."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Documents directory not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel_source = path.relative_to(root).as_posix()
        documents.extend(_load_single_file(path, rel_source))
    return documents


def _load_single_file(path: Path, rel_source: str) -> list[Document]:
    """Read a single file into one or more Document objects (per-page for PDFs)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(text=text, source=rel_source, metadata={"page": page_num}))
        return docs

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [Document(text=text, source=rel_source, metadata={})]


def split_text_recursive(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split text into overlapping chunks while respecting natural boundaries.

    Tries coarser separators first (paragraphs -> lines -> sentences -> words)
    and merges small adjacent segments up to `chunk_size`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces = _recursive_split(cleaned, chunk_size, separators)
    return _merge_with_overlap(pieces, chunk_size, chunk_overlap)


def _recursive_split(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Break oversized text into atomic pieces <= chunk_size using separator hierarchy."""
    if len(text) <= chunk_size:
        return [text]

    for idx, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        result: list[str] = []
        remaining_seps = separators[idx + 1 :]
        for i, part in enumerate(parts):
            piece = part if i == len(parts) - 1 else part + sep
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) <= chunk_size:
                result.append(piece)
            elif remaining_seps:
                result.extend(_recursive_split(piece, chunk_size, remaining_seps))
            else:
                result.extend(_hard_slice(piece, chunk_size))
        if result:
            return result

    return _hard_slice(text, chunk_size)


def _hard_slice(text: str, chunk_size: int) -> list[str]:
    """Fallback fixed-width slice when no separator can split an oversized token."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _merge_with_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack atomic pieces into chunks of at most chunk_size, carrying tail overlap."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-chunk_overlap:].lstrip() if chunk_overlap > 0 else ""
            # Avoid starting overlap mid-word when possible
            if " " in tail and len(tail) == chunk_overlap:
                tail = tail.split(" ", 1)[1]
            candidate_with_tail = f"{tail} {piece}".strip() if tail else piece
            current = candidate_with_tail if len(candidate_with_tail) <= chunk_size else piece
        else:
            current = piece

    if current:
        chunks.append(current)
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Convert a list of Documents into indexed Chunks with unique IDs."""
    all_chunks: list[Chunk] = []
    per_source_counter: dict[str, int] = {}

    for doc in documents:
        pieces = split_text_recursive(doc.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            idx = per_source_counter.get(doc.source, 0)
            per_source_counter[doc.source] = idx + 1
            all_chunks.append(
                Chunk(
                    chunk_id=f"{doc.source}#{idx}",
                    text=piece,
                    source=doc.source,
                    chunk_index=idx,
                    metadata=dict(doc.metadata),
                )
            )
    return all_chunks
