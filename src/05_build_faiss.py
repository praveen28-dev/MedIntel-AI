"""Step 05: Parse official WHO & NIA-AA guideline PDFs, chunk, embed, and build FAISS index."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from utils import ensure_dir, load_config, save_json, save_jsonl, setup_logger

logger = setup_logger("05_build_faiss")


def extract_pages_from_pdf(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from a PDF using pypdf, PyPDF2, or PyMuPDF."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except ImportError:
        pass

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        return [(i + 1, page.get_text("text") or "") for i, page in enumerate(doc)]
    except ImportError:
        pass

    from PyPDF2 import PdfReader

    reader = PdfReader(str(pdf_path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_text_words(text: str, chunk_size: int = 350, overlap: int = 50) -> List[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def load_guideline_chunks(
    guidelines_dir: Path,
    chunk_size_words: int = 350,
    chunk_overlap_words: int = 50,
) -> List[Dict[str, Any]]:
    """Parse all PDF (or TXT/MD) guideline documents into page-attributed chunks."""
    if not guidelines_dir.exists():
        raise FileNotFoundError(f"Guidelines directory not found: {guidelines_dir}")

    doc_files = sorted(
        list(guidelines_dir.glob("*.pdf"))
        + list(guidelines_dir.glob("*.txt"))
        + list(guidelines_dir.glob("*.md"))
    )
    # Exclude README.md helper file
    doc_files = [p for p in doc_files if p.name.lower() != "readme.md"]
    if not doc_files:
        raise RuntimeError(
            f"No guideline PDFs found in '{guidelines_dir}'. "
            "See data/guidelines/README.md to download official WHO and NIA-AA PDFs."
        )

    all_chunks: List[Dict[str, Any]] = []
    for doc_path in doc_files:
        if doc_path.suffix.lower() == ".pdf":
            pages = extract_pages_from_pdf(doc_path)
        else:
            pages = [(1, doc_path.read_text(encoding="utf-8"))]

        for page_num, raw_text in pages:
            cleaned = " ".join(raw_text.split())
            if len(cleaned) < 40:
                continue
            page_chunks = chunk_text_words(cleaned, chunk_size=chunk_size_words, overlap=chunk_overlap_words)
            for idx_in_page, c_text in enumerate(page_chunks):
                all_chunks.append({
                    "chunk_id": f"{doc_path.stem}_p{page_num}_{idx_in_page}",
                    "source_file": doc_path.name,
                    "page_number": int(page_num),
                    "text": c_text,
                })

    return all_chunks


def build_faiss_index(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Embed guideline chunks and write FAISS index + metadata JSONL."""
    import faiss
    from sentence_transformers import SentenceTransformer

    rag_cfg = cfg["rag"]
    guidelines_dir = Path(cfg["paths"]["guidelines_dir"])
    index_path = Path(cfg["paths"]["faiss_index_path"])
    chunks_path = Path(cfg["paths"]["chunks_metadata_path"])
    ensure_dir(index_path.parent)

    chunks = load_guideline_chunks(
        guidelines_dir,
        chunk_size_words=int(rag_cfg.get("chunk_size_words", 350)),
        chunk_overlap_words=int(rag_cfg.get("chunk_overlap_words", 50)),
    )
    logger.info(f"Extracted {len(chunks)} chunks from {guidelines_dir}")

    emb_model_name = rag_cfg["embedding_model"]
    logger.info(f"Loading embedding model: {emb_model_name}")
    encoder = SentenceTransformer(emb_model_name)
    texts = [c["text"] for c in chunks]
    embeddings = encoder.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    emb_np = np.asarray(embeddings, dtype=np.float32)

    dim = emb_np.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb_np)

    faiss.write_index(index, str(index_path))
    save_jsonl(chunks, chunks_path)

    stats = {
        "embedding_model": emb_model_name,
        "embedding_dim": int(dim),
        "num_chunks": int(len(chunks)),
        "index_path": str(index_path.as_posix()),
        "chunks_metadata_path": str(chunks_path.as_posix()),
    }
    save_json(stats, index_path.parent / "index_stats.json")
    logger.info(f"Saved FAISS index ({index.ntotal} vectors, dim={dim}) to {index_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS vector index from WHO & NIA-AA PDFs.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    build_faiss_index(cfg)


if __name__ == "__main__":
    main()
