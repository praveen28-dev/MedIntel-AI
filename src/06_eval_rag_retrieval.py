"""Step 06: Evaluate FAISS RAG retrieval quality (Recall@1, Recall@3, Recall@5, MRR)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from utils import ensure_dir, load_config, load_json, load_jsonl, save_json, setup_logger

logger = setup_logger("06_eval_rag_retrieval")


def is_chunk_relevant(chunk: Dict[str, Any], qa_item: Dict[str, Any]) -> bool:
    """Check whether a retrieved chunk satisfies source and keyword relevance criteria."""
    text_lower = chunk["text"].lower()
    src_lower = chunk["source_file"].lower()

    expected_src = qa_item.get("expected_source_substring", "").lower()
    if expected_src and expected_src not in src_lower:
        return False

    keywords = [kw.lower() for kw in qa_item.get("expected_keywords", [])]
    if not keywords:
        return True
    hits = sum(1 for kw in keywords if kw in text_lower)
    needed = max(1, min(2, len(keywords)))
    return hits >= needed


def evaluate_rag_retrieval(cfg: Dict[str, Any], k_max: int = 5) -> Dict[str, Any]:
    """Benchmark FAISS guideline retrieval against retrieval_qa.json."""
    import faiss
    from sentence_transformers import SentenceTransformer

    index = faiss.read_index(str(cfg["paths"]["faiss_index_path"]))
    chunks = load_jsonl(cfg["paths"]["chunks_metadata_path"])
    qa_items = load_json(cfg["paths"]["retrieval_qa_json"])

    encoder = SentenceTransformer(cfg["rag"]["embedding_model"])
    queries = [item["query"] for item in qa_items]
    q_embs = np.asarray(encoder.encode(queries, normalize_embeddings=True), dtype=np.float32)

    scores, indices = index.search(q_embs, k_max)

    recalls = {1: 0, 3: 0, 5: 0}
    mrr_sum = 0.0
    per_query: List[Dict[str, Any]] = []

    for i, qa_item in enumerate(qa_items):
        retrieved_chunks = [chunks[idx] for idx in indices[i] if 0 <= idx < len(chunks)]
        first_rel_rank = None
        for rank_idx, ch in enumerate(retrieved_chunks, start=1):
            if is_chunk_relevant(ch, qa_item):
                first_rel_rank = rank_idx
                break

        for k in recalls:
            if first_rel_rank is not None and first_rel_rank <= k:
                recalls[k] += 1
        if first_rel_rank is not None:
            mrr_sum += 1.0 / first_rel_rank

        per_query.append({
            "id": qa_item["id"],
            "query": qa_item["query"],
            "first_relevant_rank": first_rel_rank,
            "top_sources": [f"{c['source_file']}:p{c['page_number']}" for c in retrieved_chunks],
        })

    n = max(1, len(qa_items))
    metrics = {
        "num_queries": len(qa_items),
        "recall_at_1": recalls[1] / n,
        "recall_at_3": recalls[3] / n,
        "recall_at_5": recalls[5] / n,
        "mrr_at_5": mrr_sum / n,
        "details": per_query,
    }

    out_path = ensure_dir(cfg["paths"]["tables_dir"]) / "rag_retrieval_metrics.json"
    save_json(metrics, out_path)
    logger.info(
        f"RAG Retrieval (N={len(qa_items)}): R@1={metrics['recall_at_1']:.3f}, "
        f"R@3={metrics['recall_at_3']:.3f}, R@5={metrics['recall_at_5']:.3f}, MRR@5={metrics['mrr_at_5']:.3f}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FAISS guideline retrieval quality.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate_rag_retrieval(cfg)


if __name__ == "__main__":
    main()
