"""Step 07: Llama-3 Clinical Analyst via Groq API (no_rag and with_rag ablation modes)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from utils import append_jsonl, ensure_dir, load_config, load_jsonl, set_seed, setup_logger

logger = setup_logger("07_llm_analyst")


def select_stratified_cases(df: pd.DataFrame, sample_size: Optional[int], seed: int = 42) -> pd.DataFrame:
    """Select a deterministic, class-stratified test subset (or full DataFrame if sample_size is None)."""
    if sample_size is None or sample_size >= len(df):
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    classes = sorted(df["y_true"].unique())
    per_cls = max(1, sample_size // len(classes))
    selected_indices: List[int] = []

    for c in classes:
        cls_idx = df.index[df["y_true"] == c].to_numpy()
        take = min(per_cls, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        selected_indices.extend(chosen.tolist())

    if len(selected_indices) < sample_size:
        remaining = list(set(df.index.tolist()) - set(selected_indices))
        extra = min(sample_size - len(selected_indices), len(remaining))
        if extra > 0:
            chosen_extra = rng.choice(remaining, size=extra, replace=False)
            selected_indices.extend(chosen_extra.tolist())

    return df.loc[sorted(selected_indices)[:sample_size]].reset_index(drop=True)


def format_guideline_block(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved FAISS chunks with source & page citations for the LLM prompt."""
    if not chunks:
        return "RETRIEVED CLINICAL GUIDELINES:\n(None provided in ungrounded no_rag baseline mode.)"
    lines = ["RETRIEVED CLINICAL GUIDELINES (cite as [Source, p.X]):"]
    for i, ch in enumerate(chunks, start=1):
        lines.append(f"[{i}] [{ch['source_file']}, p.{ch['page_number']}] {ch['text']}")
    return "\n".join(lines)


def call_groq_with_backoff(
    client: Any,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_retries: int = 4,
    base_sleep: float = 2.5,
) -> str:
    """Call Groq chat completions with exponential backoff for 429/transient errors."""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            wait_s = base_sleep * (2 ** attempt)
            logger.warning(f"Groq API attempt {attempt + 1}/{max_retries} failed ({exc}); sleeping {wait_s:.1f}s")
            time.sleep(wait_s)
    raise RuntimeError(f"Groq API call failed after {max_retries} attempts.")


def run_llm_analyst(
    cfg: Dict[str, Any],
    modes: List[str],
    seed: Optional[int] = None,
) -> None:
    """Generate clinical triage notes in no_rag and/or with_rag modes with JSONL caching."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is not set. Add it to .env before running 07_llm_analyst.py.")

    from groq import Groq

    client = Groq(api_key=api_key)
    seed_val = int(seed if seed is not None else cfg["project"]["seeds"][0])
    set_seed(seed_val)

    primary_model = cfg["triage"]["primary_model"]
    classes = cfg["data"]["classes"]
    cal_csv = Path(cfg["paths"]["predictions_dir"]) / f"{primary_model}_seed{seed_val}_test_calibrated.csv"
    gradcam_csv = Path(cfg["paths"]["gradcam_dir"]) / f"{primary_model}_seed{seed_val}_gradcam.csv"
    test_csv = Path(cfg["paths"]["splits_dir"]) / "test.csv"

    df_cal = pd.read_csv(cal_csv)
    df_cam = pd.read_csv(gradcam_csv)
    df_test = pd.read_csv(test_csv)[["case_id", "age", "sex", "mmse", "metadata_source"]]

    merged = df_cal.merge(
        df_cam[["case_id", "intracranial_overlap", "gradcam_grid_summary"]],
        on="case_id",
        how="left",
    ).merge(df_test, on="case_id", how="left")

    sample_size = cfg["llm"].get("sample_size")
    subset = select_stratified_cases(merged, sample_size=sample_size, seed=seed_val)

    prompt_path = Path(cfg["paths"]["prompts_dir"]) / "clinical_analyst.txt"
    prompt_template = prompt_path.read_text(encoding="utf-8")

    # Lazy-load FAISS & encoder only if with_rag is requested
    faiss_index = None
    chunks_meta: List[Dict[str, Any]] = []
    encoder = None
    if "with_rag" in modes:
        import faiss
        from sentence_transformers import SentenceTransformer

        faiss_index = faiss.read_index(str(cfg["paths"]["faiss_index_path"]))
        chunks_meta = load_jsonl(cfg["paths"]["chunks_metadata_path"])
        encoder = SentenceTransformer(cfg["rag"]["embedding_model"])

    out_dir = ensure_dir(cfg["paths"]["llm_reports_dir"])
    llm_cfg = cfg["llm"]
    top_k = int(cfg["rag"].get("top_k", 5))

    for mode in modes:
        out_jsonl = out_dir / f"{mode}_reports.jsonl"
        existing = {rec["case_id"]: rec for rec in load_jsonl(out_jsonl)}
        logger.info(f"Running mode='{mode}' on {len(subset)} cases ({len(existing)} already cached).")

        for _, row in subset.iterrows():
            case_id = str(row["case_id"])
            if case_id in existing:
                continue

            pred_idx = int(row["y_pred"])
            pred_cls = classes[pred_idx]
            cal_conf = float(row["calibrated_confidence"])
            raw_x = row.get("intracranial_overlap", 0.0)
            overlap_x = 0.0 if pd.isna(raw_x) else float(raw_x)
            raw_grid = row.get("gradcam_grid_summary", "unavailable")
            grid_summary = "unavailable" if pd.isna(raw_grid) else str(raw_grid)

            retrieved: List[Dict[str, Any]] = []
            if mode == "with_rag" and faiss_index is not None and encoder is not None:
                query = (
                    f"Alzheimer's disease MRI classification {pred_cls}, structural MRI neurodegeneration, "
                    f"cognitive impairment assessment, NIA-AA criteria, WHO risk reduction recommendations."
                )
                q_vec = np.asarray(encoder.encode([query], normalize_embeddings=True), dtype=np.float32)
                _, idxs = faiss_index.search(q_vec, top_k)
                retrieved = [chunks_meta[i] for i in idxs[0] if 0 <= i < len(chunks_meta)]

            prompt = prompt_template.format(
                case_id=case_id,
                predicted_class=pred_cls,
                calibrated_confidence=cal_conf,
                intracranial_overlap=overlap_x,
                gradcam_grid_summary=grid_summary,
                age=row.get("age", "NA"),
                sex=row.get("sex", "NA"),
                mmse=row.get("mmse", "NA"),
                metadata_source=row.get("metadata_source", "unavailable"),
                guideline_block=format_guideline_block(retrieved),
            )

            note_text = call_groq_with_backoff(
                client=client,
                model=llm_cfg["model"],
                prompt=prompt,
                temperature=float(llm_cfg.get("temperature", 0.0)),
                max_tokens=int(llm_cfg.get("max_tokens", 512)),
                max_retries=int(llm_cfg.get("max_api_retries", 4)),
                base_sleep=float(llm_cfg.get("rate_limit_sleep_sec", 2.5)),
            )

            record = {
                "case_id": case_id,
                "patient_id": str(row["patient_id"]),
                "mode": mode,
                "y_true": int(row["y_true"]),
                "y_pred": pred_idx,
                "predicted_class": pred_cls,
                "calibrated_confidence": cal_conf,
                "intracranial_overlap": overlap_x,
                "gradcam_grid_summary": grid_summary,
                "age": str(row.get("age", "NA")),
                "sex": str(row.get("sex", "NA")),
                "mmse": str(row.get("mmse", "NA")),
                "metadata_source": str(row.get("metadata_source", "unavailable")),
                "retrieved_chunks": retrieved,
                "llm_model": llm_cfg["model"],
                "note_text": note_text,
            }
            append_jsonl(record, out_jsonl)
            time.sleep(float(llm_cfg.get("rate_limit_sleep_sec", 2.5)))

        logger.info(f"Completed mode='{mode}' -> {out_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Groq Llama-3 Clinical Analyst in no_rag / with_rag modes.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--modes", nargs="+", default=["no_rag", "with_rag"], choices=["no_rag", "with_rag"])
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_llm_analyst(cfg, modes=args.modes, seed=args.seed)


if __name__ == "__main__":
    main()
