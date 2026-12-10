"""Step 08: Atomic claim decomposition, DeBERTa-v3 NLI verification (V), bounded 2-retry loop, and blinded audit CSV."""

from __future__ import annotations

import argparse
import importlib
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from utils import (
    append_jsonl,
    ensure_dir,
    get_device,
    load_config,
    load_jsonl,
    save_json,
    save_jsonl,
    set_seed,
    setup_logger,
)

logger = setup_logger("08_verifier")


def split_into_atomic_claims(note_text: str) -> List[str]:
    """Decompose a clinical note into clean atomic claims/sentences."""
    cleaned_lines = []
    for raw_line in note_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip leading markdown bullets or numbering (e.g. "1. ", "- ", "* ")
        line = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line)
        # Skip pure section headers ending with ":"
        if line.endswith(":") and len(line.split()) <= 6:
            continue
        cleaned_lines.append(line)

    joined = " ".join(cleaned_lines)
    # Protect common abbreviations and page citations like p.12 or e.g.
    protected = re.sub(r"\b(p|pp|e\.g|i\.e|vs|Dr|Fig|Sec)\.", r"\1<DOT>", joined)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_sents = re.split(r"(?<=[.!?])\s+", protected)

    claims: List[str] = []
    for s in raw_sents:
        restored = s.replace("<DOT>", ".").strip()
        if len(restored.split()) >= 4:
            claims.append(restored)
    return claims


def build_input_fact_premise(rec: Dict[str, Any]) -> str:
    """Construct verifiable premise string from MRI classification, Grad-CAM, and patient context."""
    return (
        f"Automated research MRI classification output (non-diagnostic, requires specialist correlation): "
        f"Predicted class is {rec['predicted_class']} with calibrated confidence {rec['calibrated_confidence']:.3f}. "
        f"Grad-CAM intracranial attention overlap X is {rec['intracranial_overlap']:.3f}. "
        f"Grad-CAM 3x3 spatial focus regions: {rec['gradcam_grid_summary']}. "
        f"Patient demographics and context: Age={rec.get('age', 'NA')}, Sex={rec.get('sex', 'NA')}, "
        f"MMSE={rec.get('mmse', 'NA')} (metadata source: {rec.get('metadata_source', 'unavailable')})."
    )


class NLIVerifier:
    """Hugging Face DeBERTa-v3 NLI entailment/contradiction scorer for atomic claims."""

    def __init__(self, model_name: str, entailment_thresh: float = 0.50, contradiction_thresh: float = 0.50):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.entailment_thresh = entailment_thresh
        self.contradiction_thresh = contradiction_thresh

        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 0)
        self.contra_idx = next((i for i, lbl in id2label.items() if "contradict" in lbl), 2)

    @torch.no_grad()
    def score_pair(self, premise: str, hypothesis: str) -> Tuple[float, float]:
        """Return (entailment_prob, contradiction_prob) for a single (premise, hypothesis) pair."""
        enc = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        return float(probs[self.entail_idx]), float(probs[self.contra_idx])

    def verify_claims(self, claims: List[str], premises: List[str]) -> Dict[str, Any]:
        """Verify each atomic claim against input-fact and retrieved-guideline premises."""
        if not claims:
            return {"verification_score": 0.0, "total_claims": 0, "supported_claims": 0, "claim_results": []}

        claim_results: List[Dict[str, Any]] = []
        supported_count = 0

        for idx, claim in enumerate(claims):
            best_entail = 0.0
            max_contra = 0.0
            for prem in premises:
                if not prem.strip():
                    continue
                ent_p, con_p = self.score_pair(prem, claim)
                if ent_p > best_entail:
                    best_entail = ent_p
                if con_p > max_contra:
                    max_contra = con_p

            if best_entail >= self.entailment_thresh and best_entail > max_contra:
                verdict = "SUPPORTED"
                supported_count += 1
            elif max_contra >= self.contradiction_thresh:
                verdict = "CONTRADICTED"
            else:
                verdict = "UNSUPPORTED"

            claim_results.append({
                "claim_index": idx + 1,
                "claim_text": claim,
                "verdict": verdict,
                "entailment_prob": best_entail,
                "contradiction_prob": max_contra,
            })

        v_score = supported_count / len(claims)
        return {
            "verification_score": float(v_score),
            "total_claims": len(claims),
            "supported_claims": supported_count,
            "claim_results": claim_results,
        }


def build_blinded_human_audit_csv(
    no_rag_verified: List[Dict[str, Any]],
    with_rag_verified: List[Dict[str, Any]],
    out_dir: Path,
    sample_cases: int = 60,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Export blinded atomic claims for 2 independent annotators + separate private key."""
    rng = np.random.default_rng(seed)
    by_case_no = {r["case_id"]: r for r in no_rag_verified}
    by_case_rag = {r["case_id"]: r for r in with_rag_verified}
    common_ids = sorted(set(by_case_no.keys()) & set(by_case_rag.keys()))

    if not common_ids:
        logger.warning("No overlapping cases between no_rag and with_rag; skipping blinded audit CSV.")
        return out_dir / "sample_to_label.csv", out_dir / "sample_key_private.csv"

    # Stratified sample across ground-truth classes
    df_ids = pd.DataFrame([{"case_id": cid, "y_true": by_case_rag[cid]["y_true"]} for cid in common_ids])
    n_take = min(sample_cases, len(df_ids))
    chosen_ids: List[str] = []
    classes = sorted(df_ids["y_true"].unique())
    per_cls = max(1, n_take // len(classes))
    for c in classes:
        pool = df_ids[df_ids["y_true"] == c]["case_id"].to_numpy()
        take = min(per_cls, len(pool))
        chosen_ids.extend(rng.choice(pool, size=take, replace=False).tolist())
    if len(chosen_ids) < n_take:
        rem = list(set(common_ids) - set(chosen_ids))
        chosen_ids.extend(rng.choice(rem, size=min(n_take - len(chosen_ids), len(rem)), replace=False).tolist())

    blind_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    claim_counter = 1

    for cid in chosen_ids:
        # Use the exact same retrieved NIA-AA/WHO excerpts for both conditions of case cid
        # so annotators are strictly blinded and can judge no_rag claims against guidelines.
        shared_chunks = by_case_rag[cid].get("retrieved_chunks", []) or by_case_no[cid].get("retrieved_chunks", [])
        excerpts = " | ".join(
            f"[{ch['source_file']}, p.{ch['page_number']}] {ch['text'][:450]}"
            for ch in shared_chunks
        )
        for cond_name, rec in [("no_rag", by_case_no[cid]), ("with_rag_final", by_case_rag[cid])]:
            final_eval = rec.get("final_verification", rec.get("initial_verification", {}))
            input_summary = build_input_fact_premise(rec)
            for cr in final_eval.get("claim_results", []):
                claim_id = f"CLM_{claim_counter:04d}"
                claim_counter += 1
                blind_rows.append({
                    "claim_id": claim_id,
                    "case_id": cid,
                    "patient_mri_inputs": input_summary,
                    "retrieved_guideline_excerpts": excerpts if excerpts else "(None)",
                    "claim_text": cr["claim_text"],
                    "human_label": "",
                    "notes": "",
                })
                key_rows.append({
                    "claim_id": claim_id,
                    "case_id": cid,
                    "condition": cond_name,
                    "auto_verdict": cr["verdict"],
                    "auto_entailment_prob": cr["entailment_prob"],
                    "auto_contradiction_prob": cr["contradiction_prob"],
                })

    # Shuffle blinded rows so annotators cannot infer condition ordering
    perm = rng.permutation(len(blind_rows))
    df_blind = pd.DataFrame([blind_rows[i] for i in perm])
    df_key = pd.DataFrame(key_rows)

    blind_path = ensure_dir(out_dir) / "sample_to_label.csv"
    key_path = out_dir / "sample_key_private.csv"
    df_blind.to_csv(blind_path, index=False)
    df_key.to_csv(key_path, index=False)
    logger.info(f"Exported blinded human audit sheet ({len(df_blind)} claims across {len(chosen_ids)} cases) -> {blind_path}")
    return blind_path, key_path


def run_verifier(cfg: Dict[str, Any], max_retries: Optional[int] = None) -> Dict[str, Any]:
    """Verify atomic claims across modes and run bounded self-correction retries on with_rag."""
    load_dotenv()
    llm_mod = importlib.import_module("07_llm_analyst")
    seed_val = int(cfg["project"]["seeds"][0])
    set_seed(seed_val)

    ver_cfg = cfg["verifier"]
    llm_cfg = cfg["llm"]
    retries_limit = int(max_retries if max_retries is not None else ver_cfg.get("max_retries", 2))
    tau_v = float(ver_cfg.get("verification_score_threshold", 0.50))

    verifier = NLIVerifier(
        model_name=ver_cfg["nli_model"],
        entailment_thresh=float(ver_cfg.get("entailment_threshold", 0.50)),
        contradiction_thresh=float(ver_cfg.get("contradiction_threshold", 0.50)),
    )

    reports_dir = Path(cfg["paths"]["llm_reports_dir"])
    no_rag_records = load_jsonl(reports_dir / "no_rag_reports.jsonl")
    with_rag_records = load_jsonl(reports_dir / "with_rag_reports.jsonl")

    # Evaluate no_rag baseline (no retries; reuse if already complete)
    no_rag_verified_path = reports_dir / "no_rag_verified.jsonl"
    existing_no_rag = load_jsonl(no_rag_verified_path)
    if (
        len(existing_no_rag) == len(no_rag_records)
        and [r.get("case_id") for r in existing_no_rag] == [r.get("case_id") for r in no_rag_records]
    ):
        logger.info(f"Reusing completed no_rag verification ({len(existing_no_rag)} cases) -> {no_rag_verified_path}")
        no_rag_verified = existing_no_rag
    else:
        no_rag_verified = []
        for rec in no_rag_records:
            claims = split_into_atomic_claims(rec["note_text"])
            premises = [build_input_fact_premise(rec)]
            ver_res = verifier.verify_claims(claims, premises)
            rec_out = dict(rec)
            rec_out["initial_verification"] = ver_res
            rec_out["final_verification"] = ver_res
            rec_out["retries_used"] = 0
            no_rag_verified.append(rec_out)
        save_jsonl(no_rag_verified, no_rag_verified_path)

    # Evaluate with_rag + bounded retry loop (with incremental checkpointing & GROQ_API_KEY_2 fallback)
    retry_prompt_path = Path(cfg["paths"]["prompts_dir"]) / "clinical_analyst_retry.txt"
    retry_template = retry_prompt_path.read_text(encoding="utf-8")

    groq_keys: List[str] = []
    for env_name in ("GROQ_API_KEY", "GROQ_API_KEY_2"):
        val = os.getenv(env_name, "").strip()
        if val and val not in groq_keys:
            groq_keys.append(val)

    groq_clients: List[Any] = []
    if groq_keys and retries_limit > 0:
        from groq import Groq

        groq_clients = [Groq(api_key=k) for k in groq_keys]
    active_client_idx = 0

    def call_with_key_fallback(prompt_str: str) -> str:
        nonlocal active_client_idx
        base_sleep = float(llm_cfg.get("rate_limit_sleep_sec", 2.5))
        max_api_retries = int(llm_cfg.get("max_api_retries", 4))
        while True:
            for attempt in range(max_api_retries + 2):
                try:
                    resp = groq_clients[active_client_idx].chat.completions.create(
                        model=llm_cfg["model"],
                        messages=[{"role": "user", "content": prompt_str}],
                        temperature=float(llm_cfg.get("temperature", 0.0)),
                        max_tokens=int(llm_cfg.get("max_tokens", 512)),
                    )
                    return (resp.choices[0].message.content or "").strip()
                except Exception as exc:
                    msg = str(exc)
                    is_tpd = ("tokens per day" in msg.lower()) or ("tpd" in msg.lower())
                    if is_tpd:
                        logger.warning(f"Groq key #{active_client_idx + 1} hit daily TPD limit: {msg[:180]}")
                        break
                    if attempt + 1 >= max_api_retries + 2:
                        raise
                    # Respect 8K TPM per-minute limits by parsing Groq's retry hint or using exponential backoff
                    m_wait = re.search(r"try again in\s+(?:(\d+)m)?([\d.]+)s", msg, re.IGNORECASE)
                    if m_wait:
                        mins = float(m_wait.group(1) or 0.0)
                        secs = float(m_wait.group(2) or 0.0)
                        wait_s = mins * 60.0 + secs + 1.5
                    else:
                        wait_s = base_sleep * (2 ** attempt)
                    logger.warning(f"Groq API attempt {attempt + 1} failed ({msg[:140]}); sleeping {wait_s:.1f}s")
                    time.sleep(wait_s)
            if active_client_idx + 1 < len(groq_clients):
                active_client_idx += 1
                logger.warning(f"Switching to fallback Groq key #{active_client_idx + 1}.")
                continue
            raise RuntimeError("All configured Groq keys exhausted TPD/quota; partial progress saved to cache.")

    cache_path = reports_dir / "verified_reports_cache.jsonl"
    cached_by_id = {r["case_id"]: r for r in load_jsonl(cache_path)}
    if cached_by_id:
        logger.info(f"Loaded {len(cached_by_id)} cached verified with_rag cases from {cache_path}")

    with_rag_verified: List[Dict[str, Any]] = []
    retry_recovery_count = 0

    for rec in with_rag_records:
        if rec["case_id"] in cached_by_id:
            rec_out = cached_by_id[rec["case_id"]]
            with_rag_verified.append(rec_out)
            if rec_out.get("retries_used", 0) > 0 and rec_out["final_verification"]["verification_score"] >= tau_v:
                retry_recovery_count += 1
            continue

        premises = [build_input_fact_premise(rec)] + [ch["text"] for ch in rec.get("retrieved_chunks", [])]
        current_note = rec["note_text"]
        initial_ver = verifier.verify_claims(split_into_atomic_claims(current_note), premises)

        history = [{"retry": 0, "note_text": current_note, "verification": initial_ver}]
        final_ver = initial_ver
        retries_used = 0

        if initial_ver["verification_score"] < tau_v and groq_clients:
            for r_idx in range(1, retries_limit + 1):
                flagged = [
                    f"- [{c['verdict']}] {c['claim_text']}"
                    for c in final_ver["claim_results"]
                    if c["verdict"] != "SUPPORTED"
                ]
                retry_prompt = retry_template.format(
                    previous_note=current_note,
                    verification_score=final_ver["verification_score"],
                    threshold=tau_v,
                    flagged_claims="\n".join(flagged) if flagged else "(Low overall verification score)",
                    case_id=rec["case_id"],
                    predicted_class=rec["predicted_class"],
                    calibrated_confidence=rec["calibrated_confidence"],
                    intracranial_overlap=rec["intracranial_overlap"],
                    gradcam_grid_summary=rec["gradcam_grid_summary"],
                    age=rec.get("age", "NA"),
                    sex=rec.get("sex", "NA"),
                    mmse=rec.get("mmse", "NA"),
                    metadata_source=rec.get("metadata_source", "unavailable"),
                    guideline_block=llm_mod.format_guideline_block(rec.get("retrieved_chunks", [])),
                )
                current_note = call_with_key_fallback(retry_prompt)
                retries_used = r_idx
                final_ver = verifier.verify_claims(split_into_atomic_claims(current_note), premises)
                history.append({"retry": r_idx, "note_text": current_note, "verification": final_ver})
                base_sleep = float(llm_cfg.get("rate_limit_sleep_sec", 2.5))
                pace_s = max(base_sleep, 14.0) if base_sleep >= 1.0 else base_sleep
                time.sleep(pace_s)
                if final_ver["verification_score"] >= tau_v:
                    retry_recovery_count += 1
                    break

        rec_out = dict(rec)
        rec_out["final_note_text"] = current_note
        rec_out["initial_verification"] = initial_ver
        rec_out["final_verification"] = final_ver
        rec_out["retries_used"] = retries_used
        rec_out["retry_history"] = history
        append_jsonl(rec_out, cache_path)
        with_rag_verified.append(rec_out)

    save_jsonl(with_rag_verified, reports_dir / "verified_reports.jsonl")

    def summarize_set(records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        tot_claims = sum(r[key]["total_claims"] for r in records)
        sup_claims = sum(r[key]["supported_claims"] for r in records)
        unsup_claims = tot_claims - sup_claims
        mean_v = float(np.mean([r[key]["verification_score"] for r in records])) if records else 0.0
        return {
            "n_cases": len(records),
            "total_claims": tot_claims,
            "supported_claims": sup_claims,
            "flagged_unsupported_or_contradicted": unsup_claims,
            "flagged_rate": (unsup_claims / tot_claims) if tot_claims > 0 else 0.0,
            "mean_verification_score": mean_v,
        }

    summary = {
        "no_rag": summarize_set(no_rag_verified, "final_verification"),
        "with_rag_retry0": summarize_set(with_rag_verified, "initial_verification"),
        "with_rag_final": summarize_set(with_rag_verified, "final_verification"),
        "cases_initially_below_tau_v": sum(
            1 for r in with_rag_verified if r["initial_verification"]["verification_score"] < tau_v
        ),
        "cases_recovered_by_retries": retry_recovery_count,
    }
    save_json(summary, reports_dir / "verification_summary.json")

    build_blinded_human_audit_csv(
        no_rag_verified,
        with_rag_verified,
        out_dir=Path(cfg["paths"]["annotations_dir"]),
        sample_cases=int(ver_cfg.get("human_audit_sample_size", 60)),
        seed=seed_val,
    )

    logger.info(
        f"Verification complete | no_rag flagged: {summary['no_rag']['flagged_rate']*100:.2f}% | "
        f"with_rag(r0) flagged: {summary['with_rag_retry0']['flagged_rate']*100:.2f}% | "
        f"with_rag(final) flagged: {summary['with_rag_final']['flagged_rate']*100:.2f}%"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify atomic claims via NLI and run max-2-retry loop.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--max_retries", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_verifier(cfg, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
