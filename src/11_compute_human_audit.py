"""Step 11: Compute inter-annotator Cohen's kappa, adjudicated unsupported claim %, and verifier P/R/F1."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils import ensure_dir, load_config, save_json, setup_logger

logger = setup_logger("11_compute_human_audit")

VALID_LABELS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]


def compute_cohens_kappa(labels_a: List[str], labels_b: List[str], categories: List[str]) -> float:
    """Compute unweighted Cohen's kappa between two categorical label sequences."""
    if len(labels_a) != len(labels_b) or len(labels_a) == 0:
        raise ValueError("Label lists must have identical non-zero length.")

    n = len(labels_a)
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    conf = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(labels_a, labels_b):
        conf[cat_to_idx[a], cat_to_idx[b]] += 1.0

    p_o = float(np.trace(conf) / n)
    row_marginals = np.sum(conf, axis=1) / n
    col_marginals = np.sum(conf, axis=0) / n
    p_e = float(np.sum(row_marginals * col_marginals))

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def compute_binary_prf(gold_flagged: np.ndarray, pred_flagged: np.ndarray) -> Dict[str, float]:
    """Compute Precision, Recall, and F1 for detecting non-supported claims."""
    tp = int(np.sum((gold_flagged == 1) & (pred_flagged == 1)))
    fp = int(np.sum((gold_flagged == 0) & (pred_flagged == 1)))
    fn = int(np.sum((gold_flagged == 1) & (pred_flagged == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn}


def run_human_audit(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate annotator_1.csv, annotator_2.csv, and automated verifier against adjudicated labels."""
    ann_dir = ensure_dir(cfg["paths"]["annotations_dir"])
    a1_path = ann_dir / "annotator_1.csv"
    a2_path = ann_dir / "annotator_2.csv"
    key_path = ann_dir / "sample_key_private.csv"
    gold_path = ann_dir / "adjudicated_gold.csv"

    for p in (a1_path, a2_path, key_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required human audit file: {p}")

    df1 = pd.read_csv(a1_path)
    df2 = pd.read_csv(a2_path)
    df_key = pd.read_csv(key_path)

    df1["human_label"] = df1["human_label"].astype(str).str.strip().str.upper()
    df2["human_label"] = df2["human_label"].astype(str).str.strip().str.upper()

    invalid1 = set(df1["human_label"]) - set(VALID_LABELS)
    invalid2 = set(df2["human_label"]) - set(VALID_LABELS)
    if invalid1 or invalid2:
        raise ValueError(f"Invalid labels found. Allowed: {VALID_LABELS}. Found: {invalid1 | invalid2}")

    merged = (
        df_key.merge(df1[["claim_id", "human_label"]].rename(columns={"human_label": "label_a1"}), on="claim_id")
        .merge(df2[["claim_id", "human_label"]].rename(columns={"human_label": "label_a2"}), on="claim_id")
    )

    kappa = compute_cohens_kappa(merged["label_a1"].tolist(), merged["label_a2"].tolist(), VALID_LABELS)
    pct_agree = float(np.mean(merged["label_a1"] == merged["label_a2"]))

    disagreements = merged[merged["label_a1"] != merged["label_a2"]].copy()
    if len(disagreements) > 0 and not gold_path.exists():
        disagreements["gold_label"] = ""
        disagreements.to_csv(ann_dir / "disagreements_to_adjudicate.csv", index=False)
        logger.warning(
            f"Found {len(disagreements)} disagreements -> exported {ann_dir / 'disagreements_to_adjudicate.csv'}. "
            "Using conservative non-supported tie-break until adjudicated_gold.csv is provided."
        )

    if gold_path.exists():
        df_gold = pd.read_csv(gold_path)
        df_gold["gold_label"] = df_gold["gold_label"].astype(str).str.strip().str.upper()
        merged = merged.merge(df_gold[["claim_id", "gold_label"]], on="claim_id", how="left")
        gold_present = True
    else:
        gold_present = False
        merged["gold_label"] = np.where(
            merged["label_a1"] == merged["label_a2"],
            merged["label_a1"],
            np.where(
                (merged["label_a1"] == "CONTRADICTED") | (merged["label_a2"] == "CONTRADICTED"),
                "CONTRADICTED",
                "UNSUPPORTED",
            ),
        )

    cond_stats: Dict[str, Any] = {}
    for cond, sub in merged.groupby("condition"):
        m_total = int(len(sub))
        k_unsup = int(np.sum(sub["gold_label"].isin(["UNSUPPORTED", "CONTRADICTED"])))
        rate = (k_unsup / m_total) if m_total > 0 else 0.0
        cond_stats[str(cond)] = {
            "total_claims": m_total,
            "unsupported_or_contradicted": k_unsup,
            "unsupported_rate": rate,
            "unsupported_rate_str": f"{k_unsup}/{m_total} ({rate*100:.2f}%)",
        }

    # Automated verifier reliability vs. human gold labels (flagging UNSUPPORTED or CONTRADICTED)
    gold_flagged = merged["gold_label"].isin(["UNSUPPORTED", "CONTRADICTED"]).astype(int).to_numpy()
    auto_flagged = merged["auto_verdict"].isin(["UNSUPPORTED", "CONTRADICTED"]).astype(int).to_numpy()
    verifier_prf = compute_binary_prf(gold_flagged, auto_flagged)

    report = {
        "n_claims_audited": int(len(merged)),
        "percent_agreement": pct_agree,
        "cohens_kappa": kappa,
        "num_disagreements": int(len(disagreements)),
        "adjudicated_gold_used": gold_present,
        "conditions": cond_stats,
        "verifier_vs_human_non_supported": verifier_prf,
    }
    save_json(report, ann_dir / "kappa_report.json")

    # Refresh Table II if predictions/tables already exist
    tables_dir = Path(cfg["paths"]["tables_dir"])
    if tables_dir.exists():
        eval_mod = importlib.import_module("10_evaluate_all")
        eval_mod.build_table2_ablation(cfg, tables_dir)

    logger.info(
        f"Human Audit (N={len(merged)} claims): Agreement={pct_agree*100:.1f}%, Cohen's kappa={kappa:.3f}, "
        f"Verifier F1={verifier_prf['f1']:.3f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute human audit Cohen's kappa and verifier precision/recall.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_human_audit(cfg)


if __name__ == "__main__":
    main()
