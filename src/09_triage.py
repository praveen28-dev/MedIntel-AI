"""Step 09: Three-tier selective triage, fixed reliability score R, and tau_P risk-coverage sweep."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils import ensure_dir, load_config, load_jsonl, save_json, setup_logger

logger = setup_logger("09_triage")


def normalize_overlap_x(x: float) -> float:
    """Ensure intracranial overlap X is normalized onto [0, 1] (fix 0-100 scale mismatch)."""
    val = float(x)
    if val > 1.0:
        val = val / 100.0
    return float(np.clip(val, 0.0, 1.0))


def compute_reliability_score(
    p: float,
    x: float,
    v: float,
    w_p: float = 0.4,
    w_x: float = 0.3,
    w_v: float = 0.3,
) -> float:
    """Compute normalized reliability score R = 0.4*P + 0.3*X + 0.3*V in [0, 1]."""
    p_norm = float(np.clip(p, 0.0, 1.0))
    x_norm = normalize_overlap_x(x)
    v_norm = float(np.clip(v, 0.0, 1.0))
    return float(np.clip(w_p * p_norm + w_x * x_norm + w_v * v_norm, 0.0, 1.0))


def assign_triage_tier(p: float, v: float, tau_p: float, tau_v: float) -> str:
    """Route a case into Tier 1 (Auto-Supported), Tier 2 (Human-in-the-Loop), or Tier 3 (Abstain/Refer)."""
    if p < tau_p:
        return "Tier 3: Abstain/Refer"
    if v >= tau_v:
        return "Tier 1: Auto-Supported"
    return "Tier 2: Human-in-the-Loop"


def run_triage(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run three-tier triage at default thresholds and sweep tau_P for risk-coverage analysis."""
    reports_path = Path(cfg["paths"]["llm_reports_dir"]) / "verified_reports.jsonl"
    records = load_jsonl(reports_path)
    if not records:
        raise FileNotFoundError(f"No verified reports found at {reports_path}. Run 08_verifier.py first.")

    triage_cfg = cfg["triage"]
    tau_p_def = float(triage_cfg.get("tau_p_default", 0.70))
    tau_v_def = float(triage_cfg.get("tau_v_default", 0.50))
    sweep_vals = [float(v) for v in triage_cfg.get("tau_p_sweep", [0.60, 0.70, 0.80, 0.85, 0.90])]
    weights = triage_cfg.get("reliability_weights", {"confidence": 0.4, "explainability": 0.3, "verification": 0.3})
    w_p = float(weights["confidence"])
    w_x = float(weights["explainability"])
    w_v = float(weights["verification"])

    rows: List[Dict[str, Any]] = []
    for rec in records:
        p = float(rec["calibrated_confidence"])
        x = normalize_overlap_x(float(rec["intracranial_overlap"]))
        v = float(rec["final_verification"]["verification_score"])
        r_score = compute_reliability_score(p, x, v, w_p=w_p, w_x=w_x, w_v=w_v)
        tier = assign_triage_tier(p, v, tau_p=tau_p_def, tau_v=tau_v_def)

        y_true = int(rec["y_true"])
        y_pred = int(rec["y_pred"])
        rows.append({
            "case_id": rec["case_id"],
            "patient_id": rec["patient_id"],
            "y_true": y_true,
            "y_pred": y_pred,
            "correct": int(y_true == y_pred),
            "calibrated_confidence_P": p,
            "intracranial_overlap_X": x,
            "verification_score_V": v,
            "reliability_score_R": r_score,
            "retries_used": int(rec.get("retries_used", 0)),
            "triage_tier": tier,
        })

    df_triage = pd.DataFrame(rows)
    triage_dir = ensure_dir(cfg["paths"]["triage_dir"])
    df_triage.to_csv(triage_dir / "triage_assignments.csv", index=False)

    # Summarize per-tier stats at default threshold
    tiers_order = [
        "Tier 1: Auto-Supported",
        "Tier 2: Human-in-the-Loop",
        "Tier 3: Abstain/Refer",
    ]
    tier_stats: List[Dict[str, Any]] = []
    n_total = len(df_triage)
    for t_name in tiers_order:
        sub = df_triage[df_triage["triage_tier"] == t_name]
        cnt = int(len(sub))
        tier_stats.append({
            "triage_tier": t_name,
            "count": cnt,
            "percentage": (100.0 * cnt / n_total) if n_total > 0 else 0.0,
            "mri_correct": int(sub["correct"].sum()) if cnt > 0 else 0,
            "mri_accuracy": float(sub["correct"].mean()) if cnt > 0 else None,
            "mean_reliability_R": float(sub["reliability_score_R"].mean()) if cnt > 0 else None,
            "mean_P": float(sub["calibrated_confidence_P"].mean()) if cnt > 0 else None,
            "mean_V": float(sub["verification_score_V"].mean()) if cnt > 0 else None,
        })

    # Risk-coverage sweep across tau_P
    sweep_rows: List[Dict[str, Any]] = []
    for tp in sweep_vals:
        tiers = [
            assign_triage_tier(p, v, tau_p=tp, tau_v=tau_v_def)
            for p, v in zip(df_triage["calibrated_confidence_P"], df_triage["verification_score_V"])
        ]
        t_series = pd.Series(tiers)
        t1_mask = t_series == "Tier 1: Auto-Supported"
        t2_mask = t_series == "Tier 2: Human-in-the-Loop"
        t3_mask = t_series == "Tier 3: Abstain/Refer"
        acc_mask = t1_mask | t2_mask

        t1_cnt = int(t1_mask.sum())
        acc_cnt = int(acc_mask.sum())
        t1_acc = float(df_triage.loc[t1_mask, "correct"].mean()) if t1_cnt > 0 else None
        acc_p_acc = float(df_triage.loc[acc_mask, "correct"].mean()) if acc_cnt > 0 else None

        sweep_rows.append({
            "tau_p": tp,
            "tau_v": tau_v_def,
            "n_total": n_total,
            "tier1_count": t1_cnt,
            "tier2_count": int(t2_mask.sum()),
            "tier3_count": int(t3_mask.sum()),
            "tier1_coverage": (t1_cnt / n_total) if n_total > 0 else 0.0,
            "accepted_p_coverage": (acc_cnt / n_total) if n_total > 0 else 0.0,
            "tier1_accuracy": t1_acc,
            "tier1_risk_error": (1.0 - t1_acc) if t1_acc is not None else None,
            "accepted_p_accuracy": acc_p_acc,
            "accepted_p_risk_error": (1.0 - acc_p_acc) if acc_p_acc is not None else None,
        })

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(triage_dir / "risk_coverage.csv", index=False)

    summary = {
        "n_evaluated": n_total,
        "tau_p_default": tau_p_def,
        "tau_v_default": tau_v_def,
        "overall_mri_accuracy": float(df_triage["correct"].mean()) if n_total > 0 else 0.0,
        "mean_reliability_R": float(df_triage["reliability_score_R"].mean()) if n_total > 0 else 0.0,
        "tiers": tier_stats,
    }
    save_json(summary, triage_dir / "triage_summary.json")

    for ts in tier_stats:
        acc_str = f"{ts['mri_accuracy']:.3f}" if ts["mri_accuracy"] is not None else "N/A"
        r_str = f"{ts['mean_reliability_R']:.3f}" if ts["mean_reliability_R"] is not None else "N/A"
        logger.info(
            f"{ts['triage_tier']}: {ts['count']}/{n_total} ({ts['percentage']:.1f}%) | "
            f"MRI Acc={acc_str} | Mean R={r_str}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-tier selective triage and tau_P risk-coverage sweep.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_triage(cfg)


if __name__ == "__main__":
    main()
