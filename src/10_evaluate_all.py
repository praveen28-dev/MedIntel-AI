"""Step 10: Generate publication-ready IEEE tables (Tables I-III) and 300-DPI figures (Figs. 2-5)."""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils import compute_macro_f1, ensure_dir, load_config, load_json, save_json, setup_logger

logger = setup_logger("10_evaluate_all")


def compute_roc_curve_binary(y_true_bin: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute FPR, TPR, and trapezoidal AUC for binary labels without external dependencies."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]
    pos = float(np.sum(y_sorted == 1))
    neg = float(np.sum(y_sorted == 0))
    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    tps = np.cumsum(y_sorted == 1).astype(np.float64)
    fps = np.cumsum(y_sorted == 0).astype(np.float64)
    tpr = np.concatenate([[0.0], tps / pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / neg, [1.0]])
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return fpr, tpr, auc


def bootstrap_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute percentile bootstrap confidence interval for classification accuracy."""
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(np.float64)
    n = len(correct)
    if n == 0:
        return 0.0, 0.0
    accs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs[i] = np.mean(correct[idx])
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(accs, alpha)), float(np.quantile(accs, 1.0 - alpha))


def mcnemar_exact_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Compute exact two-sided McNemar binomial p-value comparing two classifiers."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n01, n10)
        # Exact binomial p = 2 * sum_{i=0..k} C(n_disc, i) * 0.5^n_disc
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {"n01_b_only_correct": n01, "n10_a_only_correct": n10, "p_value": float(p_val)}


def build_table1_models(cfg: Dict[str, Any], tables_dir: Path) -> pd.DataFrame:
    """Compile Table I: Vision backbones, multi-seed accuracy/CIs, calibration, and Grad-CAM faithfulness."""
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    gradcam_dir = Path(cfg["paths"]["gradcam_dir"])
    models = cfg["training"]["models"]
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    num_classes = len(cfg["data"]["classes"])
    n_boot = int(cfg["evaluation"].get("bootstrap_samples", 1000))
    conf_lvl = float(cfg["evaluation"].get("confidence_level", 0.95))

    cal_df = pd.read_csv(pred_dir / "calibration_metrics.csv") if (pred_dir / "calibration_metrics.csv").exists() else pd.DataFrame()
    cam_summary = load_json(gradcam_dir / "gradcam_summary.json") if (gradcam_dir / "gradcam_summary.json").exists() else []
    cam_df = pd.DataFrame(cam_summary) if cam_summary else pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    seed0 = seeds[0]
    seed0_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for m in models:
        accs: List[float] = []
        f1s: List[float] = []
        aucs: List[float] = []
        rep_k, rep_n = 0, 0
        ci_low, ci_high = float("nan"), float("nan")

        for s in seeds:
            cal_file = pred_dir / f"{m}_seed{s}_test_calibrated.csv"
            raw_file = pred_dir / f"{m}_seed{s}_test.csv"
            target_file = cal_file if cal_file.exists() else raw_file
            if not target_file.exists():
                continue
            df_p = pd.read_csv(target_file)
            y_true = df_p["y_true"].to_numpy(dtype=np.int64)
            y_pred = df_p["y_pred"].to_numpy(dtype=np.int64)
            prob_prefix = "cal_prob_" if f"cal_prob_0" in df_p.columns else "prob_"
            probs = df_p[[f"{prob_prefix}{c}" for c in range(num_classes)]].to_numpy(dtype=np.float64)

            k = int(np.sum(y_true == y_pred))
            n = int(len(y_true))
            accs.append(k / n if n > 0 else 0.0)
            f1s.append(compute_macro_f1(y_true, y_pred, num_classes))

            cls_aucs = []
            for c in range(num_classes):
                _, _, c_auc = compute_roc_curve_binary((y_true == c).astype(int), probs[:, c])
                if not np.isnan(c_auc):
                    cls_aucs.append(c_auc)
            aucs.append(float(np.mean(cls_aucs)) if cls_aucs else float("nan"))

            if s == seed0:
                rep_k, rep_n = k, n
                ci_low, ci_high = bootstrap_accuracy_ci(y_true, y_pred, n_boot=n_boot, confidence=conf_lvl, seed=seed0)
                seed0_preds[m] = (y_true, y_pred)

        if not accs:
            continue

        row: Dict[str, Any] = {
            "model": m,
            "seed0_k_over_N": f"{rep_k}/{rep_n}",
            "seed0_acc_pct": (100.0 * rep_k / rep_n) if rep_n > 0 else 0.0,
            "acc_mean": float(np.mean(accs)),
            "acc_mean_pct": 100.0 * float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "acc_std_pct": (100.0 * float(np.std(accs, ddof=1))) if len(accs) > 1 else 0.0,
            "acc_95ci_low": ci_low,
            "acc_95ci_high": ci_high,
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "macro_auc_mean": float(np.nanmean(aucs)),
        }

        if not cal_df.empty:
            sub_cal = cal_df[cal_df["model_name"] == m]
            if not sub_cal.empty:
                row["temp_mean"] = float(sub_cal["temperature"].mean())
                row["uncal_ece_mean"] = float(sub_cal["uncal_ece"].mean())
                row["cal_ece_mean"] = float(sub_cal["cal_ece"].mean())
                row["cal_nll_mean"] = float(sub_cal["cal_nll"].mean())
                row["cal_brier_mean"] = float(sub_cal["cal_brier"].mean())

        if not cam_df.empty:
            sub_cam = cam_df[cam_df["model_name"] == m]
            if not sub_cam.empty:
                row["gradcam_overlap_X"] = float(sub_cam["mean_intracranial_overlap"].mean())
                row["gradcam_deletion_auc"] = float(sub_cam["mean_deletion_auc"].mean())
                row["gradcam_insertion_auc"] = float(sub_cam["mean_insertion_auc"].mean())

        rows.append(row)

    df_t1 = pd.DataFrame(rows)
    df_t1.to_csv(tables_dir / "table1_models.csv", index=False)
    try:
        df_t1.to_latex(tables_dir / "table1_models.tex", index=False, float_format="%.4f")
    except Exception:
        pass

    if "vgg16_frozen" in seed0_preds and "vgg16_finetuned" in seed0_preds:
        y_t, p_froz = seed0_preds["vgg16_frozen"]
        _, p_fine = seed0_preds["vgg16_finetuned"]
        mcn = mcnemar_exact_pvalue(y_t, p_froz, p_fine)
        save_json(mcn, tables_dir / "mcnemar_vgg16_frozen_vs_finetuned.json")

    return df_t1


def build_table2_ablation(cfg: Dict[str, Any], tables_dir: Path) -> pd.DataFrame:
    """Compile Table II: 6-variant end-to-end ablation table + human audit metrics."""
    reports_dir = Path(cfg["paths"]["llm_reports_dir"])
    triage_dir = Path(cfg["paths"]["triage_dir"])
    ann_dir = Path(cfg["paths"]["annotations_dir"])

    ver_summary = load_json(reports_dir / "verification_summary.json") if (reports_dir / "verification_summary.json").exists() else {}
    rag_metrics = load_json(tables_dir / "rag_retrieval_metrics.json") if (tables_dir / "rag_retrieval_metrics.json").exists() else {}
    triage_summary = load_json(triage_dir / "triage_summary.json") if (triage_dir / "triage_summary.json").exists() else {}
    kappa_report = load_json(ann_dir / "kappa_report.json") if (ann_dir / "kappa_report.json").exists() else {}

    no_rag = ver_summary.get("no_rag", {})
    rag_r0 = ver_summary.get("with_rag_retry0", {})
    rag_fin = ver_summary.get("with_rag_final", {})
    t1_info = next((t for t in triage_summary.get("tiers", []) if "Tier 1" in t["triage_tier"]), {})

    human_no_rag = kappa_report.get("conditions", {}).get("no_rag", {}).get("unsupported_rate_str", "[PENDING_HUMAN_AUDIT]")
    human_rag_fin = kappa_report.get("conditions", {}).get("with_rag_final", {}).get("unsupported_rate_str", "[PENDING_HUMAN_AUDIT]")
    kappa_str = f"{kappa_report['cohens_kappa']:.3f}" if "cohens_kappa" in kappa_report else "[PENDING_HUMAN_AUDIT]"

    rows = [
        {
            "variant": "(1) CNN Only (Fine-Tuned VGG16)",
            "total_claims": 0,
            "verifier_flagged_pct": "N/A",
            "human_audited_unsupported": "N/A",
            "rag_recall_at_5": "N/A",
            "mean_V": "N/A",
            "notes": f"Test MRI Acc={triage_summary.get('overall_mri_accuracy', 'N/A')}",
        },
        {
            "variant": "(2) + Llama-3 Clinical Analyst (no_rag)",
            "total_claims": no_rag.get("total_claims", "N/A"),
            "verifier_flagged_pct": f"{no_rag['flagged_rate']*100:.2f}%" if "flagged_rate" in no_rag else "N/A",
            "human_audited_unsupported": human_no_rag,
            "rag_recall_at_5": "N/A",
            "mean_V": f"{no_rag['mean_verification_score']:.3f}" if "mean_verification_score" in no_rag else "N/A",
            "notes": f"Cohen's kappa={kappa_str}",
        },
        {
            "variant": "(3) + FAISS Guideline RAG (retry=0)",
            "total_claims": rag_r0.get("total_claims", "N/A"),
            "verifier_flagged_pct": f"{rag_r0['flagged_rate']*100:.2f}%" if "flagged_rate" in rag_r0 else "N/A",
            "human_audited_unsupported": "[See Final]",
            "rag_recall_at_5": f"{rag_metrics['recall_at_5']:.3f}" if "recall_at_5" in rag_metrics else "N/A",
            "mean_V": f"{rag_r0['mean_verification_score']:.3f}" if "mean_verification_score" in rag_r0 else "N/A",
            "notes": "Single-pass RAG generation",
        },
        {
            "variant": "(4) + NLI Claim Verifier (Filter)",
            "total_claims": rag_r0.get("total_claims", "N/A"),
            "verifier_flagged_pct": f"{rag_r0['flagged_rate']*100:.2f}%" if "flagged_rate" in rag_r0 else "N/A",
            "human_audited_unsupported": "[Flags V < 0.50]",
            "rag_recall_at_5": f"{rag_metrics['recall_at_5']:.3f}" if "recall_at_5" in rag_metrics else "N/A",
            "mean_V": f"{rag_r0['mean_verification_score']:.3f}" if "mean_verification_score" in rag_r0 else "N/A",
            "notes": f"Cases below tau_V={ver_summary.get('cases_initially_below_tau_v', 'N/A')}",
        },
        {
            "variant": "(5) + Bounded 2-Retry Loop (Final)",
            "total_claims": rag_fin.get("total_claims", "N/A"),
            "verifier_flagged_pct": f"{rag_fin['flagged_rate']*100:.2f}%" if "flagged_rate" in rag_fin else "N/A",
            "human_audited_unsupported": human_rag_fin,
            "rag_recall_at_5": f"{rag_metrics['recall_at_5']:.3f}" if "recall_at_5" in rag_metrics else "N/A",
            "mean_V": f"{rag_fin['mean_verification_score']:.3f}" if "mean_verification_score" in rag_fin else "N/A",
            "notes": f"Recovered={ver_summary.get('cases_recovered_by_retries', 'N/A')}; Cohen's kappa={kappa_str}",
        },
        {
            "variant": "(6) + 3-Tier Selective Triage (Tier 1)",
            "total_claims": rag_fin.get("total_claims", "N/A"),
            "verifier_flagged_pct": f"{rag_fin['flagged_rate']*100:.2f}%" if "flagged_rate" in rag_fin else "N/A",
            "human_audited_unsupported": human_rag_fin,
            "rag_recall_at_5": f"{rag_metrics['recall_at_5']:.3f}" if "recall_at_5" in rag_metrics else "N/A",
            "mean_V": f"{t1_info['mean_V']:.3f}" if isinstance(t1_info.get("mean_V"), float) else "N/A",
            "notes": f"Tier 1 Coverage={t1_info.get('percentage', 0.0):.1f}%, MRI Acc={t1_info.get('mri_accuracy', 'N/A')}",
        },
    ]

    df_t2 = pd.DataFrame(rows)
    df_t2.to_csv(tables_dir / "table2_ablation.csv", index=False)
    try:
        df_t2.to_latex(tables_dir / "table2_ablation.tex", index=False)
    except Exception:
        pass
    return df_t2


def build_table3_triage(cfg: Dict[str, Any], tables_dir: Path) -> pd.DataFrame:
    """Compile Table III: Three-tier triage distribution and per-tier accuracy."""
    triage_summary_path = Path(cfg["paths"]["triage_dir"]) / "triage_summary.json"
    if not triage_summary_path.exists():
        return pd.DataFrame()
    summary = load_json(triage_summary_path)
    df_t3 = pd.DataFrame(summary["tiers"])
    df_t3.to_csv(tables_dir / "table3_triage.csv", index=False)
    try:
        df_t3.to_latex(tables_dir / "table3_triage.tex", index=False, float_format="%.3f")
    except Exception:
        pass
    return df_t3


def plot_fig2_roc_and_cm(cfg: Dict[str, Any], figures_dir: Path, dpi: int = 300) -> None:
    """Plot Fig. 2: Real One-vs-Rest ROC curves + 4x4 Confusion Matrix for primary model."""
    primary_model = cfg["triage"]["primary_model"]
    seed0 = int(cfg["project"]["seeds"][0])
    classes = cfg["data"]["classes"]
    num_classes = len(classes)

    pred_dir = Path(cfg["paths"]["predictions_dir"])
    cal_csv = pred_dir / f"{primary_model}_seed{seed0}_test_calibrated.csv"
    raw_csv = pred_dir / f"{primary_model}_seed{seed0}_test.csv"
    src_csv = cal_csv if cal_csv.exists() else raw_csv
    if not src_csv.exists():
        logger.warning(f"Skipping Fig. 2: predictions not found at {src_csv}")
        return

    df_p = pd.read_csv(src_csv)
    y_true = df_p["y_true"].to_numpy(dtype=np.int64)
    y_pred = df_p["y_pred"].to_numpy(dtype=np.int64)
    prefix = "cal_prob_" if "cal_prob_0" in df_p.columns else "prob_"
    probs = df_p[[f"{prefix}{c}" for c in range(num_classes)]].to_numpy(dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=dpi)

    # Panel A: Real One-vs-Rest ROC Curves
    for c in range(num_classes):
        fpr, tpr, auc_val = compute_roc_curve_binary((y_true == c).astype(int), probs[:, c])
        lbl = f"{classes[c]} (AUC={auc_val:.3f})" if not np.isnan(auc_val) else f"{classes[c]} (AUC=N/A)"
        ax1.plot(fpr, tpr, lw=2.0, label=lbl)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax1.set_title(f"One-vs-Rest ROC Curves ({primary_model}, N={len(y_true)})", fontsize=11)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    # Panel B: Confusion Matrix with support
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_names = [f"{c[:10]}\n(n={cm[i].sum()})" for i, c in enumerate(classes)]
    ax2.set_xticks(range(num_classes))
    ax2.set_xticklabels([c[:10] for c in classes], rotation=25, ha="right", fontsize=8)
    ax2.set_yticks(range(num_classes))
    ax2.set_yticklabels(short_names, fontsize=8)
    ax2.set_xlabel("Predicted Class")
    ax2.set_ylabel("True Class")
    ax2.set_title(f"{num_classes}x{num_classes} Confusion Matrix (Acc={np.sum(y_true == y_pred)}/{len(y_true)})", fontsize=11)

    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax2.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_roc_cm.png", dpi=dpi)
    plt.close(fig)


def plot_fig3_reliability(cfg: Dict[str, Any], figures_dir: Path, dpi: int = 300) -> None:
    """Plot Fig. 3: Reliability diagram before vs. after temperature scaling."""
    primary_model = cfg["triage"]["primary_model"]
    seed0 = int(cfg["project"]["seeds"][0])
    bins_path = Path(cfg["paths"]["predictions_dir"]) / f"reliability_bins_{primary_model}_seed{seed0}.json"
    if not bins_path.exists():
        logger.warning(f"Skipping Fig. 3: {bins_path} not found.")
        return

    data = load_json(bins_path)
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=dpi)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for key, label, marker in [
        ("uncalibrated", f"Uncalibrated (ECE={data['uncalibrated']['ece']:.3f}, NLL={data['uncalibrated']['nll']:.3f})", "o-"),
        ("calibrated", f"Temp-Scaled T={data['temperature']:.2f} (ECE={data['calibrated']['ece']:.3f}, NLL={data['calibrated']['nll']:.3f})", "s-"),
    ]:
        bins = [b for b in data[key]["bins"] if b["count"] > 0]
        confs = [b["avg_confidence"] for b in bins]
        accs = [b["avg_accuracy"] for b in bins]
        ax.plot(confs, accs, marker, lw=2.0, label=label)

    ax.set_title(f"Reliability Diagram ({primary_model})", fontsize=11)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_reliability.png", dpi=dpi)
    plt.close(fig)


def plot_fig4_gradcam_samples(cfg: Dict[str, Any], figures_dir: Path, dpi: int = 300) -> None:
    """Plot Fig. 4: Composite panel of Grad-CAM overlays (correct vs. misclassified)."""
    gradcam_dir = Path(cfg["paths"]["gradcam_dir"])
    seed0 = int(cfg["project"]["seeds"][0])
    models_to_show = [m for m in cfg["gradcam"]["models"] if (gradcam_dir / f"overlays_{m}_seed{seed0}").exists()]
    if not models_to_show:
        logger.warning("Skipping Fig. 4: no Grad-CAM overlay images found.")
        return

    panels: List[Tuple[str, Path]] = []
    for m in models_to_show:
        vis_dir = gradcam_dir / f"overlays_{m}_seed{seed0}"
        imgs = sorted(vis_dir.glob("*.png"))[:4]
        for p in imgs:
            panels.append((m, p))

    if not panels:
        return

    cols = min(4, len(panels))
    rows = int(math.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), dpi=dpi)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (m_name, img_path) in zip(axes_arr, panels):
        ax.imshow(Image.open(img_path))
        ax.set_title(f"{m_name}", fontsize=8)
        ax.axis("off")
    for ax in axes_arr[len(panels) :]:
        ax.axis("off")

    fig.suptitle("Sample Grad-CAM Overlays (Correct vs. Misclassified)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_gradcam_samples.png", dpi=dpi)
    plt.close(fig)


def plot_fig5_risk_coverage(cfg: Dict[str, Any], figures_dir: Path, dpi: int = 300) -> None:
    """Plot Fig. 5: Three-tier risk-coverage curve across tau_P thresholds."""
    sweep_path = Path(cfg["paths"]["triage_dir"]) / "risk_coverage.csv"
    if not sweep_path.exists():
        logger.warning(f"Skipping Fig. 5: {sweep_path} not found.")
        return

    df_s = pd.read_csv(sweep_path)
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=dpi)

    valid_t1 = df_s.dropna(subset=["tier1_risk_error"])
    if not valid_t1.empty:
        ax.plot(valid_t1["tier1_coverage"] * 100.0, valid_t1["tier1_risk_error"] * 100.0, "o-", lw=2.0, label="Tier 1 (Auto-Supported)")
        for _, r in valid_t1.iterrows():
            ax.annotate(f"tau_P={r['tau_p']:.2f}", (r["tier1_coverage"] * 100.0, r["tier1_risk_error"] * 100.0), fontsize=7, xytext=(4, 4), textcoords="offset points")

    valid_acc = df_s.dropna(subset=["accepted_p_risk_error"])
    if not valid_acc.empty:
        ax.plot(valid_acc["accepted_p_coverage"] * 100.0, valid_acc["accepted_p_risk_error"] * 100.0, "s--", lw=1.6, label="All P >= tau_P (Tier 1 + Tier 2)")

    ax.set_title("Selective Triage Risk-Coverage Curve", fontsize=11)
    ax.set_xlabel("Coverage (% of Evaluated Cases)")
    ax.set_ylabel("MRI Error Risk (%) [1 - Accuracy]")
    if not valid_t1.empty or not valid_acc.empty:
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No cases met tau_P thresholds", ha="center", va="center", transform=ax.transAxes)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_risk_coverage.png", dpi=dpi)
    plt.close(fig)


def run_evaluate_all(cfg: Dict[str, Any]) -> None:
    """Generate all IEEE tables and 300-DPI figures."""
    tables_dir = ensure_dir(cfg["paths"]["tables_dir"])
    figures_dir = ensure_dir(cfg["paths"]["figures_dir"])
    dpi = int(cfg["evaluation"].get("figure_dpi", 300))

    build_table1_models(cfg, tables_dir)
    build_table2_ablation(cfg, tables_dir)
    build_table3_triage(cfg, tables_dir)

    plot_fig2_roc_and_cm(cfg, figures_dir, dpi=dpi)
    plt.close("all")
    gc.collect()
    plot_fig3_reliability(cfg, figures_dir, dpi=dpi)
    plt.close("all")
    gc.collect()
    plot_fig4_gradcam_samples(cfg, figures_dir, dpi=dpi)
    plt.close("all")
    gc.collect()
    plot_fig5_risk_coverage(cfg, figures_dir, dpi=dpi)
    plt.close("all")
    gc.collect()

    logger.info(f"Evaluation artifacts saved to {tables_dir} and {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final paper tables and 300-DPI figures.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_evaluate_all(cfg)


if __name__ == "__main__":
    main()
