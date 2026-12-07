# IEEE Manuscript Revision Checklist (P0 / P1 / P2)

Track every peer-review blocker before submitting the final 6-page IEEE conference PDF.

## P0 Blockers (Must Complete)
- [ ] **Headline Claim Grounding:** Replace `24.6% -> 2.1%` with exact human-adjudicated claim counts (`k1/M1 -> k2/M2`), Cohen's $\kappa$, and verifier Precision/Recall/F1 from `annotations/kappa_report.json` and `outputs/tables/table2_ablation.csv`.
- [ ] **Integer Accuracy Consistency:** Report exact `k/N`, mean $\pm$ SD across 3 seeds (`42, 123, 456`), and 95% bootstrap CIs on the locked `data/splits/test.csv` in **Table I** (`outputs/tables/table1_models.csv`).
- [ ] **Zero Patient-Level Leakage:** Verify `patient_overlap == 0` in `data/splits/dedup_report.json` and document `GroupShuffleSplit`/`StratifiedGroupKFold` in **Sec. III-A**.
- [ ] **True Dataset Provenance:** Align class labels and DUA acknowledgments with actual dataset (`DATA_PROVENANCE.md` — do not label Kaggle data as ADNI).
- [ ] **Metadata Disclosure:** State exact origin of `age`, `sex`, `mmse` in **Abstract**, **Sec. III-A**, and **Limitations** (real OASIS/ADNIMERGE vs. label-independent synthetic).
- [ ] **Real Figures (Delete Duplicates):** Delete duplicate Fig. 4; use real One-vs-Rest ROC curves + $4\times 4$ confusion matrix (`outputs/figures/fig2_roc_cm.png`).
- [ ] **Missing Results Populated:** Include reliability diagram (`fig3_reliability.png`), ECE/NLL/Brier before & after $T$, Grad-CAM faithfulness scores (**Table I**), and tier counts/accuracy (**Table III**, `fig5_risk_coverage.png`).
- [ ] **Editorial Cleanup:** Merge Sec. III & IV cleanly, remove Grad-CAM text from Preprocessing, fix `"trained on Testing set"` typo, format all equations in Word Equation Editor (no raw `\(...\)`), and cite 20–25 verified references in-text.

## P1 Improvements (Must Complete)
- [ ] **6-Row End-to-End Ablation Table (Table II):** CNN only, +LLM, +FAISS RAG, +Verifier, +2-Retry Loop, +Triage.
- [ ] **ResNet50 & VGG16 Comparison:** Tune ResNet50 with ImageNet normalization + warmup/finetune LR; justify Frozen vs. Fine-Tuned VGG16 using Accuracy, Macro-F1, ECE, and Grad-CAM deletion/insertion AUC.
- [ ] **Scale Fix in Reliability Score $R$:** Ensure $R = 0.4P + 0.3X + 0.3V$ uses $X \in [0, 1]$ (or $X/100$) identically in `src/09_triage.py` and Eq. (6).
- [ ] **Tier 1 Naming & Sweep:** Rename Tier 1 to `"Auto-Supported"` (never `"Auto-Verified"`), run $\tau_P \in \{0.60, 0.70, 0.80, 0.85, 0.90\}$ sweep, and plot `fig5_risk_coverage.png`.
- [ ] **Open Methodology & Availability:** Document exact PyTorch, Llama-3, embedding, chunking, and DeBERTa-v3 NLI settings (removing unverified `Jev SDK` / `Noul`); add **Code & Data Availability** section.

## P2 Scope & Limitations
- [ ] Document absence of external cohort validation, 3D volumetric CNNs/ViTs, and hippocampal segmentation explicitly in **Sec. IV-E (Limitations)** and **Sec. V (Future Work)**.
- [ ] Verify 6-page IEEE limit, <15–20% similarity score, and visual PDF inspection.
