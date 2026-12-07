# Evidence-Grounded Verification and Triage for Alzheimer's MRI Classification

End-to-end, reproducible research pipeline combining patient-level deduplicated MRI preprocessing, multi-seed 4-class CNN classification, validation-fitted temperature scaling, Grad-CAM faithfulness analysis, FAISS guideline RAG (NIA-AA & WHO), NLI atomic-claim verification with bounded retries, three-tier selective triage, and independent human audit evaluation.

> **Research-Only Disclaimer:** This codebase is a research prototype for decision-support triage and auditability. It is **not** a medical device or clinical diagnostic tool.

## Repository Layout

- `configs/experiment.yaml` — Centralized seeds, paths, model hyperparameters, RAG/LLM/verifier settings, and triage thresholds.
- `configs/prompts/` — Versioned Llama-3 system/task prompt templates.
- `src/01_prepare_data.py` — NIfTI/2D loading, `[0,1]` normalization, `224x224` resizing, MD5 + pHash deduplication, and strict patient-level splitting.
- `src/02_train_models.py` — Multi-seed training for `baseline_cnn`, `resnet50`, `vgg16_frozen`, and `vgg16_finetuned` with class weighting and saved val/test logits.
- `src/03_calibrate.py` — Validation-fitted temperature scaling ($T$) with ECE, NLL, Brier score, and reliability bin exports.
- `src/04_gradcam.py` — Grad-CAM heatmaps, intracranial attention overlap ($X \in [0,1]$), deletion/insertion faithfulness AUCs, and 3x3 positional summaries.
- `src/05_build_faiss.py` — Official WHO & NIA-AA PDF ingestion, chunking, embedding, and FAISS index construction.
- `src/06_eval_rag_retrieval.py` — Retrieval `Recall@k` and `MRR` benchmark on `data/guidelines/retrieval_qa.json`.
- `src/07_llm_analyst.py` — Groq Llama-3 clinical analyst (`no_rag` and `with_rag`) with JSONL caching and backoff.
- `src/08_verifier.py` — Atomic claim decomposition, DeBERTa-v3 NLI verification ($V$), max-2-retry loop, and blinded audit CSV export.
- `src/09_triage.py` — Three-tier routing (`Auto-Supported`, `Human-in-the-Loop`, `Abstain/Refer`), reliability score $R = 0.4P + 0.3X + 0.3V$, and $\tau_P$ sweep.
- `src/10_evaluate_all.py` — Publication-ready CSV/LaTeX tables (Tables I–III) and 300-DPI IEEE figures (Figs. 2–5).
- `src/11_compute_human_audit.py` — Inter-annotator Cohen's $\kappa$, adjudicated unsupported claim rates, and verifier Precision/Recall/F1.

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip freeze > requirements-lock.txt
copy .env.example .env
```

Add your `GROQ_API_KEY` to `.env`, place your dataset under `data/raw/` (see `DATA_PROVENANCE.md`), and place official guideline PDFs under `data/guidelines/` (see `data/guidelines/README.md`).

### Run Pipeline in Order

```powershell
python src/01_prepare_data.py --config configs/experiment.yaml
python src/02_train_models.py --config configs/experiment.yaml --models baseline_cnn resnet50 vgg16_frozen vgg16_finetuned --seeds 42 123 456
python src/03_calibrate.py --config configs/experiment.yaml
python src/04_gradcam.py --config configs/experiment.yaml --models vgg16_frozen vgg16_finetuned
python src/05_build_faiss.py --config configs/experiment.yaml
python src/06_eval_rag_retrieval.py --config configs/experiment.yaml
python src/07_llm_analyst.py --config configs/experiment.yaml --modes no_rag with_rag
python src/08_verifier.py --config configs/experiment.yaml --max_retries 2
python src/09_triage.py --config configs/experiment.yaml
python src/10_evaluate_all.py --config configs/experiment.yaml
# After completing annotations/annotator_1.csv and annotations/annotator_2.csv:
python src/11_compute_human_audit.py --config configs/experiment.yaml
```

### Run Automated Tests

```powershell
pytest -v
```
