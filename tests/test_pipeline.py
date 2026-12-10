"""Comprehensive QA & reproducibility test suite covering scripts 01 through 11, config, and CLI wiring."""

from __future__ import annotations

import copy
import gc
import importlib
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image, ImageFilter

from utils import load_config, load_jsonl, save_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_mri(path: Path, seed: int, bright_center: bool = True) -> None:
    """Create a synthetic 64x64 brain-like grayscale MRI PNG."""
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:64, :64]
    dist = (yy - 32) ** 2 + (xx - 32) ** 2
    img = np.zeros((64, 64), dtype=np.float32)
    img[dist <= 22**2] = 150.0 if bright_center else 110.0
    img += rng.normal(0.0, 12.0, size=(64, 64))
    img = np.clip(img, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="L").save(path)


def _build_temp_config(tmp_path: Path) -> dict:
    """Load base config and redirect all paths into tmp_path for isolated testing."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "experiment.yaml"))
    cfg["paths"] = {
        "raw_data_dir": str(tmp_path / "data" / "raw"),
        "processed_data_dir": str(tmp_path / "data" / "processed"),
        "splits_dir": str(tmp_path / "data" / "splits"),
        "metadata_csv": str(tmp_path / "data" / "metadata" / "patient_context.csv"),
        "guidelines_dir": str(tmp_path / "data" / "guidelines"),
        "retrieval_qa_json": str(REPO_ROOT / "data" / "guidelines" / "retrieval_qa.json"),
        "index_dir": str(tmp_path / "index"),
        "faiss_index_path": str(tmp_path / "index" / "faiss_guidelines.index"),
        "chunks_metadata_path": str(tmp_path / "index" / "chunks_metadata.jsonl"),
        "checkpoints_dir": str(tmp_path / "outputs" / "checkpoints"),
        "predictions_dir": str(tmp_path / "outputs" / "predictions"),
        "gradcam_dir": str(tmp_path / "outputs" / "gradcam"),
        "llm_reports_dir": str(tmp_path / "outputs" / "llm_reports"),
        "triage_dir": str(tmp_path / "outputs" / "triage"),
        "tables_dir": str(tmp_path / "outputs" / "tables"),
        "figures_dir": str(tmp_path / "outputs" / "figures"),
        "annotations_dir": str(tmp_path / "annotations"),
        "prompts_dir": str(REPO_ROOT / "configs" / "prompts"),
    }
    cfg["project"]["seeds"] = [42]
    cfg["data"]["classes"] = [
        "Non-Demented",
        "Very Mild Impairment",
        "Mild Impairment",
        "Moderate Impairment",
    ]
    cfg["data"]["label_aliases"].update({
        "MildDemented": "Mild Impairment",
        "ModerateDemented": "Moderate Impairment",
    })
    cfg["data"]["image_size"] = [64, 64]
    cfg["data"]["allow_synthetic_metadata"] = True
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 4
    cfg["training"]["num_workers"] = 0
    cfg["training"]["use_amp"] = False
    cfg["training"]["models"] = ["baseline_cnn", "resnet50", "vgg16_frozen", "vgg16_finetuned"]
    # Keep VGG16 conv features identical while avoiding >256MB sandbox single-tensor allocation limit
    cfg["training"]["model_params"]["vgg16_frozen"]["classifier_hidden_dim"] = 128
    cfg["training"]["model_params"]["vgg16_finetuned"]["classifier_hidden_dim"] = 128
    cfg["calibration"]["primary_models"] = ["baseline_cnn", "resnet50", "vgg16_frozen", "vgg16_finetuned"]
    cfg["gradcam"]["models"] = ["baseline_cnn", "resnet50", "vgg16_frozen", "vgg16_finetuned"]
    cfg["gradcam"]["faithfulness_steps"] = 4
    cfg["triage"]["primary_model"] = "vgg16_finetuned"
    cfg["triage"]["tau_p_sweep"] = [0.20, 0.25, 0.70, 0.999]
    cfg["evaluation"]["figure_dpi"] = 120
    return cfg


def test_config_keys_and_cli_wiring(monkeypatch, capsys):
    """Verify configs/experiment.yaml keys and README CLI flags match argparse definitions."""
    cfg = load_config(REPO_ROOT / "configs" / "experiment.yaml")
    for section in ["project", "paths", "data", "training", "calibration", "gradcam", "rag", "llm", "verifier", "triage", "evaluation"]:
        assert section in cfg
    for model_name in ["baseline_cnn", "resnet50", "vgg16_frozen", "vgg16_finetuned"]:
        assert model_name in cfg["training"]["model_params"]

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    cli_invocations = re.findall(r"python\s+(src/\S+\.py)([^\n]*)", readme_text)
    assert len(cli_invocations) >= 11

    for script_rel, arg_str in cli_invocations:
        script_path = REPO_ROOT / script_rel
        assert script_path.exists(), f"Missing script referenced in README: {script_rel}"
        mod_name = script_path.stem
        mod = importlib.import_module(mod_name)
        monkeypatch.setattr(sys, "argv", [str(script_path), "--help"])
        with pytest.raises(SystemExit) as exc_info:
            mod.main()
        assert exc_info.value.code == 0
        help_out = capsys.readouterr().out
        flags = re.findall(r"(--[a-zA-Z0-9_-]+)", arg_str)
        for fl in flags:
            assert fl in help_out, f"Flag {fl} in README missing from {script_rel} argparse!"


def test_leakage_guards_and_mathematical_invariants(tmp_path: Path):
    """Verify metadata independence, class weights on train only, val-only T fit, and GradCAM targets."""
    m01 = importlib.import_module("01_prepare_data")
    m02 = importlib.import_module("02_train_models")
    m03 = importlib.import_module("03_calibrate")
    m04 = importlib.import_module("04_gradcam")

    # 1. Synthetic metadata must be strictly independent of ground-truth label
    df_a = pd.DataFrame({"patient_id": ["P1", "P2", "P3"], "label_idx": [0, 1, 2]})
    df_b = pd.DataFrame({"patient_id": ["P1", "P2", "P3"], "label_idx": [3, 3, 0]})
    meta_a = m01.attach_patient_metadata(df_a, tmp_path, allow_synthetic=True, seed=42)
    meta_b = m01.attach_patient_metadata(df_b, tmp_path, allow_synthetic=True, seed=42)
    assert meta_a["age"].tolist() == meta_b["age"].tolist()
    assert meta_a["mmse"].tolist() == meta_b["mmse"].tolist()
    assert all(meta_a["metadata_source"] == "synthetic")

    # 2. Class weights computed strictly from train_df
    df_tr = pd.DataFrame({"label_idx": [0, 0, 0, 1, 2, 3]})
    w = m02.compute_class_weights(df_tr, num_classes=4, device=torch.device("cpu")).numpy()
    assert np.isclose(w[0], 6.0 / (4 * 3.0))
    assert np.isclose(w[1], 6.0 / (4 * 1.0))

    # 3. VGG16 freezing & Grad-CAM target layer checks
    cfg = _build_temp_config(tmp_path)
    vgg_froz = m02.build_model("vgg16_frozen", 4, cfg["training"]["model_params"]["vgg16_frozen"], pretrained=False)
    assert all(not p.requires_grad for p in vgg_froz.features.parameters())
    assert all(p.requires_grad for p in vgg_froz.classifier.parameters())
    assert isinstance(m04.find_target_layer(vgg_froz, "vgg16_frozen"), nn.Conv2d)

    vgg_fine = m02.build_model("vgg16_finetuned", 4, cfg["training"]["model_params"]["vgg16_finetuned"], pretrained=False)
    assert all(not p.requires_grad for layer in vgg_fine.features[:24] for p in layer.parameters())
    assert any(p.requires_grad for layer in vgg_fine.features[24:] for p in layer.parameters())
    assert isinstance(m04.find_target_layer(vgg_fine, "vgg16_finetuned"), nn.Conv2d)

    res50 = m02.build_model("resnet50", 4, cfg["training"]["model_params"]["resnet50"], pretrained=False)
    assert isinstance(m04.find_target_layer(res50, "resnet50"), nn.Conv2d)
    del vgg_froz, vgg_fine, res50
    gc.collect()

    # 4. Temperature T fitted strictly on val logits (independent of test logits)
    val_logits = np.array([[4.0, 0.1, 0.1, 0.1], [0.1, 4.0, 0.1, 0.1], [0.1, 0.1, 4.0, 0.1], [0.1, 0.1, 0.1, 4.0]])
    val_labels = np.array([0, 1, 2, 3])
    t1 = m03.fit_temperature(val_logits, val_labels, init_t=1.5)
    t2 = m03.fit_temperature(val_logits, val_labels, init_t=1.5)
    assert t1 > 0 and np.isclose(t1, t2, atol=1e-6)

    # 5. Empty calibration summary should not crash CSV readers
    empty_cal = m03.run_calibration(cfg, models=["nonexistent_model"], seeds=[999])
    assert empty_cal.empty
    read_back = pd.read_csv(Path(cfg["paths"]["predictions_dir"]) / "calibration_metrics.csv")
    assert len(read_back) == 0


def test_atomic_claim_splitter_and_chunking():
    m05 = importlib.import_module("05_build_faiss")
    m08 = importlib.import_module("08_verifier")

    chunks = m05.chunk_text_words(" ".join([f"word{i}" for i in range(100)]), chunk_size=40, overlap=10)
    assert len(chunks) == 3
    assert len(chunks[0].split()) == 40

    note = (
        "1. MRI shows mild cortical atrophy with calibrated confidence 0.820.\n"
        "2. Grad-CAM focuses on the mid-center region (e.g., medial temporal lobe).\n"
        "3. Correlation with NIA-AA criteria [nia_aa_2018.pdf, p.4] is advised."
    )
    claims = m08.split_into_atomic_claims(note)
    assert len(claims) == 3
    assert all(len(c.split()) >= 4 for c in claims)


def test_triage_reliability_scale_fix_and_edge_cases(tmp_path: Path):
    m09 = importlib.import_module("09_triage")

    r_from_pct = m09.compute_reliability_score(p=0.8, x=50.0, v=1.0)
    r_from_unit = m09.compute_reliability_score(p=0.8, x=0.5, v=1.0)
    assert np.isclose(r_from_pct, r_from_unit, atol=1e-6)
    assert 0.0 <= r_from_unit <= 1.0

    assert m09.assign_triage_tier(0.85, 0.75, tau_p=0.70, tau_v=0.50) == "Tier 1: Auto-Supported"
    assert m09.assign_triage_tier(0.85, 0.25, tau_p=0.70, tau_v=0.50) == "Tier 2: Human-in-the-Loop"
    assert m09.assign_triage_tier(0.55, 0.90, tau_p=0.70, tau_v=0.50) == "Tier 3: Abstain/Refer"

    # Edge case: high tau_P=0.99 yields 0 accepted cases without ZeroDivisionError or NaN in JSON
    cfg = _build_temp_config(tmp_path)
    cfg["triage"]["tau_p_default"] = 0.99
    cfg["triage"]["tau_p_sweep"] = [0.50, 0.99]
    reports_path = Path(cfg["paths"]["llm_reports_dir"]) / "verified_reports.jsonl"
    save_jsonl([{
        "case_id": "c1", "patient_id": "p1", "y_true": 0, "y_pred": 0,
        "calibrated_confidence": 0.65, "intracranial_overlap": 0.70,
        "final_verification": {"verification_score": 1.0},
    }], reports_path)
    summary = m09.run_triage(cfg)
    assert summary["tiers"][0]["count"] == 0
    assert summary["tiers"][0]["mri_accuracy"] is None
    raw_json = (Path(cfg["paths"]["triage_dir"]) / "triage_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json


def test_rag_pdf_pipeline_integration(tmp_path: Path, monkeypatch):
    """Integration test for 05_build_faiss.py and 06_eval_rag_retrieval.py using a real synthetic PDF."""
    from reportlab.pdfgen import canvas

    cfg = _build_temp_config(tmp_path)
    g_dir = Path(cfg["paths"]["guidelines_dir"])
    g_dir.mkdir(parents=True, exist_ok=True)

    nia_pdf = g_dir / "nia_aa_2018_framework.pdf"
    c = canvas.Canvas(str(nia_pdf))
    c.drawString(72, 750, "NIA-AA Research Framework AT(N) biomarker groupings: amyloid, tau, neurodegeneration.")
    c.drawString(72, 730, "Structural MRI atrophy measures neurodegeneration (N) and medial temporal lobe injury.")
    c.showPage()
    c.save()

    who_pdf = g_dir / "who_dementia_guidelines_2019.pdf"
    c2 = canvas.Canvas(str(who_pdf))
    c2.drawString(72, 750, "WHO guidelines recommend physical activity and hypertension management for cognitive decline.")
    c2.drawString(72, 730, "Tobacco cessation, Mediterranean diet, and diabetes management reduce dementia risk.")
    c2.showPage()
    c2.save()

    class FakeIndexFlatIP:
        def __init__(self, dim: int):
            self.dim = dim
            self.vecs = np.zeros((0, dim), dtype=np.float32)

        @property
        def ntotal(self) -> int:
            return len(self.vecs)

        def add(self, x: np.ndarray) -> None:
            self.vecs = np.vstack([self.vecs, x.astype(np.float32)])

        def search(self, q: np.ndarray, k: int):
            sims = q @ self.vecs.T
            order = np.argsort(-sims, axis=1)[:, :k]
            top_s = np.take_along_axis(sims, order, axis=1)
            return top_s, order

    def _load_fake_index(npy_path: str) -> FakeIndexFlatIP:
        vecs = np.load(npy_path)
        idx = FakeIndexFlatIP(vecs.shape[1])
        idx.vecs = vecs
        return idx

    fake_faiss = types.SimpleNamespace(
        IndexFlatIP=FakeIndexFlatIP,
        write_index=lambda idx, p: np.save(str(p) + ".npy", idx.vecs),
        read_index=lambda p: _load_fake_index(str(p) + ".npy"),
    )

    vocab = ["amyloid", "tau", "neurodegeneration", "mri", "atrophy", "physical", "activity", "tobacco", "diet", "hypertension", "diabetes", "nia-aa", "who"]

    class FakeEncoder:
        def __init__(self, *_a, **_kw):
            pass

        def encode(self, texts, **_kw):
            out = np.zeros((len(texts), len(vocab)), dtype=np.float32)
            for i, t in enumerate(texts):
                tl = t.lower()
                for j, tok in enumerate(vocab):
                    if tok in tl:
                        out[i, j] = 1.0
                norm = np.linalg.norm(out[i])
                if norm > 0:
                    out[i] /= norm
            return out

    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeEncoder))

    m05 = importlib.import_module("05_build_faiss")
    stats = m05.build_faiss_index(cfg)
    assert stats["num_chunks"] >= 2
    assert Path(cfg["paths"]["chunks_metadata_path"]).exists()

    m06 = importlib.import_module("06_eval_rag_retrieval")
    metrics = m06.evaluate_rag_retrieval(cfg)
    assert metrics["num_queries"] == 25
    assert 0.0 <= metrics["recall_at_5"] <= 1.0
    assert 0.0 <= metrics["mrr_at_5"] <= 1.0
    assert (Path(cfg["paths"]["tables_dir"]) / "rag_retrieval_metrics.json").exists()


def test_llm_analyst_and_verifier_retry_and_blinding(tmp_path: Path, monkeypatch):
    """Test 07_llm_analyst caching/backoff/prompting and 08_verifier max-2-retry stopping + strict blinding."""
    cfg = _build_temp_config(tmp_path)
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    cam_dir = Path(cfg["paths"]["gradcam_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    cam_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "case_id": ["case_00000", "case_00001", "case_00002"],
        "patient_id": ["P0", "P1", "P2"],
        "y_true": [0, 1, 2],
        "y_pred": [0, 1, 2],
        "calibrated_confidence": [0.90, 0.85, 0.80],
    }).to_csv(pred_dir / "vgg16_finetuned_seed42_test_calibrated.csv", index=False)

    pd.DataFrame({
        "case_id": ["case_00000", "case_00001", "case_00002"],
        "intracranial_overlap": [0.75, float("nan"), 0.65],
        "gradcam_grid_summary": ["mid-center: 0.50", "top-center: 0.40", "mid-left: 0.45"],
    }).to_csv(cam_dir / "vgg16_finetuned_seed42_gradcam.csv", index=False)

    pd.DataFrame({
        "case_id": ["case_00000", "case_00001", "case_00002"],
        "age": [72, 76, 80],
        "sex": ["F", "M", "F"],
        "mmse": [28, 23, 18],
        "metadata_source": ["real_cohort_csv"] * 3,
    }).to_csv(splits_dir / "test.csv", index=False)

    reports_dir = Path(cfg["paths"]["llm_reports_dir"])
    save_jsonl([{
        "case_id": "case_00000", "patient_id": "P0", "mode": "no_rag", "y_true": 0, "y_pred": 0,
        "predicted_class": "Non-Demented", "calibrated_confidence": 0.9, "intracranial_overlap": 0.75,
        "gradcam_grid_summary": "mid-center: 0.50", "age": "72", "sex": "F", "mmse": "28",
        "metadata_source": "real_cohort_csv", "retrieved_chunks": [], "llm_model": "llama-3.1-8b-instant",
        "note_text": "Cached MRI prediction Non-Demented requires specialist correlation.",
    }], reports_dir / "no_rag_reports.jsonl")

    calls_seen = []

    class FakeCompletions:
        def create(self, model, messages, temperature, max_tokens):
            prompt = messages[0]["content"]
            calls_seen.append(prompt)
            if len(calls_seen) == 1:
                raise RuntimeError("429 Too Many Requests")
            if "VERIFIER FEEDBACK" in prompt:
                if "case_00001" in prompt:
                    txt = "Revised grounded note for case_00001 requiring specialist correlation."
                else:
                    txt = "Still ungrounded fabricated claim for case_00002."
            else:
                txt = "Initial ungrounded claim requiring revision."
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=txt))])

    class FakeGroq:
        def __init__(self, api_key: str):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("GROQ_API_KEY", "test_dummy_key")
    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=FakeGroq))
    cfg["llm"]["rate_limit_sleep_sec"] = 0.01
    cfg["llm"]["sample_size"] = None

    m07 = importlib.import_module("07_llm_analyst")
    m07.run_llm_analyst(cfg, modes=["no_rag"], seed=42)
    assert not any("Case ID: case_00000" in p for p in calls_seen)
    no_rag_recs = load_jsonl(reports_dir / "no_rag_reports.jsonl")
    assert len(no_rag_recs) == 3
    assert no_rag_recs[1]["intracranial_overlap"] == 0.0

    with_rag_input = []
    for r in no_rag_recs:
        rc = dict(r)
        rc["mode"] = "with_rag"
        rc["retrieved_chunks"] = [{"source_file": "nia_aa.pdf", "page_number": 2, "text": "MRI atrophy assessment."}]
        if r["case_id"] == "case_00000":
            rc["note_text"] = "Grounded note for case_00000 requiring specialist correlation."
        else:
            rc["note_text"] = "Ungrounded unsupported claim for testing retry."
        with_rag_input.append(rc)
    save_jsonl(with_rag_input, reports_dir / "with_rag_reports.jsonl")

    m08 = importlib.import_module("08_verifier")

    class FakeNLIVerifier:
        def __init__(self, *_a, **_kw):
            pass

        def verify_claims(self, claims, premises):
            results = []
            sup = 0
            for idx, cl in enumerate(claims, start=1):
                is_ok = ("Grounded" in cl) or ("Revised grounded" in cl)
                if is_ok:
                    sup += 1
                results.append({
                    "claim_index": idx,
                    "claim_text": cl,
                    "verdict": "SUPPORTED" if is_ok else "UNSUPPORTED",
                    "entailment_prob": 0.9 if is_ok else 0.1,
                    "contradiction_prob": 0.05,
                })
            return {
                "verification_score": sup / max(1, len(claims)),
                "total_claims": len(claims),
                "supported_claims": sup,
                "claim_results": results,
            }

    monkeypatch.setattr(m08, "NLIVerifier", FakeNLIVerifier)
    ver_summary = m08.run_verifier(cfg, max_retries=2)
    verified = {r["case_id"]: r for r in load_jsonl(reports_dir / "verified_reports.jsonl")}

    assert verified["case_00000"]["retries_used"] == 0
    assert verified["case_00001"]["retries_used"] == 1
    assert verified["case_00002"]["retries_used"] == 2
    assert ver_summary["cases_recovered_by_retries"] == 1

    df_blind = pd.read_csv(Path(cfg["paths"]["annotations_dir"]) / "sample_to_label.csv")
    assert "condition" not in df_blind.columns
    assert "auto_verdict" not in df_blind.columns
    assert "verification_score" not in df_blind.columns
    assert not (df_blind["retrieved_guideline_excerpts"] == "(None)").any()


def test_full_4_model_pipeline_and_evaluation(tmp_path: Path):
    """End-to-end test across ALL 4 models (baseline_cnn, resnet50, vgg16_frozen, vgg16_finetuned) and scripts 01-11."""
    cfg = _build_temp_config(tmp_path)
    raw_dir = Path(cfg["paths"]["raw_data_dir"])

    folder_names = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
    seed_counter = 100
    for c_idx, fname in enumerate(folder_names):
        for p_idx in range(4):
            pid = f"OAS1_{c_idx}{p_idx:03d}"
            for s_idx in range(2):
                img_path = raw_dir / fname / f"{pid}_MR1_slice{s_idx}.png"
                _make_synthetic_mri(img_path, seed=seed_counter, bright_center=(c_idx % 2 == 0))
                seed_counter += 1

    dup_src = raw_dir / "NonDemented" / "OAS1_0000_MR1_slice0.png"
    (raw_dir / "NonDemented" / "OAS1_0000_MR1_slice0_md5copy.png").write_bytes(dup_src.read_bytes())
    near_img = Image.open(dup_src).filter(ImageFilter.GaussianBlur(radius=0.5))
    near_img.save(raw_dir / "NonDemented" / "OAS1_0000_MR1_slice0_neardup.png")

    m01 = importlib.import_module("01_prepare_data")
    dedup_report = m01.run_prepare_data(cfg)
    assert dedup_report["md5_duplicates_removed"] >= 1
    assert dedup_report["phash_near_duplicates_removed"] >= 1
    assert dedup_report["patient_overlap_train_val"] == 0
    assert dedup_report["patient_overlap_train_test"] == 0
    assert dedup_report["patient_overlap_val_test"] == 0

    splits_dir = Path(cfg["paths"]["splits_dir"])
    df_train = pd.read_csv(splits_dir / "train.csv")
    df_val = pd.read_csv(splits_dir / "val.csv")
    df_test = pd.read_csv(splits_dir / "test.csv")

    m02 = importlib.import_module("02_train_models")
    for m_name in ["baseline_cnn", "resnet50", "vgg16_frozen", "vgg16_finetuned"]:
        res = m02.train_single_run(cfg, m_name, seed=42, df_train=df_train, df_val=df_val, df_test=df_test, pretrained=False)
        assert res["test_total"] == len(df_test)
        assert (Path(cfg["paths"]["checkpoints_dir"]) / f"{m_name}_seed42.pt").exists()

    m03 = importlib.import_module("03_calibrate")
    cal_df = m03.run_calibration(cfg, seeds=[42])
    assert len(cal_df) == 4
    assert {"uncal_ece", "cal_ece", "uncal_nll", "cal_nll", "uncal_brier", "cal_brier"}.issubset(cal_df.columns)

    m04 = importlib.import_module("04_gradcam")
    cam_summaries = m04.run_gradcam(cfg, seeds=[42])
    assert len(cam_summaries) == 4
    for cs in cam_summaries:
        assert 0.0 <= cs["mean_intracranial_overlap"] <= 1.0
        assert 0.0 <= cs["mean_deletion_auc"] <= 1.0
        assert 0.0 <= cs["mean_insertion_auc"] <= 1.0

    m08 = importlib.import_module("08_verifier")
    cal_test = pd.read_csv(Path(cfg["paths"]["predictions_dir"]) / "vgg16_finetuned_seed42_test_calibrated.csv")
    cam_test = pd.read_csv(Path(cfg["paths"]["gradcam_dir"]) / "vgg16_finetuned_seed42_gradcam.csv")
    merged_test = cal_test.merge(cam_test[["case_id", "intracranial_overlap", "gradcam_grid_summary"]], on="case_id")

    classes = cfg["data"]["classes"]
    no_rag_ver, with_rag_ver = [], []
    for _, r in merged_test.iterrows():
        base_rec = {
            "case_id": r["case_id"], "patient_id": r["patient_id"],
            "y_true": int(r["y_true"]), "y_pred": int(r["y_pred"]),
            "predicted_class": classes[int(r["y_pred"])],
            "calibrated_confidence": float(r["calibrated_confidence"]),
            "intracranial_overlap": float(r["intracranial_overlap"]),
            "gradcam_grid_summary": str(r["gradcam_grid_summary"]),
            "retrieved_chunks": [{"source_file": "nia_aa.pdf", "page_number": 3, "text": "Structural MRI assesses neurodegeneration."}],
            "retries_used": 0,
        }
        r_no = dict(base_rec)
        r_no["final_verification"] = {
            "verification_score": 0.5, "total_claims": 2, "supported_claims": 1,
            "claim_results": [
                {"claim_index": 1, "claim_text": "MRI classified sample.", "verdict": "SUPPORTED", "entailment_prob": 0.9, "contradiction_prob": 0.02},
                {"claim_index": 2, "claim_text": "Prescribe donepezil immediately.", "verdict": "UNSUPPORTED", "entailment_prob": 0.1, "contradiction_prob": 0.2},
            ],
        }
        r_rag = dict(base_rec)
        r_rag["initial_verification"] = {
            "verification_score": 1.0, "total_claims": 2, "supported_claims": 2,
            "claim_results": [
                {"claim_index": 1, "claim_text": "MRI classified sample.", "verdict": "SUPPORTED", "entailment_prob": 0.9, "contradiction_prob": 0.02},
                {"claim_index": 2, "claim_text": "Specialist correlation advised [nia_aa.pdf, p.3].", "verdict": "SUPPORTED", "entailment_prob": 0.85, "contradiction_prob": 0.03},
            ],
        }
        r_rag["final_verification"] = r_rag["initial_verification"]
        no_rag_ver.append(r_no)
        with_rag_ver.append(r_rag)

    save_jsonl(with_rag_ver, Path(cfg["paths"]["llm_reports_dir"]) / "verified_reports.jsonl")
    blind_csv, key_csv = m08.build_blinded_human_audit_csv(
        no_rag_ver, with_rag_ver, Path(cfg["paths"]["annotations_dir"]), sample_cases=len(merged_test), seed=42
    )

    m09 = importlib.import_module("09_triage")
    triage_summary = m09.run_triage(cfg)
    assert triage_summary["n_evaluated"] == len(merged_test)

    m10 = importlib.import_module("10_evaluate_all")
    m10.run_evaluate_all(cfg)
    tables_dir = Path(cfg["paths"]["tables_dir"])
    figs_dir = Path(cfg["paths"]["figures_dir"])

    df_t1 = pd.read_csv(tables_dir / "table1_models.csv")
    assert len(df_t1) == 4
    for _, row in df_t1.iterrows():
        k_s, n_s = str(row["seed0_k_over_N"]).split("/")
        assert np.isclose(float(row["seed0_acc_pct"]), 100.0 * int(k_s) / int(n_s), atol=1e-6)

    assert (tables_dir / "mcnemar_vgg16_frozen_vs_finetuned.json").exists()
    for fig_name in ["fig2_roc_cm.png", "fig3_reliability.png", "fig4_gradcam_samples.png", "fig5_risk_coverage.png"]:
        fp = figs_dir / fig_name
        assert fp.exists() and fp.stat().st_size > 10_000

    # Verify 300-DPI Fig. 2 render cleanly
    m10.plot_fig2_roc_and_cm(cfg, figs_dir, dpi=300)
    gc.collect()
    with Image.open(figs_dir / "fig2_roc_cm.png") as im:
        assert im.size[0] >= 3000

    df_blind = pd.read_csv(blind_csv)
    df_key = pd.read_csv(key_csv)
    cond_map = dict(zip(df_key["claim_id"], df_key["condition"]))
    df_a1 = df_blind.copy()
    df_a2 = df_blind.copy()
    df_a1["human_label"] = df_a1["claim_id"].map(lambda cid: "UNSUPPORTED" if cond_map[cid] == "no_rag" else "SUPPORTED")
    df_a2["human_label"] = df_a1["human_label"].copy()
    df_a2.loc[0, "human_label"] = "CONTRADICTED" if df_a2.loc[0, "human_label"] == "UNSUPPORTED" else "UNSUPPORTED"

    ann_dir = Path(cfg["paths"]["annotations_dir"])
    df_a1.to_csv(ann_dir / "annotator_1.csv", index=False)
    df_a2.to_csv(ann_dir / "annotator_2.csv", index=False)

    m11 = importlib.import_module("11_compute_human_audit")
    audit_rep = m11.run_human_audit(cfg)
    assert 0.5 < audit_rep["cohens_kappa"] < 1.0
    assert audit_rep["num_disagreements"] == 1
    prf = audit_rep["verifier_vs_human_non_supported"]
    assert np.isclose(prf["precision"], 1.0)
    assert np.isclose(prf["recall"], 0.5)
    assert np.isclose(prf["f1"], 2.0 / 3.0)
