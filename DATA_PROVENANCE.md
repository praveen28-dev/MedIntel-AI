# Data Provenance & Compliance Record

> **Rule:** Never mislabel a dataset source. Record the exact source, download date, DUA status, class mapping, and metadata origin before running experiments or drafting the manuscript.

## 1. MRI Cohort Selection

- **Selected Source:** `[OASIS-1 / OASIS-2 / ADNI / KAGGLE_FALLBACK]`
- **Official URL:** `[e.g., https://www.oasis-brains.org/]`
- **Download Date:** `[YYYY-MM-DD]`
- **Data Use Agreement (DUA) Signed:** `[Yes / No]`
- **Patient-Level IDs Available:** `[Yes (subject_id) / No]`
- **Split Method:** `GroupShuffleSplit / StratifiedGroupKFold grouped strictly by patient_id (0 patient overlap verified in data/splits/dedup_report.json)`

## 2. Class Label Mapping

| Raw Source Label / CDR | Canonical Class in Paper | Notes |
| :--- | :--- | :--- |
| `CDR 0` (or `CN`) | `Non-Demented` | |
| `CDR 0.5` (or `EMCI`) | `Very Mild Impairment` | |
| `CDR 1` (or `LMCI`) | `Mild Impairment` | |
| `CDR 2` (or `AD`) | `Moderate Impairment` | Check exact test support `(n=...)` |

## 3. Patient Metadata Provenance

- **Metadata Source:** `[Real OASIS Demographics CSV / ADNIMERGE.csv / Synthetic Fallback]`
- **Columns Used:** `patient_id`, `age`, `sex`, `mmse`, `education` (all de-identified)
- **PHI Check:** Confirmed zero names, dates of birth, MRNs, or hospital identifiers are stored or transmitted to the Groq API.
- **Circularity Check:** If `metadata_source == "synthetic"`, values are sampled independently of ground-truth class labels and disclosed in the Abstract and Limitations.

## 4. Required Manuscript Acknowledgment Text

* **OASIS:** Include the exact grant acknowledgment and Marcus et al. (2007/2010) citation required by `oasis-brains.org`.
* **ADNI:** Include the mandatory ADNI acknowledgment paragraph from `adni.loni.usc.edu`.
