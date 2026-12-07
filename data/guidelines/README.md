# Official Clinical Guideline PDFs

Place the official, publicly accessible guideline PDFs in this directory before running `src/05_build_faiss.py`:

1. **WHO Guidelines on Risk Reduction of Cognitive Decline and Dementia (2019)**
   - Recommended filename: `who_dementia_guidelines_2019.pdf`
   - Official source: https://www.who.int/publications/i/item/9789241550543

2. **NIA-AA Research Framework: Toward a biological definition of Alzheimer's disease (Jack et al., 2018)** (and/or 2024 Revised Criteria)
   - Recommended filename: `nia_aa_2018_framework.pdf`
   - DOI: `10.1016/j.jalz.2018.02.018`

Verify the exact edition, publication year, and DOI on each PDF cover page and record them in `configs/experiment.yaml` under `rag.guidelines_sources`.
