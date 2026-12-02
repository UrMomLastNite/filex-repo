# FiLex: A Longitudinal Computational Analysis of Linguistic Change in Filipino Texts

Undergraduate Thesis — Department of Software Technology, College of Computer Studies, De La Salle University (November 2026).

**Authors:** Rizza Mikaella Chan, Joshua Alexander Laxa, Francine Meryl Antoinette Perez, and Dalrianne Francesca Togado  
**Adviser:** Mr. Nathaniel Oco

---

## Overview

FiLex examines lexical, orthographic, syntactic, and semantic change in written Filipino across nine historical eras from **1872 to 2022** (with texts dating from **1879 to 2022**), combining two dated collections: **COHFIE** (Samson et al., 2023) and the **UPDSP 100-Year Corpus** (J. P. Ilao & Guevara, 2012).

- **Balanced corpus (`corpus_balanced_v6`):** 42,876 text units (1,387,831 words; 1,177,591 tokens), capped at 160,000 words per era, used for TF-IDF, relative frequency, n-grams, and source checks.
- **Full cleaned corpus (`corpus_final_clean`):** 54,620,735 text units, used for exploratory analysis and per-era FastText word embeddings aligned via Orthogonal Procrustes.

---

## Repository Guide

| Folder / File | Contents | Documentation |
|---|---|---|
| `corpus/` | Era assignment, language filtering, downsampling, and text cleaning | [`corpus/README.md`](corpus/README.md) |
| `analysis/` | TF-IDF, relative frequency, n-grams, source checks, and figures | [`analysis/README.md`](analysis/README.md) |
| `embeddings/` | Per-era FastText embeddings, Procrustes alignment, and model links | [`embeddings/README.md`](embeddings/README.md) |
| `dashboard/` | Interactive FiLex dashboard, orthographic rules, and homographs | [`dashboard/README.md`](dashboard/README.md) |
| `outputs/` | Final aggregated v6 CSVs (TF-IDF, frequencies, n-grams, source checks) | — |
| `figures/` | Lexical analysis figures generated from the v6 outputs | — |
| `filex_text.py` | Shared tokenizer and stopword lists imported by the lexical scripts | — |
| `repair_map_reviewed.csv` | Reviewed OCR word-repair map for the Era of Reform and Revolution | — |

---

## Quick Start

Install Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Regenerate the lexical figures directly from the included v6 outputs (no database required):

```bash
python analysis/make_figures_v6.py
```

For full pipeline reproduction steps, see [`corpus/README.md`](corpus/README.md) and [`analysis/README.md`](analysis/README.md).

---

## Data Access & License

- **License:** The source code and trained models created for FiLex are released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Underlying Corpora:** Raw texts and SQLite databases (`filex_clean.db`) from COHFIE and the UPDSP 100-Year Corpus are **not** included in this repository and remain subject to the terms of their original creators. Aggregated numeric outputs (word frequencies, TF-IDF tables, n-gram counts, and source-check summaries) are provided in `outputs/`.
- **Third-Party Model:** FastText's language identification model (`lid.176.bin`) is not included; download it from [fastText Language Identification](https://fasttext.cc/docs/en/language-identification.html) if rerunning language-filtering checks.

---

## Citation

> Chan, R. M., Laxa, J. A., Perez, F. M. A., & Togado, D. F. (2026). *FiLex: A Longitudinal Computational Analysis of Linguistic Change in Filipino Texts* [Undergraduate thesis]. De La Salle University, Manila.