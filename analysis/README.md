# Lexical Analysis, Validation & Figures (`analysis/`)

This folder contains the notebooks and scripts that run TF-IDF, relative frequency, n-grams, source-concentration checks, sampling verification, and figure generation on the balanced corpus (`corpus_balanced_v6`).

All lexical scripts share the same tokenizer, Unicode normalization, placeholder removal, and stopword lists defined in [`../filex_text.py`](../filex_text.py).

---

## Files & Outputs

| File | Description | Output(s) |
|---|---|---|
| `tf-idf.ipynb` | Computes top-20 TF-IDF terms per era (`scikit-learn` defaults, L2-normalized) | `outputs/tfidf/tfidf_top20_per_era_v6.csv` |
| `normalized_frequencies.py` | Computes word frequencies per 10,000 tokens per era (global floor ≥ 5 occurrences) | `outputs/frequencies/normalized_frequencies_v6.csv` |
| `filex_ngrams.ipynb` | Extracts unigrams, bigrams, and trigrams per million tokens, watch-word rates, and phrase source concentration | `outputs/ngrams_v6/`, `outputs/ngram_source_check_v6.csv` |
| `source_checks_v6.py` | Computes spelling-pair counts, TF-IDF term source dominance, `ay`/`'y` and English function-word breakdowns | `outputs/source_checks_v6/` |
| `replay_rod_books.py` | Replays the seeded Rise of Digital books draw (`downsample_v2.py`) to verify why UPDSP books were skipped by the cap overflow rule | Console report (read-only) |
| `make_figures_v6.py` | Generates the four lexical-analysis PNG figures from the aggregated v6 CSVs | `figures/*.png` |

---

## Running the Scripts

Run commands **from the repository root**:

### Without `filex_clean.db` (uses included v6 CSVs)

```bash
python analysis/make_figures_v6.py
```

### With `filex_clean.db` in the repository root

```bash
python analysis/normalized_frequencies.py
python analysis/source_checks_v6.py
python analysis/replay_rod_books.py
```

For the Jupyter notebooks (`analysis/tf-idf.ipynb` and `analysis/filex_ngrams.ipynb`), launch Jupyter from the repository root and make sure the notebook working directory is the repository root (so `filex_text.py`, `filex_clean.db`, and `outputs/` resolve cleanly).
