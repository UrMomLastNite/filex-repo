# Corpus Construction & Preprocessing (`corpus/`)

This folder contains the notebooks and scripts used to assign historical eras, filter by language score, balance era sizes via downsampling, and clean OCR/duplication artifacts in `filex_clean.db`.

---

## Files

| File | Purpose |
|---|---|
| `new_eras.ipynb` | Assigns documents to the historical era framework |
| `drop_threshold.ipynb` | Filters `clean_texts` (`lang_prob >= 0.3`, `-1`, or `NULL`; `word_count >= 5`) to build `corpus_final` |
| `downsample_v2.py` | Samples each era down to a 160,000-word cap (seed 42; stratified by source type in the two digital eras) to build `corpus_balanced_v2` |
| `edit_eras.ipynb` | Applies the final era labels and boundary adjustments across `corpus_final` and `corpus_balanced_v2` |
| `preprocess.py` | Runs all four post-sampling cleaning stages in one streaming pass on any source table |
| `repair.py` | Standalone Reform-era OCR word-repair script (consolidated into `preprocess.py`; uses `../repair_map_reviewed.csv`) |
| `fix_tildes.py` | Standalone tilde-artifact repair script (consolidated into `preprocess.py`) |

---

## Prerequisites

1. Obtain the underlying collections (COHFIE and the UPDSP 100-Year Corpus) from their respective maintainers and place the assembled SQLite database (`filex_clean.db`) in the **repository root**.
2. *(Optional)* Download fastText's `lid.176.bin` to the repository root if recomputing language confidence scores.

---

## Build Order

Run all steps **from the repository root** in order:

1. **Assign eras:** Run `corpus/new_eras.ipynb`.
2. **Apply language and length filters:** Run `corpus/drop_threshold.ipynb` → creates `corpus_final`.
3. **Downsample to 160,000 words per era:**
   ```bash
   python corpus/downsample_v2.py
   ```
   *(Run before `edit_eras.ipynb`, since `downsample_v2.py` matches the pre-rename era labels.)*
4. **Update era names and boundaries:** Run `corpus/edit_eras.ipynb`.
5. **Run the four cleaning steps** (`m~g`/`n~g` fix, Japanese Occupation & Commonwealth overlap removal, Reform-era OCR word repair using `repair_map_reviewed.csv`, and remaining tilde fixes excluding the two digital eras):
   ```bash
   python corpus/preprocess.py corpus_balanced_v2 corpus_balanced_v5
   python corpus/preprocess.py corpus_final corpus_final_clean
   ```
6. **Exclude Era 1 to create `corpus_balanced_v6`:** Drop rows where `era_v2 = 'The Philippines in the 19th Century'` from `corpus_balanced_v5` (its only 1870 text duplicated the 1879 Reform-era book *Ang Bagong Robinson*).

---

## Resulting Tables

- **`corpus_balanced_v6`** (42,876 rows; 1,387,831 words) — Used for TF-IDF, relative frequency, n-grams, and source checks (`analysis/`).
- **`corpus_final_clean`** (54,620,735 rows) — Used for exploratory analysis and per-era FastText embeddings (`embeddings/`).
