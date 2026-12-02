# FiLex Interactive Dashboard, Orthographic Rules & Homographs

A Streamlit dashboard for exploring the FiLex results across the nine eras (1872–2022). This folder also holds the scripts for the orthographic rule pairs and the homograph sense check.

The dashboard only reads finished outputs and does not recompute them. It looks for each file in `dashboard/data/` first, then in the repository's `outputs/` folder. The frequency, n-gram and TF-IDF tables are therefore shared with the lexical analysis and are not duplicated here.

No API keys, passwords, `.env` files or accounts are needed, and the app does not connect to the internet. None of the scripts contain local file locations; database paths are passed as arguments.

---

## Folder Contents

```
dashboard/
├── app.py                    Streamlit dashboard
├── requirements.txt          packages for the dashboard and the scripts in tools/
├── requirements-tools.txt    extra packages for tools/export_semantic_map.py only
├── data/                     dashboard-specific outputs (see "Data Files")
│   └── homograph_review/     reviewed concordance lines, one CSV per homograph
└── tools/                    scripts that rebuild the files in data/
```

---

## How to Run

Run these commands from the **`dashboard/`** folder:

```bash
cd dashboard
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard opens at <http://localhost:8501>. Press `Ctrl + C` in the terminal to stop it.

- Use `python -m streamlit` instead of `streamlit` on computers that block `streamlit.exe`, such as some lab laptops.
- After adding or replacing a file in `data/`, click **Reload data** in the sidebar.
- **Word in context** is the only page that needs a database: `data/working.db` (about 110 MB), which holds the searchable text. It is not committed (see `.gitignore`). Build it with `tools/filex_explore.py` (see below) or get it from the team drive. All other pages work without it.

---

## Pages

| Page | What it shows | Files read |
|---|---|---|
| Overview | Corpus size, eras, and years with text | `corpus_balanced.csv`, `corpus_full.csv`, `year_coverage.csv` |
| Corpus | Words and tokens per era (balanced and full corpus), sources per era | `corpus_balanced.csv`, `corpus_full.csv`, `corpus_sources.csv` |
| Word frequency | Rate per 10,000 tokens of any word across eras | `outputs/frequencies/normalized_frequencies_v6.csv` |
| TF-IDF | Most distinctive words per era | `outputs/tfidf/tfidf_top20_per_era_v6.csv` |
| Spelling and markers | Orthographic shift table (cases grouped by the Ilao & Guevara 2012 rules, with counts) and grammar markers such as *nang*/*ng* | `orthographic_map.csv`, `outputs/frequencies/…`, `outputs/ngrams_v6/ngrams_all_long.csv` |
| Semantic change | Nearest neighbours per era, era-to-era similarity, and semantic map for the anchor words | `anchor_neighbor_topk_by_era.csv`, `semantic_drift_all_anchors.csv`, `semantic_map_points.csv` |
| Word in context | Example lines of a word in each era | `working.db` (not committed) |
| Homographs | Share of each sense of a homograph per era | `homograph_senses.csv` |

---

## Data Files (`dashboard/data/`)

| File | Description | Produced by |
|---|---|---|
| `corpus_balanced.csv`, `corpus_full.csv`, `corpus_sources.csv`, `year_coverage.csv` | Corpus size per era and source | corpus pipeline (`corpus/`) |
| `top_words.csv`, `watch_words.csv` | Frequent words and watch-list words per era (fallback for the frequency page) | lexical analysis |
| `anchor_neighbor_topk_by_era.csv`, `semantic_drift_all_anchors.csv` | Nearest neighbours and drift scores of the anchor words; the stable/changed groups come from the `AnchorGroup` column | embeddings (`embeddings/`) |
| `semantic_map_points.csv` | 2D points for the semantic map | `tools/export_semantic_map.py` |
| `orthographic_map.csv` | 24 older/modern spelling cases, grouped by rule, with the matching Ilao & Guevara (2012) rule and where each is used; the dashboard table shows the cases that occur in the corpus | selected from the rule-pair results |
| `orthographic_shift.csv` | Counts and older-spelling share per pair and era | `tools/make_orthographic_table.py` |
| `rule_pairs_candidates.csv` | All 749 candidate pairs produced by the rules | `tools/find_rule_pairs.py` |
| `rule_pairs_by_era.csv` | Counts of both forms of every candidate pair per era | `tools/find_rule_pairs.py` |
| `rule_pairs_candidates_firstpass.csv` | Candidates with the AI-assisted first-pass `keep` labels | first pass, reviewed by a researcher |
| `rule_pairs_kept_final.csv` | The 534 pairs kept after review, with their rule group | manual review |
| `rule_pairs_summary_by_era.csv` | Kept pairs pooled into 22 rule groups, counts per era | `tools/summarize_rule_pairs.py` |
| `homograph_review/kwic_<word>.csv` | Concordance lines per homograph with the reviewed `sense` label | `tools/filex_explore.py kwic` + manual review |
| `homograph_review/homograph_summary.csv` | Senses and notes per homograph | manual review |
| `homograph_senses.csv` | Number of lines per word, era and sense | `tools/make_homograph_table.py` |

---

## Orthographic Rule Scripts

Run from the `dashboard/` folder. `find_rule_pairs.py` uses the shared tokenizer in the repository root (`../filex_text.py`) automatically.

```bash
# 1. Apply the Ilao & Guevara (2012) rules to the balanced corpus to find candidate spelling pairs
#    -> data/rule_pairs_candidates.csv, data/rule_pairs_by_era.csv   (749 candidates)
python tools/find_rule_pairs.py <path/to/filex_clean.db> --table corpus_balanced_v6 --min-count 5

# 2. Review the candidates: mark real spelling variants (same word, same meaning) with "y"
#    in the keep column, assign a group, and save as data/rule_pairs_kept_final.csv   (534 kept)

# 3. Pool the kept pairs by rule group and era -> data/rule_pairs_summary_by_era.csv   (22 groups)
python tools/summarize_rule_pairs.py data/rule_pairs_kept_final.csv data/rule_pairs_by_era.csv

# 4. Counts and older-spelling share for the dashboard cases in data/orthographic_map.csv
#    -> data/orthographic_shift.csv
python tools/make_orthographic_table.py
```

---

## Homograph Scripts

```bash
# 1. Build the search database (read-only on filex_clean.db; takes 10–30 minutes)
python tools/filex_explore.py --db <path/to/filex_clean.db> --work-db data/working.db build

# 2. Candidate homographs and their counts per era -> homograph_freq.csv
python tools/filex_explore.py --work-db data/working.db freq

# 3. Concordance sheets for the chosen words -> kwic_<word>.csv (fill in the sense column of each)
python tools/filex_explore.py --work-db data/working.db kwic tubo gabi araw --per-era 25

# 4. Count lines per word, era and sense -> data/homograph_senses.csv
python tools/make_homograph_table.py data/homograph_review
```

`filex_explore.py` also has `check` (tables in the database), `coverage` (rows and words per year), and `export` (one text file per era for AntConc). Run `python tools/filex_explore.py --help` for details.

---

## Semantic Map Script

```bash
python -m pip install -r requirements-tools.txt
python tools/export_semantic_map.py --models-dir <folder with the era FastText models> \
    --variants anchor_variant_groups.json --out data/semantic_map_points.csv
```

The trained FastText models are not in this repository (see [`../embeddings/README.md`](../embeddings/README.md)).

---

## Reproducibility

The following scripts were run on the files in this folder, and each output was byte-for-byte identical to the committed file:

- `make_orthographic_table.py` → `orthographic_shift.csv`
- `make_homograph_table.py data/homograph_review` → `homograph_senses.csv`
- `summarize_rule_pairs.py` → `rule_pairs_summary_by_era.csv`

`find_rule_pairs.py` and `filex_explore.py build` need `filex_clean.db`, which is not redistributed (see the root README).
