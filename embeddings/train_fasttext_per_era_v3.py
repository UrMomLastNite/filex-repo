"""Train one FastText model per era_v2 from filex_clean.db/corpus_final_clean.

Reads era assignments from the era_v2 column in corpus_final_clean. Documents are
streamed from SQLite in chunks so the entire corpus is not loaded into pandas or
held in memory as a list of sentences. Each doc_id is kept as a separate training
sentence, preventing context from crossing document boundaries.

How to run:
    py -3.12 train_fasttext_per_era_v3.py --filex-clean-db filex_clean.db \
        --out-dir fasttext_models_era --export-vectors

Outputs:
- fasttext_models_era/fasttext_{safe_era}.model: Gensim FastText model for each era_v2 (or merged group)
- fasttext_models_era/vectors_{safe_era}.txt: text vectors in word2vec format (if --export-vectors)
- fasttext_models_era/counts_{safe_era}.tsv: per-word frequencies (if --export-vectors)
- fasttext_models_era/fasttext_summary_era_v2.csv: summary of training and OOV stats per era
- fasttext_models_era/fasttext_anchor_word_similarities_era_v2.csv: top similar words for each anchor   


"""
from __future__ import annotations

import argparse
import gc
import re
from pathlib import Path
import json
import math
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd
from gensim.models import FastText
from sqlalchemy import bindparam, create_engine
from sqlalchemy import text as sql_text


PUNCT_ONLY_RE = re.compile(r"^\W+$", re.UNICODE)

ERA_V2_ORDER = [
    "Era of Reform and Revolution",
    "American Colonial Era",
    "Commonwealth",
    "Japanese Occupation",
    "Postwar & National Language Development Era",
    "Martial Law Years & Bilingual Policy Era",
    "Democratic Restoration & Constitutional Filipino Era",
    "Rise of Digital Communication Era",
    "Digital-Dominant Contemporary Era",
]

# Updated anchor set used by the revised semantic-drift analysis.
ANCHOR_WORDS = [
    "anak", "anac", "buhay", "buhai", "araw", "arao",
    "tubig", "langit", "gabi", "gutom", "katawan", "ilog",
    "taon", "tauon", "catauan",
    "tao", "tauo", "babae", "babai", "babaye", "panahon", "bayan", "baian",
    "kaibigan", "caibigan", "kerida", "querida", "bahay", "bahai",
    "patong", "papel", "libre", "siguro", "seguro",
]


def tokenize_whitespace_lowercase(text: Optional[str]) -> List[str]:
    if not text:
        return []
    return [
        token for token in (t.lower() for t in str(text).split())
        if token and not PUNCT_ONLY_RE.match(token)
    ]


def safe_era(era: str) -> str:
    era = str(era).replace("/", "_").replace("\\", "_").replace(" ", "_")
    era = re.sub(r"[^A-Za-z0-9_\-.]+", "_", era)
    return era


def ensure_out_dir(out_dir: str) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


class EraSentenceIterator:
    """Re-iterable, chunked reader yielding one token list per doc_id."""

    def __init__(
        self,
        engine,
        era: "str | Sequence[str]",
        chunk_size: int = 5000,
        max_docs: Optional[int] = None,
        max_sentences: Optional[int] = None,
    ):
        self.engine = engine
        # A group may contain several era_v2 labels (used when merging small eras).
        self.eras = [era] if isinstance(era, str) else list(era)
        self.chunk_size = chunk_size
        self.max_docs = max_docs
        self.max_sentences = max_sentences

    def __iter__(self) -> Iterator[List[str]]:
        sql = """
            SELECT doc_id, clean_text
            FROM corpus_final_clean
            WHERE era_v2 IN :eras
              AND clean_text IS NOT NULL
              AND TRIM(clean_text) <> ''
            ORDER BY doc_id
        """
        stmt = sql_text(sql).bindparams(bindparam("eras", expanding=True))
        docs_yielded = 0
        sentences_yielded = 0
        current_doc_id = None
        current_text_parts: List[str] = []

        def limit_reached() -> bool:
            return (
                (self.max_docs is not None and docs_yielded >= self.max_docs)
                or (
                    self.max_sentences is not None
                    and sentences_yielded >= self.max_sentences
                )
            )

        def tokenize_current_document() -> List[str]:
            return tokenize_whitespace_lowercase(" ".join(current_text_parts))

        with self.engine.connect() as conn:
            chunks = pd.read_sql_query(
                stmt, conn, params={"eras": self.eras}, chunksize=self.chunk_size
            )
            for chunk in chunks:
                for row in chunk.itertuples(index=False):
                    doc_id = row.doc_id
                    text = row.clean_text
                    if pd.isna(text):
                        text = ""

                    if current_doc_id is None:
                        current_doc_id = doc_id

                    if doc_id != current_doc_id:
                        tokens = tokenize_current_document()
                        if tokens:
                            # Check before yielding so the limit is never exceeded.
                            if limit_reached():
                                return
                            yield tokens
                            docs_yielded += 1
                            sentences_yielded += 1
                        current_doc_id = doc_id
                        current_text_parts = []

                    if text:
                        current_text_parts.append(str(text))

            # Flush the final document, applying the same limits as all others.
            if current_doc_id is not None:
                tokens = tokenize_current_document()
                if tokens and not limit_reached():
                    yield tokens
                    docs_yielded += 1
                    sentences_yielded += 1


def count_docs_for_era(engine, era: "str | Sequence[str]") -> int:
    eras = [era] if isinstance(era, str) else list(era)
    stmt = sql_text("""
        SELECT COUNT(DISTINCT doc_id)
        FROM corpus_final_clean
        WHERE era_v2 IN :eras
          AND clean_text IS NOT NULL
          AND TRIM(clean_text) <> ''
    """).bindparams(bindparam("eras", expanding=True))
    with engine.connect() as conn:
        return int(conn.execute(stmt, {"eras": eras}).scalar_one())


def load_merge_map(path: Optional[str]) -> Dict[str, List[str]]:
    """Optional JSON: {"Merged group name": ["era_v2 label", "era_v2 label"], ...}"""
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(name): [str(e) for e in members] for name, members in data.items()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train FastText models per era_v2 from filex_clean.db/corpus_final_clean"
    )
    parser.add_argument("--filex-clean-db", default="filex_clean.db",
                        help="SQLite database containing corpus_final_clean with era_v2")
    parser.add_argument("--out-dir", default="fasttext_models_era_v2")
    parser.add_argument("--vector-size", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=2,
                        help="Minimum token frequency before any vocabulary cap")
    parser.add_argument(
        "--max-final-vocab", type=int, default=250_000,
        help=("Maximum vocabulary size per era (default: 250000). Gensim "
              "raises the effective min_count as needed for very large eras, "
              "preventing millions of rare types from exhausting RAM. Use 0 "
              "to disable this cap; keep the setting consistent across eras."),
    )
    parser.add_argument(
        "--bucket", type=int, default=200_000,
        help=("FastText character n-gram hash buckets (default: 200000). "
              "Lower values substantially reduce memory use; keep this value "
              "consistent across eras for comparable models."),
    )
    parser.add_argument("--epochs", type=int, default=20,
                        help="Epochs per era (default raised from 5; 5 undertrains "
                             "small eras). Ignored when --target-token-passes > 0.")
    parser.add_argument(
        "--target-token-passes", type=int, default=0,
        help=("If > 0, choose epochs per era so that epochs * era_tokens is about "
              "this many token updates (e.g. 30000000), clamped to "
              "[--min-epochs, --max-epochs]. Gives small eras more epochs so "
              "every era gets a comparable amount of training."),
    )
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument(
        "--merge-eras", default=None,
        help=("Optional JSON file mapping a merged group name to a list of era_v2 "
              "labels, e.g. {\"Commonwealth-to-Postwar\": [\"Commonwealth\", "
              "\"Japanese Occupation\", \"Postwar & National Language "
              "Development Era\"]}. Member eras are trained as ONE model. Merging "
              "changes the unit of analysis, so try more epochs first."),
    )
    parser.add_argument("--sg", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-vectors", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=5000,
                        help="Number of database rows read per chunk")
    parser.add_argument("--max-doc-ids", type=int, default=None,
                        help="Optional document cap per era for testing")
    parser.add_argument("--max-sentences", type=int, default=None,
                        help="Optional sentence cap per era for testing")
    parser.add_argument("--debug-era", default=None,
                        help="Print diagnostics for this exact era_v2 label")
    parser.add_argument("--debug-sample-tokens", type=int, default=50)
    parser.add_argument("--anchor-topn", type=int, default=5)
    parser.add_argument("--limit-positions", type=int, default=0,
                        help="Cap tokens scanned for OOV stats; 0 means no cap")
    args = parser.parse_args()

    db_path = Path(args.filex_clean_db).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Pass the path using --filex-clean-db."
        )
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    out_dir = ensure_out_dir(args.out_dir)

    with engine.connect() as conn:
        table_check = conn.exec_driver_sql("""
            SELECT name FROM sqlite_master
            WHERE type='table' AND name='corpus_final_clean'
        """).fetchone()
        if table_check is None:
            raise RuntimeError(f"{db_path} does not contain table corpus_final_clean.")
        columns = {
            row[1] for row in conn.exec_driver_sql(
                "PRAGMA table_info(corpus_final_clean)"
            ).fetchall()
        }
        missing_cols = {"doc_id", "era_v2", "clean_text"} - columns
        if missing_cols:
            raise RuntimeError(
                "corpus_final_clean is missing required columns: "
                + ", ".join(sorted(missing_cols))
            )
        eras_in_db = [
            str(row[0]) for row in conn.exec_driver_sql(
                "SELECT DISTINCT era_v2 FROM corpus_final_clean "
                "WHERE era_v2 IS NOT NULL"
            ).fetchall()
        ]

    era_set = set(eras_in_db)
    eras = [era for era in ERA_V2_ORDER if era in era_set]
    extras = sorted(era_set - set(eras))
    eras.extend(extras)

    # Optional merging: replace member eras with one training group.
    merge_map = load_merge_map(args.merge_eras)
    group_members: Dict[str, List[str]] = {era: [era] for era in eras}
    for group_name, members in merge_map.items():
        unknown = [m for m in members if m not in era_set]
        if unknown:
            raise RuntimeError(f"--merge-eras: unknown era_v2 labels {unknown}")
        first = min(eras.index(m) for m in members)
        eras = [e for e in eras if e not in members]
        eras.insert(min(first, len(eras)), group_name)
        for m in members:
            group_members.pop(m, None)
        group_members[group_name] = list(members)

    missing_expected = [era for era in ERA_V2_ORDER if era not in era_set]
    print(f"Database: {db_path}")
    print(f"Output directory: {out_dir.resolve()}")
    print(f"FastText settings: vector_size={args.vector_size}, window={args.window}, "
          f"min_count={args.min_count}, max_final_vocab="
          f"{args.max_final_vocab if args.max_final_vocab > 0 else 'disabled'}, "
          f"bucket={args.bucket}, epochs="
          f"{'auto(target ' + str(args.target_token_passes) + ' token updates)' if args.target_token_passes > 0 else args.epochs}")
    if merge_map:
        print(f"[INFO] Merged training groups: {merge_map}")
    print(f"Found {len(eras_in_db)} distinct non-null era_v2 labels.")
    if missing_expected:
        print("[WARNING] Expected era_v2 labels not found:")
        for era in missing_expected:
            print(f"  - {era}")
    if extras:
        print("[INFO] Additional era_v2 labels found and will also be trained:")
        for era in extras:
            print(f"  - {era}")
    if not eras:
        raise RuntimeError("No non-null era_v2 values found in corpus_final_clean.")

    summary_rows: List[Dict[str, object]] = []
    anchor_rows: List[Dict[str, object]] = []
    limit_positions = None if args.limit_positions <= 0 else args.limit_positions

    for era in eras:
        total_docs = count_docs_for_era(engine, group_members[era])
        if total_docs == 0:
            print(f"[SKIP] {era!r}: no documents with non-empty clean_text")
            continue

        max_docs = args.max_doc_ids
        if max_docs is None:
            max_docs = None

        sentences = EraSentenceIterator(
            engine, group_members[era], chunk_size=args.chunk_size,
            max_docs=max_docs, max_sentences=args.max_sentences,
        )

        if args.debug_era == era:
            sample_iter = iter(sentences)
            sample = next(sample_iter, None)
            print(f"\n[DEBUG] era_v2={era!r}")
            print(f"[DEBUG] documents in database with non-empty text={total_docs:,}")
            if sample:
                print(f"[DEBUG] first document token count={len(sample):,}")
                print(f"[DEBUG] sample tokens={sample[:args.debug_sample_tokens]}")
            else:
                print("[DEBUG] iterator yielded no tokenized documents")

        # Re-iterable source: Gensim can make a vocabulary pass and a training pass
        # without loading all documents/sentences into RAM.
        model = FastText(
            vector_size=args.vector_size,
            window=args.window,
            min_count=args.min_count,
            max_final_vocab=(args.max_final_vocab if args.max_final_vocab > 0 else None),
            bucket=args.bucket,
            workers=args.workers,
            sg=args.sg,
            seed=args.seed,
        )
        model.build_vocab(corpus_iterable=sentences)
        if len(model.wv) == 0:
            raise RuntimeError(
                f"No vocabulary built for era_v2={era!r}; check clean_text and min_count."
            )
        era_tokens = int(model.corpus_total_words)
        if args.target_token_passes > 0:
            era_epochs = int(min(args.max_epochs, max(
                args.min_epochs,
                math.ceil(args.target_token_passes / max(era_tokens, 1)),
            )))
        else:
            era_epochs = args.epochs
        print(f"[TRAIN] {era}: tokens={era_tokens:,} epochs={era_epochs}")
        model.train(
            corpus_iterable=sentences,
            total_examples=model.corpus_count,
            epochs=era_epochs,
        )

        era_safe = safe_era(era)
        model_path = out_dir / f"fasttext_{era_safe}.model"
        model.save(str(model_path))
        vectors_path = out_dir / f"vectors_{era_safe}.txt"
        if args.export_vectors:
            model.wv.save_word2vec_format(str(vectors_path), binary=False)
            # Per-word frequencies, used by the drift script's minimum-count rule.
            # Written by hand (no CSV quoting): tokens are whitespace-split, so
            # they can never contain a tab, and tokens like '"siguro' stay intact.
            with open(out_dir / f"counts_{era_safe}.tsv", "w", encoding="utf-8",
                      newline="\n") as fh:
                fh.write("word\tcount\n")
                for w in model.wv.index_to_key:
                    fh.write(f"{w}\t{int(model.wv.get_vecattr(w, 'count'))}\n")

        # Count actual tokens and vocabulary coverage in a fresh streamed pass.
        total_tokens = 0
        in_vocab = 0
        for sentence in sentences:
            for word in sentence:
                if limit_positions is not None and total_tokens >= limit_positions:
                    break
                total_tokens += 1
                if word in model.wv:
                    in_vocab += 1
            if limit_positions is not None and total_tokens >= limit_positions:
                break
        oov = total_tokens - in_vocab
        oov_pct = (oov / total_tokens * 100.0) if total_tokens else 0.0

        summary_rows.append({
            "EraV2": era,
            "DocumentsInDatabase": total_docs,
            "TrainingSentences": model.corpus_count,
            "TotalTokensInVocabPass": era_tokens,
            "EpochsUsed": era_epochs,
            "TokensScannedForOOV": total_tokens,
            "VocabSize": len(model.wv),
            "InVocabulary": in_vocab,
            "OOV": oov,
            "OOVPercent": oov_pct,
            "ModelPath": str(model_path),
            "VectorsPath": str(vectors_path) if args.export_vectors else "",
        })

        for anchor in ANCHOR_WORDS:
            if anchor not in model.wv:
                anchor_rows.append({
                    "EraV2": era,
                    "AnchorWord": anchor,
                    "SimilarWord": "",
                    "CosineSimilarity": np.nan,
                    "Status": "anchor_not_in_vocab",
                })
                continue
            for sim_word, score in model.wv.most_similar(
                anchor, topn=args.anchor_topn
            ):
                anchor_rows.append({
                    "EraV2": era,
                    "AnchorWord": anchor,
                    "SimilarWord": sim_word,
                    "CosineSimilarity": float(score),
                    "Status": "ok",
                })

        print(
            f"[DONE] {era}: docs={total_docs:,} "
            f"sentences={model.corpus_count:,} vocab={len(model.wv):,}"
        )
        # Release model arrays before initializing the next era. This helps
        # prevent memory from accumulating over the sequential training loop.
        del model
        gc.collect()

    summary_path = out_dir / "fasttext_summary_era_v2.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    anchor_csv_path = out_dir / "fasttext_anchor_word_similarities_era_v2.csv"
    pd.DataFrame(anchor_rows).to_csv(anchor_csv_path, index=False)

    print("\nSaved outputs:")
    print(f"- {summary_path}")
    print(f"- {anchor_csv_path}")
    if args.export_vectors:
        print("- Per-era vectors_{safe_era}.txt files for semantic-drift analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())