"""downsample_corpus_v2.py

Builds corpus_balanced_v2 from corpus_final using the new eras (era_v2).

Strategy:
- Token cap: 160,000 per era (about the Japanese Occupation's yield of 160,700)
- Eras at or below the cap: kept whole
- Rise of Digital and Contemporary (above the cap): stratified by source_type, then sampled
- All other eras: random sample to the cap
- Reproducible: sampling order comes from a seeded hash of rowid, not SQLite RANDOM()
"""

import sqlite3

DB_PATH = "filex_clean.db"
OUT_TABLE = "corpus_balanced_v2"
TOKEN_CAP = 160_000
SEED = 42
MIN_WORDS = 5         # smallest document in corpus_final
MAX_SKIPS = 2_000     # stop looking for a document that fits after this many misses in a row
INSERT_CHUNK = 500    # rowids per INSERT ... SELECT

STRATIFIED_ERAS = {"Rise of Digital", "Contemporary"}
STRATIFY_MODE = "equal"   # "equal" = same tokens per source_type; "proportional" = keep the natural mix

ERA_ORDER = [
    "Spanish Colonial",
    "Reform, Revolution & Nationalism",
    "American Colonial",
    "Commonwealth",
    "Japanese Occupation",
    "Postwar & National Language",
    "Marcos Regime & Bilingual Policy",
    "Democratic Restoration",
    "Rise of Digital",
    "Contemporary",
]

COLS = ("doc_id, source_corpus, source, source_type, year, era_v2, "
        "title, clean_text, word_count, lang, lang_prob")

ALL = object()   # marker for "no source_type filter"


def make_hash(seed):
    """Seeded splitmix64 hash: same seed + same rowid = same value, every run."""
    mask = (1 << 64) - 1
    offset = (seed * 0x9E3779B97F4A7C15) & mask

    def h(x):
        z = (x + offset + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF
    return h


def create_output_table(conn):
    conn.execute(f"DROP TABLE IF EXISTS {OUT_TABLE}")
    conn.execute(f"""
        CREATE TABLE {OUT_TABLE} (
            doc_id        TEXT,
            source_corpus TEXT,
            source        TEXT,
            source_type   TEXT,
            year          INT,
            era_v2        TEXT,
            title         TEXT,
            clean_text    TEXT,
            word_count    INT,
            lang          TEXT,
            lang_prob     REAL
        )
    """)
    conn.commit()
    print(f"{OUT_TABLE} created.\n")


def allocate(available, cap):
    """Split the cap across source types.
    equal: same share each; a type with less than its share gives all it has and
           the remainder is split among the others.
    proportional: shares follow each type's natural size."""
    if STRATIFY_MODE == "proportional":
        total = sum(available.values())
        return {k: int(v / total * cap) for k, v in available.items()}

    alloc, pending, remaining = {}, dict(available), cap
    while pending:
        share = remaining // len(pending)
        small = {k: v for k, v in pending.items() if v <= share}
        if not small:
            for k in pending:
                alloc[k] = share
            break
        for k, v in small.items():
            alloc[k] = v
            remaining -= v
            del pending[k]
    return alloc


def pick_rowids(conn, era, cap, source_type=ALL):
    """Walk the era (or stratum) in seeded random order and pick whole documents until the cap is full."""
    if source_type is ALL:
        cur = conn.execute(
            "SELECT rowid, word_count FROM corpus_final "
            "WHERE era_v2 = ? ORDER BY hrand(rowid)", (era,))
    else:
        cur = conn.execute(
            "SELECT rowid, word_count FROM corpus_final "
            "WHERE era_v2 = ? AND source_type IS ? ORDER BY hrand(rowid)",
            (era, source_type))

    picked, total, skips = [], 0, 0
    for rowid, wc in cur:
        wc = wc or 0
        if total + wc > cap:
            skips += 1
            if skips >= MAX_SKIPS or cap - total < MIN_WORDS:
                break
            continue
        picked.append(rowid)
        total += wc
        skips = 0
        if cap - total < MIN_WORDS:
            break
    cur.close()
    return picked, total


def copy_rows(conn, rowids):
    for i in range(0, len(rowids), INSERT_CHUNK):
        chunk = rowids[i:i + INSERT_CHUNK]
        marks = ",".join("?" * len(chunk))
        conn.execute(
            f"INSERT INTO {OUT_TABLE} ({COLS}) "
            f"SELECT {COLS} FROM corpus_final WHERE rowid IN ({marks})", chunk)
    conn.commit()


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.create_function("hrand", 1, make_hash(SEED), deterministic=True)
    create_output_table(conn)

    for era in ERA_ORDER:
        docs, tokens = conn.execute(
            "SELECT COUNT(*), SUM(word_count) FROM corpus_final WHERE era_v2 = ?", (era,)
        ).fetchone()
        tokens = tokens or 0
        print(f"[{era}]  docs: {docs:,} | tokens: {tokens:,}")

        if docs == 0:
            print("  no rows, skipped\n")
            continue

        if tokens <= TOKEN_CAP:
            conn.execute(
                f"INSERT INTO {OUT_TABLE} ({COLS}) "
                f"SELECT {COLS} FROM corpus_final WHERE era_v2 = ?", (era,))
            conn.commit()
            print("  at or below cap: kept all\n")

        elif era in STRATIFIED_ERAS:
            avail = dict(conn.execute(
                "SELECT source_type, SUM(word_count) FROM corpus_final "
                "WHERE era_v2 = ? GROUP BY source_type", (era,)).fetchall())
            alloc = allocate(avail, TOKEN_CAP)
            print(f"  above cap: stratified by source_type ({STRATIFY_MODE})")
            inserted = 0
            for st, sub_cap in alloc.items():
                picked, got = pick_rowids(conn, era, sub_cap, st)
                copy_rows(conn, picked)
                inserted += got
                print(f"    [{st}] target {sub_cap:,} | got {got:,} tokens")
            print(f"  total inserted: {inserted:,} tokens\n")

        else:
            picked, got = pick_rowids(conn, era, TOKEN_CAP)
            copy_rows(conn, picked)
            print(f"  above cap: random sample | {got:,} tokens\n")

    print("=" * 50)
    print(f"Done. Era distribution in {OUT_TABLE}:")
    for era, d, t in conn.execute(f"""
        SELECT era_v2, COUNT(*), SUM(word_count) FROM {OUT_TABLE}
        GROUP BY era_v2 ORDER BY MIN(year)"""):
        print(f"  {era:<35} docs: {d:>8,} | tokens: {t:>10,}")

    print("\nSource types in the stratified eras:")
    for era, st, d, t in conn.execute(f"""
        SELECT era_v2, source_type, COUNT(*), SUM(word_count) FROM {OUT_TABLE}
        WHERE era_v2 IN ('Rise of Digital', 'Contemporary')
        GROUP BY era_v2, source_type ORDER BY MIN(year), 4 DESC"""):
        print(f"  {era:<18} {str(st):<14} docs: {d:>7,} | tokens: {t:>9,}")

    conn.close()


if __name__ == "__main__":
    main()