"""filex_explore.py - read-only exploration of an older filex_clean.db

Never writes to filex_clean.db (it is opened read-only). Everything it builds
goes into a separate small file, working.db, and a few CSVs.

    python filex_explore.py check               # what tables/columns your copy has
    python filex_explore.py --db D:/filex_clean.db --work-db data/working.db build   # other locations
    python filex_explore.py coverage            # rows and words per year -> year_coverage.csv
    python filex_explore.py build               # build working.db (sample + search index)
    python filex_explore.py freq                # candidate homographs per era -> homograph_freq.csv
    python filex_explore.py freq tubo hapon     # ...or only the words you list
    python filex_explore.py kwic tubo gabi      # tagging sheet -> kwic_<word>.csv
    python filex_explore.py export              # one .txt per era for AntConc -> antconc_corpus/

Numbers from this script are EXPLORATORY. They come from clean_texts, before
the OCR repairs, and the two digital eras are thinned out. Use the v5 tables
(corpus_balanced_v5) for anything that goes in the paper.
"""
import argparse, csv, random, re, sqlite3, sys, unicodedata
from collections import Counter, defaultdict

SRC_DB = "filex_clean.db"
WORK_DB = "working.db"

# Table 4.1 of the paper. 1901 belongs to the Reform era (Section 4.1.6 note).
ERAS = [
    ("The Philippines in the 19th Century",                 1800, 1871),
    ("Era of Reform and Revolution",                        1872, 1901),
    ("American Colonial Era",                               1902, 1934),
    ("Commonwealth",                                        1935, 1941),
    ("Japanese Occupation",                                 1942, 1945),
    ("Postwar & National Language Development Era",         1946, 1972),
    ("Martial Law Years & Bilingual Policy Era",            1973, 1985),
    ("Democratic Restoration & Constitutional Filipino Era", 1986, 1993),
    ("Rise of Digital Communication Era",                   1994, 2010),
    ("Digital-Dominant Contemporary Era",                   2011, 2022),
]

# Same rule as drop_threshold.ipynb / the paper's language filter.
FILTER = """(lang_prob >= 0.3 OR lang_prob = -1 OR lang_prob IS NULL)
            AND word_count >= 5
            AND CAST(year AS INTEGER) BETWEEN 1800 AND 2022"""

# Book eras are kept whole. The digital eras are huge, so keep 1 row in N
# (by rowid, so the sample is the same every run).
KEEP_ONE_IN = {"Rise of Digital Communication Era": 5,          # ~49k of 245k rows
               "Digital-Dominant Contemporary Era": 1000}       # ~54k of 54M rows

CANDIDATES = ["tubo", "lalaki", "bata", "gabi", "mukha", "araw", "panahon",
              "hapon", "wika", "manga", "baga", "ate", "me", "may", "at",
              "puno", "aso", "bukas", "kita", "basa", "suka"]


def era_of(year):
    for name, a, b in ERAS:
        if a <= year <= b:
            return name
    return None


def src_conn():
    try:
        return sqlite3.connect(f"file:{SRC_DB}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        sys.exit(f"Cannot open {SRC_DB}. Pass --db <path to filex_clean.db> or run this script in the database's folder.")


# ---------- text helpers (mirror the paper's tokenizer: lowercase, strip accents, keep ñ) ----------
def _fold_char(c):
    if c in "ñÑ":
        return c
    base = "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))
    return base if len(base) == 1 else c

def fold(text):
    """Lowercase + strip accents, keeping the SAME length so positions map back to the original."""
    return "".join(_fold_char(c) for c in text).lower()

TOKEN = re.compile(r"[a-zñ]+(?:-[a-zñ]+)*")


# ---------- commands ----------
def cmd_check(_):
    con = src_conn()
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("Tables:", tables)
    for t in ["corpus_balanced_v5", "corpus_final_clean"]:
        if t in tables:
            print(f"\n{t} by era:")
            for era, n in con.execute(f"SELECT era_v2, COUNT(*) FROM {t} GROUP BY era_v2 ORDER BY MIN(year)"):
                print(f"  {era}: {n:,}")
    if "clean_texts" in tables:
        cols = [r[1] for r in con.execute("PRAGMA table_info(clean_texts)")]
        print("\nclean_texts columns:", cols)
        print("Counting clean_texts rows (takes a minute)...")
        n = con.execute("SELECT COUNT(*) FROM clean_texts").fetchone()[0]
        print(f"clean_texts rows: {n:,}  (the paper's number is 59,681,315)")
    else:
        print("\nNo clean_texts table - this copy can't be used for exploration.")


def cmd_coverage(_):
    con = src_conn()
    print("Scanning clean_texts (a few minutes)...")
    rows = con.execute(f"""SELECT CAST(year AS INTEGER), COUNT(*), SUM(word_count)
                           FROM clean_texts WHERE {FILTER} GROUP BY 1 ORDER BY 1""").fetchall()
    with open("year_coverage.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "era", "rows", "words"])
        for y, n, words in rows:
            w.writerow([y, era_of(y), n, words or 0])
    have = {y for y, _, _ in rows}
    missing = [y for y in range(1800, 2023) if y not in have]
    print(f"Wrote year_coverage.csv: {len(rows)} years with text.")
    print(f"{len(missing)} years have no text at all, e.g. {missing[:15]}{' ...' if len(missing) > 15 else ''}")


def cmd_build(_):
    con = src_conn()
    cols = {r[1] for r in con.execute("PRAGMA table_info(clean_texts)")}
    title = "title" if "title" in cols else "NULL"
    src_type = "source_type" if "source_type" in cols else "NULL"

    digital = " OR ".join(
        f"(CAST(year AS INTEGER) BETWEEN {a} AND {b} AND rowid % {KEEP_ONE_IN[name]} = 0)"
        for name, a, b in ERAS if name in KEEP_ONE_IN)
    sql = f"""SELECT rowid, CAST(year AS INTEGER), source, {src_type}, {title}, clean_text
              FROM clean_texts
              WHERE {FILTER} AND (CAST(year AS INTEGER) < 1994 OR {digital})"""

    out = sqlite3.connect(WORK_DB)
    out.executescript("""
        DROP TABLE IF EXISTS docs_fts;
        DROP TABLE IF EXISTS docs;
        CREATE TABLE docs (id INTEGER PRIMARY KEY, src_rowid INT, era TEXT, year INT,
                           source TEXT, source_type TEXT, title TEXT, text TEXT);
    """)
    print("Copying rows into working.db (scans the whole table once; ~10-30 minutes)...")
    cur, n = con.execute(sql), 0
    while True:
        batch = cur.fetchmany(20_000)
        if not batch:
            break
        out.executemany("INSERT INTO docs (src_rowid, era, year, source, source_type, title, text) "
                        "VALUES (?,?,?,?,?,?,?)",
                        [(r, era_of(y), y, s, st, t, txt) for r, y, s, st, t, txt in batch if txt])
        out.commit()
        n += len(batch)
        print(f"  {n:,} rows", end="\r")
    print(f"\nCopied {n:,} rows. Building the search index...")
    out.executescript("""
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            text, content='docs', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
        INSERT INTO docs_fts(docs_fts) VALUES('rebuild');
        CREATE INDEX idx_docs_era ON docs(era);
    """)
    print("\nRows per era in working.db:")
    for era, k in out.execute("SELECT era, COUNT(*) FROM docs GROUP BY era ORDER BY MIN(year)"):
        note = f"  (1 in {KEEP_ONE_IN[era]} sampled)" if era in KEEP_ONE_IN else ""
        print(f"  {era}: {k:,}{note}")


def work_conn():
    try:
        out = sqlite3.connect(f"file:{WORK_DB}?mode=ro", uri=True)
        out.execute("SELECT 1 FROM docs LIMIT 1")
        return out
    except sqlite3.OperationalError:
        sys.exit("working.db not found. Run:  python filex_explore.py build")


def cmd_freq(args):
    words = [fold(w) for w in (args.words or CANDIDATES)]
    target = set(words)
    out = work_conn()
    totals, counts = Counter(), defaultdict(Counter)
    print("Counting tokens per era...")
    for era, text in out.execute("SELECT era, text FROM docs"):
        toks = TOKEN.findall(fold(text))
        totals[era] += len(toks)
        for t in toks:
            if t in target:
                counts[era][t] += 1
    with open("homograph_freq.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word", "era", "count", "era_tokens", "per_10k"])
        for word in words:
            for era, _, _ in ERAS:
                c, tot = counts[era][word], totals[era]
                w.writerow([word, era, c, tot, round(c / tot * 10_000, 2) if tot else 0])
    print("Wrote homograph_freq.csv. Rough rule: keep a word only if it has ~20+ hits")
    print("in the eras you want to compare (look at the count column, not per_10k).")


def cmd_kwic(args):
    if not args.words:
        sys.exit("List the words, e.g.:  python filex_explore.py kwic tubo gabi")
    out = work_conn()
    rng = random.Random(42)
    for raw in args.words:
        word = fold(raw)
        pat = re.compile(rf"(?<![a-zñ-]){re.escape(word)}(?![a-zñ-])")
        rows = []
        for era, _, _ in ERAS:
            # Reservoir sampling: every hit in the era has the same chance of being
            # picked, without keeping all hits in memory.
            sample, seen = [], 0
            q = out.execute("""SELECT d.year, d.source, d.source_type, d.title, d.text
                               FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid
                               WHERE docs_fts MATCH ? AND d.era = ?""", (f'"{word}"', era))
            for year, source, stype, title, text in q:
                folded = fold(text)
                for m in pat.finditer(folded):
                    seen += 1
                    if len(sample) < args.per_era:
                        slot = len(sample)
                        sample.append(None)
                    else:
                        slot = rng.randrange(seen)
                        if slot >= args.per_era:
                            continue
                    s, e = m.span()
                    left = text[max(0, s - args.width):s].replace("\n", " ")
                    right = text[e:e + args.width].replace("\n", " ")
                    sample[slot] = [raw, era, year, source, stype, title, left, text[s:e], right]
            sample.sort(key=lambda h: (h[2] or 0))   # oldest first within the era
            for h in sample:
                rows.append(h + ["", ""])          # sense, note: filled in by hand
            print(f"  {raw} | {era}: {seen} hits found, {len(sample)} kept")
        fname = f"kwic_{word}.csv"
        with open(fname, "w", newline="", encoding="utf-8-sig") as f:   # -sig so Excel shows ñ correctly
            w = csv.writer(f)
            w.writerow(["word", "era", "year", "source", "source_type", "title",
                        "left_context", "keyword", "right_context", "sense", "note"])
            w.writerows(rows)
        print(f"Wrote {fname}\n")


def cmd_export(_):
    """One UTF-8 .txt file per era from working.db, ready to load into AntConc."""
    import os
    out = work_conn()
    os.makedirs("antconc_corpus", exist_ok=True)
    for i, (era, a, b) in enumerate(ERAS, 1):
        safe = re.sub(r"[^A-Za-z0-9]+", "_", era).strip("_")
        path = os.path.join("antconc_corpus", f"{i:02d}_{safe}.txt")
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for (text,) in out.execute("SELECT text FROM docs WHERE era = ? ORDER BY year, id", (era,)):
                f.write(text.replace("\r", " ").strip() + "\n\n")
                n += 1
        note = f" (1 in {KEEP_ONE_IN[era]} sample)" if era in KEEP_ONE_IN else ""
        print(f"  {path}: {n:,} documents{note}")
    print("Done. In AntConc: File > Open Corpus Manager, add the files, then search in KWIC.")


def main():
    global SRC_DB, WORK_DB
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=SRC_DB, help="path to filex_clean.db (default: filex_clean.db in this folder)")
    p.add_argument("--work-db", default=WORK_DB, help="path to working.db (default: working.db in this folder)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    sub.add_parser("export").set_defaults(fn=cmd_export)
    f = sub.add_parser("freq");  f.add_argument("words", nargs="*"); f.set_defaults(fn=cmd_freq)
    k = sub.add_parser("kwic");  k.add_argument("words", nargs="*")
    k.add_argument("--per-era", type=int, default=25); k.add_argument("--width", type=int, default=60)
    k.set_defaults(fn=cmd_kwic)
    args = p.parse_args()
    SRC_DB, WORK_DB = args.db, args.work_db
    args.fn(args)


if __name__ == "__main__":
    main()
