"""Source and concordance checks behind the lexical analysis write-ups.

Reads corpus_balanced_v5 (read-only) and the v5 TF-IDF output, and writes the evidence for every
"X% from source Y" claim and every concordance-based statement to outputs/source_checks/.

    python source_checks.py

Outputs (outputs/source_checks/):
  tfidf_term_sources.csv      top-20 TF-IDF terms per era: sources, top source and share, source types
  word_sources.csv            selected words per era: count per source (source + title + year)
  spelling_pairs.csv          older vs modern spelling counts per era (Figure 1)
  ay_y_by_source.csv          ay and standalone y per source in Postwar and Martial Law
  y_preceding_words.csv       the 10 words most often before standalone y, per era
  y_19th_century.csv          what precedes standalone y in the raw 19th-century text
  english_by_source_type.csv  the / of per era and source type
  nguni_forms.csv             nguni't, bare nguni and ngunit in the raw text, per era
  wika_commonwealth.csv       constructions of wika in the Commonwealth era
  name_markers.csv            words preceding tano and ninay
  wikipedia_institutions.csv  capitalization of college/state/university/foundation in Wikipedia rows
  concordance_samples.txt     seeded random context samples used for the qualitative checks
"""

import collections
import os
import random
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from filex_text import tokenize

DB = "file:filex_clean.db?mode=ro"
TABLE = "corpus_balanced_v6"
OUT = "outputs/source_checks_v6"
SEED = 7

ERAS = [
    "The Philippines in the 19th Century",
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
POSTWAR, MARTIAL, DEMRES = ERAS[5], ERAS[6], ERAS[7]
RISEDIG, CONTEMP = ERAS[8], ERAS[9]

# words whose source distribution is reported in the write-ups
WORDS = ["ako", "akong", "kanyang", "kaniyang", "diyos", "gawain", "tao", "mas", "gusto",
         "kahit", "sana", "batas", "padre", "wika", "apo", "lakay", "college", "state",
         "university", "foundation", "ninay", "tano", "cun"]

SPELLING_PAIRS = [
    ("caniyang", ["caniyang"], ["kaniyang", "kanyang"]),
    ("cung", ["cung", "cun"], ["kung"]),
    ("aco", ["aco"], ["ako"]),
    ("ualang", ["ualang"], ["walang"]),
    ("arao", ["arao"], ["araw"]),
    ("tauo", ["tauo"], ["tao"]),
    ("dios", ["dios"], ["diyos"]),
]


def source_key(src, title, year):
    return f"{src} | {title or ''} | {year}"


def load(con):
    rows = con.execute(
        f"SELECT era_v2, source, source_type, title, year, clean_text FROM {TABLE}"
    ).fetchall()
    return [dict(era=e, source=s, stype=st, title=ti, year=y, text=t or "",
                 key=source_key(s, ti, y)) for e, s, st, ti, y, t in rows]


def tfidf_term_sources(rows, toks):
    top = pd.read_csv("outputs/tfidf/tfidf_top20_per_era_v6.csv", keep_default_na=False)
    want = collections.defaultdict(set)
    for e, t in zip(top.era, top.term):
        want[e].add(t)
    by_src = collections.defaultdict(collections.Counter)
    by_type = collections.defaultdict(collections.Counter)
    for r, c in zip(rows, toks):
        for t in want[r["era"]] & c.keys():
            by_src[(r["era"], t)][r["key"]] += c[t]
            by_type[(r["era"], t)][r["stype"]] += c[t]
    out = []
    for e, t, w in zip(top.era, top.term, top.tfidf):
        c = by_src[(e, t)]
        total = sum(c.values())
        k, v = c.most_common(1)[0]
        out.append(dict(era=e, term=t, tfidf=round(w, 6), count=total, n_sources=len(c),
                        top_source=k, top_share=round(v / total, 3),
                        source_types="; ".join(f"{a}={b}" for a, b in by_type[(e, t)].most_common())))
    return pd.DataFrame(out)


def word_sources(rows, toks):
    out = []
    for r, c in zip(rows, toks):
        for w in WORDS:
            if c[w]:
                out.append(dict(era=r["era"], word=w, source=r["key"], source_type=r["stype"], count=c[w]))
    df = pd.DataFrame(out).groupby(["era", "word", "source", "source_type"], as_index=False)["count"].sum()
    tot = df.groupby(["era", "word"])["count"].transform("sum")
    df["share_of_word_in_era"] = (df["count"] / tot).round(3)
    return df.sort_values(["word", "era", "count"], ascending=[True, True, False])


def spelling_pairs(rows, toks):
    cnt = collections.defaultdict(collections.Counter)
    for r, c in zip(rows, toks):
        cnt[r["era"]].update(c)
    out = []
    for slug, old, new in SPELLING_PAIRS:
        for i, e in enumerate(ERAS, 1):
            o = sum(cnt[e][w] for w in old)
            n = sum(cnt[e][w] for w in new)
            out.append(dict(pair=slug, era_no=i, era=e, older=o, modern=n,
                            older_share=round(o / (o + n), 3) if o + n else None))
    return pd.DataFrame(out)


def ay_y_by_source(rows, toks):
    agg = collections.defaultdict(collections.Counter)
    for r, c in zip(rows, toks):
        if r["era"] in (POSTWAR, MARTIAL):
            a = agg[(r["era"], r["key"])]
            a["tokens"] += sum(c.values())
            a["ay"] += c["ay"]
            a["y"] += c["y"]
    out = [dict(era=e, source=k, **v, ay_plus_y_per_million=round((v["ay"] + v["y"]) / v["tokens"] * 1e6))
           for (e, k), v in agg.items()]
    return pd.DataFrame(out).sort_values(["era", "source"])


def y_preceding(rows):
    prev = collections.defaultdict(collections.Counter)
    for r in rows:
        tk = tokenize(r["text"])
        for i, w in enumerate(tk):
            if w == "y" and i:
                prev[r["era"]][tk[i - 1]] += 1
    out = []
    for e in ERAS:
        total = sum(prev[e].values())
        for rank, (w, n) in enumerate(prev[e].most_common(10), 1):
            out.append(dict(era=e, total_y=total, rank=rank, preceding_word=w, count=n))
    return pd.DataFrame(out)


def y_19th(rows, samples):
    text = " ".join(r["text"] for r in rows if r["era"] == ERAS[0])
    if not text.strip():
        return pd.DataFrame(columns=["context", "count"])
    ms = list(re.finditer(r"(?<![\w'’])y(?![\w'’])", text, re.I))
    c = collections.Counter()
    for m in ms:
        before = text[max(0, m.start() - 3):m.start()]
        if re.search(r"[,;:]\s*$", before):
            c["after comma/semicolon/colon (apostrophe digitized as comma)"] += 1
        elif re.search(r"['’]\s*$", before):
            c["after apostrophe"] += 1
        else:
            c["after a word"] += 1
    random.seed(SEED)
    samples.append(("Standalone y in the 19th-century text", [
        text[max(0, m.start() - 60):m.end() + 40] for m in random.sample(ms, 10)]))
    return pd.DataFrame([dict(context=k, count=v) for k, v in c.items()])


def english_by_type(rows, toks):
    out = collections.Counter()
    for r, c in zip(rows, toks):
        for w in ("the", "of"):
            if c[w]:
                out[(r["era"], r["stype"], w)] += c[w]
    return pd.DataFrame([dict(era=e, source_type=t, word=w, count=n) for (e, t, w), n in sorted(out.items())])


def nguni_forms(rows):
    pats = {"nguni't": r"\bnguni\s*['’]\s*t\b", "nguni (bare)": r"\bnguni\b(?!\s*['’])", "ngunit": r"\bngunit\b"}
    out = collections.Counter()
    for r in rows:
        for k, p in pats.items():
            out[(r["era"], k)] += len(re.findall(p, r["text"], re.I))
    return pd.DataFrame([dict(era=e, form=k, count=out[(e, k)]) for e in ERAS for k in pats])


def wika_commonwealth(rows, samples):
    c = collections.Counter()
    attrib = []
    for r in rows:
        if r["era"] != ERAS[3]:
            continue
        tl = r["text"].lower()
        for m in re.finditer(r"\bwika\b", tl):
            after = tl[m.end():m.end() + 4]
            before = tl[max(0, m.start() - 20):m.start()]
            ctx = tl[max(0, m.start() - 70):m.end() + 60]
            if re.match(r"\s+n[gi]\b", after):
                c["wika ni / wika ng"] += 1
                attrib.append(ctx)
            elif re.search(r"\bna\s+$", before):
                c["<adjective> na wika"] += 1
            elif re.search(r"(sariling|ibang|ating|pambansang)\s+$", before):
                c["sariling / ibang / ating / pambansang wika"] += 1
            else:
                c["other"] += 1
    random.seed(SEED)
    samples.append(("wika ni / wika ng in the Commonwealth era", random.sample(attrib, 25)))
    return pd.DataFrame([dict(construction=k, count=v) for k, v in c.most_common()])


def name_markers(rows):
    out = []
    for era, name in ((DEMRES, "tano"), (ERAS[2], "ninay")):
        pre = collections.Counter()
        for r in rows:
            if r["era"] != era:
                continue
            tk = tokenize(r["text"])
            for i, w in enumerate(tk):
                if w == name:
                    pre[tk[i - 1] if i else ""] += 1
        for w, n in pre.most_common():
            out.append(dict(era=era, name=name, preceding_word=w, count=n))
    return pd.DataFrame(out)


def wikipedia_institutions(rows):
    out = []
    for w in ("college", "state", "university", "foundation"):
        total = caps = 0
        for r in rows:
            if r["era"] in (RISEDIG, CONTEMP) and r["stype"] == "wikipedia":
                for m in re.finditer(r"\b" + w + r"\b", r["text"], re.I):
                    total += 1
                    caps += m.group(0)[0].isupper()
        out.append(dict(word=w, occurrences_in_wikipedia_rows=total, capitalized=caps))
    return pd.DataFrame(out)


def context_samples(rows, samples):
    random.seed(SEED)

    def grab(title, pred, pattern, n, w=70):
        hits = []
        for r in rows:
            if pred(r):
                for m in re.finditer(pattern, r["text"], re.I):
                    hits.append(r["text"][max(0, m.start() - w):m.end() + w])
        samples.append((f"{title} ({len(hits)} matches)", random.sample(hits, min(n, len(hits)))))

    grab("batas in Rise of Digital, YouTube rows",
         lambda r: r["era"] == RISEDIG and r["source"] == "youtube", r"\bbatas\b", 25)
    grab("college/state/university/foundation in Wikipedia rows, eras 9-10",
         lambda r: r["era"] in (RISEDIG, CONTEMP) and r["stype"] == "wikipedia",
         r"\b(college|state|university|foundation)\b", 20)
    grab("Contemporary, Google Books 2019 rows (any text)",
         lambda r: r["era"] == CONTEMP and r["source"] == "google_books" and r["year"] == 2019, r"^.{1,160}", 10, 0)
    for label, like in (("Tutubi", "tutubi"), ("Luha at Luwalhati", "luha at luwalhati"),
                        ("Ang Igorota sa Baguio", "igorota")):
        grab(f"ako in {label}", lambda r, like=like: r["source"].lower().startswith(like), r"\bako\b", 12, 100)
        opening = next(r["text"][:400] for r in rows if r["source"].lower().startswith(like))
        samples.append((f"Opening of {label}", [opening]))


def main():
    os.makedirs(OUT, exist_ok=True)
    con = sqlite3.connect(DB, uri=True)
    rows = load(con)
    toks = [collections.Counter(tokenize(r["text"])) for r in rows]
    samples = []

    tables = {
        "tfidf_term_sources": tfidf_term_sources(rows, toks),
        "word_sources": word_sources(rows, toks),
        "spelling_pairs": spelling_pairs(rows, toks),
        "ay_y_by_source": ay_y_by_source(rows, toks),
        "y_preceding_words": y_preceding(rows),
        "y_19th_century": y_19th(rows, samples),
        "english_by_source_type": english_by_type(rows, toks),
        "nguni_forms": nguni_forms(rows),
        "wika_commonwealth": wika_commonwealth(rows, samples),
        "name_markers": name_markers(rows),
        "wikipedia_institutions": wikipedia_institutions(rows),
    }
    context_samples(rows, samples)

    for name, df in tables.items():
        df.to_csv(f"{OUT}/{name}.csv", index=False)
        print(f"{OUT}/{name}.csv  ({len(df)} rows)")
    with open(f"{OUT}/concordance_samples.txt", "w", encoding="utf-8") as f:
        f.write(f"Seeded random samples (seed {SEED}) from {TABLE}.\n")
        for title, items in samples:
            f.write(f"\n### {title}\n")
            for s in items:
                f.write("  - " + " ".join(s.split()) + "\n")
    print(f"{OUT}/concordance_samples.txt")


if __name__ == "__main__":
    main()
