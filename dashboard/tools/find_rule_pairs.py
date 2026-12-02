"""Find spelling-variant pairs in the balanced corpus by applying orthographic rules, and count them per era.

Follows the approach of Ilao & Guevara (2012): for every word that occurs at least MIN_COUNT times, apply each
replacement rule once at each position; if the result is also a word with at least MIN_COUNT occurrences, the two
form a candidate pair. Candidates still have to be checked by hand (column `keep`), because some rules (o/u, i/e)
also join unrelated words.

usage (from the dashboard folder, with filex_clean.db somewhere on disk):
    python tools/find_rule_pairs.py "C:/path/to/filex_clean.db"
    python tools/find_rule_pairs.py "C:/path/to/filex_clean.db" --table corpus_balanced_v6 --min-count 5

writes data/rule_pairs_candidates.csv  (one row per pair: rule, form_a, form_b, total counts, keep column)
       data/rule_pairs_by_era.csv      (one row per pair and era: counts of both forms and the share of form_a)

form_a is the left side of the rule (the Spanish-based form for c/k, qu/k, f/p, v/b, u/w); for o/u and i/e
neither side is older, they are competing spellings.
"""
import argparse
import csv
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

# (rule number in Ilao & Guevara 2012 Appendix I or "-", older/Spanish-based form, modern form)
# The tokenizer removes diacritics, so rules on ñ cannot be tested and are left out.
RULES = [
    ("1", "c", "k"),
    ("2", "c", "s"),
    ("3", "ch", "ts"),
    ("7", "f", "p"),
    ("8", "ia", "iya"),
    ("11", "i", "e"),
    ("12", "ie", "iye"),
    ("13", "io", "iyo"),
    ("14", "j", "h"),
    ("15", "x", "ks"),
    ("16", "ll", "ly"),
    ("22", "o", "u"),
    ("24", "qui", "ki"),
    ("24*", "que", "ke"),
    ("26", "ui", "wi"),
    ("27", "v", "b"),
    ("28", "u", "w"),
    ("29", "z", "s"),
    ("-", "ou", "u"),
    ("-", "o", "w"),
]

ERA_ORDER = [
    "Era of Reform and Revolution", "American Colonial Era", "Commonwealth", "Japanese Occupation",
    "Postwar & National Language Development Era", "Martial Law Years & Bilingual Policy Era",
    "Democratic Restoration & Constitutional Filipino Era", "Rise of Digital Communication Era",
    "Digital-Dominant Contemporary Era",
]


def get_tokenizer(scripts_dir):
    """Use the project's shared tokenizer when filex_text.py can be found, so counts match the paper."""
    for d in [scripts_dir, Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent,
              Path(__file__).resolve().parents[2]]:
        if d and (Path(d) / "filex_text.py").exists():
            sys.path.insert(0, str(d))
            try:
                from filex_text import tokenize
                print(f"using tokenize() from {Path(d) / 'filex_text.py'}")
                return tokenize
            except ImportError:
                pass
    print("filex_text.py not found: using a simple tokenizer (lowercase letters and hyphens). "
          "Pass --scripts-dir to use the project's tokenizer.")
    return lambda text: re.findall(r"[a-z]+(?:-[a-z]+)*", str(text).lower())


def pick(cols, *names):
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in names if n in low), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--table", default="corpus_balanced_v6")
    ap.add_argument("--min-count", type=int, default=5, help="minimum occurrences of each form (Ilao & Guevara: 5)")
    ap.add_argument("--scripts-dir", default=None, help="folder that holds filex_text.py")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    tokenize = get_tokenizer(a.scripts_dir)
    con = sqlite3.connect(a.db)
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({a.table})")]
    if not cols:
        raise SystemExit(f"table {a.table} not found in {a.db}")
    text_c = pick(cols, "clean_text", "text")
    era_c = pick(cols, "era_v2", "era", "era_name")
    if not (text_c and era_c):
        raise SystemExit(f"could not find text/era columns in {a.table}: {cols}")
    print(f"reading {a.table} ({text_c}, {era_c})")

    by_era = defaultdict(Counter)
    for text, era in con.execute(f"SELECT {text_c}, {era_c} FROM {a.table}"):
        if era and text:
            by_era[era].update(tokenize(text))
    total = Counter()
    for c in by_era.values():
        total.update(c)
    vocab = {w for w, n in total.items() if n >= a.min_count and w.isalpha()}
    print(f"{len(vocab):,} word types with at least {a.min_count} occurrences")

    pairs = {}
    for w in vocab:
        for num, old, new in RULES:
            start = w.find(old)
            while start != -1:
                v = w[:start] + new + w[start + len(old):]
                if v in vocab and v != w:
                    pairs.setdefault((w, v), (num, f"{old} → {new}"))
                start = w.find(old, start + 1)

    eras = [e for e in ERA_ORDER if e in by_era] + [e for e in by_era if e not in ERA_ORDER]
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / "rule_pairs_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["ilao_guevara_rule", "rule", "form_a", "form_b", "form_a_total", "form_b_total",
                     "eras_with_both", "keep"])
        for (o, m), (num, rule) in sorted(pairs.items(), key=lambda kv: (kv[1][1], -(total[kv[0][0]] + total[kv[0][1]]))):
            both = sum(1 for e in eras if by_era[e][o] and by_era[e][m])
            wr.writerow([num, rule, o, m, total[o], total[m], both, ""])
    with open(out / "rule_pairs_by_era.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["ilao_guevara_rule", "rule", "form_a", "form_b", "era", "form_a_count", "form_b_count",
                     "form_a_share_pct"])
        for (o, m), (num, rule) in sorted(pairs.items(), key=lambda kv: kv[1][1]):
            for e in eras:
                x, y = by_era[e][o], by_era[e][m]
                wr.writerow([num, rule, o, m, e, x, y, round(x / (x + y) * 100, 1) if x + y else ""])
    per_rule = Counter(r for _, r in pairs.values())
    print(f"{len(pairs):,} candidate pairs written to {out}/rule_pairs_candidates.csv")
    for rule, n in per_rule.most_common():
        print(f"  {rule:10s} {n}")
    print("Next: open rule_pairs_candidates.csv, put y in `keep` for real spelling variants (same word, same meaning).")


if __name__ == "__main__":
    main()
