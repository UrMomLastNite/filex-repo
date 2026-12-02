import csv
import glob
import sys
from collections import defaultdict

# usage: python tools/make_orthographic_table.py [frequency csv]
# reads data/orthographic_map.csv and the per-era word counts from the frequency output,
# writes data/orthographic_shift.csv: for each older/modern pair and era, the counts of both forms
# and the share of the older form.

freq_path = sys.argv[1] if len(sys.argv) > 1 else (
    sorted(glob.glob("data/normalized_frequencies*.csv"))
    or sorted(glob.glob("../outputs/frequencies/normalized_frequencies*.csv")) or [None])[-1]
if freq_path is None:
    raise SystemExit("no normalized_frequencies*.csv in data/ or ../outputs/frequencies/; "
                     "pass the frequency file as an argument")

pairs = list(csv.DictReader(open("data/orthographic_map.csv", encoding="utf-8-sig")))
rows = list(csv.DictReader(open(freq_path, encoding="utf-8-sig")))
head = rows[0].keys()
pick = lambda *names: next((h for h in head if h.lower() in names), None)
era_c, word_c = pick("era", "era_v2", "era_name"), pick("word", "token", "term")
val_c = pick("count", "raw_count", "raw_frequency") or pick("rate_per_10k", "per_10k", "rate", "relative_frequency")
if not (era_c and word_c and val_c):
    raise SystemExit(f"could not find era/word/count columns in {freq_path}: {list(head)}")

value, eras = defaultdict(float), []
for r in rows:
    if r[era_c] not in eras:
        eras.append(r[era_c])
    try:
        value[(r[era_c], r[word_c].strip().lower())] += float(r[val_c] or 0)
    except ValueError:
        pass

out, shown = [], 0
for p in pairs:
    old, news = p["older"].strip(), [w.strip() for w in p["modern"].split(";") if w.strip()]
    if not any(value[(e, old)] for e in eras) or not any(value[(e, w)] for e in eras for w in news):
        continue
    shown += 1
    for e in eras:
        o, n = value[(e, old)], sum(value[(e, w)] for w in news)
        out.append([old, " / ".join(news), p["change"], e, round(o, 3), round(n, 3),
                    round(o / (o + n) * 100, 1) if o + n else ""])

with open("data/orthographic_shift.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["older", "modern", "change", "era", f"older_{val_c}", f"modern_{val_c}", "older_share_pct"])
    w.writerows(out)
print(f"wrote data/orthographic_shift.csv: {shown} of {len(pairs)} pairs found in {freq_path}")
