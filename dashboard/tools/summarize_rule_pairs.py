"""Pool the hand-checked spelling pairs by rule group and count them per era.

usage (from the dashboard folder):
    python tools/summarize_rule_pairs.py data/rule_pairs_kept_final.csv data/rule_pairs_by_era.csv

inputs  rule_pairs_kept_final.csv  pairs kept after the manual check (columns: rule, form_a, form_b, keep, group)
        rule_pairs_by_era.csv      output of tools/find_rule_pairs.py (counts of both forms per pair and era)
writes  data/rule_pairs_summary_by_era.csv: per group, the number of pairs, which form is counted ("shown"),
        and per era <era>_x (occurrences of the shown form) and <era>_t (occurrences of both forms).

The shown form is form_a (the older spelling) except for groups whose name contains "loanwords" or
"other words", where the e/u spelling (form_b) is the one being tracked.
"""
import argparse
from pathlib import Path

import pandas as pd

ERAS = [
    ("Era of Reform and Revolution", "Reform"), ("American Colonial Era", "American Colonial"),
    ("Commonwealth", "Commonwealth"), ("Japanese Occupation", "Japanese Occupation"),
    ("Postwar & National Language Development Era", "Postwar"),
    ("Martial Law Years & Bilingual Policy Era", "Martial Law"),
    ("Democratic Restoration & Constitutional Filipino Era", "Democratic Restoration"),
    ("Rise of Digital Communication Era", "Rise of Digital"), ("Digital-Dominant Contemporary Era", "Contemporary"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kept", help="rule_pairs_kept_final.csv")
    ap.add_argument("by_era", help="rule_pairs_by_era.csv from find_rule_pairs.py")
    ap.add_argument("--out", default="data/rule_pairs_summary_by_era.csv")
    a = ap.parse_args()

    kept = pd.read_csv(a.kept, encoding="utf-8-sig", keep_default_na=False)
    kept = kept[kept["keep"].str.strip().str.lower() == "y"]
    by_era = pd.read_csv(a.by_era, encoding="utf-8-sig", keep_default_na=False)
    d = by_era.merge(kept[["form_a", "form_b", "group"]], on=["form_a", "form_b"])

    rows = []
    for group in sorted(kept["group"].unique()):
        g = d[d["group"] == group]
        shown = "form_b" if ("loanwords" in group or "other words" in group) else "form_a"
        row = {"group": group, "pairs": int((kept["group"] == group).sum()), "shown": shown}
        for era, short in ERAS:
            e = g[g["era"] == era]
            row[f"{short}_x"] = int(e[f"{shown}_count"].sum())
            row[f"{short}_t"] = int(e["form_a_count"].sum() + e["form_b_count"].sum())
        rows.append(row)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(rows)} groups, {len(kept)} pairs")


if __name__ == "__main__":
    main()
