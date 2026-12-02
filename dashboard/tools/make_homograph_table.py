import csv
import glob
import re
import sys
from collections import Counter

# usage: python tools/make_homograph_table.py <reviewed .xlsx workbook, or a folder of kwic_*.csv sheets>
# writes data/homograph_senses.csv for the Homographs page

folder = sys.argv[1] if len(sys.argv) > 1 else "."
NOT_WORDS = {"How to review", "To review", "Summary"}


def sheets():
    if folder.lower().endswith(".xlsx"):
        from openpyxl import load_workbook
        wb = load_workbook(folder, read_only=True, data_only=True)
        for ws in wb.worksheets:
            if ws.title in NOT_WORDS:
                continue
            vals = list(ws.values)
            head = [str(h) for h in vals[0]]
            rows = [{k: ("" if v is None else str(v)) for k, v in zip(head, r)} for r in vals[1:] if any(r)]
            yield ws.title, rows
    else:
        for path in sorted(glob.glob(f"{folder}/kwic_*.csv")):
            yield path.split("kwic_")[-1][:-4], list(csv.DictReader(open(path, encoding="utf-8-sig")))

merge = {"arao": "araw", "lalaqui": "lalaki", "mucha": "mukha", "caibigan": "kaibigan"}
dup = re.compile(r"^(same sentence|duplicate of|near-duplicate|same passage|same text)|; same sentence")
row_ref = re.compile(r"row (\d+)")
ERA1 = "The Philippines in the 19th"

counts = Counter()
for word, rows in sheets():
    for row in rows:
        if row["era"].startswith(ERA1):
            continue  # era 1 was dropped
        note = row.get("note") or ""
        if not row["sense"].strip():
            continue
        if dup.search(note):
            # only skip it if the copy we kept is still counted (not an era 1 row)
            m = row_ref.search(note)
            if not (m and int(m.group(1)) < len(rows) and rows[int(m.group(1))]["era"].startswith(ERA1)):
                continue
        counts[(merge.get(word, word), row["era"], row["sense"].strip())] += 1

with open("data/homograph_senses.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["word", "era", "sense", "lines"])
    for (word, era, sense), n in sorted(counts.items()):
        w.writerow([word, era, sense, n])
print(f"wrote data/homograph_senses.csv ({len(counts)} rows)")
