"""Replays the seeded draw of downsample_v2.py for the Rise of Digital books stratum
(read-only on filex_clean.db) and reports what happened to each UPDSP book reached.
Result (2026-11-16): one UPDSP book reached (draw 734, 52,500 words, 26,659 words of room) and
skipped; stratum full at draw 2,186 with 2,179 rows / 39,880 words, same as corpus_balanced_v6."""
import sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "corpus"))
from downsample_v2 import make_hash

ERA = "Rise of Digital Communication Era"
CAP = 39_880  # books share from allocate()

h = make_hash(42)
c = sqlite3.connect("file:filex_clean.db?mode=ro", uri=True)
rows = c.execute("SELECT rowid, word_count, source_corpus FROM corpus_final "
                 "WHERE era_v2 = ? AND source_type = 'books'", (ERA,)).fetchall()
rows.sort(key=lambda r: h(r[0]))

total = skips = picked = 0
for i, (rowid, wc, src) in enumerate(rows):
    if total + wc > CAP:
        skips += 1
        if src == "corpus_b":
            print(f"UPDSP book at draw {i}: {wc:,} words, room {CAP - total:,} -> skipped")
        if skips >= 2000 or CAP - total < 5:
            break
        continue
    if src == "corpus_b":
        print(f"UPDSP book at draw {i}: {wc:,} words -> picked")
    total += wc; picked += 1; skips = 0
    if CAP - total < 5:
        break
print(f"stopped at draw {i}: {picked:,} rows, {total:,} words")
print("UPDSP positions in the order:", [i for i, r in enumerate(rows) if r[2] == "corpus_b"][:5])
