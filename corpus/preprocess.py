"""Text cleanup for any FiLex corpus table (corpus_final, corpus_balanced_v2, ...).

    python preprocess.py SOURCE_TABLE NEW_TABLE
    python preprocess.py corpus_final corpus_final_clean

Applies, in this order (the same order used to build corpus_balanced_v3 -> v5):
  1. m~g / n~g fix          (was test.ipynb cells 35-36)  all eras
  2. overlap removal        (was test.ipynb cell 38)      Japanese Occupation, Commonwealth
  3. Reform word repair     (was repair.py)               Era of Reform and Revolution
  4. tilde fix              (was fix_tildes.py)           all eras except the two digital ones

SOURCE_TABLE is only read. NEW_TABLE must not exist yet. Rows are streamed in batches,
so this works on corpus_final (54M rows) without loading it into memory.
Logs go to outputs/preprocess/NEW_TABLE/.
"""
import csv, os, re, sqlite3, sys, time
from collections import Counter

DB = 'filex_clean.db'
REPAIR_MAP = 'repair_map_reviewed.csv'
BATCH = 50_000

DIGITAL = {'Rise of Digital Communication Era', 'Digital-Dominant Contemporary Era'}
REFORM = 'Era of Reform and Revolution'

# ---------- 1. m~g / n~g ----------
MNG = [('n~g', 'ng'), ('N~g', 'Ng'), ('n~G', 'nG'), ('N~G', 'NG'),
       ('m~g', 'mg'), ('M~g', 'Mg'), ('m~G', 'mG'), ('M~G', 'MG')]

def fix_mng(text):
    for a, b in MNG:
        text = text.replace(a, b)
    return text

# ---------- 2. overlap removal ----------
ERAS_TO_DEDUP = ['Japanese Occupation', 'Commonwealth']
LONG = 2000        # a row longer than this many words is treated as a whole book
MIN_WORDS = 6      # very short rows can match by chance, so never drop them

def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()

# ---------- 3. Reform word repair ----------
tk = re.compile(r"[a-zñ]+(?:-[a-zñ]+)*")
split_pat = re.compile(r"\b([A-Za-zñÑ]+) XX_OTHERS ([A-Za-zñÑ]+)\b")

# ---------- 4. tilde fix ----------
# Old orthography wrote the ng sound with a tilde (mañga, n̄g). OCR left it as "~", sometimes
# with spaces around it: "man ~ ga", "n ~ g", "Pang~inoong". Join the halves when the tilde
# sits between two letters; if it has spaces around it, only when g/n comes after it
# (so "babae ~ at" is left alone).
tilde_pat = re.compile(r"([A-Za-zñÑ])( ?)~( ?)([A-Za-zñÑ])")
VOWELS = set('aeiouAEIOU')

def fix_tilde(doc_id, text, log):
    def sub(m):
        left, sp1, sp2, right = m.groups()
        if (sp1 or sp2) and right not in 'gGnN':
            return m.group(0)
        # vowel + ~ + g: the tilde replaced the n itself (nagnini~gas -> nagniningas)
        mid = 'n' if left in VOWELS and right in 'gG' else ''
        new = left + mid + right
        log.append((doc_id, m.group(0), new))
        return new
    return tilde_pat.sub(sub, text)


def main(src, dst):
    con = sqlite3.connect(DB)
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (dst,)).fetchone():
        raise SystemExit(f"{dst} already exists; refusing to overwrite it.")
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (src,)).fetchone():
        raise SystemExit(f"{src} does not exist.")
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({src})")]
    if 'clean_text_orig' in cols:
        raise SystemExit(f"{src} already went through repair (has clean_text_orig); start from an earlier table.")
    era_col = 'era_v2'
    t_i, d_i, e_i = cols.index('clean_text'), cols.index('doc_id'), cols.index(era_col)
    logdir = f'outputs/preprocess/{dst}'
    os.makedirs(logdir, exist_ok=True)
    t0 = time.time()
    say = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    # ---- step 2 needs the whole era up front: find rows to drop ----
    drop, drop_log = set(), []
    for era in ERAS_TO_DEDUP:
        rows = [(rid, d, fix_mng(t or '')) for rid, d, t in
                con.execute(f"SELECT rowid, doc_id, clean_text FROM {src} WHERE {era_col} = ?", (era,))]
        blob = " " + " ".join(norm(t) for _, _, t in rows if len(t.split()) > LONG) + " "
        d = [(rid, doc) for rid, doc, t in rows
             if len(t.split()) <= LONG and len(norm(t).split()) >= MIN_WORDS
             and (" " + norm(t) + " ") in blob]
        say(f"overlap: {era}: dropping {len(d)} of {len(rows)} rows")
        drop.update(rid for rid, _ in d)
        drop_log += [(doc, era) for _, doc in d]

    # ---- step 3 needs corpus-wide word counts (after steps 1-2) for the split-word pass ----
    with open(REPAIR_MAP, newline='') as f:
        repair = {r[0]: r[1] for r in csv.reader(f)}
    repair.pop('damaged', None)                                  # header row
    word_pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, repair), key=len, reverse=True)) + r")\b", re.I)

    reform_rows = con.execute(f"SELECT rowid, clean_text FROM {src} WHERE {era_col} = ?", (REFORM,)).fetchall()
    cand = {(l + v + r).lower() for _, t in reform_rows
            for l, r in split_pat.findall(fix_mng(t or '')) for v in 'aeiou'}
    cnt = Counter()
    if cand:
        say(f"counting {len(cand)} split-word candidates across {src} ...")
        for rid, t in con.execute(f"SELECT rowid, clean_text FROM {src}"):
            if t and rid not in drop:
                cnt.update(w for w in tk.findall(fix_mng(t).lower()) if w in cand)
    vocab = {w for w, c in cnt.items() if c >= 20}

    repair_log, tilde_log = [], []

    def repair_text(doc_id, text):
        def join_split(m):
            l, r = m.group(1), m.group(2)
            opts = [(l + v + r).lower() for v in 'aeiou' if (l + v + r).lower() in vocab]
            if not opts:
                return m.group(0)                      # no valid word -> leave untouched
            best = max(opts, key=lambda w: cnt[w])
            repair_log.append((doc_id, m.group(0), best, 'split'))
            return best.capitalize() if l[0].isupper() else best

        def fix_word(m):
            w = m.group(0)
            r = repair[w.lower()]
            repair_log.append((doc_id, w, r, 'word'))
            return r.upper() if w.isupper() else (r.capitalize() if w[0].isupper() else r)

        text = split_pat.sub(join_split, text)          # split pass FIRST
        return word_pat.sub(fix_word, text)

    # ---- stream every row through steps 1, 3, 4 and write the new table ----
    con.execute(f"CREATE TABLE {dst} AS SELECT * FROM {src} WHERE 0")
    con.commit()
    reader = sqlite3.connect(f'file:{os.path.abspath(DB)}?mode=ro', uri=True)
    ins = f"INSERT INTO {dst} VALUES ({','.join('?' * len(cols))})"
    stats = Counter()
    batch = []
    for row in reader.execute(f"SELECT rowid, * FROM {src}"):
        rid, row = row[0], list(row[1:])
        stats['rows_read'] += 1
        if rid in drop:
            stats['rows_dropped_overlap'] += 1
            continue
        text, era = row[t_i], row[e_i]
        if text:
            new = text
            if '~' in new:
                new = fix_mng(new)
                stats['rows_changed_mng'] += new != text
            if era == REFORM:
                before = new
                new = repair_text(row[d_i], new)
                stats['rows_changed_repair'] += new != before
            if '~' in new and era not in DIGITAL:
                before = new
                new = fix_tilde(row[d_i], new, tilde_log)
                stats['rows_changed_tilde'] += new != before
            row[t_i] = new
        batch.append(row)
        if len(batch) >= BATCH:
            con.executemany(ins, batch); con.commit(); batch = []
            if stats['rows_read'] % 1_000_000 < BATCH:
                say(f"{stats['rows_read']:,} rows processed")
    if batch:
        con.executemany(ins, batch); con.commit()
    stats['rows_written'] = stats['rows_read'] - stats['rows_dropped_overlap']

    written = con.execute(f"SELECT COUNT(*) FROM {dst}").fetchone()[0]
    assert written == stats['rows_written'], (written, stats['rows_written'])

    def save(name, header, rows):
        with open(f'{logdir}/{name}', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)
    save('overlap_dropped.csv', ['doc_id', 'era'], drop_log)
    save('repair_log.csv', ['doc_id', 'original', 'repaired', 'type'], repair_log)
    save('tilde_log.csv', ['doc_id', 'original', 'repaired'], tilde_log)
    save('summary.csv', ['step', 'count'], sorted(stats.items()) +
         [('repair_replacements', len(repair_log)), ('tilde_replacements', len(tilde_log))])
    say(f"{dst} written. " + ", ".join(f"{k}={v:,}" for k, v in sorted(stats.items())))
    say(f"repair replacements={len(repair_log):,}, tilde replacements={len(tilde_log):,}; logs in {logdir}/")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
