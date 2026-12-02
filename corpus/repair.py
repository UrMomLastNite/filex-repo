import re, sqlite3, os
import pandas as pd
from collections import Counter

DB = 'filex_clean.db'
REFORM = 'Era of Reform and Revolution'
tk = re.compile(r"[a-zñ]+(?:-[a-zñ]+)*")

conn = sqlite3.connect(DB)
df = pd.read_sql_query("SELECT * FROM corpus_balanced_v3", conn)
df['clean_text'] = df['clean_text'].fillna('')
df['clean_text_orig'] = df['clean_text']
mask = df.era_v2 == REFORM

# ---------- 1. counts from the UNFILTERED corpus (stopwords included) ----------
lower = df.clean_text_orig.str.lower()
cnt = Counter(w for t in lower for w in tk.findall(t))                      # all eras
cnt_reform = Counter(w for t in lower[mask] for w in tk.findall(t))         # Reform only
vocab = {w for w, c in cnt.items() if c >= 20}

# ---------- 2. build repair map (skip if a reviewed map exists) ----------
def candidates(w):
    cs = {w[:i] + v + w[i:] for i in range(1, len(w) + 1) for v in 'aeiou'}
    return sorted([(c, cnt[c]) for c in cs if cnt.get(c, 0) >= max(20, 3 * cnt[w])],
                  key=lambda x: -x[1])

if os.path.exists('repair_map_reviewed.csv'):
    s = pd.read_csv('repair_map_reviewed.csv', keep_default_na=False, index_col=0).iloc[:, 0]
    repair = s.to_dict()
    print(f"Using reviewed map: {len(repair)} entries")
else:
    repair, ambiguous = {}, {}
    for w, c in cnt.items():
        if c >= 5 and len(w) >= 3 and cnt_reform[w] / c >= 0.7:   # damaged forms live in Reform
            cs = candidates(w)
            if not cs:
                continue
            if len(cs) == 1 or cs[0][1] >= 5 * cs[1][1]:
                repair[w] = cs[0][0]
            else:
                ambiguous[w] = "; ".join(f"{a}({b})" for a, b in cs[:3])
    repair.update({'siy': 'siya', 'hind': 'hindi', 'namn': 'naman',
                   'isng': 'isang', 'kaniyng': 'kaniyang'})
    pd.Series(repair, name='full').rename_axis('damaged').to_csv('repair_map.csv')
    pd.Series(ambiguous, name='options').rename_axis('damaged').to_csv('repair_ambiguous.csv')
    print(f"Auto map: {len(repair)} entries, {len(ambiguous)} ambiguous (see CSVs). "
          f"To use your edits, save the cleaned file as repair_map_reviewed.csv and rerun.")

# ---------- 3. split-word pass: "sapagk XX_OTHERS t" -> "sapagkat" ----------
split_pat = re.compile(r"\b([A-Za-zñÑ]+) XX_OTHERS ([A-Za-zñÑ]+)\b")
log = []

def join_split(doc_id):
    def f(m):
        l, r = m.group(1), m.group(2)
        opts = [(l + v + r).lower() for v in 'aeiou' if (l + v + r).lower() in vocab]
        if not opts:
            return m.group(0)                      # no valid word -> leave untouched
        best = max(opts, key=lambda w: cnt[w])
        log.append((doc_id, m.group(0), best, 'split'))
        return best.capitalize() if l[0].isupper() else best
    return f

# ---------- 4. word repair ----------
word_pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, repair), key=len, reverse=True)) + r")\b",
                      re.I)

def fix_word(doc_id):
    def f(m):
        w = m.group(0)
        r = repair[w.lower()]
        log.append((doc_id, w, r, 'word'))
        return r.upper() if w.isupper() else (r.capitalize() if w[0].isupper() else r)
    return f

def repair_text(doc_id, text):
    text = split_pat.sub(join_split(doc_id), text)   # split pass FIRST
    return word_pat.sub(fix_word(doc_id), text)

df.loc[mask, 'clean_text'] = [repair_text(d, t) for d, t in
                              zip(df.loc[mask, 'doc_id'], df.loc[mask, 'clean_text_orig'])]

# ---------- 5. write v4 + log, never touching v3 ----------
df.to_sql('corpus_balanced_v4', conn, if_exists='replace', index=False)
pd.DataFrame(log, columns=['doc_id', 'original', 'repaired', 'type']).to_csv('repair_log.csv', index=False)
conn.close()

lg = pd.DataFrame(log, columns=['doc_id', 'original', 'repaired', 'type'])
print("Replacements:", len(lg), "| split joins:", (lg.type == 'split').sum())
print("Non-Reform rows identical:",
      (df.loc[~mask, 'clean_text'] == df.loc[~mask, 'clean_text_orig']).all())
print(lg.groupby(['original', 'repaired']).size().sort_values(ascending=False).head(20))
print("\nRandom sample to eyeball:")
print(lg.sample(min(40, len(lg)), random_state=1).to_string(index=False))