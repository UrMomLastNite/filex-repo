import re, sqlite3
import pandas as pd

DB = 'filex_clean.db'
SRC = 'corpus_balanced_v4'
DST = 'corpus_balanced_v5'
LOG = 'outputs/repair/tilde_fix_log.csv'

# Digital eras use "~" as decoration (rin~, ~~GCash~~), not as the old ñg spelling, so they are skipped
DIGITAL = {'Rise of Digital Communication Era', 'Digital-Dominant Contemporary Era'}

# Old orthography wrote the ng sound with a tilde (mañga, n̄g). OCR left it as "~", sometimes
# with spaces around it: "man ~ ga", "n ~ g", "Pang~inoong". Join the halves when the tilde
# sits between two letters; if it has spaces around it, only when g/n comes after it
# (so "babae ~ at" is left alone).
pat = re.compile(r"([A-Za-zñÑ])( ?)~( ?)([A-Za-zñÑ])")
VOWELS = set('aeiouAEIOU')

def fix(doc_id, text, log):
    def sub(m):
        left, sp1, sp2, right = m.groups()
        if (sp1 or sp2) and right not in 'gGnN':
            return m.group(0)
        # vowel + ~ + g: the tilde replaced the n itself (nagnini~gas -> nagniningas)
        mid = 'n' if left in VOWELS and right in 'gG' else ''
        new = left + mid + right
        log.append((doc_id, m.group(0), new))
        return new
    return pat.sub(sub, text)

conn = sqlite3.connect(DB)
if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (DST,)).fetchone():
    raise SystemExit(f"{DST} already exists; refusing to overwrite it.")

df = pd.read_sql_query(f"SELECT * FROM {SRC}", conn)
before = df['clean_text'].copy()
mask = ~df.era_v2.isin(DIGITAL) & df.clean_text.str.contains('~', regex=False, na=False)

log = []
df.loc[mask, 'clean_text'] = [fix(d, t, log) for d, t in zip(df.loc[mask, 'doc_id'], df.loc[mask, 'clean_text'])]

# --- checks before writing anything ---
changed = df['clean_text'].ne(before) & before.notna()
assert len(df) == len(before)
assert not changed[~mask].any(), "a row outside the target set changed"
assert (df.drop(columns='clean_text').equals(pd.read_sql_query(f"SELECT * FROM {SRC}", conn).drop(columns='clean_text')))

df.to_sql(DST, conn, if_exists='fail', index=False)
pd.DataFrame(log, columns=['doc_id', 'original', 'repaired']).to_csv(LOG, index=False)

print(f"{DST} written: {len(df)} rows, {changed.sum()} rows changed, {len(log)} replacements")
print("tildes left by era:")
print(df[df.clean_text.str.contains('~', regex=False, na=False)].era_v2.value_counts().to_string())
print(pd.DataFrame(log, columns=['doc_id', 'original', 'repaired']).groupby(['original', 'repaired']).size()
      .sort_values(ascending=False).to_string())
