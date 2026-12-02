import random
import re
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
# shared results in the repository's outputs/ folder; used when a file is not in data/
OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"

ERAS = [
    ("Era of Reform and Revolution", "Reform & Revolution", 1872, 1901),
    ("American Colonial Era", "American Colonial", 1902, 1934),
    ("Commonwealth", "Commonwealth", 1935, 1941),
    ("Japanese Occupation", "Japanese Occupation", 1942, 1945),
    ("Postwar & National Language Development Era", "Postwar", 1946, 1972),
    ("Martial Law Years & Bilingual Policy Era", "Martial Law", 1973, 1985),
    ("Democratic Restoration & Constitutional Filipino Era", "Democratic Restoration", 1986, 1993),
    ("Rise of Digital Communication Era", "Rise of Digital", 1994, 2010),
    ("Digital-Dominant Contemporary Era", "Contemporary", 2011, 2022),
]
ERA_NAMES = [e[0] for e in ERAS]
SHORT = {e[0]: e[1] for e in ERAS}
SPAN = {e[0]: (e[2], e[3]) for e in ERAS}
ORDER = {e[0]: i for i, e in enumerate(ERAS)}

def spelling_pairs():
    """(older, modern forms, change, rule, Ilao & Guevara rule). The rule columns are optional in the CSV."""
    path = DATA / "orthographic_map.csv"
    if not path.exists():
        return []
    m = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    get = lambda r, k, d="": str(r[k]).strip() if k in r and str(r[k]).strip() else d
    return [(r["older"].strip(), tuple(x.strip() for x in r["modern"].split(";") if x.strip()), r["change"].strip(),
             get(r, "rule", r["change"].strip()), get(r, "ilao_guevara_rule"))
            for _, r in m.iterrows() if r["older"].strip() and r["modern"].strip()]

# some output files still use the old era_v2 names
ERA_HINTS = [
    ("reform", 0), ("revolution", 0), ("american", 1), ("commonwealth", 2), ("japanese", 3),
    ("postwar", 4), ("martial", 5), ("marcos", 5), ("democratic", 6), ("rise of digital", 7),
    ("digital communication", 7), ("contemporary", 8), ("digital-dominant", 8),
]


def era_name(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip().lower()
    for name in ERA_NAMES:
        if s == name.lower() or s == SHORT[name].lower():
            return name
    for hint, i in ERA_HINTS:
        if hint in s:
            return ERA_NAMES[i]
    return None


def fold(text):
    out = []
    for c in str(text):
        if c in "ñÑ":
            out.append(c)
            continue
        base = "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))
        out.append(base if len(base) == 1 else c)
    return "".join(out).lower()


# theme

def dark():
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def ramp(c1, c2, n):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return ["#%02x%02x%02x" % tuple(round(a[k] + (b[k] - a[k]) * t / max(n - 1, 1)) for k in range(3)) for t in range(n)]


def accent():
    return "#7FA9DA" if dark() else "#2E5077"


def era_colors():
    cols = ramp("#2F4E71", "#A8C8EC", len(ERAS)) if dark() else ramp("#BFD1E4", "#16324F", len(ERAS))
    return dict(zip(ERA_NAMES, cols))


PALETTE = ["#2E5077", "#C0583F", "#5C8F5A", "#B38A2E", "#7A5C99", "#3C8C99", "#9A5B7B", "#6B7480"]
PALETTE_DM = ["#7FA9DA", "#E8876F", "#8CC48A", "#E2B95A", "#B494D6", "#6CC3D0", "#D58FB2", "#A9B3BF"]


def series_colors(n):
    p = PALETTE_DM if dark() else PALETTE
    return [p[i % len(p)] for i in range(n)]


def style(fig, height=380):
    d = dark()
    ink = "#E6ECF3" if d else "#20262E"
    fig.update_layout(
        template="plotly_dark" if d else "plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=13, color=ink),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="#1C242F" if d else "#FFFFFF", bordercolor="#3C4756" if d else "#D3DCE6",
                        font=dict(color=ink, size=13)),
    )
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# loading

def find(*patterns):
    for p in patterns:
        hits = sorted(DATA.glob(p), key=lambda x: x.stat().st_mtime, reverse=True)
        if hits:
            return hits[0]
    if OUTPUTS.is_dir():
        for p in patterns:
            hits = sorted(OUTPUTS.rglob(p), key=lambda x: x.stat().st_mtime, reverse=True)
            if hits:
                return hits[0]
    return None


@st.cache_data(show_spinner=False)
def _read(path, mtime):
    # keep tokens like "nan", "null", "none" and "na" as words; only empty cells count as missing
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, keep_default_na=False, na_values=[""])


def words_only(df, c):
    df = df[df[c].notna()].copy()
    df[c] = df[c].map(str).str.strip()
    return df[df[c] != ""]


def read(*patterns):
    path = find(*patterns)
    if path is None:
        return None, None
    return _read(str(path), path.stat().st_mtime).copy(), path.name


def col(df, *names):
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}
    for n in names:
        key = re.sub(r"[^a-z0-9]", "", n.lower())
        if key in norm:
            return norm[key]
    return None


def with_era(df, *names):
    c = col(df, *(names or ("era", "era_v2", "period")))
    if c is None:
        return None
    df = df.copy()
    df["era"] = df[c].map(era_name)
    return df.dropna(subset=["era"])


@st.cache_data(show_spinner=False)
def coverage():
    df, _ = read("year_coverage*.csv")
    if df is None:
        return {}
    df = with_era(df)
    out = {}
    for era, g in df.groupby("era"):
        out[era] = sorted(int(y) for y in g["year"])
    return out


def compress(years):
    if not years:
        return ""
    parts, start, prev = [], years[0], years[0]
    for y in years[1:] + [None]:
        if y is not None and y == prev + 1:
            prev = y
            continue
        parts.append(str(start) if start == prev else f"{start}–{prev}")
        if y is not None:
            start = prev = y
    return ", ".join(parts)


def text_years(era):
    yrs = coverage().get(era)
    return (yrs[0], yrs[-1]) if yrs else SPAN[era]


def coverage_note():
    yrs = sorted(y for v in coverage().values() for y in v)
    if not yrs:
        return
    st.caption(f"The corpus has text for {len(yrs)} years between {yrs[0]} and {yrs[-1]}. Each era is drawn "
               "only across its years with text, and gaps in a line are years with no text.")


def era_label(era, br=True):
    yrs = coverage().get(era)
    a, b = (yrs[0], yrs[-1]) if yrs else SPAN[era]
    span = str(a) if a == b else f"{a}–{b}"
    return f"{SHORT[era]}<br>{span}" if br else f"{SHORT[era]} ({span})"


@st.cache_data(show_spinner=False)
def homographs():
    df, _ = read("homograph_senses*.csv")
    if df is None:
        return None
    df = with_era(df)
    return df


def homograph_note(word):
    h = homographs()
    if h is None or word not in set(h["word"]):
        return
    g = h[h["word"] == word].groupby("sense")["lines"].sum().sort_values(ascending=False)
    share = g.iloc[0] / g.sum()
    if share < 0.95:
        senses = ", ".join(g.index[:4])
        st.caption(f"*{word}* has more than one meaning in the corpus ({senses}). "
                   "Counts here combine all of them; see the Homographs page.")


# charts over time

def time_settings():
    with st.sidebar:
        st.divider()
        st.caption("Charts over time")
        mode = st.radio("Time axis", ["Years", "Eras"], horizontal=True, key="time_mode",
                        help="Years: each era is drawn across the years it actually has text. "
                             "Eras: one evenly spaced point per era.")
    return mode


def time_plot(df, series, value, value_title, title=None, height=400, log=False):
    mode = st.session_state.get("time_mode", "Years")
    df = df[df["era"].isin(ERA_NAMES)].copy()
    df["o"] = df["era"].map(ORDER)
    df = df.sort_values("o")
    names = list(dict.fromkeys(df[series]))
    fig = go.Figure()
    for name, color in zip(names, series_colors(len(names))):
        g = df[df[series] == name]
        if mode == "Eras":
            t = [era_label(e) for e in g["era"]]
            v = list(g[value])
            hover = [f"{SHORT[e]} ({compress(coverage().get(e, [])) or '%d–%d' % SPAN[e]})" for e in g["era"]]
            tr = dict(mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=8))
        else:
            t, v, hover = [], [], []
            for e, val in zip(g["era"], g[value]):
                a, b = text_years(e)
                yrs = compress(coverage().get(e, [])) or f"{a}–{b}"
                t += [a, b, None]
                v += [val, val, None]
                hover += [f"{SHORT[e]} ({yrs})"] * 2 + [None]
            tr = dict(mode="lines+markers", line=dict(color=color, width=4), marker=dict(size=6))
            mids = [sum(text_years(e)) / 2 for e in g["era"]]
            fig.add_trace(go.Scatter(x=mids, y=list(g[value]), mode="lines", line=dict(color=color, width=1, dash="dot"),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=t, y=v, name=str(name), customdata=hover, connectgaps=False,
                                 hovertemplate=f"<b>{name}</b><br>%{{customdata}}<br>%{{y:,.2f}}<extra></extra>", **tr))
    time_title = "Year" if mode == "Years" else "Era"
    vt = dict(title=value_title, type="log" if log else "linear", rangemode="tozero" if not log else None)
    tt = dict(title=time_title)
    if mode == "Eras":
        tt.update(categoryorder="array", categoryarray=[era_label(e) for e in ERA_NAMES])
    fig.update_layout(xaxis=tt, yaxis=vt)
    if title:
        fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)))
    show(style(fig, height))


# pages

def page_overview():
    st.title("FiLex")
    st.write("Linguistic change in written Filipino across nine historical eras, from the Reform era "
             "to the present, using two collections: COHFIE and the UPDSP 100-Year Corpus. "
             "Pick a section on the left.")
    bal, _ = read("corpus_balanced.csv", "corpus_balanced_stats*.csv")
    full = full_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eras", len(ERAS))
    c2.metric("Years with text", sum(len(v) for v in coverage().values()) or "–")
    if bal is not None:
        c3.metric("Balanced sample", f"{bal['words'].sum():,} words")
    if full is not None:
        c4.metric("Full corpus", f"{full['rows'].sum() / 1e6:,.1f}M texts")

    rows = []
    for name, short, a, b in ERAS:
        rows.append({"Era": name, "Period": f"{a}–{b}", "Years with text": compress(coverage().get(name, []))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("The earlier first era (19th century, 1800–1871) was removed: its only source was a copy "
               "of a Reform-era book.")

    st.subheader("Data files")
    checks = [
        ("Corpus, balanced sample", "corpus_balanced.csv", "corpus_balanced_stats*.csv"),
        ("Corpus, full", "corpus_final_clean_stats*.csv", "corpus_full*.csv"),
        ("Corpus, sources per era", "corpus_sources*.csv"),
        ("Years with text", "year_coverage*.csv"),
        ("Word frequency", "normalized_frequencies*.csv"),
        ("Tracked words (spelling, markers)", "watch_words*.csv"),
        ("Top words per era", "top_words*.csv"),
        ("TF-IDF", "tfidf*per_era*.csv", "tfidf*.csv"),
        ("N-grams", "ngrams_all_long*.csv"),
        ("Semantic neighbours", "*neighbo*.csv"),
        ("Semantic drift", "*drift*all*.csv", "*drift*.csv"),
        ("Semantic map", "*semantic_map*.csv"),
        ("Sentences for word-in-context", "*_text.csv", "corpus_text*.csv", "*.db"),
        ("Homograph senses", "homograph_senses*.csv"),
    ]
    status = []
    for label, *pats in checks:
        f = find(*pats)
        status.append({"Data": label, "File": f.name if f else "–", "Status": "loaded" if f else "missing"})
    st.dataframe(pd.DataFrame(status), hide_index=True, width="stretch")


@st.cache_data(show_spinner=False)
def full_stats():
    df, _ = read("corpus_final_clean_stats*.csv")
    if df is None:
        df, _ = read("corpus_full*.csv")
        if df is None:
            return None
        df = with_era(df)
        df["rows"] = df["rows_after_cleaning"] if "rows_after_cleaning" in df else df["rows"]
        df["source"] = "language-filtered corpus; row counts after overlap removal"
        return df
    df = with_era(df)
    df["rows"] = df[col(df, "rows", "documents", "docs", "texts")]
    df["words"] = df[col(df, "words", "tokens", "word_count")]
    df["source"] = "corpus_final_clean"
    return df


def page_corpus():
    st.title("Corpus")
    bal, _ = read("corpus_balanced.csv", "corpus_balanced_stats*.csv")
    full = full_stats()
    if bal is not None:
        bal = with_era(bal)
        st.subheader("Balanced sample")
        st.write("Used for TF-IDF, word frequency and n-grams. Each era is capped at about "
                 f"{int(round(bal['words'].median(), -3)):,} words.")
        b = bal.sort_values("era", key=lambda s: s.map(ORDER))
        fig = go.Figure(go.Bar(x=[era_label(e) for e in b["era"]], y=b["words"], marker_color=accent(),
                               customdata=b[["rows", "tokens"]],
                               hovertemplate="%{y:,} words<br>%{customdata[0]:,} texts<br>%{customdata[1]:,} tokens<extra></extra>"))
        fig.update_layout(yaxis_title="Words", xaxis_title=None)
        show(style(fig, 340))
        tbl = b[["era", "years_with_text", "rows", "words", "tokens", "source_types"]].rename(columns={
            "era": "Era", "years_with_text": "Years with text", "rows": "Texts", "words": "Words",
            "tokens": "Tokens", "source_types": "Sources"})
        st.dataframe(tbl, hide_index=True, width="stretch")
        cap = b["words"].median()
        short = b[b["words"] < 0.9 * cap]
        below = "; ".join(f"{SHORT.get(r.era, r.era)} ({int(r.words):,} words)" for r in short.itertuples())
        st.caption((f"Below the cap because their text is limited: {below}. " if below else "")
                   + "Words are whitespace-separated; tokens come from the shared tokenizer.")

        src, _ = read("corpus_sources*.csv")
        if src is not None:
            src = with_era(src).sort_values("era", key=lambda s: s.map(ORDER))
            st.subheader("Where each era's text comes from")
            st.write("Words contributed to the balanced sample by each collection. A COHFIE text unit is usually a "
                     "sentence; a UPDSP 100-Year Corpus text unit is a whole book, so one book can supply much of an era.")
            fig = go.Figure()
            for name, c, color in (("COHFIE", "cohfie_words", "#8FA9C8"), ("UPDSP 100-Year Corpus", "updsp_words", accent())):
                fig.add_trace(go.Bar(x=[era_label(e) for e in src["era"]], y=src[c], name=name, marker_color=color,
                                     hovertemplate="%{y:,} words<extra>" + name + "</extra>"))
            fig.update_layout(barmode="stack", yaxis_title="Words", xaxis_title=None)
            show(style(fig, 340))
            t = pd.DataFrame({
                "Era": src["era"].map(SHORT),
                "COHFIE units": src["cohfie_units"], "COHFIE words": src["cohfie_words"],
                "COHFIE tokens": src["cohfie_tokens"],
                "UPDSP units (books)": src["updsp_units"], "UPDSP words": src["updsp_words"],
                "UPDSP tokens": src["updsp_tokens"], "UPDSP books available": src["updsp_books_available"],
                "UPDSP share of words": (src["updsp_words"] / (src["updsp_words"] + src["cohfie_words"]) * 100)
                .round().astype(int).astype(str) + "%"})
            st.dataframe(t, hide_index=True, width="stretch")
            st.caption("UPDSP books available: books of the UPDSP 100-Year Corpus dated in that era before sampling. "
                       "In the Rise of Digital era none of its books was drawn, and the Contemporary era has none.")

    if full is not None:
        st.subheader("Full corpus")
        st.write("Used for exploratory analysis and word embeddings. The eras differ in size by "
                 "several orders of magnitude, so the scale is logarithmic.")
        f = full.sort_values("era", key=lambda s: s.map(ORDER))
        fig = go.Figure(go.Bar(x=[era_label(e) for e in f["era"]], y=f["rows"], marker_color=accent(),
                               hovertemplate="%{y:,} texts<extra></extra>"))
        fig.update_layout(yaxis=dict(title="Texts (log scale)", type="log"), xaxis_title=None)
        show(style(fig, 340))
        st.caption(f"Source: {f['source'].iloc[0]}.")

    yc, _ = read("year_coverage*.csv")
    if yc is not None:
        st.subheader("Years with text")
        yc = with_era(yc)
        st.write("Each bar is one year. Gaps are years with no text in the corpus.")
        fig = go.Figure()
        colors = era_colors()
        for era in ERA_NAMES:
            g = yc[yc["era"] == era]
            if g.empty:
                continue
            fig.add_trace(go.Bar(x=g["year"], y=g["words"], name=SHORT[era], marker_color=colors[era],
                                 hovertemplate="%{x}: %{y:,} words<extra>" + SHORT[era] + "</extra>"))
        fig.update_layout(barmode="overlay", bargap=0.1, xaxis=dict(title="Year", range=[1870, 2024]),
                          yaxis=dict(title="Words (log scale)", type="log"))
        show(style(fig, 360))
        st.caption("Counted on the language-filtered corpus before OCR cleaning.")


def freq_data():
    df, name = read("normalized_frequencies*.csv")
    if df is None:
        return None, None
    df = with_era(df)
    w = col(df, "word", "token", "term")
    r10 = col(df, "rate_per_10k", "per_10k", "per10000", "rate_per_10000", "relative_freq_per_10k")
    if r10 is None:
        r = col(df, "rate", "relative_frequency", "proportion")
        cnt, tot = col(df, "count", "raw_count", "raw_frequency"), col(df, "era_total", "total", "era_tokens")
        if r is not None:
            df["per_10k"] = df[r] * 10_000
        elif cnt and tot:
            df["per_10k"] = df[cnt] / df[tot] * 10_000
        else:
            return None, name
    else:
        df["per_10k"] = df[r10]
    df = words_only(df, w)
    df["word"] = df[w]
    cnt = col(df, "count", "raw_count", "raw_frequency")
    df["count"] = df[cnt] if cnt else None
    return df[["era", "word", "per_10k", "count"]], name


def watch_data():
    df, name = read("watch_words*.csv")
    if df is None:
        return None
    if col(df, "word") and col(df, "per_million"):
        df = with_era(df)
        df = df.rename(columns={col(df, "word"): "word", col(df, "per_million"): "per_million"})
    else:
        e = col(df, "era", "era_v2")
        df = df.melt(id_vars=[e], var_name="word", value_name="per_million")
        df = with_era(df, e)
    df["per_10k"] = df["per_million"] / 100
    return df[["era", "word", "per_million", "per_10k"]]


def page_frequency():
    st.title("Word frequency over time")
    st.write("How often a word is used in each era, per 10,000 tokens, so eras of different sizes "
             "can be compared.")
    freq, fname = freq_data()
    watch = watch_data()
    if freq is not None:
        vocab = sorted(freq["word"].unique())
        source = freq
    else:
        st.info("The full frequency table (normalized_frequencies_v6.csv) is not in data/ yet, so only "
                "the tracked words can be searched.")
        source = watch[["era", "word", "per_10k"]] if watch is not None else None
        vocab = sorted(source["word"].unique()) if source is not None else []
    if source is None:
        return

    default = [w for w in ["kung", "cung"] if w in vocab] or vocab[:2]
    picked = st.multiselect("Words", vocab, default=default, max_selections=8,
                            placeholder="Type a word")
    if picked:
        d = source[source["word"].isin(picked)]
        grid = pd.MultiIndex.from_product([picked, ERA_NAMES], names=["word", "era"]).to_frame(index=False)
        d = grid.merge(d, on=["word", "era"], how="left").fillna({"per_10k": 0})
        time_plot(d, "word", "per_10k", "Per 10,000 tokens")
        if st.session_state.get("time_mode", "Years") == "Years":
            coverage_note()
        for w in picked:
            homograph_note(w)
        missing = [w for w in picked if source[source["word"] == w]["per_10k"].sum() == 0]
        if missing:
            st.caption("Zero in every era: " + ", ".join(missing))
        with st.expander("Values"):
            t = d.pivot(index="word", columns="era", values="per_10k")[ERA_NAMES]
            t.columns = [SHORT[c] for c in t.columns]
            st.dataframe(t.round(2), width="stretch")

    st.subheader("Most frequent words per era")
    if freq is not None:
        top = (freq.sort_values("per_10k", ascending=False).groupby("era").head(12)
               .assign(rank=lambda x: x.groupby("era")["per_10k"].rank(ascending=False, method="first").astype(int)))
    else:
        top, _ = read("top_words*.csv")
        top = with_era(top) if top is not None else None
    if top is not None:
        top["cell"] = top["word"] + " (" + top["per_10k"].round(1).astype(str) + ")"
        t = top.pivot(index="rank", columns="era", values="cell")
        t = t[[e for e in ERA_NAMES if e in t.columns]]
        t.columns = [SHORT[c] for c in t.columns]
        st.dataframe(t, width="stretch")
        st.caption("Stopwords removed. Several eras rest on a few books, so names and first-person "
                   "pronouns can rank high because of one source.")


def tfidf_data():
    df, name = read("tfidf*per_era*.csv", "tfidf*.csv")
    if df is None:
        return None, None
    df = with_era(df)
    t, s = col(df, "term", "word", "token"), col(df, "tfidf", "score", "tf_idf", "weight")
    df = words_only(df.rename(columns={t: "term", s: "score"}), "term")
    r = col(df, "rank")
    if r is None:
        df["rank"] = df.groupby("era")["score"].rank(ascending=False, method="first").astype(int)
    else:
        df = df.rename(columns={r: "rank"})
    return df[["era", "term", "score", "rank"]], name


def page_tfidf():
    st.title("TF-IDF")
    st.write("Words that are frequent in one era but rare in the others. Each era is treated as one document.")
    df, name = tfidf_data()
    if df is None:
        st.info("Add the TF-IDF output (tfidf_top20_per_era_v6.csv) to data/.")
        return
    c1, c2 = st.columns([3, 1])
    era = c1.selectbox("Era", ERA_NAMES, format_func=lambda e: era_label(e, br=False))
    n = c2.slider("Terms", 5, int(df.groupby("era").size().max()), 15)
    d = df[df["era"] == era].sort_values("score", ascending=False).head(n)
    fig = go.Figure(go.Bar(x=d["score"], y=d["term"], orientation="h", marker_color=accent(),
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed", title=None), xaxis_title="TF-IDF score",
                      title=dict(text=f"Top {len(d)} terms, {era_label(era, br=False)}", x=0, font=dict(size=15)))
    show(style(fig, 120 + 26 * len(d)))

    st.subheader("A term across eras")
    term = st.selectbox("Term", sorted(df["term"].unique()), index=None, placeholder="Pick a term from the lists")
    if term:
        d = df[df["term"] == term][["era", "score", "rank"]]
        grid = pd.DataFrame({"era": ERA_NAMES}).merge(d, on="era", how="left")
        grid["term"] = term
        time_plot(grid.fillna({"score": 0}), "term", "score", "TF-IDF score", height=320)
        st.caption("Zero means the term is not in that era's top list, not that the word is absent.")
        homograph_note(term)
    st.caption(f"Source: {name}. Scores are normalized within each era, so compare ranks across eras "
               "rather than raw scores.")


def markers(freq, watch):
    # grammar markers per million tokens, from the full frequency output when it has them
    words = ["nang", "ng", "ay", "y", "the", "of", "at"]
    if freq is not None and set(words) <= set(freq["word"]):
        d = freq[freq["word"].isin(words)][["era", "word", "per_10k"]].copy()
        d["per_million"] = d["per_10k"] * 100
        d = d.groupby(["era", "word"], as_index=False)["per_million"].sum()
        ayy = d[d["word"].isin(["ay", "y"])].groupby("era", as_index=False)["per_million"].sum().assign(word="ay+y")
        return pd.concat([d, ayy], ignore_index=True)
    return watch


@st.cache_data(show_spinner=False)
def era_tokens():
    """Token total per era of the balanced corpus, used to turn rates back into counts."""
    bal, _ = read("corpus_balanced.csv", "corpus_balanced_stats*.csv")
    if bal is None or "tokens" not in bal:
        return {}
    bal = with_era(bal)
    return dict(zip(bal["era"], bal["tokens"]))


def page_spelling():
    st.title("Spelling and grammar markers")
    watch = watch_data()
    freq, _ = freq_data()
    st.subheader("Orthographic shift")
    st.write("Each orthographic rule (for example c → k) is shown with its cases: older and modern spellings of the "
             "same word. For each era the table gives the share of the older spelling and, in brackets, how many "
             "times the older spelling occurs out of all occurrences of the pair. 100% means only the older spelling "
             "occurs in that era; 0% means it has disappeared.")
    tokens = era_tokens()
    pairs, missing = [], []
    for old, new, change, rule, ig in spelling_pairs():
        src, rate = None, None
        for data, v in ((freq, "per_10k"), (watch, "per_million")):
            if data is not None and old in set(data["word"]) and set(new) & set(data["word"]):
                src, rate = data.rename(columns={v: "v"}), v
                break
        if src is None:
            missing.append(f"{old}/{new[0]}")
            continue
        sub = src[src["word"].isin([old] + list(new))]
        p = sub.pivot_table(index="era", columns="word", values="v", aggfunc="sum")
        p = p.reindex(index=ERA_NAMES, columns=[old] + list(new)).fillna(0)
        if rate == "per_10k" and "count" in sub and sub["count"].notna().any():
            c = sub.pivot_table(index="era", columns="word", values="count", aggfunc="sum")
            c = c.reindex(index=ERA_NAMES, columns=[old] + list(new)).fillna(0)
        else:  # rates per million -> counts, using each era's token total
            c = p.mul(pd.Series(tokens).reindex(ERA_NAMES).fillna(0) / 1e6, axis=0).round()
        older, total = c[old], c.sum(axis=1)
        tot = p.sum(axis=1)
        share = p[old] / tot.where(tot > 0) * 100
        pairs.append(dict(old=old, new=" / ".join(w for w in new if w in p.columns and p[w].sum() > 0), change=change,
                          rule=rule, ig=ig, share=share, older=older, total=total, derived=rate != "per_10k"))
    if not (DATA / "orthographic_map.csv").exists():
        st.info("Add data/orthographic_map.csv (columns: rule, ilao_guevara_rule, older, modern, change) to show "
                "the orthographic shift table.")
    if pairs:
        rules = list(dict.fromkeys(x["rule"] for x in pairs))
        c1, c2 = st.columns([2, 1])
        picked = c1.multiselect("Rules", rules, default=rules)
        view = c2.radio("Show", ["Cases", "Rules (cases pooled)"], horizontal=True, key="ortho_view")
        cells = st.radio("Cells", ["Share and counts", "Share only (bars)"], horizontal=True, key="ortho_cells")
        sel = [x for x in pairs if x["rule"] in picked]
        if view.startswith("Rules"):
            pooled = []
            for r in picked:
                g = [x for x in sel if x["rule"] == r]
                older = sum(x["older"] for x in g)
                total = sum(x["total"] for x in g)
                pooled.append(dict(old=r, new="", change=r, rule=r, ig=g[0]["ig"].split(";")[0], cases=", ".join(x["old"] for x in g),
                                   share=older / total.where(total > 0) * 100, older=older, total=total,
                                   derived=any(x["derived"] for x in g)))
            sel = pooled
        span = lambda e: "%d–%d" % text_years(e)
        rows = []
        for x in sel:
            share = x["share"]
            used = [e for e in ERA_NAMES if share.get(e, 0) >= 1]
            leads = [e for e in ERA_NAMES if pd.notna(share.get(e)) and share.get(e) < 50]
            row = {"Rule": x["rule"], "Ilao & Guevara (2012)": x["ig"] or "–"}
            if view.startswith("Rules"):
                row["Cases"] = x["cases"]
            else:
                row.update({"Older spelling": x["old"], "Modern spelling": x["new"]})
            row["Older spelling used"] = ("–" if not used else
                                          f"{SHORT[used[0]]} ({span(used[0])})" if used[0] == used[-1] else
                                          f"{SHORT[used[0]]} to {SHORT[used[-1]]} ({text_years(used[0])[0]}–"
                                          f"{text_years(used[-1])[1]})")
            row["Modern spelling leads from"] = f"{SHORT[leads[0]]} ({span(leads[0])})" if leads else "–"
            for e in ERA_NAMES:
                v, o, t = share.get(e), int(x["older"].get(e, 0)), int(x["total"].get(e, 0))
                if cells.startswith("Share and"):
                    row[SHORT[e]] = "" if pd.isna(v) else f"{round(v)}% ({o:,} of {t:,})" + (" †" if t < 10 else "")
                else:
                    row[SHORT[e]] = None if pd.isna(v) else round(v)
            rows.append(row)
        tbl = pd.DataFrame(rows)
        if not tbl.empty:  # era columns before the two summary columns
            tail = ["Older spelling used", "Modern spelling leads from"]
            tbl = tbl[[c for c in tbl.columns if c not in tail] + tail]
        if cells.startswith("Share and"):
            cfg = {SHORT[e]: st.column_config.TextColumn(SHORT[e], width="medium") for e in ERA_NAMES}
        else:
            cfg = {SHORT[e]: st.column_config.ProgressColumn(SHORT[e], format="%d%%", min_value=0, max_value=100)
                   for e in ERA_NAMES}
        cfg["Modern spelling"] = st.column_config.TextColumn("Modern spelling", width="medium")
        if not tbl.empty:
            st.dataframe(tbl, hide_index=True, width="stretch", column_config=cfg, height=40 + 35 * len(tbl))
        st.caption("Rules group the cases by the kind of change; the rule numbers are from the 29 transformation rules "
                   "in Ilao and Guevara (2012, Appendix I), and 'not listed' marks changes that list does not include. "
                   "The cases are a subset of the spelling variants documented by earlier studies, chosen from words in "
                   "our results and anchor words. Counts are occurrences in the balanced corpus; † marks a share based "
                   "on fewer than 10 occurrences, which should not be read as a trend. Pooled rules add up the counts "
                   "of their cases. Older spelling used: eras where the older spelling is at least 1% of the pair. "
                   "Modern spelling leads from: the first era where the modern spelling is the majority. Blank means "
                   "none of the forms occurs in that era.")
        if any(x["derived"] for x in sel):
            st.caption("For " + ", ".join(x["old"] for x in sel if x["derived"]) + ", counts are computed from rates "
                       "per million tokens and the era's token total, so they are rounded.")
        if missing:
            st.caption("In the mapping but not shown, because the forms do not occur in the loaded frequency data: "
                       + ", ".join(missing) + ".")
        if sel:
            long = pd.concat([pd.DataFrame({"era": ERA_NAMES,
                                            "pair": x["old"] if view.startswith("Rules") else f"{x['old']} → {x['new'].split(' / ')[-1]}",
                                            "share": x["share"].reindex(ERA_NAMES).values}) for x in sel]).dropna()
            time_plot(long, "pair", "share", "Older spelling (%)", title="Older spelling over time")

    if watch is not None:
        st.subheader("Grammar markers")
        mk = markers(freq, watch)
        t1, t2, t3 = st.tabs(["nang and ng", "ay", "English function words"])
        with t1:
            time_plot(mk[mk["word"].isin(["nang", "ng"])], "word", "per_million", "Per million tokens")
            st.caption("Rate of nang and ng in each era.")
        with t2:
            time_plot(mk[mk["word"].isin(["ay", "y", "ay+y"])], "word", "per_million", "Per million tokens")
            st.caption("y is the contracted form of ay (siya'y). ay+y adds them up.")
        with t3:
            time_plot(mk[mk["word"].isin(["the", "of", "at"])], "word", "per_million", "Per million tokens",
                      log=st.toggle("Log scale", key="fw_log"))
            st.caption("at is the Filipino \"and\", shown for comparison.")

    ng, name = read("ngrams_all_long*.csv")
    if ng is not None:
        ng = with_era(ng)
        g = col(ng, "ngram", "phrase", "gram", "term")
        n = col(ng, "n", "ngram_type", "type", "order")
        v = col(ng, "per_million", "rate", "count", "freq")
        if g and n and v:
            st.subheader("Top n-grams")
            c1, c2 = st.columns(2)
            era = c1.selectbox("Era ", ERA_NAMES, format_func=lambda e: era_label(e, br=False))
            kind = c2.selectbox("Type", sorted(ng[n].astype(str).unique()))
            d = ng[(ng["era"] == era) & (ng[n].astype(str) == kind)].sort_values(v, ascending=False).head(15)
            st.dataframe(d[[g, v]].rename(columns={g: "n-gram", v: v.replace("_", " ")}), hide_index=True,
                         width="stretch")
            st.caption("Many top phrases come from one book or website. Check the source column of "
                       "ngram_source_check before reading them as era-wide.")


def anchor_groups():
    """Anchor words by group ("stable" / "changed"), read from the AnchorGroup column of the embedding output."""
    groups = {}
    for pattern in ("*drift*all*.csv", "*drift*.csv", "*neighbo*.csv"):
        df, _ = read(pattern)
        if df is None:
            continue
        g, w = col(df, "anchorgroup", "group"), col(df, "canonicalanchor", "anchor", "word", "target")
        if g and w:
            for grp, word in df[[g, w]].dropna().drop_duplicates().itertuples(index=False):
                name = "stable" if str(grp).strip().lower() in ("same", "stable") else str(grp).strip().lower()
                groups.setdefault(name, [])
                if word not in groups[name]:
                    groups[name].append(word)
            break
    return groups


def semantic_data():
    nb, nb_name = read("*neighbo*.csv")
    dr, dr_name = read("*drift*all*.csv", "*drift*.csv")
    if nb is not None:
        w = col(nb, "word", "anchor", "target", "canonicalanchor")
        n = col(nb, "neighbor", "neighbour", "nearest", "neighborword")
        s = col(nb, "similarity", "cosine", "score", "cosinesimilarity")
        r = col(nb, "rank")
    if nb is not None and w and n:
        nb = with_era(nb).rename(columns={w: "word", n: "neighbor"})
        nb["similarity"] = nb[s] if s else None
        if r:
            nb["rank"] = nb[r]
        else:
            if s:
                nb = nb.sort_values(["word", "era", s], ascending=[True, True, False])
            nb["rank"] = nb.groupby(["word", "era"]).cumcount() + 1
    else:
        nb = None
    if dr is not None:
        w = col(dr, "word", "anchor", "target", "canonicalanchor")
        a = col(dr, "era_a", "era1", "eraprev", "from", "source_era")
        b = col(dr, "era_b", "era2", "eracur", "to", "target_era")
        s = col(dr, "cosine_similarity", "cosinesimilarity", "similarity", "cosine")
        d = col(dr, "drift", "semantic_drift")
    if dr is not None and w and a and b and (s or d):
        dr = dr.rename(columns={w: "word"})
        dr["a"], dr["b"] = dr[a].map(era_name), dr[b].map(era_name)
        dr["sim"] = dr[s] if s else 1 - dr[d]
        dr = dr.dropna(subset=["a", "b"])
    else:
        dr = None
    return nb, dr


def sim_matrix(d):
    m = pd.DataFrame(index=ERA_NAMES, columns=ERA_NAMES, dtype=float)
    for (x, y), v in d.groupby(["a", "b"])["sim"].mean().items():
        m.loc[x, y] = m.loc[y, x] = v
    for e in ERA_NAMES:
        if m.loc[e].notna().any():
            m.loc[e, e] = 1.0
    keep = [e for e in ERA_NAMES if m.loc[e].notna().any()]
    return m.loc[keep, keep]


@st.cache_data(show_spinner=False)
def _map(path, mtime):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])


def map_data():
    path = find("*semantic_map*.csv")
    if path is None:
        return None
    d = _map(str(path), path.stat().st_mtime).copy()
    need = {"anchor", "era", "era_order", "label", "kind", "x", "y"}
    return d if need <= set(d.columns) else None


def semantic_map(mp, word):
    st.subheader("Semantic map")
    d = mp[mp["anchor"] == word].sort_values(["era_order", "kind"], ascending=[True, False])
    if d.empty:
        st.caption("No map for this word. Words with a map: " + ", ".join(sorted(mp["anchor"].unique())) + ".")
        return
    eras = list(dict.fromkeys(d.sort_values("era_order")["era"]))
    colors = dict(zip(eras, series_colors(len(eras))))
    fig = go.Figure()
    for e in eras:
        n = d[(d["era"] == e) & (d["kind"] != "target")]
        fig.add_trace(go.Scatter(x=n["x"], y=n["y"], mode="text", text=n["label"], name=SHORT.get(era_name(e), e),
                                 textfont=dict(color=colors[e], size=13), opacity=0.75,
                                 hovertemplate="%{text}<extra>" + SHORT.get(era_name(e), e) + "</extra>"))
    t = d[d["kind"] == "target"].sort_values("era_order")
    fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="markers+text", text=t["label"], textposition="top center",
                             marker=dict(size=9, color=[colors[e] for e in t["era"]], line=dict(width=1, color=accent())),
                             textfont=dict(size=14, color=accent()), showlegend=False, hoverinfo="skip"))
    pts = list(zip(t["x"], t["y"]))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2, arrowcolor=accent(), standoff=6)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    show(style(fig, 520))
    proj = str(d["projection"].iloc[0]).upper() if "projection" in d else "2D projection"
    look = str(d["lookalikes"].iloc[0]) if "lookalikes" in d else ""
    st.caption(f"Each labelled point is {word} in one era, in order of the arrows; the coloured words are its nearest "
               f"neighbours in that era. The eras were aligned with orthogonal Procrustes and projected to two "
               f"dimensions ({proj}), so distances on the map are approximate; the drift scores are the measurement."
               + (" Neighbours that are only spelling variants of the word were left out." if look == "removed" else ""))


def page_semantic():
    st.title("Semantic change")
    st.write("Word embeddings were trained separately for each era, so each era is a separate snapshot, not a "
             "point on a continuous line. Pick a word and the eras to compare. A word's nearest neighbours show "
             "the words it is used with in that era.")
    nb, dr = semantic_data()
    mp = map_data()
    if nb is None and dr is None and mp is None:
        st.info("Add the embedding outputs to data/: nearest neighbours per era (era, word, rank, neighbor, "
                "similarity) and similarity between era pairs (word, era_a, era_b, cosine_similarity).")
        return
    words = sorted(set(nb["word"]) if nb is not None else set(dr["word"]) if dr is not None else set(mp["anchor"]))
    word = st.selectbox("Word", words)
    anchors = anchor_groups()
    group = next((g for g, ws in anchors.items() if word in ws), None)
    if group:
        st.caption(f"Anchor word, {'stable' if group == 'stable' else 'changed'} in meaning between the "
                   "pre-1915 and modern dictionaries.")
    homograph_note(word)

    if nb is not None:
        have = [e for e in ERA_NAMES if not nb[(nb["word"] == word) & (nb["era"] == e)].empty]
        default = [have[0], have[len(have) // 2], have[-1]] if len(have) >= 3 else have
        eras = st.multiselect("Eras to compare", have, default=list(dict.fromkeys(default)),
                              format_func=lambda e: era_label(e, br=False), max_selections=5)
        k = st.slider("Neighbours", 5, 20, 10)
        if eras:
            eras = sorted(eras, key=ORDER.get)
            st.markdown("**Viewing:** " + "; ".join(era_label(e, br=False) for e in eras))
            sets = {e: list(nb[(nb["word"] == word) & (nb["era"] == e)].sort_values("rank")["neighbor"].head(k))
                    for e in eras}
            common = set.intersection(*[set(v) for v in sets.values()]) if len(sets) > 1 else set()
            cols = st.columns(len(eras))
            for c, e in zip(cols, eras):
                c.markdown(f"**{era_label(e, br=False)}**")
                sub = nb[(nb["word"] == word) & (nb["era"] == e)].sort_values("rank").head(k)
                lines = []
                for _, r in sub.iterrows():
                    s = f" · {r['similarity']:.2f}" if pd.notna(r.get("similarity")) else ""
                    lines.append(f"- **{r['neighbor']}**{s}" if r["neighbor"] in common else f"- {r['neighbor']}{s}")
                c.markdown("\n".join(lines))
            if common:
                st.caption("Bold: neighbours shared by every selected era.")
            st.caption("Neighbours are words used in similar contexts, not synonyms.")
    st.button(f"Read sentences with \"{word}\"", on_click=go_context, args=(word,),
              help="Opens Word in context to check what the word means in each era.")

    if mp is not None:
        semantic_map(mp, word)

    if dr is not None:
        st.subheader("Similarity between eras")
        options = [word] if not dr[dr["word"] == word].empty else []
        for g, ws in anchors.items():
            if dr["word"].isin(ws).any():
                options.append(f"Average of {g} anchor words")
        options.append("Average of all words")
        pick = st.radio("Matrix for", options, horizontal=True, key="sem_matrix")
        if pick == word:
            d = dr[dr["word"] == word]
        elif pick == "Average of all words":
            d = dr
        else:
            d = dr[dr["word"].isin(anchors[pick.split()[2]])]
        m = sim_matrix(d)
        if m.empty:
            st.caption("No era-pair values for this choice.")
            return
        labels = [SHORT[e] for e in m.index]
        fig = go.Figure(go.Heatmap(z=m.values, x=labels, y=labels, zmin=0, zmax=1,
                                   colorscale="Blues", text=m.round(2).values, texttemplate="%{text}",
                                   hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
                                   colorbar=dict(title="Cosine", thickness=12)))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(tickangle=30))
        show(style(fig, 470))
        n = d["word"].nunique()
        st.caption("Each cell compares two era snapshots: 1 means the word's vectors are the same, lower means "
                   "more change." + (f" Averaged over {n} words." if pick != word else ""))
        keep = list(m.index)
        steps = [(x, y, 1 - m.loc[x, y]) for x, y in zip(keep, keep[1:]) if pd.notna(m.loc[x, y])]
        if steps:
            st.markdown("**Change between neighbouring eras**")
            lab = [f"{SHORT[x]} → {SHORT[y]}" for x, y, _ in steps]
            fig = go.Figure(go.Bar(x=lab, y=[v for *_, v in steps], marker_color=accent(),
                                   hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
            fig.update_layout(yaxis_title="Drift (1 − cosine)", xaxis=dict(tickangle=20))
            show(style(fig, 340))
            st.caption("Each bar compares two separate snapshots, so the bars are not joined into a line. "
                       "Eras with little text (Japanese Occupation) give less stable vectors.")


@st.cache_data(show_spinner=False)
def text_table(path, mtime):
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    t = col(df, "text", "clean_text")
    df = with_era(df).rename(columns={t: "text"})
    df["folded"] = df["text"].astype(str).map(fold)
    for c in ["year", "source", "source_type", "title"]:
        if c not in df.columns:
            df[c] = None
    return df[["era", "year", "source", "source_type", "title", "text", "folded"]]


END = re.compile(r"[.!?]+[\"'”’)]*\s|\n\s*\n")


def sentence_span(text, s, t, cap=300):
    a = max(0, s - cap)
    starts = [m.end() for m in END.finditer(text, a, s)]
    a = starts[-1] if starts else a
    m = END.search(text, t, min(len(text), t + cap))
    b = m.start() + 1 if m else min(len(text), t + cap)
    return a, b


def clean_source(src):
    # file names like "pangangaluluwa.doc.txt.noBlank.noHex.convHTML.tok.cleaned" -> "pangangaluluwa"
    src = str(src or "")
    src = re.split(r"\.(?:doc|docx|txt|pdf|htm|html)\b", src, maxsplit=1)[0]
    return src.replace("_", " ").strip()


def kwic_rows(word, eras, per_era, width, seed, sentence=False):
    w = fold(word.strip())
    pat = re.compile(rf"(?<![a-zñ-]){re.escape(w)}(?![a-zñ-])")
    rng = random.Random(seed)
    out = []
    csv_path = find("*_text.csv", "corpus_text*.csv")
    db_path = find("*.db")
    if csv_path is not None:
        df = text_table(str(csv_path), csv_path.stat().st_mtime)
        df = df[df["era"].isin(eras) & df["folded"].str.contains(pat, na=False)]
        groups = {e: g for e, g in df.groupby("era")}
        fetch = lambda e: groups.get(e, pd.DataFrame()).itertuples()
        source = csv_path.name
    elif db_path is not None:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        source = db_path.name

        def fetch(e):
            try:
                q = con.execute("""SELECT d.era, d.year, d.source, d.source_type, d.title, d.text
                                   FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid
                                   WHERE docs_fts MATCH ? AND d.era = ? ORDER BY random() LIMIT 400""",
                                (f'"{w}"', e))
            except sqlite3.OperationalError:
                return []
            return [pd.Series(dict(zip(["era", "year", "source", "source_type", "title", "text"], r))) for r in q]
    else:
        return None, None
    for e in eras:
        hits = []
        for r in fetch(e):
            text = r.text if hasattr(r, "text") else r["text"]
            folded = fold(text)
            ms = list(pat.finditer(folded))
            for m in rng.sample(ms, min(3, len(ms))):
                s, t = m.span()
                a, b = sentence_span(text, s, t) if sentence else (max(0, s - width), t + width)
                get = (lambda k: getattr(r, k)) if hasattr(r, "_fields") else (lambda k: r[k])
                hits.append({"Era": SHORT[e], "Year": get("year"), "Source": clean_source(get("source")), "Title": get("title") or "",
                             "Left": text[a:s].replace("\n", " ").lstrip(), "Word": text[s:t],
                             "Right": text[t:b].replace("\n", " ").rstrip()})
        out += rng.sample(hits, min(per_era, len(hits)))
    return pd.DataFrame(out), source


def page_context():
    st.title("Word in context")
    st.write("Search a word and read the sentences it appears in, by era. Use it to check what a word "
             "actually means before reading a frequency or similarity result.")
    if find("*_text.csv", "corpus_text*.csv", "*.db") is None:
        st.info("Add the corpus text (corpus_balanced_v6_text.csv) or the local working.db to data/.")
        return
    c1, c2 = st.columns([2, 1])
    word = c1.text_input("Word", key="ctx_word", placeholder="e.g. wika")
    per_era = c2.number_input("Lines per era", 5, 50, 10, step=5)
    eras = st.multiselect("Eras", ERA_NAMES, default=ERA_NAMES, format_func=lambda e: SHORT[e])
    c3, c4, c5 = st.columns([1.2, 1.4, 1])
    show_as = c3.radio("Show", ["Whole sentence", "Fixed window"], horizontal=True, key="ctx_mode")
    width = c4.slider("Window (characters each side)", 30, 200, 70, disabled=show_as == "Whole sentence")
    seed = c5.number_input("Sample seed", 0, 9999, 7, help="Change it to draw a different random sample.")
    if not word.strip():
        return
    homograph_note(fold(word.strip()))
    with st.spinner("Searching"):
        rows, source = kwic_rows(word, eras, int(per_era), width, int(seed), show_as == "Whole sentence")
    if rows is None or rows.empty:
        st.warning("No matches.")
        return
    counts = rows["Era"].value_counts().reindex([SHORT[e] for e in eras]).fillna(0).astype(int)
    st.caption("Lines shown per era: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    st.dataframe(rows, hide_index=True, width="stretch", height=min(700, 40 + 35 * len(rows)),
                 column_config={"Era": st.column_config.TextColumn(width="medium"),
                                "Year": st.column_config.NumberColumn(format="%d", width="small"),
                                "Source": st.column_config.TextColumn(width="small"),
                                "Title": st.column_config.TextColumn(width="small"),
                                "Left": st.column_config.TextColumn(width="medium"),
                                "Word": st.column_config.TextColumn(width="small"),
                                "Right": st.column_config.TextColumn(width="medium")})
    st.download_button("Download these lines (CSV)", rows.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"kwic_{fold(word.strip())}.csv", mime="text/csv")
    note = "full corpus before OCR repair, digital eras sampled" if source.endswith(".db") else "balanced corpus"
    st.caption(f"Source: {source} ({note}). Lines are a random sample; up to 3 per text so one book "
               "does not fill an era.")


def go_context(word):
    st.session_state["nav"] = "Word in context"
    st.session_state["ctx_word"] = word


def page_homographs():
    st.title("Homographs")
    st.write("Words with one spelling and more than one meaning. Frequency counts and embeddings treat "
             "each spelling as one word, so the dashboard cannot separate the meanings automatically. "
             "This page shows the meanings found by reading sample sentences by hand.")
    h = homographs()
    if h is None:
        st.info("Add homograph_senses.csv to data/.")
        return
    summary = []
    for w, g in h.groupby("word"):
        s = g.groupby("sense")["lines"].sum().sort_values(ascending=False)
        real = s.drop(labels=["unclear", "other"], errors="ignore")
        top = real.iloc[0] / real.sum() if len(real) else 1
        kind = "one meaning in practice" if top >= 0.95 else "mixed"
        summary.append({"Word": w, "Lines read": int(s.sum()), "Meanings found": ", ".join(real.index),
                        "Main meaning": (f"{' / '.join(real[real == real.iloc[0]].index)} ({top:.0%}"
                                         + (" each)" if (real == real.iloc[0]).sum() > 1 else ")")) if len(real) else "–",
                        "Result": kind})
    summary = pd.DataFrame(summary).sort_values(["Result", "Word"])
    st.dataframe(summary, hide_index=True, width="stretch", height=40 + 35 * len(summary))

    word = st.selectbox("Word", list(summary["Word"]))
    g = h[h["word"] == word]
    p = g.pivot_table(index="era", columns="sense", values="lines", aggfunc="sum").reindex(ERA_NAMES).dropna(how="all").fillna(0)
    share = p.div(p.sum(axis=1), axis=0) * 100
    senses = list(p.sum().sort_values(ascending=False).index)
    fig = go.Figure()
    labels = [era_label(e) for e in share.index]
    for s, c in zip(senses, series_colors(len(senses))):
        fig.add_trace(go.Bar(name=s, marker_color=c, x=labels, y=share[s], customdata=p[s],
                             hovertemplate=f"{s}: %{{customdata:.0f}} lines<extra></extra>"))
    fig.update_layout(barmode="stack", yaxis_title="Share of lines (%)", xaxis_title="Era")
    show(style(fig, 400))
    st.caption(f"Lines read per era: " + ", ".join(f"{SHORT[e]} {int(n)}" for e, n in p.sum(axis=1).items()))
    st.button(f"Read sentences with \"{word}\"", on_click=go_context, args=(word,))
    st.caption("Up to 15 random lines per word and era from the full corpus, with old spellings "
               "(arao, lalaqui, mucha, caibigan) counted under the modern form. Repeated passages were left out.")


PAGES = {
    "Overview": page_overview,
    "Corpus": page_corpus,
    "Word frequency": page_frequency,
    "TF-IDF": page_tfidf,
    "Spelling and markers": page_spelling,
    "Semantic change": page_semantic,
    "Word in context": page_context,
    "Homographs": page_homographs,
}


def main():
    st.set_page_config(page_title="FiLex", layout="wide")
    st.markdown("<style>.block-container{padding-top:2.2rem;max-width:1200px}</style>", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### FiLex")
        st.caption("Written Filipino, 1872–2022")
        page = st.radio("Section", list(PAGES), key="nav", label_visibility="collapsed")
    time_settings()
    with st.sidebar:
        st.divider()
        if st.button("Reload data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    PAGES[page]()


if __name__ == "__main__":
    main()
