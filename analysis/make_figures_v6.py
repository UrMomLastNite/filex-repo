"""Draw the four lexical-analysis figures for results_lexical.tex from the v6 outputs.
Run from the project root:  python writeups/make_figures_v6.py
Writes writeups/figures/fig_spelling_share.png, fig_ngram_markers.png,
fig_relative_frequency.png and fig_single_source.png (1344 px wide).

Inputs
  outputs/source_checks/spelling_pairs.csv          older/modern counts per era (from source_checks.py on v5;
                                                     the nine eras kept in v6 are identical, era 1 is dropped here)
  outputs/ngrams_v6/watch_words.csv                 rates per million
  outputs/frequencies/normalized_frequencies_v6.csv rates per 10,000
  outputs/ngram_source_check_v6.csv                 single-source flags
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ERAS = [
    "Era of Reform and Revolution", "American Colonial Era", "Commonwealth", "Japanese Occupation",
    "Postwar & National Language Development Era", "Martial Law Years & Bilingual Policy Era",
    "Democratic Restoration & Constitutional Filipino Era", "Rise of Digital Communication Era",
    "Digital-Dominant Contemporary Era",
]
SHORT = ["Reform &\nRevolution", "American\nColonial", "Common-\nwealth", "Japanese\nOccupation", "Postwar",
         "Martial\nLaw", "Democratic\nRestoration", "Rise of\nDigital", "Contem-\nporary"]
KEY = ("Eras: 1 Reform & Revolution · 2 American Colonial · 3 Commonwealth · 4 Japanese Occupation\n"
       "5 Postwar · 6 Martial Law · 7 Democratic Restoration · 8 Rise of Digital · 9 Contemporary")
X = list(range(1, 10))

BLUE, GREY = "#2a78d6", "#898781"            # modern form / older form (context)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e6e5e0", "#ffffff"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
})
W, DPI = 11.2, 120                            # 11.2 in x 120 dpi = 1344 px


def header(fig, title, sub):
    fig.text(0.035, 0.965, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.035, 0.915, sub, fontsize=12, color=INK2, va="top")


def style(ax, ymax, fmt):
    ax.set_ylim(0, ymax * 1.08)
    ax.set_yticks([0, ymax])
    ax.set_yticklabels([fmt(0), fmt(ymax)])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def line(ax, y, color, label, lw=2.4, z=3, at=None):
    """Draw one series and label it at the line end, or at era `at` (above the point)."""
    ax.plot(X, y, color=color, lw=lw, marker="o", ms=6.5, zorder=z, clip_on=False)
    weight = "bold" if color == BLUE else "normal"
    if at is None:
        ax.text(9.25, y[-1], label, color=color, fontsize=12, va="center", weight=weight)
    else:
        ax.annotate(label, (at, y[at - 1]), xytext=(6, 8), textcoords="offset points",
                    color=color, fontsize=12, weight=weight)


def era_series(df, col, era_col="era"):
    s = df.set_index(era_col)[col]
    return [float(s.get(e, 0.0)) for e in ERAS]


# 1. share of older spellings -----------------------------------------------------------------
sp = pd.read_csv("outputs/source_checks_v6/spelling_pairs.csv")
sp = sp[sp.era.isin(ERAS)]
fig, ax = plt.subplots(figsize=(W, 5.6), dpi=DPI)
fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.14)
header(fig, "Share of occurrences written in the older spelling, by era",
       "Older form ÷ (older + modern form), from word counts in corpus_balanced_v6")
for pair, g in sp.groupby("pair"):
    y = [100 * float(g.set_index("era").older_share.get(e, 0.0)) for e in ERAS]
    if pair == "dios":
        ax.plot(X, y, color=BLUE, lw=2.6, marker="o", ms=7, zorder=4)
        ax.text(3.6, 93, "dios → diyos", color=BLUE, fontsize=13, weight="bold")
    else:
        ax.plot(X, y, color=GREY, lw=1.6, marker="o", ms=4.5, zorder=3, alpha=0.75)
ax.text(5.9, 70, "Grey lines", color=INK2, fontsize=12, weight="bold")
ax.text(5.9, 66, "caniyang → kaniyang/kanyang\ncung/cun → kung\naco → ako\nualang → walang\n"
        "arao → araw\ntauo → tao", color=INK2, fontsize=11.5, va="top", linespacing=1.45)
ax.set_xticks(X); ax.set_xticklabels(SHORT, fontsize=11)
ax.set_xlim(0.7, 9.3)
style(ax, 100, lambda v: f"{v:.0f}%")
ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"])
fig.savefig(f"{OUT}/fig_spelling_share.png", dpi=DPI); plt.close(fig)


# 2x2 small-multiple helper --------------------------------------------------------------------
def panels(title, sub, specs, path, fmt):
    fig, axes = plt.subplots(2, 2, figsize=(W, 8.3), dpi=DPI)
    fig.subplots_adjust(left=0.08, right=0.89, top=0.82, bottom=0.13, hspace=0.45, wspace=0.42)
    header(fig, title, sub)
    for ax, (ptitle, series) in zip(axes.flat, specs):
        ymax = max(max(sr[1]) for sr in series)
        for label, y, color, *at in series:
            line(ax, y, color, label, z=4 if color == BLUE else 3, at=at[0] if at else None)
        ax.set_title(ptitle, loc="left", fontsize=13, weight="bold", color=INK, pad=10)
        ax.set_xticks(X); ax.set_xlim(0.8, 9.2)
        style(ax, ymax, fmt)
    fig.text(0.035, 0.035, KEY, fontsize=11, color=INK2, va="bottom", linespacing=1.5)
    fig.savefig(path, dpi=DPI); plt.close(fig)


# 2. grammatical markers (per million) ---------------------------------------------------------
ww = pd.read_csv("outputs/ngrams_v6/watch_words.csv")
ww["the+of"] = ww["the"] + ww["of"]
g = lambda c: era_series(ww, c)
panels("Grammatical markers and English function words, by era",
       "Occurrences per million tokens (corpus_balanced_v6). Each panel has its own scale.",
       [("nang and ng", [("nang", g("nang"), GREY), ("ng", g("ng"), BLUE)]),
        ("manga and mga", [("manga", g("manga"), GREY), ("mga", g("mga"), BLUE)]),
        ("ay + contracted y", [("ay + y", g("ay+y"), BLUE)]),
        ("English the + of", [("the + of", g("the+of"), BLUE)])],
       f"{OUT}/fig_ngram_markers.png", lambda v: f"{v:,.0f}")

# 3. relative frequency (per 10,000) -----------------------------------------------------------
fr = pd.read_csv("outputs/frequencies/normalized_frequencies_v6.csv", keep_default_na=False)
pv = fr.pivot_table(index="era_v2", columns="word", values="relative_freq_per_10k", fill_value=0.0)
f = lambda w: [float(pv[w].get(e, 0.0)) if w in pv else 0.0 for e in ERAS]
conv = [sum(v) for v in zip(f("mas"), f("gusto"), f("kahit"), f("sana"))]
panels("Relative frequency of selected words, by era",
       "Occurrences per 10,000 tokens (corpus_balanced_v6). Each panel has its own scale.",
       [("caniyang, kaniyang and kanyang", [("caniyang", f("caniyang"), GREY, 1), ("kaniyang", f("kaniyang"), GREY, 5),
                                           ("kanyang", f("kanyang"), BLUE)]),
        ("cung and kung", [("cung", f("cung"), GREY), ("kung", f("kung"), BLUE)]),
        ("ako", [("ako", f("ako"), BLUE)]),
        ("mas + gusto + kahit + sana", [("combined", conv, BLUE)])],
       f"{OUT}/fig_relative_frequency.png", lambda v: f"{v:,.1f}")

# 4. single-source share -----------------------------------------------------------------------
sc = pd.read_csv("outputs/ngram_source_check_v6.csv")
share = sc.groupby("era").single_source_flag.mean()
y = [100 * float(share.get(e, 0.0)) for e in ERAS]
fig, ax = plt.subplots(figsize=(W, 5.6), dpi=DPI)
fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.20)
header(fig, "Share of top bigrams and trigrams flagged as single-source, by era",
       f"Top 30 bigrams + top 30 trigrams per era; {int(sc.single_source_flag.sum())} of {len(sc)} phrases "
       f"flagged overall ({100 * sc.single_source_flag.mean():.0f}%)")
low = min(range(9), key=lambda i: y[i])
bars = ax.bar(X, y, width=0.62, color=[BLUE if i == low else "#c9c8bf" for i in range(9)], zorder=3)
for xi, yi in zip(X, y):
    ax.text(xi, yi + 2, f"{yi:.0f}%", ha="center", va="bottom", fontsize=12, color=INK)
ax.set_xticks(X); ax.set_xticklabels(SHORT, fontsize=11)
style(ax, 100, lambda v: f"{v:.0f}%")
ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0%", "50%", "100%"])
fig.text(0.035, 0.035, "Flagged = found in fewer than 3 sources, or more than half of its occurrences from one source.",
         fontsize=11, color=INK2)
fig.savefig(f"{OUT}/fig_single_source.png", dpi=DPI); plt.close(fig)
print("figures written to", OUT)
