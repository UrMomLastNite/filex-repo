"""Export points for a Hamilton et al. (2016)-style semantic map from the era FastText models.

For each chosen anchor word, the script
  1. loads the era models (gensim FastText, fasttext_<era>.model),
  2. aligns every era to a reference era with orthogonal Procrustes on the most frequent shared words,
  3. takes the anchor's vector in each era (the count-weighted centroid of its spelling variants,
     the same grouping used for the drift scores) and its nearest neighbours in that era,
  4. projects the anchor and neighbour vectors of all eras to 2D (t-SNE by default, or PCA),
and writes one CSV that the dashboard draws as a map.

    python export_semantic_map.py --models-dir fasttext_models_era_v3 \
        --variants anchor_variant_groups.json --out semantic_map_points.csv

Only words that are actually in an era's vocabulary with at least --min-count occurrences are used;
FastText's subword vectors for unseen words are never used. With --skip-lookalikes (on by default),
neighbours that are only spelling variants of the anchor (same first three letters, or a close
string match) are left out, because FastText's character n-grams pull such forms together.
The 2D positions are an illustration; the drift scores remain the measurement.
"""
import argparse
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from gensim.models import FastText

ERAS = [
    "Era of Reform and Revolution",
    "American Colonial Era",
    "Commonwealth",
    "Japanese Occupation",
    "Postwar & National Language Development Era",
    "Martial Law Years & Bilingual Policy Era",
    "Democratic Restoration & Constitutional Filipino Era",
    "Rise of Digital Communication Era",
    "Digital-Dominant Contemporary Era",
]
SHORT = {
    "Era of Reform and Revolution": "Reform", "American Colonial Era": "American Colonial",
    "Commonwealth": "Commonwealth", "Japanese Occupation": "Japanese Occupation",
    "Postwar & National Language Development Era": "Postwar",
    "Martial Law Years & Bilingual Policy Era": "Martial Law",
    "Democratic Restoration & Constitutional Filipino Era": "Democratic Restoration",
    "Rise of Digital Communication Era": "Rise of Digital",
    "Digital-Dominant Contemporary Era": "Contemporary",
}


def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_models(models_dir):
    files = sorted(Path(models_dir).glob("*.model"))
    found = {}
    for era in ERAS:
        hit = [f for f in files if key(era) in key(f.stem)]
        if hit:
            found[era] = hit[0]
    return found


def count(wv, w):
    try:
        return int(wv.get_vecattr(w, "count"))
    except (KeyError, ValueError):
        return 0


def unit(m):
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def procrustes(src_wv, ref_wv, n_shared):
    # rotation R so that unit(src) @ R lines up with unit(ref) on the most frequent shared words
    ref_index = ref_wv.key_to_index
    shared = [w for w in src_wv.index_to_key if w in ref_index][:n_shared]
    a = unit(np.vstack([src_wv.vectors[src_wv.key_to_index[w]] for w in shared]))
    b = unit(np.vstack([ref_wv.vectors[ref_index[w]] for w in shared]))
    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ vt, len(shared)


def centroid(wv, forms, min_count):
    present = [(w, count(wv, w)) for w in forms if w in wv.key_to_index]
    present = [(w, c) for w, c in present if c >= min_count]
    if not present:
        return None, []
    weights = np.array([c for _, c in present], dtype=float)
    vecs = unit(np.vstack([wv.vectors[wv.key_to_index[w]] for w, _ in present]))
    return (vecs * weights[:, None]).sum(0) / weights.sum(), [w for w, _ in present]


def lookalike(anchor, forms, w):
    # spelling variants and words built on the same letters (FastText's character n-grams pull these together)
    w = w.lower()
    if any(w == f or f in w or w in f for f in forms):
        return True
    if w[:3] == anchor[:3] or SequenceMatcher(None, anchor, w).ratio() >= 0.7:
        return True
    if len(anchor) >= 4:
        m = SequenceMatcher(None, anchor, w).find_longest_match(0, len(anchor), 0, len(w))
        return m.size >= 4
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--variants", help="anchor_variant_groups.json (spelling variants per anchor)")
    ap.add_argument("--words", nargs="+", default=["papel", "tao", "siguro", "bayan", "panahon", "kaibigan", "araw"])
    ap.add_argument("--eras", nargs="+", default=["American Colonial Era", "Martial Law Years & Bilingual Policy Era",
                                                  "Digital-Dominant Contemporary Era"],
                    help="eras to show, oldest first (full era names)")
    ap.add_argument("--reference-era", default="Digital-Dominant Contemporary Era")
    ap.add_argument("--topn", type=int, default=6, help="neighbours per era")
    ap.add_argument("--min-count", type=int, default=50, help="minimum occurrences of the anchor in an era")
    ap.add_argument("--neighbour-min-count", type=int, default=10, help="minimum occurrences of a neighbour in an era")
    ap.add_argument("--pool", type=int, default=400, help="nearest words searched per era before filtering")
    ap.add_argument("--align-vocab", type=int, default=5000, help="shared words used for Procrustes")
    ap.add_argument("--method", choices=["tsne", "pca"], default="tsne")
    ap.add_argument("--keep-lookalikes", action="store_true", help="do not drop spelling look-alike neighbours")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="semantic_map_points.csv")
    args = ap.parse_args()

    variants = {}
    if args.variants:
        for group in json.load(open(args.variants, encoding="utf-8")).values():
            variants.update({k: [v.lower() for v in vs] for k, vs in group.items()})

    paths = find_models(args.models_dir)
    need = list(dict.fromkeys(args.eras + [args.reference_era]))
    missing = [e for e in need if e not in paths]
    if missing:
        raise SystemExit(f"no model file found for: {missing}\nfiles seen: {[p.name for p in Path(args.models_dir).glob('*.model')]}")
    models = {e: FastText.load(str(paths[e])).wv for e in need}
    ref = models[args.reference_era]
    rot = {}
    for e in args.eras:
        if e == args.reference_era:
            rot[e] = np.eye(ref.vector_size)
        else:
            rot[e], n = procrustes(models[e], ref, args.align_vocab)
            print(f"aligned {SHORT[e]} to {SHORT[args.reference_era]} on {n} shared words")

    rows = []
    for anchor in args.words:
        forms = variants.get(anchor, [anchor])
        pts, meta = [], []
        for order, e in enumerate(args.eras):
            wv = models[e]
            c, used = centroid(wv, forms, args.min_count)
            if c is None:
                print(f"  {anchor}: not in {SHORT[e]} with >= {args.min_count} occurrences, skipped")
                continue
            pts.append(unit(c) @ rot[e])
            meta.append((anchor, e, order, f"{anchor} ({SHORT[e]})", "target", 1.0, "+".join(used)))
            kept = 0
            for w, sim in wv.similar_by_vector(c, topn=args.pool):
                if w in forms or count(wv, w) < args.neighbour_min_count or not re.search(r"[a-zñ]", w):
                    continue
                if not args.keep_lookalikes and lookalike(anchor, forms, w):
                    continue
                pts.append(unit(wv.vectors[wv.key_to_index[w]]) @ rot[e])
                meta.append((anchor, e, order, w, "neighbour", round(float(sim), 3), ""))
                kept += 1
                if kept == args.topn:
                    break
            if kept < args.topn:
                print(f"  {anchor}: only {kept} neighbours kept in {SHORT[e]}")
        if len([m for m in meta if m[4] == "target"]) < 2:
            print(f"  {anchor}: fewer than two eras available, left out")
            continue
        x = np.vstack(pts)
        if args.method == "tsne":
            from sklearn.manifold import TSNE
            xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=args.seed,
                      perplexity=max(2, min(10, (len(x) - 1) // 3))).fit_transform(x)
        else:
            xc = x - x.mean(0)
            u, s, _ = np.linalg.svd(xc, full_matrices=False)
            xy = u[:, :2] * s[:2]
        for (a, e, order, label, kind, sim, used), (px, py) in zip(meta, xy):
            rows.append([a, e, order, label, kind, sim, used, round(float(px), 4), round(float(py), 4),
                         args.method, "kept" if args.keep_lookalikes else "removed"])
        print(f"  {anchor}: {len(x)} points")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["anchor", "era", "era_order", "label", "kind", "similarity", "forms", "x", "y",
                    "projection", "lookalikes"])
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
