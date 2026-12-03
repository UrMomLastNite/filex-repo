"""Compute pairwise semantic drift for two groups of Filipino anchor words.

Groups
------
1. same: anchors classified by the researcher as showing the same meaning
   in the historical-dictionary comparison.
2. changed: anchors classified by the researcher as showing semantic change
   in the historical-dictionary comparison.

For each canonical anchor, spelling variants are grouped and their available
FastText vectors are averaged into an era-specific centroid. Every pair of eras
is compared (not only consecutive eras). Embedding spaces are aligned pairwise
with Orthogonal Procrustes using shared vocabulary before cosine similarity is
calculated when enough shared words are available.

Outputs
-------
anchor_variant_groups.json
semantic_drift_all_anchors.csv
semantic_drift_same_anchors.csv
semantic_drift_changed_anchors.csv
semantic_drift_group_summary.csv
anchor_neighbor_topk_by_era.csv
anchor_era_counts.csv      (per-variant corpus frequency in every era)
era_quality_check.csv      (flags eras whose neighbours look undertrained)

Minimum-count rule: an anchor is scored for an era pair only if its pooled
frequency (sum over all spelling variants) is >= --anchor-min-count in BOTH eras.
Variant vectors are combined with a frequency-weighted mean so that a very rare
spelling cannot drag the centroid. Frequencies come from counts_<era>.tsv
(written by train_fasttext_per_era_v3.py) or, failing that, the .model file.

Important: "same" and "changed" are supplied research classifications. The
script calculates distributional drift; it does not infer or validate the
historical semantic classification itself.

py -3.12 compute_semantic_drift_anchor_groups_v2.py --models-dir fasttext_models_era_v3 --out-dir semantic_drift_outputs_v2.1
"""
from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from gensim.models import FastText
from gensim.models.keyedvectors import KeyedVectors

# Edit these lists if the thesis's final anchor-word classification changes.
ANCHOR_GROUPS: Dict[str, Dict[str, List[str]]] = {
    "same": {
        "anak": ["anak", "anac"],
        "buhay": ["buhay", "buhai"],
        "araw": ["araw", "arao"],
        "tubig": ["tubig"],
        "langit": ["langit"],
        "gabi": ["gabi"],
        "gutom": ["gutom"],
        "katawan": ["katawan", "catauan"],
        "ilog": ["ilog"],
        "taon": ["taon", "tauon"],
    },
    "changed": {
        "tao": ["tao", "tauo"],
        "babae": ["babae", "babai", "babaye"],
        "panahon": ["panahon"],
        "bayan": ["bayan", "baian"],
        "kaibigan": ["kaibigan", "caibigan"],
        "kerida": ["kerida", "querida"],
        "bahay": ["bahay", "bahai"],
        "patong": ["patong"],
        "papel": ["papel"],
        "libre": ["libre"],
        "siguro": ["siguro", "seguro"],
    },
}

# Era-v2 order. The tokens here are the safe filename stems expected in files
# such as fasttext_Era_of_Reform_and_Revolution.model and
# vectors_Era_of_Reform_and_Revolution.txt. Output CSVs use the readable labels.
ERA_V2: List[Tuple[str, str]] = [
    ("Era_of_Reform_and_Revolution", "Era of Reform and Revolution"),
    ("American_Colonial_Era", "American Colonial Era"),
    ("Commonwealth", "Commonwealth"),
    ("Japanese_Occupation", "Japanese Occupation"),
    ("Postwar___National_Language_Development_Era", "Postwar & National Language Development Era"),
    ("Martial_Law_Years___Bilingual_Policy_Era", "Martial Law Years & Bilingual Policy Era"),
    ("Democratic_Restoration___Constitutional_Filipino_Era", "Democratic Restoration & Constitutional Filipino Era"),
    ("Rise_of_Digital_Communication_Era", "Rise of Digital Communication Era"),
    ("Digital-Dominant_Contemporary_Era", "Digital-Dominant Contemporary Era"),
]
PREFERRED_ERA_ORDER = [token for token, _label in ERA_V2]
ERA_DISPLAY_LABEL = {token: label for token, label in ERA_V2}


def safe_era_from_model_filename(path: Path) -> str:
    match = re.match(r"fasttext_(.+)\.model$", path.name)
    return match.group(1) if match else path.stem


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def load_counts(models_dir: Path, era: str, kv: KeyedVectors) -> Dict[str, int]:
    """Word -> corpus frequency for one era.

    Preference: counts_<era>.tsv (cheap). Fallback: the saved FastText model.
    """
    tsv = models_dir / f"counts_{era}.tsv"
    if tsv.is_file():
        table = pd.read_csv(
            tsv, sep="\t", keep_default_na=False, quoting=3, dtype={"word": str}
        )
        return {str(w): int(c) for w, c in zip(table["word"], table["count"])}
    model_path = models_dir / f"fasttext_{era}.model"
    if model_path.is_file():
        wv = FastText.load(str(model_path)).wv
        return {w: int(wv.get_vecattr(w, "count")) for w in wv.index_to_key}
    raise FileNotFoundError(
        f"No frequency source for era {era!r}: need {tsv.name} or {model_path.name}. "
        "Re-run training with train_fasttext_per_era_v3.py."
    )


def centroid_from_members(
    kv, members: Sequence[str], counts: Dict[str, int], weighted: bool = True,
) -> Tuple[Optional[np.ndarray], List[str], int]:
    """Centroid of the spelling variants present in kv.

    Returns (centroid, present_variants, pooled_count). Weighted by corpus
    frequency by default so a rare variant has little influence.
    """
    present = [word for word in members if word in kv]
    if not present:
        return None, [], 0
    freq = np.array([max(counts.get(word, 0), 1) for word in present], dtype=float)
    vecs = np.vstack([kv[word] for word in present])
    centroid = np.average(vecs, axis=0, weights=freq if weighted else None)
    return centroid, present, int(sum(counts.get(word, 0) for word in present))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="fasttext_models")
    parser.add_argument("--out-dir", default="semantic_drift_outputs_new_anchors")
    parser.add_argument("--model-glob", default="fasttext_*.model")
    parser.add_argument(
        "--era-order", default=None,
        help="Optional comma-separated safe era tokens, e.g. Spanish_Era,Printing_Era",
    )
    parser.add_argument("--neighbor-topk", type=int, default=5)
    parser.add_argument(
        "--anchor-min-count", type=int, default=50,
        help="Minimum pooled frequency (all variants) an anchor needs in an era "
             "to be scored. Check anchor_era_counts.csv to tune it.",
    )
    parser.add_argument(
        "--unweighted-centroid", action="store_true",
        help="Average variant vectors equally (old behaviour) instead of by frequency.",
    )
    parser.add_argument(
        "--neighbor-health-threshold", type=float, default=0.95,
        help="Flag an era as likely undertrained when its mean top-k neighbour "
             "similarity exceeds this value.",
    )
    parser.add_argument("--alignment-shared-topn", type=int, default=5000)
    parser.add_argument("--alignment-procrustes-min-shared", type=int, default=200)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Flatten the group dictionary while retaining each anchor's classification.
    variant_dict: Dict[str, List[str]] = {}
    anchor_to_group: Dict[str, str] = {}
    variant_to_canonical: Dict[str, str] = {}
    for group_name, anchors in ANCHOR_GROUPS.items():
        for canonical, variants in anchors.items():
            if canonical in variant_dict:
                raise ValueError(f"Canonical anchor appears more than once: {canonical}")
            if not variants:
                raise ValueError(f"Anchor {canonical!r} has no spelling variants")
            variant_dict[canonical] = list(dict.fromkeys(variants))
            anchor_to_group[canonical] = group_name
            for variant in variants:
                previous = variant_to_canonical.get(variant)
                if previous is not None and previous != canonical:
                    raise ValueError(
                        f"Variant {variant!r} is assigned to both {previous!r} and {canonical!r}"
                    )
                variant_to_canonical[variant] = canonical

    (out_dir / "anchor_variant_groups.json").write_text(
        json.dumps(ANCHOR_GROUPS, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model_paths = sorted(models_dir.glob(args.model_glob))
    if not model_paths:
        raise FileNotFoundError(f"No model files matching {args.model_glob!r} in {models_dir}")
    available_eras = {safe_era_from_model_filename(path) for path in model_paths}
    if args.era_order:
        requested_order = [part.strip() for part in args.era_order.split(",") if part.strip()]
        ordered_eras = [era for era in requested_order if era in available_eras]
        ordered_eras.extend(sorted(available_eras - set(ordered_eras)))
    else:
        ordered_eras = [era for era in PREFERRED_ERA_ORDER if era in available_eras]
        ordered_eras.extend(sorted(available_eras - set(ordered_eras)))

    # Require exported vectors for every era because all calculations use them.
    # Keep the filename token for locating files, but use the era-v2 label in outputs.
    vectors_by_era: Dict[str, Path] = {
        era: models_dir / f"vectors_{era}.txt" for era in ordered_eras
    }
    missing_vectors = [str(path) for path in vectors_by_era.values() if not path.is_file()]
    if missing_vectors:
        raise FileNotFoundError(
            "Missing exported vector file(s):\n  " + "\n  ".join(missing_vectors)
            + "\nRe-run the FastText training/export step with --export-vectors."
        )

    # Load each era's exported vectors once; compute anchor centroids per era.
    min_count = max(0, int(args.anchor_min_count))
    vectors: Dict[str, KeyedVectors] = {}
    centroids: Dict[str, Dict[str, np.ndarray]] = {era: {} for era in ordered_eras}
    present_members: Dict[str, Dict[str, List[str]]] = {era: {} for era in ordered_eras}
    pooled_count: Dict[str, Dict[str, int]] = {era: {} for era in ordered_eras}
    skip_reason: Dict[str, Dict[str, str]] = {era: {} for era in ordered_eras}
    count_rows: List[Dict[str, object]] = []
    for era in ordered_eras:
        print(f"Loading vectors for {era}: {vectors_by_era[era].name}")
        kv = KeyedVectors.load_word2vec_format(str(vectors_by_era[era]), binary=False)
        vectors[era] = kv
        counts = load_counts(models_dir, era, kv)
        for canonical, members in variant_dict.items():
            for variant in members:
                count_rows.append({
                    "AnchorGroup": anchor_to_group[canonical],
                    "Era": ERA_DISPLAY_LABEL.get(era, era.replace("_", " ")),
                    "CanonicalAnchor": canonical,
                    "Variant": variant,
                    "InVocab": variant in kv,
                    "Count": counts.get(variant, 0),
                })
            centroid, present, total = centroid_from_members(
                kv, members, counts, weighted=not args.unweighted_centroid
            )
            pooled_count[era][canonical] = total
            if centroid is None:
                skip_reason[era][canonical] = "not_in_vocab"
            elif total < min_count:
                skip_reason[era][canonical] = f"below_min_count({total}<{min_count})"
            else:
                centroids[era][canonical] = centroid
                present_members[era][canonical] = present

    counts_path = out_dir / "anchor_era_counts.csv"
    pd.DataFrame(count_rows).to_csv(counts_path, index=False)
    print(f"Wrote: {counts_path}")
    print(f"Anchor minimum pooled count per era: {min_count}")
    for era in ordered_eras:
        dropped = sorted(skip_reason[era])
        if dropped:
            print(f"  {ERA_DISPLAY_LABEL.get(era, era)}: not scored -> "
                  + ", ".join(f"{a} [{skip_reason[era][a]}]" for a in dropped))

    def canonicalize_word(word: str) -> str:
        return variant_to_canonical.get(word, word)

    all_rows: List[Dict[str, object]] = []
    # combinations intentionally retains ALL unordered era pairs, not only adjacent eras.
    for era_prev, era_cur in combinations(ordered_eras, 2):
        kv_prev, kv_cur = vectors[era_prev], vectors[era_cur]

        prev_lookup: Dict[str, str] = {}
        for word in kv_prev.key_to_index.keys():
            prev_lookup.setdefault(canonicalize_word(word), word)
        cur_lookup: Dict[str, str] = {}
        for word in kv_cur.key_to_index.keys():
            cur_lookup.setdefault(canonicalize_word(word), word)
        # Build rank maps from each model's frequency-ordered vocabulary.
        # Use frequent shared non-anchor words for alignment, and exclude all
        # study anchors so the alignment does not directly optimize the words
        # whose drift we are measuring.
        prev_rank = {word: rank for rank, word in enumerate(kv_prev.index_to_key)}
        cur_rank = {word: rank for rank, word in enumerate(kv_cur.index_to_key)}
        study_anchor_forms = set(variant_to_canonical)
        shared = [
            word for word in (set(prev_lookup) & set(cur_lookup))
            if word not in study_anchor_forms and word not in variant_dict
        ]
        shared.sort(
            key=lambda word: (
                max(prev_rank[prev_lookup[word]], cur_rank[cur_lookup[word]]),
                prev_rank[prev_lookup[word]] + cur_rank[cur_lookup[word]],
            )
        )
        shared = shared[: max(0, int(args.alignment_shared_topn))]

        rotation: Optional[np.ndarray] = None
        min_shared = max(1, int(args.alignment_procrustes_min_shared))
        if len(shared) >= min_shared:
            base = np.vstack([kv_prev[prev_lookup[word]] for word in shared])
            target = np.vstack([kv_cur[cur_lookup[word]] for word in shared])
            # For row-vector embeddings, R maps previous-era vectors toward
            # current-era vectors: base @ R ~= target.
            u, _, vt = np.linalg.svd(base.T @ target, full_matrices=False)
            rotation = u @ vt

        for canonical, members in variant_dict.items():
            v_prev = centroids[era_prev].get(canonical)
            v_cur = centroids[era_cur].get(canonical)
            missing = []
            if v_prev is None:
                missing.append(era_prev)
            if v_cur is None:
                missing.append(era_cur)
            if missing:
                cosine = drift = None
            else:
                # rotation maps the previous space to the current space;
                # transpose it to map the current centroid back to previous.
                aligned_cur = v_cur @ rotation.T if rotation is not None else v_cur
                cosine = cosine_similarity(v_prev, aligned_cur)
                drift = 1.0 - cosine

            status = "scored" if not missing else "excluded"
            reasons = "; ".join(
                f"{era}: {skip_reason[era][canonical]}" for era in missing
                if canonical in skip_reason[era]
            )
            all_rows.append({
                "AnchorGroup": anchor_to_group[canonical],
                "EraPrev": ERA_DISPLAY_LABEL.get(era_prev, era_prev.replace("_", " ")),
                "EraCur": ERA_DISPLAY_LABEL.get(era_cur, era_cur.replace("_", " ")),
                "CanonicalAnchor": canonical,
                "MembersPrevInVocab": ";".join(present_members[era_prev].get(canonical, [])),
                "MembersCurInVocab": ";".join(present_members[era_cur].get(canonical, [])),
                "CosineSimilarity": cosine,
                "SemanticDrift": drift,
                "AlignmentMethod": "orthogonal_procrustes" if rotation is not None else "raw_cosine_fallback",
                "SharedAlignmentVocabulary": len(shared),
                "MissingCentroidsEras": ",".join(missing),
                "CountPrev": pooled_count[era_prev].get(canonical, 0),
                "CountCur": pooled_count[era_cur].get(canonical, 0),
                "ScoreStatus": status,
                "ExclusionReason": reasons,
            })

    df = pd.DataFrame(all_rows)
    all_path = out_dir / "semantic_drift_all_anchors.csv"
    df.to_csv(all_path, index=False)
    print(f"Wrote: {all_path}")

    for group_name in ANCHOR_GROUPS:
        group_df = df[df["AnchorGroup"] == group_name].copy()
        group_path = out_dir / f"semantic_drift_{group_name}_anchors.csv"
        group_df.to_csv(group_path, index=False)
        print(f"Wrote: {group_path}")

    # Aggregate across anchors within each group for each era pair.
    valid = df[df["SemanticDrift"].notna()]
    summary = (
        valid.groupby(["AnchorGroup", "EraPrev", "EraCur"], sort=False)
        .agg(
            AnchorCount=("CanonicalAnchor", "nunique"),
            MeanSemanticDrift=("SemanticDrift", "mean"),
            MedianSemanticDrift=("SemanticDrift", "median"),
            MeanCosineSimilarity=("CosineSimilarity", "mean"),
            MedianCosineSimilarity=("CosineSimilarity", "median"),
        )
        .reset_index()
    )
    summary_path = out_dir / "semantic_drift_group_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote: {summary_path}")

    # Nearest neighbors for each anchor centroid in each era.
    neighbor_rows: List[Dict[str, object]] = []
    neighbor_topk = max(0, int(args.neighbor_topk))
    for era in ordered_eras:
        kv = vectors[era]
        for canonical, members in variant_dict.items():
            centroid = centroids[era].get(canonical)
            if centroid is None or neighbor_topk == 0:
                continue
            banned = set(members) | {canonical}
            raw_topn = min(len(kv.key_to_index), max(neighbor_topk * 10, neighbor_topk + len(banned)))
            kept = 0
            for word, similarity in kv.similar_by_vector(centroid, topn=raw_topn):
                if word in banned:
                    continue
                if kept >= neighbor_topk:
                    break
                kept += 1
                neighbor_rows.append({
                    "AnchorGroup": anchor_to_group[canonical],
                    "Era": ERA_DISPLAY_LABEL.get(era, era.replace("_", " ")),
                    "CanonicalAnchor": canonical,
                    "NeighborWord": word,
                    "Similarity": float(similarity),
                })

    neighbors_path = out_dir / "anchor_neighbor_topk_by_era.csv"
    pd.DataFrame(neighbor_rows).to_csv(neighbors_path, index=False)
    print(f"Wrote: {neighbors_path}")

    # Training-health check: undertrained FastText models return near-identical
    # (>0.95) cosines dominated by shared character n-grams / look-alike spellings.
    quality_rows = []
    if neighbor_rows:
        nb = pd.DataFrame(neighbor_rows)
        for era in ordered_eras:
            label = ERA_DISPLAY_LABEL.get(era, era.replace("_", " "))
            sims = nb.loc[nb["Era"] == label, "Similarity"]
            if sims.empty:
                continue
            mean_sim = float(sims.mean())
            quality_rows.append({
                "Era": label,
                "VocabSize": len(vectors[era].key_to_index),
                "MeanTopKNeighborSimilarity": mean_sim,
                "LikelyUndertrained": mean_sim > args.neighbor_health_threshold,
            })
        quality_path = out_dir / "era_quality_check.csv"
        pd.DataFrame(quality_rows).to_csv(quality_path, index=False)
        print(f"Wrote: {quality_path}")
        for row in quality_rows:
            if row["LikelyUndertrained"]:
                print(f"[WARNING] {row['Era']}: mean top-k neighbour similarity "
                      f"{row['MeanTopKNeighborSimilarity']:.3f} > "
                      f"{args.neighbor_health_threshold}; retrain before interpreting drift.")

    print("\nEra-v2 labels used:")
    for era in ordered_eras:
        print(f"  {ERA_DISPLAY_LABEL.get(era, era.replace('_', ' '))} [{era}]")
    print(f"\nEras compared: {len(ordered_eras)}")
    print(f"All unordered era pairs: {len(list(combinations(ordered_eras, 2)))}")
    print(f"Same anchors: {len(ANCHOR_GROUPS['same'])}; changed anchors: {len(ANCHOR_GROUPS['changed'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
