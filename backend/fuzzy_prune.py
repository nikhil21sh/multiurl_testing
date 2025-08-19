# fuzzy_prune.py
from __future__ import annotations
import os
import re
from typing import Callable, List
import pandas as pd

# Try to use RapidFuzz (fast & robust). Fall back to difflib if unavailable.
try:
    from rapidfuzz import fuzz  # type: ignore

    def _score(a: str, b: str) -> int:
        # Use weighted ratio for better accuracy
        ratio = fuzz.WRatio(a, b)  # Considers both partial matches and word order
        token_ratio = fuzz.token_sort_ratio(a, b)  # Less permissive than token_set
        return int((ratio + token_ratio) / 2)  # Average of both methods
except Exception:
    from difflib import SequenceMatcher

    def _score(a: str, b: str) -> int:
        # Stricter matching for the fallback case
        return int(round(SequenceMatcher(None, a.lower(), b.lower()).ratio() * 100))


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def prune_similar_keywords(
    df: pd.DataFrame,
    *,
    keyword_col: str = "Keyword",
    score_col: str = "topsis_score",
    rank_col: str = "topsis_rank",
    threshold: int | None = None,
    scorer: Callable[[str, str], int] = _score,
) -> pd.DataFrame:
    """
    Remove near-duplicate keywords using a fuzzy score.
    Policy: keep the entry with the highest `topsis_score`.
    After pruning, recompute `topsis_rank` (1..N) by descending `topsis_score`.

    Args:
        df: DataFrame that already has `topsis_score` and `topsis_rank`.
        keyword_col: column with keyword text.
        score_col: column with TOPSIS score (float; higher is better).
        rank_col: column to (re)write with ranks 1..N.
        threshold: fuzzy similarity threshold (0-100). Defaults to env FUZZY_PRUNE_THRESHOLD or 90.
        scorer: function(a, b) -> 0..100

    Returns:
        Pruned, re-ranked DataFrame (copy).
    """
    if df is None or df.empty:
        return df.copy() if df is not None else df

    thr = int(os.getenv("FUZZY_PRUNE_THRESHOLD", "90")) if threshold is None else int(threshold)  # Stricter default threshold

    # Work on a copy to avoid mutating caller
    work = df.copy()

    # Sort *descending* so we see the best candidate for each cluster first.
    work = work.sort_values(by=score_col, ascending=False, kind="mergesort")

    kept_idxs: List[int] = []
    kept_norms: List[str] = []

    # Convert series index to list of integers first
    index_map = {idx: i for i, idx in enumerate(work.index)}
    
    kw_series = work[keyword_col].astype(str)
    for idx, kw in kw_series.items():
        kwn = _norm(kw)
        # Compare with already-kept representatives; if similar, drop this one
        duplicate = False
        for seen_idx, seen in zip(kept_idxs, kept_norms):
            similarity_score = scorer(kwn, seen)
            if similarity_score >= thr:
                print(f"Found similar keywords: '{kw}' and '{work.iloc[seen_idx][keyword_col]}' with similarity score {similarity_score}")
                duplicate = True
                break
        if not duplicate:
            kept_idxs.append(index_map[idx])
            kept_norms.append(kwn)

    pruned = work.iloc[kept_idxs].copy()

    # Recompute ranks by score (desc)
    pruned[rank_col] = pruned[score_col].rank(ascending=False, method="min").astype(int)
    pruned = pruned.sort_values(by=[rank_col, score_col], ascending=[True, False]).reset_index(drop=True)

    return pruned
