#!/usr/bin/env python3
"""
Multi-LP pipeline:
- One CSV per landing URL
- A keyword can appear in multiple landing CSVs if LP cosine >= LP_ASSIGN_THRESH
- For a given keyword across CSVs, these are IDENTICAL:
  Keyword, search_volume, high_bid, low_bid, cpc,
  landing_page_relevancy (global max across LPs),
  overall_site_relevance (brand),
  ctr_score, reasoning_ctr (raw)
- These are PER-LP and thus vary: cvr_score, reasoning_cvr (raw), topsis_score, topsis_rank
"""

import json
import time
from typing import List, Optional, Tuple, Any, Generator, Dict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from config import (
    MAX_BRAND_PAGES, CRAWL_DELAY, ENC_BATCH, Q_BLOCK, D_BLOCK,
    LP_SNIPPET_MAX, BRAND_SNIP_MAX, OPENAI_API_KEY, ANTHROPIC_API_KEY,
    MAX_WORKERS, LP_ASSIGN_THRESH
)
from web_utils import ensure_url, load_html, clean_visible_text, crawl_domain
from embed_utils import build_corpus_chunks, embed_chunks, blockwise_max_cosine_with_index
from prompts import build_ctr_prompt, build_cvr_prompt
from llm import (
    call_openai_text, call_claude_text,
    parse_numeric_score, extract_reasoning_only
)

# --- small local helper for file names
import re, hashlib
from urllib.parse import urlparse

def _slugify_url(u: str) -> str:
    p = urlparse(u)
    base = f"{(p.hostname or 'site').replace('.', '-')}{(p.path or '/').replace('/', '-')}"
    base = re.sub(r"[^a-zA-Z0-9\\-]+", "-", base).strip("-")
    if not base:
        base = hashlib.sha1(u.encode()).hexdigest()[:12]
    return base[:120]


def run_pipeline_model(
    df: pd.DataFrame,
    brand_url: str,
    landing_urls: List[str],
) -> Generator[str, Any, Dict[str, pd.DataFrame]]:
    """
    Args:
        df: DataFrame with columns: Keyword, search_volume, high_bid, low_bid
        brand_url: Brand website root
        landing_urls: list of landing page URLs

    Yields:
        JSON progress messages (SSE friendly)

    Returns:
        dict: {landing_url: enriched_df_for_that_lp}
              (CSV also written to disk: keywords_<slug(lp)>.csv)
    """
    # ---------- basic checks ----------
    yield json.dumps({'stage': '1/7: Preparing inputs...', 'percent': 0})
    required = ["Keyword","search_volume","high_bid","low_bid"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Input CSV missing required column: {c}")

    brand_url = ensure_url(brand_url)
    if not brand_url:
        raise ValueError("brand_url is required and cannot be empty.")

    landing_urls = [ensure_url(u) for u in (landing_urls or []) if ensure_url(u)]
    if not landing_urls:
        raise ValueError("landing_urls must be a non-empty list of valid URLs.")

    # ---------- load encoder once ----------
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    st_model.max_seq_length = 256
    yield json.dumps({'stage': '1/7: Encoder loaded', 'percent': 6})

    # ---------- encode keywords once ----------
    kw_list = df["Keyword"].astype(str).tolist()
    queries_emb = st_model.encode(
        kw_list, batch_size=ENC_BATCH,
        convert_to_tensor=True, normalize_embeddings=True
    )
    Nq = len(kw_list)
    yield json.dumps({'stage': '1/7: Keywords embedded', 'percent': 10})

    # ---------- brand crawl/embed once ----------
    yield json.dumps({'stage': '2/7: Crawling brand site…', 'percent': 15})
    brand_pages = crawl_domain(brand_url, MAX_BRAND_PAGES, CRAWL_DELAY)
    brand_chunks = build_corpus_chunks(brand_pages)
    yield json.dumps({'stage': '2/7: Embedding brand site…', 'percent': 22})
    brand_embs = embed_chunks(st_model, brand_chunks) if brand_chunks else None

    # brand relevance + best brand snippet per keyword
    if brand_embs is not None and len(brand_chunks) > 0:
        br_max_t, br_idx_t = blockwise_max_cosine_with_index(queries_emb, brand_embs, Q_BLOCK, D_BLOCK)
        brand_rel = np.clip(br_max_t.detach().cpu().numpy(), 0.0, 1.0)
        br_idx = br_idx_t.detach().cpu().numpy()
        brand_best_snips = [
            (brand_chunks[i][:BRAND_SNIP_MAX] if 0 <= i < len(brand_chunks) else "")
            for i in br_idx
        ]
    else:
        brand_rel = np.full((Nq,), np.nan, dtype=float)
        brand_best_snips = ["" for _ in range(Nq)]

    yield json.dumps({'stage': '2/7: Brand site processed', 'percent': 28})

    # ---------- fetch/embed ALL landing pages ----------
    lp_chunks_list: List[List[str]] = []
    lp_embs_list:   List[Optional[Any]] = []
    valid_lp_urls:  List[str] = []
    for u in landing_urls:
        try:
            html = load_html(u)
            if not html:
                continue
            txt = clean_visible_text(html)
            ch  = build_corpus_chunks([txt])
            em  = embed_chunks(st_model, ch) if ch else None
            if ch and em is not None:
                valid_lp_urls.append(u)
                lp_chunks_list.append(ch)
                lp_embs_list.append(em)
        except Exception:
            continue

    if not valid_lp_urls:
        raise RuntimeError("None of the landing URLs returned usable HTML.")

    L = len(valid_lp_urls)
    yield json.dumps({'stage': f'3/7: Embedded {L} landing pages', 'percent': 35})

    # ---------- per-LP max relevance for ALL keywords ----------
    lp_max_list: List[np.ndarray] = []
    lp_idx_list: List[np.ndarray] = []
    for j in range(L):
        em = lp_embs_list[j]
        if em is None or em.numel() == 0:
            lp_max_list.append(np.full((Nq,), np.nan, dtype=float))
            lp_idx_list.append(np.full((Nq,), -1, dtype=int))
            continue
        mx_t, idx_t = blockwise_max_cosine_with_index(queries_emb, em, Q_BLOCK, D_BLOCK)
        lp_max_list.append(np.clip(mx_t.detach().cpu().numpy(), 0.0, 1.0))
        lp_idx_list.append(idx_t.detach().cpu().numpy())

    # global keyword-level LP relevancy (identical across CSVs): max across all LPs
    global_lp_rel = np.nanmax(np.stack(lp_max_list, axis=1), axis=1)  # shape [Nq]
    global_lp_rel = np.round(global_lp_rel.astype(float), 2)

    # ---------- CTR once per keyword (raw reasoning) ----------
    total_keywords = Nq
    ctr_scores: List[Optional[int]] = [None] * Nq
    ctr_reason_raw: List[str] = [""] * Nq

    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        yield json.dumps({'stage': '4/7: CTR scoring skipped (no API keys)', 'percent': 55})
        ctr_scores = [0] * Nq
        ctr_reason_raw = ["No model response"] * Nq
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        def _ctr_one(i: int) -> Tuple[int, Optional[int], str]:
            row = df.iloc[i]
            kw = str(row["Keyword"])
            sv = float(row["search_volume"]) if pd.notnull(row["search_volume"]) else 0.0
            hb = float(row["high_bid"]) if pd.notnull(row["high_bid"]) else 0.0
            lb = float(row["low_bid"]) if pd.notnull(row["low_bid"]) else 0.0
            prompt = build_ctr_prompt(kw, sv, hb, lb)
            gpt = call_openai_text(prompt)
            cla = call_claude_text(prompt)
            # numeric
            ctr_vals = [parse_numeric_score(x, "ctr") for x in (gpt, cla)]
            ctr_vals = [v for v in ctr_vals if isinstance(v, int)]
            score = int(round(sum(ctr_vals)/len(ctr_vals))) if ctr_vals else None
            # raw reasoning column: pick first available raw full text
            raw = (gpt or cla or "No model response")
            raw = extract_reasoning_only(raw)    
            return i, score, raw

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(_ctr_one, i) for i in range(Nq)]
            done = 0
            for f in as_completed(futs):
                i, score, raw = f.result()
                ctr_scores[i] = 0 if score is None else score
                ctr_reason_raw[i] = raw
                done += 1
                pct = 35 + int((done / max(1, Nq)) * 20)  # 35→55
                yield json.dumps({'stage': f'4/7: CTR scoring… ({done}/{Nq})', 'percent': pct})

    # ---------- build common (keyword-level) columns ----------
    # round brand rel; bids; ctr ints
    brand_rel_2 = np.round(brand_rel.astype(float), 2)
    df_common = pd.DataFrame({
        "Keyword": df["Keyword"].astype(str).values,
        "search_volume": pd.to_numeric(df["search_volume"], errors="coerce").fillna(0).values,
        "high_bid": pd.to_numeric(df["high_bid"], errors="coerce").fillna(0).round(2).values,
        "low_bid": pd.to_numeric(df["low_bid"], errors="coerce").fillna(0).round(2).values,
        "cpc": pd.to_numeric(df["high_bid"], errors="coerce").fillna(0).round(2).values,
        "landing_page_relevancy": global_lp_rel,
        "overall_site_relevance": brand_rel_2,
        "ctr_score": np.asarray(ctr_scores, dtype=int),
        "reasoning_ctr": np.asarray(ctr_reason_raw, dtype=object),
    })

    # ---------- CVR & per-LP files ----------
    outputs: Dict[str, pd.DataFrame] = {}
    for j, lp_url in enumerate(valid_lp_urls):
        # take keywords where this LP's cosine >= threshold
        lp_rels = lp_max_list[j]  # [Nq]
        lp_idxs = lp_idx_list[j]  # [Nq] argmax chunk indices
        assign_mask = np.isfinite(lp_rels) & (lp_rels >= float(LP_ASSIGN_THRESH))
        idxs = np.where(assign_mask)[0].tolist()

        if not idxs:
            # still emit an empty CSV with headers for traceability
            empty = df_common.head(0).assign(
                cvr_score=[], reasoning_cvr=[], topsis_score=[], topsis_rank=[]
            )
            fname = f"keywords_{_slugify_url(lp_url)}.csv"
            empty.to_csv(fname, index=False, encoding="utf-8-sig")
            yield json.dumps({'stage': f'5/7: Wrote empty {fname}', 'percent': 70})
            outputs[lp_url] = empty
            continue

        # build per-(kw,lp) CVR by using this LP's best snippet & cosine
        lp_chunks = lp_chunks_list[j]
        # gather per-keyword data slices
        sub_common = df_common.iloc[idxs].copy().reset_index(drop=True)
        perlp_rel = np.round(lp_rels[idxs].astype(float), 2)  # used in prompt, not exported
        perlp_best_idx = np.asarray(lp_idxs)[idxs]
        perlp_landing_snips = [
            (lp_chunks[k][:LP_SNIPPET_MAX] if 0 <= int(k) < len(lp_chunks) else "")
            for k in perlp_best_idx
        ]
        perlp_brand_snips = [brand_best_snips[i] for i in idxs]

        # CVR scoring (raw reasoning) for this LP
        M = len(idxs)
        cvr_scores: List[int] = [0] * M
        cvr_reason_raw: List[str] = [""] * M

        if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
            yield json.dumps({'stage': f'5/7: CVR scoring skipped for LP {j+1}/{L} (no API keys)', 'percent': 75})
            cvr_scores = [0] * M
            cvr_reason_raw = ["No model response"] * M
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            def _cvr_one(local_i: int) -> Tuple[int, int, str]:
                global_i = idxs[local_i]
                row = df.iloc[global_i]
                kw = str(row["Keyword"])
                sv = float(row["search_volume"]) if pd.notnull(row["search_volume"]) else 0.0
                hb = float(row["high_bid"]) if pd.notnull(row["high_bid"]) else 0.0
                lb = float(row["low_bid"]) if pd.notnull(row["low_bid"]) else 0.0
                lp_rel_val = float(perlp_rel[local_i]) if np.isfinite(perlp_rel[local_i]) else 0.0
                site_rel_val = float(brand_rel_2[global_i]) if np.isfinite(brand_rel_2[global_i]) else 0.0
                lp_snip = perlp_landing_snips[local_i]
                br_snip = perlp_brand_snips[local_i]

                prompt = build_cvr_prompt(kw, sv, hb, lb, lp_snip, br_snip, lp_rel_val, site_rel_val)
                gpt = call_openai_text(prompt)
                cla = call_claude_text(prompt)
                # score
                vals = [parse_numeric_score(x, "cvr") for x in (gpt, cla)]
                vals = [v for v in vals if isinstance(v, int)]
                score = int(round(sum(vals)/len(vals))) if vals else 0
                # raw reasoning text
                raw = (gpt or cla or "No model response")
                raw = extract_reasoning_only(raw)    
                return local_i, score, raw

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = [ex.submit(_cvr_one, li) for li in range(M)]
                done = 0
                for f in as_completed(futs):
                    li, score, raw = f.result()
                    cvr_scores[li] = score
                    cvr_reason_raw[li] = raw
                    done += 1
                    pct = 55 + int((done / max(1, M)) * 15)  # 55→70
                    yield json.dumps({'stage': f'5/7: CVR scoring for LP {j+1}/{L}… ({done}/{M})', 'percent': pct})

        # assemble per-LP dataframe
        df_sub = sub_common.copy()
        df_sub["cvr_score"] = np.asarray(cvr_scores, dtype=int)
        df_sub["reasoning_cvr"] = np.asarray(cvr_reason_raw, dtype=object)

        # ---------- TOPSIS per-LP ----------
        topsis_cols = [
            "search_volume","high_bid","landing_page_relevancy",
            "overall_site_relevance","ctr_score","cvr_score"
        ]
        for col in topsis_cols:
            df_sub[col] = pd.to_numeric(df_sub[col], errors="coerce")
        benefit = ["search_volume","landing_page_relevancy","overall_site_relevance","ctr_score","cvr_score"]
        cost = ["high_bid"]
        X = df_sub[benefit + cost].copy()
        X = X.fillna(X.median(numeric_only=True))
        denom = np.sqrt((X**2).sum(axis=0))
        denom[denom == 0] = 1.0
        Xn = X / denom
        best = {c: Xn[c].max() for c in benefit}; best.update({c: Xn[c].min() for c in cost})
        worst = {c: Xn[c].min() for c in benefit}; worst.update({c: Xn[c].max() for c in cost})
        d_plus  = np.sqrt(((Xn - pd.Series(best))  ** 2).sum(axis=1))
        d_minus = np.sqrt(((Xn - pd.Series(worst)) ** 2).sum(axis=1))
        score = d_minus / (d_plus + d_minus + 1e-12)
        df_sub["topsis_score"] = score.round(4)
        df_sub["topsis_rank"]  = score.rank(ascending=False, method="min").astype(int)

        # order & write
        out_cols = [
            "Keyword","search_volume","high_bid","low_bid","cpc",
            "landing_page_relevancy","overall_site_relevance",
            "ctr_score","reasoning_ctr",
            "cvr_score","reasoning_cvr",
            "topsis_score","topsis_rank"
        ]
        df_out = df_sub[out_cols].sort_values(by="topsis_score", ascending=False).reset_index(drop=True)

        fname = f"keywords_{_slugify_url(lp_url)}.csv"
        df_out.to_csv(fname, index=False, encoding="utf-8-sig")
        outputs[lp_url] = df_out
        yield json.dumps({'stage': f'6/7: Wrote {fname} ({len(df_out)} rows)', 'percent': 90})

    yield json.dumps({'stage': '7/7: Completed for all landing pages', 'percent': 100})
    return outputs
