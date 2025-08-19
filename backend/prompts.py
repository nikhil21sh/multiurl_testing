#!/usr/bin/env python3
from typing import Optional
import numpy as np

from config import LP_SNIPPET_MAX, BRAND_SNIP_MAX

CTR_PROMPT_TEMPLATE = """You are a senior PPC analyst. Predict the *click-through rate potential* (CTR Score: 0-100) for the keyword **based ONLY on the keyword text and market signals** below.

Do NOT use any landing page or site content. Consider:
- Commercial intent cues in the keyword (buy/price/best/review/near me/etc.)
- Specificity & long-tail vs generic
- Search volume vs likely competition (proxied by bids)
- Likely ad relevance & SERP CTR patterns for such keywords

Provide output EXACTLY in this format (nothing else):
CTR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise rationale]

Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}
"""

CVR_PROMPT_TEMPLATE = """You are an expert conversion-rate optimizer. Predict the *conversion rate potential* (CVR Score: 0-100) for the keyword **based on the destination site's relevance and offer quality**.

Use the snippets & relevancy signals below to judge if a user who clicks is likely to convert:
- LP Relevancy (0–1) and Site Relevancy (0–1)
- Landing Page snippet and best-matching Brand Site snippet
- Consider value prop clarity, product-service fit, trust signals, pricing cues, and friction

Provide output EXACTLY in this format (nothing else):
CVR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise rationale tied to site relevance]

Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}
LP Relevancy (0–1): {lp_rel:.2f}
Overall Site Relevancy (0–1): {site_rel:.2f}

Landing Page (trimmed):
\"\"\"{landing_text}\"\"\"\n
Brand Site (best snippet):
\"\"\"{brand_snip}\"\"\"\n
"""

def build_ctr_prompt(keyword: str, sv: float, hb: float, lb: float) -> str:
    return CTR_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}",
    )

def build_cvr_prompt(
    keyword: str,
    sv: float,
    hb: float,
    lb: float,
    landing_snip: str,
    brand_snip: str,
    lp_rel: float,
    site_rel: float,
) -> str:
    try:
        lp_rel = 0.0 if lp_rel is None or np.isnan(lp_rel) else float(lp_rel)
    except Exception:
        lp_rel = 0.0
    try:
        site_rel = 0.0 if site_rel is None or np.isnan(site_rel) else float(site_rel)
    except Exception:
        site_rel = 0.0
    return CVR_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}",
        lp_rel=lp_rel,
        site_rel=site_rel,
        landing_text=landing_snip[:LP_SNIPPET_MAX],
        brand_snip=brand_snip[:BRAND_SNIP_MAX],
    )
