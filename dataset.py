import pandas as pd
from google.ads.googleads.client import GoogleAdsClient

# ---- CONFIG ----
CUSTOMER_ID = "9120995601"  # your customer ID
CONFIG_PATH = "google-ads.yaml"  # path to your Google Ads API config

# ---- INIT CLIENT ----
client = GoogleAdsClient.load_from_storage(CONFIG_PATH)
ga_service = client.get_service("GoogleAdsService")

# ---- HELPER FUNCTIONS ----
def getattr_path(obj, path):
    """Navigate a dot-separated proto field path."""
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj

def is_valid_row(row):
    """Filter out low-quality or irrelevant rows."""
    impressions = row.get("metrics.impressions", 0) or 0
    clicks = row.get("metrics.clicks", 0) or 0
    conversions = row.get("metrics.conversions", 0) or 0
    ctr = (clicks / impressions * 100) if impressions > 0 else 0
    quality_score = row.get("metrics.quality_score", 0) or 0

    if impressions < 10:
        return False
    if clicks < 0.5:
        return False
    if ctr < 0.05:
        return False
    if quality_score and quality_score < 2:
        return False
    return True

def fetch_results(query, fields):
    """Fetch GAQL results with an explicit field list."""
    results = []
    stream = ga_service.search_stream(customer_id=CUSTOMER_ID, query=query)
    for batch in stream:
        for row in batch.results:
            row_dict = {}
            for field in fields:
                try:
                    row_dict[field] = getattr_path(row, field)
                except AttributeError:
                    row_dict[field] = None

            if is_valid_row(row_dict):
                results.append(row_dict)
    return results

# ---- FIELD LISTS ----
fields_search_terms = [
    "search_term_view.search_term",
    "metrics.impressions",
    "metrics.clicks",
    "metrics.conversions",
    "metrics.cost_micros",
    "metrics.average_cpc",
    "metrics.average_cost",
    "segments.device",
    "segments.date",
    "campaign.id",
    "ad_group.id"
]

fields_keywords = [
    "ad_group_criterion.keyword.text",
    "ad_group_criterion.keyword.match_type",
    "metrics.search_impression_share",
    "metrics.search_top_impression_share",
    "metrics.average_cpc",
    "metrics.conversions",
    "metrics.clicks",
    "metrics.impressions",
    "metrics.average_cost",
    "metrics.cost_micros",
    "segments.date",
    "campaign.id",
    "ad_group.id"
]

fields_geo = [
    "user_location_view.country_criterion_id",
    "metrics.impressions",
    "metrics.clicks",
    "metrics.conversions",
    "metrics.cost_micros",
    "segments.date",
    "campaign.id",
    "ad_group.id"
]

# ---- GAQL QUERIES ----
query_search_terms = f"""
SELECT
    campaign.id,
    search_term_view.search_term,
    metrics.impressions,
    metrics.clicks,
    metrics.conversions,
    metrics.cost_micros,
    metrics.average_cpc,
    metrics.average_cost,
    segments.device,
    segments.date,
    ad_group.id
FROM search_term_view
WHERE segments.date BETWEEN '2024-02-01' AND '2025-08-09'
"""

query_keywords = f"""
SELECT
    campaign.id,
    ad_group_criterion.keyword.text,
    ad_group_criterion.keyword.match_type,
    metrics.search_impression_share,
    metrics.search_top_impression_share,
    metrics.average_cpc,
    metrics.conversions,
    metrics.clicks,
    metrics.impressions,
    metrics.average_cost,
    metrics.cost_micros,
    segments.date,
    ad_group.id
FROM keyword_view
WHERE segments.date BETWEEN '2024-02-01' AND '2025-08-09'
"""

query_geo = f"""
SELECT
    campaign.id,
    user_location_view.country_criterion_id,
    metrics.impressions,
    metrics.clicks,
    metrics.conversions,
    metrics.cost_micros,
    segments.date,
    ad_group.id
FROM user_location_view
WHERE segments.date BETWEEN '2024-02-01' AND '2025-08-09'
"""

# ---- FETCH DATA ----
print("Fetching Search Term data...")
search_terms_data = fetch_results(query_search_terms, fields_search_terms)
print("Fetching Keyword data...")
keywords_data = fetch_results(query_keywords, fields_keywords)
print("Fetching Geo data...")
geo_data = fetch_results(query_geo, fields_geo)

# ---- TO DATAFRAMES ----
df_search_terms = pd.DataFrame(search_terms_data)
df_keywords = pd.DataFrame(keywords_data)
df_geo = pd.DataFrame(geo_data)

# ---- MERGE ----

merge_keys = ["campaign.id", "ad_group.id", "segments.date"]

# Ensure merge keys exist in all dataframes
for df in [df_search_terms, df_keywords, df_geo]:
    for col in merge_keys:
        if col not in df.columns:
            df[col] = pd.NA  # Use NaN/NA if missing

# Merge datasets
print("Merging datasets...")

df_merged = (
    df_search_terms
    .merge(df_keywords, on=merge_keys, how="left", suffixes=("_searchterm", "_keyword"))
    .merge(df_geo, on=merge_keys, how="left", suffixes=("", "_geo"))
)

# Save merged file
output_path = "merged_ads_data.csv"
df_merged.to_csv(output_path, index=False)
print(f"Data saved to {output_path}")
