import pandas as pd
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException

def run_pipeline(client, customer_id, search_volume_min, cvr_min, cost_min, high_bid_max, start_date, end_date, location_id):
    search_terms, performance_map = get_performance_data(client, customer_id, start_date, end_date)
    if not search_terms:
        return pd.DataFrame()

    planning_metrics = get_planning_metrics(client, customer_id, search_terms, location_id)
    if not planning_metrics:
        return pd.DataFrame()

    df_perf = pd.DataFrame.from_dict(performance_map, orient='index').reset_index().rename(columns={'index': 'Keyword'})
    df_plan = pd.DataFrame(planning_metrics)
    df_merged = pd.merge(df_plan, df_perf, on='Keyword', how='inner')

    df_filtered = df_merged[
        (df_merged['search_volume'] >= search_volume_min) &
        (df_merged['cvr'] >= cvr_min) &
        (df_merged['cost'] >= cost_min) &
        (df_merged['high_bid'] <= high_bid_max)
    ]

    # Sort by cost desc, then CVR desc
    df_filtered = df_filtered.sort_values(by=['cost', 'cvr'], ascending=[False, False])

    # Round all numeric columns to 4 decimal places
    numeric_cols = df_filtered.select_dtypes(include=['float', 'int']).columns
    df_filtered[numeric_cols] = df_filtered[numeric_cols].round(4)

    # Reset index for clean CSV output
    df_filtered.reset_index(drop=True, inplace=True)

    return df_filtered[['Keyword', 'cost', 'cvr', 'search_volume', 'high_bid', 'low_bid', 'competition_index']]


def get_performance_data(client, customer_id, start_date, end_date):
    ga_service = client.get_service("GoogleAdsService")
    performance_query = f"""
    SELECT
        search_term_view.search_term,
        metrics.cost_micros,
        metrics.clicks,
        metrics.conversions
    FROM search_term_view
    WHERE
        segments.date BETWEEN '{start_date}' AND '{end_date}'
    """
    try:
        stream = ga_service.search_stream(customer_id=customer_id, query=performance_query)
        performance_data = {}
        for batch in stream:
            for row in batch.results:
                term = row.search_term_view.search_term
                cost = row.metrics.cost_micros / 1_000_000
                clicks = row.metrics.clicks or 0
                conversions = row.metrics.conversions or 0
                if term not in performance_data:
                    performance_data[term] = {'cost': 0, 'clicks': 0, 'conversions': 0}
                performance_data[term]['cost'] += cost
                performance_data[term]['clicks'] += clicks
                performance_data[term]['conversions'] += conversions
        for term, data in performance_data.items():
            data['cvr'] = data['conversions'] / data['clicks'] if data['clicks'] > 0 else 0
        return list(performance_data.keys()), performance_data
    except GoogleAdsException:
        return [], {}

import time
import math
from google.api_core.exceptions import ResourceExhausted

def get_planning_metrics(client, customer_id, keywords, location_id, initial_batch_size=1000, max_retries=5):
    keyword_plan_idea_service = client.get_service("KeywordPlanIdeaService")
    location_rns = [f"geoTargetConstants/{location_id}"]
    language_rn = "languageConstants/1000"
    all_metrics = []
    batch_size = initial_batch_size

    total_keywords = len(keywords)
    estimated_batches = math.ceil(total_keywords / batch_size)
    print(f"[INFO] Starting planning metrics fetch")
    print(f"[INFO] Total keywords: {total_keywords}")
    print(f"[INFO] Initial batch size: {batch_size} → Estimated batches: {estimated_batches}")

    start_time = time.time()
    i = 0
    batch_num = 0

    while i < total_keywords:
        batch_num += 1
        batch = keywords[i:i+batch_size]

        print(f"\n[DEBUG] Processing batch {batch_num} ({len(batch)} keywords)")
        print(f"[DEBUG] Batch index range: {i} → {i+len(batch)-1}")

        request = client.get_type("GenerateKeywordHistoricalMetricsRequest")
        request.keywords = batch
        request.customer_id = str(customer_id)
        request.geo_target_constants = location_rns
        request.language = language_rn

        attempt, delay = 0, 5
        while True:
            try:
                response = keyword_plan_idea_service.generate_keyword_historical_metrics(request=request)
                print(f"[DEBUG] ✅ Batch {batch_num} success on attempt {attempt+1}")
                break
            except ResourceExhausted:
                attempt += 1
                if attempt > max_retries:
                    print(f"[ERROR] Batch {batch_num} failed after {max_retries} retries — aborting")
                    raise
                batch_size = max(100, batch_size // 2)
                print(f"[WARN] Quota hit — reducing batch size to {batch_size}, retrying in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 300)  # cap at 5 min

        for metric in response.results:
            historical_metrics = metric.keyword_metrics
            if historical_metrics and historical_metrics.avg_monthly_searches:
                all_metrics.append({
                    'Keyword': metric.text,
                    'search_volume': historical_metrics.avg_monthly_searches,
                    'low_bid': historical_metrics.low_top_of_page_bid_micros / 1_000_000,
                    'high_bid': historical_metrics.high_top_of_page_bid_micros / 1_000_000,
                    'competition_index': historical_metrics.competition,
                })

        i += len(batch)

        elapsed = time.time() - start_time
        progress_pct = (i / total_keywords) * 100
        avg_time_per_batch = elapsed / batch_num
        eta = avg_time_per_batch * (math.ceil((total_keywords - i) / batch_size))
        print(f"[INFO] Progress: {progress_pct:.2f}% — Elapsed: {elapsed:.1f}s — ETA: {eta:.1f}s")

        if i < total_keywords and attempt == 0:
            time.sleep(1)  # tiny pause to avoid spike

    print(f"[INFO] Completed all {batch_num} batches in {time.time() - start_time:.1f}s")
    return all_metrics



