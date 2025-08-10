import pandas as pd
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
CUSTOMER_ID = "9120995601"
SEARCH_VOLUME_THRESHOLD = 1000

def get_performance_data(client, customer_id):
    """
    Step 1: Fetches historical search terms with their aggregated performance metrics.
    """
    ga_service = client.get_service("GoogleAdsService")
    
    performance_query = """
    SELECT
        search_term_view.search_term,
        metrics.cost_micros,
        metrics.clicks,
        metrics.conversions
    FROM search_term_view
    WHERE
        segments.date BETWEEN '2024-08-01' AND '2025-07-31'
    """
    
    print("Step 1: Fetching performance data (cost, clicks, conversions) for search terms...")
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
                    performance_data[term] = {
                        'cost': 0,
                        'clicks': 0,
                        'conversions': 0
                    }
                
                performance_data[term]['cost'] += cost
                performance_data[term]['clicks'] += clicks
                performance_data[term]['conversions'] += conversions
        
        # Compute CVR for each term
        for term, data in performance_data.items():
            if data['clicks'] > 0:
                data['cvr'] = data['conversions'] / data['clicks']
            else:
                data['cvr'] = 0
        
        print(f"Found {len(performance_data)} unique search terms with sufficient impressions.")
        return list(performance_data.keys()), performance_data
        
    except GoogleAdsException as ex:
        print(f"Request failed: {ex}")
        return [], {}
def get_planning_metrics(client, customer_id, keywords):
    """
    Step 2: Fetches planning metrics (search volume, bids) for a list of keywords.
    """
    keyword_plan_idea_service = client.get_service("KeywordPlanIdeaService")
        # A list of geo target resource names can be found here:
    # https://developers.google.com/google-ads/api/reference/data/geotargets
    location_rns = ["geoTargetConstants/2356"] # Geo target for India
    language_rn = "languageConstants/1000"     # Language for English

    print("\n Enriching with planning metrics (search volume, bids)...")
    BATCH_SIZE = 1000
    all_metrics = []
    
    for i in range(0, len(keywords), BATCH_SIZE):
        batch = keywords[i:i + BATCH_SIZE]
        request = client.get_type("GenerateKeywordHistoricalMetricsRequest")
        request.keywords = batch
        request.customer_id=str(customer_id)
        request.geo_target_constants = location_rns
        request.language = language_rn
        
        response = keyword_plan_idea_service.generate_keyword_historical_metrics(request=request)

        for metric in response.results:
            historical_metrics = metric.keyword_metrics
            if historical_metrics and historical_metrics.avg_monthly_searches:
                 all_metrics.append({
                    'Keyword': metric.text,
                    'search_volume': historical_metrics.avg_monthly_searches,
                    'low_bid': historical_metrics.low_top_of_page_bid_micros / 1_000_000,
                    'high_bid': historical_metrics.high_top_of_page_bid_micros / 1_000_000,
                })

    print(f"Retrieved planning metrics for {len(all_metrics)} keywords.")
    return all_metrics

def main(client, customer_id):
    """Main function to orchestrate the entire pipeline."""
    
    search_terms, performance_map = get_performance_data(client, customer_id)
    
    if not search_terms:
        print("Could not retrieve any search terms. Exiting.")
        return

    planning_metrics = get_planning_metrics(client, customer_id, search_terms)
    
    if not planning_metrics:
        print("Could not retrieve planning metrics. Exiting.")
        return

    print("\nStep 3: Combining data, filtering, and sorting...")
    
    df_perf = pd.DataFrame.from_dict(performance_map, orient='index').reset_index().rename(columns={'index': 'Keyword'})
    df_plan = pd.DataFrame(planning_metrics)
    
    df_merged = pd.merge(df_plan, df_perf, on='Keyword', how='inner')
    
    df_filtered = df_merged[df_merged['search_volume'] >= SEARCH_VOLUME_THRESHOLD]
    
    df_sorted = df_filtered.sort_values(by=['cvr', 'search_volume'], ascending=[False, False])
    
    k_h = df_sorted[['Keyword', 'cost', 'cvr', 'search_volume', 'high_bid', 'low_bid']]
    output_filename = f"K_h_historical_keywords_{customer_id}.csv"
    k_h.to_csv(output_filename, float_format="%.4f", index=False)
    
    print(f"\n Success! Pipeline complete. Final list `K_h` is saved to '{output_filename}'.")
    print(f"Total keywords in the final list: {len(k_h)}")


if __name__ == "__main__":
    try:
        googleads_client = GoogleAdsClient.load_from_storage("google-ads.yaml")
        main(googleads_client, CUSTOMER_ID)
    except Exception as e:
        print(f"An error occurred: {e}")