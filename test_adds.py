
import os
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
try:
    client = GoogleAdsClient.load_from_storage("google-ads.yaml")
    customer_id = "7489309417"

    ga_service = client.get_service("GoogleAdsService")

    query = """
        SELECT campaign.id, campaign.name
        FROM campaign
        ORDER BY campaign.id
    """
    response = ga_service.search(customer_id=customer_id, query=query)

    print("Successfully connected! Found the following campaigns:")
    campaign_found = False
    for row in response:
        campaign_found = True
        print(f"  - Campaign with ID {row.campaign.id} and name '{row.campaign.name}'")

    if not campaign_found:
        print("  No campaigns found in this test account (which is normal).")

except GoogleAdsException as ex:
    print(f'Request with ID "{ex.request_id}" failed with status '
          f'"{ex.error.code().name}" and includes the following errors:')
    for error in ex.failure.errors:
        print(f'\tError with message "{error.message}".')
except Exception as ex:
    print(f"An unexpected error occurred: {ex}")