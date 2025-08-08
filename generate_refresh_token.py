from google.ads.googleads.oauth2 import get_credentials
from google_auth_oauthlib.flow import InstalledAppFlow

flow = InstalledAppFlow.from_client_secrets_file(
    'client_secret_40517727702-q1o78mm761ljd9b2tc54fe75mur74lm3.apps.googleusercontent.com.json',
    scopes=['https://www.googleapis.com/auth/adwords']
)

credentials = flow.run_local_server()
print("Your refresh token is:", credentials.refresh_token)
