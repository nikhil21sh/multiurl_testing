import gspread
from google.oauth2.service_account import Credentials
SCOPES = ["https://www.googleapis.com/auth/spreadsheets",
          "https://www.googleapis.com/auth/drive"]
SERVICE_ACCOUNT_FILE = 'service_account.json'
credentials = Credentials.from_service_account_file(SERVICE_ACCOUNT_FILE, scopes=SCOPES)
gc = gspread.authorize(credentials)
sheet = gc.open("SEM_keywords").sheet1  
sheet.update('A1', [['Keyword']])
sheet.update('B1', [['Search Volume']])
sheet.update('A2', [['health insurance']])
sheet.update('B2', [['12000']])
print(" ### Sheet updated successfully! ###")
