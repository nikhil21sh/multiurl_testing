Automated SEM Keyword Research Pipeline
📖 Project Overview
This project is a Python-based data pipeline designed to automate the entire process of Search Engine Marketing (SEM) keyword research. It transforms a manual, time-consuming task into an efficient, repeatable, and data-driven workflow.

The system takes a brand's URL and a competitor's URL as primary inputs. It then programmatically gathers, processes, and segments thousands of relevant keyword ideas, exporting a final, structured keyword plan into a multi-tab Google Sheet, ready for strategic analysis and campaign implementation.

✨ Key Features
Dynamic Keyword Discovery: Automatically scrapes brand and competitor websites using BeautifulSoup to generate an initial list of seed keywords.

Hybrid Data Collection: Leverages a powerful hybrid model that combines scraped keywords, strategic head terms, and direct URL analysis by the Google Ads API to generate a comprehensive list of keyword ideas.

Advanced Segmentation Engine: Intelligently categorizes each keyword into strategic ad groups (Brand, Competitor, Location-Based, Long-Tail Informational, and Category) using a dynamic, rule-based system.

Automated Data Processing: Uses the Pandas library to efficiently clean, filter (e.g., by search volume), and structure the raw data.

Automated Reporting: Connects to the Google Sheets API via a service account to automatically export the final, segmented keyword plan into a clean, multi-tab spreadsheet.

Reusable & Scalable: The script is designed as a reusable engine. A new analysis for a different brand can be run simply by changing the input URLs at the top of the script.

🛠️ Tech Stack
Language: Python 

Core Libraries:

google-ads: To interact with the Google Ads API for keyword metrics.

pandas: For all data manipulation, cleaning, and structuring.

gspread: To connect to and manage Google Sheets.

beautifulsoup4 & requests: For web scraping.

APIs & Services:

Google Ads API

Google Sheets API

Google Drive API

🚀 Setup & Installation
To run this project, you will need to set up your own local environment and generate your own credentials.

Step 1: Clone the Repository
git clone <your-repository-url>
cd <repository-folder>

Step 2: Install Dependencies
It is highly recommended to use a Python virtual environment.

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

Step 3: Generate Google Ads API Credentials
You need to generate your own google-ads.yaml file with credentials to access the Google Ads API.

Follow the official Google Ads API "Get Started" guide to get a Developer Token, OAuth2 Client ID, and Client Secret.

Run the generate_refresh_token.py script provided in this repository to generate a refresh_token.

Create a google-ads.yaml file in your home directory (~) and populate it with your credentials. It must include a login_customer_id (your Manager Account ID).

Step 4: Generate Google Sheets API Credentials
The script uses a service account to write data to Google Sheets.

Follow the official gspread authentication guide to create a service account and download its JSON key file.

Rename the downloaded file to service_account.json and place it in the root of the project folder.

Create a new, blank Google Sheet in your personal Google Drive for the output.

Click the "Share" button on the sheet and give "Editor" access to the client_email found inside your service_account.json file.

▶️ How to Run
Configure Inputs: Open the app.py file.

At the top of the file, modify the following variables:

BRAND_URL: The URL of the brand you want to analyze.

COMPETITOR_URL: The URL of their main competitor.

SPREADSHEET_NAME: The exact name of the Google Sheet you created and shared.

CUSTOMER_ID: Your Google Ads Test Sub-Account ID.

Execute the Script: Run the application from your terminal.

python app.py

Upon successful completion, the script will print a link to the populated Google Sheet.