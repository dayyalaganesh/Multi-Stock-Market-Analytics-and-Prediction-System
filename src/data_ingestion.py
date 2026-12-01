import requests
import pandas as pd

url = (
    "https://query1.finance.yahoo.com/v8/finance/chart/"
    "RELIANCE.NS?range=5y&interval=1d"
)

response = requests.get(
    url,
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30
)

print("Status Code:", response.status_code)
