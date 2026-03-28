import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import webbrowser

# =========================
# CONFIG
# =========================

API_KEY = "837fb131-ff1d-4496-8f00-5a7cf1f9851d"
API_SECRET = "36aw4ju1ip"
REDIRECT_URI = "http://127.0.0.1"

INSTRUMENT_KEY = "NSE_INDEX|Nifty 50"  # confirmed working

# =========================
# AUTH STEP
# =========================

auth_url = f"https://api.upstox.com/v2/login/authorization/dialog?response_type=code&client_id={API_KEY}&redirect_uri={REDIRECT_URI}"

print("\nOpen this URL:\n", auth_url)
webbrowser.open(auth_url)

code = input("\nPaste ONLY code from URL: ").strip()

# =========================
# TOKEN GENERATION
# =========================

token_url = "https://api.upstox.com/v2/login/authorization/token"

payload = f"code={code}&client_id={API_KEY}&client_secret={API_SECRET}&redirect_uri={REDIRECT_URI}&grant_type=authorization_code"

headers = {
    "accept": "application/json",
    "content-type": "application/x-www-form-urlencoded"
}

res = requests.post(token_url, headers=headers, data=payload)
data = res.json()

print("\nToken response:", data)

if "access_token" not in data:
    raise Exception("Token failed")

access_token = data["access_token"]

# =========================
# FETCH FUNCTION
# =========================

def fetch_data(start, end):
    url = f"https://api.upstox.com/v2/historical-candle/{INSTRUMENT_KEY}/1minute/{end}/{start}"

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}"
    }

    r = requests.get(url, headers=headers)

    if r.status_code != 200:
        print("Error:", r.text)
        return []

    return r.json().get("data", {}).get("candles", [])

# =========================
# LOOP (3 YEARS, 7 DAY CHUNKS)
# =========================

end_date = datetime.now()
start_date = end_date - timedelta(days=365 * 3)

all_data = []

current = start_date

while current < end_date:
    next_date = current + timedelta(days=7)

    print(f"Fetching {current.date()} → {next_date.date()}")

    candles = fetch_data(
        current.strftime("%Y-%m-%d"),
        next_date.strftime("%Y-%m-%d")
    )

    if candles:
        all_data.extend(candles)
        print("Fetched:", len(candles))
    else:
        print("No data")

    current = next_date
    time.sleep(0.5)

# =========================
# DATAFRAME
# =========================

df = pd.DataFrame(all_data, columns=[
    "timestamp", "open", "high", "low", "close", "volume", "extra"
])

df.drop(columns=["extra"], inplace=True)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").drop_duplicates()

print("\nTotal rows:", len(df))

# =========================
# SAVE 1m RAW (optional)
# =========================

df.to_csv("hdfc_sensex_1m.csv", index=False)

# =========================
# RESAMPLING
# =========================

df.set_index("timestamp", inplace=True)

def resample(rule):
    return df.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()

df_5m = resample("5min")
df_15m = resample("15min")
df_1h = resample("1h")

df_5m.to_csv("hdfc_sensex_5m.csv")
df_15m.to_csv("hdfc_sensex_15m.csv")
df_1h.to_csv("hdfc_sensex_1h.csv")

# =========================
# FINAL OUTPUT
# =========================

print("\n✅ FILES CREATED:")
print("1m:", len(df))
print("5m:", len(df_5m))
print("15m:", len(df_15m))
print("1h:", len(df_1h))