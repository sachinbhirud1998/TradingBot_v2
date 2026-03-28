import pandas as pd

# =========================
# LOAD FILES
# =========================

df_5m = pd.read_csv("hdfc_sensex_5m.csv")
df_15m = pd.read_csv("hdfc_sensex_15m.csv")
df_1h = pd.read_csv("hdfc_sensex_1h.csv")

# =========================
# FUNCTION TO ADD INDICATORS
# =========================

def add_indicators(df):

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    # EMA
    df["ema_9"] = df["close"].ewm(span=9).mean()
    df["ema_21"] = df["close"].ewm(span=21).mean()
    df["ema_50"] = df["close"].ewm(span=50).mean()

    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # ATR
    df["high_low"] = df["high"] - df["low"]
    df["high_close"] = (df["high"] - df["close"].shift()).abs()
    df["low_close"] = (df["low"] - df["close"].shift()).abs()

    df["true_range"] = df[["high_low", "high_close", "low_close"]].max(axis=1)
    df["atr_14"] = df["true_range"].rolling(14).mean()

    # Drop temp columns
    df.drop(columns=["high_low", "high_close", "low_close", "true_range"], inplace=True)

    return df


# =========================
# APPLY
# =========================

df_5m = add_indicators(df_5m)
df_15m = add_indicators(df_15m)
df_1h = add_indicators(df_1h)

# =========================
# SAVE
# =========================

df_5m.to_csv("hdfc_sensex_5m_indicators.csv", index=False)
df_15m.to_csv("hdfc_sensex_15m_indicators.csv", index=False)
df_1h.to_csv("hdfc_sensex_1h_indicators.csv", index=False)

print("✅ Indicators added and files saved")