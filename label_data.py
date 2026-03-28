import pandas as pd
import numpy as np

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("final_labeled_data_v6.csv")

df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values("timestamp")

# =========================
# FEATURE PREP
# =========================

# ATR %
df['atr_pct'] = df['atr_14_15m'] / df['close_15m']

# EMA distance %
df['ema_dist_pct'] = (df['close_15m'] - df['ema_21_15m']) / df['ema_21_15m']

# =========================
# 1H REGIME SCORE
# =========================

df['r1'] = df['ema_9_1h'] > df['ema_21_1h']
df['r2'] = df['ema_21_1h'] > df['ema_50_1h']
df['r3'] = df['close_1h'] > df['ema_50_1h']

df['regime_score'] = df[['r1', 'r2', 'r3']].sum(axis=1)

# =========================
# 15M EMA ALIGNMENT
# =========================

df['ema_up'] = (
    (df['ema_9_15m'] > df['ema_21_15m']) &
    (df['ema_21_15m'] > df['ema_50_15m'])
)

df['ema_down'] = (
    (df['ema_9_15m'] < df['ema_21_15m']) &
    (df['ema_21_15m'] < df['ema_50_15m'])
)

# =========================
# LABEL LOGIC
# =========================

df['label'] = 0  # default = UNCLEAR

for i in range(len(df)):

    atr = df.loc[i, 'atr_pct']
    rsi = df.loc[i, 'rsi_14_15m']
    ema_dist = abs(df.loc[i, 'ema_dist_pct'])
    score = df.loc[i, 'regime_score']

    ema_up = df.loc[i, 'ema_up']
    ema_down = df.loc[i, 'ema_down']

    # =========================
    # STEP 1: ATR FILTER
    # =========================
    if (atr < 0.0005) or (atr > 0.004):
        df.loc[i, 'label'] = 0
        continue

    # =========================
    # STEP 2: TRENDING UP
    # =========================
    if (
        (score >= 2) and
        ema_up and
        (50 <= rsi <= 70) and
        (0.001 <= ema_dist <= 0.004) and
        (0.0018 <= atr <= 0.004)
    ):
        df.loc[i, 'label'] = 1
        continue

    # =========================
    # STEP 3: TRENDING DOWN
    # =========================
    if (
        (score >= 2) and
        ema_down and
        (30 <= rsi <= 50) and
        (0.001 <= ema_dist <= 0.004) and
        (0.0018 <= atr <= 0.004)
    ):
        df.loc[i, 'label'] = -1
        continue

    # =========================
    # STEP 4: RANGING
    # =========================
    if (
        (score <= 1) and
        (40 <= rsi <= 60) and
        (0.0005 <= atr <= 0.0018) and
        (ema_dist <= 0.002)
    ):
        df.loc[i, 'label'] = 2   # NEW CLASS
        continue

    # =========================
    # ELSE → UNCLEAR (0)
    # =========================

# =========================
# CLEAN
# =========================

df = df.dropna().reset_index(drop=True)

# =========================
# SAVE
# =========================

df.to_csv("final_labeled_regime.csv", index=False)

print("\n✅ REGIME LABEL DISTRIBUTION:")
print(df['label'].value_counts())

print("""
Label Meaning:
  1  = TRENDING_UP
 -1  = TRENDING_DOWN
  2  = RANGING
  0  = UNCLEAR
""")