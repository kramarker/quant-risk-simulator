import pandas as pd
from pathlib import Path

source = Path("../quant-trading-backtester/data/SPY_data.csv")
target = Path("data/historical_returns.csv")

df = pd.read_csv(source)

price_col = None
for col in ["Adj Close", "Close", "close", "adj_close"]:
    if col in df.columns:
        price_col = col
        break
