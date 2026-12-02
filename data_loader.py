from pathlib import Path
import pandas as pd

def load_all_stocks():

    stocks = {}

    for file in Path("Data").glob("*.csv"):

        ticker = file.stem

        df = pd.read_csv(file)

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
        df = df.set_index("Date")

        stocks[ticker] = df

    return stocks