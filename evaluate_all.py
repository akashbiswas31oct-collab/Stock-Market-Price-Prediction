import pandas as pd
from pathlib import Path

from data_loader import load_all_stocks
from feature import build_features, FEATURE_COLS
from model import final_train_predict

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

stocks = load_all_stocks()

summary = []

for ticker, df in stocks.items():

    print(f"Evaluating {ticker}...")

    data = build_features(df)

    X = data[FEATURE_COLS]
    y = data["Target"]
    dates = data.index

    (
        trained_models,
        scaler,
        metrics,
        predictions,
        y_test,
        test_dates
    ) = final_train_predict(
        X,
        y,
        dates,
        train_window=int(len(X) * 0.8),
        test_window=int(len(X) * 0.2)
    )

    for model_name, m in metrics.items():

        summary.append({
            "Stock": ticker,
            "Model": model_name,
            "Direction_Accuracy": m["dir_acc"],
            "R2": m["r2"],
            "MAE": m["mae"],
            "RMSE": m["rmse"],
            "Sharpe": m["sharpe"]
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "results/model_summary.csv",
    index=False
)

print("\nSaved: results/model_summary.csv")
print(summary_df)