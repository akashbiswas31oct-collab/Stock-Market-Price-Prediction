import pandas as pd
from pathlib import Path

from data_loader import load_all_stocks
from feature import build_features, FEATURE_COLS
from model import final_train_predict

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

stocks = load_all_stocks()

for ticker, df in stocks.items():

    print(f"\nTraining {ticker}")

    # ==========================
    # FEATURE ENGINEERING
    # ==========================

    data = build_features(df)

    print(
        "Rows after feature engineering:",
        len(data)
    )

    # ==========================
    # PREPARE DATA
    # ==========================

    X = data[FEATURE_COLS]
    y = data["Target"]
    dates = data.index

    # ==========================
    # TRAIN MODELS
    # ==========================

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

    # ==========================
    # SAVE PREDICTIONS
    # ==========================

    pred_df = pd.DataFrame(
        {
            "Actual_Return": y_test
        },
        index=test_dates
    )

    for model_name, pred in predictions.items():

        pred_df[
            f"Pred_{model_name}"
        ] = pred

    pred_df.to_csv(
        f"results/{ticker}_predictions.csv"
    )

    print(
        f"Saved: results/{ticker}_predictions.csv"
    )

print("\nFinished training all stocks.")