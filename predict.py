import pandas as pd

from feature import build_features, FEATURE_COLS
from model import final_train_predict

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("data/RELIANCE.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")
df = df.set_index("Date")

# ==========================
# FEATURE ENGINEERING
# ==========================

data = build_features(df)

X = data[FEATURE_COLS]
y = data["Target"]
dates = data.index

# ==========================
# TRAIN MODEL
# ==========================

trained_models, scaler, metrics, predictions, y_test, test_dates = (
    final_train_predict(
        X,
        y,
        dates,
        train_window=int(len(X) * 0.8),
        test_window=int(len(X) * 0.2)
    )
)

# ==========================
# LATEST DATA
# ==========================

latest_features = X.iloc[[-1]]

latest_scaled = scaler.transform(
    latest_features
)

current_price = float(
    df["Close"].iloc[-1]
)

print("\n==========================")
print("RELIANCE NEXT DAY FORECAST")
print("==========================")
print(f"Current Price: ₹{current_price:.2f}")

# ==========================
# PREDICT
# ==========================

for model_name, model in trained_models.items():

    if model_name == "Ridge":

        pred_return = float(
            model.predict(
                latest_scaled
            )[0]
        )

    else:

        pred_return = float(
            model.predict(
                latest_features
            )[0]
        )

    predicted_price = (
        current_price *
        (1 + pred_return)
    )

    signal = (
        "BUY"
        if pred_return > 0
        else "SELL"
    )

    print("\n------------------")
    print(f"Model: {model_name}")
    print(
        f"Predicted Return: "
        f"{pred_return*100:.3f}%"
    )
    print(
        f"Predicted Price: "
        f"₹{predicted_price:.2f}"
    )
    print(
        f"Signal: {signal}"
    )