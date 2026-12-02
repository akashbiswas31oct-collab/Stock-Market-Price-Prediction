import streamlit as st
import pandas as pd

from data_loader import load_all_stocks
from feature import build_features, FEATURE_COLS
from model import final_train_predict


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Market Prediction System")
st.subheader("Machine Learning Based Next-Day Stock Prediction")


# ==========================================
# LOAD STOCKS
# ==========================================

stocks = load_all_stocks()

ticker = st.selectbox(
    "Select Stock",
    sorted(stocks.keys())
)

df = stocks[ticker]


# ==========================================
# FEATURE ENGINEERING
# ==========================================

data = build_features(df)

X = data[FEATURE_COLS]
y = data["Target"]
dates = data.index


# ==========================================
# TRAIN MODELS
# ==========================================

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


# ==========================================
# CURRENT PRICE
# ==========================================

current_price = float(
    df["Close"].iloc[-1]
)

latest_date = str(
    df.index[-1].date()
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Current Price",
        f"₹{current_price:.2f}"
    )

with col2:
    st.metric(
        "Latest Date",
        latest_date
    )


# ==========================================
# PREDICT BUTTON
# ==========================================

if st.button("Predict Next Day"):

    latest_features = X.iloc[[-1]]

    latest_scaled = scaler.transform(
        latest_features
    )

    st.success(
        f"Prediction generated for {ticker}"
    )

    cols = st.columns(3)

    for i, (model_name, model) in enumerate(
        trained_models.items()
    ):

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
            current_price
            * (1 + pred_return)
        )

        signal = (
            "BUY"
            if pred_return > 0
            else "SELL"
        )

        with cols[i]:

            st.subheader(model_name)

            st.metric(
                "Predicted Return",
                f"{pred_return*100:.3f}%"
            )

            st.metric(
                "Predicted Price",
                f"₹{predicted_price:.2f}"
            )

            st.write(
                f"Signal: **{signal}**"
            )

            st.write(
                f"Direction Accuracy: "
                f"{metrics[model_name]['dir_acc']}%"
            )

            st.write(
                f"R²: "
                f"{metrics[model_name]['r2']}"
            )


# ==========================================
# RECENT DATA
# ==========================================

st.subheader("Recent Market Data")

st.dataframe(
    df.tail(10),
    width="stretch"
)


# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.subheader("Model Performance")

perf_df = pd.DataFrame({
    "Model": list(metrics.keys()),
    "Direction Accuracy (%)": [
        metrics[m]["dir_acc"]
        for m in metrics
    ],
    "R²": [
        metrics[m]["r2"]
        for m in metrics
    ],
    "MAE": [
        metrics[m]["mae"]
        for m in metrics
    ],
    "RMSE": [
        metrics[m]["rmse"]
        for m in metrics
    ]
})

st.dataframe(
    perf_df,
    width="stretch"
)