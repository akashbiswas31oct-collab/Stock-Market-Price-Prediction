# models.py

import numpy as np

from scipy.stats import spearmanr

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

SEED = 42


# =====================================================
# MODELS
# =====================================================

def make_models():

    return {

        "Ridge": Ridge(alpha=1.0),

        "RF": RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=10,
            max_features=0.5,
            random_state=SEED,
            n_jobs=-1
        ),

        "GBM": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            random_state=SEED
        )
    }


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(y_true, y_pred):

    direction = (
        np.sign(y_true) ==
        np.sign(y_pred)
    )

    dir_acc = round(
        direction.mean() * 100,
        2
    )

    r2 = round(
        r2_score(y_true, y_pred),
        4
    )

    mae = round(
        mean_absolute_error(
            y_true,
            y_pred
        ) * 100,
        4
    )

    rmse = round(
        np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        ) * 100,
        4
    )

    strategy_returns = (
        np.sign(y_pred) * y_true
    )

    sharpe = (
        strategy_returns.mean()
        /
        strategy_returns.std()
    ) * np.sqrt(252)

    sharpe = round(sharpe, 4)

    naive_sharpe = (
        y_true.mean()
        /
        y_true.std()
    ) * np.sqrt(252)

    naive_sharpe = round(
        naive_sharpe,
        4
    )

    beats_naive = (
        sharpe > naive_sharpe
    )

    ic, _ = spearmanr(
        y_true,
        y_pred
    )

    if np.isnan(ic):
        ic = 0

    ic = round(ic, 4)

    return {
        "dir_acc": dir_acc,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "sharpe": sharpe,
        "naive_sharpe": naive_sharpe,
        "beats_naive": beats_naive,
        "ic": ic
    }


# =====================================================
# TRAIN / TEST
# =====================================================

def final_train_predict(
    X,
    y,
    dates,
    train_window=756,
    test_window=126
):

    split = len(X) - test_window

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    dates_test = dates[split:]

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    models = make_models()

    preds = {}
    metrics = {}

    for name, model in models.items():

        if name == "Ridge":

            model.fit(
                X_train_scaled,
                y_train
            )

            pred = model.predict(
                X_test_scaled
            )

        else:

            model.fit(
                X_train,
                y_train
            )

            pred = model.predict(
                X_test
            )

        preds[name] = pred

        metrics[name] = calculate_metrics(
            y_test.values,
            pred
        )

    return (
        models,
        scaler,
        metrics,
        preds,
        y_test.values,
        dates_test
    )