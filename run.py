"""Refresh FRED data and benchmark a one-quarter-ahead delinquency forecast."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DRCCLACBS"
SERIES = "DRCCLACBS"
OUTPUT = Path(__file__).resolve().parent / "results"
SEED = 42
LAGS = 4
HOLDOUT = 24


def load_series(raw):
    frame = pd.read_csv(io.BytesIO(raw), parse_dates=["observation_date"])
    rates = pd.to_numeric(frame[SERIES], errors="coerce")
    if rates.isna().any() or not rates.between(0, 100).all():
        raise ValueError("FRED response contains missing or invalid delinquency observations")
    periods = pd.PeriodIndex(frame["observation_date"], freq="Q")
    expected = pd.period_range(periods.min(), periods.max(), freq="Q")
    if len(periods) <= HOLDOUT + LAGS or not periods.equals(expected):
        raise ValueError("Need a contiguous, chronological quarterly series")
    return periods, rates.to_numpy()


def fit_models(x, y):
    scaler = StandardScaler().fit(x)
    train = scaler.transform(x).astype("float32")
    linear = Ridge(alpha=1.0).fit(train, y)
    # Model the change from the current quarter to regularise towards persistence.
    change = (y - x[:, 0]).astype("float32")
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(LAGS,)),
        tf.keras.layers.Dense(8, activation="tanh", kernel_regularizer=tf.keras.regularizers.L2(0.01)),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mse")
    for _ in range(100):
        model.train_on_batch(train, change)

    def predict(rows):
        transformed = scaler.transform(rows).astype("float32")
        return {
            "no_change": rows[:, 0],
            "ridge": np.clip(linear.predict(transformed), 0, 100),
            "tensorflow": np.clip(rows[:, 0] + model(transformed, training=False).numpy().ravel(), 0, 100),
        }

    return predict


def paired_interval(differences):
    # Circular moving-block bootstrap maintains short-range serial dependence.
    rng = np.random.default_rng(SEED)
    block = 4
    starts = rng.integers(len(differences), size=(2000, int(np.ceil(len(differences) / block))))
    indices = (starts[:, :, None] + np.arange(block)) % len(differences)
    indices = indices.reshape(len(starts), -1)[:, :len(differences)]
    return np.quantile(differences[indices].mean(axis=1), [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Use an explicit saved CSV instead of refreshing FRED")
    args = parser.parse_args()
    if args.snapshot:
        raw = args.snapshot.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    dates, rates = load_series(raw)
    x = np.column_stack([rates[LAGS - lag:len(rates) - lag] for lag in range(1, LAGS + 1)])
    y = rates[LAGS:]
    predict = fit_models(x[:-HOLDOUT], y[:-HOLDOUT])
    forecasts = predict(x[-HOLDOUT:])
    actual = y[-HOLDOUT:]
    mae = {name: float(np.abs(values - actual).mean()) for name, values in forecasts.items()}
    difference = np.abs(forecasts["tensorflow"] - actual) - np.abs(forecasts["no_change"] - actual)
    ci = paired_interval(difference)
    if ci[1] < 0 and mae["tensorflow"] < mae["ridge"]:
        decision = "Advance TensorFlow for further validation"
    elif mae["ridge"] < mae["no_change"]:
        decision = "TensorFlow did not meet the advancement rule; ridge autoregression has the lowest holdout MAE and is the candidate for further validation"
    else:
        decision = "Retain the no-change benchmark as the reference forecast"
    refit = fit_models(x, y)
    latest = rates[-LAGS:][::-1].copy()
    stressed = latest.copy()
    stressed[0] += 0.5
    next_forecast = refit(latest[None, :])
    stress_forecast = refit(stressed[None, :])

    result = {
        "source": URL, "input_mode": "snapshot" if args.snapshot else "live",
        "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
        "tensorflow_version": tf.__version__,
        "quarters": len(rates),
        "latest_observed": {"quarter": str(dates[-1]), "rate_pct": float(rates[-1])},
        "holdout": {"first": str(dates[-HOLDOUT]), "last": str(dates[-1]),
                    "quarters": HOLDOUT, "mae_percentage_points": mae,
                    "tensorflow_minus_no_change_mae": float(difference.mean()),
                    "paired_block_bootstrap_ci95": ci},
        "next_quarter": str(dates[-1] + 1),
        "next_rate_forecasts_pct": {name: float(value[0]) for name, value in next_forecast.items()},
        "last_observation_plus_0_5pp_forecast_shift_pp": {
            name: float(stress_forecast[name][0] - value[0]) for name, value in next_forecast.items()
        },
        "decision": decision,
        "holdout_forecasts": [
            {"quarter": str(date), "observed_pct": float(value),
             **{name: float(values[i]) for name, values in forecasts.items()}}
            for i, (date, value) in enumerate(zip(dates[-HOLDOUT:], actual))
        ],
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "fred_snapshot.csv").write_bytes(raw)
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "holdout_forecasts"}, indent=2))


if __name__ == "__main__":
    main()
