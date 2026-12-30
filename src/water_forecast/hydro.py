"""Daily prediction and post-observation monitoring. All time slices use target dates."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar
from .models import Forecaster

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/hydroshare"
OUT = ROOT / "outputs/hydroshare"
START = pd.Timestamp("2022-12-01")
TEMP, RAIN = "Avg_msa_daily_temp", "Avg_msa_daily_ppt"
HYBRID = "cnn_lstm_attention"
VARIANTS = ("lstm", "cnn_lstm", HYBRID)
GROUPS = {"F0": [0], "F1": [0, 1, 2, 3], "F2": [0, 4, 5], "F3": list(range(6))}
# Target indices start at 0 on Dec 1 (indices 0..6 are input history only).
TRAIN, VALID, WARM, CAL, TEST = 42, 46, 49, 52, 62


def load_data(folder=DATA):
    y = pd.read_csv(folder / "mean_daily_city_vol_total.csv", index_col="MSA")
    w = pd.read_excel(
        folder / "mean_daily_city_appliance_characteristcs_climate.xlsx",
        sheet_name="mean_daily_city_appliance_chara",
        usecols=["MSA", "Days", TEMP, RAIN],
    )
    if y.shape != (39, 62) or list(y) != list(map(str, range(1, 63))):
        raise ValueError("Expected 39 areas and exactly days 1–62.")
    y = y.sort_index()
    keys = y.index.str.strip().str.casefold()
    w["MSA"] = w.MSA.str.strip().str.casefold()
    w = w.set_index(["MSA", "Days"], verify_integrity=True)
    order = pd.MultiIndex.from_product([keys, range(1, 63)])
    if keys.has_duplicates or len(w) != len(order) or len(order.difference(w.index)):
        raise ValueError("Duplicate or unmatched MSA/day keys.")
    values = np.dstack(
        [
            y.to_numpy(float),
            w.loc[order, [TEMP, RAIN]].to_numpy(float).reshape(39, 62, 2),
        ]
    )
    if not np.isfinite(values).all() or (values[:, :, 0] < 0).any():
        raise ValueError("Invalid observations. Resolve missing values before fitting.")
    return y.index.tolist(), values


def calendar(dates):
    holidays = USFederalHolidayCalendar().holidays(dates.min(), dates.max())
    return np.column_stack(
        [dates.dayofweek / 6, dates.dayofweek >= 5, dates.isin(holidays)]
    )


def windows(values, start, weather_mean, weather_sd, group):
    """Return day 8 through day N+1 designs. No target-day weather or demand."""
    n, t, _ = values.shape
    cal = calendar(pd.date_range(pd.Timestamp(start) + pd.Timedelta(days=1), periods=t))
    weather = (values[:, :, 1:] - weather_mean) / weather_sd
    x = np.concatenate(
        [values[:, :, :1], np.broadcast_to(cal, (n, t, 3)), weather], axis=-1
    )
    x = np.lib.stride_tricks.sliding_window_view(x, 7, axis=1).swapaxes(-1, -2).copy()
    y = x[:, :, :, 0]
    mean, sd, denom = y.mean(2), y.std(2), abs(y).mean(2)
    sd[sd == 0] = 1.0
    x[:, :, :, 0] = (y - mean[:, :, None]) / sd[:, :, None]
    return torch.tensor(x[:, :, :, GROUPS[group]], dtype=torch.float32), mean, sd, denom


def network(variant, group):
    return Forecaster(
        variant, 32, 16, 3, 0.2, 16, input_size=len(GROUPS[group]), daily=True
    )


def correct(raw, actual):
    """Each row is one MSA. First three forecasts initialise the rolling bias."""
    if raw.shape[1] < 4 or actual.shape != raw[:, :-1].shape:
        raise ValueError(
            "Expected one more forecast than observation, with three prior errors."
        )
    errors = actual - raw[:, :-1]
    prior = np.lib.stride_tricks.sliding_window_view(errors, 3, axis=1)
    return raw[:, 3:] + prior.mean(axis=2), prior


def score(actual, final, scale):
    return np.divide(
        abs(actual - final),
        scale,
        out=np.full_like(final, np.nan, dtype=float),
        where=scale > 0,
    )


def classify(actual, forecast, anomaly, threshold):
    return np.where(
        ~np.isfinite(anomaly),
        "unavailable",
        np.where(
            anomaly > threshold, np.where(actual > forecast, "high", "low"), "normal"
        ),
    )


@torch.inference_mode()
def forecast(bundle, observations, first_date, actual=None):
    """Stateless replay on ten consecutive [use, temperature, precipitation] rows."""
    values = np.asarray(observations, dtype=float)
    if (
        values.shape != (10, 3)
        or not np.isfinite(values).all()
        or (values[:, [0, 2]] < 0).any()
    ):
        raise ValueError("Expected ten valid daily observations.")
    x, mu, sd, denom = windows(
        values[None], first_date, bundle["mean"], bundle["sd"], "F3"
    )
    pred, att = bundle["model"].predict_with_attention(x[0])
    raw = mu + sd * pred.numpy()
    y, prior = correct(raw, values[None, 7:, 0])
    f = float(y[0, 0])
    out = dict(
        date=str((pd.Timestamp(first_date) + pd.Timedelta(days=10)).date()),
        initial=float(raw[0, -1]),
        correction=float(prior.mean()),
        final=f,
        errors=prior[0, 0].tolist(),
        attention=att[-1].tolist(),
        threshold=bundle["threshold"],
        actual=actual,
        score=None,
        alert="pending",
    )
    if actual is not None:
        value = score(np.array([actual]), y, denom[:, -1:])
        out.update(
            score=float(value.item()) if np.isfinite(value.item()) else None,
            alert=classify(actual, y, value, bundle["threshold"]).item(),
        )
    return out


def load_bundle(folder=OUT):
    b = torch.load(folder / "daily.pt", map_location="cpu", weights_only=True)
    model = network(HYBRID, "F3")
    model.load_state_dict(b.pop("weights"))
    return dict(b, model=model.eval())
