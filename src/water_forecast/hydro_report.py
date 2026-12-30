"""Paired comparisons on matched dates, separated by seed and feature set."""

import numpy as np
import pandas as pd

METHODS = {
    "yesterday": "Yesterday",
    "weekly_mean": "Seven-day mean",
    "last_week": "Same weekday",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
    "cnn_lstm_attention": "CNN-LSTM-Attention",
    "final": "Corrected hybrid",
}


def metrics(df):
    a = df.actual.to_numpy()
    residual = a[:, None] - df[list(METHODS)].to_numpy()
    mae = np.abs(residual).mean(0)
    variance = np.sum((a - a.mean()) ** 2)
    return pd.DataFrame(
        dict(
            model=METHODS.values(),
            n=len(a),
            mae=mae,
            rmse=np.sqrt((residual**2).mean(0)),
            bias=residual.mean(0),
            wape=100 * mae / abs(a).mean() if abs(a).sum() else np.nan,
            r2=1 - (residual**2).sum(0) / variance if variance else np.nan,
        )
    )


def report(out):
    frame = pd.read_csv(out / "predictions.csv")
    frame["test"] = np.where(frame.fold == 0, "temporal", "held-out")
    stats, alerts, stress = [], [], []
    for (group, test, seed), d in frame.groupby(["group", "test", "seed"]):
        meta = dict(group=group, test=test, seed=seed)
        stats.append(metrics(d).assign(**meta, msa="ALL"))
        for msa, c in d.groupby("msa"):
            stats.append(metrics(c).assign(**meta, msa=msa))
            ok = c.alert != "unavailable"
            flagged = c.alert.isin(["high", "low"])
            alerts.append(
                dict(
                    **meta,
                    msa=msa,
                    scored=ok.sum(),
                    unavailable=(~ok).sum(),
                    high=(c.alert == "high").sum(),
                    low=(c.alert == "low").sum(),
                    per100=100 * flagged[ok].mean(),
                )
            )
        usable = d[(d.actual > 0) & (d.scale > 0)]
        for pct in [-30, -20, -10, 10, 20, 30]:
            changed = usable.actual * (1 + pct / 100)
            detected = abs(changed - usable.final) > usable.threshold * usable.scale
            for raised in [True, False]:
                subset = detected[(usable.alert != "normal") == raised]
                stress.append(
                    dict(
                        **meta,
                        change_pct=pct,
                        already_flagged=raised,
                        n=len(subset),
                        fraction_flagged=subset.mean(),
                    )
                )
    all_stats = pd.concat(stats)
    all_stats.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(alerts).to_csv(out / "alerts.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "sensitivity.csv", index=False)
    keys = ["test", "group", "model"]
    city = all_stats[all_stats.msa != "ALL"]
    macro = city.groupby(keys + ["seed"]).mae.mean().reset_index()
    summary = macro.groupby(keys).mae.agg(["count", "mean", "std"]).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    print(summary[summary.group == "F3"].to_string(index=False))
