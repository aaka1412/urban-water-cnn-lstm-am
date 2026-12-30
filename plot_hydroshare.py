"""Recreate paper figures from exported predictions, without retraining."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from water_forecast import hydro as h


def figures(out=h.OUT):
    names, source = h.load_data()
    d = pd.read_csv(out / "dashboard.csv")
    stats = pd.read_csv(out / "summary.csv")
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    navy, teal, grey, red = "#15375c", "#008676", "#718096", "#b74524"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": navy,
            "font.size": 10,
            "axes.spines.left": False,
            "axes.edgecolor": "#adbbcd",
        }
    )

    def save(fig, name):
        fig.savefig(folder / (name + ".png"), dpi=170, bbox_inches="tight")
        plt.close(fig)

    order = np.argsort(source[:, :42, 0].mean(1))
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    img = ax.imshow(source[order, :, 0], aspect="auto", cmap="viridis")
    ax.set_yticks(range(39), [names[i] for i in order], fontsize=8)
    dates = pd.date_range(h.START, periods=62)
    ax.set_xticks(range(0, 62, 7), dates[::7].strftime("%d %b"))
    ax.set_title(
        "Daily indoor use by metropolitan area · December 2022 to January 2023",
        loc="left",
        pad=14,
    )
    fig.colorbar(img, ax=ax, shrink=0.6, label="Source units")
    save(fig, "02_daily_use")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for ax, i in zip(axes, order[[0, 19, 38]]):
        r = d[d.msa == names[i]]
        days = np.arange(22, 32)
        ax.plot(days, r.actual, "o-", color=navy, label="Actual", ms=4)
        ax.plot(days, r[h.HYBRID], "--", color=grey, label="Initial")
        ax.plot(days, r.final, color=teal, label="Corrected")
        mask = r.alert.isin(["high", "low"])
        ax.scatter(days[mask], r.actual[mask], color=red, s=42, zorder=4, label="Alert")
        ax.set_title(names[i], loc="left")
        ax.set_ylabel("Source units")
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(ncol=4, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    axes[2].set_xticks(days)
    axes[2].set_xlabel(
        "January 2023 · F3, seed 1 · areas selected by training-period mean"
    )
    save(fig, "03_forecasts")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, name, color in [(h.HYBRID, "Initial", grey), ("final", "Corrected", teal)]:
        ax.hist(
            d.actual - d[key],
            bins=np.arange(-66, 69, 3),
            histtype="step",
            lw=2,
            color=color,
            label=name,
        )
    ax.legend(frameon=False)
    ax.set_title("Signed errors · F3, seed 1", loc="left")
    ax.set_xlabel("Observed minus predicted use")
    ax.set_ylabel("Cases")
    bx.scatter(
        np.arange(len(d)),
        d.score * 100,
        c=np.where(d.alert == "normal", navy, red),
        s=9,
    )
    bx.axhline(
        d.threshold.iloc[0] * 100, ls="--", color=red, label="Calibration threshold"
    )
    bx.set_title("Daily anomaly scores", loc="left")
    bx.set_ylabel("Absolute error / prior weekly mean (%)")
    bx.set_xlabel("Test case, ordered by area and date")
    bx.legend(frameon=False)
    save(fig, "04_residuals")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for status, color in [("normal", navy), ("high", red), ("low", teal)]:
        subset = d[d.alert == status]
        ax.plot(
            range(-7, 0),
            subset[[f"attention_lag_{i}" for i in range(7, 0, -1)]].mean() * 100,
            marker="o",
            color=color,
            label=f"{status.title()} (n={len(subset)})",
        )
    ax.set_title("Mean attention by alert status · F3, seed 1", loc="left")
    ax.set_xlabel("Days before forecast date")
    ax.set_ylabel("Mean attention weight (%)")
    ax.legend(frameon=False)
    save(fig, "05_attention")
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    f = stats[stats.group == "F3"]
    labels = f[f.test == "temporal"].sort_values("mean").model.tolist()
    for name, shift, color in [("temporal", -0.15, navy), ("held-out", 0.15, teal)]:
        if name not in set(f.test):
            continue
        a = f[f.test == name].set_index("model").loc[labels]
        ax.barh(
            np.arange(len(a)) + shift,
            a["mean"],
            height=0.28,
            color=color,
            xerr=a["std"].fillna(0),
            capsize=3,
            label=name.title(),
        )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean city MAE in source units · bars show ±1 SD across seeds")
    ax.set_title("Next-day forecast errors · 22–31 January 2023", loc="left", pad=12)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, "06_model_comparison")


if __name__ == "__main__":
    figures()
