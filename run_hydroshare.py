"""Train all HydroShare configurations or just the primary configuration."""

import argparse
import sys
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from water_forecast import hydro as h


def fit(x, target, who, variant, group, seed, epochs):
    torch.manual_seed(seed)
    model = h.network(variant, group)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = torch.nn.L1Loss()

    def subset(a, b):
        return (
            x[who, a - 7 : b - 7].flatten(0, 1),
            target[who, a - 7 : b - 7].flatten(),
        )

    tx, ty = subset(7, h.TRAIN)
    vx, vy = subset(h.TRAIN, h.VALID)
    best = float("inf")
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(tx)).split(32):
            opt.zero_grad()
            err = loss(model(tx[idx]), ty[idx])
            err.backward()
            opt.step()
            total += err.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss(model(vx), vy).item()
        history.append((variant, ep, total / len(tx), val))
        if val < best:
            state, best, best_ep = deepcopy(model.state_dict()), val, ep
        if ep - best_ep >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred, attention = model.predict_with_attention(x.flatten(0, 1))
    return model, pred.numpy().reshape(x.shape[:2]), attention, history


def run(names, data, fold, hold, group, seed, epochs, out):
    train = np.setdiff1d(np.arange(len(data)), hold)
    test = hold if fold else train
    weather = data[train, : h.TRAIN - 1, 1:]
    mean = weather.mean((0, 1))
    sd = weather.std((0, 1))
    sd[sd == 0] = 1
    x, mu, scale, den = h.windows(data, h.START, mean, sd, group)
    y = data[:, :, 0]
    target = torch.tensor((y[:, 7:] - mu[:, :-1]) / scale[:, :-1], dtype=torch.float32)
    start = h.TEST - 7
    frame = pd.DataFrame(
        {
            "msa": np.repeat(np.array(names)[test], 10),
            "date": np.tile(
                pd.date_range("2023-01-22", periods=10).strftime("%Y-%m-%d"), len(test)
            ),
            "seed": seed,
            "group": group,
            "fold": fold,
        }
    )

    def put(name, v):
        frame[name] = v[test, -10:].ravel()

    put("actual", y)
    put("yesterday", y[:, :-1])
    put("weekly_mean", mu[:, :-1])
    put("last_week", y[:, :-7])
    histories = []
    for variant in h.VARIANTS:
        model, pred, att, logs = fit(x, target, train, variant, group, seed, epochs)
        raw = mu + pred * scale
        put(variant, raw[:, :-1])
        histories.extend(logs)
        if variant != h.HYBRID:
            continue
        # Initial forecast errors 16–18 Jan enable corrected predictions from 19 Jan.
        final, errors = h.correct(
            raw[:, h.VALID - 7 : start], y[:, h.VALID : h.TEST - 1]
        )
        observed = y[:, h.WARM :]
        denominator = den[:, h.WARM - 7 : start]
        scores = h.score(observed, final, denominator)
        limit = float(np.nanquantile(scores[train, : h.CAL - h.WARM], 0.95))
        if not np.isfinite(limit):
            raise ValueError("No calibration scores.")
        put("final", final)
        put("correction", errors.mean(2))
        for k in range(3):
            put(f"error_lag_{3 - k}", errors[:, :, k])
        put("scale", denominator)
        put("score", scores)
        frame["threshold"] = limit
        put("alert", h.classify(observed, final, scores, limit))
        weights = att.numpy().reshape(*x.shape[:2], 7)
        for k in range(7):
            put(f"attention_lag_{7 - k}", weights[:, :-1, k])
        if (group, fold, seed) == ("F3", 0, 1):
            torch.save(
                dict(
                    weights=model.state_dict(),
                    mean=mean.tolist(),
                    sd=sd.tolist(),
                    threshold=limit,
                ),
                out / "daily.pt",
            )
    history = pd.DataFrame(
        histories, columns=["model", "epoch", "loss", "validation_mae"]
    )
    return frame, history.assign(group=group, fold=fold, seed=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="All five seeds, F0–F3 and five F3 holdout folds",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=h.OUT)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        parser.error("Use 1–100 epochs.")
    torch.set_num_threads(1)
    names, data = h.load_data()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    work = [("F3", 0, [])]
    if args.full:
        work += [(g, 0, []) for g in ("F0", "F1", "F2")]
        groups = np.array_split(np.random.default_rng(42).permutation(39), 5)
        work += [("F3", i, a) for i, a in enumerate(groups, 1)]
    frames, logs = [], []
    for group, fold, hold in work:
        for seed in range(1, 6 if args.full else 2):
            print(group, fold, seed, flush=True)
            f, l = run(names, data, fold, hold, group, seed, args.epochs, out)
            frames.append(f)
            logs.append(l)
            if len(frames) == 1:
                f.to_csv(out / "dashboard.csv", index=False)
    pd.concat(frames).to_csv(out / "predictions.csv", index=False)
    pd.concat(logs).to_csv(out / "training.csv", index=False)
    (out / "run.json").write_text(
        json.dumps(
            dict(
                epochs=args.epochs,
                full=args.full,
                torch=torch.__version__,
                areas=names,
                records=2418,
                windows=2145,
                training=1365,
                selection=156,
                warmup=117,
                calibration=117,
                test=390,
            ),
            indent=2,
        )
    )
    from water_forecast.hydro_report import report

    report(out)


if __name__ == "__main__":
    main()
