import numpy as np
import pandas as pd
import pytest
import torch
from water_forecast import hydro as h


def test_no_future_information():
    a = np.ones((1, 12, 3))
    before = h.windows(a, h.START, [0, 0], [1, 1], "F3")
    a[0, 7] = [108, 10, 55]
    after = h.windows(a, h.START, [0, 0], [1, 1], "F3")
    assert before[0].shape == (1, 6, 7, 6)
    for x, y in zip(before, after):
        assert np.array_equal(x[0, 0], y[0, 0])
    assert not torch.equal(before[0][0, 1], after[0][0, 1])


def test_rolling_correction_sign_and_timing():
    raw = np.full((2, 5), 10.0)
    actual = np.array([[9, 13, 11, 16], [9, 8, 7, 6]])
    final, prior = h.correct(raw, actual)
    np.testing.assert_allclose(final, [[11, 10 + 10 / 3], [8, 7]])
    assert prior[0, 0].tolist() == [-1, 3, 1]


def test_score_and_threshold():
    actual = np.array([0.0, 5.0, 10.0, 15.0])
    preds = np.full(4, 10.0)
    s = h.score(actual, preds, np.array([0.0, 10.0, 10.0, 10.0]))
    assert h.classify(actual, preds, s, 0.4).tolist() == [
        "unavailable",
        "low",
        "normal",
        "high",
    ]
    assert h.classify(actual, preds, s, 0.5)[1] == "normal"


@pytest.mark.parametrize("variant", h.VARIANTS)
def test_architecture(variant):
    net = h.network(variant, "F3").eval()
    x = torch.randn(3, 7, 6)
    pred, w = net.predict_with_attention(x)
    assert pred.shape == (3,)
    if w is not None:
        torch.testing.assert_close(w.sum(1), torch.ones(3))
    if net.use_cnn:
        z = x.clone()
        z[:, 5:] += 8
        torch.testing.assert_close(
            net.cnn(x.transpose(1, 2))[:, :, :5], net.cnn(z.transpose(1, 2))[:, :, :5]
        )


def test_source_and_held_out_replay():
    names, data = h.load_data()
    assert data.shape == (39, 62, 3)
    assert names[0] == "Atlanta, GA" and abs(data[0, 0, 1] - 9.466694) < 1e-5
    if not (h.OUT / "daily.pt").exists():
        pytest.skip("Train daily.pt first")
    rows = pd.read_csv(h.OUT / "dashboard.csv")
    bundle = h.load_bundle()
    for i in [0, 17, 38]:
        r = rows.loc[rows.msa == names[i]].iloc[0]
        pred = h.forecast(bundle, data[i, 42:52], "2023-01-12", r.actual)
        assert pred["date"] == r.date and pred["alert"] == r.alert
        assert pred["final"] == pytest.approx(r.final, abs=1e-4)
        assert pred["initial"] == pytest.approx(r.cnn_lstm_attention, abs=1e-4)


def test_daily_endpoints(client):
    from dashboard import auth

    for path in ["areas", "results?msa=x", "download/dashboard"]:
        assert client.get("/api/hydroshare/" + path).status_code == 401
    if not (h.OUT / "daily.pt").exists():
        pytest.skip("Train daily.pt first")
    from api.dashboard_app import app

    app.dependency_overrides[auth.current_user] = lambda: {"id": 1}
    try:
        base = "/api/hydroshare/"
        names = client.get(base + "areas").json()
        assert len(names) == 39
        result = client.get(base + "results", params={"msa": names[0]}).json()
        assert len(result["rows"]) == 10
        assert len(result["series"]) == 62
        assert result["series"][-10:] == pytest.approx(
            [r["actual"] for r in result["rows"]]
        )
        for row in result["rows"]:
            assert row["initial"] + row["correction"] == pytest.approx(row["final"])
        assert client.get(base + "results?msa=invalid").status_code == 404
        body = {
            "history": [
                dict(day=f"2023-01-{22 + i}", demand=y, temperature=t, rain=p)
                for i, (y, t, p) in enumerate(result["history"])
            ]
        }

        def call():
            return client.post(base + "forecast", json=body)

        pred = call().json()
        assert pred["alert"] == "pending" and pred["date"] == "2023-02-01"
        body["actual"] = pred["final"] * 3
        trial = call().json()
        assert trial["final"] == pred["final"] and trial["alert"] == "high"
        body["history"][1]["day"] = "2023-01-22"
        assert call().status_code == 422
        assert client.get(base + "download/dashboard").status_code == 200
    finally:
        app.dependency_overrides.pop(auth.current_user)
