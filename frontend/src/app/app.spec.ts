import { answerFor } from "./dash/hydroshare";
import { dashRoutes } from "./dash/routes";
describe("HydroShare", () => {
  const f = {
    date: "2023-02-01",
    actual: null,
    initial: 10,
    correction: 2,
    final: 12,
    alert: "pending",
    score: null,
    threshold: 0.1,
    attention: [],
  };
  const d = {
    msa: "Example",
    series: [],
    next: f,
    history: [],
    rows: [
      { ...f, alert: "high" },
      { ...f, alert: "normal" },
    ],
    metrics: [{ model: "LSTM", mae: 1, rmse: 1, wape: 1, r2: 0, bias: 0 }],
  };
  it("uses the corrected forecast", () =>
    expect(answerFor("forecast", d, "")).toContain("12.00"));
  it("counts flagged days", () =>
    expect(answerFor("alerts", d, "")).toContain("1 alert in 2"));
  it("uses city metrics", () =>
    expect(answerFor("best model", d, "")).toContain("LSTM"));
  it("routes to the daily study", () =>
    expect(
      dashRoutes.find((r) => r.path === "")?.children?.[0].redirectTo,
    ).toBe("hydroshare"));
});
