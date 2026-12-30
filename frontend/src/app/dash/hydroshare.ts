import { ActivatedRoute } from "@angular/router";
import { DChart } from "./dashboard-chart";
import { Component, computed, inject, signal } from "@angular/core";
import { FormsModule } from "@angular/forms";
import { ChartConfiguration } from "chart.js";
import { Dash, baseOptions, COLORS, errText, fmt } from "./core";

type Forecast = {
  date: string;
  initial: number;
  correction: number;
  final: number;
  actual: number | null;
  alert: string;
  score: number | null;
  threshold: number;
  attention: number[];
};
type Result = {
  msa: string;
  series: number[];
  rows: Forecast[];
  next: Forecast;
  history: number[][];
  metrics: {
    model: string;
    mae: number;
    rmse: number;
    wape: number;
    r2: number | null;
    bias: number;
  }[];
};

@Component({
  standalone: true,
  imports: [FormsModule, DChart],
  styles: [
    `
      :host {
        display: block;
        min-width: 0;
      }
      .controls {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: end;
      }
      h2 {
        letter-spacing: -0.5px;
      }
      .flag {
        font-weight: 600;
        color: #a63b16;
        background: #fff2e4;
      }
      .ok {
        color: #116f61;
      }
      summary {
        font-weight: 600;
        cursor: pointer;
      }
      .d-card b {
        font-variant-numeric: tabular-nums;
      }
      .d-table td {
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
      }
      .d-card {
        min-width: 0;
      }
      textarea {
        min-height: 188px;
        width: 100%;
        background: #f5f9ff;
        color: #132c4c;
        border: 1px solid #bdcfe5;
        font: 13px/1.55 monospace;
        padding: 10px;
        border-radius: 8px;
      }
      .forecast {
        padding: 14px;
        background: #e8f6f3;
        border-radius: 10px;
        margin-top: 12px;
      }
      .tag {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1.3px;
        color: #147268;
        font-weight: 700;
      }
      .d-cards {
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      }
      p {
        line-height: 1.45;
      }
    `,
  ],
  template: `
    <div class="d-pagehead">
      <div>
        <span class="tag">HydroShare · Residential indoor use</span>
        <h2>{{ title }}</h2>
      </div>
      @if (page !== "reports") {
        <label class="d-field"
          >Metropolitan area
          <select
            aria-label="Metropolitan area"
            [ngModel]="city()"
            (ngModelChange)="load($event)"
          >
            @for (a of areas(); track a) {
              <option [value]="a">{{ a }}</option>
            }
          </select></label
        >
      }
    </div>
    @if (error()) {
      <div class="d-alert err" role="alert">{{ error() }}</div>
    }
    @if (result(); as d) {
      @if (page === "analytics") {
        <section class="d-panel">
          <h3>{{ d.msa }} · 1 Dec 2022 – 31 Jan 2023</h3>
          <p class="d-muted">
            Observed indoor use in source units across all 62 days. The
            seven-day average uses only current and previous observations.
          </p>
          @if (trend(); as config) {
            <d-chart
              [config]="config"
              label="Daily consumption and seven-day average"
            />
          }
          <p>{{ summary(d) }}</p>
        </section>
      }
      @if (page === "chatbot") {
        <section class="d-panel">
          <h3>Ask about {{ d.msa }}</h3>
          <p class="d-muted">
            Local, rule-based answers from the selected area's observations and
            forecasts. Model scores cover 22–31 January 2023, F3 seed 1.
          </p>
          <div class="d-row">
            @for (q of prompts; track q) {
              <button class="d-btn sm" (click)="ask(q, d)">{{ q }}</button>
            }
          </div>
          @for (item of chat(); track $index) {
            <p>
              <b>{{ item.question }}</b>
            </p>
            <p>{{ item.answer }}</p>
          }
          <form class="d-form" (ngSubmit)="ask(question, d)">
            <label class="d-field"
              >Your question<input
                name="question"
                [(ngModel)]="question"
                maxlength="300"
                placeholder="How many alerts?"
                required /></label
            ><button class="d-btn primary">Ask</button>
          </form>
        </section>
      }
      @if (page === "hydroshare") {
        <div class="d-cards">
          <div class="d-card hl">
            <span>1 Feb 2023 · Final forecast</span
            ><b>{{ fmt(d.next.final, 2) }}</b
            ><small>Actual use pending</small>
          </div>
          <div class="d-card">
            <span>Initial forecast</span><b>{{ fmt(d.next.initial, 2) }}</b
            ><small>CNN-LSTM-Attention</small>
          </div>
          <div class="d-card">
            <span>Residual correction</span
            ><b>{{ fmt(d.next.correction, 2) }}</b
            ><small>Mean error · 29–31 Jan</small>
          </div>
          <div class="d-card">
            <span>Alerts · 22–31 Jan</span
            ><b>{{ flags() }} / {{ d.rows.length }}</b
            ><small>Review unusual observations</small>
          </div>
        </div>
        <section class="d-panel">
          <h3>{{ d.msa }} · 22–31 January 2023</h3>
          <p class="d-muted">
            One-day forecasts using seven days of history, calendar and weather.
            The chart shows historical test cases in source units. F3 · seed 1.
          </p>
          @if (chart(); as config) {
            <d-chart
              [config]="config"
              [height]="285"
              label="Observed and predicted indoor use by date"
            />
          }
        </section>
        <section class="d-panel">
          <div class="d-pagehead">
            <h3>Daily observations</h3>
            <label
              ><input
                type="checkbox"
                [ngModel]="alertsOnly()"
                (ngModelChange)="alertsOnly.set($event)"
              />
              Alerts only</label
            >
          </div>
          <p class="d-muted">
            An alert means the absolute forecast error exceeded
            {{ fmt(d.next.threshold * 100, 2) }}% of the prior week's mean use.
            It does not establish a leak.
          </p>
          <div class="d-scroll">
            <table class="d-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Initial</th>
                  <th>Correction</th>
                  <th>Final</th>
                  <th>Actual</th>
                  <th>Score</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                @for (r of filtered(); track r.date) {
                  <tr>
                    <td>{{ r.date }}</td>
                    <td>{{ fmt(r.initial, 2) }}</td>
                    <td>{{ fmt(r.correction, 2) }}</td>
                    <td>{{ fmt(r.final, 2) }}</td>
                    <td>{{ fmt(r.actual, 2) }}</td>
                    <td>{{ percent(r.score) }}</td>
                    <td [class]="r.alert === 'normal' ? 'ok' : 'flag'">
                      {{ r.alert }}
                    </td>
                  </tr>
                } @empty {
                  <tr>
                    <td colspan="7">
                      No alerts for this area in the test period.
                    </td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        </section>
      }
      @if (page === "hydroshare" || page === "predict") {
        <details class="d-panel" [open]="page === 'predict'">
          <summary>Run a forecast with ten daily observations</summary>
          <p>
            Edit the sample for one area or paste ten consecutive rows without a
            header. Each row contains date (YYYY-MM-DD), use, temperature and
            precipitation, in the source units. The first three predictions
            initialise the correction.
          </p>
          <textarea
            aria-label="Daily observations"
            [ngModel]="input"
            (ngModelChange)="input = $event; trial.set(null)"
            spellcheck="false"
          ></textarea>
          <div class="controls">
            <label class="d-field"
              >Next day's actual use (if known)
              <input
                type="number"
                min="0"
                step="any"
                [ngModel]="actual"
                (ngModelChange)="actual = $event; trial.set(null)"
            /></label>
            <button
              class="d-btn primary"
              [disabled]="busy()"
              (click)="predict()"
            >
              Run forecast
            </button>
          </div>
          @if (problem()) {
            <p class="neg" role="alert">{{ problem() }}</p>
          }
          @if (trial(); as f) {
            <div class="forecast" role="status">
              <b>{{ f.date }} · Corrected forecast {{ fmt(f.final, 2) }}</b>
              <p>
                Initial {{ fmt(f.initial, 2) }} · Correction
                {{ fmt(f.correction, 2) }} · Alert {{ f.alert }} · Score
                {{ percent(f.score) }}
              </p>
              <small
                >Attention by day, oldest to newest ·
                @for (w of f.attention; track $index) {
                  {{ fmt(100 * w, 1) }}%
                }
              </small>
            </div>
          }
        </details>
      }
      @if (page === "hydroshare" || page === "models") {
        <section class="d-panel">
          <h3>Model comparison · {{ d.msa }} · 22–31 January 2023 · F3 seed 1</h3>
          <div class="d-scroll">
            <table class="d-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>WAPE (%)</th>
                  <th>R²</th>
                  <th>Bias</th>
                </tr>
              </thead>
              <tbody>
                @for (m of d.metrics; track m.model) {
                  <tr [class.best]="m.model === 'Corrected hybrid'">
                    <td>{{ m.model }}</td>
                    <td>{{ fmt(m.mae, 2) }}</td>
                    <td>{{ fmt(m.rmse, 2) }}</td>
                    <td>{{ fmt(m.wape, 2) }}</td>
                    <td>{{ fmt(m.r2, 3) }}</td>
                    <td>{{ fmt(m.bias, 2) }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
          <p class="d-muted">
            The highlighted row is the deployed forecast. Lower MAE means
            smaller average errors. R² can be negative with only ten dates.
          </p>
        </section>
      }
      @if (page === "hydroshare" || page === "reports") {
        <section class="d-panel">
          <h3>Download research data · All areas</h3>
          <div class="d-row">
            @for (file of files; track file) {
              <button class="d-btn sm" (click)="save(file)">
                {{ file }}.csv
              </button>
            }
          </div>
          <p class="d-muted">
            Source · Naseri et al. (2025),
            <a
              href="https://doi.org/10.4211/hs.a1e41cd27df54ecf926443b395fd18ef"
              >HydroShare</a
            >, CC BY 4.0. Derived forecasts cover a short winter period in 39 US
            areas.
          </p>
        </section>
      }
    } @else if (!error()) {
      <p role="status">Loading daily forecasts…</p>
    }
  `,
})
export class HydroShare {
  page = inject(ActivatedRoute).snapshot.routeConfig?.path ?? "hydroshare";
  title =
    new Map([
      ["analytics", "Consumption trends"],
      ["predict", "Custom forecast"],
      ["models", "Model comparison"],
      ["chatbot", "Ask HydroShare"],
      ["reports", "Research reports"],
    ]).get(this.page) ?? "Daily forecasts & anomaly detection";
  question = "";
  prompts = [
    "Next forecast",
    "Residual correction",
    "Alerts",
    "Best model",
    "Peak use",
  ];
  chat = signal<{ question: string; answer: string }[]>([]);
  day(i: number) {
    return new Date(Date.UTC(2022, 11, 1 + i)).toISOString().slice(0, 10);
  }
  summary(d: Result) {
    const peak = Math.max(...d.series);
    return (
      "Mean daily use was " +
      fmt(d.series.reduce((a, b) => a + b, 0) / d.series.length, 2) +
      " source units. Peak use was " +
      fmt(peak, 2) +
      " on " +
      this.day(d.series.indexOf(peak)) +
      "."
    );
  }
  trend = computed<ChartConfiguration | null>(() => {
    const a = this.result()?.series;
    if (!a) return null;
    return {
      type: "line",
      options: baseOptions("Date", "Source units"),
      data: {
        labels: a.map((_, i) => this.day(i).slice(5)),
        datasets: [
          {
            label: "Daily use",
            data: a,
            borderColor: COLORS.blue,
            pointRadius: 2,
          },
          {
            label: "Seven-day mean",
            data: a.map((_, i) =>
              i < 6
                ? null
                : a.slice(i - 6, i + 1).reduce((x, y) => x + y, 0) / 7,
            ),
            borderColor: COLORS.teal,
            pointRadius: 0,
          },
        ],
      },
    };
  });
  ask(text: string, d: Result) {
    const question = text.trim();
    if (!question) return;
    const answer = answerFor(question, d, this.summary(d));
    this.chat.update((list) => [...list.slice(-9), { question, answer }]);
    this.question = "";
  }
  api = inject(Dash);
  fmt = fmt;
  areas = signal<string[]>([]);
  city = signal("");
  result = signal<Result | null>(null);
  error = signal("");
  problem = signal("");
  alertsOnly = signal(false);
  busy = signal(false);
  input = "";
  actual: number | null = null;
  trial = signal<Forecast | null>(null);
  files = [
    "dashboard",
    "summary",
    "metrics",
    "alerts",
    "sensitivity",
    "training",
    "predictions",
  ];
  flags = computed(
    () =>
      this.result()?.rows.filter((r) => ["high", "low"].includes(r.alert))
        .length,
  );
  filtered = computed(
    () =>
      this.result()?.rows.filter(
        (r) => !this.alertsOnly() || ["high", "low"].includes(r.alert),
      ) ?? [],
  );
  percent = (v: number | null) => (v === null ? "—" : fmt(100 * v, 2) + "%");
  chart = computed<ChartConfiguration | null>(() => {
    const rows = this.result()?.rows;
    if (!rows) return null;
    return {
      type: "line",
      options: baseOptions("January 2023", "Source units"),
      data: {
        labels: rows.map((r) => r.date.slice(-2)),
        datasets: [
          {
            label: "Actual",
            data: rows.map((r) => r.actual),
            borderColor: COLORS.navy,
            pointBackgroundColor: rows.map((r) =>
              r.alert === "normal" ? COLORS.navy : COLORS.red,
            ),
            pointRadius: rows.map((r) => (r.alert === "normal" ? 3 : 6)),
          },
          {
            label: "Initial",
            data: rows.map((r) => r.initial),
            borderColor: COLORS.grey,
            borderDash: [5, 4],
          },
          {
            label: "Corrected",
            data: rows.map((r) => r.final),
            borderColor: COLORS.teal,
          },
        ],
      },
    };
  });
  constructor() {
    this.api.get<string[]>("/hydroshare/areas").subscribe({
      next: (a) => {
        this.areas.set(a);
        const previous = sessionStorage.getItem("hydroArea") ?? "";
        this.load(a.includes(previous) ? previous : a[0]);
      },
      error: (e) => this.error.set(errText(e)),
    });
  }
  load(msa: string) {
    this.city.set(msa);
    sessionStorage.setItem("hydroArea", msa);
    this.chat.set([]);
    this.question = "";
    this.result.set(null);
    this.error.set("");
    this.trial.set(null);
    this.problem.set("");
    this.actual = null;
    this.alertsOnly.set(false);
    this.api.get<Result>("/hydroshare/results", { msa }).subscribe({
      next: (d) => {
        if (this.city() !== d.msa) return;
        this.input = d.history
          .map((r, i) => ["2023-01-" + (22 + i), ...r].join(","))
          .join("\n");
        this.result.set(d);
      },
      error: (e) => {
        if (msa === this.city()) this.error.set(errText(e));
      },
    });
  }
  predict() {
    this.problem.set("");
    this.trial.set(null);
    const rows = this.input
      .trim()
      .split(/\r?\n/)
      .map((r) => r.split(",").map((s) => s.trim()));
    if (
      rows.length !== 10 ||
      rows.some(
        (r) =>
          r.length !== 4 ||
          r.includes("") ||
          r.slice(1).some((s) => !Number.isFinite(+s)),
      )
    ) {
      this.problem.set(
        "Enter ten rows of date, use, temperature and precipitation.",
      );
      return;
    }
    const history = rows.map(([day, y, t, p]) => ({
      day,
      demand: +y,
      temperature: +t,
      rain: +p,
    }));
    this.busy.set(true);
    const key = [this.input, this.actual, this.city()].join("|");
    this.api
      .post<Forecast>("/hydroshare/forecast", { history, actual: this.actual })
      .subscribe({
        next: (f) => {
          this.busy.set(false);
          if (key === [this.input, this.actual, this.city()].join("|"))
            this.trial.set(f);
        },
        error: (e) => {
          this.busy.set(false);
          this.problem.set(errText(e));
        },
      });
  }
  save(file: string) {
    this.api.download(
      "/hydroshare/download/" + file,
      "hydroshare_" + file + ".csv",
      (s) => this.error.set(s),
    );
  }
}

export function answerFor(q: string, d: Result, summary: string): string {
  const f = d.next;
  if (/alert|anomal|leak|unusual/i.test(q)) {
    const flags = d.rows.filter((r) => ["high", "low"].includes(r.alert));
    return (
      flags.length +
      (flags.length === 1 ? " alert in " : " alerts in ") +
      d.rows.length +
      " test days. " +
      flags.map((r) => r.date + " (" + r.alert + ")").join(", ") +
      " These are deviations for review. No leak labels are available."
    );
  }
  if (/residual|correct/i.test(q))
    return (
      "The mean of the last three observed minus initial forecast errors adds " +
      fmt(f.correction, 2) +
      " to the initial forecast of " +
      fmt(f.initial, 2) +
      ", giving " +
      fmt(f.final, 2) +
      " source units."
    );
  if (/best|model|mae|compar/i.test(q)) {
    const best = d.metrics.reduce((a, b) => (a.mae <= b.mae ? a : b));
    return (
      best.model +
      " had the smallest mean absolute error (" +
      fmt(best.mae, 2) +
      ") among the compared methods."
    );
  }
  if (/forecast|tomorrow|predict|next/i.test(q))
    return (
      "The corrected forecast for " +
      f.date +
      " is " +
      fmt(f.final, 2) +
      " source units. An alert requires an observation for that date."
    );
  if (/peak|mean|use|consumption|average|highest/i.test(q)) return summary;
  return "Try asking about the next forecast, correction, alerts, best model or peak use.";
}
