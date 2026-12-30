# Next-day indoor consumption and anomaly analysis

The study uses [Naseri et al. (2025)](https://doi.org/10.4211/hs.a1e41cd27df54ecf926443b395fd18ef).
See data/hydroshare/SOURCE.md for attribution and input provenance. The target is the
value in mean_daily_city_vol_total.csv. The code deliberately leaves the physical unit
unspecified. The sample covers 39 US metropolitan areas during one winter.

## Measured results

Each number is the mean of the 39 city MAEs, averaged across seeds 1–5. Each area
contributes ten test dates (22–31 January 2023). F3 combines history, calendar and
weather. The held-out test reuses the dates but refits the models without the target cities.

| Method | Later dates | Held-out cities |
|---|---:|---:|
| Yesterday | 7.934 | 7.934 |
| Prior seven-day mean | 6.204 | 6.204 |
| Same weekday last week | 5.727 | 5.727 |
| LSTM | 4.835 | 5.209 |
| CNN-LSTM | 4.733 | 4.959 |
| CNN-LSTM-Attention | 5.195 | 5.034 |
| CNN-LSTM-Attention with correction | 6.150 | 6.009 |

The uncorrected CNN-LSTM had the lowest average F3 error in both tests. The mandatory
three-error adjustment increased error compared with the raw attention model in both
tests. The dashboard keeps the corrected estimate as the final forecast and shows
the initial estimate separately. These results do not establish that correction helps.
The time span limits conclusions about annual patterns and transfer to Kharghar.

## Protocol

* Join on case-normalised MSA and day. Require 2,418 unique complete keys. Use the
  past seven observed daily values and available weather. For each history row,
  include the next day's known weekday, weekend flag and observed US federal holiday.
  No target-day weather, end-use components, city IDs or alternative target measures enter the model.
* Train on 8 Dec–11 Jan, select checkpoints on 12–15 Jan, initialise forecast errors
  on 16–18 Jan and calibrate on 19–21 Jan. Test on 22–31 Jan. All dates span Dec 2022
  and Jan 2023. Forecasts are one step ahead with observations updated daily.
* Each input window supplies its own demand mean and standard deviation. Weather
  scaling uses only training areas and past training inputs. Decoder outputs return to
  the source scale before any correction. A shared causal CNN (16 filters, width 3)
  precedes a 32-unit LSTM. A scalar linear score and softmax combine seven states.
  Output layers have 16 hidden units and one linear prediction. Training uses
  dropout 0.2, Adam at 0.001, MAE loss, batches of 32, up to 100 epochs and patience 10.
* F0 uses history alone, F1 adds calendar, F2 adds weather to F0 and F3 combines
  both. F4 was conditional on verified pre-existing descriptors. The workbook's
  time-varying household summaries lack that guarantee and were excluded.
* Full execution fits 135 networks across four temporal feature sets and five F3
  held-out folds, three architectures and five seeds. The folds use 8/8/8/8/7 areas
  shuffled with NumPy default_rng(42). Held-out histories initialise their own
  residuals after fitting. Calibration excludes held-out areas.
* Each initial error equals observed minus initial use. Add the mean of the previous
  three signed errors from the same area. Divide the absolute corrected error by
  the prior week's mean absolute consumption. Flag a high or low alert above the
  pooled calibration 95th percentile. A zero denominator yields unavailable.
* Seed 1 produced 46 alerts (27 high and 19 low) on 390 temporal test observations.
  No labelled events are provided. Simulated ±10%, ±20% and ±30% changes affect
  only the scored observation, keeping the history and prediction fixed.
  Sensitivity to these changes does not measure real-world leak detection accuracy.

## Files in outputs/hydroshare

* daily.pt and dashboard.csv are the F3 seed 1 checkpoint and matching test rows.
* summary.csv gives mean city MAE and between-seed standard deviation. metrics.csv
  provides MAE, RMSE, signed bias, WAPE and R² by city and pooled (ALL).
* predictions.csv includes dates, areas, seeds, feature groups, folds, predictions,
  lag errors, scores, alert directions and attention weights. Fold 0 is temporal.
  Each positive fold identifies a group excluded from fitting. The 9,750 rows are
  repeated evaluations, not 9,750 independent observations.
* training.csv contains loss curves. alerts.csv and sensitivity.csv report actual
  alert counts and controlled changes separately. figures contains the plots.
* The legacy Kharghar workflow reports scores for its averaged walk-forward forecasts
  in metrics.csv. per_seed_summary.csv preserves averages of per-seed metrics.

The original Git checkout did not track trained weights. The included billing
checkpoint was regenerated from the original 32 aggregate bills. The two-trial,
two-seed, 60-epoch-cap billing run selected CNN-LSTM. It is separate from HydroShare.
