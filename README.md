# Urban Water | Daily indoor water demand

This project forecasts next-day residential indoor water use for 39 US metropolitan
areas using [HydroShare data](data/hydroshare/SOURCE.md) from 1 December 2022 to
31 January 2023. The 2,418 observations describe the study sample. They cannot
estimate total municipal demand or establish year-round patterns.

## Start the dashboard

Use Python 3.12. For a Git clone, build the Angular interface once with Node 24 and npm 11.

```bash
cd frontend
npm ci
npm run build
cd ..
python3 start_water.py
```

The packaged demo includes the frontend and trained model. Run only
`python3 start_water.py` in its UrbanWater directory. Visit
[the local dashboard](http://127.0.0.1:8000), register and sign in.
See [setup and testing](START_HERE.md) for environment details.

## Explore the study

- **HydroShare · Daily** shows the initial forecast, correction, final forecast,
  observations and anomaly flags for the ten test dates. The forecast for
  1 February 2023 has no observed outcome in this dataset.
- **62-day consumption** plots daily use and a trailing seven-day average.
- **Custom forecast** takes ten consecutive observations for one area. Supply
  the next actual value to check for an anomaly. Inputs stay out of training.
- **Model comparison** compares three neural models, three simple baselines and
  the corrected forecast for the same area and dates.
- **Ask HydroShare** answers a fixed set of questions from the selected area's
  results. It runs locally without an external language model.
- **Reports and downloads** provides seven CSVs covering all areas, training,
  predictions, metrics, alerts and simulated deviations.

## Method and findings

A causal CNN extracts local patterns. An LSTM processes the sequence and temporal
attention weights the seven hidden states. Inputs combine consumption, calendar,
temperature and precipitation. The final forecast always adds the mean of the
three most recent observed minus initial prediction errors. When the next
observation arrives, the detector compares the scaled absolute corrected error
with a calibrated threshold. A flag calls for review and cannot confirm a leak.

The full run used five seeds. On later dates the mean city MAE was 4.733 for
CNN-LSTM, 5.195 for CNN-LSTM-Attention and 6.150 after correction. Lower is better.
Correction increased error in this experiment. The dashboard shows seed 1.
See [research protocol and complete comparison](RESEARCH.md) for splits and limitations.

## Code

- `src/water_forecast/` contains data checks, models, correction, detection and metrics.
- `run_hydroshare.py` trains the models. `plot_hydroshare.py` generates figures.
- `api/dashboard_app.py` serves the compiled frontend and the FastAPI routes in `dashboard/`.
- `frontend/src/app/dash/` contains the Angular views and session controls.
- `tests/` covers forecasting, replay, access control and API contracts.

Data credit goes to Naseri, Bernosky, Mayer and Marston (2025), distributed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The forecasts, metrics and visualisations are derived from the cited source.
