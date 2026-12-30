# Urban Water | HydroShare edition

Built from aaka1412/urban-water-cnn-lstm-am at d61fd271a4cae7e89609cb52db2971530fd1a601.
The ZIP includes the built Angular UI, the daily PyTorch checkpoint, the source data for
the daily study, aggregate Kharghar history, a regenerated billing model, and experiment results.
Keep your existing project in a separate folder. The ZIP has no Git history, credentials,
user database, customer-level billing sheets or installed dependencies.

## Start locally

1. Extract the ZIP to a writable folder. Install 64-bit Python 3.12 and make sure pip is available.
2. On Windows double-click Start-Windows.bat. On Linux or macOS run
   `python3 start_water.py` in the extracted project directory. On Debian/Ubuntu install
   python3-venv if Python reports that ensurepip is unavailable.
3. First launch creates .water-venv and downloads Python dependencies. Allow several minutes
   and a few GB of free space. The application starts once Uvicorn reports startup complete.
   Use http://127.0.0.1:8000, register a local user, then sign in. Stop with Ctrl+C.
4. Select **HydroShare · Daily**, choose an area and inspect the ten test dates.
   Open **Run a forecast** to try the prefilled history. Supply an observed value only
   when known. The score remains pending until that value is available. Editing the
   example is a stateless exercise and does not change data or retrain the network.

Use the same physical units as the source files. The interface requires ten consecutive
daily rows for one area, oldest first, without a header. Columns are ISO date, consumption,
mean temperature and precipitation. The network uses seven days. Three earlier rows allow
the service to reconstruct the three prior errors without storing a user's history.
The example forecast for 1 February 2023 is beyond the recorded sample. It is not a
current forecast or a verified result. Alerts flag observations for investigation.

## Results and reproduction

See RESEARCH.md, outputs/hydroshare/figures and outputs/hydroshare/summary.csv.
The packaged UI needs no npm build. To rebuild from source use Node 24 and npm 11,
then run `npm ci` and `npm run build` in frontend. To test Angular, run
`npm test -- --watch=false`. To run the backend manually, activate a Python
environment in the root, install PyTorch for your platform and run these commands.

    python -m pip install -r requirements-dashboard.txt
    python -m pytest -q
    python -m uvicorn api.dashboard_app:app --host 127.0.0.1 --port 8000

For a fresh research run, stop the server first. The following commands replace
the daily artifacts only. Use --output outputs/trial to keep another run isolated.

    python run_hydroshare.py --full
    python plot_hydroshare.py

Without --full, training produces one F3 seed only. The interactive dashboard uses
F3 seed 1 for both modes. The summary and raw CSVs cover all included runs.
If WATER_OUTPUTS_DIR is set, the dashboard reads its hydroshare subfolder.
The original billing upload route accepts billing data only.

## Existing Git checkout

Use the separate binary Git patch from the root of a clean checkout of the commit above.
First run `git apply --check HydroShare.patch`, then `git apply HydroShare.patch`.
The patch adds both HydroShare input files. It leaves existing models, DB and billing
records in place. Build Angular and run the full training commands above.
If a clean checkout has no billing output, run `python prepare_kharghar_totals.py`
with the original workbooks, then `python run_kharghar_experiment.py --trials 2 --epochs 60 --runs 2`.
The ZIP already includes these generated billing artifacts. Do not publish customer data.
