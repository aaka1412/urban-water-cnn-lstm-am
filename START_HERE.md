# Running the HydroShare dashboard

Use 64-bit Python 3.12 with pip and venv. The first launch needs internet access
and several GB of free space. On Ubuntu install python3-venv if ensurepip is missing.

## Packaged demo

Extract the archive. From UrbanWater run `python3 start_water.py` on Linux or macOS.
On Windows with Python 3.12 use Start-Windows.bat. The demo includes compiled
Angular assets, a trained checkpoint, the research reports and the source data.

## From Git

Run the following at the repository root with Node 24 and npm 11 available.

```bash
(cd frontend && npm ci && npm run build)
python3 start_water.py
```

The launcher prepares .water-venv and trains the full study if required outputs
are missing. The study completes 135 neural fits. Keep the terminal open until
Uvicorn starts. Open http://127.0.0.1:8000, register a username and password,
then sign in. Use Ctrl+C to stop. Rebuild Angular after editing TypeScript or styles.

## Checks and reproduction

From the repository root after setup, run the following in a Linux shell.
On Windows use .water-venv\Scripts\python.exe for the Python commands.

```bash
.water-venv/bin/python -m pytest -q
(cd frontend && npm test -- --watch=false)
```

Stop the server before regenerating all reports. The following replaces the
generated results in outputs/hydroshare. Keep a separate copy for comparisons.

```bash
.water-venv/bin/python run_hydroshare.py --full
.water-venv/bin/python plot_hydroshare.py
```

For a quick trial in a separate directory, use
`.water-venv/bin/python run_hydroshare.py --epochs 2 --output outputs/trial`.
Only the full run supports the five-seed results in RESEARCH.md.

## Accounts

Accounts, the signing key and audit log are local to instance/. Keep this folder
private. Optional shell variables are listed in .env.example. The dashboard
uses outputs/hydroshare by default. If WATER_OUTPUTS_DIR is set, place the
study under its hydroshare subfolder before serving.

To manage accounts and export the audit log, create an administrator with
`.water-venv/bin/python -m dashboard.create_admin --username admin` and use
the administrator sign-in page. This local research demo binds to 127.0.0.1.
