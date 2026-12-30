"""Local launcher. First run sets up an isolated Python environment if needed."""

from pathlib import Path
import os, platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
env = ROOT / ".water-venv"
python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not (ROOT / "frontend/dist/frontend/browser/index.html").exists():
    raise SystemExit("Build the UI first: cd frontend && npm ci && npm run build")
if sys.version_info[:2] not in [(3, 11), (3, 12), (3, 13)]:
    raise SystemExit(
        "Run this launcher with Python 3.11, 3.12 or 3.13. Python 3.12 is recommended."
    )
if not python.exists():
    venv.create(env, with_pip=True)
if not (env / "installed").exists():
    if sys.platform in ("win32", "linux") and platform.machine().lower() in (
        "amd64",
        "x86_64",
    ):
        subprocess.check_call(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "torch==2.6.0",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ]
        )
    subprocess.check_call(
        [str(python), "-m", "pip", "install", "-r", "requirements-dashboard.txt"]
    )
    (env / "installed").touch()
output = ROOT / "outputs/hydroshare"
if not all(
    (output / filename).is_file()
    for filename in (
        "daily.pt",
        "dashboard.csv",
        "metrics.csv",
        "predictions.csv",
        "training.csv",
        "summary.csv",
        "alerts.csv",
        "sensitivity.csv",
    )
):
    subprocess.check_call([str(python), "run_hydroshare.py", "--full"])
print("Open http://127.0.0.1:8000 after startup. Press Ctrl+C to stop.", flush=True)
try:
    subprocess.run(
        [
            str(python),
            "-m",
            "uvicorn",
            "api.dashboard_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )
except KeyboardInterrupt:
    pass
