"""Authenticated endpoints for the HydroShare daily model."""

from datetime import date, timedelta
from functools import lru_cache
from typing import Literal
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat

from . import auth, config

from water_forecast import hydro
from water_forecast.hydro_report import metrics

router = APIRouter(prefix="/api/hydroshare", dependencies=[Depends(auth.current_user)])


@lru_cache(maxsize=2)
def _read(folder, modified):
    return (
        hydro.load_bundle(folder),
        pd.read_csv(folder / "dashboard.csv"),
        hydro.load_data(),
    )


def artifacts():
    folder = config.outputs_dir() / "hydroshare"
    try:
        stamps = tuple(
            (folder / file).stat().st_mtime_ns for file in ("daily.pt", "dashboard.csv")
        )
        return _read(folder, stamps)
    except FileNotFoundError as exc:
        raise HTTPException(
            503,
            "Daily model or data missing. Run python run_hydroshare.py from the project root.",
        ) from exc


@router.get("/areas")
def areas():
    return artifacts()[2][0]


@router.get("/results")
def results(msa: str):
    bundle, frame, (cities, values) = artifacts()
    if msa not in cities:
        raise HTTPException(404, "Unknown metropolitan area.")
    history = values[cities.index(msa), -10:]
    selected = frame[frame.msa == msa]
    return dict(
        msa=msa,
        rows=selected.assign(initial=selected[hydro.HYBRID]).to_dict("records"),
        metrics=metrics(selected)
        .astype(object)
        .where(lambda df: df.notna(), None)
        .to_dict("records"),
        series=values[cities.index(msa), :, 0].tolist(),
        next=hydro.forecast(bundle, history, "2023-01-22"),
        history=history.tolist(),
    )


class Observation(BaseModel):
    day: date = Field(ge=date(1900, 1, 1), le=date(2200, 1, 1))
    demand: FiniteFloat = Field(ge=0, le=1e9)
    temperature: FiniteFloat = Field(ge=-100, le=100)
    rain: FiniteFloat = Field(ge=0, le=5000)


class RequestData(BaseModel):
    history: list[Observation] = Field(min_length=10, max_length=10)
    actual: FiniteFloat | None = Field(None, ge=0, le=1e9)


@router.post("/forecast")
def predict(body: RequestData):
    days = body.history
    if any(item.day != days[0].day + timedelta(days=i) for i, item in enumerate(days)):
        raise HTTPException(
            422, "Supply ten consecutive dates in ascending order for one area."
        )
    return hydro.forecast(
        artifacts()[0],
        [[d.demand, d.temperature, d.rain] for d in days],
        days[0].day,
        body.actual,
    )


@router.get("/download/{report}")
def download(
    report: Literal[
        "dashboard",
        "metrics",
        "summary",
        "predictions",
        "training",
        "sensitivity",
        "alerts",
    ],
):
    path = config.outputs_dir() / "hydroshare" / (report + ".csv")
    if not path.is_file():
        raise HTTPException(
            404, "Report unavailable. Finish the HydroShare experiment first."
        )
    return FileResponse(path, filename="hydroshare_" + path.name, media_type="text/csv")
