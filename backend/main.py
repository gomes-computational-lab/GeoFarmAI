from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pandas.api.types import is_numeric_dtype
from pyproj import CRS
from pyproj.exceptions import CRSError

from geofarmai import FieldDataset, GeoFarmModel, inspect_schema
from geofarmai.exceptions import GeoFarmAIError


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
UI_DIRECTORY = Path(__file__).resolve().parents[1] / "ui"
_DOWNLOAD_TEMPORARY_DIRECTORY = tempfile.TemporaryDirectory(prefix="geofarmai-")
DOWNLOAD_DIRECTORY = Path(_DOWNLOAD_TEMPORARY_DIRECTORY.name)
DOWNLOADS = {
    "geopackage": ("geofarmai_result.gpkg", "application/geopackage+sqlite3"),
    "zones_csv": ("geofarmai_zones.csv", "text/csv"),
    "metrics_csv": ("geofarmai_result_metrics.csv", "text/csv"),
    "candidates_csv": ("geofarmai_result_candidates.csv", "text/csv"),
}

app = FastAPI(title="GeoFarmAI API", version="0.1.0")


def _read_table(file: UploadFile) -> pd.DataFrame:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in {".csv", ".txt"}:
        raise HTTPException(
            status_code=415,
            detail="Upload a .csv file or a delimited .txt file.",
        )

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploads must be no larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        if extension == ".txt":
            return pd.read_csv(BytesIO(content), sep=None, engine="python")
        return pd.read_csv(BytesIO(content))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read table: {exc}") from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/inspect")
def inspect_table(file: UploadFile = File(...)) -> dict[str, object]:
    """Describe an uploaded table without assigning scientific variable roles."""

    dataframe = _read_table(file)
    if dataframe.empty:
        raise HTTPException(status_code=400, detail="The uploaded table has no data rows.")

    schema = inspect_schema(dataframe)
    return {
        "columns": list(schema.columns),
        "dtypes": schema.dtypes,
        "numeric_columns": list(schema.numeric_columns),
        "coordinate_candidates": {
            "x": list(schema.coordinate_candidates.x),
            "y": list(schema.coordinate_candidates.y),
        },
        "row_count": schema.row_count,
        "missing_counts": schema.missing_counts,
        "preview": json.loads(dataframe.head(5).to_json(orient="records")),
    }


@app.post("/api/analyze")
def analyze_table(
    file: UploadFile = File(...),
    x_column: str = Form(...),
    y_column: str = Form(...),
    predictors: list[str] = Form(...),
    crs: str = Form(...),
    k: int = Form(2, ge=2),
    outcome_column: str | None = Form(None),
) -> dict[str, object]:
    """Run a K-means analysis using explicitly selected variable roles."""

    dataframe = _read_table(file)
    if dataframe.empty:
        raise HTTPException(status_code=400, detail="The uploaded table has no data rows.")
    if not predictors:
        raise HTTPException(status_code=422, detail="Select at least one predictor column.")
    if len(predictors) != len(set(predictors)):
        raise HTTPException(status_code=422, detail="Predictor columns must be unique.")

    selected_columns = [x_column, y_column, *predictors]
    if outcome_column:
        selected_columns.append(outcome_column)
    missing_columns = sorted(set(selected_columns) - set(dataframe.columns))
    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Selected columns are not in the uploaded table: {missing_columns}.",
        )
    if x_column == y_column:
        raise HTTPException(status_code=422, detail="Choose different X and Y columns.")
    if x_column in predictors or y_column in predictors:
        raise HTTPException(
            status_code=422,
            detail="Coordinate columns cannot also be predictors.",
        )
    if outcome_column and outcome_column in (x_column, y_column, *predictors):
        raise HTTPException(
            status_code=422,
            detail="The outcome column must be distinct from coordinates and predictors.",
        )

    required_numeric = [x_column, y_column, *predictors]
    non_numeric = [
        column
        for column in required_numeric
        if not is_numeric_dtype(dataframe[column].dtype)
    ]
    if non_numeric:
        raise HTTPException(
            status_code=422,
            detail=f"Coordinates and predictors must be numeric: {non_numeric}.",
        )
    if outcome_column and not is_numeric_dtype(dataframe[outcome_column].dtype):
        raise HTTPException(
            status_code=422,
            detail=f"Outcome column must be numeric: {outcome_column!r}.",
        )
    if k >= len(dataframe):
        raise HTTPException(
            status_code=422,
            detail=f"Choose fewer zones than data rows (rows: {len(dataframe)}).",
        )
    try:
        coordinate_crs = CRS.from_user_input(crs)
    except CRSError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CRS: {exc}") from exc

    try:
        dataset = FieldDataset.from_dataframe(
            dataframe,
            source_id="uploaded_table",
            predictors=predictors,
            outcome=outcome_column,
            coordinates=(x_column, y_column),
            crs=coordinate_crs,
        )
        result = GeoFarmModel(
            decomposition="none",
            clustering=("kmeans",),
            k=k,
            random_state=42,
            selection="silhouette",
        ).fit(dataset)
    except GeoFarmAIError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex
    job_directory = DOWNLOAD_DIRECTORY / job_id
    job_directory.mkdir()
    result.export(job_directory / DOWNLOADS["geopackage"][0])
    result.to_dataframe().to_csv(job_directory / DOWNLOADS["zones_csv"][0], index=False)

    preview_columns = list(dict.fromkeys([x_column, y_column, *predictors]))
    if outcome_column:
        preview_columns.append(outcome_column)
    preview = dataframe.loc[:, preview_columns].head(20).copy()
    preview["zone"] = result.zone_labels[: len(preview)]
    return {
        "summary": result.summary(),
        "candidates": json.loads(result.leaderboard.to_json(orient="records")),
        "preview": json.loads(preview.to_json(orient="records")),
        "downloads": {
            name: {
                "url": f"/api/downloads/{job_id}/{name}",
                "filename": filename,
            }
            for name, (filename, _) in DOWNLOADS.items()
        },
    }


@app.get("/api/downloads/{job_id}/{artifact_name}")
def download_artifact(job_id: str, artifact_name: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Download not found.")
    if artifact_name not in DOWNLOADS:
        raise HTTPException(status_code=404, detail="Download not found.")

    filename, media_type = DOWNLOADS[artifact_name]
    path = DOWNLOAD_DIRECTORY / job_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Download not found.")
    return FileResponse(path, media_type=media_type, filename=filename)


app.mount("/", StaticFiles(directory=UI_DIRECTORY, html=True), name="ui")
