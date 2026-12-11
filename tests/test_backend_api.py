from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def _sample_table() -> str:
    return "\n".join(
        [
            "x,y,soil",
            "500000,4920000,1.0",
            "500020,4920000,1.1",
            "500040,4920000,0.9",
            "500060,4920000,8.0",
            "500000,4920020,8.1",
            "500020,4920020,7.9",
        ]
    )


def test_root_serves_home_and_chat_pages():
    home = client.get("/")
    chat = client.get("/chat.html")

    assert home.status_code == 200
    assert 'href="chat.html"' in home.text
    assert chat.status_code == 200
    assert 'id="file-input"' in chat.text


def test_inspect_returns_table_schema():
    response = client.post(
        "/api/inspect",
        files={"file": ("field.csv", "x,y,soil\n1,10,2.1\n2,20,2.4\n", "text/csv")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["columns"] == ["x", "y", "soil"]
    assert data["numeric_columns"] == ["x", "y", "soil"]
    assert data["row_count"] == 2


def test_analysis_returns_downloadable_geopackage_and_csvs():
    response = client.post(
        "/api/analyze",
        data={
            "x_column": "x",
            "y_column": "y",
            "predictors": "soil",
            "crs": "EPSG:32615",
            "k": "2",
        },
        files={"file": ("field.csv", _sample_table(), "text/csv")},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["summary"]["algorithm"] == "kmeans"
    assert set(data["downloads"]) == {
        "geopackage",
        "zones_csv",
        "metrics_csv",
        "candidates_csv",
    }

    package = client.get(data["downloads"]["geopackage"]["url"])
    assert package.status_code == 200
    assert package.content.startswith(b"SQLite format 3")

    zones = client.get(data["downloads"]["zones_csv"]["url"])
    assert zones.status_code == 200
    assert "zone" in zones.text.splitlines()[0]


def test_analysis_accepts_delimited_text_upload():
    table = "\t".join(["x", "y", "soil"]) + "\n" + "\n".join(
        [
            "500000\t4920000\t1.0",
            "500020\t4920000\t1.1",
            "500040\t4920000\t0.9",
            "500060\t4920000\t8.0",
            "500000\t4920020\t8.1",
            "500020\t4920020\t7.9",
        ]
    )
    response = client.post(
        "/api/analyze",
        data={
            "x_column": "x",
            "y_column": "y",
            "predictors": "soil",
            "crs": "EPSG:32615",
            "k": "2",
        },
        files={"file": ("field.txt", table, "text/plain")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["summary"]["algorithm"] == "kmeans"
