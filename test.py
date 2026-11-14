from pathlib import Path
from geofarmai import FieldDataset, GeoFarmModel

data = FieldDataset.from_csv(
    "extra data/VSECOM_1_11 06 24 14_43_Veris_Asoule1_Sacaton.txt",
    source_id="veris_asoule1",
    coordinates=("Long", "Lat"),
    crs="EPSG:4326",
    predictors=[
        "Altitude", "Slope", "Curve", "EC DP",
        "Red", "IR", "Moisture", "Soil Temp (C)",
    ],
    read_csv_kwargs={"sep": "\t"},
)

model = GeoFarmModel(
    decomposition="pca",
    n_components=3,
    clustering="kmeans",
    k=[2, 3, 4],
    selection="silhouette",
    random_state=42,
)

result = model.fit(data)
print(result.summary())
print(result.export("outputs/Asoule1_Veris_Zones.gpkg"))