python -m pip install -e ".[dev]"
```

The following optional extras are defined in `pyproject.toml`:

```bash
python -m pip install ".[multispati]"  # Python multispaeti engine
python -m pip install ".[spatial]"     # libpysal/esda utilities
python -m pip install ".[raster]"      # raster, kriging, map, and PDF support
python -m pip install ".[r]"           # Python 

#python3 -m http.server 8000 --directory ui
#Seaching for http://localhost:8000/chat.html /  http://localhost:8000/index.html
#uv run fastapi dev backend/main.py --app app