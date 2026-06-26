# Stock Forecasting & Portfolio Optimizer

End-to-end production ML platform: live data ingestion → technical indicators → LSTM + Prophet ensemble → FastAPI → Dash dashboard.

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Download market data
python src/ingestion.py

# Start API (uses X-API-Key: dev-secret-key)
uvicorn api.main:app --reload --port 8000

# Start dashboard
python dashboard/app.py  # http://localhost:8050

# Run tests
pytest tests/ -v

# Docker
docker-compose up --build
```

## API Docs
Visit http://localhost:8000/docs

## Key endpoints
- `POST /forecast` — Prophet price forecast with sentiment overlay
- `POST /portfolio/optimize` — Efficient frontier portfolio optimisation
- `GET /health` — Service health check

## API Auth
All endpoints require header: `X-API-Key: dev-secret-key`
Change via `API_KEY` environment variable in production.
