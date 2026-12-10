# IDS SOC console

MLOps project 2026 (TSM-MachLeData), second repository. The first one,
[mlops-project-2026](https://github.com/ALDHURAIBI/mlops-project-2026), trains the intrusion detector and
serves it (BentoML API). This one is the production side that uses it:

- **Replay**: NF-CICIDS2018-v3 is sent day by day to the API, as a network sensor would (accelerated: a day of
  traffic in a few seconds).
- **Monitoring**: for each day, without labels, the share of flows flagged, the PSI of each feature (vs the training
  data and vs the previous day) and the attribution drift (what the model looks at, from SHAP). A drift alert is
  raised when the PSI or the attribution drift vs the previous day is above its threshold.
- **Alerts**: the SOC analyst sees the flows flagged as attacks, asks the API why (the 3 features that raised the
  score), then confirms the attack or marks a false positive.
- **Delayed labels**: each day is labelled one day later (analyst decisions, the rest simulated from the ground
  truth). Labelled days are exported for the ML repository, which retrains a challenger on them and compares it with
  the champion.

```
  mlops-project-2026                         ids-soc-dashboard (this repo)
  DVC pipeline -> champion -> BentoML API    replay ──── POST /predict ────► API
                                             monitoring (PSI, attribution drift)
                         API ◄── POST /explain ── alerts + SHAP, analyst decision
  make retrain ◄──────── data/feedback/ ◄─── labelled days (export)
```

The two repositories only share the HTTP API and the feedback folder. The console never loads the model.

## Run it locally

Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

1. Start the IDS API, in mlops-project-2026 (after `dvc pull`):

   ```bash
   bentoml models import models/champion/network_intrusion_classifier.bentomodel
   cd src && bentoml serve serve:NetworkIntrusionService        # http://localhost:3000
   ```

2. Build the traffic to replay (1 % of each day, about 20 000 flows per day) from the CIC data of the ML repository
   (`data/raw/NF-CICIDS2018-v3.parquet`, versioned with DVC there):

   ```bash
   soc traffic --source ../mlops-project-2026/data/raw/NF-CICIDS2018-v3.parquet --fraction 0.01
   ```

3. Open the console and replay the days from the sidebar:

   ```bash
   streamlit run src/soc/dashboard.py                           # http://localhost:8501
   ```

   Or without the web page: `soc replay --days 3`, `soc replay --all`, `soc export`, `soc reset`.

4. Retrain: `soc export` writes the labelled days to `data/feedback/`; copy them to `data/feedback/` of
   mlops-project-2026 and run `make retrain` there.

With Docker, both services at once (the API image comes from `bentoml containerize` in the ML repository, or from
Artifact Registry, see `.env.example`):

```bash
docker compose up --build
```

## Settings

Environment variables (`src/soc/settings.py`):

| Variable | Default | |
|---|---|---|
| `IDS_API_URL` | `http://localhost:3000` | IDS API |
| `SOC_TRAFFIC` | `data/traffic.parquet` | traffic to replay (file or `gs://`) |
| `SOC_STATE_DIR` | `data/state` | replayed days, decisions, monitoring (SQLite + Parquet) |
| `SOC_FEEDBACK_URI` | `data/feedback` | labelled days for retraining (folder or `gs://`) |

Thresholds (PSI 0.25, attribution drift 0.10) and the label delay (1 day) are the ones of the replay experiment of the
ML repository (`experiments/replay_cicids2018/config.yaml`).

## Cloud

The API runs on GKE (deployed by the ML repository). The console is a Docker image (`Dockerfile`); with
`SOC_TRAFFIC` and `SOC_FEEDBACK_URI` pointing to the project bucket (`gs://`), it can run anywhere that reaches the
API, for example `kubectl port-forward service/ids-api 3000:80` and `docker compose up dashboard`.

## Development

```bash
ruff check src tests
pytest                 # the API is replaced by a fake one (httpx MockTransport)
```

Work on a branch, open a pull request to `dev`, then from `dev` to `main`; CI runs lint, tests and the Docker build on
every pull request.
