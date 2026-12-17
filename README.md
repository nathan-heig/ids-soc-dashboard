# IDS SOC console

The production side of the MLOps project 2026 (TSM-MachLeData). The model is built and served by
[mlops-project-2026](https://github.com/ALDHURAIBI/mlops-project-2026). This repository holds two small web apps:

- **SOC console** (`src/soc/`, port 8501): what a security operations centre (SOC) sees. It receives the network
  traffic on its API, forwards it to the IDS API, watches for drift, shows the alerts to an analyst, receives the labels
  one day later and exports the labelled days for retraining.
- **Network simulator** (`src/simulator/`, port 8502): plays the network. It sends each day of NF-CICIDS2018-v3 to the
  console, as a network sensor would, then the labels of the day before. Only the simulator knows the ground truth.

![Architecture: the ML repository deploys the API; the simulator feeds the console, which calls the API](docs/architecture.svg)

## One day of traffic

![Sequence of one day](docs/replay-day.svg)

| | |
|---|---|
| **Traffic** | `POST /api/flows` (batches of flows, without labels); the console forwards each batch to `/predict` |
| **Monitoring** | at the end of the day, without labels: share flagged, PSI of the features (vs training and vs the day before), attribution drift (SHAP). A **drift alert** is raised above a threshold |
| **Alerts** | the flows flagged as attacks, with the 3 features that raised their score (`/explain`); the analyst confirms or rejects |
| **Labels** | `POST /api/labels`, one day later: what each flow was. The console names the attacks of the day and computes the MCC |
| **Export** | one Parquet file per labelled day, for the retraining in the ML repository |

The simulator (left: what really happens) and the console (right: what the SOC sees):

![Simulator](docs/simulator.png)

![Console after the ten days](docs/console.png)

![An alert and why it was flagged](docs/console-alerts.png)

## Demo

```bash
make demo                      # IDS API (from ../mlops-project-2026) + console + simulator, opens both pages
make demo API_URL=https://…    # same, with the IDS API on Cloud Run
make demo SPEED=slow           # slow | normal | fast
make ready                     # backup: every day sent first, the console opens on the final charts
make stop                      # stop what make started
```

The simulator page starts playing on its own: a day every few seconds. On the console the cards fill in, the drift
charts grow, a drift alert pops up when a threshold is passed, and the labels of each day arrive the next day.
**❚❚ Pause** on the simulator stops it, to open the Alerts tab of the console and show why a flow was flagged.

The model the console uses depends on `MODE` (`SOC_MODE`):

| `make demo MODE=…` | |
|---|---|
| `on_alert` (default) | a model **retrained the night after each drift alert** replaces the deployed model: alerts, explanations and drift all come from it |
| `retrained` | the same, **retrained each night** on the labels from day two |
| `deployed` | the IDS API only, never retrained |
| `compare` | the deployed model, with the retrained one next to it (green in the cards and charts) |

The retrained model is a model of the ML repository (same code and settings: `make demo SHADOW=…`, `random_forest` by
default, or `autoencoder` / `semi_autoencoder`, which need torch and captum), retrained on its training data
(`SOC_SHADOW_BASE`, set by `make demo`) and the days labelled so far; its alerts are explained with TreeSHAP or
Integrated Gradients. In production, retraining goes through the ML repository (challenger vs champion gate, then
deployment).

## Run it by hand

Python 3.12, and a running IDS API (`IDS_API_URL`): the Cloud Run URL, or a local one started in mlops-project-2026
(`bentoml serve`, see its README).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# traffic to play: 1 % of each day of the CIC data (versioned with DVC in the ML repository)
simulator traffic --source ../mlops-project-2026/data/raw/NF-CICIDS2018-v3.parquet --fraction 0.01

IDS_API_URL=http://localhost:3000 soc serve     # console, http://localhost:8501
simulator serve                                  # simulator, http://localhost:8502: ▶ Play
```

Without the simulator page: `simulator run` (every day) or `simulator run --days 3`. With Docker, the IDS API, the
console and the simulator at once (API image from `bentoml containerize` in the ML repository, or from Artifact
Registry, see `.env.example`): `docker compose up --build`.

## Retraining

```bash
soc export        # labelled days → data/feedback/<day>.parquet
```

Copy these files to `data/feedback/` of mlops-project-2026, then run `make retrain` there and open a pull request:
the new model replaces the deployed one only if it beats it (`compare`). This copy is manual for now: the console shows
the drift alerts, it does not start a retraining.

## Settings

| Variable | Default | |
|---|---|---|
| `IDS_API_URL` | `http://localhost:3000` | IDS API (console) |
| `SOC_STATE_DIR` | `data/state` | received days, labels, decisions, monitoring (SQLite + Parquet) |
| `SOC_FEEDBACK_URI` | `data/feedback` | where `soc export` writes (folder or `gs://`) |
| `SOC_MODE` | `deployed` | `deployed`, `on_alert`, `retrained` or `compare` (`make demo`: `on_alert`) |
| `SOC_SHADOW_MODEL` | `random_forest` | model the console retrains (a file of `src/models/` of the ML repository) |
| `SOC_ML_DIR` | `../mlops-project-2026` | ML repository (its `src/models/` and `params.yaml`) |
| `SOC_SHADOW_BASE` | | training data of the deployed model, for the retraining |
| `SOC_URL` | `http://localhost:8501` | console the simulator sends to |
| `SIM_TRAFFIC` | `data/traffic.parquet` | traffic the simulator plays |

Thresholds (PSI 0.25, attribution drift 0.10) are the ones of the replay experiment of the ML repository
(`experiments/replay_cicids2018/config.yaml`).

## Code

| | |
|---|---|
| `src/soc/server.py`, `static/index.html` | console: FastAPI server, its API and the page (HTML, CSS, JS, charts in SVG, no external library) |
| `src/soc/ingest.py` | traffic received: forwarded to the IDS API, day closed and monitored |
| `src/soc/monitor.py`, `drift.py` | drift signals and drift alert |
| `src/soc/labels.py`, `store.py` | labels, MCC, export; state in SQLite + Parquet |
| `src/soc/api.py` | client of the IDS API (httpx) |
| `src/simulator/player.py` | sends the days and the labels to the console |
| `src/simulator/app.py`, `static/index.html` | simulator page and the `simulator` command; `traffic.py` builds the traffic file |

```bash
ruff check src tests
pytest            # the IDS API is replaced by a fake one (httpx MockTransport)
```

Work on a branch, then pull requests to `dev` and from `dev` to `main`; CI runs lint, tests and the Docker build.

## Cloud Run deployment and Cloud Monitoring

An alternative cloud deployment has been implemented using Google Cloud Run
in the ML repository (`mlops-project-2026`).

The BentoML API is packaged as a Docker image, published to Google Artifact
Registry and deployed to Google Cloud Run (`europe-west6`).

### Automated CI/CD

The existing GitHub Actions workflow has been extended with:

- Automatic deployment of candidate model revisions.
- Candidate deployment with 0% production traffic.
- Health checks using the `/readyz` endpoint.
- Automated benign and attack prediction tests.
- Automatic generation of API test samples from DVC-tracked data.
- Production promotion only after successful tests and only from the
  `main` branch.

The candidate deployment workflow was successfully tested on the
`feature/cloud-deployment-monitoring` branch.

### Cloud Monitoring

Structured prediction logging has been integrated into the BentoML API.
Prediction logs are collected by Google Cloud Logging and include:

- Predicted class (Attack or Benign).
- Attack and benign probabilities.
- Prediction latency.
- Model version and Cloud Run revision.
- Number of missing input values.

A custom Google Cloud Monitoring dashboard provides five operational
monitoring indicators:

| Metric | Description |
|---|---|
| Prediction rate | Number of predictions per second |
| Predicted attack rate | Number of predicted attacks per second |
| Predicted attack percentage | Percentage of flows classified as attacks |
| Prediction latency | Average processing time in milliseconds |
| Missing input features | Input data quality monitoring |

### Deployment Validation

The deployed candidate API was tested by replaying 100 network flows
from the NF-UNSW-NB15-v3 test dataset.

| Metric | Result |
|---|---:|
| Total requests | 100 |
| Successful requests | 100 |
| Errors | 0 |
| Accuracy on replay samples | 100% |
| Predicted attack percentage | 6% |

### Monitoring Dashboard

![Google Cloud ML Monitoring Dashboard](docs/cloud-monitoring-dashboard.png)

### Connecting the SOC Console to Cloud Run

The SOC console can be configured to target the deployed Cloud Run API
using the existing environment variable:

```bash
export IDS_API_URL=https://ids-api-704937435550.europe-west6.run.app
```

Google Cloud Monitoring complements the SOC console:

- **Google Cloud Monitoring:** API performance, prediction throughput,
  attack percentage, latency and input data quality.
- **SOC console:** PSI drift, SHAP attribution drift, security alerts,
  analyst decisions and delayed labels.

The console needs the API of `dev` (batch `/predict`, `/explain` and `/info`): it is deployed on Cloud Run when
`dev` is merged into `main` (`make demo API_URL=<Cloud Run URL>` then runs the demo against the cloud).

### Reproduce the Cloud Monitoring Dashboard

The dashboard configuration is version-controlled in
[`monitoring/dashboard.json`](monitoring/dashboard.json).

To recreate the dashboard in Google Cloud, run:

```bash
gcloud monitoring dashboards create \
  --project=YOUR_PROJECT_ID \
  --config-from-file=monitoring/dashboard.json
```

The dashboard requires the following log-based metrics:

- `ml_predictions_total`
- `ml_attacks_total`
- `ml_prediction_latency`
- `ml_missing_features`

These metrics must already exist in the target Google Cloud project.
The configuration reproduces the dashboard layout and metric queries,
but does not recreate the metrics themselves.
