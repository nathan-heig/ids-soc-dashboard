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
  mlops-project-2026                          ids-soc-dashboard (this repo)

  DVC pipeline
       │
  Champion model
       │
  BentoML API
       │
  GitHub Actions (CI/CD)
       │
  Docker / Artifact Registry
       │
  Google Cloud Run ◄──── POST /predict ───── Traffic replay
       │                                          │
       │                              Monitoring (PSI, attribution drift)
       │                                          │
       ├─────────────── POST /explain ◄──── Alerts + SHAP
       │                                          │
  Cloud Logging                            Analyst decisions
       │                                          │
  Cloud Monitoring                          Delayed labels
       │                                          │
  Prediction rate                                 │
  Attack percentage                               │
  Prediction latency                              │
  Missing input features                          │
                                                  │
  make retrain ◄───── data/feedback/ ◄──── Labelled days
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



## Google Cloud Run Deployment and Monitoring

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

Full integration with the SOC console, including compatibility with the
`/explain` endpoint, remains to be validated.



## System Architecture

```mermaid
flowchart TD

    subgraph ML["mlops-project-2026"]
        A[DVC pipeline] --> B[Champion model]
        B --> C[BentoML API]
        C --> D[GitHub Actions CI/CD]
        D --> E[Docker / Artifact Registry]
        E --> F[Google Cloud Run]

        R[Challenger retraining] --> A
    end

    subgraph CLOUD["Google Cloud Monitoring"]
        F --> G[Structured prediction logs]
        G --> H[Cloud Logging]
        H --> I[Cloud Monitoring Dashboard]

        I --> I1[Prediction rate]
        I --> I2[Predicted attack rate]
        I --> I3[Attack percentage]
        I --> I4[Prediction latency]
        I --> I5[Missing input features]
    end

    subgraph SOC["ids-soc-dashboard"]
        J[Traffic replay]
        K[PSI and attribution drift]
        L[Alerts and SHAP explanations]
        M[Analyst decisions]
        N[Delayed labels]
        O[Feedback export]

        J --> K
        K --> L
        L --> M
        M --> N
        N --> O
    end

    J -->|POST /predict| F
    L -.->|POST /explain| F
    O -->|Labelled data| R
```

The diagram represents the proposed integrated architecture.
Cloud Run candidate deployment and operational monitoring have been
validated independently. Full SOC integration remains to be tested.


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
