# IDS Cloud Monitoring Automation

## Overview

The monitoring infrastructure is managed as code using
Google Cloud Logging, Cloud Monitoring and GitHub Actions.

## Monitoring resources

| Resource | Purpose |
|---|---|
| ml_predictions_total | Prediction volume |
| ml_attacks_total | Predicted attack volume |
| ml_prediction_latency | Prediction processing latency |
| ml_missing_features | Missing or invalid input features |
| dashboard.json | Five monitoring charts |

## Alert policies

| Alert | Threshold | Duration |
|---|---|---|
| High prediction latency | P95 > 500 ms | 5 minutes |
| High predicted attack percentage | > 50% | 5 minutes |
| Missing input features | P99 > 0.5 | 1 minute |

## Manual deployment

Prerequisites: Bash, Python 3, Google Cloud CLI,
authentication and appropriate IAM permissions.

Run:

    ./monitoring/setup_monitoring.sh mlops-arwa-fall2026

The script creates missing monitoring resources and skips
existing resources to prevent duplication.

## CI/CD integration

The monitoring workflow is defined in:

    .github/workflows/monitoring.yaml

CI validates Bash, YAML and JSON configurations.

CD deploys monitoring resources from the main branch
using Workload Identity Federation and a dedicated
service account without permanent service account keys.

Feature branches and pull requests cannot deploy
monitoring resources.

## Verification

- Four log-based metrics deployed.
- One dashboard with five charts deployed.
- Three alert policies deployed and enabled.
- Repeated script execution tested successfully.
- GitHub Actions configuration validation passed.
- Feature-branch deployment correctly skipped.

## Current limitations

- Alert thresholds are provisional.
- Alert triggering has not yet been tested.
- Email notification channels are not configured.
- Existing resources are not automatically updated.
- Fresh-environment deployment remains untested.
- Remote deployment from main remains to be verified.
- Predicted attack percentage is an activity indicator,
  not a direct measurement of model accuracy or drift.

