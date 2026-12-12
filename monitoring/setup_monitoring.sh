#!/usr/bin/env bash

set -euo pipefail

PROJECT_ID="${1:?Usage: setup_monitoring.sh PROJECT_ID}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Setting up monitoring for ${PROJECT_ID}"

EXISTING_METRICS=$(gcloud logging metrics list \
    --project="$PROJECT_ID" \
    --format="value(name)")

for config in "$SCRIPT_DIR"/metrics/*.yaml; do
    metric=$(basename "$config" .yaml)

    if grep -Fxq "$metric" <<< "$EXISTING_METRICS"; then
        echo "Already exists: $metric"
    else
        gcloud logging metrics create "$metric" \
            --project="$PROJECT_ID" \
            --config-from-file="$config"

        echo "Created: $metric"
    fi
done

echo "Monitoring metrics setup completed."

# Set up the Cloud Monitoring dashboard
echo "Setting up monitoring dashboard..."

DASHBOARD_CONFIG="$SCRIPT_DIR/dashboard.json"

DASHBOARD_NAME=$(python3 -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["displayName"])' \
    "$DASHBOARD_CONFIG")

EXISTING_DASHBOARDS=$(gcloud monitoring dashboards list \
    --project="$PROJECT_ID" \
    --format="value(displayName)")

if grep -Fxq "$DASHBOARD_NAME" <<< "$EXISTING_DASHBOARDS"; then
    echo "Dashboard already exists: $DASHBOARD_NAME"
else
    gcloud monitoring dashboards create \
        --project="$PROJECT_ID" \
        --config-from-file="$DASHBOARD_CONFIG"

    echo "Created dashboard: $DASHBOARD_NAME"
fi

echo "Monitoring setup completed successfully."

# Set up Cloud Monitoring alert policies
echo "Setting up alert policies..."

EXISTING_POLICIES=$(gcloud monitoring policies list \
    --project="$PROJECT_ID" \
    --format="value(displayName)")

for config in "$SCRIPT_DIR"/alerts/*.json; do

    POLICY_NAME=$(python3 -c \
        'import json, sys; print(json.load(open(sys.argv[1]))["displayName"])' \
        "$config")

    if grep -Fxq "$POLICY_NAME" <<< "$EXISTING_POLICIES"; then
        echo "Alert already exists: $POLICY_NAME"
    else
        gcloud monitoring policies create \
            --project="$PROJECT_ID" \
            --policy-from-file="$config"

        echo "Created alert: $POLICY_NAME"
    fi

done

echo "All monitoring resources configured successfully."
