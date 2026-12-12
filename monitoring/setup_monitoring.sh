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
