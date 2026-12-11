#!/usr/bin/env bash
# Delete everything deploy.sh created (one resource group). Asks before deleting.
set -euo pipefail
RG="${RG:-rg-dna-predictor-demo}"
az group show -n "$RG" -o none 2>/dev/null || { echo "Resource group $RG not found"; exit 0; }
az group delete -n "$RG" --no-wait   # prompts for confirmation
echo "Deletion of $RG started; it finishes in the background (az group show -n $RG to check)."
